"""깊이를 강제하지 않는 운동(런지)의 '몸통 안정성 중심' 처리.

배경: 런지는 보폭·앞무릎 위치에 따라 무릎 각도가 사람마다 크게 달라, 스쿼트처럼 목표 깊이를 정해 O/X 를 내면 의미가 없다
      (조사 결과: 깊이보다 몸통·무릎 정렬 안정성이 핵심).  그래서 이 운동은
        - 목표 깊이·달성 여부·'너무 깊게' 경고·다음 세트 목표(개인화)를 쓰지 않고,
        - 회차마다 몸통 기울기가 얼마나 변했는지(몸통 흔들림)와 기존 떨림·멈춤·프레임 떨림으로 안정성 점수를 낸다.
브라우저가 보내는 값은 무릎·고관절·몸통·발목 각도뿐이라 보폭·앞발 위치·뒤꿈치 들림 같은 것은 아직 보지 못한다.

아래 기준값은 임시다.  실제 촬영 데이터를 모은 뒤 조정한다.
"""
import numpy as np
import pandas as pd

# ---- 기준값 (모두 임시: 실제 촬영 데이터를 모은 뒤 조정한다) ----
TRUNK_SWAY_DEG = 15.0      # 한 회차 동안 몸통 각도(수직 기준)가 이만큼 이상 변하면 몸통 흔들림
TRUNK_RATE_DEG_S = 45.0    # 평활화한 몸통 각도가 초당 이만큼 이상 변하면 '갑자기' 숙여지거나 흔들림
TRUNK_SWING_DEG = 3.0      # 이 폭 이상의 방향 전환만 '앞뒤 반복'으로 센다 (측정 잡음 제외)
TRUNK_SHAKE_REVERSALS = 4  # 한 회차에서 방향 전환이 이 횟수 이상이면 흔들림
RETURN_REVERSALS = 2       # 올라오는 구간(최저점~끝)에서 방향 전환이 이 횟수 이상이면 복귀 불안정
RETURN_TRUNK_DEG = 10.0    # 올라오는 구간에서 몸통 각도 변화가 이만큼 이상이면 복귀 불안정
SMOOTH_FRAMES = 5          # 최근 N프레임 평균 (MediaPipe 의 작은 측정 오차 줄이기)
HEEL_LIFT_TORSO = 0.10     # 앞발 뒤꿈치가 시작 때보다 몸통 길이의 이 비율 이상 올라가면 앞발 들림
FOOT_SLIDE_TORSO = 0.12    # 앞발목이 회차 동안 몸통 길이의 이 비율 이상 움직이면 앞발 흔들림
RETURN_STRIDE_TORSO = 0.25 # 회차 전후 두 발 사이 간격이 몸통 길이의 이 비율 이상 다르면 시작 위치로 안 돌아옴
W_TRUNK = 40.0             # 몸통 문제 회차 비율 × 이 값만큼 감점
W_FOOT = 20.0              # 앞발 문제 회차 비율 ×
W_RETURN = 20.0            # 복귀 문제 회차 비율 ×
MIN_TRUNK_FRAMES = 5       # 회차에서 몸통 각도가 이 수 이상 측정돼야 판정한다
MIN_FOOT_FRAMES = 5
FACE_MIN_TORSO = 0.15      # |코 x - 엉덩이 x| 가 몸통 길이의 이 비율 이상이어야 몸이 향한 방향을 안다
BOTTOM_DEG = 15.0          # 바닥 구간: 무릎각이 그 회차 최저점보다 이 각도 이내인 연속 구간 (앞발 흔들림·들림은 여기서만 본다)
RETURN_WINDOW = 20         # 복귀 판정: 회차 전·후 이만큼의 프레임에서 두 발 사이 간격을 비교

DEPTH_FIELDS = ("reach_reps", "deep_reps", "in_range_reps", "target_angle_range_deg")


def has_trunk(ex: dict | None) -> bool:
    """몸통 흔들림을 안정성에 반영하는 운동인가 (EXERCISES 항목의 trunk_sway)."""
    return bool(ex) and bool(ex.get("trunk_sway"))


def is_free(ex: dict | None) -> bool:
    """깊이를 강제하지 않는 운동인가 (EXERCISES 항목의 depth_enforced 가 False)."""
    return bool(ex) and ex.get("depth_enforced") is False


def strip_depth(summary: dict) -> dict:
    """깊이 판정 필드를 지운다 (제자리 수정). coach 도 목표 깊이가 없다고 보고 깊이 지적을 하지 않는다."""
    summary.pop("target", None)
    for e in summary.get("set_summary") or []:
        for k in DEPTH_FIELDS:
            e.pop(k, None)
    return summary


def _col(df: pd.DataFrame, name: str):
    return pd.to_numeric(df[name], errors="coerce").to_numpy(float) if name in df else None


def _smooth(x, n=SMOOTH_FRAMES):
    return pd.Series(x).rolling(n, center=True, min_periods=1).mean().to_numpy(float)


def _reversals(x, swing=TRUNK_SWING_DEG) -> int:
    """방향이 swing 이상 바뀐 횟수 (작은 흔들림은 무시)."""
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return 0
    n, ext, direction = 0, x[0], 0
    for v in x[1:]:
        if direction >= 0 and v >= ext:
            ext, direction = v, (direction or 1)
        elif direction <= 0 and v <= ext:
            ext, direction = v, (direction or -1)
        elif abs(v - ext) >= swing:                # 반대 방향으로 swing 이상 움직이면 방향 전환
            n += direction != 0
            ext, direction = v, -direction
    return n


def trunk_sway(df: pd.DataFrame, segments: dict) -> dict:
    """{회차: 몸통 각도 변화량(최대-최소, 도)}.  측정이 부족한 회차는 빠진다."""
    tr = _col(df, "trunk")
    if tr is None:
        return {}
    out = {}
    for rep, (a, b) in segments.items():
        seg = tr[a:b + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= MIN_TRUNK_FRAMES:
            out[rep] = float(seg.max() - seg.min())
    return out


def analyze_reps(df: pd.DataFrame, segments: dict) -> dict:
    """회차마다 몸통·앞발·복귀를 검사한다.  {회차: dict(trunk=[원인], foot=[원인], ret=[원인], stride=값|None, checked=dict(...))}
    측정할 수 없는 항목(열이 없거나 값이 비었음)은 checked 에서 False 로 남기고 판정하지 않는다."""
    tr, knee = _col(df, "trunk"), _col(df, "knee")
    t = _col(df, "time_s")
    torso, hipx, nosex = _col(df, "torso"), _col(df, "hip_x"), _col(df, "nose_x")
    ax = {"l": _col(df, "lank_x"), "r": _col(df, "rank_x")}
    ay = {"l": _col(df, "lank_y"), "r": _col(df, "rank_y")}
    hy = {"l": _col(df, "lheel_y"), "r": _col(df, "rheel_y")}
    trs = _smooth(tr) if tr is not None else None
    out = {}
    for rep, (a, b) in segments.items():
        r = dict(trunk=[], foot=[], ret=[], stride=None, checked=dict(trunk=False, foot=False, ret=False))
        # --- 몸통: 변화 폭 / 갑작스러운 변화 / 앞뒤 반복
        if trs is not None:
            seg = trs[a:b + 1]
            if np.sum(~np.isnan(seg)) >= MIN_TRUNK_FRAMES:
                r["checked"]["trunk"] = True
                raw = tr[a:b + 1]
                raw = raw[~np.isnan(raw)]
                if raw.max() - raw.min() >= TRUNK_SWAY_DEG:
                    r["trunk"].append("range")
                if t is not None:
                    dt = np.diff(t[a:b + 1]); d = np.abs(np.diff(seg))
                    ok = (dt > 0) & ~np.isnan(d)
                    if ok.any() and np.max(d[ok] / dt[ok]) >= TRUNK_RATE_DEG_S:
                        r["trunk"].append("sudden")
                if _reversals(seg) >= TRUNK_SHAKE_REVERSALS:
                    r["trunk"].append("shake")
                # 복귀(최저점 -> 시작 위치로 올라오는 구간)의 몸통 흔들림
                if knee is not None and np.sum(~np.isnan(knee[a:b + 1])) > 0:
                    m = a + int(np.nanargmin(knee[a:b + 1]))
                    up = trs[m:b + 1]
                    if np.sum(~np.isnan(up)) >= MIN_TRUNK_FRAMES:
                        if _reversals(up) >= RETURN_REVERSALS or np.nanmax(up) - np.nanmin(up) >= RETURN_TRUNK_DEG:
                            r["ret"].append("trunk")
        # --- 발: 앞발 판별(몸이 향한 쪽으로 더 나간 발목) -> 들림·미끄러짐, 보폭, 복귀
        need = (torso, hipx, nosex, ax["l"], ax["r"], ay["l"], ay["r"], knee)
        if all(v is not None for v in need):
            m = a + int(np.nanargmin(knee[a:b + 1])) if np.sum(~np.isnan(knee[a:b + 1])) else None
            tz = np.nanmedian(torso[a:b + 1]) if np.sum(~np.isnan(torso[a:b + 1])) else float("nan")
            if m is not None and tz > 0 and not np.isnan(ax["l"][m]) and not np.isnan(ax["r"][m]):
                r["stride"] = round(float(abs(ax["l"][m] - ax["r"][m]) / tz), 2)
                # 앞발 판별: 몸이 향한 방향(코 - 엉덩이).  코가 엉덩이 바로 위라 방향을 모르면 앞발을 정하지 않고 두 발을 모두 본다.
                # MediaPipe 는 옆모습에서 왼발·오른발 이름을 바꿔 붙이는 일이 있어, 이름 대신 프레임마다 '더 앞에 있는 발'을 따라간다.
                nh = (nosex[a:b + 1] - hipx[a:b + 1]) / tz
                dirn = (1.0 if np.nanmedian(nh) > 0 else -1.0) if np.sum(~np.isnan(nh)) >= MIN_FOOT_FRAMES and abs(np.nanmedian(nh)) >= FACE_MIN_TORSO else None
                lx, rx = ax["l"][a:b + 1], ax["r"][a:b + 1]
                ly, ry = ay["l"][a:b + 1], ay["r"][a:b + 1]
                lh = hy["l"][a:b + 1] if hy["l"] is not None else np.full(len(lx), np.nan)
                rh = hy["r"][a:b + 1] if hy["r"] is not None else np.full(len(lx), np.nan)
                # 내딛는 발은 내려가는 동안 움직이는 게 정상이라, 발이 땅에 놓인 '바닥 구간'(최저점 근처, 무릎각이 최저+15° 이내)만 본다
                kseg = knee[a:b + 1]
                wmask = np.zeros(len(kseg), bool)
                mi = int(m - a); lo_i = hi_i = mi
                while lo_i - 1 >= 0 and kseg[lo_i - 1] <= kseg[mi] + BOTTOM_DEG:
                    lo_i -= 1
                while hi_i + 1 < len(kseg) and kseg[hi_i + 1] <= kseg[mi] + BOTTOM_DEG:
                    hi_i += 1
                wmask[lo_i:hi_i + 1] = True
                okf = ~np.isnan(lx) & ~np.isnan(rx)
                ok = okf & wmask
                if ok.sum() >= MIN_FOOT_FRAMES:
                    r["checked"]["foot"] = True
                    l_is_hi = lx >= rx                                                       # 이 프레임에서 오른쪽(x 큰 쪽)에 있는 발이 왼발 이름인가
                    X = {"hi": np.where(l_is_hi, lx, rx), "lo": np.where(l_is_hi, rx, lx)}
                    Y = {"hi": np.where(l_is_hi, ly, ry), "lo": np.where(l_is_hi, ry, ly)}
                    Hh = {"hi": np.where(l_is_hi, lh, rh), "lo": np.where(l_is_hi, rh, lh)}
                    names = ["hi"] if dirn == 1.0 else ["lo"] if dirn == -1.0 else ["hi", "lo"]   # 방향을 모르면 두 발 모두 본다 (이때는 뒤꿈치 판정을 건너뜀)
                    for nm in names:
                        fx, fy = X[nm][ok], Y[nm][ok]
                        if (np.nanmax(fx) - np.nanmin(fx)) / tz >= FOOT_SLIDE_TORSO or (np.nanmax(fy) - np.nanmin(fy)) / tz >= FOOT_SLIDE_TORSO:
                            if "slide" not in r["foot"]:
                                r["foot"].append("slide")
                        if dirn is not None:
                            hh = _smooth(np.where(okf, Hh[nm], np.nan))
                            if np.sum(~np.isnan(hh[wmask])) >= MIN_FOOT_FRAMES and np.sum(~np.isnan(hh)) >= MIN_FOOT_FRAMES:
                                base = np.nanmedian(hh[:max(3, len(hh) // 6)])              # 회차 시작의 뒤꿈치 높이
                                if hy["l"] is not None and hy["r"] is not None and a >= 3:  # 가능하면 회차 전 서 있을 때의 높이를 기준으로 쓴다 (회차 시작은 이미 내려가는 중)
                                    sl = slice(max(0, a - RETURN_WINDOW), a)
                                    pre_hi = ax["l"][sl] >= ax["r"][sl]
                                    pre_h = _smooth(np.where(pre_hi == (nm == "hi"), hy["l"][sl], hy["r"][sl]))
                                    if np.sum(~np.isnan(pre_h)) >= 3:
                                        base = np.nanmedian(pre_h)
                                if (base - np.nanmin(hh[wmask])) / tz >= HEEL_LIFT_TORSO and "heel" not in r["foot"]:   # y 는 아래로 갈수록 커진다: 작아지면 뒤꿈치가 올라간 것
                                    r["foot"].append("heel")
                # 복귀: 회차 전(서 있을 때)과 후의 두 발 사이 간격 비교
                w = RETURN_WINDOW
                starts = sorted(x for x, _ in segments.values() if x > b)                     # 다음 회차가 시작되면 거기까지만 본다
                pre, post = slice(max(0, a - w), a), slice(b + 1, min(b + 1 + w, starts[0]) if starts else b + 1 + w)
                def gap(sl):
                    g = np.abs(ax["l"][sl] - ax["r"][sl])
                    g = g[~np.isnan(g)]
                    return float(np.median(g)) if len(g) >= 3 else None
                g0, g1 = gap(pre), gap(post)
                if g0 is not None and g1 is not None:
                    r["checked"]["ret"] = True
                    if abs(g1 - g0) / tz >= RETURN_STRIDE_TORSO:
                        r["ret"].append("foot")
        if r["checked"]["trunk"] and not r["checked"]["ret"]:
            r["checked"]["ret"] = True              # 몸통만으로도 복귀를 본다
        out[rep] = r
    return out


EVENT_TYPES = ("trunk_sway", "front_foot", "return")      # apply() 가 summary["events"] 에 넣는 종류 (coach.py 가 type 으로 구분한다)


def apply(summary: dict, df: pd.DataFrame, segments: dict, free: bool = True) -> dict:
    """몸통·앞발·복귀 감점을 안정성 점수에 넣는다 (stability_score 를 만들었을 때만).
    free=True(깊이를 강제하지 않는 운동)이면 깊이 판정 필드를 지우고 깊이 재현성 감점도 뺀다.
    free=False(깊이 목표를 쓰는 런지)이면 깊이 판정은 그대로 두고 아래 감점만 더한다.  segments: {회차: (시작 프레임, 끝 프레임)}"""
    if free:
        strip_depth(summary)
    info = analyze_reps(df, segments)
    ev = [e for e in summary.get("events") or [] if e.get("type") not in EVENT_TYPES]     # 다시 호출해도 중복되지 않게 이전에 만든 런지 이벤트는 지운다
    for s in summary.get("set_summary") or []:
        d = s.get("stability_detail")
        reps = [r.get("rep") for r in s.get("reps_detail") or []]
        got = {r: info[r] for r in reps if r in info}
        if not isinstance(d, dict):
            continue
        pen = d.setdefault("penalties", {})
        res = {}
        for key, w, name in (("trunk", W_TRUNK, "trunk_sway"), ("foot", W_FOOT, "front_foot"), ("ret", W_RETURN, "return")):
            checked = [r for r, v in got.items() if v["checked"][key]]
            flagged = [r for r in checked if got[r][key]]
            pen[name] = round(w * len(flagged) / len(checked), 1) if checked else None
            res[key] = (checked, flagged)
        d["trunk_sway_reps"], d["trunk_checked_reps"] = res["trunk"][1], len(res["trunk"][0])
        d["trunk_causes"] = {str(r): got[r]["trunk"] for r in res["trunk"][1]}
        d["front_foot_reps"], d["front_foot_checked_reps"] = res["foot"][1], len(res["foot"][0])
        d["front_foot_causes"] = {str(r): got[r]["foot"] for r in res["foot"][1]}
        d["return_reps"], d["return_checked_reps"] = res["ret"][1], len(res["ret"][0])
        strides = [v["stride"] for v in got.values() if v["stride"] is not None]
        for key, name, joint in (("trunk", "trunk_sway", "trunk"), ("foot", "front_foot", "foot"), ("ret", "return", "body")):
            for r in res[key][1]:                           # step5 의 tremor/pause 와 같은 형식: 코칭이 events 만 읽어도 회차별 문제를 알 수 있다
                ev.append(dict(set=s.get("set"), rep=r, type=name, joint=joint, cause=list(got[r][key])))
        d["stride_torso"] = round(float(np.mean(strides)), 2) if strides else None          # 보폭 ÷ 몸통 길이 (참고용, 판정하지 않음)
        score = s.get("stability_score")
        if isinstance(score, (int, float)):
            score = score - sum(pen.get(n) or 0.0 for n in ("trunk_sway", "front_foot", "return"))
            if free:
                score += pen.get("depth") or 0.0                 # free 면 깊이 재현성은 감점하지 않는다
            s["stability_score"] = round(float(np.clip(score, 0.0, 100.0)), 1)
        if free:
            pen["depth"] = None
    summary["events"] = ev
    return summary


def decision(summary: dict, pain_stop: bool) -> dict:
    """개인화 엔진 대신 쓰는 세트 결정: 목표를 바꾸지 않고 안정성만 알려 준다 (통증이 크면 중단)."""
    e = (summary.get("set_summary") or [{}])[0]
    score = e.get("stability_score")
    d = e.get("stability_detail") or {}
    if pain_stop:
        code, dec, msg = "pain_stop", "stop", "통증이 보고되어 오늘 운동은 여기서 멈추는 것을 권장합니다."
    elif d.get("trunk_sway_reps"):
        code, dec, msg = "trunk_sway", "free", "몸통이 흔들린 회차가 있어요. 상체를 세우고 천천히 내려갔다 올라오세요."
    elif isinstance(score, (int, float)) and score < 50:
        code, dec, msg = "low_stability", "free", "동작이 흔들렸어요. 속도를 줄이고 천천히 해 보세요."
    elif isinstance(score, (int, float)) and score >= 85:
        code, dec, msg = "stable", "free", "몸통과 무릎이 안정적이에요."
    else:
        code, dec, msg = "ok", "free", "깊이는 따로 정하지 않아요. 몸통을 세우고 무릎이 발끝 방향을 따르게 해 보세요."
    return dict(set=e.get("set"), decision=dec, code=code, flags=[], delta_rom=0.0, next_angle_range_deg=None,
                next_depth_deg=None, next_target_angle_deg=None, achievement_rate=None, message=msg)

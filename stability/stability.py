"""stability.py
FitCue 안정성 파트 - 사용자별 기준으로 세트마다 안정성 점수(0~100)를 계산한다.

위치:  step5 (세트 요약)  ->  [stability.py]  ->  개인화 모듈 (personalization/, Target ROM 자가조정)
       개인화 모듈은 세트 요약의 set_summary[].stability_score 를 그대로 받아 쓴다 (personalization 연동 노트 #4).
       이 모듈은 그 값을 '사용자별 기준'으로 다시 계산해 같은 자리에 넣은 세트 요약 JSON 을 만든다.
       -> 개인화 모듈 코드는 고칠 필요가 없다.

점수 의미 (연동 노트 #4 답변)
  - 범위 0~100, 높을수록 안정적. 기존 step5 와 같은 방향.
  - 계산할 수 없으면 null: 반복이 0회인 세트, pose_confidence 가 없는 세트.
    (pose_confidence 가 낮은 세트는 점수를 계산하되, 제외 여부는 개인화 모듈의 0.6 기준에 맡긴다)
  - step5 가 계산한 원래 점수는 stability_score_step5 에 남긴다.

점수 = 100 - 감점 (0~100 으로 자름)
  흔들림·멈춤 회차 비율 x 40      step5 events (tremor/pause). step5 의 가중치 40 유지
  협응 이탈 회차 비율   x 75      고관절-무릎 협응에서 벗어난 회차 (상체 과도 숙임 등). 부상 위험이 커서 가장 큼
  깊이 재현성 초과      x 15      세트 안 회차 최저각 표준편차가 '개인 한계'를 넘은 정도 (0~1)
  세트 떨림(jitter)     x 15      그 세트 프레임만으로 계산 (step5 는 세션 전체 값 하나 -> 연동 노트 #4 의 지적 해결)

  개인화 모듈 기준과의 관계 (personalization/params.py)
    정상 세트                         -> 90~100   ('안정성 높음' 85 이상)
    5회 중 1회 흔들림                 -> 약 92
    모든 회차 흔들림                  -> 약 60    ('보통', 바로 감소하지 않음)
    모든 회차 협응 이탈(굿모닝 스쿼트) -> 약 25    (severe_stability 30 미만 -> 즉시 감소)

사용자별 기준 (개인화)
  1) 고관절-무릎 협응 모델  θhip = k·θknee + b, |잔차| > 허용 오차 인 프레임이 회차의 20% 이상이면 협응 이탈
     - 초기값: Yao et al., Computers 2026, 15, 293 의 집단 적합값 k=0.9525, b=4.1593, 허용 오차 15° (3σ)
     - 사용자 본인의 정상 회차로 다시 적합해 집단값과 프레임 수로 가중 평균 (데이터가 쌓일수록 개인값 비중 증가)
  2) 깊이 재현성 한계  = 최근 세션들의 평균 + 2σ
  안전 원칙: 개인화는 '더 엄격해지는 쪽'만 허용한다.
     - 협응 허용 오차는 [6°, 15°]  (집단 기준 15° 보다 느슨해지지 않음)
     - 깊이 재현성 한계는 [3°, 8°] (기본값 8° 보다 느슨해지지 않음)
     - 협응 이탈·흔들림이 있었던 회차는 개인 기준 학습에 쓰지 않는다 (나쁜 자세를 정상으로 학습하지 않음)
  흔들림·멈춤 판정 규칙(step5)과 떨림 한계는 개인화하지 않는다 (측정·안전 기준이라 사람마다 바꾸지 않음).

※ 모든 상수는 초기 제안값이다. 실제 촬영 데이터로 조정할 것.
※ 각도는 모두 내각 (서 있으면 180°, 작을수록 깊게 앉음).
※ numpy 만 사용. fitcue-data/pose_utils.py 를 수정 없이 import 한다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

FITCUE_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fitcue-data")
if FITCUE_DATA_DIR not in sys.path:
    sys.path.insert(0, FITCUE_DATA_DIR)
import pose_utils as pu  # noqa: E402

PROFILE_VERSION = 1

# ---------------- 점수 가중치 ----------------
W_TREMOR_PAUSE = 40.0
W_COORDINATION = 75.0
W_DEPTH = 15.0
W_JITTER = 15.0
JITTER_FULL_PENALTY = 2.0      # step5 와 같은 값. 세트 떨림이 이 값(도) 이상이면 떨림 감점 최대

# ---------------- 깊이 재현성 (개인화) ----------------
DEFAULT_DEPTH_STD_LIMIT = 8.0  # 기본 한계(도)
DEPTH_STD_FLOOR = 3.0          # 개인 한계 하한 (측정 잡음 수준보다 엄격하게 하지 않음)
DEPTH_STD_K = 2.0
DEPTH_STD_MIN_SESSIONS = 3     # 이 수 이상 세션이 쌓여야 개인 한계 사용
HISTORY_KEEP = 10

# ---------------- 고관절-무릎 협응 (Yao et al. 2026, 개인화) ----------------
POP_SLOPE = 0.9525
POP_INTERCEPT = 4.1593
POP_TOL = 15.0                 # 집단 3σ 허용 오차. 개인 허용 오차는 이보다 넓어지지 않는다
TOL_FLOOR = 6.0
SLOPE_PLAUSIBLE = (0.6, 1.3)   # 개인 기울기가 이 범위 밖이면 데이터 이상으로 보고 개인값을 쓰지 않음
PRIOR_FRAMES = 300             # 집단값 가중치(가상 프레임 수)
MOTION_KNEE_MAX = 170.0        # 적합에는 움직이는 구간만 사용
COORD_FRAME_RATE = 0.2         # 회차 프레임 중 이 비율 이상이 허용 오차 밖이면 협응 이탈


# =====================================================================
# 사용자 안정성 프로필
# =====================================================================
def new_profile(user_id="user-001", exercise="squat"):
    return dict(version=PROFILE_VERSION, user_id=user_id, exercise=exercise,
                coordination=population_model(), depth_std_history=[], sessions=0)


def population_model():
    return dict(slope=POP_SLOPE, intercept=POP_INTERCEPT, tol=POP_TOL, n_frames=0,
                personal_weight=0.0, source="population")


# =====================================================================
# 협응 모델
# =====================================================================
def fit_coordination(knee, hip):
    """프레임별 무릎·고관절 각도 -> 선형 회귀 (slope, intercept, sigma, n_frames). 데이터 부족이면 None."""
    knee, hip = np.asarray(knee, float), np.asarray(hip, float)
    m = ~np.isnan(knee) & ~np.isnan(hip) & (knee < MOTION_KNEE_MAX)
    if m.sum() < 30 or np.ptp(knee[m]) < 20:
        return None
    k, b = np.polyfit(knee[m], hip[m], 1)
    resid = hip[m] - (k * knee[m] + b)
    return dict(slope=float(k), intercept=float(b), sigma=float(np.std(resid, ddof=1)), n_frames=int(m.sum()))


def blend_coordination(fit, prev):
    """개인 적합값을 이전 모델(처음엔 집단값)과 프레임 수로 가중 평균. 허용 오차는 [TOL_FLOOR, POP_TOL]."""
    if fit is None or not (SLOPE_PLAUSIBLE[0] <= fit["slope"] <= SLOPE_PLAUSIBLE[1]):
        out = dict(prev)
        out["rejected_fit"] = fit is not None
        return out
    base_w = max(prev.get("n_frames", 0), PRIOR_FRAMES)
    w = fit["n_frames"] / (fit["n_frames"] + base_w)
    tol = (1 - w) * prev["tol"] + w * 3 * fit["sigma"]
    n_total = prev.get("n_frames", 0) + fit["n_frames"]
    return dict(
        slope=round((1 - w) * prev["slope"] + w * fit["slope"], 4),
        intercept=round((1 - w) * prev["intercept"] + w * fit["intercept"], 3),
        tol=round(float(np.clip(tol, TOL_FLOOR, POP_TOL)), 2),
        n_frames=int(n_total),
        personal_weight=round(n_total / (n_total + PRIOR_FRAMES), 3),
        source="personal",
        rejected_fit=False,
    )


def coordination_bad(knee, hip, model):
    """한 회차 구간의 무릎·고관절 -> 협응 이탈 여부. 판단 불가(유효 프레임 부족)면 None."""
    knee, hip = np.asarray(knee, float), np.asarray(hip, float)
    m = ~np.isnan(knee) & ~np.isnan(hip)
    if m.sum() < 5:
        return None
    resid = np.abs(hip[m] - (model["slope"] * knee[m] + model["intercept"]))
    return bool((resid > model["tol"]).mean() >= COORD_FRAME_RATE)


# =====================================================================
# 깊이 재현성
# =====================================================================
def depth_std_limit(history):
    """개인 한계 = 평균 + K·σ, [DEPTH_STD_FLOOR, DEFAULT_DEPTH_STD_LIMIT] 안. 세션이 적으면 기본값."""
    v = [x for x in history if x is not None]
    if len(v) < DEPTH_STD_MIN_SESSIONS:
        return DEFAULT_DEPTH_STD_LIMIT
    lim = float(np.mean(v) + DEPTH_STD_K * np.std(v, ddof=1))
    return round(float(np.clip(lim, DEPTH_STD_FLOOR, DEFAULT_DEPTH_STD_LIMIT)), 2)


# =====================================================================
# 세트 점수
# =====================================================================
def set_jitter(knee_seg):
    """세트 구간 무릎각의 프레임 간 떨림 (step5 와 같은 방식: 중앙 이동 중앙값과의 차이 표준편차)."""
    s = np.asarray(knee_seg, float)
    s = s[~np.isnan(s)]
    if len(s) < pu.SMOOTH_WINDOW + 2:
        return None
    filled = np.asarray(s)
    pad = pu.SMOOTH_WINDOW // 2
    padded = np.pad(filled, pad, mode="edge")
    med = np.array([np.median(padded[i:i + pu.SMOOTH_WINDOW]) for i in range(len(filled))])
    return float(np.std(filled - med, ddof=1))


def score_set(n_reps, tremor_pause_reps, coord_reps, coord_checked, depth_std, depth_limit, jitter):
    """구성 요소 -> (점수, 감점 내역). 확인할 수 없는 요소는 감점 0 으로 두고 내역에 None 으로 남긴다."""
    tp_rate = len(tremor_pause_reps) / n_reps
    coord_rate = (len(coord_reps) / coord_checked) if coord_checked else None
    depth_excess = (min(1.0, max(0.0, (depth_std - depth_limit) / depth_limit))
                    if depth_std is not None else None)
    jit = min(1.0, jitter / JITTER_FULL_PENALTY) if jitter is not None else None
    pen = dict(
        tremor_pause=round(W_TREMOR_PAUSE * tp_rate, 1),
        coordination=round(W_COORDINATION * coord_rate, 1) if coord_rate is not None else None,
        depth=round(W_DEPTH * depth_excess, 1) if depth_excess is not None else None,
        jitter=round(W_JITTER * jit, 1) if jit is not None else None,
    )
    score = 100.0 - sum(v for v in pen.values() if v is not None)
    return round(float(np.clip(score, 0.0, 100.0)), 1), pen


# =====================================================================
# 세션 처리 (세트 요약 + 프레임별 각도 -> 점수 넣은 세트 요약, 갱신된 프로필)
# =====================================================================
def rep_segments(knee):
    """step5 와 같은 RepCounter 로 회차 구간 {rep: (start, end)} 을 구한다 (회차 번호가 step5 와 일치)."""
    rc = pu.RepCounter()
    return {r["rep"]: (r["start_frame"], r["end_frame"]) for r in (rc.update(k) for k in knee) if r}


def process_session(summary, profile, knee=None, hip=None):
    """반환: (점수를 넣은 세트 요약 dict, 갱신된 프로필 dict). 입력은 바꾸지 않는다."""
    out = json.loads(json.dumps(summary))
    prof = json.loads(json.dumps(profile))
    model = prof["coordination"]
    depth_limit = depth_std_limit(prof["depth_std_history"])

    have_frames = knee is not None and hip is not None
    if have_frames:
        knee, hip = np.asarray(knee, float), np.asarray(hip, float)
        segs = rep_segments(knee)
    else:
        segs = {}

    events = out.get("events", [])
    good_frames, session_depth_stds = [], []

    for s in out.get("set_summary", []):
        s["stability_score_step5"] = s.get("stability_score")
        detail = s.get("reps_detail") or []
        reps = [r["rep"] for r in detail]
        if not reps or s.get("pose_confidence") is None:
            s["stability_score"] = None
            s["stability_detail"] = dict(reason="no_reps" if not reps else "no_pose_confidence")
            continue

        tp = sorted({e["rep"] for e in events
                     if e.get("set") == s["set"] and e.get("type") in ("tremor", "pause") and e["rep"] in reps})

        coord, checked = [], 0
        for r in reps:
            if r not in segs:
                continue
            a, b = segs[r]
            bad = coordination_bad(knee[a:b + 1], hip[a:b + 1], model)
            if bad is None:
                continue
            checked += 1
            if bad:
                coord.append(r)
            elif r not in tp:
                good_frames.append((a, b))

        mins = [r["min_knee"] for r in detail]
        dstd = round(float(np.std(mins, ddof=1)), 2) if len(mins) >= 3 else None

        jit = None
        set_reps = [segs[r] for r in reps if r in segs]
        if set_reps:
            jit = set_jitter(knee[set_reps[0][0]:set_reps[-1][1] + 1])

        score, pen = score_set(len(reps), tp, coord, checked, dstd, depth_limit, jit)
        s["stability_score"] = score
        s["stability_detail"] = dict(
            tremor_pause_reps=tp,
            coordination_reps=coord,
            coordination_checked_reps=checked,
            depth_std=dstd,
            depth_std_limit=depth_limit,
            jitter_deg=round(jit, 2) if jit is not None else None,
            penalties=pen,
        )
        # 협응 이탈이 없는 세트만 개인 재현성 기준 학습에 사용
        if dstd is not None and not coord and len(tp) / len(reps) < 0.3:
            session_depth_stds.append(dstd)

    # ---- 프로필 갱신 (정상 회차만 학습) ----
    if have_frames and good_frames:
        idx = np.concatenate([np.arange(a, b + 1) for a, b in good_frames])
        prof["coordination"] = blend_coordination(fit_coordination(knee[idx], hip[idx]), model)
    if session_depth_stds:
        prof["depth_std_history"] = (prof["depth_std_history"] + [round(float(np.mean(session_depth_stds)), 2)])[-HISTORY_KEEP:]
    prof["sessions"] = prof.get("sessions", 0) + 1

    out["stability"] = dict(
        module="stability.py",
        score_definition="0~100, 높을수록 안정. 계산 불가(반복 0회, pose_confidence 없음)는 null",
        coordination_model_used=dict(slope=model["slope"], intercept=model["intercept"], tol=model["tol"],
                                     source=model.get("source")),
        depth_std_limit_used=depth_limit,
        angles_used=have_frames,
    )
    return out, prof


# =====================================================================
# CLI
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description="세트 요약 -> 사용자별 안정성 점수를 넣은 세트 요약")
    ap.add_argument("--summary", default="session_summary.json", help="step5 출력")
    ap.add_argument("--angles", help="step2 의 angles.csv (협응·세트 떨림 계산에 사용. 없으면 흔들림·재현성만)")
    ap.add_argument("--profile", default="stability_profile.json", help="사용자 안정성 프로필 (없으면 새로 만듦)")
    ap.add_argument("--out", default="session_summary_stability.json", help="점수를 넣은 세트 요약 (개인화 모듈 입력)")
    ap.add_argument("--user", default="user-001")
    a = ap.parse_args()

    summary = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    pp = Path(a.profile)
    profile = (json.loads(pp.read_text(encoding="utf-8")) if pp.exists()
               else new_profile(a.user, summary.get("exercise", "squat")))

    knee = hip = None
    if a.angles:
        import pandas as pd
        df = pd.read_csv(a.angles)
        knee, hip = df["knee"].to_numpy(float), df["hip"].to_numpy(float)

    out, profile = process_session(summary, profile, knee, hip)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pp.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")

    print("세트  step5점수 -> 개인화점수   흔들림·멈춤  협응이탈  재현성(한계)  떨림")
    for s in out["set_summary"]:
        d = s.get("stability_detail", {})
        if s["stability_score"] is None:
            print(f"{s['set']:>3}  {str(s['stability_score_step5']):>8} ->  null  ({d.get('reason')})")
            continue
        print(f"{s['set']:>3}  {str(s['stability_score_step5']):>8} -> {s['stability_score']:>6}   "
              f"{str(d['tremor_pause_reps']):>10}  {str(d['coordination_reps']):>8}  "
              f"{d['depth_std']}({d['depth_std_limit']})  {d['jitter_deg']}")
    c = profile["coordination"]
    print(f"\n협응 모델: hip = {c['slope']}·knee + {c['intercept']}, 허용 ±{c['tol']}° "
          f"(개인 비중 {c['personal_weight']:.0%})")
    print(f"저장: {a.out} (개인화 모듈 입력), {pp}")


if __name__ == "__main__":
    main()

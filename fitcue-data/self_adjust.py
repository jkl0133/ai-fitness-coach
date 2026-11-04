"""self_adjust.py
FitCue 자가조정(개인화) 모듈 - 사용자 수행 기록에 따라 목표 각도와 안정성 기준을 스스로 조정한다.

입력:  step5_session_summary.py 가 만든 session_summary.json
       (+ 선택) step2 의 angles.csv  -> 고관절-무릎 협응 모델에 사용
       (+ 선택) 이전까지의 user_profile.json (없으면 첫 세션 = 보정)
출력:  갱신된 user_profile.json
       - target.angle_range_deg : 다음 세션 목표 무릎 각도 범위 (step5 --target 에 그대로 넣는다)
       - coordination          : 사용자별 고관절-무릎 협응 모델 (상체 숙임 등 협응 이탈 감지)
       - history               : 세션 이력 (coach.py 의 context.json "history" 형식과 호환)

설계 원칙
  1) 개인 기준은 조정하되, 절대 안전 한계는 개인화로 풀리지 않는다.
     - 목표 범위는 항상 [ABS_TARGET_DEEPEST, ABS_TARGET_SHALLOWEST] 안
     - 협응 허용 오차는 집단 기준(POP_TOL)보다 넓어지지 않는다 (더 엄격해지는 것만 허용)
  2) 깊어지는 쪽은 천천히(연속 성공 필요), 얕아지는 쪽은 바로(위험 신호 1회) - 비대칭 히스테리시스
     단, 이미 목표 범위보다 안정적으로 더 깊게 앉고 있으면 연속 기록 없이 한 단계 따라잡는다 (목표가 능력에 뒤처지지 않게)
  3) 판단할 수 없는 세션(촬영 품질 낮음)은 조정에 쓰지 않는다
  4) numpy 만 사용 (pose_utils.py 와 같은 순수 계산 모듈) -> 테스트·앱 이식이 쉽다

근거 (자세한 내용은 SELF_ADJUST.md)
  - 첫 세션 보정: 개인별 가동 범위 보정을 반복 인정 기준으로 사용 (Hou et al., Sensors 2025, 25, 6239)
  - 협응 모델:    θhip = k·θknee + b, |잔차| ≤ 3σ(15°) 이면 협응 적격 (Yao et al., Computers 2026, 15, 293)
                  k=0.9525, b=4.1593 은 위 논문의 집단 적합값. 각도 정의(어깨-엉덩이-무릎 내각)가 우리와 같다.

※ 아래 상수는 모두 '초기 제안값'이다. 실제 촬영 데이터로 조정할 것.
※ 각도는 모두 내각(서 있으면 180°, 작을수록 깊게 앉음).
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

import pose_utils as pu

PROFILE_VERSION = 1

# ---------------- 목표 범위 ----------------
ABS_TARGET_DEEPEST = 90.0      # 목표 하한은 이보다 깊어지지 않는다 (패럴렐 스쿼트 수준)
ABS_TARGET_SHALLOWEST = 130.0  # 목표 상한은 이보다 얕아지지 않는다 (= pu.DOWN_TH, 이보다 얕으면 반복으로 안 셈)
TARGET_WIDTH = 10.0            # 목표 범위 폭 [hi - 10, hi]
STEP_DEG = 5.0                 # 한 번에 조정하는 폭

# ---------------- 조정 규칙 ----------------
PROGRESS_RATE = 0.8            # 목표 깊이 도달률이 이 이상이고
PROGRESS_STREAK = 2            # 안정적인 세션이 이만큼 연속되면 한 단계 깊게
CATCH_UP = True                # 회차 최저각 중앙값이 이미 목표 하한보다 깊으면(능력보다 목표가 얕음) 연속 기록 없이 바로 한 단계 깊게
UNSTABLE_REP_RATE = 0.3        # 흔들림·멈춤·협응 이탈 회차 비율이 이 이상이면 불안정 -> 한 단계 얕게
MIN_POSE_CONFIDENCE = 0.6      # coach.py 와 같은 값. 이보다 낮은 세트는 판단에서 제외
FATIGUE_DEG = 8.0              # coach.py 와 같은 값. 세트 뒤 2회 평균 최저각 - 앞 2회 >= 이 값이면 피로 패턴
PAIN_STOP_LEVEL = 4            # coach.py 와 같은 값. 통증 이 이상이면 한 단계 얕게, 그 아래라도 통증이 있으면 깊게 하지 않음

# ---------------- 개인 안정성 기준 (깊이 재현성) ----------------
DEFAULT_DEPTH_STD_LIMIT = 8.0  # 세트 안 회차별 최저 무릎각 표준편차 기본 한계(도)
DEPTH_STD_FLOOR = 3.0          # 개인 기준이 아무리 좋아도 이보다 엄격하게 하지는 않음 (측정 잡음 수준)
DEPTH_STD_K = 2.0              # 개인 한계 = 평균 + K x 표준편차 (단, 기본 한계보다 느슨해지지 않음)
DEPTH_STD_MIN_SESSIONS = 3     # 개인 기준은 이 수 이상의 세션이 쌓인 뒤부터 사용
HISTORY_KEEP = 10              # 보관할 최근 세션 수

# ---------------- 고관절-무릎 협응 (Yao et al. 2026) ----------------
POP_SLOPE = 0.9525
POP_INTERCEPT = 4.1593
POP_TOL = 15.0                 # 3σ 허용 오차(도). 개인 허용 오차는 이보다 넓어지지 않는다
TOL_FLOOR = 6.0                # 개인 허용 오차 하한 (측정 잡음으로 정상 동작을 오판하지 않도록)
SLOPE_PLAUSIBLE = (0.6, 1.3)   # 개인 기울기가 이 범위를 벗어나면 보정 데이터가 이상하다고 보고 집단값 사용
PRIOR_FRAMES = 300             # 집단값의 가중치(가상 프레임 수). 개인 프레임이 많아질수록 개인값 비중이 커진다
MOTION_KNEE_MAX = 170.0        # 협응 적합에는 움직이는 구간(무릎각 < 170°)만 사용 (서 있는 프레임 과다 방지)
COORD_FRAME_RATE = 0.2         # 한 회차에서 허용 오차를 넘는 프레임 비율이 이 이상이면 그 회차는 협응 이탈


# =====================================================================
# 유틸
# =====================================================================
def clamp_target(hi):
    """목표 상한 hi -> 절대 한계 안의 [lo, hi]."""
    hi = float(np.clip(hi, ABS_TARGET_DEEPEST + TARGET_WIDTH, ABS_TARGET_SHALLOWEST))
    return [round(hi - TARGET_WIDTH, 1), round(hi, 1)]


def usable_sets(summary):
    """pose_confidence 기준을 넘고 반복이 있는 세트만."""
    return [s for s in summary.get("set_summary", [])
            if (s.get("pose_confidence") or 0) >= MIN_POSE_CONFIDENCE and s.get("reps")]


def unstable_reps(summary, set_ids):
    """events 에서 흔들림·멈춤이 있었던 회차 번호 집합."""
    return {e["rep"] for e in summary.get("events", [])
            if e.get("set") in set_ids and e.get("type") in ("tremor", "pause")}


def fatigue_sets(sets):
    out = []
    for s in sets:
        d = [r["min_knee"] for r in s.get("reps_detail", [])]
        if len(d) >= 4 and (sum(d[-2:]) / 2) - (sum(d[:2]) / 2) >= FATIGUE_DEG:
            out.append(s["set"])
    return out


# =====================================================================
# 1) 첫 세션 보정
# =====================================================================
def calibrate(summary, exclude_reps=()):
    """첫 세션: 안정적인 회차(흔들림·멈춤·협응 이탈 없음)의 최저 무릎각 중앙값 = 현재 편하게 내려가는 깊이.
    그 값을 목표 상한으로 삼는다 (이만큼은 내려가야 성공). 반환: [lo, hi] 또는 None(판단 불가)."""
    sets = usable_sets(summary)
    bad = unstable_reps(summary, {s["set"] for s in sets}) | set(exclude_reps)
    mins = [r["min_knee"] for s in sets for r in s.get("reps_detail", []) if r["rep"] not in bad]
    if len(mins) < 3:          # 안정적인 회차가 너무 적으면 보정하지 않음
        return None
    return clamp_target(float(np.median(mins)))


# =====================================================================
# 2) 고관절-무릎 협응 모델
# =====================================================================
def fit_coordination(knee, hip):
    """프레임별 무릎·고관절 각도 -> 개인 선형 회귀 θhip = k·θknee + b 와 잔차 표준편차.
    결측·서 있는 프레임 제외. 프레임이 부족하면 None."""
    knee, hip = np.asarray(knee, float), np.asarray(hip, float)
    m = ~np.isnan(knee) & ~np.isnan(hip) & (knee < MOTION_KNEE_MAX)
    if m.sum() < 30 or np.ptp(knee[m]) < 20:     # 움직임 범위가 너무 좁으면 기울기를 믿을 수 없음
        return None
    k, b = np.polyfit(knee[m], hip[m], 1)
    resid = hip[m] - (k * knee[m] + b)
    return dict(slope=float(k), intercept=float(b), sigma=float(np.std(resid, ddof=1)), n_frames=int(m.sum()))


def blend_coordination(personal, prev=None):
    """개인 적합값을 집단값(또는 이전 개인 모델)과 프레임 수로 가중 평균.
    - 기울기가 비현실적이면 개인값을 버리고 집단값 사용
    - 허용 오차(3σ)는 [TOL_FLOOR, POP_TOL] 로 제한 -> 개인화로 기준이 느슨해지지 않음"""
    base = prev or dict(slope=POP_SLOPE, intercept=POP_INTERCEPT, tol=POP_TOL, n_frames=0)
    base_w = max(base.get("n_frames", 0), PRIOR_FRAMES)
    if personal is None or not (SLOPE_PLAUSIBLE[0] <= personal["slope"] <= SLOPE_PLAUSIBLE[1]):
        out = dict(base)
        out["source"] = base.get("source", "population")
        out["rejected_fit"] = personal is not None
        return out
    w = personal["n_frames"] / (personal["n_frames"] + base_w)
    tol_personal = 3 * personal["sigma"]
    tol = (1 - w) * base["tol"] + w * tol_personal
    return dict(
        slope=round((1 - w) * base["slope"] + w * personal["slope"], 4),
        intercept=round((1 - w) * base["intercept"] + w * personal["intercept"], 3),
        tol=round(float(np.clip(tol, TOL_FLOOR, POP_TOL)), 2),
        n_frames=int(base.get("n_frames", 0) + personal["n_frames"]),
        personal_weight=round(w, 3),
        source="blended",
        rejected_fit=False,
    )


def coordination_violations(knee, hip, model, rep_segments):
    """회차별로 |θhip - 예측| > tol 인 프레임 비율을 계산해 COORD_FRAME_RATE 이상인 회차 번호 반환."""
    knee, hip = np.asarray(knee, float), np.asarray(hip, float)
    out = []
    for rep, s, e in rep_segments:
        k, h = knee[s:e + 1], hip[s:e + 1]
        m = ~np.isnan(k) & ~np.isnan(h)
        if m.sum() < 5:
            continue
        resid = np.abs(h[m] - (model["slope"] * k[m] + model["intercept"]))
        if (resid > model["tol"]).mean() >= COORD_FRAME_RATE:
            out.append(rep)
    return out


def rep_segments_from_knee(knee):
    """step5 와 같은 RepCounter 로 회차 구간 [(rep, start, end), ...] 을 다시 구한다."""
    rc = pu.RepCounter()
    return [(r["rep"], r["start_frame"], r["end_frame"]) for r in (rc.update(k) for k in knee) if r]


# =====================================================================
# 3) 개인 안정성 기준 (깊이 재현성)
# =====================================================================
def depth_std(sets):
    """세트별 회차 최저 무릎각 표준편차의 평균 (세트 안 재현성). 계산 불가면 None."""
    stds = [float(np.std([r["min_knee"] for r in s["reps_detail"]], ddof=1))
            for s in sets if len(s.get("reps_detail", [])) >= 3]
    return round(float(np.mean(stds)), 2) if stds else None


def depth_std_limit(history_values):
    """개인 한계 = 평균 + K·σ. 단 [DEPTH_STD_FLOOR, DEFAULT_DEPTH_STD_LIMIT] 안 (느슨해지지 않음)."""
    v = [x for x in history_values if x is not None]
    if len(v) < DEPTH_STD_MIN_SESSIONS:
        return DEFAULT_DEPTH_STD_LIMIT
    lim = float(np.mean(v) + DEPTH_STD_K * np.std(v, ddof=1))
    return round(float(np.clip(lim, DEPTH_STD_FLOOR, DEFAULT_DEPTH_STD_LIMIT)), 2)


# =====================================================================
# 4) 세션 평가 + 다음 목표 결정
# =====================================================================
def evaluate_session(summary, target, coord_bad_reps=(), depth_limit=DEFAULT_DEPTH_STD_LIMIT):
    """세션 1개를 현재 목표 기준으로 평가. 판단 불가면 None."""
    sets = usable_sets(summary)
    if not sets:
        return None
    lo, hi = target
    reps = [r for s in sets for r in s.get("reps_detail", [])]
    if not reps:
        return None
    mins = [r["min_knee"] for r in reps]
    set_ids = {s["set"] for s in sets}
    bad = unstable_reps(summary, set_ids) | set(coord_bad_reps)
    bad &= {r["rep"] for r in reps}
    dstd = depth_std(sets)
    return dict(
        total_reps=len(reps),
        reached_rate=round(sum(m <= hi for m in mins) / len(mins), 2),   # 목표 깊이(상한)까지 내려간 비율
        in_range_rate=round(sum(lo <= m <= hi for m in mins) / len(mins), 2),
        knee_min_avg_deg=round(float(np.mean(mins)), 1),
        knee_min_median_deg=round(float(np.median(mins)), 1),
        unstable_rep_rate=round(len(bad) / len(reps), 2),
        unstable_reps=sorted(bad),
        coordination_reps=sorted(set(coord_bad_reps) & {r["rep"] for r in reps}),
        fatigue_sets=fatigue_sets(sets),
        depth_std=dstd,
        depth_std_limit=depth_limit,
        inconsistent=dstd is not None and dstd > depth_limit,
    )


def decide(ev, target, streak, pain_level=0):
    """평가 결과 -> (새 목표, 새 streak, 결정, 이유). 얕게는 즉시, 깊게는 연속 성공 후 (비대칭)."""
    lo, hi = target
    if pain_level >= PAIN_STOP_LEVEL:
        return clamp_target(hi + STEP_DEG), 0, "shallower", f"통증 {pain_level}/10 보고"
    unstable = (ev["unstable_rep_rate"] >= UNSTABLE_REP_RATE or ev["fatigue_sets"] or ev["inconsistent"])
    if unstable:
        why = []
        if ev["unstable_rep_rate"] >= UNSTABLE_REP_RATE:
            why.append(f"흔들림·멈춤·협응 이탈 회차 비율 {ev['unstable_rep_rate']:.0%}")
        if ev["fatigue_sets"]:
            why.append(f"피로 패턴 세트 {ev['fatigue_sets']}")
        if ev["inconsistent"]:
            why.append(f"깊이 재현성 {ev['depth_std']}° > 개인 한계 {ev['depth_std_limit']}°")
        return clamp_target(hi + STEP_DEG), 0, "shallower", ", ".join(why)
    if pain_level > 0:
        return [lo, hi], 0, "hold", f"경미한 통증 {pain_level}/10 - 깊이를 늘리지 않음"
    if ev["reached_rate"] >= PROGRESS_RATE:
        streak += 1
        if CATCH_UP and ev["knee_min_median_deg"] <= lo:
            new = clamp_target(hi - STEP_DEG)
            if new != [lo, hi]:
                return new, 0, "deeper", (f"따라잡기: 회차 최저각 중앙값 {ev['knee_min_median_deg']}°가 "
                                          f"목표 하한 {lo}°보다 깊음 (안정적, 도달률 {ev['reached_rate']:.0%})")
        if streak >= PROGRESS_STREAK:
            new = clamp_target(hi - STEP_DEG)
            if new == [lo, hi]:
                return new, streak, "hold", "목표가 이미 최대 깊이 한계"
            return new, 0, "deeper", f"안정적 성공 {streak}세션 연속 (도달률 {ev['reached_rate']:.0%})"
        return [lo, hi], streak, "hold", f"안정적 성공 {streak}/{PROGRESS_STREAK}세션"
    return [lo, hi], 0, "hold", f"목표 깊이 도달률 {ev['reached_rate']:.0%} (< {PROGRESS_RATE:.0%})"


# =====================================================================
# 5) 프로필 갱신 (전체 흐름)
# =====================================================================
def new_profile(user_id="user-001", exercise="squat"):
    return dict(version=PROFILE_VERSION, user_id=user_id, exercise=exercise,
                target=None, streak=0, coordination=None, history=[])


def update_profile(profile, summary, knee=None, hip=None, pain_level=0, session_date=None):
    """세션 1개를 반영해 profile 을 갱신(새 dict 반환). knee/hip 은 angles.csv 의 프레임별 값(선택)."""
    p = json.loads(json.dumps(profile))          # 깊은 복사
    sid = summary.get("session_id")
    rec = dict(session_id=sid, date=session_date or date.today().isoformat())

    # (a) 협응 모델 갱신 + 이번 세션 협응 이탈 회차
    coord_bad = []
    if knee is not None and hip is not None:
        model = p["coordination"] or blend_coordination(None)
        coord_bad = coordination_violations(knee, hip, model, rep_segments_from_knee(knee))
        # 협응 이탈이 많은 세션은 '나쁜 자세'를 학습하지 않도록 모델 갱신에서 제외
        good = set(r for r, _, _ in rep_segments_from_knee(knee)) - set(coord_bad)
        if good and len(coord_bad) / max(1, len(good) + len(coord_bad)) < UNSTABLE_REP_RATE:
            p["coordination"] = blend_coordination(fit_coordination(knee, hip), p["coordination"])
        elif p["coordination"] is None:
            p["coordination"] = model

    # (b) 첫 세션: 보정
    if p["target"] is None:
        t = calibrate(summary, coord_bad)
        if t is None:
            rec.update(decision="none", reason="보정 불가 - 안정적인 회차 3회 미만 또는 촬영 품질 낮음")
        else:
            p["target"] = dict(joint="knee", angle_range_deg=t)
            rec.update(decision="calibrated", reason="첫 세션 보정: 안정적 회차 최저 무릎각 중앙값", target_next=t)
        ev = evaluate_session(summary, t, coord_bad) if t else None
        if ev:
            rec.update(in_range_rate=ev["in_range_rate"], knee_min_avg_deg=ev["knee_min_avg_deg"],
                       depth_std=ev["depth_std"])
        p["history"] = (p["history"] + [rec])[-HISTORY_KEEP:]
        return p

    # (c) 이후 세션: 평가 -> 조정
    target = p["target"]["angle_range_deg"]
    limit = depth_std_limit([h.get("depth_std") for h in p["history"]])
    ev = evaluate_session(summary, target, coord_bad, limit)
    if ev is None:
        rec.update(decision="skip", reason="판단 가능한 세트 없음 (pose_confidence 낮음) - 조정하지 않음",
                   target_used=target)
    else:
        new_t, p["streak"], decision, reason = decide(ev, target, p["streak"], pain_level)
        p["target"]["angle_range_deg"] = new_t
        rec.update(target_used=target, target_next=new_t, decision=decision, reason=reason,
                   reached_rate=ev["reached_rate"], in_range_rate=ev["in_range_rate"],
                   knee_min_avg_deg=ev["knee_min_avg_deg"], depth_std=ev["depth_std"],
                   unstable_reps=ev["unstable_reps"], coordination_reps=ev["coordination_reps"])
    p["history"] = (p["history"] + [rec])[-HISTORY_KEEP:]
    return p


def to_coach_history(profile):
    """coach.py context.json 의 history 형식 [{date, in_range_rate, knee_min_avg_deg}] 로 변환."""
    return [dict(date=h["date"], in_range_rate=h["in_range_rate"], knee_min_avg_deg=h["knee_min_avg_deg"])
            for h in profile["history"] if "in_range_rate" in h]


# =====================================================================
# CLI
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description="세션 요약 -> 사용자 프로필 갱신 (다음 세션 목표 각도)")
    ap.add_argument("--summary", default="session_summary.json")
    ap.add_argument("--profile", default="user_profile.json", help="없으면 새로 만든다 (첫 세션 = 보정)")
    ap.add_argument("--angles", help="step2 의 angles.csv (고관절-무릎 협응 모델에 사용, 선택)")
    ap.add_argument("--pain", type=int, default=0, help="통증 0~10 (선택)")
    ap.add_argument("--user", default="user-001")
    ap.add_argument("--date", help="세션 날짜 YYYY-MM-DD (기본: 오늘)")
    a = ap.parse_args()

    summary = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    pp = Path(a.profile)
    profile = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else new_profile(a.user, summary.get("exercise", "squat"))

    knee = hip = None
    if a.angles:
        import pandas as pd
        df = pd.read_csv(a.angles)
        knee, hip = df["knee"].to_numpy(float), df["hip"].to_numpy(float)

    profile = update_profile(profile, summary, knee, hip, a.pain, a.date)
    pp.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")

    last = profile["history"][-1]
    print(f"[{last['decision']}] {last['reason']}")
    if profile["target"]:
        lo, hi = profile["target"]["angle_range_deg"]
        print(f"다음 세션 목표 무릎 각도: {lo}° ~ {hi}°")
        print(f"  -> python step5_session_summary.py --target {lo:g} {hi:g}")
    if profile["coordination"]:
        c = profile["coordination"]
        print(f"협응 모델: hip = {c['slope']}·knee + {c['intercept']}, 허용 ±{c['tol']}° ({c['source']})")
    print(f"저장: {pp}")


if __name__ == "__main__":
    main()

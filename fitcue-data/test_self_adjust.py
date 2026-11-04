"""test_self_adjust.py
self_adjust.py 의 자가조정 규칙이 의도대로 동작하는지 확인하는 테스트.
실행: python test_self_adjust.py   (pytest 없이도 동작)

핵심 검증 항목
  - 첫 세션 보정이 안정적인 회차만으로 목표를 정한다
  - 안정적으로 계속 성공하면 목표가 깊어지고, 위험 신호가 있으면 바로 얕아진다
  - 목표는 절대 안전 한계를 넘지 않는다
  - 흔들리는 사람에게 기준이 '느슨해지지' 않는다 (협응 허용 오차, 깊이 재현성 한계)
  - 굿모닝 스쿼트(상체 과도 숙임)를 협응 이탈로 잡는다
"""
import numpy as np

import self_adjust as sa


# ---------------- 가짜 데이터 생성 ----------------
def make_summary(mins, sid="s", tremor=(), pause=(), conf=0.85, reps_per_set=5):
    """회차별 최저 무릎각 목록 -> step5 형식의 session_summary dict."""
    sets, events = [], []
    for i in range(0, len(mins), reps_per_set):
        si = i // reps_per_set + 1
        detail = [dict(rep=i + j + 1, min_knee=float(m)) for j, m in enumerate(mins[i:i + reps_per_set])]
        sets.append(dict(set=si, reps=len(detail), pose_confidence=conf, reps_detail=detail))
        for d in detail:
            if d["rep"] in tremor:
                events.append(dict(set=si, rep=d["rep"], type="tremor", joint="knee"))
            if d["rep"] in pause:
                events.append(dict(set=si, rep=d["rep"], type="pause", joint="knee", duration_s=1.2))
    return dict(session_id=sid, exercise="squat", set_summary=sets, events=events)


def make_frames(depths, hip_fn, noise=1.0, seed=0):
    """회차별 최저 무릎각 -> 프레임별 (knee, hip). hip_fn(knee) 로 고관절 각도 결정."""
    rng = np.random.default_rng(seed)
    knee = []
    for d in depths:
        knee += [175.0] * 15 + list(175 - (175 - d) * np.sin(np.linspace(0, np.pi, 60)))
    knee = np.array(knee + [175.0] * 15)
    hip = hip_fn(knee) + rng.normal(0, noise, len(knee))
    return knee + rng.normal(0, 0.3, len(knee)), hip


def normal_hip(k):            # Yao 논문의 집단 협응 관계
    return sa.POP_SLOPE * k + sa.POP_INTERCEPT


def goodmorning_hip(k):       # 무릎은 덜 굽히는데 고관절은 크게 접힘(상체 숙임). 무릎 110°일 때 고관절 약 57°
    return normal_hip(k) - 0.8 * (175 - k)


def steady(hi, n=10, spread=2.0, seed=0):
    """목표 상한 hi 보다 조금 깊게, 안정적으로 내려가는 회차들."""
    rng = np.random.default_rng(seed)
    return list(np.round(hi - 3 + rng.uniform(-spread, spread, n), 1))


# ---------------- 테스트 ----------------
def test_clamp_target_limits():
    assert sa.clamp_target(200) == [120.0, 130.0]
    assert sa.clamp_target(50) == [90.0, 100.0]
    assert sa.clamp_target(115) == [105.0, 115.0]


def test_calibrate_uses_stable_reps_only():
    mins = [110, 112, 111, 109, 140, 113, 95, 110, 111, 112]
    s = make_summary(mins, tremor=(7,), pause=(5,))      # 7회차(95°)는 흔들림, 5회차는 멈춤 -> 제외
    t = sa.calibrate(s)
    assert t == [101.0, 111.0], t


def test_calibrate_needs_enough_reps():
    assert sa.calibrate(make_summary([110, 112])) is None
    assert sa.calibrate(make_summary([110] * 10, conf=0.3)) is None       # 촬영 품질 낮음


def test_progression_needs_streak():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(115), "s1"))
    assert p["history"][-1]["decision"] == "calibrated"
    hi0 = p["target"]["angle_range_deg"][1]
    p = sa.update_profile(p, make_summary(steady(hi0, seed=1), "s2"))
    assert p["target"]["angle_range_deg"][1] == hi0 and p["history"][-1]["decision"] == "hold"
    p = sa.update_profile(p, make_summary(steady(hi0, seed=2), "s3"))
    assert p["history"][-1]["decision"] == "deeper"
    assert p["target"]["angle_range_deg"][1] == round(hi0 - sa.STEP_DEG, 1)


def test_catch_up_when_target_lags_behind():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(115), "s1"))
    lo, hi = p["target"]["angle_range_deg"]
    p = sa.update_profile(p, make_summary(steady(lo - 2, seed=7), "s2"))     # 목표 범위보다 안정적으로 더 깊게
    assert p["history"][-1]["decision"] == "deeper", p["history"][-1]
    assert p["target"]["angle_range_deg"][1] == round(hi - sa.STEP_DEG, 1)
    p = sa.update_profile(p, make_summary(steady(lo - 2, seed=8), "s3", tremor=(1, 2, 3, 4)))
    assert p["history"][-1]["decision"] == "shallower"                       # 흔들리면 따라잡기보다 완화가 우선


def test_unstable_session_goes_shallower_immediately():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(110), "s1"))
    hi0 = p["target"]["angle_range_deg"][1]
    p = sa.update_profile(p, make_summary(steady(hi0, seed=3), "s2", tremor=(1, 2, 3, 4)))
    assert p["history"][-1]["decision"] == "shallower"
    assert p["target"]["angle_range_deg"][1] == round(hi0 + sa.STEP_DEG, 1)
    assert p["streak"] == 0


def test_fatigue_pattern_goes_shallower():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(110), "s1"))
    hi0 = p["target"]["angle_range_deg"][1]
    tired = [hi0 - 6, hi0 - 5, hi0 - 3, hi0 + 4, hi0 + 6] * 2      # 세트 후반으로 갈수록 얕아짐
    p = sa.update_profile(p, make_summary(tired, "s2"))
    assert p["history"][-1]["decision"] == "shallower", p["history"][-1]


def test_pain_blocks_progression():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(110), "s1"))
    hi0 = p["target"]["angle_range_deg"][1]
    for i in range(4):                                              # 계속 잘해도 경미한 통증이면 깊어지지 않음
        p = sa.update_profile(p, make_summary(steady(hi0, seed=10 + i), f"s{i}"), pain_level=2)
    assert p["target"]["angle_range_deg"][1] == hi0
    p = sa.update_profile(p, make_summary(steady(hi0, seed=20), "sp"), pain_level=5)
    assert p["history"][-1]["decision"] == "shallower"


def test_low_confidence_session_is_skipped():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(110), "s1"))
    before = dict(p["target"]), p["streak"]
    p = sa.update_profile(p, make_summary(steady(100), "s2", conf=0.4))
    assert p["history"][-1]["decision"] == "skip"
    assert (dict(p["target"]), p["streak"]) == before


def test_target_never_exceeds_absolute_limits():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(95), "s1"))
    for i in range(20):                                             # 아무리 잘해도 90° 아래로 안 감
        hi = p["target"]["angle_range_deg"][1]
        p = sa.update_profile(p, make_summary(steady(hi, seed=i), f"d{i}"))
    assert p["target"]["angle_range_deg"][0] >= sa.ABS_TARGET_DEEPEST
    for i in range(20):                                             # 계속 불안정해도 130° 위로 안 감
        p = sa.update_profile(p, make_summary([128] * 10, f"u{i}", tremor=range(1, 11)))
    assert p["target"]["angle_range_deg"][1] <= sa.ABS_TARGET_SHALLOWEST


def test_depth_std_limit_never_looser_than_default():
    assert sa.depth_std_limit([1.0, 1.2]) == sa.DEFAULT_DEPTH_STD_LIMIT          # 세션 부족 -> 기본값
    assert sa.depth_std_limit([20, 25, 30, 22]) == sa.DEFAULT_DEPTH_STD_LIMIT    # 원래 들쭉날쭉해도 기본값까지만
    assert sa.depth_std_limit([1.0, 1.1, 0.9, 1.0]) == sa.DEPTH_STD_FLOOR        # 매우 일정한 사람은 더 엄격(하한까지)
    lim = sa.depth_std_limit([3.0, 4.0, 3.5])
    assert sa.DEPTH_STD_FLOOR <= lim <= sa.DEFAULT_DEPTH_STD_LIMIT


def test_coordination_fit_recovers_relation():
    knee, hip = make_frames([100] * 5, normal_hip)
    fit = sa.fit_coordination(knee, hip)
    assert abs(fit["slope"] - sa.POP_SLOPE) < 0.05, fit
    assert fit["sigma"] < 2.0


def test_coordination_tolerance_never_looser_than_population():
    knee, hip = make_frames([100] * 10, normal_hip, noise=12.0)     # 잡음이 아주 큰 사람
    m = sa.blend_coordination(sa.fit_coordination(knee, hip))
    assert m["tol"] <= sa.POP_TOL
    knee, hip = make_frames([100] * 10, normal_hip, noise=0.5)      # 매우 일정한 사람 -> 더 엄격, 하한 유지
    m = sa.blend_coordination(sa.fit_coordination(knee, hip))
    assert sa.TOL_FLOOR <= m["tol"] < sa.POP_TOL


def test_implausible_fit_falls_back_to_population():
    knee, hip = make_frames([100] * 5, lambda k: 0.1 * k + 150)    # 고관절이 거의 안 움직임 (비현실적)
    m = sa.blend_coordination(sa.fit_coordination(knee, hip))
    assert m["slope"] == sa.POP_SLOPE and m["rejected_fit"] is True


def test_goodmorning_squat_detected():
    model = sa.blend_coordination(None)
    knee, hip = make_frames([110] * 5, goodmorning_hip)
    bad = sa.coordination_violations(knee, hip, model, sa.rep_segments_from_knee(knee))
    assert len(bad) == 5, bad
    knee, hip = make_frames([110] * 5, normal_hip)
    assert sa.coordination_violations(knee, hip, model, sa.rep_segments_from_knee(knee)) == []


def test_goodmorning_session_does_not_update_model():
    knee, hip = make_frames([105] * 10, normal_hip)
    p = sa.update_profile(sa.new_profile(), make_summary([105] * 10, "s1"), knee, hip)
    m1 = dict(p["coordination"])
    knee, hip = make_frames([105] * 10, goodmorning_hip, seed=5)
    p = sa.update_profile(p, make_summary([105] * 10, "s2"), knee, hip)
    assert p["coordination"]["slope"] == m1["slope"]                # 나쁜 자세는 학습하지 않음
    assert p["history"][-1]["decision"] == "shallower"              # 그리고 협응 이탈로 목표 완화


def test_coach_history_format():
    p = sa.update_profile(sa.new_profile(), make_summary(steady(110), "s1"), session_date="2026-11-01")
    p = sa.update_profile(p, make_summary(steady(110, seed=4), "s2"), session_date="2026-11-03")
    h = sa.to_coach_history(p)
    assert len(h) == 2 and set(h[0]) == {"date", "in_range_rate", "knee_min_avg_deg"}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("통과:", t.__name__)
    print(f"\n{len(tests)}개 테스트 모두 통과")

"""test_autoreg.py
autoreg.py 개인화 모듈 테스트. 앱으로 이식한 코드도 같은 입력에 같은 결과가 나와야 한다.
실행: python test_autoreg.py   (pytest 없이도 동작)
"""
import json
import math
import os
import tempfile

import autoreg as ar


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# 조사 문서 10~11장 예시(달성률 0.85 -> 보통 0.3/높음 0.7, 안정성 78 -> 보통 0.6/높음 0.4)를
# 재현하는 원래 소속함수 꼭짓점. 기본값은 보수적으로 바꿨지만 문서 예시 재현은 계속 확인한다.
DOC_EXAMPLE_PARAMS = ar.make_params(
    mf_achievement=dict(
        low=(0.0, 0.0, 0.60, 0.75),
        mid=(0.60, 0.75, 0.78, 0.88),
        high=(0.78, 0.88, 1.0, 1.0),
    ),
    mf_stability=dict(
        low=(0.0, 0.0, 40.0, 60.0),
        mid=(40.0, 60.0, 70.0, 90.0),
        high=(70.0, 90.0, 100.0, 100.0),
    ),
)


# ======================================================================
# 파라미터
# ======================================================================

def test_params():

    p = ar.make_params(trend_deadband=0.5)

    assert p["trend_deadband"] == 0.5
    assert ar.DEFAULT_PARAMS["trend_deadband"] == 0.1                            # 원본은 그대로

    p["mf_stability"]["low"] = (0, 0, 0, 0)
    assert ar.DEFAULT_PARAMS["mf_stability"]["low"] == (0.0, 0.0, 30.0, 50.0)    # 중첩 값도 복사

    assert raises(KeyError, ar.make_params, max_delta=5.0)                       # 오타 방지


def test_params_consistency():

    p = ar.DEFAULT_PARAMS

    assert 0 < p["abs_min_rom"] <= p["default_target_rom"] <= p["abs_max_rom"] < ar.STANDING_KNEE_DEG

    assert p["severe_stability"] < p["rule_stability_low"]
    assert p["progress_streak"] >= 1 and p["regress_streak"] >= 1
    assert 0 <= p["trend_deadband"] < p["out_small_increase"]

    assert p["rule_achievement_low"] < p["rule_achievement_high"]
    assert p["rule_stability_low"] < p["rule_stability_high"]

    assert p["out_decrease"] < p["out_small_decrease"] < p["out_maintain"] < p["out_small_increase"]

    for mf in (p["mf_achievement"], p["mf_stability"]):
        for a, b, c, d in mf.values():
            assert a <= b <= c <= d


# ======================================================================
# 입력: SetResult
# ======================================================================

def test_set_result_valid():

    s = ar.SetResult(target_rom_used=60, rep_min_knee_deg=[110, 112.5, None, float("nan")],
                     stability_score=78, pose_confidence=0.9, pain_level=0)

    assert s.target_rom_used == 60.0
    assert s.rep_min_knee_deg[:2] == [110.0, 112.5]

    assert all(math.isnan(v) for v in s.rep_min_knee_deg[2:])       # 결측 반복은 NaN 으로 보존
    assert len(s.rep_min_knee_deg) == 4


def test_set_result_missing_values():

    s = ar.SetResult(target_rom_used=60)

    assert s.rep_min_knee_deg is None                                # 임의로 만들지 않음
    assert s.stability_score is None
    assert s.pose_confidence is None
    assert s.pain_level is None

    s = ar.SetResult(target_rom_used=60, stability_score=float("nan"))
    assert s.stability_score is None                                 # NaN 은 결측으로


def test_set_result_invalid():

    assert raises(ValueError, ar.SetResult, target_rom_used=0)
    assert raises(ValueError, ar.SetResult, target_rom_used=-5)
    assert raises(ValueError, ar.SetResult, target_rom_used=float("nan"))

    assert raises(ValueError, ar.SetResult, target_rom_used=60, stability_score=101)
    assert raises(ValueError, ar.SetResult, target_rom_used=60, pose_confidence=1.2)

    assert raises(ValueError, ar.SetResult, target_rom_used=60, pain_level=3)
    assert raises(ValueError, ar.SetResult, target_rom_used=60, pain_level=True)

    assert raises(ValueError, ar.SetResult, target_rom_used=60, rep_min_knee_deg=[190])
    assert raises(ValueError, ar.SetResult, target_rom_used=60, rep_min_knee_deg="110")


# ======================================================================
# 상태: PersonalState
# ======================================================================

def _state():
    return ar.PersonalState(exercise="squat", current_target_rom=60, target_cap_rom=75,
                            observed_max_rom=78, stable_rom=65, calibrated=True)


def test_state_invalid():

    assert raises(ValueError, ar.PersonalState, exercise="", current_target_rom=60, target_cap_rom=70)
    assert raises(ValueError, ar.PersonalState, exercise="squat", current_target_rom=80, target_cap_rom=70)
    assert raises(ValueError, ar.PersonalState, exercise="squat", current_target_rom=0, target_cap_rom=70)

    assert raises(ValueError, ar.PersonalState, exercise="squat", current_target_rom=60,
                  target_cap_rom=70, version=99)


def test_state_history_limit():

    st = _state()

    for i in range(8):
        st.add_history({"set": i}, history_size=5)

    assert [h["set"] for h in st.history] == [3, 4, 5, 6, 7]


def test_state_round_trip():

    st = _state()
    st.add_history({"set": 1, "decision": ar.MAINTAIN}, history_size=ar.DEFAULT_PARAMS["history_size"])

    again = ar.PersonalState.from_dict(st.to_dict())
    assert again == st

    path = os.path.join(tempfile.mkdtemp(), "state.json")
    st.save(path)
    assert ar.PersonalState.load(path) == st


# ======================================================================
# 출력: Decision
# ======================================================================

def test_decision():

    d = ar.Decision(decision=ar.PROGRESS, delta_rom=0.8, next_target_rom=60.8,
                    next_target_angle_deg=119.2, next_angle_range_deg=(114.2, 124.2),
                    reason={"code": "fuzzy"})

    assert d.to_dict()["next_angle_range_deg"] == [114.2, 124.2]

    kw = dict(delta_rom=0, next_target_rom=60, next_target_angle_deg=120, next_angle_range_deg=[115, 125])

    assert raises(ValueError, ar.Decision, decision="jump", reason={"code": "x"}, **kw)
    assert raises(ValueError, ar.Decision, decision=ar.MAINTAIN, reason={}, **kw)
    assert raises(ValueError, ar.Decision, decision=ar.MAINTAIN, reason={"code": "x"},
                  **{**kw, "next_angle_range_deg": [125, 115]})


# ======================================================================
# 각도 <-> ROM 변환
# ======================================================================

def test_rom_conversion():

    assert close(ar.rom_from_knee(110), 70)
    assert close(ar.knee_from_rom(70), 110)
    assert close(ar.knee_from_rom(ar.rom_from_knee(97.3)), 97.3)     # 왕복

    assert close(ar.rom_from_knee(180), 0)                           # 선 자세 = ROM 0
    assert math.isnan(ar.rom_from_knee(float("nan")))


def test_angle_range():

    assert ar.angle_range_from_rom(70) == [105.0, 115.0]             # 110° ± 5°

    p = ar.make_params(angle_tol_deg=10.0)
    assert ar.angle_range_from_rom(70, p) == [100.0, 120.0]

    assert ar.angle_range_from_rom(2) == [173.0, 180.0]              # 180° 를 넘지 않도록 자름


# ======================================================================
# 반복 달성률
# ======================================================================

def test_rep_achievement():

    assert close(ar.rep_achievement(35, 70), 0.5)
    assert close(ar.rep_achievement(70, 70), 1.0)
    assert close(ar.rep_achievement(80, 70), 1.0)                    # 목표보다 깊어도 1.0 상한

    assert ar.rep_achievement(0, 70) == 0.0
    assert ar.rep_achievement(-3, 70) == 0.0                         # 거의 안 내려감

    assert math.isnan(ar.rep_achievement(float("nan"), 70))          # 결측 반복

    assert raises(ValueError, ar.rep_achievement, 50, 0)             # 잘못된 목표
    assert raises(ValueError, ar.rep_achievement, 50, -10)
    assert raises(ValueError, ar.rep_achievement, 50, float("nan"))


# ======================================================================
# 세트 평가
# ======================================================================

def test_evaluate_set_normal():

    # 목표 ROM 70 -> 목표각 110°, 범위 [105, 115]
    # 무릎각 110, 115, 100, 125, 결측 -> ROM 70, 65, 80, 55, 결측
    s = ar.SetResult(target_rom_used=70, rep_min_knee_deg=[110, 115, 100, 125, None])
    e = ar.evaluate_set(s)

    assert e.valid and e.missing_reason is None

    assert close(e.target_angle_deg, 110)
    assert e.angle_range_deg == [105.0, 115.0]

    assert e.rep_rom == [70.0, 65.0, 80.0, 55.0, None]                # 원본 순서·결측 위치 보존
    assert e.rep_achievement[4] is None

    assert (e.n_reps_total, e.n_reps_valid, e.n_reps_missing) == (5, 4, 1)

    expected_rate = (1.0 + 65 / 70 + 1.0 + 55 / 70) / 4
    assert close(e.achievement_rate, expected_rate)

    assert close(e.rom_mean, 67.5)
    assert close(e.rom_std, math.sqrt(81.25))                         # 모표준편차
    assert (e.rom_min, e.rom_max) == (55.0, 80.0)


def test_evaluate_set_reached():

    # 목표 도달은 ROM >= 목표 ROM 으로만 판정한다 (목표각 110°, 목표 ROM 70)
    #   110° : 도달 (정확히 목표)
    #   100° : 도달 (목표보다 더 깊음 -> 미달로 세지 않음)
    #   115° : 미달 (허용폭 ±5° 안이어도 목표 ROM 에는 못 미침)
    #   125° : 미달
    s = ar.SetResult(target_rom_used=70, rep_min_knee_deg=[110, 100, 115, 125])
    e = ar.evaluate_set(s)

    assert e.n_reached == 2
    assert not hasattr(e, "n_in_range")                               # 범위 준수 수는 두지 않음


def test_evaluate_set_float_edge():

    # 180 - 109.9 = 70.09999999999999 처럼 오차가 나도 목표 도달로 인정
    s = ar.SetResult(target_rom_used=70.1, rep_min_knee_deg=[109.9])
    e = ar.evaluate_set(s)

    assert e.n_reached == 1
    assert e.rom_std == 0.0                                           # 반복 1개면 0


def test_evaluate_set_missing():

    # 반복별 데이터 자체가 없음
    e = ar.evaluate_set(ar.SetResult(target_rom_used=70))

    assert not e.valid
    assert e.missing_reason == ar.MISSING_NO_REP_DATA
    assert e.achievement_rate is None and e.rom_mean is None
    assert e.n_reps_total == 0

    # 목록은 있지만 전부 결측
    e = ar.evaluate_set(ar.SetResult(target_rom_used=70, rep_min_knee_deg=[None, float("nan"), None]))

    assert not e.valid
    assert e.missing_reason == ar.MISSING_NO_VALID_REPS
    assert (e.n_reps_total, e.n_reps_missing) == (3, 3)
    assert e.achievement_rate is None

    # 빈 목록
    e = ar.evaluate_set(ar.SetResult(target_rom_used=70, rep_min_knee_deg=[]))

    assert not e.valid
    assert e.missing_reason == ar.MISSING_NO_VALID_REPS


def test_evaluate_set_json():

    # 결과를 그대로 JSON 으로 저장·전달할 수 있어야 한다 (결측은 null)
    s = ar.SetResult(target_rom_used=70, rep_min_knee_deg=[110, None])
    text = json.dumps(ar.evaluate_set(s).to_dict())

    assert '"rep_rom": [70.0, null]' in text


# ======================================================================
# 기준값 공통 함수
# ======================================================================

def _calib(knees, stab=85, conf=0.9, pain=0, idx=None):
    """캘리브레이션 세트. 목표 ROM 은 기본값(60)을 넣는다 (결과에 영향 없음)."""

    return ar.SetResult(target_rom_used=60, rep_min_knee_deg=knees, stability_score=stab,
                        pose_confidence=conf, pain_level=pain, set_index=idx)


def test_usable_roms():

    e = ar.evaluate_set(_calib([110, None, 180, 120]))

    assert ar.usable_roms(e) == [70.0, 60.0]                         # 결측·ROM 0 은 제외


def test_check_stable_quality():

    s = _calib([110, 112])
    assert ar.check_stable_quality(s, ar.evaluate_set(s)) == (True, [])

    # 결측은 모두 탈락
    s = _calib([110], stab=None, conf=None, pain=None)
    ok, reasons = ar.check_stable_quality(s, ar.evaluate_set(s))

    assert not ok
    assert reasons == [ar.QUALITY_POSE_MISSING, ar.QUALITY_PAIN_UNKNOWN, ar.QUALITY_STABILITY_MISSING]

    # 기준 미달
    s = _calib([110], stab=50, conf=0.3, pain=1)
    ok, reasons = ar.check_stable_quality(s, ar.evaluate_set(s))

    assert reasons == [ar.QUALITY_POSE_LOW, ar.QUALITY_PAIN_REPORTED, ar.QUALITY_STABILITY_LOW]

    # 쓸 수 있는 반복 없음
    s = _calib([180, None])
    ok, reasons = ar.check_stable_quality(s, ar.evaluate_set(s))

    assert reasons == [ar.QUALITY_NO_VALID_REPS]


def test_stable_rom_and_cap():

    assert ar.stable_rom_from([60, 90, 62]) == 62.0                  # 중앙값
    assert ar.stable_rom_from([60, 64]) == 62.0
    assert raises(ValueError, ar.stable_rom_from, [])

    assert ar.cap_from_stable(64) == 74.0                            # +10
    assert ar.cap_from_stable(95) == 100.0                           # 절대 상한


# ======================================================================
# 캘리브레이션
# ======================================================================

def test_calibrate_normal():

    # 무릎각 118~114 -> ROM 62~66, 중앙값 64
    r = ar.calibrate("squat", [_calib([118, 117, 116, 115, 114])])
    st = r.state

    assert r.reason["code"] == ar.CALIB_OK
    assert st.calibrated

    assert st.stable_rom == 64.0
    assert st.current_target_rom == 64.0                              # stable_rom 그대로
    assert st.target_cap_rom == 74.0
    assert st.observed_max_rom == 66.0

    assert r.reason["n_reps_used"] == 5
    assert r.reason["flags"] == []
    assert "stop_recommended" not in r.reason


def test_calibrate_median_ignores_one_deep_rep():

    # ROM 60, 61, 62, 63, 90 -> 한 번 깊이 앉은 90 이 기준을 끌어올리지 않음
    r = ar.calibrate("squat", [_calib([120, 119, 118, 117, 90])])
    st = r.state

    assert st.stable_rom == 62.0
    assert st.observed_max_rom == 90.0
    assert st.target_cap_rom == 72.0                                  # observed_max 기반(100)이 아님


def test_calibrate_uses_only_passing_sets():

    sets = [
        _calib([118, 117, 116], idx=1),                               # ROM 62, 63, 64
        _calib([115, 114], idx=2),                                    # ROM 65, 66
        _calib([100, 100], stab=50, idx=3),                           # ROM 80, 80 -> 안정성 낮음
    ]
    r = ar.calibrate("squat", sets)

    assert r.state.stable_rom == 64.0                                 # 1·2세트만 사용
    assert r.reason["n_reps_used"] == 5
    assert r.reason["n_reps_total"] == 7

    assert r.reason["rejected_sets"] == [{"set_index": 3, "reasons": [ar.QUALITY_STABILITY_LOW]}]

    assert r.state.observed_max_rom == 80.0                           # 신뢰도 통과 세트는 관측 최대에 포함


def test_calibrate_insufficient_lowers_to_measured():

    # 반복 3개(5개 미만), 중앙값 40 < 기본값 60 -> 목표 40
    r = ar.calibrate("squat", [_calib([140, 138, 142])])
    st = r.state

    assert r.reason["code"] == ar.CALIB_INSUFFICIENT
    assert not st.calibrated
    assert st.stable_rom is None                                      # 정식 기준값으로 인정하지 않음

    assert st.current_target_rom == 40.0
    assert st.target_cap_rom == 50.0
    assert r.reason["flags"] == [ar.FLAG_LOWERED_TO_MEASURED]


def test_calibrate_insufficient_does_not_raise_above_default():

    # 반복 3개, 중앙값 82 > 기본값 60 -> 근거가 부족하므로 기본값 유지
    r = ar.calibrate("squat", [_calib([100, 95, 98])])
    st = r.state

    assert st.current_target_rom == 60.0
    assert st.target_cap_rom == 70.0
    assert r.reason["flags"] == []


def test_calibrate_all_rejected():

    sets = [
        _calib([110] * 5, conf=None),                                 # 신뢰도 결측
        _calib([110] * 5, conf=0.3),                                  # 신뢰도 낮음
        _calib([180] * 5),                                            # 거의 안 내려감
    ]
    r = ar.calibrate("squat", sets)

    assert r.reason["code"] == ar.CALIB_INSUFFICIENT
    assert r.state.current_target_rom == 60.0                         # 기본값
    assert r.state.observed_max_rom is None                           # 믿을 수 있는 측정값 없음
    assert len(r.reason["rejected_sets"]) == 3


def test_calibrate_pain_stop():

    sets = [
        _calib([118, 117, 116, 115, 114]),                            # 정상 5회 (중앙값 64)
        _calib([110, 110], pain=2),                                   # 통증
    ]
    r = ar.calibrate("squat", sets)

    assert r.reason["code"] == ar.CALIB_PAIN
    assert r.reason["stop_recommended"] is True
    assert not r.state.calibrated

    assert r.state.current_target_rom == 60.0                         # min(기본값 60, 측정 64)


def test_calibrate_limits():

    # ROM 110 -> 상한이 절대 상한 100 에 걸리고 목표도 100 으로 잘림
    r = ar.calibrate("squat", [_calib([70] * 5)])

    assert r.state.stable_rom == 110.0
    assert r.state.target_cap_rom == 100.0
    assert r.state.current_target_rom == 100.0
    assert ar.FLAG_CAPPED_BY_ABS_MAX in r.reason["flags"]

    # ROM 15 -> 절대 하한(20)보다 작아도 목표는 그대로 15
    r = ar.calibrate("squat", [_calib([165] * 5)])

    assert r.state.current_target_rom == 15.0
    assert r.state.target_cap_rom == 25.0
    assert ar.FLAG_BELOW_ABS_MIN in r.reason["flags"]


def test_calibrate_invalid_input():

    r = ar.calibrate("squat", [])

    assert r.reason["code"] == ar.CALIB_INSUFFICIENT
    assert r.state.current_target_rom == 60.0

    assert raises(TypeError, ar.calibrate, "squat", [{"rep_min_knee_deg": [110]}])


def test_default_state():

    r = ar.default_state("squat")

    assert r.reason["code"] == ar.CALIB_DEFAULT
    assert r.state.current_target_rom == 60.0
    assert r.state.target_cap_rom == 70.0
    assert not r.state.calibrated


def test_calibrate_state_round_trip():

    r = ar.calibrate("squat", [_calib([118, 117, 116, 115, 114])])

    path = os.path.join(tempfile.mkdtemp(), "state.json")
    r.state.save(path)

    assert ar.PersonalState.load(path) == r.state
    assert json.dumps(r.to_dict())                                    # reason 까지 JSON 으로 저장 가능


# ======================================================================
# 규칙 기반 변화량
# ======================================================================

def test_rule_delta_each_rule():

    cases = [
        # (달성률, 안정성) -> (규칙, 변화량)
        ((0.95, 90), (ar.RULE_HIGH_BOTH, 2.0)),
        ((0.95, 45), (ar.RULE_LOW_STABILITY, -2.0)),         # 안정성이 먼저
        ((0.70, 85), (ar.RULE_LOW_ACHIEVEMENT, -1.0)),
        ((0.85, 78), (ar.RULE_MAINTAIN, 0.0)),               # 조사 문서 예시: 규칙 기반은 0
        ((0.70, 45), (ar.RULE_LOW_STABILITY, -2.0)),         # 둘 다 낮으면 Rule 1
    ]

    for (ach, stab), (rule, delta) in cases:

        r = ar.rule_delta(ach, stab)

        assert r.rule == rule, (ach, stab, r.rule)
        assert r.delta == delta, (ach, stab, r.delta)


def test_rule_delta_boundaries():

    # '낮음'은 미만, '높음'은 이상
    assert ar.rule_delta(0.95, 50).rule == ar.RULE_MAINTAIN          # 안정성 50: 낮음 아님, 높음(85)도 아님

    assert ar.rule_delta(0.95, 49.9).rule == ar.RULE_LOW_STABILITY
    assert ar.rule_delta(0.75, 70).rule == ar.RULE_MAINTAIN          # 달성률 0.75: 낮음 아님
    assert ar.rule_delta(0.749, 70).rule == ar.RULE_LOW_ACHIEVEMENT
    assert ar.rule_delta(0.95, 85).rule == ar.RULE_HIGH_BOTH         # 정확히 기준값이면 높음
    assert ar.rule_delta(0.94, 95).rule == ar.RULE_MAINTAIN          # 0.01 차이로 0 -> +2 (규칙 기반의 한계)


def test_rule_delta_activations():

    r = ar.rule_delta(0.70, 85)

    assert r.method == ar.METHOD_RULE
    assert list(r.activations) == list(ar.RULES)                     # 퍼지와 같은 순서·형식
    assert r.activations[ar.RULE_LOW_ACHIEVEMENT] == 1.0
    assert sum(r.activations.values()) == 1.0                        # 하나만 켜짐
    assert r.inputs == {"achievement_rate": 0.70, "stability_score": 85.0}


def test_rule_delta_params():

    p = ar.make_params(rule_stability_low=70.0, out_decrease=-3.0)
    r = ar.rule_delta(0.95, 65, p)

    assert r.rule == ar.RULE_LOW_STABILITY
    assert r.delta == -3.0


def test_rule_delta_invalid():

    assert raises(ValueError, ar.rule_delta, None, 80)               # 결측은 결정 파이프라인에서 걸러야 함
    assert raises(ValueError, ar.rule_delta, 0.9, None)
    assert raises(ValueError, ar.rule_delta, float("nan"), 80)
    assert raises(ValueError, ar.rule_delta, 1.2, 80)
    assert raises(ValueError, ar.rule_delta, 0.9, 120)


def test_delta_result():

    r = ar.rule_delta(0.95, 90)

    assert json.dumps(r.to_dict())                                   # JSON 으로 저장 가능

    assert raises(ValueError, ar.DeltaResult, method="ai", delta=0, inputs={},
                  activations={}, rule=ar.RULE_MAINTAIN)
    assert raises(ValueError, ar.DeltaResult, method=ar.METHOD_RULE, delta=0, inputs={},
                  activations={}, rule="jump")


# ======================================================================
# 소속함수
# ======================================================================

def test_trapezoid():

    t = (0, 10, 20, 30)

    assert ar.trapezoid(-1, *t) == 0.0
    assert ar.trapezoid(0, *t) == 0.0
    assert close(ar.trapezoid(5, *t), 0.5)                            # 상승 구간
    assert ar.trapezoid(10, *t) == 1.0
    assert ar.trapezoid(15, *t) == 1.0                                # 평평한 구간
    assert close(ar.trapezoid(25, *t), 0.5)                           # 하강 구간
    assert ar.trapezoid(30, *t) == 0.0
    assert ar.trapezoid(31, *t) == 0.0

    # 끝이 세워진 모양 (0으로 나누지 않음)
    assert ar.trapezoid(0, 0, 0, 40, 60) == 1.0
    assert ar.trapezoid(100, 70, 90, 100, 100) == 1.0

    assert raises(ValueError, ar.trapezoid, 5, 10, 0, 20, 30)         # 꼭짓점 순서 틀림


def test_memberships_sum_to_one():

    # 기본 꼭짓점에서는 낮음+보통+높음 = 1 (모든 입력이 빠짐없이 나뉨)
    p = ar.DEFAULT_PARAMS

    for i in range(1001):
        m = ar.memberships(i / 1000, p["mf_achievement"])
        assert close(sum(m.values()), 1.0), (i / 1000, m)

    for i in range(1001):
        m = ar.memberships(i / 10, p["mf_stability"])
        assert close(sum(m.values()), 1.0), (i / 10, m)


# ======================================================================
# 0차 Sugeno 퍼지
# ======================================================================

def test_fuzzy_document_example():

    # 조사 문서 10~11장 예시: 달성률 85%, 안정성 78 (문서의 원래 꼭짓점 사용)
    r = ar.fuzzy_delta(0.85, 78, DOC_EXAMPLE_PARAMS)

    ach = r.detail["memberships"]["achievement"]
    stab = r.detail["memberships"]["stability"]

    assert close(ach["mid"], 0.3) and close(ach["high"], 0.7)
    assert close(stab["mid"], 0.6) and close(stab["high"], 0.4)

    assert close(r.activations[ar.RULE_HIGH_BOTH], 0.4)
    assert close(r.activations[ar.RULE_MAINTAIN], 0.6)

    assert close(r.delta, 0.8)                                        # (0.6×0 + 0.4×2) / 1.0
    assert r.method == ar.METHOD_FUZZY
    assert r.rule == ar.RULE_MAINTAIN                                 # 가장 강한 규칙은 유지


def test_fuzzy_compare_table():

    # 기본값(보수적 설정) 기준
    cases = [
        # (달성률, 안정성) -> (퍼지, 규칙 기반)
        ((0.95, 90), (1.5, 2.0)),         # 확실히 잘해야 증가하고, 폭도 조금 작음
        ((0.85, 78), (0.0, 0.0)),         # 애매하면 증가하지 않음
        ((0.95, 50), (0.0, 0.0)),         # 잘하던 사람이 조금 흔들림 -> 유지
        ((0.95, 40), (-1.0, -2.0)),       # 꽤 흔들림 -> 감소
        ((0.95, 30), (-2.0, -2.0)),       # 크게 무너짐
        ((0.70, 85), (-1 / 3, -1.0)),
        ((0.50, 30), (-1.5, -2.0)),       # 둘 다 낮으면 퍼지는 Rule 1·2 평균
    ]

    for (ach, stab), (fuzzy, rule) in cases:

        assert close(ar.fuzzy_delta(ach, stab).delta, fuzzy), (ach, stab, ar.fuzzy_delta(ach, stab).delta)
        assert ar.rule_delta(ach, stab).delta == rule


def test_fuzzy_full_grid():

    # 전체 입력 범위에서 -2 ~ +2, NaN 없음, 활성도 합 >= 1
    for i in range(101):
        for j in range(101):

            r = ar.fuzzy_delta(i / 100, j)

            assert not math.isnan(r.delta)
            assert -2.0 - 1e-9 <= r.delta <= 2.0 + 1e-9, (i / 100, j, r.delta)
            assert sum(r.activations.values()) >= 1.0 - 1e-9


def test_fuzzy_smoother_than_rule():

    # 이웃한 입력 사이에서 변화량이 얼마나 크게 뛰는지 비교 (달성률 0.01, 안정성 1 간격)
    def max_jump(fn):

        worst = 0.0

        for i in range(100):
            for j in range(100):

                here = fn(i / 100, j).delta

                worst = max(worst, abs(fn((i + 1) / 100, j).delta - here))
                worst = max(worst, abs(fn(i / 100, j + 1).delta - here))

        return worst

    fuzzy_jump = max_jump(ar.fuzzy_delta)
    rule_jump = max_jump(ar.rule_delta)

    assert rule_jump >= 2.0                                           # 규칙 기반은 경계에서 크게 뜀
    assert fuzzy_jump < 0.5, fuzzy_jump                               # 퍼지는 조금씩만 변함


def test_fuzzy_same_direction_as_rule_at_extremes():

    def sign(x):
        return (x > 1e-9) - (x < -1e-9)

    for ach, stab in [(0, 0), (0, 100), (1, 0), (1, 100), (0.95, 95), (0.3, 95), (0.95, 20)]:
        assert sign(ar.fuzzy_delta(ach, stab).delta) == sign(ar.rule_delta(ach, stab).delta), (ach, stab)


def test_fuzzy_params_and_invalid():

    p = ar.make_params(out_small_increase=4.0)
    assert close(ar.fuzzy_delta(0.95, 90, p).delta, 3.0)              # 출력값만 바꿔도 반영 (0.75 × 4)

    assert raises(ValueError, ar.fuzzy_delta, None, 80)
    assert raises(ValueError, ar.fuzzy_delta, 0.9, float("nan"))
    assert raises(ValueError, ar.fuzzy_delta, 1.2, 80)

    assert ar.rule_delta(0.9, 80).detail == {}                        # 규칙 기반은 detail 없음
    assert json.dumps(ar.fuzzy_delta(0.85, 78).to_dict())


# ======================================================================
# 결정 파이프라인
# ======================================================================

def _pipeline_state(current=60.0, cap=70.0, stable=60.0, observed=65.0):
    return ar.PersonalState(exercise="squat", current_target_rom=current, target_cap_rom=cap,
                            stable_rom=stable, observed_max_rom=observed, calibrated=True)


def _set(rom, target=60.0, stab=100.0, conf=0.9, pain=0, n=5, idx=None):
    """모든 반복이 같은 ROM 인 세트. rom=None 이면 반복 데이터 없음."""

    knees = None if rom is None else [180.0 - rom] * n

    return ar.SetResult(target_rom_used=target, rep_min_knee_deg=knees, stability_score=stab,
                        pose_confidence=conf, pain_level=pain, set_index=idx)


def _run(state, sets, method=ar.METHOD_FUZZY, params=None):
    """세트들을 차례로 처리하고 마지막 StepResult 와 결정 목록을 돌려준다."""

    decisions = []
    step = None

    for s in sets:
        step = ar.next_target(state, s, method, params)
        state = step.state
        decisions.append(step.decision.decision)

    return step, decisions


# 기본값 기준 세트 예 (목표 ROM 60)
GOOD = dict(rom=60.0, stab=100.0)     # 달성 1.0, 안정성 100 -> 퍼지 +2
BAD = dict(rom=36.0, stab=100.0)      # 달성 0.6            -> 퍼지 -1
DIP = dict(rom=60.0, stab=50.0)       # 잘하던 사람이 조금 흔들림 -> 퍼지 0
SEVERE = dict(rom=60.0, stab=20.0)    # 크게 무너짐          -> 퍼지 -2


def test_pipeline_progress_needs_streak():

    step, decisions = _run(_pipeline_state(), [_set(**GOOD), _set(**GOOD)])

    assert decisions == [ar.MAINTAIN, ar.PROGRESS]                    # 1세트째는 연속 조건 미충족
    assert step.decision.next_target_rom == 62.0
    assert step.decision.next_target_angle_deg == 118.0
    assert step.decision.next_angle_range_deg == [113.0, 123.0]

    first = ar.next_target(_pipeline_state(), _set(**GOOD))
    assert first.decision.reason["code"] == ar.CODE_TREND_HOLD
    assert first.decision.reason["raw_delta"] == 2.0


def test_pipeline_regress_needs_streak():

    step, decisions = _run(_pipeline_state(), [_set(**BAD), _set(**BAD)])

    assert decisions == [ar.MAINTAIN, ar.REGRESS]                     # 일시적 1회 실패는 유지
    assert step.decision.next_target_rom == 59.0


def test_pipeline_one_off_dip_is_maintained():

    # 잘하다가 안정성이 50 정도로 흔들린 세트는 연속이어도 유지 (보수적 소속함수)
    step, decisions = _run(_pipeline_state(), [_set(**GOOD), _set(**GOOD), _set(**DIP), _set(**DIP)])

    assert decisions == [ar.MAINTAIN, ar.PROGRESS, ar.MAINTAIN, ar.MAINTAIN]
    assert step.decision.next_target_rom == 62.0


def test_pipeline_severe_instability_immediate():

    step = ar.next_target(_pipeline_state(), _set(**SEVERE))

    assert step.decision.decision == ar.REGRESS
    assert step.decision.reason["code"] == ar.CODE_SEVERE
    assert step.decision.next_target_rom == 58.0


def test_pipeline_excluded_does_not_break_streak():

    sets = [_set(**GOOD), _set(rom=60.0, conf=0.3), _set(**GOOD)]
    step, decisions = _run(_pipeline_state(), sets)

    assert decisions == [ar.MAINTAIN, ar.EXCLUDED, ar.PROGRESS]


def test_pipeline_excluded_cases():

    cases = [
        (_set(rom=60.0, conf=0.3), ar.CODE_EXCLUDED_POSE),
        (_set(rom=60.0, conf=None), ar.CODE_EXCLUDED_POSE),
        (_set(rom=None), ar.CODE_EXCLUDED_REPS),
        (_set(rom=60.0, stab=None), ar.CODE_EXCLUDED_STABILITY),
    ]

    for s, code in cases:

        step = ar.next_target(_pipeline_state(), s)

        assert step.decision.decision == ar.EXCLUDED, code
        assert step.decision.reason["code"] == code
        assert step.decision.next_target_rom == 60.0                  # 목표 유지
        assert step.delta is None
        assert step.state.history[-1]["excluded"] is True


def test_pipeline_pain():

    st = _pipeline_state()

    # 통증(2) -> 중단, 통증 상한 = 이 세트의 목표 60 - 4
    step = ar.next_target(st, _set(**GOOD, pain=2))

    assert step.decision.decision == ar.STOP
    assert step.decision.reason["code"] == ar.CODE_PAIN_STOP
    assert step.decision.next_target_rom == 56.0
    assert step.state.pain_ceiling_rom == 56.0

    # 불편함(1) -> 수행이 좋아도 연속 조건 없이 바로 감소. 통증 상한 = 60 - 2
    step = ar.next_target(st, _set(**GOOD, pain=1))

    assert step.decision.decision == ar.REGRESS
    assert step.decision.reason["code"] == ar.CODE_PAIN_DISCOMFORT
    assert step.decision.reason["raw_delta"] == 2.0
    assert step.decision.next_target_rom == 58.0
    assert step.state.pain_ceiling_rom == 58.0

    # 미입력 -> 증가 금지
    step, decisions = _run(st, [_set(**GOOD), _set(**GOOD, pain=None)])

    assert decisions == [ar.MAINTAIN, ar.MAINTAIN]
    assert step.decision.reason["code"] == ar.CODE_PAIN_UNKNOWN

    # 불편함 + 평가 불가 -> 그래도 감소
    step = ar.next_target(st, _set(rom=60.0, conf=0.3, pain=1))

    assert step.decision.decision == ar.REGRESS
    assert step.decision.reason["excluded"] == ar.CODE_EXCLUDED_POSE


def test_pipeline_limits():

    # 목표 변화량 제한은 없음 (출력 범위가 곧 변화량 범위). 출력을 +5 로 키우면 그대로 +5
    p = ar.make_params(out_small_increase=5.0)
    step, _ = _run(_pipeline_state(), [_set(**GOOD), _set(**GOOD)], params=p)

    assert step.decision.next_target_rom == 65.0
    assert "max_delta_per_set" not in ar.DEFAULT_PARAMS

    # 개인 상한
    st = _pipeline_state(current=69.0, cap=70.0, stable=69.0)
    step, decisions = _run(st, [_set(rom=69.0, target=69.0, stab=100.0)] * 2)

    assert step.decision.next_target_rom == 70.0
    assert step.decision.delta_rom == 1.0
    assert ar.FLAG_CLAMPED_CAP in step.decision.reason["flags"]

    # 절대 하한 (55, 무릎각 125°)
    st = _pipeline_state(current=55.5, cap=65.0, stable=60.0)
    bad = _set(rom=55.5 * 0.6, target=55.5, stab=100.0)
    step, decisions = _run(st, [bad, bad])

    assert step.decision.next_target_rom == 55.0
    assert ar.FLAG_CLAMPED_MIN in step.decision.reason["flags"]

    # 이미 절대 하한보다 낮은 목표는 끌어올리지도, 더 내리지도 않음
    st = _pipeline_state(current=15.0, cap=25.0, stable=15.0)
    bad = _set(rom=9.0, target=15.0, stab=100.0)
    step, decisions = _run(st, [bad, bad])

    assert decisions == [ar.MAINTAIN, ar.MAINTAIN]
    assert step.decision.next_target_rom == 15.0


def test_pipeline_rule_vs_fuzzy_same_pipeline():

    sets = [_set(rom=60.0, stab=90.0)] * 2

    fuzzy, _ = _run(_pipeline_state(), sets, method=ar.METHOD_FUZZY)
    rule, _ = _run(_pipeline_state(), sets, method=ar.METHOD_RULE)

    assert fuzzy.delta.method == ar.METHOD_FUZZY and rule.delta.method == ar.METHOD_RULE
    assert fuzzy.decision.next_target_rom == 61.5                     # 퍼지 +1.5
    assert rule.decision.next_target_rom == 62.0                      # 규칙 기반 +2

    assert raises(ValueError, ar.next_target, _pipeline_state(), sets[0], "ai")


def test_pipeline_target_mismatch():

    step = ar.next_target(_pipeline_state(), _set(rom=55.0, target=55.0))

    assert ar.FLAG_TARGET_MISMATCH in step.decision.reason["flags"]
    assert step.evaluation.target_rom == 55.0                         # 평가는 실제로 쓰인 목표로
    assert step.decision.next_target_rom == 60.0                      # 다음 목표는 상태 기준


def test_pipeline_state_update():

    st = _pipeline_state()

    # 입력 상태는 바뀌지 않음
    before = st.to_dict()
    step = ar.next_target(st, _set(rom=80.0, stab=85.0))
    assert st.to_dict() == before

    # observed_max 갱신, stable_rom 은 한 번에 3 까지만 상승, 상한도 따라 올라감
    assert step.state.observed_max_rom == 80.0
    assert step.state.stable_rom == 63.0
    assert step.state.target_cap_rom == 73.0
    assert ar.FLAG_STABLE_ROM_RAISED in step.decision.reason["flags"]

    # stable_rom 은 자동으로 내려가지 않음
    step = ar.next_target(st, _set(rom=50.0, stab=85.0))
    assert step.state.stable_rom == 60.0

    # 신뢰도가 낮은 세트는 관측 최대에 반영하지 않음
    step = ar.next_target(st, _set(rom=90.0, conf=0.3))
    assert step.state.observed_max_rom == 65.0


def test_pipeline_late_calibration():

    st = ar.default_state("squat").state                              # 목표 60, 상한 70, 미캘리브레이션

    s1 = ar.SetResult(target_rom_used=60, rep_min_knee_deg=[118, 117, 116], stability_score=85,
                      pose_confidence=0.9, pain_level=0)
    s2 = ar.SetResult(target_rom_used=60, rep_min_knee_deg=[115, 114], stability_score=85,
                      pose_confidence=0.9, pain_level=0)

    step1 = ar.next_target(st, s1)
    assert not step1.state.calibrated                                 # 3개로는 부족
    assert step1.state.history[-1]["quality_roms"] == [62.0, 63.0, 64.0]

    step2 = ar.next_target(step1.state, s2)
    assert step2.state.calibrated                                     # 누적 5개 -> 캘리브레이션
    assert step2.state.stable_rom == 64.0
    assert step2.state.target_cap_rom == 74.0
    assert ar.FLAG_LATE_CALIBRATED in step2.decision.reason["flags"]


def test_pipeline_history_limit():

    step, _ = _run(_pipeline_state(), [_set(**GOOD)] * 8)

    assert len(step.state.history) == ar.DEFAULT_PARAMS["history_size"]


# ======================================================================
# 세션 로그
# ======================================================================

def test_session_log():

    calib = ar.calibrate("squat", [_calib([118, 117, 116, 115, 114])])

    p = ar.make_params()
    log = ar.SessionLog.start("squat", ar.METHOD_FUZZY, p, session_id="s-001", user_id="u-1")
    log.add_calibration(calib)

    p["trend_deadband"] = 9.0                                         # 시작 후 파라미터가 바뀌어도
    assert log.params["trend_deadband"] == 0.1                        # 기록은 시작 시점 그대로

    state = calib.state
    sets = [
        ar.SetResult(target_rom_used=64, rep_min_knee_deg=[116, None, 115], stability_score=90,
                     pose_confidence=0.9, pain_level=0, set_index=1),
        ar.SetResult(target_rom_used=64, rep_min_knee_deg=[116, 116, 115], stability_score=90,
                     pose_confidence=0.9, pain_level=0, set_index=2),
    ]

    for s in sets:
        state = ar.run_set(state, s, log=log, params=p).state

    assert len(log.entries) == 2

    e0, e1 = log.entries

    assert "history" not in e0["state_before"]
    assert e1["state_before"] == e0["state_after"]                    # 세트 사이가 이어짐
    assert e0["set_result"]["rep_min_knee_deg"][1] is None            # NaN -> null
    assert e0["delta"]["method"] == ar.METHOD_FUZZY
    assert e0["timestamp"]

    # 표준 JSON 으로 저장·복원
    path = os.path.join(tempfile.mkdtemp(), "session.json")
    log.save(path)

    again = ar.SessionLog.load(path)
    assert again.to_dict() == log.to_dict()
    assert again.calibration["reason"]["code"] == ar.CALIB_OK

    assert raises(ValueError, ar.SessionLog.start, "squat", "ai", p)


# ======================================================================
# 목표 도달 비율·부족량
# ======================================================================

def test_evaluate_reach_fields():

    # ROM 70, 80, 65, 55 / 목표 70 -> 도달 2개 (0.5), 중앙값 67.5 -> 부족량 2.5
    e = ar.evaluate_set(ar.SetResult(target_rom_used=70, rep_min_knee_deg=[110, 100, 115, 125]))

    assert e.reach_rate == 0.5
    assert close(e.shortfall_rom, 2.5)

    e = ar.evaluate_set(ar.SetResult(target_rom_used=70))

    assert e.reach_rate is None and e.shortfall_rom is None


def test_reach_rule_needs_real_shortfall():

    # 모든 반복 59 / 목표 60: 도달 0% 지만 부족량 1 -> 신호 없음
    step = ar.next_target(_pipeline_state(), _set(rom=59.0, n=10))

    assert ar.FLAG_TARGET_UNREACHABLE not in step.decision.reason["flags"]
    assert step.decision.reason["signal_delta"] == step.decision.reason["raw_delta"]


def test_reach_rule_signal_and_streak():

    # 모든 반복 55 / 목표 60, 안정성 60: 퍼지는 0 이지만 도달 0%, 부족량 5 -> 신호 -1
    s = _set(rom=55.0, stab=60.0, n=10)

    first = ar.next_target(_pipeline_state(), s)
    r = first.decision.reason

    assert close(r["raw_delta"], 0.0)
    assert r["signal_delta"] == -1.0
    assert r["streak"]["direction"] == -1                             # 방향은 보정 후 변화량 기준
    assert ar.FLAG_TARGET_UNREACHABLE in r["flags"]
    assert r["code"] == ar.CODE_TREND_HOLD                            # 신호는 있었지만 연속 조건으로 유지
    assert first.decision.decision == ar.MAINTAIN
    assert first.state.history[-1]["signal_delta"] == -1.0

    second = ar.next_target(first.state, s)

    assert second.decision.decision == ar.REGRESS                     # 2세트 연속 -> 실제 감소
    assert second.decision.reason["code"] == ar.CODE_TARGET_UNREACHABLE
    assert second.decision.next_target_rom == 59.0

    # 규칙 기반에도 똑같이 적용
    rule = ar.next_target(first.state, s, method=ar.METHOD_RULE)
    assert rule.decision.reason["code"] == ar.CODE_TARGET_UNREACHABLE


def test_reach_rule_limits():

    # 유효 반복이 reach_min_reps(5) 미만이면 판단하지 않음
    step = ar.next_target(_pipeline_state(), _set(rom=55.0, stab=60.0, n=4))
    assert ar.FLAG_TARGET_UNREACHABLE not in step.decision.reason["flags"]

    # 원래 감소가 더 크면 그대로 (min). 이 경우 감소 사유는 안정성
    step = ar.next_target(_pipeline_state(), _set(rom=55.0, stab=20.0, n=10))
    assert step.decision.reason["signal_delta"] == -2.0
    assert step.decision.reason["code"] == ar.CODE_SEVERE

    # 꺼져 있으면 신호 없음
    p = ar.make_params(reach_rule_enabled=False)
    step = ar.next_target(_pipeline_state(), _set(rom=55.0, stab=60.0, n=10), params=p)
    assert ar.FLAG_TARGET_UNREACHABLE not in step.decision.reason["flags"]


# ======================================================================
# 통증 상한
# ======================================================================

def test_pain_ceiling_only_tightens():

    step = ar.next_target(_pipeline_state(), _set(**GOOD, pain=1))      # 상한 58

    assert ar.FLAG_PAIN_CEILING_SET in step.decision.reason["flags"]
    assert step.decision.reason["pain_ceiling_rom"] == 58.0

    st = step.state                                                   # 목표 58, 상한 58

    # 더 낮은 목표에서 다시 불편 -> 상한이 낮아짐
    step = ar.next_target(st, _set(rom=58.0, target=58.0, pain=1))
    assert step.state.pain_ceiling_rom == 56.0

    # 더 높은 목표(65)에서 보고돼도 상한은 느슨해지지 않음
    step = ar.next_target(step.state, _set(rom=60.0, target=65.0, pain=1))
    assert step.state.pain_ceiling_rom == 56.0


def test_pain_ceiling_blocks_increase():

    st = ar.next_target(_pipeline_state(), _set(**GOOD, pain=1)).state   # 목표 58, 상한 58

    good = _set(rom=58.0, target=58.0, stab=100.0)
    step, decisions = _run(st, [good, good, good])

    assert decisions == [ar.MAINTAIN, ar.MAINTAIN, ar.MAINTAIN]       # 수행이 좋아도 상한을 넘지 않음
    assert step.decision.next_target_rom == 58.0
    assert ar.FLAG_CAPPED_BY_PAIN_CEILING in step.decision.reason["flags"]


def test_pain_ceiling_bounds():

    # 상한 후보가 최저값(5)보다 낮으면 최저값
    st = ar.PersonalState(exercise="squat", current_target_rom=6.0, target_cap_rom=20.0)
    step = ar.next_target(st, _set(rom=6.0, target=6.0, pain=2))

    assert step.state.pain_ceiling_rom == 5.0
    assert ar.FLAG_PAIN_CEILING_FLOOR in step.decision.reason["flags"]
    assert step.decision.next_target_rom == 5.0

    # 통증 상한이 절대 하한(55)보다 낮아도 하한이 상한을 넘기지 않음
    st = _pipeline_state(current=20.5, cap=30.0, stable=20.5)
    step = ar.next_target(st, _set(rom=20.5, target=20.5, pain=2))

    assert step.state.pain_ceiling_rom == 16.5
    assert step.decision.next_target_rom == 16.5

    # 실제 사용 목표가 상태와 다르면 실제 사용 목표 기준 (변화량 제한 없이 상한까지 바로)
    step = ar.next_target(_pipeline_state(), _set(rom=55.0, target=55.0, pain=1))

    assert ar.FLAG_TARGET_MISMATCH in step.decision.reason["flags"]
    assert step.state.pain_ceiling_rom == 53.0
    assert step.decision.next_target_rom == 53.0


def test_pain_ceiling_persist_and_clear():

    st = ar.next_target(_pipeline_state(), _set(**GOOD, pain=1)).state

    path = os.path.join(tempfile.mkdtemp(), "state.json")
    st.save(path)
    assert ar.PersonalState.load(path).pain_ceiling_rom == 58.0      # 다음 세션에도 유지

    cleared = ar.clear_pain_ceiling(st)
    assert cleared.pain_ceiling_rom is None
    assert st.pain_ceiling_rom == 58.0                                # 원래 상태는 그대로

    # 예전 형식(필드 없음) 상태 파일도 읽힘
    old = st.to_dict()
    old.pop("pain_ceiling_rom")
    assert ar.PersonalState.from_dict(old).pain_ceiling_rom is None


def test_pain_ceiling_disabled_is_old_behavior():

    p = ar.make_params(pain_ceiling_enabled=False)

    # 기억 없이 한 번만 2 감소 (통증 1·2 모두)
    for pain, decision in ((1, ar.REGRESS), (2, ar.STOP)):

        step = ar.next_target(_pipeline_state(), _set(**GOOD, pain=pain), params=p)

        assert step.decision.decision == decision
        assert step.decision.next_target_rom == 58.0
        assert step.state.pain_ceiling_rom is None

    # 상태에 상한이 남아 있어도 꺼져 있으면 적용하지 않음
    st = _pipeline_state()
    st.pain_ceiling_rom = 50.0
    step, _ = _run(st, [_set(**GOOD), _set(**GOOD)], params=p)

    assert step.decision.next_target_rom == 62.0


# ======================================================================
# 시뮬레이션
# ======================================================================

def test_simulation_baseline_matches_old_implementation():

    # 두 개선을 끄면 기존 구현(fixtures/sim_baseline.json)과 결과가 같아야 한다
    # (기존 구현 당시의 절대 하한 20 을 넣고 비교)
    import simulate_autoreg as sim

    here = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(here, "fixtures", "sim_baseline.json"), encoding="utf-8") as f:
        base = json.load(f)["runs"]

    p = ar.make_params(**sim.VARIANTS["baseline"], abs_min_rom=20.0)

    for scn, runs in sim.run_all(params=p):
        for m, r in runs.items():

            expected = base[f"{scn.key}/{m}"]
            assert len(expected) == len(r.records)

            for got, exp in zip(r.records, expected):

                for k in ("set", "decision", "code"):
                    assert got[k] == exp[k], (scn.key, m, got["set"], k)

                for k in ("target", "next_target", "delta"):
                    assert close(got[k], exp[k], 1e-9), (scn.key, m, got["set"], k)


def test_simulation_no_violations():

    import simulate_autoreg as sim

    results = sim.run_all()

    assert len(results) == len(sim.SCENARIOS)

    for scn, runs in results:
        for m in sim.METHODS:
            assert runs[m].violations == [], (scn.key, m, runs[m].violations)

    assert "| 시나리오 |" in sim.format_table(results)


def test_simulation_is_repeatable():

    import simulate_autoreg as sim

    scn = sim.SCENARIO_BY_KEY["boundary"]

    a = sim.run_scenario(scn, ar.METHOD_FUZZY)
    b = sim.run_scenario(scn, ar.METHOD_FUZZY)

    assert a.records == b.records                                     # 같은 시드 -> 같은 결과


def test_simulation_scenarios_behave():

    import simulate_autoreg as sim

    def run(key, method=ar.METHOD_FUZZY):
        return sim.run_scenario(sim.SCENARIO_BY_KEY[key], method)

    def decisions(r):
        return [x["decision"] for x in r.records]

    # 일시 실패·꾸준히 하다 흔들림: 목표가 내려가지 않음
    for key in ("one_off_fail", "steady_dip"):
        for m in sim.METHODS:
            assert ar.REGRESS not in decisions(run(key, m)), (key, m)

    # 연속 불안정: 내려갔다가 다시 오름
    d = decisions(run("fatigue"))
    assert ar.REGRESS in d and ar.PROGRESS in d[d.index(ar.REGRESS):]

    # 통증: 중단이 나옴 (통증 세트에서 증가 없음은 위반 검사로 확인)
    assert run("pain").metrics["stops"] >= 1

    # 저신뢰 촬영: 신뢰도 낮은 8세트가 모두 excluded
    assert run("low_conf").metrics["excluded"] == 8

    # 기본값으로 시작: 늦은 캘리브레이션
    assert run("default_start").metrics["late_calibrated"]

    # ROM 이 작은 사용자(능력 35): 기본 목표 60 에서 내려오다가 절대 하한 55 에서 멈춤
    assert close(run("small_rom").metrics["final_target"], ar.DEFAULT_PARAMS["abs_min_rom"])


def test_simulation_logs():

    import simulate_autoreg as sim

    scn = sim.SCENARIO_BY_KEY["plateau"]
    r = sim.run_scenario(scn, ar.METHOD_FUZZY, with_log=True)

    assert len(r.log.entries) == scn.n_sets
    assert r.log.calibration["reason"]["code"] == ar.CALIB_OK
    assert json.dumps(r.log.to_dict(), allow_nan=False)


# ======================================================================
# 어댑터
# ======================================================================

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
SAMPLE_CSV = os.path.join(FIXTURES, "angles_sample.csv")
SAMPLE_JSON = os.path.join(FIXTURES, "summary_sample.json")


def _has_numpy():
    """파일 읽기 함수는 fitcue-data 의 pose_utils(numpy 필요)를 쓴다. 없으면 해당 테스트를 건너뛴다."""

    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        print("  (numpy 가 없어 angles.csv 테스트를 건너뜀)")
        return False


def _write_json(obj):
    path = os.path.join(tempfile.mkdtemp(), "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


def test_adapter_convert_function():

    import adapter

    # 목표 각도 범위 [105, 115] -> 가운데 110° -> ROM 70
    assert adapter.target_rom_from_summary({"target": {"angle_range_deg": [105, 115]}}) == 70.0
    assert adapter.target_rom_from_summary({"target": None}) is None

    entry = {"set": 2, "reps": 3, "stability_score": 81.0, "pose_confidence": 0.9}

    # 반복별 최저각은 넘겨준 값을 사용, 통증 None 은 그대로 None (0 으로 바꾸지 않음)
    s = adapter.set_result_from_summary(entry, 70.0, [112.0, 110.5, 114.0])

    assert s.set_index == 2
    assert s.rep_min_knee_deg == [112.0, 110.5, 114.0]
    assert s.stability_score == 81.0 and s.pose_confidence == 0.9
    assert s.pain_level is None

    # reps_detail 이 있으면 그 값을 우선 사용
    entry_detail = dict(entry, reps_detail=[{"rep": 1, "min_knee": 111.0}, {"rep": 2, "min_knee": None}])
    s = adapter.set_result_from_summary(entry_detail, 70.0, [999.0])

    assert s.rep_min_knee_deg[0] == 111.0 and math.isnan(s.rep_min_knee_deg[1])
    assert s.source["rep_min_knee_deg"] == adapter.SRC_REPS_DETAIL


def test_adapter_files():

    if not _has_numpy():
        return

    import adapter

    reps = adapter.reps_from_angles_csv(SAMPLE_CSV)
    assert len(reps) == 23                                            # 미검출 프레임이 있는 반복도 포함

    results = adapter.set_results_from_files(SAMPLE_CSV, SAMPLE_JSON)

    assert [len(r.rep_min_knee_deg) for r in results] == [10, 10, 3]  # JSON 의 세트별 반복 수대로 나눔
    assert [r.stability_score for r in results] == [88.0, 76.5, 92.0]
    assert all(r.target_rom_used == 70.0 for r in results)

    first = results[0]

    assert first.rep_min_knee_deg == reps[:10]
    assert first.pain_level == 0
    assert first.source == {"pose_confidence": adapter.SRC_POSE_SESSION,
                            "pain_level": adapter.SRC_PAIN_ASSUMED,
                            "rep_min_knee_deg": adapter.SRC_ANGLES_CSV}

    # 통증을 넘겨주면 그 값을 쓰고 '가정' 표시는 남기지 않음
    results = adapter.set_results_from_files(SAMPLE_CSV, SAMPLE_JSON, target_rom=65.0, pain_levels=[0, 1, None])

    assert [r.pain_level for r in results] == [0, 1, None]
    assert "pain_level" not in results[0].source
    assert results[0].target_rom_used == 65.0


def test_adapter_detects_mismatched_files():

    if not _has_numpy():
        return

    import adapter

    with open(SAMPLE_JSON, encoding="utf-8") as f:
        summary = json.load(f)

    # 다른 실행에서 나온 JSON 처럼 반복 수 합이 다르면 오류
    summary["set_summary"][2]["reps"] = 2
    assert raises(ValueError, adapter.set_results_from_files, SAMPLE_CSV, _write_json(summary))

    # 통증 목록 개수가 세트 수와 다르면 오류
    assert raises(ValueError, adapter.set_results_from_files, SAMPLE_CSV, SAMPLE_JSON, None, [0, 0])

    # 목표가 어디에도 없으면 오류
    summary = dict(summary, target=None)
    summary["set_summary"][2]["reps"] = 3
    assert raises(ValueError, adapter.set_results_from_files, SAMPLE_CSV, _write_json(summary))


def test_adapter_reps_detail_without_csv():

    import adapter

    summary = {
        "target": {"angle_range_deg": [105, 115]},
        "set_summary": [
            {"set": 1, "reps": 2, "stability_score": 90.0, "pose_confidence": 0.95,
             "reps_detail": [{"rep": 1, "min_knee": 110.0}, {"rep": 2, "min_knee": 111.0}]},
        ],
    }

    results = adapter.set_results_from_files(None, _write_json(summary))   # angles.csv 없이

    assert results[0].rep_min_knee_deg == [110.0, 111.0]

    # 새 형식은 세트별 신뢰도로 표시, angles.csv 출처 표시는 없음
    assert results[0].source["pose_confidence"] == adapter.SRC_POSE_SET
    assert results[0].source["rep_min_knee_deg"] == adapter.SRC_REPS_DETAIL


def test_adapter_end_to_end():

    if not _has_numpy():
        return

    import adapter

    state = ar.default_state("squat").state

    for s in adapter.set_results_from_files(SAMPLE_CSV, SAMPLE_JSON):
        step = ar.next_target(state, s)
        state = step.state

    assert step.decision.decision in ar.DECISIONS


# ======================================================================
# LLM 코칭용 context.json
# ======================================================================

def test_pain_level_from_0_10():

    import llm_context as lc

    assert [lc.pain_level_from_0_10(v) for v in (0, 1, 3, 3.5, 4, 10)] == [0, 1, 1, 1, 2, 2]
    assert lc.pain_level_from_0_10(None) is None                       # 정보 없음은 그대로

    assert raises(ValueError, lc.pain_level_from_0_10, 11)
    assert raises(ValueError, lc.pain_level_from_0_10, -1)
    assert raises(ValueError, lc.pain_level_from_0_10, True)

    # 바꾼 값은 개인화 입력으로 그대로 쓸 수 있음
    s = ar.SetResult(target_rom_used=60, pain_level=lc.pain_level_from_0_10(5))
    assert s.pain_level == ar.PAIN_STOP


def _context_log(pains_0_10):
    """세트마다 통증(0~10)을 바꿔 넣으며 엔진을 돌린 세션 로그."""

    import llm_context as lc

    log = ar.SessionLog.start("squat", ar.METHOD_FUZZY, ar.DEFAULT_PARAMS, session_id="ctx")
    state = _pipeline_state()

    for i, pain in enumerate(pains_0_10, start=1):
        s = _set(**GOOD, pain=lc.pain_level_from_0_10(pain), idx=i)
        state = ar.run_set(state, s, log=log).state

    return log


def test_coach_context_shape():

    import llm_context as lc

    log = _context_log([0, 0, 2])
    ctx = lc.build_coach_context(log, pain_0_10=[0, 0, 2], pain_area="무릎", user={"level": "초보"})

    assert ctx["user"] == {"level": "초보"}
    assert ctx["history"] == []                                        # 지금은 비워 둠

    # LLM 에는 0~10 값을 그대로, 세션에서 가장 높은 값으로
    assert ctx["pain_report"] == {"reported": True, "area": "무릎", "level_0_10": 2}

    p = ctx["personalization"]
    last = log.entries[-1]["decision"]

    assert p["decision"] == last["decision"]
    assert p["next_angle_range_deg"] == last["next_angle_range_deg"]
    assert [x["set_index"] for x in p["sets"]] == [1, 2, 3]
    assert p["stopped"] is False

    # 세트별 목표 범위: 그 세트에서 쓴 목표 기준 (세트마다 다를 수 있음)
    for x, e in zip(p["sets"], log.entries):
        assert x["target_angle_range_deg"] == e["evaluation"]["angle_range_deg"]
        assert x["target_angle_range_deg"][0] <= x["target_angle_deg"] <= x["target_angle_range_deg"][1]

    assert json.dumps(ctx, allow_nan=False)


def test_coach_context_pain_cases():

    import llm_context as lc

    # 통증 4 이상 -> 개인화는 stop, LLM 에는 4 이상 그대로 (두 파트 모두 중단)
    log = _context_log([0, 6])
    ctx = lc.build_coach_context(log, pain_0_10=[0, 6])

    assert ctx["personalization"]["stopped"] is True
    assert ctx["pain_report"]["level_0_10"] == 6

    # 통증 없음 -> reported False, 부위는 넣지 않음
    ctx = lc.build_coach_context(_context_log([0]), pain_0_10=0, pain_area="무릎")
    assert ctx["pain_report"] == {"reported": False, "area": None, "level_0_10": 0}

    # 통증 정보가 없으면 pain_report 를 넣지 않음
    ctx = lc.build_coach_context(_context_log([None]), pain_0_10=[None])
    assert "pain_report" not in ctx

    # 세트가 없는 로그
    empty = ar.SessionLog.start("squat", ar.METHOD_FUZZY, ar.DEFAULT_PARAMS)
    assert "personalization" not in lc.build_coach_context(empty)

    assert raises(ValueError, lc.build_coach_context, empty, [3, 12])


def test_coach_context_save():

    import llm_context as lc

    ctx = lc.build_coach_context(_context_log([0, 0]), pain_0_10=0)
    path = os.path.join(tempfile.mkdtemp(), "context.json")
    lc.save_coach_context(ctx, path)

    with open(path, encoding="utf-8") as f:
        assert json.load(f) == ctx


if __name__ == "__main__":

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

    for t in tests:
        t()
        print("통과:", t.__name__)

    print(f"\n{len(tests)}개 테스트 모두 통과")

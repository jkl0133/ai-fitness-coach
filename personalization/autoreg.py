"""autoreg.py
FitCue 개인화(Target ROM 자가조정) 진입점 — 세트 결과를 받아 다음 세트의 목표 ROM을 정한다.

바깥(테스트, 앱 연동 코드)에서는 `import autoreg as ar` 하나로 모든 기능을 쓴다.
실제 구현은 아래 파일에 나뉘어 있고, 이 파일은 그 이름들을 다시 내보낸다.

  models.py    데이터 구조 + 고정값 (SetResult, SetEvaluation, PersonalState, Decision, SessionLog ...)
  params.py    조정 가능한 파라미터 (DEFAULT_PARAMS, make_params)
  evaluate.py  각도 <-> ROM 변환, 반복 달성률, evaluate_set
  baseline.py  캘리브레이션, stable_rom·cap 계산
  adjust.py    규칙 기반 (비교 기준) / 0차 Sugeno 퍼지 (기본 방식)
  autoreg.py   결정 파이프라인 (next_target, run_set)

참조 방향은 한쪽으로만 흐른다:
  autoreg -> baseline -> evaluate -> models, params
  autoreg -> adjust              -> models, params

- 표준 라이브러리만 사용한다 (numpy·cv2·mediapipe 불필요) -> 테스트와 앱 이식이 쉽다.
- ROM 표현: ROM = 180 - 최저 무릎 내각(도). ROM이 커지면 목표 무릎각은 작아진다(더 깊이 앉음).
- 안정성 점수(stability_score)와 포즈 신뢰도(pose_confidence)는 다른 파트가 계산한 값을 그대로 받는다.
- observed_max_rom / stable_rom 은 측정·수행 품질 기준의 값일 뿐, 의학적으로 안전이 검증된 ROM이 아니다.

[사용 예]
    result = ar.calibrate("squat", calib_sets)              # 또는 ar.default_state("squat")
    state = result.state

    log = ar.SessionLog.start("squat", ar.METHOD_FUZZY, ar.DEFAULT_PARAMS)
    log.add_calibration(result)

    step = ar.run_set(state, set_result, log=log)            # 세트가 끝날 때마다
    state = step.state
    step.decision.next_angle_range_deg                       # 다음 세트 목표 각도 범위 (step5 --target 형식)

    state.save("state.json");  log.save("session.json")
"""
import copy
import math

from models import (                       # noqa: F401  (다시 내보내기용)
    CALIB_DEFAULT,
    CALIB_INSUFFICIENT,
    CALIB_OK,
    CALIB_PAIN,
    CODE_ADJUSTED,
    CODE_EXCLUDED_POSE,
    CODE_EXCLUDED_REPS,
    CODE_EXCLUDED_STABILITY,
    CODE_PAIN_DISCOMFORT,
    CODE_PAIN_STOP,
    CODE_PAIN_UNKNOWN,
    CODE_SEVERE,
    CODE_TREND_HOLD,
    DECISIONS,
    EXCLUDED,
    FLAG_CLAMPED_CAP,
    FLAG_CLAMPED_MAX_DELTA,
    FLAG_CLAMPED_MIN,
    FLAG_LATE_CALIBRATED,
    FLAG_STABLE_ROM_RAISED,
    FLAG_TARGET_MISMATCH,
    LOG_VERSION,
    MAINTAIN,
    METHOD_FUZZY,
    METHOD_RULE,
    METHODS,
    MISSING_NO_REP_DATA,
    MISSING_NO_VALID_REPS,
    PAIN_DISCOMFORT,
    PAIN_LEVELS,
    PAIN_NONE,
    PAIN_STOP,
    PROGRESS,
    QUALITY_NO_VALID_REPS,
    QUALITY_PAIN_REPORTED,
    QUALITY_PAIN_UNKNOWN,
    QUALITY_POSE_LOW,
    QUALITY_POSE_MISSING,
    QUALITY_STABILITY_LOW,
    QUALITY_STABILITY_MISSING,
    REGRESS,
    RULE_HIGH_BOTH,
    RULE_LOW_ACHIEVEMENT,
    RULE_LOW_STABILITY,
    RULE_MAINTAIN,
    RULES,
    STANDING_KNEE_DEG,
    STATE_VERSION,
    STOP,
    CalibrationResult,
    Decision,
    DeltaResult,
    PersonalState,
    SessionLog,
    SetEvaluation,
    SetResult,
    StepResult,
    json_safe,
)

from params import (                       # noqa: F401
    DEFAULT_PARAMS,
    make_params,
)

from evaluate import (                     # noqa: F401
    angle_range_from_rom,
    evaluate_set,
    knee_from_rom,
    rep_achievement,
    rom_from_knee,
)

from baseline import (                     # noqa: F401
    FLAG_BELOW_ABS_MIN,
    FLAG_CAPPED_BY_ABS_MAX,
    FLAG_LOWERED_TO_MEASURED,
    calibrate,
    cap_from_stable,
    check_stable_quality,
    default_state,
    stable_rom_from,
    usable_roms,
)

from adjust import (                       # noqa: F401
    MEMBERSHIP_LABELS,
    fuzzy_delta,
    memberships,
    rule_delta,
    trapezoid,
)


EPS = 1e-9   # 부동소수점 비교 여유


# ======================================================================
# 결정 파이프라인
# ======================================================================

def next_target(state, set_result, method=METHOD_FUZZY, params=None):
    """세트 1개 결과 -> 다음 세트 목표. 입력 state 는 바꾸지 않고 새 상태를 StepResult 에 담아 돌려준다.

    ① 통증       2 -> stop (목표 감소를 기록하고 종료)
                 1 -> 변화량 = min(계산값, -pain_decrease_rom), 연속 조건 없이 적용
                 None -> 증가 금지
    ② 평가 가능  포즈 신뢰도 결측·낮음 / 반복 결측 / 안정성 결측 -> excluded (목표 유지)
    ③ 변화량     method 에 따라 fuzzy_delta 또는 rule_delta
    ④ 연속 경향  증가는 증가 방향이 progress_streak 세트 연속일 때만,
                 감소는 감소 방향이 regress_streak 세트 연속이거나 안정성 < severe_stability 일 때만
    ⑤ 최대 변화량 |변화량| <= max_delta_per_set
    ⑥ 상·하한    min(abs_min_rom, 현재 목표) <= 다음 목표 <= target_cap_rom
    ⑦ 결정       최종 변화량의 부호로 progress / maintain / regress
    ⑧ 상태 갱신  observed_max_rom, stable_rom(한 번에 최대 max_delta_per_set 만큼만 상승), 이력

    평가(달성률)는 세트에 실제로 쓰인 target_rom_used 로 하고,
    다음 목표는 상태의 current_target_rom 에서 계산한다 (다르면 target_mismatch 표시).
    """

    p = params or DEFAULT_PARAMS

    if method not in METHODS:
        raise ValueError(f"method 는 {METHODS} 중 하나: {method!r}")

    if not isinstance(state, PersonalState) or not isinstance(set_result, SetResult):
        raise TypeError("state 는 PersonalState, set_result 는 SetResult 여야 함")

    new = copy.deepcopy(state)
    current = state.current_target_rom
    pain = set_result.pain_level

    evaluation = evaluate_set(set_result, p)

    reason = dict(
        code=None,
        method=method,
        set_index=set_result.set_index,
        achievement_rate=evaluation.achievement_rate,
        stability_score=set_result.stability_score,
        pose_confidence=set_result.pose_confidence,
        pain_level=pain,
        raw_delta=None,
        steps={},
        streak={},
        flags=[],
        source=dict(set_result.source),
    )

    if abs(set_result.target_rom_used - current) > EPS:
        reason["flags"].append(FLAG_TARGET_MISMATCH)

    excluded_code = _exclusion_code(set_result, evaluation, p)

    if excluded_code:
        reason["excluded"] = excluded_code

    # 측정값을 믿을 수 있으면 통증·결정과 관계없이 관측 최대는 갱신한다 (참고용)
    _update_observed_max(new, set_result, evaluation, p)

    # ---- ① 통증(2): 중단 ----
    if pain == PAIN_STOP:

        delta = -p["pain_decrease_rom"]

        reason["code"] = CODE_PAIN_STOP
        reason["steps"]["after_pain"] = delta

        return _finish(new, state, set_result, evaluation, None, STOP, delta, -1, reason, p)

    # ---- ② 평가 불가: excluded (단, 불편함이 보고되면 감소는 적용) ----
    if excluded_code and pain != PAIN_DISCOMFORT:

        reason["code"] = excluded_code

        return _finish(new, state, set_result, evaluation, None, EXCLUDED, 0.0, None, reason, p)

    # ---- ③ 변화량 계산 ----
    delta_result = None

    if excluded_code:
        raw = 0.0                                   # 평가는 못 했지만 불편함 보고로 계속 진행

    else:
        fn = fuzzy_delta if method == METHOD_FUZZY else rule_delta
        delta_result = fn(evaluation.achievement_rate, set_result.stability_score, p)

        raw = delta_result.delta
        reason["rule"] = delta_result.rule

    reason["raw_delta"] = raw
    delta = raw

    # ---- ① 통증(1)·미입력 ----
    pain_override = False

    if pain == PAIN_DISCOMFORT:
        delta = min(delta, -p["pain_decrease_rom"])
        pain_override = True
        reason["code"] = CODE_PAIN_DISCOMFORT

    elif pain is None and p["pain_unknown_blocks_increase"] and delta > 0:
        delta = 0.0
        reason["code"] = CODE_PAIN_UNKNOWN

    reason["steps"]["after_pain"] = delta

    # ---- ④ 연속 세트 경향 (통증으로 인한 감소는 건너뜀) ----
    direction = -1 if pain_override else _direction(raw, p)
    up, down = _streaks(state.history, direction)

    reason["streak"] = dict(direction=direction, up=up, down=down)

    if not pain_override:

        if delta > 0 and up < p["progress_streak"]:
            delta = 0.0
            reason["code"] = reason["code"] or CODE_TREND_HOLD

        elif delta < 0:

            if set_result.stability_score < p["severe_stability"]:
                reason["code"] = reason["code"] or CODE_SEVERE

            elif down < p["regress_streak"]:
                delta = 0.0
                reason["code"] = reason["code"] or CODE_TREND_HOLD

    reason["steps"]["after_trend"] = delta

    # ---- ⑤ 세트당 최대 변화량 ----
    limit = p["max_delta_per_set"]

    if abs(delta) > limit:
        delta = math.copysign(limit, delta)
        reason["flags"].append(FLAG_CLAMPED_MAX_DELTA)

    reason["steps"]["after_max_delta"] = delta

    # ---- ⑥~⑧ ----
    return _finish(new, state, set_result, evaluation, delta_result, None, delta, direction, reason, p)


def run_set(state, set_result, log=None, method=METHOD_FUZZY, params=None):
    """next_target 을 실행하고, log(SessionLog)가 있으면 세트 기록을 남긴다."""

    step = next_target(state, set_result, method, params)

    if log is not None:
        log.add_step(set_result, step, state_before=state)

    return step


# ======================================================================
# 결정 파이프라인 내부 함수
# ======================================================================

def _exclusion_code(set_result, evaluation, p):
    """평가할 수 없는 세트면 excluded 코드, 아니면 None."""

    conf = set_result.pose_confidence

    if conf is None or conf < p["pose_conf_min"]:
        return CODE_EXCLUDED_POSE

    if not evaluation.valid:
        return CODE_EXCLUDED_REPS

    if set_result.stability_score is None:
        return CODE_EXCLUDED_STABILITY

    return None


def _direction(raw_delta, p):
    """변화량의 방향. 절댓값이 trend_deadband 이하면 0 (방향 없음)."""

    if raw_delta > p["trend_deadband"]:
        return 1

    if raw_delta < -p["trend_deadband"]:
        return -1

    return 0


def _streaks(history, current_direction):
    """이번 세트를 포함해, 끝에서부터 같은 방향이 몇 세트 이어졌는지 (증가, 감소). excluded 세트는 건너뜀."""

    directions = [h["direction"] for h in history if not h.get("excluded")]
    directions.append(current_direction)

    def trailing(value):

        n = 0

        for d in reversed(directions):
            if d != value:
                break
            n += 1

        return n

    return trailing(1), trailing(-1)


def _update_observed_max(new, set_result, evaluation, p):
    """포즈 신뢰도를 통과하고 반복 데이터가 있으면 관측 최대 ROM 갱신."""

    conf = set_result.pose_confidence

    if conf is None or conf < p["pose_conf_min"] or not evaluation.valid:
        return

    roms = usable_roms(evaluation)

    if roms:
        new.observed_max_rom = max(new.observed_max_rom or 0.0, max(roms))


def _update_baseline(new, set_result, evaluation, excluded_code, p, flags):
    """품질 조건을 통과한 세트로 stable_rom·상한을 갱신. 이력에 남길 quality_roms 를 돌려준다.

    - 캘리브레이션된 사용자: 이번 세트 중앙값이 더 크면 올리되 한 번에 max_delta_per_set 까지만. 자동으로 내리지 않는다.
    - 기본값으로 시작한 사용자: 품질 통과 반복을 이력에 모아 calib_min_reps 이상이 되면 그때 캘리브레이션.
    """

    if excluded_code:
        return []

    ok, _ = check_stable_quality(set_result, evaluation, p)

    if not ok:
        return []

    roms = usable_roms(evaluation)

    # ---- 캘리브레이션된 사용자 ----
    if new.calibrated and new.stable_rom is not None:

        candidate = stable_rom_from(roms)

        if candidate > new.stable_rom + EPS:
            new.stable_rom = min(candidate, new.stable_rom + p["max_delta_per_set"])
            new.target_cap_rom = max(new.target_cap_rom, cap_from_stable(new.stable_rom, p))
            flags.append(FLAG_STABLE_ROM_RAISED)

        return []

    # ---- 기본값으로 시작한 사용자: 늦은 캘리브레이션 ----
    pooled = [r for h in new.history for r in h.get("quality_roms", [])] + roms

    if len(pooled) >= p["calib_min_reps"]:
        new.stable_rom = stable_rom_from(pooled)
        new.calibrated = True
        new.target_cap_rom = max(cap_from_stable(new.stable_rom, p), new.current_target_rom)
        flags.append(FLAG_LATE_CALIBRATED)
        return []

    return roms


def _finish(new, state_before, set_result, evaluation, delta_result, fixed_decision,
            delta, direction, reason, p):
    """⑥ 상·하한 -> ⑦ 결정 -> ⑧ 상태 갱신·이력. 모든 경로가 여기서 끝난다."""

    current = state_before.current_target_rom

    # ---- ⑥ 상·하한 (이번 세트의 상한은 갱신 전 값) ----
    lower = min(p["abs_min_rom"], current)
    upper = state_before.target_cap_rom

    nxt = current + delta

    if nxt > upper + EPS:
        nxt = upper
        reason["flags"].append(FLAG_CLAMPED_CAP)

    if nxt < lower - EPS:
        nxt = lower
        reason["flags"].append(FLAG_CLAMPED_MIN)

    final = nxt - current
    reason["steps"]["after_bounds"] = final

    # ---- ⑦ 결정 ----
    if fixed_decision is not None:
        kind = fixed_decision
    elif final > EPS:
        kind = PROGRESS
    elif final < -EPS:
        kind = REGRESS
    else:
        kind = MAINTAIN

    reason["code"] = reason["code"] or CODE_ADJUSTED

    # ---- ⑧ 상태 갱신 ----
    new.current_target_rom = nxt

    quality_roms = _update_baseline(new, set_result, evaluation, reason.get("excluded"), p, reason["flags"])

    new.add_history(
        dict(
            set_index=set_result.set_index,
            decision=kind,
            excluded=(kind == EXCLUDED),
            direction=direction,
            raw_delta=reason["raw_delta"],
            delta=final,
            achievement_rate=evaluation.achievement_rate,
            stability_score=set_result.stability_score,
            pain_level=set_result.pain_level,
            quality_roms=quality_roms,
        ),
        p["history_size"],
    )

    decision = Decision(
        decision=kind,
        delta_rom=final,
        next_target_rom=nxt,
        next_target_angle_deg=knee_from_rom(nxt),
        next_angle_range_deg=angle_range_from_rom(nxt, p),
        reason=json_safe(reason),
    )

    return StepResult(state=new, decision=decision, evaluation=evaluation, delta=delta_result)

"""baseline.py
개인 기준값(observed_max_rom, stable_rom, target_cap_rom) 계산과 초기 개인화(캘리브레이션).

  check_stable_quality   세트의 반복을 stable_rom 계산에 써도 되는지 판단   (캘리브레이션·세트별 갱신 공통)
  usable_roms            세트에서 기준값 계산에 쓸 수 있는 반복 ROM 목록    (캘리브레이션·세트별 갱신 공통)
  stable_rom_from        반복 ROM 목록 -> stable_rom (중앙값)              (캘리브레이션·세트별 갱신 공통)
  cap_from_stable        stable_rom -> 목표 확장 상한                     (캘리브레이션·세트별 갱신 공통)
  default_state          캘리브레이션 없이 기본값으로 시작
  calibrate              캘리브레이션 세트 -> 초기 PersonalState

- observed_max_rom 은 측정된 최대치(참고용)이며 상한 계산에 쓰지 않는다.
- stable_rom 은 품질 조건을 통과한 반복의 중앙값이다. 한 번 무리해서 깊이 앉은 반복이 기준을 끌어올리지 않는다.
- 두 값 모두 의학적으로 안전이 검증된 ROM이 아니다.
"""
import statistics

from evaluate import evaluate_set
from models import (
    CALIB_DEFAULT,
    CALIB_INSUFFICIENT,
    CALIB_OK,
    CALIB_PAIN,
    PAIN_NONE,
    PAIN_STOP,
    QUALITY_NO_VALID_REPS,
    QUALITY_PAIN_REPORTED,
    QUALITY_PAIN_UNKNOWN,
    QUALITY_POSE_LOW,
    QUALITY_POSE_MISSING,
    QUALITY_STABILITY_LOW,
    QUALITY_STABILITY_MISSING,
    CalibrationResult,
    PersonalState,
    SetResult,
)
from params import DEFAULT_PARAMS


# reason["flags"] 에 기록하는 보조 표시
FLAG_BELOW_ABS_MIN = "below_abs_min"             # stable_rom 이 절대 하한보다 작음 (목표는 그대로 둠)
FLAG_CAPPED_BY_ABS_MAX = "capped_by_abs_max"     # 목표가 절대 상한에 걸려 잘림
FLAG_LOWERED_TO_MEASURED = "lowered_to_measured" # 반복 부족이지만 측정값이 기본값보다 낮아 측정값 사용


# ======================================================================
# 공통 함수 (캘리브레이션, 세트마다 기준값 갱신)
# ======================================================================

def usable_roms(evaluation):
    """기준값 계산에 쓸 수 있는 반복 ROM 목록.

    결측 반복과 ROM 0 이하(선 자세에서 거의 안 내려간 반복)는 제외한다.
    """

    return [r for r in evaluation.rep_rom if r is not None and r > 0]


def check_stable_quality(set_result, evaluation, params=None):
    """세트의 반복을 stable_rom 계산에 써도 되는지 판단.

    아래 조건을 모두 만족해야 통과한다. 결측은 탈락으로 본다.
      - 포즈 신뢰도 >= pose_conf_min
      - 통증 = 0 (미입력 None 도 탈락)
      - 안정성 >= stable_min_stability
      - 쓸 수 있는 반복이 1개 이상

    반환: (통과 여부, 탈락 이유 목록)   예) (False, ["low_pose_confidence", "pain_unknown"])
    """

    p = params or DEFAULT_PARAMS

    reasons = []

    # ---- 포즈 신뢰도 ----
    conf = set_result.pose_confidence

    if conf is None:
        reasons.append(QUALITY_POSE_MISSING)
    elif conf < p["pose_conf_min"]:
        reasons.append(QUALITY_POSE_LOW)

    # ---- 통증 ----
    pain = set_result.pain_level

    if pain is None:
        reasons.append(QUALITY_PAIN_UNKNOWN)
    elif pain != PAIN_NONE:
        reasons.append(QUALITY_PAIN_REPORTED)

    # ---- 안정성 ----
    stability = set_result.stability_score

    if stability is None:
        reasons.append(QUALITY_STABILITY_MISSING)
    elif stability < p["stable_min_stability"]:
        reasons.append(QUALITY_STABILITY_LOW)

    # ---- 반복 데이터 ----
    if not usable_roms(evaluation):
        reasons.append(QUALITY_NO_VALID_REPS)

    return (not reasons, reasons)


def stable_rom_from(roms):
    """반복 ROM 목록 -> stable_rom (중앙값). 빈 목록이면 ValueError."""

    if not roms:
        raise ValueError("stable_rom 을 계산할 반복이 없음")

    return float(statistics.median(roms))


def cap_from_stable(stable_rom, params=None):
    """목표 확장 상한 = min(stable_rom + cap_margin_rom, abs_max_rom). observed_max_rom 은 쓰지 않는다."""

    p = params or DEFAULT_PARAMS

    return min(stable_rom + p["cap_margin_rom"], p["abs_max_rom"])


# ======================================================================
# 기본값으로 시작
# ======================================================================

def _uncalibrated_target_and_cap(target_rom, params):
    """캘리브레이션 없이 시작할 때의 (목표, 상한). 상한 = 목표 + cap_margin_rom (절대 상한 이내)."""

    cap = min(target_rom + params["cap_margin_rom"], params["abs_max_rom"])
    target = min(target_rom, cap)

    return target, cap


def default_state(exercise, params=None):
    """캘리브레이션 없이 기본 목표(default_target_rom)로 시작하는 상태."""

    p = params or DEFAULT_PARAMS

    target, cap = _uncalibrated_target_and_cap(p["default_target_rom"], p)

    state = PersonalState(
        exercise=exercise,
        current_target_rom=target,
        target_cap_rom=cap,
        calibrated=False,
    )

    reason = dict(
        code=CALIB_DEFAULT,
        target_rom=target,
        target_cap_rom=cap,
    )

    return CalibrationResult(state=state, reason=reason)


# ======================================================================
# 캘리브레이션
# ======================================================================

def calibrate(exercise, calib_sets, params=None):
    """캘리브레이션 세트들 -> 초기 PersonalState.

    calib_sets: SetResult 목록. 캘리브레이션은 '편안한 만큼' 수행하므로
                target_rom_used 에는 default_target_rom 을 넣어 두면 된다 (결과에 영향 없음).

    1. 세트마다 evaluate_set 으로 쓸 수 있는 반복 ROM 추출
    2. observed_max_rom = 포즈 신뢰도를 통과한 세트의 반복 중 최댓값 (참고용)
    3. 품질 조건을 통과한 세트의 반복만 stable_rom 후보로 모음
    4. 후보 >= calib_min_reps 이고 통증(2) 보고가 없으면
           stable_rom = 중앙값, 목표 = stable_rom, 상한 = cap_from_stable
       아니면
           목표 = default_target_rom. 단 후보가 1개 이상이고 그 중앙값이 더 낮으면 중앙값 사용
           (근거가 부족할 때는 목표를 낮추는 방향만 허용)
           stable_rom = None, 상한 = 목표 + cap_margin_rom
    """

    p = params or DEFAULT_PARAMS

    calib_sets = list(calib_sets)

    for s in calib_sets:
        if not isinstance(s, SetResult):
            raise TypeError(f"calib_sets 항목은 SetResult 여야 함: {type(s).__name__}")

    # ---- 1~3. 세트별 반복 ROM 수집 ----
    measured_roms = []   # 포즈 신뢰도 통과 세트의 반복 -> observed_max_rom
    stable_roms = []     # 품질 조건 통과 세트의 반복 -> stable_rom 후보
    rejected_sets = []

    n_reps_total = 0
    pain_stop = False

    for i, s in enumerate(calib_sets, start=1):

        evaluation = evaluate_set(s, p)
        roms = usable_roms(evaluation)

        n_reps_total += evaluation.n_reps_total

        if s.pain_level == PAIN_STOP:
            pain_stop = True

        if s.pose_confidence is not None and s.pose_confidence >= p["pose_conf_min"]:
            measured_roms.extend(roms)

        ok, reasons = check_stable_quality(s, evaluation, p)

        if ok:
            stable_roms.extend(roms)
        else:
            set_index = s.set_index if s.set_index is not None else i
            rejected_sets.append(dict(set_index=set_index, reasons=reasons))

    observed_max = max(measured_roms) if measured_roms else None

    flags = []

    # ---- 4-a. 정상 캘리브레이션 ----
    if len(stable_roms) >= p["calib_min_reps"] and not pain_stop:

        stable = stable_rom_from(stable_roms)
        cap = cap_from_stable(stable, p)
        target = min(stable, cap)

        if stable < p["abs_min_rom"]:
            flags.append(FLAG_BELOW_ABS_MIN)

        if target < stable:
            flags.append(FLAG_CAPPED_BY_ABS_MAX)

        code = CALIB_OK
        calibrated = True

    # ---- 4-b. 기본값 사용 (반복 부족 또는 통증 보고) ----
    else:

        stable = None
        target = p["default_target_rom"]

        if stable_roms:
            measured = stable_rom_from(stable_roms)

            if measured < target:
                target = measured
                flags.append(FLAG_LOWERED_TO_MEASURED)

        target, cap = _uncalibrated_target_and_cap(target, p)

        code = CALIB_PAIN if pain_stop else CALIB_INSUFFICIENT
        calibrated = False

    state = PersonalState(
        exercise=exercise,
        current_target_rom=target,
        target_cap_rom=cap,
        observed_max_rom=observed_max,
        stable_rom=stable,
        calibrated=calibrated,
    )

    reason = dict(
        code=code,
        n_sets=len(calib_sets),
        n_reps_total=n_reps_total,
        n_reps_used=len(stable_roms),
        stable_rom=stable,
        observed_max_rom=observed_max,
        target_rom=target,
        target_cap_rom=cap,
        rejected_sets=rejected_sets,
        flags=flags,
    )

    if pain_stop:
        reason["stop_recommended"] = True

    return CalibrationResult(state=state, reason=reason)

"""evaluate.py
각도 <-> ROM 변환, 반복 달성률, 세트 평가. 결정(증가·유지·감소)은 내리지 않는다.

  rom_from_knee / knee_from_rom / angle_range_from_rom   각도 <-> ROM 변환
  rep_achievement                                         반복 1회 달성률
  evaluate_set -> SetEvaluation                           세트 1개 요약 (규칙·퍼지 입력, 목표 도달 비율·부족량)
"""
import math
import statistics

from models import (
    MISSING_NO_REP_DATA,
    MISSING_NO_VALID_REPS,
    STANDING_KNEE_DEG,
    SetEvaluation,
    check_positive,
)
from params import DEFAULT_PARAMS


# ======================================================================
# 각도 <-> ROM 변환
# ======================================================================

def rom_from_knee(min_knee_deg):
    """최저 무릎 내각 -> ROM. 180° 이상(완전히 선 상태)이면 0 이하가 될 수 있다. NaN 은 NaN."""

    return STANDING_KNEE_DEG - float(min_knee_deg)


def knee_from_rom(rom):
    """ROM -> 무릎 내각. rom_from_knee 의 역변환."""

    return STANDING_KNEE_DEG - float(rom)


def angle_range_from_rom(target_rom, params=None):
    """목표 ROM -> 목표 무릎각 허용 범위 [low, high] (내각, 도).

    step5 의 --target LOW HIGH 와 같은 단위·순서다.
    무릎각은 0~180° 를 벗어나지 않도록 자른다.
    """

    p = params or DEFAULT_PARAMS

    center = knee_from_rom(target_rom)
    tol = p["angle_tol_deg"]

    low = max(0.0, center - tol)
    high = min(STANDING_KNEE_DEG, center + tol)

    return [low, high]


# ======================================================================
# 달성률
# ======================================================================

def rep_achievement(achieved_rom, target_rom):
    """반복 1회 달성률 = min(achieved_rom / target_rom, 1.0), 0~1.

    - target_rom 이 0 이하이거나 유한하지 않으면 ValueError.
    - achieved_rom 이 0 이하(선 자세에서 거의 안 내려감)면 0.
    - achieved_rom 이 NaN 이면 NaN (결측 반복. 호출하는 쪽에서 제외한다).
    """

    target_rom = check_positive("target_rom", target_rom)
    achieved_rom = float(achieved_rom)

    if math.isnan(achieved_rom):
        return float("nan")

    if achieved_rom <= 0:
        return 0.0

    return min(achieved_rom / target_rom, 1.0)


# ======================================================================
# 세트 평가
# ======================================================================

def evaluate_set(set_result, params=None):
    """SetResult -> SetEvaluation.

    반복별 데이터가 없거나 유효한 반복이 0개면 값을 만들지 않고 valid=False 로 돌려준다.
    (이 경우 결정 파이프라인(autoreg.next_target)에서 excluded 로 처리한다.)
    """

    p = params or DEFAULT_PARAMS

    target_rom = set_result.target_rom_used
    target_angle = knee_from_rom(target_rom)
    angle_range = angle_range_from_rom(target_rom, p)

    knees = set_result.rep_min_knee_deg

    # ---- 반복별 데이터 자체가 없음 ----
    if knees is None:
        return _invalid_evaluation(MISSING_NO_REP_DATA, target_rom, target_angle, angle_range,
                                   rep_rom=[], rep_ach=[], n_total=0)

    # ---- 반복별 ROM·달성률 (원본 순서 유지, 결측은 None) ----
    rep_rom = []
    rep_ach = []

    for knee in knees:

        if math.isnan(knee):
            rep_rom.append(None)
            rep_ach.append(None)
            continue

        rom = rom_from_knee(knee)

        rep_rom.append(rom)
        rep_ach.append(rep_achievement(rom, target_rom))

    valid_rom = [r for r in rep_rom if r is not None]
    valid_ach = [a for a in rep_ach if a is not None]

    n_total = len(knees)

    # ---- 유효한 반복이 하나도 없음 ----
    if not valid_rom:
        return _invalid_evaluation(MISSING_NO_VALID_REPS, target_rom, target_angle, angle_range,
                                   rep_rom=rep_rom, rep_ach=rep_ach, n_total=n_total)

    # ---- 목표 도달 (ROM 기준. 목표보다 더 깊이 앉은 반복도 도달로 센다) ----
    eps = 1e-9   # 부동소수점 오차 때문에 '정확히 목표'가 미달로 판정되지 않도록

    n_reached = sum(1 for r in valid_rom if r >= target_rom - eps)

    # ---- 목표 도달 비율·부족량 (목표가 과한지 판단할 때 사용) ----
    reach_rate = n_reached / len(valid_rom)
    shortfall_rom = target_rom - statistics.median(valid_rom)

    return SetEvaluation(
        valid=True,
        missing_reason=None,

        target_rom=target_rom,
        target_angle_deg=target_angle,
        angle_range_deg=angle_range,

        rep_rom=rep_rom,
        rep_achievement=rep_ach,

        n_reps_total=n_total,
        n_reps_valid=len(valid_rom),
        n_reps_missing=n_total - len(valid_rom),
        n_reached=n_reached,

        reach_rate=reach_rate,
        shortfall_rom=shortfall_rom,

        achievement_rate=statistics.fmean(valid_ach),
        rom_mean=statistics.fmean(valid_rom),
        rom_std=statistics.pstdev(valid_rom),
        rom_min=min(valid_rom),
        rom_max=max(valid_rom),
    )


def _invalid_evaluation(reason, target_rom, target_angle, angle_range, rep_rom, rep_ach, n_total):
    """평가 불가 세트의 SetEvaluation. 통계 값은 모두 None (임의로 채우지 않음)."""

    return SetEvaluation(
        valid=False,
        missing_reason=reason,

        target_rom=target_rom,
        target_angle_deg=target_angle,
        angle_range_deg=angle_range,

        rep_rom=rep_rom,
        rep_achievement=rep_ach,

        n_reps_total=n_total,
        n_reps_valid=0,
        n_reps_missing=n_total,
        n_reached=0,

        reach_rate=None,
        shortfall_rom=None,

        achievement_rate=None,
        rom_mean=None,
        rom_std=None,
        rom_min=None,
        rom_max=None,
    )

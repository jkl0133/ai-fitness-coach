"""adjust.py
세트 1개의 달성률·안정성 점수 -> 목표 ROM 변화량 (제한 적용 전).

  rule_delta    규칙 기반. 퍼지와 비교하기 위한 기준이자 검증 도구
  fuzzy_delta   0차 Sugeno 퍼지. 엔진 기본 방식
  trapezoid / memberships   퍼지 소속함수

두 함수는 입력·출력(DeltaResult)이 같아서 결정 파이프라인(autoreg.next_target)에서 바꿔 끼울 수 있다.

여기서는 '이번 세트 하나'만 보고 판단한다. 아래는 결정 파이프라인(autoreg.next_target)이 공통으로 처리한다.
  - 통증·포즈 신뢰도·데이터 결측 (안전 조건)
  - 최근 여러 세트의 경향 (연속 성공·실패)
  - 세트당 최대 변화량, 개인 상한, 절대 상·하한
"""
from models import (
    METHOD_FUZZY,
    METHOD_RULE,
    RULE_HIGH_BOTH,
    RULE_LOW_ACHIEVEMENT,
    RULE_LOW_STABILITY,
    RULE_MAINTAIN,
    RULES,
    DeltaResult,
    check_optional_number,
)
from params import DEFAULT_PARAMS


# ======================================================================
# 입력 검사
# ======================================================================

def _check_inputs(achievement_rate, stability_score):
    """두 입력 모두 값이 있어야 한다. 결측은 결정 파이프라인이 미리 excluded 로 거르므로 여기 오면 잘못된 호출이다."""

    achievement = check_optional_number("achievement_rate", achievement_rate, 0.0, 1.0)
    stability = check_optional_number("stability_score", stability_score, 0.0, 100.0)

    if achievement is None or stability is None:
        raise ValueError("achievement_rate, stability_score 는 결측일 수 없음 (결측 세트는 결정 파이프라인에서 excluded)")

    return achievement, stability


# ======================================================================
# 규칙 기반
# ======================================================================

def rule_delta(achievement_rate, stability_score, params=None):
    """규칙 기반 변화량. 위에서부터 순서대로 확인하고 처음 맞는 규칙 하나만 적용한다.

      Rule 1  안정성 < rule_stability_low                                -> out_decrease
      Rule 2  달성률 < rule_achievement_low                              -> out_small_decrease
      Rule 3  달성률 >= rule_achievement_high AND 안정성 >= rule_stability_high -> out_small_increase
      Rule 4  그 외                                                       -> out_maintain

    안정성을 먼저 본다. 자세가 무너진 상태에서는 달성률이 높아도 목표를 늘리면 안 된다.
    '낮음'은 기준값 미만, '높음'은 기준값 이상이다.
    """

    p = params or DEFAULT_PARAMS

    achievement, stability = _check_inputs(achievement_rate, stability_score)

    # ---- 규칙 선택 (순서가 우선순위) ----
    if stability < p["rule_stability_low"]:
        rule = RULE_LOW_STABILITY
        delta = p["out_decrease"]

    elif achievement < p["rule_achievement_low"]:
        rule = RULE_LOW_ACHIEVEMENT
        delta = p["out_small_decrease"]

    elif achievement >= p["rule_achievement_high"] and stability >= p["rule_stability_high"]:
        rule = RULE_HIGH_BOTH
        delta = p["out_small_increase"]

    else:
        rule = RULE_MAINTAIN
        delta = p["out_maintain"]

    # ---- 퍼지와 같은 형식: 적용된 규칙만 1.0 ----
    activations = {name: (1.0 if name == rule else 0.0) for name in RULES}

    return DeltaResult(
        method=METHOD_RULE,
        delta=float(delta),
        inputs=dict(achievement_rate=achievement, stability_score=stability),
        activations=activations,
        rule=rule,
    )


# ======================================================================
# 퍼지 소속함수
# ======================================================================

MEMBERSHIP_LABELS = ("low", "mid", "high")   # 낮음 / 보통 / 높음


def trapezoid(x, a, b, c, d):
    """사다리꼴 소속함수. 0~1 을 돌려준다.

        1 ┤        b───────c
          │      ╱           ╲
        0 ┤────a               d────
           a~b 상승, b~c 소속도 1, c~d 하강, 그 밖은 0

    a == b (왼쪽 끝이 세워진 '낮음'), c == d (오른쪽 끝이 세워진 '높음') 도 0으로 나누지 않고 처리한다.
    꼭짓점이 a <= b <= c <= d 순서가 아니면 ValueError.
    """

    if not a <= b <= c <= d:
        raise ValueError(f"사다리꼴 꼭짓점은 a <= b <= c <= d 여야 함: {(a, b, c, d)}")

    if b <= x <= c:
        return 1.0

    if a < x < b:
        return (x - a) / (b - a)

    if c < x < d:
        return (d - x) / (d - c)

    return 0.0


def memberships(x, mf):
    """값 하나 -> {"low": .., "mid": .., "high": ..}.  mf 는 params 의 mf_achievement / mf_stability."""

    return {label: trapezoid(x, *mf[label]) for label in MEMBERSHIP_LABELS}


# ======================================================================
# 0차 Sugeno 퍼지
# ======================================================================

def fuzzy_delta(achievement_rate, stability_score, params=None):
    """0차 Sugeno 퍼지 변화량. rule_delta 와 입력·출력이 같다.

    1. 소속도:   달성률·안정성을 낮음/보통/높음 소속도(0~1)로 바꾼다.
    2. 활성도:   Rule 1  안정성 낮음                     = 안정성.low
                 Rule 2  달성률 낮음                     = 달성률.low
                 Rule 3  달성률 높음 AND 안정성 높음     = min(달성률.high, 안정성.high)
                 Rule 4  그 외 (유지)                    = 1 - max(Rule 1~3)
    3. 가중평균: 변화량 = Σ(활성도 × 출력값) / Σ(활성도)

    - Rule 4 를 1 - max 로 두면 활성도 합이 항상 1 이상이라 0으로 나누지 않는다.
    - 결과는 출력값들의 가중평균이므로 항상 out_decrease ~ out_small_increase 사이다.
    - 안정성·달성률이 둘 다 낮으면 Rule 1·2 의 평균이 된다 (규칙 기반처럼 안정성이 우선하지 않음).
      안전 쪽은 결정 파이프라인의 severe_stability·연속 실패 판단이 따로 막는다.
    """

    p = params or DEFAULT_PARAMS

    achievement, stability = _check_inputs(achievement_rate, stability_score)

    # ---- 1. 소속도 ----
    ach_m = memberships(achievement, p["mf_achievement"])
    stab_m = memberships(stability, p["mf_stability"])

    # ---- 2. 규칙 활성도 ----
    w_low_stability = stab_m["low"]
    w_low_achievement = ach_m["low"]
    w_high_both = min(ach_m["high"], stab_m["high"])
    w_maintain = 1.0 - max(w_low_stability, w_low_achievement, w_high_both)

    activations = {
        RULE_LOW_STABILITY: w_low_stability,
        RULE_LOW_ACHIEVEMENT: w_low_achievement,
        RULE_HIGH_BOTH: w_high_both,
        RULE_MAINTAIN: w_maintain,
    }

    # ---- 3. 규칙별 출력값의 가중평균 ----
    outputs = {
        RULE_LOW_STABILITY: p["out_decrease"],
        RULE_LOW_ACHIEVEMENT: p["out_small_decrease"],
        RULE_HIGH_BOTH: p["out_small_increase"],
        RULE_MAINTAIN: p["out_maintain"],
    }

    total = sum(activations.values())
    delta = sum(activations[r] * outputs[r] for r in RULES) / total

    # 가장 강한 규칙 (같으면 RULES 순서상 앞의 것)
    rule = max(RULES, key=lambda r: activations[r])

    return DeltaResult(
        method=METHOD_FUZZY,
        delta=float(delta),
        inputs=dict(achievement_rate=achievement, stability_score=stability),
        activations=activations,
        rule=rule,
        detail=dict(
            memberships=dict(achievement=ach_m, stability=stab_m),
            outputs=outputs,
        ),
    )

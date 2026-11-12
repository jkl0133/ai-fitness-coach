"""llm_context.py
LLM 코칭(LLM_coaching/coach.py)에 넘길 context.json 을 만든다.

coach.py 는 세트 요약 JSON 과 context.json 을 읽는다. context.json 을 만드는 곳이 없어서 개인화에서 만든다.

  pain_level_from_0_10   앱 통증 입력(0~10) -> 개인화 통증(0/1/2)
  build_coach_context    세션 로그(SessionLog) + 통증 + 사용자 정보 -> context.json 내용 (dict)
  save_coach_context     context.json 저장

[context.json 형식]
  coach.py 가 원래 읽는 값
    user          사용자 정보 (닉네임, 수준, 목표 등). 앱에서 넘겨받은 값이 있을 때만 채운다
    pain_report   {"reported", "area", "level_0_10"}. 앱의 0~10 값을 그대로 넘긴다 (세션에서 가장 높은 값)
    history       이전 세션 기록. 지금은 비워 둔다 ([])
  개인화가 더하는 값
    personalization  마지막 결정, 다음 목표 각도, 세트별 결정 (coach.py 가 읽도록 바뀌기 전에는 쓰이지 않는다)
      sets[]         세트마다 결정, 이유, 그 세트에서 쓴 목표 각도·목표 범위, 다음 목표 각도.
                     세트마다 목표가 다를 수 있으므로, 세트별 평가는 세션 목표 하나 대신
                     target_angle_range_deg 와 세트 요약의 reps_detail 을 비교하면 된다.

[통증]
  앱은 0~10 으로 받는다. LLM 에는 그대로 넘기고, 개인화(SetResult.pain_level)에는 0/1/2 로 바꿔 넣는다.
    0      -> 0 (없음)
    1 ~ 3  -> 1 (약간 불편)
    4 이상 -> 2 (통증, 중단)      coach.py 도 4 이상이면 중단하므로 두 파트의 중단 기준이 같다
  통증 정보가 없으면(None) 개인화에는 None 을 넣고, context.json 에서는 pain_report 를 넣지 않는다.
"""
import json

from models import STOP, json_safe
from params import DEFAULT_PARAMS


PAIN_SCALE_MAX = 10


# ======================================================================
# 통증 변환
# ======================================================================

def pain_level_from_0_10(level, params=None):
    """앱 통증 입력(0~10) -> 개인화 통증(0/1/2). None 은 None (정보 없음). 범위 밖이면 ValueError."""

    p = params or DEFAULT_PARAMS

    if level is None:
        return None

    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 <= level <= PAIN_SCALE_MAX:
        raise ValueError(f"통증은 0~{PAIN_SCALE_MAX} 또는 None 이어야 함: {level!r}")

    if level >= p["pain_scale_stop_min"]:
        return 2

    if level >= p["pain_scale_discomfort_min"]:
        return 1

    return 0


# ======================================================================
# context.json
# ======================================================================

def _pain_report(pain_0_10, pain_area):
    """세트별(또는 세션) 통증 0~10 -> coach.py 의 pain_report. 정보가 없으면 None."""

    if pain_0_10 is None:
        return None

    values = pain_0_10 if isinstance(pain_0_10, (list, tuple)) else [pain_0_10]
    known = [v for v in values if v is not None]

    if not known:
        return None

    for v in known:
        pain_level_from_0_10(v)                     # 범위 검사

    worst = max(known)

    return dict(
        reported=worst > 0,
        area=pain_area if worst > 0 else None,
        level_0_10=worst,
    )


def _personalization_summary(log):
    """세션 로그 -> 개인화 결과 요약 (마지막 결정, 다음 목표, 세트별 결정)."""

    entries = log.entries

    if not entries:
        return None

    sets = []

    for e in entries:

        d = e["decision"]

        sets.append(dict(
            set_index=e["set_index"],
            decision=d["decision"],
            code=d["reason"]["code"],
            target_angle_deg=e["evaluation"]["target_angle_deg"],
            target_angle_range_deg=e["evaluation"]["angle_range_deg"],   # 이 세트에서 쓴 목표 범위 [low, high]
            next_target_angle_deg=d["next_target_angle_deg"],
        ))

    last = entries[-1]["decision"]

    return dict(
        decision=last["decision"],
        reason_code=last["reason"]["code"],
        flags=last["reason"]["flags"],
        next_target_rom=last["next_target_rom"],
        next_target_angle_deg=last["next_target_angle_deg"],
        next_angle_range_deg=last["next_angle_range_deg"],
        stopped=any(s["decision"] == STOP for s in sets),
        sets=sets,
    )


def build_coach_context(log, pain_0_10=None, pain_area=None, user=None):
    """세션 로그 + 통증 + 사용자 정보 -> context.json 내용 (dict).

    log:        이번 세션의 SessionLog
    pain_0_10:  앱 통증 입력 0~10. 세트별 목록이나 숫자 하나. 세션에서 가장 높은 값을 넘긴다.
    pain_area:  통증 부위 (앱 입력, 선택)
    user:       사용자 정보 dict (앱 입력, 선택)
    """

    ctx = dict(
        _설명="개인화 모듈(personalization/llm_context.py)이 만든 값. coach.py 의 --context 로 넘긴다",
        user=dict(user or {}),
        history=[],                                 # 이전 세션 기록: 지금은 비워 둔다
    )

    pain = _pain_report(pain_0_10, pain_area)

    if pain is not None:
        ctx["pain_report"] = pain

    summary = _personalization_summary(log)

    if summary is not None:
        ctx["personalization"] = summary

    return json_safe(ctx)


def save_coach_context(ctx, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ctx, f, ensure_ascii=False, indent=2, allow_nan=False)

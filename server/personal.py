"""개인화(Target ROM 자가조정) 연결.  personalization/ 폴더의 코드를 수정하지 않고 import 해서 쓴다.

  세트 결과 -> next_target() -> 다음 세트 목표 각도 범위

서버는 사용자 상태를 저장하지 않는다 (저장 위치는 팀 협의 전: PERSONALIZATION_INTEGRATION_NOTES.md #7).
대신 브라우저가 세트마다 받은 state(JSON)를 들고 있다가 다음 세트 요청에 같이 보낸다.
-> 한 번의 운동(세션) 안에서만 이어지고, 다음 날 운동으로는 이어지지 않는다.
"""
import copy
import math
import sys
from pathlib import Path

# personalization 폴더는 서로 flat import(from models import ...)를 하므로 경로에 넣는다.
# 다른 모듈 이름을 가리지 않도록 맨 뒤에 붙인다.
_P = str(Path(__file__).resolve().parent.parent / "personalization")
if _P not in sys.path:
    sys.path.append(_P)

from adapter import set_result_from_summary, target_rom_from_summary  # noqa: E402
from autoreg import next_target                                        # noqa: E402
from baseline import default_state                                     # noqa: E402
from evaluate import angle_range_from_rom                              # noqa: E402
from llm_context import pain_level_from_0_10                           # noqa: E402
from models import PersonalState, json_safe, STANDING_KNEE_DEG         # noqa: E402,F401
from params import DEFAULT_PARAMS, make_params                         # noqa: E402,F401

MAX_SETS = 30
DEEP_MARGIN_DEG = 30        # 목표 깊이보다 이만큼 이상 더 깊이 앉으면 '너무 깊음' 경고 (판정은 O 그대로, 경고만)


# 운동별로 목표를 이 무릎각(내각) 아래로 내리지 않는다. 런지는 앞무릎 약 90° 가 정상 깊이라 목표가 90° 밑으로 내려가지 않게 한다.
MIN_ANGLE = {"lunge": 90.0}


def max_rom(exercise: str | None):
    """운동별 목표 ROM 상한 (= 180 - 최소 무릎각).  제한이 없으면 None."""
    a = MIN_ANGLE.get(exercise)
    return None if a is None else STANDING_KNEE_DEG - a


def params_for(exercise: str | None, **extra):
    m = max_rom(exercise)
    return make_params(**extra, **({} if m is None else {"abs_max_rom": min(m, DEFAULT_PARAMS["abs_max_rom"])}))


def clamp_state(state: PersonalState, exercise: str | None) -> PersonalState:
    """예전에 저장된 상태가 운동별 상한을 넘었으면 상한으로 맞춘다 (제자리 수정)."""
    m = max_rom(exercise)
    if m is not None:
        state.current_target_rom = min(state.current_target_rom, m)
        state.target_cap_rom = min(state.target_cap_rom, m)
    return state


def initial_state(exercise: str, target) -> PersonalState:
    """사용자가 처음 정한 목표 [low, high] 의 가운데를 시작 목표로 하는 상태 (캘리브레이션 없이 시작)."""
    if target:
        rom = STANDING_KNEE_DEG - (target[0] + target[1]) / 2.0
        m = max_rom(exercise)
        params = params_for(exercise, default_target_rom=rom if m is None else min(rom, m))
    else:
        params = params_for(exercise) if max_rom(exercise) is not None else DEFAULT_PARAMS
    return clamp_state(default_state(exercise, params).state, exercise)


def state_from_dict(d: dict) -> PersonalState:
    try:
        return PersonalState.from_dict(d)
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        raise ValueError(f"개인화 상태 형식이 올바르지 않습니다: {e}")


def pain_level(pain_0_10):
    """앱 통증 0~10 -> 개인화 0/1/2.  입력이 없으면(None) 0 으로 본다 ('통증 보고 없음').
    (엔진은 None 이면 목표 증가를 막으므로, 화면에 통증 입력 버튼이 있는 지금은 미입력 = 없음으로 처리한다.)"""
    return pain_level_from_0_10(0 if pain_0_10 is None else pain_0_10)


def depth_of(rng) -> float:
    """목표 범위 [low, high] -> 목표 깊이(가운데 값).  화면은 이 값 하나만 입력받고, 서버에는 깊이±5 범위로 보낸다."""
    return (float(rng[0]) + float(rng[1])) / 2.0


def _message(decision: str, code, rng) -> str:
    r = f"{int(math.floor(depth_of(rng) + 0.5))}° 이하"
    if decision == "stop":
        return "통증이 보고되어 오늘 운동은 여기서 멈추는 것을 권장합니다."
    if decision == "excluded":
        return f"측정이 불안정해 이번 세트는 반영하지 않고 목표({r})를 유지합니다."
    if decision == "progress":
        return f"안정적으로 수행했어요. 다음 세트 목표를 {r}로 조금 더 깊게 올립니다."
    if decision == "regress":
        if code == "pain_discomfort":
            return f"불편함이 보고되어 다음 세트 목표를 {r}로 낮춥니다(더 얕게)."
        if code == "severe_instability":
            return f"자세가 많이 흔들려 다음 세트 목표를 {r}로 낮춥니다(더 얕게)."
        return f"다음 세트 목표를 {r}로 낮춥니다(더 얕게)."
    if code == "trend_hold":
        return f"변화를 한 세트 더 확인한 뒤 조정합니다. 목표 {r} 유지."
    return f"이번 목표가 적절해요. 다음 세트도 {r} 유지."


def step_sets(summary: dict, state: PersonalState, pain_0_10=None, exercise: str | None = None):
    """세션 요약의 세트를 차례로 엔진에 넣는다.  (새 상태, 세트별 결정 목록)
    exercise 에 최소 무릎각이 정해져 있으면(MIN_ANGLE) 목표가 그 각도 밑으로 내려가지 않는다."""
    exercise = exercise or getattr(state, "exercise", None)
    params = params_for(exercise) if max_rom(exercise) is not None else None
    state = clamp_state(copy.deepcopy(state), exercise)
    sets = summary.get("set_summary") or []
    target_rom = target_rom_from_summary(summary) or state.current_target_rom
    level = pain_level(pain_0_10)
    source = {"pain_level": "assumed_none"} if pain_0_10 is None else None
    out = []
    for entry in sets[:MAX_SETS]:
        sr = set_result_from_summary(entry, target_rom, pain_level=level, source=source)
        prev_rom = state.current_target_rom
        step = next_target(state, sr, params=params) if params else next_target(state, sr)
        state = step.state
        d = step.decision
        prev_depth = math.floor(depth_of(angle_range_from_rom(prev_rom)) + 0.5)    # 이번 세트에 적용했던 목표 깊이
        rng = [int(math.floor(float(x) + 0.5)) for x in d.next_angle_range_deg]   # 정수(반올림). 화면 표시·다음 세트 기준과 같은 값
        out.append(json_safe(dict(
            set=entry.get("set"), decision=d.decision, code=d.reason.get("code"), flags=d.reason.get("flags", []),
            delta_rom=round(d.delta_rom, 1), next_angle_range_deg=rng, next_depth_deg=int(math.floor(depth_of(rng) + 0.5)),
            next_target_angle_deg=round(float(d.next_target_angle_deg), 1),
            achievement_rate=step.evaluation.achievement_rate,
            message=_message(d.decision, d.reason.get("code"), rng))))
        floor = MIN_ANGLE.get(exercise)
        if floor is not None and d.decision == "progress" and depth_of(rng) <= floor:      # 최소 깊이에 닿아 더 올릴 수 없음
            last = out[-1]
            if prev_depth <= floor:
                last.update(decision="maintain", code="at_floor",
                            message=f"안정적으로 수행했어요. 목표 깊이 {int(floor)}° 이하는 정상 깊이라 더 깊게 올리지 않고 유지합니다.")
            else:
                last["message"] = f"안정적으로 수행했어요. 다음 세트 목표를 {int(floor)}° 이하로 올립니다. 정상 깊이라 여기서 더 깊게 올리지 않아요."
    return state, out


def for_upload(summary: dict, exercise: str, saved_state: dict | None = None):
    """업로드·CSV 분석 결과에 붙일 개인화 블록. 세트들을 차례로 평가한 뒤 '다음 세트 목표'를 낸다.
    saved_state 가 있으면(로그인한 사용자의 저장된 상태) 거기서 이어서 계산한다.
    반환: (블록 또는 None, 새 상태 dict 또는 None).  실패해도 분석 전체를 막지 않는다."""
    try:
        target = (summary.get("target") or {}).get("angle_range_deg")
        state = state_from_dict(saved_state) if saved_state else initial_state(exercise, target)
        new_state, decs = step_sets(summary, state, None, exercise)
        if not decs:
            return None, None
        return dict(decs[-1], sets=decs), json_safe(new_state.to_dict())
    except Exception:
        import traceback
        traceback.print_exc()
        return None, None


def range_of_state(state: dict, exercise: str | None = None):
    """저장된 상태의 현재 목표 -> 화면에 보여 줄 목표 각도 범위 [low, high] (정수, 내각)."""
    st = clamp_state(state_from_dict(state), exercise or state.get("exercise"))
    return [int(math.floor(float(x) + 0.5)) for x in angle_range_from_rom(st.current_target_rom)]


def merge_summaries(summaries: list) -> dict:
    """세트별로 따로 만든 요약들을 한 세션 요약으로 합친다 (coach.py 입력).
    세트·반복 번호는 이어서 다시 매기고, 세트마다 쓴 목표는 target_angle_range_deg 로 남긴다.
    target 은 세트들의 목표 범위를 모두 포함하는 범위(합집합)로 둔다: coach.py 는 세션 전체에 목표 범위
    하나만 쓰므로, 세트마다 목표가 다를 때 다른 세트의 정상 동작을 '깊이 부족/너무 깊음'으로 잘못 지적하지 않기 위해서다."""
    if not isinstance(summaries, list) or not summaries:
        raise ValueError("summaries 는 비어 있지 않은 목록이어야 합니다.")
    if len(summaries) > MAX_SETS:
        raise ValueError(f"세트가 너무 많습니다 (최대 {MAX_SETS}).")
    sets, events, lows, highs, frames, miss_w, jit = [], [], [], [], 0, 0.0, []
    n_set = rep_off = 0
    for s in summaries:
        if not isinstance(s, dict) or not isinstance(s.get("set_summary"), list):
            raise ValueError("각 요약에 set_summary 목록이 필요합니다.")
        rng = (s.get("target") or {}).get("angle_range_deg")
        if rng:
            lows.append(rng[0]); highs.append(rng[1])
        remap, max_rep = {}, 0
        for e in s["set_summary"]:
            e = copy.deepcopy(e)
            n_set += 1
            remap[e.get("set")] = n_set
            e["set"] = n_set
            if rng:
                e["target_angle_range_deg"] = list(rng)
            for r in e.get("reps_detail", []) or []:
                max_rep = max(max_rep, r.get("rep", 0))
                r["rep"] = r.get("rep", 0) + rep_off
            sets.append(e)
        for ev in s.get("events", []) or []:
            ev = dict(ev)
            ev["set"] = remap.get(ev.get("set"), ev.get("set"))
            if isinstance(ev.get("rep"), (int, float)):
                ev["rep"] += rep_off
            events.append(ev)
        rep_off += max_rep
        q = s.get("quality") or {}
        f = q.get("frames") or 0
        frames += f
        miss_w += (q.get("missing_rate") or 0.0) * f
        if q.get("jitter_deg") is not None:
            jit.append(q["jitter_deg"])
    first = summaries[0]
    merged = {k: v for k, v in first.items() if k not in ("set_summary", "events", "target", "quality")}
    if lows:
        tgt = dict(first.get("target") or {})
        tgt["angle_range_deg"] = [min(lows), max(highs)]
        merged["target"] = tgt
    merged["set_summary"], merged["events"] = sets, events
    merged["quality"] = dict(frames=frames, missing_rate=round(miss_w / frames, 3) if frames else 0.0,
                             jitter_deg=round(sum(jit) / len(jit), 2) if jit else None)
    return merged


def coach_context(pers: list) -> dict:
    """세트별 결정 목록 -> context.json 의 personalization 항목 (llm_context._personalization_summary 와 같은 모양).
    coach.py 가 아직 이 항목을 읽지 않으므로(연동 노트 #9) 지금은 코칭 문구에 반영되지 않는다."""
    pers = [p for p in pers if isinstance(p, dict)][:MAX_SETS]
    if not pers:
        return {}
    last = pers[-1]
    keys = ("set", "decision", "code", "next_angle_range_deg", "next_depth_deg", "next_target_angle_deg")
    return json_safe(dict(
        decision=last.get("decision"), reason_code=last.get("code"), flags=last.get("flags", []),
        next_angle_range_deg=last.get("next_angle_range_deg"), next_target_angle_deg=last.get("next_target_angle_deg"),
        stopped=any(p.get("decision") == "stop" for p in pers),
        sets=[{k: p.get(k) for k in keys} for p in pers]))


def add_depth_fields(summary: dict) -> dict:
    """세트 요약에 한쪽 판정용 필드를 채운다 (제자리 수정).
    reach_reps : 목표 깊이 이하까지 내려간 횟수 (step5 가 이미 넣었으면 그대로 둔다)
    deep_reps  : 목표 깊이보다 DEEP_MARGIN_DEG 이상 더 깊이 내려간 횟수 -> 화면에 '너무 깊어요' 경고만 띄운다"""
    top = (summary.get("target") or {}).get("angle_range_deg")
    for e in summary.get("set_summary") or []:
        rng = e.get("target_angle_range_deg") or top
        if not rng:
            continue
        d = depth_of(rng)
        mins = [r["min_knee"] for r in e.get("reps_detail") or [] if isinstance(r.get("min_knee"), (int, float))]
        if "reach_reps" not in e:
            e["reach_reps"] = int(sum(m <= d for m in mins))
        e["deep_reps"] = int(sum(m < d - DEEP_MARGIN_DEG for m in mins))
    return summary


def for_coach(summary: dict) -> dict:
    """coach.py 에 넘길 요약 사본.  coach.py 는 한쪽 판정(목표 깊이 이하 = 달성, 30° 넘게 깊으면 '너무 깊게',
    목표 깊이보다 얕으면 '깊이 부족')으로 바뀌었고, 목표 깊이는 target 의 `target_depth_deg` 키에서 읽는다.
    키가 없으면 angle_range_deg 의 위쪽 값(hi)을 깊이로 쓰는데, 서버는 `깊이 ± 5°` 범위를 쓰므로 hi 가 깊이보다 5° 얕다 -> 키를 직접 넣는다.
    세션 전체에 깊이 하나만 읽으므로 세트마다 목표가 다르면 가장 얕은(너그러운) 목표 깊이를 쓴다 (연동 노트 #11).
    달성 횟수(reach_reps)는 coach.py 가 세트 요약의 값을 우선 쓰므로 비어 있으면 채운다."""
    out = copy.deepcopy(summary)
    add_depth_fields(out)
    top = (out.get("target") or {}).get("angle_range_deg")
    depths = [depth_of(e.get("target_angle_range_deg") or top)
              for e in out.get("set_summary") or [] if (e.get("target_angle_range_deg") or top)]
    if not depths and top:
        depths = [depth_of(top)]
    if depths and isinstance(out.get("target"), dict):
        out["target"]["target_depth_deg"] = max(depths)
    return out

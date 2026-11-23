"""
FitCue - LLM 코칭 피드백 생성 예제

입력:  fitcue-data/step5_session_summary.py 가 만든 session_summary.json  (+ 선택: 사용자 정보 context.json)
흐름:  [1] 안전 체크(통증이면 LLM 호출 전에 차단)
       [2] 촬영 품질 체크(pose_confidence 낮으면 자세 코칭 대신 재촬영 안내)
       [3] 규칙 엔진: step5 수치 → 위험 플래그 (자세 판단은 LLM이 아니라 여기서)
       [4] LLM에 '분석 결과'만 전달해 자연어 코칭 생성
       [5] JSON 검증 후 출력

사용법:
    python coach.py sample_session_summary.json --context sample_context.json            # mock (API 키 불필요)
    python coach.py sample_session_summary.json --context sample_context.json --provider claude
    python coach.py ../fitcue-data/session_summary.json                                   # step5 결과 바로 사용

※ 각도는 step5와 같은 '내각' 기준 (서 있으면 180°, 숫자가 클수록 덜 앉은 것)
※ 런지(exercise: "lunge")는 앞무릎 각도 기준이고, events 에 런지 전용 type(front_foot/trunk_sway/return)이 추가로 들어옴
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system_prompt.md").read_text(encoding="utf-8")

try:  # .env 파일이 있으면 읽기 (선택)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

# ---- 기준값 (팀 합의 전 초기값) ----
PAIN_STOP_LEVEL = 4        # 통증 0~10 중 이 값 이상이면 중단 안내 (LLM 호출 안 함)
MIN_POSE_CONFIDENCE = 0.6  # 이보다 낮은 세트는 자세 판단에서 제외 (PORTING_SPEC 9장의 가정값과 동일)
FATIGUE_DEG = 8.0          # 세트 안에서 뒤 2회 평균 최저각이 앞 2회보다 이만큼 커지면(덜 앉으면) 피로 패턴
TOO_DEEP_MARGIN = 30.0     # 최저 무릎각이 '목표 깊이 - 이 값'보다 작으면(30° 넘게 깊으면) '너무 깊게' 경고

# ---- 런지 기준 (앞무릎 내각) ----
LUNGE_START_TARGET = 100.0  # 요약에 목표가 없을 때 쓰는 시작 목표
LUNGE_MIN_TARGET = 90.0     # 이보다 깊은 목표는 안내하지 않음(목표가 더 작게 들어와도 90°로 올림)

# 런지 전용 이벤트(step5 events). 감지 기준값은 직접 찍은 몇 세트로만 맞춘 임시값이라 문구는 단정하지 않는다.
#   type: (플래그 이름, {cause: 설명})  ※ 딕셔너리 순서 = 부상 위험이 큰 순서
LUNGE_EVENTS = {
    "front_foot": ("앞발 불안정", {"heel": "앞발 뒤꿈치가 들림",
                                  "slide": "앞발이 미끄러짐"}),
    "trunk_sway": ("몸통 흔들림", {"range": "한 회차 안에서 몸통 각도 변화가 큼",
                                  "sudden": "몸통 각도가 갑자기 바뀜",
                                  "shake": "몸통이 방향을 자주 바꾸며 흔들림"}),
    "return": ("복귀 불안정", {"trunk": "올라올 때 몸통이 흔들림",
                              "foot": "올라온 뒤 두 발 간격이 달라짐"}),
}


# ---------------------------------------------------------------------------
# [1] 안전 체크
# ---------------------------------------------------------------------------
def safety_check(ctx: dict) -> dict | None:
    pain = ctx.get("pain_report") or {}
    if pain.get("reported") and pain.get("level_0_10", 0) >= PAIN_STOP_LEVEL:
        return {
            "summary": "통증이 보고되어 오늘 운동은 여기서 멈추는 것을 권장합니다.",
            "good_points": [],
            "corrections": [],
            "next_session": "통증이 사라진 뒤 목표 각도를 낮춰 다시 시작합니다.",
            "alternative_exercise": None,
            "encouragement": "무리하지 않는 것도 실력입니다. 통증이 계속되면 전문가와 상담하세요.",
            "stopped_by_rule": "pain",
        }
    return None


# ---------------------------------------------------------------------------
# [2]+[3] step5 요약 → 분석 결과
# ---------------------------------------------------------------------------
DEPTH_KEYS = ("depth_deg", "target_depth_deg", "knee_depth_deg", "angle_deg")


def get_target_depth(summary: dict) -> float | None:
    """목표 깊이(무릎 내각, 도). 최저 무릎각이 이 값 이하면 달성.
    새 형식: target 에 값 하나 / 이전 형식: angle_range_deg [lo, hi] 이면 hi 를 목표 깊이로 사용."""
    t = summary.get("target")
    if isinstance(t, (int, float)):
        return float(t)
    t = t or {}
    for k in DEPTH_KEYS:
        if t.get(k) is not None:
            return float(t[k])
    rng = t.get("angle_range_deg")
    return float(rng[1]) if rng else None


def get_reach_reps(s: dict, depth: float | None) -> int | None:
    """세트의 목표 깊이 달성 횟수. step5 의 reach_reps 를 우선 쓰고, 없으면 reps_detail 로 계산."""
    if s.get("reach_reps") is not None:
        return s["reach_reps"]
    if depth is None:
        return None
    return sum(1 for r in s.get("reps_detail", []) if r["min_knee"] <= depth)


def is_lunge(summary_or_analysis: dict) -> bool:
    return str(summary_or_analysis.get("exercise") or "").lower() == "lunge"


def lunge_event_flags(events: list) -> tuple[list, dict]:
    """런지 이벤트 → 플래그 문자열 목록, 원인별 횟수.
    플래그 예: '앞발 불안정(front_foot): [2, 4]회차 - 앞발 뒤꿈치가 들림(heel) 2회 [임시 기준]'"""
    flags, counts = [], {}
    for etype, (name, causes) in LUNGE_EVENTS.items():
        evs = [e for e in events if e.get("type") == etype]
        if not evs:
            continue
        cause_n = {}
        for e in evs:
            for c in e.get("cause") or []:
                cause_n[c] = cause_n.get(c, 0) + 1
        # 많이 나온 원인부터 (mock 은 첫 번째 원인으로 문구를 고름)
        ordered = sorted(cause_n.items(), key=lambda kv: -kv[1])
        detail = ", ".join(f"{causes.get(c, c)}({c}) {n}회" for c, n in ordered) or "원인 정보 없음"
        reps = sorted({e["rep"] for e in evs})
        flags.append(f"{name}({etype}): {reps}회차 - {detail} [임시 기준]")
        counts[etype] = {"events": len(evs), "causes": dict(ordered)}
    return flags, counts


def analyze(summary: dict, ctx: dict) -> dict:
    lunge = is_lunge(summary)
    depth = get_target_depth(summary)
    if lunge:
        depth = max(depth if depth is not None else LUNGE_START_TARGET, LUNGE_MIN_TARGET)

    sets = summary.get("set_summary", [])
    used = [s for s in sets if (s.get("pose_confidence") or 0) >= MIN_POSE_CONFIDENCE and s.get("reps")]
    skipped = [s["set"] for s in sets if s not in used]

    rep_mins = [(s["set"], r["rep"], r["min_knee"]) for s in used for r in s.get("reps_detail", [])]
    events = [e for e in summary.get("events", []) if e["set"] not in skipped]

    flags = []  # 부상 위험이 큰 순서로 추가
    # (a) 피로로 인한 자세 무너짐: 세트 후반으로 갈수록 덜 앉음 + 흔들림/멈춤
    fatigue = []
    for s in used:
        d = [r["min_knee"] for r in s.get("reps_detail", [])]
        if len(d) >= 4 and (sum(d[-2:]) / 2) - (sum(d[:2]) / 2) >= FATIGUE_DEG:
            fatigue.append(f"{s['set']}세트 {d[0]}°→{d[-1]}°")
    if fatigue:
        what = "앞무릎 최저각이 커짐(덜 굽힘)" if lunge else "최저 무릎각이 커짐(덜 앉음)"
        flags.append(f"피로 패턴: 세트 후반으로 갈수록 {what} - {', '.join(fatigue)}")
    # (a-2) 런지 전용: 앞발 → 몸통 → 복귀 순 (스쿼트에서는 이 type 들을 보지 않음)
    event_counts = {}
    if lunge:
        lf, event_counts = lunge_event_flags(events)
        flags.extend(lf)
    tremor = [e["rep"] for e in events if e["type"] == "tremor"]
    pause = [e["rep"] for e in events if e["type"] == "pause"]
    if tremor:
        flags.append(f"흔들림(tremor): {tremor}회차")
    if pause:
        flags.append(f"중간 멈춤(pause): {pause}회차")
    # (b) 목표 깊이 기준 (내각: 클수록 얕음)
    #     스쿼트 - 깊이 부족: 최저각 > 목표 깊이 / 너무 깊게: 최저각 < 목표 깊이 - 30°
    #     런지   - 굽힘 부족: 앞무릎 최저각 > 목표 / 과하게 굽힘: 앞무릎 최저각 < 목표 - 30° (스쿼트와 같은 기준)
    #     (너무 깊은 회차도 횟수는 달성으로 세고 경고만)
    deep_limit = None
    if depth is not None:
        deep_limit = depth - TOO_DEEP_MARGIN      # 스쿼트·런지 모두: 목표보다 30° 넘게 깊으면 (목표 90°이면 60° 미만)
        too_deep = [rep for _, rep, m in rep_mins if m < deep_limit]
        too_shallow = [rep for _, rep, m in rep_mins if m > depth]
        if lunge:
            if too_deep:
                flags.append(f"앞무릎 과하게 굽힘: {too_deep}회차 (앞무릎 최저각 < {deep_limit:g}°, 목표보다 {TOO_DEEP_MARGIN:g}° 초과)")
            if too_shallow:
                flags.append(f"앞무릎 굽힘 부족: {too_shallow}회차 (앞무릎 최저각 > 목표 {depth:g}°)")
        else:
            if too_deep:
                flags.append(f"너무 깊게 앉음: {too_deep}회차 (최저각 < {deep_limit:g}°, 목표 깊이보다 {TOO_DEEP_MARGIN:g}° 초과)")
            if too_shallow:
                flags.append(f"깊이 부족: {too_shallow}회차 (최저각 > 목표 깊이 {depth:g}°)")

    total = sum(s["reps"] for s in used)
    per_set_reach = {s["set"]: get_reach_reps(s, depth) for s in used}
    reach = sum(v or 0 for v in per_set_reach.values())
    history = ctx.get("history", [])
    rate = round(reach / total, 2) if total and depth is not None else None
    prev = history[-1] if history else {}
    prev_rate = prev.get("reach_rate", prev.get("in_range_rate"))  # 예전 기록(in_range_rate)도 읽음
    mins = [m for *_, m in rep_mins]
    return {
        "exercise": summary.get("exercise"),
        "angle_definition": "앞무릎 내각(서 있으면 180°, 작을수록 많이 굽힘)" if lunge
                            else "내각(서 있으면 180°, 작을수록 깊게 앉음)",
        "target_depth_deg": depth,
        "too_deep_limit_deg": deep_limit,
        "total_reps": total,
        "reach_reps": reach if depth is not None else None,
        "reach_rate": rate,
        "knee_min_avg_deg": round(sum(mins) / len(mins), 1) if mins else None,
        "per_set": [{"set": s["set"], "reps": s["reps"], "reach_reps": per_set_reach[s["set"]],
                     "stability_score": s.get("stability_score")} for s in used],
        "skipped_sets_low_confidence": skipped,
        "flags": flags,
        **({"lunge_events": event_counts} if lunge else {}),  # 런지 이벤트 type별 횟수·원인 (임시 기준값)
        "trend": {"previous": history,
                  "reach_rate_change": round(rate - prev_rate, 2)
                  if rate is not None and prev_rate is not None else None},
    }


def quality_stop(analysis: dict) -> dict | None:
    if analysis["total_reps"] == 0:
        return {
            "summary": "자세를 판단할 수 있는 반복이 인식되지 않았습니다.",
            "good_points": [],
            "corrections": [{"issue": "카메라 인식 부족",
                             "cue": "몸 전체가 측면으로 보이도록 2~3m 거리에서 밝은 곳에서 다시 촬영하세요",
                             "evidence": f"pose_confidence {MIN_POSE_CONFIDENCE} 미만 세트: {analysis['skipped_sets_low_confidence']}"}],
            "next_session": "촬영 환경을 바꿔 같은 운동을 다시 시도합니다.",
            "alternative_exercise": None,
            "encouragement": "환경만 맞추면 바로 정확하게 분석할 수 있어요.",
            "stopped_by_rule": "low_confidence",
        }
    return None


# ---------------------------------------------------------------------------
# [4] LLM 호출
# ---------------------------------------------------------------------------
def build_user_message(ctx: dict, analysis: dict) -> str:
    pain = ctx.get("pain_report") or {}
    payload = {"user": ctx.get("user", {}), "analysis": analysis,
               "safety": f"경미한 통증 보고({pain.get('area')}, {pain.get('level_0_10')}/10)" if pain.get("reported")
               else "통증 보고 없음"}
    return "다음 운동 세션 분석 결과로 코칭 피드백을 작성해줘.\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def call_claude(user_msg: str) -> str:
    import anthropic
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY 환경변수 사용
    resp = client.messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"),
        max_tokens=2000,
        thinking={"type": "disabled"},      # 정해진 JSON 을 채우는 일이라 생각이 필요 없고, 생각 토큰이 max_tokens 를 먹어 답이 잘리는 것도 막는다
        system=SYSTEM_PROMPT,               # (anthropic 2.x 는 temperature 인자를 받지 않는다)
        messages=[{"role": "user", "content": user_msg}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")   # 첫 블록이 thinking 일 수 있어 type 으로 고른다


def call_openai(user_msg: str) -> str:
    from openai import OpenAI
    client = OpenAI()  # OPENAI_API_KEY 환경변수 사용
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.3,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_msg}],
    )
    return resp.choices[0].message.content


MOCK_CUES_SQUAT = {
    "피로": ("세트 후반 자세 무너짐", "앉는 깊이가 얕아지기 시작하면 세트를 끊고 30초 쉬세요"),
    "흔들림": ("내려갈 때 흔들림", "속도를 늦춰 3초 동안 천천히 내려가세요"),
    "중간 멈춤": ("동작 중간에 멈춤", "한 번에 끝까지 내려갔다가 바로 올라오세요"),
    "너무 깊게": ("너무 깊게 앉음", "목표 깊이까지만 내려간 뒤 바로 올라오세요"),
    "깊이 부족": ("앉는 깊이 부족", "의자에 앉듯 엉덩이를 조금 더 뒤로 빼며 내려가세요"),
}

# 런지: 이벤트는 임시 기준값으로 감지하므로 '~로 보여요 / ~해 보세요' 말투
MOCK_CUES_LUNGE = {
    "피로": ("세트 후반 자세 무너짐", "앞무릎이 덜 굽혀지기 시작하면 세트를 끊고 30초 쉬세요"),
    "앞발 불안정": {
        "heel": ("앞발 뒤꿈치가 들린 것으로 보여요", "앞발 뒤꿈치로 바닥을 누른다는 느낌으로 내려가 보세요"),
        "slide": ("앞발이 미끄러진 것으로 보여요", "미끄럽지 않은 바닥에서 앞발을 단단히 딛고 해 보세요"),
    },
    "몸통 흔들림": {
        "range": ("내려가는 동안 몸통 각도가 많이 바뀐 것 같아요", "상체를 곧게 세운 채 천천히 내려가 보세요"),
        "sudden": ("몸통이 갑자기 기울어진 순간이 있었어요", "한 박자 천천히, 상체가 쏠리지 않게 내려가 보세요"),
        "shake": ("몸통이 앞뒤로 흔들린 것 같아요", "배에 살짝 힘을 주고 상체를 고정한 채 움직여 보세요"),
    },
    "복귀 불안정": {
        "trunk": ("올라올 때 몸통이 흔들린 것 같아요", "올라올 때도 상체를 세운 채 천천히 일어나 보세요"),
        "foot": ("올라온 뒤 발 간격이 달라진 것 같아요", "올라온 뒤 처음 발 간격으로 돌아왔는지 확인하고 다음 회차를 시작해 보세요"),
    },
    "흔들림": ("내려갈 때 흔들림", "속도를 늦춰 3초 동안 천천히 내려가 보세요"),
    "중간 멈춤": ("동작 중간에 멈춤", "한 번에 끝까지 내려갔다가 바로 올라와 보세요"),
    "앞무릎 과하게 굽힘": ("앞무릎이 목표보다 많이 굽혀진 것 같아요", "목표 각도 근처에서 멈추고 올라와 보세요"),
    "앞무릎 굽힘 부족": ("앞무릎 굽힘 부족", "뒤 무릎을 바닥 쪽으로 곧게 조금 더 내려 보세요"),
}


def pick_cue(flag: str, cues: dict) -> tuple[str, str] | None:
    for key, val in cues.items():
        if not flag.startswith(key):
            continue
        if isinstance(val, tuple):
            return val
        # 원인별 문구: 플래그에 가장 먼저 적힌(가장 많은) 원인을 사용
        found = [(flag.find(f"({c})"), c) for c in val if f"({c})" in flag]
        return val[min(found)[1]] if found else next(iter(val.values()))
    return None


def mock_good_points(analysis: dict) -> list[str]:
    """수치에 근거한 잘한 점 (운동별 문구 분리)."""
    lunge = is_lunge(analysis)
    pts = []
    reach, depth = analysis.get("reach_reps"), analysis.get("target_depth_deg")
    if reach:
        pts.append(f"앞무릎을 목표 각도({depth:g}°)까지 굽힌 회차가 {reach}회 있었어요" if lunge
                   else f"목표 깊이({depth:g}°)까지 내려간 회차가 {reach}회 있었어요")
    if lunge:
        ev = analysis.get("lunge_events") or {}
        if "front_foot" not in ev:
            pts.append("앞발이 바닥을 안정적으로 딛고 있었어요")
        elif "trunk_sway" not in ev:
            pts.append("내려가는 동안 상체를 잘 세우고 있었어요")
    if not pts:
        pts.append(f"{analysis['total_reps']}회를 끝까지 해냈어요")
    return pts


def call_mock(analysis: dict) -> str:
    """API 키 없이 파이프라인을 시연하기 위한 템플릿 응답."""
    lunge = is_lunge(analysis)
    cues = MOCK_CUES_LUNGE if lunge else MOCK_CUES_SQUAT
    corrections = []
    for f in analysis["flags"]:
        hit = pick_cue(f, cues)
        if hit and len(corrections) < 2:
            corrections.append({"issue": hit[0], "cue": hit[1], "evidence": f})
    rate = analysis["reach_rate"]
    goal = "목표 앞무릎 각도" if lunge else "목표 깊이"
    return json.dumps({
        "summary": f"{analysis['total_reps']}회 중 {goal} 달성률 {int(rate * 100)}%" if rate is not None
                   else f"{analysis['total_reps']}회 완료",
        "good_points": mock_good_points(analysis),
        "corrections": corrections,
        "next_session": "5회 x 2세트, 세트 사이 30초 휴식",
        "alternative_exercise": None,
        "encouragement": "지난번보다 좋아지고 있어요!",
    }, ensure_ascii=False)


# ---------------------------------------------------------------------------
# [5] 출력 검증
# ---------------------------------------------------------------------------
REQUIRED = {"summary", "good_points", "corrections", "next_session", "alternative_exercise", "encouragement"}


def parse_and_validate(text: str) -> dict:
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(text)
    missing = REQUIRED - data.keys()
    if missing:
        raise ValueError(f"LLM 응답에 필드 누락: {missing}")
    data["corrections"] = data["corrections"][:2]  # 교정 포인트 최대 2개 강제
    return data


def generate_feedback(summary: dict, ctx: dict | None = None, provider: str = "mock") -> dict:
    ctx = ctx or {}
    stopped = safety_check(ctx)
    if stopped:
        return stopped
    analysis = analyze(summary, ctx)
    stopped = quality_stop(analysis)
    if stopped:
        return stopped
    if provider == "mock":
        raw = call_mock(analysis)
    else:
        user_msg = build_user_message(ctx, analysis)
        raw = call_claude(user_msg) if provider == "claude" else call_openai(user_msg)
    feedback = parse_and_validate(raw)
    feedback["analysis"] = analysis  # 프론트/리포트에서 근거 표시용
    return feedback


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", help="step5_session_summary.py 출력 JSON")
    ap.add_argument("--context", help="사용자 정보·통증·이전 기록 JSON (선택)")
    ap.add_argument("--provider", choices=["mock", "claude", "openai"], default="mock")
    ap.add_argument("--out", help="결과 저장 경로 (선택)")
    args = ap.parse_args()
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    ctx = json.loads(Path(args.context).read_text(encoding="utf-8")) if args.context else {}
    try:
        result = json.dumps(generate_feedback(summary, ctx, args.provider), ensure_ascii=False, indent=2)
    except Exception as e:
        sys.exit(f"[오류] {e}")
    print(result)
    if args.out:
        Path(args.out).write_text(result, encoding="utf-8")
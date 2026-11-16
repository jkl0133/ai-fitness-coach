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


def analyze(summary: dict, ctx: dict) -> dict:
    depth = get_target_depth(summary)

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
        flags.append(f"피로 패턴: 세트 후반으로 갈수록 최저 무릎각이 커짐(덜 앉음) - {', '.join(fatigue)}")
    tremor = [e["rep"] for e in events if e["type"] == "tremor"]
    pause = [e["rep"] for e in events if e["type"] == "pause"]
    if tremor:
        flags.append(f"흔들림(tremor): {tremor}회차")
    if pause:
        flags.append(f"중간 멈춤(pause): {pause}회차")
    # (b) 목표 깊이 기준 (내각: 클수록 얕음)
    #     - 깊이 부족: 최저각 > 목표 깊이
    #     - 너무 깊게: 최저각 < 목표 깊이 - 30° (횟수는 달성으로 세고 경고만)
    if depth is not None:
        deep_limit = depth - TOO_DEEP_MARGIN
        too_deep = [rep for _, rep, m in rep_mins if m < deep_limit]
        too_shallow = [rep for _, rep, m in rep_mins if m > depth]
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
        "angle_definition": "내각(서 있으면 180°, 작을수록 깊게 앉음)",
        "target_depth_deg": depth,
        "too_deep_limit_deg": depth - TOO_DEEP_MARGIN if depth is not None else None,
        "total_reps": total,
        "reach_reps": reach if depth is not None else None,
        "reach_rate": rate,
        "knee_min_avg_deg": round(sum(mins) / len(mins), 1) if mins else None,
        "per_set": [{"set": s["set"], "reps": s["reps"], "reach_reps": per_set_reach[s["set"]],
                     "stability_score": s.get("stability_score")} for s in used],
        "skipped_sets_low_confidence": skipped,
        "flags": flags,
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
        max_tokens=800,
        temperature=0.3,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    return resp.content[0].text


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


def call_mock(analysis: dict) -> str:
    """API 키 없이 파이프라인을 시연하기 위한 템플릿 응답."""
    cues = {
        "피로": ("세트 후반 자세 무너짐", "앉는 깊이가 얕아지기 시작하면 세트를 끊고 30초 쉬세요"),
        "흔들림": ("내려갈 때 흔들림", "속도를 늦춰 3초 동안 천천히 내려가세요"),
        "중간 멈춤": ("동작 중간에 멈춤", "한 번에 끝까지 내려갔다가 바로 올라오세요"),
        "너무 깊게": ("너무 깊게 앉음", "목표 깊이까지만 내려간 뒤 바로 올라오세요"),
        "깊이 부족": ("앉는 깊이 부족", "의자에 앉듯 엉덩이를 조금 더 뒤로 빼며 내려가세요"),
    }
    corrections = []
    for f in analysis["flags"]:
        for key, (issue, cue) in cues.items():
            if f.startswith(key) and len(corrections) < 2:
                corrections.append({"issue": issue, "cue": cue, "evidence": f})
    rate = analysis["reach_rate"]
    return json.dumps({
        "summary": f"{analysis['total_reps']}회 중 목표 깊이 달성률 {int(rate * 100)}%" if rate is not None
                   else f"{analysis['total_reps']}회 완료",
        "good_points": ["첫 세트 초반에는 목표 깊이까지 안정적으로 내려갔어요"],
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

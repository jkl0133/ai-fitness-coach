# LLM 기반 코칭 피드백 조사 (FitCue)

> 담당: LLM 코칭 피드백 파트 · 작성일 2026-10-30
> 제안서 요구사항: "누적된 운동 데이터를 LLM에 전달해 자연어 형태의 맞춤형 코칭 피드백 및 대체 운동 루틴을 생성" (참고 API: OpenAI API / Claude API)

---

## 1. 이 파트가 하는 일

기존 홈트 앱의 한계로 제안서가 꼽은 것이 **단순 O/X 피드백**입니다. LLM 파트의 목표는 포즈 분석 결과(각도·횟수·흔들림·통증)를
**"왜 틀렸고, 다음에 뭘 바꾸면 되는지"를 말해주는 자연어 코칭**으로 바꾸는 것입니다.

```
카메라 → MediaPipe(33개 랜드마크) → 각도 계산/정규화 → 개인화 엔진(목표 각도 보정)
      → [규칙 엔진: 수치 분석 + 위험 플래그] → [LLM: 자연어 코칭 생성] → 앱 화면 / 음성(TTS) / 주간 리포트
```

## 2. 조사하면서 정리한 핵심 결론

| # | 결론 | 근거 |
|---|------|------|
| 1 | **자세 판단은 규칙 엔진(숫자)이, LLM은 설명만** 맡긴다. LLM에게 영상·좌표를 그대로 주면 없는 오류를 지어내는(hallucination) 문제가 있다. | FormCoach는 평가 항목에 "실제로 없는 오류를 지적했는가"를 따로 둠. BioCoach는 관절 각도·ROM 같은 중간 표현을 명시적으로 만들어 LLM에 넣는 방식이 핵심 |
| 2 | LLM 입력은 **구조화된 수치 요약(JSON)** 으로 넣는다. ("오른쪽 무릎 굴곡 85°, 목표 90°" 같은 정량 표현) | BioCoach 보충자료: 구어체 피드백을 정량 피드백으로 바꿔 데이터셋 구성 |
| 3 | 피드백은 **짧고 행동 가능한 문장**, 교정 포인트는 1~2개로 제한 | FormCoach는 피드백을 15단어 이내로 생성하도록 지시 |
| 4 | **세션 누적 이력**을 같이 넣어야 "지난번보다 좋아졌다" 같은 개인화가 된다. 세션을 매번 독립적으로 처리하는 게 기존 시스템의 한계 | PACE-CBR (세션 이력을 케이스로 저장해 재사용) |
| 5 | **통증·안전 판단은 LLM에 맡기지 않고 코드로 먼저 차단**, 의학적 진단 금지 | LLM 코칭 평가 스코핑 리뷰: 안전성과 실시간 개인화 요구 때문에 평가 기준이 아직 표준화되지 않음 |
| 6 | 실시간(운동 중) 피드백은 짧은 규칙 기반 문구 + TTS, LLM은 **세트/세션 종료 후 요약 코칭**에 쓰는 게 지연·비용 면에서 현실적 | 하프마라톤 LLM 코칭 사례 연구에서 실시간 포즈 맥락 부재와 사후 대화 위주인 점을 한계로 지적 |
| 7 | 동기부여 대화(잘한 점 먼저, 공감)를 프롬프트에 넣으면 이탈률 감소 목표와 맞음 | GPTCoach: 동기강화상담(MI) 대화 전략 적용 |

## 3. 우리 시스템 적용안

```
fitcue-data/step2 → angles.csv → step5_session_summary.py → session_summary.json ─┐
앱/개인화 파트 → context.json (사용자 정보·통증·이전 기록) ───────────────────────┴→ coach.py → 코칭 JSON
```

### 3-1. 입력 ① `session_summary.json` (step5 출력 그대로)
`sample_session_summary.json`이 실제 step5 출력 예시입니다. coach.py가 쓰는 필드:

| 필드 | 사용 방법 |
|---|---|
| `target.angle_range_deg` | 목표 무릎 각도 범위(내각). 범위 이탈 판단 |
| `set_summary[].reps`, `in_range_reps` | 목표 범위 달성률 |
| `set_summary[].reps_detail[].min_knee` | 회차별 깊이, 세트 후반 피로 패턴(점점 덜 앉음) 감지 |
| `set_summary[].pose_confidence` | 0.6 미만 세트는 자세 판단에서 제외, 전부 낮으면 재촬영 안내 |
| `set_summary[].stability_score` | LLM에 참고값으로 전달 |
| `events[]` (tremor, pause) | 흔들림·중간 멈춤 플래그 |

### 3-2. 입력 ② `context.json` (step5에 없는 정보, 선택)
`sample_context.json` 참고 — `user`(수준·목표), `pain_report`(통증 0~10), `history`(이전 세션 달성률)

### 3-3. 처리 단계 (`coach.py`)
1. **safety_check()** – 통증 4/10 이상이면 LLM 호출 없이 중단 안내
2. **analyze()** – step5 수치로 위험 플래그 계산 (피로 → 흔들림 → 멈춤 → 범위 이탈 순, 부상 위험 큰 것 먼저)
3. **quality_stop()** – 판단 가능한 반복이 없으면 재촬영 안내
4. **LLM 호출** – 시스템 프롬프트(`prompts/system_prompt.md`) + 분석 결과만 전달
5. **parse_and_validate()** – JSON 필드 검증, 교정 포인트 2개로 제한

### 3-4. 출력 (LLM 파트 → 프론트/리포트)
```json
{ "summary": "...", "good_points": [...], "corrections": [{"issue","cue","evidence"}],
  "next_session": "...", "alternative_exercise": null, "encouragement": "...", "analysis": {...} }
```
`evidence`에 근거 수치가 들어가므로 화면에서 "왜 이런 피드백이 나왔는지" 보여줄 수 있습니다.

### 3-5. API 선택 메모
| 항목 | Claude API | OpenAI API |
|------|-----------|------------|
| 코드 | `anthropic` SDK, `messages.create` | `openai` SDK, `chat.completions.create` |
| JSON 출력 | 프롬프트로 형식 지정 + 코드에서 검증 | `response_format={"type":"json_object"}` 지원 |
| 비용 | 세션당 1회 호출이면 소형 모델로 충분 | 동일 |

> `coach.py --provider claude|openai` 로 바꿔 테스트 가능. 모델 이름은 `.env`에서 변경.
> 실제 가격·모델명은 사용 시점에 각 공식 문서에서 확인 필요.

## 4. 실행 방법
```bash
pip install -r requirements.txt
python coach.py sample_session_summary.json --context sample_context.json          # API 키 없이 mock 모드
cp .env.example .env   # 키 입력 후
python coach.py sample_session_summary.json --context sample_context.json --provider claude

# 실제 영상으로: fitcue-data 에서 step2 → step5 실행 후
python coach.py ../fitcue-data/session_summary.json --out feedback.json
```

## 5. 남은 과제 / 팀 논의 필요
- [ ] **step5에 몸통 기울기(trunk) 추가 요청** – step2/step3에서는 계산하지만 step5 JSON에 없어서 "상체 숙임" 코칭 불가
- [ ] 무릎 모임(valgus)은 측면 2D 영상으로 판단 불가 → 정면 촬영 추가 여부 결정
- [ ] `context.json`(사용자 정보·통증·이력)을 어느 파트가 만들지 결정 (앱 / 개인화)
- [ ] pose_confidence 기준 0.6, 피로 기준 8° 등 초기값을 실제 촬영 데이터로 조정
- [ ] 스쿼트 외 운동별 플래그 규칙 추가
- [ ] 실시간 음성 피드백(TTS) 문구는 규칙 기반으로 할지 결정
- [ ] 피드백 품질 평가 방법: 근거 없는 지적(hallucination) 여부, 수치 일치 여부, 사용자 만족도
- [ ] API 키는 서버(FastAPI)에서만 보관 — 앱에 넣지 않기

## 6. 참고 문헌
1. Zuo et al., **FormCoach: Lift Smarter, Not Harder**, arXiv:2508.07501, 2025 – https://arxiv.org/abs/2508.07501
2. Ji et al., **From 3D Pose to Prose: Biomechanics-Grounded Vision–Language Coaching (BioCoach)**, CVPR 2026 – https://arxiv.org/abs/2603.26938
3. Jörke et al., **GPTCoach: Towards LLM-Based Physical Activity Coaching**, CHI 2025 – https://hci.stanford.edu/publications/paper.php?id=519
4. Lai et al., **Evaluation Strategies for LLM-Based Models in Exercise and Health Coaching: Scoping Review**, JMIR 2025 – https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12520646/
5. **PACE-CBR: pose-aware conversational exercise coach**, CEUR-WS Vol-4255 – https://ceur-ws.org/Vol-4255/pedram.pdf
6. Lee, **Exploring LLM as an Interactive Sports Coach: Half Marathon Preparation**, arXiv:2509.26593, 2025 – https://arxiv.org/abs/2509.26593
7. Fieraru et al., **AIFit: Automatic 3D Human-Interpretable Feedback Models for Fitness Training**, CVPR 2021
8. Srivastava et al., **Generating Language Corrections for Teaching Physical Control Tasks (CORGI)**, ICML 2023

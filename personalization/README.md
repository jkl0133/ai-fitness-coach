# 개인화 모듈 (Target ROM 자가조정)

## 1. 소개

이 폴더는 **사용자마다 스쿼트 목표 깊이를 자동으로 조정**하는 모듈입니다.

- 세트가 끝날 때마다 그 세트의 결과(얼마나 깊이 앉았는지, 자세가 안정적이었는지, 통증이 있었는지)를 받아서
- **다음 세트의 목표 무릎 각도**를 정해 줍니다.

> ⚠️ 이 모듈이 정하는 목표와 기준값은 **의학적으로 안전이 검증된 값이 아닙니다.**
> 측정값과 수행 결과를 바탕으로 목표를 조금씩 조정할 뿐입니다.

현재는 **스쿼트(측면 촬영, 무릎 각도)** 기준입니다.

---

## 2. 빠르게 써 보기

### 필요한 것

| 대상 | 필요한 것 |
|---|---|
| 개인화 엔진 (`autoreg` 등) | Python 3.10 이상. **추가 설치 없음** (표준 라이브러리만 사용) |
| 어댑터의 파일 읽기 (`adapter.set_results_from_files`) | 새 형식 세트 요약 JSON 이면 추가 설치 없음. 예전 형식이라 `angles.csv` 를 같이 읽을 때만 numpy (`fitcue-data/pose_utils.py` 가 사용) |
| 시뮬레이션 그래프 (`--plot`) | matplotlib |

### 테스트 실행

이 폴더 안에서 실행합니다.

```bash
cd personalization
python test_autoreg.py
```

`82개 테스트 모두 통과` 가 나오면 정상입니다.
(numpy 가 없으면 `angles.csv` 관련 테스트는 건너뜁니다.)

### 가장 짧은 사용 예

```python
import autoreg as ar


# 1) 처음 시작: 기본값으로 시작 (캘리브레이션을 하면 ar.calibrate 사용)
state = ar.default_state("squat").state


# 2) 세트가 끝날 때마다
set_result = ar.SetResult(
    target_rom_used=state.current_target_rom,           # 이번 세트에 보여 준 목표
    rep_min_knee_deg=[121.0, 119.5, 120.2, 118.8, 120.0],  # 반복별 최저 무릎각
    stability_score=85.0,                                # 안정성 점수 (0~100)
    pose_confidence=0.9,                                 # 포즈 신뢰도 (0~1)
    pain_level=0,                                        # 통증 (0 / 1 / 2)
    set_index=1,
)

step = ar.next_target(state, set_result)
state = step.state                                       # 다음 세트에는 갱신된 상태를 사용

print(step.decision.decision)                            # 판단 결과: maintain
print(step.decision.next_angle_range_deg)                # 다음 목표 무릎각 범위: [115.0, 125.0]


# 3) 운동이 끝나면 저장, 다음에 불러오기
state.save("state_user1.json")
state = ar.PersonalState.load("state_user1.json")
```

모든 기능은 `import autoreg as ar` 하나로 쓸 수 있습니다.

---

## 3. 꼭 알아야 할 개념

### ROM 과 무릎 각도

- 무릎 각도는 **내각** 기준입니다. 서 있으면 약 180°, 깊이 앉을수록 작아집니다.
- 이 모듈은 안에서 **ROM(가동범위)** 으로 계산합니다.

```
ROM = 180 - 최저 무릎각
```

| 최저 무릎각 | ROM | 의미 |
|---|---|---|
| 125° | 55 | 이 모듈의 최소 목표 (반복 감지 기준 130° 보다 5° 여유) |
| 120° | 60 | 얕은 스쿼트 (기본 목표) |
| 90° | 90 | 하프 스쿼트 정도 |
| 80° | 100 | 이 모듈의 최대 목표 |

**ROM 이 커지면 = 목표가 깊어지면 = 목표 무릎각은 작아집니다.**
다른 파트와 주고받는 값은 모두 **무릎 각도**이고, ROM 은 모듈 안에서만 씁니다.

### 목표와 상한

| 값 | 의미 |
|---|---|
| 목표 ROM (`current_target_rom`) | 다음 세트에 제시할 목표 |
| 개인 상한 (`target_cap_rom`) | 목표를 늘릴 수 있는 한계. **안정적으로 해낸 깊이 + 10** |
| 통증 상한 (`pain_ceiling_rom`) | 통증이 보고된 세트의 목표에서 2~4 를 뺀 값. 그보다 깊은 목표는 내지 않음 |
| 안정 ROM (`stable_rom`) | 품질 조건(통증 없음, 자세 안정 등)을 만족하며 해낸 깊이 |
| 관측 최대 ROM (`observed_max_rom`) | 측정된 가장 깊은 값. **참고용이며 상한 계산에 쓰지 않음** |

실제 상한은 개인 상한과 통증 상한 중 **낮은 쪽**입니다.

### 판단 결과 5가지

| 결과 | 의미 |
|---|---|
| `progress` | 목표를 늘림 |
| `maintain` | 목표 유지 |
| `regress` | 목표를 줄임 |
| `excluded` | 데이터를 믿을 수 없어 이번 세트는 판단하지 않음 (목표 유지) |
| `stop` | 통증이 보고되어 운동 중단을 권함 |

---

## 4. 전체 흐름

### 처음 시작할 때

- **캘리브레이션을 하는 경우:** 사용자가 편한 범위에서 5회 이상 수행 → `ar.calibrate("squat", [세트, ...])`
  - 품질 조건을 통과한 반복의 **중앙값**을 첫 목표로 정합니다.
- **캘리브레이션을 하지 않는 경우:** `ar.default_state("squat")` → 목표 ROM 60 (무릎각 120°) 으로 시작
  - 이후 세트에서 품질 좋은 반복이 5개 이상 모이면 자동으로 캘리브레이션됩니다.

두 함수 모두 `CalibrationResult` 를 돌려주고, `.state` 가 시작 상태입니다.

### 세트가 끝날 때마다

`ar.next_target(state, set_result)` 한 번이면 됩니다. 안에서 아래 순서로 판단합니다.

1. 통증 확인: 통증이 있으면 목표를 늘리지 않고, 통증 상한을 기억합니다. 통증(2)이면 중단을 권합니다.
2. 데이터 확인: 포즈 신뢰도가 낮거나 값이 비어 있으면 이 세트는 판단하지 않습니다(`excluded`).
3. 변화량 계산: 달성률과 안정성으로 목표를 얼마나 바꿀지 계산합니다 (퍼지 로직).
4. 목표 도달 확인: 반복이 목표에 거의 못 닿고 차이도 크면 조금 줄이는 쪽으로 봅니다.
5. 연속 확인: **2세트 연속**으로 같은 방향일 때만 실제로 바꿉니다. 한 번의 실수로는 바뀌지 않습니다.
6. 상한·하한 적용
7. 상태 갱신

입력 상태(`state`)는 바뀌지 않고, 갱신된 상태는 `step.state` 로 돌려줍니다.

### 운동이 끝나면

- `state.save(경로)` 로 사용자 상태를 저장하고, 다음 운동 때 `ar.PersonalState.load(경로)` 로 불러옵니다.
- 통증 상한도 함께 저장되어 다음 운동에도 유지됩니다.

---

## 5. 파트별 연동 가이드

각 표는 값이 **어느 방향으로** 가는지를 기준으로 적었습니다.

- **개인화가 가져오는 값:** 그 파트가 만든 값 중, 개인화 모듈이 읽어 오는 값
- **이 파트가 가져가는 값:** 개인화 모듈이 계산한 값 중, 그 파트가 읽어 가는 값
- **연동 방식:** 두 부분이 실제로 어떻게 연결되는지

### 5-1. MediaPipe · 데이터 처리 파트 (`fitcue-data/`)

| 항목 | 내용 |
|---|---|
| **개인화가 가져오는 값** | 세트 요약 JSON 의 세트별 **반복별 최저 무릎각** (`reps_detail`), 세트별 **포즈 신뢰도** (`pose_confidence`) |
| **이 파트가 가져가는 값** | 다음 세트 목표 무릎각 범위 `[low, high]` — `step5 --target LOW HIGH` 와 같은 형식 |
| **연동 방식** | 개인화 쪽 어댑터가 세트 요약 JSON 을 직접 읽습니다 (`adapter.set_results_from_files`). 별도 작업은 없습니다 |
| **지금 상태** | 반복별 최저각·세트별 포즈 신뢰도는 step5 에 반영되었습니다 ([연동 노트 #2, #3](PERSONALIZATION_INTEGRATION_NOTES.md)) |
| | 무릎각 130° 아래로 내려가지 않는 동작은 반복으로 세지 않습니다 → [#1](PERSONALIZATION_INTEGRATION_NOTES.md) |

**어댑터 사용 예**

```python
import adapter

sets = adapter.set_results_from_files(None, "squat_01_summary.json")    # 세트 요약 JSON 하나로 충분

for s in sets:
    step = ar.next_target(state, s)
    state = step.state
```

**예전 형식의 세트 요약 JSON** (2026-10-28 이전 step5 로 만든 파일, `reps_detail` 없음)

- 반복별 최저각이 없어서 `angles.csv` 를 같이 넘겨야 하고, numpy 가 필요합니다.
  `adapter.set_results_from_files("squat_01_angles.csv", "squat_01_summary.json")`
- 두 파일은 **같은 영상으로, 한 번에 이어서** 만든 것이어야 합니다 (step2 → step5). 전체 반복 수가 다르면 어댑터가 오류를 냅니다.
- 영상이 여러 개면 영상마다 이름을 바꿔 저장합니다 (step2·step5 의 `--out`).

**실시간 앱에서는** 파일 없이 `adapter.set_result_from_summary(세트 요약 항목, 목표 ROM, 반복별 최저각, 통증)` 으로 바로 변환하면 됩니다.

### 5-2. 안정성 파트

| 항목 | 내용 |
|---|---|
| **개인화가 가져오는 값** | 세트별 **안정성 점수** (세트 요약 JSON 의 `stability_score`, 0~100, 높을수록 안정). 계산할 수 없으면 `null` |
| **이 파트가 가져가는 값** | 없음 |
| **연동 방식** | 안정성 모듈(`stability/stability.py`)이 세트 요약 JSON 의 `stability_score` 를 사용자별 기준으로 다시 계산해 같은 자리에 넣은 JSON 을 만들고, 개인화 쪽 어댑터가 그 JSON 을 읽습니다. 개인화 코드는 고칠 필요가 없습니다 |
| **지금 상태** | 점수의 범위·의미·빈 값 표기는 안정성 파트 답변으로 확정되었습니다 ([#4](PERSONALIZATION_INTEGRATION_NOTES.md)). 안정성 모듈은 `feat/stability` 브랜치에 있습니다 |

**연결 순서**

```
step2 → angles.csv ─┬→ step5 → session_summary.json ─┐
                    └────────────────────────────────┴→ stability.py → session_summary_stability.json → 개인화 어댑터
```

```python
sets = adapter.set_results_from_files(None, "session_summary_stability.json")
```

- 점수를 계산할 수 없는 세트(반복 0회, 포즈 신뢰도 없음)는 `null` 이 되고, 개인화는 그 세트를 판단하지 않습니다(`excluded`).

개인화에서 안정성 점수를 쓰는 기준 (조정 가능):

| 점수 | 개인화에서의 의미 |
|---|---|
| 30 미만 | 크게 무너짐 → 연속 조건 없이 바로 목표 감소 |
| 50 미만 | '낮음' 쪽으로 판단 시작 |
| 75 이상 | '높음' 쪽으로 판단 시작 (목표 증가에 필요) |
| 70 이상 | 안정 ROM 갱신에 반영 |

### 5-3. UI · 앱 파트

| 항목 | 내용 |
|---|---|
| **개인화가 가져오는 값** | 세트 종료 후 **통증 입력** (0 없음 / 1 약간 불편 / 2 통증) |
| **이 파트가 가져가는 값** | 다음 목표 무릎각 `next_target_angle_deg`, 목표 범위 `next_angle_range_deg`, 판단 결과 `decision` |
| **연동 방식** | 세트가 끝날 때마다 `ar.next_target` 을 호출하는 방식으로 연결됩니다. 사용자 상태는 `PersonalState.save / load` 로 저장·불러오고, 통증 상한은 `ar.clear_pain_ceiling` 으로 초기화할 수 있습니다. 자세한 내용은 아래 |
| **지금 상태** | 통증 입력 화면 협의 필요 → [#5](PERSONALIZATION_INTEGRATION_NOTES.md), 상태 저장 위치 협의 필요 → [#7](PERSONALIZATION_INTEGRATION_NOTES.md) |

**앱과 연동할 때 참고할 점**

- **통증 입력:** 개인화 모듈은 통증 질문의 기본 선택이 "없음(0)" 이고, 사용자가 바꾸지 않으면 `0` 이 오는 것을 전제로 합니다.
  `None` 은 질문을 보여 주지 못한 경우로 보고, "정보 없음"이라 목표를 늘리지 않습니다.
- **목표 표시:** `next_angle_range_deg` 는 게이지의 목표 구간으로 쓸 수 있는 형식입니다.
- **`stop`:** `decision == "stop"` 은 통증이 보고되어 중단을 권하는 결과입니다. 언제 다시 시작할지는 엔진이 정하지 않습니다.
- **상태 저장:** 상태는 사용자·운동마다 하나씩이며, 다음 운동 때 불러와야 개인화가 이어집니다.
- **통증 상한 초기화 (선택):** 통증 상한은 자동으로 풀리지 않으며, `ar.clear_pain_ceiling(state)` 로 초기화할 수 있습니다.

### 5-4. LLM 코칭 파트

| 항목 | 내용 |
|---|---|
| **개인화가 가져오는 값** | 없음 |
| **이 파트가 가져가는 값** | 세트마다 **판단 근거** `step.decision.reason` (dict), 세션 전체 기록 `SessionLog`, coach.py 에 넘길 **`context.json`** |
| **연동 방식** | 개인화가 `context.json` 을 만들어 `coach.py --context` 로 넘깁니다 (아래). `step.decision.reason` 이나 세션 로그 JSON 에서 직접 읽을 수도 있습니다 |
| **지금 상태** | 바로 쓸 수 있습니다 |

**`context.json` 만들기** (`llm_context.py`)

```python
import llm_context as lc

# 앱 통증 입력은 0~10. 개인화에는 0/1/2 로 바꿔 넣는다
pain_level = lc.pain_level_from_0_10(app_pain)            # 0 -> 0, 1~3 -> 1, 4 이상 -> 2, None -> None

# 세션이 끝나면 (log 는 이번 세션의 SessionLog)
ctx = lc.build_coach_context(log, pain_0_10=[0, 0, 2], pain_area="무릎", user={"level": "초보"})
lc.save_coach_context(ctx, "context.json")              # python coach.py session_summary.json --context context.json
```

| 필드 | 내용 |
|---|---|
| `user` | 사용자 정보. 앱에서 넘겨받은 값이 있을 때만 |
| `pain_report` | `{reported, area, level_0_10}`. 앱의 0~10 값을 그대로, 세션에서 가장 높은 값. 통증 정보가 없으면 넣지 않음 |
| `history` | 이전 세션 기록. **지금은 비워 둠** (`[]`) |
| `personalization` | 마지막 결정, 다음 목표 각도, 세트별 결정(`sets[]`). coach.py 가 이 필드를 읽도록 바뀌기 전에는 쓰이지 않음 |
| `personalization.sets[]` | 세트마다 결정, 이유, 그 세트에서 쓴 목표 각도(`target_angle_deg`)·**목표 범위(`target_angle_range_deg`)**, 다음 목표 각도. 세트마다 목표가 다를 수 있으므로 세트별 평가는 이 범위와 세트 요약의 `reps_detail` 을 비교하면 됨 |

통증 4 이상이면 개인화는 `stop`, coach.py 도 LLM 호출 없이 중단 안내를 내서 두 파트의 중단 기준이 같습니다.

**`reason` 의 주요 항목**

| 키 | 내용 |
|---|---|
| `code` | 판단 이유 (아래 표) |
| `flags` | 보조 표시 목록 (아래 표) |
| `achievement_rate` | 달성률 (0~1) |
| `stability_score`, `pose_confidence`, `pain_level` | 이번 세트의 입력값 |
| `raw_delta` → `signal_delta` → `steps` | 변화량이 단계별로 어떻게 바뀌었는지 |
| `pain_ceiling_rom` | 현재 통증 상한 |

**`code` 의미**

| code | 의미 |
|---|---|
| `adjusted` | 정상 판단 (유지 포함) |
| `trend_hold` | 바꿀 신호는 있었지만 한 세트뿐이라 유지 |
| `severe_instability` | 자세가 크게 무너져서 바로 감소 |
| `target_unreachable` | 목표에 계속 못 닿아서 감소 |
| `pain_discomfort` | 불편함 보고로 감소 |
| `pain_stop` | 통증 보고로 중단 권고 |
| `pain_unknown` | 통증 정보가 없어서 늘리지 않음 |
| `excluded_pose` / `excluded_missing_reps` / `excluded_missing_stability` | 포즈 신뢰도 낮음 / 반복 데이터 없음 / 안정성 점수 없음 → 판단하지 않음 |

**`flags` 의미**

| flag | 의미 |
|---|---|
| `pain_ceiling_set` | 이번 세트에서 통증 상한을 정하거나 낮춤 |
| `capped_by_pain_ceiling` | 통증 상한 때문에 목표를 더 늘리지 못함 |
| `clamped_cap` / `clamped_min` | 개인 상한 / 하한에 걸림 |
| `target_unreachable` | 목표에 못 닿는 신호가 있었음 (유지됐어도 남음) |
| `stable_rom_raised` | 안정 ROM 이 올라감 (실력 향상) |
| `late_calibrated` | 기본값으로 시작한 사용자가 이번 세트로 캘리브레이션됨 |
| `target_mismatch` | 세트에 쓴 목표와 저장된 목표가 다름 |

**세션 로그 사용 예**

```python
log = ar.SessionLog.start("squat", ar.METHOD_FUZZY, ar.DEFAULT_PARAMS, user_id="user1")

step = ar.run_set(state, set_result, log=log)    # next_target + 기록
state = step.state

log.save("session_user1_0001.json")
```

---

## 6. 파일 구성

| 파일 | 내용 |
|---|---|
| `autoreg.py` | **진입점.** 세트마다 다음 목표를 정하는 `next_target`, 기록까지 하는 `run_set`, `clear_pain_ceiling` |
| `models.py` | 주고받는 데이터 구조 (`SetResult`, `PersonalState`, `Decision`, `SessionLog` 등)와 코드 이름 |
| `params.py` | 조정할 수 있는 값 전체 (`DEFAULT_PARAMS`) |
| `evaluate.py` | 각도 ↔ ROM 변환, 달성률, 목표 도달 비율 계산 |
| `baseline.py` | 캘리브레이션, 안정 ROM·개인 상한 계산 |
| `adjust.py` | 변화량 계산: 퍼지 로직(기본), 규칙 기반(비교용) |
| `adapter.py` | 데이터 처리 파트의 출력 → `SetResult` 변환 |
| `llm_context.py` | 앱 통증(0~10) → 개인화 통증(0/1/2) 변환, LLM 코칭용 `context.json` 만들기 |
| `simulate_autoreg.py` | 가상 사용자 시뮬레이션 |
| `test_autoreg.py` | 테스트 |
| `fixtures/` | 테스트용 데이터 (가짜 `angles.csv`·세트 요약, 기존 구현 결과) |
| `PERSONALIZATION_INTEGRATION_NOTES.md` | 다른 파트와 협의할 사항 |

---

## 7. 조정할 수 있는 값

자주 바꿀 만한 값입니다. 전체 목록과 설명은 `params.py` 에 있습니다.
**모든 값은 초기값이며, 실제 데이터로 다시 정해야 합니다.**

| 이름 | 기본값 | 의미 |
|---|---|---|
| `default_target_rom` | 60 | 캘리브레이션 없이 시작할 때의 목표 ROM (무릎각 120°) |
| `abs_min_rom` | 55 | 목표의 최소값 (무릎각 125°). 반복 감지 기준(130°)보다 5° 깊게. 기준이 바뀌면 같이 바꿈 |
| `abs_max_rom` | 100 | 목표의 최대값 (무릎각 80°) |
| `cap_margin_rom` | 10 | 개인 상한 = 안정 ROM + 이 값 |
| `angle_tol_deg` | 5 | 목표 무릎각 ± 허용폭 (게이지 구간) |
| `pose_conf_min` | 0.6 | 이보다 낮은 포즈 신뢰도의 세트는 판단하지 않음 |
| `progress_streak` / `regress_streak` | 2 / 2 | 몇 세트 연속이어야 늘리거나 줄일지 |
| `severe_stability` | 30 | 이보다 낮은 안정성이면 바로 감소 |
| `pain_ceiling_margin` / `pain_stop_ceiling_margin` | 2 / 4 | 불편함 / 통증일 때 통증 상한 여유 |
| `reach_rule_enabled` | True | 목표 도달 규칙 사용 여부 |

**값 바꾸는 방법**

```python
p = ar.make_params(progress_streak=3, abs_max_rom=90.0)    # 이름이 틀리면 오류

step = ar.next_target(state, set_result, params=p)
```

---

## 8. 검증

### 테스트

`python test_autoreg.py` — 계산, 판단 순서, 통증 상한, 저장·불러오기, 어댑터, 시뮬레이션을 확인합니다.

### 시뮬레이션

가상 사용자 10가지 상황(점점 실력이 느는 사용자, 통증이 생기는 사용자, 촬영 상태가 나쁜 경우 등)으로 엔진을 돌려 봅니다.

```bash
python simulate_autoreg.py --plot
```

```bash
python simulate_autoreg.py --compare --seeds 20
```

- 결과 그래프는 `sim_output/` 에 저장됩니다 (git 에는 올라가지 않음).
- 지금까지 확인한 것
  - 모든 상황에서 안전 규칙(상한 초과, 통증 세트에서 증가 등) 위반 0건
  - 잘하던 사용자가 한두 번 흔들려도 목표가 내려가지 않음
  - 통증이 생기면 같은 깊이에서 통증이 반복되지 않음 (방향 전환 약 11회 → 1회)

> ⚠️ 시뮬레이션은 **알고리즘이 의도대로 동작하는지** 확인하는 것이며, 실제 부상 예방 효과를 검증한 것이 아닙니다.
> 가상 사용자의 동작 방식은 단순한 가정이라, 실제 영상 데이터로 다시 확인해야 합니다.

---

## 9. 앞으로: AI 학습으로 바꾸기

### 무엇을 바꾸게 되나

- 지금 "목표를 얼마나 바꿀지"는 **퍼지 로직**(`adjust.fuzzy_delta`)이 정합니다.
- 실제 사용 기록이 충분히 쌓이면, 이 부분을 **학습 모델**로 바꿀 수 있습니다.
- 바꾸는 범위는 **이 부분 하나뿐**입니다. 통증 상한, 연속 조건, 상한·하한 같은 안전 장치는 그대로 남습니다.

### 바꾸기 쉬운 이유

- 규칙 기반(`rule_delta`)과 퍼지(`fuzzy_delta`)는 **같은 입력(달성률, 안정성)과 같은 출력(`DeltaResult`)** 을 씁니다.
- 학습 모델도 같은 형식만 맞추면 그대로 끼워 넣을 수 있습니다.

### 학습 데이터는 어디서 나오나

`SessionLog` 가 세트마다 아래 내용을 버리지 않고 기록합니다.

| 기록 | 학습에서의 역할 |
|---|---|
| 세트 전 상태 (`state_before`), 세트 원본 (`set_result`) | 입력 |
| 엔진의 결정 (`decision`) | 행동 |
| 다음 세트의 수행 결과 | 정답 (그 결정이 좋았는지) |
| 그 세션에서 쓴 파라미터 전체 (`params`) | 어떤 설정으로 낸 결정인지 구분 |

### 주의할 점

- 실제 사용자 기록이 충분히 쌓여야 학습할 수 있습니다.
- 로그에 **통증 정보**가 들어 있어 저장 위치·보관 방식을 협의해야 합니다 → [#8](PERSONALIZATION_INTEGRATION_NOTES.md)
- 학습 모델로 바꾼 뒤에도 같은 테스트·시뮬레이션으로 기존 방식과 비교해야 합니다.

---

## 10. 한계와 남은 일

- **실제 영상 데이터로 아직 검증하지 않았습니다.** 지금의 값들은 시뮬레이션으로 정한 초기값입니다.
- **무릎각 130° 까지 내려가지 못하는 사용자(ROM 50 미만)는 대상이 아닙니다.** 반복 감지가 그보다 얕은 동작은 세지 않아서 개인화에 쓸 데이터가 들어오지 않습니다.
  목표를 정확히 130° 로 두면 목표대로 앉아도 측정 흔들림 때문에 대부분 세지지 않아서(가짜 데이터에서 23%), 목표의 최소값(`abs_min_rom`)은 5° 여유를 둔 **55 (무릎각 125°)** 입니다. 반복 감지 기준이 바뀌면 이 값도 바꿉니다 ([연동 노트 #1](PERSONALIZATION_INTEGRATION_NOTES.md)).
- 테스트용 세트 요약 JSON(`fixtures/summary_sample.json`)은 step5 를 실제로 실행해서 만든 것이 아니라, step5 출력 형식을 보고 만든 가짜 데이터입니다.
- 카메라가 깊이를 일정 비율로 적게 재는 경우, 목표 도달 규칙이 잘 하는 사용자의 목표를 낮출 수 있습니다 (시뮬레이션에서만 확인, 실제 여부는 미확인). 그런 오차가 확인되면 `reach_rule_enabled=False` 로 끌 수 있습니다.
- 다른 파트와 협의할 사항은 [PERSONALIZATION_INTEGRATION_NOTES.md](PERSONALIZATION_INTEGRATION_NOTES.md) 에 정리되어 있습니다.

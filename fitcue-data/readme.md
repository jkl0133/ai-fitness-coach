# FitCue 데이터 처리·분석

MediaPipe Pose Landmarker로 운동 영상에서 랜드마크를 추출하고, 관절 각도를 계산·분석하는 스크립트 모음입니다.
현재는 **스쿼트 측면 영상**을 기준으로 합니다.

## 환경

- Python 3.10 ~ 3.11 권장
- `mediapipe==0.10.14` 고정 (최신 버전은 `mp.solutions`가 없어 코드가 동작하지 않음)

```bash
python -m venv venv
venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
```

## 파일 구성

| 파일 | 역할 | 입력 | 출력 |
|---|---|---|---|
| `pose_utils.py` | **핵심 계산 모듈**: 각도 계산, 가시성 기준, 반복 감지(실시간 가능). cv2·mediapipe 불필요 | 좌표 | 각도·반복 결과 |
| `test_pose_utils.py` | `pose_utils.py` 검증 테스트 (`python test_pose_utils.py`). 앱으로 이식한 코드도 같은 값이 나와야 함 | – | 통과/실패 |
| `step1_landmarks.py` | 설치·동작 확인용. 랜드마크 33개를 영상에 표시 (분석에는 불필요) | 영상 | 화면 표시 |
| `step2_angle.py` | 무릎·고관절·발목·몸통 기울기 계산 및 화면 표시. `--video`로 영상 지정, 영상 여러 개를 한 번에 처리 가능 | 영상 | `angles.csv` (또는 `--out` 경로, 여러 개면 `stability/<영상이름>.csv`) |
| `step3_analyze.py` | 각도 그래프, 반복 횟수 카운트, 회차별 ROM | `angles.csv` | `angles_plot.png`, `rep_summary.csv` |
| `step4_stability.py` | 조건별(조명·거리·각도) 안정성 비교 | `stability/*.csv` 또는 `angles.csv` | `stability_summary.csv` |
| `step5_session_summary.py` | 프레임별 각도 → **세션 요약 JSON**(반복 수, 회차별 최저각 `reps_detail`, 각도 통계(무릎·고관절·몸통 기울기 `trunk_angle`), 흔들림·멈춤 이벤트, 안정성 점수, 세트별 Pose 신뢰도). `--target 100 110`, `--reps-per-set 10` 옵션. 계산 부분은 `summarize(df, ...)` 함수로 분리되어 있어 웹 서버(`server/`)도 이 함수를 가져다 씀 (CLI 출력은 동일) | `angles.csv` | `session_summary.json` |
| `PORTING_SPEC.md` | 폰 앱으로 이식하기 위한 **언어 무관 명세서** (공식, 기준값, 확인 필요 항목). 웹용 JS 이식본은 `../server/static/fitcue_core.js` | – | – |
| `gen_test_vectors.py` | `pose_utils.py` 결과로 이식 검증용 기준 값 생성. JS 이식본은 `node ../server/test_core.mjs` 로 이 값과 비교 | – | `test_vectors.json` |

## 실행 순서

```
영상 → step2 → angles.csv → step3 (그래프·반복·ROM)
                         → step4 (안정성 비교)
                         → step5 (세션 요약 JSON → 자가조정·LLM 입력)
```

1. 영상을 이 폴더에 둡니다. 기본 영상 이름은 `squat_sample.mp4`이고, 다른 영상은 `--video`로 지정합니다.
2. `python step2_angle.py --video squat.mp4` — 영상 창에서 `q` 또는 `ESC`로 종료하면 `angles.csv`가 저장됩니다. (`--video` 없이 실행하면 `squat_sample.mp4`)
3. `python step3_analyze.py` — 그래프와 회차별 요약이 생성됩니다.
4. `python step4_stability.py` — 안정성 지표를 계산합니다.
5. `python step5_session_summary.py --target 100 110` — 세션 요약 JSON을 만듭니다. (이벤트·점수 기준은 초기값이며 조정 대상)

### 조건별 안정성 비교

조명·거리·각도 등 **조건을 하나씩만 바꿔** 같은 동작을 촬영합니다. 촬영 시작 직후에 운동을 시작하고 끝나면 바로 종료하면 비교가 정확합니다. 영상 파일 이름에 조건을 넣어 두고(예: `bright_2m_side.mp4`) 한 번에 처리합니다.

```
python step2_angle.py --video bright_2m_side.mp4 dark_2m_side.mp4 bright_3m_side.mp4
python step4_stability.py
```

영상이 2개 이상이면 화면 없이 처리하고 `stability/<영상이름>.csv`로 자동 저장합니다. 영상 하나만 처리하려면 `--out stability/bright_2m_side.csv`처럼 저장 위치를 지정하면 됩니다. 이미 만든 `angles.csv`는 `stability/` 폴더에 조건이 드러나는 이름으로 옮겨도 됩니다.

```
stability/
├─ bright_2m_side.csv
├─ dark_2m_side.csv
└─ bright_3m_side.csv
```

`stability/`가 비어 있으면 `angles.csv` 하나만 분석합니다.

## 각도 정의

| 이름 | 계산 | 비고 |
|---|---|---|
| Knee | 엉덩이–무릎–발목 내각 | 서 있으면 약 180° |
| Hip | 어깨–엉덩이–무릎 내각 | |
| Ankle | 무릎–발목–발끝 내각 | |
| Trunk | 엉덩이→어깨 벡터와 수직선의 각 | 0° = 곧게 섬, 방향 구분 없음 |

- 모든 각도는 **내각**(직선 = 180°)입니다. 굴곡각(180° − 내각)이 필요하면 변환합니다. (팀 기준 확정 필요)
- 좌우 중 가시성(visibility) 합이 큰 쪽을 자동으로 선택합니다.
- 필요한 관절의 가시성이 0.5 미만이면 해당 각도는 빈칸으로 저장됩니다.

## 출력 지표

**`angles.csv`**: `frame, time_s, side, knee, hip, trunk, ankle, vis_shoulder, vis_hip, vis_knee, vis_ankle`

**`rep_summary.csv`**: 회차별 시간, 최소 무릎각, 바닥 지점의 고관절·몸통·발목 각도, 최대 몸통 기울기

**`stability_summary.csv`**

| 지표 | 의미 | 좋은 방향 |
|---|---|---|
| `missing_pct` | 영상 전체에서 각도가 비어 있는 프레임 비율 | 낮을수록 |
| `missing_active_pct` | 운동 구간(첫 반복 시작~마지막 반복 끝)만으로 잰 결측률. 영상 앞뒤 준비 시간의 영향이 없어 조건 비교에 우선 사용 | 낮을수록 |
| `jitter_deg` | 프레임 간 각도 떨림 | 낮을수록 |
| `reps` | 감지된 반복 횟수 (실제 횟수와 같아야 함) | 일치 |
| `min_knee_mean` | 회차별 최소 무릎각 평균 | – |
| `min_knee_std` | 회차별 최소 무릎각 표준편차 | 낮을수록 |

## 조정 가능한 값

| 값 | 위치 | 기본값 | 설명 |
|---|---|---|---|
| `SOURCE` | step2 | `squat_sample.mp4` | `--video`를 주지 않았을 때 쓰는 입력 영상 |
| `VIS` | step2 | 0.5 | 가시성 기준 |
| `DOWN_TH` / `UP_TH` | `pose_utils.py` (step3, step4, step5 가 import) | 130 / 160 | 반복 카운트 기준 (무릎 내각). **`pose_utils.py` 한 곳만 수정.** 웹 실시간 화면(JS)은 서버가 `/api/pose-config` 로 이 값을 내려줘서 자동으로 따라옴. 바꾼 뒤에는 `python gen_test_vectors.py` 로 `test_vectors.json` 재생성 → `node ../server/test_core.mjs` 로 확인 |
| `FPS` | step3 | 30 | 영상 fps (시간 축에만 영향) |

## 웹 서버·앱에서 가져다 쓰는 부분

`../server/` 는 이 폴더의 코드를 수정 없이 import 합니다.

| 함수 | 파일 | 용도 |
|---|---|---|
| `process_video(source, out_csv, show=True)` | `step2_angle.py` | 영상 1개 → 프레임별 각도 CSV 저장, DataFrame 반환 (영상을 못 열면 `None`). 서버에서는 `show=False` |
| `summarize(df, target=None, reps_per_set=0, ...)` | `step5_session_summary.py` | 각도 DataFrame → 세션 요약 dict |

폰에서 **촬영하며 실시간으로 분석**하는 화면(웹 서버 첫 화면의 "실시간 촬영")은 이 폴더의 `pose_utils.py` 를 JS 로 옮긴 코드를 씁니다. 자세한 사용법은 `../server/README.md` 를 보세요.

## 주의사항

- 측면에서 촬영해야 하며, 카메라에 가까운 쪽 다리의 값이 사용됩니다.
- 2D 영상 기반이라 촬영 각도에 따라 각도가 실제와 다르게 보일 수 있습니다.
- 영상·CSV·PNG 등 결과물은 `.gitignore`로 제외되어 저장소에 올라가지 않습니다. 공유가 필요한 데이터는 노션을 이용합니다.

## 향후 계획

- 조명·거리·각도별 안정성 테스트
- 뒤꿈치 들림·앞뒤 흔들림 지표 (어깨–엉덩이 길이로 정규화)
- 운동 5종별 기준 ROM 정리
- 스마트폰 카메라 연동: 웹 첫 화면의 "실시간 촬영"으로 1차 구현됨 (`../server/README.md`). PC 와 폰에서 같은 동작을 찍어 각도·반복 횟수를 비교하는 검증, 앱(Flutter) 연동은 남아 있음
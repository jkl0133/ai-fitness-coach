# FitCue — AI 기반 맞춤형 운동 자세 보조 시스템

산학실전캡스톤3 · 팀 **올헬스** · 멘토 올포랜드

운동 **영상**에서 관절 각도를 뽑아 반복 횟수·흔들림·안정성을 계산하고, 사용자별 **목표 가동범위(ROM)를 자동 조정**한 뒤, 결과를 **LLM 코칭 문장**으로 바꿔 주는 파이프라인입니다. 현재 대상 운동은 **스쿼트·런지(측면 촬영)** 입니다.

**배포 주소 (Render):** https://fitcue-kv8p.onrender.com/

> ⚠ 무료 플랜(Render Free)으로 올려 둔 데모입니다. 접속이 없으면 서버가 잠들어 **첫 접속이 느릴 수 있고**, 재배포·재시작 때 디스크가 비워져 **가입한 계정과 운동 기록, 저장된 개인화 목표가 사라질 수 있습니다.** 기록을 오래 남기려면 유료 플랜의 영구 디스크가 필요합니다 (`render.yaml` 주석, `server/README.md` 참고).

```
영상 ─► fitcue-data ─► stability ─► personalization ─► LLM_coaching ─► 코칭 문장
        (각도·횟수·요약)  (안정성 점수)  (목표 ROM 조정)     (규칙 + LLM)

웹 서버(server/): 영상 업로드 또는 폰 실시간 촬영 ─► fitcue-data ─► LLM_coaching   (stability·personalization 은 서버에서 연결됨)
```

## 폴더 구성

| 폴더 | 역할 | 자세한 설명 |
|---|---|---|
| `fitcue-data/` | MediaPipe 랜드마크 → 관절 각도 → 반복 횟수 → 세션 요약 JSON (step1~5), 핵심 계산 모듈 `pose_utils.py` | `fitcue-data/readme.md` |
| `stability/` | 사용자별 안정성 점수 (흔들림·멈춤·협응·깊이 재현성) | `stability/README.md` |
| `personalization/` | 세트 결과로 다음 목표 ROM을 조정하는 자가조정 엔진 | `personalization/README.md` |
| `LLM_coaching/` | 규칙 엔진 + LLM(Claude/OpenAI/mock)으로 코칭 피드백 생성 | `LLM_coaching/README.md` |
| `server/` | FastAPI 웹 서버: 영상 업로드(촬영 후 업로드 포함) 또는 폰 브라우저 **실시간 촬영·분석** → 각도 → 요약 → 코칭을 API 하나로 묶음 (위 폴더 코드를 import) | `server/README.md` |

반복 감지 기준 `DOWN_TH`/`UP_TH`(130/160)는 Python 쪽에서는 `fitcue-data/pose_utils.py` **한 곳**에서만 바꿉니다. step3·4·5와 `stability`가 모두 이 값을 가져다 씁니다.

> 폰 실시간 화면(`server/static/fitcue_core.js`)은 같은 계산을 JS 로 옮긴 것이지만 **기준값을 따로 가지고 있지 않습니다.** 서버가 `pose_utils.py` 의 값(`DOWN_TH`, `UP_TH`, `SMOOTH_WINDOW`, `VIS_THRESHOLD`)을 `/api/pose-config` 로 내려주고 화면이 시작할 때 받아 씁니다. 그래서 `pose_utils.py` 한 곳만 바꾸면 폰 화면도 따라갑니다. (바꾼 뒤에는 `python gen_test_vectors.py` 로 `test_vectors.json` 을 다시 만들고 `node server/test_core.mjs` 로 확인하세요.)

## 설치

**Python 3.10 ~ 3.11** 이 필요합니다 (`mediapipe==0.10.14` 고정). 가상환경은 **저장소 루트에 하나만** 만듭니다.

```powershell
# Windows PowerShell
python -m venv venv
venv\Scripts\activate                  # 실행 정책 오류가 나면: Set-ExecutionPolicy -Scope Process RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### requirements.txt 구조

루트 `requirements.txt` 는 아래 두 파일을 한 번에 설치합니다.

```
-r fitcue-data/requirements.txt     # mediapipe, opencv, numpy, pandas, matplotlib 등 (pip freeze 결과)
-r LLM_coaching/requirements.txt    # anthropic, openai, python-dotenv
-r server/requirements.txt          # fastapi, uvicorn, python-multipart (+ 테스트용 httpx)
```

| 패키지 | 쓰는 곳 |
|---|---|
| `mediapipe==0.10.14`, `protobuf==4.25.9` | 포즈 추정 (`step1`, `step2`). 최신 mediapipe 는 `mp.solutions` 가 없어 동작하지 않음 |
| `opencv-python`, `opencv-contrib-python` | 영상 읽기와 화면 표시 |
| `numpy`, `pandas` | 각도 계산, CSV 처리 (`pose_utils`, step2~5, `stability`) |
| `matplotlib` | 각도 그래프 (`step3`) |
| `anthropic`, `openai`, `python-dotenv` | LLM 코칭 (`coach.py`) |
| `fastapi`, `uvicorn`, `python-multipart` | 웹 서버 (`server/`). `httpx` 는 서버 테스트에만 사용 |

`stability/` 는 numpy(CLI에서 `--angles` 사용 시 pandas), `personalization/` 은 표준 라이브러리만 씁니다 (그래프 `--plot` 만 matplotlib).

**설치 오류가 나면**
- `UnicodeDecodeError`(cp949): `requirements.txt` 에 한글 주석을 넣으면 오래된 pip 이 잘못 읽습니다. 루트 파일은 영문만 유지하세요. (`fitcue-data/requirements.txt` 는 UTF-16 으로 저장되어 있습니다. 그래도 오류가 나면 폴더별로 `pip install -r fitcue-data/requirements.txt`, `pip install -r LLM_coaching/requirements.txt` 를 따로 실행하세요.)
- `venv/`, `.env`, `cert.pem`, `key.pem`, `__pycache__/`, `*.png`, `*.jpg` 는 `.gitignore` 로 제외되어 있어 저장소에 올라가지 않습니다. 서버가 만드는 기록 DB 폴더 `data/` 도 `.gitignore` 에 추가하세요 (통증 기록이 들어 있음): `Add-Content .gitignore "data/"`

LLM 코칭을 **실제 API로** 쓸 때만 키가 필요합니다. `LLM_coaching/.env.example` 을 `LLM_coaching/.env` 로 복사해 키를 넣으세요 (mock 모드는 키 불필요).

## 사용법

모든 명령은 해당 폴더로 이동한 뒤 실행합니다. 아래는 **처음부터 끝까지** 한 번 돌려 보는 순서입니다.

### 1) 각도 추출과 세션 요약 — `fitcue-data/`

스쿼트 측면 영상(어깨~발목이 보이게)을 `fitcue-data/` 폴더에 둡니다. 기본 영상 이름은 `squat_sample.mp4` 이고, 영상 파일은 저장소에 포함되어 있지 않습니다.

```bash
cd fitcue-data
python step2_angle.py --video squat.mp4        # 영상 -> angles.csv   (q 또는 ESC 로 중단하면 지금까지 저장)
python step3_analyze.py                        # 각도 그래프, 반복 횟수, 회차별 ROM  -> angles_plot.png, rep_summary.csv
python step5_session_summary.py                # 세션 요약 JSON                       -> session_summary.json
python step5_session_summary.py --target 100 110 --reps-per-set 10   # 목표 범위·세트당 횟수 지정
```

step2 옵션

| 옵션 | 설명 |
|---|---|
| `--video a.mp4` | 입력 영상 (생략하면 `squat_sample.mp4`) |
| `--video a.mp4 b.mp4 c.mp4` | 여러 개를 한 번에 처리. 각각 `stability/<영상이름>.csv` 로 저장, 화면 없음 |
| `--out 경로.csv` | 저장 위치 (영상이 1개일 때만) |
| `--no-show` | 화면 없이 빠르게 처리 |

조건별 안정성 비교(조명·거리·각도)는 영상 이름에 조건을 넣고 한꺼번에 처리한 뒤 step4 를 실행합니다.

```bash
python step2_angle.py --video bright_2m_side.mp4 dark_2m_side.mp4
python step4_stability.py                      # -> stability_summary.csv
```

### 2) 안정성 점수 — `stability/`

```bash
cd ../stability
python stability.py --summary ../fitcue-data/session_summary.json --angles ../fitcue-data/angles.csv
# -> session_summary_stability.json (개인화 입력), stability_profile.json (사용자별 기준)
```

### 3) 목표 ROM 자가조정 — `personalization/`

세트 결과를 받아 다음 목표 ROM을 조정합니다. 코드에서 `adapter` / `autoreg` 로 불러 쓰는 구조이고, 사용 예는 `personalization/README.md` 의 "가장 짧은 사용 예"를 보세요. 동작 확인용 시뮬레이션:

```bash
cd ../personalization
python simulate_autoreg.py                      # 가상 사용자로 규칙·퍼지 비교 표
python simulate_autoreg.py --plot --save-logs   # 그래프·세션 로그를 sim_output/ 에 저장
```

### 4) LLM 코칭 — `LLM_coaching/`

```bash
cd ../LLM_coaching
python coach.py sample_session_summary.json --context sample_context.json              # mock (키 불필요)
python coach.py ../fitcue-data/session_summary.json                                     # 1)의 결과 사용
python coach.py sample_session_summary.json --context sample_context.json --provider claude   # 또는 openai (.env 필요)
```

통증 4 이상이면 코칭 대신 중단 안내가 나오는 등 안전 규칙이 LLM보다 먼저 적용됩니다.

### 5) 웹 서버 — `server/`

**저장소 루트**에서 실행합니다 (앞 단계에서 하위 폴더로 이동했다면 `cd ..`로 돌아오세요). 영상 한 개를 올리면 위 1)~4)의 step2 → step5 → 코칭을 한 번에 돌려 줍니다.

```bash
cd ..
uvicorn server.main:app --reload       # http://127.0.0.1:8000 (화면), /docs (API 테스트)
```

첫 화면(`/`) 하나에서 **운동 종류**와 **입력 방식**을 고릅니다 (예전 `/live` 주소는 첫 화면으로 이동합니다).
로그인(이름 + PIN)하면 기록과 개인화 목표가 저장되어 다음 운동에 이어집니다 (선택). 실시간 촬영은 **세트 단위**로 진행합니다: 세트 종료 → 다음 세트 목표 표시 → 다음 세트 시작 → … → 리포트.

| 입력 방식 | 기능 | 폰에서 쓰려면 |
|---|---|---|
| 🎞 영상 업로드 | 📷 폰 카메라 앱으로 촬영 후 업로드 / 저장된 영상 / angles.csv 업로드 | 같은 Wi-Fi + `--host 0.0.0.0` (HTTP 가능) |
| 🎥 실시간 촬영 | 폰 브라우저가 카메라를 직접 열고 **촬영하는 동안 실시간 분석** (목표 깊이 게이지, 반복마다 O/X, 목표보다 30° 넘게 깊으면 경고, 통증 입력) | **HTTPS 필요** — 터널(`cloudflared`) 권장. HTTP 에서는 이 항목이 비활성화됨 |

- 운동 목록은 스쿼트와 런지(무릎 각도 기준)를 사용할 수 있고, 데드리프트·푸시업은 "준비 중"으로 표시됩니다.

- 외부에 공개할 때는 `FITCUE_API_KEY` 를 꼭 설정하고, 화면의 "접근 키" 칸에 **같은 값**을 입력합니다.
- 설치부터 터널, 문제 해결까지는 `server/README.md` 를 보세요.

## 테스트

`node server/test_core.mjs` 는 Node.js 가 설치되어 있어야 합니다. 나머지는 Python 만 있으면 됩니다.

```bash
cd fitcue-data      && python test_pose_utils.py    # 7개  (각도·반복 감지, test_vectors.json 과 같은 기준)
cd stability        && python test_stability.py     # 15개
cd personalization  && python test_autoreg.py       # 82개
python -m server.test_server                        # 198개 (저장소 루트에서)
node server/test_core.mjs                           # 실시간 화면의 JS 계산이 Python 과 같은지 (기준값은 pose_utils.py 에서 읽음, python 도 필요)
```

## 현재 상태와 한계

- `step2_angle.py` 는 **영상 파일만** 입력으로 받습니다 (PC 카메라 직접 입력 없음). 카메라 촬영은 웹 서버(`server/`) 첫 화면의 "영상 업로드(촬영 후 업로드)"와 "실시간 촬영"으로 합니다.
- 폰 실시간 촬영 분석은 브라우저용 MediaPipe 를 쓰므로 Python(0.10.14)과 랜드마크 값이 조금 다를 수 있습니다. **같은 동작을 PC(step2)와 폰으로 각각 찍어 각도·반복 횟수를 비교하는 검증이 아직 남아 있습니다.**
- 웹 서버는 이름 + PIN 으로 로그인한 사용자의 기록·개인화 목표를 SQLite(`data/fitcue.db`)에 저장합니다 (로그인하지 않으면 저장 안 함). `stability` 는 서버에서 세트 점수를 사용자별 기준으로 다시 계산하도록 연결되어 있고(`FITCUE_STABILITY=off` 로 끔, 로그인 사용자의 프로필은 DB 에 저장), `personalization` 은 서버에 연결되어 세트가 끝날 때 다음 세트 목표를 계산하지만 `coach.py` 의 코칭 문구에는 아직 반영되지 않습니다. 저장 위치·보관 방식은 팀 협의가 필요합니다.
- 측면 촬영 스쿼트·런지만 대상입니다. 런지는 스쿼트와 같은 무릎 각도·반복 감지(130°/160°)와 깊이 판정(시작 목표 100°, 입력 가능. 개인화로 목표가 내려가도 90° 밑으로는 가지 않음)을 쓰고, 안정성 점수에 아래를 더합니다 (`server/lunge.py`, **기준값은 모두 임시**).
- 각도 표기: 이 프로젝트의 무릎 각도는 **내각**(서 있으면 180°, 굽힐수록 작아짐)입니다. 논문은 보통 다리를 편 상태를 0°로 재므로(굽힘 각도 = 180° − 내각) 숫자를 그대로 가져오면 안 됩니다. 예: 목표 100°는 논문 기준 굽힘 80°, 90°는 굽힘 90°, 경고 70°는 굽힘 110°입니다.
  - 몸통: 한 회차에서 몸통 각도 변화 15° 이상 / 최근 5프레임 평균 기준 초당 45° 이상 급변 / 3° 이상 방향 전환 4회 이상
  - 앞발: 발이 땅에 놓인 바닥 구간(무릎각이 그 회차 최저+15° 이내)에서만 봅니다. 앞 방향을 알면(시작 화면의 "앞발이 있는 쪽"을 골랐거나, 고르지 않았을 때는 코 - 엉덩이가 몸통 길이의 15% 이상 차이 날 때) 그 방향에 있는 발을 앞발로 보고 뒤꿈치가 몸통 길이의 6% 이상 올라가면 표시, 방향을 모르면 두 발의 움직임만 봅니다(뒤쪽 발은 뒤꿈치가 드는 게 정상이라 뒤꿈치는 앞발만 봅니다. 자동 판단은 틀릴 수 있어 직접 고르는 쪽이 정확합니다). 발목이 몸통 길이의 12% 이상 움직이면 표시 (옆모습에서 MediaPipe 가 왼·오른발 이름을 바꿔 붙이는 일이 있어 이름 대신 위치로 따라갑니다)
  - 복귀: 올라오는 구간의 몸통 흔들림, 회차 전후 두 발 사이 간격 차이(몸통 길이의 25% 이상)
  - 보폭(몸통 길이 대비)은 참고값으로만 기록하고 판정하지 않습니다.
  - 판정된 회차는 `events` 에도 `trunk_sway` / `front_foot` / `return` 으로 들어갑니다 (`set`, `rep`, `joint`, `cause`). 기존 `tremor` / `pause` 와 같은 형식이라 코칭이 읽을 수 있지만, `coach.py` 는 아직 이 종류를 읽지 않아 무시합니다 (기존 stability·개인화 계산은 `tremor`/`pause` 만 보므로 영향 없음).
  - 무릎 각도는 카메라에 가까운 다리가 아니라 **앞다리**를 씁니다. 내려가기 시작할 때 엉덩이에서 더 멀리 나간 발목 쪽으로 앞 방향을 한 번 정하고, 다시 설 때까지 고정해서 그쪽에 있는 발목의 다리를 앞다리로 봅니다 (프레임마다 새로 고르면 값이 두 다리 사이를 오가므로). 위치로 고르기 때문에 MediaPipe 가 왼·오른쪽 이름을 바꿔도 영향이 없고, 방향을 아직 모를 때는 두 무릎의 평균입니다. 화면과 서버가 같은 규칙(`pose_utils.FrontKneeTracker` / `fitcue_core.js FrontKneeTracker`)을 씁니다. 앞다리가 자꾸 바뀌어 보이면 시작 화면의 "앞발이 있는 쪽"에서 화면 왼쪽/오른쪽을 직접 고를 수 있고(`front_dir`: 0 자동 / 1 오른쪽 / -1 왼쪽), 이때는 그 방향으로 고정합니다 (앞면 카메라는 화면이 좌우 반전이라 영상 좌표로는 반대로 바꿔 씁니다). 양쪽 무릎·발 위치 열이 없는 예전 CSV 는 기존 무릎각 그대로 분석합니다.
  발 판정에는 `pose_utils.FOOT_COLS` 열(몸통 길이, 엉덩이·코 x, 양쪽 발목 x·y, 뒤꿈치 y, 가시성)이 필요합니다. 실시간 촬영과 step2 영상 분석이 이 열을 만들고, 열이 없는 예전 CSV 는 발·복귀(발) 판정만 건너뜁니다. 협응(고관절-무릎) 판정은 스쿼트용이라 건너뜁니다. 데드리프트·푸시업은 각도 정의·기준값·코칭 규칙이 없어 선택할 수 없고, 정면·대각선 촬영도 기준이 없습니다.
- `stability` 의 협응 판정이 정상 스쿼트를 이탈로 잡을 수 있어 실제 영상 기준 조정이 필요합니다 (팀 논의 중).
- `LLM_coaching/coach.py` 는 아직 개인화 결과(세트별 목표 범위)와 몸통 기울기(`trunk_angle`)를 사용하지 않습니다. 몸통 기울기의 '과도한 숙임' 기준도 미정입니다.
- 이 코드는 운동 보조 연구용이며 의료 진단이나 치료를 대체하지 않습니다.
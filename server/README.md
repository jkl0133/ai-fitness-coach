# FitCue 웹 서버 (FastAPI)

팀원 코드(`fitcue-data/`, `LLM_coaching/`)를 **수정하지 않고 import** 해서 웹 API와 화면으로 묶었습니다.
(유일한 변경: `step5_session_summary.py` 의 계산 부분을 `summarize(df, ...)` 함수로 분리. CLI 출력은 그대로입니다.)

```
[A] 영상 업로드   브라우저/앱 ──영상──▶ POST /api/analyze-video
                              ├ step2_angle.process_video()        영상 → 프레임별 각도
                              ├ step5_session_summary.summarize()  각도 → 세션 요약
                              └ coach.generate_feedback()          요약 → 코칭 피드백

[B] 실시간(/live) 폰 브라우저가 카메라+MediaPipe+fitcue_core.js 로 각도 계산 ──프레임별 각도──▶ POST /api/analyze-rows
                              ├ step5_session_summary.summarize()
                              └ coach.generate_feedback()          (영상·MediaPipe 는 서버에서 쓰지 않음)
```

## 실행 (프로젝트 최상위 폴더에서)

```bash
pip install -r requirements.txt          # 루트 requirements.txt 가 server/requirements.txt 까지 설치
uvicorn server.main:app --reload
```

- http://127.0.0.1:8000 — 웹 화면 (촬영 후 업로드 / 영상 업로드 / angles.csv 업로드)
- http://127.0.0.1:8000/live — 실시간 촬영·분석 화면 (아래 참고, 폰에서는 HTTPS 필요)
- http://127.0.0.1:8000/docs — API 테스트 화면
- http://127.0.0.1:8000/api/health — 상태 확인 (`auth_required` 가 `true` 면 접근 키가 설정된 상태)

같은 Wi-Fi의 폰에서 접속하려면 `uvicorn server.main:app --host 0.0.0.0` 으로 실행하고 `http://<컴퓨터IP>:8000` 을 엽니다.
첫 화면(`/`)에서 **📷 카메라로 촬영**(폰의 기본 카메라 앱이 열리고, 촬영이 끝나면 자동 선택)과 **🎞 영상 업로드**(저장된 영상 선택) 중 고를 수 있습니다. 이 두 방식은 **HTTP 로도 동작**합니다. (촬영이 끝난 뒤 한 번에 분석하며, 촬영 중 실시간 분석은 아래 `/live` 입니다.)

Claude/OpenAI 를 쓰려면 `LLM_coaching/.env` 에 API 키를 넣습니다. 키는 서버에만 둡니다.

## API

| 경로 | 입력 | 용도 |
|---|---|---|
| `POST /api/analyze-video` | 영상 파일 + 목표 각도 등 | 영상 → 요약 + 피드백 한 번에 |
| `POST /api/analyze-csv` | `angles.csv` | MediaPipe 없이 테스트할 때 |
| `POST /api/coach` | step5 요약 JSON | 앱이 폰에서 직접 분석하는 경우 |
| `POST /api/analyze-rows` | 프레임별 각도 JSON (`/live` 화면이 보냄) | 실시간 촬영 결과 → 요약 + 피드백 (영상·MediaPipe 없이) |
| `GET /api/pose-config` | – | `/live` 가 쓰는 기준값(`pose_utils.py` 의 값). 접근 키 불필요 |
| `GET /api/health` | – | 상태 확인 (접근 키 필요 여부도 표시) |

폼/JSON 항목: `target_low`, `target_high`(함께 지정, 0 ≤ low < high ≤ 180), `reps_per_set`(0~1000), `provider`(`mock`/`claude`/`openai`), `context`(context.json 내용, 선택).

응답 상태 코드: 400 입력 오류 · 401 접근 키 오류 · 413 용량 초과 · 422 영상/데이터를 처리할 수 없음 · 429 LLM 호출 한도 · 502 LLM 호출 실패 · 503 분석 중이라 대기 시간 초과.

## 실시간 촬영·분석 (`/live`)

폰 브라우저가 **카메라를 직접 열고**, 촬영하는 동안 화면에서 바로 MediaPipe 로 포즈를 분석합니다.
스켈레톤, 무릎 각도, 반복 횟수가 실시간으로 보이고(반복마다 진동), 종료하면 서버가 요약과 코칭 피드백을 돌려줍니다.

**사용 순서**
1. **카메라 켜기** → 모델을 불러온 뒤 카메라가 켜집니다. 영상 아래에 지금 열린 카메라(`카메라: 후면 · …`)가 표시됩니다.
2. 폰을 세워 고정하고 옆에서 어깨~발목이 모두 보이게 맞춥니다. **전/후면 버튼**으로 카메라를 바꿀 수 있습니다 (폰이 카메라 종류 요청을 무시하면 다음 카메라를 직접 선택해 엽니다).
3. **녹화 시작** → 5초 카운트다운 동안 자리로 이동 → 운동 (반복마다 진동) → **종료하고 분석**.
4. 서버가 요약과 코칭을 돌려줍니다. 접근 키가 틀려 오류가 나면 "접근 키" 칸을 채운 뒤 **다시 분석**을 누르세요 (촬영 기록은 유지됩니다). **CSV 저장**으로 프레임별 각도를 내려받을 수 있습니다.

**동작 원리:** 각도·횟수 계산은 `fitcue-data/pose_utils.py` 를 JS 로 옮긴 `static/fitcue_core.js` 가 합니다. 브라우저는 프레임별 각도(step2 CSV 와 같은 열)만 서버로 보내고, 서버가 step5 → coach 를 돌립니다. **영상은 서버로 올라가지 않습니다.**

### HTTPS 가 필요한 이유

브라우저는 **HTTPS(또는 localhost)** 에서만 페이지가 카메라를 열 수 있게 합니다. `http://<IP>:8000/live` 는 카메라가 열리지 않고, 화면에 "⚠ HTTPS 가 아니면 카메라를 켤 수 없습니다" 경고가 표시됩니다. (첫 화면 `/` 의 "📷 카메라로 촬영"은 폰의 카메라 앱을 부르는 방식이라 HTTP 에서도 됩니다.) 방법은 택1:

### 방법 A. 터널 (cloudflared) — 시연에 권장

내 컴퓨터 서버에 임시 HTTPS 주소를 붙여 줍니다. 계정 가입이 필요 없고, 폰은 같은 Wi-Fi 가 아니어도(모바일 데이터도) 됩니다.

```powershell
# 1) 한 번만 설치 (설치 후 PowerShell/VS Code 를 완전히 다시 열어야 명령이 인식됨)
winget install --id Cloudflare.cloudflared

# 2) 터미널 1: 서버 (저장소 루트, venv 켠 상태)
$env:FITCUE_API_KEY = "정한비밀번호"          # 공개 주소를 만들 때는 설정 권장
uvicorn server.main:app

# 3) 터미널 2: 터널
cloudflared tunnel --url http://localhost:8000
```

출력되는 `https://무작위이름.trycloudflare.com` 뒤에 `/live` 를 붙여 폰에서 엽니다.

- 주소는 **터널을 켤 때마다 바뀝니다.** 터널을 끄면(또는 컴퓨터가 절전·네트워크 끊김) 그 주소는 못 씁니다. 터널 창을 닫지 마세요. 서버(`uvicorn`)만 다시 켜는 건 괜찮습니다.
- 주소를 아는 사람은 누구나 접속할 수 있으므로 `FITCUE_API_KEY` 를 설정하세요.
- 해당 주소에서 `Error 1033` 이 나오면 터널이 꺼진 것입니다. 터널을 다시 켜고 **새 주소**로 접속하세요. 계속 연결 오류가 나면 `cloudflared tunnel --protocol http2 --url http://localhost:8000` 을 써 보세요.
- `cloudflared` 를 찾을 수 없다고 나오면: 설치 직후에는 터미널이 새 PATH 를 모릅니다. VS Code(또는 PowerShell)를 완전히 종료했다가 다시 열거나, 현재 터미널에서 `$env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [Environment]::GetEnvironmentVariable("Path","User")` 를 실행하세요.
- 카카오톡·인스타 등 **앱 안 브라우저**는 카메라를 막는 경우가 많습니다. 주소를 복사해 Chrome(안드로이드)/Safari(아이폰)에 붙여 넣어 여세요.

### 방법 B. 자체 서명 인증서 (같은 Wi-Fi)

```powershell
pip install cryptography
python server/make_cert.py          # cert.pem, key.pem 생성 (.gitignore 에 이미 포함, 커밋 금지)
uvicorn server.main:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

폰에서 `https://<컴퓨터IP>:8443/live` → 경고 화면에서 "고급 → 계속". 경고를 넘긴 페이지에서 카메라가 허용되는지는 **폰·브라우저에 따라 다르고 확인되지 않았습니다.** 안 되면 방법 A 를 쓰세요. 컴퓨터 IP 가 바뀌면 인증서를 다시 만들어야 합니다.

### 접근 키 (`FITCUE_API_KEY`)

서버를 켤 때 설정한 값을 화면의 **"접근 키" 칸에 똑같이** 입력해야 합니다 (따옴표·공백 없이, 대소문자 구분). 서버에 설정하지 않았다면 칸을 비워도 됩니다. 입력한 키는 그 탭을 닫기 전까지 기억됩니다. 값을 바꾸려면 서버를 다시 시작하세요.

### 카메라가 안 켜질 때

| 증상 | 원인과 해결 |
|---|---|
| `Permission denied` / "카메라 권한이 차단되었습니다" | 이 사이트의 카메라 권한이 차단됨 → 주소창 왼쪽 아이콘 > 권한 > 카메라 **허용** 후 새로고침. 폰 설정에서 브라우저 앱의 카메라 권한도 확인 |
| 화면에 "⚠ HTTPS 가 아니면 카메라를 켤 수 없습니다"가 보이고 카메라가 안 켜짐 | HTTP 로 연 것 → https:// 터널 주소로 접속 |
| 카메라를 다른 앱이 쓰고 있다고 나옴 | 카메라/화상통화 앱을 모두 종료 |
| 전/후면 버튼이 안 먹음 | 화면 맨 아래 버전 표기(`live v…`)와 `카메라:` 줄을 확인. 예전 화면이 캐시된 경우 새로고침 (서버는 화면 파일을 캐시하지 않게 응답함) |

### 참고
- MediaPipe 파일은 폰이 인터넷(jsdelivr, storage.googleapis.com)에서 받습니다. 서버에 모델을 두는 기능은 아직 없습니다.
- 브라우저 MediaPipe 는 Python(0.10.14)과 랜드마크 값이 조금 다를 수 있습니다. 같은 동작을 PC(step2)와 폰(`/live`)으로 각각 찍어 각도·횟수를 비교해 보세요.
- 폰 성능에 따라 fps 가 낮을 수 있고, 15fps 미만이면 화면에 경고가 뜹니다.
- `static/fitcue_core.js` 에는 기준값(`DOWN_TH`, `UP_TH`, `SMOOTH_WINDOW`, `VIS_THRESHOLD`)이 **적혀 있지 않습니다.** 화면이 시작할 때 `GET /api/pose-config` 로 `pose_utils.py` 의 값을 받아 쓰므로, 기준값은 `pose_utils.py` 한 곳에서만 바꾸면 됩니다.

## 공개할 때 꼭 확인

| 환경변수 | 기본 | 설명 |
|---|---|---|
| `FITCUE_API_KEY` | 없음 | 설정하면 `/api/*` 호출에 `X-API-Key` 헤더가 필요(웹 화면은 "접근 키" 칸). **외부에 열 때는 반드시 설정** — 없으면 주소를 아는 누구나 분석 API 와 LLM 비용을 쓸 수 있음. PowerShell: `$env:FITCUE_API_KEY = "값"` (서버를 켜는 창에서, 서버 시작 전에) |
| `FITCUE_LLM_PER_HOUR` | 30 | 같은 주소에서 `claude`/`openai` 를 부를 수 있는 시간당 횟수 (`mock` 은 제한 없음) |
| `FITCUE_MAX_UPLOAD_MB` | 300 | 영상 업로드 상한 |

- 영상 분석은 **한 번에 하나**만 처리합니다. 동시에 오면 뒤 요청은 최대 120초 기다린 뒤 503 을 받습니다. 분석 중에도 다른 API(상태 확인, CSV 분석 등)는 막히지 않습니다.
- 주소별 호출 한도는 서버 메모리에 저장되어 재시작하면 초기화됩니다.
- 아이폰 기본 형식(HEVC)으로 찍은 영상은 OpenCV가 못 읽을 수 있습니다 (설정 > 카메라 > 포맷 > '호환성 우선').

## 테스트

```bash
python -m server.test_server        # 53개 (저장소 루트에서). MediaPipe 없이 가짜 분석기로 동작, httpx 필요. JS 에 기준값이 복사되어 있지 않은지도 검사
node server/test_core.mjs           # Node.js 와 python 필요. JS 이식(fitcue_core.js)이 pose_utils.py 의 기준값으로 fitcue-data/test_vectors.json 과 같은 값을 내는지, test_vectors.json 이 최신 기준값으로 만들어졌는지
```

## 아직 연결하지 않은 것

- `stability/`, `personalization/` 은 이 파이프라인에 들어 있지 않습니다 (`coach.py` 가 아직 그 결과를 읽지 않음).
- 결과를 저장하지 않습니다 (DB·사용자 로그인 없음). 분석할 때마다 새로 계산해 돌려주기만 합니다.
- 실제 폰·실제 MediaPipe 로 `/` 영상 분석과 `/live` 실시간 분석을 돌려 보는 검증은 팀 환경에서 한 번 해야 합니다 (개발 환경에서는 가짜 카메라·가짜 포즈 모델로 화면 흐름만 확인).
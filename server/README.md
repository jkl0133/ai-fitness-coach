# FitCue 웹 서버 (FastAPI)

팀원 코드(`fitcue-data/`, `LLM_coaching/`)를 **수정하지 않고 import** 해서 웹 API와 화면으로 묶었습니다.
(유일한 변경: `step5_session_summary.py` 의 계산 부분을 `summarize(df, ...)` 함수로 분리. CLI 출력은 그대로입니다.)

```
브라우저/앱 ──영상 업로드──▶ POST /api/analyze-video
                              ├ step2_angle.process_video()        영상 → 프레임별 각도
                              ├ step5_session_summary.summarize()  각도 → 세션 요약
                              └ coach.generate_feedback()          요약 → 코칭 피드백
```

## 실행 (프로젝트 최상위 폴더에서)

```bash
pip install -r requirements.txt          # 루트 requirements.txt 가 server/requirements.txt 까지 설치
uvicorn server.main:app --reload
```

- http://127.0.0.1:8000 — 웹 화면 (영상 또는 angles.csv 업로드)
- http://127.0.0.1:8000/docs — API 테스트 화면

같은 Wi-Fi의 폰에서 접속하려면 `uvicorn server.main:app --host 0.0.0.0` 으로 실행하고 `http://<컴퓨터IP>:8000` 을 엽니다.
웹 화면에서 **📷 카메라로 촬영**(폰의 기본 카메라 앱이 열리고, 촬영이 끝나면 자동 선택)과 **🎞 영상 업로드**(저장된 영상 선택) 중 고를 수 있습니다. 둘 다 HTTP 로 동작합니다.
(브라우저가 카메라를 직접 열어 촬영 화면을 보면서 실시간 분석하는 방식은 HTTPS 가 필요해 이 서버의 범위가 아닙니다.)

Claude/OpenAI 를 쓰려면 `LLM_coaching/.env` 에 API 키를 넣습니다. 키는 서버에만 둡니다.

## API

| 경로 | 입력 | 용도 |
|---|---|---|
| `POST /api/analyze-video` | 영상 파일 + 목표 각도 등 | 영상 → 요약 + 피드백 한 번에 |
| `POST /api/analyze-csv` | `angles.csv` | MediaPipe 없이 테스트할 때 |
| `POST /api/coach` | step5 요약 JSON | 앱이 폰에서 직접 분석하는 경우 |
| `POST /api/analyze-rows` | 프레임별 각도 JSON (`/live` 화면이 보냄) | 실시간 촬영 결과 → 요약 + 피드백 (영상·MediaPipe 없이) |
| `GET /api/health` | – | 상태 확인 (접근 키 필요 여부도 표시) |

폼/JSON 항목: `target_low`, `target_high`(함께 지정, 0 ≤ low < high ≤ 180), `reps_per_set`(0~1000), `provider`(`mock`/`claude`/`openai`), `context`(context.json 내용, 선택).

응답 상태 코드: 400 입력 오류 · 401 접근 키 오류 · 413 용량 초과 · 422 영상/데이터를 처리할 수 없음 · 429 LLM 호출 한도 · 502 LLM 호출 실패 · 503 분석 중이라 대기 시간 초과.

## 실시간 촬영·분석 (`/live`)

폰 브라우저가 **카메라를 직접 열고**, 촬영하는 동안 화면에서 바로 MediaPipe 로 포즈를 분석합니다.
스켈레톤, 무릎 각도, 반복 횟수가 실시간으로 보이고(반복마다 진동), 종료하면 서버가 요약과 코칭 피드백을 돌려줍니다.

1. 카메라 켜기 → 폰을 세워 고정하고 옆에서 어깨~발목이 보이게 → **녹화 시작**(5초 카운트다운 동안 자리로 이동) → **종료하고 분석**
2. 각도·횟수 계산은 `fitcue-data/pose_utils.py` 를 JS 로 옮긴 `static/fitcue_core.js` 가 합니다. 브라우저는 프레임별 각도(step2 CSV 와 같은 열)만 서버로 보내고, 서버가 step5 → coach 를 돌립니다. 영상은 서버로 올라가지 않습니다.
3. 전/후면 카메라 전환, CSV 저장 버튼이 있습니다.

**브라우저는 HTTPS 에서만 카메라를 열 수 있습니다.** 방법은 택1:

| 방법 | 순서 |
|---|---|
| 터널 (가장 간단) | `uvicorn server.main:app` 실행 후 `cloudflared tunnel --url http://localhost:8000` → 출력된 `https://….trycloudflare.com/live` 를 폰에서 연다 |
| 자체 서명 인증서 | `pip install cryptography` → `python server/make_cert.py` → `uvicorn server.main:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem` → 폰에서 `https://<컴퓨터IP>:8443/live` (경고 화면에서 계속 진행). `cert.pem`/`key.pem` 은 커밋 금지(`.gitignore` 에 추가) |

참고
- MediaPipe 파일은 폰이 인터넷(jsdelivr, storage.googleapis.com)에서 받습니다. 서버에 모델을 두는 기능은 아직 없습니다.
- 브라우저 MediaPipe 는 Python(0.10.14)과 랜드마크 값이 조금 다를 수 있으니, 같은 동작을 PC(step2)와 폰(`/live`)으로 각각 찍어 각도·횟수를 비교해 보세요.
- 폰 성능에 따라 fps 가 낮을 수 있고, 15fps 미만이면 화면에 경고가 뜹니다.

## 공개할 때 꼭 확인

| 환경변수 | 기본 | 설명 |
|---|---|---|
| `FITCUE_API_KEY` | 없음 | 설정하면 `/api/*` 호출에 `X-API-Key` 헤더가 필요. **외부에 열 때는 반드시 설정** (없으면 누구나 LLM 비용을 쓸 수 있음) |
| `FITCUE_LLM_PER_HOUR` | 30 | 같은 주소에서 `claude`/`openai` 를 부를 수 있는 시간당 횟수 (`mock` 은 제한 없음) |
| `FITCUE_MAX_UPLOAD_MB` | 300 | 영상 업로드 상한 |

- 영상 분석은 **한 번에 하나**만 처리합니다. 동시에 오면 뒤 요청은 최대 120초 기다린 뒤 503 을 받습니다. 분석 중에도 다른 API(상태 확인, CSV 분석 등)는 막히지 않습니다.
- 주소별 호출 한도는 서버 메모리에 저장되어 재시작하면 초기화됩니다.
- 아이폰 기본 형식(HEVC)으로 찍은 영상은 OpenCV가 못 읽을 수 있습니다 (설정 > 카메라 > 포맷 > '호환성 우선').

## 테스트

```bash
python -m server.test_server        # 49개. MediaPipe 없이 가짜 분석기로 동작
node server/test_core.mjs           # JS 이식(fitcue_core.js)이 fitcue-data/test_vectors.json 과 같은 값을 내는지
```

## 아직 연결하지 않은 것

- `stability/`, `personalization/` 은 이 파이프라인에 들어 있지 않습니다 (`coach.py` 가 아직 그 결과를 읽지 않음).
- 실제 폰·실제 MediaPipe 로 `/` 영상 분석과 `/live` 실시간 분석을 돌려 보는 검증은 팀 환경에서 한 번 해야 합니다 (개발 환경에서는 가짜 카메라·가짜 포즈 모델로 화면 흐름만 확인).
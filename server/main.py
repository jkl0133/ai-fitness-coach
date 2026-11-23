"""FitCue 웹 서버 (FastAPI)

팀원 코드를 고치지 않고 import 해서 쓴다.
  fitcue-data/step2_angle.py           영상 -> 프레임별 각도 (process_video)
  fitcue-data/step5_session_summary.py 각도 -> 세션 요약 (summarize)
  LLM_coaching/coach.py                세션 요약 -> 코칭 피드백 (generate_feedback)

실행 (프로젝트 최상위 폴더에서):
  uvicorn server.main:app --reload
  -> http://127.0.0.1:8000        웹 화면
  -> http://127.0.0.1:8000/docs   API 테스트 화면
  -> 첫 화면(/) 에서 운동 종류와 입력 방식(실시간 촬영 / 영상 업로드)을 고른다 (실시간 촬영은 HTTPS 필요)

환경변수 (모두 선택)
  FITCUE_API_KEY         설정하면 /api/* 호출에 헤더 X-API-Key 가 필요하다 (외부에 공개할 때 반드시 설정)
  FITCUE_MAX_UPLOAD_MB   영상 업로드 상한 (기본 300)
  FITCUE_DB              기록 저장 SQLite 파일 위치 (기본 <저장소>/data/fitcue.db)
  FITCUE_LLM_PER_HOUR    같은 주소에서 mock 이 아닌 LLM(claude/openai)을 부를 수 있는 시간당 횟수 (기본 30)
"""
import hmac
import io
import json
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# 폴더 이름에 '-'가 있어서(fitcue-data) 패키지로 import 할 수 없으므로 경로를 직접 추가한다.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fitcue-data"))
sys.path.insert(0, str(ROOT / "LLM_coaching"))

import pose_utils as pu                       # noqa: E402  (기준값의 유일한 출처)
from step5_session_summary import summarize  # noqa: E402
from coach import generate_feedback          # noqa: E402
from server import db, lunge, personal, stab  # noqa: E402  (db: 기록 저장, personal: 다음 세트 목표, stab: 안정성, lunge: 깊이 없는 운동)

PROVIDERS = {"mock", "claude", "openai"}
# 운동 종류.  각도 계산·반복 횟수·코칭 기준은 '무릎 각도로 재는 운동'(스쿼트, 런지)만 만들어져 있다.
# 나머지는 목록에 보이되 enabled=False 로 막아 둔다 (각도 정의·기준값·코칭 규칙이 생기면 켠다).
# 런지: 같은 무릎 각도·반복 감지(130/160)와 깊이 판정(목표 90°)을 쓰고, 안정성에 몸통 흔들림(lunge.py)을 더한다.
#       안정성의 협응(고관절-무릎) 판정은 스쿼트용이라 건너뛴다 (stab.py).
EXERCISES = [
    {"id": "squat", "name": "스쿼트", "enabled": True, "joint": "knee", "view": "측면",
     "target_depth": 110, "target_low": 105, "target_high": 115, "tip": "카메라를 몸의 옆(측면)에 두고 어깨~발목이 모두 보이게 촬영하세요. 정면·대각선이면 판정이 부정확해요."},
    {"id": "lunge", "name": "런지", "enabled": True, "joint": "knee", "view": "측면", "trunk_sway": True, "front_knee": True,
     "target_depth": 100, "target_low": 95, "target_high": 105, "min_depth": 90,
     "tip": "카메라를 몸의 옆(측면)에 두고 어깨~발목이 모두 보이게 촬영하세요. 정면·대각선이면 판정이 부정확해요. 100°에서 시작해 점점 90°(정상 런지 깊이)까지 내려가고, 90° 밑으로는 목표를 낮추지 않습니다. 몸통은 세운 채 유지하세요."},
    {"id": "deadlift", "name": "데드리프트", "enabled": False},
    {"id": "pushup", "name": "푸시업", "enabled": False},
]
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}
MAX_UPLOAD = int(float(os.environ.get("FITCUE_MAX_UPLOAD_MB", "300")) * 1024 * 1024)
MAX_CSV = 20 * 1024 * 1024
MIN_FRAMES = 10
LLM_PER_HOUR = int(os.environ.get("FITCUE_LLM_PER_HOUR", "30"))
BUSY_WAIT_S = 120

app = FastAPI(title="FitCue API")
STATIC = Path(__file__).parent / "static"

_video_lock = threading.Lock()              # MediaPipe 분석은 한 번에 하나만
_llm_calls = defaultdict(deque)             # 주소별 LLM 호출 시각
_llm_lock = threading.Lock()


# ---------------------------------------------------------------- 공통 검사
def require_key(request: Request):
    """FITCUE_API_KEY 가 설정되어 있으면 헤더 X-API-Key 가 같아야 한다."""
    key = os.environ.get("FITCUE_API_KEY")
    if key and not hmac.compare_digest(request.headers.get("x-api-key", ""), key):
        raise HTTPException(401, "접근 키가 없거나 올바르지 않습니다 (X-API-Key).")


def check_provider(provider: str, request: Request) -> str:
    if provider not in PROVIDERS:
        raise HTTPException(400, f"provider 는 {sorted(PROVIDERS)} 중 하나여야 합니다.")
    if provider != "mock":
        host = request.client.host if request.client else "?"
        now = time.time()
        with _llm_lock:
            q = _llm_calls[host]
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= LLM_PER_HOUR:
                raise HTTPException(429, f"LLM 호출 한도({LLM_PER_HOUR}회/시간)를 넘었습니다.")
            q.append(now)
    return provider


def parse_context(text: Optional[str]) -> dict:
    if not text:
        return {}
    try:
        ctx = json.loads(text)
    except json.JSONDecodeError:
        raise HTTPException(400, "context 가 올바른 JSON이 아닙니다.")
    if not isinstance(ctx, dict):
        raise HTTPException(400, "context 는 JSON 객체여야 합니다.")
    return ctx


_auth_calls = defaultdict(deque)             # 주소별 가입·로그인 시도 시각
AUTH_PER_10MIN = 30


def check_auth_rate(request: Request):
    host = request.client.host if request.client else "?"
    now = time.time()
    with _llm_lock:
        q = _auth_calls[host]
        while q and now - q[0] > 600:
            q.popleft()
        if len(q) >= AUTH_PER_10MIN:
            raise HTTPException(429, "가입·로그인 시도가 너무 많습니다. 잠시 후 다시 시도하세요.")
        q.append(now)


def bearer(request: Request) -> str:
    h = request.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else ""


def current_user(request: Request, required: bool = False):
    """Authorization: Bearer <토큰> 이 있으면 사용자, 없으면 None (로그인 없이도 쓸 수 있다)."""
    tok = bearer(request)
    if not tok:
        if required:
            raise HTTPException(401, "로그인이 필요합니다.")
        return None
    user = db.user_by_token(tok)
    if user is None:
        raise HTTPException(401, "로그인이 만료되었거나 올바르지 않습니다. 다시 로그인하세요.")
    return user


def check_target(low, high):
    if (low is None) != (high is None):
        raise HTTPException(400, "target_low 와 target_high 는 함께 보내야 합니다.")
    if low is not None and not (0 <= low < high <= 180):
        raise HTTPException(400, "목표 각도는 0 <= low < high <= 180 이어야 합니다.")
    return [low, high] if low is not None else None


def check_reps(n: int) -> int:
    if not 0 <= n <= 1000:
        raise HTTPException(400, "reps_per_set 는 0 ~ 1000 이어야 합니다.")
    return n


def check_front_dir(v) -> int:
    """앞 방향: 0 자동, 1 영상 오른쪽(x 큰 쪽)이 앞, -1 왼쪽이 앞."""
    if v in (0, 1, -1):
        return int(v)
    raise HTTPException(400, "front_dir 는 0(자동), 1(오른쪽이 앞), -1(왼쪽이 앞) 중 하나여야 합니다.")


def check_exercise(exercise: str) -> str:
    ex = next((e for e in EXERCISES if e["id"] == exercise), None)
    if ex is None:
        raise HTTPException(400, f"알 수 없는 운동입니다: {exercise!r}")
    if not ex["enabled"]:
        raise HTTPException(400, f"{ex['name']} 분석은 아직 준비 중입니다.")
    return exercise


def use_front_knee(df: pd.DataFrame, exercise: str, front_dir: int = 0) -> pd.DataFrame:
    """런지: knee 열을 '앞다리' 무릎각으로 바꾼다 (화면과 같은 규칙, pose_utils.front_knee).
    카메라에 가까운 쪽이 뒷다리일 수 있어서다.  양쪽 무릎·발 위치 열이 없는 예전 CSV 는 그대로 둔다.  프레임별로 못 정하면 기존 값을 쓴다."""
    ex = next((e for e in EXERCISES if e["id"] == exercise), None)
    need = ("lknee", "rknee", "lank_x", "rank_x", "hip_x", "torso")
    if not (ex and ex.get("front_knee")) or any(c not in df for c in need):
        return df
    cols = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in need}
    tr = pu.FrontKneeTracker(front_dir)           # front_dir: 사용자가 알려 준 앞 방향(+1/-1, 0 이면 자동). 프레임 순서대로 (앞다리 방향을 내려갈 때 한 번 정해 고정한다)
    front = np.array([tr.update(*(cols[c][i] for c in need)) for i in range(len(df))], float)
    df = df.copy()
    df["knee"] = np.where(np.isnan(front), pd.to_numeric(df["knee"], errors="coerce").to_numpy(float), front)
    return df


def make_summary(df: pd.DataFrame, target, reps_per_set, exercise: str = "squat", front_dir: int = 0) -> dict:
    df = use_front_knee(df, exercise, front_dir)
    if "knee" not in df or not ("time_s" in df or "frame" in df):
        raise HTTPException(400, "각도 데이터에 knee 열과 time_s(또는 frame) 열이 필요합니다.")
    if len(df) < MIN_FRAMES:
        raise HTTPException(400, f"프레임이 너무 적습니다 (최소 {MIN_FRAMES}).")
    if pd.to_numeric(df["knee"], errors="coerce").notna().sum() < MIN_FRAMES:
        raise HTTPException(422, "무릎 각도가 측정된 프레임이 거의 없습니다. 전신(어깨~발목)이 보이게 다시 촬영하세요.")
    try:
        return personal.add_depth_fields(summarize(df, target=target, reps_per_set=reps_per_set, exercise=exercise))
    except HTTPException:
        raise
    except Exception as e:                  # 데이터 형식 문제
        raise HTTPException(422, f"요약을 만들 수 없습니다: {e}")


def add_stability(summary: dict, df: pd.DataFrame, user, exercise: str, front_dir: int = 0) -> dict:
    """세트 요약의 stability_score 를 사용자별 기준(stability/)으로 다시 계산해 넣는다.
    로그인했으면 DB 의 사용자 프로필로 이어서 계산하고 갱신한다.  꺼져 있거나 실패하면 요약을 그대로 돌려준다."""
    df = use_front_knee(df, exercise, front_dir)  # 요약을 만들 때와 같은(앞다리) 무릎각으로 안정성을 계산한다
    _ex = next((e for e in EXERCISES if e["id"] == exercise), None)
    trunk = lunge.has_trunk(_ex)
    if not stab.enabled():
        return summary
    prof = None
    if user:
        try:
            prof = db.get_stability(user["id"], exercise)
        except Exception:
            import traceback
            traceback.print_exc()
    out, new_prof = stab.apply(summary, df, prof, exercise)
    if user and new_prof is not None:
        try:
            db.save_stability(user["id"], exercise, new_prof)
        except Exception:                      # 저장 실패가 분석 결과를 막지 않게
            import traceback
            traceback.print_exc()
    if trunk:                                  # 몸통·앞발·복귀 판정을 점수에 넣는다
        try:
            knee = pd.to_numeric(df["knee"], errors="coerce").to_numpy(float)
            segs = stab._st.rep_segments(knee)
        except Exception:
            segs = {}
        out = lunge.apply(out, df, segs, front_dir)
    return out


def make_feedback(summary: dict, ctx: dict, provider: str, ui_rule: bool = True) -> dict:
    """ui_rule=True: 화면과 같은 판정(목표 깊이 이하 = 달성, 30° 넘게 더 깊으면 경고)으로 coach.py 가 지적하도록 요약 사본을 바꿔 넘긴다."""
    try:
        return generate_feedback(personal.for_coach(summary) if ui_rule else summary, ctx, provider)
    except json.JSONDecodeError as e:       # LLM 이 JSON 이 아닌 글(또는 도중에 잘린 JSON)을 보냄: 요약 형식 문제가 아니다
        raise HTTPException(502, f"코칭 응답을 읽지 못했습니다(LLM 이 JSON 형식으로 답하지 않았거나 답이 중간에 잘렸어요): {e.msg} / 응답 앞부분: {e.doc[:150]!r}")
    except ValueError as e:
        if str(e).startswith("LLM 응답"):   # coach.py 가 검증에서 거부한 LLM 응답 (필드 누락 등)
            raise HTTPException(502, f"코칭 응답 형식 오류: {e}")
        raise HTTPException(422, f"세션 요약 형식이 올바르지 않습니다: {e!r}")
    except (KeyError, TypeError, AttributeError) as e:   # 요약 JSON 의 형식이 맞지 않음
        raise HTTPException(422, f"세션 요약 형식이 올바르지 않습니다: {e!r}")
    except Exception as e:                  # LLM 호출 실패(키 없음·네트워크 등)
        raise HTTPException(502, f"코칭 생성 실패: {e}")


def get_process_video():
    """mediapipe·cv2 는 무거워서 영상 분석 API 에서만 불러온다 (테스트에서 바꿔 끼울 수 있게 함수로 분리)."""
    try:
        from step2_angle import process_video
    except ImportError as e:
        raise HTTPException(503, f"영상 분석 라이브러리를 불러오지 못했습니다: {e}")
    return process_video


def finish_upload(user, summary: dict, feedback: dict, exercise: str, provider: str, mode: str, use_saved: bool) -> dict:
    """업로드류 분석의 응답을 만든다. 로그인했으면 저장된 상태에서 이어 계산하고 결과를 DB 에 저장한다."""
    saved = db.get_state(user["id"], exercise)[0] if (user and use_saved) else None
    pers, new_state = personal.for_upload(summary, exercise, saved)
    out = {"summary": summary, "feedback": feedback, "personalization": pers, "saved": False}
    if user:
        try:
            decs = (pers or {}).get("sets", [])
            out["session_id"] = db.save_upload_session(user["id"], exercise, mode, summary, feedback, provider, decs)
            if new_state:
                db.save_state(user["id"], exercise, new_state)
            out["saved"] = True
        except Exception:                      # 저장 실패가 분석 결과를 막지 않게
            import traceback
            traceback.print_exc()
    return out


# ---------------------------------------------------------------- 화면·상태
NO_CACHE = {"Cache-Control": "no-store"}      # 폰 브라우저가 예전 화면 파일을 쓰지 않도록
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html", headers=NO_CACHE)


@app.get("/live")
def live():
    """예전 주소. 이제 첫 화면(/)에서 실시간 촬영을 고른다."""
    return RedirectResponse("/?mode=live")


@app.get("/api/exercises")
def exercises():
    """첫 화면의 운동 선택 목록. enabled=False 는 '준비 중'으로 표시된다."""
    return EXERCISES


@app.get("/api/pose-config")
def pose_config():
    """폰 실시간 화면(JS)이 쓰는 기준값. pose_utils.py 의 값을 그대로 내려주므로 JS 에 따로 적어 둘 필요가 없다."""
    return {"vis_threshold": pu.VIS_THRESHOLD, "down_th": pu.DOWN_TH, "up_th": pu.UP_TH, "smooth_window": pu.SMOOTH_WINDOW}


def video_upload_enabled() -> bool:
    """FITCUE_VIDEO_UPLOAD=off 이면 영상 업로드 분석을 끈다 (mediapipe·opencv 없이 가볍게 배포할 때). 실시간 촬영은 영향 없음."""
    return os.environ.get("FITCUE_VIDEO_UPLOAD", "on").strip().lower() not in ("0", "off", "false", "no")


@app.get("/api/health")
def health():
    return {"ok": True, "auth_required": bool(os.environ.get("FITCUE_API_KEY")), "video_upload": video_upload_enabled()}


# ---------------------------------------------------------------- 분석 API
# 오래 걸리는 계산이 있어서 async 가 아닌 일반 def 로 둔다 (FastAPI 가 스레드풀에서 실행 -> 다른 요청이 막히지 않음)
@app.post("/api/analyze-video", dependencies=[Depends(require_key)])
def analyze_video(
    request: Request,
    video: UploadFile = File(..., description="운동 측면 영상"),
    target_low: Optional[float] = Form(None),
    target_high: Optional[float] = Form(None),
    reps_per_set: int = Form(0),
    provider: str = Form("mock"),          # mock | claude | openai
    context: Optional[str] = Form(None),   # context.json 내용 (선택)
    exercise: str = Form("squat"),
    front_dir: int = Form(0),              # 런지: 앞발이 영상의 어느 쪽인지 (0 자동 / 1 오른쪽 / -1 왼쪽)
    use_saved: bool = Form(True),          # 로그인했을 때 저장된 개인화 상태에서 이어서 계산할지
):
    """영상 업로드 -> step2(각도) -> step5(요약) -> coach(피드백) 한 번에."""
    if not video_upload_enabled():
        raise HTTPException(403, "이 서버에서는 영상 업로드 분석을 사용하지 않습니다. 실시간 촬영을 이용하세요.")
    user = current_user(request)
    ext = Path(video.filename or "").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, f"지원하지 않는 영상 형식입니다: {ext or '(확장자 없음)'}")
    target, reps_per_set = check_target(target_low, target_high), check_reps(reps_per_set)
    exercise = check_exercise(exercise)
    front_dir = check_front_dir(front_dir)
    ctx = parse_context(context)
    process_video = get_process_video()
    check_provider(provider, request)      # 한도 차감은 입력 검사를 다 통과한 뒤에

    with tempfile.TemporaryDirectory(prefix="fitcue_") as tmp:
        src = os.path.join(tmp, "input" + ext)
        size = 0
        with open(src, "wb") as f:         # 통째로 메모리에 올리지 않고 조각으로 저장
            while chunk := video.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, f"영상이 너무 큽니다 (최대 {MAX_UPLOAD // 1048576}MB).")
                f.write(chunk)
        if not _video_lock.acquire(timeout=BUSY_WAIT_S):
            raise HTTPException(503, "다른 분석이 진행 중입니다. 잠시 후 다시 시도하세요.")
        try:
            df = process_video(src, os.path.join(tmp, "angles.csv"), show=False)  # 서버엔 화면이 없다
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(422, f"영상을 분석하지 못했습니다: {e}")
        finally:
            _video_lock.release()
    if df is None:
        raise HTTPException(422, "영상을 읽지 못했습니다. 아이폰 기본 형식(HEVC)이면 "
                                 "설정 > 카메라 > 포맷 > '호환성 우선'으로 다시 촬영해 보세요.")

    summary = add_stability(make_summary(df, target, reps_per_set, exercise, front_dir), df, user, exercise, front_dir)
    return finish_upload(user, summary, make_feedback(summary, ctx, provider), exercise, provider, "upload", use_saved)


@app.post("/api/analyze-csv", dependencies=[Depends(require_key)])
def analyze_csv(
    request: Request,
    csv: UploadFile = File(..., description="step2 가 만든 angles.csv"),
    target_low: Optional[float] = Form(None),
    target_high: Optional[float] = Form(None),
    reps_per_set: int = Form(0),
    provider: str = Form("mock"),
    context: Optional[str] = Form(None),
    exercise: str = Form("squat"),
    front_dir: int = Form(0),              # 런지: 앞발이 영상의 어느 쪽인지 (0 자동 / 1 오른쪽 / -1 왼쪽)
    use_saved: bool = Form(True),
):
    """이미 만든 angles.csv 로 요약 + 피드백 (mediapipe 없이도 동작)."""
    user = current_user(request)
    target, reps_per_set = check_target(target_low, target_high), check_reps(reps_per_set)
    exercise = check_exercise(exercise)
    front_dir = check_front_dir(front_dir)
    ctx = parse_context(context)
    raw = csv.file.read(MAX_CSV + 1)
    if len(raw) > MAX_CSV:
        raise HTTPException(413, "CSV 가 너무 큽니다 (최대 20MB).")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "CSV 를 읽을 수 없습니다 (비어 있거나 형식이 다릅니다).")
    summary = add_stability(make_summary(df, target, reps_per_set, exercise, front_dir), df, user, exercise, front_dir)
    check_provider(provider, request)
    return finish_upload(user, summary, make_feedback(summary, ctx, provider), exercise, provider, "csv", use_saved)


CSV_COLS = ["frame", "time_s", "side", "knee", "hip", "trunk", "ankle",
            "vis_shoulder", "vis_hip", "vis_knee", "vis_ankle"] + list(pu.FOOT_COLS)   # 마지막 열들은 발 위치(런지용, 없으면 비움)
MAX_ROWS = 200_000


def rows_to_df(rows: list) -> pd.DataFrame:
    """브라우저가 보낸 프레임별 각도 목록 -> step2 CSV 와 같은 열의 DataFrame."""
    if len(rows) > MAX_ROWS:
        raise HTTPException(413, "프레임이 너무 많습니다.")
    if len(rows) < MIN_FRAMES:
        raise HTTPException(400, f"프레임이 너무 적습니다 (최소 {MIN_FRAMES}).")
    df = pd.DataFrame(rows)
    for c in CSV_COLS:
        if c not in df:
            df[c] = "" if c == "side" else float("nan")
    df = df[CSV_COLS]
    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
    if df["time_s"].isna().any() or not df["time_s"].is_monotonic_increasing:
        raise HTTPException(400, "time_s 가 올바르지 않습니다 (숫자이며 증가해야 함).")
    for c in ["knee", "hip", "trunk", "ankle"] + list(pu.FOOT_COLS):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


class RowsRequest(BaseModel):
    rows: List[dict]               # 브라우저가 프레임마다 계산한 각도 (step2 CSV 와 같은 열)
    target_low: Optional[float] = None
    target_high: Optional[float] = None
    reps_per_set: int = 0
    provider: str = "mock"
    context: dict = {}
    exercise: str = "squat"
    use_saved: bool = True
    front_dir: int = 0                     # 런지: 앞발이 영상의 어느 쪽인지 (0 자동 / 1 오른쪽 / -1 왼쪽)


@app.post("/api/analyze-rows", dependencies=[Depends(require_key)])
def analyze_rows(req: RowsRequest, request: Request):
    """실시간 촬영 화면이 보낸 프레임별 각도 -> step5 요약 -> 코칭.  영상·MediaPipe 는 서버에서 쓰지 않는다."""
    user = current_user(request)
    target, reps_per_set = check_target(req.target_low, req.target_high), check_reps(req.reps_per_set)
    exercise = check_exercise(req.exercise)
    front_dir = check_front_dir(req.front_dir)
    df = rows_to_df(req.rows)
    summary = add_stability(make_summary(df, target, reps_per_set, exercise, front_dir), df, user, exercise, front_dir)
    check_provider(req.provider, request)
    out = finish_upload(user, summary, make_feedback(summary, req.context, req.provider), exercise, req.provider, "rows", req.use_saved)
    return dict(out, frames=int(len(df)), duration_s=float(df["time_s"].iloc[-1]))


# ---------------------------------------------------------------- 계정·기록
class AuthRequest(BaseModel):
    name: str
    pin: str


@app.post("/api/auth/signup", dependencies=[Depends(require_key)])
def signup(req: AuthRequest, request: Request):
    check_auth_rate(request)
    try:
        user = db.create_user(req.name, req.pin)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"token": db.new_token(user["id"]), "user": user}


@app.post("/api/auth/login", dependencies=[Depends(require_key)])
def login(req: AuthRequest, request: Request):
    check_auth_rate(request)
    try:
        user = db.login(req.name, req.pin)
    except db.LoginError as e:
        raise HTTPException(401, str(e))
    return {"token": db.new_token(user["id"]), "user": user}


@app.post("/api/auth/logout", dependencies=[Depends(require_key)])
def logout(request: Request):
    current_user(request, required=True)
    db.drop_token(bearer(request))
    return {"ok": True}


@app.get("/api/me", dependencies=[Depends(require_key)])
def me(request: Request):
    return {"user": current_user(request, required=True)}


@app.get("/api/me/state", dependencies=[Depends(require_key)])
def me_state(request: Request, exercise: str = "squat"):
    """저장된 개인화 상태: 다음 운동을 시작할 때 이어받을 목표 각도 범위."""
    user = current_user(request, required=True)
    check_exercise(exercise)
    state, updated = db.get_state(user["id"], exercise)
    if not state:
        return {"saved": False}
    try:
        return {"saved": True, "next_angle_range_deg": personal.range_of_state(state, exercise), "updated_at": updated,
                "sets_recorded": len(state.get("history", []))}
    except ValueError:
        return {"saved": False}


@app.delete("/api/me/state", dependencies=[Depends(require_key)])
def me_state_reset(request: Request, exercise: str = "squat"):
    user = current_user(request, required=True)
    check_exercise(exercise)
    db.clear_state(user["id"], exercise)
    return {"ok": True}


@app.get("/api/me/history", dependencies=[Depends(require_key)])
def me_history(request: Request, limit: int = 30):
    user = current_user(request, required=True)
    return db.history(user["id"], max(1, min(limit, 200)))


@app.get("/api/me/summary", dependencies=[Depends(require_key)])
def me_summary(request: Request, period: str = "week", tz: int = 0, count: int = 8):
    """주간(월요일 시작)·월간 집계.  tz = 사용자 시간대 오프셋(분, 한국 540 — JS 의 -getTimezoneOffset())."""
    user = current_user(request, required=True)
    if period not in ("week", "month"):
        raise HTTPException(422, "period 는 week 또는 month 여야 합니다.")
    return db.summary(user["id"], period, tz, count)


@app.delete("/api/me", dependencies=[Depends(require_key)])
def me_delete(request: Request):
    """내 계정과 모든 기록을 지운다."""
    user = current_user(request, required=True)
    db.delete_user(user["id"])
    return {"ok": True}


class SetRequest(BaseModel):
    rows: List[dict]                       # 이번 세트의 프레임별 각도
    exercise: str = "squat"
    target_low: float                      # 이번 세트에 적용한 목표 각도 범위
    target_high: float
    state: Optional[dict] = None           # 직전 응답의 personalization.state (첫 세트는 없음)
    pain_0_10: Optional[float] = None      # 이번 세트 중 입력한 가장 강한 통증 (없으면 생략)
    front_dir: int = 0                     # 런지: 앞발이 영상의 어느 쪽인지 (0 자동 / 1 오른쪽 / -1 왼쪽)
    use_saved: bool = True                 # 첫 세트에서 로그인한 사용자의 저장된 상태를 이어받을지
    session_id: Optional[int] = None       # 로그인했을 때: 직전 응답의 session_id (첫 세트는 없음)


@app.post("/api/analyze-set", dependencies=[Depends(require_key)])
def analyze_set(req: SetRequest, request: Request):
    """실시간 촬영의 세트 1개 -> 세트 요약 + 다음 세트 목표.  LLM 은 부르지 않는다 (세션이 끝날 때 /api/finish-session)."""
    user = current_user(request)
    target = check_target(req.target_low, req.target_high)
    exercise = check_exercise(req.exercise)
    front_dir = check_front_dir(req.front_dir)
    if req.pain_0_10 is not None and not 0 <= req.pain_0_10 <= 10:
        raise HTTPException(400, "pain_0_10 은 0~10 이어야 합니다.")
    df = rows_to_df(req.rows)
    summary = make_summary(df, target, 0, exercise, front_dir)
    sets = summary.get("set_summary") or []
    if not sets or not sets[0].get("reps"):
        raise HTTPException(422, f"반복이 인식되지 않았습니다. 무릎각이 {pu.DOWN_TH:g}° 아래로 내려갔다가 "
                                 f"{pu.UP_TH:g}° 위로 올라오는 동작이 필요합니다. 전신이 보이는지 확인하고 세트를 다시 하세요.")
    summary = add_stability(summary, df, user, exercise, front_dir)      # 반복이 인식된 세트만 사용자 프로필에 반영한다
    sets = summary.get("set_summary") or []                    # 점수가 바뀐 요약의 세트를 DB 에 저장한다
    saved = db.get_state(user["id"], exercise)[0] if (user and req.use_saved and not req.state) else None
    try:
        base = req.state or saved
        state = personal.state_from_dict(base) if base else personal.initial_state(exercise, target)
        new_state, decs = personal.step_sets(summary, state, req.pain_0_10, exercise)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, f"개인화 계산 입력이 올바르지 않습니다: {e}")
    out = {"summary": summary,
           "personalization": dict(decs[-1], state=None if new_state is None else personal.json_safe(new_state.to_dict())),
           "frames": int(len(df)), "duration_s": float(df["time_s"].iloc[-1]), "saved": False}
    if user:
        try:
            sid = db.ensure_session(user["id"], exercise, "live", req.session_id)
            db.add_set(sid, user["id"], sets[0], target, req.pain_0_10, decs[-1])
            if out["personalization"]["state"] is not None:
                db.save_state(user["id"], exercise, out["personalization"]["state"])
            out.update(session_id=sid, saved=True)
        except db.NotFound as e:
            raise HTTPException(404, str(e))
    return out


class FinishRequest(BaseModel):
    summaries: List[dict]                  # 세트마다 받은 summary (analyze-set 응답)
    personalization: List[dict] = []       # 세트마다 받은 personalization (state 는 빼고 보내도 됨)
    context: dict = {}                     # 예: {"pain_report": {...}}
    provider: str = "mock"
    exercise: str = "squat"
    session_id: Optional[int] = None       # 로그인했을 때: analyze-set 이 돌려준 session_id


@app.post("/api/finish-session", dependencies=[Depends(require_key)])
def finish_session(req: FinishRequest, request: Request):
    """세트별 요약을 한 세션으로 합쳐 코칭 피드백을 만든다."""
    user = current_user(request)
    check_exercise(req.exercise)
    try:
        merged = personal.merge_summaries(req.summaries)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, f"세트 요약을 합칠 수 없습니다: {e}")
    ctx = dict(req.context)
    if req.personalization:
        ctx["personalization"] = personal.coach_context(req.personalization)
    check_provider(req.provider, request)
    out = {"summary": merged, "feedback": make_feedback(merged, ctx, req.provider), "saved": False}
    if user and req.session_id is not None:
        try:
            db.finish_session(req.session_id, user["id"], out["feedback"], req.provider, req.context.get("pain_report"))
            out.update(saved=True, session_id=req.session_id)
        except db.NotFound as e:
            raise HTTPException(404, str(e))
    return out


class CoachRequest(BaseModel):
    summary: dict              # session_summary.json 내용
    context: dict = {}         # context.json 내용 (선택)
    provider: str = "mock"


@app.post("/api/coach", dependencies=[Depends(require_key)])
def coach(req: CoachRequest, request: Request):
    """세션 요약 JSON -> 코칭 피드백 (앱이 폰에서 직접 분석하는 경우용)."""
    if not isinstance(req.summary.get("set_summary"), list):
        raise HTTPException(400, "summary 는 step5 결과(set_summary 포함)여야 합니다.")
    check_provider(req.provider, request)
    return make_feedback(req.summary, req.context, req.provider, ui_rule=False)
"""FitCue 웹 서버 (FastAPI)

팀원 코드를 고치지 않고 import 해서 쓴다.
  fitcue-data/step2_angle.py           영상 -> 프레임별 각도 (process_video)
  fitcue-data/step5_session_summary.py 각도 -> 세션 요약 (summarize)
  LLM_coaching/coach.py                세션 요약 -> 코칭 피드백 (generate_feedback)

실행 (프로젝트 최상위 폴더에서):
  uvicorn server.main:app --reload
  -> http://127.0.0.1:8000        웹 화면
  -> http://127.0.0.1:8000/docs   API 테스트 화면
  -> /live                        실시간 촬영·분석 화면 (폰 카메라, HTTPS 필요)

환경변수 (모두 선택)
  FITCUE_API_KEY         설정하면 /api/* 호출에 헤더 X-API-Key 가 필요하다 (외부에 공개할 때 반드시 설정)
  FITCUE_MAX_UPLOAD_MB   영상 업로드 상한 (기본 300)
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

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# 폴더 이름에 '-'가 있어서(fitcue-data) 패키지로 import 할 수 없으므로 경로를 직접 추가한다.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fitcue-data"))
sys.path.insert(0, str(ROOT / "LLM_coaching"))

import pose_utils as pu                       # noqa: E402  (기준값의 유일한 출처)
from step5_session_summary import summarize  # noqa: E402
from coach import generate_feedback          # noqa: E402

PROVIDERS = {"mock", "claude", "openai"}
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


def make_summary(df: pd.DataFrame, target, reps_per_set) -> dict:
    if "knee" not in df or not ("time_s" in df or "frame" in df):
        raise HTTPException(400, "각도 데이터에 knee 열과 time_s(또는 frame) 열이 필요합니다.")
    if len(df) < MIN_FRAMES:
        raise HTTPException(400, f"프레임이 너무 적습니다 (최소 {MIN_FRAMES}).")
    if pd.to_numeric(df["knee"], errors="coerce").notna().sum() < MIN_FRAMES:
        raise HTTPException(422, "무릎 각도가 측정된 프레임이 거의 없습니다. 전신(어깨~발목)이 보이게 다시 촬영하세요.")
    try:
        return summarize(df, target=target, reps_per_set=reps_per_set)
    except HTTPException:
        raise
    except Exception as e:                  # 데이터 형식 문제
        raise HTTPException(422, f"요약을 만들 수 없습니다: {e}")


def make_feedback(summary: dict, ctx: dict, provider: str) -> dict:
    try:
        return generate_feedback(summary, ctx, provider)
    except (KeyError, TypeError, ValueError, AttributeError) as e:   # 요약 JSON 의 형식이 맞지 않음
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


# ---------------------------------------------------------------- 화면·상태
NO_CACHE = {"Cache-Control": "no-store"}      # 폰 브라우저가 예전 화면 파일을 쓰지 않도록
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html", headers=NO_CACHE)


@app.get("/live")
def live():
    """실시간 촬영·분석 화면 (폰 브라우저가 카메라를 직접 연다 -> HTTPS 필요)."""
    return FileResponse(STATIC / "live.html", headers=NO_CACHE)


@app.get("/api/pose-config")
def pose_config():
    """폰 실시간 화면(JS)이 쓰는 기준값. pose_utils.py 의 값을 그대로 내려주므로 JS 에 따로 적어 둘 필요가 없다."""
    return {"vis_threshold": pu.VIS_THRESHOLD, "down_th": pu.DOWN_TH, "up_th": pu.UP_TH, "smooth_window": pu.SMOOTH_WINDOW}


@app.get("/api/health")
def health():
    return {"ok": True, "auth_required": bool(os.environ.get("FITCUE_API_KEY"))}


# ---------------------------------------------------------------- 분석 API
# 오래 걸리는 계산이 있어서 async 가 아닌 일반 def 로 둔다 (FastAPI 가 스레드풀에서 실행 -> 다른 요청이 막히지 않음)
@app.post("/api/analyze-video", dependencies=[Depends(require_key)])
def analyze_video(
    request: Request,
    video: UploadFile = File(..., description="스쿼트 측면 영상"),
    target_low: Optional[float] = Form(None),
    target_high: Optional[float] = Form(None),
    reps_per_set: int = Form(0),
    provider: str = Form("mock"),          # mock | claude | openai
    context: Optional[str] = Form(None),   # context.json 내용 (선택)
):
    """영상 업로드 -> step2(각도) -> step5(요약) -> coach(피드백) 한 번에."""
    ext = Path(video.filename or "").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, f"지원하지 않는 영상 형식입니다: {ext or '(확장자 없음)'}")
    target, reps_per_set = check_target(target_low, target_high), check_reps(reps_per_set)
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

    summary = make_summary(df, target, reps_per_set)
    return {"summary": summary, "feedback": make_feedback(summary, ctx, provider)}


@app.post("/api/analyze-csv", dependencies=[Depends(require_key)])
def analyze_csv(
    request: Request,
    csv: UploadFile = File(..., description="step2 가 만든 angles.csv"),
    target_low: Optional[float] = Form(None),
    target_high: Optional[float] = Form(None),
    reps_per_set: int = Form(0),
    provider: str = Form("mock"),
    context: Optional[str] = Form(None),
):
    """이미 만든 angles.csv 로 요약 + 피드백 (mediapipe 없이도 동작)."""
    target, reps_per_set = check_target(target_low, target_high), check_reps(reps_per_set)
    ctx = parse_context(context)
    raw = csv.file.read(MAX_CSV + 1)
    if len(raw) > MAX_CSV:
        raise HTTPException(413, "CSV 가 너무 큽니다 (최대 20MB).")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "CSV 를 읽을 수 없습니다 (비어 있거나 형식이 다릅니다).")
    summary = make_summary(df, target, reps_per_set)
    check_provider(provider, request)
    return {"summary": summary, "feedback": make_feedback(summary, ctx, provider)}


CSV_COLS = ["frame", "time_s", "side", "knee", "hip", "trunk", "ankle",
            "vis_shoulder", "vis_hip", "vis_knee", "vis_ankle"]
MAX_ROWS = 200_000


class RowsRequest(BaseModel):
    rows: List[dict]               # 브라우저가 프레임마다 계산한 각도 (step2 CSV 와 같은 열)
    target_low: Optional[float] = None
    target_high: Optional[float] = None
    reps_per_set: int = 0
    provider: str = "mock"
    context: dict = {}


@app.post("/api/analyze-rows", dependencies=[Depends(require_key)])
def analyze_rows(req: RowsRequest, request: Request):
    """실시간 화면(/live)이 보낸 프레임별 각도 -> step5 요약 -> 코칭.  영상·MediaPipe 는 서버에서 쓰지 않는다."""
    target, reps_per_set = check_target(req.target_low, req.target_high), check_reps(req.reps_per_set)
    if len(req.rows) > MAX_ROWS:
        raise HTTPException(413, "프레임이 너무 많습니다.")
    if len(req.rows) < MIN_FRAMES:
        raise HTTPException(400, f"프레임이 너무 적습니다 (최소 {MIN_FRAMES}).")
    df = pd.DataFrame(req.rows)
    for c in CSV_COLS:
        if c not in df:
            df[c] = "" if c == "side" else float("nan")
    df = df[CSV_COLS]
    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
    if df["time_s"].isna().any() or not df["time_s"].is_monotonic_increasing:
        raise HTTPException(400, "time_s 가 올바르지 않습니다 (숫자이며 증가해야 함).")
    for c in ("knee", "hip", "trunk", "ankle"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    summary = make_summary(df, target, reps_per_set)
    check_provider(req.provider, request)
    return {"summary": summary, "feedback": make_feedback(summary, req.context, req.provider),
            "frames": int(len(df)), "duration_s": float(df["time_s"].iloc[-1])}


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
    return make_feedback(req.summary, req.context, req.provider)
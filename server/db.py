"""FitCue 기록 저장 (SQLite, 표준 라이브러리만 사용 — 추가 설치 없음)

저장하는 것: 사용자(이름, PIN 해시), 로그인 토큰(해시), 개인화 상태, 세션·세트 요약 숫자, 통증 입력, 코칭 결과.
저장하지 않는 것: 영상, 프레임별 각도, PIN 원문.

파일 위치: 환경변수 FITCUE_DB (기본 <저장소>/data/fitcue.db).  data/ 는 .gitignore 에 넣는다 (통증 기록이 들어 있음).
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN_DAYS = 30
MAX_FAILS = 5                 # PIN 을 이만큼 연속으로 틀리면
LOCK_SECONDS = 300            # 이 시간 동안 그 이름의 로그인을 막는다
PBKDF2_ROUNDS = 200_000
NAME_RE = re.compile(r"^[^\x00-\x1f\x7f]{2,20}$")

_init_lock = threading.Lock()
_inited = set()


def db_path() -> Path:
    return Path(os.environ.get("FITCUE_DB") or (ROOT / "data" / "fitcue.db"))


SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE COLLATE NOCASE,
  pin_salt BLOB NOT NULL, pin_hash BLOB NOT NULL,
  failed_attempts INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tokens(
  token_hash TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS personal_state(
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  exercise TEXT NOT NULL, state_json TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY(user_id, exercise));
CREATE TABLE IF NOT EXISTS stability_profile(
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  exercise TEXT NOT NULL, profile_json TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY(user_id, exercise));
CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  exercise TEXT NOT NULL, mode TEXT NOT NULL,
  started_at TEXT NOT NULL, ended_at TEXT,
  provider TEXT, pain_json TEXT, feedback_json TEXT);
CREATE TABLE IF NOT EXISTS sets(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  set_index INTEGER NOT NULL, created_at TEXT NOT NULL,
  target_low REAL, target_high REAL,
  reps INTEGER, in_range_reps INTEGER, reach_reps INTEGER, deep_reps INTEGER, min_knee REAL, stability_score REAL, pain_0_10 REAL,
  decision TEXT, next_low REAL, next_high REAL, detail_json TEXT);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id, started_at);
CREATE INDEX IF NOT EXISTS idx_sets_session ON sets(session_id);
"""


@contextmanager
def conn():
    """호출마다 연결을 열고 닫는다 (FastAPI 가 스레드풀에서 실행하므로 연결을 공유하지 않는다)."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path), timeout=10)
    c.row_factory = sqlite3.Row
    try:
        c.execute("PRAGMA foreign_keys=ON")
        key = str(path)
        if key not in _inited:
            with _init_lock:
                c.execute("PRAGMA journal_mode=WAL")
                c.executescript(SCHEMA)
                cols = {r["name"] for r in c.execute("PRAGMA table_info(sets)")}
                for col in ("reach_reps", "deep_reps"):         # 예전에 만든 DB 파일에는 이 열이 없다
                    if col not in cols:
                        c.execute(f"ALTER TABLE sets ADD COLUMN {col} INTEGER")
                _inited.add(key)
        yield c
        c.commit()
    except BaseException:
        c.rollback()
        raise
    finally:
        c.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(pin: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, PBKDF2_ROUNDS)


# ---------------------------------------------------------------- 사용자
def check_name(name) -> str:
    if not isinstance(name, str):
        raise ValueError("이름을 입력하세요.")
    name = name.strip()
    if not NAME_RE.match(name):
        raise ValueError("이름은 2~20자여야 합니다.")
    return name


def check_pin(pin) -> str:
    if not isinstance(pin, str) or not 4 <= len(pin) <= 32:
        raise ValueError("PIN 은 4~32자여야 합니다.")
    return pin


def create_user(name, pin) -> dict:
    name, pin = check_name(name), check_pin(pin)
    salt = secrets.token_bytes(16)
    with conn() as c:
        try:
            cur = c.execute("INSERT INTO users(name, pin_salt, pin_hash, created_at) VALUES(?,?,?,?)",
                            (name, salt, _hash(pin, salt), _now()))
        except sqlite3.IntegrityError:
            raise ValueError("이미 사용 중인 이름입니다.")
        return {"id": cur.lastrowid, "name": name}


class LoginError(Exception):
    pass


def login(name, pin) -> dict:
    """이름·PIN 확인.  틀리면 LoginError (이름이 없는지 PIN 이 틀린지 알려 주지 않는다)."""
    generic = "이름 또는 PIN 이 올바르지 않습니다."
    try:
        name, pin = check_name(name), check_pin(pin)
    except ValueError:
        raise LoginError(generic)
    with conn() as c:
        row = c.execute("SELECT * FROM users WHERE name=?", (name,)).fetchone()
        if row is None:
            _hash(pin, b"\x00" * 16)                       # 이름이 없어도 같은 시간이 걸리게
            raise LoginError(generic)
        if row["locked_until"] > time.time():
            wait = int(row["locked_until"] - time.time()) + 1
            raise LoginError(f"PIN 을 여러 번 틀려 잠겼습니다. {wait}초 뒤에 다시 시도하세요.")
        if hmac.compare_digest(_hash(pin, row["pin_salt"]), row["pin_hash"]):
            c.execute("UPDATE users SET failed_attempts=0, locked_until=0 WHERE id=?", (row["id"],))
            return {"id": row["id"], "name": row["name"]}
        fails = row["failed_attempts"] + 1
        if fails >= MAX_FAILS:
            c.execute("UPDATE users SET failed_attempts=0, locked_until=? WHERE id=?", (time.time() + LOCK_SECONDS, row["id"]))
        else:
            c.execute("UPDATE users SET failed_attempts=? WHERE id=?", (fails, row["id"]))
    raise LoginError(generic)


def new_token(user_id: int) -> str:
    tok = secrets.token_urlsafe(32)
    exp = (datetime.now(timezone.utc) + timedelta(days=TOKEN_DAYS)).isoformat(timespec="seconds")
    with conn() as c:
        c.execute("DELETE FROM tokens WHERE expires_at < ?", (_now(),))
        c.execute("INSERT INTO tokens(token_hash, user_id, expires_at) VALUES(?,?,?)",
                  (hashlib.sha256(tok.encode()).hexdigest(), user_id, exp))
    return tok


def user_by_token(tok: str):
    if not tok:
        return None
    with conn() as c:
        row = c.execute("SELECT u.id, u.name FROM tokens t JOIN users u ON u.id=t.user_id "
                        "WHERE t.token_hash=? AND t.expires_at > ?", (hashlib.sha256(tok.encode()).hexdigest(), _now())).fetchone()
    return dict(row) if row else None


def drop_token(tok: str):
    with conn() as c:
        c.execute("DELETE FROM tokens WHERE token_hash=?", (hashlib.sha256(tok.encode()).hexdigest(),))


def delete_user(user_id: int):
    """사용자와 그 기록을 모두 지운다 (ON DELETE CASCADE)."""
    with conn() as c:
        c.execute("DELETE FROM users WHERE id=?", (user_id,))


# ---------------------------------------------------------------- 개인화 상태
def get_state(user_id: int, exercise: str):
    with conn() as c:
        row = c.execute("SELECT state_json, updated_at FROM personal_state WHERE user_id=? AND exercise=?",
                        (user_id, exercise)).fetchone()
    return (json.loads(row["state_json"]), row["updated_at"]) if row else (None, None)


def save_state(user_id: int, exercise: str, state: dict):
    with conn() as c:
        c.execute("INSERT INTO personal_state(user_id, exercise, state_json, updated_at) VALUES(?,?,?,?) "
                  "ON CONFLICT(user_id, exercise) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at",
                  (user_id, exercise, json.dumps(state, ensure_ascii=False, allow_nan=False), _now()))


def get_stability(user_id: int, exercise: str):
    """사용자별 안정성 프로필 (stability/ 의 stability_profile.json 과 같은 내용). 없으면 None."""
    with conn() as c:
        row = c.execute("SELECT profile_json FROM stability_profile WHERE user_id=? AND exercise=?",
                        (user_id, exercise)).fetchone()
    return json.loads(row["profile_json"]) if row else None


def save_stability(user_id: int, exercise: str, profile: dict):
    with conn() as c:
        c.execute("INSERT INTO stability_profile(user_id, exercise, profile_json, updated_at) VALUES(?,?,?,?) "
                  "ON CONFLICT(user_id, exercise) DO UPDATE SET profile_json=excluded.profile_json, updated_at=excluded.updated_at",
                  (user_id, exercise, json.dumps(profile, ensure_ascii=False, allow_nan=False), _now()))


def clear_state(user_id: int, exercise: str):
    with conn() as c:
        c.execute("DELETE FROM personal_state WHERE user_id=? AND exercise=?", (user_id, exercise))


# ---------------------------------------------------------------- 세션·세트
class NotFound(Exception):
    pass


def _num(x):
    return float(x) if isinstance(x, (int, float)) and x == x and abs(x) != float("inf") else None


def ensure_session(user_id: int, exercise: str, mode: str, session_id=None) -> int:
    """session_id 가 없으면 새 세션을 만들고, 있으면 그 사용자의 세션인지 확인한다."""
    with conn() as c:
        if session_id is None:
            return c.execute("INSERT INTO sessions(user_id, exercise, mode, started_at) VALUES(?,?,?,?)",
                             (user_id, exercise, mode, _now())).lastrowid
        row = c.execute("SELECT id, ended_at FROM sessions WHERE id=? AND user_id=?", (session_id, user_id)).fetchone()
        if row is None:
            raise NotFound("세션을 찾을 수 없습니다.")
        return row["id"]


def add_set(session_id: int, user_id: int, entry: dict, target, pain_0_10, decision: dict | None):
    """세트 요약 항목(step5 의 set_summary 한 칸) 하나를 저장한다."""
    with conn() as c:
        idx = c.execute("SELECT COALESCE(MAX(set_index), 0) + 1 FROM sets WHERE session_id=?", (session_id,)).fetchone()[0]
        nxt = (decision or {}).get("next_angle_range_deg") or [None, None]
        knee = (entry.get("knee_angle") or {}).get("min")
        c.execute("INSERT INTO sets(session_id, user_id, set_index, created_at, target_low, target_high, reps, in_range_reps, "
                  "reach_reps, deep_reps, min_knee, stability_score, pain_0_10, decision, next_low, next_high, detail_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (session_id, user_id, idx, _now(), _num((target or [None, None])[0]), _num((target or [None, None])[1]),
                   entry.get("reps"), entry.get("in_range_reps"), entry.get("reach_reps"), entry.get("deep_reps"), _num(knee), _num(entry.get("stability_score")),
                   _num(pain_0_10), (decision or {}).get("decision"), _num(nxt[0]), _num(nxt[1]),
                   json.dumps(entry, ensure_ascii=False, allow_nan=False, default=str)))


def finish_session(session_id: int, user_id: int, feedback: dict, provider: str, pain: dict | None):
    with conn() as c:
        n = c.execute("UPDATE sessions SET ended_at=?, provider=?, pain_json=?, feedback_json=? WHERE id=? AND user_id=?",
                      (_now(), provider, json.dumps(pain, ensure_ascii=False) if pain else None,
                       json.dumps(feedback, ensure_ascii=False, allow_nan=False, default=str), session_id, user_id)).rowcount
        if n == 0:
            raise NotFound("세션을 찾을 수 없습니다.")


def save_upload_session(user_id: int, exercise: str, mode: str, summary: dict, feedback: dict, provider: str, decisions: list) -> int:
    """영상·CSV 분석 결과 한 건을 세션 하나로 저장한다."""
    sid = ensure_session(user_id, exercise, mode)
    rng = (summary.get("target") or {}).get("angle_range_deg")
    for i, entry in enumerate(summary.get("set_summary") or []):
        add_set(sid, user_id, entry, rng, None, decisions[i] if i < len(decisions) else None)
    finish_session(sid, user_id, feedback, provider, None)
    return sid


def history(user_id: int, limit: int = 30) -> list:
    """최근 세션 목록 (새것부터).  숫자는 sets 표에서 합산한다."""
    with conn() as c:
        rows = c.execute(
            "SELECT s.id, s.exercise, s.mode, s.started_at, s.ended_at, s.feedback_json, s.pain_json, "
            " COUNT(t.id) AS sets, COALESCE(SUM(t.reps),0) AS reps, COALESCE(SUM(t.in_range_reps),0) AS in_range, "
            " SUM(t.reach_reps) AS reach, COUNT(t.reach_reps) AS reach_n, COALESCE(SUM(t.deep_reps),0) AS deep, "
            " MIN(t.min_knee) AS min_knee, AVG(t.stability_score) AS stability, "
            " (SELECT next_low FROM sets WHERE session_id=s.id ORDER BY set_index DESC LIMIT 1) AS next_low, "
            " (SELECT next_high FROM sets WHERE session_id=s.id ORDER BY set_index DESC LIMIT 1) AS next_high "
            "FROM sessions s LEFT JOIN sets t ON t.session_id=s.id WHERE s.user_id=? "
            "GROUP BY s.id HAVING COUNT(t.id) > 0 ORDER BY s.started_at DESC, s.id DESC LIMIT ?", (user_id, limit)).fetchall()
    out = []
    for r in rows:
        fb = json.loads(r["feedback_json"]) if r["feedback_json"] else None
        pain = json.loads(r["pain_json"]) if r["pain_json"] else None
        out.append(dict(id=r["id"], exercise=r["exercise"], mode=r["mode"], started_at=r["started_at"], finished=bool(r["ended_at"]),
                        sets=r["sets"], reps=r["reps"], in_range_reps=r["in_range"],
                        reach_reps=r["reach"] if r["reach_n"] == r["sets"] else None,    # 예전 기록(열 추가 전)이 섞이면 None
                        deep_reps=r["deep"],
                        min_knee=None if r["min_knee"] is None else round(r["min_knee"], 1),
                        stability=None if r["stability"] is None else round(r["stability"], 1),
                        next_angle_range_deg=None if r["next_low"] is None else [round(r["next_low"]), round(r["next_high"])],
                        pain=pain, coach_summary=(fb or {}).get("summary")))
    return out


def summary(user_id: int, period: str = "week", tz_offset_min: int = 0, count: int = 8) -> list:
    """주간(월요일 시작)·월간 집계 (새것부터, 운동별).  기록이 있는 기간만 나온다.

    tz_offset_min: 사용자 시간대의 UTC 와의 차이(분, 한국 +540).  DB 시각은 UTC 라서 이 값으로 날짜를 나눈다.
    """
    off = timedelta(minutes=max(-840, min(840, int(tz_offset_min))))
    with conn() as c:
        rows = c.execute(
            "SELECT s.id, s.exercise, s.started_at, COUNT(t.id) AS sets, COALESCE(SUM(t.reps),0) AS reps, "
            " COALESCE(SUM(t.in_range_reps),0) AS in_range, SUM(t.reach_reps) AS reach, COUNT(t.reach_reps) AS reach_n, "
            " COALESCE(SUM(t.deep_reps),0) AS deep, MIN(t.min_knee) AS min_knee, "
            " SUM(t.stability_score) AS stab_sum, COUNT(t.stability_score) AS stab_n "
            "FROM sessions s JOIN sets t ON t.session_id=s.id WHERE s.user_id=? GROUP BY s.id", (user_id,)).fetchall()
    buckets = {}
    for r in rows:
        try:
            local = datetime.fromisoformat(r["started_at"]) + off
        except (TypeError, ValueError):
            continue
        if period == "month":
            start = local.date().replace(day=1)
        else:
            start = local.date() - timedelta(days=local.weekday())
        b = buckets.setdefault((start, r["exercise"]), dict(days=set(), sessions=0, sets=0, reps=0, in_range=0, reach=0, reach_ok=True,
                                                            deep=0, min_knee=None, stab_sum=0.0, stab_n=0))
        b["days"].add(local.date()); b["sessions"] += 1; b["sets"] += r["sets"]; b["reps"] += r["reps"]
        b["in_range"] += r["in_range"]; b["deep"] += r["deep"]
        if r["reach_n"] == r["sets"]:
            b["reach"] += r["reach"] or 0
        else:
            b["reach_ok"] = False                      # 예전 기록(열 추가 전)이 섞이면 달성률은 비운다
        if r["min_knee"] is not None and (b["min_knee"] is None or r["min_knee"] < b["min_knee"]):
            b["min_knee"] = r["min_knee"]
        b["stab_sum"] += r["stab_sum"] or 0; b["stab_n"] += r["stab_n"]
    periods = {}
    for (start, ex), b in buckets.items():
        end = (start.replace(year=start.year + (start.month == 12), month=start.month % 12 + 1) - timedelta(days=1)) if period == "month" \
            else start + timedelta(days=6)
        p = periods.setdefault(start, dict(start=start.isoformat(), end=end.isoformat(), days=set(), sessions=0, reps=0, exercises=[]))
        p["days"] |= b["days"]; p["sessions"] += b["sessions"]; p["reps"] += b["reps"]
        p["exercises"].append(dict(
            exercise=ex, sessions=b["sessions"], sets=b["sets"], reps=b["reps"], deep_reps=b["deep"],
            reach_reps=b["reach"] if b["reach_ok"] else None,
            reach_rate=round(100 * b["reach"] / b["reps"]) if b["reach_ok"] and b["reps"] else None,
            min_knee=None if b["min_knee"] is None else round(b["min_knee"], 1),
            rom=None if b["min_knee"] is None else round(180 - b["min_knee"], 1),
            stability=round(b["stab_sum"] / b["stab_n"], 1) if b["stab_n"] else None))
    out = []
    for start in sorted(periods, reverse=True)[:max(1, min(int(count), 60))]:
        p = periods[start]
        p["active_days"] = len(p.pop("days"))
        p["exercises"].sort(key=lambda e: e["exercise"])
        out.append(p)
    return out

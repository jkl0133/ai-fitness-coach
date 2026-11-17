"""서버 테스트.  프로젝트 최상위 폴더에서:  python -m server.test_server
MediaPipe 없이 돌도록 영상 분석(process_video)은 가짜로 바꿔 끼운다."""
import json
import os
import sys
import time
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import tempfile

# 서버를 켜려고 같은 터미널에 설정해 둔 환경변수(접근 키, 호출 한도 등)가 테스트에 영향을 주지 않게 비운다
for _k in ("FITCUE_API_KEY", "FITCUE_LLM_PER_HOUR", "FITCUE_MAX_UPLOAD_MB"):
    os.environ.pop(_k, None)
_tmpdb = tempfile.mkdtemp()
os.environ["FITCUE_DB"] = os.path.join(_tmpdb, "test.db")      # 실제 data/fitcue.db 를 건드리지 않는다
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import main  # noqa: E402
from server import db, stab  # noqa: E402

c = TestClient(main.app, raise_server_exceptions=False)
ROOT = Path(__file__).resolve().parent.parent
CSV = (ROOT / "personalization" / "fixtures" / "angles_sample.csv").read_bytes()
passed = failed = 0


def check(name, cond, extra=""):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print("FAIL", name, extra)


def fake_df(n=600, period=4.0):
    t = np.arange(n) / 30
    k = 180 - 55 * (1 - np.cos(2 * np.pi * t / period)) / 2
    return pd.DataFrame(dict(frame=range(n), time_s=t, side="left", knee=k, hip=k - 10, trunk=10.0, ankle=90.0,
                             vis_shoulder=1.0, vis_hip=1.0, vis_knee=1.0, vis_ankle=1.0))


def csv_post(data=None, content=CSV, headers=None):
    return c.post("/api/analyze-csv", files={"csv": ("a.csv", content)}, data=data or {}, headers=headers or {})


# ---- 기본
check("home", c.get("/").status_code == 200)
check("health", c.get("/api/health").json()["ok"] is True)

# ---- CSV
r = csv_post({"target_low": "100", "target_high": "110"})
check("csv ok", r.status_code == 200 and "feedback" in r.json(), r.text[:100])
summary = r.json()["summary"]
check("csv no target ok", csv_post().status_code == 200)
check("csv only low", csv_post({"target_low": "100"}).status_code == 400)
check("csv bad range", csv_post({"target_low": "110", "target_high": "100"}).status_code == 400)
check("csv range>180", csv_post({"target_low": "100", "target_high": "200"}).status_code == 400)
check("csv bad reps", csv_post({"reps_per_set": "-1"}).status_code == 400)
check("csv bad ctx json", csv_post({"context": "{x"}).status_code == 400)
check("csv ctx not object", csv_post({"context": "[1]"}).status_code == 400)
check("csv empty", csv_post(content=b"").status_code == 400)
check("csv wrong cols", csv_post(content=b"x,y\n1,2\n").status_code == 400)
check("csv few rows", csv_post(content=CSV.split(b"\n")[0] + b"\n" + b"\n".join(CSV.split(b"\n")[1:4])).status_code == 400)
check("csv bad provider", csv_post({"provider": "foo"}).status_code == 400)
pain = json.dumps({"pain_report": {"reported": True, "area": "무릎", "level_0_10": 8}})
rp = csv_post({"context": pain})
check("pain stops", rp.status_code == 200 and rp.json()["feedback"].get("stopped_by_rule") == "pain", rp.text[:150])

# ---- /api/coach
check("coach ok", c.post("/api/coach", json={"summary": summary}).status_code == 200)
check("coach empty summary", c.post("/api/coach", json={"summary": {}}).status_code == 400)
check("coach bad provider", c.post("/api/coach", json={"summary": summary, "provider": "x"}).status_code == 400)
check("coach bad shape", c.post("/api/coach", json={"summary": {"set_summary": [1]}}).status_code == 422)

# ---- 접근 키
os.environ["FITCUE_API_KEY"] = "secret"
check("key missing", csv_post().status_code == 401)
check("key wrong", csv_post(headers={"X-API-Key": "no"}).status_code == 401)
check("key ok", csv_post(headers={"X-API-Key": "secret"}).status_code == 200)
check("key coach", c.post("/api/coach", json={"summary": summary}).status_code == 401)
check("health open", c.get("/api/health").json()["auth_required"] is True)
del os.environ["FITCUE_API_KEY"]

# ---- LLM 호출 한도
main.LLM_PER_HOUR = 2
main._llm_calls.clear()
codes = [c.post("/api/coach", json={"summary": summary, "provider": "claude"}).status_code for _ in range(3)]
check("llm rate limit", codes[-1] == 429, str(codes))      # 앞 2번은 키가 없어 502 여도 한도는 차감된다
check("mock not limited", c.post("/api/coach", json={"summary": summary}).status_code == 200)
main.LLM_PER_HOUR = 30
main._llm_calls.clear()


# ---- 실시간(/live) 용 /api/analyze-rows
home = c.get("/")
check("home has live+upload+exercise", home.status_code == 200 and "getUserMedia" in home.text and 'id="exercise"' in home.text and "analyze-video" in home.text)
check("home no-store", home.headers.get("cache-control") == "no-store")
lv = c.get("/live", follow_redirects=False)
check("/live redirects to /", lv.status_code in (302, 307) and lv.headers["location"].startswith("/"), str(lv.status_code))
check("/live followed", c.get("/live").status_code == 200)
ex = c.get("/api/exercises")
check("exercises list", ex.status_code == 200 and any(e["id"] == "squat" and e["enabled"] for e in ex.json()) and any(not e["enabled"] for e in ex.json()))
check("old live.html gone", not (ROOT / "server" / "static" / "live.html").exists())
check("static core js", c.get("/static/fitcue_core.js").status_code == 200)
rows = fake_df().to_dict("records")
rows = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]
rr = lambda body=None, **kw: c.post("/api/analyze-rows", json={"rows": rows, **(body or {})}, **kw)
r = rr({"target_low": 100, "target_high": 110})
check("rows ok", r.status_code == 200 and r.json()["summary"]["set_summary"][0]["reps"] == 5 and "feedback" in r.json(), r.text[:120])
check("rows missing cols ok", c.post("/api/analyze-rows", json={"rows": [{"time_s": i / 30, "knee": 170.0} for i in range(60)]}).status_code == 200)
check("rows few", c.post("/api/analyze-rows", json={"rows": rows[:3]}).status_code == 400)
bad = [dict(x) for x in rows]; bad[3]["time_s"] = 99
check("rows time order", c.post("/api/analyze-rows", json={"rows": bad}).status_code == 400)
bad = [dict(x) for x in rows]; bad[3]["time_s"] = "a"
check("rows time str", c.post("/api/analyze-rows", json={"rows": bad}).status_code == 400)
check("rows only low", rr({"target_low": 100}).status_code == 400)
check("rows bad provider", rr({"provider": "x"}).status_code == 400)
check("rows pain", rr({"context": {"pain_report": {"reported": True, "area": "무릎", "level_0_10": 8}}}).json()["feedback"].get("stopped_by_rule") == "pain")
check("rows no knee col", c.post("/api/analyze-rows", json={"rows": [{"time_s": i / 30} for i in range(60)]}).status_code in (400, 422))
check("rows exercise squat", rr({"exercise": "squat"}).json()["summary"]["exercise"] == "squat")
check("rows exercise disabled", rr({"exercise": "lunge"}).status_code == 400)
check("rows exercise unknown", rr({"exercise": "zzz"}).status_code == 400)
check("csv exercise disabled", csv_post({"exercise": "pushup"}).status_code == 400)
check("csv exercise ok", csv_post({"exercise": "squat"}).status_code == 200)
os.environ["FITCUE_API_KEY"] = "secret"
check("rows key", rr().status_code == 401 and rr(headers={"X-API-Key": "secret"}).status_code == 200)
del os.environ["FITCUE_API_KEY"]

# ---- 세트 단위 분석 + 개인화(다음 세트 목표)
def set_rows(min_knee, n=360, period=4.0):
    tt = np.arange(n) / 30
    kk = 180 - (180 - min_knee) * (1 - np.cos(2 * np.pi * tt / period)) / 2
    return [dict(frame=i, time_s=float(tt[i]), side="left", knee=float(kk[i]), hip=float(kk[i] - 10), trunk=10.0, ankle=90.0,
                 vis_shoulder=1.0, vis_hip=1.0, vis_knee=1.0, vis_ankle=1.0) for i in range(n)]


state, sums, pers, lo, hi, decs = None, [], [], 100, 110, []
for mk in (105, 104, 106):
    r = c.post("/api/analyze-set", json=dict(rows=set_rows(mk), target_low=lo, target_high=hi, state=state))
    check("set ok", r.status_code == 200 and r.json()["summary"]["set_summary"][0]["reps"] == 3, r.text[:150])
    if r.status_code != 200:
        break
    p_ = r.json()["personalization"]
    state = p_.pop("state")
    sums.append(r.json()["summary"]); pers.append(p_); decs.append(p_["decision"])
    lo, hi = p_["next_angle_range_deg"]
    check("range ints", isinstance(lo, int) and isinstance(hi, int) and lo < hi, str(p_["next_angle_range_deg"]))
    check("message uses depth", f"{lo + 5}° 이하" in p_["message"] and p_["next_depth_deg"] == lo + 5, p_["message"])
check("first set holds (trend)", decs[:1] == ["maintain"] and pers[0]["code"] == "trend_hold", str(decs))
check("progress after streak", "progress" in decs[1:], str(decs))
check("state grows", len(state["history"]) == 3)
check("target deeper than start", hi < 110, f"{lo}~{hi}")
r = c.post("/api/finish-session", json=dict(summaries=sums, personalization=pers))
m = r.json().get("summary", {}) if r.status_code == 200 else {}
check("finish ok", r.status_code == 200 and "feedback" in r.json(), r.text[:150])
check("merged set numbers", [s_["set"] for s_ in m.get("set_summary", [])] == [1, 2, 3])
check("merged rep numbers", [x["rep"] for s_ in m.get("set_summary", []) for x in s_["reps_detail"]] == list(range(1, 10)))
check("merged target is union", m.get("target", {}).get("angle_range_deg", [0, 0])[0] <= min(s_["target_angle_range_deg"][0] for s_ in m["set_summary"]))
# ---- 한쪽 판정(목표 깊이 이하 = 달성) + 깊이 경고(목표보다 30° 이상 깊음)
dd = lambda mk, **kw: c.post("/api/analyze-set", json=dict(rows=set_rows(mk), target_low=105, target_high=115, **kw)).json()["summary"]["set_summary"][0]
e1, e2, e3, e4 = dd(112), dd(108), dd(95), dd(70)      # 목표 깊이 110° (= 105~115 의 가운데)
check("reach: shallower than depth", e1["reach_reps"] == 0 and e1["deep_reps"] == 0, str(e1))
check("reach: just inside old range still X? (108 <= 110 -> O)", e2["reach_reps"] == e2["reps"] and e2["deep_reps"] == 0, str(e2))
check("reach: deeper is still O, no warning at 15 deg", e3["reach_reps"] == e3["reps"] and e3["deep_reps"] == 0, str(e3))
check("old in_range_reps unchanged (two-sided)", e2["in_range_reps"] == e2["reps"] and e3["in_range_reps"] == 0, f'{e2["in_range_reps"]} {e3["in_range_reps"]}')
check("deep warning at >=30 deg deeper", e4["reach_reps"] == e4["reps"] and e4["deep_reps"] == e4["reps"], str(e4))
e5 = dd(80)                                              # 정확히 30° 깊이(80°)는 아직 경고 아님
check("warn only past 30 deg", e5["deep_reps"] == 0, str(e5))
from server import personal as _pe
_det = [dict(rep=1, min_knee=112.0), dict(rep=2, min_knee=100.0), dict(rep=3, min_knee=70.0)]
cs = _pe.for_coach(dict(target=dict(angle_range_deg=[105, 115]), set_summary=[dict(set=1, reps=3, in_range_reps=0, pose_confidence=0.9, reps_detail=_det)], events=[]))
check("coach copy: explicit depth key (not range hi)", cs["target"]["target_depth_deg"] == 110, str(cs["target"]))
check("coach copy: reach_reps filled (112 no, 100 yes, 70 yes)", cs["set_summary"][0]["reach_reps"] == 2, str(cs["set_summary"][0]))
check("coach copy: range untouched", cs["target"]["angle_range_deg"] == [105, 115] and cs["set_summary"][0]["in_range_reps"] == 0)
import coach as _co
_an = _co.analyze(cs, {})
check("coach reads depth 110, flags shallow rep 1 and deep rep 3", _an["target_depth_deg"] == 110 and any("깊이 부족: [1]" in f for f in _an["flags"]) and any("너무 깊게 앉음: [3]" in f for f in _an["flags"]), str(_an["flags"]))
_cs2 = _pe.for_coach(dict(target=dict(angle_range_deg=[100, 110]), set_summary=[
    dict(set=1, reps=1, target_angle_range_deg=[100, 110], reps_detail=[dict(rep=1, min_knee=100.0)]),
    dict(set=2, reps=1, target_angle_range_deg=[104, 114], reps_detail=[dict(rep=1, min_knee=100.0)])]))
check("coach copy: sets with different depth -> most lenient (shallowest) depth", _cs2["target"]["target_depth_deg"] == 109, str(_cs2["target"]))
check("exercises depth default", next(e for e in ex.json() if e["id"] == "squat").get("target_depth") == 110)
check("finish bad", c.post("/api/finish-session", json=dict(summaries=[])).status_code == 400)
check("finish bad item", c.post("/api/finish-session", json=dict(summaries=[{"x": 1}])).status_code == 400)
check("finish provider", c.post("/api/finish-session", json=dict(summaries=sums, provider="x")).status_code == 400)
check("finish pain stops", c.post("/api/finish-session", json=dict(summaries=sums, context={"pain_report": {"reported": True, "area": "무릎", "level_0_10": 9}})).json()["feedback"].get("stopped_by_rule") == "pain")
r = c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110, pain_0_10=8))
check("pain 8 -> stop", r.status_code == 200 and r.json()["personalization"]["decision"] == "stop")
check("pain range", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110, pain_0_10=11)).status_code == 400)
check("set no reps", c.post("/api/analyze-set", json=dict(rows=[dict(x, knee=170.0) for x in set_rows(105)], target_low=100, target_high=110)).status_code == 422)
check("set bad state", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110, state={"x": 1})).status_code == 400)
check("set bad target", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=110, target_high=100)).status_code == 400)
check("set lunge", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110, exercise="lunge")).status_code == 400)
check("set few rows", c.post("/api/analyze-set", json=dict(rows=set_rows(105)[:3], target_low=100, target_high=110)).status_code == 400)
check("upload has personalization", rr({"target_low": 100, "target_high": 110}).json().get("personalization", {}).get("next_angle_range_deg") is not None)
check("csv has personalization", "personalization" in csv_post({"target_low": "90", "target_high": "110"}).json())
os.environ["FITCUE_API_KEY"] = "secret"
check("set key", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110)).status_code == 401
      and c.post("/api/finish-session", json=dict(summaries=sums)).status_code == 401)
del os.environ["FITCUE_API_KEY"]

# ---- 계정·기록 저장 (SQLite)
def sign(name="홍길동", pin="1234", path="signup", **kw):
    return c.post(f"/api/auth/{path}", json=dict(name=name, pin=pin), **kw)


check("signup short name", sign(name="a").status_code == 400)
check("signup short pin", sign(pin="12").status_code == 400)
r = sign()
check("signup ok", r.status_code == 200 and r.json()["token"] and r.json()["user"]["name"] == "홍길동", r.text[:100])
tokA = r.json()["token"]
HA = {"Authorization": "Bearer " + tokA}
check("signup dup (case-insensitive)", sign(name="홍길동").status_code == 400 and sign(name="Ab12").status_code == 200 and sign(name="aB12").status_code == 400)
with db.conn() as cx:
    rowu = cx.execute("SELECT * FROM users WHERE name='홍길동'").fetchone()
check("pin not stored in plain", b"1234" not in bytes(rowu["pin_hash"]) and "1234" not in str(dict(rowu)).replace("pin_hash", ""))
check("login ok", sign(path="login").status_code == 200)
r1, r2 = sign(pin="0000", path="login"), sign(name="없는사람", pin="0000", path="login")
check("login wrong generic", r1.status_code == 401 and r2.status_code == 401 and r1.json() == r2.json())
sign(name="잠금용", pin="1111")
for _ in range(5):
    sign(name="잠금용", pin="0000", path="login")
rl = sign(name="잠금용", pin="1111", path="login")
check("login lockout", rl.status_code == 401 and "잠겼" in rl.json()["detail"], rl.text)
check("me ok", c.get("/api/me", headers=HA).json()["user"]["name"] == "홍길동")
check("me no token", c.get("/api/me").status_code == 401 and "로그인" in c.get("/api/me").json()["detail"])
check("me bad token", c.get("/api/me", headers={"Authorization": "Bearer xxx"}).status_code == 401)
check("anonymous still works", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110)).json()["saved"] is False)
check("bad token blocks analyze", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110), headers={"Authorization": "Bearer xxx"}).status_code == 401)

# 세트 저장 + 저장된 상태 이어받기
check("no state yet", c.get("/api/me/state", headers=HA).json() == {"saved": False})
rs = c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110), headers=HA).json()
sid = rs["session_id"]
check("set saved", rs["saved"] is True and isinstance(sid, int))
st = c.get("/api/me/state", headers=HA).json()
check("state saved + range", st["saved"] and len(st["next_angle_range_deg"]) == 2 and st["sets_recorded"] == 1, str(st))
rs2 = c.post("/api/analyze-set", json=dict(rows=set_rows(104), target_low=100, target_high=110, session_id=sid), headers=HA).json()
check("second set continues from saved (no state sent)", rs2["session_id"] == sid and len(rs2["personalization"]["state"]["history"]) == 2)
rs3 = c.post("/api/analyze-set", json=dict(rows=set_rows(104), target_low=100, target_high=110, use_saved=False), headers=HA).json()
check("use_saved=false starts fresh", len(rs3["personalization"]["state"]["history"]) == 1 and rs3["session_id"] != sid)
check("finish saves", c.post("/api/finish-session", json=dict(summaries=[rs["summary"], rs2["summary"]], session_id=sid), headers=HA).json()["saved"] is True)
h = c.get("/api/me/history", headers=HA).json()
hs = [x for x in h if x["id"] == sid][0]
check("history numbers", hs["sets"] == 2 and hs["reps"] == 6 and hs["finished"] and hs["coach_summary"] and hs["min_knee"] is not None, str(hs))
check("unfinished session listed", any(x["id"] == rs3["session_id"] and not x["finished"] for x in h))

# 다른 사용자는 볼 수도 쓸 수도 없다
tokB = sign(name="김철수", pin="5555").json()["token"]
HB = {"Authorization": "Bearer " + tokB}
check("B history empty", c.get("/api/me/history", headers=HB).json() == [])
check("B no state", c.get("/api/me/state", headers=HB).json() == {"saved": False})
check("B cannot use A session", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110, session_id=sid), headers=HB).status_code == 404)
check("B cannot finish A session", c.post("/api/finish-session", json=dict(summaries=[rs["summary"]], session_id=sid), headers=HB).status_code == 404)

# 업로드·CSV 도 저장
n0 = len(c.get("/api/me/history", headers=HA).json())
ru = c.post("/api/analyze-rows", json={"rows": rows, "target_low": 100, "target_high": 110}, headers=HA).json()
check("rows saved", ru["saved"] is True and len(c.get("/api/me/history", headers=HA).json()) == n0 + 1)
rv = c.post("/api/analyze-csv", files={"csv": ("a.csv", CSV)}, data={"target_low": "90", "target_high": "110"}, headers=HA).json()
check("csv saved", rv["saved"] is True)
check("anonymous rows not saved", c.post("/api/analyze-rows", json={"rows": rows}).json()["saved"] is False)

# 상태 초기화 · 로그아웃 · 삭제
check("state reset", c.delete("/api/me/state", headers=HA).status_code == 200 and c.get("/api/me/state", headers=HA).json() == {"saved": False})
check("logout", c.post("/api/auth/logout", headers=HA).status_code == 200 and c.get("/api/me", headers=HA).status_code == 401)
tokA2 = sign(path="login").json()["token"]
HA2 = {"Authorization": "Bearer " + tokA2}
check("delete account", c.delete("/api/me", headers=HA2).status_code == 200 and sign(path="login").status_code == 401)
with db.conn() as cx:
    left = [cx.execute(f"SELECT COUNT(*) FROM {tb} WHERE user_id=?", (rowu["id"],)).fetchone()[0] for tb in ("sessions", "sets", "personal_state", "tokens")]
check("delete cascades", left == [0, 0, 0, 0], str(left))
check("other user kept", c.get("/api/me", headers=HB).status_code == 200 and len(c.get("/api/me/history", headers=HB).json()) == 0)

# 가입·로그인 시도 횟수 제한, 접근 키
main.AUTH_PER_10MIN = 3; main._auth_calls.clear()
codes = [sign(name=f"user{i}x", pin="1234").status_code for i in range(5)]
check("auth rate limit", codes[-1] == 429, str(codes))
main.AUTH_PER_10MIN = 30; main._auth_calls.clear()
os.environ["FITCUE_API_KEY"] = "secret"
check("auth needs api key", sign(name="키테스트", pin="1234").status_code == 401 and sign(name="키테스트", pin="1234", headers={"X-API-Key": "secret"}).status_code == 200)
del os.environ["FITCUE_API_KEY"]

# ---- 기준값(pose_utils.py)을 서버가 내려준다 -> JS 에 복사본이 없어야 한다
import re
import pose_utils as pu  # noqa: E402  (main 이 이미 fitcue-data 를 경로에 추가함)
pc = c.get("/api/pose-config")
check("pose-config", pc.status_code == 200 and pc.json() == {"vis_threshold": pu.VIS_THRESHOLD, "down_th": pu.DOWN_TH,
      "up_th": pu.UP_TH, "smooth_window": pu.SMOOTH_WINDOW}, pc.text[:100])
js = (ROOT / "server" / "static" / "fitcue_core.js").read_text(encoding="utf-8")
check("js has no copied thresholds", not re.search(r"\b(%d|%d)\b" % (pu.DOWN_TH, pu.UP_TH), js))
page = (ROOT / "server" / "static" / "index.html").read_text(encoding="utf-8")
check("page uses pose-config", "/api/pose-config" in page)
check("page has no copied thresholds", not re.search(r"\b(DOWN_TH|UP_TH)\b|downTh\s*=\s*\d|upTh\s*=\s*\d", page))
os.environ["FITCUE_API_KEY"] = "secret"
check("pose-config open", c.get("/api/pose-config").status_code == 200)
del os.environ["FITCUE_API_KEY"]

# ---- 영상
calls = {"n": 0}


def fake_process(src, out, show=False, **k):
    calls["n"] += 1
    time.sleep(1.0)
    return fake_df()


main.get_process_video = lambda: fake_process
vid = lambda name="x.mp4", data=b"abc", form=None: c.post(
    "/api/analyze-video", files={"video": (name, data)}, data=form or {"target_low": "100", "target_high": "110"})
r = vid()
check("video ok", r.status_code == 200 and r.json()["summary"]["set_summary"][0]["reps"] == 5, r.text[:120])
check("video bad ext", vid("x.exe").status_code == 400)
check("video no ext", vid("x").status_code == 400)
check("video bad ctx", vid(form={"context": "{x"}).status_code == 400)
check("video bad provider", vid(form={"provider": "foo"}).status_code == 400)
n0 = calls["n"]
vid("x.exe")
check("rejected before analysis", calls["n"] == n0)

main.MAX_UPLOAD = 1024
check("video too big", vid(data=b"a" * 4096).status_code == 413)
main.MAX_UPLOAD = 300 * 1024 * 1024

main.get_process_video = lambda: (lambda *a, **k: None)
check("video unreadable", vid().status_code == 422)


def boom(*a, **k):
    raise RuntimeError("codec")


main.get_process_video = lambda: boom
check("video exception", vid().status_code == 422)
main.get_process_video = lambda: fake_process

# ---- 분석 중에도 다른 요청이 막히지 않는가
res = {}
th = threading.Thread(target=lambda: res.setdefault("r", vid()))
th.start()
time.sleep(0.3)
t0 = time.time()
h = c.get("/api/health")
dt = time.time() - t0
th.join()
check("not blocked during analysis", h.status_code == 200 and dt < 0.5, f"{dt:.2f}s")

# ---- 분석은 한 번에 하나 (잠금)
main.BUSY_WAIT_S = 0.2
out = []
ths = [threading.Thread(target=lambda: out.append(vid().status_code)) for _ in range(2)]
[t.start() for t in ths]
[t.join() for t in ths]
check("busy -> 503", sorted(out) == [200, 503], str(out))
main.BUSY_WAIT_S = 120

# ---- 안정성(stability/) 연결: 사용자별 기준으로 세트 점수를 다시 계산해 stability_score 자리에 넣는다
def bad_rows(min_knee):                                    # 고관절을 집단 협응선보다 훨씬 더 접는 동작 (굿모닝 스쿼트처럼 상체를 과하게 숙임)
    rr = set_rows(min_knee)
    for x in rr:
        x["hip"] = x["knee"] - 45
    return rr


r = c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=105, target_high=115))
e = r.json()["summary"]["set_summary"][0]
check("stability: normal set is stable", r.status_code == 200 and e["stability_score"] >= 85 and e["stability_detail"]["coordination_reps"] == [], str(e.get("stability_detail")))
check("stability: step5 score kept", "stability_score_step5" in e and r.json()["summary"]["stability"]["angles_used"] is True)
r = c.post("/api/analyze-set", json=dict(rows=bad_rows(105), target_low=105, target_high=115))
e = r.json()["summary"]["set_summary"][0]
check("stability: coordination deviation lowers score", len(e["stability_detail"]["coordination_reps"]) == e["reps"] and e["stability_score"] < 30, str(e.get("stability_detail")))
pd_ = r.json()["personalization"]
check("stability: low score reaches the engine", pd_["decision"] != "progress" and "severe_instability" in str(pd_.get("flags")) + str(pd_.get("code")), str(pd_)[:200])
tt = stab.totals(r.json()["summary"])
check("stability: totals", tt["coordination_reps"] == e["reps"], str(tt))

_ST = sign(name="안정성사용자", pin="1234").json()["token"]
_HS = {"Authorization": "Bearer " + _ST}
_uid = db.user_by_token(_ST)["id"]
check("stability: no profile before first set", db.get_stability(_uid, "squat") is None)
for mk in (105, 104):
    c.post("/api/analyze-set", json=dict(rows=set_rows(mk), target_low=105, target_high=115), headers=_HS)
_pf = db.get_stability(_uid, "squat")
check("stability: profile saved and updated per set", _pf is not None and _pf["sessions"] == 2 and _pf["user_id"] == "web", str(_pf)[:200])
check("stability: other user has no profile", db.get_stability(_uid + 1000, "squat") is None)
r = c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=105, target_high=115))     # 로그인 안 함
check("stability: anonymous works (population profile)", r.status_code == 200 and r.json()["summary"]["set_summary"][0]["stability_score"] is not None)
check("stability: anonymous does not touch other profiles", db.get_stability(_uid, "squat")["sessions"] == 2)
os.environ["FITCUE_STABILITY"] = "off"
r = c.post("/api/analyze-set", json=dict(rows=bad_rows(105), target_low=105, target_high=115), headers=_HS)
e = r.json()["summary"]["set_summary"][0]
check("stability: switch off -> step5 score kept", "stability" not in r.json()["summary"] and "stability_score_step5" not in e and e["stability_score"] is not None, str(e)[:160])
check("stability: switch off -> profile untouched", db.get_stability(_uid, "squat")["sessions"] == 2)
del os.environ["FITCUE_STABILITY"]
check("stability: profile deleted with account", c.delete("/api/me", headers=_HS).status_code == 200 and db.get_stability(_uid, "squat") is None)

# ---- 영상 업로드 끄기 (가벼운 배포용)
check("health: video_upload default on", c.get("/api/health").json()["video_upload"] is True)
os.environ["FITCUE_VIDEO_UPLOAD"] = "off"
check("health: video_upload off", c.get("/api/health").json()["video_upload"] is False)
_r = c.post("/api/analyze-video", files={"video": ("a.mp4", b"x", "video/mp4")})
check("analyze-video disabled -> 403", _r.status_code == 403 and "영상 업로드" in _r.json()["detail"], _r.text[:120])
del os.environ["FITCUE_VIDEO_UPLOAD"]
check("health: video_upload back on", c.get("/api/health").json()["video_upload"] is True)

# ---- 예전에 만든 DB 파일(reach_reps/deep_reps 열 없음)도 그대로 열린다
import sqlite3
_old = os.path.join(_tmpdb, "old.db")
_cx = sqlite3.connect(_old)
_cx.executescript(db.SCHEMA.replace("reach_reps INTEGER, deep_reps INTEGER, ", ""))
_cx.commit(); _cx.close()
_prev = os.environ["FITCUE_DB"]; os.environ["FITCUE_DB"] = _old
try:
    _u = db.create_user("옛날사용자", "1234")
    _sid = db.ensure_session(_u["id"], "squat", "live")
    db.add_set(_sid, _u["id"], dict(reps=3, in_range_reps=2, reach_reps=3, deep_reps=1, knee_angle=dict(min=100)), [105, 115], None, None)
    _h = db.history(_u["id"])
    check("old db migrated", len(_h) == 1 and _h[0]["reach_reps"] == 3 and _h[0]["deep_reps"] == 1, str(_h))
finally:
    os.environ["FITCUE_DB"] = _prev

print(f"{passed}개 통과" if not failed else f"{failed}개 실패 / {passed}개 통과")
sys.exit(1 if failed else 0)
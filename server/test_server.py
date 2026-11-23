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
check("rows exercise disabled", rr({"exercise": "deadlift"}).status_code == 400)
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
check("set deadlift disabled", c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110, exercise="deadlift")).status_code == 400)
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

# 주간·월간 집계
sw = c.get("/api/me/summary?period=week&tz=540", headers=HA).json()
check("summary week shape", len(sw) >= 1 and sw[0]["reps"] >= 6 and sw[0]["active_days"] >= 1 and sw[0]["exercises"][0]["exercise"] == "squat", str(sw)[:300])
check("summary week starts Monday", __import__("datetime").date.fromisoformat(sw[0]["start"]).weekday() == 0 and sw[0]["end"] > sw[0]["start"])
sm = c.get("/api/me/summary?period=month", headers=HA).json()
check("summary month = whole month", sm[0]["start"].endswith("-01") and sm[0]["reps"] >= sw[0]["reps"])
check("summary bad period -> 422", c.get("/api/me/summary?period=year", headers=HA).status_code == 422)
check("summary needs login", c.get("/api/me/summary").status_code in (401, 403))
_su = db.create_user("집계사용자", "1234")["id"]
for _iso, _ex in (("2026-11-01T16:00:00+00:00", "squat"), ("2026-11-02T10:00:00+00:00", "squat"), ("2026-11-09T01:00:00+00:00", "lunge"), ("2026-12-31T20:00:00+00:00", "squat")):
    _s = db.ensure_session(_su, _ex, "live")
    db.add_set(_s, _su, dict(reps=5, in_range_reps=4, reach_reps=3, deep_reps=1, knee_angle=dict(min=100), stability_score=80), [100, 110], None, None)
    with db.conn() as cx:
        cx.execute("UPDATE sessions SET started_at=? WHERE id=?", (_iso, _s))
_w = db.summary(_su, "week", 540, 10)
# 11/1 16:00 UTC = 11/2(월) 01:00 KST -> 11/2 주(월)에 합쳐진다. 11/9 는 다음 주. 12/31 20:00 UTC = 1/1(목) KST.
check("summary tz: KST pushes Sunday-night UTC into Monday", [(p["start"], p["reps"]) for p in _w] == [("2026-12-28", 5), ("2026-11-09", 5), ("2026-11-02", 10)], str([(p["start"], p["reps"]) for p in _w]))
_m = db.summary(_su, "month", 540, 10)
check("summary month tz + year rollover", [(p["start"], p["end"]) for p in _m] == [("2027-01-01", "2027-01-31"), ("2026-11-01", "2026-11-30")], str([p["start"] for p in _m]))
_e = [e for e in _w[2]["exercises"]][0]
check("summary numbers", _e["reps"] == 10 and _e["reach_rate"] == 60 and _e["deep_reps"] == 2 and _e["rom"] == 80 and _e["stability"] == 80, str(_e))
check("summary other user isolated", db.summary(_su + 1000, "week", 0, 8) == [])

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

# ---- 런지: 깊이 목표(90°)를 쓰고, 안정성에 몸통 흔들림을 더한다. 협응(고관절-무릎)은 스쿼트 전용이라 건너뜀
_ex = {e["id"]: e for e in c.get("/api/exercises").json()}
check("lunge enabled, starts at 100, floor 90", _ex["lunge"]["enabled"] is True and _ex["lunge"]["target_depth"] == 100 and _ex["lunge"]["min_depth"] == 90
      and _ex["deadlift"]["enabled"] is False)


def lunge_rows(min_knee, sway=0.0, n=360):                   # sway: 몸통 각도를 사인파로 흔드는 진폭(도)
    rows = bad_rows(min_knee)[:n]
    for rw in rows:
        rw["trunk"] = 10.0 + sway * np.sin(2 * np.pi * rw["time_s"] / 4.0)
    return rows


r = c.post("/api/analyze-set", json=dict(rows=lunge_rows(88), target_low=85, target_high=95, exercise="lunge"))
check("lunge set works", r.status_code == 200, r.text[:160])
_j = r.json(); _e = _j["summary"]["set_summary"][0]; _pz = _j["personalization"]
check("lunge skips coordination", _e["stability_detail"]["coordination_reps"] == [] and _e["stability_detail"]["coordination_checked_reps"] == 0, str(_e["stability_detail"]))
check("lunge keeps depth judgement", _e["reach_reps"] == _e["reps"] and _pz["next_angle_range_deg"] is not None and _pz["state"] is not None, str(_pz)[:160])
check("lunge steady trunk -> no sway, good score", _e["stability_detail"]["trunk_sway_reps"] == [] and _e["stability_score"] >= 80, str(_e["stability_detail"]))
r2 = c.post("/api/analyze-set", json=dict(rows=lunge_rows(88, sway=12), target_low=85, target_high=95, exercise="lunge"))
_e2 = r2.json()["summary"]["set_summary"][0]
check("lunge trunk sway flagged and lowers score", len(_e2["stability_detail"]["trunk_sway_reps"]) == _e2["reps"] and _e2["stability_score"] < _e["stability_score"] - 30, str(_e2["stability_detail"]))
# 런지 목표는 90° 밑으로 내려가지 않는다 (목표를 다 채우는 깊은 세트를 여러 번 반복해도)
_st, _tl, _th = None, 95, 105
for _i in range(10):
    _r = c.post("/api/analyze-set", json=dict(rows=lunge_rows(60), target_low=_tl, target_high=_th, exercise="lunge", state=_st)).json()
    _st = _r["personalization"]["state"]; _tl, _th = _r["personalization"]["next_angle_range_deg"]
check("lunge at floor: message says hold, not deeper", "더 깊게 올립니다" not in _r["personalization"]["message"] and _r["personalization"]["decision"] in ("maintain", "regress", "excluded", "progress"), _r["personalization"]["message"])
check("lunge target never goes below 90", _tl >= 85 and _th >= 95 and (_tl + _th) / 2 >= 90, f"{_tl}-{_th}")
_sq, _a, _b = None, 95, 105
for _i in range(10):
    _r = c.post("/api/analyze-set", json=dict(rows=set_rows(60), target_low=_a, target_high=_b, exercise="squat", state=_sq)).json()
    _sq = _r["personalization"]["state"]; _a, _b = _r["personalization"]["next_angle_range_deg"]
check("squat target is not capped at 90", (_a + _b) / 2 < 90, f"{_a}-{_b}")
r = c.post("/api/analyze-set", json=dict(rows=bad_rows(88), target_low=85, target_high=95, exercise="squat"))
check("squat still checks coordination, no trunk sway", len(r.json()["summary"]["set_summary"][0]["stability_detail"]["coordination_reps"]) > 0
      and "trunk_sway_reps" not in r.json()["summary"]["set_summary"][0]["stability_detail"])
# ---- 런지 발 위치(앞발·보폭·복귀) 판정: 발 열이 있을 때만 판정하고, 없으면(예전 CSV) 건너뛴다
def foot_rows(heel_lift=0.0, slide=0.0, shake=0.0, ret_shift=0.0, n=420):
    tt = np.arange(n) / 30
    ph = np.clip((tt - 1.0) / 4.0, 0, 3.0)
    kk = np.where(tt < 1.0, 178.0, 180 - 100 * (1 - np.cos(2 * np.pi * ph)) / 2)
    kk = np.where(tt > 13.0, 178.0, kk)
    out = []
    for i in range(n):
        x = tt[i]
        out.append(dict(frame=i, time_s=float(x), side="left", knee=float(kk[i]), hip=float(kk[i] - 10),
                        trunk=float(10 + 3 * np.sin(2 * np.pi * x / 4) + shake * np.sin(2 * np.pi * x * 2.2)), ankle=90.0,
                        vis_shoulder=1.0, vis_hip=1.0, vis_knee=1.0, vis_ankle=1.0,
                        torso=0.3, hip_x=0.5, nose_x=0.55, lank_x=float(0.62 + slide * np.sin(2 * np.pi * x * 1.5)), lank_y=0.8,
                        rank_x=float(0.38 - (ret_shift if x > 12.6 else 0.0)), rank_y=0.8,
                        lheel_y=float(0.80 - heel_lift * (1 - np.cos(2 * np.pi * min(max((x - 1.0) / 4.0, 0.0), 3.0))) / 2 * (1 < x < 13)), rheel_y=0.82,
                        vis_lank=1.0, vis_rank=1.0, vis_lheel=1.0, vis_rheel=1.0))
    return out


def foot_set(**kw):
    r = c.post("/api/analyze-set", json=dict(rows=foot_rows(**kw), target_low=95, target_high=105, exercise="lunge"))
    return r.json()["summary"]["set_summary"][0] if r.status_code == 200 else {"error": r.text[:200]}


_n = foot_set()
check("lunge foot: clean set not flagged", _n.get("stability_score", 0) >= 95 and _n["stability_detail"]["front_foot_reps"] == [] and _n["stability_detail"]["return_reps"] == []
      and _n["stability_detail"]["trunk_sway_reps"] == [] and _n["stability_detail"]["front_foot_checked_reps"] == _n["reps"] and isinstance(_n["stability_detail"]["stride_torso"], float), str(_n)[:200])
_h = foot_set(heel_lift=0.06)
check("lunge foot: heel lift flagged", len(_h["stability_detail"]["front_foot_reps"]) == _h["reps"] and _h["stability_detail"]["front_foot_causes"]["1"] == ["heel"] and _h["stability_score"] < _n["stability_score"] - 15, str(_h["stability_detail"])[:200])
_fd = lambda d: c.post("/api/analyze-set", json=dict(rows=foot_rows(heel_lift=0.06), target_low=95, target_high=105, exercise="lunge", front_dir=d)).json()["summary"]["set_summary"][0]["stability_detail"]
check("lunge foot: chosen front side is used for heel check", len(_fd(1)["front_foot_reps"]) >= 1 and "heel" in _fd(1)["front_foot_causes"][str(_fd(1)["front_foot_reps"][0])]
      and not any("heel" in v for v in _fd(-1)["front_foot_causes"].values()), str(_fd(1))[:160] + str(_fd(-1))[:160])
_s = foot_set(slide=0.06)
check("lunge foot: foot sliding flagged", len(_s["stability_detail"]["front_foot_reps"]) == _s["reps"] and _s["stability_detail"]["front_foot_causes"]["1"] == ["slide"])
_k = foot_set(shake=4.0)
check("lunge trunk: repeated shake flagged (sudden/shake) and return unstable", len(_k["stability_detail"]["trunk_sway_reps"]) == _k["reps"] and "shake" in _k["stability_detail"]["trunk_causes"]["1"]
      and len(_k["stability_detail"]["return_reps"]) == _k["reps"] and _k["stability_score"] < _n["stability_score"] - 30, str(_k["stability_detail"])[:240])
_r = foot_set(ret_shift=0.12)
check("lunge return: foot not returning flagged (last rep)", _r["stability_detail"]["return_reps"] == [_r["reps"]], str(_r["stability_detail"]["return_reps"]))
def foot_sum(**kw):
    return c.post("/api/analyze-set", json=dict(rows=foot_rows(**kw), target_low=95, target_high=105, exercise="lunge")).json()["summary"]


_ev0 = foot_sum()
check("lunge events: clean set adds no lunge events", not [e for e in _ev0["events"] if e["type"] in ("trunk_sway", "front_foot", "return")], str(_ev0["events"])[:200])
_evh = foot_sum(heel_lift=0.06)
_hf = [e for e in _evh["events"] if e["type"] == "front_foot"]
check("lunge events: heel lift -> front_foot events (set/rep/joint/cause)", len(_hf) == _evh["set_summary"][0]["reps"] and _hf[0]["cause"] == ["heel"] and _hf[0]["joint"] == "foot" and _hf[0]["set"] == 1 and _hf[0]["rep"] == 1, str(_hf)[:200])
_evk = foot_sum(shake=4.0)
check("lunge events: shake -> trunk_sway and return events", {e["type"] for e in _evk["events"]} >= {"trunk_sway", "return"} and all(isinstance(e["rep"], int) for e in _evk["events"]), str(_evk["events"])[:240])
_evr = foot_sum(ret_shift=0.12)
check("lunge events: return event only on the last rep", [e["rep"] for e in _evr["events"] if e["type"] == "return"] == [_evr["set_summary"][0]["reps"]])
from server import lunge as _lg
_again = _lg.apply(_evh, pd.DataFrame(foot_rows(heel_lift=0.06)), {})       # 회차 구간을 주지 않으면 판정할 회차가 없다: 이전에 넣은 런지 이벤트만 사라지고 tremor/pause 는 남는다
check("lunge events: re-apply replaces earlier lunge events, keeps others", not [e for e in _again["events"] if e["type"] in _lg.EVENT_TYPES], str(_again["events"])[:200])
_evs = c.post("/api/analyze-set", json=dict(rows=set_rows(105), target_low=100, target_high=110, exercise="squat")).json()["summary"]
check("squat events unaffected (no lunge event types)", not [e for e in _evs["events"] if e["type"] in ("trunk_sway", "front_foot", "return")])
import json as _json
_gf = main.generate_feedback
def _bad_json(*a, **k): raise _json.JSONDecodeError("Unterminated string", '{"summary": "5회 중 달성률', 20)
main.generate_feedback = _bad_json
_r = c.post("/api/coach", json=dict(summary={"session_id": "s", "exercise": "squat", "target": 110, "set_summary": [{"set": 1, "reps": 1, "reps_detail": [{"rep": 1, "min_knee": 100}], "pose_confidence": 0.9}], "events": []}, provider="claude", context={}))
check("LLM 이 JSON 이 아닌 답을 보내면 요약 형식 오류가 아니라 코칭 응답 오류(502)로 알린다", _r.status_code == 502 and "코칭 응답" in _r.text and "형식이 올바르지 않습니다" not in _r.text, _r.text[:200])
def _missing(*a, **k): raise ValueError("LLM 응답에 필드 누락: {'summary'}")
main.generate_feedback = _missing
_r = c.post("/api/coach", json=dict(summary={"session_id": "s", "exercise": "squat", "target": 110, "set_summary": [{"set": 1, "reps": 1, "reps_detail": [{"rep": 1, "min_knee": 100}], "pose_confidence": 0.9}], "events": []}, provider="claude", context={}))
check("LLM 응답 필드 누락도 코칭 응답 오류(502)", _r.status_code == 502 and "필드 누락" in _r.text, _r.text[:200])
main.generate_feedback = _gf
_old = c.post("/api/analyze-set", json=dict(rows=lunge_rows(88), target_low=95, target_high=105, exercise="lunge")).json()["summary"]["set_summary"][0]["stability_detail"]
check("lunge without foot columns: foot checks skipped, no error", _old["front_foot_checked_reps"] == 0 and _old["return_reps"] == [] and _old["stride_torso"] is None)
import pose_utils as _pu
_xy = [(0.5, i / 40) for i in range(33)]
_ft = _pu.foot_features(_xy, [1.0] * 33, "left", 720, 1280)
check("pose_utils.foot_features columns", set(_ft) == set(_pu.FOOT_COLS) and abs(_ft["torso"] - 0.3) < 1e-6 and abs(_ft["lank_y"] - 27 / 40) < 1e-6, str(_ft))
_ft2 = _pu.foot_features(_xy, [0.1] * 33, "left", 720, 1280)
check("pose_utils.foot_features hides low visibility", all(np.isnan(_ft2[k]) for k in ("torso", "lank_x", "lheel_y", "hip_x", "nose_x")))
# ---- 런지: 카메라에 가까운 쪽이 아니라 앞다리 무릎각을 쓴다 (엉덩이에서 가로로 더 먼 발목의 다리)
def front_rows(near_extra=25.0, front_label="l"):
    rows = foot_rows()
    for rw in rows:
        front_k = rw["knee"]                                 # 앞다리(깊게 구부림)
        near_k = min(179.0, rw["knee"] + near_extra * (1 - (rw["knee"] - 80) / 100))   # 가까운 쪽(뒷다리)은 덜 구부림
        rw["rank_x"] = 0.42 if rw["time_s"] <= 12.6 else rw["rank_x"]
        rw["lknee"], rw["rknee"] = (front_k, near_k) if front_label == "l" else (near_k, front_k)
        if front_label == "r":                               # 이름이 바뀐 경우: 오른발이 앞
            rw["lank_x"], rw["rank_x"] = rw["rank_x"], rw["lank_x"]
        rw["knee"] = near_k                                  # 브라우저가 고르는 '카메라와 가까운 쪽' 값 (서버가 앞다리 값으로 바꿔야 함)
    return rows


for _lab in ("l", "r"):
    _fr = c.post("/api/analyze-set", json=dict(rows=front_rows(front_label=_lab), target_low=95, target_high=105, exercise="lunge")).json()["summary"]["set_summary"][0]
    check(f"lunge front knee used (front={_lab})", abs(_fr["knee_angle"]["min"] - 80.0) < 1.5 and _fr["reps"] == 3, str(_fr["knee_angle"]))
_sq = c.post("/api/analyze-set", json=dict(rows=front_rows(), target_low=105, target_high=115, exercise="squat")).json()["summary"]["set_summary"][0]
check("squat keeps the camera-side knee (front rule is lunge only)", _sq["knee_angle"]["min"] > 95, str(_sq["knee_angle"]))
def _front_seq(n=240):
    """앞다리(왼쪽 x=0.62)는 깊게(~80°), 뒷다리(x=0.40)는 덜 구부림.  중간(프레임 90~140)에 왼·오른 이름이 서로 바뀐다 (MediaPipe 이름 뒤바뀜)."""
    out = []
    for i in range(n):
        ph = np.clip((i - 30) / 120.0, 0, 1) if i < 150 else np.clip(1 - (i - 150) / 60.0, 0, 1)
        fk, bk = 175 - 95 * np.sin(np.pi * ph) ** 1, 175 - 70 * np.sin(np.pi * ph)
        f = dict(lknee=fk, rknee=bk, lank_x=0.66, rank_x=0.40 + 0.0 * i, hip_x=0.5 + 0.01 * np.sin(i / 7), torso=0.3)
        if 90 <= i < 140:                                    # 이름이 바뀐 구간: 앞다리 정보가 right 쪽에 들어온다
            f.update(lknee=bk, rknee=fk, lank_x=0.40, rank_x=0.66)
        out.append(f)
    return out


_seq = _front_seq()
_tr = _pu.FrontKneeTracker()
_py = [_tr.update(f["lknee"], f["rknee"], f["lank_x"], f["rank_x"], f["hip_x"], f["torso"]) for f in _seq]
_fk = [175 - 95 * np.sin(np.pi * (np.clip((i - 30) / 120.0, 0, 1) if i < 150 else np.clip(1 - (i - 150) / 60.0, 0, 1))) for i in range(len(_seq))]
_mid = [i for i in range(45, 140)]                            # 방향이 정해진 뒤부터 이름이 바뀌어도 값이 앞다리 값을 그대로 따라간다
check("front knee tracker: follows the front leg through label swap", all(abs(_py[i] - _fk[i]) < 1e-6 for i in _mid), str([round(_py[i] - _fk[i], 1) for i in _mid[::10]]))
check("front knee tracker: no jumps (max frame-to-frame change small)", max(abs(np.diff(_py))) < 12, str(max(abs(np.diff(_py)))))
check("front knee tracker: unknown feet -> nan", np.isnan(_pu.FrontKneeTracker().update(80, 100, float("nan"), 0.4, 0.5, 0.3)))
_t2 = _pu.FrontKneeTracker()
check("front knee tracker: standing -> average", _t2.update(170, 176, 0.52, 0.48, 0.5, 0.3) == 173.0 and _t2.leg is None)
import subprocess as _sp, json as _js
_node = _sp.run(["node", "--input-type=module", "-e", """import * as m from './server/static/fitcue_core.js';
import fs from 'fs';
m.configure({vis_threshold:0.5,down_th:130,up_th:160,smooth_window:5});
const seq = JSON.parse(fs.readFileSync(0, 'utf8')); const tr = new m.FrontKneeTracker();
console.log(JSON.stringify(seq.map(f => { const v = tr.update(f); return Number.isFinite(v) ? Math.round(v * 1e6) / 1e6 : null; })));"""],
    input=_js.dumps(_seq), capture_output=True, text=True, cwd=str(Path(__file__).resolve().parent.parent))
if _node.returncode == 0:
    check("fitcue_core.FrontKneeTracker matches python for the whole sequence", all(abs(a_ - b_) < 1e-4 for a_, b_ in zip(_js.loads(_node.stdout), _py)), _node.stdout[:120])
else:
    check("node ran FrontKneeTracker", False, _node.stderr[:200])
# 앞 방향을 사용자가 직접 알려 주면(front_dir) 자동 판별이 애매한 두 발 대칭 상황에서도 앞다리를 쓴다
def sym_rows(front_label="l"):
    rows = front_rows(front_label=front_label)
    for rw in rows:                                          # 두 발이 엉덩이에서 같은 거리: 자동으로는 앞 방향을 못 정한다
        a_, b_ = (0.62, 0.38)
        if front_label == "l":
            rw["lank_x"], rw["rank_x"] = a_, b_
        else:
            rw["lank_x"], rw["rank_x"] = b_, a_
    return rows


_auto = c.post("/api/analyze-set", json=dict(rows=sym_rows(), target_low=95, target_high=105, exercise="lunge")).json()["summary"]["set_summary"][0]
_fix = c.post("/api/analyze-set", json=dict(rows=sym_rows(), target_low=95, target_high=105, exercise="lunge", front_dir=1)).json()["summary"]["set_summary"][0]
_fix2 = c.post("/api/analyze-set", json=dict(rows=sym_rows("r"), target_low=95, target_high=105, exercise="lunge", front_dir=1)).json()["summary"]["set_summary"][0]
_fix3 = c.post("/api/analyze-set", json=dict(rows=sym_rows("l"), target_low=95, target_high=105, exercise="lunge", front_dir=-1)).json()["summary"]["set_summary"][0]
check("front_dir=1 (right is front): uses the leg on the right", abs(_fix["knee_angle"]["min"] - 80.0) < 1.5 and abs(_fix2["knee_angle"]["min"] - 80.0) < 1.5, f"{_fix['knee_angle']} {_fix2['knee_angle']}")
check("front_dir=-1 picks the other leg (shallower back leg)", _fix3["knee_angle"]["min"] > 95, str(_fix3["knee_angle"]))
check("front_dir auto on symmetric feet falls back to the average", 80 < _auto["knee_angle"]["min"] < 100, str(_auto["knee_angle"]))
check("front_dir invalid -> 400", c.post("/api/analyze-set", json=dict(rows=sym_rows(), target_low=95, target_high=105, exercise="lunge", front_dir=5)).status_code == 400)
_ft = _pu.FrontKneeTracker(1)
check("fixed-direction tracker ignores standing reset", all(_ft.update(80, 100, 0.62, 0.38, 0.5, 0.3) == 80 for _ in range(20)) and _pu.FrontKneeTracker(-1).update(80, 100, 0.62, 0.38, 0.5, 0.3) == 100)
_node2 = _sp.run(["node", "--input-type=module", "-e", """import * as m from './server/static/fitcue_core.js';
m.configure({vis_threshold:0.5,down_th:130,up_th:160,smooth_window:5});
const f = { lknee: 80, rknee: 100, lank_x: 0.62, rank_x: 0.38, hip_x: 0.5, torso: 0.3 };
const a = new m.FrontKneeTracker(1), b = new m.FrontKneeTracker(-1), c = new m.FrontKneeTracker();
let last; for (let i = 0; i < 20; i++) last = a.update(f);
console.log(JSON.stringify([last, b.update(f), c.update({ ...f, lknee: 170, rknee: 174 })]));"""], capture_output=True, text=True, cwd=str(Path(__file__).resolve().parent.parent))
check("fitcue_core fixed direction matches python", _node2.returncode == 0 and _js.loads(_node2.stdout) == [80, 100, 172], (_node2.stdout + _node2.stderr)[:200])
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
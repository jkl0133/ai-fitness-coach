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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import main  # noqa: E402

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
check("live page", c.get("/live").status_code == 200 and "getUserMedia" in c.get("/live").text)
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
os.environ["FITCUE_API_KEY"] = "secret"
check("rows key", rr().status_code == 401 and rr(headers={"X-API-Key": "secret"}).status_code == 200)
del os.environ["FITCUE_API_KEY"]

# ---- 기준값(pose_utils.py)을 서버가 내려준다 -> JS 에 복사본이 없어야 한다
import re
import pose_utils as pu  # noqa: E402  (main 이 이미 fitcue-data 를 경로에 추가함)
pc = c.get("/api/pose-config")
check("pose-config", pc.status_code == 200 and pc.json() == {"vis_threshold": pu.VIS_THRESHOLD, "down_th": pu.DOWN_TH,
      "up_th": pu.UP_TH, "smooth_window": pu.SMOOTH_WINDOW}, pc.text[:100])
js = (ROOT / "server" / "static" / "fitcue_core.js").read_text(encoding="utf-8")
check("js has no copied thresholds", not re.search(r"\b(%d|%d)\b" % (pu.DOWN_TH, pu.UP_TH), js))
check("live uses pose-config", "/api/pose-config" in (ROOT / "server" / "static" / "live.html").read_text(encoding="utf-8"))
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

print(f"{passed}개 통과" if not failed else f"{failed}개 실패 / {passed}개 통과")
sys.exit(1 if failed else 0)
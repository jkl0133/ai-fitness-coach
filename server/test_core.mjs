// node server/test_core.mjs  : JS 이식이 test_vectors.json 과 같은 값을 내는지 확인
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import * as c from "./static/fitcue_core.js";
const fitcueData = new URL("../fitcue-data/", import.meta.url);
const d = JSON.parse(fs.readFileSync(new URL("test_vectors.json", fitcueData)));
let bad = 0; const fail = m => { bad++; console.log("FAIL", m); };

// 기준값은 pose_utils.py 에서 직접 읽는다 (서버 /api/pose-config 가 내려주는 값과 같은 출처)
function pythonConfig() {
  const code = "import json, pose_utils as p; print(json.dumps({'vis_threshold': p.VIS_THRESHOLD, 'down_th': p.DOWN_TH, 'up_th': p.UP_TH, 'smooth_window': p.SMOOTH_WINDOW}))";
  for (const exe of ["python", "python3", "py"]) {
    try { return JSON.parse(execFileSync(exe, ["-c", code], { cwd: fitcueData, encoding: "utf8" })); } catch {}
  }
  throw new Error("python 으로 pose_utils.py 를 읽지 못했습니다 (python 이 PATH 에 있어야 함)");
}
const cfg = pythonConfig();

// configure() 전에는 기본값이 없어야 한다 (JS 에 몰래 복사된 기준값이 없다는 확인)
try { new c.RepCounter(); fail("configure 전에 RepCounter() 가 만들어짐"); } catch {}
try { c.computeAngles({}, {}); fail("configure 전에 computeAngles() 가 실행됨"); } catch {}
c.configure(cfg);

// 이식 검증용 기준 값(test_vectors.json)이 지금의 pose_utils.py 와 같은 기준으로 만들어졌는지
for (const t of d.rep_counter_cases)
  if (t.params.down_th !== cfg.down_th || t.params.up_th !== cfg.up_th || t.params.window !== cfg.smooth_window)
    fail(`test_vectors.json(${t.name}) 의 기준값이 pose_utils.py 와 다릅니다 -> python gen_test_vectors.py 를 다시 실행하세요`);
for (const t of d.angle_cases) {
  const r = c.computeAngles(t.points, t.visibility);
  for (const [k, e] of Object.entries(t.expected)) {
    const ok = e === null ? Number.isNaN(r[k]) : Math.abs(r[k] - e) <= 0.05;
    if (!ok) fail(`${t.name} ${k} ${r[k]} != ${e}`);
  }
}
for (const t of d.side_cases) if (c.pickSide(t.visibility_by_index) !== t.expected) fail("side " + t.name);
for (const t of d.rep_counter_cases) {
  const rc = new c.RepCounter(t.params.down_th, t.params.up_th, t.params.window), got = [];
  for (const k of t.knee_sequence) { const r = rc.update(k); if (r) got.push(r); }
  if (got.length !== t.expected_reps.length) { fail(`reps ${t.name} ${got.length}`); continue; }
  t.expected_reps.forEach((e, i) => {
    const g = got[i];
    if (["rep","start_frame","end_frame","min_frame"].some(f => g[f] !== e[f]) || Math.abs(g.min_knee - e.min_knee) > 0.05)
      fail(`rep ${t.name} #${i}: ${JSON.stringify(g)} vs ${JSON.stringify(e)}`);
  });
}
// 기본 생성자(=서버가 준 기준값)로도 같은 결과가 나와야 한다
for (const t of d.rep_counter_cases) {
  const rc = new c.RepCounter(), got = [];
  for (const k of t.knee_sequence) { const r = rc.update(k); if (r) got.push(r); }
  if (got.length !== t.expected_reps.length || got.some((g, i) => g.min_frame !== t.expected_reps[i].min_frame))
    fail(`기본 기준값으로 돌린 반복 감지가 기준 값과 다름: ${t.name}`);
}
console.log(bad ? `${bad} 실패` : `OK: angle ${d.angle_cases.length}, side ${d.side_cases.length}, rep ${d.rep_counter_cases.length}`);
process.exit(bad ? 1 : 0);

// node server/test_core.mjs  : JS 이식이 test_vectors.json 과 같은 값을 내는지 확인
import fs from "node:fs";
import * as c from "./static/fitcue_core.js";
const d = JSON.parse(fs.readFileSync(new URL("../fitcue-data/test_vectors.json", import.meta.url)));
let bad = 0; const fail = m => { bad++; console.log("FAIL", m); };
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
console.log(bad ? `${bad} 실패` : `OK: angle ${d.angle_cases.length}, side ${d.side_cases.length}, rep ${d.rep_counter_cases.length}`);
process.exit(bad ? 1 : 0);

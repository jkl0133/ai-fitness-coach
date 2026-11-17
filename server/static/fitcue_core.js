// pose_utils.py 의 JS 이식 (PORTING_SPEC.md 기준). DOM 의존성 없음 -> node 로도 테스트 가능.
// 기준값(가시성·반복 감지)은 이 파일에 적지 않는다. 서버가 fitcue-data/pose_utils.py 의 값을 /api/pose-config 로 내려주고,
// 화면은 시작할 때 configure() 로 넣는다. 복사본이 없으므로 pose_utils.py 만 바꾸면 폰 화면도 따라간다.
let CFG = null;
export function configure(cfg) {
  const ok = k => Number.isFinite(cfg?.[k]);
  if (!["vis_threshold", "down_th", "up_th", "smooth_window"].every(ok) || cfg.smooth_window < 1 || cfg.down_th >= cfg.up_th)
    throw new Error("fitcue_core: 기준값이 올바르지 않습니다 " + JSON.stringify(cfg));
  CFG = { visThreshold: cfg.vis_threshold, downTh: cfg.down_th, upTh: cfg.up_th, window: Math.round(cfg.smooth_window) };
}
export function getConfig() {
  if (!CFG) throw new Error("fitcue_core: configure() 를 먼저 호출하세요 (기준값은 서버 /api/pose-config 에서 받음)");
  return CFG;
}
export const LANDMARKS = {
  left:  { shoulder: 11, hip: 23, knee: 25, ankle: 27, toe: 31 },
  right: { shoulder: 12, hip: 24, knee: 26, ankle: 28, toe: 32 },
};
const NEEDS = {
  knee: ["hip", "knee", "ankle"], hip: ["shoulder", "hip", "knee"],
  ankle: ["knee", "ankle", "toe"], trunk: ["shoulder", "hip"],
};
// 발 위치 열 (pose_utils.foot_features 와 같은 값): 좌표는 영상 높이 = 1 단위, 양쪽 발목·뒤꿈치
export const FOOT = { ankle: { left: 27, right: 28 }, heel: { left: 29, right: 30 } };
export function footFeatures(lms, vis, side, W, H, threshold = getConfig().visThreshold) {
  const pt = i => [lms[i].x * W / H, lms[i].y], S = LANDMARKS[side], r4 = v => Math.round(v * 10000) / 10000;
  const out = {};
  const ts = pt(S.shoulder), th = pt(S.hip);
  out.torso = Math.min(vis[S.shoulder], vis[S.hip]) >= threshold ? r4(Math.hypot(ts[0] - th[0], ts[1] - th[1])) : NaN;
  for (const [tag, sd] of [["l", "left"], ["r", "right"]]) {                                 // 양쪽 다리의 무릎 내각 (앞다리 무릎 선택용)
    const L = LANDMARKS[sd], ok = Math.min(vis[L.hip], vis[L.knee], vis[L.ankle]) >= threshold;
    out[tag + "knee"] = ok ? Math.round(calculateAngle(pt(L.hip), pt(L.knee), pt(L.ankle)) * 100) / 100 : NaN;
  }
  out.hip_x = vis[S.hip] >= threshold ? r4(th[0]) : NaN;
  out.nose_x = vis[0] >= threshold ? r4(pt(0)[0]) : NaN;                                   // 몸이 향한 방향(코 - 엉덩이)을 알기 위해 필요
  for (const [tag, sd] of [["l", "left"], ["r", "right"]]) {
    const a = FOOT.ankle[sd], hl = FOOT.heel[sd], okA = vis[a] >= threshold, okH = vis[hl] >= threshold;
    out[tag + "ank_x"] = okA ? r4(pt(a)[0]) : NaN; out[tag + "ank_y"] = okA ? r4(pt(a)[1]) : NaN;
    out[tag + "heel_y"] = okH ? r4(pt(hl)[1]) : NaN;
    out["vis_" + tag + "ank"] = Math.round(vis[a] * 1000) / 1000; out["vis_" + tag + "heel"] = Math.round(vis[hl] * 1000) / 1000;
  }
  return out;
}
const deg = r => r * 180 / Math.PI;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function calculateAngle(a, b, c) {
  const v1 = [a[0] - b[0], a[1] - b[1]], v2 = [c[0] - b[0], c[1] - b[1]];
  const n = Math.hypot(...v1) * Math.hypot(...v2);
  if (n === 0) return NaN;
  return deg(Math.acos(clamp((v1[0] * v2[0] + v1[1] * v2[1]) / n, -1, 1)));
}
export function angleFromVertical(top, bottom) {
  const v = [top[0] - bottom[0], top[1] - bottom[1]], n = Math.hypot(...v);
  if (n === 0) return NaN;
  return deg(Math.acos(clamp((v[0] * 0 + v[1] * -1) / n, -1, 1)));
}
export function pickSide(vis) {
  const score = s => ["shoulder", "hip", "knee", "ankle"].reduce((t, k) => t + vis[LANDMARKS[s][k]], 0);
  return score("left") >= score("right") ? "left" : "right";
}
export function computeAngles(points, vis, threshold = getConfig().visThreshold) {
  const out = {};
  for (const [name, joints] of Object.entries(NEEDS)) {
    if (!joints.every(j => vis[j] >= threshold)) out[name] = NaN;
    else if (name === "trunk") out[name] = angleFromVertical(points.shoulder, points.hip);
    else out[name] = calculateAngle(...joints.map(j => points[j]));
  }
  return out;
}
function median(arr) {
  const s = [...arr].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
export class RepCounter {
  constructor(downTh = getConfig().downTh, upTh = getConfig().upTh, window = getConfig().window) {
    Object.assign(this, { downTh, upTh, window, buf: [], state: "up", count: 0, frame: -1,
                          _start: 0, _min: Infinity, _minFrame: 0 });
  }
  update(knee) {
    this.frame++;
    if (knee == null || Number.isNaN(knee)) return null;
    this.buf.push(knee); if (this.buf.length > this.window) this.buf.shift();
    const k = median(this.buf);
    if (this.state === "up" && k < this.downTh) {
      this.state = "down"; this._start = this.frame; this._min = k; this._minFrame = this.frame;
    } else if (this.state === "down") {
      if (k < this._min) { this._min = k; this._minFrame = this.frame; }
      if (k > this.upTh) {
        this.state = "up"; this.count++;
        return { rep: this.count, start_frame: this._start, end_frame: this.frame,
                 min_knee: Math.round(this._min * 10) / 10, min_frame: this._minFrame };
      }
    }
    return null;
  }
}
// pose_utils.FrontKneeTracker 와 같은 규칙: 런지에서 카메라와 가까운 다리가 아니라 앞다리의 무릎각을 돌려준다.
// 앞다리 방향은 내려가기 시작할 때 한 번 정하고 다시 서 있을 때까지 고정한다 (프레임마다 새로 고르면 두 다리 사이를 오간다).
export const STAND_FRAMES = 6, FRONT_GAP_TORSO = 0.10;      // 서 있는 기준은 반복 감지의 올라온 기준(up_th)과 같다
export class FrontKneeTracker {
  // fixedDir: 사용자가 알려 준 앞 방향 (+1: x 가 큰 쪽이 앞, -1: 작은 쪽이 앞). 없으면 자동.
  constructor(fixedDir = null) { this.fixed = fixedDir === 1 || fixedDir === -1 ? fixedDir : null; this.d = this.fixed; this.leg = null; this._stand = 0; }
  update(f) {
    const { lknee, rknee, lank_x, rank_x, hip_x, torso } = f;
    const ks = [lknee, rknee].filter(Number.isFinite), avg = ks.length ? ks.reduce((a, b) => a + b, 0) / ks.length : NaN;
    if (![lank_x, rank_x, hip_x, torso].every(Number.isFinite) || !Number.isFinite(avg)) { this.leg = null; return NaN; }
    const STAND_KNEE = getConfig().upTh;
    this._stand = avg > STAND_KNEE ? this._stand + 1 : 0;
    if (this._stand >= STAND_FRAMES && !this.fixed) this.d = null;
    const dl = lank_x - hip_x, dr = rank_x - hip_x;
    if (this.d === null && avg <= STAND_KNEE && Math.abs(Math.abs(dl) - Math.abs(dr)) >= FRONT_GAP_TORSO * torso)
      this.d = (Math.abs(dl) > Math.abs(dr) ? dl : dr) > 0 ? 1 : -1;
    if (this.d === null) { this.leg = null; return avg; }
    this.leg = dl * this.d >= dr * this.d ? "l" : "r";
    const k = this.leg === "l" ? lknee : rknee;
    return Number.isFinite(k) ? k : NaN;
  }
}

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
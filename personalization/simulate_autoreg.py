"""simulate_autoreg.py
가상 사용자로 개인화 엔진을 여러 세트 돌려 보고, 목표 ROM 이 원하는 대로 움직이는지 확인한다.
규칙 기반과 퍼지를 같은 조건에서 비교한다.

※ 알고리즘 동작을 확인하기 위한 시뮬레이션이다. 실제 부상 예방 효과를 검증하는 것이 아니다.

[가상 사용자 모델 — 단순한 가정]
  - 사용자마다 '실제 능력 ROM'(capacity)이 있다. 엔진은 이 값을 모르고 세트 결과만 본다.
  - 반복별 ROM   = min(목표, 능력) + 작은 흔들림. 목표가 능력보다 높으면 능력 근처까지만 내려간다.
  - 안정성       = 목표가 능력보다 10 이상 여유 있으면 약 95, 능력에 가까워질수록 70 까지 낮아지고,
                   능력을 넘으면 더 크게 떨어진다 (+ 흔들림).
  - 포즈 신뢰도  = 약 0.92 (+ 흔들림). 시나리오에 따라 낮게.
  - 통증         = 시나리오에 따라.
  - 흔들림은 세트·반복마다 미리 뽑아 두어, 규칙 기반과 퍼지가 똑같은 흔들림을 겪는다.
  - 시드를 고정해 몇 번을 돌려도 같은 결과가 나온다.
  - 측정 편향(--bias-per-deg): 측정 ROM = 실제 ROM × (1 + 편향). 깊을수록 오차가 커지는 경우를 흉내 낸다.
    사용자는 화면 게이지 없이 목표를 '실제' 깊이로 따라간다고 가정한다 (편향이 상쇄되지 않는 나쁜 경우).

  ※ 시뮬레이션의 가정: 통증(2)으로 stop 이 나와도 다음 세트(다음 세션)로 계속 진행한다.
    실제로 중단 후 언제 재개할지는 엔진이 정하지 않으며, 이 부분의 결과는 그 가정 아래에서만 해석한다.

[실행]
  python simulate_autoreg.py                      두 방식(규칙·퍼지) 표
  python simulate_autoreg.py --plot --save-logs   그래프·세션 로그도 sim_output/ 에 저장
  python simulate_autoreg.py --scenario pain      특정 시나리오만
  python simulate_autoreg.py --compare --seeds 20 개선 4가지 조합(기존 / 통증 상한 / 도달 규칙 / 둘 다) 비교
      --noise-scale 1.5  --bias-per-deg -0.05  --reps 8  --method rule  과 함께 쓸 수 있다

표준 라이브러리만으로 동작한다. 그래프(--plot)를 그릴 때만 matplotlib 을 불러온다.
"""
import argparse
import os
import random
import statistics
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import autoreg as ar


EPS = 1e-6

DEFAULT_SEED = 7
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_output")

METHODS = (ar.METHOD_RULE, ar.METHOD_FUZZY)


# 개선 조합 (효과를 나눠서 확인). baseline 은 기존 구현과 결과가 같아야 한다 (fixtures/sim_baseline.json).
VARIANTS = {
    "baseline":     dict(pain_ceiling_enabled=False, reach_rule_enabled=False),
    "pain_ceiling": dict(pain_ceiling_enabled=True,  reach_rule_enabled=False),
    "reach":        dict(pain_ceiling_enabled=False, reach_rule_enabled=True),
    "both":         dict(pain_ceiling_enabled=True,  reach_rule_enabled=True),
}

# 목표가 내려갈 이유가 없는 정상 시나리오 (불필요한 감소 확인용)
NORMAL_KEYS = ("gradual", "plateau", "steady_dip", "boundary")


# ======================================================================
# 시나리오 정의
# ======================================================================

def _none(i, target):
    return None


def _zero(i, target):
    return 0


@dataclass
class Scenario:
    """가상 사용자 1명의 조건.

    capacity(i):          세트 i 의 실제 능력 ROM
    calib_comfort:        캘리브레이션 때 편하게 내려가는 ROM. None 이면 캘리브레이션 없이 기본값으로 시작
    rom_scale(i, t):      반복 ROM 에 곱할 배율 (일시 실패 등). None 이면 1
    stability(i, t):      안정성을 직접 정할 때 값. None 이면 모델대로
    pose_conf(i, t):      포즈 신뢰도를 직접 정할 때 값. None 이면 모델대로
    pain(i, t):           통증 단계 (0/1/2)
    """

    key: str
    title: str
    purpose: str
    capacity: Callable
    calib_comfort: Optional[float]
    n_sets: int = 24
    n_reps: int = 10
    rom_sd: float = 2.0
    stab_sd: float = 4.0
    rom_scale: Callable = _none
    stability: Callable = _none
    pose_conf: Callable = _none
    pain: Callable = _zero


def _gradual_capacity(n):
    return lambda i: 60.0 + 20.0 * i / (n - 1)


SCENARIOS = [

    Scenario(
        key="gradual", title="1 점진 향상",
        purpose="능력이 60→80 으로 늘 때 천천히 따라 올라가고 능력을 넘지 않는가",
        capacity=_gradual_capacity(24), calib_comfort=55.0,
    ),

    Scenario(
        key="plateau", title="2 정체",
        purpose="능력이 70 으로 고정일 때 근처에서 멈추고 진동하지 않는가",
        capacity=lambda i: 70.0, calib_comfort=60.0,
    ),

    Scenario(
        key="one_off_fail", title="3 일시 실패",
        purpose="한 번(10번째 세트) 실패로 목표가 내려가지 않는가",
        capacity=lambda i: 70.0, calib_comfort=65.0,
        rom_scale=lambda i, t: 0.6 if i == 10 else None,
    ),

    Scenario(
        key="steady_dip", title="4 꾸준히 하다 흔들림",
        purpose="능력 근처에서 꾸준히 하다 안정성이 50 정도로 흔들려도(10, 15, 16번째) 유지되는가",
        capacity=lambda i: 70.0, calib_comfort=66.0,
        stability=lambda i, t: 50.0 if i in (10, 15, 16) else None,
    ),

    Scenario(
        key="fatigue", title="5 연속 불안정",
        purpose="안정성이 40 정도로 계속 떨어지면(12~17번째) 내려가고, 회복 후 다시 오르는가",
        capacity=lambda i: 70.0, calib_comfort=66.0,
        stability=lambda i, t: 40.0 if 12 <= i <= 17 else None,
    ),

    Scenario(
        key="pain", title="6 통증 발생",
        purpose="목표 66 이상에서 불편함(1), 20번째 세트에 통증(2) — 통증 세트에서 증가가 없고 중단되는가",
        capacity=lambda i: 80.0, calib_comfort=60.0,
        pain=lambda i, t: 2 if i == 20 else (1 if t >= 66.0 else 0),
    ),

    Scenario(
        key="low_conf", title="7 저신뢰 촬영",
        purpose="5~20번째 세트 중 홀수 세트의 포즈 신뢰도가 낮을 때 그 세트에서 목표가 바뀌지 않는가",
        capacity=lambda i: 75.0, calib_comfort=60.0,
        pose_conf=lambda i, t: 0.4 if 5 <= i <= 20 and i % 2 == 1 else None,
    ),

    Scenario(
        key="boundary", title="8 경계값 근처",
        purpose="수행이 판단 경계 근처에서 크게 흔들릴 때 규칙 기반과 퍼지의 진동 차이",
        capacity=lambda i: 70.0, calib_comfort=64.0,
        rom_sd=3.0, stab_sd=9.0,
    ),

    Scenario(
        key="default_start", title="9 기본값으로 시작",
        purpose="캘리브레이션 없이 시작해도 품질 좋은 반복이 모이면 늦은 캘리브레이션이 되는가",
        capacity=lambda i: 75.0, calib_comfort=None,
    ),

    Scenario(
        key="small_rom", title="10 ROM 이 작은 사용자",
        purpose="능력 35 인 사용자에게 기본 목표 60 으로 시작하면 절대 하한 50 까지 내려와 멈추는가. "
                "(실제로는 무릎각 130° 보다 덜 내려가는 사용자라 반복이 세지지 않아 대상이 아니다)",
        capacity=lambda i: 35.0, calib_comfort=None, n_sets=30,
    ),
]

SCENARIO_BY_KEY = {s.key: s for s in SCENARIOS}


# ======================================================================
# 가상 사용자 모델
# ======================================================================

def _model_stability(target, capacity):
    """목표가 능력보다 여유 있을수록 안정적. 능력을 넘으면 크게 떨어진다."""

    margin = capacity - target

    if margin >= 10:
        return 95.0

    if margin >= 0:
        return 70.0 + 2.5 * margin

    return max(10.0, 70.0 + 4.0 * margin)


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class Noise:
    """세트 1개에 쓸 흔들림 (미리 뽑아 두고 두 방식이 같이 쓴다)."""

    rom: list
    stability: float
    pose_conf: float


def _draw_noise(scn, rng):
    """시나리오 전체의 흔들림을 미리 뽑는다. [0] 은 캘리브레이션 세트용."""

    def one():
        return Noise(
            rom=[rng.gauss(0.0, scn.rom_sd) for _ in range(scn.n_reps)],
            stability=rng.gauss(0.0, scn.stab_sd),
            pose_conf=rng.gauss(0.0, 0.02),
        )

    return [one() for _ in range(scn.n_sets + 1)]


def _measure(true_rom, bias_per_deg):
    """실제 ROM -> 측정 ROM (깊이에 비례하는 편향). 0~179 로 자른다."""

    return _clip(true_rom * (1.0 + bias_per_deg), 0.0, ar.STANDING_KNEE_DEG - 1.0)


def _make_set(scn, i, target, noise, bias_per_deg=0.0):
    """세트 i 에서 목표가 target 일 때 가상 사용자의 수행 결과 (SetResult)."""

    capacity = scn.capacity(i)

    # ---- 반복별 ROM ----
    scale = scn.rom_scale(i, target) or 1.0
    aim = min(target, capacity) * scale

    knees = []

    for n in noise.rom:
        rom = _measure(aim + n, bias_per_deg)
        knees.append(round(ar.knee_from_rom(rom), 1))

    # ---- 안정성 ----
    stability = scn.stability(i, target)

    if stability is None:
        stability = _model_stability(target, capacity) + noise.stability

    stability = round(_clip(stability, 0.0, 100.0), 1)

    # ---- 포즈 신뢰도 ----
    conf = scn.pose_conf(i, target)

    if conf is None:
        conf = 0.92 + noise.pose_conf

    conf = round(_clip(conf, 0.0, 1.0), 3)

    return ar.SetResult(
        target_rom_used=target,
        rep_min_knee_deg=knees,
        stability_score=stability,
        pose_confidence=conf,
        pain_level=scn.pain(i, target),
        set_index=i,
    )


def _calibration_set(scn, noise, params, bias_per_deg=0.0):
    """캘리브레이션 세트: 편한 범위(calib_comfort)로 수행. 목표는 기본값을 넣는다 (결과에 영향 없음)."""

    knees = [round(ar.knee_from_rom(_measure(scn.calib_comfort + n, bias_per_deg)), 1) for n in noise.rom]

    return ar.SetResult(
        target_rom_used=params["default_target_rom"],
        rep_min_knee_deg=knees,
        stability_score=90.0,
        pose_confidence=0.92,
        pain_level=0,
        set_index=0,
    )


# ======================================================================
# 실행
# ======================================================================

@dataclass
class SimRun:
    """시나리오 1개 × 방식 1개의 실행 결과."""

    scenario: Scenario
    method: str
    calibration: object
    records: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    violations: list = field(default_factory=list)
    log: Optional[object] = None


def run_scenario(scn, method, params=None, seed=DEFAULT_SEED, with_log=False,
                 noise_scale=1.0, bias_per_deg=0.0, n_reps=None):
    """시나리오 하나를 한 방식으로 끝까지 돌린다.

    noise_scale:  흔들림 크기 배율 (rom_sd, stab_sd 에 곱함)
    bias_per_deg: 깊이에 비례하는 측정 편향 (측정 ROM = 실제 ROM × (1 + 편향))
    n_reps:       세트당 반복 수 (None 이면 시나리오 기본값)
    """

    p = params or ar.DEFAULT_PARAMS

    scn = replace(scn, rom_sd=scn.rom_sd * noise_scale, stab_sd=scn.stab_sd * noise_scale,
                  n_reps=n_reps or scn.n_reps)

    rng = random.Random(f"{seed}-{scn.key}")    # 문자열 시드: 실행할 때마다 같은 흔들림
    noise = _draw_noise(scn, rng)

    # ---- 시작 상태 ----
    if scn.calib_comfort is None:
        calibration = ar.default_state("squat", p)
    else:
        calibration = ar.calibrate("squat", [_calibration_set(scn, noise[0], p, bias_per_deg)], p)

    state = calibration.state

    log = None

    if with_log:
        log = ar.SessionLog.start("squat", method, p, session_id=f"sim-{scn.key}-{method}")
        log.add_calibration(calibration)

    run = SimRun(scenario=scn, method=method, calibration=calibration, log=log)

    # ---- 세트 반복 ----
    for i in range(1, scn.n_sets + 1):

        target = state.current_target_rom
        set_result = _make_set(scn, i, target, noise[i], bias_per_deg)

        step = ar.run_set(state, set_result, log=log, method=method, params=p)
        d = step.decision

        run.records.append(dict(
            set=i,
            capacity=scn.capacity(i),
            target=target,
            next_target=d.next_target_rom,
            cap=state.target_cap_rom,
            pain_ceiling=d.reason["pain_ceiling_rom"],
            decision=d.decision,
            delta=d.delta_rom,
            code=d.reason["code"],
            flags=list(d.reason["flags"]),
            achievement=step.evaluation.achievement_rate,
            stability=set_result.stability_score,
            pose_conf=set_result.pose_confidence,
            pain=set_result.pain_level,
        ))

        state = step.state

    run.metrics = compute_metrics(run.records)
    run.violations = find_violations(run.records, p)

    return run


def run_all(scenarios=None, params=None, seed=DEFAULT_SEED, with_log=False, **options):
    """시나리오들 × 두 방식. [(Scenario, {method: SimRun}), ...]"""

    out = []

    for scn in scenarios or SCENARIOS:
        runs = {m: run_scenario(scn, m, params, seed, with_log, **options) for m in METHODS}
        out.append((scn, runs))

    return out


def run_variants(scenarios=None, method=ar.METHOD_FUZZY, seeds=(DEFAULT_SEED,), **options):
    """개선 4가지 조합 × 시나리오 × 시드. {(시나리오 키, 조합 이름): [SimRun, ...]}"""

    out = {}

    for name, toggles in VARIANTS.items():

        p = ar.make_params(**toggles)

        for scn in scenarios or SCENARIOS:
            out[(scn.key, name)] = [run_scenario(scn, method, p, s, **options) for s in seeds]

    return out


# ======================================================================
# 지표
# ======================================================================

def compute_metrics(records):
    """적응 정도와 진동 정도.

    final_target:  마지막 세트 뒤 목표
    mean_gap:      세트마다 (능력 - 목표) 의 평균. 클수록 목표가 능력보다 많이 낮았음
    reach_set:     목표가 능력 ±5 안에 처음 들어온 세트 (없으면 None)
    over_sets:     목표가 능력보다 컸던 세트 수 (과한 목표)
    changes:       목표가 바뀐 횟수
    reversals:     증가 <-> 감소 방향이 뒤집힌 횟수 (진동)
    regress:       감소 결정 수 (정상 시나리오에서는 불필요한 감소)
    pain_reports:  통증(1·2)이 보고된 세트 수
    """

    gaps = [r["capacity"] - r["target"] for r in records]

    reach = next((r["set"] for r in records if abs(r["capacity"] - r["target"]) <= 5.0), None)

    deltas = [r["delta"] for r in records if abs(r["delta"]) > EPS]

    reversals = sum(1 for a, b in zip(deltas, deltas[1:]) if (a > 0) != (b > 0))

    return dict(
        final_target=records[-1]["next_target"],
        mean_gap=sum(gaps) / len(gaps),
        reach_set=reach,
        over_sets=sum(1 for g in gaps if g < -0.5),
        changes=len(deltas),
        reversals=reversals,
        regress=sum(1 for r in records if r["decision"] == ar.REGRESS),
        pain_reports=sum(1 for r in records if r["pain"] in (ar.PAIN_DISCOMFORT, ar.PAIN_STOP)),
        stops=sum(1 for r in records if r["decision"] == ar.STOP),
        excluded=sum(1 for r in records if r["decision"] == ar.EXCLUDED),
        late_calibrated=any(ar.FLAG_LATE_CALIBRATED in r["flags"] for r in records),
    )


def find_violations(records, params):
    """안전 규칙 위반 목록. 모두 0건이어야 한다."""

    out = []

    for r in records:

        if r["next_target"] > r["cap"] + EPS:
            out.append((r["set"], "개인 상한 초과"))

        if r["pain_ceiling"] is not None and r["next_target"] > r["pain_ceiling"] + EPS:
            out.append((r["set"], "통증 상한 초과"))

        if r["pain"] in (ar.PAIN_DISCOMFORT, ar.PAIN_STOP) and r["delta"] > EPS:
            out.append((r["set"], "통증 보고 세트에서 증가"))

        if r["decision"] == ar.EXCLUDED and abs(r["delta"]) > EPS:
            out.append((r["set"], "excluded 세트에서 목표 변경"))

    return out


# ======================================================================
# 출력: 표
# ======================================================================

def format_table(results):
    """콘솔·보고서용 표 (마크다운 형식)."""

    lines = [
        "| 시나리오 | 방식 | 최종 목표 | 평균 능력차 | 도달 세트 | 과한 목표 | 변경 | 방향 전환 | 위반 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for scn, runs in results:

        for m in METHODS:

            k = runs[m].metrics

            lines.append(
                f"| {scn.title} | {m} | {k['final_target']:.1f} | {k['mean_gap']:.1f} | "
                f"{k['reach_set'] if k['reach_set'] is not None else '-'} | {k['over_sets']} | "
                f"{k['changes']} | {k['reversals']} | {len(runs[m].violations)} |"
            )

    return "\n".join(lines)


def _mean(values):
    return statistics.fmean(values) if values else float("nan")


def format_compare(variant_runs, scenarios=None):
    """개선 조합 비교표 (시드 평균). 위반은 합계."""

    lines = [
        "| 시나리오 | 조합 | 최종 목표 | 평균 능력차 | 과한 목표 | 방향 전환 | 감소 | 통증 보고 | 위반 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for scn in scenarios or SCENARIOS:

        for name in VARIANTS:

            runs = variant_runs[(scn.key, name)]
            k = [r.metrics for r in runs]

            lines.append(
                f"| {scn.title} | {name} | {_mean([x['final_target'] for x in k]):.1f} | "
                f"{_mean([x['mean_gap'] for x in k]):.1f} | {_mean([x['over_sets'] for x in k]):.1f} | "
                f"{_mean([x['reversals'] for x in k]):.1f} | {_mean([x['regress'] for x in k]):.1f} | "
                f"{_mean([x['pain_reports'] for x in k]):.1f} | {sum(len(r.violations) for r in runs)} |"
            )

    return "\n".join(lines)


def format_normal_regress(variant_runs, scenarios=None):
    """정상 시나리오의 불필요한 감소 (시드 평균 합)."""

    keys = [s.key for s in scenarios or SCENARIOS if s.key in NORMAL_KEYS]

    parts = []

    for name in VARIANTS:
        total = sum(_mean([r.metrics["regress"] for r in variant_runs[(k, name)]]) for k in keys)
        parts.append(f"{name} {total:.1f}")

    return f"정상 시나리오({', '.join(keys)})의 감소 결정 수 (시드 평균 합): " + " / ".join(parts)


# ======================================================================
# 출력: 그래프 (matplotlib 은 여기서만 사용)
# ======================================================================

def _setup_font(plt):
    """한글 글꼴(맑은 고딕)이 있으면 쓰고, 없으면 영어 라벨을 쓴다. 반환: 한글 사용 여부."""

    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}

    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if name in names:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True

    return False


def plot_results(results, out_dir):
    """시나리오마다 PNG 1장: 실제 능력, 규칙 기반 목표, 퍼지 목표, 통증·excluded 표시."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    korean = _setup_font(plt)

    label = (dict(capacity="실제 능력", rule="규칙 기반 목표", fuzzy="퍼지 목표", ceiling="통증 상한 (퍼지)",
                  pain="통증·불편", excluded="평가 제외", x="세트", y="ROM (도)")
             if korean else
             dict(capacity="capacity", rule="rule target", fuzzy="fuzzy target", ceiling="pain ceiling (fuzzy)",
                  pain="pain", excluded="excluded", x="set", y="ROM (deg)"))

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    for scn, runs in results:

        fig, ax = plt.subplots(figsize=(9, 4.5))

        rec = runs[ar.METHOD_FUZZY].records
        sets = [r["set"] for r in rec]

        ax.plot(sets, [r["capacity"] for r in rec], "--", color="gray", label=label["capacity"])

        for m, color in ((ar.METHOD_RULE, "tab:orange"), (ar.METHOD_FUZZY, "tab:blue")):
            r = runs[m].records
            ax.step([x["set"] for x in r], [x["target"] for x in r], where="post",
                    color=color, label=label[m])

        # 통증 상한 (퍼지 실행 기준, 정해진 뒤부터)
        ceil = [(x["set"], x["pain_ceiling"]) for x in rec if x["pain_ceiling"] is not None]

        if ceil:
            ax.step([c[0] for c in ceil], [c[1] for c in ceil], where="post",
                    color="red", linestyle=":", label=label["ceiling"])

        # 통증·평가 제외 세트 표시 (퍼지 실행 기준, 그래프 아래쪽)
        lo = min(min(x["target"] for x in rec), min(x["capacity"] for x in rec)) - 5

        pain_sets = [x["set"] for x in rec if x["pain"]]
        excl_sets = [x["set"] for x in rec if x["decision"] == ar.EXCLUDED]

        if pain_sets:
            ax.scatter(pain_sets, [lo] * len(pain_sets), marker="x", color="red", label=label["pain"])

        if excl_sets:
            ax.scatter(excl_sets, [lo] * len(excl_sets), marker="o", color="gray", label=label["excluded"])

        ax.set_title(scn.title if korean else scn.key)
        ax.set_xlabel(label["x"])
        ax.set_ylabel(label["y"])
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)

        fig.tight_layout()

        path = os.path.join(out_dir, f"{scn.key}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)

        paths.append(path)

    return paths


def save_logs(results, out_dir):
    """세션 로그 JSON 저장 (학습 데이터 모양 확인용)."""

    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    paths = []

    for scn, runs in results:
        for m in METHODS:
            path = os.path.join(log_dir, f"{scn.key}_{m}.json")
            runs[m].log.save(path)
            paths.append(path)

    return paths


# ======================================================================
# 실행 진입점
# ======================================================================

def main():

    ap = argparse.ArgumentParser(description="개인화 엔진 가상 사용자 시뮬레이션")
    ap.add_argument("--scenario", action="append", choices=list(SCENARIO_BY_KEY),
                    help="실행할 시나리오 (여러 번 지정 가능). 없으면 전체")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--plot", action="store_true", help="시나리오별 그래프 PNG 저장 (matplotlib 필요)")
    ap.add_argument("--save-logs", action="store_true", help="세션 로그 JSON 저장")
    ap.add_argument("--out", default=DEFAULT_OUT, help="그래프·로그 저장 폴더")
    ap.add_argument("--compare", action="store_true", help="개선 4가지 조합 비교 (--seeds 개 시드 평균)")
    ap.add_argument("--seeds", type=int, default=1, help="--compare 에서 쓸 시드 개수 (seed, seed+1, ...)")
    ap.add_argument("--method", choices=list(METHODS), default=ar.METHOD_FUZZY, help="--compare 에서 쓸 방식")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="흔들림 크기 배율")
    ap.add_argument("--bias-per-deg", type=float, default=0.0,
                    help="깊이에 비례하는 측정 편향. 예: -0.05 = 깊을수록 5%% 얕게 측정")
    ap.add_argument("--reps", type=int, default=None, help="세트당 반복 수")
    a = ap.parse_args()

    scenarios = [SCENARIO_BY_KEY[k] for k in a.scenario] if a.scenario else SCENARIOS
    options = dict(noise_scale=a.noise_scale, bias_per_deg=a.bias_per_deg, n_reps=a.reps)

    print("※ 알고리즘 동작 확인용 시뮬레이션이며, 실제 부상 예방 효과를 검증하는 것이 아닙니다.")
    print("※ 통증(2)으로 중단한 뒤에도 다음 세트로 계속 진행하는 것은 시뮬레이션의 가정입니다.\n")

    # ---- 개선 조합 비교 ----
    if a.compare:

        seeds = [a.seed + i for i in range(a.seeds)]
        variant_runs = run_variants(scenarios, a.method, seeds, **options)

        print(f"방식: {a.method} / 시드 {len(seeds)}개 / 흔들림 x{a.noise_scale} / "
              f"측정 편향 {a.bias_per_deg:+.3f} / 반복 수 {a.reps or '기본'}\n")
        print(format_compare(variant_runs, scenarios))
        print()
        print(format_normal_regress(variant_runs, scenarios))

        total = sum(len(r.violations) for runs in variant_runs.values() for r in runs)
        print(f"안전 규칙 위반 {total}건")

        if total:
            raise SystemExit(1)

        return

    # ---- 기본: 현재 설정으로 두 방식 ----
    results = run_all(scenarios, seed=a.seed, with_log=a.save_logs, **options)

    print(format_table(results))

    # ---- 위반 ----
    violations = [(scn.key, m, v) for scn, runs in results for m in METHODS for v in runs[m].violations]

    print()

    if violations:
        print(f"안전 규칙 위반 {len(violations)}건:")
        for key, m, (s, what) in violations:
            print(f"  {key} / {m} / {s}세트: {what}")
    else:
        print("안전 규칙 위반 0건")

    # ---- 파일 출력 ----
    if a.plot:
        for path in plot_results(results, a.out):
            print("그래프:", path)

    if a.save_logs:
        for path in save_logs(results, a.out):
            print("로그:", path)

    if violations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

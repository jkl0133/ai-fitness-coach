"""test_stability.py
stability.py 검증 테스트. 실행: python test_stability.py   (pytest 없이도 동작)

핵심 검증 항목
  - 점수 범위·의미: 0~100, 높을수록 안정, 계산 불가는 null (연동 노트 #4)
  - 정상 세트는 개인화 모듈의 '안정성 높음'(85 이상), 굿모닝 스쿼트 세트는 즉시 감소 기준(30) 미만
  - 세트 떨림은 세트마다 따로 계산된다 (세션 전체 값 하나가 아님)
  - 개인 기준은 엄격해지는 쪽만: 협응 허용 오차 <= 15°, 재현성 한계 <= 8°
  - 나쁜 자세(협응 이탈) 회차는 개인 기준 학습에 쓰지 않는다
  - 출력이 개인화 모듈 어댑터 형식(set_summary[].stability_score)과 맞는다
"""
import numpy as np

import stability as st
import pose_utils as pu


# ---------------- 가짜 데이터 ----------------
def normal_hip(k):
    return st.POP_SLOPE * k + st.POP_INTERCEPT


def goodmorning_hip(k):            # 무릎은 덜 굽히는데 고관절이 크게 접힘 (무릎 110°일 때 고관절 약 57°)
    return normal_hip(k) - 0.8 * (175 - k)


def make_frames(depths, hip_fns, noise=1.0, wobble=(), seed=0):
    """회차별 깊이·고관절 함수 -> 프레임별 (knee, hip). wobble 에 든 회차(0부터)는 진동을 더한다."""
    rng = np.random.default_rng(seed)
    knee, hip = [], []
    for i, (d, fn) in enumerate(zip(depths, hip_fns)):
        k = np.r_[np.full(15, 175.0), 175 - (175 - d) * np.sin(np.linspace(0, np.pi, 60))]
        if i in wobble:
            k = k + 4 * np.sin(np.linspace(0, 16 * np.pi, len(k))) * (k < 150)
        knee.append(k)
        hip.append(fn(k))
    knee = np.concatenate(knee + [np.full(15, 175.0)])
    hip = np.concatenate(hip + [np.full(15, normal_hip(175.0))])
    return knee + rng.normal(0, 0.3, len(knee)), hip + rng.normal(0, noise, len(hip))


def make_summary(knee, reps_per_set=5, tremor=(), conf=0.9):
    """프레임별 무릎각 -> step5 형식 세트 요약 (회차 번호는 RepCounter 와 같게)."""
    rc = pu.RepCounter()
    reps = [r for r in (rc.update(k) for k in knee) if r]
    sets, events = [], []
    for i in range(0, len(reps), reps_per_set):
        si = i // reps_per_set + 1
        ch = reps[i:i + reps_per_set]
        sets.append(dict(set=si, reps=len(ch), pose_confidence=conf, stability_score=90.0,
                         reps_detail=[dict(rep=r["rep"], min_knee=r["min_knee"]) for r in ch]))
        events += [dict(set=si, rep=r["rep"], type="tremor", joint="knee") for r in ch if r["rep"] in tremor]
    return dict(session_id="t", exercise="squat", set_summary=sets, events=events)


def run(depths, fns, profile=None, **kw):
    knee, hip = make_frames(depths, fns, **{k: v for k, v in kw.items() if k in ("noise", "wobble", "seed")})
    s = make_summary(knee, **{k: v for k, v in kw.items() if k in ("tremor", "conf", "reps_per_set")})
    return st.process_session(s, profile or st.new_profile(), knee, hip)


N = [normal_hip] * 5
G = [goodmorning_hip] * 5


# ---------------- 테스트 ----------------
def test_normal_set_scores_high():
    out, _ = run([110] * 5, N)
    s = out["set_summary"][0]
    assert s["stability_score"] >= 85, s
    assert s["stability_detail"]["coordination_reps"] == []


def test_goodmorning_set_below_severe_threshold():
    out, _ = run([110] * 5, G)
    s = out["set_summary"][0]
    assert len(s["stability_detail"]["coordination_reps"]) == 5
    assert s["stability_score"] < 30, s                     # 개인화 severe_stability = 30


def test_all_reps_tremor_is_mid_not_severe():
    out, _ = run([110] * 5, N, tremor=(1, 2, 3, 4, 5))
    assert 30 <= out["set_summary"][0]["stability_score"] < 85


def test_score_range_and_monotonic():
    scores = []
    for k in range(6):                                     # 협응 이탈 회차 수 0~5
        out, _ = run([110] * 5, [goodmorning_hip] * k + [normal_hip] * (5 - k))
        scores.append(out["set_summary"][0]["stability_score"])
    assert all(0 <= x <= 100 for x in scores)
    assert scores == sorted(scores, reverse=True), scores   # 이탈 회차가 많을수록 낮음


def test_null_when_not_computable():
    knee, hip = make_frames([110] * 5, N)
    s = make_summary(knee)
    s["set_summary"].append(dict(set=2, reps=0, pose_confidence=None, stability_score=100.0, reps_detail=[]))
    s["set_summary"][0]["pose_confidence"] = None
    out, _ = st.process_session(s, st.new_profile(), knee, hip)
    assert [x["stability_score"] for x in out["set_summary"]] == [None, None]
    assert out["set_summary"][1]["stability_score_step5"] == 100.0       # 원래 값은 남김


def test_jitter_is_per_set():
    out, _ = run([110] * 10, [normal_hip] * 10, wobble=range(5, 10))     # 2세트만 진동
    j1, j2 = (x["stability_detail"]["jitter_deg"] for x in out["set_summary"])
    assert j2 > j1 * 2, (j1, j2)


def test_works_without_angles():
    knee, _ = make_frames([110] * 5, N)
    s = make_summary(knee, tremor=(1,))
    out, prof = st.process_session(s, st.new_profile())
    d = out["set_summary"][0]["stability_detail"]
    assert d["coordination_checked_reps"] == 0 and d["penalties"]["coordination"] is None
    assert out["set_summary"][0]["stability_score"] == 92.0             # 5회 중 1회 흔들림 -> 100 - 8
    assert prof["coordination"]["source"] == "population"


def test_coordination_model_personalizes_and_tightens():
    prof = st.new_profile()
    for i in range(3):
        _, prof = run([105] * 10, [normal_hip] * 10, profile=prof, noise=0.8, seed=i)
    c = prof["coordination"]
    assert c["source"] == "personal" and abs(c["slope"] - st.POP_SLOPE) < 0.05
    assert st.TOL_FLOOR <= c["tol"] < st.POP_TOL                        # 일정한 사람 -> 더 엄격


def test_coordination_never_looser_than_population():
    prof = st.new_profile()
    for i in range(3):
        _, prof = run([105] * 10, [normal_hip] * 10, profile=prof, noise=12.0, seed=i)   # 잡음이 아주 큼
    assert prof["coordination"]["tol"] <= st.POP_TOL


def test_bad_reps_not_learned():
    _, prof = run([105] * 5, G)
    assert prof["coordination"]["n_frames"] == 0                        # 전부 협응 이탈 -> 학습 안 함
    assert prof["coordination"]["slope"] == st.POP_SLOPE


def test_tremor_reps_not_learned():
    _, prof = run([105] * 5, N, tremor=(1, 2, 3, 4, 5))
    assert prof["coordination"]["n_frames"] == 0                        # 전부 흔들림 -> 학습 안 함
    _, prof = run([105] * 5, N, tremor=(1, 2))
    _, prof2 = run([105] * 5, N)
    assert 0 < prof["coordination"]["n_frames"] < prof2["coordination"]["n_frames"]   # 흔들린 2회는 빠짐


def test_implausible_fit_rejected():
    fit = dict(slope=0.1, intercept=150, sigma=1.0, n_frames=500)
    m = st.blend_coordination(fit, st.population_model())
    assert m["slope"] == st.POP_SLOPE and m["rejected_fit"] is True


def test_depth_limit_never_looser_than_default():
    assert st.depth_std_limit([1, 1.2]) == st.DEFAULT_DEPTH_STD_LIMIT
    assert st.depth_std_limit([20, 25, 30]) == st.DEFAULT_DEPTH_STD_LIMIT
    assert st.depth_std_limit([1.0, 1.1, 0.9, 1.0]) == st.DEPTH_STD_FLOOR


def test_personal_depth_limit_catches_inconsistency():
    prof = st.new_profile()
    for i in range(3):                                                  # 평소엔 매우 일정하게 앉는 사람
        _, prof = run([110, 111, 110, 109, 110], N, profile=prof, seed=i)
    out, _ = run([100, 108, 116, 104, 120], N, profile=prof, seed=9)    # 오늘은 깊이가 들쭉날쭉 (표준편차 약 8°)
    d = out["set_summary"][0]["stability_detail"]
    assert d["depth_std_limit"] < st.DEFAULT_DEPTH_STD_LIMIT
    assert d["penalties"]["depth"] > 0
    out2, _ = run([100, 108, 116, 104, 120], N, seed=9)                 # 기록이 없는 사람은 기본 한계 -> 감점 거의 없음
    assert out2["set_summary"][0]["stability_detail"]["penalties"]["depth"] < d["penalties"]["depth"]


def test_output_matches_personalization_adapter_shape():
    out, _ = run([110] * 10, [normal_hip] * 10)
    for s in out["set_summary"]:
        assert {"set", "reps", "pose_confidence", "reps_detail", "stability_score"} <= set(s)
        assert isinstance(s["stability_score"], float)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("통과:", t.__name__)
    print(f"\n{len(tests)}개 테스트 모두 통과")

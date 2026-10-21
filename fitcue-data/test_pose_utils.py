"""test_pose_utils.py
pose_utils.py 의 계산이 맞는지 확인하는 테스트. 앱으로 이식한 코드도 같은 입력에 같은 값이 나와야 한다.
실행: python test_pose_utils.py   (pytest 없이도 동작)
"""
import numpy as np

import pose_utils as pu


def close(a, b, tol=0.01):
    return abs(a - b) <= tol


def test_calculate_angle():
    assert close(pu.calculate_angle((0, -1), (0, 0), (0, 1)), 180)      # 일직선
    assert close(pu.calculate_angle((1, 0), (0, 0), (0, 1)), 90)        # 직각
    assert close(pu.calculate_angle((1, 0), (0, 0), (1, 1)), 45)
    assert np.isnan(pu.calculate_angle((0, 0), (0, 0), (1, 1)))         # 길이 0


def test_angle_from_vertical():
    assert close(pu.angle_from_vertical((0, -5), (0, 0)), 0)            # 곧게 섬
    assert close(pu.angle_from_vertical((5, 0), (0, 0)), 90)            # 수평
    assert close(pu.angle_from_vertical((1, -1), (0, 0)), 45)           # 45도 기울어짐
    assert close(pu.angle_from_vertical((-1, -1), (0, 0)), 45)          # 방향 구분 없음


def test_pick_side():
    vis = [0.0] * 33
    for k in ("shoulder", "hip", "knee", "ankle"):
        vis[pu.LANDMARKS["right"][k]] = 0.9
        vis[pu.LANDMARKS["left"][k]] = 0.1
    assert pu.pick_side(vis) == "right"


def test_compute_angles_and_visibility():
    pts = dict(shoulder=(0, -3), hip=(0, -2), knee=(0, -1), ankle=(0, 0), toe=(1, 0))
    vis = {k: 0.9 for k in pts}
    a = pu.compute_angles(pts, vis)
    assert close(a["knee"], 180) and close(a["hip"], 180)
    assert close(a["trunk"], 0) and close(a["ankle"], 90)

    vis["ankle"] = 0.2                           # 발목이 안 보이면
    a = pu.compute_angles(pts, vis)
    assert np.isnan(a["knee"]) and np.isnan(a["ankle"])   # 발목이 필요한 각도는 nan
    assert not np.isnan(a["hip"]) and not np.isnan(a["trunk"])  # 나머지는 계산됨


def test_rep_counter():
    f = np.arange(600)
    knee = 125 + 55 * np.cos(2 * np.pi * f / 200)        # 약 70°~180°, 200프레임마다 1회
    rc = pu.RepCounter()
    reps = [r for r in (rc.update(k) for k in knee) if r]
    assert len(reps) == 2 or len(reps) == 3, len(reps)    # 마지막 구간은 덜 올라올 수 있음
    assert all(65 < r["min_knee"] < 80 for r in reps)


def test_rep_counter_ignores_nan():
    rc = pu.RepCounter()
    seq = [175] * 5 + [float("nan")] * 3 + [100] * 6 + [float("nan")] + [175] * 8
    reps = [r for r in (rc.update(k) for k in seq) if r]
    assert len(reps) == 1 and reps[0]["min_knee"] <= 105


def test_vectors_file():
    """test_vectors.json(이식 검증용 기준 값)이 현재 pose_utils 결과와 일치하는지 확인"""
    import json
    import os
    if not os.path.exists("test_vectors.json"):
        print("  (test_vectors.json 없음 - gen_test_vectors.py 실행 후 확인)")
        return
    tv = json.load(open("test_vectors.json", encoding="utf-8"))
    for c in tv["angle_cases"]:
        pts = {k: np.array(v, dtype=float) for k, v in c["points"].items()}
        got = pu.compute_angles(pts, c["visibility"])
        for name, exp in c["expected"].items():
            if exp is None:
                assert np.isnan(got[name]), (c["name"], name)
            else:
                assert abs(got[name] - exp) <= 0.05, (c["name"], name, got[name], exp)
    for c in tv["side_cases"]:
        assert pu.pick_side(c["visibility_by_index"]) == c["expected"], c["name"]
    for c in tv["rep_counter_cases"]:
        rc = pu.RepCounter(**c["params"])
        reps = [r for r in (rc.update(float("nan") if v is None else float(v)) for v in c["knee_sequence"]) if r]
        assert len(reps) == len(c["expected_reps"]), c["name"]
        for r, e in zip(reps, c["expected_reps"]):
            assert (r["rep"], r["start_frame"], r["end_frame"], r["min_frame"]) == \
                   (e["rep"], e["start_frame"], e["end_frame"], e["min_frame"])
            assert abs(r["min_knee"] - e["min_knee"]) <= 0.05


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("통과:", t.__name__)
    print(f"\n{len(tests)}개 테스트 모두 통과")
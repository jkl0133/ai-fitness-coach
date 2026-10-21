"""gen_test_vectors.py
pose_utils.py 의 실제 계산 결과로 test_vectors.json 을 만든다.
다른 언어(Kotlin/Swift/Dart/JS)로 옮긴 코드가 같은 입력에서 같은 결과(허용 오차 0.05도)를 내는지 비교하는 기준 값이다.
기준값(pose_utils.py)을 바꾸면 이 스크립트를 다시 실행해 JSON을 갱신할 것.
실행: python gen_test_vectors.py
"""
import json
import math

import numpy as np

import pose_utils as pu


def clean(x):
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 2)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def angle_case(name, points, vis):
    pts = {k: np.array(v, dtype=float) for k, v in points.items()}
    return dict(name=name, points=points, visibility=vis, expected=clean(pu.compute_angles(pts, vis)))


# --- 1) 각도 계산 ---
standing = dict(shoulder=[100, 100], hip=[100, 200], knee=[100, 300], ankle=[100, 400], toe=[160, 400])
bottom = dict(shoulder=[130, 150], hip=[100, 300], knee=[200, 300], ankle=[200, 400], toe=[260, 400])
vis_ok = dict(shoulder=0.9, hip=0.9, knee=0.9, ankle=0.9, toe=0.9)
vis_low_ankle = dict(vis_ok, ankle=0.3)
angle_cases = [
    angle_case("서 있는 자세(곧게)", standing, vis_ok),
    angle_case("스쿼트 바닥(허벅지 수평, 정강이 수직)", bottom, vis_ok),
    angle_case("발목 가시성 낮음 -> 발목이 필요한 각도는 null", bottom, vis_low_ankle),
]

# --- 2) 좌우 선택 ---
def vis_list(right_v, left_v):
    v = [0.0] * 33
    for k in ("shoulder", "hip", "knee", "ankle"):
        v[pu.LANDMARKS["right"][k]] = right_v
        v[pu.LANDMARKS["left"][k]] = left_v
    return v

side_cases = [
    dict(name="오른쪽이 더 잘 보임", visibility_by_index=vis_list(0.9, 0.1), expected=pu.pick_side(vis_list(0.9, 0.1))),
    dict(name="왼쪽이 더 잘 보임", visibility_by_index=vis_list(0.2, 0.8), expected=pu.pick_side(vis_list(0.2, 0.8))),
    dict(name="동점이면 left", visibility_by_index=vis_list(0.5, 0.5), expected=pu.pick_side(vis_list(0.5, 0.5))),
]

# --- 3) 반복 감지 (결정적 시퀀스, 결측 포함) ---
down = [175, 172, 160, 140, 120, 100, 90, 88, 92, 110, 135, 160, 172, 176]
seq = [176] * 6 + down[1:] + [None, None] + [176] * 3 + [150, 120, 95, 85, 90, 120, 150, 165, 175, 176, 176]
rc = pu.RepCounter()
reps = []
for v in seq:
    r = rc.update(float("nan") if v is None else float(v))
    if r:
        reps.append(r)
rep_case = dict(name="2회 스쿼트 (결측 2프레임 포함)", knee_sequence=seq, expected_reps=reps,
                params=dict(down_th=pu.DOWN_TH, up_th=pu.UP_TH, window=pu.SMOOTH_WINDOW))

out = dict(
    note="허용 오차: 각도 0.05도. null 은 계산 불가(NaN). 좌표는 픽셀(x,y), y는 아래로 증가.",
    angle_cases=angle_cases, side_cases=side_cases, rep_counter_cases=[rep_case],
)
with open("test_vectors.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("저장: test_vectors.json")
for c in angle_cases:
    print(c["name"], "->", c["expected"])
print("반복:", len(reps), reps)
"""step3_analyze.py
angles.csv -> (1) 각도 그래프 저장  (2) 반복 횟수 카운트  (3) 회차별 ROM 표(rep_summary.csv)
실행: python step3_analyze.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 창 없이 파일로 저장
import matplotlib.pyplot as plt

import pose_utils as pu   # 반복 감지 기준값은 pose_utils 한 곳에서만 관리한다 (step4·step5와 항상 같은 값)

CSV = "angles.csv"
FPS = 30            # 영상 fps (모르면 30으로 두면 됨. 초 단위 값만 영향)
DOWN_TH = pu.DOWN_TH   # 무릎 내각이 이 값보다 작으면 '내려간 상태' (값은 pose_utils.py 에서 바꾼다)
UP_TH = pu.UP_TH       # 무릎 내각이 이 값보다 크면 '선 상태' (히스테리시스)
SMOOTH = pu.SMOOTH_WINDOW  # 이동 중앙값 윈도우(프레임)

df = pd.read_csv(CSV)
t = df["frame"] / FPS

# 결측(NaN)은 보간 후 평활화
cols = ["knee", "hip", "trunk", "ankle"]
sm = df[cols].interpolate(limit_direction="both").rolling(SMOOTH, center=True, min_periods=1).median()

# ---------- 1) 그래프 ----------
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
axes[0].plot(t, sm["knee"], label="Knee", color="green")
axes[0].plot(t, sm["hip"], label="Hip", color="goldenrod")
axes[0].plot(t, sm["ankle"], label="Ankle", color="orange")
axes[0].axhline(DOWN_TH, ls="--", c="gray", lw=0.8)
axes[0].axhline(UP_TH, ls="--", c="gray", lw=0.8)
axes[0].set_ylabel("Angle (deg)")
axes[0].legend(loc="upper right")
axes[0].set_title("Joint angles (squat, side view)")
axes[1].plot(t, sm["trunk"], label="Trunk tilt", color="magenta")
axes[1].set_ylabel("Tilt from vertical (deg)")
axes[1].set_xlabel("Time (s)")
axes[1].legend(loc="upper right")

# ---------- 2) 반복 카운트 (상태 머신) ----------
knee = sm["knee"].to_numpy()
reps, state, start = [], "up", 0
for i, k in enumerate(knee):
    if state == "up" and k < DOWN_TH:
        state, start = "down", i
    elif state == "down" and k > UP_TH:
        seg = slice(start, i + 1)
        j = start + int(np.argmin(knee[seg]))   # 가장 깊이 내려간 프레임
        reps.append(dict(
            rep=len(reps) + 1,
            start_s=round(start / FPS, 2),
            end_s=round(i / FPS, 2),
            duration_s=round((i - start) / FPS, 2),
            min_knee=round(float(knee[j]), 1),
            hip_at_bottom=round(float(sm["hip"].iloc[j]), 1),
            trunk_at_bottom=round(float(sm["trunk"].iloc[j]), 1),
            max_trunk=round(float(sm["trunk"].iloc[seg].max()), 1),
            ankle_at_bottom=round(float(sm["ankle"].iloc[j]), 1),
        ))
        for ax in axes:
            ax.axvspan(start / FPS, i / FPS, color="blue", alpha=0.07)
        state = "up"

plt.tight_layout()
plt.savefig("angles_plot.png", dpi=150)

# ---------- 3) 결과 출력/저장 ----------
summary = pd.DataFrame(reps)
print(f"반복 횟수: {len(summary)}회")
if len(summary):
    print(summary.to_string(index=False))
    print(f"\n평균 최소 무릎각: {summary['min_knee'].mean():.1f}°  "
          f"(표준편차 {summary['min_knee'].std():.1f})")
    summary.to_csv("rep_summary.csv", index=False)
print("저장: angles_plot.png, rep_summary.csv")
print("※ 마지막에 덜 올라온 동작은 카운트되지 않음. DOWN_TH/UP_TH로 조절하세요.")
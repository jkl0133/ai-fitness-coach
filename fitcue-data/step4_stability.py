"""step4_stability.py
조건별 angles CSV(조명/거리/각도 등)를 비교해 안정성 표를 만든다.

사용법
1) 조건마다 영상을 찍고 step2_angle.py 를 돌려 나온 angles.csv 이름을 바꿔
   stability/ 폴더에 넣는다.   예) stability/bright_2m_side.csv, stability/dark_2m_side.csv
2) python step4_stability.py

지표
- missing_%      : 무릎 각도가 비어 있는(랜드마크 미검출/가시성 낮음) 프레임 비율  -> 낮을수록 좋음
- jitter_deg     : 원신호와 평활 신호의 차이 표준편차(프레임 간 떨림)            -> 낮을수록 좋음
- reps           : 감지된 반복 횟수 (모든 조건에서 같은 횟수를 찍었다면 같아야 함)
- min_knee_mean  : 회차별 최소 무릎각 평균
- min_knee_std   : 회차별 최소 무릎각 표준편차(같은 동작의 재현성)             -> 낮을수록 좋음
"""
import glob
import os
import numpy as np
import pandas as pd

FOLDER = "stability"
DOWN_TH, UP_TH, SMOOTH = 130, 160, 5


def count_reps(knee):
    mins, state, start = [], "up", 0
    for i, k in enumerate(knee):
        if state == "up" and k < DOWN_TH:
            state, start = "down", i
        elif state == "down" and k > UP_TH:
            mins.append(float(np.min(knee[start:i + 1])))
            state = "up"
    return mins


rows = []
files = sorted(glob.glob(os.path.join(FOLDER, "*.csv")))
if not files and os.path.exists("angles.csv"):
    files = ["angles.csv"]

for path in files:
    name = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_csv(path)
    raw = df["knee"]
    missing = raw.isna().mean() * 100

    filled = raw.interpolate(limit_direction="both")
    smooth = filled.rolling(SMOOTH, center=True, min_periods=1).median()
    jitter = float((filled - smooth).std())

    mins = count_reps(smooth.to_numpy())
    rows.append(dict(
        condition=name,
        frames=len(df),
        missing_pct=round(missing, 1),
        jitter_deg=round(jitter, 2),
        reps=len(mins),
        min_knee_mean=round(float(np.mean(mins)), 1) if mins else np.nan,
        min_knee_std=round(float(np.std(mins, ddof=1)), 2) if len(mins) > 1 else np.nan,
    ))

if not rows:
    raise SystemExit(f"'{FOLDER}/' 폴더에 CSV가 없습니다.")

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("stability_summary.csv", index=False, encoding="utf-8-sig")
print("\n저장: stability_summary.csv (엑셀에서 바로 열림)")
print("해석: missing_pct·jitter_deg·min_knee_std 가 낮고 reps 가 실제 횟수와 같은 조건이 안정적.")
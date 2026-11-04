"""step4_stability.py
조건별 angles CSV(조명/거리/각도 등)를 비교해 안정성 표를 만든다.

사용법
1) 조건마다 영상을 찍고 step2_angle.py 를 돌려 나온 angles.csv 이름을 바꿔
   stability/ 폴더에 넣는다.   예) stability/bright_2m_side.csv, stability/dark_2m_side.csv
2) python step4_stability.py

지표
- missing_pct    : 영상 전체에서 무릎 각도가 비어 있는(랜드마크 미검출/가시성 낮음) 프레임 비율 -> 낮을수록 좋음
- missing_active_pct : 운동 구간(첫 반복 시작 ~ 마지막 반복 끝)만으로 잰 결측률. 영상 앞뒤 준비·정리 시간의
                       영향이 없어서 조건(조명·거리·각도) 비교에는 이 값을 우선 본다. 반복이 없으면 빈칸
- jitter_deg     : 원신호와 평활 신호의 차이 표준편차(프레임 간 떨림)            -> 낮을수록 좋음
- reps           : 감지된 반복 횟수 (모든 조건에서 같은 횟수를 찍었다면 같아야 함)
- min_knee_mean  : 회차별 최소 무릎각 평균
- min_knee_std   : 회차별 최소 무릎각 표준편차(같은 동작의 재현성)             -> 낮을수록 좋음
"""
import glob
import os
import numpy as np
import pandas as pd

import pose_utils as pu   # 반복 감지 기준값은 pose_utils 한 곳에서만 관리한다 (step3·step5와 항상 같은 값)

FOLDER = "stability"
DOWN_TH, UP_TH, SMOOTH = pu.DOWN_TH, pu.UP_TH, pu.SMOOTH_WINDOW   # 값은 pose_utils.py 에서 바꾼다


def count_reps(knee):
    """반복별 최저각 목록과 운동 구간(첫 반복 시작 ~ 마지막 반복 끝 프레임 번호)을 돌려준다."""
    mins, state, start = [], "up", 0
    first_start, last_end = None, None
    for i, k in enumerate(knee):
        if state == "up" and k < DOWN_TH:
            state, start = "down", i
            if first_start is None:
                first_start = i
        elif state == "down" and k > UP_TH:
            mins.append(float(np.min(knee[start:i + 1])))
            state = "up"
            last_end = i
    active = (first_start, last_end) if mins else None
    return mins, active


rows = []
files = sorted(glob.glob(os.path.join(FOLDER, "*.csv")))
if not files and os.path.exists("angles.csv"):   # stability 폴더가 비어 있으면 angles.csv 하나만 분석
    files = ["angles.csv"]

for path in files:
    name = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_csv(path)
    raw = df["knee"]
    missing = raw.isna().mean() * 100

    filled = raw.interpolate(limit_direction="both")
    smooth = filled.rolling(SMOOTH, center=True, min_periods=1).median()
    jitter = float((filled - smooth).std())

    mins, active = count_reps(smooth.to_numpy())
    # 운동 구간(첫 반복 시작 ~ 마지막 반복 끝)만으로 잰 결측률: 영상 앞뒤의 준비·정리 시간을 빼고 비교하기 위함
    missing_active = round(raw.iloc[active[0]:active[1] + 1].isna().mean() * 100, 1) if active else np.nan
    rows.append(dict(
        condition=name,
        frames=len(df),
        missing_pct=round(missing, 1),
        missing_active_pct=missing_active,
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
print("해석: missing_active_pct·jitter_deg·min_knee_std 가 낮고 reps 가 실제 횟수와 같은 조건이 안정적.")
print("      (missing_pct 는 영상 앞뒤 준비 시간이 길면 커지므로 조건 비교에는 missing_active_pct 를 우선 본다)")
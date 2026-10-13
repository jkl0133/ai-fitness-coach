"""step2_angle.py  (visibility 저장 버전)
스쿼트 측면 영상 -> 랜드마크 -> 무릎/고관절/발목/몸통 각도 계산·표시 -> angles.csv 저장
- 가시성(visibility)이 VIS 미만인 관절이 필요한 각도는 CSV에 빈칸(NaN)으로 저장
  -> step4_stability.py 의 missing_pct 가 의미를 가짐
- 가시성 값도 함께 저장 (vis_shoulder, vis_hip, vis_knee, vis_ankle)
종료: 영상 창에서 q 또는 ESC
"""
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

import pose_utils as pu

SOURCE = "squat.mp4"
DISPLAY_H = 900
VIS = pu.VIS_THRESHOLD
OUT_CSV = "angles.csv"

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

COLORS = {"Knee": (0, 255, 0), "Hip": (0, 255, 255),
          "Ankle": (0, 165, 255), "Trunk": (255, 0, 255)}

def get_point(landmarks, idx, w, h):
    """MediaPipe 정규화 좌표(0~1) -> 픽셀 좌표 (x*가로, y*세로), visibility 함께 반환"""
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h]), lm.visibility


def put_label(frame, text, pt, color, offset=(20, -15)):
    h, w = frame.shape[:2]
    scale = max(0.5, h / 900)
    thick = max(1, int(round(2 * scale)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    px, py = int(pt[0]), int(pt[1])
    tx, ty = px + offset[0], py + offset[1]
    if tx + tw > w - 5:                       # 오른쪽 끝이면 왼쪽으로 뒤집기
        tx = px - offset[0] - tw
    tx = int(np.clip(tx, 5, w - tw - 5))
    ty = int(np.clip(ty, th + 5, h - 5))
    x1, y1, x2, y2 = tx - 4, ty - th - 4, tx + tw + 4, ty + base + 4
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.line(frame, (px, py), (int((x1 + x2) / 2), int((y1 + y2) / 2)), color, thick)
    cv2.circle(frame, (px, py), max(4, int(5 * scale)), color, -1)
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise SystemExit(f"영상을 열 수 없습니다: {SOURCE}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
print(f"fps={fps:.1f}")

rows = []
frame_no = 0
with mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        row = dict(frame=frame_no, time_s=round(frame_no / fps, 3), side="",
                   knee=np.nan, hip=np.nan, trunk=np.nan, ankle=np.nan,
                   vis_shoulder=np.nan, vis_hip=np.nan, vis_knee=np.nan, vis_ankle=np.nan)

        if res.pose_landmarks:
            lms = res.pose_landmarks.landmark
            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            side_name = pu.pick_side([lm.visibility for lm in lms])
            S = pu.LANDMARKS[side_name]
            P, V = {}, {}
            for k, idx in S.items():
                P[k], V[k] = get_point(lms, idx, w, h)

            row["side"] = side_name
            for k in ("shoulder", "hip", "knee", "ankle"):
                row[f"vis_{k}"] = round(float(V[k]), 3)

            angles = pu.compute_angles(P, V, VIS)
            vals = {name.capitalize(): val for name, val in angles.items() if not np.isnan(val)}

            anchor = {"Knee": P["knee"], "Hip": P["hip"], "Ankle": P["ankle"]}
            for name, val in vals.items():
                row[name.lower()] = round(val, 2)
                if name == "Trunk":
                    mid = (P["shoulder"] + P["hip"]) / 2
                    cv2.line(frame, tuple(P["hip"].astype(int)),
                             tuple(P["shoulder"].astype(int)), COLORS["Trunk"], 3)
                    put_label(frame, f"Trunk {val:.0f}", mid, COLORS["Trunk"], offset=(-20, 0))
                else:
                    put_label(frame, f"{name} {val:.0f}", anchor[name], COLORS[name])

        rows.append(row)
        frame_no += 1

        scale = DISPLAY_H / h
        cv2.imshow("FitCue angles", cv2.resize(frame, (int(w * scale), DISPLAY_H)))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"저장: {OUT_CSV} ({len(df)} frames)")
for c in ("knee", "hip", "trunk", "ankle"):
    print(f"  {c:6s} 누락 {df[c].isna().mean() * 100:.1f}%")
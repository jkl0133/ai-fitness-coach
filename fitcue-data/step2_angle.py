"""step2_angle.py  (영상 옵션 + 일괄 처리 버전)
스쿼트 측면 영상 -> 랜드마크 -> 무릎/고관절/발목/몸통 각도 계산·표시 -> CSV 저장
- 가시성(visibility)이 VIS 미만인 관절이 필요한 각도는 CSV에 빈칸(NaN)으로 저장
  -> step4_stability.py 의 missing_pct 가 의미를 가짐
- 가시성 값도 함께 저장 (vis_shoulder, vis_hip, vis_knee, vis_ankle)

사용 예
  python step2_angle.py                                        # SOURCE(아래 상수) -> angles.csv  (기존과 같음)
  python step2_angle.py --video squat.mp4                      # squat.mp4 -> angles.csv
  python step2_angle.py --video squat.mp4 --out stability/bright_2m_side.csv
  python step2_angle.py --video a.mp4 b.mp4 c.mp4              # 영상 여러 개: 각각 stability/<영상이름>.csv, 화면 없이
  python step2_angle.py --video a.mp4 --no-show                # 화면 없이 빠르게 처리

- 영상이 2개 이상이면 자동으로 stability/<영상 파일 이름>.csv 로 저장하고 화면은 띄우지 않는다.
  (조건을 알 수 있게 영상 파일 이름을 bright_2m_side.mp4 처럼 지어 두면 그대로 step4 표의 조건 이름이 된다)
- 화면을 띄운 경우 영상 창에서 q 또는 ESC 를 누르면 그 영상만 중단하고 지금까지의 결과를 저장한다.
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

import pose_utils as pu

SOURCE = "squat_sample.mp4"      # --video 를 주지 않았을 때 쓰는 영상
DISPLAY_H = 900
VIS = pu.VIS_THRESHOLD
OUT_CSV = "angles.csv"           # --out 을 주지 않았을 때 쓰는 저장 이름 (영상이 1개일 때)
BATCH_DIR = "stability"          # 영상이 여러 개일 때 저장하는 폴더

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


def process_video(source, out_csv, show=True):
    """영상 1개 -> 프레임별 각도 CSV. 저장한 DataFrame 을 돌려준다. 영상을 못 열면 None."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"영상을 열 수 없습니다: {source}")
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"[{os.path.basename(source)}] fps={fps:.1f}")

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
                       vis_shoulder=np.nan, vis_hip=np.nan, vis_knee=np.nan, vis_ankle=np.nan,
                       **{c: np.nan for c in pu.FOOT_COLS})

            if res.pose_landmarks:
                lms = res.pose_landmarks.landmark
                if show:
                    mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                side_name = pu.pick_side([lm.visibility for lm in lms])
                S = pu.LANDMARKS[side_name]
                P, V = {}, {}
                for k, idx in S.items():
                    P[k], V[k] = get_point(lms, idx, w, h)

                row["side"] = side_name
                for k in ("shoulder", "hip", "knee", "ankle"):
                    row[f"vis_{k}"] = round(float(V[k]), 3)

                row.update(pu.foot_features([(lm.x, lm.y) for lm in lms], [lm.visibility for lm in lms], side_name, w, h))   # 발 위치 (런지 안정성용)
                angles = pu.compute_angles(P, V, VIS)
                vals = {name.capitalize(): val for name, val in angles.items() if not np.isnan(val)}

                anchor = {"Knee": P["knee"], "Hip": P["hip"], "Ankle": P["ankle"]}
                for name, val in vals.items():
                    row[name.lower()] = round(val, 2)
                    if not show:
                        continue
                    if name == "Trunk":
                        mid = (P["shoulder"] + P["hip"]) / 2
                        cv2.line(frame, tuple(P["hip"].astype(int)),
                                 tuple(P["shoulder"].astype(int)), COLORS["Trunk"], 3)
                        put_label(frame, f"Trunk {val:.0f}", mid, COLORS["Trunk"], offset=(-20, 0))
                    else:
                        put_label(frame, f"{name} {val:.0f}", anchor[name], COLORS[name])

            rows.append(row)
            frame_no += 1

            if show:
                scale = DISPLAY_H / h
                cv2.imshow("FitCue angles", cv2.resize(frame, (int(w * scale), DISPLAY_H)))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            elif frame_no % 300 == 0:
                print(f"  ... {frame_no} frames")

    cap.release()
    if show:
        cv2.destroyAllWindows()

    df = pd.DataFrame(rows)
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"저장: {out_csv} ({len(df)} frames)")
    for c in ("knee", "hip", "trunk", "ankle"):
        print(f"  {c:6s} 누락 {df[c].isna().mean() * 100:.1f}%")
    return df


def main():
    ap = argparse.ArgumentParser(description="영상 -> 프레임별 각도 CSV")
    ap.add_argument("--video", nargs="+", default=[SOURCE], metavar="영상",
                    help=f"입력 영상(여러 개 가능). 기본: {SOURCE}")
    ap.add_argument("--out", help="저장할 CSV 경로 (영상이 1개일 때만). 기본: angles.csv")
    ap.add_argument("--no-show", action="store_true", help="화면을 띄우지 않고 처리 (더 빠름)")
    a = ap.parse_args()

    if len(a.video) > 1 and a.out:
        ap.error("--out 은 영상이 1개일 때만 쓸 수 있습니다 (여러 개면 stability/<영상이름>.csv 로 자동 저장)")

    batch = len(a.video) > 1
    show = not (a.no_show or batch)

    failed = []
    for src in a.video:
        if batch:
            out = os.path.join(BATCH_DIR, os.path.splitext(os.path.basename(src))[0] + ".csv")
        else:
            out = a.out or OUT_CSV
        if process_video(src, out, show) is None:
            failed.append(src)
        print()

    if batch:
        print(f"완료: {len(a.video) - len(failed)}/{len(a.video)} 개 처리. 이어서 python step4_stability.py")
    if failed:
        raise SystemExit("처리하지 못한 영상: " + ", ".join(failed))


if __name__ == "__main__":
    main()
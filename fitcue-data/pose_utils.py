"""pose_utils.py
FitCue 각도 계산 · 반복 감지 핵심 로직 (화면/영상/CSV 코드와 분리된 순수 계산 모듈)

- numpy 외에 의존성이 없다 (cv2, mediapipe 불필요) -> 테스트가 쉽고 다른 언어로 이식하기 쉽다.
- 입력 좌표는 '픽셀 좌표 (x, y)'. MediaPipe의 정규화 좌표(0~1)는 x*가로, y*세로 로 먼저 변환할 것.
  y축은 아래로 갈수록 커진다(화면 좌표계).
- 모든 각도는 도(degree), 관절 각도는 '내각'(직선 = 180°).
- 계산 불가(가시성 낮음 등)면 np.nan.

[이식 시 기준값 요약]
  VIS_THRESHOLD = 0.5      필요한 관절 중 하나라도 visibility < 0.5 이면 그 각도는 계산하지 않음
  DOWN_TH = 130, UP_TH = 160   무릎 내각이 130° 미만이면 '내려감', 160° 초과면 '올라옴' (히스테리시스)
  SMOOTH_WINDOW = 5        최근 5프레임 중앙값으로 평활화 (과거 프레임만 사용)
"""
from collections import deque

import numpy as np

# ---------------- 기준값 ----------------
VIS_THRESHOLD = 0.5
DOWN_TH = 130
UP_TH = 160
SMOOTH_WINDOW = 5

# MediaPipe Pose 랜드마크 번호 (모든 플랫폼에서 동일한 33개 체계)
LANDMARKS = {
    "left": dict(shoulder=11, hip=23, knee=25, ankle=27, toe=31),
    "right": dict(shoulder=12, hip=24, knee=26, ankle=28, toe=32),
}

# 각도별로 필요한 관절 (가운데 관절이 꼭짓점)
NEEDS = {
    "knee": ("hip", "knee", "ankle"),
    "hip": ("shoulder", "hip", "knee"),
    "ankle": ("knee", "ankle", "toe"),
    "trunk": ("shoulder", "hip"),   # 엉덩이 -> 어깨 벡터와 수직선 사이 각
}


# ---------------- 각도 계산 ----------------
def calculate_angle(a, b, c):
    """b를 꼭짓점으로 a-b-c 가 이루는 내각 (0~180°). 길이 0인 벡터가 있으면 nan."""
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return float("nan")
    cos = np.dot(v1, v2) / n
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def angle_from_vertical(top, bottom):
    """bottom -> top 벡터가 수직(위쪽)과 이루는 각 (0°=곧게 섬, 90°=수평). 방향 구분 없음."""
    v = np.asarray(top, dtype=float) - np.asarray(bottom, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        return float("nan")
    up = np.array([0.0, -1.0])   # 화면 좌표계에서 위쪽
    return float(np.degrees(np.arccos(np.clip(np.dot(v, up) / n, -1.0, 1.0))))


def pick_side(visibility):
    """측면 촬영에서 카메라에 더 잘 보이는 쪽 선택.
    visibility: 랜드마크 번호로 접근 가능한 시퀀스 (len 33). 반환: 'left' | 'right'"""
    def score(side):
        ids = LANDMARKS[side]
        return sum(visibility[ids[k]] for k in ("shoulder", "hip", "knee", "ankle"))
    return "left" if score("left") >= score("right") else "right"


def compute_angles(points, vis, threshold=VIS_THRESHOLD):
    """선택한 쪽의 관절 점들로 네 가지 각도를 계산.
    points: {'shoulder','hip','knee','ankle','toe'} -> (x, y) 픽셀 좌표
    vis:    같은 키 -> visibility (0~1)
    반환:   {'knee','hip','ankle','trunk'} -> 각도(도). 가시성 부족/계산 불가는 nan"""
    out = {}
    for name, joints in NEEDS.items():
        if not all(vis[j] >= threshold for j in joints):
            out[name] = float("nan")
        elif name == "trunk":
            out[name] = angle_from_vertical(points["shoulder"], points["hip"])
        else:
            a, b, c = (points[j] for j in joints)
            out[name] = calculate_angle(a, b, c)
    return out


# ---------------- 반복 감지 (프레임 단위 · 실시간 가능) ----------------
class RepCounter:
    """무릎 내각을 프레임마다 넣으면 반복 1회가 끝날 때 결과를 돌려준다.

    상태: 'up'(선 상태) -> 무릎각 < down_th 이면 'down' -> 무릎각 > up_th 이면 1회 완료
    평활화는 최근 N프레임(과거만) 중앙값이라 실시간에도 쓸 수 있다.
    """

    def __init__(self, down_th=DOWN_TH, up_th=UP_TH, window=SMOOTH_WINDOW):
        self.down_th, self.up_th = down_th, up_th
        self.buf = deque(maxlen=window)
        self.state = "up"
        self.count = 0
        self._start = 0
        self._min = float("inf")
        self._min_frame = 0
        self.frame = -1

    def update(self, knee_angle):
        """프레임 하나 처리. 반복이 완료된 프레임이면 dict, 아니면 None.
        knee_angle 가 nan(미검출)이면 상태를 바꾸지 않고 건너뛴다."""
        self.frame += 1
        if knee_angle is None or np.isnan(knee_angle):
            return None
        self.buf.append(knee_angle)
        k = float(np.median(self.buf))

        if self.state == "up" and k < self.down_th:
            self.state, self._start = "down", self.frame
            self._min, self._min_frame = k, self.frame
        elif self.state == "down":
            if k < self._min:
                self._min, self._min_frame = k, self.frame
            if k > self.up_th:
                self.state = "up"
                self.count += 1
                return dict(rep=self.count, start_frame=self._start, end_frame=self.frame,
                            min_knee=round(self._min, 1), min_frame=self._min_frame)
        return None
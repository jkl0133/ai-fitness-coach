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

# 발 위치 열 (런지의 앞발 안정성·보폭·복귀 안정성용).  좌표는 모두 '영상 높이 = 1' 단위(가로·세로 같은 축척)이고
# 양쪽 발목·뒤꿈치를 따로 적는다 (앞발은 어느 쪽인지 서버에서 고른다).  torso = 선택한 쪽 어깨~엉덩이 거리 (몸 크기 기준)
HEEL = dict(left=29, right=30)
ANKLE = dict(left=27, right=28)
FOOT_COLS = ["lknee", "rknee", "torso", "hip_x", "nose_x", "lank_x", "lank_y", "rank_x", "rank_y", "lheel_y", "rheel_y",
             "vis_lank", "vis_rank", "vis_lheel", "vis_rheel"]


def foot_features(xy, vis, side, w, h):
    """한 프레임의 발 위치 열 딕셔너리.  xy: 정규화 좌표 (x, y) 33개, vis: 가시성 33개, side: 'left'|'right', w/h: 영상 크기(px).
    보이지 않는 값(vis < VIS_THRESHOLD)은 nan."""
    def pt(i):
        return np.array([xy[i][0] * w / h, xy[i][1]], dtype=float)   # 영상 높이로 나눠 가로·세로 축척을 맞춘다
    S = LANDMARKS[side]
    torso = float(np.linalg.norm(pt(S["shoulder"]) - pt(S["hip"]))) if min(vis[S["shoulder"]], vis[S["hip"]]) >= VIS_THRESHOLD else float("nan")
    out = dict(torso=round(torso, 4))
    for tag, sd in (("l", "left"), ("r", "right")):                      # 양쪽 다리의 무릎 내각 (앞다리 무릎 선택용)
        L = LANDMARKS[sd]
        ok = min(vis[L["hip"]], vis[L["knee"]], vis[L["ankle"]]) >= VIS_THRESHOLD
        out[f"{tag}knee"] = round(calculate_angle(pt(L["hip"]), pt(L["knee"]), pt(L["ankle"])), 2) if ok else float("nan")
    hip_ok, nose_ok = vis[S["hip"]] >= VIS_THRESHOLD, vis[0] >= VIS_THRESHOLD     # 몸이 향한 방향(코 - 엉덩이)을 알기 위해 필요
    out["hip_x"] = round(float(pt(S["hip"])[0]), 4) if hip_ok else float("nan")
    out["nose_x"] = round(float(pt(0)[0]), 4) if nose_ok else float("nan")
    for tag, sd in (("l", "left"), ("r", "right")):
        a, hl = ANKLE[sd], HEEL[sd]
        ok_a, ok_h = vis[a] >= VIS_THRESHOLD, vis[hl] >= VIS_THRESHOLD
        out[f"{tag}ank_x"] = round(float(pt(a)[0]), 4) if ok_a else float("nan")
        out[f"{tag}ank_y"] = round(float(pt(a)[1]), 4) if ok_a else float("nan")
        out[f"{tag}heel_y"] = round(float(pt(hl)[1]), 4) if ok_h else float("nan")
        out[f"vis_{tag}ank"] = round(float(vis[a]), 3)
        out[f"vis_{tag}heel"] = round(float(vis[hl]), 3)
    return out


STAND_KNEE = UP_TH       # 두 무릎 평균이 이 각도(반복 감지의 올라온 기준)보다 크면 서 있는 것
STAND_FRAMES = 6         # 서 있는 상태가 이만큼 이어지면 앞다리 방향을 다시 정한다 (다음 회차에서 다리가 바뀔 수 있다)
FRONT_GAP_TORSO = 0.10   # 두 발목이 엉덩이에서 떨어진 거리 차이가 몸통 길이의 이 비율 이상이면 앞발 방향을 정한다


class FrontKneeTracker:
    """런지: 카메라와 가까운 다리가 아니라 '앞다리'의 무릎 내각을 프레임마다 돌려준다.

    앞다리 = 몸이 향한 쪽(방향 d)으로 엉덩이에서 더 멀리 나간 발목의 다리.  방향 d 는 내려가기 시작할 때 한 번 정하고
    다시 서 있을 때까지 고정한다 (프레임마다 새로 고르면 값이 두 다리 사이를 오가므로).  방향은 위치로 정해서
    MediaPipe 가 왼·오른쪽 이름을 바꿔 붙여도 영향이 없다.  방향을 아직 모르면(서 있거나 막 내려가는 중) 두 무릎의 평균을 쓴다.
    발 위치를 모르면 nan (부르는 쪽에서 기존 무릎각을 그대로 쓴다)."""

    def __init__(self, fixed_dir=None):
        """fixed_dir: 사용자가 알려 준 앞 방향 (+1: 영상에서 x 가 큰(오른쪽) 쪽이 앞, -1: 왼쪽이 앞).  없으면 자동으로 정한다."""
        self.fixed = fixed_dir if fixed_dir in (1, -1, 1.0, -1.0) else None
        self.d = float(self.fixed) if self.fixed else None   # +1: x 가 큰 쪽이 앞 / -1: x 가 작은 쪽이 앞 / None: 모름
        self.leg = None          # 마지막 프레임에서 고른 다리: 'l' | 'r' | None
        self._stand = 0

    def update(self, lknee, rknee, lank_x, rank_x, hip_x, torso):
        ks = [k for k in (lknee, rknee) if k == k and k is not None]
        avg = sum(ks) / len(ks) if ks else float("nan")
        if any(v is None or v != v for v in (lank_x, rank_x, hip_x, torso)) or avg != avg:
            self.leg = None
            return float("nan")
        self._stand = self._stand + 1 if avg > STAND_KNEE else 0
        if self._stand >= STAND_FRAMES and not self.fixed:
            self.d = None
        dl, dr = lank_x - hip_x, rank_x - hip_x
        if self.d is None and avg <= STAND_KNEE and abs(abs(dl) - abs(dr)) >= FRONT_GAP_TORSO * torso:
            self.d = 1.0 if (dl if abs(dl) > abs(dr) else dr) > 0 else -1.0
        if self.d is None:
            self.leg = None
            return avg
        self.leg = "l" if dl * self.d >= dr * self.d else "r"
        k = lknee if self.leg == "l" else rknee
        return k if k == k and k is not None else float("nan")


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
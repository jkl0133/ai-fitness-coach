"""models.py
개인화 알고리즘이 주고받는 데이터 구조와 고정값. 다른 개인화 파일을 import 하지 않는다.

  SetResult          세트 1개의 수행 결과 (개인화 입력)
  SetEvaluation      세트 1개의 계산 결과 (evaluate.py 출력, 규칙·퍼지 입력)
  PersonalState      사용자별 개인화 상태 (세션 간 저장·복원)
  CalibrationResult  초기 개인화 결과 (baseline.py 출력)
  DeltaResult        세트 1개의 목표 변화량 (adjust.py 출력, 규칙·퍼지 공통)
  Decision           다음 세트 목표 결정 (개인화 출력)
  StepResult         세트 1개 처리 결과 (autoreg.next_target 출력: 새 상태 + 결정 + 중간 결과)
  SessionLog         세션의 모든 세트 원본 기록 (AI 학습·분석용)

- ROM 표현: ROM = 180 - 최저 무릎 내각(도). 바깥과 주고받는 값은 내각이다.
- observed_max_rom / stable_rom 은 측정·수행 품질 기준의 값일 뿐, 의학적으로 안전이 검증된 ROM이 아니다.
"""
from __future__ import annotations

import copy
import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional


# ======================================================================
# 고정값
# ======================================================================

STANDING_KNEE_DEG = 180.0   # 곧게 선 무릎 내각. ROM = STANDING_KNEE_DEG - min_knee

STATE_VERSION = 1           # PersonalState 저장 형식 버전

LOG_VERSION = 1             # SessionLog 저장 형식 버전


# 통증 입력 (UI 담당과 합의 전 가정값. PERSONALIZATION_INTEGRATION_NOTES.md #6)
PAIN_NONE = 0               # 없음
PAIN_DISCOMFORT = 1         # 약간 불편
PAIN_STOP = 2               # 통증 -> 운동 중단 판단

PAIN_LEVELS = (PAIN_NONE, PAIN_DISCOMFORT, PAIN_STOP)   # None = 미입력


# 결정 종류
PROGRESS = "progress"       # 목표 증가
MAINTAIN = "maintain"       # 정상 평가 결과 목표 유지
REGRESS = "regress"         # 목표 감소
EXCLUDED = "excluded"       # 평가 불가(신뢰도 낮음·데이터 결측) -> 목표 유지, 경향 계산에서 제외
STOP = "stop"               # 통증 -> 운동 중단

DECISIONS = (PROGRESS, MAINTAIN, REGRESS, EXCLUDED, STOP)


# 세트 평가가 불가능한 이유 (SetEvaluation.missing_reason)
MISSING_NO_REP_DATA = "no_rep_data"       # 반복별 최저각 목록 자체가 없음
MISSING_NO_VALID_REPS = "no_valid_reps"   # 목록은 있으나 유효한(NaN 아닌) 반복이 0개


# 세트가 stable_rom 품질 조건에서 탈락한 이유 (baseline.check_stable_quality)
QUALITY_POSE_MISSING = "pose_confidence_missing"
QUALITY_POSE_LOW = "low_pose_confidence"
QUALITY_PAIN_UNKNOWN = "pain_unknown"
QUALITY_PAIN_REPORTED = "pain_reported"           # 통증 1(불편) 또는 2(통증)
QUALITY_STABILITY_MISSING = "stability_missing"
QUALITY_STABILITY_LOW = "low_stability"
QUALITY_NO_VALID_REPS = "no_valid_reps"


# 변화량 계산 방식 (DeltaResult.method)
METHOD_RULE = "rule"        # 규칙 기반 (비교 기준·검증용)
METHOD_FUZZY = "fuzzy"      # 0차 Sugeno 퍼지 (엔진 기본 방식)

METHODS = (METHOD_RULE, METHOD_FUZZY)


# 조정 규칙 이름 (규칙 기반·퍼지 공통. 조사 문서 10장 Rule 1~4)
RULE_LOW_STABILITY = "low_stability"        # Rule 1: 안정성 낮음 -> 감소
RULE_LOW_ACHIEVEMENT = "low_achievement"    # Rule 2: 달성률 낮음 -> 소폭 감소
RULE_HIGH_BOTH = "high_both"                # Rule 3: 달성률 높음 AND 안정성 높음 -> 소폭 증가
RULE_MAINTAIN = "maintain"                  # Rule 4: 그 외 -> 유지

RULES = (RULE_LOW_STABILITY, RULE_LOW_ACHIEVEMENT, RULE_HIGH_BOTH, RULE_MAINTAIN)


# 세트 결정 코드 (Decision.reason["code"])
CODE_ADJUSTED = "adjusted"                        # 정상 조정 (유지 포함)
CODE_TREND_HOLD = "trend_hold"                    # 연속 조건 미충족으로 유지
CODE_SEVERE = "severe_instability"                # 안정성이 매우 낮아 연속 조건 없이 감소
CODE_PAIN_STOP = "pain_stop"                      # 통증(2) -> 중단
CODE_PAIN_DISCOMFORT = "pain_discomfort"          # 불편함(1) -> 감소
CODE_PAIN_UNKNOWN = "pain_unknown"                # 통증 미입력 -> 증가 금지
CODE_EXCLUDED_POSE = "excluded_pose"              # 포즈 신뢰도 결측·낮음
CODE_EXCLUDED_REPS = "excluded_missing_reps"      # 반복 데이터 결측
CODE_EXCLUDED_STABILITY = "excluded_missing_stability"   # 안정성 점수 결측
CODE_TARGET_UNREACHABLE = "target_unreachable"    # 목표 도달 비율·부족량 신호로 실제 감소


# 세트 결정 보조 표시 (Decision.reason["flags"])
FLAG_TARGET_MISMATCH = "target_mismatch"          # 세트에 쓰인 목표와 상태의 목표가 다름
FLAG_CLAMPED_CAP = "clamped_cap"                  # 개인 상한에 걸림
FLAG_CLAMPED_MIN = "clamped_min"                  # 하한에 걸림
FLAG_PAIN_CEILING_SET = "pain_ceiling_set"        # 이번 세트의 통증 보고로 통증 상한을 정하거나 낮춤
FLAG_PAIN_CEILING_FLOOR = "pain_ceiling_floor"    # 통증 상한이 최저값(pain_ceiling_floor_rom)에 걸림
FLAG_CAPPED_BY_PAIN_CEILING = "capped_by_pain_ceiling"   # 다음 목표가 통증 상한에 걸림
FLAG_TARGET_UNREACHABLE = "target_unreachable"    # 목표 도달 비율·부족량 신호 발생 (유지됐어도 남김)
FLAG_STABLE_ROM_RAISED = "stable_rom_raised"      # stable_rom 이 올라감
FLAG_LATE_CALIBRATED = "late_calibrated"          # 기본값으로 시작한 사용자가 이번 세트로 캘리브레이션됨


# 캘리브레이션 결과 코드 (CalibrationResult.reason["code"])
CALIB_OK = "calibrated"                   # 정상 캘리브레이션
CALIB_INSUFFICIENT = "insufficient_reps"  # 품질 통과 반복 부족 -> 기본값(또는 더 낮은 측정값) 사용
CALIB_PAIN = "pain_reported"              # 캘리브레이션 중 통증(2) -> 기본값 사용, 중단 권고
CALIB_DEFAULT = "default"                 # 캘리브레이션 없이 기본값으로 시작


# ======================================================================
# 입력 값 검사 도우미 (다른 개인화 파일에서도 사용)
# ======================================================================

def check_optional_number(name, value, lo, hi):
    """None/NaN -> None(결측). 숫자가 아니거나 [lo, hi] 밖이면 ValueError."""

    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 는 숫자 또는 None 이어야 함: {value!r}")

    value = float(value)

    if math.isnan(value):
        return None

    if not lo <= value <= hi:
        raise ValueError(f"{name} 범위({lo}~{hi}) 밖: {value}")

    return value


def check_positive(name, value):
    """0보다 큰 유한한 숫자만 허용. 아니면 ValueError."""

    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)

    if not is_number or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 는 0보다 큰 유한한 숫자여야 함: {value!r}")

    return float(value)


# ======================================================================
# 입력: 세트 결과
# ======================================================================

@dataclass
class SetResult:
    """세트 1개의 수행 결과 (개인화 엔진 입력).

    target_rom_used:  이 세트에 적용됐던 목표 ROM (0보다 커야 함).
    rep_min_knee_deg: 반복별 최저 무릎 내각 목록. 없으면 None (임의 생성 금지).
                      개별 값의 NaN/None 은 NaN 으로 보존하고 달성률 계산 단계에서 제외한다.
    stability_score:  0~100, 높을수록 안정. 외부 값 그대로. 결측이면 None.
    pose_confidence:  0~1. 결측이면 None.
    pain_level:       0 없음 / 1 불편 / 2 통증 / None 미입력.
    set_index:        세트 번호 (기록용).
    source:           값의 출처·한계 메모 (예: {"pose_confidence": "session"}).
                      판단에는 쓰지 않고 reason 에 전달한다.
    """

    target_rom_used: float
    rep_min_knee_deg: Optional[list] = None
    stability_score: Optional[float] = None
    pose_confidence: Optional[float] = None
    pain_level: Optional[int] = None
    set_index: Optional[int] = None
    source: dict = field(default_factory=dict)

    def __post_init__(self):

        self.target_rom_used = check_positive("target_rom_used", self.target_rom_used)

        self.stability_score = check_optional_number("stability_score", self.stability_score, 0.0, 100.0)
        self.pose_confidence = check_optional_number("pose_confidence", self.pose_confidence, 0.0, 1.0)

        if self.pain_level is not None:
            if isinstance(self.pain_level, bool) or self.pain_level not in PAIN_LEVELS:
                raise ValueError(f"pain_level 은 {PAIN_LEVELS} 또는 None: {self.pain_level!r}")

        if self.rep_min_knee_deg is not None:
            self.rep_min_knee_deg = self._check_reps(self.rep_min_knee_deg)

    @staticmethod
    def _check_reps(values):
        """반복별 최저각 목록 검사. 결측(None/NaN)은 NaN 으로 통일해 개수를 보존한다."""

        if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
            raise ValueError("rep_min_knee_deg 는 숫자 목록 또는 None 이어야 함")

        reps = []

        for v in values:
            v = check_optional_number("rep_min_knee_deg 항목", v, 0.0, STANDING_KNEE_DEG)
            reps.append(float("nan") if v is None else v)

        return reps


# ======================================================================
# 중간 결과: 세트 평가
# ======================================================================

@dataclass
class SetEvaluation:
    """세트 1개의 계산 결과 (규칙·퍼지 조정의 입력). 결정은 내리지 않는다.

    valid:            달성률을 계산할 수 있으면 True
    missing_reason:   valid=False 인 이유 (MISSING_* 상수). valid=True 면 None

    target_rom:       이 세트에 적용됐던 목표 ROM
    target_angle_deg: 목표 무릎 내각
    angle_range_deg:  목표 무릎각 허용 범위 [low, high]

    rep_rom:          반복별 ROM (원본 순서 유지, 결측 반복은 None)
    rep_achievement:  반복별 달성률 (결측 반복은 None)

    n_reps_total:     전달받은 반복 수 (결측 포함)
    n_reps_valid:     유효한 반복 수
    n_reps_missing:   결측 반복 수
    n_reached:        목표 도달 반복 수 (ROM >= 목표 ROM, 더 깊이 앉은 반복 포함)

    reach_rate:       목표 도달 비율 = n_reached / n_reps_valid. 결측이면 None
    shortfall_rom:    부족량 = 목표 ROM - 유효 반복 ROM 중앙값 (음수면 목표보다 깊음). 결측이면 None

    achievement_rate: 유효 반복들의 달성률 평균 (0~1). 결측이면 None
    rom_mean / rom_std / rom_min / rom_max: 유효 반복 ROM 통계. rom_std 는 모표준편차(반복 1개면 0)
    """

    valid: bool
    missing_reason: Optional[str]

    target_rom: float
    target_angle_deg: float
    angle_range_deg: list

    rep_rom: list
    rep_achievement: list

    n_reps_total: int
    n_reps_valid: int
    n_reps_missing: int
    n_reached: int

    reach_rate: Optional[float]
    shortfall_rom: Optional[float]

    achievement_rate: Optional[float]
    rom_mean: Optional[float]
    rom_std: Optional[float]
    rom_min: Optional[float]
    rom_max: Optional[float]

    def to_dict(self):
        return asdict(self)


# ======================================================================
# 상태: 사용자별 개인화
# ======================================================================

@dataclass
class PersonalState:
    """사용자·운동별 개인화 상태. 세션 종료 시 저장하고 다음 세션 시작 시 복원한다.

    current_target_rom: 다음 세트에 제시할 목표 ROM
    target_cap_rom:     목표 확장 상한. stable_rom 기준으로 정하며 observed_max_rom 을 쓰지 않는다.
    observed_max_rom:   유효 세트에서 측정된 최대 ROM (참고용). 아직 없으면 None.
    stable_rom:         수행 품질 조건을 충족한 반복들의 대표 ROM. 아직 없으면 None.
    pain_ceiling_rom:   통증 상한. 통증이 보고된 세트의 목표에서 여유를 뺀 값. 없으면 None.
                        실제 상한은 min(target_cap_rom, pain_ceiling_rom). 자동으로 풀리지 않는다.
    history:            최근 세트의 입력 요약·결정 기록 (최대 history_size 개, 오래된 것부터 삭제)
    calibrated:         초기 캘리브레이션으로 만들어졌는지 (False 면 기본값 사용 중)

    예전에 저장한 상태 파일에 pain_ceiling_rom 이 없으면 None 으로 읽는다.
    """

    exercise: str
    current_target_rom: float
    target_cap_rom: float
    observed_max_rom: Optional[float] = None
    stable_rom: Optional[float] = None
    pain_ceiling_rom: Optional[float] = None
    history: list = field(default_factory=list)
    calibrated: bool = False
    version: int = STATE_VERSION

    def __post_init__(self):

        if not isinstance(self.exercise, str) or not self.exercise:
            raise ValueError("exercise 는 비어 있지 않은 문자열이어야 함")

        self.current_target_rom = check_positive("current_target_rom", self.current_target_rom)
        self.target_cap_rom = check_positive("target_cap_rom", self.target_cap_rom)

        if self.current_target_rom > self.target_cap_rom:
            raise ValueError(f"current_target_rom({self.current_target_rom}) 이 "
                             f"target_cap_rom({self.target_cap_rom}) 보다 큼")

        for name in ("observed_max_rom", "stable_rom", "pain_ceiling_rom"):
            v = getattr(self, name)
            setattr(self, name, None if v is None else check_positive(name, v))

        if self.version != STATE_VERSION:
            raise ValueError(f"지원하지 않는 상태 버전: {self.version} (현재 {STATE_VERSION})")

        self.history = list(self.history)

    def add_history(self, entry, history_size):
        """이력 1건 추가 후 최근 history_size 개만 남긴다. (history_size 는 params 의 값을 넘긴다)"""

        self.history.append(dict(entry))

        del self.history[:-history_size]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class CalibrationResult:
    """초기 개인화(캘리브레이션) 결과.

    state:  만들어진 PersonalState
    reason: 판단 근거 (구조화 dict). 'code' 키는 CALIB_* 상수.
            통증(2)이 보고되면 'stop_recommended': True (실제 중단 처리는 앱 담당).
    """

    state: PersonalState
    reason: dict

    def to_dict(self):
        return asdict(self)


# ======================================================================
# 중간 결과: 변화량 계산 (규칙 기반·퍼지 공통 형식)
# ======================================================================

@dataclass
class DeltaResult:
    """세트 1개에 대한 목표 ROM 변화량 (제한 적용 전). adjust.py 의 rule_delta / fuzzy_delta 출력.

    method:      "rule" 또는 "fuzzy"
    delta:       제한(연속 세트 경향, 최대 변화량, 상한) 적용 전 변화량
    inputs:      {"achievement_rate": ..., "stability_score": ...}
    activations: 규칙별 활성도 0~1 (RULES 순서). 규칙 기반은 하나만 1.0, 퍼지는 여러 개가 동시에 켜질 수 있다.
    rule:        가장 강하게 활성화된 규칙 이름 (같으면 RULES 순서상 앞의 것)
    detail:      방식별 추가 정보. 퍼지는 입력별 소속도와 규칙별 출력값. 규칙 기반은 빈 dict
    """

    method: str
    delta: float
    inputs: dict
    activations: dict
    rule: str
    detail: dict = field(default_factory=dict)

    def __post_init__(self):

        if self.method not in METHODS:
            raise ValueError(f"method 는 {METHODS} 중 하나: {self.method!r}")

        if self.rule not in RULES:
            raise ValueError(f"rule 은 {RULES} 중 하나: {self.rule!r}")

    def to_dict(self):
        return asdict(self)


# ======================================================================
# 출력: 다음 세트 결정
# ======================================================================

@dataclass
class Decision:
    """개인화 엔진 출력.

    decision:              progress / maintain / regress / excluded / stop
    delta_rom:             실제 적용된 목표 ROM 변화량 (제한 적용 후)
    next_target_rom:       다음 세트 목표 ROM
    next_target_angle_deg: 다음 세트 목표 무릎 내각 = 180 - next_target_rom
    next_angle_range_deg:  [low, high] 내각. step5 의 --target LOW HIGH 와 같은 단위·순서
    reason:                판단 근거 (구조화 dict, LLM 코칭 입력용). 최소 'code' 키를 가진다.
    """

    decision: str
    delta_rom: float
    next_target_rom: float
    next_target_angle_deg: float
    next_angle_range_deg: list
    reason: dict

    def __post_init__(self):

        if self.decision not in DECISIONS:
            raise ValueError(f"decision 은 {DECISIONS} 중 하나: {self.decision!r}")

        if not isinstance(self.reason, dict) or "code" not in self.reason:
            raise ValueError("reason 은 'code' 키를 가진 dict 여야 함")

        lo, hi = self.next_angle_range_deg

        if lo > hi:
            raise ValueError(f"next_angle_range_deg 는 [low, high] 순서: {self.next_angle_range_deg}")

        self.next_angle_range_deg = [float(lo), float(hi)]

    def to_dict(self):
        return asdict(self)


# ======================================================================
# 세트 1개 처리 결과 (autoreg.next_target 출력)
# ======================================================================

@dataclass
class StepResult:
    """next_target 의 결과. 입력 상태는 바꾸지 않고 갱신된 새 상태를 담는다.

    state:      갱신된 새 PersonalState
    decision:   다음 세트 결정
    evaluation: 세트 평가 (evaluate_set)
    delta:      변화량 계산 결과 (rule_delta / fuzzy_delta). 통증 중단·평가 불가 세트는 None
    """

    state: PersonalState
    decision: Decision
    evaluation: SetEvaluation
    delta: Optional[DeltaResult]

    def to_dict(self):
        return json_safe(asdict(self))


# ======================================================================
# 세션 로그 (AI 학습·분석·검증용 원본 기록)
# ======================================================================

def json_safe(obj):
    """NaN/inf 를 None 으로 바꾼 복사본. 표준 JSON(null)으로 저장할 수 있게 한다."""

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None

    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]

    return obj


def _now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _state_snapshot(state):
    """로그용 상태 요약. 이력(history)은 로그 자체에 쌓이므로 뺀다."""

    d = state.to_dict()
    d.pop("history", None)

    return d


@dataclass
class SessionLog:
    """세션 1회의 모든 세트를 버리지 않고 쌓는 기록. PersonalState.history(최근 N세트)와 별개다.

    나중에 퍼지 로직을 학습 모델로 바꿀 때의 학습 데이터가 된다.
      입력: 세트 시작 전 상태(state_before) + 세트 원본(set_result)
      행동: 실제 결정(decision)
      정답: 다음 항목의 수행 결과 (이웃한 항목을 이어 붙여 만든다)

    params 에는 이 세션에서 쓴 파라미터 전체를 남긴다. 파라미터가 바뀌어도 어떤 설정으로 낸 결정인지 구분할 수 있다.
    통증 기록이 들어가므로 저장 위치는 앱·서버 담당과 협의한다 (PERSONALIZATION_INTEGRATION_NOTES.md #10, #12).
    """

    session_id: str
    exercise: str
    method: str
    params: dict
    started_at: str
    user_id: Optional[str] = None
    log_version: int = LOG_VERSION
    calibration: Optional[dict] = None
    entries: list = field(default_factory=list)

    def __post_init__(self):

        if self.method not in METHODS:
            raise ValueError(f"method 는 {METHODS} 중 하나: {self.method!r}")

        if self.log_version != LOG_VERSION:
            raise ValueError(f"지원하지 않는 로그 버전: {self.log_version} (현재 {LOG_VERSION})")

    @classmethod
    def start(cls, exercise, method, params, session_id=None, user_id=None, started_at=None):
        """새 세션 로그. 파라미터는 복사해서 남긴다 (이후 바뀌어도 기록은 그대로)."""

        return cls(
            session_id=session_id or uuid.uuid4().hex,
            exercise=exercise,
            method=method,
            params=json_safe(copy.deepcopy(params)),
            started_at=started_at or _now_iso(),
            user_id=user_id,
        )

    def add_calibration(self, result):
        """캘리브레이션 결과(CalibrationResult)를 세션 첫 기록으로 남긴다."""

        self.calibration = json_safe(result.to_dict())

    def add_step(self, set_result, step, state_before, timestamp=None):
        """세트 1개 기록. state_before 는 next_target 에 넣었던 (바뀌기 전) 상태."""

        entry = dict(
            set_index=set_result.set_index,
            timestamp=timestamp or _now_iso(),
            state_before=_state_snapshot(state_before),
            set_result=asdict(set_result),
            evaluation=step.evaluation.to_dict(),
            delta=step.delta.to_dict() if step.delta is not None else None,
            decision=step.decision.to_dict(),
            state_after=_state_snapshot(step.state),
        )

        self.entries.append(json_safe(entry))

    def to_dict(self):
        return json_safe(asdict(self))

    @classmethod
    def from_dict(cls, d):
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

"""안정성(stability/) 연결.  stability/ 폴더의 코드를 수정하지 않고 import 해서 쓴다.

  step5 세트 요약 + 프레임별 무릎·고관절 각도 + 사용자 프로필  ->  stability.process_session()
      -> 세트마다 stability_score 를 '사용자별 기준'으로 다시 계산해 같은 자리에 넣은 요약 (+ 갱신된 프로필)
      (step5 가 계산한 원래 점수는 stability_score_step5 에 남는다)

개인화 엔진은 set_summary[].stability_score 를 그대로 읽으므로 이 점수가 다음 세트 목표에 영향을 준다
(30 미만이면 즉시 감소, 85 이상이면 '안정성 높음').

켜고 끄기:  환경변수 FITCUE_STABILITY  (기본 on.  0 / off / false / no 이면 끔 -> step5 점수를 그대로 쓴다)
사용자 프로필:  로그인했으면 DB(stability_profile 표)에 사용자·운동별로 저장해 세트마다 갱신한다.
               로그인하지 않으면 매번 집단 기준(새 프로필)으로 계산한다 (이어서 학습하지 않음).
실패해도 분석 전체를 막지 않는다 (원본 요약을 그대로 돌려준다).
"""
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# stability 폴더는 다른 모듈 이름을 가리지 않도록 맨 뒤에 붙인다 (저장소 루트의 stability/ 폴더 자체와 구분되도록 실제 모듈을 찾는다)
_S = str(Path(__file__).resolve().parent.parent / "stability")
if _S not in sys.path:
    sys.path.append(_S)

import stability as _st  # noqa: E402


def enabled() -> bool:
    return os.environ.get("FITCUE_STABILITY", "on").strip().lower() not in ("0", "off", "false", "no")


def new_profile(exercise: str = "squat") -> dict:
    return _st.new_profile("web", exercise)


def apply(summary: dict, df: pd.DataFrame, profile: dict | None = None, exercise: str = "squat"):
    """반환: (요약, 새 프로필).  꺼져 있거나 실패하면 (원본 요약, None)."""
    if not enabled():
        return summary, None
    try:
        prof = profile if isinstance(profile, dict) and profile.get("version") == _st.PROFILE_VERSION else new_profile(exercise)
        knee = pd.to_numeric(df["knee"], errors="coerce").to_numpy(float) if "knee" in df else None
        hip = pd.to_numeric(df["hip"], errors="coerce").to_numpy(float) if "hip" in df else None
        if exercise != "squat" and knee is not None:
            hip = np.full_like(knee, np.nan)        # 협응(고관절-무릎 직선)은 스쿼트 기준이라 다른 운동은 건너뛴다 (흔들림·재현성·프레임 떨림은 그대로)
        if knee is None or hip is None or (np.isnan(hip).all() and exercise == "squat"):
            knee = hip = None                       # 고관절이 없으면 협응·세트 떨림 없이 흔들림·재현성만 반영
        out, new_prof = _st.process_session(summary, prof, knee, hip)
        return out, new_prof
    except Exception:
        traceback.print_exc()
        return summary, None


def totals(summary: dict) -> dict:
    """리포트용 합계: 협응 이탈·흔들림/멈춤 회차 수 (계산하지 못한 세트는 제외)."""
    coord = tp = trunk = 0
    for s in summary.get("set_summary") or []:
        d = s.get("stability_detail") or {}
        coord += len(d.get("coordination_reps") or [])
        tp += len(d.get("tremor_pause_reps") or [])
        trunk += len(d.get("trunk_sway_reps") or [])
    return dict(coordination_reps=coord, tremor_pause_reps=tp, trunk_sway_reps=trunk)

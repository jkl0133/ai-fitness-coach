"""adapter.py
데이터 처리 파트(fitcue-data)의 결과를 개인화 엔진 입력(SetResult)으로 바꾼다.

두 층으로 나뉜다.

  [변환 함수]  set_result_from_summary
      세트 하나의 값(세트 요약 항목, 반복별 최저각, 목표, 통증)을 받아 SetResult 로 바꾼다.
      파일을 모르고 값만 받는다. 실시간 앱·서버에서도 이 함수를 그대로 쓴다.
      numpy 가 필요 없다.

  [파일 읽기 함수]  set_results_from_files
      개발 중 검증(실제 영상 데이터 확인)용. 세트 요약 JSON 파일을 읽어 세트마다 변환 함수에 넘긴다.

[세트 요약 JSON 의 두 가지 형식]
  - 새 형식 (2026-10-28 이후 step5, PERSONALIZATION_INTEGRATION_NOTES.md #2, #3 반영)
      세트마다 reps_detail([{rep, min_knee}, ...])과 세트별 pose_confidence 가 들어 있다.
      JSON 파일 하나로 충분하고 angles.csv 는 필요 없다. numpy 도 필요 없다.
  - 예전 형식 (reps_detail 없음, pose_confidence 는 세션 전체 값 하나)
      반복별 최저각을 angles.csv 에서 계산한다. 이때 fitcue-data 의 pose_utils.RepCounter 를
      그대로 import 해서 쓰므로 numpy 가 필요하다.

[예전 형식에서 angles.csv 를 같이 쓸 때의 규칙] (개발 중 검증 단계에만 해당)
  - angles.csv 와 세트 요약 JSON 은 같은 영상으로, 한 번에 이어서 만든다 (step2 -> step5).
  - 만든 파일은 직접 수정하지 않는다.
  - 영상이 여러 개면 영상마다 이름을 바꿔 저장한다 (step2 --out, step5 --out).
  - 세트 요약 JSON 의 세트별 반복 수(set_summary[].reps)대로 angles.csv 의 반복을 앞에서부터 나눈다.
  - 두 파일의 전체 반복 수가 다르면 서로 다른 실행에서 나온 파일로 보고 오류를 낸다.
"""
import csv
import json
import math
import os
import sys

from models import SetResult, STANDING_KNEE_DEG


# fitcue-data 폴더 (pose_utils.py 가 있는 곳). 저장소 안에서 personalization/ 과 나란히 있다고 가정한다.
FITCUE_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fitcue-data")


# source 에 남기는 출처 표시
SRC_REPS_DETAIL = "step5_reps_detail"        # 세트 요약 JSON 의 reps_detail
SRC_ANGLES_CSV = "angles_csv"                # angles.csv 에서 RepCounter 로 계산
SRC_POSE_SET = "step5_set"                   # 새 형식: 세트별로 계산한 포즈 신뢰도
SRC_POSE_SESSION = "step5_session"           # 예전 형식: 세션 전체 값 하나를 모든 세트에 넣음
SRC_PAIN_ASSUMED = "assumed_none"            # 통증 입력이 없어서 0 으로 가정


# ======================================================================
# 변환 함수 (실시간 앱·서버에서도 사용)
# ======================================================================

def target_rom_from_summary(summary):
    """세트 요약 JSON 의 목표 각도 범위 [LOW, HIGH] (내각) -> 목표 ROM. 없으면 None.

    가운데 각도를 목표 각도로 본다. 예: [105, 115] -> 110° -> ROM 70
    """

    target = summary.get("target")

    if not target or not target.get("angle_range_deg"):
        return None

    low, high = target["angle_range_deg"]

    return STANDING_KNEE_DEG - (low + high) / 2.0


def set_result_from_summary(set_entry, target_rom, rep_min_knee_deg=None, pain_level=None, source=None):
    """세트 요약 항목 하나 -> SetResult.

    set_entry:        step5 의 set_summary 항목 (dict). stability_score, pose_confidence, set 을 읽는다.
                      reps_detail 이 있으면 반복별 최저각을 거기서 읽는다.
    target_rom:       이 세트에 적용됐던 목표 ROM
    rep_min_knee_deg: reps_detail 이 없을 때 쓸 반복별 최저각 목록
    pain_level:       0 / 1 / 2 / None. None 은 그대로 None (정보 없음). 0 으로 바꾸지 않는다.
    source:           출처 메모 (SetResult.source 에 더해진다)
    """

    src = dict(source or {})

    detail = set_entry.get("reps_detail")

    if detail is not None:
        knees = [r.get("min_knee") for r in detail]
        src["rep_min_knee_deg"] = SRC_REPS_DETAIL

    else:
        knees = rep_min_knee_deg

    return SetResult(
        target_rom_used=target_rom,
        rep_min_knee_deg=knees,
        stability_score=set_entry.get("stability_score"),
        pose_confidence=set_entry.get("pose_confidence"),
        pain_level=pain_level,
        set_index=set_entry.get("set"),
        source=src,
    )


# ======================================================================
# 파일 읽기 함수 (개발 중 검증용)
# ======================================================================

def _load_pose_utils():
    """fitcue-data 의 pose_utils 를 수정 없이 import 한다 (numpy 필요)."""

    if FITCUE_DATA_DIR not in sys.path:
        sys.path.append(FITCUE_DATA_DIR)

    import pose_utils

    return pose_utils


def reps_from_angles_csv(path):
    """angles.csv -> 반복별 최저 무릎각 목록.

    step5 와 같은 방식으로 knee 열을 한 줄씩 RepCounter 에 넣는다 (빈칸은 NaN).
    그래서 반복 번호·최저각이 step5 와 같다.
    """

    pu = _load_pose_utils()
    counter = pu.RepCounter()

    mins = []

    with open(path, newline="", encoding="utf-8") as f:

        for row in csv.DictReader(f):

            text = (row.get("knee") or "").strip()
            knee = float(text) if text else math.nan

            rep = counter.update(knee)

            if rep:
                mins.append(rep["min_knee"])

    return mins


def _split_by_counts(values, counts):
    """앞에서부터 counts 개수대로 나눈다."""

    out = []
    i = 0

    for n in counts:
        out.append(values[i:i + n])
        i += n

    return out


def set_results_from_files(angles_csv, summary_json, target_rom=None, pain_levels=None):
    """세트 요약 JSON (+ 예전 형식이면 angles.csv) -> SetResult 목록 (세트 순서대로).

    angles_csv:   새 형식 JSON(모든 세트에 reps_detail 있음)이면 None. 예전 형식일 때만 필요하다.
    target_rom:   주면 이 값을 쓰고, 없으면 JSON 의 목표 각도 범위에서 계산한다.
    pain_levels:  세트별 통증 목록. 없으면 통증 입력이 없는 데이터로 보고 모두 0 으로 넣고
                  source 에 assumed_none 을 남긴다.

    두 파일의 전체 반복 수가 다르면 ValueError (서로 다른 실행에서 나온 파일일 가능성).
    """

    with open(summary_json, encoding="utf-8") as f:
        summary = json.load(f)

    sets = summary.get("set_summary") or []

    # ---- 목표 ROM ----
    if target_rom is None:
        target_rom = target_rom_from_summary(summary)

    if target_rom is None:
        raise ValueError("목표 ROM 이 없음: JSON 에 target.angle_range_deg 가 없으면 target_rom 을 넘겨야 함")

    # ---- 통증 ----
    if pain_levels is None:
        pains = [0] * len(sets)
        pain_source = {"pain_level": SRC_PAIN_ASSUMED}

    else:
        if len(pain_levels) != len(sets):
            raise ValueError(f"pain_levels 개수({len(pain_levels)})가 세트 수({len(sets)})와 다름")

        pains = list(pain_levels)
        pain_source = {}

    # ---- 반복별 최저각 (reps_detail 이 없는 세트가 있으면 angles.csv 에서) ----
    need_csv = any(s.get("reps_detail") is None for s in sets)
    per_set_reps = [None] * len(sets)

    if need_csv:

        if angles_csv is None:
            raise ValueError("세트 요약에 reps_detail 이 없어서 angles.csv 가 필요함")

        reps = reps_from_angles_csv(angles_csv)
        counts = [int(s.get("reps", 0)) for s in sets]

        if len(reps) != sum(counts):
            raise ValueError(
                f"angles.csv 의 반복 수({len(reps)})와 세트 요약의 반복 수 합({sum(counts)})이 다름. "
                f"두 파일이 같은 영상·같은 실행(step2 -> step5)에서 나왔는지 확인하세요.")

        per_set_reps = _split_by_counts(reps, counts)

    # ---- 세트마다 변환 ----
    results = []

    for entry, knees, pain in zip(sets, per_set_reps, pains):

        # reps_detail 과 세트별 pose_confidence 는 같은 step5 변경으로 함께 들어왔다.
        # reps_detail 이 있으면 새 형식(세트별 신뢰도), 없으면 예전 형식(세션 값)으로 본다.
        if entry.get("reps_detail") is not None:
            source = {"pose_confidence": SRC_POSE_SET, **pain_source}

        else:
            source = {"pose_confidence": SRC_POSE_SESSION, **pain_source}
            source["rep_min_knee_deg"] = SRC_ANGLES_CSV

        results.append(set_result_from_summary(entry, target_rom, knees, pain, source))

    return results


# ======================================================================
# 실행 진입점: 변환 결과 확인용
# ======================================================================

def main():

    import argparse

    ap = argparse.ArgumentParser(description="angles.csv + 세트 요약 JSON -> SetResult 변환 확인")
    ap.add_argument("--csv", help="angles.csv (세트 요약에 reps_detail 이 있으면 생략 가능)")
    ap.add_argument("--summary", required=True, help="step5 세트 요약 JSON")
    ap.add_argument("--target-rom", type=float, help="목표 ROM (없으면 JSON 의 목표 각도 범위에서 계산)")
    a = ap.parse_args()

    results = set_results_from_files(a.csv, a.summary, a.target_rom)

    print("| 세트 | 목표 ROM | 반복 수 | 반복별 최저각 | 안정성 | 신뢰도 | 통증 |")
    print("|---|---|---|---|---|---|---|")

    for r in results:
        knees = ", ".join(f"{k:.1f}" for k in r.rep_min_knee_deg or [])
        print(f"| {r.set_index} | {r.target_rom_used:.1f} | {len(r.rep_min_knee_deg or [])} | {knees} | "
              f"{r.stability_score} | {r.pose_confidence} | {r.pain_level} |")


if __name__ == "__main__":
    main()

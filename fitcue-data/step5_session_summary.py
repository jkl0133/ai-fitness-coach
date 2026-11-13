"""step5_session_summary.py
프레임별 각도 CSV(angles.csv) -> 세션 요약 JSON (LLM 자료 3장의 스키마 초안 + 우리 파트 추가 필드)

실행 예
  python step5_session_summary.py                                  # angles.csv 전체를 1세트로
  python step5_session_summary.py --reps-per-set 10                # 10회마다 세트로 분리
  python step5_session_summary.py --target 100 110                 # 목표 무릎 각도 범위(내각) 지정 -> in_range_reps 계산
  python step5_session_summary.py --csv stability/dark_2m.csv --out dark.json

※ 아래 상수(PAUSE_*, TREMOR_*, 점수 가중치)는 '초기 제안값'이다. 촬영 데이터로 조정할 것.
※ trunk_angle.avg/max 는 몸통 기울기(0°=곧게 섬). avg = 회차별 바닥 지점 값의 평균, max = 세트 중 최대. 기준 범위는 미정.
※ knee_angle.avg/min/max 는 '회차별 최저 무릎각(바닥 지점)'들의 통계로 정의했다(LLM 자료 예시와 일치). 팀과 확인 필요.
"""
import argparse
import json

import numpy as np
import pandas as pd

import pose_utils as pu

# ---- 이벤트·점수 초기값 (조정 대상) ----
PAUSE_SEC = 1.0          # 내려간 상태에서 이 시간 동안
PAUSE_RANGE = 3.0        # 각도 변화 폭(최대-최소)이 이 값(도) 미만이면 'pause'
BOTTOM_MARGIN = 10.0     # 회차 최저각 + 이 값(도) 이내(바닥 구간)에서의 정지는 정상 동작으로 보고 pause에서 제외
TREMOR_SWING = 2.0       # 방향 전환 시 최소 진폭(도). 이보다 작은 흔들림은 무시
TREMOR_REVERSALS = 4     # 한 회차 내 방향 전환이 이 횟수 이상이면 'tremor'
JITTER_FULL_PENALTY = 2.0  # 떨림(jitter, 도)이 이 값 이상이면 안정성 감점 최대


def detect_pause(t, k, down_th, floor):
    """이동 중(바닥 구간 제외) 멈춤 감지.
    조건: floor < k < down_th 인 구간에서 PAUSE_SEC 길이의 창 안 각도 변화 폭이 PAUSE_RANGE 미만.
    floor = 회차 최저각 + BOTTOM_MARGIN. 바닥에서 잠깐 머무는 건 스쿼트의 정상 동작이라 제외한다.
    이어진 구간은 하나로 묶어 [(시작 인덱스, 지속시간(초)), ...] 반환."""
    n = len(k)
    mask = np.zeros(n, dtype=bool)
    j = 0
    for i in range(n):
        j = max(j, i)
        while j < n - 1 and t[j] - t[i] < PAUSE_SEC:
            j += 1
        if t[j] - t[i] < PAUSE_SEC:
            break
        w = k[i:j + 1]
        if np.ptp(w) < PAUSE_RANGE and w.max() < down_th and w.min() > floor:
            mask[i:j + 1] = True
    out, i = [], 0
    while i < n:
        if mask[i]:
            s0 = i
            while i + 1 < n and mask[i + 1]:
                i += 1
            out.append((s0, round(float(t[i] - t[s0]), 2)))
        i += 1
    return out


def count_reversals(k, swing=TREMOR_SWING):
    """진폭 swing 이상으로 방향이 바뀐 횟수. 일반적인 1회 스쿼트(내려갔다 올라옴)는 1회."""
    if len(k) < 2:
        return 0
    rev, direction, extreme = 0, 0, k[0]
    for v in k[1:]:
        if direction == 0:                       # 아직 방향이 정해지지 않음
            if v - extreme >= swing:
                direction, extreme = 1, v
            elif extreme - v >= swing:
                direction, extreme = -1, v
        elif direction == 1:                     # 올라가는 중
            if v > extreme:
                extreme = v
            elif extreme - v >= swing:
                direction, extreme, rev = -1, v, rev + 1
        else:                                    # 내려가는 중
            if v < extreme:
                extreme = v
            elif v - extreme >= swing:
                direction, extreme, rev = 1, v, rev + 1
    return rev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="angles.csv")
    ap.add_argument("--out", default="session_summary.json")
    ap.add_argument("--exercise", default="squat")
    ap.add_argument("--session-id", default="session-001")
    ap.add_argument("--target", nargs=2, type=float, metavar=("LOW", "HIGH"),
                    help="목표 무릎 각도 범위(내각, 도). 주면 in_range_reps 계산")
    ap.add_argument("--reps-per-set", type=int, default=0, help="0이면 전체를 1세트로")
    ap.add_argument("--fps", type=float, default=30.0, help="CSV에 time_s가 없을 때 사용")
    ap.add_argument("--verbose", action="store_true", help="회차별 상세(소요시간, 바닥 체류, 멈춤)를 출력")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    out = summarize(df, target=a.target, reps_per_set=a.reps_per_set, exercise=a.exercise,
                    session_id=a.session_id, fps=a.fps, verbose=a.verbose)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n저장: {a.out}")


def summarize(df, target=None, reps_per_set=0, exercise="squat", session_id="session-001",
              fps=30.0, verbose=False):
    """프레임별 각도 DataFrame(angles.csv 내용) -> 세션 요약 dict.
    CLI(main)와 웹 서버(FastAPI)가 같이 쓰는 함수."""
    a = argparse.Namespace(target=target, reps_per_set=reps_per_set, exercise=exercise,
                           session_id=session_id, fps=fps, verbose=verbose)
    t = df["time_s"].to_numpy() if "time_s" in df else df["frame"].to_numpy() / a.fps
    knee_raw = df["knee"].to_numpy(dtype=float)
    hip = df["hip"].to_numpy(dtype=float) if "hip" in df else np.full(len(df), np.nan)
    trunk = df["trunk"].to_numpy(dtype=float) if "trunk" in df else np.full(len(df), np.nan)

    # ---- 반복 감지 (pose_utils.RepCounter) ----
    rc = pu.RepCounter()
    reps = [r for r in (rc.update(k) for k in knee_raw) if r]

    # 회차별 지표
    rep_rows, events = [], []
    for r in reps:
        s, e = r["start_frame"], r["end_frame"]
        seg_t, seg_k = t[s:e + 1], knee_raw[s:e + 1]
        ok = ~np.isnan(seg_k)
        seg_t, seg_k = seg_t[ok], seg_k[ok]
        mf = r["min_frame"]
        floor = float(seg_k.min()) + BOTTOM_MARGIN if len(seg_k) else float("inf")
        if len(seg_k) > 1:
            dts = np.diff(seg_t, prepend=seg_t[0])
            bottom_hold = float(dts[seg_k <= floor].sum())
        else:
            bottom_hold = 0.0
        tr_seg = trunk[s:e + 1]
        rep_rows.append(dict(
            rep=r["rep"], start_s=float(t[s]), end_s=float(t[e]),
            start_frame=s, end_frame=e,
            min_knee=r["min_knee"],
            hip_at_min=None if np.isnan(hip[mf]) else float(hip[mf]),
            trunk_at_min=None if np.isnan(trunk[mf]) else float(trunk[mf]),
            trunk_max=None if np.isnan(tr_seg).all() else float(np.nanmax(tr_seg)),
            tremor=count_reversals(seg_k) >= TREMOR_REVERSALS if len(seg_k) else False,
            pauses=detect_pause(seg_t, seg_k, pu.DOWN_TH, floor) if len(seg_k) > 2 else [],
            bottom_hold_s=round(bottom_hold, 2),
        ))

    if a.verbose:
        print("회차  시작(s)  소요(s)  최저각  바닥체류(s)  흔들림  멈춤")
        for x in rep_rows:
            print(f"{x['rep']:>3}  {x['start_s']:>7.1f}  {x['end_s'] - x['start_s']:>6.1f}  {x['min_knee']:>6.1f}"
                  f"  {x['bottom_hold_s']:>10.2f}  {str(x['tremor']):>6}  {x['pauses']}")
        print()

    # ---- 전체 품질 지표 ----
    detected = ~np.isnan(knee_raw)
    missing_rate = float(1 - detected.mean()) if len(df) else 1.0
    vis_cols = [c for c in ("vis_hip", "vis_knee", "vis_ankle") if c in df]

    def pose_confidence(sub):
        """프레임 구간 sub(DataFrame)의 포즈 신뢰도 = (1 - 결측률) x 평균 가시성. 프레임이 없으면 None."""
        if len(sub) == 0:
            return None
        miss = float(sub["knee"].isna().mean())
        mv = float(sub[vis_cols].stack().mean()) if vis_cols else float("nan")
        return round((1 - miss) * (mv if not np.isnan(mv) else 1.0), 3)
    knee_filled = pd.Series(knee_raw).interpolate(limit_direction="both")
    # 떨림(jitter)은 '프레임 간 잡음'만 재야 하므로 앞뒤를 모두 쓰는 중앙 이동 중앙값과 비교한다.
    # (과거 프레임만 쓰면 빠른 동작에서 지연 오차가 잡음으로 섞여 값이 부풀려진다. step4와 같은 방식)
    jitter = float((knee_filled - knee_filled.rolling(pu.SMOOTH_WINDOW, center=True, min_periods=1).median()).std())

    # ---- 세트 분할 ----
    n = a.reps_per_set if a.reps_per_set > 0 else max(len(rep_rows), 1)
    chunks = [rep_rows[i:i + n] for i in range(0, len(rep_rows), n)] or [[]]

    set_summary = []
    for si, ch in enumerate(chunks, 1):
        mins = [x["min_knee"] for x in ch]
        hips = [x["hip_at_min"] for x in ch if x["hip_at_min"] is not None]
        t_rate = np.mean([x["tremor"] for x in ch]) if ch else 0.0
        p_rate = np.mean([bool(x["pauses"]) for x in ch]) if ch else 0.0
        jit_pen = 20 * min(1.0, jitter / JITTER_FULL_PENALTY)
        score = round(max(0.0, 100 - 40 * t_rate - 40 * p_rate - jit_pen), 1)
        row = dict(set=si, reps=len(ch))
        if a.target and ch:
            row["in_range_reps"] = int(sum(a.target[0] <= m <= a.target[1] for m in mins))
            # 한쪽 판정: 목표 깊이(= 목표 범위의 가운데) 이하까지 내려간 횟수. 더 깊이 앉아도 인정한다 (in_range_reps 와 다름).
            # 내각이라 숫자가 작을수록 깊다. in_range_reps 는 기존 코드(coach.py 등)가 쓰므로 그대로 두고 필드를 추가했다.
            row["reach_reps"] = int(sum(m <= (a.target[0] + a.target[1]) / 2 for m in mins))
        row["knee_angle"] = (dict(avg=round(float(np.mean(mins)), 1), min=float(min(mins)),
                                  max=float(max(mins))) if mins else None)
        row["hip_angle"] = dict(avg=round(float(np.mean(hips)), 1)) if hips else None
        # 몸통 기울기(수직선 기준, 0°=곧게 섬, 방향 구분 없음): avg = 회차별 바닥 지점 값의 평균, max = 세트 중 최대.
        # 값만 제공한다. '과도한 숙임' 판단 기준은 정해지지 않았으며 코칭 파트와 합의 필요. 측정 불가면 null.
        tr_bottom = [x["trunk_at_min"] for x in ch if x["trunk_at_min"] is not None]
        tr_max = [x["trunk_max"] for x in ch if x["trunk_max"] is not None]
        row["trunk_angle"] = (dict(avg=round(float(np.mean(tr_bottom)), 1) if tr_bottom else None,
                                   max=round(float(max(tr_max)), 1))
                              if tr_max else None)
        row["stability_score"] = score          # 우리 파트 추가 제안 (0~100)
        # 세트별 포즈 신뢰도: 이 세트의 첫 회차 시작 ~ 마지막 회차 끝 프레임만으로 계산 (회차가 없으면 null)
        row["pose_confidence"] = (pose_confidence(df.iloc[ch[0]["start_frame"]:ch[-1]["end_frame"] + 1])
                                  if ch else None)
        # 회차별 최저 무릎각 (개인화 모듈 입력). rep 번호는 events 와 같은 전체 기준 번호
        row["reps_detail"] = [dict(rep=x["rep"], min_knee=round(float(x["min_knee"]), 1)) for x in ch]
        set_summary.append(row)
        for x in ch:
            if x["tremor"]:
                events.append(dict(set=si, rep=x["rep"], type="tremor", joint="knee",
                                   angle=round(x["min_knee"])))
            for _, dur in x["pauses"]:
                events.append(dict(set=si, rep=x["rep"], type="pause", joint="knee",
                                   duration_s=dur))

    out = dict(
        session_id=a.session_id,
        exercise=a.exercise,
        angle_definition="interior",            # 서 있으면 180도 (내각)
        target=dict(joint="knee", angle_range_deg=list(a.target)) if a.target else None,
        set_summary=set_summary,
        events=events,
        quality=dict(frames=int(len(df)), missing_rate=round(missing_rate, 3),
                     jitter_deg=round(jitter, 2)),
    )
    return out


if __name__ == "__main__":
    main()
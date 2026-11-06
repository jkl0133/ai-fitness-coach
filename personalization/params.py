"""params.py
개인화 알고리즘의 조정 가능한 파라미터. 다른 개인화 파일을 import 하지 않는다.

단위: ROM·각도는 도(degree), 달성률은 0~1, 안정성 점수는 0~100, 신뢰도는 0~1.
수치는 모두 프로토타입 시작값(초기값, 조정 대상)이며 의학적 근거가 있는 값이 아니다.
시뮬레이션·실제 데이터로 확정한다.
"""
import json


DEFAULT_PARAMS = dict(

    # ---- 목표 출력 ----
    angle_tol_deg=5.0,            # 목표 무릎각 ± 허용폭 -> angle_range_deg

    # ---- 초기 개인화 ----
    calib_min_reps=5,             # 캘리브레이션에 필요한 최소 유효 반복 수
    default_target_rom=60.0,      # 데이터 부족 시 기본 목표 ROM (무릎각 120°)
    cap_margin_rom=10.0,          # 목표 확장 상한 = stable_rom + 이 값
    abs_min_rom=55.0,             # 목표 ROM 절대 하한 (무릎각 125°)
                                  # 반복 감지(fitcue-data RepCounter)는 무릎각이 130° 보다 작아져야 반복으로 센다.
                                  # 목표를 정확히 130° 로 두면 목표대로 앉아도 측정 흔들림 때문에 대부분 세지지 않으므로
                                  # 5° 여유를 둔다. 반복 기준이 바뀌면 (180 - 새 기준 각도 + 5) 로 맞춘다.
    abs_max_rom=100.0,            # 목표 ROM 절대 상한 (무릎각 80°)

    # ---- stable_rom ----
    stable_min_stability=70.0,    # 이 점수 이상인 세트의 반복만 stable_rom 에 반영
    max_stable_rom_increase=3.0,  # stable_rom 이 한 세트에서 올라갈 수 있는 최대량

    # ---- 안전 조건 ----
    pose_conf_min=0.6,            # 미만이면 세트를 개인화 계산에서 제외(excluded)
    pain_unknown_blocks_increase=True,  # 통증 미입력(None)이면 목표 증가 금지
                                        # (앱은 사용자가 아무것도 안 누르면 0 을 보내는 것을 전제로 함)

    # ---- 앱 통증 입력(0~10) -> 개인화 통증(0/1/2) ----
    # 앱은 0~10 으로 받아 LLM 코칭에는 그대로 넘기고, 개인화에는 아래 기준으로 바꿔 넣는다.
    pain_scale_discomfort_min=1,  # 이 값 이상이면 1 (약간 불편)
    pain_scale_stop_min=4,        # 이 값 이상이면 2 (통증, 중단). LLM coach.py 의 중단 기준(4)과 같게 맞춤

    # ---- 통증 상한 ----
    # 통증이 보고된 세트의 목표(target_rom_used)에서 여유를 뺀 값을 상한으로 기억한다.
    # 측정한 통증 발생 각도가 아니라 '통증이 보고된 세트의 목표를 기준으로 정한 제한'이다.
    # 새 보고로 느슨해지지 않고(min), 자동으로 풀리지 않는다. 초기화는 clear_pain_ceiling.
    pain_ceiling_enabled=True,    # False 면 상한을 기억하지 않고, 통증 세트에서 pain_ceiling_margin 만큼 한 번만 감소
    pain_ceiling_margin=2.0,      # 불편함(1) 보고 시 상한 = 그 세트의 목표 - 이 값
    pain_stop_ceiling_margin=4.0, # 통증(2) 보고 시 상한 = 그 세트의 목표 - 이 값
    pain_ceiling_floor_rom=5.0,   # 상한이 이보다 낮아지지 않음 (목표는 0보다 커야 함)

    # ---- 목표 도달 비율 + 부족량 ----
    # 평균 달성률이 높아 보여도, 반복이 거의 목표에 닿지 않고 차이도 크면 '목표가 과하다'는 신호로 본다.
    reach_rule_enabled=True,
    reach_min_reps=5,             # 유효 반복이 이 수 이상일 때만 판단
    reach_rate_min=0.2,           # 목표 도달 비율 = 도달 반복 / 유효 반복 이 이 값 미만이고
    reach_shortfall_min_rom=3.0,  # 부족량 = 목표 - 반복 ROM 중앙값 이 이 값 이상이면
    reach_decrease_rom=1.0,       # 변화량을 최소 이만큼 감소로 (연속 감소 조건은 그대로 적용)

    # ---- 최근 세트 경향 ----
    # 연속 여부는 각 방식(규칙·퍼지)이 낸 변화량의 '방향'으로 센다. excluded 세트는 건너뛴다.
    history_size=5,               # 상태에 보관할 최근 세트 이력 수
    progress_streak=2,            # 증가 방향 세트가 이 수만큼 연속일 때만 증가
    regress_streak=2,             # 감소 방향 세트가 이 수만큼 연속일 때만 감소
    trend_deadband=0.1,           # 변화량 절댓값이 이 값 이하면 '방향 없음'으로 봄
    severe_stability=30.0,        # 안정성이 이 값 미만이면 연속 여부와 관계없이 즉시 감소 허용
                                  # (퍼지 '안정성 낮음'이 확실해지는 30 과 맞춤)

    # ---- 규칙 기반 / 0차 Sugeno 공통 출력값 (ROM 변화량, 도) ----
    out_decrease=-2.0,
    out_small_decrease=-1.0,
    out_maintain=0.0,
    out_small_increase=2.0,

    # ---- 규칙 기반 임계값 (퍼지 소속함수의 경계 중간쯤에 맞춤) ----
    rule_achievement_low=0.75,    # 미만이면 '달성률 낮음'
    rule_achievement_high=0.95,   # 이상이면 '달성률 높음'
    rule_stability_low=50.0,      # 미만이면 '안정성 낮음'
    rule_stability_high=85.0,     # 이상이면 '안정성 높음'

    # ---- 퍼지 소속함수 꼭짓점 ----
    # 사다리꼴 (a, b, c, d): a~b 상승, b~c 소속도 1, c~d 하강. 낮음+보통+높음 = 1 이 되도록 맞물림.
    # 증가·감소 모두 보수적으로 설정:
    #   - 안정성이 50~60 정도로 조금 흔들린 것은 '낮음'으로 보지 않는다 (잘하던 사람의 일시적 흔들림 -> 유지)
    #   - 증가는 달성률 0.95·안정성 95 이상일 때 확실해진다
    # 조사 문서 예시(0.85·78 -> +0.8)를 재현하는 원래 꼭짓점은 test_autoreg.py 의 DOC_EXAMPLE_PARAMS 에 있다.
    mf_achievement=dict(
        low=(0.0, 0.0, 0.60, 0.75),
        mid=(0.60, 0.75, 0.85, 0.95),
        high=(0.85, 0.95, 1.0, 1.0),
    ),
    mf_stability=dict(
        low=(0.0, 0.0, 30.0, 50.0),
        mid=(30.0, 50.0, 75.0, 95.0),
        high=(75.0, 95.0, 100.0, 100.0),
    ),
)


def make_params(**overrides):
    """DEFAULT_PARAMS 복사본에 일부 값만 바꿔 반환. 없는 이름이면 KeyError (오타 방지)."""

    unknown = set(overrides) - set(DEFAULT_PARAMS)

    if unknown:
        raise KeyError(f"알 수 없는 파라미터: {sorted(unknown)}")

    params = json.loads(json.dumps(DEFAULT_PARAMS))   # 중첩 dict까지 복사
    params.update(overrides)

    return params

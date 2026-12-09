"""
KBO 타순 최적화 엔진
====================
1) 마르코프 체인 '정확' 기대득점                -> 분산 0, 라인업 1개당 ~0.4ms
2) 주자 신원까지 추적하는 '정확' 마르코프        -> IdEvaluator (아래 설명)
3) 몬테카를로 시뮬레이터                       -> 득점 분포·승률이 필요할 때
4) 9! = 362,880 전수 탐색

상태 인코딩 (1번, 24상태)
  state = outs*8 + bases
  bases = 3bit mask (bit0=1루, bit1=2루, bit2=3루), 0~7
  outs in {0,1,2}  ->  state 0~23,  state 24 = 이닝 종료(3아웃)

상태 인코딩 (2번, 66상태)  ★ IdEvaluator
  state = (outs, d1, d2, d3)
  dj = 그 베이스 주자가 '몇 타석 전에 타석에 섰는가'. 0 = 빈 베이스.
  현재 타자는 거리 0, 한 타석 지나면 모든 거리가 +1.
  거리 d 의 주자 = 라인업에서 (현재타자 - d) mod 9.

  24상태 마르코프는 '주자 있음/없음' 만 알기 때문에, 누가 나가 있는지
  모릅니다. 그래서 선수별 주루능력을 넣으려면 9명 파라미터를 평균내는
  수밖에 없었고, 그러면 '발 빠른 선수를 어디 두는가' 라는 질문 자체가
  모델에서 사라집니다. 66상태는 그 정보를 되살립니다.

  거리 상한이 5 인 이유: 선행주자가 출루한 뒤 지금까지 지나간 타자는
  '다른 주자 수(<=2) + 그동안의 아웃(<=2)' 이하이므로 최대 4명.
  따라서 거리는 5 를 넘지 못하고 상태공간이 66 개로 닫힙니다.

  MC 를 쓰지 않는 이유: 같은 seed 를 줘도 타순이 바뀌면 난수 소비 패턴이
  달라져 공통난수가 걸리지 않습니다(실측 상관 0.10). 상위권 타순끼리의
  차이는 시즌 0.1점 수준인데 경기당 SD 가 2.7 이라, 그 차이를 분해하려면
  후보 하나당 1,000만 경기가 필요합니다. 정확 계산이 유일한 답입니다.

이 파일의 진루 파라미터는 전부 '대체값' 입니다. 실제로 쓰는 값은
노트북 2부에서 네이버 투구 데이터 3년(2024~2026) 실측으로 만듭니다.

규칙 (근거와 결정 기록: 결과/규칙감사_2026.md)
  확률벡터 제외   타격방해·고의4구·희생 시도(주자 있고 2아웃 전의 번트) — 기록은 유지
  4루타(4B)       그라운드홈런 — 기록은 홈런, 엔진은 HR 과 다른 결과(진루는 같음, 10-12)
                  rates_from_counts(excl=excl_from_row(row)). 기습번트(주자 없음·2아웃)는 남김   B2
  고의4구         1루 빈 득점권에서만 타자별 ibb 로 볼넷 전이 (OutsOR.ibb)                       B13
  실책·전원세이프 야수선택 → 타자 아웃 간주                          파라미터 0 (measure_fcroe)
  야수선택(주자 아웃)·병살은 실측, 병살은 누가 아웃되는지 상황별 실측  dp12_* dp123_*
  주루사 — 안타·태그업에서 한 베이스 더 노리다 아웃                    *_outc
  1루주자 태그업                                                  t12 t12_i
  도루 — 타석 전, 주자별 시도율·성공률, 실패는 도루사 (3아웃이면 OVER0)   sb_* sb2_*
  태그 플레이로 끝난 3아웃 전의 득점은 유지 (포스·병살은 무효)
  낫아웃 실책·다른주자 수비 출루 → K, 병살타로 출루 → 병살(dp12_r12c), 희생번트
  야수선택 전원세이프 → 희생번트 — 판정기(_1_outcomes)·수집기(_1_naver_batters) 쪽.
  전이 규칙은 outcome_transitions(24상태)·trans_id(66상태) 두 곳. MC 둘은 trans_id_pa 표본추출.
  상태 전이는 pa_transitions / trans_id_pa (고의4구 + 타석 전 도루 + 타석 결과) 를 쓰십시오.
"""

import numpy as np
from dataclasses import dataclass, fields

N_STATE = 24
OVER = 24
# HBP(사구)는 맨 뒤에 붙입니다 — 앞 인덱스를 그대로 둬야 _OCI·searchsorted 를
# 쓰는 시뮬레이터가 안 깨집니다. 진루 구조는 BB 와 같지만, 타자의 능력으로는
# 다른 사건이라 확률벡터에서 따로 셉니다(합치면 선수별 사구 성향이 사라집니다).
OUTCOMES = ("K", "GO", "FO", "BB", "1Bi", "1B", "2B", "3B", "HR", "K1B", "FOi",
            "HBP", "IBB", "CI", "4B")
#                        ^^ 외야 뜬공           ^^^^^ 내야안타. 전 주자 한 베이스만.
#                                                            ^^^^^ 낫아웃 출루.
#                                                                     ^^^^^ 내야 뜬공
# K1B = 삼진이면서 타자가 1루에 선 타석(낫아웃). 기록은 삼진·타수이지만
# 루상에는 주자가 남으므로 K 로 뭉치면 그 주자가 사라집니다.
#
# FO / FOi = 뜬공아웃을 야수 위치로 쪼갠 것입니다. 원문 텍스트에 야수가
# 그대로 적혀 있어 갈라집니다("중견수 플라이 아웃" vs "유격수 라인드라이브
# 아웃"). 3년 실측(2아웃 미만):
#       외야 뜬공  3루주자 득점 0.824   2루주자 3루 0.310
#       내야 뜬공  3루주자 득점 0.014   2루주자 3루 0.004
# 한 덩어리로 두면 0.588 / 0.218 이 되어 내야 뜬공에 희생플라이 확률이
# 붙고 외야 뜬공은 반대로 과소평가됩니다. 내야 뜬공은 전체 뜬공의 31%.
# 타자별 내야뜬공 비율도 0.15~0.39 로 2.6배 벌어지므로(2026 규정급 62명)
# 결과벡터에서 갈라야 타자별 차이가 살아납니다.
#
# IBB(고의4구) · CI(타격방해)도 맨 뒤에 붙였습니다. 진루 규칙은 BB 와 같지만
# 타자의 능력으로는 다른 사건이고, 분석 벡터에서는 0 입니다(고의4구는 AdvParams.ibb 로 재투입).
#
# 야수선택(FC)과 실책출루(ROE)는 결과벡터에 넣지 않습니다. 둘 다 '타구를 어디로
# 쳤는가'가 아니라 '그 타구를 수비가 어떻게 처리했는가'라서, 땅볼(GO)/뜬공(FO)
# 안의 갈래로 둡니다 — 병살(gidp)과 같은 취급입니다(3년 실측 FC 4,992 · ROE 1,445 타석).
# AdvParams 의 fc / fc_nf / roe_gf / roe_gn / roe_f / g2_safe 를 보십시오.
#
# 4B(4루타, 10-12 사용자) = 그라운드홈런(인사이드 파크). 기록(공식)은 홈런이지만 담장을 넘긴 게 아니라
# 홈런(HR)과 다른 결과로 따로 셉니다 — 진루는 홈런과 같음(주자 전원 + 타자 득점). 선수 값 · 수축 · log5 도
# 다른 결과와 같습니다. 3시즌 12건이라 선수 사이 차이의 대부분은 표본 잡음입니다.
#
# 새 결과는 tuple 끝에 붙입니다 — 앞쪽 순서에 의존하는 코드가 깨지지 않게.


# ---------------------------------------------------------------- 진루 파라미터
@dataclass
class AdvParams:
    """
    진루 파라미터. 여기 적힌 값은 어디까지나 대체값이고, 실제로 쓰는 값은
    노트북 2부에서 네이버 투구 데이터 3년(2024~2026) 실측으로 산출합니다.

    ⚠️ 산출은 _3_baserun_actual.py 가 합니다. 분모를 on_1b/2b/3b 로 직접 세므로
       STATIZ 방식에서 필요하던 분모 보정계수·내야안타 보정이 전부 없습니다.
       (STATIZ N/% 역산을 쓰던 _3_baserunning.py 는 은퇴했습니다.)

       땅볼 진루는 포스 여부로 갈립니다. 포스는 규칙상 확률 1.0 이고,
       비포스만 g23_free / g34_free 로 판정합니다.

    ⚠️ 이 값들은 '아웃카운트를 통합한' 기준값입니다. 아웃카운트별 보정은
       OutsOR 이 오즈비로 따로 겁니다 (by_outs 참고). 안타 계열은 2아웃에서
       주자가 훨씬 적극적이라 통합값 하나로는 못 맞춥니다 — 실측으로
       2루주자 단타 득점이 0아웃 0.491 / 2아웃 0.884 입니다.

    gidp 는 '땅볼아웃 중 병살 비율'이지 '병살 기회당 병살률'(≈0.10)이 아닙니다.
    선수별 값은 _3_baserun_actual.build_params() / estimate_gidp() 로 생성하세요.
    """
    s1_to3:   float = 0.281  # 외야단타: 1루주자 -> 3루 이상
    s2_score: float = 0.694  # 외야단타: 2루주자 -> 득점
    d1_score: float = 0.380  # 2루타: 1루주자 -> 득점
    gidp:     float = 0.372  # 병살 (1루주자 有 & 2아웃 미만 땅볼 전체 중 병살)
                             # ⚠️ 분모가 '땅볼아웃'에서 '땅볼 전체(야수선택·실책
                             # 출루 포함)'로 바뀌었습니다. fc/roe_gf 와 같은 분모라
                             # gidp + fc + roe_gf + 평범한땅볼 = 1 이 됩니다.
                             # 3년 실측 2,946 / 7,912 = 0.3723.
                             # 2026 LG 실측(118경기): GDP 합 86 / 분모 합 228.3 = 0.377
                             # (이재원 포함. 그는 병살 0 / 병살상황 20 이라 빼면 값이 부풀음)
                             # 분모 = 선수별 (병살상황 x 그 선수의 땅볼아웃 비율) 합
                             # 주의: STATIZ 가 보여주는 8.4% 는 '병살 기회당 병살률'
                             # (86/1018)로 분모가 다릅니다. 그 값을 넣으면 안 됩니다.
    # 땅볼아웃 시 주자 진루.
    # 포스 상황(뒤 베이스가 모두 차 있음)은 규칙상 진루가 강제되므로 확률 1.0 고정.
    #   1루주자      : 타자가 주자가 되므로 항상 포스
    #   2루주자      : 1루가 차 있을 때만 포스
    #   3루주자      : 만루일 때만 포스
    # 아래 두 값은 '포스가 아닐 때' 자발적으로 진루하는 확률.
    g23_free: float = 0.649  # 비포스 2루주자 -> 3루 (우측 땅볼 등)
    g34_free: float = 0.650  # 비포스 3루주자 -> 득점
                             # 3년 실측값(병살 타석 제외, 2아웃 미만).
    # 뜬공아웃. 야수 위치로 FO(외야) / FOi(내야) 를 갈랐습니다.
    sac_fly:  float = 0.824  # 외야 뜬공: 3루주자 태그업 득점 (2아웃 미만)
    tag23:    float = 0.310  # 외야 뜬공: 2루주자 태그업 3루 진루 (2아웃 미만)
    sac_fly_i: float = 0.014  # 내야 뜬공: 3루주자 득점. 3년 실측 9/640.
    # ---- 야수선택(FC) · 실책출루(ROE) ------------------------------------
    # 땅볼은 세 구간으로 갈립니다(3년 실측 · _3_baserun_actual.measure_fcroe).
    #   ① 2아웃            g2_safe 로 타자가 살아 이닝이 이어짐(실책+전원세이프)
    #   ② 포스(1루주자 有) gidp / fc / roe_gf / 나머지 평범한 땅볼아웃
    #   ③ 비포스(1루 빔)   fc_nf / roe_gn / 나머지 평범한 땅볼아웃
    # 세 값 다 같은 분모(그 구간의 땅볼 전체)를 씁니다. 아웃카운트로 더 쪼개면
    # 0아웃/1아웃 차가 gidp .363/.379 · fc .400/.375 로 미미해서 보정하지
    # 않습니다(OutsOR 미등록).
    fc:        float = 0.385  # 포스 땅볼 중 야수선택 (타자 살고 주자 아웃)
    fc_nf:     float = 0.015  # 비포스 땅볼 중 야수선택 (선행주자 태그아웃)
    fc_noout:  float = 0.127  # 야수선택 중 아웃이 아예 안 난 비율 (전원 세이프)
    fc_lead:   float = 0.158  # 1·2루에서 1루주자 대신 2루주자를 3루에서 잡는 비율
    fc_home:   float = 0.513  # 만루에서 3루주자를 홈에서 잡는 비율
    fc_home13: float = 0.228  # 1·3루에서 3루주자를 홈에서 잡는 비율
    roe_gf:    float = 0.012  # 포스 땅볼 중 실책출루
    roe_gn:    float = 0.045  # 비포스 땅볼 중 실책출루
    roe_f:     float = 0.003  # 뜬공 중 실책출루 (3년 119/38,288)
    g2_safe:   float = 0.041  # 2아웃 땅볼 중 타자가 살아 이닝이 이어지는 비율
    # 살아남은 뒤 주자 진루. 규칙상 밀리는 것이 기본이고 아래는 한 칸 더 가는 쪽.
    roe_x2:    float = 0.102  # 타자가 2루까지 (1루가 빌 때만)
    roe_1to3:  float = 0.170  # 1루주자가 3루까지
    roe_2home: float = 0.413  # 2루주자가 득점
    # ---- 아래 셋은 파생값입니다. 직접 넣지 마십시오(__post_init__ 가 덮어씁니다).
    # 66상태 기호층(_Sym)이 '파라미터 하나의 곱'과 '1 - 파라미터 하나' 만 표현할
    # 수 있어서, 땅볼 4분할을 조건부 확률의 사슬로 다시 씁니다.
    #   실책        roe
    #   야수선택    (1-roe) * fc_c
    #   병살        (1-roe) * (1-fc_c) * gidp_c
    #   땅볼아웃    (1-roe) * (1-fc_c) * (1-gidp_c)
    # 위 네 개를 더하면 정확히 1 이고, 각각이 fc / gidp 의 '몫' 값과 같아집니다.
    fc_c:     float = 0.0     # = fc / (1 - roe_gf)
    fc_nf_c:  float = 0.0     # = fc_nf / (1 - roe_gn)
    gidp_c:   float = 0.0     # = gidp / ((1 - roe_gf) * (1 - fc_c))
    tag23_i:   float = 0.004  # 내야 뜬공: 2루주자 3루. 3년 실측 5/1281.
                              # 0 이 아닌 이유 — '유격수 희생플라이' 3건,
                              # '2루수 희생플라이' 6건이 실제로 있습니다.
                              # 내야 뜬공은 주자 본인의 능력이 아니라 타구가
                              # 막는 것이라 선수별로 나누지 않고 리그 공통입니다.
    # ================================================================
    # 주루사·태그업·병살 구성·도루·고의4구 항목(결과/규칙감사_2026.md). 기본값은
    # 2024~2026 3시즌 리그 실측이고, 실제 값은 _3_baserun_actual 이 다시 잽니다.
    # ---- 주루사(A5·A6·A8): '목표 베이스에 못 갔을 때 아웃된 비율' (조건부)
    #   P(진루) = p,  P(아웃) = (1-p)·outc,  P(제자리) = (1-p)(1-outc)
    #   66상태 기호층이 '파라미터 하나의 곱 · 1 - 하나' 만 표현하므로 사슬형.
    #   아웃이 3아웃이면 그 전에 들어온 득점은 유지됩니다(태그 플레이 — 규칙 5.08).
    s2_outc:  float = 0.093   # 외야단타: 2루주자가 득점 못 했을 때 홈에서 아웃
    s1_outc:  float = 0.011   # 외야단타: 1루주자가 3루 못 갔을 때 3루에서 아웃
    d1_outc:  float = 0.060   # 2루타: 1루주자가 득점 못 했을 때 홈에서 아웃
    sf_outc:  float = 0.100   # 외야 뜬공: 3루주자 태그업 실패 중 홈에서 아웃
    t23_outc: float = 0.010   # 외야 뜬공: 2루주자 태그업 실패 중 3루에서 아웃
    t12:      float = 0.018   # 외야 뜬공: 1루주자 태그업 2루 (2아웃 미만, 2루 빔) 3년 90/5022
    t12_i:    float = 0.002   # 내야 뜬공: 같은 것. 3년 6/2717
    t12_outc: float = 0.010   # 1루주자 태그업 실패 중 2루에서 아웃
    # ---- 병살 구성(A13): 병살이 났을 때 누가 아웃되는가 (리그 공통, 조건부 사슬)
    #   1·2루: 삼중살 tp → (아니면) 1·2루주자 아웃·타자 1루 r12 → (아니면) 타자+2루주자 r2
    #          → 나머지 타자+1루주자.      3년 실측 0.8 / 3.0 / 8.3 / 87.6 %
    #   만루:  타자+3루주자(홈-1루) home → (아니면) 타자+2루주자(3루 포스) r2
    #          → 나머지 타자+1루주자.      3년 실측 21.1 / 5.2 / 71.1 %
    dp12_tpc:   float = 0.008
    dp12_r12c:  float = 0.030
    dp12_r2c:   float = 0.086
    dp123_homec: float = 0.211
    dp123_r2c:   float = 0.066
    # ---- 도루(A19): 타석 전에 주자가 뛴다. 시도율은 '기회(타석) 당', 실패 = 도루사.
    #   sb_*  1루주자 → 2루 (2루가 비었을 때). 주자별 실측.
    #   sb2_* 2루주자 → 3루 (3루가 비었을 때). 리그 공통.
    #   홈스틸·이중도루는 넣지 않습니다. 도루사가 3아웃이면 타석 전에 이닝이
    #   끝나므로 그 타자가 다음 이닝 선두타자가 됩니다(OVER0).
    sb_try:   float = 0.045
    sb_safe:  float = 0.760
    sb2_try:  float = 0.006
    sb2_safe: float = 0.800
    # ---- 시간차 플레이(A17): 태그 플레이로 3아웃이 날 때 '그 전에 홈을 밟은' 득점이
    #   인정될 확률. 규칙 5.08⒜ — 득점이 3아웃보다 먼저였는지가 기준.
    #   3시즌 실측: 2아웃·3루주자·안타에서 다른 주자가 태그아웃된 45건 중 45건 득점 인정.
    tp_ok:    float = 1.0
    # ---- 고의4구(B13): 타자 확률벡터에서는 빼고('자유 타격' 벡터), **1루가 빈 득점권**
    #   (2루·3루·2·3루 — 3시즌 고의4구 468건 중 369건 = 79%) 에서만 이 비율만큼 볼넷
    #   전이를 섞습니다. 분모는 그 상황의 타석. 타자(슬롯 0) 파라미터이고 주자로
    #   나가 있을 때는 쓰지 않습니다. 선수별 실측(_3_baserun_actual, k 수축 — 값은 공개본에서 뺌).
    #   아웃카운트 의존이 커서(0아웃 .003 / 1아웃 .024 / 2아웃 .023) OutsOR.ibb 로 보정.
    #   이닝·점수차 의존(7회 이후 76%)은 근사로 무시. 리그 369/18,195.
    ibb:      float = 0.020

    def __post_init__(self):
        """fc / gidp '몫' 값을 조건부 사슬로 환산합니다."""
        def _d(num, den):
            if not isinstance(num, float) or not isinstance(den, float):
                return num                      # 기호 파라미터는 손대지 않음
            if den <= 0.0:
                return 0.0
            return min(max(num / den, 0.0), 1.0)
        object.__setattr__(self, "fc_c",    _d(self.fc,    1.0 - self.roe_gf))
        object.__setattr__(self, "fc_nf_c", _d(self.fc_nf, 1.0 - self.roe_gn))
        object.__setattr__(self, "gidp_c",
                           _d(self.gidp, (1.0 - self.roe_gf) * (1.0 - self.fc_c)))


# 아웃카운트별 오즈비 배율.
#   p_adj = m*p / (1 - p + m*p)     (오즈 공간에서 곱하므로 0~1 밖으로 안 나감)
# 왜 곱셈이 아니라 오즈비인가: sac_fly 0.824 에 1.18 을 곱하면 0.97 이 되어
# 확률이 터집니다. 오즈비는 1 에 가까운 값을 1 쪽으로만 밀어 안전합니다.
# 왜 선수별로 안 쪼개는가: 아웃카운트까지 나누면 항목당 기회가 3분의 1로
# 줄어 대부분 리그평균으로 수축돼버립니다. 아웃카운트 효과는 리그 공통으로
# 잡고 선수별 기본값에 곱하는 편이 표본을 아끼면서 행동 차이를 살립니다.
@dataclass
class OutsOR:
    """(0아웃, 1아웃, 2아웃) 오즈비. 3년 실측. 2아웃이 무의미한 항목은 1.0.

    2아웃 항목이 1.0 인 이유:
      tag23 / sac_fly — 2아웃 뜬공은 그 자체로 이닝 종료라 태그업이 없음
      g23_free / g34_free — 2아웃 땅볼도 이닝 종료 (엔진이 따로 처리)
    """
    s1_to3:   tuple = (0.774, 0.767, 1.451)   # 0.232 / 0.231 / 0.362
    s2_score: tuple = (0.425, 0.610, 3.369)   # 0.491 / 0.581 / 0.884
    d1_score: tuple = (0.660, 0.665, 1.770)   # 0.288 / 0.289 / 0.520
    tag23:    tuple = (1.487, 0.837, 1.0)     # 0.400 / 0.273 /   -
    sac_fly:  tuple = (1.180, 0.947, 1.0)     # 0.847 / 0.816 /   -
    g23_free: tuple = (1.040, 0.983, 1.0)     # 0.658 / 0.645 /   -
    g34_free: tuple = (0.741, 1.127, 1.0)     # 0.579 / 0.677 /   -
    # 내야 뜬공은 기회가 640/1281 뿐이고 값이 0.014/0.004 라 아웃카운트로
    # 더 쪼개면 전부 0 이 됩니다. 보정하지 않습니다.
    sac_fly_i: tuple = (1.0, 1.0, 1.0)
    tag23_i:   tuple = (1.0, 1.0, 1.0)
    # 도루 시도율의 아웃카운트 차이 (2아웃에 더 뛰는가). build_outs_or 가 잽니다.
    sb_try:    tuple = (1.0, 1.0, 1.0)
    t12:       tuple = (1.0, 1.0, 1.0)
    # 고의4구는 0아웃에 거의 없고 1·2아웃에 몰립니다 (3시즌 1루 빈 득점권:
    # 0아웃 8/2,699 · 1아웃 169/7,009 · 2아웃 192/8,487). build_outs_or 가 다시 잽니다.
    ibb:       tuple = (0.144, 1.194, 1.118)


_OR_FIELDS = ("s1_to3", "s2_score", "d1_score", "tag23", "sac_fly",
              "g23_free", "g34_free", "sac_fly_i", "tag23_i", "sb_try", "t12", "ibb")


def _adj(p, m):
    """오즈비 m 을 확률 p 에 적용."""
    if m == 1.0 or p <= 0.0 or p >= 1.0:
        return p
    return m * p / (1.0 - p + m * p)


def by_outs(P, OR: "OutsOR | None" = OutsOR()):
    """AdvParams 하나 -> 아웃카운트별 3개 [P0, P1, P2].

    엔진 hot path 에서 매번 오즈비를 계산하지 않도록 미리 펼쳐둡니다.
    OR=None 이면 보정 없이 같은 값 3개를 돌려줍니다.
    """
    if OR is None:
        return (P, P, P)
    out = []
    for oc in range(3):
        kw = {f.name: getattr(P, f.name) for f in fields(P)}
        for k in _OR_FIELDS:
            if k in kw:
                kw[k] = _adj(kw[k], getattr(OR, k)[oc])
        out.append(AdvParams(**kw))
    return tuple(out)


def _is_advparams(P):
    """AdvParams 인가 — `isinstance` 대신 클래스 이름으로 봅니다.

    노트북이 `importlib.reload(_3_engine)` 를 하면 AdvParams 가 **새 클래스**가
    됩니다. 그 전에 만들어 둔 인스턴스(다른 셀의 파라미터, 이 모듈의 기본
    인자 객체)는 옛 클래스 소속이라 `isinstance` 가 False 를 돌려주고,
    "'AdvParams' object is not iterable" 로 엉뚱한 자리에서 죽습니다.
    reload 는 정상적인 작업 흐름이므로, 판정을 이름 기준으로 바꿔 견딥니다.
    """
    return type(P).__name__ == "AdvParams"


def _norm_params(P, OR=OutsOR()):
    """P 를 '아웃카운트별 3개' 형태로 정규화.

    받을 수 있는 형태
      AdvParams            -> by_outs 로 펼침
      길이 3 시퀀스         -> 그대로 (이미 펼쳐진 것)
    """
    if _is_advparams(P):
        return by_outs(P, OR)
    if len(P) == 3 and all(_is_advparams(x) for x in P):
        return tuple(P)
    raise TypeError("AdvParams 하나 또는 AdvParams 3개 시퀀스여야 합니다")


def _bits(b):
    return b & 1, (b >> 1) & 1, (b >> 2) & 1


def _pack(b1, b2, b3):
    return b1 | (b2 << 1) | (b3 << 2)


OVER0 = N_STATE + 1            # 타석 전(도루사 3아웃)에 이닝 종료 — 다음 이닝 선두는 같은 타자


def outcome_transitions(bases, outs, oc, P):
    """(확률, 다음상태, 그 타석에서 난 득점) 리스트 반환.

    P: AdvParams 하나(아웃카운트 보정 없음) 또는
       by_outs() 가 펼친 3개 시퀀스(권장). 후자면 outs 에 맞는 것을 씁니다.

    규칙(결과/규칙감사_2026.md):
      · 주루사(A5·A6·A8) — 안타·태그업에서 한 베이스 더 노리다 아웃된 주자를
        '제자리' 가 아니라 아웃으로 (s2_outc 등 조건부 아웃 파라미터).
      · 1루주자 태그업(A8) — t12 / t12_i. 2루가 비어야(또는 2루주자가 3루로 간 뒤).
      · 병살 구성(A13) — 만루·1·2루에서 누가 아웃되는지 실측 사슬(dp12_*, dp123_*).
      · 실책·전원세이프 야수선택(A9·A10·A15) — 파라미터를 0 으로 두어 타자 아웃.
        코드 경로는 남겨 두었습니다(roe_*·g2_safe·fc_noout).
      · 태그 플레이로 3아웃이 나면 그 전에 들어온 득점은 유지합니다(규칙 5.08⒜의
        예외는 포스아웃·타자주자 1루 아웃뿐). 포스·병살로 끝나면 득점 무효.
    도루는 이 함수가 아니라 pre_pa_transitions / pa_transitions 가 타석 전에 처리합니다.
    """
    if _is_advparams(P):
        P = (P, P, P)
    Po = P[outs]
    b1, b2, b3 = _bits(bases)
    res = []

    def add(pr, nb1, nb2, nb3, nouts, runs, tag=False):
        if pr <= 0:
            return
        if nouts >= 3:
            if tag and runs:
                # 시간차 플레이: 득점이 3아웃보다 먼저였을 확률 tp_ok 만큼 인정 (A17)
                res.append((pr * Po.tp_ok, OVER, runs))
                res.append((pr * (1 - Po.tp_ok), OVER, 0))
            else:
                res.append((pr, OVER, 0))
        else:
            res.append((pr, nouts * 8 + _pack(nb1, nb2, nb3), runs))

    def reach(nouts):
        """아웃이 안 나고 타자가 살아남는 플레이 — 실책출루 · 전원세이프 야수선택.
        (타순 엔진 설정에서는 roe_*=fc_noout=0 이라 질량이 0 입니다.)
        주자는 규칙상 밀려 한 베이스씩 갑니다(3루주자는 득점). 한 칸 더 가는
        쪽만 roe_1to3 / roe_2home / roe_x2 로 실측값을 씁니다.
        """
        out_, r0 = [], (1 if b3 else 0)
        br2 = ([(Po.roe_2home, 1, 0), (1 - Po.roe_2home, 0, 1)] if b2
               else [(1.0, 0, 0)])
        for p2, r2, o3 in br2:
            br1 = (([(1.0, 0, 1)] if o3 else
                    [(Po.roe_1to3, 1, 0), (1 - Po.roe_1to3, 0, 1)]) if b1
                   else [(1.0, 0, 0)])
            for p1, t3, t2 in br1:
                n3, n2, rr = (o3 or t3), t2, r0 + r2
                if (not b1) and (not n2):        # 1·2루가 다 비면 타자가 2루까지
                    out_.append((p2 * p1 * Po.roe_x2,       0, 1,  n3, nouts, rr))
                    out_.append((p2 * p1 * (1 - Po.roe_x2), 1, n2, n3, nouts, rr))
                else:
                    out_.append((p2 * p1, 1, n2, n3, nouts, rr))
        return out_

    def fc_out(nouts):
        """야수선택 — 주자 한 명이 아웃되고 타자는 1루에 섭니다.
        누구를 잡는지가 상태마다 다릅니다(3년 실측).
          1루만   1루주자를 2루에서                       → 1루
          1·2루   1루주자(2루) 84% / 2루주자(3루) 16%     → 1·3루 / 1·2루
          1·3루   1루주자(2루) 77% / 3루주자(홈) 23%      → 1루+득점 / 1·2루
          만루    3루주자(홈) 51% / 1루주자(2루) 49%      → 만루 / 1·3루+득점
          비포스  선행주자를 태그아웃, 나머지는 한 칸
        """
        if b1:
            if b2 and b3:
                return [(Po.fc_home,     1, 1, 1, nouts + 1, 0),
                        (1 - Po.fc_home, 1, 0, 1, nouts + 1, 1)]
            if b2:
                return [(Po.fc_lead,     1, 1, 0, nouts + 1, 0),
                        (1 - Po.fc_lead, 1, 0, 1, nouts + 1, 0)]
            if b3:
                return [(Po.fc_home13,     1, 1, 0, nouts + 1, 0),
                        (1 - Po.fc_home13, 1, 0, 0, nouts + 1, 1)]
            return [(1.0, 1, 0, 0, nouts + 1, 0)]
        if b3:
            return [(1.0, 1, 0, 1 if b2 else 0, nouts + 1, 0)]
        if b2:
            return [(1.0, 1, 0, 0, nouts + 1, 0)]
        return []

    if oc == "K":
        add(1.0, b1, b2, b3, outs + 1, 0)
    elif oc == "K1B":                             # 낫아웃 출루
        # 낫아웃은 '1루가 비어 있거나 2아웃'일 때만 성립합니다(규칙 5.05⒜⑵).
        # 1루 점유 & 2아웃 미만이면 포수가 놓쳐도 타자가 자동 아웃이므로
        # 평범한 삼진과 같습니다.
        if b1 and outs < 2:
            add(1.0, b1, b2, b3, outs + 1, 0)
        else:
            # 타자는 1루로, 아웃카운트 증가 없음. 앞 주자는 포스일 때만 밀립니다
            # (폭투로 더 가는 것은 타석 밖 이동이라 제외 — A19).
            nb1, nb2, nb3, r = b1, b2, b3, 0
            if nb1:                               # 2아웃에 1루 주자가 있던 경우
                if nb2:
                    if nb3:
                        r = 1
                    else:
                        nb3 = 1
                else:
                    nb2 = 1
            add(1.0, 1, nb2, nb3, outs, r)
    elif oc in ("FO", "FOi"):
        # 외야 뜬공(FO)과 내야 뜬공(FOi)은 전이 구조가 같고 확률만 다릅니다.
        #   외야 0.824 / 0.310   내야 0.014 / 0.004  (3년 실측, 2아웃 미만)
        _sac = Po.sac_fly if oc == "FO" else Po.sac_fly_i
        _tag = Po.tag23   if oc == "FO" else Po.tag23_i
        _t12 = Po.t12     if oc == "FO" else Po.t12_i
        for _p, _a, _b, _c, _o, _r in reach(outs):          # 뜬공 실책 출루(질량 0)
            add(Po.roe_f * _p, _a, _b, _c, _o, _r)
        _k = 1.0 - Po.roe_f
        if outs < 2 and (b1 or b2 or b3):
            # 3루주자: 태그업 득점 / 홈에서 아웃 / 제자리         (prob, runs, stay3, out3)
            br3 = ([(_sac, 1, 0, 0),
                    ((1 - _sac) * Po.sf_outc, 0, 0, 1),
                    ((1 - _sac) * (1 - Po.sf_outc), 0, 1, 0)] if b3
                   else [(1.0, 0, 0, 0)])
            for p3, r3, stay3, o3 in br3:
                # 2루주자: 3루가 비어야(3루주자가 득점했거나 아웃됐거나 없음)
                if b2 and not stay3:                           # (prob, stay2, to3, out2)
                    br2 = [(_tag, 0, 1, 0),
                           ((1 - _tag) * Po.t23_outc, 0, 0, 1),
                           ((1 - _tag) * (1 - Po.t23_outc), 1, 0, 0)]
                elif b2:
                    br2 = [(1.0, 1, 0, 0)]
                else:
                    br2 = [(1.0, 0, 0, 0)]
                for p2, stay2, to3, o2 in br2:
                    # 1루주자: 2루가 비어야 (2루주자가 3루로 갔거나 아웃됐거나 없음)
                    if b1 and not stay2:                       # (prob, stay1, to2, out1)
                        br1 = [(_t12, 0, 1, 0),
                               ((1 - _t12) * Po.t12_outc, 0, 0, 1),
                               ((1 - _t12) * (1 - Po.t12_outc), 1, 0, 0)]
                    elif b1:
                        br1 = [(1.0, 1, 0, 0)]
                    else:
                        br1 = [(1.0, 0, 0, 0)]
                    for p1, stay1, to2, o1 in br1:
                        add(_k * p3 * p2 * p1, stay1, (stay2 or to2), (stay3 or to3),
                            outs + 1 + o3 + o2 + o1, r3, tag=bool(o3 or o2 or o1))
        else:
            add(_k, b1, b2, b3, outs + 1, 0)
    elif oc == "GO":
        # 땅볼 = 병살 · 야수선택 · 실책출루 · 평범한 땅볼아웃을 다 합친 것입니다.
        # 세 구간으로 갈립니다(3년 실측 · AdvParams 주석 참고).
        if outs == 2:
            # 2아웃 땅볼. 실책·전원세이프로 살아남는 g2_safe 는 타순 엔진 설정에서 0.
            for _p, _a, _b, _c, _o, _r in reach(outs):
                add(Po.g2_safe * _p, _a, _b, _c, _o, _r)
            add(1 - Po.g2_safe, 0, 0, 0, 3, 0)
        else:
            def ground(dp):
                """
                dp=True 면 병살, False 면 타자만 1루에서 아웃.

                병살은 '누가 아웃되는가' 를 상황별 실측 사슬로 가릅니다(A13).
                  std   타자 + 1루주자 (6-4-3 형). 1루만·1·3루에서는 사실상 전부.
                  home  만루: 타자 + 3루주자 (홈-1루 병살). 1루→2루·2루→3루, 무득점
                  r2    타자 + 2루주자 (3루 포스). 1루→2루. 만루면 3루주자 득점
                  r12   1·2루: 1루·2루주자 아웃, 타자 1루
                  tp    1·2루: 삼중살
                포스 판정은 '타자가 주자가 된 시점' 기준입니다. 규칙 5.09⒝⑹ —
                후위주자가 포스 플레이로 먼저 아웃되면 선행주자의 포스는 해제되지만,
                6-4-3 병살에서 2루주자는 이미 3루에 가 있으므로 전이는 같습니다.
                """
                out_ = []
                if not dp:
                    scen = [(1.0, "std")]
                elif b1 and b2 and b3:
                    _h, _r = Po.dp123_homec, Po.dp123_r2c
                    scen = [(_h, "home"), ((1 - _h) * _r, "r2"),
                            ((1 - _h) * (1 - _r), "std")]
                elif b1 and b2:
                    _t, _x, _r = Po.dp12_tpc, Po.dp12_r12c, Po.dp12_r2c
                    scen = [(_t, "tp"), ((1 - _t) * _x, "r12"),
                            ((1 - _t) * (1 - _x) * _r, "r2"),
                            ((1 - _t) * (1 - _x) * (1 - _r), "std")]
                else:
                    scen = [(1.0, "std")]
                for ps, kind in scen:
                    if kind == "tp":
                        out_.append((ps, 0, 0, 0, outs + 3, 0))
                        continue
                    if kind == "home":
                        out_.append((ps, 0, 1, 1, outs + 2, 0))
                        continue
                    if kind == "r12":
                        out_.append((ps, 1, 0, 0, outs + 2, 0))
                        continue
                    if kind == "r2":
                        out_.append((ps, 0, 1, 0, outs + 2, 1 if b3 else 0))
                        continue
                    outs_made = 2 if dp else 1
                    r1_alive = b1 and not dp
                    # 포스 여부 (베이스 점유만으로 결정)
                    f2 = bool(b2 and b1)
                    f3 = bool(b3 and b1 and b2)
                    br3 = ([(1.0, 1, 0)] if f3 else
                           [(Po.g34_free, 1, 0), (1 - Po.g34_free, 0, 1)]) if b3 else [(1.0, 0, 0)]
                    for p3, r3, stay3 in br3:
                        if b2:
                            if f2:
                                br2 = [(1.0, 0, 1)]                    # 포스: 무조건 3루로
                            elif not stay3:
                                br2 = [(Po.g23_free, 0, 1), (1 - Po.g23_free, 1, 0)]
                            else:
                                br2 = [(1.0, 1, 0)]                    # 3루가 막힘
                        else:
                            br2 = [(1.0, 0, 0)]
                        for p2, stay2, to3 in br2:
                            n3 = stay3 or to3
                            # 1루주자: 살아 있으면 항상 포스 -> 2루 (2루는 반드시 비어 있음)
                            if r1_alive:
                                out_.append((ps * p3 * p2, 0, 1, n3, outs + outs_made, r3))
                            else:
                                out_.append((ps * p3 * p2, 0, stay2, n3, outs + outs_made, r3))
                return out_

            # 조건부 사슬: 실책 -> 야수선택 -> 병살 -> 평범한 땅볼아웃
            _roe = Po.roe_gf if b1 else Po.roe_gn
            _fcc = (Po.fc_c if b1 else Po.fc_nf_c) if (b1 or b2 or b3) else None
            for pr, n1, n2, n3, no, rn in reach(outs):          # ① 실책출루(질량 0)
                add(_roe * pr, n1, n2, n3, no, rn)
            _nr = 1 - _roe
            if _fcc is None:                                    # 주자 없음: FC 불가
                for pr, n1, n2, n3, no, rn in ground(False):
                    add(_nr * pr, n1, n2, n3, no, rn)
            else:
                for pr, n1, n2, n3, no, rn in reach(outs):      # ② 전원세이프 FC(질량 0)
                    add(_nr * _fcc * Po.fc_noout * pr, n1, n2, n3, no, rn)
                for pr, n1, n2, n3, no, rn in fc_out(outs):     # ② 주자 아웃 FC
                    add(_nr * _fcc * (1 - Po.fc_noout) * pr, n1, n2, n3, no, rn)
                _nf = _nr * (1 - _fcc)
                if b1:
                    for pr, n1, n2, n3, no, rn in ground(True):     # ③ 병살
                        add(_nf * Po.gidp_c * pr, n1, n2, n3, no, rn)
                    for pr, n1, n2, n3, no, rn in ground(False):    # ④ 땅볼아웃
                        add(_nf * (1 - Po.gidp_c) * pr, n1, n2, n3, no, rn)
                else:
                    for pr, n1, n2, n3, no, rn in ground(False):
                        add(_nf * pr, n1, n2, n3, no, rn)
    elif oc in ("BB", "HBP", "IBB", "CI"):        # 볼넷·사구·고의4구·타격방해
        # 넷 다 진루 규칙이 같습니다 — 밀어내기만(규칙 5.05⒝⑵·⒞).
        # (타격방해는 확률벡터에서 0 — A3. 분기는 남겨 둡니다.)
        nb1, nb2, nb3, r = b1, b2, b3, 0
        if nb1:
            if nb2:
                if nb3:
                    r = 1
                else:
                    nb3 = 1
            else:
                nb2 = 1
        add(1.0, 1, nb2, nb3, outs, r)
    elif oc == "1B":
        # 2루주자: 득점 / 홈에서 아웃 / 3루 정지           (prob, runs, occ3, out2)
        br2 = ([(Po.s2_score, 1, 0, 0),
                ((1 - Po.s2_score) * Po.s2_outc, 0, 0, 1),
                ((1 - Po.s2_score) * (1 - Po.s2_outc), 0, 1, 0)] if b2
               else [(1.0, 0, 0, 0)])
        for pr2, r2, occ3, o2 in br2:
            if b1:
                if occ3:
                    br1 = [(1.0, 0, 1, 0)]                     # (prob, to3, to2, out1)
                else:
                    br1 = [(Po.s1_to3, 1, 0, 0),
                           ((1 - Po.s1_to3) * Po.s1_outc, 0, 0, 1),
                           ((1 - Po.s1_to3) * (1 - Po.s1_outc), 0, 1, 0)]
            else:
                br1 = [(1.0, 0, 0, 0)]
            for pr1, to3, to2, o1 in br1:
                add(pr2 * pr1, 1, to2, (occ3 or to3), outs + o2 + o1, b3 + r2,
                    tag=bool(o2 or o1))
    elif oc == "2B":
        r = b3 + b2
        if b1:
            add(Po.d1_score, 0, 1, 0, outs, r + 1)
            add((1 - Po.d1_score) * Po.d1_outc, 0, 1, 0, outs + 1, r, tag=True)
            add((1 - Po.d1_score) * (1 - Po.d1_outc), 0, 1, 1, outs, r)
        else:
            add(1.0, 0, 1, 0, outs, r)
    elif oc == "1Bi":                             # 내야안타: 전 주자 한 베이스
        add(1.0, 1, b1, b2, outs, b3)
    elif oc == "3B":
        add(1.0, 0, 0, 1, outs, b1 + b2 + b3)
    elif oc in ("HR", "4B"):                      # 4루타(그라운드홈런) 진루는 홈런과 같음
        add(1.0, 0, 0, 0, outs, b1 + b2 + b3 + 1)
    else:
        raise ValueError(oc)
    return res


def pre_pa_transitions(bases, outs, Po):
    """타석 전 도루(A19). 반환 [(확률, 새 bases, 새 outs)]. 새 outs 가 3 이면
    타석 없이 이닝이 끝난 것(도루사 3아웃)입니다.

    1루주자 → 2루 (2루가 비었을 때) sb_try·sb_safe,
    2루주자 → 3루 (3루가 비었을 때) sb2_try·sb2_safe. 한 타석에 시도 한 번.
    홈스틸·이중도루는 넣지 않습니다(3시즌 건수 적음).
    """
    b1, b2, b3 = _bits(bases)
    if b1 and not b2:
        t, s = Po.sb_try, Po.sb_safe
        return [(t * s, _pack(0, 1, b3), outs),
                (t * (1 - s), _pack(0, 0, b3), outs + 1),
                (1 - t, bases, outs)]
    if b2 and not b3:
        t, s = Po.sb2_try, Po.sb2_safe
        return [(t * s, _pack(b1, 0, 1), outs),
                (t * (1 - s), _pack(b1, 0, 0), outs + 1),
                (1 - t, bases, outs)]
    return [(1.0, bases, outs)]


def ibb_eligible(b1, b2, b3):
    """고의4구를 섞는 상황(B13): 1루가 비고 득점권에 주자가 있음 (2루·3루·2·3루)."""
    return (not b1) and (b2 or b3)


def pa_transitions(bases, outs, oc, P):
    """타석 하나 = 고의4구(B13) + 타석 전 도루(A19) + 타석 결과.
    (확률, 다음상태, 득점) 리스트. 다음상태 OVER0 는 타석 없이 이닝 종료
    (그 타자가 다음 이닝 선두).

    고의4구: 1루가 빈 득점권이면 타자(P[outs]) 의 ibb 만큼 '볼넷' 전이(1루가 비어
    아무도 밀리지 않음)를 먼저 떼고, 나머지 (1-ibb) 에 도루·타석 결과를 넣습니다.
    자동 고의4구는 투구 전에 선언되므로 그 타석에는 도루가 없습니다. 모든 결과
    oc 에 같은 갈래가 붙으므로 Σ_oc p[oc]·(ibb·볼넷 + (1-ibb)·전이) = ibb·볼넷 +
    (1-ibb)·Σ p[oc]·전이 가 되어 확률벡터는 '자유 타격' 벡터(IBB=0) 그대로 둡니다.
    """
    if _is_advparams(P):
        P = (P, P, P)
    res = []
    b1, b2, b3 = _bits(bases)
    ib = P[outs].ibb if ibb_eligible(b1, b2, b3) else 0.0
    if not _iszero(ib):
        res.append((ib, outs * 8 + _pack(1, b2, b3), 0))
    sc = 1.0 - ib if not _iszero(ib) else 1.0
    for ps, nb, no in pre_pa_transitions(bases, outs, P[outs]):
        if _iszero(ps):
            continue
        if no >= 3:
            res.append((sc * ps, OVER0, 0))
            continue
        for q, ns, runs in outcome_transitions(nb, no, oc, P):
            res.append((sc * ps * q, ns, runs))
    return res


# ---------------------------------------------------------------- 자체검사
def selftest(verbose=True, n_games=3000, seed=0):
    """엔진 배선 자체검사. 결과(OUTCOMES)를 늘린 뒤에는 반드시 돌리십시오.

    네 가지를 봅니다.
      ① 24상태 전이확률 합 = 1 (모든 상태 × 모든 결과)
      ② 66상태 전이확률 합 = 1 (주자 신원 추적판)
      ③ 24상태 == 66상태 기대득점 (같은 파라미터 9명이면 기계정밀도로 일치)
      ④ simulate_runners 가 모든 결과를 실제로 처리하는가

    ④ 는 simulate_runners 가 OUTCOMES 의 결과를 하나도 빠짐없이 처리하는지 봅니다 —
    모르는 결과면 예외가 나므로, 결과를 늘린 뒤 한 번씩 뽑아 보는 것으로 잡힙니다.

    반환: {항목: (통과여부, 설명)}
    """
    out = {}
    P = AdvParams()
    Ps = by_outs(P, None)
    bad = [(s_, oc) for s_ in range(N_STATE) for oc in OUTCOMES
           if abs(sum(x[0] for x in pa_transitions(s_ % 8, s_ // 8, oc, Ps))
                  - 1.0) > 1e-9]
    out["① 24상태 전이합"] = (not bad, f"위반 {len(bad)}/{N_STATE * len(OUTCOMES)}")
    _Pf = lambda slot, o: Ps[min(o, 2)]
    bad2 = [(st, oc) for (o_, a, b, c) in STATES for oc in OUTCOMES
            for st in [(o_, a, b, c)]
            if abs(sum(x[0] for x in trans_id_pa(a, b, c, o_, oc, _Pf))
                   - 1.0) > 1e-9]
    out["② 66상태 전이합"] = (not bad2, f"위반 {len(bad2)}/{NS * len(OUTCOMES)}")

    # 균등 확률벡터 — 모든 결과(15개)를 다 쓰게 만듭니다
    uni = {oc: 1.0 / len(OUTCOMES) for oc in OUTCOMES}
    rates, lu = [uni] * 9, tuple(range(9))
    v24 = LineupEvaluator(rates, params=P, max_pa=40, OR=None).expected_runs(lu)
    _ev = IdEvaluator(rates, [P] * 9, max_pa=40, OR=None)
    _ev.prepare_all()
    v66 = _ev.expected_runs(lu)
    del _ev
    out["③ 24상태=66상태"] = (abs(v24 - v66) < 1e-6, f"차 {abs(v24 - v66):.2e}")
    try:
        simulate_runners(lu, rates, [P] * 9, n_games=n_games, seed=seed, OR=None)
        out["④ MC 결과 처리"] = (True, f"{len(OUTCOMES)}개 결과 전부 처리")
    except ValueError as e:
        out["④ MC 결과 처리"] = (False, str(e))
    out["⑤ 묶음 계산 = 하나씩"] = _selftest_batch(seed)
    if verbose:
        print(f"엔진 자체검사 · 결과 {len(OUTCOMES)}개 · 24상태 {N_STATE} · 66상태 {NS}")
        for k, (ok, msg) in out.items():
            print(f"  {'통과' if ok else '실패'}  {k:16s} {msg}")
        print("전부 통과" if all(v[0] for v in out.values()) else "⚠️ 실패 항목 있음")
    return out


def _selftest_batch(seed=0):
    """빠른 길(가지를 한꺼번에 · 세트를 한 번에)이 기준 구현(가지를 하나씩 · 세트마다)과 글자까지 같은 값을 내는가.
    선수마다 다른 확률 · 파라미터로 무작위 열쇠 300개와 이닝별 평가기(9세트) 타순 3개를 견줍니다. → (통과여부, 설명)"""
    import itertools
    rng = np.random.default_rng(seed)

    def vec():
        v = rng.uniform(0.05, 1.0, len(OUTCOMES))
        v[OUTCOMES.index("CI")] = 0.0
        v = v / v.sum()
        v[0] += 1.0 - v.sum()
        return dict(zip(OUTCOMES, (float(x) for x in v)))

    base = AdvParams()

    def adv():                                                    # 기본값을 선수마다 다르게 흔든 파라미터(0 ~ 1 안)
        return AdvParams(**{f.name: float(min(max(getattr(base, f.name) * rng.uniform(0.6, 1.4), 0.0), 1.0))
                            for f in fields(AdvParams) if f.init and isinstance(getattr(base, f.name), float)})

    par = [adv() for _ in range(9)]
    ev = IdEvaluator([vec() for _ in range(9)], par, max_pa=18)
    allk = np.array(list(itertools.permutations(range(9), 6)), dtype=np.int32)
    keys = allk[rng.choice(len(allk), 300, replace=False)]
    a, b = ev._make_small(keys), ev._make_loop(keys)
    ok1 = all(np.array_equal(x, y) for x, y in zip(a, b))
    per = [[vec() for _ in range(9)] for _ in range(9)]
    lus = [tuple(int(x) for x in rng.permutation(9)) for _ in range(3)]
    m1 = MatchupIdEvaluator(per, par, max_pa=18)
    v1 = [m1.rotations(lu)[1] for lu in lus]                      # 세트를 한 번에 + 가지를 한꺼번에
    m2 = MatchupIdEvaluator(per, par, max_pa=18)
    for e in m2._sets:                                            # 기준: 세트마다 · 가지를 하나씩
        for lu in lus:
            need = [k for k in (tuple(lu[(m - d) % 9] for d in range(6)) for m in range(9)) if k not in e._ix]
            if need:
                e._add_rows(need, *e._make_loop(np.array(need, dtype=np.int32)))
    v2 = [m2.rotations(lu)[1] for lu in lus]
    ok2 = all(np.array_equal(x, y) for x, y in zip(v1, v2))
    return (ok1 and ok2, f"연산자 300줄 {'동일' if ok1 else '다름'} · 이닝별 평가기 타순 3개 {'동일' if ok2 else '다름'}")


# ---------------------------------------------------------------- 타자 -> 행렬
# 분석 제외 계수 — 기록 열(_1_naver_batters.build) 의 어느 결과에서 몇 타석을 빼는가.
#   결과: 기록 CSV 열. rates_from_counts(excl=excl_from_row(row)) 로 넘깁니다.
#   희생시도* = 주자가 있고 2아웃 전에 댄 번트(희생 시도)의 결과별 수. 주자 없음·2아웃의
#   번트(기습번트)는 안타를 노린 타격이라 빼지 않습니다(B2).
#   열 이름이 다른 오래된 CSV 는 읽지 않습니다 — _4_offense_lineup 1부로 CSV 를 다시 만드십시오.
EXCL_COLS = {"K": "희생시도삼진", "GO": "희생시도땅볼", "FO": "희생시도뜬공",
             "FOi": "희생시도내야뜬공", "1Bi": "희생시도안타"}
# 4루타(그라운드홈런) — 기록 CSV 의 HR(공식 홈런)에 들어 있는 것을 엔진에서는 HR 에서 4B 로 **옮깁니다**(빼지 않음, 10-12).
H4_COL = "4루타"
H4_OLD = "그라운드홈런"          # 10-12 전에 만든 CSV 의 열 이름 — 있으면 같은 뜻으로 읽음
# 기록 행이 같이 들고 다녀야 하는 보조 열(제외 계수 + 4루타) — _3_run · _3_recent · _3_state_value 가 씀
ROW_COLS = tuple(EXCL_COLS.values()) + (H4_COL,)


def _int0(v):
    try:
        return int(v) if v not in (None, "") and v == v else 0
    except (TypeError, ValueError):
        return 0


def excl_from_row(row):
    """기록 행(dict / Series) -> 분석 계수 dict {결과: 타석 수}. 열이 없으면 0.
    희생 시도 결과들(K · GO · FO · FOi · 1Bi)은 **빼는** 수, '4B' 는 HR 에서 4B 로 **옮기는** 수(4루타)입니다 —
    빼는 타석 수만 셀 때는 excl_pa() 를 쓰십시오."""
    out = {}
    if not hasattr(row, "get"):
        return out
    for oc, col in EXCL_COLS.items():
        v = _int0(row.get(col, 0))
        if v:
            out[oc] = v
    h4 = _int0(row.get(H4_COL, 0)) or _int0(row.get(H4_OLD, 0))
    if h4:
        out["4B"] = h4
    return out


def excl_pa(ex):
    """excl_from_row 결과에서 분석에서 **빠지는** 타석 수(희생 시도) — 4B(옮기는 수)는 세지 않습니다."""
    return sum(v for k, v in ex.items() if k != "4B")


def shrink_vector(v, n, league, k):
    """확률벡터 v(표본 n 타석)를 리그 평균 쪽으로 k 타석만큼 당깁니다.

        (n·v + k·리그) / (n + k)

    타석이 적을수록 리그 평균에 가까워집니다. k=0 이거나 league 가 없으면 v 그대로.
    2026 시즌을 7월 말 전후로 나눠 '앞 기록으로 뒤 타석 맞히기' 로 고른 값이
    타자 · 투수 k 값은 공개본에서 뺌(결과/규칙감사_2026.md 「log5 · linear 검증」).
    """
    if v is None or not k or league is None:
        return v
    out = {o: (n * v.get(o, 0.0) + k * league.get(o, 0.0)) / (n + k) for o in OUTCOMES}
    s = sum(out.values())
    return {o: x / s for o, x in out.items()}


def shrink_rates(rates, pas, league, k):
    """여러 선수의 확률벡터를 각자 타석 수로 shrink_vector."""
    return [shrink_vector(r, n, league, k) for r, n in zip(rates, pas)]


def rates_from_counts(BB, SO, GO, FO, H1, H2, H3, HR, H1i=0, K1B=0, FOi=0,
                      HBP=0, IBB=0, CI=0, bunt_hits=0, iphr=0, excl=None):
    """
    ⚠️ 분석에서만 빼는 타석 (기록은 그대로). '자유 타격 타석에 조건부'
       비율입니다(C1): 고의4구·희생 시도·타격방해는 무작위로 빠지는 게 아니라 상황·작전이
       만드는 사건이라 벡터에 섞으면 상황 효과가 타자 능력으로 둔갑합니다.
        타격방해(CI)   확률벡터에서 0. 타석 수에서도 뺍니다.                  [A3]
        고의4구(IBB)   확률벡터에서 0, 타석 수에서도 뺍니다. 엔진이 1루 빈 득점권에서
                       AdvParams.ibb 만큼 따로 넣습니다.                      [B13]
        희생 시도      주자가 있고 2아웃 전에 댄 번트를 excl 로 결과별로 뺍니다 —
                       K(쓰리번트)·GO·FO·FOi(실패 번트)·1Bi(번트안타). 주자 없음·2아웃의
                       기습번트는 안타를 노린 타격이라 벡터에 남깁니다(B2).
                       bunt_hits 는 excl["1Bi"] 와 같은 뜻.                        [A4·B2]
        4루타          그라운드홈런. 기록 HR 에 들어 있는 수(excl["4B"] 또는 iphr)를 HR 에서
                       4B 로 옮깁니다 — 타석에서 빠지지 않습니다(10-12 사용자, 예전 A7 은 뺐음).
    excl: {결과: 뺄 타석 수, "4B": 옮길 수}. excl_from_row(기록 행) 이 만들어 줍니다.
    IBB·CI 는 값을 줘도 벡터에서 항상 0 입니다.

    타석을 15개 결과로 구성한 확률벡터(IBB·CI 는 0).

        PA = BB + HBP + SO + GO + FO + FOi + 1Bi + 1B + 2B + 3B + HR + 4B + K1B  (제외 뒤)

    ⚠️ GO 는 '땅볼아웃'이 아니라 '땅볼 전체'입니다 — 병살·야수선택(FC)·땅볼
       실책출루(ROE)를 다 포함해서 넣으십시오. FO 도 뜬공 실책출루를 포함합니다.
       수비가 그 타구를 어떻게 처리했는지는 AdvParams 의 gidp/fc/roe_* 가
       갈라 줍니다.
    희생번트(SH)는 14개 결과 밖입니다 — 타자가 아웃을 내주기로 한 작전이라 타순
    최적화의 '그 타자가 자유롭게 쳤을 때' 가정과 맞지 않습니다. 나머지 희생 시도
    (실패 번트·번트안타 등)는 위의 excl 로 뺍니다.
    사구(HBP)는 값을 주면
    볼넷과 같은 진루 규칙으로 처리되지만 확률벡터에서는 따로 셉니다.
    희생플라이(SF)는 FO 에 포함되어 있습니다(naver_batters.py 참고).
    H1 은 '외야 단타'만, H1i 는 내야안타입니다. H1i=0 이면 8개 결과와 동일하게
    동작하므로 내야안타 컬럼이 없는 데이터도 그대로 쓸 수 있습니다.
    K1B(낫아웃 출루)와 FOi(내야 뜬공)도 0 이 기본입니다. FOi=0 이면 뜬공이 전부
    FO 로 들어가 내야 뜬공에 희생플라이 확률이 붙습니다.
    잔여가 없으므로 확률 합이 정확히 1이 됩니다.

    반환: (확률벡터, PA)
    """
    c = {"BB": BB, "K": SO, "GO": GO, "FO": FO, "FOi": FOi,
         "1Bi": H1i, "1B": H1, "2B": H2, "3B": H3, "HR": HR,
         "K1B": K1B, "HBP": HBP, "IBB": 0, "CI": 0, "4B": 0}
    _ = (CI, IBB)                             # 기록상 타석이지만 분석에서는 뺌 (A3·B13)
    ex = dict(excl or {})
    ex["1Bi"] = ex.get("1Bi", 0) + bunt_hits  # bunt_hits 인자 → excl 로 합침
    h4 = ex.pop("4B", 0) + iphr               # 4루타 — HR 에서 4B 로 옮김(타석 수는 그대로)
    if h4:
        if h4 > HR:
            raise ValueError(f"4루타({h4})가 홈런({HR})보다 많습니다")
        c["HR"] -= h4
        c["4B"] = h4
    for k, v in ex.items():
        if k not in c:
            raise ValueError(f"excl 의 결과 이름이 틀렸습니다: {k}")
        c[k] -= v
    for k, v in c.items():
        if v < 0:
            raise ValueError(f"{k} 가 음수입니다: {v} (제외 계수가 기록보다 큼)")
    PA = sum(c.values())
    if PA <= 0:
        raise ValueError("타석이 0입니다")
    return {k: v / PA for k, v in c.items()}, PA


def build_matrices(rates, P=AdvParams(), OR=OutsOR()):
    """T: (24,25) 전이확률, R: (24,) 상태별 그 타석 기대득점

    P 가 AdvParams 하나면 OR 로 아웃카운트별 3개로 펼칩니다.
    이미 펼쳐진 3개 시퀀스를 주면 OR 을 무시하고 그대로 씁니다.
    OR=None 이면 아웃카운트 보정을 끕니다.
    """
    P = _norm_params(P, OR)
    T = np.zeros((N_STATE, N_STATE + 2))      # 열 24 = OVER, 25 = OVER0(타석 전 종료)
    R = np.zeros(N_STATE)
    for s in range(N_STATE):
        outs, bases = divmod(s, 8)
        for oc, pr in rates.items():
            if pr <= 0:
                continue
            for q, ns, runs in pa_transitions(bases, outs, oc, P):
                T[s, ns] += pr * q
                R[s] += pr * q * runs
    return T, R


# ---------------------------------------------------------------- 라인업 평가
class LineupEvaluator:
    def __init__(self, players_rates, params=AdvParams(), max_pa=18, innings=9,
                 OR=OutsOR()):
        """
        params: AdvParams 하나(전원 공통) 또는 선수 수만큼의 리스트(선수별).
            원소가 by_outs() 로 펼쳐진 3개 시퀀스여도 됩니다.
        OR: 아웃카운트 오즈비. None 이면 보정 없음.
        max_pa: 한 이닝을 몇 타석까지 계산할지(절단점). 야구 가정이 아니라
            수치 근사입니다. 남은 확률질량을 버리므로 낮출수록 득점이
            과소평가됩니다.

            실측 절단오차 (max_pa=30 기준, 24상태·66상태 모두 같은 값):
                 9 -> -2.58점/시즌    10 -> -0.84    12 -> -0.08
                15 -> -0.00           18 -> -0.00    22 -> -0.00

            순위에는 사실상 영향이 없습니다 — max_pa 10 vs 18 로 9! 전수탐색을
            돌리면 순위상관 0.99996, 최적 타순 동일, 상위 1000개 중 987개 일치.
            참고로 실측 반이닝 타자수는 평균 4.43 / 최대 18 이고, 10타자 이상
            반이닝이 0.96% 입니다. 다만 '10타자 이상 이닝이 총득점의 10%' 라는
            통계는 절단 판단에 쓸 수 없습니다 — max_pa=10 은 그 이닝을 버리는
            게 아니라 11번째 타자부터의 득점만 버리기 때문입니다.
        """
        if _is_advparams(params):
            params = [params] * len(players_rates)
        params = [_norm_params(p, OR) for p in params]
        self.max_pa, self.innings = max_pa, innings
        self._idx = [(np.arange(9) + k) % 9 for k in range(9)]

        mats = [build_matrices(r, p, OR) for r, p in zip(players_rates, params)]
        self.T = np.stack([m[0] for m in mats])
        self.R = np.stack([m[1] for m in mats])

    def _inning_tables(self, lineup):
        """이닝 단위 테이블. er[i]=선두타자 i 이닝의 기대득점,
        nxt[i,j]=다음 이닝 선두타자가 j 일 확률. 슬롯 인덱스 기준."""
        T9 = self.T[list(lineup)]
        R9 = self.R[list(lineup)]
        Trolled = [T9[i] for i in self._idx]
        Rrolled = [R9[i] for i in self._idx]

        vec = np.zeros((9, N_STATE))
        vec[:, 0] = 1.0
        er = np.zeros(9)
        nxt = np.zeros((9, 9))
        ar = np.arange(9)
        for k in range(self.max_pa):
            m = k % 9
            er += np.einsum('is,is->i', vec, Rrolled[m])
            nv = np.einsum('is,isj->ij', vec, Trolled[m])
            nxt[ar, (ar + k + 1) % 9] += nv[:, OVER]
            nxt[ar, (ar + k) % 9] += nv[:, OVER0]        # 도루사 3아웃: 같은 타자
            vec = nv[:, :N_STATE]
        return er, nxt

    def expected_runs(self, lineup, innings=None):
        """innings 를 주면 그 이닝까지만 누적. 홈 9회말 미실시 보정용으로
        8 을 넣어 비교할 수 있습니다."""
        er, nxt = self._inning_tables(lineup)
        p = np.zeros(9)
        p[0] = 1.0
        total = 0.0
        for _ in range(self.innings if innings is None else innings):
            total += p @ er
            p = p @ nxt
        return total

    def runs_by_inning(self, lineup):
        """이닝별 기대득점 배열 (길이 self.innings).
        누적은 .cumsum() -> [1회까지, 2회까지, ..., 9회까지].
        이닝마다 값이 다른 이유는 선두타자 분포가 달라지기 때문입니다."""
        er, nxt = self._inning_tables(lineup)
        p = np.zeros(9)
        p[0] = 1.0
        out = np.zeros(self.innings)
        for i in range(self.innings):
            out[i] = p @ er
            p = p @ nxt
        return out

    def rotations(self, lineup, innings=None):
        """
        lineup 의 회전 9개를 이닝계산 한 번으로 평가.
        회전끼리는 (er, nxt) 가 동일하고 '시작 슬롯'만 다르기 때문입니다.
        innings 를 주면 그 이닝까지만 누적.
        반환: (라인업 리스트 9개, 기대득점 배열 9개)
        """
        er, nxt = self._inning_tables(lineup)
        P = np.eye(9)                       # 행 r = 시작 슬롯 r
        total = np.zeros(9)
        for _ in range(self.innings if innings is None else innings):
            total += P @ er
            P = P @ nxt
        lus = [tuple(lineup[(s + r) % 9] for s in range(9)) for r in range(9)]
        return lus, total

    def visit_distribution(self, lineup):
        """타순 슬롯별 타석-가중 상태분포. 반환 (9,24), 각 행 합=1."""
        T9 = self.T[list(lineup)]
        Trolled = [T9[i] for i in self._idx]
        vec = np.zeros((9, N_STATE))
        vec[:, 0] = 1.0
        vis = np.zeros((9, 9, N_STATE))       # [선두타자, 슬롯, 상태]
        nxt = np.zeros((9, 9))
        ar = np.arange(9)
        for k in range(self.max_pa):
            vis[ar, (ar + k) % 9] += vec
            nv = np.einsum('is,isj->ij', vec, Trolled[k % 9])
            nxt[ar, (ar + k + 1) % 9] += nv[:, OVER]
            nxt[ar, (ar + k) % 9] += nv[:, OVER0]
            vec = nv[:, :N_STATE]
        p = np.zeros(9); p[0] = 1.0
        tot = np.zeros((9, N_STATE))
        for _ in range(self.innings):
            tot += np.einsum('i,isj->sj', p, vis)
            p = p @ nxt
        return tot / tot.sum(axis=1, keepdims=True)



def gidp_opportunity_rate(ev, lineup):
    """슬롯별 P(1루주자 有 & 2아웃 미만). = 병살 기회율."""
    dist = ev.visit_distribution(lineup)
    mask = np.array([1.0 if (o < 2 and (b & 1)) else 0.0
                     for o in range(3) for b in range(8)])
    return dist @ mask


def _gidp_denoms(pas, rates, opp_rates, gdp_opps=None, gb_force=None):
    """선수별 병살률·야수선택률의 분모 = 포스 상황(1루주자 有·2아웃 미만) 땅볼 수.

    gb_force 를 주면 그 **실측 카운트**를 그대로 씁니다(권장 · CSV 의 GBF).
    없으면 `병살기회 × 그 선수의 땅볼 비율` 로 모델 추정합니다. 모델 추정은
    '포스 상황에서도 땅볼 비율이 평소와 같다'고 보는데 실제로는 그렇지 않아
    분모가 작게 잡히고, gidp + fc 가 1 을 넘는 선수가 나옵니다
    (2026 LG 송찬의 1.021 · 박동원 1.012). GDP 와 FCF 는 둘 다 이 집합의
    부분집합이라, 실측 분모를 쓰면 합이 1 을 넘을 수 없습니다.
    """
    if gb_force is not None:
        return [float(x) for x in gb_force]
    return [(gdp_opps[i] if gdp_opps is not None else pas[i] * opp_rates[i])
            * rates[i]["GO"] for i in range(len(pas))]


def team_gidp(gdp_counts, pas, rates, opp_rates, gdp_opps=None, gb_force=None):
    """팀 평균 병살률 = GDP 합 / 분모 합.

    estimate_gidp 의 수축 목표와 같은 값입니다. 상수를 박지 않고 넘긴
    데이터에서 그대로 계산하므로, 팀이나 시즌을 바꿔도 따라옵니다.
    (2026 LG 로 돌리면 AdvParams.gidp 기본값 0.377 이 재현됩니다.)
    """
    d = _gidp_denoms(pas, rates, opp_rates, gdp_opps, gb_force)
    tot = sum(d)
    return sum(gdp_counts) / tot if tot > 0 else 0.0


def estimate_gidp(gdp_counts, pas, rates, opp_rates, gdp_opps=None,
                  target=None, lo=0.05, hi=0.80, k="공개본에서 뺌", shrink=True,
                  gb_force=None):
    """
    선수별 조건부 병살률 추정.

        gidp = GDP ÷ 분모,   분모 = gb_force(실측 '1루 주자 · 2아웃 전 땅볼' GBF, 권장)
                              없으면 병살기회(gdp_opps 또는 opp_rates × PA) × P(땅볼) 로 모델 추정

    gidp 는 '병살 상황 땅볼 중 병살 비율'입니다. '기회당 병살률'(≈0.10)과 혼동 주의.
    k = 축소 강도 (가상 기회 수). 4번 노트북은 2부 시험으로 고른 값(공개본에서 뺌)을 넘깁니다(10-12 — 3시즌 병살 상황
        땅볼 5,665개에서 리그 목표 k 가 가장 잘 맞힘 — 값은 공개본에서 뺌).

    target: 수축이 끌어당기는 기준값. 4번 노트북은 같은 시즌 **리그 전체** 값을 넘깁니다(10-12 시험).
        None 이면 넘어온 선수들(9명)의 합으로 계산합니다(team_gidp 와 같은 값 — 시험에서 리그 목표보다 덜 맞힘).
    shrink: False 면 수축 없이 선수별 실측(raw)을 그대로 씁니다. 표본이 큰
        주전만 비교할 때 쓰세요. 기회가 한 자릿수인 선수는 병살 1개 차이로
        값이 크게 튀므로 백업이 섞이면 권하지 않습니다.

    반환: [(추정치, 원시값, 기대기회수), ...]
    """
    denoms = _gidp_denoms(pas, rates, opp_rates, gdp_opps, gb_force)
    if target is None:
        tot = sum(denoms)
        target = sum(gdp_counts) / tot if tot > 0 else 0.0
    out = []
    for gdp, denom in zip(gdp_counts, denoms):
        raw = gdp / denom if denom > 0 else target
        if shrink:
            w = denom / (denom + k)
            val = w * raw + (1 - w) * target
        else:
            val = raw
        out.append((min(max(val, lo), hi), raw, denom))
    return out


def estimate_fc(fc_counts, pas, rates, opp_rates, gdp_opps=None,
                target=None, lo=0.10, hi=0.70, k="공개본에서 뺌", shrink=True,
                gb_force=None):
    """선수별 야수선택(FC) 비율 추정 — estimate_gidp 와 완전히 같은 구조(분모 · k · target 도 같게 넘기십시오).

        fc = FCF ÷ 분모(estimate_gidp 와 같은 분모)

    분모가 estimate_gidp 와 같으므로 gidp + fc 가 같은 기준 위에 놓입니다
    (둘 다 '1루주자 有 · 2아웃 미만 땅볼 전체' 중의 비율).

    왜 선수별로 재는가: 발이 빠른 타자는 병살이 야수선택으로 바뀝니다. fc 를
    리그 평균으로 고정하면 그 차이가 '평범한 땅볼아웃'(주자 2루)으로 흘러가
    오히려 이득처럼 계산됩니다 — 야수선택(주자 1루)보다 좋은 상태입니다.

    반환: [(추정치, 원시값, 기대기회수), ...]
    """
    denoms = _gidp_denoms(pas, rates, opp_rates, gdp_opps, gb_force)
    if target is None:
        tot = sum(denoms)
        target = sum(fc_counts) / tot if tot > 0 else 0.0
    out = []
    for fc, denom in zip(fc_counts, denoms):
        raw = fc / denom if denom > 0 else target
        if shrink:
            w = denom / (denom + k)
            val = w * raw + (1 - w) * target
        else:
            val = raw
        out.append((min(max(val, lo), hi), raw, denom))
    return out


# ---------------------------------------------------------------- 몬테카를로
def simulate(lineup, players_rates, n_games=10000, params=AdvParams(),
             innings=9, seed=0, OR=OutsOR()):
    """
    득점 '분포'가 필요할 때(승률 목적함수, 시즌 단위 비교 등).
    공통난수는 seed 고정으로 구현.

    params: AdvParams 하나 또는 선수 수만큼의 리스트.
    """
    n = len(players_rates)
    if _is_advparams(params):
        params = [params] * n
    if len(params) != n:
        raise ValueError("params 개수가 선수 수와 다릅니다")
    params = [_norm_params(x, OR) for x in params]
    rng = np.random.default_rng(seed)

    # (누적확률, 전이표) 사전 계산
    cum, tables = [], []
    for p in range(n):
        v = np.array([players_rates[p].get(o, 0) for o in OUTCOMES])
        cum.append(np.cumsum(v / v.sum()))
        t_p = {}
        for st in range(N_STATE):
            outs, bases = divmod(st, 8)
            for oc in OUTCOMES:
                tr = pa_transitions(bases, outs, oc, params[p])
                cp = np.cumsum([x[0] for x in tr])
                t_p[(st, oc)] = (cp / cp[-1], [(x[1], x[2]) for x in tr])
        tables.append(t_p)

    scores = np.empty(n_games, dtype=np.int32)
    for g in range(n_games):
        bat, total = 0, 0
        for _ in range(innings):
            st = 0
            while True:
                p = lineup[bat % 9]
                oc = OUTCOMES[int(np.searchsorted(cum[p], rng.random()))]
                cp, outcomes = tables[p][(st, oc)]
                ns, runs = outcomes[int(np.searchsorted(cp, rng.random()))]
                if ns == OVER0:                  # 도루사 3아웃: 타석 없음, 같은 타자
                    break
                bat += 1
                total += runs
                if ns == OVER:
                    break
                st = ns
        scores[g] = total
    return scores


def evaluate_all(ev, progress=None):
    """
    9! = 362,880 전수 평가. 회전 트릭으로 이닝계산은 8! = 40,320 번만 합니다.
    반환: (lineups (362880,9) uint8, vals (362880,) float64)
    """
    import itertools as _it
    N = 362880
    lus = np.empty((N, 9), dtype=np.uint8)
    vals = np.empty(N, dtype=np.float64)
    i = 0
    for c, p in enumerate(_it.permutations(range(1, 9))):
        rot, v = ev.rotations((0,) + p)
        lus[i:i+9] = rot
        vals[i:i+9] = v
        i += 9
        if progress and c % 5000 == 0 and c:
            progress(c, 40320)
    return lus, vals


# ---------------------------------------------------------------- 주자 추적 MC
def simulate_runners(lineup, players_rates, params, n_games=5000, innings=9,
                     seed=0, OR=OutsOR()):
    """
    주자 정체를 추적하는 몬테카를로 (검산용).

    전이 규칙을 따로 적지 않고 trans_id_pa 의 분기(확률·다음 상태)를 그대로
    표본추출합니다 — 따로 구현하면 결과를 늘릴 때마다 어긋나므로, 규칙은
    outcome_transitions(24상태) 와 trans_id(66상태) 두 곳에만 있고,
    둘의 일치는 selftest ③ 이 봅니다. 이 MC 는 66상태 연산자 조립(einsum ·
    회전 트릭 · OVER0 처리)이 맞는지를 독립적으로 재는 용도입니다.

    각 베이스에 선수 번호를 저장해 진루 판정에 **주자 본인의** AdvParams 를
    씁니다. 도루사로 3아웃이 나면 그 타자는 타석을 소비하지 않고 다음 이닝
    선두타자가 됩니다(OVER0).

    ⚠️ 타순 순위는 IdEvaluator 가 정확히 계산합니다. MC 로 상위권 타순을
       가리려 하면 안 됩니다 — 상위권 차이 0.0008 R/G 를 분해하려면 후보당
       1,000만 경기가 필요합니다.
    """
    n = len(players_rates)
    if _is_advparams(params):
        params = [params] * n
    params = [_norm_params(x, OR) for x in params]
    rng = np.random.default_rng(seed)
    cum = []
    for r in players_rates:
        v = np.array([r.get(o, 0) for o in OUTCOMES])
        cum.append(np.cumsum(v / v.sum()))
    scores = np.empty(n_games, dtype=np.int32)
    LAB = (1, 2, 3)                                  # trans_id 에 넘기는 주자 라벨
    for g in range(n_games):
        bat, total = 0, 0
        for _ in range(innings):
            outs = 0
            base = [None, None, None]                # 각 베이스의 선수 번호
            while outs < 3:
                p = lineup[bat % 9]
                oc = OUTCOMES[int(np.searchsorted(cum[p], rng.random()))]
                who = {0: p, 1: base[0], 2: base[1], 3: base[2]}
                def P(slot, o, _who=who):
                    w = _who[slot]
                    return None if w is None else params[w][min(o, 2)]
                br = trans_id_pa(LAB[0] if base[0] is not None else 0,
                                 LAB[1] if base[1] is not None else 0,
                                 LAB[2] if base[2] is not None else 0,
                                 outs, oc, P)
                cp = np.cumsum([x[0] for x in br])
                j = min(int(np.searchsorted(cp / cp[-1], rng.random())), len(br) - 1)
                _, n1, n2, n3, no, runs, pre = br[j]
                if pre:                              # 도루사 3아웃 — 타석 없음
                    outs = 3
                    continue
                bat += 1
                total += runs
                if no >= 3:
                    outs = 3
                    continue
                outs = no
                lab = {0: None, -1: p, 1: base[0], 2: base[1], 3: base[2]}
                base = [lab[n1], lab[n2], lab[n3]]
        scores[g] = total
    return scores


# ================================================================ 주자 신원 추적
# 24상태 마르코프는 '주자 있음/없음' 만 알기 때문에 선수별 주루능력을 넣으려면
# 9명 파라미터를 평균내는 수밖에 없습니다. 그러면 '발 빠른 선수를 어디 두는가'
# 라는 질문 자체가 모델에서 사라집니다. 아래 66상태가 그 정보를 되살립니다.

MAXD = 5                       # 주자 최대 거리 (본문 docstring 참고)
_FIELDS = tuple(f.name for f in fields(AdvParams))
_FIDX = {n: i for i, n in enumerate(_FIELDS)}


def _age(d):
    """한 타석 지난 뒤의 거리. 0=빈 베이스 유지, -1(타자)=1, 그 외 +1."""
    return 0 if d == 0 else (d + 1 if d > 0 else 1)


def trans_id(d1, d2, d3, outs, oc, Pr1, Pr2, Pr3, Pb):
    """(확률, nd1, nd2, nd3, nouts, runs). 거리는 아직 +1 하지 않은 값.

    outcome_transitions 와 전이 규칙이 완전히 동일하고, 다른 점은
    '어느 주자의 파라미터를 쓰는가' 뿐입니다. 전원 같은 파라미터를 주면
    두 함수의 결과가 기계 정밀도로 일치합니다(검증 1).
    nouts >= 3 이면 (pr, 0, 0, 0, 3, runs) — 태그 플레이로 끝난 경우에만
    runs 가 남고(시간차 플레이), 포스·병살이면 0 입니다.
    도루는 trans_id_pa 가 타석 전에 처리합니다.
    """
    res = []

    def add(pr, n1, n2, n3, no, runs, tag=False):
        if _iszero(pr):
            return
        if no >= 3:
            if tag and runs:
                res.append((pr * Pb.tp_ok, 0, 0, 0, 3, runs))        # 시간차 플레이 (A17)
                res.append((pr * (1 - Pb.tp_ok), 0, 0, 0, 3, 0))
            else:
                res.append((pr, 0, 0, 0, 3, 0))
        else:
            res.append((pr, n1, n2, n3, no, runs))
    B = -1                                        # 타자 센티넬 -> _age 가 1 로

    def reach(nouts):
        """outcome_transitions.reach 의 주자 식별 버전 (타순 엔진 설정에서는 질량 0)."""
        out_, r0 = [], (1 if d3 else 0)
        br2 = ([(Pr2.roe_2home, 1, 0), (1 - Pr2.roe_2home, 0, d2)] if d2
               else [(1.0, 0, 0)])
        for p2, r2, o3 in br2:
            br1 = (([(1.0, 0, d1)] if o3 else
                    [(Pr1.roe_1to3, d1, 0), (1 - Pr1.roe_1to3, 0, d1)]) if d1
                   else [(1.0, 0, 0)])
            for p1, t3, t2 in br1:
                n3, n2, rr = (o3 or t3), t2, r0 + r2
                if (not d1) and (not n2):
                    out_.append((p2 * p1 * Pb.roe_x2,       0, B, n3, nouts, rr))
                    out_.append((p2 * p1 * (1 - Pb.roe_x2), B, n2, n3, nouts, rr))
                else:
                    out_.append((p2 * p1, B, n2, n3, nouts, rr))
        return out_

    def fc_out(nouts):
        """outcome_transitions.fc_out 의 주자 식별 버전."""
        if d1:
            if d2 and d3:
                return [(Pb.fc_home,     B, d1, d2, nouts + 1, 0),
                        (1 - Pb.fc_home, B, 0,  d2, nouts + 1, 1)]
            if d2:
                return [(Pb.fc_lead,     B, d1, 0,  nouts + 1, 0),
                        (1 - Pb.fc_lead, B, 0,  d2, nouts + 1, 0)]
            if d3:
                return [(Pb.fc_home13,     B, d1, 0, nouts + 1, 0),
                        (1 - Pb.fc_home13, B, 0,  0, nouts + 1, 1)]
            return [(1.0, B, 0, 0, nouts + 1, 0)]
        if d3:
            return [(1.0, B, 0, d2, nouts + 1, 0)]
        if d2:
            return [(1.0, B, 0, 0, nouts + 1, 0)]
        return []

    if oc == "K":
        add(1.0, d1, d2, d3, outs + 1, 0)
    elif oc == "K1B":                             # 낫아웃 출루
        if d1 and outs < 2:
            add(1.0, d1, d2, d3, outs + 1, 0)
        else:
            n1, n2, n3, r = d1, d2, d3, 0
            if n1:
                if n2:
                    if n3:
                        r = 1
                    n3 = n2
                    n2 = n1
                else:
                    n2 = n1
            add(1.0, B, n2, n3, outs, r)
    elif oc in ("FO", "FOi"):
        _sac = (Pr3.sac_fly if oc == "FO" else Pr3.sac_fly_i) if d3 else 0.0
        _tag = (Pr2.tag23   if oc == "FO" else Pr2.tag23_i)   if d2 else 0.0
        _t12 = (Pr1.t12     if oc == "FO" else Pr1.t12_i)     if d1 else 0.0
        for _p, _a, _b, _c, _o, _r in reach(outs):      # 뜬공 실책 출루(질량 0)
            add(Pb.roe_f * _p, _a, _b, _c, _o, _r)
        _k = 1.0 - Pb.roe_f
        if outs < 2 and (d1 or d2 or d3):
            br3 = ([(_sac, 1, 0, 0),                                # (prob, runs, stay3, out3)
                    ((1 - _sac) * Pr3.sf_outc, 0, 0, 1),
                    ((1 - _sac) * (1 - Pr3.sf_outc), 0, d3, 0)] if d3
                   else [(1.0, 0, 0, 0)])
            for p3, r3, stay3, o3 in br3:
                if d2 and not stay3:                                # (prob, stay2, to3, out2)
                    br2 = [(_tag, 0, d2, 0),
                           ((1 - _tag) * Pr2.t23_outc, 0, 0, 1),
                           ((1 - _tag) * (1 - Pr2.t23_outc), d2, 0, 0)]
                elif d2:
                    br2 = [(1.0, d2, 0, 0)]
                else:
                    br2 = [(1.0, 0, 0, 0)]
                for p2, stay2, to3, o2 in br2:
                    if d1 and not stay2:                            # (prob, stay1, to2, out1)
                        br1 = [(_t12, 0, d1, 0),
                               ((1 - _t12) * Pr1.t12_outc, 0, 0, 1),
                               ((1 - _t12) * (1 - Pr1.t12_outc), d1, 0, 0)]
                    elif d1:
                        br1 = [(1.0, d1, 0, 0)]
                    else:
                        br1 = [(1.0, 0, 0, 0)]
                    for p1, stay1, to2, o1 in br1:
                        add(_k * p3 * p2 * p1, stay1, (stay2 or to2), (stay3 or to3),
                            outs + 1 + o3 + o2 + o1, r3, tag=bool(o3 or o2 or o1))
        else:
            add(_k, d1, d2, d3, outs + 1, 0)
    elif oc == "GO":
        if outs == 2:
            for _p, _a, _b, _c, _o, _r in reach(outs):
                add(Pb.g2_safe * _p, _a, _b, _c, _o, _r)
            add(1 - Pb.g2_safe, 0, 0, 0, 3, 0)
        else:
            def ground(dp):
                out_ = []
                if not dp:
                    scen = [(1.0, "std")]
                elif d1 and d2 and d3:
                    _h, _r = Pb.dp123_homec, Pb.dp123_r2c
                    scen = [(_h, "home"), ((1 - _h) * _r, "r2"),
                            ((1 - _h) * (1 - _r), "std")]
                elif d1 and d2:
                    _t, _x, _r = Pb.dp12_tpc, Pb.dp12_r12c, Pb.dp12_r2c
                    scen = [(_t, "tp"), ((1 - _t) * _x, "r12"),
                            ((1 - _t) * (1 - _x) * _r, "r2"),
                            ((1 - _t) * (1 - _x) * (1 - _r), "std")]
                else:
                    scen = [(1.0, "std")]
                for ps, kind in scen:
                    if kind == "tp":
                        out_.append((ps, 0, 0, 0, outs + 3, 0))
                        continue
                    if kind == "home":                  # 타자+3루주자: 1루→2루, 2루→3루
                        out_.append((ps, 0, d1, d2, outs + 2, 0))
                        continue
                    if kind == "r12":                   # 1·2루주자 아웃, 타자 1루
                        out_.append((ps, B, 0, 0, outs + 2, 0))
                        continue
                    if kind == "r2":                    # 타자+2루주자: 1루→2루, 3루주자 득점
                        out_.append((ps, 0, d1, 0, outs + 2, 1 if d3 else 0))
                        continue
                    om = 2 if dp else 1
                    r1 = 0 if dp else d1
                    f2 = bool(d2 and d1)
                    f3 = bool(d3 and d1 and d2)
                    br3 = ([(1.0, 1, 0)] if f3 else
                           [(Pr3.g34_free, 1, 0), (1 - Pr3.g34_free, 0, d3)]) \
                          if d3 else [(1.0, 0, 0)]
                    for p3, r3, stay3 in br3:
                        if d2:
                            if f2:
                                br2 = [(1.0, 0, d2)]
                            elif not stay3:
                                br2 = [(Pr2.g23_free, 0, d2), (1 - Pr2.g23_free, d2, 0)]
                            else:
                                br2 = [(1.0, d2, 0)]
                        else:
                            br2 = [(1.0, 0, 0)]
                        for p2, stay2, to3 in br2:
                            n3 = stay3 or to3
                            if r1:
                                out_.append((ps * p3 * p2, 0, r1, n3, outs + om, r3))
                            else:
                                out_.append((ps * p3 * p2, 0, stay2, n3, outs + om, r3))
                return out_

            _roe = Pb.roe_gf if d1 else Pb.roe_gn
            _fcc = (Pb.fc_c if d1 else Pb.fc_nf_c) if (d1 or d2 or d3) else None
            for pr, a, b, c, no, rn in reach(outs):
                add(_roe * pr, a, b, c, no, rn)
            _nr = 1 - _roe
            if _fcc is None:
                for pr, a, b, c, no, rn in ground(False):
                    add(_nr * pr, a, b, c, no, rn)
            else:
                for pr, a, b, c, no, rn in reach(outs):
                    add(_nr * _fcc * Pb.fc_noout * pr, a, b, c, no, rn)
                for pr, a, b, c, no, rn in fc_out(outs):
                    add(_nr * _fcc * (1 - Pb.fc_noout) * pr, a, b, c, no, rn)
                _nf = _nr * (1 - _fcc)
                if d1:
                    for pr, a, b, c, no, rn in ground(True):
                        add(_nf * Pb.gidp_c * pr, a, b, c, no, rn)
                    for pr, a, b, c, no, rn in ground(False):
                        add(_nf * (1 - Pb.gidp_c) * pr, a, b, c, no, rn)
                else:
                    for pr, a, b, c, no, rn in ground(False):
                        add(_nf * pr, a, b, c, no, rn)
    elif oc in ("BB", "HBP", "IBB", "CI"):
        n1, n2, n3, r = d1, d2, d3, 0
        if n1:
            if n2:
                if n3:
                    r = 1
                n3 = n2
                n2 = n1
            else:
                n2 = n1
        add(1.0, B, n2, n3, outs, r)
    elif oc == "1B":
        br2 = ([(Pr2.s2_score, 1, 0, 0),                              # (prob, runs, occ3, out2)
                ((1 - Pr2.s2_score) * Pr2.s2_outc, 0, 0, 1),
                ((1 - Pr2.s2_score) * (1 - Pr2.s2_outc), 0, d2, 0)] if d2
               else [(1.0, 0, 0, 0)])
        for pr2, r2, occ3, o2 in br2:
            if d1:
                if occ3:
                    br1 = [(1.0, 0, d1, 0)]                           # (prob, to3, to2, out1)
                else:
                    br1 = [(Pr1.s1_to3, d1, 0, 0),
                           ((1 - Pr1.s1_to3) * Pr1.s1_outc, 0, 0, 1),
                           ((1 - Pr1.s1_to3) * (1 - Pr1.s1_outc), 0, d1, 0)]
            else:
                br1 = [(1.0, 0, 0, 0)]
            for pr1, to3, to2, o1 in br1:
                add(pr2 * pr1, B, to2, (occ3 or to3), outs + o2 + o1,
                    (1 if d3 else 0) + r2, tag=bool(o2 or o1))
    elif oc == "2B":
        r = (1 if d3 else 0) + (1 if d2 else 0)
        if d1:
            add(Pr1.d1_score,     0, B, 0,  outs, r + 1)
            add((1 - Pr1.d1_score) * Pr1.d1_outc, 0, B, 0, outs + 1, r, tag=True)
            add((1 - Pr1.d1_score) * (1 - Pr1.d1_outc), 0, B, d1, outs, r)
        else:
            add(1.0, 0, B, 0, outs, r)
    elif oc == "1Bi":                             # 내야안타: 전 주자 한 베이스
        add(1.0, B, d1, d2, outs, (1 if d3 else 0))
    elif oc == "3B":
        add(1.0, 0, 0, B, outs,
            (1 if d1 else 0) + (1 if d2 else 0) + (1 if d3 else 0))
    elif oc in ("HR", "4B"):                      # 4루타(그라운드홈런) 진루는 홈런과 같음
        add(1.0, 0, 0, 0, outs,
            1 + (1 if d1 else 0) + (1 if d2 else 0) + (1 if d3 else 0))
    else:
        raise ValueError(oc)
    return res


def trans_id_pa(d1, d2, d3, outs, oc, P):
    """타석 하나 = 타석 전 도루(A19) + 타석 결과 (주자 식별 버전).

    P(slot, outs) -> 그 슬롯의 (그 아웃카운트) 파라미터. slot 0=타자,
    1/2/3 = 타석 시작 시점에 그 베이스에 있던 주자. 기호 실행에서는 _SymP,
    MC 에서는 실제 선수의 AdvParams 를 돌려줍니다.
    반환 [(prob, n1, n2, n3, nouts, runs, pre)] — pre=True 는 도루사로 타석
    없이 이닝이 끝난 것(OVER0). 그 타자가 다음 이닝 선두타자입니다.
    도루 후 타석에서는 주자 파라미터 인자를 재배치해 신원을 유지합니다
    (1루주자가 2루로 가면 Pr2 자리에 1루주자 슬롯의 파라미터).
    """
    res = []

    # 고의4구(B13): 1루가 빈 득점권이면 타자의 ibb 만큼 볼넷 갈래를 먼저 떼고
    # 나머지 전부에 (1-ibb) 를 곱합니다. pa_transitions 와 같은 구조.
    if ibb_eligible(d1, d2, d3):
        ib = P(0, outs).ibb
        res.append((ib, -1, d2, d3, outs, 0, False))                   # 타자 1루, 밀림 없음
        sc = 1 - ib
    else:
        sc = 1.0

    def pa(e1, e2, e3, o, scale, P1, P2, P3):
        for q, n1, n2, n3, no, runs in trans_id(e1, e2, e3, o, oc,
                                               P1, P2, P3, P(0, o)):
            res.append((sc * scale * q, n1, n2, n3, no, runs, False))

    if d1 and not d2:
        R = P(1, outs)
        t, s = R.sb_try, R.sb_safe
        pa(0, d1, d3, outs, t * s, None, P(1, outs), P(3, outs))        # 2루 안착
        if outs + 1 >= 3:
            res.append((sc * t * (1 - s), 0, 0, 0, 3, 0, True))         # 도루사 3아웃
        else:
            pa(0, 0, d3, outs + 1, t * (1 - s), None, None, P(3, outs + 1))
        pa(d1, d2, d3, outs, 1 - t, P(1, outs), None, P(3, outs))       # 시도 없음
    elif d2 and not d3:
        R = P(2, outs)
        t, s = R.sb2_try, R.sb2_safe
        pa(d1, 0, d2, outs, t * s, P(1, outs), None, P(2, outs))        # 3루 안착
        if outs + 1 >= 3:
            res.append((sc * t * (1 - s), 0, 0, 0, 3, 0, True))
        else:
            pa(d1, 0, 0, outs + 1, t * (1 - s), P(1, outs + 1), None, None)
        pa(d1, d2, d3, outs, 1 - t, P(1, outs), P(2, outs), None)
    else:
        pa(d1, d2, d3, outs, 1.0, P(1, outs), P(2, outs), P(3, outs))
    return res


# ---------------------------------------------------------------- 기호 파라미터
class _Sym:
    """분기 확률을 '어떤 파라미터들의 곱'으로 기록하는 기호값.

    trans_id_pa 를 한 번만 기호로 돌려서 '분기 목록 + 계수 조리법' 을 뽑고,
    실제 숫자는 나중에 numpy 로 6만 개 연산자에 한꺼번에 먹입니다.
    인자 f 의 원소 = (slot, field, inv, outs). outs 를 인자마다 들고 다니는
    이유: 도루사 뒤의 타석은 아웃카운트가 하나 늘어난 파라미터를 써야 해서,
    같은 분기 안에 '타석 전(outs)' 과 '타석(outs+1)' 인자가 섞입니다.
    """
    __slots__ = ("k", "f")
    def __init__(self, k=1.0, f=()):
        self.k, self.f = k, tuple(f)          # k=상수배, f=((slot, field, inv, outs), ...)
    def __mul__(self, o):
        if isinstance(o, _Sym): return _Sym(self.k * o.k, self.f + o.f)
        return _Sym(self.k * o, self.f)
    __rmul__ = __mul__
    def __rsub__(self, o):                    # 1 - Sym
        if o != 1 or self.k != 1.0 or len(self.f) != 1:
            raise TypeError("1 - <단일 파라미터> 형태만 지원합니다")
        s, fl, inv, oo = self.f[0]
        return _Sym(1.0, ((s, fl, not inv, oo),))
    def __le__(self, o): return False
    def __repr__(self): return f"Sym({self.k},{self.f})"


def _iszero(x):
    return (x <= 0) if isinstance(x, float) else False


class _SymP:
    """슬롯 하나(와 아웃카운트)를 대표하는 기호 AdvParams."""
    __slots__ = ("slot", "outs")
    def __init__(self, slot, outs=0): self.slot, self.outs = slot, outs
    def __getattr__(self, name):
        if name not in _FIDX:
            raise AttributeError(name)
        return _Sym(1.0, ((self.slot, name, False, self.outs),))


# ---------------------------------------------------------------- 상태공간
def enumerate_states():
    """도달 가능한 (outs,d1,d2,d3) 전체. 라인업·파라미터와 무관합니다."""
    P = AdvParams(s1_to3=.5, s2_score=.5, d1_score=.5, gidp=.5, g23_free=.5,
                  g34_free=.5, sac_fly=.5, tag23=.5, sac_fly_i=.5, tag23_i=.5,
                  t12=.5, t12_i=.5, sb_try=.5, sb_safe=.5, sb2_try=.5, sb2_safe=.5,
                  s2_outc=.5, s1_outc=.5, d1_outc=.5, sf_outc=.5, t23_outc=.5,
                  t12_outc=.5, dp12_tpc=.5, dp12_r12c=.5, dp12_r2c=.5,
                  dp123_homec=.5, dp123_r2c=.5, tp_ok=.5, ibb=.5)
    Pf = lambda slot, o: P
    seen = {(0, 0, 0, 0)}
    frontier = [(0, 0, 0, 0)]
    while frontier:
        nxt = []
        for (o, a, b, c) in frontier:
            for oc in OUTCOMES:
                for q, n1, n2, n3, no, _r, pre in trans_id_pa(a, b, c, o, oc, Pf):
                    if pre or no >= 3:
                        continue
                    s = (no, _age(n1), _age(n2), _age(n3))
                    if max(s[1:]) > MAXD:
                        raise AssertionError(f"주자 거리 {s} 가 상한 {MAXD} 초과")
                    if s not in seen:
                        seen.add(s); nxt.append(s)
        frontier = nxt
    st = sorted(seen)
    return st, {s: i for i, s in enumerate(st)}


STATES, SIDX = enumerate_states()
NS = len(STATES)
OVER_ID = NS                   # 타석 결과로 이닝 종료 (다음 이닝 선두 = 다음 타자)
OVER0_ID = NS + 1              # 타석 전 도루사로 이닝 종료 (다음 이닝 선두 = 같은 타자)
_OCI = {o: i for i, o in enumerate(OUTCOMES)}


def _branches():
    """기호 실행으로 분기 목록을 한 번만 뽑는다.

    반환: (rows, pat_row, pat_col, nnz_of)
      rows = [(si, nnz|-1|-2, runs, oc_idx, outs, const, factors), ...]
             nnz=-1 은 이닝 종료(OVER), -2 는 타석 전 이닝 종료(OVER0).
      factors = ((key_col, field_idx, invert, outs), ...)
    """
    _cache = {}
    def SP(slot, o):
        k = (slot, o)
        if k not in _cache:
            _cache[k] = _SymP(slot, o)
        return _cache[k]
    raw = []
    pairs = set()
    for si, (o, a, b, c) in enumerate(STATES):
        slot_d = {0: 0, 1: a, 2: b, 3: c}             # 슬롯 -> key 열(거리)
        for oc in OUTCOMES:
            for q, n1, n2, n3, no, runs, pre in trans_id_pa(a, b, c, o, oc, SP):
                if isinstance(q, _Sym):
                    const, fac = q.k, q.f
                else:
                    const, fac = float(q), ()
                fac2 = []
                for (slot, fld, inv, fo) in fac:
                    d = slot_d[slot]
                    if slot and not d:
                        raise AssertionError(f"빈 베이스 슬롯 {slot} 파라미터 참조")
                    fac2.append((d, _FIDX[fld], inv, fo))
                if pre:
                    tgt = -2
                elif no >= 3:
                    tgt = -1
                else:
                    tgt = SIDX[(no, _age(n1), _age(n2), _age(n3))]
                    pairs.add((si, tgt))
                raw.append((si, tgt, runs, _OCI[oc], o, const, tuple(fac2)))
    pat = sorted(pairs)
    nnz_of = {p: i for i, p in enumerate(pat)}
    pr = np.array([p[0] for p in pat], dtype=np.int32)
    pc = np.array([p[1] for p in pat], dtype=np.int32)
    rows = [(si, (nnz_of[(si, tgt)] if tgt >= 0 else tgt), runs, oci, o, const, fac)
            for (si, tgt, runs, oci, o, const, fac) in raw]
    return rows, pr, pc, nnz_of


BRANCH, PAT_ROW, PAT_COL, _NNZ_OF = _branches()
NNZ = len(PAT_ROW)


def _branch_plan():
    """`IdEvaluator._make_small` 의 재료 — 가지(BRANCH) 4천여 개를 파이썬으로 하나씩 돌지 않고 배열로 한꺼번에 계산하기 위한 색인.

    값이 `_make` 의 반복문과 **글자까지** 같으려면 연산 순서가 같아야 합니다.
      · 곱하기  가지마다 '타자 확률 × 상수 × 인자1 × 인자2 …' 순서 — 인자 자리(p번째)별로 묶어 같은 순서로 곱합니다.
      · 더하기  같은 칸에 들어가는 가지들을 BRANCH 순서대로 — 칸마다 '몇 번째로 더해지는가'로 겹을 나눠,
                한 겹 안에서는 칸이 겹치지 않게 합니다(겹 순서 = 원래 더하는 순서).
    반환 dict: oci · const · runs (가지마다) / fac [(가지, 거리열, 아웃, 필드, 뒤집기)] / val · tov · tov0 · run [(가지, 칸)] 겹 목록
    """
    nb = len(BRANCH)
    plan = {"oci": np.array([b[3] for b in BRANCH], dtype=np.intp),
            "const": np.array([b[5] for b in BRANCH], dtype=np.float64),
            "runs": np.array([float(b[2]) for b in BRANCH], dtype=np.float64),
            "fac": []}
    for p in range(max(len(b[6]) for b in BRANCH)):
        sel = [i for i in range(nb) if len(BRANCH[i][6]) > p]
        fs = [BRANCH[i][6][p] for i in sel]
        plan["fac"].append((np.array(sel, dtype=np.intp),
                            np.array([f[0] for f in fs], dtype=np.intp),      # 거리(열쇠의 몇 번째 열)
                            np.array([f[3] for f in fs], dtype=np.intp),      # 그 인자의 아웃카운트
                            np.array([f[1] for f in fs], dtype=np.intp),      # 파라미터 필드
                            np.array([bool(f[2]) for f in fs], dtype=bool)))  # 1 − v 인가

    def layers(col_of):
        cnt, lay = {}, {}
        for i in range(nb):
            c = col_of(BRANCH[i])
            if c is None:
                continue
            r = cnt.get(c, 0)
            cnt[c] = r + 1
            a, b = lay.setdefault(r, ([], []))
            a.append(i)
            b.append(c)
        return [(np.array(lay[r][0], dtype=np.intp), np.array(lay[r][1], dtype=np.intp)) for r in sorted(lay)]

    plan["val"] = layers(lambda b: b[1] if b[1] >= 0 else None)
    plan["tov"] = layers(lambda b: b[0] if b[1] == -1 else None)
    plan["tov0"] = layers(lambda b: b[0] if (b[1] < 0 and b[1] != -1) else None)
    plan["run"] = layers(lambda b: b[0] if b[2] else None)
    return plan


_PLAN = _branch_plan()
SMALL_NK = 128                 # 연산자 줄 수가 이 이하면 가지를 한꺼번에 계산(_make_small) — 값은 같고, 실측으로 약 160줄까지 이쪽이 빠름


# ---------------------------------------------------------------- 연산자 빌더
class IdEvaluator:
    """주자 신원을 추적하는 '정확' 라인업 평가기.

    LineupEvaluator 와 인터페이스가 같습니다(rotations / expected_runs /
    runs_by_inning). 상태가 24 -> 66 으로 넓어진 것뿐이고 분산은 여전히 0 입니다.

    핵심 아이디어: 어떤 타순이든 '타자 슬롯 m' 의 전이연산자는
        key(m) = (lineup[m], lineup[m-1], ..., lineup[m-5])
    6-튜플로 완전히 결정됩니다(주자 최대거리 5). 9! = 362,880 타순이 쓰는
    연산자는 9x8x7x6x5x4 = 60,480 개뿐이라 전부 미리 만들어두면 됩니다.
    게다가 희소 패턴(비영 504/4,422 = 11%)이 파라미터 값과 무관하게 같아서,
    패턴은 공유하고 값만 (60480, 504) 로 들고 있으면 됩니다.
      dense float64 로 들면 2.17GB, 이 방식은 308MB.
    """

    def __init__(self, rates, params, max_pa=12, innings=9, OR=OutsOR()):
        self.n = len(rates)
        self.max_pa, self.innings = max_pa, innings
        self._idx = [(np.arange(9) + k) % 9 for k in range(9)]
        if _is_advparams(params):
            params = [params] * self.n
        pn = [_norm_params(p, OR) for p in params]
        self.PARAM = np.array(
            [[[getattr(pn[i][oc], f) for f in _FIELDS] for oc in range(3)]
             for i in range(self.n)], dtype=np.float64)
        self.RATES = np.array(
            [[rates[i].get(o, 0.0) for o in OUTCOMES] for i in range(self.n)],
            dtype=np.float64)
        bad = np.abs(self.RATES.sum(axis=1) - 1.0)
        if bad.max() > 1e-9:
            raise ValueError(f"확률벡터 합이 1이 아닙니다 (최대 오차 {bad.max():.2e})")
        self._ix = {}
        self.VAL = self.TOV = self.TOV0 = self.R = None

    # ---- 연산자 값 만들기 (벡터화)
    def _make(self, keys):
        """keys: (NK,6) int array -> (VAL (NK,NNZ), TOV (NK,NS), R (NK,NS))

        줄 수가 적으면(SMALL_NK 이하) `_make_small` — 같은 값을 가지 반복 없이. 많으면 아래 반복문(줄 수가 많을 때는 이쪽이 빠름)."""
        NK = len(keys)
        if 0 < NK <= SMALL_NK:
            return self._make_small(keys)
        return self._make_loop(keys)

    def _make_small(self, keys):
        """`_make_loop` 와 글자까지 같은 값 — 가지를 배열로 한꺼번에(연산 순서는 `_branch_plan` 설명대로 그대로).

        반복문은 가지 4천여 개를 파이썬으로 도는 고정 비용이 줄 수와 상관없이 한 번에 약 0.07초라, 타순 하나(연산자 9개)를
        채점할 때마다 그 비용을 치릅니다. 여기서는 (줄 × 가지) 배열 하나로 계산합니다."""
        keys = np.asarray(keys)
        NK = len(keys)
        pl = _PLAN
        kt = keys.T                                                      # (6, 줄)
        # 배열은 (가지, 줄) 로 둡니다 — 가지를 골라 내는 일이 줄 단위 복사가 되어 빠릅니다(값은 놓는 방향과 무관).
        W = self.RATES[kt[0]].T[pl["oci"]] * pl["const"][:, None]        # 타자 확률 × 상수 (상수 1.0 이면 값 그대로)
        for sel, d, fo, fi, inv in pl["fac"]:
            V = self.PARAM[kt[d], fo[:, None], fi[:, None]]              # (그 자리에 인자가 있는 가지, 줄)
            W[sel] = W[sel] * np.where(inv[:, None], 1.0 - V, V)
        VAL = np.zeros((NNZ, NK)); TOV = np.zeros((NS, NK))
        TOV0 = np.zeros((NS, NK)); R = np.zeros((NS, NK))
        for bi, ci in pl["val"]:
            VAL[ci] += W[bi]
        for bi, ci in pl["tov"]:
            TOV[ci] += W[bi]
        for bi, ci in pl["tov0"]:
            TOV0[ci] += W[bi]
        for bi, ci in pl["run"]:
            R[ci] += W[bi] * pl["runs"][bi][:, None]
        return (np.ascontiguousarray(VAL.T), np.ascontiguousarray(TOV.T),
                np.ascontiguousarray(TOV0.T), np.ascontiguousarray(R.T))

    def _make_loop(self, keys):
        """연산자 값 — 가지를 하나씩(기준 구현). 줄 수가 많을 때(전수 준비 60,480줄) 씁니다."""
        NK = len(keys)
        VAL = np.zeros((NK, NNZ)); TOV = np.zeros((NK, NS))
        TOV0 = np.zeros((NK, NS)); R = np.zeros((NK, NS))
        rate_cache = {}
        for (si, nz, runs, oci, o, const, fac) in BRANCH:
            pr = rate_cache.get(oci)
            if pr is None:
                pr = rate_cache[oci] = self.RATES[keys[:, 0], oci]
            w = pr if const == 1.0 else pr * const
            for (d, fi, inv, fo) in fac:            # fo = 그 인자의 아웃카운트
                v = self.PARAM[keys[:, d], fo, fi]
                w = w * (1.0 - v) if inv else w * v
            if nz >= 0:
                VAL[:, nz] += w
            elif nz == -1:
                TOV[:, si] += w
            else:
                TOV0[:, si] += w                    # 타석 전 이닝 종료(도루사)
            if runs:
                R[:, si] += w * runs
        return VAL, TOV, TOV0, R

    def prepare_all(self, verbose=False):
        """9명으로 만들 수 있는 60,480 개 연산자를 전부 미리 만든다."""
        import itertools
        if self.VAL is not None and len(self._ix) == 60480:
            return
        keys = np.array(list(itertools.permutations(range(9), 6)), dtype=np.int32)
        self._ix = {tuple(int(x) for x in k): i for i, k in enumerate(keys)}
        self.VAL, self.TOV, self.TOV0, self.R = self._make(keys)
        if verbose:
            mb = (self.VAL.nbytes + self.TOV.nbytes + self.TOV0.nbytes
                  + self.R.nbytes) / 1e6
            print(f"연산자 {len(keys):,}개 준비  메모리 {mb:.0f} MB")

    def _rows(self, lineup):
        need, ks = [], []
        for m in range(9):
            k = tuple(lineup[(m - d) % 9] for d in range(6))
            ks.append(k)
            if k not in self._ix:
                need.append(k)
        if need:
            arr = np.array(need, dtype=np.int32)
            self._add_rows(need, *self._make(arr))
        return [self._ix[k] for k in ks]

    def _add_rows(self, need, V, O_, O0_, R_):
        """새로 만든 연산자 줄을 붙이고 열쇠 → 줄 번호를 적습니다."""
        if self.VAL is None:
            self.VAL, self.TOV, self.TOV0, self.R = V, O_, O0_, R_
            base = 0
        else:
            base = len(self.VAL)
            self.VAL = np.vstack([self.VAL, V])
            self.TOV = np.vstack([self.TOV, O_])
            self.TOV0 = np.vstack([self.TOV0, O0_])
            self.R = np.vstack([self.R, R_])
        for j, k in enumerate(need):
            self._ix[k] = base + j

    def _inning_tables(self, lineup):
        ki = self._rows(lineup)
        T = np.zeros((9, NS, NS + 2))
        T[:, PAT_ROW, PAT_COL] = self.VAL[ki]
        T[:, np.arange(NS), OVER_ID] = self.TOV[ki]
        T[:, np.arange(NS), OVER0_ID] = self.TOV0[ki]
        R9 = self.R[ki]
        vec = np.zeros((9, NS)); vec[:, SIDX[(0, 0, 0, 0)]] = 1.0
        er = np.zeros(9); nxt = np.zeros((9, 9)); ar = np.arange(9)
        for k in range(self.max_pa):
            j = self._idx[k % 9]                  # 리드 i 의 타자슬롯 = (i+k)%9
            er += np.einsum('is,is->i', vec, R9[j])
            nv = np.einsum('is,isj->ij', vec, T[j])
            nxt[ar, (ar + k + 1) % 9] += nv[:, OVER_ID]
            nxt[ar, (ar + k) % 9] += nv[:, OVER0_ID]   # 도루사 3아웃: 같은 타자가 선두
            vec = nv[:, :NS]
        return er, nxt

    def rotations(self, lineup, innings=None):
        er, nxt = self._inning_tables(lineup)
        M = np.eye(9); tot = np.zeros(9)
        for _ in range(self.innings if innings is None else innings):
            tot += M @ er
            M = M @ nxt
        return [tuple(lineup[(s + r) % 9] for s in range(9)) for r in range(9)], tot

    def expected_runs(self, lineup, innings=None):
        return self.rotations(lineup, innings)[1][0]

    def runs_by_inning(self, lineup):
        er, nxt = self._inning_tables(lineup)
        p = np.zeros(9); p[0] = 1.0
        out = np.zeros(self.innings)
        for i in range(self.innings):
            out[i] = p @ er
            p = p @ nxt
        return out


def evaluate_all_id(ev, progress=None):
    """9! = 362,880 전수 평가 (주자 신원 추적). 회전 트릭으로 이닝계산 8!회.

    반환: (lineups (362880,9) uint8, vals (362880,) float64)
    """
    import itertools as _it
    ev.prepare_all()
    N = 362880
    lus = np.empty((N, 9), dtype=np.uint8)
    vals = np.empty(N, dtype=np.float64)
    i = 0
    for c, p in enumerate(_it.permutations(range(1, 9))):
        rot, v = ev.rotations((0,) + p)
        lus[i:i+9] = rot; vals[i:i+9] = v; i += 9
        if progress and c % 4000 == 0 and c:
            progress(c, 40320)
    return lus, vals


# ================================================================ 이닝별 비율
#
# _4_offense_lineup 8~10부(상대 매치업 · 불펜 · 승률)는 이닝마다 상대 투수가 달라서 확률벡터가
# 이닝별로 다릅니다. IdEvaluator 는 한 벌의 벡터로 60,480 개 연산자를 미리
# 만들어 9! 을 26초에 훑는데, 이닝별 벡터를 쓰면 그 캐시가 '서로 다른 벡터
# 세트 수'만큼 불어납니다(세트당 0.36GB). 캐시 없이 전수를 돌리면 며칠입니다.
#
# 그래서 2단계로 나눕니다.
#   1단계  이닝 평균 벡터 하나로 9! 전수 순위        (IdEvaluator, 캐시 O)
#   2단계  상위 top 개만 이닝별 벡터로 다시 채점     (아래 평가기, 캐시 X)
#
# 1단계가 상위 후보를 놓치지만 않으면 2단계가 정확한 순서를 냅니다.
# `two_stage(..., verbose=True)` 가 '1단계 순위 몇 위까지 2단계 1위가 올라왔나'
# 를 찍어주니, 그 값이 top 에 가까우면 top 을 늘리세요.

class MatchupIdEvaluator:
    """이닝마다 다른 확률벡터를 쓰는 주자식별(66상태) 평가기.

    per_inning_rates: 길이 innings 의 리스트. 각 원소는 선수 9명의 확률벡터
        리스트. **같은 리스트 객체를 여러 이닝이 공유하면** 그 이닝들은 연산자를
        같이 씁니다 — `_2_matchup.build_game_rates` 와 `_2_bullpen.build_inning_rates`
        가 이미 그렇게 캐시해서 돌려줍니다(hard_switch=6 이면 세트가 2개뿐).

    인터페이스는 LineupEvaluator · IdEvaluator · MatchupEvaluator 와 같습니다
    (rotations / expected_runs / runs_by_inning).

    ⚠️ 서로 다른 벡터 세트가 2개를 넘으면 prepare_all() 메모리가 0.36GB x 세트수
    로 늘어납니다. 전수탐색은 세트가 1~2개일 때만 쓰고, 그 외에는 two_stage() 로.
    """

    def __init__(self, per_inning_rates, params=AdvParams(), max_pa=18,
                 OR=OutsOR()):
        self.innings = len(per_inning_rates)
        self.max_pa = max_pa
        seen, self._sets, self._map = {}, [], []
        for r in per_inning_rates:
            k = id(r)
            if k not in seen:
                seen[k] = len(self._sets)
                self._sets.append(IdEvaluator(r, params, max_pa=max_pa,
                                              innings=1, OR=OR))
            self._map.append(seen[k])

    @property
    def n_sets(self):
        """서로 다른 확률벡터 세트 수. 메모리·속도를 좌우합니다."""
        return len(self._sets)

    def prepare_all(self, verbose=False):
        for j, e in enumerate(self._sets):
            if verbose:
                print(f"  벡터 세트 {j + 1}/{len(self._sets)}", end="  ")
            e.prepare_all(verbose=verbose)

    def _ensure(self, lineups):
        """이 타순들이 쓸 전이연산자를 **모든 세트에 한 번에** 만들어 둡니다(이미 있는 것은 건너뜀).

        세트마다 따로 만들면 `_make` 를 세트 수만큼 부릅니다. 여기서는 세트들의 확률 · 파라미터를 선수 축으로 이어 붙이고
        열쇠에 (세트 번호 × 선수 수)를 더해 `_make` 를 한 번만 부릅니다 — 줄마다 읽는 값이 같아 결과도 글자까지 같습니다."""
        keys, seen = [], set()
        for lu in lineups:
            for m in range(9):
                k = tuple(lu[(m - d) % 9] for d in range(6))
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        jobs = []
        for e in self._sets:
            need = [k for k in keys if k not in e._ix]
            if need:
                jobs.append((e, need))
        if not jobs:
            return
        if len(jobs) == 1:
            e, need = jobs[0]
            e._add_rows(need, *e._make(np.array(need, dtype=np.int32)))
            return
        n = jobs[0][0].n
        st = _Stacked(np.concatenate([e.RATES for e, _ in jobs]), np.concatenate([e.PARAM for e, _ in jobs]))
        arr = np.concatenate([np.array(need, dtype=np.int32) + n * j for j, (e, need) in enumerate(jobs)])
        V, O_, O0_, R_ = st._make(arr)
        pos = 0
        for e, need in jobs:
            m = len(need)
            e._add_rows(need, V[pos:pos + m].copy(), O_[pos:pos + m].copy(), O0_[pos:pos + m].copy(), R_[pos:pos + m].copy())
            pos += m

    def _tables(self, lineup):
        self._ensure([lineup])
        return [e._inning_tables(lineup) for e in self._sets]

    def rotations(self, lineup, innings=None):
        tb = self._tables(lineup)
        M = np.eye(9)
        tot = np.zeros(9)
        for i in range(self.innings if innings is None else innings):
            er, nxt = tb[self._map[i]]
            tot += M @ er
            M = M @ nxt
        return [tuple(lineup[(s + r) % 9] for s in range(9))
                for r in range(9)], tot

    def expected_runs(self, lineup, innings=None):
        return float(self.rotations(lineup, innings)[1][0])

    def runs_by_inning(self, lineup):
        tb = self._tables(lineup)
        p = np.zeros(9)
        p[0] = 1.0
        out = np.zeros(self.innings)
        for i in range(self.innings):
            er, nxt = tb[self._map[i]]
            out[i] = p @ er
            p = p @ nxt
        return out


class _Stacked:
    """여러 세트의 확률 · 파라미터를 선수 축으로 이어 붙인 것 — `IdEvaluator._make` 를 한 번에 부르기 위한 껍데기."""
    _make = IdEvaluator._make
    _make_small = IdEvaluator._make_small
    _make_loop = IdEvaluator._make_loop

    def __init__(self, RATES, PARAM):
        self.RATES, self.PARAM = RATES, PARAM


def avg_rates(per_inning_rates, weights=None):
    """이닝별 벡터를 한 벌로 평균냅니다 — 2단계의 1단계(전수 순위) 입력.

    weights 를 안 주면 이닝을 똑같이 봅니다. 뒤 이닝일수록 타석이 줄어드는
    걸 반영하고 싶으면 이닝별 타석수를 넣으세요.
    """
    n = len(per_inning_rates[0])
    w = np.ones(len(per_inning_rates)) if weights is None \
        else np.asarray(weights, dtype=float)
    w = w / w.sum()
    out = []
    for i in range(n):
        v = {o: float(sum(wi * r[i].get(o, 0.0)
                          for wi, r in zip(w, per_inning_rates)))
             for o in OUTCOMES}
        s = sum(v.values())
        out.append({o: x / s for o, x in v.items()})
    return out


def _canon(lu):
    """회전 9개 중 0번 선수가 맨 앞에 오는 것. 회전끼리 묶는 열쇠입니다.

    반환: (대표 타순 c, 회전번호 r)  —  rotations(c) 의 r 번째가 곧 lu 입니다.
    rotations 는 c 를 왼쪽으로 r 칸 민 것을 r 번째로 내므로, 0번 선수가 lu 의
    k 자리에 있으면 r = (-k) % 9 입니다. (여기서 k 를 그대로 쓰면 엉뚱한
    회전의 점수를 읽습니다 — 값이 조용히 틀립니다.)
    """
    k = list(lu).index(0)
    return tuple(lu[(k + j) % 9] for j in range(9)), (-k) % 9


def score_many(ev, lineups, progress=None):
    """타순 여러 개를 정밀 평가. 회전은 한 번에 9개씩 나오므로 묶어서 씁니다.

    반환: vals (len(lineups),)
    """
    lineups = [tuple(int(x) for x in lu) for lu in lineups]
    groups = {}
    for j, lu in enumerate(lineups):
        c, k = _canon(lu)
        groups.setdefault(c, []).append((j, k))
    vals = np.empty(len(lineups), dtype=np.float64)
    if hasattr(ev, "_ensure"):                    # 이닝별 평가기 — 후보 전부의 연산자를 세트마다 한 번에(값은 같음)
        ev._ensure(list(groups))
    for i, (c, members) in enumerate(groups.items()):
        _, v = ev.rotations(c)
        for j, k in members:
            vals[j] = v[k]
        if progress and i % 20 == 0 and i:
            progress(i, len(groups))
    return vals


def optimize_inning(per_inning_rates, params=AdvParams(), top=300, max_pa=18,
                    OR=OutsOR(), weights=None, max_sets_exhaustive=2,
                    verbose=True, progress=None):
    """이닝별 벡터 아래의 최적 타순. 벡터 세트 수를 보고 방식을 고릅니다.

    전수  (세트 <= max_sets_exhaustive)
        세트마다 연산자 캐시 0.36GB 를 얹고 9! 를 그대로 훑습니다. 근사 없음.
        `build_game_rates(..., hard_switch=6)` 처럼 세트가 2개면 여기로 옵니다.

    2단계 (세트가 그보다 많음)
        1) 이닝 평균 벡터 한 벌로 9! 전수 순위        (캐시 O, 30초)
        2) 상위 `top` 개만 이닝별 벡터로 다시 채점    (후보들의 연산자를 한 번에 만들어 몇 초 —
           2026-10-09 전에는 타순마다 · 세트마다 따로 만들어 약 3분이었음. 값은 같음)
        세트가 9개면 전수 캐시가 3.2GB 라 못 얹습니다. 그래서 1단계로 후보를
        좁힙니다. `best_rank1`(정밀 1위가 1단계 몇 위였나)이 top 에 가까우면
        1단계가 간신히 건진 것이므로 top 을 늘려 다시 도세요.

    반환 dict
        방식        "전수" | "2단계"
        cand        정밀 채점된 타순 (전수면 362,880개)
        vals        그 값들 (R/G)
        best        최적 타순 튜플
        best_val    그 값
        n_sets      서로 다른 벡터 세트 수
        best_rank1  2단계일 때만 — 정밀 1위의 1단계 순위 (전수면 None)
        lus1,vals1  2단계일 때만 — 1단계 전수 결과
    """
    import time
    ev2 = MatchupIdEvaluator(per_inning_rates, params, max_pa=max_pa, OR=OR)

    if ev2.n_sets <= max_sets_exhaustive:
        t0 = time.time()
        ev2.prepare_all()
        lus, vals = evaluate_all_id(ev2, progress=progress)
        b = int(np.argmax(vals))
        if verbose:
            print(f"전수 (벡터 세트 {ev2.n_sets}개, 캐시 {ev2.n_sets * 0.36:.1f}GB)  "
                  f"{len(vals):,}개  최고 {vals.max():.4f} R/G  "
                  f"({time.time() - t0:.0f}초)")
        return {"방식": "전수", "cand": lus, "vals": vals,
                "best": tuple(int(x) for x in lus[b]), "best_val": float(vals[b]),
                "n_sets": ev2.n_sets, "best_rank1": None,
                "lus1": None, "vals1": None}

    t0 = time.time()
    ev1 = IdEvaluator(avg_rates(per_inning_rates, weights), params,
                      max_pa=max_pa, OR=OR)
    lus1, vals1 = evaluate_all_id(ev1, progress=progress)
    del ev1
    order = np.argsort(-vals1)
    cand = lus1[order[:top]]
    if verbose:
        print(f"1단계 전수 {len(vals1):,}  최고 {vals1.max():.4f} R/G  "
              f"({time.time() - t0:.0f}초)")

    t1 = time.time()
    vals2 = score_many(ev2, cand)
    b = int(np.argmax(vals2))
    if verbose:
        print(f"2단계 후보 {len(cand)}  최고 {vals2.max():.4f} R/G  "
              f"(벡터 세트 {ev2.n_sets}개, {time.time() - t1:.0f}초)")
        print(f"  정밀 1위는 1단계 {b + 1}위였습니다"
              f"{'  ← top 을 늘리세요' if b + 1 > top * 0.8 else ''}")
    return {"방식": "2단계", "cand": cand, "vals": vals2,
            "best": tuple(int(x) for x in cand[b]), "best_val": float(vals2[b]),
            "n_sets": ev2.n_sets, "best_rank1": b + 1,
            "lus1": lus1, "vals1": vals1}

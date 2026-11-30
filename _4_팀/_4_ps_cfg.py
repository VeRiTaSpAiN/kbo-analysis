"""
포스트시즌 엔진 설정 — 5번 · 6번 공통 (11-16)
============================================
사용자 11-16 「5번 테스트하고 그대로 6번에 넣을거야 만약 5번이 바뀌면 6번도 바뀌게 해놔」.
5번(`_5_postseason_check`) 2부에서 지난 포스트시즌으로 시험해 고른 값을 **여기 한 곳에만** 적습니다.
5번 `P9_CFG` · 6번 `N_CFG` 가 모두 `cfg()` 를 읽으므로, 값을 바꾸면 두 노트북이 같이 바뀌고
(저장 열쇠에 설정이 들어가 있어) 둘 다 다시 계산합니다.

- 선수 벡터 = **3번 정규시즌 엔진과 같은 규칙**(`VEC_RULE` '3번' — 타자 · 투수 감쇠 + 항목별 세기, `_4_ps_rule.PostSeason._state3`).
  5번 2부(2022 ~ 26 포스트시즌 5,661타석): 예전 포스트시즌 규칙보다 로그 손실 −31.9 ± 6.8(5시즌 모두 같은 쪽).
  세기 · λ 는 3번 값 그대로(2부 격자에서 바꿔도 ±1.3 SE 안), 맞대결 `K_H2H` 1600 그대로.
- 구원 따로 수축(예전 `PIT_RELIEF`)은 감쇠 규칙에 없어 뺐습니다(3번과 같음).
- 바꿀 때: 아래 값을 고치고 5번 2부로 다시 시험 → 5번 3부(일정대로) · 6번이 같이 바뀝니다.
"""

EXTRA_MAX = 15      # 포스트시즌 연장 15회(그래도 동점이면 무승부)

# 팀의 첫 포스트시즌 경기 예상 라인업 규칙 — 5번 4부 채점으로 고름(6번 NOW_LU_RULE 기본값 · 5번 3부 복기 ① 같은 규칙)
LU_RULE = "수비자리별(시즌+8×최근20)·지명자리·타순마지막경기"

# 3번 노트북 설정 셀(11-16 기준)과 같은 값 — 3번에서 값이 바뀌면 여기도 손으로 맞추고 5번 2부로 다시 확인합니다
BAT_K_ITEM = {"삼진": 40, "홈런": 70, "땅볼": 80, "단타": 250, "장타": 400}
PIT_K_ITEM = {"삼진": 60, "볼넷": 150, "땅볼": 90, "뜬공": 250, "단타": 700, "홈런": 900, "장타": 2500}


def cfg(my_team="LG", max_inn=EXTRA_MAX):
    """포스트시즌 엔진 설정(`_4_ps_rule.PostSeason` 의 cfg). my_team 은 복기 저장 열쇠에만 쓰임."""
    return dict(MY_TEAM=my_team, VEC_RULE="3번",
                K_BAT=147, K_PIT=263,                    # 감쇠 규칙에서는 안 씀(옛 규칙 비교용으로 남김)
                K_BLEND=300, K_BLEND_PIT=300,            # 3번과 같음(투수 200 → 300)
                MIN_PRIOR_PA=150, K_NEW=150, MIN_CUR_PA=20, BAT_NEW_START="집단", BAT_NEW_BASE=0.5,
                BAT_RULE="감쇠", BAT_LAM=0.7, BAT_K_DECAY=150, BAT_K_ITEM=dict(BAT_K_ITEM),
                PIT_RULE="감쇠", PIT_LAM=0.65, PIT_K_DECAY=300, PIT_K_ITEM=dict(PIT_K_ITEM),
                PIT_NEW_START=True, PIT_W2=0.5, PIT_FIRST_START="집단",
                K_H2H=1600, ERRORS_AS_OUTS=True, ENV_YEARS=2, MAX_INN=max_inn,
                RESP_RUNNER=True)                        # 11-25 사용자 — 책임 주자(공식 9.16, 3번과 같음): 투수별 실점을 내보낸 투수에게(투수 기록 끝 칸). 팀 점수 · 승패는 그대로


def old_cfg(my_team="LG", max_inn=EXTRA_MAX):
    """11-16 전까지 쓰던 포스트시즌 설정(비교용 — 5번 2부). 선수 벡터 = `_4_ps_vectors` + 구원 따로 수축."""
    return dict(MY_TEAM=my_team, K_BAT=147, K_PIT=263, K_BLEND=300, K_BLEND_PIT=200, MIN_PRIOR_PA=150, K_NEW=150, MIN_CUR_PA=20,
                BAT_NEW_START="집단", K_H2H=1600, ERRORS_AS_OUTS=True, ENV_YEARS=2, MAX_INN=max_inn,
                PIT_RELIEF=dict(K_PIT=350, K_COMP=(150, 175, 550), W2=0.5))

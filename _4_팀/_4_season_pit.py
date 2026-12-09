"""
투수 벡터 — 선발 · 구원을 각자의 리그 평균 쪽으로 수축 (2026-10-16 사용자: '선발과 구원 둘이 다르게', 정규시즌 3 · 7번만)
==================================================================================================================
예전(`_4_season_sim.vectors`): 모든 투수를 선발 + 구원을 합친 리그 평균 쪽으로 당김 → 구원이 선발보다 볼넷이 많아서
선발은 볼넷을 많게, 구원은 적게 예상(2025: 선발 100타석당 9.80 예상 · 9.43 실제, 구원 11.08 · 11.77).
지금: 투수마다 **주 역할**(전년도 + 그 시즌 전날까지 선발 타석 vs 구원 타석이 더 많은 쪽)의 **전년도 리그 평균**(그 역할 타석만)
쪽으로 수축. 식은 같음 — 전년도 v0 = (전년도 수 + K_PIT × 역할 리그) ÷ (전년도 타석 + K_PIT), 없으면 역할 리그,
올해 v = (올해 수 + K_BLEND_PIT × v0) ÷ (올해 타석 + K_BLEND_PIT). log5 의 분모(리그)는 전과 같이 리그 전체.

시험(10-16, 타석 결과 로그우도 · 전날까지 기록 · 타자는 확정 규칙 · ± 경기 묶음 2SE, 지금(공통 리그) 대비)
  K_BLEND_PIT  2024 선발 · 구원(전년도 없음 — 올해 섞기만)   2025 선발 · 구원     2026(확인용) 선발 · 구원
  200 → 300    +10 ± 10 · +8 ± 8                             +21 ± 10 · +6 ± 8   —
  주 역할 리그 + 300                                          +25 ± 12 · +13 ± 12  +3 ± 45 · +25 ± 13
  볼넷 · 사구(100타석당, 예상 / 실제) 2025 선발 9.54 / 9.43 · 구원 11.66 / 11.77, 2026 선발 9.81 / 9.30 · 구원 12.22 / 12.71
  세세한 격자(10-16 사용자 — K_PIT 100 ~ 700 을 25 씩 × K_BLEND_PIT 200 ~ 600 을 5 씩, 주 역할 리그, 2025 + 2026 로그우도 합):
    선발 최적 K_PIT · K_BLEND_PIT(값은 공개본에서 뺌), 지금 대비 +61
    구원 최적 K_PIT · K_BLEND_PIT(값은 공개본에서 뺌), 지금 대비 +21
    → 선발은 지난 기록을 더 오래 믿고, 구원은 올해를 더 빨리 반영. 설정 PIT_K.
    최고 근처는 평평함— 단위 숫자 자체는 의미 없음.
통계적으로 짚을 점
  - 여러 K 중 좋은 것을 고른 값이라 이득이 조금 부풀려짐 — 고른 값은 네 칸(2 시즌 × 2 역할) 모두 같은 방향이라 고름.
  - 남은 볼넷 차이는 그해 리그 환경 변화(2026 구원 볼넷 증가)와 엔진 쪽(좌우 · 고의4구 · 교체) — 이 수정으로 3번에서 본
    선발 볼넷 −0.47(경기당) 중 약 0.1 만 설명됨.
  - 포스트시즌 엔진(5 · 6번)은 손대지 않음(사용자 10-16 — 포스트시즌은 따로, `_4_ps_vectors`).
  - 야수 등판 · 투수 타격 타석은 모델 재료에서 뺌(사용자 10-16) — 큰 점수 차에서 야수에게 친 기록이 타자 벡터 · 리그 평균에 섞이지 않게.

전전년도 기록(10-17 사용자 확정, 설정 PIT_W2)
  전년도 수 C0 대신 C0 + PIT_W2 × 전전년도 수를 씀(모든 투수 — 전년도가 없던 투수(군 복무 · 부상 · 2년 만에 돌아온 외국인)는 전전년도 기록에서 출발).
  주 역할도 전년도 기록이 없으면 전전년도 선발 · 구원 타석을 더해 정함. 투수만 — 타자는 지금 규칙(사용자 10-17: 결과가 이미 좋음).
  시험(2026만 가능 — 2023 자료 없음, 2024 기록 사용, 지금 규칙 대비 로그우도 · ± 경기 묶음 2SE):
    w     구원           선발          전체
    0.3   +18.3 ± 6.4    +3.5 ± 6.2    +21.8 ± 9.0
    0.5   +26.0 ± 9.4    +3.8 ± 8.6    +29.8 ± 13.0     ← 채택(교차 확인이 안 돼 보수적으로; Marcel 5:4:3 환산 0.8 보다 덜 믿음)
    1.0   +34.4 ± 15.6    0.0 ± 13.3   +34.4 ± 20.9
    w 0.5: 좋아진 투수 105 · 나빠진 57, 투수 부트스트랩 95 % +15 ~ +44. 이득은 전년도 201 ~ 300타석 구원에서 가장 큼(한 시즌 구원 기록은 얇음).
    전전년도 없이 K_PIT 만 낮추면 오히려 나빠짐(−26) — 이득은 세기 조정이 아니라 새 정보에서 옴. K 값은 그대로(다시 맞춰도 ±1 안쪽).
  통계적으로 짚을 점: w 를 2026 에서 고르고 2026 에서 채점 — 이득이 조금 부풀려졌을 수 있음. 2027 시즌이 끝나면 다른 시즌 확인 가능.

구원 항목별 올해 섞기 세기(10-17 사용자 확정, 설정 PIT_K_COMP)
  구원은 올해 섞는 세기(K_BLEND_PIT)를 항목마다 다르게 — 삼진(낫아웃 출루 포함) · 볼넷 · 사구 · 나머지(안타 · 아웃 · 홈런) 세 칸(값은 공개본에서 뺌).
  삼진 · 볼넷은 투수 본인 능력이라 빨리 안정되고(DIPS), 인플레이 결과 · 홈런은 운이 커서 천천히 믿음. 나머지는 비율을 유지한 채
  (1 − 삼진 − 볼넷사구) 로 맞춤. 전년도 수축(K_PIT)은 그대로. 선발은 항목별로 나눠도 교차 이득 없음 → 하나.
  시험(한 시즌으로 고르고 다른 시즌에서 채점, ± 경기 묶음 2SE, 항목 하나씩): 삼진 2025 → 26 +2.1 ± 6.5 · 26 → 25 +6.3 ± 4.9,
  볼넷사구 +4.1 ± 5.9 · +2.6 ± 5.7, 나머지 +5.8 ± 7.3 · +6.0 ± 6.8. 셋 함께: 2025 +15.8 ± 10.9, 2026(전전년도 0.5 켬) +12.6 ± 10.2.
  평균 삼진 · 볼넷 예상은 거의 그대로 — 이득은 투수 개인을 가리는 정확도.
"""

import copy
import os

import numpy as np

import _4_season_sim as SS

NO = SS.NO
ROLE_ANY = "합침"       # 12-01 사용자 — 역할을 모르는 기록 없는 투수(임시 선수 역할 빈칸): 출발점 = 선발 · 구원을 합친 투수 전체 값(`_4_live_ind.Temp.role` 이 이 글자를 줌)


def _role_rates(x):
    out = {}
    x = SS.pit_view(x, SS.PIT_KEY)                                  # 12-04 사용자 8 — 투수 입력: 타석 도중 투수 교체 타석 뺌
    for r, g in (("선발", x[x.pitcher_role.eq("선발")]), ("구원", x[~x.pitcher_role.eq("선발")]), (ROLE_ANY, x)):
        g = g[g.oc.isin(SS.OUTS)]
        c = g.oc.value_counts().reindex(SS.OUTS, fill_value=0).to_numpy(float)
        out[r] = c / max(c.sum(), 1)
    return out


def main_role(prior, cur, prior2=None):
    """투수마다 주 역할 — 선발 타석 − 구원 타석(전년도 + 올해 전날까지)이 양수면 선발, 음수면 구원, 같으면 None.
    prior2(10-17): 전년도 기록이 없는 투수는 전전년도 타석도 더함."""
    x = __import__("pandas").concat([prior, cur])
    s = (x.pitcher_role.eq("선발").astype(int) * 2 - 1).groupby(x.pitcher_code).sum()
    if prior2 is not None and len(prior2):
        s2 = (prior2.pitcher_role.eq("선발").astype(int) * 2 - 1).groupby(prior2.pitcher_code).sum()
        s2 = s2[~s2.index.isin(prior.pitcher_code.unique())]
        s = s.add(s2, fill_value=0)
    return {int(k): ("선발" if v > 0 else "구원") for k, v in s.items() if v != 0}


# ---------------------------------------------------------------- 투수 집단(10-16) — 외국인 · 아시아쿼터 · 국내
# 원본에 국적 칸이 없어 이름으로 나눔: 한국 이름 = 3글자 + 첫 글자가 한국 성씨(두 글자 성 포함), 또는 2글자 + 첫 글자 성씨 + 끝 글자가
# 외래어식(트 · 즈 · 토 · 스 …)이 아님. 아시아쿼터는 시즌별 명단(사용자 확인 10-16) — 이름이 한국식이어도(왕옌청) 명단이 먼저.
SURNAME = set("김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예경봉사부가복태목형피두감음빈동온호범좌팽승간상갈시")
SURNAME2 = ("남궁", "황보", "제갈", "선우", "독고", "사공", "서문")
FOREIGN_END = set("트즈토스크드프브그르")
ASIA_QUOTA = {"2026": {"시라카와", "스기모토", "케네디", "토다", "타케다", "타무라", "타카다", "이이무라", "쿄야마",
                       "미야지", "유토", "왕옌청", "사토시", "웰스", "데일"}}      # 2027 개막 때 그해 명단을 더할 것. 사토시(삼성) 10-23 사용자
#   11-19 사용자 확인 — 웰스(LG 투수) · 데일(KIA 타자) 더함(호주 국적), 긴지로(SSG) · 쿠싱(한화)은 부상 대체 외국인이라 뺌(이름 규칙으로 '외국인').
#   2026 = KIA 데일 → 시라카와 · KT 스기모토 · LG 웰스 → 케네디 · NC 토다 · SSG 타케다 · 두산 타무라 → 타카다 · 롯데 쿄야마 → 이이무라 · 삼성 미야지 → 사토시 · 히어로즈 유토 · 한화 왕옌청
GROUP_FIX = {("2025", "감보아"): "외국인", ("2026", "사우어"): "외국인"}   # {(시즌, 이름): '외국인' | '국내' | '아시아쿼터'} — 자동 구분이 틀린 선수(10-23 사용자)
# 11-19 사용자 확인 — 세 글자 이름의 첫 글자가 한국 성씨와 같아 '국내' 로 잘못 묶이던 외국인 11명(2022 ~ 2026 팀별 외국인 명단을 전부 대조). 뛴 시즌마다 적음 — 다음 시즌에도 뛰면 그 시즌을 더할 것
_FOREIGN_BY_SEASON = {"오스틴": ("2023", "2024", "2025", "2026"), "피렐라": ("2022", "2023"), "도슨": ("2023", "2024"), "마티니": ("2022",), "마틴": ("2023",),
                      "위즈덤": ("2025",), "피터스": ("2022",), "구드럼": ("2023",), "제러드": ("2024",), "노바": ("2022",), "태너": ("2023",)}
GROUP_FIX.update({(_s, _n): "외국인" for _n, _ss in _FOREIGN_BY_SEASON.items() for _s in _ss})


def korean_name(nm):
    nm = str(nm).split("(")[0].strip()
    if nm[:2] in SURNAME2 and len(nm) in (3, 4):
        return True
    if len(nm) == 3:
        return nm[0] in SURNAME
    if len(nm) == 2:
        return nm[0] in SURNAME and nm[1] not in FOREIGN_END
    return False


def pitcher_group(name, season):
    nm = str(name).split("(")[0].strip()
    if (str(season), nm) in GROUP_FIX:
        return GROUP_FIX[(str(season), nm)]
    if nm in ASIA_QUOTA.get(str(season), ()):
        return "아시아쿼터"
    return "국내" if korean_name(nm) else "외국인"


def group_rates(x, season, group, role, min_n=300):
    """그 시즌 그 집단 · 그 역할 투수들의 타석 비율(묶음) — 타석이 min_n 미만이면 None. role = `ROLE_ANY` 면 선발 · 구원 타석 모두(12-01)."""
    if role not in ("선발", "구원", ROLE_ANY):
        raise ValueError(f"group_rates — 역할 {role!r} 를 모름(선발 · 구원 · {ROLE_ANY})")
    if not len(x):
        return None
    g = x if role == ROLE_ANY else x[x.pitcher_role.eq("선발") == (role == "선발")]
    g = SS.pit_view(g, SS.PIT_KEY)                                  # 12-04 사용자 8 — 투수 입력: 타석 도중 투수 교체 타석 뺌
    nm = g.groupby(SS.PIT_KEY).rec_pitcher_name.first()           # 12-02 사용자 — 결과는 기록 투수 몫(`SS.PIT_KEY`)
    codes = [c for c, n in nm.items() if pitcher_group(n, season) == group]
    g = g[g[SS.PIT_KEY].isin(codes) & g.oc.isin(SS.OUTS)]
    if len(g) < min_n:
        return None
    c = g.oc.value_counts().reindex(SS.OUTS, fill_value=0).to_numpy(float)
    return c / c.sum()


_KS = [SS.IDX["K"], SS.IDX["K1B"]]
_BS = [SS.IDX["BB"], SS.IDX["HBP"]]
_RS = [i for i in range(NO) if i not in _KS + _BS]


def _blend_comp(c1, n1, v0, kk, kbb, kr):
    """항목별 섞기 — 삼진 · 볼넷사구는 각자 세기로, 나머지는 세기 kr 로 섞은 비율을 남은 확률에 맞춤."""
    def bl(k):
        v = (c1 + k * v0) / (n1 + k) if n1 else v0
        return v / v.sum()
    a, b, c = bl(kk), bl(kbb), bl(kr)
    v = np.zeros(NO)
    v[_KS], v[_BS] = a[_KS], b[_BS]
    v[_RS] = c[_RS] / c[_RS].sum() * (1 - v[_KS].sum() - v[_BS].sum())
    return v


def day_pitchers(pa, date):
    """그날 경기에 나온 투수 {코드: (역할, 이름)} — 역할은 그날 선발로 나왔으면 '선발'(경기 전에 발표되는 선발), 아니면 '구원'.
    올해 첫 등판이라 아직 기록이 없는 투수에게 출발 벡터를 주려고(10-23, PIT_FIRST_START). 누가 나오는지만 쓰고 결과는 안 씀."""
    x = pa.loc[pa.game_date == date, ["pitcher_code", "pitcher_role", "pitcher_name"]].dropna(subset=["pitcher_code"])
    out = {}
    for c, r, nm in zip(x.pitcher_code.astype(int), x.pitcher_role, x.pitcher_name):
        if c not in out or r == "선발":
            out[c] = ("선발" if r == "선발" else "구원", nm)
    return out


def day_starters(pa, date):
    """그날 경기의 선발 투수 {코드: ('선발', 이름)} — 경기 전에 발표되는 예고 선발(① 경기 전날 · ② 당일 단계가 아는 것, 12-01 사용자). 구원으로 나온 투수는 안 들어감."""
    return {c: v for c, v in day_pitchers(pa, date).items() if v[0] == "선발"}


def small_group(prior, min_prior=150):
    """국내 신규 투수 첫 등판 출발점(10-23 사용자) — 전년도 상대 타자 min_prior 미만 투수들의 전년도 결과 합(역할 구분 없음)."""
    cp = SS._counts(prior, SS.PIT_KEY)                     # 12-02 — 기록 투수
    sm = [v for v in cp.values() if v.sum() < min_prior]
    if not sm:
        return None
    g = np.sum(sm, axis=0)
    return g / g.sum()


def pit_vectors(prior, cur, k_pit, k_blend_pit, k_role=None, season=None, new_start=True, prior2=None, w2=0.0, k_comp=None,
                first_start=None, extra=None, rule=None, lam="공개본에서 뺌", k_item=None, k_base="공개본에서 뺌", prior_more=(), gbase=None, role_src=None):
    """투수 벡터 {코드: (벡터, 올해 타석, 전년도 타석)} — 주 역할의 리그(전년도, 없으면 올해 전날까지) 쪽으로.
    k_role = {'선발': (K_PIT, K_BLEND_PIT), '구원': (…)} 를 주면 주 역할마다 다른 세기(10-16).
    new_start(10-16): 전년도 기록이 없는 투수의 출발점 — 외국인 · 아시아쿼터는 '전년도 같은 집단 · 같은 역할 투수 묶음'(전년도 그 묶음
    타석이 300 이상일 때), 그 밖(국내 · 묶음 없음)은 역할 리그. 시험(2025 · 26): 새 외국인 선발 +18 ± 14 · +15 ± 14, 삼진 · 볼넷 · 홈런
    평균이 실제와 맞음. 새 아시아쿼터는 2026 이 첫 해라 2027 부터 2026 아시아쿼터 묶음에서 출발(아직 검증 안 됨).
    prior2 · w2(10-17): 전년도 수 대신 '전년도 수 + w2 × 전전년도 수' — 둘 다 없을 때만 새 투수 출발점.
    k_comp(10-17): {'구원': (삼진, 볼넷사구, 나머지)} — 그 역할은 올해 섞는 세기를 항목마다(K_BLEND_PIT 대신).
    first_start='집단' · extra = `day_pitchers`(10-23 사용자): 전년도 · 전전년도 · 올해 기록이 모두 없는 투수의 **첫 등판**도 벡터를 줌 —
    국내 = 소표본 집단(`small_group`, 시험 `claude/기록없음투수_확률시험_20261023.md` — 첫 등판 +7.2 ± 8.5, 볼넷 · 삼진 비율이 실제에 가까움),
    외국인 · 아시아쿼터 = 위 new_start 묶음(없으면 역할 리그). 역할 = 그날 역할. 둘째 등판부터는 지금 규칙 그대로(국내 = 역할 리그 —
    시즌 내내 집단 출발은 −1.6 ± 5.7 로 이득 없음).
    rule='감쇠'(11-11 사용자, 설정 PIT_RULE — 3번만): 위 두 단계(전년도 수축 → 올해 섞기) 대신 타자처럼 한 식 —
      결과 칸 c 마다 (올해 수 + Σ lam ⁿ × n년 전 수 + K_c × 역할 리그_c) ÷ (상대 타자 합 + K_c) 뒤 합 1 로. n년 전 = prior(1년 전) 다음 prior_more(2 · 3 · 4년 전 타석표 순서, 있는 만큼).
      K_c = `SS.k_items(k_base, k_item)`(설정 PIT_K_ITEM — 묶음마다). k_role · k_comp · w2 는 식에 안 씀(w2 · prior2 는 주 역할 · '기록 없음' 판단에만).
      역할 리그 자리 = 예전과 같음: 1 · 2년 전 기록이 모두 없는 외국인 · 아시아쿼터는 전년도 같은 집단 · 같은 역할 묶음, 첫 등판 국내 투수는 소표본 집단.
      11-11 클라우드 시험(2024 · 25 · 26 주 단위 전날까지, 167,420타석, 지금 규칙 대비 로그우도 ± 경기 묶음 SE — 두 해로 맞추고 뺀 해 채점):
        지금 틀 숫자만 다시 선발 −2 ± 2 · 구원 −39 ± 9(지금 숫자는 이미 맞음) / 지금 틀 두 단계 모두 7묶음 +108 ± 17 · +45 ± 13 / 감쇠 틀 세기 하나 +27 ± 11 · +3 ± 13 /
        **감쇠 틀 7묶음 선발 +129 ± 19 · 구원 +80 ± 16**. 맞춘 값이 선발 · 구원 거의 같음(값은 공개본에서 뺌)
        → 한 벌(값은 공개본에서 뺌)을 정해 놓고 채점 +232 ± 25(해마다 +70 · +97 · +65, 선발 +136 · 구원 +96 — 세 해 전체로 맞춘 값을
        반올림한 것이라 조금 부풀려짐, 공정한 값은 위 +209). 타자 항목별(BAT_K_ITEM)과 같이 +342 ± 29. 보정 기울기 삼진 1.16 → 1.00 · 단타 0.89 → 1.00 · 장타 0.63 → 0.96 · 땅볼 1.13 → 0.97.
        뜻: 삼진 · 땅볼 · 볼넷은 투수 본인 것, 피안타 · 피홈런은 거의 리그 값(DIPS).
    gbase(11-17 사용자, 설정 GROUP_BASE — `GroupBase.pit`): 외국인 · 아시아쿼터 · 신인 투수는 역할 리그(· 새 외국인 묶음 · 첫 등판 소표본 집단) 대신
      '전년도 같은 묶음 · 같은 역할 투수들의 전년도 결과' 쪽으로(국내 기존 투수는 그대로). 설명 `GroupBase`.
    role_src(11-30 사용자) = (전년도, 올해 전날까지, 전전년도) **흐름용** 타석표 — 주 역할(선발 타석 − 구원 타석)은 실제 있었던 등판을 세는 것이라
      배우는 재료에서 뺀 줄(`엔진제외_범위` 경기째 · 등판전부)도 셈. 안 주면 prior · cur · prior2 로(예전과 같음)."""
    LR = _role_rates(prior if len(prior) else cur)
    use2 = prior2 is not None and len(prior2) and w2
    rp_, rc_, r2_ = role_src if role_src is not None else (prior, cur, prior2)
    role = main_role(rp_, rc_, r2_ if use2 else None)
    cp, cc = SS._counts(prior, SS.PIT_KEY), SS._counts(cur, SS.PIT_KEY)        # 12-02 사용자 — 투수 결과는 기록 투수(`SS.PIT_KEY`) · 주 역할(위 role)은 던진 투수 흐름 그대로
    if use2:
        cp = dict(cp)
        for code, c2 in SS._counts(prior2, SS.PIT_KEY).items():
            cp[code] = cp[code] + w2 * c2 if code in cp else w2 * c2
    names = cur.groupby(SS.PIT_KEY).rec_pitcher_name.first().to_dict() if len(cur) else {}
    decay = rule == "감쇠"
    if decay:                                              # 11-11 — 해마다 따로(무게 lam ⁿ): 1년 전 = prior, 2 · 3 · 4년 전 = prior_more
        hist = [SS._counts(prior, SS.PIT_KEY)] + [SS._counts(x, SS.PIT_KEY) for x in prior_more]
        kv_ = SS.k_items(k_base, k_item)
    ps = str(int(season) - 1) if season else None
    pool = {}
    res = {}
    codes = set(cp) | set(cc)
    if decay:
        for h_ in hist:
            codes |= set(h_)
    first = {}
    if first_start == "집단" and extra:                     # 10-23 — 올해 첫 등판(기록 전혀 없음)
        first = {int(c): v for c, v in extra.items() if int(c) not in codes}
        codes |= set(first)
        names = {**names, **{c: v[1] for c, v in first.items() if c not in names}}
        G_first = small_group(prior)
    ex_role = {int(c): v[0] for c, v in extra.items()} if (decay and extra) else {}
    for code in codes:        # 전전년도만 있고 올해 아직 안 나온 투수도 벡터를 가짐(엔진은 나온 투수만 씀)
        c0, c1 = cp.get(code), cc.get(code)
        n0 = float(c0.sum()) if c0 is not None else 0.0
        n1 = float(c1.sum()) if c1 is not None else 0.0
        r = first[int(code)][0] if int(code) in first else role.get(int(code), "구원")
        if decay and int(code) not in first and int(code) not in role and extra and int(code) in ex_role:
            r = ex_role[int(code)]                         # 11-11 — 3 · 4년 전 기록만 있는 투수(1 · 2년 전 · 올해 없음): 주 역할을 못 정하므로 그날 역할
        if r not in LR:                                    # 12-01 — 모르는 역할 글자는 조용히 구원으로 읽지 않음
            raise ValueError(f"pit_vectors — 투수 {code} 의 역할 {r!r} 를 모름(선발 · 구원 · {ROLE_ANY})")
        Lr = LR[r]                                         # 역할 `ROLE_ANY`(12-01 사용자 — 역할 모르는 기록 없는 투수) = 선발 · 구원을 합친 투수 전체
        if int(code) in first:
            if G_first is not None and pitcher_group(names[code], season) == "국내":
                Lr = G_first
        kp, kb = k_role.get(r, (k_pit, k_blend_pit)) if k_role else (k_pit, k_blend_pit)      # 12-01 — 역할 `ROLE_ANY` 는 k_role 에 없음 → 역할 구분 없는 세기(감쇠 규칙은 kp · kb 를 안 씀)
        if not n0 and new_start and season and code in names:
            grp = pitcher_group(names[code], season)
            if grp in ("외국인", "아시아쿼터"):
                if (grp, r) not in pool:
                    pool[(grp, r)] = group_rates(prior, ps, grp, r)
                if pool[(grp, r)] is not None:
                    Lr = pool[(grp, r)]
        if gbase is not None:                              # 11-17 — 외국인 · 아시아쿼터 · 신인은 묶음 평균 기준(GROUP_BASE)
            gb = gbase(int(code), names.get(code), r)
            if gb is not None:
                Lr = gb
        if decay:                                          # 11-11 — 감쇠 규칙(모든 투수 한 식, 항목별 세기)
            tot = c1.copy() if c1 is not None else np.zeros(NO); wn = n1
            for i_, h_ in enumerate(hist, 1):
                cm = h_.get(code)
                if cm is not None:
                    tot = tot + (lam ** i_) * cm; wn += (lam ** i_) * float(cm.sum())
            v = (tot + kv_ * Lr) / (wn + kv_)
            res[int(code)] = (v / v.sum(), n1, n0)
            continue
        v0 = (c0 + kp * Lr) / (n0 + kp) if n0 else Lr
        if int(code) in first:
            v = v0
        elif k_comp and r in k_comp:
            v = _blend_comp(c1, n1, v0, *k_comp[r])
        else:
            v = (c1 + kb * v0) / (n1 + kb) if n1 else v0
        res[int(code)] = (v / v.sum(), n1, n0)
    return res


# ============================================================ 11-17 묶음 기준점(설정 GROUP_BASE)
class GroupBase:
    """외국인 · 아시아쿼터 · 신인의 수축 기준점 = 전년도에 같은 묶음이던 선수들의 전년도 결과 합(투수는 같은 역할 타석만) (11-17 사용자 「선수들을 묶어서」).
    국내 기존 선수는 None(엔진 지금 기준 그대로 — 타자 리그 · 소표본 집단 섞음, 투수 역할 리그).
    묶음(시즌 s 기준, 판정 재료는 s 이전 시즌만):
      외국인 · 아시아쿼터 = 이름(`pitcher_group` — 타자도 같은 함수) / 신인 = 국내 · 자료(2022 ~)의 전년도까지 누계 타자 60타석 · 투수 30이닝 이내(리그규정 표창규정 제7조)
      · 나이(s − 생년) 25 이하('입단 5년 이내' 대신 — 생년 `_4_birth`, 모르면 나이 조건 없이).
    기준점 = (그 묶음 전년도 수 + 2,000 × 전년도 전체(투수는 그 역할) 비율) ÷ (그 묶음 전년도 타석 + 2,000). 전년도에 그 묶음이 없으면 아시아쿼터 → 외국인, 그 밖은 None.
    11-17 클라우드 시험(2024 · 25 · 26 주 단위 전날까지 167,420타석, 항목별 세기를 두 해로 다시 맞추고 뺀 해 채점, 같은 방식으로 맞춘 지금 규칙 대비 로그우도 ± 경기 묶음 SE):
      타자 +38 ± 10(해마다 +16 · +9 · +14, 외국인 +36) · 투수 선발 +28 ± 8 · 구원 +33 ± 7(해마다 +30 · +23 · +9, 신인 +66).
      국내 기존까지 묶음(나이대 · 직전 성적)으로 바꾸면 손해(국내 −15 · −17, 성적 묶음은 본인 기록과 겹침). 나이 조건 없이 신인을 고르면 투수 +50."""
    K = 2000

    def __init__(self, pa_m, season, birth=None, flow=None, asia_bat_as_foreign=False):
        self.season = str(season)
        self.birth = birth or {}
        # 12-04 사용자 9 — 아시아쿼터 '타자'는 표본이 적어 외국인 묶음과 같은 기준점(설정 ASIA_BAT_AS_FOREIGN — 3 · 7 · 7 날짜별 · 8번 같은 값, 2번 13부와 같은 뜻).
        #   기준점 재료(전년도 묶음 타석)도 아시아쿼터 타자를 외국인 묶음에 넣음. 투수 아시아쿼터는 따로 그대로. 판정(`label`)은 바꾸지 않음.
        self.asia_bat_as_foreign = bool(asia_bat_as_foreign)
        x = pa_m[pa_m.oc.isin(SS.OUTS)]
        self.x = x
        self.xf = x if flow is None else flow[flow.oc.isin(SS.OUTS)]      # 11-30 — 흐름용(신인 판정의 누계 타석 · 이닝은 실제 있었던 일을 셈 — 재료에서 뺀 줄도 포함)
        self.bnames = x.groupby("batter_code").batter_name.first().to_dict()
        self.pnames = {**x.groupby("pitcher_code").pitcher_name.first().to_dict(),
                       **x.groupby(SS.PIT_KEY).rec_pitcher_name.first().to_dict()}      # 12-02 — 던진 투수 · 기록 투수 이름 모두(한쪽에만 나오는 코드도 묶음 판정이 '국내' 로 새지 않게)
        self._car = {}
        self._lab = {}
        self.fix = {}          # 11-17 — {코드: 묶음} 직접 정함(7번 명단 파일 '묶음' 칸 — 기록에 없는 새 선수 · 임시 선수). 비면 자동 판정
        p = str(int(self.season) - 1)
        self.tb = self._targets("b", p)
        self.tp = {r: self._targets("p", p, r) for r in ("선발", "구원")}
        self.tp[ROLE_ANY] = self._targets("p", p, None)      # 12-01 사용자 — 역할 모르는 기록 없는 투수: 같은 묶음의 선발 · 구원 타석 모두(기준 = 전년도 투수 전체)

    def _career(self, kind, s):
        if (kind, s) not in self._car:
            y = self.xf[self.xf.season.astype(str) < s]
            if kind == "b":
                c = y.groupby("batter_code").size()
            else:
                c = y.groupby("pitcher_code").outs_made.sum() / 3.0
            self._car[(kind, s)] = {int(k): float(v) for k, v in c.items()}
        return self._car[(kind, s)]

    def label(self, kind, code, name, s):
        key = (kind, int(code), s)
        if s == self.season and int(code) in self.fix:
            return self.fix[int(code)]
        if key not in self._lab:
            nm = name if name is not None else (self.bnames if kind == "b" else self.pnames).get(int(code))
            g = pitcher_group(nm, s) if nm is not None else "국내"
            if g == "국내":
                b = self.birth.get(int(code))
                lim = 60 if kind == "b" else 30
                g = "신인" if (self._career(kind, s).get(int(code), 0.0) <= lim and (b is None or int(s) - b <= 25)) else "국내"
            self._lab[key] = g
        return self._lab[key]

    def _targets(self, kind, p, role=None):
        y = self.x[self.x.season.astype(str) == p]
        if kind == "p" and role is not None:
            y = y[y.pitcher_role.eq("선발") == (role == "선발")]
        if not len(y):
            return {}
        col, nmc = ("batter_code", "batter_name") if kind == "b" else (SS.PIT_KEY, "rec_pitcher_name")      # 12-02 — 투수 결과는 기록 투수
        o = y.oc.map(SS.IDX).to_numpy()
        allv = np.bincount(o, minlength=NO).astype(float)
        L = allv / allv.sum()
        lab = np.array([self.label(kind, c, n, p) for c, n in zip(y[col].astype(int), y[nmc])])
        if kind == "b" and self.asia_bat_as_foreign:                 # 12-04 사용자 9 — 아시아쿼터 타자 타석은 외국인 묶음 재료로
            lab = np.where(lab == "아시아쿼터", "외국인", lab)
        out = {}
        for g in ("외국인", "아시아쿼터", "신인"):
            m = lab == g
            if m.any():
                v = np.bincount(o[m], minlength=NO).astype(float)
                t = (v + self.K * L) / (v.sum() + self.K)
                out[g] = t / t.sum()
        return out

    @staticmethod
    def _pick(tg, g):
        if g == "국내":
            return None
        if g in tg:
            return tg[g]
        return tg.get("외국인") if g == "아시아쿼터" else None

    def bat(self, code, name=None):
        g = self.label("b", code, name, self.season)
        if g == "아시아쿼터" and self.asia_bat_as_foreign:           # 12-04 사용자 9 — 아시아쿼터 타자 = 외국인 묶음 기준점
            g = "외국인"
        return self._pick(self.tb, g)

    def pit(self, code, name=None, role="구원"):
        if role not in self.tp:                              # 12-01 — 모르는 역할 글자면 기준점이 조용히 사라지던 것 → 멈춤
            raise ValueError(f"GroupBase.pit — 투수 {code} 의 역할 {role!r} 를 모름({' · '.join(self.tp)})")
        return self._pick(self.tp[role], self.label("p", code, name, self.season))


POS_MIN_BAT = 30     # 타자로 이만큼 이상 나온 선수가 투수로 나온 타석 = 야수 등판(10-16 사용자: 분석에서 뺌)


def pos_pitch_codes(pa, min_bat=POS_MIN_BAT):
    """야수 등판 투수 코드 — 타자 타석이 min_bat 이상인 선수(2024 ~ 26: 박정우 · 강백호 · 데이비슨 · 도태훈)."""
    n = pa.groupby("batter_code").size()
    return set(int(c) for c in n[n >= min_bat].index) & set(int(c) for c in pa.pitcher_code.dropna().unique())


def pit_bat_codes(pa, min_bat=POS_MIN_BAT):
    """타석에 선 투수 코드 — 투수로 30타자 이상 상대했고 타자 타석은 30 미만인 선수(2024 ~ 26: 권휘 · 문승원 · 백승현 · 정우영 · 김기훈 · 유영찬 · 박시원, 8타석)."""
    nb, np_ = pa.groupby("batter_code").size(), pa.groupby("pitcher_code").size()
    return set(int(c) for c in np_[np_ >= min_bat].index) - set(int(c) for c in nb[nb >= min_bat].index)


def _before(pa, before):
    """누가 야수 · 투수인지 가를 때 보는 타석 — before(시즌)를 주면 그 시즌 전 시즌들만(11-26 사용자, 미래 자료 ④: 예전엔 표 전체라 지난 시즌 계산에 뒤 시즌 타석 수가 들어갔음)."""
    return pa if before is None else pa[pa.season.astype(str).str[:4].astype(int) < int(before)]


def odd_mask(pa, min_bat=POS_MIN_BAT, before=None):
    """뺄 타석 — 야수가 던진 타석 + 투수가 친 타석(10-16 사용자). before = 그 시즌(엔진 · X_OF) — 가르는 기준은 그 시즌 전 타석 수, 빼는 것은 표 전체에서."""
    base = _before(pa, before)
    return pa.pitcher_code.isin(pos_pitch_codes(base, min_bat)) | pa.batter_code.isin(pit_bat_codes(base, min_bat))


def drop_pos(pa, min_bat=POS_MIN_BAT, before=None):
    """야수 등판 타석 · 투수 타격 타석을 뺀 타석표(투수 · 타자 양쪽 기록에서 모두 빠짐). before = 그 시즌(`odd_mask`) — 안 주면 예전처럼 표 전체로 가름(4번 등)."""
    return pa[~odd_mask(pa, min_bat, before)]


class RosterExtra:
    """그날 1군 명단(`_4_roster.build` 의 경기별명단 ROS) — 올해 기록이 0이고 그날 경기에도 안 나온 명단 선수(콜업 직후 벤치 등)에게도
    출발 벡터를 주려고(10-24 사용자, 설정 ROSTER_START). get(date) → (타자 코드 set, {투수 코드: (역할 '구원', 이름)}).
    그 날짜 경기가 ROS 에 없으면(아직 안 한 경기 — 7번 5 · 6부) now_bats · now_pits(오늘 명단 · 정해진 선발은 역할 '선발').
    기록 있는 선수의 벡터는 그대로 — 벡터가 없던 선수만 생김(타자 = BAT_NEW_START 집단, 투수 = PIT_FIRST_START 출발점)."""

    def __init__(self, ROS, now_bats=(), now_pits=None, min_roster=25):
        x = ROS[["날짜", "code", "구분", "이름"]]
        self.by = {}
        for d, g in x.groupby(x.날짜.astype(str).str[:10]):
            b = set(int(c) for c in g[g.구분 == "타자"].code)
            pp = g[g.구분 == "투수"]
            self.by[d] = (b, {int(c): ("구원", str(n)) for c, n in zip(pp.code, pp.이름)})
        self.now_bats, self.now_pits = set(int(c) for c in now_bats), dict(now_pits or {})
        # 12-01 사용자 — ① 경기 전날 단계용: 팀마다 날짜별 명단(같은 날 더블헤더는 첫 경기). min_roster = 이보다 적은 명단(원본이 덜 받힌 경기)은 '직전 경기'로 안 씀(`_4_roster.MIN_ROSTER` 와 같은 값)
        self.min = int(min_roster)
        self.by_team = {}
        if "팀" in ROS.columns:
            y = ROS[["game_id", "날짜", "팀", "code", "구분", "이름"]].sort_values(["날짜", "game_id"], kind="mergesort")
            for (d, t), g in y.groupby([y.날짜.astype(str).str[:10], "팀"], sort=True):
                g = g[g.game_id == g.game_id.iloc[0]]
                pp = g[g.구분 == "투수"]
                self.by_team.setdefault(t, {})[d] = (set(int(c) for c in g[g.구분 == "타자"].code), {int(c): ("구원", str(n)) for c, n in zip(pp.code, pp.이름)})
        self.days = SS.hand_days(ROS) if "투타" in ROS.columns else None      # 12-01 — 명단 투타 글자의 날짜별 기록(`SS.Season._side_keys` 가 그 날짜 전 손 표에 씀)
        # 11-26 — 명단 '양타' 선수. 11-27 — 시즌별 표 {선수: ((시즌, 손), …)}(`SS.switch_table`). 명단표에 투타 칸이 없으면(옛 표) None — `Season.state` 가 멈춤
        self.sw = SS.switch_table(ROS) if "투타" in ROS.columns else None

    def switch_of(self, season):
        """그 시즌 명단의 {선수 코드: 손}(11-27 사용자 — '그 시즌까지'가 아니라 '그 시즌 명단'. 그 시즌 명단에 없는 선수는 그 전 가장 가까운 시즌 — `SS.switch_at`)."""
        if self.sw is None:
            raise KeyError("경기별명단에 '투타' 칸이 없습니다 — 11-26 뒤의 `_4_roster.build` 로 다시 만든 명단표가 필요합니다")
        return SS.switch_at(self.sw, season)

    def get(self, date, stage=None):
        """그 날짜 1군 명단 (타자 코드 set, {투수 코드: (역할, 이름)}). stage 1(① 경기 전날, 12-01 사용자) = 그날 경기하는 팀마다 **그 팀 직전 경기 명단**(같은 해, 명단이 min 명 이상인 경기)
        — 당일 등록 · 말소를 모르는 명단. 그 해 직전 경기가 없는 팀(개막전)은 그날 명단. 그 날짜 경기가 명단표에 없으면(아직 안 한 경기) 단계와 무관하게 now_bats · now_pits
        (노트북이 그 단계에 맞는 명단을 넣음 — 7번)."""
        d = str(date)[:10]
        if stage != 1 or d not in self.by:
            return self.by.get(d, (self.now_bats, self.now_pits))
        if not self.by_team:
            raise KeyError("경기별명단에 '팀' 칸이 없어 직전 경기 명단을 만들 수 없습니다(STAGE 1)")
        b, p = set(), {}
        for t, dd in self.by_team.items():
            if d not in dd:
                continue
            prev = [x for x in dd if x < d and x[:4] == d[:4] and len(dd[x][0]) + len(dd[x][1]) >= self.min]
            src = dd[max(prev)] if prev else dd[d]
            b |= src[0]; p.update(src[1])
        return b, p


def staged(SEA, stage, day_bat=None):
    """시즌 재료의 그 단계 사본(12-01 사용자) — 같은 표 · 같은 재료를 가리키고 설정에 STAGE 만 넣음(1 = ① 경기 전날 · 2 = ② 경기 당일).
    설정이 달라져 경기마다 저장하는 결과의 열쇠 · 동시 계산의 날짜 재료가 단계마다 따로 잡힘. day_bat = 그 단계의 대주자 벤치 명단(`_3_pinch_run.day_bat(ENT_OF.staged(단계), …)`)."""
    if stage not in (1, 2):
        raise ValueError(f"staged — 단계는 1 또는 2: {stage!r}")
    o = copy.copy(SEA)
    o.cfg = {**SEA.cfg, "STAGE": stage}
    o.day_bat = day_bat                                    # 안 주면 None(원래 재료의 당일 명단 벤치를 물려받지 않게 — 대주자 규칙을 켰으면 꼭 줄 것)
    if day_bat is None and SEA.cfg.get("PINCH_RUN") and getattr(SEA, "day_bat", None) is not None:
        raise ValueError("staged — 대주자 규칙(PINCH_RUN)을 켠 재료는 그 단계의 벤치 명단(day_bat)을 넘겨야 합니다")
    return o


class Season(SS.Season):
    """`_4_season_sim.Season` 과 같고 —
    ① 설정 PIT_LEAGUE == '역할' 이면 투수 벡터를 주 역할 리그 쪽으로(PIT_K 로 역할마다 세기),
    ② 야수 등판 타석(타자 30타석 이상인 선수가 던진 타석) · 투수 타격 타석(투수가 타석에 선 것)은 선수 벡터 · 리그 평균 · 진루 전이 · 고의4구 · 교체표 · 좌우 배율 ·
       맞대결 · 투구 수 · 구원 빈도에서 뺌(사용자 10-16). 실제 결과(경기 득점 · 복기의 실제 기록)는 그대로(self.pa)."""

    def __init__(self, pa, season, prior, cfg):
        super().__init__(pa, season, prior, cfg)
        self._sw_from = None                                 # 11-26 — 명단 '양타'를 손 표에 넣은 RosterExtra(`state` 가 한 번만 적용). 처음부터 칸을 둠(날짜 재료 지문이 중간에 안 바뀌게)
        self.pos_codes = pos_pitch_codes(_before(pa, season))      # 11-26 — 그 시즌 전 타석 수로 가름(뒤 시즌 · 그 시즌 뒤 날짜가 안 들어가게)
        # 11-30 사용자 — 틀을 둘로: pa_f = 흐름용(야수 등판 · 투수 타격 타석만 뺌 — 구원 등판 횟수 · 그날 나온 선수 · 주 역할 · 강판 표(안에서 따로 거름)),
        #   pa_m = 배우는 재료(거기서 `엔진제외_범위` 경기째 · 등판전부 줄도 뺌 — 선수 벡터 · 리그 평균 · 전이 · 고의4구 · 좌우 · 맞대결 · 묶음 기준점)
        self.pa_f = pa[~odd_mask(pa, before=season)]
        self.prior_f = self.pa_f[self.pa_f.season == prior]
        self.prior2_f = self.pa_f[self.pa_f.season == str(int(prior) - 1)]
        self.pa_m = SS.mat(self.pa_f)
        self.prior_m = self.pa_m[self.pa_m.season == prior]
        self.prior2_m = self.pa_m[self.pa_m.season == str(int(prior) - 1)]      # 전전년도(10-17, 투수만)
        self.prior_more_m = [x for x in (self.pa_m[self.pa_m.season == str(int(prior) - k)] for k in (1, 2, 3)) if len(x)]   # 11-09 — 2 · 3 · 4년 전(타자 감쇠 규칙용)
        self.T = SS.transitions(self.prior_m, cfg["ERRORS_AS_OUTS"])
        self.q = SS.ibb_rates(self.prior_m)
        self.pull = SS.pull_table(self.prior_f)              # 강판 표는 안에서 거름(투구수만까지)
        env_seasons = [str(int(prior) - i) for i in range(cfg["ENV_YEARS"])]
        self.E = SS.env(self.pa_m[self.pa_m.season.isin(env_seasons)])
        self.gb = None
        if cfg.get("GROUP_BASE"):                          # 11-17 — 외국인 · 아시아쿼터 · 신인 묶음 기준점(생년 = `결과/선수_생년.csv`, 없는 선수는 원본에서 채움)
            import _paths
            import _4_birth as BIRTH
            self.gb = GroupBase(self.pa_m, season, BIRTH.fill(pa, getattr(_paths, "RAW", None), os.path.join(_paths.OUT, BIRTH.FILE)), flow=self.pa_f,
                                asia_bat_as_foreign=cfg["ASIA_BAT_AS_FOREIGN"])      # 12-04 사용자 9 — 칸이 없으면 멈춤(검토 — 조용히 예전 동작이 되지 않게)

    def _day_bat_codes(self, date, st="설정"):
        """`SS.Season._day_bat_codes` 와 같고 흐름용 틀(pa_f — 야수 등판 · 투수 타격 타석을 뺀 표)에서 읽음. st 를 주면 그 단계로(안 주면 설정 STAGE)."""
        st = SS.stage_of(self.cfg) if st == "설정" else st
        return SS.day_batters(self.pa_f, date) if st is None else (SS.day_lineup(self.pa_f, date) if st == 2 else ())

    def start_codes(self, date, st):
        """그 단계에서 '출발 벡터를 받을 수 있는 선수 묶음' (타자 코드 set, {투수 코드: (역할, 이름)}) — 그날 명단(단계별) + 그날 타자 · 투수(단계별). `state` 가 이 묶음을 벡터 함수에 넘김.
          없음 = 그날 명단 + 그날 실제로 나온 타자 · 투수 / 2 = 그날 명단 + 발표 라인업 + 선발 / 1 = 그 팀 직전 경기 명단 + 예고 선발.
        12-01 사용자 — 시즌 재료에 `day_known`({날짜: (단계, 발표 라인업 타자 코드, {예고 선발 코드: ('선발', 이름)})} — 7번 날짜별이 날짜 표에서 읽어 붙임)이 있으면
          ① ② 는 타석표의 그날 줄(실제 선발 · 실제 라인업)을 읽지 않고 그 값만 씀(① = 예고 선발만 · ② = 발표 라인업 + 선발). 그 날짜가 없거나 다른 단계의 값이면 멈춤.
          `day_known` 이 없는 재료(3번 — 날짜 표 없이 지난 시즌을 굴림)는 타석표의 그날 선발 · 선발 라인업을 발표된 것으로 봄(예전과 같음)."""
        c = self.cfg
        ext = getattr(self, "extra", None) if c.get("ROSTER_START") else None
        rb, rp = ext.get(date, st) if ext is not None else (set(), {})
        known = getattr(self, "day_known", None)
        if st is not None and known is not None:
            d = str(date)[:10]
            if d not in known:
                raise ValueError(f"start_codes — {d} 의 예고 선발 · 발표 라인업(day_known)이 없습니다(단계 {st})")
            ks, kb, kp = known[d]
            if ks != st:                                     # 값은 단계마다 다름(① 은 라인업이 빔) — 다른 단계의 값을 조용히 쓰지 않게
                raise ValueError(f"start_codes — {d} 의 day_known 은 단계 {ks} 의 값인데 단계 {st} 로 불렸습니다")
            return set(int(x) for x in (kb if st == 2 else ())) | set(rb), {**rp, **kp}
        day_p = day_pitchers(self.pa_f, date) if st is None else day_starters(self.pa_f, date)
        return set(int(x) for x in self._day_bat_codes(date, st)) | set(rb), {**rp, **day_p}

    def state_stage(self, date, stage):
        """설정 STAGE 와 무관하게 그 단계(없음 · 1 · 2)의 날짜 재료 — 같은 시즌 재료를 가리키는 사본에 단계만 바꿔 `state` 를 부름."""
        if stage not in SS.STAGES:
            raise ValueError(f"state_stage — 단계는 1 · 2 또는 없음: {stage!r}")
        if SS.stage_of(self.cfg) == stage:
            return self.state(date)
        o = copy.copy(self)
        o.cfg = {k: v for k, v in self.cfg.items() if k != "STAGE"}
        if stage is not None:
            o.cfg["STAGE"] = stage
        return Season.state(o, date)

    def state(self, date):
        c = self.cfg
        ext0 = self.__dict__.get("extra")                    # 11-26 — 그날 명단(RosterExtra)이 붙어 있으면 명단 '양타' 선수를 손 표에 "S" 로(한 번만, 사전은 그 자리에서)
        if ext0 is not None and self.__dict__.get("_sw_from") is not ext0:
            self.set_switch(ext0.switch_of(self.season))
            self._sw_from = ext0
        cur = self.pa_m[(self.pa_m.season == self.season) & (self.pa_m.game_date < date)]
        cur_f = self.pa_f[(self.pa_f.season == self.season) & (self.pa_f.game_date < date)]      # 11-30 — 흐름용
        ext = getattr(self, "extra", None) if c.get("ROSTER_START") else None      # 10-24 — 그날 1군 명단(RosterExtra)
        st = SS.stage_of(c)                                  # 12-01 사용자 — 명단 단계(없음 = 그날 실제로 나온 선수까지 · 2 = 당일 엔트리 + 발표 라인업 + 선발 · 1 = 직전 경기 엔트리 + 예고 선발)
        xb, xp = self.start_codes(date, st)                  # 출발 벡터를 받을 수 있는 선수 묶음(단계별 — `start_codes`)
        V = SS.vectors(self.prior_m, cur, c["K_BAT"], c["K_PIT"], c["K_BLEND"], c.get("K_BLEND_PIT"),
                       c.get("MIN_PRIOR_PA", 0), c.get("K_NEW"), c.get("MIN_CUR_PA", 0),
                       c.get("BAT_NEW_START"),
                       sorted(xb) if c.get("BAT_NEW_START") else (),
                       new_base=c.get("BAT_NEW_BASE"),                  # 11-08 — 전년도 MIN_PRIOR_PA 타석 미만 타자 기준점(3번 설정, 없으면 예전 그대로)
                       prior_more=self.prior_more_m, bat_rule=c.get("BAT_RULE"), bat_lam=c.get("BAT_LAM", "공개본에서 뺌"), bat_k=c.get("BAT_K_DECAY", "공개본에서 뺌"),   # 11-09 — 타자 감쇠 규칙(3번 설정 BAT_RULE, 없으면 예전 그대로)
                       bat_k_item=c.get("BAT_K_ITEM"),                    # 11-11 — 타자 항목별 세기(3번 설정, 없으면 숫자 하나)
                       bat_gbase=self.gb.bat if self.gb is not None else None)   # 11-17 — 외국인 · 아시아쿼터 · 신인 묶음 기준점(GROUP_BASE)
        if str(c.get("PIT_LEAGUE", "")).startswith("역할"):
            V["pit"] = pit_vectors(self.prior_m, cur, c["K_PIT"], c.get("K_BLEND_PIT") or c["K_BLEND"], c.get("PIT_K"),
                                   season=self.season, new_start=c.get("PIT_NEW_START", True),
                                   prior2=self.prior2_m, w2=c.get("PIT_W2", 0.0), k_comp=c.get("PIT_K_COMP"),
                                   first_start=c.get("PIT_FIRST_START"),
                                   extra=xp if c.get("PIT_FIRST_START") else None,
                                   rule=c.get("PIT_RULE"), lam=c.get("PIT_LAM", "공개본에서 뺌"), k_item=c.get("PIT_K_ITEM"), k_base=c.get("PIT_K_DECAY", "공개본에서 뺌"),
                                   prior_more=self.prior_more_m,          # 11-11 — 투수 감쇠 규칙 · 항목별 세기(3번 설정 PIT_RULE, 없으면 예전 그대로)
                                   gbase=self.gb.pit if self.gb is not None else None,   # 11-17 — 외국인 · 아시아쿼터 · 신인 묶음 기준점(GROUP_BASE)
                                   role_src=(self.prior_f, cur_f, self.prior2_f))        # 11-30 — 주 역할은 흐름(재료에서 뺀 등판도 셈)
        if c.get("NO_K1B"):
            V = SS.fold_k1b(V)                                # 11-10 — 낫아웃 출루는 시뮬에서 없음(설정 NO_K1B)
        H = SS.h2h(self.prior_m, cur)
        if c.get("NO_K1B"):
            H = SS.fold_k1b_h2h(H)                            # 11-11 — 맞대결 기록의 낫아웃 출루도 삼진으로(안 접으면 맞대결을 섞을 때 조금 되살아남)
        out = {"cur": cur, "V": self._side_keys(V, date), "H": H, "pl": SS.pitch_lists(self.prior_f, cur_f),      # 옛 표본(안에서 거름)
               "freq": SS.relief_freq(self.prior_f, cur_f)}                                                       # 11-30 — 구원 등판 횟수 = 흐름
        # 12-01 사용자 — 'pre' 칸: 이 날짜 재료가 다른 단계의 재료와 같은 선수 묶음인가(같으면 그 단계 계산에 이 재료를 그대로 씀 — `SS.pre_state` · `post_state`).
        #   단계 없음(③)이면 ② 와 견줌(경기 전 굴림용), 단계가 있으면 ③ 과 견줌(진단 · 복기용). 2026 정규시즌: ② 와 ③ 은 1,440 팀-날짜 중 1개만 다름(12-01 셈).
        out["same"] = (xb, xp) == self.start_codes(date, 2 if st is None else None)
        return out

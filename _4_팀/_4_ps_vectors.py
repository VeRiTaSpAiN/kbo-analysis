"""
포스트시즌 전용 선수 벡터(타자 · 투수) — 정규시즌(3 · 7번)과 분리 (2026-10-16 사용자: '포스트시즌은 포스트시즌용으로 따로')
=============================================================================================================
`_4_season_sim.vectors` 를 10-16 그대로 옮겨 둔 것(내용 같음 — 결과 같음). 포스트시즌 엔진(`_4_ps_rule.PostSeason` → 5번 8 · 9 · 12부,
6번 0부)은 이것만 씀. 정규시즌 쪽(`_4_season_sim` · `_4_season_pit`)을 고쳐도 포스트시즌은 안 바뀜.
  타자: 전년도 150타석 이상 → 전년도(K_BAT 수축) 위에 그 시즌을 K_BLEND 로 / 미만 → 그 시즌만 k_new, min_cur 타석 미만 기록 없음
  투수: 전년도(K_PIT 수축, 없으면 리그) 위에 그 시즌을 K_BLEND_PIT 로 — 선발 · 구원 같은 리그 평균 쪽(정규시즌의 역할별 규칙은 포스트시즌에서
        따로 시험하기 전까지 넣지 않음)
"""

import numpy as np

from _4_season_sim import OUTS, IDX, NO, PIT_KEY      # 12-02 — PIT_KEY = 기록 투수(`_4_season_sim` 과 같은 규칙)


def _rates(x):
    c = x.oc.value_counts().reindex(OUTS, fill_value=0).to_numpy(float)
    return c / max(c.sum(), 1)


def _counts(x, key):
    x = x[x.oc.isin(OUTS)]
    oi = x.oc.map(IDX).to_numpy()
    out = {}
    for k, idx in x.groupby(key).indices.items():
        out[k] = np.bincount(oi[idx], minlength=NO).astype(float)
    return out


def vectors(prior, cur, k_bat, k_pit, k_blend, k_blend_pit=None, min_prior=0, k_new=None, min_cur=0, new_start=None, extra_bat=()):
    """전년도 · 올해(전날까지) 타석표 → 선수 벡터. 돌려줌: bat/pit = {코드: (벡터, 올해 타석, 전년도 타석)}, 리그.
    타자: 전년도 min_prior 타석 이상 → 전년도(k_bat 수축) 위에 올해를 k_blend 로. 미만 → 전년도 안 씀,
          (올해 + k_new × 리그) ÷ (올해 타석 + k_new), 올해 min_cur 타석 미만이면 벡터 없음('기록 없음'). k_new=None 이면 예전 방식.
          new_start='집단'(10-22 사용자) — 올해 min_cur 타석 미만도 빼지 않고 (올해 + k_new × 집단) ÷ (올해 타석 + k_new),
          집단 = 전년도 min_prior 타석 미만 타자들의 전년도 결과 합(시험 `claude/기록없음타자_확률시험_20261022.md` — 리그 평균 대비
          +6.1 ± 4.3). extra_bat = 아직 타석이 없는 타자 코드(그날 경기 라인업)도 이 식(올해 0타석 → 집단 그대로)으로.
    투수: 전년도(k_pit 수축, 없으면 리그) 위에 올해를 k_blend_pit(None 이면 k_blend)로."""
    Lp = _rates(prior) if len(prior) else _rates(cur)
    out = {"league": Lp}
    kbp = k_blend if k_blend_pit is None else k_blend_pit
    for who, key, kk, kbl in (("bat", "batter_code", k_bat, k_blend), ("pit", PIT_KEY, k_pit, kbp)):      # 12-02 사용자 — 투수 결과는 기록 투수
        cp, cc = _counts(prior, key), _counts(cur, key)
        res = {}
        codes = set(cp) | set(cc)
        G = None
        if who == "bat" and k_new is not None and new_start == "집단":
            sm = [v for v in cp.values() if v.sum() < min_prior]
            G = np.sum(sm, axis=0) if sm else np.zeros(NO)
            G = G / G.sum() if G.sum() > 0 else Lp
            codes |= {int(b) for b in extra_bat}
        for code in codes:
            c0 = cp.get(code); c1 = cc.get(code)
            n0 = float(c0.sum()) if c0 is not None else 0.0
            n1 = float(c1.sum()) if c1 is not None else 0.0
            if who == "bat" and k_new is not None and n0 < min_prior:   # 전년도 표본 적음 — 올해만(약한 수축)
                if n1 < max(min_cur, 1):
                    if G is None:
                        continue
                    v = ((c1 if c1 is not None else 0.0) + k_new * G) / (n1 + k_new)     # 10-22 — 기록 없음도 집단 출발
                    res[int(code)] = (v / v.sum(), n1, n0)
                    continue
                v = (c1 + k_new * Lp) / (n1 + k_new)
                res[int(code)] = (v / v.sum(), n1, n0)
                continue
            v0 = (c0 + kk * Lp) / (n0 + kk) if n0 else Lp          # 전년도(수축) — 없으면 리그
            v = (c1 + kbl * v0) / (n1 + kbl) if n1 else v0         # 올해 쪽으로
            res[int(code)] = (v / v.sum(), n1, n0)
        out[who] = res
    return out



# ---------------------------------------------------------------- 포스트시즌 구원 규칙 (2026-10-17 사용자 확정)
# 정규시즌(`_4_season_pit`)과 같은 구원 규칙을 포스트시즌용으로 따로 둔 것(코드 공유 안 함 — 정규시즌을 고쳐도 여기는 안 바뀜).
# 구원(주 역할 = 전년도 + 그해 정규시즌 구원 타석이 더 많은 투수)만:
#   전년도 수 C0 = 전년도 정규시즌 + W2 × 전전년도 정규시즌, 수축 기준점 = 전년도 구원 리그 평균(전년도 없으면 그해), 세기 K_PIT
#   그해 정규시즌을 항목마다 다른 세기로 섞음 — 삼진(낫아웃 출루 포함) · 볼넷 · 사구 · 나머지(안타 · 아웃 · 홈런, 비율 유지)
# 선발은 위 `vectors` 그대로(공통 리그 · 263 / 200 — 사용자: 선발은 시험할 필요 없음).
# 시험(10-17, 포스트시즌과 같은 조건 — 9월 1일 이후 정규시즌 구원 타석을 8월 31일까지 기록으로 고정 예측, 2024 · 25 · 26 합 11,711타석,
#   지금 규칙 대비 로그우도, ± 경기 묶음 2SE): 이 규칙(350 · 150 / 175 / 550 · 전전년도 0.5) +32.2 ± 12.6(2024 +8.1 · 2025 +13.2 · 2026 +10.9),
#   격자 최적(150 / 150 / 900) +33.5 와 1.3 차이 — 최적 근처 평평. 한 값 섞기(350 / 300)는 +19.5. 실제 포스트시즌 구원 타석(2024 · 25 약 830)은
#   −0.3 ± 3.4(검정력 부족 — 9월 시험 효과를 이 표본으로 줄이면 기대 +2). 포스트시즌 구원 볼넷은 두 규칙 모두 실제보다 적게 예상(2025 47 / 62)
#   — 단기전 변동(사용자 10-17).
RELIEF_RULE = dict(K_PIT=350, K_COMP=(150, 175, 550), W2=0.5)

_KS = [IDX["K"], IDX["K1B"]]
_BS = [IDX["BB"], IDX["HBP"]]
_RS = [i for i in range(NO) if i not in _KS + _BS]


def _main_role(prior, cur, prior2=None):
    import pandas as pd
    x = pd.concat([prior, cur])
    s = (x.pitcher_role.eq("선발").astype(int) * 2 - 1).groupby(x.pitcher_code).sum()
    if prior2 is not None and len(prior2):
        s2 = (prior2.pitcher_role.eq("선발").astype(int) * 2 - 1).groupby(prior2.pitcher_code).sum()
        s = s.add(s2[~s2.index.isin(prior.pitcher_code.unique())], fill_value=0)
    return {int(k): ("선발" if v > 0 else "구원") for k, v in s.items() if v != 0}


def relief_vectors(prior, cur, prior2, pit, rule=None):
    """`vectors(...)['pit']` 에서 주 역할이 구원인 투수만 포스트시즌 구원 규칙으로 바꾼 새 dict(선발 · 역할 모름은 그대로)."""
    r = dict(RELIEF_RULE, **(rule or {}))
    kp, (kk, kbb, kr), w2 = r["K_PIT"], r["K_COMP"], r["W2"]
    src = prior if len(prior) else cur
    T = _rates(src[~src.pitcher_role.eq("선발")])
    role = _main_role(prior, cur, prior2 if (prior2 is not None and len(prior2) and w2) else None)
    cp, cc = _counts(prior, PIT_KEY), _counts(cur, PIT_KEY)        # 12-02 — 기록 투수(주 역할은 위에서 던진 투수 흐름 그대로)
    if prior2 is not None and len(prior2) and w2:
        cp = dict(cp)
        for code, c2 in _counts(prior2, PIT_KEY).items():
            cp[code] = cp[code] + w2 * c2 if code in cp else w2 * c2
    out = dict(pit)
    for code in set(cp) | set(cc):
        if role.get(int(code)) != "구원":
            continue
        c0, c1 = cp.get(code), cc.get(code)
        n0 = float(c0.sum()) if c0 is not None else 0.0
        n1 = float(c1.sum()) if c1 is not None else 0.0
        v0 = (c0 + kp * T) / (n0 + kp) if n0 else T

        def bl(k):
            v = (c1 + k * v0) / (n1 + k) if n1 else v0
            return v / v.sum()
        a, b, c = bl(kk), bl(kbb), bl(kr)
        v = np.zeros(NO)
        v[_KS], v[_BS] = a[_KS], b[_BS]
        v[_RS] = c[_RS] / c[_RS].sum() * (1 - v[_KS].sum() - v[_BS].sum())
        out[int(code)] = (v / v.sum(), n1, n0)
    return out

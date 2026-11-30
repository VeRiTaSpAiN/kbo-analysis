"""
배율 `W_H2H` · `W_TEAM` 고르기 — 2024 · 2025 정규시즌, 날짜마다 전날까지의 기록으로 (10-09, 36번)
=====================================================================================================
(`_11_postseason` 8부 (2))

사용자 결정(10-09 07:24): "2024년 2025년을 테스트로 가장 가까운 배율을 구해서 2026년 배율 정하는건 어때?" — `W_H2H` 는
**타자 ↔ 그 선발의 맞대결 타석 기록**에 주는 무게, `W_TEAM` 은 **상대 팀 상대 기록**에 주는 무게입니다(팀 승패가 아님).

어떻게 견주나
    2024 · 2025 정규시즌의 선발 상대 타석마다, **그 경기 전날까지의 그해 기록만**으로 결과(9가지)를 확률로 예측합니다 —
    `_4_postseason` 과 같은 식:
        타자   (시즌 − T 상대) × 1  +  (T 상대 − s 상대) × W_TEAM  +  (s 상대) × W_H2H   → 리그 쪽으로 K_BAT 수축
        투수   (시즌 − 타자 팀 상대) × 1  +  (타자 팀 상대) × W_TEAM                    → K_PIT 수축
        결합   log5  p ∝ p_타자 · p_투수 / p_리그
    점수 = 다항 로그 손실(작을수록 잘 맞힘). 후보
        W_H2H ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5, 1}  (W_TEAM = 1 로 두고)        — 고정 배율
        W_H2H = n / (n + k), k ∈ {10, 30, 100, 300}  (n = 그 맞대결 타석 수)   — 표본 따라 줄이는 꼴
        W_TEAM ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5, 1}  (W_H2H = 고른 값으로 두고)
    오차는 **날짜 단위로 묶은** SE(같은 날 경기들은 독립이 아님). 고르는 규칙(미리 정함): 손실이 가장 작은 후보를 찾고,
    그것과의 차이가 1 SE 안인 후보 가운데 **가장 작은(단순한) 값**을 씁니다. 2026 은 확인용으로만 같은 표를 냅니다.
"""

import math

import numpy as np
import pandas as pd

import _1_namecheck as _nc
from _1_outcomes import outcome_of

CLASSES = ["K", "BB", "1B", "2B", "3B", "HR", "GO", "FO"]
MAP = {"K": "K", "K1B": "K", "BB": "BB", "HBP": "BB", "1B": "1B", "1Bi": "1B", "2B": "2B", "3B": "3B", "HR": "HR",
       "GO": "GO", "FO": "FO", "FOi": "FO"}
FIXED = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
KFORM = [10, 30, 100, 300]
K_BAT, K_PIT = 147, 263                       # 4번 노트북 1부 시험(10-12, 1 단위로 봄)
MIN_DAYS = 20


def pa_rows(d, season):
    """그 시즌 정규시즌 타석 — 선발 상대만 · 9가지 결과로."""
    p = d[d["season"].astype(str) == str(season)]
    e = p[p["pa_result"].fillna("") != ""].copy()
    e["cls"] = [MAP.get(outcome_of(t, full=True)) for t in e["pa_result"]]
    e = e[e["cls"].notna()]
    e["b"] = _nc.code_str(e["batter_code"]).values
    e["p"] = _nc.code_str(e["pitcher_code"]).values
    e["y"] = e["cls"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    e["선발"] = e["pitcher_role"].astype(str).eq("선발")
    return e[["game_date", "game_id", "b", "p", "bat_team", "field_team", "y", "선발"]].sort_values(["game_date", "game_id"])


def _vec(c, n, lg, k):
    return (c + k * lg) / (n + k)


def walk_forward(e, min_days=MIN_DAYS, w_team_grid=FIXED, h2h_fixed=FIXED, h2h_k=KFORM, h2h_for_team=None):
    """날짜마다 전날까지의 그해 기록으로 선발 상대 타석을 예측 — 후보마다 다항 로그 손실(타석마다)."""
    C = len(CLASSES)
    B, BT, BP, P, PT = {}, {}, {}, {}, {}
    L = np.zeros(C)
    names = [f"H2H={w:g}" for w in h2h_fixed] + [f"H2H=n/(n+{k})" for k in h2h_k]
    tnames = [f"TEAM={w:g}" for w in w_team_grid]
    days = sorted(e["game_date"].unique())
    rec = []
    z = np.zeros(C)
    for di, day in enumerate(days):
        q = e[e["game_date"] == day]
        if di >= min_days:
            lg = (L + 1) / (L.sum() + C)
            hw = None if h2h_for_team is None else h2h_for_team
            for r in q[q["선발"]].itertuples(index=False):
                b, p, T, U, y = r.b, r.p, r.field_team, r.bat_team, r.y
                cb, cbt, cbp = B.get(b, z), BT.get((b, T), z), BP.get((b, p), z)
                cp, cpt = P.get(p, z), PT.get((p, U), z)
                n_bp = cbp.sum()
                # 투수(W_TEAM = 1 일 때) — 시즌 그대로
                vp1 = _vec(cp, cp.sum(), lg, K_PIT)
                out = {"game_date": day}
                for nm, w in zip(names, [*h2h_fixed, *[None] * len(h2h_k)]):
                    if w is None:
                        k = int(nm.split("+")[1].rstrip(")"))
                        w = n_bp / (n_bp + k) if n_bp > 0 else 0.0
                    cnt = (cb - cbt) + (cbt - cbp) + cbp * w
                    vb = _vec(cnt, cnt.sum(), lg, K_BAT)
                    pr = vb * vp1 / lg
                    pr = pr / pr.sum()
                    out[nm] = -math.log(max(pr[y], 1e-12))
                if hw is not None:
                    for nm, wt in zip(tnames, w_team_grid):
                        w = hw if not isinstance(hw, str) else (n_bp / (n_bp + int(hw)) if n_bp > 0 else 0.0)
                        cnt = (cb - cbt) + (cbt - cbp) * wt + cbp * w
                        vb = _vec(cnt, cnt.sum(), lg, K_BAT)
                        cntp = (cp - cpt) + cpt * wt
                        vp = _vec(cntp, cntp.sum(), lg, K_PIT)
                        pr = vb * vp / lg
                        pr = pr / pr.sum()
                        out[nm] = -math.log(max(pr[y], 1e-12))
                rec.append(out)
        # 오늘 기록을 더함(모든 타석 — 선발 · 구원)
        for r in q.itertuples(index=False):
            oh = np.zeros(C); oh[r.y] = 1
            for dct, key in ((B, r.b), (BT, (r.b, r.field_team)), (BP, (r.b, r.p)), (P, r.p), (PT, (r.p, r.bat_team))):
                dct[key] = dct.get(key, z) + oh
            L += oh
    return pd.DataFrame(rec)


def summarize(s, ref):
    """후보마다 평균 손실 · 기준(ref) 대비 차 ± 날짜 군집 SE."""
    cols = [c for c in s.columns if c != "game_date"]
    rows = []
    for c in cols:
        d = s[c] - s[ref]
        g = d.groupby(s["game_date"]).agg(["sum", "size"])
        m = g["sum"].sum() / g["size"].sum()
        G = len(g)
        se = math.sqrt(G / max(G - 1, 1) * ((g["sum"] - g["size"] * m) ** 2).sum()) / g["size"].sum()
        rows.append({"후보": c, "로그손실": s[c].mean(), f"− {ref}": m, "SE": se})
    return pd.DataFrame(rows)


def pick(s, cands, simple_order):
    """s: 타석별 손실, cands: 후보 열. 최저 후보와의 짝 차이가 1 SE 안이면 simple_order 앞쪽(작은 값)을 고름."""
    best = min(cands, key=lambda c: s[c].mean())
    tab = summarize(s[["game_date"] + cands], best)
    ok = tab[tab[f"− {best}"] <= tab["SE"]]["후보"].tolist()
    for c in simple_order:
        if c in ok:
            return c, best, tab
    return best, best, tab

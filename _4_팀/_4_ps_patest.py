"""
5번 2부 — 포스트시즌 선수 벡터 규칙 시험, 타석 단위 (11-16)
=========================================================
그해 **정규시즌 기록만으로** 만든 타석 확률(엔진과 같은 길 — `PostSeason.state(그 경기 날짜)` · `SS.matchup`)로
그해 포스트시즌 타석 결과를 맞히는 로그 손실을 잽니다. 설정 둘을 같은 타석에서 견주고(작을수록 좋음),
차이의 오차는 경기 묶음(한 경기 안 타석끼리 독립이 아님)으로 잽니다.

- 채점 타석 = 포스트시즌(5위 결정전 제외) 타석 결과가 엔진 결과 13가지 중 하나인 타석. 삼진 · 낫아웃 출루는 합쳐 채점.
- 선발 상대 / 구원 상대 = 그 타석 투수가 그 경기 선발인가.
- `cross_mult` — 불펜 과대 예측을 배율로 메우면 나아지나: 다른 해 포스트시즌에서 잰 (실제 ÷ 예측) 배율을 그해에 곱해 봄(뺀 해 교차).
"""
import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_ps_rule as PR
import _4_ps_sched as SC
from _4_season_sim import OUTS, IDX, NO

KK = [IDX["K"], IDX["K1B"]]
BB = [IDX["BB"], IDX["HBP"]]
HIT = [IDX[o] for o in ("1Bi", "1B", "2B", "3B", "HR", "4B")]
OUTB = [IDX[o] for o in ("GO", "FO", "FOi")]
GROUPS = {"삼진": KK, "볼넷·사구": BB, "안타": HIT, "인플레이 아웃": OUTB}


def pa_probs(pa_reg, pa_post, cfg, seasons, log=None, switch_of=None):
    """시즌마다 포스트시즌 타석의 엔진 확률. 반환 (V, M): V = 타석 × 13 확률, M = 시즌 · game_id · 상대(선발/구원) · o(실제 결과 칸) · 타자 · 양타 · 추적없음_추정.
    switch_of(시즌) = 그 시즌 명단의 {선수 코드: 손}(`_4_roster.switch_codes(ROS, 시즌)`) — 손이 "S"(양타)인 타자는 복기 규칙대로 **그 타석에 실제로 선 쪽**
    (타석표 stance 칸, 11-27 사용자). 추적 기록이 없어 stance 가 L · R 이 아니면 선 쪽 고정 표(`V['side']`) → 투수 반대쪽으로 추정하고 「추적없음_추정」 칸에 표시.
    양타가 아닌 타자는 예전 그대로(손 표). switch_of 를 안 주면 전부 예전 그대로."""
    VS, META = [], []
    for s in seasons:
        SEA = PR.PostSeason(PR.post_pa(pa_reg, pa_post, s), s, cfg, pa_reg)
        hands = switch_of(s) if switch_of else {}
        bad = {c: h for c, h in hands.items() if h not in ("S", "L", "R")}
        if bad:                                              # 11-27 — 시즌 없이 만든 표({코드: ((시즌, 손), …)})를 넘기면 양타가 조용히 0명이 됨 → 멈춤
            raise ValueError(f"pa_probs — switch_of({s}) 의 손은 S · L · R 이어야 합니다(`RO.switch_codes(ROS, 시즌)` 처럼 시즌을 넘겼는지 확인): {list(bad.items())[:3]}")
        sw = {int(c) for c, h in hands.items() if h == "S"}
        x = SEA.pa[(SEA.pa.season == s + "P") & SEA.pa.oc.isin(OUTS) & SEA.pa.game_id.map(SC.is_ps)]
        n_sw = n_est = 0
        for d, xd in x.groupby("game_date", sort=True):
            S = SEA.state(d)
            V, H = S["V"], S["H"]
            L = V["league"]
            for r in xd.itertuples(index=False):
                b, p = int(r.batter_code), int(r.pitcher_code)
                bh, ph = SEA.hb.get(b, "R"), SEA.hp.get(p, "R")
                est = False
                if b in sw:
                    if r.stance in ("L", "R"):
                        bh = r.stance
                    else:
                        bh = SS.side_fixed(V, b) or ("L" if ph == "R" else "R"); est = True
                    n_sw += 1; n_est += est
                elif bh == "S":
                    bh = "L" if ph == "R" else "R"
                v = SS.matchup(V["bat"].get(b, (L,))[0], V["pit"].get(p, (L,))[0], L, SEA.E["plat"].get((bh, ph), np.ones(NO)),
                               SEA.E["home"][bool(r.is_home_bat)], H.get((b, p)), cfg["K_H2H"])
                VS.append(v)
                META.append((s, r.game_id, "선발" if r.pitcher_role == "선발" else "구원", IDX[r.oc], b, b in sw, est))
        if log:
            log(f"  {s} 포스트시즌 {x.game_id.nunique()}경기 {len(x):,}타석 (양타 {n_sw:,}타석 · 그중 추적없음_추정 {n_est:,})")
    return np.array(VS), pd.DataFrame(META, columns=["시즌", "game_id", "상대", "o", "타자", "양타", "추적없음_추정"])


def nll(V, M):
    """타석마다 −log(실제 결과 확률) — 삼진 · 낫아웃 출루는 합침."""
    o = M.o.to_numpy()
    pr = np.where(np.isin(o, KK), V[:, KK].sum(1), V[np.arange(len(o)), o])
    return -np.log(np.maximum(pr, 1e-12))


def _diff(d, g):
    s = pd.Series(d).groupby(np.asarray(g)).sum()
    return float(s.sum()), float(s.std(ddof=1) * np.sqrt(len(s))) if len(s) > 1 else np.nan


def compare(A, B, name_a="A", name_b="B"):
    """(V, M) 둘 — 같은 타석 순서. 표: 묶음(전체 · 시즌 · 선발/구원)마다 손실 합 차(A − B, 음수 = A 가 나음) ± 경기 묶음 SE."""
    (va, ma), (vb, mb) = A, B
    assert len(ma) == len(mb) and (ma.game_id.values == mb.game_id.values).all()
    d = nll(va, ma) - nll(vb, mb)
    rows = [("전체", len(ma), *_diff(d, ma.game_id))]
    for s in sorted(ma.시즌.unique()):
        w = (ma.시즌 == s).to_numpy(); rows.append((f"{s}", int(w.sum()), *_diff(d[w], ma.game_id[w])))
    for who in ("선발", "구원"):
        w = (ma.상대 == who).to_numpy(); rows.append((f"{who} 상대", int(w.sum()), *_diff(d[w], ma.game_id[w])))
    t = pd.DataFrame(rows, columns=["묶음", "타석", f"손실 차({name_a} − {name_b})", "± SE(경기 묶음)"])
    t["SE 배"] = t.iloc[:, 2] / t.iloc[:, 3]
    return t


def ratio_table(V, M):
    """상대(선발/구원) × 묶음 — 실제 ÷ 예측(시즌마다 · 합)."""
    Y = np.zeros_like(V); Y[np.arange(len(M)), M.o.to_numpy()] = 1
    rows = []
    for who in ("선발", "구원"):
        for g, ix in GROUPS.items():
            r = {"상대": who, "묶음": g}
            for s in sorted(M.시즌.unique()):
                w = ((M.상대 == who) & (M.시즌 == s)).to_numpy()
                r[s] = Y[w][:, ix].sum() / V[w][:, ix].sum()
            w = (M.상대 == who).to_numpy()
            r["합"] = Y[w][:, ix].sum() / V[w][:, ix].sum()
            r["예측 수"] = V[w][:, ix].sum(); r["실제 수"] = Y[w][:, ix].sum()
            rows.append(r)
    return pd.DataFrame(rows)


def cross_mult(V, M):
    """뺀 해 교차 — 상대(선발/구원)마다 다른 해 포스트시즌의 (실제 ÷ 예측) 배율을 4 묶음에 곱해 다시 맞춘 손실 − 그대로(음수 = 배율이 나음)."""
    Y = np.zeros_like(V); Y[np.arange(len(M)), M.o.to_numpy()] = 1
    base = nll(V, M); rows = []
    for who in ("선발", "구원"):
        w = (M.상대 == who).to_numpy(); new = base.copy()
        for s in sorted(M.시즌.unique()):
            te = w & (M.시즌 == s).to_numpy(); tr = w & (M.시즌 != s).to_numpy()
            if not tr.any():
                continue
            V2 = V[te].copy()
            for ix in GROUPS.values():
                V2[:, ix] *= Y[tr][:, ix].sum() / V[tr][:, ix].sum()
            V2 /= V2.sum(1, keepdims=True)
            new[te] = nll(V2, M[te])
        rows.append((f"{who} 상대 배율", int(w.sum()), *_diff((new - base)[w], M.game_id[w])))
    return pd.DataFrame(rows, columns=["후보", "타석", "손실 차(배율 − 그대로)", "± SE(경기 묶음)"])

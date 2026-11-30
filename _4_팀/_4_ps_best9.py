"""
엔트리에서 최적 9명 · 타순 — 그 경기 상대 선발 · 불펜에 맞춰 (11번 9부 (3) · 2026 예측, 10-13 사용자 정의)
=========================================================================================================
엔트리(그 시리즈 출장자 명단)의 타자 중 **수비 자리를 맞출 수 있는 9명 조합** 전부에서, 그 경기 상대 선발 · 불펜을 상대로
기대 득점이 가장 높은 9명과 타순을 고릅니다. 엔진은 타격 · 주루만 — 수비 가치는 없습니다(그래서 자리를 맞추는 조건만 둠).

수비 자리   중계 원본(raw)의 그 시즌 경기별 선발 수비 자리(`_3_pick9.starts`). 그 시즌 그 자리에 선발로 1경기라도 나갔으면 '볼 수 있음'.
            포수 · 1 · 2 · 3루 · 유격 · 좌 · 중 · 우 각 1명 + 지명타자 1명(누구나) — 4번 노트북 예전 '선발 9명 고르기' 와 같은 규칙.
투수        선발 = 그 경기 실제 선발(잡은 아웃 시즌 평균 × ratio 버림 ÷ 3 이닝까지), 그 뒤 = 그 팀 엔트리 불펜(역할 벡터를 그해 정규시즌
            상태 × 역할 비율로 섞은 한 벡터). 타자 × 투수는 log5 — 11번과 같은 `batter_counts` · `pitcher_counts` · 수축.
고르는 방법(조합 수천 개 × 9! 은 너무 많아 세 단계)
  ① 거르기  조합마다 24상태 마르코프(선발 · 불펜 벡터를 이닝 비율로 섞은 한 벌)로, 출루율 순 타순에서 두 자리 맞바꾸기를 더 나아지지
            않을 때까지 → 그 조합의 근사 최고 득점
  ② 좁히기  상위 top_a 조합만 24상태 9! 전수
  ③ 정하기  상위 top_b 조합만 이닝별 벡터(선발 이닝 · 불펜 이닝 두 세트)의 주자 신원 66상태 9! 전수(`MatchupIdEvaluator`) → 1위
  시험 열: ③ 1위가 ① · ② 에서 몇 위였는지 — top 의 끝 근처면 top 을 늘려야 함.

⚠️ 고른 9명 · 타순의 기대 득점은 수천 조합 × 9! 중 최고를 고른 값이라 선수 확률의 우연한 오차까지 맞춘 값입니다 — 실제 라인업과의
   차이(이득)는 위로 치우칩니다. 최적 라인업은 실제로 치른 적이 없으므로 실제 득점과 견줄 수 없습니다.
"""

import itertools
import time

import numpy as np
import pandas as pd

import _4_postseason as PS
import _3_pick9 as P9
from _3_engine import OUTCOMES, AdvParams, LineupEvaluator, MatchupIdEvaluator, evaluate_all, evaluate_all_id


def positions(raw_dir, team, season, recent_n=PS.RECENT_N):
    """그 시즌 그 팀 선수(코드) → 볼 수 있는 자리 우선순위 목록(최근 recent_n 경기 → 시즌 선발 횟수 순, 지명타자는 늘 가능)."""
    st = P9.starts(raw_dir, team, season)
    if st.empty:
        return {}
    st["code"] = st["code"].astype(str)
    season_t, recent_t, _ = P9.position_table(st, recent_n)
    return P9.priorities(season_t, recent_t)


def relief_vector(S, fld_team, mix=None):
    """그 팀 불펜 한 벡터 — 역할 벡터(`PS.bullpen_vectors`)를 상태 × 역할 비율(mix — 상태들 평균)로 섞음. mix 가 없으면 역할 평균."""
    roles = PS.bullpen_vectors(S, fld_team, None)
    if not roles:
        return S["lg_arr"]
    w = {}
    if mix:
        for st, d in mix.items():
            for r, x in d.items():
                if r in roles:
                    w[r] = w.get(r, 0.0) + float(x)
    if not w:
        w = {r: 1.0 for r in roles}
    t = sum(w.values())
    v = sum(roles[r] * (x / t) for r, x in w.items())
    return v / v.sum()


def player_vectors(S, codes, bat_team, fld_team, starter, w_team=1.0, w_h2h=1.0, mix=None, park=None):
    """타자마다 (선발 상대 dict, 불펜 상대 dict) — 11번 `PS.offense` 와 같은 계산(`PS.matchup` · `PS.role_matchup` — 수축 · 좌우 · 구장은 S 재료대로)."""
    rv = relief_vector(S, fld_team, mix)
    out = {}
    for b in codes:
        out[b] = (dict(zip(OUTCOMES, map(float, PS.matchup(S, b, bat_team, fld_team, starter, w_team, w_h2h, park=park)))),
                  dict(zip(OUTCOMES, map(float, PS.role_matchup(S, b, fld_team, rv, w_team, park=park)))))
    return out


def best9(S, cand, pri, bat_team, fld_team, starter, exit_outs, w_team=1.0, w_h2h=1.0, mix=None, max_pa=18,
          top_a=10, top_b=3, verbose=False, park=None):
    """cand = 후보 타자 코드(엔트리 · 그 시즌 그 팀 타석 있음). pri = `positions`. 반환 dict(lineup = 고른 9명 타순 코드, value = R/G(9이닝,
    66상태 · 이닝별 벡터 · 실책 = 아웃 — 타순 엔진 기준), table = 단계별 표, test = 시험, n_combos)."""
    t0 = time.time()
    cand = [c for c in cand if c in pri]
    combos = [s for s in itertools.combinations(range(len(cand)), 9) if P9.assign([cand[i] for i in s], pri) is not None]
    if not combos:
        raise ValueError(f"{bat_team}: 수비 자리를 맞출 수 있는 9명 조합이 없습니다(후보 {len(cand)}명)")
    k = max(0, min(9, int(exit_outs) // 3))
    vec = player_vectors(S, cand, bat_team, fld_team, starter, w_team, w_h2h, mix, park=park)
    blend = [{o: (k * vec[c][0][o] + (9 - k) * vec[c][1][o]) / 9 for o in OUTCOMES} for c in cand]
    obp = np.array([1 - r.get("K", 0) - r.get("GO", 0) - r.get("FO", 0) - r.get("FOi", 0) for r in blend])
    base = AdvParams()
    s1 = []
    for s in combos:                                           # ① 거르기
        ev = LineupEvaluator([blend[i] for i in s], params=base, max_pa=max_pa, OR=S["OR"])
        v, _ = P9._hill(ev, tuple(np.argsort(-obp[list(s)])))
        s1.append((v, s))
    s1.sort(key=lambda x: -x[0])
    rank1 = {s: j + 1 for j, (_, s) in enumerate(s1)}
    s2 = []
    for _, s in s1[:top_a]:                                     # ② 좁히기
        _, vals = evaluate_all(LineupEvaluator([blend[i] for i in s], params=base, max_pa=max_pa, OR=S["OR"]))
        s2.append((float(vals.max()), s))
    s2.sort(key=lambda x: -x[0])
    rank2 = {s: j + 1 for j, (_, s) in enumerate(s2)}
    inp = PS.BT.batter_inputs(S, cand, S["braw"])
    s3 = []
    for _, s in s2[:top_b]:                                     # ③ 정하기 — 이닝별 벡터 두 세트, 9! 전수
        sp = [vec[cand[i]][0] for i in s]
        bp = [vec[cand[i]][1] for i in s]
        ev = MatchupIdEvaluator([sp] * k + [bp] * (9 - k), [inp["엔진"][cand[i]] for i in s], max_pa=max_pa, OR=S["OR"])
        lus, vals = evaluate_all_id(ev)
        j = int(np.argmax(vals))
        s3.append((float(vals[j]), s, tuple(int(x) for x in lus[j])))
        del ev
    s3.sort(key=lambda x: -x[0])
    v3, win, order = s3[0]
    lineup = [cand[win[i]] for i in order]
    nm = lambda c: S["blab"].get(c, S["braw"].get(c, c))
    rows = [{"순위": j + 1, "정확 최고 R/G": round(v, 4), "② 순위": rank2[s], "① 순위": rank1[s],
             "9명": " · ".join(nm(cand[i]) for i in s)} for j, (v, s, _) in enumerate(s3)]
    test = {"1위의 ② 순위": rank2[win], "1위의 ① 순위": rank1[win], "top_a": top_a, "top_b": top_b,
            "통과": rank2[win] < top_b and rank1[win] < top_a}
    pos = P9.assign(lineup, pri)
    if verbose:
        print(f"  {bat_team} vs {S['plab'].get(starter, starter)} — 후보 {len(cand)}명 · 조합 {len(combos):,} · {time.time() - t0:.0f}초")
    return dict(lineup=lineup, value=v3, pos=[pos[c] for c in lineup], table=pd.DataFrame(rows), test=test,
                n_combos=len(combos), n_cand=len(cand), sec=round(time.time() - t0, 1))


def candidates(S, team, entry):
    """엔트리 중 그 시즌 그 팀에서 타석이 있는 타자(코드)."""
    pa = S["pa_mu"]
    bats = set(pa.loc[pa["bat_team"] == team, "_bc"])
    return sorted(c for c in entry if c in bats)

"""
7번 6부 — 타자마다 '상대 선발 + 상대 불펜 투수 각각' 상대 예상 성적 (11-16 사용자)
====================================================================================
사용자 11-16 「선발투수는 이미 나와있기 때문에 그 선발투수 + 상대팀 불펜선수들 상대 예상 성적으로 정리하기」.
- 타석 확률 = 엔진과 같은 맞대결(`_4_league.starter_vectors` — 타자 · 투수 벡터 · 좌우 · 홈 · 맞대결 기록). 불펜 투수마다 따로.
- 불펜 = 그날 1군 투수 중 오늘 선발과 선발 자원(그 시즌 · 없으면 전년도 등판의 절반 이상이 선발)을 뺀 투수.
- '불펜 합' = 불펜 투수별 확률을 **구원 등판 비율**로 섞은 것(그 시즌 그 날짜 전까지 구원 등판 수 — 시즌 초 0 이면 전년도, +0.5).
  누가 언제 나올지는 모르므로 비율로 묶음(5번에서 정한 a 3 : b 2 : c 1 방식과 같음).
11-17 사용자 — 최적 라인업은 상대 선발 몫을 그 경기 값으로(`starter_share` — 투수별 강판으로 굴린 시뮬), 발표 라인업이 상위 몇 %(`percentiles`).
"""
import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_league as LG
import _4_adjusted as AD          # 11-28 7번 점검 — 율 반올림 = `AD.kbo_rate`


def _apps(PA, team, season, date):
    x = PA[(PA.season == season) & (PA.game_date < str(date)) & (PA.field_team == team)]
    return x.drop_duplicates(["game_id", "pitcher_code"])


def bullpen(PA, team, roster_p, starter, season, prior, date):
    """그날 불펜(코드 목록)과 구원 등판 비율 {코드: 비율}."""
    a = _apps(PA, team, season, date)
    if not len(a):
        a = PA[(PA.season == prior) & (PA.field_team == team)].drop_duplicates(["game_id", "pitcher_code"])
    sp_share = a.assign(s=a.pitcher_role.eq("선발")).groupby("pitcher_code").s.mean()
    rel = a[~a.pitcher_role.eq("선발")].groupby("pitcher_code").size()
    pen = [int(c) for c in roster_p if int(c) != int(starter) and sp_share.get(int(c), 0.0) < 0.5]
    w = np.array([rel.get(c, 0) + 0.5 for c in pen], float)
    return pen, dict(zip(pen, w / w.sum())) if len(pen) else {}


def tables(SEA, S, lineup, starter, pen, wts, home_bat):
    """(1) 타자 × 투수 OPS(출루율 + 장타율) 표 — 선발 · 불펜 투수마다 · 불펜 합, (2) 타자마다 선발 · 불펜 합 · 상대 전체 기대(타석당)."""
    nm = SEA.names
    L = S["V"]["league"]
    codes = [int(c) for c in lineup if c is not None]
    vs = {p: LG.starter_vectors(SEA, S, codes, p, home_bat) for p in [starter] + list(pen)}
    mix = {b: sum(wts[p] * vs[p][b] for p in pen) for b in codes} if pen else {}
    ops = lambda v: (lambda s: s["출루율"] + s["장타율"])(SS.vec_stats(v))
    cols = {f"선발 {nm.get(starter, starter)}": {b: ops(vs[starter][b]) for b in codes}}
    for p in sorted(pen, key=lambda q: -wts[q]):
        cols[f"{nm.get(p, p)}({wts[p] * 100:.0f}%)"] = {b: ops(vs[p][b]) for b in codes}
    if pen:
        cols["불펜 합(비율)"] = {b: ops(mix[b]) for b in codes}
    t1 = pd.DataFrame(cols).apply(AD.kbo_rate)                 # OPS(출루율 + 장타율 — 합친 뒤 한 번만 반올림)
    t1.index = [f"{i + 1} {nm.get(b, b)}" for i, b in enumerate(codes)]
    rows = []
    for i, b in enumerate(codes):
        for who, v in (("선발", vs[starter][b]), ("불펜 합", mix.get(b))):
            if v is None:
                continue
            st = SS.vec_stats(v)
            rows.append({"타순": i + 1, "선수": nm.get(b, b), "상대": who,
                         **{k: float(AD.kbo_rate(x)) if k in ("타율", "출루율", "장타율") else round(x, 2) for k, x in st.items()}})
    t2 = pd.DataFrame(rows)
    lv = SS.vec_stats(SS.matchup(L, S["V"]["pit"].get(starter, (L,))[0], L, np.ones(SS.NO), SEA.E["home"][home_bat], None, None))
    t2.attrs["리그 평균 타자 vs 선발 OPS"] = float(AD.kbo_rate(lv["출루율"] + lv["장타율"]))
    return t1, t2


# ============================================================ 11-16 — 개막 예상 라인업 · 발표 라인업 최적
# ============================================================ 11-17 — 상대 선발 몫(투수별 강판) · 최적 라인업 벡터 · 발표 라인업이 상위 몇 %
def starter_share(r, opp_side):
    """시뮬 결과 r(`RS.run_game`)에서 우리 타석 중 상대 선발이 상대한 몫 — opp_side = 상대 Side(선발 · 불펜)."""
    ps = [opp_side.starter] + list(opp_side.pen)
    tot = sum(float(np.asarray(r["pit"][p])[:SS.NO].sum()) for p in ps if p in r["pit"])
    sp = float(np.asarray(r["pit"][opp_side.starter])[:SS.NO].sum()) if opp_side.starter in r["pit"] else 0.0
    return sp / tot if tot > 0 else None


def lineup_vectors_sp(SEA, S, cands, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, X, stadium, s_share=None, fatigue=True):
    """`_4_league.lineup_vectors_x` 와 같고 상대 선발 몫만 그 경기 값(s_share — 투수별 강판으로 굴린 시뮬의 선발 몫, 11-17 사용자 「상대 선발만 보고 —
    평균 이닝, 90 ~ 100구 · 대량 실점이면 강판, 투수마다 따로」). 내려간 뒤는 그 팀 그날 불펜(상황 확률 무게). s_share 가 None 이면 예전(리그 선발 몫)."""
    import _4_pen_pick as PP
    import _4_season_lineup as SL
    if s_share is None:
        s_share = float(SEA.prior.pitcher_role.eq("선발").mean()) if len(SEA.prior) else 0.57
    cands = [int(c) for c in cands if SS.has_rec(S, c, "b")]
    side = SS.Side(opp, [], opp_sp, [])
    inf = PP.pen_side(side, S, opp_roster_p, B, SEA.season, date=date, fatigue=fatigue)
    pw = PP.pen_weights(M, inf, side.pen, PP.hp_at(B, SEA.season, S), ctx) if side.pen else None
    return SL.batter_vectors_x(SEA, S, cands, opp_sp, side.pen, home, s_share, opp, X, stadium, pen_w=pw), side.pen


def percentiles(eng, nine, R_team, fixc, pool, n=20000, seed=0):
    """발표 라인업(nine, 타순대로)이 ① 그날 뛸 수 있는 타자(pool — 1군 전부)로 만드는 수비 자리 맞는 라인업(9명 + 타순) 전체 중 상위 몇 % ·
    ② 같은 9명의 타순 전체(9! = 362,880) 중 상위 몇 % (11-17 사용자). 견주는 값 = 보통 마르코프 9이닝 기대득점(`SL.runs_of` — 빠른 계산),
    둘 다 무작위 n 개 표본(① 조합은 고르게 · 타순은 무작위). 반환 dict."""
    import _4_lineup_tier as TIER
    import _4_season_lineup as SL
    mats = eng[0]
    rng = np.random.default_rng(seed)
    nine = [int(c) for c in nine]
    if not all(c in mats for c in nine):
        return None
    me = float(SL.runs_of([mats[c] for c in nine]))
    out = {"발표 기대득점(빠른)": me}
    perm = [float(SL.runs_of([mats[nine[i]] for i in rng.permutation(9)])) for _ in range(n)]
    out["같은 9명 타순 중 상위 %"] = float((np.array(perm) > me).mean() * 100)
    out["같은 9명 타순 — 최고(표본)"] = float(max(perm))
    if R_team:
        P = [int(c) for c in pool if int(c) in mats and int(c) in R_team and R_team[int(c)]["구분"] in TIER.TIERS[-1][2]]
        C = list(TIER.combos_tier(P, R_team, fixc or {}))
        if C:
            vals = []
            for _ in range(n):
                k = list(C[int(rng.integers(len(C)))])
                o = rng.permutation(9)
                vals.append(float(SL.runs_of([mats[k[i]] for i in o])))
            out["가능한 라인업 전체 중 상위 %"] = float((np.array(vals) > me).mean() * 100)
            out["가능한 9명 조합 수"] = len(C)
            out["가능한 라인업 — 최고(표본)"] = float(max(vals))
    return out


def opening_lineup(SEA, S, R_team, fixc, cands, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, X, stadium, RR, topq=10, topk=3, s_share=None):
    """그 시즌 경기 기록이 없는 팀(개막)의 예상 라인업 = 후보명단(포지션) 기반 최적 — A(선발 가능) 단계 1위(정확 계산).
    상대 = 그 경기 상대 선발 + 상대 1군 불펜(6부 ① 최적과 같은 재료). 후보가 없으면 None."""
    import _4_lineup_tier as TIER
    cands = [int(c) for c in cands if c is not None]
    if not cands or not R_team:
        return None
    vec, _ = lineup_vectors_sp(SEA, S, cands, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, X, stadium, s_share)
    eng = LG.engine_x(SEA, S, vec, RR, X)
    tiers, _ = TIER.next_game(SEA, S, R_team, fixc, cands, vec, eng, topq, topk)
    for t in ("A", "B", "C"):                        # A 단계가 비면(선발 가능 9명이 안 됨) 다음 단계
        top = (tiers.get(t) or {}).get("상위") or []
        if top:
            return [int(c) for c in top[0]["타순"]]
    return None


def best_order(eng, nine, n_exact=None):
    """같은 9명 — 타순만 바꿔 가장 높은 기대득점(개인화 마르코프 상위 `SL.N_EXACT` 개를 주자 신원 정확 계산으로). 반환 (타순, 기대득점, 분포)."""
    import _4_season_lineup as SL
    mats, EX = eng
    nine = [int(c) for c in nine]
    best = None
    for o in SL._top_orders([mats[c] for c in nine], n_exact or SL.N_EXACT):
        lu = [nine[i] for i in o]
        r, d = EX.expected(lu)
        if best is None or r > best[1]:
            best = (lu, float(r), d)
    return best


def announced_best(SEA, S, LU, lineup, bench, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, X, stadium, RR,
                   R_team=None, fixc=None, topq=10, topk=3, top_k=3, s_share=None, pct_n=20000):
    """라인업 발표 뒤 — (견줄 라인업 목록(`_4_lineup_tier.candidates` 꼴): '발표' · '발표 순서 최적'(같은 9명 타순만) · 벤치까지 단계별 최적(A · B · C 상위, 후보명단이 있을 때),
    발표 라인업이 상위 몇 % (`percentiles`)). 11-17 — 상대 선발 몫 = s_share(그 경기 시뮬)."""
    import _4_lineup_tier as TIER
    nine = [int(c) for c in lineup if c is not None]
    cands = list(dict.fromkeys(nine + [int(c) for c in bench if c is not None]))
    vec, _ = lineup_vectors_sp(SEA, S, cands, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, X, stadium, s_share)
    eng = LG.engine_x(SEA, S, vec, RR, X)
    extra = [("발표", nine, None)]
    if len(nine) == 9 and all(c in eng[0] for c in nine):
        bo = best_order(eng, nine)
        if bo:
            extra.append(("발표 순서 최적", bo[0], None))
    tiers = {}
    if R_team:
        tiers, _ = TIER.next_game(SEA, S, R_team, fixc, cands, vec, eng, topq, topk)
    pct = percentiles(eng, nine, R_team, fixc, cands, n=pct_n) if len(nine) == 9 else None      # 11-17 — 발표 라인업이 상위 몇 %
    return TIER.candidates(tiers, extra, eng[1]), pct

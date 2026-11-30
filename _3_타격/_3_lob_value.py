"""
잔루 가치 (Weighted LOB)
========================
잔루를 사람 수가 아니라 **기대득점**으로 잽니다.

    import _3_lob_value as LV
    LV.report(d, season="2026", team="LG")

왜 잔루 개수로는 부족한가
------------------------
잔루 3개가 다 같은 게 아닙니다.

    무사 만루에서 무득점   기대득점 2.3점을 버린 것
    2사 만루에서 무득점    기대득점 0.75점을 버린 것

사람 수는 똑같이 3명이지만 낭비한 기회는 3배 차이입니다. 그래서 반이닝이
끝난 시점의 **상태에 기대득점을 매겨** 무게를 답니다.

두 가지 방식
-----------
    A · 마지막 상태   반이닝의 마지막 타석이 시작된 시점의 기대득점.
                     '이닝의 마지막 기회가 얼마나 좋았나'
    B · 최고 상태     그 반이닝에서 거쳐간 상태 중 기대득점이 가장 높았던 값.
                     '얼마나 좋은 기회를 놓쳤나'

같은 이닝이라도 값이 달라집니다.

    무사 3루(0.9) -> 아웃 -> 1사 3루(0.6) -> 아웃 -> 2사 3루(0.25) -> 아웃

    A = 0.25   마지막 타석은 2사 3루에서 시작했음
    B = 0.90   무사 3루까지 갔었음

A 는 '끝을 어떻게 맺었나', B 는 '기회가 얼마나 컸나' 를 봅니다. 둘의 차이가
크면 좋은 기회를 초반에 만들었다가 흘려보냈다는 뜻입니다.

기대득점 테이블
--------------
**팀별 실측**이 기본입니다. 자기 팀이 그 상태에서 실제로 낸 평균 득점으로
자기 잔루를 재는 것이라 '우리 기준으로 이 잔루가 얼마짜리였나' 가 나옵니다.

표본이 얇은 칸(기본 30 미만)은 리그 값으로 메웁니다. 한 팀 한 시즌이 약
5,300타석인데 24칸으로 나누면 만루 같은 상태는 50개 미만입니다.

⚠️ 팀 테이블은 팀 간 비교에 쓰면 안 됩니다. 각 팀을 자기 잣대로 재는 것이라
   'A팀이 B팀보다 잔루를 헛되이 남겼다' 는 말이 성립하지 않습니다. 팀 간
   비교는 `table="league"` 로 리그 테이블을 쓰세요.

득점이 난 이닝
-------------
잔루가 남았어도 득점이 있었으면 기회를 일부는 살린 것입니다. 그래서 득점
여부를 따로 표시하고, `only_scoreless=True` 로 무득점 이닝만 볼 수 있게
했습니다.
"""

import numpy as np
import pandas as pd

import _3_kbo_offense as K
import _3_re24 as RE          # 11-23 — '3아웃 전에 끝난 반이닝' 규칙은 _3_re24 한 곳에서(`_short_halves`)

BASE_LABEL = {0: "---", 1: "1--", 2: "-2-", 3: "12-",
              4: "--3", 5: "1-3", 6: "-23", 7: "123"}


def pa_states(d, season=None, verbose=True):
    """타석별 상태 + 반이닝 식별자 + 그 타석 득점."""
    p = d
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(x) for x in s])]
    pa = K.pa_table(p.copy(), verbose=False)

    for c in ("outs", "on_1b", "on_2b", "on_3b", "inning", "pa_no"):
        pa[c] = pd.to_numeric(pa[c], errors="coerce")
    pa = pa.dropna(subset=["outs", "inning", "pa_no"])
    pa = pa[pa.outs < 3]

    pa["bases"] = ((pa.on_1b.fillna(0) > 0).astype(int)
                   + (pa.on_2b.fillna(0) > 0).astype(int) * 2
                   + (pa.on_3b.fillna(0) > 0).astype(int) * 4)
    pa["state"] = (pa.outs.astype(int) * 8 + pa.bases).astype(int)
    pa["half_id"] = (pa.game_id.astype(str) + "_"
                     + pa.inning.astype(int).astype(str) + "_"
                     + pa.half.astype(str))
    pa = pa.sort_values(["game_id", "pa_no"]).reset_index(drop=True)

    # 3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드)은 3아웃으로 끝난 게 아니라 성격이 다릅니다.
    # 규칙 5.08⒜⒝ — 결승점이 나면 그 즉시 끝납니다. 기대득점 테이블 산출에서 빼고, 잔루 집계에서도 표시합니다(열 '_last_half' · '잘림').
    # 11-23 사용자 — 13부 `_3_re24` 와 같은 규칙(`RE._short_halves`)으로. 예전에는 경기마다 마지막 반이닝을 전부(시즌 720개,
    #   3아웃으로 끝난 9회초 · 9회말도) 뺐음.
    pa["_last_half"] = pa.half_id.isin(RE._short_halves(pa, p))

    r = pa.runs_scored_on_pa.fillna(0).values
    pa["_runs"] = r
    g = pa.groupby("half_id", sort=False)
    pa["remain"] = g._runs.transform("sum") - (g._runs.cumsum() - pa._runs)

    if verbose:
        print(f"타석 {len(pa):,}  반이닝 {pa.half_id.nunique():,}  "
              f"(3아웃 전에 끝난 반이닝 {pa[pa._last_half].half_id.nunique():,}개 · {int(pa._last_half.sum()):,}타석 제외 대상)")
    return pa


def re_table(pa, team=None, min_n=30, league_fill=None, verbose=True):
    """24개 상태의 기대득점.

    team 을 주면 그 팀 공격만으로 만듭니다. league_fill 을 주면 표본이 얇은
    칸을 리그 값으로 메웁니다.
    """
    q = pa[~pa._last_half]
    if team:
        q = q[q.bat_team == team]
    t = q.groupby("state").remain.agg(["mean", "size"]).reindex(range(24))
    t.columns = ["RE", "N"]
    t["N"] = t.N.fillna(0).astype(int)
    t["아웃"] = t.index // 8
    t["주자"] = (t.index % 8).map(BASE_LABEL)
    t["표본부족"] = t.N < min_n
    if league_fill is not None:
        bad = t.표본부족 | t.RE.isna()
        t.loc[bad, "RE"] = league_fill.RE[bad]
        if verbose and bad.any():
            print(f"  {team or '리그'}: 표본 부족 {int(bad.sum())}칸을 리그 값으로 메움")
    t["RE"] = t.RE.round(3)
    return t[["아웃", "주자", "N", "RE", "표본부족"]]


def re_matrix(t):
    m = t.pivot_table(index="아웃", columns="주자", values="RE")
    return m[[BASE_LABEL[i] for i in range(8) if BASE_LABEL[i] in m.columns]]


def half_innings(pa, tables, verbose=True):
    """반이닝 하나 = 한 행. A(마지막 상태) · B(최고 상태) 를 함께 냅니다.

    tables: {팀명: re_table} 또는 {"__league__": re_table}
    """
    def re_of(team, state):
        t = tables.get(team, tables.get("__league__"))
        return t.RE.get(state, np.nan)

    pa = pa.copy()
    pa["RE"] = [re_of(tm, st) for tm, st in zip(pa.bat_team, pa.state)]

    g = pa.groupby("half_id", sort=False)
    h = g.agg(팀=("bat_team", "first"),
              game_id=("game_id", "first"),
              이닝=("inning", "first"),
              half=("half", "first"),
              타석=("state", "size"),
              득점=("_runs", "sum"),
              A=("RE", "last"),          # 마지막 타석이 시작된 시점
              B=("RE", "max"),           # 거쳐간 상태 중 최고
              잘림=("_last_half", "first")).reset_index()

    # 마지막 타석 뒤 상태 = 이닝 종료 시점의 주자. 잔루 인원수입니다.
    last = pa.groupby("half_id", sort=False).tail(1)
    # 그 타석에서 주자가 어떻게 됐는지는 다음 반이닝을 봐야 알 수 있으므로,
    # 여기서는 '마지막 타석 시작 시점의 주자 수' 를 씁니다. 통상적인 잔루와
    # 다를 수 있어 이름을 달리 합니다.
    nrun = (last.bases.values & 1) + ((last.bases.values >> 1) & 1) \
           + ((last.bases.values >> 2) & 1)
    h["마지막주자"] = nrun
    h["무득점"] = (h.득점 == 0).astype(int)
    h["A"] = h.A.round(3)
    h["B"] = h.B.round(3)
    h["B-A"] = (h.B - h.A).round(3)
    if verbose:
        print(f"반이닝 {len(h):,}  (무득점 {int(h.무득점.sum()):,} = "
              f"{h.무득점.mean()*100:.2f}%)")
    return h


def team_summary(h, only_scoreless=False, drop_truncated=True):
    """팀별 잔루 가치 합계."""
    q = h
    if drop_truncated:
        q = q[~q.잘림]
    if only_scoreless:
        q = q[q.무득점 == 1]
    g = (q.groupby("팀")
           .agg(반이닝=("A", "size"), 득점=("득점", "sum"),
                A합=("A", "sum"), B합=("B", "sum"),
                마지막주자=("마지막주자", "sum")).reset_index())
    g["A/이닝"] = (g.A합 / g.반이닝).round(3)
    g["B/이닝"] = (g.B합 / g.반이닝).round(3)
    g["B-A"] = (g.B합 - g.A합).round(3)
    g["A합"] = g.A합.round(3)
    g["B합"] = g.B합.round(3)
    return g.sort_values("B합", ascending=False).reset_index(drop=True)


def by_state(h, pa, tables, top=15):
    """어느 상태에서 이닝이 끝났나 (A 기준). 낭비가 몰리는 곳을 봅니다."""
    last = pa.groupby("half_id", sort=False).tail(1)[["half_id", "state"]]
    q = h.merge(last, on="half_id", how="left")
    g = (q.groupby("state")
           .agg(반이닝=("A", "size"), 무득점=("무득점", "sum"),
                A합=("A", "sum")).reset_index())
    g["아웃"] = g.state // 8
    g["주자"] = (g.state % 8).map(BASE_LABEL)
    g["A평균"] = (g.A합 / g.반이닝).round(3)
    g["A합"] = g.A합.round(3)
    g["무득점%"] = (g.무득점 / g.반이닝 * 100).round(2)
    return (g[["아웃", "주자", "반이닝", "무득점%", "A평균", "A합"]]
            .sort_values("A합", ascending=False).head(top))


def worst(h, n=15, by="B"):
    """가장 크게 날린 반이닝."""
    q = h[(h.무득점 == 1) & (~h.잘림)]
    c = ["game_id", "팀", "이닝", "half", "타석", "마지막주자", "A", "B", "B-A"]
    return q.nlargest(n, by)[c]


def report(d, season="2026", team="LG", min_n=30, table="team"):
    pa = pa_states(d, season=season)

    print("\n" + "=" * 72); print("① 기대득점 테이블")
    print("=" * 72)
    lg = re_table(pa, min_n=min_n, verbose=False)
    print("리그")
    print(re_matrix(lg).to_string())

    teams = sorted(pa.bat_team.dropna().unique())
    tabs = {}
    if table == "team":
        for tm in teams:
            tabs[tm] = re_table(pa, team=tm, min_n=min_n, league_fill=lg)
        print(f"\n{team} (팀 실측 · 표본 부족 칸은 리그로 보정)")
        print(re_matrix(tabs[team]).to_string())
        print(f"\n{team} − 리그")
        print((re_matrix(tabs[team]) - re_matrix(lg)).round(3).to_string())
    else:
        tabs["__league__"] = lg
        print("\n→ 리그 테이블로 전 팀을 잽니다 (팀 간 비교 가능)")

    h = half_innings(pa, tabs)
    # 여러 팀을 한 표에 놓는 ②~⑥ 은 리그 표로 잽니다. 자기 팀 표로 재면 기준이 팀마다
    # 달라(잘 치는 팀일수록 같은 상황의 기대득점이 높아 잔루가 비싸게 잡힘) 비교가 안 됩니다.
    cmp_tabs = {"__league__": lg}
    hc = h if table != "team" else half_innings(pa, cmp_tabs, verbose=False)

    print("\n" + "=" * 72)
    print("② 팀별 잔루 가치 — 전체 반이닝 (리그 표 기준 · 팀 간 비교 가능)")
    print("=" * 72)
    print(team_summary(hc).to_string(index=False))

    print("\n" + "=" * 72)
    print("③ 팀별 잔루 가치 — 무득점 이닝만 (리그 표 기준)")
    print("=" * 72)
    print(team_summary(hc, only_scoreless=True).to_string(index=False))

    print("\n" + "=" * 72)
    print("④ A 와 B 는 얼마나 다른가 (리그 표 기준)")
    print("=" * 72)
    q = hc[~hc.잘림]
    print(f"  A 평균 {q.A.mean():.3f}  B 평균 {q.B.mean():.3f}  "
          f"상관 {q.A.corr(q.B):.3f}")
    print(f"  B > A 인 반이닝 {int((q['B-A'] > 0.001).sum()):,} "
          f"({(q['B-A'] > 0.001).mean()*100:.2f}%)")
    print(f"  B-A 평균 {q['B-A'].mean():.3f}  최대 {q['B-A'].max():.3f}")
    print("\n  B-A 가 큰 이닝 = 좋은 기회를 초반에 만들었다가 흘려보낸 이닝")

    print("\n" + "=" * 72)
    print("⑤ 어느 상태에서 이닝이 끝났나 (A 합계 상위 · 리그 표 기준)")
    print("=" * 72)
    print(by_state(hc, pa, cmp_tabs).to_string(index=False))

    print("\n" + "=" * 72)
    print("⑥ 가장 크게 날린 반이닝 15 (무득점 · B 기준 · 리그 표 기준)")
    print("=" * 72)
    print(worst(hc).to_string(index=False))

    if team:
        print("\n" + "=" * 72)
        print(f"⑦ {team} 이닝별 ({team + ' 표' if table == 'team' else '리그 표'} 기준)")
        print("=" * 72)
        q = h[(h.팀 == team) & (~h.잘림)]
        g = (q.groupby("이닝")
               .agg(반이닝=("A", "size"), 득점=("득점", "sum"),
                    A합=("A", "sum"), B합=("B", "sum")).reset_index())
        g["A합"] = g.A합.round(3); g["B합"] = g.B합.round(3)
        g["득점/이닝"] = (g.득점 / g.반이닝).round(3)
        print(g.to_string(index=False))
    return pa, tabs, h

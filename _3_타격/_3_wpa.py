"""
WPA (Win Probability Added) — 실측 기반
=======================================
각 타석이 팀의 승리확률을 얼마나 바꿨는지 계산합니다.

    import _3_wpa as W
    pa = W.pa_states(d)                 # 타석별 상태
    wp = W.build_wp(pa)                 # 승리확률 테이블
    res = W.wpa(pa, wp)                 # 타석별 WPA
    W.report(d)                         # 한 번에

무엇을 재는가
------------
    WPA = (타석 후 승리확률) - (타석 전 승리확률)

9회말 2사 만루 1점 뒤진 상황의 안타는 승률을 0.30 -> 0.90 으로 올립니다
(WPA +0.60). 1회 무사 주자없음의 홈런은 0.55 -> 0.62 입니다 (+0.07).
같은 안타라도 상황에 따라 가치가 10배 차이 납니다. 타율·OPS 는 이걸
구분하지 못합니다.

승리확률 테이블
--------------
시뮬레이션이 아니라 **실측**입니다. 2,058경기의 모든 타석에서 그 상황이
나왔을 때 공격팀이 실제로 이겼는지를 세어 비율을 냅니다.

    (이닝, 초/말, 아웃, 주자, 점수차) -> 이긴 비율

장점은 KBO 실제 분포가 그대로 반영된다는 것이고, 단점은 희귀 상황의
표본이 얇다는 것입니다. 그래서 표본이 min_n 미만인 칸은 더 굵은 단위로
물러나 채웁니다(아래 FALLBACK).

무승부 처리
----------
KBO 리그 규정의 승률은 승/(승+패) 로 무승부를 분모에서 뺍니다. 여기서도
같은 방식으로 **무승부 경기는 테이블 산출에서 통째로 제외**합니다.
2024~2026 기준 전체의 3~4% 입니다.

주의
----
WPA 는 '누가 잘했나'가 아니라 '무슨 일이 일어났나'를 잽니다. 좋은 타자라도
승부처에 타석이 안 오면 WPA 가 낮게 나옵니다. 기회의 함수이므로 능력
지표로 바로 읽으면 안 됩니다. 그래서 타석당 WPA(WPA/PA)도 같이 냅니다.
"""

import numpy as np
import pandas as pd

import _1_qualify as _q

# 점수차는 이 범위로 자릅니다. 넘어가면 승패가 사실상 정해져 WPA 가 0 에
# 수렴하므로, 넓게 잡아봐야 표본만 얇아집니다.
DIFF_CAP = 6

# 이닝 그룹. 표본이 얇을 때 물러나는 단위입니다. 7·8·9회는 승부처라
# 따로 두고, 초반은 묶습니다.
def _inn_group(i):
    if i <= 3:
        return 1
    if i <= 6:
        return 2
    if i >= 10:
        return 6            # 연장 (리그 규정상 정규시즌 11회까지)
    return {7: 3, 8: 4, 9: 5}[int(i)]


# 표본이 min_n 미만이면 아래 순서로 굵은 단위에 물러납니다.
FALLBACK = [
    ["inn", "half", "outs", "bases", "diff"],      # 정확
    ["ing", "half", "outs", "bases", "diff"],      # 이닝 묶음
    ["ing", "half", "outs", "diff"],               # 주자 무시
    ["ing", "half", "diff"],                       # 아웃까지 무시
    ["diff"],                                      # 점수차만
]


def pa_states(d, season=None, verbose=True):
    """타석별 '타석 시작 시점' 상태.

    상태는 그 타석 첫 투구 행에서 가져옵니다(타석 결과는 마지막 행에만
    붙으므로 first/last 를 나눠 씁니다).

    반환 컬럼
        game_id pa_no inning half outs bases diff
        bat_team batter_name batter_code pa_result won
        diff  = 공격팀 점수 - 상대 점수 (타석 전)
        won   = 그 경기에서 공격팀이 이겼는가 (무승부 경기는 제외됨)
    """
    p = d
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(x) for x in s])]
    p = p.copy()

    need = ["game_id", "pa_no", "inning", "half", "outs",
            "on_1b", "on_2b", "on_3b", "away_score", "home_score",
            "bat_team", "home_team", "away_team"]
    miss = [c for c in need if c not in p.columns]
    if miss:
        raise KeyError(f"컬럼 없음: {miss}")

    for c in ("pa_no", "inning", "outs", "on_1b", "on_2b", "on_3b",
              "away_score", "home_score", "pitch_no_in_pa"):
        if c in p.columns:
            p[c] = pd.to_numeric(p[c], errors="coerce")

    sort_cols = ["game_id", "pa_no"] + (["pitch_no_in_pa"]
                                        if "pitch_no_in_pa" in p.columns else [])
    p = p.sort_values(sort_cols)
    g = p.groupby(["game_id", "pa_no"], sort=False)

    first = g.first()
    last = g.last()
    pa = pd.DataFrame({
        "game_id": first.index.get_level_values(0),
        "pa_no": first.index.get_level_values(1),
        "inning": first["inning"].values,
        "half": first["half"].values,
        "outs": first["outs"].values,
        "bat_team": first["bat_team"].values,
        "home_team": first["home_team"].values,
        "batter_name": last["batter_name"].values,
        "pa_result": pd.Series(last["pa_result"].values).fillna("").values,
        "away_score": first["away_score"].values,
        "home_score": first["home_score"].values,
    })
    if "batter_code" in last.columns:
        pa["batter_code"] = last["batter_code"].values

    pa["bases"] = ((first["on_1b"].fillna(0).values > 0).astype(int)
                   + (first["on_2b"].fillna(0).values > 0).astype(int) * 2
                   + (first["on_3b"].fillna(0).values > 0).astype(int) * 4)

    # 점수차는 공격팀 기준. half T=초(원정 공격) / B=말(홈 공격)
    is_home_bat = (pa.half.astype(str) == "B").values
    bat_sc = np.where(is_home_bat, pa.home_score, pa.away_score)
    opp_sc = np.where(is_home_bat, pa.away_score, pa.home_score)
    pa["diff"] = (bat_sc - opp_sc)

    # 승패. 무승부 경기는 통째로 뺍니다 (리그 규정 승률 = 승/(승+패)).
    win_col = "win_team" if "win_team" in p.columns else None
    if win_col:
        wt = p.groupby("game_id")[win_col].first()
    else:
        fa = p.groupby("game_id")["final_away_score"].first()
        fh = p.groupby("game_id")["final_home_score"].first()
        ht = p.groupby("game_id")["home_team"].first()
        at = p.groupby("game_id")["away_team"].first()
        wt = pd.Series(np.where(fh > fa, ht, np.where(fa > fh, at, "무승부")),
                       index=fa.index)
    pa["win_team"] = pa.game_id.map(wt)

    n0 = len(pa)
    pa = pa[pa.win_team.notna() & (pa.win_team != "무승부")]
    pa = pa.dropna(subset=["inning", "outs", "diff"])
    pa = pa[pa.outs < 3]                      # 3아웃은 타석 상황이 아님
    pa["won"] = (pa.bat_team == pa.win_team).astype(int)

    pa["inn"] = pa.inning.astype(int).clip(upper=12)
    pa["ing"] = pa.inn.map(_inn_group)
    pa["half_b"] = (pa.half.astype(str) == "B").astype(int)
    pa["diff_c"] = pa["diff"].clip(-DIFF_CAP, DIFF_CAP).astype(int)
    pa["outs"] = pa.outs.astype(int)
    pa["bases"] = pa.bases.astype(int)

    if verbose:
        print(f"타석 {n0:,} → 분석 {len(pa):,} "
              f"(무승부·결측 {n0-len(pa):,} 제외) / 경기 {pa.game_id.nunique():,}")
    return pa.reset_index(drop=True)


def build_wp(pa, min_n=30, verbose=True):
    """승리확률 테이블. 표본이 얇은 칸은 굵은 단위로 물러나 채웁니다.

    반환: 각 단계의 {키: (승률, 표본)} 를 담은 리스트. lookup() 이 씁니다.
    """
    tabs = []
    ren = {"inn": "inn", "ing": "ing", "half": "half_b",
           "outs": "outs", "bases": "bases", "diff": "diff_c"}
    for lvl, keys in enumerate(FALLBACK):
        cols = [ren[k] for k in keys]
        t = pa.groupby(cols).won.agg(["mean", "size"])
        t = t[t["size"] >= (min_n if lvl < len(FALLBACK) - 1 else 1)]
        tabs.append((cols, t))
        if verbose:
            print(f"  단계{lvl} {'+'.join(keys):32s} 칸 {len(t):>6,}")
    return tabs


def lookup(pa, tabs):
    """상태별 승리확률. 앞 단계부터 찾고 없으면 다음 단계로 물러납니다."""
    out = pd.Series(np.nan, index=pa.index, dtype=float)
    used = pd.Series(-1, index=pa.index, dtype=int)
    for lvl, (cols, t) in enumerate(tabs):
        todo = out.isna()
        if not todo.any():
            break
        # 마지막 단계(점수차만)는 키가 하나라 groupby 결과의 인덱스가 MultiIndex 가
        # 아닙니다. 거기에 1단 MultiIndex 로 reindex 하면 pandas 2.x 에서 전부 NaN 이
        # 나와 96타석(2024~2026)이 승리확률 없이 남았습니다(적용 99.9%, 합계 +20 → +14 로
        # 흔들림). 키 수에 맞춰 Index / MultiIndex 를 가려 씁니다.
        sub = pa.loc[todo, cols]
        idx = (pd.MultiIndex.from_frame(sub) if len(cols) > 1
               else pd.Index(sub[cols[0]]))
        v = t["mean"].reindex(idx)
        out.loc[todo] = v.values
        used.loc[todo & out.notna()] = lvl
    return out, used


def wpa(pa, tabs, verbose=True):
    """타석별 WPA.

    타석 후 승리확률은 **다음 타석의 상태**에서 읽습니다. 그 타석에서 난
    득점·아웃·진루가 전부 반영된 값이기 때문입니다.

    다음 타석이 상대 공격이면 관점을 뒤집습니다(1 - p). 경기 마지막 타석이면
    실제 승패(1 또는 0)를 씁니다.
    """
    pa = pa.sort_values(["game_id", "pa_no"]).reset_index(drop=True)
    wp, lvl = lookup(pa, tabs)
    pa = pa.assign(wp=wp.values, wp_level=lvl.values)

    nxt_wp = pa.wp.shift(-1)
    same_game = pa.game_id.shift(-1) == pa.game_id
    same_bat = pa.bat_team.shift(-1) == pa.bat_team

    after = np.where(same_bat, nxt_wp, 1 - nxt_wp)      # 공격팀 관점 유지
    after = np.where(same_game, after, pa.won.values)   # 경기 끝이면 실제 승패
    pa["wp_after"] = after
    pa["WPA"] = (pa.wp_after - pa.wp).round(5)

    if verbose:
        cov = pa.wp.notna().mean() * 100
        print(f"승리확률 적용 {cov:.2f}%  "
              f"(단계별 {pa.wp_level.value_counts().sort_index().to_dict()})")
        print(f"WPA 합계 {pa.WPA.sum():+.3f}  "
              f"(0 에 가까워야 정상 — 한 팀의 이득은 상대의 손실)")
    return pa


def _slice(d, season):
    """pa_states 와 같은 시즌 자르기 — 규정타석의 경기수 · 타석을 같은 기간으로 셉니다."""
    if season is None:
        return d
    s = [season] if isinstance(season, str) else list(season)
    return d[d.season.astype(int).astype(str).isin([str(x) for x in s])]


def leaders(res, min_pa=100, by="batter_name", p=None):
    """타자별 WPA 합계.

    WPA 는 기회의 함수입니다. 승부처에 타석이 안 오면 좋은 타자라도 낮게
    나오므로 타석당 값(WPA/PA)을 같이 봅니다.
    min_pa: 숫자면 줄의 타석. `_1_qualify.PerGame(m)` 이면 규정타석(완화) — 그 기간 합계 타석 ≥
            마지막 소속 팀 경기수 × m 인 선수의 줄(팀마다). 여러 시즌이면 경기수 · 타석 모두 그 기간 합계.
            이때 p(같은 기간 투구 기록)가 필요합니다.
    """
    g = (res.dropna(subset=["WPA"])
            .groupby([by, "bat_team"])
            .agg(PA=("WPA", "size"), WPA=("WPA", "sum"),
                 최고=("WPA", "max"), 최저=("WPA", "min"))
            .reset_index())
    g = g[_q.mask_name(g, p, min_pa, by, "bat_team")] if _q.is_rule(min_pa) else g[g.PA >= min_pa]
    g["WPA"] = g.WPA.round(3)
    g["WPA/PA"] = (g.WPA / g.PA * 1000).round(3)      # 1000타석당
    g["최고"] = g.최고.round(3)
    g["최저"] = g.최저.round(3)
    return (g.rename(columns={by: "타자", "bat_team": "팀"})
             .sort_values("WPA", ascending=False).reset_index(drop=True))


def biggest(res, n=15):
    """WPA 가 가장 큰 타석. 시즌의 결정적 장면입니다."""
    c = ["game_id", "inning", "half", "outs", "bases", "diff",
         "batter_name", "bat_team", "pa_result", "wp", "wp_after", "WPA"]
    r = res.dropna(subset=["WPA"]).copy()
    r["wp"] = r.wp.round(3)
    r["wp_after"] = r.wp_after.round(3)
    return r.nlargest(n, "WPA")[c], r.nsmallest(n, "WPA")[c]


def sanity(pa, tabs):
    """테이블이 상식에 맞는지. 어긋나면 계산을 믿으면 안 됩니다."""
    cols, t = tabs[0]
    print("점수차별 평균 승률 (단조증가해야 정상)")
    print(pa.groupby("diff_c").won.agg(["mean", "size"]).round(3).to_string())
    print("\n9회말 무사 주자없음 · 점수차별 승률")
    q = pa[(pa.inn == 9) & (pa.half_b == 1) & (pa.outs == 0) & (pa.bases == 0)]
    print(q.groupby("diff_c").won.agg(["mean", "size"]).round(3).to_string())
    print("\n이닝별 평균 승률 (0.5 근처여야 정상 — 공수가 반반)")
    print(pa.groupby("inn").won.mean().round(3).to_string())


def report(d, season=None, min_pa=100, min_n=30):
    """한 번에."""
    pa = pa_states(d, season=season)
    print("\n승리확률 테이블")
    tabs = build_wp(pa, min_n=min_n)
    print()
    res = wpa(pa, tabs)

    print("\n" + "=" * 78 + "\n검증\n" + "=" * 78)
    sanity(pa, tabs)

    lb = leaders(res, min_pa=min_pa, p=_slice(d, season))
    _lab = f"규정타석 완화: {min_pa.label()} 이상" if _q.is_rule(min_pa) else f"타석 {min_pa} 이상"
    print("\n" + "=" * 78 + f"\nWPA 상위 20  ({_lab})\n" + "=" * 78)
    print(lb.head(20).to_string(index=False))
    print("\n" + "=" * 78 + "\nWPA 하위 10\n" + "=" * 78)
    print(lb.tail(10).to_string(index=False))

    hi, lo = biggest(res)
    print("\n" + "=" * 78 + "\n가장 큰 타석 15\n" + "=" * 78)
    print(hi.to_string(index=False))
    print("\n" + "=" * 78 + "\n가장 나쁜 타석 15\n" + "=" * 78)
    print(lo.to_string(index=False))
    return res, lb, tabs

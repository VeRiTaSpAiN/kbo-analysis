"""
타점 집중도 (RBI Concentration)
===============================
팀 득점이 몇 명에게서 나오는지, 혼자 짊어진 경기가 얼마나 되는지 봅니다.

    import _3_rbi_concentration as RC
    RC.report(d, season="2026", team="LG")

왜 '한 선수만 타점'을 그대로 세면 안 되는가
------------------------------------------
한 선수만 타점을 냈다는 것은 그 선수가 잘했다는 뜻이 아니라 **팀이 점수를
적게 냈다**는 뜻일 수 있습니다. 5득점 경기에서 혼자 5타점인 것과 2득점
경기에서 혼자 2타점인 것은 전혀 다른데 같은 범주로 묶입니다.

그래서 세 갈래로 봅니다.

    ① 집중도    최다 타점자의 타점 / 팀 총 타점.  0~1 연속값.
                경기를 버리지 않고 전부 쓰며, 선수별로 '혼자 짊어지는가'를
                잽니다.
    ② 독식 경기  타점을 낸 선수가 한 명뿐인 경기. 승패와 함께 봅니다.
                혼자 이긴 경기와 혼자였는데 부족했던 경기는 다릅니다.
    ③ 분포      팀 득점이 몇 명에게서 나오는지. 한두 명에게 몰리는 팀은
                그 선수가 막히면 무득점입니다.

타점 계산
--------
_3_kbo_offense.pa_table 의 rbi 를 씁니다. 규칙 9.04 에 따라 폭투·포일·
보크·도루·실책으로 들어온 득점과 병살타·실책 출루로 난 득점은 제외되어
있습니다.

⚠️ 팀 득점과 타점 합계는 다를 수 있습니다. 폭투나 실책으로 들어온 점수에는
   타점이 붙지 않기 때문입니다. '타점 3인데 팀은 5득점'은 정상입니다.
   표에 둘 다 찍어 차이가 보이게 했습니다.
"""

import numpy as np
import pandas as pd

import _3_kbo_offense as K


def game_rbi(d, season=None, verbose=True):
    """경기 × 팀 × 타자 단위 타점. 팀 득점·승패를 함께 붙입니다."""
    p = d
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(x) for x in s])]
    p = p.copy()

    pa = K.pa_table(p, verbose=False)
    r = (pa[pa.rbi > 0]
         .groupby(["game_id", "bat_team", "batter_name"], as_index=False)
         .rbi.sum())

    # 팀 최종 득점·승패. 타점 합계와는 다를 수 있습니다(위 주석 참고).
    need = ["game_id", "bat_team", "home_team", "final_home_score",
            "final_away_score", "win_team", "game_date"]
    have = [c for c in need if c in p.columns]
    meta = (p[have].drop_duplicates(["game_id", "bat_team"])
            if "bat_team" in have else None)
    if meta is not None and "final_home_score" in meta.columns:
        is_home = meta.bat_team == meta.home_team
        meta = meta.assign(
            팀득점=np.where(is_home, meta.final_home_score, meta.final_away_score),
            상대득점=np.where(is_home, meta.final_away_score, meta.final_home_score))
        if "win_team" in meta.columns:
            meta["결과"] = np.where(meta.win_team == meta.bat_team, "승",
                                  np.where(meta.win_team.fillna("") == "무승부",
                                           "무", "패"))
        meta = meta[["game_id", "bat_team", "game_date", "팀득점",
                     "상대득점"] + (["결과"] if "결과" in meta.columns else [])]
    if verbose:
        print(f"타점이 난 (경기,팀,타자) {len(r):,}건 / "
              f"경기 {r.game_id.nunique():,}")
    return r, meta


def by_game(r, meta=None):
    """경기 × 팀 단위 요약. 집중도와 독식 여부."""
    g = r.groupby(["game_id", "bat_team"]).agg(
        타점자=("batter_name", "nunique"),
        타점합=("rbi", "sum"),
        최다타점=("rbi", "max")).reset_index()
    top = (r.sort_values("rbi", ascending=False)
            .drop_duplicates(["game_id", "bat_team"])
            [["game_id", "bat_team", "batter_name"]]
            .rename(columns={"batter_name": "최다타자"}))
    g = g.merge(top, on=["game_id", "bat_team"], how="left")
    # 집중도: 최다 타점자가 팀 타점의 몇 %를 냈나
    g["집중도"] = (g.최다타점 / g.타점합).round(3)
    g["독식"] = (g.타점자 == 1).astype(int)
    if meta is not None:
        g = g.merge(meta, on=["game_id", "bat_team"], how="left")
        # 타점으로 설명되지 않는 득점 (폭투·실책·도루 등)
        g["무타점득점"] = (g.팀득점 - g.타점합)
    return g


def solo_games(gm, min_rbi=2, team=None):
    """독식 경기 — 타점을 낸 선수가 한 명뿐.

    min_rbi 로 1타점 경기를 걸러냅니다. 1타점 경기는 '혼자 해먹은' 것이
    아니라 팀이 점수를 안 낸 것입니다.
    """
    s = gm[(gm.독식 == 1) & (gm.타점합 >= min_rbi)].copy()
    if team:
        s = s[s.bat_team == team]
    cols = [c for c in ["game_date", "game_id", "bat_team", "최다타자",
                        "타점합", "팀득점", "무타점득점", "상대득점", "결과"]
            if c in s.columns]
    return s.sort_values(["타점합", "game_date"], ascending=[False, True])[cols]


def solo_leaders(gm, min_rbi=2):
    """독식 경기를 많이 만든 선수. 승패로 나눠 봅니다."""
    s = gm[(gm.독식 == 1) & (gm.타점합 >= min_rbi)]
    if "결과" not in s.columns:
        return (s.groupby(["최다타자", "bat_team"]).size()
                 .rename("독식경기").reset_index()
                 .sort_values("독식경기", ascending=False))
    g = (s.groupby(["최다타자", "bat_team"])
          .agg(독식경기=("타점합", "size"), 총타점=("타점합", "sum"),
               최다=("타점합", "max")).reset_index())
    w = s[s.결과 == "승"].groupby(["최다타자", "bat_team"]).size()
    key = list(zip(g.최다타자, g.bat_team))
    g["혼자이김"] = [int(w.get(k, 0)) for k in key]
    g["혼자졌음"] = g.독식경기 - g.혼자이김
    return (g.rename(columns={"최다타자": "타자", "bat_team": "팀"})
             .sort_values("독식경기", ascending=False).reset_index(drop=True))


def concentration(r, gm, min_games=20):
    """선수별 집중도 — 내가 타점 낼 때 팀이 고르게 내는가, 나 혼자인가.

    본인집중도  그 선수가 타점을 낸 경기에서 (본인 타점 / 팀 타점) 평균.
                높을수록 혼자 짊어집니다.
    """
    m = r.merge(gm[["game_id", "bat_team", "타점합", "타점자"]],
                on=["game_id", "bat_team"], how="left")
    m["몫"] = m.rbi / m.타점합
    g = (m.groupby(["batter_name", "bat_team"])
          .agg(타점경기=("몫", "size"), 총타점=("rbi", "sum"),
               본인집중도=("몫", "mean"),
               동반타점자=("타점자", "mean")).reset_index())
    g = g[g.타점경기 >= min_games]
    g["본인집중도"] = g.본인집중도.round(3)
    g["동반타점자"] = g.동반타점자.round(3)
    g["경기당타점"] = (g.총타점 / g.타점경기).round(3)
    return (g.rename(columns={"batter_name": "타자", "bat_team": "팀"})
             .sort_values("본인집중도", ascending=False).reset_index(drop=True))


def distribution(gm):
    """팀별 타점자 수 분포. 공격이 몇 명에게 의존하는가."""
    x = gm.copy()
    x["구간"] = np.where(x.타점자 == 1, "1명",
                       np.where(x.타점자 == 2, "2명",
                                np.where(x.타점자 <= 4, "3~4명", "5명 이상")))
    t = pd.crosstab(x.bat_team, x.구간, normalize="index") * 100
    order = [c for c in ["1명", "2명", "3~4명", "5명 이상"] if c in t.columns]
    t = t[order]
    t["평균타점자"] = x.groupby("bat_team").타점자.mean().round(3)
    t["평균집중도"] = x.groupby("bat_team").집중도.mean().round(3)
    t.index.name = "팀"
    return t.sort_values("평균집중도", ascending=False)


def report(d, season="2026", team=None, min_rbi=2, min_games=20, top=20):
    r, meta = game_rbi(d, season=season)
    gm = by_game(r, meta)

    print("\n" + "=" * 76)
    print(f"① 독식 경기 — 타점을 낸 선수가 한 명뿐 (타점 {min_rbi} 이상)")
    print("=" * 76)
    print(solo_leaders(gm, min_rbi=min_rbi).head(top).to_string(index=False))

    print("\n" + "=" * 76); print("② 팀별 타점자 수 분포 (%)")
    print("=" * 76)
    print(distribution(gm).to_string())

    print("\n" + "=" * 76)
    print(f"③ 본인집중도 높은 타자 {top} — 혼자 짊어지는 타자")
    print("=" * 76)
    c = concentration(r, gm, min_games=min_games)
    print(c.head(top).to_string(index=False))
    print("\n낮은 타자 10 — 동료와 함께 내는 타자")
    print(c.tail(10).to_string(index=False))

    if team:
        print("\n" + "=" * 76); print(f"④ {team} 독식 경기 전체")
        print("=" * 76)
        print(solo_games(gm, min_rbi=min_rbi, team=team).to_string(index=False))
        print(f"\n{team} 선수별 집중도")
        print(c[c.팀 == team].to_string(index=False))
    return r, gm, c

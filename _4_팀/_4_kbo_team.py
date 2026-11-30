"""
KBO 팀 순위표 · 팀 기록

투구 단위 CSV(kbo_all_regular.csv)에서 경기 단위 테이블을 만들고
순위표, 피타고리안 기대승률, 홈/원정, 상대전적, 월별, 1점차, 연장전 성적을 냅니다.

pa_result 파싱이 필요 없습니다 — meta 컬럼만 사용.

사용:
    import pandas as pd, kbo_team as T
    d = pd.read_csv("kbo_all_regular.csv", low_memory=False)
    games = T.game_table(d)
    T.run_all(d, base_dir=".")
"""

import os
import numpy as np
import pandas as pd

import _4_adjusted as _adj        # 11-22 — 승률(9.21(a) · 리그규정 제2조)도 `_4_adjusted.kbo_rate`(분수 그대로) — round() 는 짝수 쪽 반올림

# 피타고리안 지수. KBO 실측에 가까운 값
PYTHAG_EXP = 1.83


# ------------------------------------------------------------ 경기 단위 변환
def game_table(d):
    """투구 단위 → 경기 단위 1행. 팀 기록의 모든 입력이 여기서 나옴."""
    need = ["game_id", "game_date", "season", "stadium",
            "away_team", "home_team", "final_away_score", "final_home_score",
            "winner_code", "win_team", "inning"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise KeyError(f"컬럼 없음: {missing} — 수집기 v6 로 CSV 를 다시 만드세요")

    g = (d.groupby("game_id")
           .agg(game_date=("game_date", "first"),
                season=("season", "first"),
                stadium=("stadium", "first"),
                away_team=("away_team", "first"),
                home_team=("home_team", "first"),
                away_score=("final_away_score", "first"),
                home_score=("final_home_score", "first"),
                winner_code=("winner_code", "first"),
                win_team=("win_team", "first"),
                max_inning=("inning", "max"),
                pitches=("game_id", "size"))
           .reset_index())

    g["game_date"] = pd.to_datetime(g["game_date"], errors="coerce")
    g["season"] = g["season"].astype(str).str.replace(r"\.0$", "", regex=True)
    g["month"] = g["game_date"].dt.month
    g["run_diff"] = g["home_score"] - g["away_score"]
    g["margin"] = g["run_diff"].abs()
    g["is_draw"] = g["winner_code"].fillna("").eq("") | g["run_diff"].eq(0)
    g["is_extra"] = g["max_inning"] > 9
    g["is_one_run"] = g["margin"].eq(1)
    return g.sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)


def _long(games):
    """경기 1행 → 팀 관점 2행 (홈/원정 각각)."""
    home = games.assign(
        team=games.home_team, opp=games.away_team, side="홈",
        rs=games.home_score, ra=games.away_score)
    away = games.assign(
        team=games.away_team, opp=games.home_team, side="원정",
        rs=games.away_score, ra=games.home_score)
    L = pd.concat([home, away], ignore_index=True)
    L["result"] = np.where(L.is_draw, "무",
                           np.where(L.rs > L.ra, "승", "패"))
    L["W"] = (L.result == "승").astype(int)
    L["L"] = (L.result == "패").astype(int)
    L["D"] = (L.result == "무").astype(int)
    return L


# ------------------------------------------------------------------ 순위표
def _wpct(w, l):
    """KBO 승률 = 승 / (승+패). 무승부는 분모에서 제외."""
    denom = w + l
    return np.where(denom > 0, w / np.maximum(denom, 1), np.nan)


def _games_behind(tab):
    """1위 대비 게임차 = ((1위승 - 팀승) + (팀패 - 1위패)) / 2"""
    if not len(tab):
        return tab
    top = tab.iloc[0]
    gb = ((top["승"] - tab["승"]) + (tab["패"] - top["패"])) / 2
    return gb.round(1)


def standings(games, season=None):
    """시즌 순위표. season=None 이면 시즌별로 다 냄."""
    L = _long(games)
    if season is not None:
        L = L[L.season == str(season)]

    out = []
    for s, gs in L.groupby("season"):
        t = (gs.groupby("team")
               .agg(경기=("W", "size"), 승=("W", "sum"),
                    패=("L", "sum"), 무=("D", "sum"),
                    득점=("rs", "sum"), 실점=("ra", "sum"))
               .reset_index().rename(columns={"team": "팀"}))
        t["승률"] = _adj.kbo_rate(_adj.kbo_frac(t["승"], t["승"] + t["패"]))
        t["득실차"] = t["득점"] - t["실점"]
        # 피타고리안 기대승률
        rs, ra = t["득점"].astype(float), t["실점"].astype(float)
        t["기대승률"] = (rs ** PYTHAG_EXP /
                      (rs ** PYTHAG_EXP + ra ** PYTHAG_EXP)).round(3)
        t["기대승"] = (t["기대승률"] * (t["승"] + t["패"])).round(3)
        t["운"] = (t["승"] - t["기대승"]).round(3)
        t = t.sort_values(["승률", "득실차"], ascending=False).reset_index(drop=True)
        t.insert(0, "순위", range(1, len(t) + 1))
        t.insert(0, "시즌", s)
        t["게임차"] = _games_behind(t)
        out.append(t[["시즌", "순위", "팀", "경기", "승", "패", "무", "승률", "게임차",
                      "득점", "실점", "득실차", "기대승률", "기대승", "운"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ------------------------------------------------------- 홈/원정 · 월별 · 접전
def _split(L, keys):
    t = (L.groupby(keys)
           .agg(경기=("W", "size"), 승=("W", "sum"),
                패=("L", "sum"), 무=("D", "sum"),
                득점=("rs", "sum"), 실점=("ra", "sum"))
           .reset_index())
    t["승률"] = _adj.kbo_rate(_adj.kbo_frac(t["승"], t["승"] + t["패"]))
    t["득실차"] = t["득점"] - t["실점"]
    return t


def home_away(games):
    """홈/원정 성적."""
    t = _split(_long(games), ["season", "team", "side"])
    return t.rename(columns={"season": "시즌", "team": "팀", "side": "구분"}) \
            .sort_values(["시즌", "팀", "구분"]).reset_index(drop=True)


def monthly(games):
    """월별 성적."""
    t = _split(_long(games), ["season", "team", "month"])
    return t.rename(columns={"season": "시즌", "team": "팀", "month": "월"}) \
            .sort_values(["시즌", "팀", "월"]).reset_index(drop=True)


def close_games(games):
    """1점차 · 연장전 성적. 불펜/클러치 평가용."""
    L = _long(games)
    rows = []
    for (s, team), g in L.groupby(["season", "team"]):
        rec = {"시즌": s, "팀": team}
        for label, mask in (("1점차", g.is_one_run), ("연장", g.is_extra),
                            ("5점차이상", g.margin >= 5)):
            sub = g[mask]
            rec[f"{label}_경기"] = len(sub)
            rec[f"{label}_승"] = int(sub.W.sum())
            rec[f"{label}_패"] = int(sub.L.sum())
            _w, _l = int(sub.W.sum()), int(sub.L.sum())
            rec[f"{label}_승률"] = _adj.kbo_rate(_adj.Fraction(_w, _w + _l)) if _w + _l else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["시즌", "팀"]).reset_index(drop=True)


def head_to_head(games, season=None):
    """상대전적 표. 행=팀, 열=상대. 값은 '승-패-무'."""
    L = _long(games)
    if season is not None:
        L = L[L.season == str(season)]

    out = {}
    for s, gs in L.groupby("season"):
        teams = sorted(gs.team.unique())
        M = pd.DataFrame("", index=teams, columns=teams)
        rec = (gs.groupby(["team", "opp"])[["W", "L", "D"]].sum())
        for (a, b), r in rec.iterrows():
            M.loc[a, b] = f"{int(r.W)}-{int(r.L)}-{int(r.D)}"
        np.fill_diagonal(M.values, "—")
        M.index.name = f"{s} 상대전적"
        out[s] = M
    return out


# -------------------------------------------------------------- 팀 득점 분포
def scoring(games):
    """팀별 득점 분포 — 완봉승/영봉패, 두자릿수 득점 등."""
    L = _long(games)
    rows = []
    for (s, team), g in L.groupby(["season", "team"]):
        n = len(g)
        rows.append({
            "시즌": s, "팀": team, "경기": n,
            "평균득점": round(g.rs.mean(), 3),
            "평균실점": round(g.ra.mean(), 3),
            "무득점": int((g.rs == 0).sum()),
            "완봉승": int(((g.ra == 0) & (g.W == 1)).sum()),
            "영봉패": int(((g.rs == 0) & (g.L == 1)).sum()),
            "두자릿수득점": int((g.rs >= 10).sum()),
            "득점중앙값": int(g.rs.median()),
        })
    return pd.DataFrame(rows).sort_values(["시즌", "평균득점"],
                                          ascending=[True, False]).reset_index(drop=True)


# ------------------------------------------------------------------ 일괄 실행
def run_all(d, base_dir=".", verbose=True):
    """전부 계산해서 CSV 저장."""
    os.makedirs(base_dir, exist_ok=True)
    games = game_table(d)
    out = {"games": games}

    if verbose:
        print(f"경기 {len(games):,}  시즌 {sorted(games.season.unique())}")
        chk = games.groupby("season").size()
        print(chk.to_string())

    jobs = [("순위표", standings(games), "팀_순위표.csv"),
            ("홈원정", home_away(games), "팀_홈원정.csv"),
            ("월별", monthly(games), "팀_월별.csv"),
            ("접전", close_games(games), "팀_접전.csv"),
            ("득점분포", scoring(games), "팀_득점분포.csv")]

    for label, tab, fname in jobs:
        if not len(tab):
            continue
        tab.to_csv(os.path.join(base_dir, fname), index=False, encoding="utf-8-sig")
        out[label] = tab
        if verbose:
            print(f"\n{'=' * 60}\n{label}  →  {fname}\n{'=' * 60}")
            print(tab.head(12).to_string(index=False))

    h2h = head_to_head(games)
    out["상대전적"] = h2h
    for s, M in h2h.items():
        M.to_csv(os.path.join(base_dir, f"팀_상대전적_{s}.csv"), encoding="utf-8-sig")
        if verbose:
            print(f"\n{'=' * 60}\n{s} 상대전적  →  팀_상대전적_{s}.csv\n{'=' * 60}")
            print(M.to_string())

    games.to_csv(os.path.join(base_dir, "경기목록.csv"),
                 index=False, encoding="utf-8-sig")
    return out

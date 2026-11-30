"""
결승타 다시 정의 — 리드 타점 · 동점 타점 (9번 노트북 11부 · 11번 노트북 11부 · 2026-10-20 사용자)
====================================================================================
공식 결승타는 '이긴 팀이 끝까지 지킨 리드를 만든 득점'의 타점 하나뿐이라
  · 한 경기에 한 명만 받고(1:0 → 1:2 역전 → 3:2 재역전 → 3:4 끝내기면 끝내기 타자만),
  · 진 경기에서 리드를 만든 타점은 뒤에 뒤집히면 사라집니다(사용자 예: 2023 한국시리즈 3차전 박병호 홈런 → 오지환 역전 3점 홈런).
그래서 **리드를 만든 타점은 모두** 셉니다(진 경기 포함). 위 예면 1:0 · 1:2 · 3:2 · 3:4 를 만든 타자 네 명 모두 1개.

    import _3_decisive as DC
    ev = DC.lead_events(pa)                       # 타석마다 리드 · 동점 타점
    tab, ev = DC.table(pa, team=None, labels=None)  # 선수마다

규칙 (사용자 10-20)
  · 리드 타점 = 타석 전 동점이거나 뒤지던 팀이 그 타석에서 앞서고, 앞서게 만든 득점이 타점일 때 = 1.
  · 동점 타점 = 타석 전 뒤지던 팀이 그 타석에서 동점이 되고(앞서지는 않음), 동점 득점이 타점일 때 = 0.5.
    한 타석에 동점을 지나 리드까지 가면 리드 타점 1 만(1.5 아님).
  · 타점이 아닌 득점(폭투 · 포일 · 보크 · 실책 · 병살타 등)으로 리드 · 동점이 되면 아무도 받지 않음.
    한 타석에 타점 득점과 아닌 득점이 섞이면 **타점 득점이 먼저 들어왔다고 봄**(근사 — 순서 정보 없음).
  · 타석 밖(타석 결과 없는 블록)에서 난 득점은 대상 아님.
  · 공식 결승타(도출) = 이긴 팀이 마지막으로 리드를 잡은 타석(그 뒤 끝까지 지킴)에서, 앞서게 만든 득점까지 타점이 닿으면 그 타자 — 비교용.
    (11-27 고침 — 예전 '진 팀 최종 득점 L → 이긴 팀 (L + 1)번째 득점 타석' 은 공식 리뷰 '결승타' 줄과 2022 ~ 26 3,600경기 중 2,115경기만 같았음.
     지금 정의는 3,573경기. 남는 27경기는 대부분 한 타석에 타점 득점과 아닌 득점이 섞인 경우 — 위 '타점 득점이 먼저' 근사 때문.)
  · 무승부 경기도 포함(리드 · 동점 타점은 승패와 무관).
⚠️ 개수는 기회의 함수입니다 — 팀이 동점 · 뒤진 상황에 자주 놓이거나 주자가 자주 깔리는 타순일수록 많아집니다.
결승타 확률 (사용자 10-20 09:43 — 단타 기준)
  · 기회 = 단타 하나로 동점 이상이 되는 타석(단타는 보통 2 · 3루 주자만 불러들임 — 득점권 주자 수 r 로 봄):
    뒤진 점수 d 가 d + 1 ≤ r(단타면 리드) = 1, d = r ≥ 1(단타면 동점까지) = 0.5, 그 밖 0 — 기회 점수. 주자는 타석 결과가 난 시점의 루상.
  · 분자 = 기회 타석에서 낸 결승타 점수, 그 타석의 기회 점수를 넘지 않게(예: 동점 기회에서 홈런으로 리드 = 0.5).
    기회 밖에서 난 결승타(주자 없을 때 동점 홈런, 1루 주자를 불러들인 2루타 등)는 개수에는 남고 확률에는 안 들어감.
  · 결승타 확률 = 분자 ÷ 기회 점수 — 있는 그대로의 기록(오차 · 수축 없음, 사용자 10-20).
"""

import numpy as np
import pandas as pd

import _4_adjusted as AD

_NUM = ("pa_no", "away_score", "home_score", "final_away_score", "final_home_score", "runs_scored_on_pa", "rbi")


def _prep(pa):
    p = pa.copy()
    for c in _NUM:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.sort_values(["game_id", "pa_no"]).reset_index(drop=True)
    # 11-27 — 경기 첫 타석(1회초)의 타석 전 점수는 늘 0:0. 경기 첫 공이 홈런이면 원본 첫 줄 점수가 이미 1:0 으로 적혀 있어
    #   그 홈런의 리드 타점 · 결승타가 빠졌음(2022 ~ 26 6경기 — 2022-07-06 황성빈 · 2024-03-24 정수빈 등).
    first = (~p.game_id.duplicated()).values & (pd.to_numeric(p.inning, errors="coerce") == 1).values & p.half.astype(str).eq("T").values
    p.loc[first, ["away_score", "home_score"]] = 0
    home = p.bat_team.eq(p.home_team).values
    p["내 점수"] = np.where(home, p.home_score, p.away_score)
    p["상대 점수"] = np.where(home, p.away_score, p.home_score)
    return p


def lead_events(pa):
    """타석마다 리드 타점(1) · 동점 타점(0.5). pa = `_3_kbo_offense.pa_table(d)`."""
    p = _prep(pa)
    b, o = p["내 점수"].values, p["상대 점수"].values
    runs = p.runs_scored_on_pa.fillna(0).values
    rbi = p.rbi.fillna(0).values
    a = b + runs                                          # 타석 뒤 내 점수
    lead = (b <= o) & (a > o) & (b + rbi >= o + 1)         # 앞서게 만든 (o + 1)번째 득점까지 타점이 닿음
    tie = (b < o) & (a == o) & (b + rbi >= o)              # 동점에서 멈춤, 동점 득점까지 타점
    lost = ((b <= o) & (a > o) & ~lead) | ((b < o) & (a == o) & ~tie)
    d = o - b
    r = sum((pd.to_numeric(p[c], errors="coerce").fillna(0).values > 0).astype(int) for c in ("on_2b", "on_3b"))   # 득점권 주자
    p["기회 점수"] = np.where((d >= 0) & (d + 1 <= r), 1.0, np.where((d >= 1) & (d == r), 0.5, 0.0))
    p["리드 타점"] = lead.astype(int)
    p["동점 타점"] = tie.astype(int)
    p["확률 분자"] = np.minimum(p["리드 타점"] + 0.5 * p["동점 타점"], p["기회 점수"])
    p["타점 아닌 리드 · 동점"] = lost.astype(int)
    return p


def gwrbi(pa):
    """경기마다 공식 결승타(도출) — 이긴 팀이 마지막으로 리드를 잡은 타석(11-27, 머리말)."""
    p = _prep(pa)
    rows = []
    for gid, g in p.groupby("game_id", sort=False):
        fa, fh = g.final_away_score.iloc[0], g.final_home_score.iloc[0]
        if pd.isna(fa) or pd.isna(fh) or fa == fh:
            continue
        side = g.home_team.iloc[0] if fh > fa else g.away_team.iloc[0]
        w = g[g.bat_team == side]
        bf = w["내 점수"].values; ob = w["상대 점수"].values; af = bf + w.runs_scored_on_pa.fillna(0).values
        hit = np.where((bf <= ob) & (af > ob))[0]            # 이긴 팀이 리드를 잡은 타석들 — 마지막 것이 끝까지 지킨 리드
        row = {"game_id": gid, "이긴 팀": side, "결승점 타석": np.nan, "결승타 타자": None, "결승타 코드": None}
        if len(hit):
            r = w.iloc[hit[-1]]
            row["결승점 타석"] = r.pa_no
            if r["내 점수"] + (r.rbi if pd.notna(r.rbi) else 0) >= r["상대 점수"] + 1:
                row["결승타 타자"] = r.batter_name; row["결승타 코드"] = r.batter_code
        rows.append(row)
    return pd.DataFrame(rows)


def table(pa, team=None, labels=None, min_opp=50):
    """선수마다: 결승타 점수(리드 + 0.5 × 동점) · 리드 타점 · 동점 타점 · 그중 진 · 무승부 경기 리드 타점 · 공식 결승타(도출)."""
    import _1_namecheck as _nc
    ev = lead_events(pa)
    ev["code"] = _nc.code_str(ev.batter_code).values
    fa, fh = ev.final_away_score, ev.final_home_score
    win_side = np.where(fh > fa, ev.home_team, np.where(fa > fh, ev.away_team, "무승부"))
    ev["결과"] = np.where(win_side == "무승부", "무", np.where(win_side == ev.bat_team, "승", "패"))
    gw = gwrbi(pa).dropna(subset=["결승타 타자"])
    gw["code"] = _nc.code_str(gw["결승타 코드"]).values
    k = ["code", "bat_team"]
    ev["점수"] = ev["리드 타점"] + 0.5 * ev["동점 타점"]
    g = ev.groupby(k).agg(**{"리드 타점": ("리드 타점", "sum"), "동점 타점": ("동점 타점", "sum"), "기회 점수": ("기회 점수", "sum"),
                             "기회 안 결승타": ("확률 분자", "sum"),
                             "기회 타석": ("기회 점수", lambda x: int((x > 0).sum()))})
    g["진 경기 리드 타점"] = ev[ev.결과 != "승"].groupby(k)["리드 타점"].sum()
    off = gw.groupby(["code", "이긴 팀"]).size(); off.index = off.index.set_names(k)
    g["공식 결승타(도출)"] = off
    g = g.fillna(0).astype({"리드 타점": int, "동점 타점": int, "진 경기 리드 타점": int, "공식 결승타(도출)": int})
    g["결승타 점수"] = g["리드 타점"] + 0.5 * g["동점 타점"]
    g["결승타 확률"] = g["기회 안 결승타"] / g["기회 점수"].replace(0, np.nan)
    g = g[(g["결승타 점수"] > 0) | (g["공식 결승타(도출)"] > 0) | (g["기회 점수"] > 0)].reset_index()
    names = dict(zip(ev.code, ev.batter_name)); names.update(labels or {})
    g["타자"] = g.code.map(names)
    g = g.rename(columns={"bat_team": "팀"})
    if team:
        g = g[g.팀 == team]
    g["순위 대상"] = g["기회 점수"] >= min_opp
    g["결승타 확률"] = AD.kbo_rate(g["결승타 확률"])          # 11-27 — 율 반올림은 kbo_rate 하나로(9.21[주], 5 는 올림)
    g = g[["타자", "팀", "결승타 점수", "리드 타점", "동점 타점", "진 경기 리드 타점", "공식 결승타(도출)", "기회 타석", "기회 점수", "기회 안 결승타", "결승타 확률", "순위 대상", "code"]]
    return g.sort_values(["결승타 점수", "리드 타점"], ascending=False).reset_index(drop=True), ev

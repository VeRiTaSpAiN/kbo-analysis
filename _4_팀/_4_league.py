"""
_4_league — 3 · 7번을 10개 구단 · 하루 5경기 전부로 (2026-10-24 사용자: "적을 알고 나를 알아야 이길 수 있어")
=====================================================================================================
3번(2026 복기) · 7번(2027 시즌 매일 실행을 위해 설계 — 지금은 2026 자료로 리허설)은 `_4_season_sim.Season` 이 `MY_TEAM` 경기만 잡아 LG 경기만 계산했습니다. 이 모듈은
**기존 모듈을 고치지 않고**(저장 키 판 번호 그대로 — LG 144경기 저장 결과 · 4 · 5 · 6 · 8번 재계산 없음) 경기 단위로 전 구단을
다룹니다. 경기 하나를 굴리면 양 팀 결과가 다 나오므로 하루 5경기 = 10팀이 한 번에 나옵니다.

목적(사용자 10-24): 전 구단 매 경기를 쌓아 → LG 경기 전 상대 예상 라인업 · 상대 선발 상대 LG 예상 득점 → 예상 득점이 기준보다
낮으면 최적 라인업 · 타자별 공략을 자세히. 기준 ① = LG 경기 평균 예상 득점, ② = 계산된 전 경기(전 구단) 평균 예상 득점 — 둘 다 보여 줌.

쓰는 법
  with_games(SEA, game_list(PA, SEASON, TEAMS))   → 경기 목록만 바꾼 Season(얕은 복사). `PP.review_season(SEA_ALL, …)` 에 그대로.
  games_of(RES_ALL, "LG")                          → LG 경기만(예전 RES 와 같음 — 아래 LG 전용 셀은 그대로 돎)
  team_summary(g, mode, team, my)                  → 저장된 요약(my 기준)을 그 팀 기준으로. 저장 값은 my 가 그 경기에 없으면 **원정** 기준
                                                     (`SS._pack`: my_home = (홈 == my) 가 False → summary(r, False) = 원정 쪽) — 그래서 저장 형식을
                                                     바꾸지 않고도 양 팀 요약을 되살릴 수 있음(승 ↔ 패 · 득점 ↔ 실점 맞바꿈, 무승부는 그대로).
  score_rows_all · team_table · baseline · flag_games · lineup_match  → 3번 7부 (2) · 7번 8부
  norm_week · week_games · log_rows · save_log · score_log           → 7번 5 · 6 · 7부(날짜별 (원정, 홈) 5경기)
  lineup_vectors · importance · starter_table                         → 7번 6부 ① 양 팀 최적 라인업 · 빠지면 손해인 타자 · 선발 상대 타자별 기대 결과

통계적으로 짚을 점
  - 팀별 채점 표의 1 ~ 2 %p 승률 차이 · 0.1점 득점 차이는 구분 안 됨(한 팀 144경기 득점 SD 약 3.4 → 평균의 SE 약 0.28점).
  - '빠지면 손해' 는 마르코프 9이닝 기대득점(리그 진루 전이 · 개인 주루 없음)의 차이 — 대체 선수가 누구냐에 크게 달림. 순위로만 읽음.
  - 기준 ① · ② 는 '예상' 득점의 평균(실제 득점이 아님) — 엔진이 그 선발에게 평소보다 못 친다고 보는지를 가름.
"""

import copy
import os
import time

import numpy as np
import pandas as pd

import _4_live as LV
import _4_season_lineup as SL
import _4_season_sim as SS
import _4_ver as VER                # 10-28 — 저장 열쇠 판 번호(`season_replay` · 3번 7부 (2) 라인업 일치)

ALL_TEAMS = ["KIA", "KT", "LG", "NC", "SSG", "두산", "롯데", "삼성", "한화", "히어로즈"]
MODES = {"bullpen": "경기 전 · 불펜 반영", "starter": "경기 전 · 선발만", "actual": "복기(진단)"}


# ============================================================ 1. 경기 목록 · Season
def teams_of(TEAMS, my=None):
    """설정 TEAMS → 팀 목록. "전체" · None · [] = 10개 구단. my 를 주면 빠져 있어도 넣음."""
    if TEAMS is None or (isinstance(TEAMS, str) and TEAMS in ("전체", "all", "ALL")) or (isinstance(TEAMS, (list, tuple)) and not TEAMS):
        out = list(ALL_TEAMS)
    else:
        out = [TEAMS] if isinstance(TEAMS, str) else list(TEAMS)
    if my and my not in out:
        out.append(my)
    return out


def game_list(pa, season, teams=None):
    """그 시즌 경기 목록(`SS.game_list` 와 같은 열) — teams 가 10팀 전부면 모든 경기, 아니면 그 팀들이 나오는 경기."""
    teams = teams_of(teams)
    g = pa[pa.season == season]
    if set(teams) < set(ALL_TEAMS):
        g = g[g.home_team.isin(teams) | g.away_team.isin(teams)]
    return (g.drop_duplicates("game_id")[["game_id", "game_date", "away_team", "home_team", "stadium",
                                          "final_away_score", "final_home_score"]]
            .sort_values(["game_date", "game_id"]).reset_index(drop=True))


def with_games(SEA, games):
    """경기 목록만 바꾼 Season(얕은 복사 — 재료 · 설정 · extra 는 같은 것을 가리킴 → 저장 키(cfg)가 같아 LG 경기 저장 결과를 그대로 읽음)."""
    S2 = copy.copy(SEA)
    S2.games = games.reset_index(drop=True)
    return S2


def for_team(SEA, team, games=None):
    """그 팀을 MY_TEAM 으로 하는 Season(얕은 복사 — cfg 만 바꿈, 재료 · 명단은 같은 것). 3번 10부 라인업 비교를 팀마다 돌릴 때(10-25).
    저장 키에 cfg 가 들어가므로 팀마다 키가 다름 — 같은 경기 파일 이름이 겹치지 않게 폴더를 팀마다 따로 줄 것."""
    S2 = copy.copy(SEA)
    S2.cfg = dict(SEA.cfg, MY_TEAM=team)
    S2.games = (games if games is not None else SS.game_list(SEA.pa, SEA.season, team)).reset_index(drop=True)
    return S2


def games_of(res, team):
    return [g for g in res if team in (g["원정"], g["홈"])]


def base_of(pa, season):
    """7번 예측 기록의 '기준' — 수집된 그 시즌 마지막 경기 날짜와 경기 수. 없으면 '시즌시작'."""
    x = pa[pa.season == season].drop_duplicates("game_id")
    if not len(x):
        return "시즌시작"
    return f"{x.game_date.max()}({len(x)}경기)"


# ============================================================ 2. 저장된 경기 결과를 팀 기준으로
def _ref_team(g, my):
    return my if my in (g["원정"], g["홈"]) else g["원정"]


def team_summary(g, mode, team, my):
    """경기 g 의 mode 요약을 team 기준으로. 저장 요약은 `_ref_team` 기준(my, 없으면 원정)."""
    s = g[mode]["요약"]
    if team == _ref_team(g, my):
        return dict(s)
    return {"예상득점": s["예상실점"], "예상실점": s["예상득점"], "승": s["패"], "무": s["무"], "패": s["승"], "승_SE": s.get("승_SE", np.nan)}


def game_table_all(res, my=None):
    """경기마다 한 줄 — 원정 : 홈 예상 득점과 홈 승률(세 방식), 실제."""
    rows = []
    for g in res:
        r = {"날짜": g["날짜"], "원정": g["원정"], "홈": g["홈"], "구장": g.get("구장", ""), "실제(원정:홈)": f"{g['실제_원정']}:{g['실제_홈']}"}
        for mode, lab in (("bullpen", "경기전"), ("starter", "선발만"), ("actual", "복기")):
            if mode not in g:
                continue
            h = team_summary(g, mode, g["홈"], my)
            r[f"{lab} 원정"] = round(h["예상실점"], 3); r[f"{lab} 홈"] = round(h["예상득점"], 3)
            r[f"{lab} 홈승%"] = round(h["승"] / max(h["승"] + h["패"], 1e-9) * 100, 2)
        r["메모"] = " · ".join(g.get("메모", []))[:120]
        rows.append(r)
    return pd.DataFrame(rows)


def score_rows_all(res, my=None, teams=None):
    """`SS.score_rows` 를 양 팀 · 모든 경기로 — 한 줄 = 경기 · 팀 · 방식."""
    rows = []
    for g in res:
        for team in (g["원정"], g["홈"]):
            if teams and team not in teams:
                continue
            home = g["홈"] == team
            opp = g["원정"] if home else g["홈"]
            ar, ao = (g["실제_홈"], g["실제_원정"]) if home else (g["실제_원정"], g["실제_홈"])
            for mode in ("bullpen", "starter", "actual"):
                if mode not in g:
                    continue
                s = team_summary(g, mode, team, my)
                dm = g[mode]["분포"]["홈" if home else "원정"]; do = g[mode]["분포"]["원정" if home else "홈"]
                n = len(dm)
                lp = -np.log(dm[min(ar, n - 1)] + 1e-3) - np.log(do[min(ao, n - 1)] + 1e-3)
                win = 1.0 if ar > ao else (0.0 if ar < ao else np.nan)
                pw = s["승"] / max(s["승"] + s["패"], 1e-9)
                rows.append({"game_id": g["game_id"], "날짜": g["날짜"], "팀": team, "상대": opp, "홈": "홈" if home else "원정", "방식": mode,
                             "예상득점": s["예상득점"], "예상실점": s["예상실점"], "실제득점": ar, "실제실점": ao, "승확률": pw, "승": win,
                             "브라이어": (pw - win) ** 2 if win == win else np.nan, "로그점수": lp})
    return pd.DataFrame(rows)


def team_table(SC, mode="bullpen"):
    """팀마다 — 경기 수 · 예상 · 실제 득점 · 실점 · 치우침 · 브라이어 · 로그점수 · 승패 맞춘 비율(승확률 0.5 기준, 무승부 뺌)."""
    x = SC[SC.방식 == mode].copy()
    x["맞춤"] = np.where(x.승.isna(), np.nan, ((x.승확률 > 0.5).astype(float) == x.승).astype(float))
    t = x.groupby("팀").agg(경기=("game_id", "size"), 예상득점=("예상득점", "mean"), 실제득점=("실제득점", "mean"),
                           예상실점=("예상실점", "mean"), 실제실점=("실제실점", "mean"), 브라이어=("브라이어", "mean"),
                           로그점수=("로그점수", "mean"), 승패맞춤=("맞춤", "mean"))
    t["득점 치우침(공식 실제 대비)"] = t.예상득점 - t.실제득점      # 11-19 — 칸 이름만: 실제 = 공식 득점(실책 · 폭투 등으로 난 점수 포함). 엔진 기준 득점 대비는 3번 8부 (2) ① · 7번 9부 ①
    t["실점 치우침(공식 실제 대비)"] = t.예상실점 - t.실제실점
    t.loc["전체"] = x.agg({"game_id": "size", "예상득점": "mean", "실제득점": "mean", "예상실점": "mean", "실제실점": "mean",
                          "브라이어": "mean", "로그점수": "mean", "맞춤": "mean"}).values.tolist() + \
        [x.예상득점.mean() - x.실제득점.mean(), x.예상실점.mean() - x.실제실점.mean()]
    t["경기"] = t.경기.astype(int)
    return t


MARKS = ("①", "②", "③")


def baseline(SC, my, mode="bullpen"):
    """기준 득점 세 가지(사용자 10-24 밤) — 팀-경기 평균 '예상' 득점(경기 전 · 불펜 반영):
    ① my 경기 ② my 를 뺀 9개 구단 ③ 10개 구단 전부. 반환 DataFrame(기준 · 값 · 팀-경기 · 실제 득점 평균). 구단별 평균은 `team_table`."""
    x = SC[SC.방식 == mode]
    a, o = x[x.팀 == my], x[x.팀 != my]
    rows = []
    for mk, lab, y in ((MARKS[0], f"{my} 경기 평균 예상 득점", a), (MARKS[1], f"{my} 제외 9개 구단 평균 예상 득점", o), (MARKS[2], "10개 구단 평균 예상 득점", x)):
        rows.append({"기준": f"{mk} {lab}", "값": y.예상득점.mean(), "팀-경기": len(y), "실제 득점 평균": y.실제득점.mean()})
    return pd.DataFrame(rows)


def baseline_all(SC, my=None, mode="bullpen"):
    """기준 득점을 모든 구단마다(10-25 사용자 "제외 9구단은 나머지 구단도 다") — 줄 = 팀(① 그 팀 경기) · '팀 제외 9구단'(②) · '10구단'(③),
    열 = 팀-경기 · 평균 예상 득점 · 실제 득점 평균 · 예상 실점 · 실제 실점. my 를 주면 그 팀이 맨 위."""
    x = SC[SC.방식 == mode]
    teams = sorted(x.팀.unique())
    if my in teams:
        teams = [my] + [t for t in teams if t != my]
    rows = []
    def add(name, mk, y):
        rows.append({"기준": name, "표시": mk, "팀-경기": len(y), "평균 예상 득점": y.예상득점.mean(), "실제 득점 평균": y.실제득점.mean(),
                     "평균 예상 실점": y.예상실점.mean(), "실제 실점 평균": y.실제실점.mean()})
    for t in teams:
        add(t, MARKS[0], x[x.팀 == t])
    for t in teams:
        add(f"{t} 제외 {len(teams) - 1}구단", MARKS[1], x[x.팀 != t])
    add(f"{len(teams)}구단", MARKS[2], x)
    out = pd.DataFrame(rows).set_index("기준")
    out["팀-경기"] = out["팀-경기"].astype(int)
    return out


def flag_games(res, SC, SEA, my, BASE, mode="bullpen"):
    """my 경기마다 — 상대 선발(그 경기 실제 선발 = 경기 전 예상에 쓴 선발), 예상 득점, 기준마다 아래인지 · 차. 열 '① 아래' · '① 차' …(기준 표 줄 수만큼)."""
    bs = [(str(r["기준"]).split()[0], float(r["값"])) for _, r in BASE.iterrows()]
    x = SC[(SC.방식 == mode) & (SC.팀 == my)].set_index("game_id")
    rows = []
    for g in res:
        if g["game_id"] not in x.index:
            continue
        r = x.loc[g["game_id"]]
        opp = r["상대"]
        _, sp, _ = SS.actual_side(SEA.pa, g["game_id"], opp)
        row = {"날짜": g["날짜"], "상대": opp, "홈": r["홈"], "상대 선발": SEA.names.get(sp, sp), "예상득점": round(r["예상득점"], 3), "실제득점": int(r["실제득점"])}
        for mk, b in bs:
            row[f"{mk} 아래"] = bool(r["예상득점"] < b)
        for mk, b in bs:
            row[f"{mk} 차"] = round(r["예상득점"] - b, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def flag_summary(FLAG, by="상대 선발", top=15):
    """기준 미달 경기 표 → 상대 선발별(경기 · 예상 · 실제 득점 · 기준마다 아래 경기 수), 첫 기준 아래 많은 순."""
    cols = [c for c in FLAG.columns if c.endswith(" 아래")]
    agg = {"경기": ("날짜", "size"), "예상득점": ("예상득점", "mean"), "실제득점": ("실제득점", "mean")}
    agg.update({f"기준{i + 1}아래": (c, "sum") for i, c in enumerate(cols)})
    t = FLAG.groupby(by).agg(**agg)
    return t.sort_values([f"기준1아래", "경기"], ascending=False).head(top)


def flag_counts(FLAG):
    cols = [c for c in FLAG.columns if c.endswith(" 아래")]
    return " · ".join(f"{c.split()[0]} 아래 {int(FLAG[c].sum())}경기" for c in cols)


def lineup_match(pa, season, prior, teams=None):
    """예상 라인업(7번 규칙 — 그 시즌 직전 경기 실제 라인업, 첫 경기는 전년도 자리별 최다)이 실제 선발 라인업과 얼마나 맞았나 — 팀마다.
    7번 `LV.predict_lineup` 과 다른 점: 그날 명단 밖 선수를 바꾸는 단계 없음(명단 없이 순수 '직전 경기' 규칙만). 반환 (팀 표, 경기별 표)."""
    rows = []
    for t in teams_of(teams):
        G = SS.game_list(pa, season, t)
        prev = None
        for g in G.itertuples(index=False):
            act = SS.actual_side(pa, g.game_id, t)[0]
            pred = prev if prev is not None else LV.slot_most(pa, t, prior)
            pred = [c for c in pred if c is not None]
            rows.append({"팀": t, "날짜": g.game_date, "game_id": g.game_id, "방법": "직전 경기" if prev is not None else "전년도 자리별 최다",
                         "선수 일치": len(set(pred) & set(act)), "자리 일치": sum(int(p == a) for p, a in zip(pred, act)),
                         "완전 일치": int(list(pred) == list(act))})
            prev = act
    D = pd.DataFrame(rows)
    T = D.groupby("팀").agg(경기=("game_id", "size"), 선수일치=("선수 일치", "mean"), 자리일치=("자리 일치", "mean"), 완전일치비율=("완전 일치", "mean"))
    T.loc["전체"] = [len(D), D["선수 일치"].mean(), D["자리 일치"].mean(), D["완전 일치"].mean()]
    T["경기"] = T.경기.astype(int)
    return T, D


# ============================================================ 3. 7번 — 이번 주 전 경기(날짜별 (원정, 홈))
def norm_week(WEEK, my):
    """설정 WEEK → [(날짜 또는 표시, [(원정, 홈), …]), …] 날짜 순.
    새 형식 {날짜: [(원정, 홈), …]} · 옛 형식 [(상대, LG 홈이면 True), …](LG 경기만, 하루 한 경기로 셈) 둘 다 받음."""
    if not WEEK:
        return []
    if isinstance(WEEK, dict):
        return [(str(d), [tuple(x) for x in gs]) for d, gs in sorted(WEEK.items(), key=lambda kv: str(kv[0]))]
    out = []
    for i, (opp, home) in enumerate(WEEK):
        out.append((f"경기 {i + 1}", [(opp, my) if home else (my, opp)]))
    return out


def norm_lineup(LINEUP, days, my):
    """설정 LINEUP → {(원정, 홈): {팀: [이름 9]}}. 새 형식 {(원정, 홈): {팀: [9명]}} 그대로, 옛 형식 dict(LG=[9명], 상대=[9명]) 은 첫날 LG 경기에 붙임."""
    if not LINEUP or not days:
        return {}
    if all(isinstance(k, tuple) for k in LINEUP):
        return {tuple(k): {t: list(v) for t, v in d.items()} for k, d in LINEUP.items() if d}
    lg, opp = list(LINEUP.get(my, LINEUP.get("LG", [])) or []), list(LINEUP.get("상대", []) or [])
    if len(lg) != 9 or len(opp) != 9:
        return {}
    for away, home in days[0][1]:
        if my in (away, home):
            o = away if home == my else home
            return {(away, home): {my: lg, o: opp}}
    return {}


def lg_raw(raw, my):
    """전 경기 원자료 → 옛 LG 기록 형식(`_4_live.log_rows` 가 받는 모양) — 옛 기록 파일 · 9부 ① 엔진 기준 채점(`CK.log_base_scores`)을 그대로 쓰기 위해."""
    out = []
    for x in raw:
        if my not in (x["원정"], x["홈"]):
            continue
        home = x["홈"] == my
        out.append({"경기": len(out) + 1, "상대": x["원정"] if home else x["홈"], "홈": home,
                    "우리선발": x["홈선발"] if home else x["원정선발"], "상대선발": x["원정선발"] if home else x["홈선발"],
                    "LG라인업": x["홈라인업"] if home else x["원정라인업"], "상대라인업": x["원정라인업"] if home else x["홈라인업"],
                    "득점": x["홈득점"] if home else x["원정득점"], "실점": x["원정득점"] if home else x["홈득점"]})
    return out


def fix_sp(SP, days, temp, pa, seasons):
    """설정 SP {(원정, 홈) 또는 (날짜, 원정, 홈): (원정선발, 홈선발)} 의 이름을 코드로. 기록에 없는 새 선수는 temp(`_4_live_ind.Temp`)로 임시 선수.
    반환 {(날짜, 원정, 홈): (원정선발코드, 홈선발코드)} (모르면 None)."""
    out = {}
    for d, games in days:
        for away, home in games:
            v = SP.get((d, away, home)) or SP.get((away, home))
            if not v:
                continue
            codes = []
            for nm, t in zip(v, (away, home)):
                if not nm:
                    codes.append(None); continue
                if temp is not None:
                    nm = temp.fix(nm, t, "투수")
                codes.append(LV.find_code(nm, pa, seasons, t, "투수")[0])
            out[(d, away, home)] = tuple(codes)
    return out


def week_games(SEA, S, RR, ent, days, sp_codes, n, X=None, pick=None, date=None, temp=None, given_rot=None, log=print,
               n_workers=1, per_worker_gb=0.5, par_log=print):
    """이번 주 전 경기 — days = `norm_week` 결과, sp_codes = `fix_sp` 결과(없는 경기는 로테이션).
    선발은 팀마다 로테이션을 이어서, 라인업은 직전 경기(없으면 전년도 자리별 최다 — `LV.predict_lineup`).
    10-27 사전점검 E-9 — '기록 없는 선발 경기는 뺌(10-15)' 규칙은 지움: 올해 기록이 없는 선발도 집단 출발(`PIT_FIRST_START` · 새 외국인 묶음)로 확률을 받음
    (노트북이 선발 후보를 `SEA.extra` 에 넣어 둠). 선발 이름을 찾지 못했거나 확률이 없는 경우만 이유를 적고 넘김.
    11-19 사용자 「지금 같이」 — n_workers 가 1 이 아니면(None = 자동) 경기들을 한꺼번에 동시에 굴림(`_4_lineup_tier.play_jobs` — 7번 6 · 7부와 같은 길).
    경기마다 seed(날짜 순번 × 10 + 경기 순번) · 재료 · 피로 여부가 하나씩 굴릴 때와 같아 결과도 같음. 1 = 예전처럼 하나씩. per_worker_gb = 자식 하나당 메모리(약).
    반환 (경기 표, {팀: {"타자": df, "주루": df, "투수": df}}, 팀 주간 표, 원자료(기록용))."""
    import _4_live_ind as LVX
    pa, ss = SEA.pa, [SEA.season, SEA.prior_season]
    given_rot = given_rot or {}
    teams = sorted({t for _, gs in days for g in gs for t in g})
    rot = {t: LV.rotation(pa, t, ss, allowed=ent.get(t, {}).get("투수") or None, given=given_rot.get(t), ent=ent, temp=temp) for t in teams}
    used = {t: 0 for t in teams}
    nm = SEA.names
    rows, raw = [], []
    acc = {t: {"타자": {}, "주루": {}, "투수": {}} for t in teams}

    def nxt(t):
        r_ = rot.get(t) or [None]
        c = r_[used[t] % len(r_)]; used[t] += 1
        return c

    plan = []                                            # 11-19 — 경기 계획을 먼저(선발 로테이션 · 예상 라인업 · 구장 — 앞 경기 결과를 쓰지 않음)
    for di, (d, games) in enumerate(days):
        for gi, (away, home) in enumerate(games):
            asp, hsp = nxt(away), nxt(home)
            given = sp_codes.get((d, away, home)) if sp_codes else None
            if given:
                asp = given[0] or asp; hsp = given[1] or hsp
            no_rec = [("선발 못 정함" if c is None else f"{nm.get(c, c)} 확률 없음") for c in (asp, hsp) if c is None or c not in S["V"]["pit"]]
            if no_rec:
                plan.append((di, gi, d, away, home, asp, hsp, no_rec, None, None, None, None, None))
                continue
            alu, how_a = LV.predict_lineup(pa, away, SEA.season, SEA.prior_season, ent.get(away, {}).get("타자") or None)
            hlu, how_h = LV.predict_lineup(pa, home, SEA.season, SEA.prior_season, ent.get(home, {}).get("타자") or None)
            st = LVX.home_stadium(pa, home, ss) if X is not None else None
            plan.append((di, gi, d, away, home, asp, hsp, None, alu, how_a, hlu, how_h, st))
    pre = {}
    todo = [i for i, p in enumerate(plan) if p[7] is None]
    if n_workers != 1 and len(todo) > 1:                 # 한꺼번에 동시에 — 하나씩과 같은 seed · 피로 여부
        import _4_lineup_tier as TIER
        jobs = [dict(home=plan[i][4], away=plan[i][3], hlu=plan[i][10], alu=plan[i][8], hsp=plan[i][6], asp=plan[i][5], n=n, stadium=plan[i][12],
                     seed=plan[i][0] * 10 + plan[i][1], fatigue=(plan[i][0] == 0), full=True, tag=f"{plan[i][2]} {plan[i][3]} @ {plan[i][4]}") for i in todo]
        pre = dict(zip(todo, TIER.play_jobs(SEA, S, RR, ent, X, pick, date, jobs, n_workers=n_workers, per_worker_gb=per_worker_gb, log=par_log)))

    for i, (di, gi, d, away, home, asp, hsp, no_rec, alu, how_a, hlu, how_h, st) in enumerate(plan):
        if True:                                         # (아래 줄들의 들여쓰기를 11-19 전 그대로 두려고 — 표 만드는 줄은 안 바뀜)
            if no_rec:                                  # 10-27 E-9 — 빼는 규칙이 아니라 계산할 수 없는 경우(이름을 못 찾음 등)만
                rows.append({"날짜": d, "원정": away, "홈": home, "원정 선발": nm.get(asp, asp), "홈 선발": nm.get(hsp, hsp),
                             "원정 득점": "— 계산 못 함(" + ", ".join(map(str, no_rec)) + " — STARTERS · ROTATION 확인)", "홈 득점": "", "홈 승 %": np.nan, "라인업": ""})
                if log:
                    log(f"  {d} {away} @ {home} — 선발을 정하지 못해 넘김: " + ", ".join(map(str, no_rec)))
                continue
            if i in pre:
                r, a, h = pre.pop(i)
            else:
                r, a, h = LVX.play(SEA, S, RR, home, away, True, hlu, alu, hsp, asp, ent, n, seed=di * 10 + gi, X=X, stadium=st,
                                   pick=pick, date=date, fatigue=(di == 0))      # 둘째 날부터는 그날 피로를 모름
            w, l = (r["home"] > r["away"]).mean(), (r["home"] < r["away"]).mean()
            rows.append({"날짜": d, "원정": away, "홈": home, "원정 선발": nm.get(asp, asp), "홈 선발": nm.get(hsp, hsp),
                         "원정 득점": LV.dist_txt(r["away"]), "홈 득점": LV.dist_txt(r["home"]), "홈 승 %": round(w / max(w + l, 1e-9) * 100, 2),
                         "라인업": f"{away} {how_a} · {home} {how_h}"})
            raw.append({"날짜": d, "순번": gi + 1, "원정": away, "홈": home, "원정선발": asp, "홈선발": hsp, "원정라인업": alu, "홈라인업": hlu,
                        "원정득점": r["away"], "홈득점": r["home"], "방법": f"{how_a}|{how_h}", "_r": r})     # _r = 전체 결과(6부 ① 이 첫날 경기를 다시 굴리지 않고 재사용)
            team_of = {}
            for side in (a, h):
                for p in [side.starter] + list(side.pen):
                    team_of[p] = side.team
            for kk, side in (("away", a), ("home", h)):
                A = acc[side.team]
                for x in SS.bat_lines(r["bat"][kk], side.lineup, nm).to_dict("records"):
                    b = A["타자"].setdefault(x["code"], {"선수": x["선수"], "경기": 0, "타석": 0.0, "안타": 0.0, "홈런": 0.0, "볼넷·사구": 0.0, "삼진": 0.0})
                    b["경기"] += 1
                    for k in ("타석", "안타", "홈런", "볼넷·사구", "삼진"):
                        b[k] += x[k]
                for c, dd in r["run"].items():
                    if c in side.lineup:
                        z = A["주루"].setdefault(c, {"선수": nm.get(c, c), "도루 시도": 0.0, "도루 성공": 0.0, "득점": 0.0})
                        z["도루 시도"] += dd.get("sb_try", (0, 0))[1]; z["도루 성공"] += dd.get("sb_safe", (0, 0))[1]; z["득점"] += dd.get("득점", (0, 0))[1]
            for x in SS.pit_lines(r, nm, team_of).to_dict("records"):
                if x["팀"] not in acc:
                    continue
                z = acc[x["팀"]]["투수"].setdefault(x["code"], {"투수": x["투수"], "등판": 0.0, "이닝": 0.0, "실점": 0.0, "피안타": 0.0, "삼진": 0.0})
                z["등판"] += x["등판확률"]
                for k in ("이닝", "실점", "피안타", "삼진"):
                    z[k] += x[k]
            if log:
                log(f"  {d} {away} @ {home} · {nm.get(asp, asp)} vs {nm.get(hsp, hsp)} · 홈 승 {w / max(w + l, 1e-9) * 100:.2f} %")
    f = lambda dct, by: pd.DataFrame(dct.values()).sort_values(by, ascending=False) if dct else pd.DataFrame()
    players = {t: {"타자": f(A["타자"], "타석"), "주루": f(A["주루"], "도루 시도"), "투수": f(A["투수"], "이닝")} for t, A in acc.items()}
    return pd.DataFrame(rows), players, team_week(raw), raw


def reuse(raw, d, away, home, asp, hsp, alu, hlu):
    """5부 원자료에 같은 경기(날짜 · 짝 · 선발 · 라인업)가 있으면 그 결과(_r)를 돌려줌 — 6부 ① 이 다시 굴리지 않게. 없으면 None."""
    for x in raw or []:
        if (str(x["날짜"]) == str(d) and x["원정"] == away and x["홈"] == home and x["원정선발"] == asp and x["홈선발"] == hsp
                and list(x["원정라인업"]) == list(alu) and list(x["홈라인업"]) == list(hlu) and "_r" in x):
            return x["_r"]
    return None


def team_week(raw):
    """원자료 → 팀마다 이번 주 경기 수 · 기대 승(승률 합, 무승부 뺀 승률) · 기대 득점 · 기대 실점."""
    acc = {}
    for x in raw:
        A, H = np.asarray(x["원정득점"]), np.asarray(x["홈득점"])
        hw, hl = (H > A).mean(), (H < A).mean()
        pw = hw / max(hw + hl, 1e-9)
        for t, me, op, p in ((x["홈"], H, A, pw), (x["원정"], A, H, 1 - pw)):
            z = acc.setdefault(t, {"팀": t, "경기": 0, "기대 승": 0.0, "기대 득점": 0.0, "기대 실점": 0.0})
            z["경기"] += 1; z["기대 승"] += p; z["기대 득점"] += me.mean(); z["기대 실점"] += op.mean()
    if not acc:
        return pd.DataFrame()
    t = pd.DataFrame(acc.values()).sort_values("기대 승", ascending=False).reset_index(drop=True)
    t["경기당 득점"] = t["기대 득점"] / t.경기; t["경기당 실점"] = t["기대 실점"] / t.경기
    return t


# ============================================================ 4. 7번 — 예측 기록(전 경기) · 채점
def log_rows(base, stage, raw, n, notebook):
    """한 줄 = 경기 하나(양 팀 분포). 열쇠 = (날짜, 순번, 원정, 홈, 단계)."""
    t = time.strftime("%Y-%m-%d %H:%M", time.localtime())
    out, seen = [], {}
    for x in raw:
        A, H = np.asarray(x["원정득점"]), np.asarray(x["홈득점"])
        hw, hl = (H > A).mean(), (H < A).mean()
        kk = (str(x["날짜"]), x["원정"], x["홈"])
        seen[kk] = seen.get(kk, 0) + 1                      # 순번 = 같은 날 같은 짝(더블헤더)의 몇 번째 — 채점(`score_log`)이 이 뜻으로 읽음
        out.append({"저장시각": t, "노트북": notebook, "기준": base, "단계": stage, "날짜": x["날짜"], "순번": seen[kk],
                    "원정": x["원정"], "홈": x["홈"], "원정선발": x["원정선발"], "홈선발": x["홈선발"],
                    "원정라인업": " ".join(str(c) for c in x["원정라인업"]), "홈라인업": " ".join(str(c) for c in x["홈라인업"]),
                    "원정예상": round(float(A.mean()), 3), "홈예상": round(float(H.mean()), 3),
                    "홈승률": round(float(hw / max(hw + hl, 1e-9)), 4), "무승부": round(float((H == A).mean()), 4),
                    "원정분포": "|".join(str(int(v)) for v in np.bincount(A)), "홈분포": "|".join(str(int(v)) for v in np.bincount(H)),
                    "방법": x.get("방법", ""), "n": n})
    return out


def save_log(path, rows):
    """같은 (날짜, 순번, 원정, 홈, 단계)는 새것으로 바꿈."""
    new = pd.DataFrame(rows)
    if not len(new):
        return new
    kcols = ["날짜", "순번", "원정", "홈", "단계"]
    if os.path.exists(path):
        old = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        key = set(tuple(str(v) for v in r) for r in new[kcols].itertuples(index=False))
        old = old[[tuple(str(v) for v in r) not in key for r in old[kcols].itertuples(index=False)]]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")
    return new


def score_log(L, pa, season):
    """예측 기록 L 을 실제와 맞춤 — (날짜, 원정, 홈)이 같은 그 시즌 경기(같은 날 같은 짝이 둘이면 순번째). 한 줄 = 예측 · 팀.
    로그점수 = log P(실제 득점) + log P(실제 실점)(그 팀 기준), 브라이어 = (승률 − 승)²(무승부 뺌)."""
    g = pa[pa.season == season].drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    by = {}
    for r in g.itertuples(index=False):
        by.setdefault((str(r.game_date), r.away_team, r.home_team), []).append(r)
    cnt = lambda s: np.array([float(v) for v in str(s).split("|")])

    def lp(c, y):
        y = int(y)
        return float(np.log(max(c[y] / c.sum() if y < len(c) else 0.0, 1e-3)))
    rows = []
    for x in L.to_dict("records"):
        lst = by.get((str(x["날짜"])[:10], x["원정"], x["홈"]), [])
        j = int(float(x.get("순번", 1) or 1)) - 1
        if j >= len(lst):
            if not lst or j > 0:
                continue
        row = lst[min(j, len(lst) - 1)]
        A, H = int(row.final_away_score), int(row.final_home_score)
        ca, ch = cnt(x["원정분포"]), cnt(x["홈분포"])
        pwh = float(x["홈승률"])
        for team, opp, me, op, cm, co, pw, side in ((x["홈"], x["원정"], H, A, ch, ca, pwh, "홈"), (x["원정"], x["홈"], A, H, ca, ch, 1 - pwh, "원정")):
            win = 1.0 if me > op else (0.0 if me < op else np.nan)
            rows.append({"노트북": x["노트북"], "기준": x["기준"], "단계": x["단계"], "날짜": x["날짜"], "game_id": row.game_id, "팀": team, "상대": opp, "홈": side,
                         "예상득점": float(x["홈예상"] if side == "홈" else x["원정예상"]), "실제득점": me,
                         "예상실점": float(x["원정예상"] if side == "홈" else x["홈예상"]), "실제실점": op,
                         "승률": pw, "승": win, "브라이어": (pw - win) ** 2 if win == win else np.nan, "로그점수": lp(cm, me) + lp(co, op)})
    return pd.DataFrame(rows)


def score_table(SCL, by=("단계",)):
    t = SCL.groupby(list(by)).agg(팀경기=("로그점수", "size"), 예상득점=("예상득점", "mean"), 실제득점=("실제득점", "mean"),
                                 예상실점=("예상실점", "mean"), 실제실점=("실제실점", "mean"), 브라이어=("브라이어", "mean"), 로그점수=("로그점수", "mean"))
    return t


# ============================================================ 5. 7번 6부 ① — 양 팀 최적 라인업 재료 · 빠지면 손해인 타자 · 선발 상대 타자별
def lineup_vectors(SEA, S, cands, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, fatigue=True):
    """`_4_pen_pick.optimal_lineup` 과 같은 타자 벡터(그날 선발 + 상대 불펜 = 그날 명단 전원 · 타자 손별 확률 모형 무게). 반환 (벡터 {코드: v}, 상대 불펜)."""
    import _4_pen_pick as PP
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean()) if len(SEA.prior) else 0.57
    cands = [int(c) for c in cands if SS.has_rec(S, c, "b")]
    side = SS.Side(opp, [], opp_sp, [])
    inf = PP.pen_side(side, S, opp_roster_p, B, SEA.season, date=date, fatigue=fatigue)
    pw = PP.pen_weights(M, inf, side.pen, PP.hp_at(B, SEA.season, S), ctx) if side.pen else None
    return SL.batter_vectors(SEA, S, cands, opp_sp, side.pen, home, s_share, opp, pen_w=pw), side.pen


def optimal_from_vectors(SEA, S, LU, cands, vec, date, top_k=3, min_pos=5, min_share=0.10):
    """`_4_pen_pick.optimal_lineup` 의 고르기 부분만 — 타자 벡터를 바깥에서 받음(포스트시즌 불펜 등 다른 불펜 규칙에 쓰기 위해, 10-24).
    후보 중 수비 위치(주로 뛴 자리 · 지명타자 같은 기준)를 채우는 9명 조합을 간단 타순으로 걸러 상위 top_k 만 9! 전수(마르코프). 반환 dict 또는 None."""
    Mk = SL.markov_tables(SEA)
    mats = {int(c): SL.player_matrix(v, Mk) for c, v in vec.items()}
    cands = [int(c) for c in cands if int(c) in mats]
    el = LV.eligibility(LU, date, cands, min_pos, min_share)
    C = LV._combos(cands, el)
    if not C:
        return None
    quick = sorted(((SL.runs_of([mats[c] for c in sorted(k, key=lambda c: -vec[c][SL.OB].sum())]), k) for k in C), key=lambda t: -t[0])
    best = None
    for _, k in quick[:top_k]:
        nine = list(k)
        o, r = SL.best_order([mats[c] for c in nine])
        if best is None or r > best[1]:
            best = ([nine[i] for i in o], r, C[k])
    d = SL.run_dist([mats[c] for c in best[0]])
    return {"타순": best[0], "위치": {v: k for k, v in best[2].items()}, "기대득점": best[1], "분포": d, "조합수": len(C)}


# ============================================================ 5-1. 실점 평가 기준 — 5분위 · 구간 (10-25 사용자 "어떤 기준보다 실점이 적으면 잘 막은 것")
CONCEDE_BANDS = (0.15, 0.40, 0.63, 0.79, 0.90)   # 여섯 구간의 누적 몫 경계(10-25 Claude 가 2024 ~ 26 실점별 승률로 고름 — 아래 설명)
CONCEDE_LABELS = ("압도", "잘 막음", "기준", "못 막음", "많이 못 막음", "붕괴")
# 구간을 고른 근거(2024 ~ 2026 정규시즌 팀-경기 4,320, 실점별 승률): 0 ~ 1점 승률 94 ~ 100 % · 2 ~ 3점 68 ~ 82 % · 4 ~ 5점 45 ~ 55 %(50 % 를
# 가운데 둠, 중앙값이 여기) · 6 ~ 7점 24 ~ 32 % · 8 ~ 9점 12 ~ 18 % · 10점 이상 6 % 이하. 인접 구간끼리 승률이 10 %p 넘게 다르고(표준오차 약 2 %p)
# 구간마다 경기 몫이 7 % 이상이라 통계적으로 구분됨. 리그(10구단) 누적 몫으로는 13 · 39 · 61 · 78 · 89 % → 위 경계. 사용자 예시(기준 = 4점 하나,
# 못 막음 5 ~ 6)는 4점(승률 55 %) 과 5점(45 %)이 50 % 를 사이에 두고 대칭이라 둘을 '기준' 으로 묶고, 6점(32 %)은 5점보다 7점(24 %)에 가까워 '못 막음' 으로.
# 팀별 · 제외 9구단 기준에는 같은 누적 몫을 그 분포에 적용(정수 점수라 대략 분위, 구간은 1점 이상 · 중앙값은 '기준' 안).


def conceded_games(pa, season, teams=None):
    """팀-경기마다 실점(상대 최종 점수) — 열 팀 · game_id · 날짜 · 상대 · 실점 · 득점."""
    g = pa[pa.season == season].drop_duplicates("game_id")
    rows = []
    for r in g.itertuples(index=False):
        rows.append({"팀": r.home_team, "game_id": r.game_id, "날짜": r.game_date, "상대": r.away_team, "실점": int(r.final_away_score), "득점": int(r.final_home_score)})
        rows.append({"팀": r.away_team, "game_id": r.game_id, "날짜": r.game_date, "상대": r.home_team, "실점": int(r.final_home_score), "득점": int(r.final_away_score)})
    D = pd.DataFrame(rows)
    return D if teams is None else D[D.팀.isin(teams)]


def conceded_bins(x, bands=CONCEDE_BANDS):
    """실점 표본 → 여섯 구간 {라벨: (최소, 최대)} — 경계 = 정수 점수 중 누적 몫이 bands 의 값을 넘지 않는 가장 큰 점수(표본이 정수라 '대략 분위').
    구간은 1점 이상이 되게, 중앙값은 '기준' 안에 오게 맞춤. 반환 (구간, 점수마다 누적 %)."""
    x = np.asarray(x, dtype=int)
    c = np.bincount(x); cum = np.cumsum(c) / len(x)
    m = int(np.median(x))
    def upto(p):
        k = np.where(cum <= p)[0]
        return int(k.max()) if len(k) else -1
    b = [upto(p) for p in bands]
    for i in range(1, len(b)):                      # 구간마다 1점 이상
        b[i] = max(b[i], b[i - 1] + 1)
    b[1] = min(b[1], m - 1); b[2] = max(b[2], m)    # 중앙값은 세 번째 구간('기준') 안
    b[0] = min(b[0], b[1] - 1)
    for i in range(3, len(b)):
        b[i] = max(b[i], b[i - 1] + 1)
    lo = [0] + [v + 1 for v in b]
    hi = b + [None]
    bins = {lab: (lo[i], hi[i]) for i, lab in enumerate(CONCEDE_LABELS)}
    return bins, pd.Series(np.round(cum * 100, 2), index=range(len(cum)), name="누적 %")


def conceded_winrate(pa, seasons):
    """실점별 — 팀-경기 수 · 몫 · 누적 몫 · 승률(무승부 뺌), 여러 시즌 합(구간 근거 표). 14점 이상은 한 줄."""
    D = pd.concat([conceded_games(pa, s) for s in seasons], ignore_index=True)
    D["승"] = np.where(D.득점 == D.실점, np.nan, (D.득점 > D.실점).astype(float))
    D["실점묶음"] = np.where(D.실점 >= 14, 14, D.실점)
    t = D.groupby("실점묶음").agg(경기=("승", "size"), 승률=("승", "mean"))
    t["몫 %"] = (t.경기 / len(D) * 100).round(2); t["누적 %"] = t["몫 %"].cumsum().round(2); t["승률 %"] = (t.승률 * 100).round(2)
    t.index = [str(i) if i < 14 else "14+" for i in t.index]; t.index.name = "실점"
    return t[["경기", "몫 %", "누적 %", "승률 %"]]


def conceded_scale(pa, season, my, bands=CONCEDE_BANDS):
    """팀마다(+ my 제외 9구단 · 10구단) 실점 분포의 5분위(P20 · P40 · P60 · P80) · 평균 · 중앙값과 여섯 구간. 반환 (표, {기준 이름: (구간, 누적 %)})."""
    D = conceded_games(pa, season)
    teams = sorted(D.팀.unique())
    teams = [my] + [t for t in teams if t != my] if my in teams else teams
    bases = {t: D[D.팀 == t].실점.values for t in teams}
    for t in teams:                                                              # 10-25 사용자 — '제외 9구단' 은 모든 구단마다
        bases[f"{t} 제외 {len(teams) - 1}구단"] = D[D.팀 != t].실점.values
    bases[f"{len(teams)}구단"] = D.실점.values
    rows, detail = [], {}
    for name, x in bases.items():
        bins, cum = conceded_bins(x, bands)
        detail[name] = (bins, cum)
        r = {"분포": name, "경기": len(x), "평균": round(float(np.mean(x)), 3), "중앙값": int(np.median(x))}
        for p in (20, 40, 60, 80):
            r[f"P{p}"] = int(np.percentile(x, p))
        for lab, (lo, hi) in bins.items():
            r[lab] = f"{lo}" if hi == lo else (f"{lo}+" if hi is None else f"{lo}~{hi}")
        rows.append(r)
    return pd.DataFrame(rows).set_index("분포"), detail


def conceded_grade(runs, bins):
    """실점 하나 → 구간 라벨."""
    for lab, (lo, hi) in bins.items():
        if runs >= lo and (hi is None or runs <= hi):
            return lab
    return "?"


def conceded_check(pa, season, my, base_name=None, bands=CONCEDE_BANDS):
    """my 의 경기마다 실점을 세 기준(그 팀 · my 제외 · 전체)으로 평가 — 열 '평가(팀)' · '평가(9구단)' · '평가(10구단)'. 각 기준의 구간 분포도 같이."""
    D = conceded_games(pa, season)
    teams = sorted(D.팀.unique())
    G = D[D.팀 == my].copy()
    keys = {"팀": D[D.팀 == my].실점.values, f"{len(teams) - 1}구단": D[D.팀 != my].실점.values, f"{len(teams)}구단": D.실점.values}
    for k, x in keys.items():
        bins, _ = conceded_bins(x, bands)
        G[f"평가({k})"] = [conceded_grade(v, bins) for v in G.실점]
    return G.sort_values("날짜").reset_index(drop=True)


# ============================================================ 5-2. 3번 10부 (2) — 라인업 × 그 경기 성적 (10-25 사용자)
REPLAY_VER = "11-12 v5"       # v5: 타구 × 24상황(BALL24 — 똑같은 상황이면 실제 결과, 아니면 타구 × 상황 표) · v4: 타구 성질(BALL_DIR — 실제 판정 + 야수 · 방향 비율) · 저장 키 판(이 계산을 고치면 올림) — v2: 득점 분포(최빈값 · 중앙값용) 저장, v3: 다 쓴 뒤 타석은 확률(replay_cycle=False)


def actual_replay_sides(SEA, S, gid, home, away):
    """그 경기 실제 라인업 · 실제 투수 운용(`SS.postgame_side`)에 **양 팀 타자 전원의 그 경기 실제 타석 결과**를 replay 로 넣은 Side 둘.
    엔진 'actual' 모드는 replay 가 있는 타자의 타석을 실제 결과 차례대로 쓰고, 그 경기에 안 나온 선수는 확률대로. `replay_runs` 는 replay_cycle=False 로
    돌려 실제 결과를 다 쓴 뒤의 타석(타순을 바꿔 생긴 타석)은 그 선수의 전날까지 확률로(사용자 10-25 — 되돌려 쓰면 그날 운이 두 번 들어감).
    병살은 결과 종류가 아니라 땅볼 아웃 + 그 순간 주자 상태 · 개인 병살 비율로 엔진이 정함. 남는 흔들림은 주루 · 진루 · 병살 · 늘어난 타석의 확률뿐 —
    즉 '그 경기 타자 성적 · 투수 운용을 그대로 두고 타순 · 라인업만 바꾸면 몇 점' 을 재는 도구."""
    a2, _ = SS.postgame_side(SEA, S, gid, away)
    h2, _ = SS.postgame_side(SEA, S, gid, home)
    rp = SS.replay_lists(SEA.pa, gid, [int(c) for c in list(a2.lineup) + list(h2.lineup) if c is not None], [])
    if SEA.cfg.get("NO_K1B"):
        rp = SS.fold_k1b_list(rp)                # 11-10 — 낫아웃 출루는 시뮬에서 없음(삼진으로)
    pp = SS.replay_props(SEA.pa, gid, [int(c) for c in list(a2.lineup) + list(h2.lineup) if c is not None], [],
                         actual=bool(SEA.cfg.get("BALL24"))) if SEA.cfg.get("BALL_DIR") else {}      # 11-12 — BALL24: 실제 상황 · 결과도 같이(똑같은 상황이면 실제 결과)
    for sd in (a2, h2):
        sd.replay = {**rp, **sd.replay}          # 기록 없는 투수의 실제 결과(postgame_side)는 그대로(투수 replay 가 타자보다 우선)
        if pp:                                   # 11-10 — 그 타석 타구의 성질(병살 가능 · 진루 가능 — 복기도 변수 제거)
            sd.replay_prop = {**pp, **getattr(sd, "replay_prop", {})}
    return a2, h2


def replay_runs(SEA, row, team, lineups, RR, X, n, seed=0):
    """lineups = {라벨: 타순 9 코드} — 라벨마다 team 쪽 라인업만 바꿔 그 경기 실제 타자 성적 · 실제 투수 운용으로 n 번.
    반환 {라벨: {"득점": 평균, "실점": 평균, "득점 중앙값": …, "분포": n 경기의 득점 횟수(0, 1, 2 … 점)}}."""
    import _4_season_run as RS
    S = SEA.state(row.game_date)
    a2, h2 = actual_replay_sides(SEA, S, row.game_id, row.home_team, row.away_team)
    my_home = row.home_team == team
    out = {}
    for i, (lab, lu) in enumerate(lineups.items()):
        a, h = copy.copy(a2), copy.copy(h2)
        a.replay_cycle = h.replay_cycle = False      # 10-25 사용자 — 실제 결과를 다 쓴 뒤의 타석(타순을 바꿔 생긴 타석)은 되돌려 쓰지 않고 그 선수의 전날까지 확률로
        side = copy.copy(h if my_home else a)
        side.lineup = [int(c) for c in lu]
        if my_home:
            h = side
        else:
            a = side
        r = RS.run_game(RS.make_sim(SEA, S, seed + i, RR, X, row.stadium), a, h, "actual", n)
        mine, theirs = (r["home"], r["away"]) if my_home else (r["away"], r["home"])
        out[lab] = {"득점": float(mine.mean()), "실점": float(theirs.mean()), "득점 중앙값": float(np.median(mine)),
                    "분포": np.bincount(np.asarray(mine, dtype=int), minlength=31)}
    return out


def pool_dist(arrs):
    """득점 분포(횟수 또는 확률 배열)들을 길이를 맞춰 더함 → 경기 합 분포. 비면 None."""
    tot = None
    for p in arrs:
        if p is None:
            continue
        p = np.asarray(p, dtype=float)
        if tot is None:
            tot = p.copy(); continue
        if len(p) > len(tot):
            tot = np.pad(tot, (0, len(p) - len(tot)))
        tot[:len(p)] += p
    return tot


QUANTS = (0.15, 0.40, 0.63, 0.79, 0.90)      # 득점 분포 분위 — 실점 평가 구간(CONCEDE_BANDS)과 같은 누적 몫(사용자 10-25 "20 40 60 80 말고 더 나은 비율로")
STATS = ("평균", "중앙값", "최빈값") + tuple(f"P{int(round(a * 100))}" for a in QUANTS)


def dist_stats(p):
    """득점 분포 → (평균, 중앙값, 최빈값, P15, P40, P63, P79, P90). 분위 = 누적 확률이 그 몫 이상이 되는 첫 점수(정수 점수라 정수), 최빈값 = 확률이 가장 큰 점수."""
    if p is None:
        return (np.nan,) * len(STATS)
    p = np.asarray(p, dtype=float); s = p.sum()
    if s <= 0:
        return (np.nan,) * len(STATS)
    p = p / s; x = np.arange(len(p)); cum = np.cumsum(p)
    q = lambda a: int(np.searchsorted(cum, a))
    return (float((x * p).sum()), q(0.5), int(p.argmax())) + tuple(q(a) for a in QUANTS)


def season_replay(SEA, LRES, team, folder, RR_of, X_of, n, log=print, key=None, fp=None):
    """10부 결과(LRES — 경기마다 실제 · 예상 · 최적 라인업)마다 `replay_runs`(경기마다 저장). 반환 경기별 표.
    10-28 사전점검 B-1 — 열쇠에 엔진 판 · 설정(SEA.cfg)을 넣음(예전엔 없어서 K_BLEND 등을 바꿔도 라인업이 같으면 옛 결과를 읽었음 —
    다 쓴 뒤 타석은 그 선수 전날까지 확률이라 설정에 따라 값이 바뀜). key = 노트북이 더 넣는 것(주루 무게 · k 등),
    fp = {game_id: 경기 자료 지문}(`_4_ver.game_fp`)."""
    rows, new = [], 0
    ch = SS.key("판", VER.code(SS, "_4_season_run", "_4_season_ind"), VER.cfg_key(SEA.cfg), key)
    G = SEA.games.set_index("game_id")
    for i, g in enumerate(LRES):
        gid = g["game_id"]
        if gid not in G.index:
            continue
        row = pd.Series({**G.loc[gid].to_dict(), "game_id": gid})
        lus = {lab: list(g[lab]["타순"]) for lab in ("실제", "예상", "최적") if g.get(lab) and g[lab].get("타순") and all(c is not None for c in g[lab]["타순"])}
        if "실제" not in lus:
            continue
        k = SS.key(REPLAY_VER, VER.own_hash("_4_league", replay_runs, actual_replay_sides), team, gid, n, sorted((lab, tuple(v)) for lab, v in lus.items()), int((SEA.pa.game_id == gid).sum()),
                   ch, None if fp is None else fp.get(gid))
        out, hit = SS.cached(folder, f"그경기성적_{team}_{gid}", k,
                             lambda: replay_runs(SEA, row, team, lus, RR_of(row.game_date), X_of(row.game_date, SEA.state(row.game_date)), n, i * 7))
        new += (not hit)
        r = {"팀": team, "game_id": gid, "날짜": row.game_date, "상대": row.away_team if row.home_team == team else row.home_team,
             "홈": "홈" if row.home_team == team else "원정", "실제득점": int(row.final_home_score if row.home_team == team else row.final_away_score)}
        for lab in ("실제", "예상", "최적"):
            r[f"{lab}라인업·그경기성적"] = out[lab]["득점"] if lab in out else np.nan
            r[f"{lab}라인업·그경기성적·분포"] = out[lab].get("분포") if lab in out else None     # 팀 합 분포(최빈값 · 중앙값) — CSV 에는 안 씀
        r["상대득점(그경기성적)"] = out["실제"]["실점"]
        rows.append(r)
        if log and (i + 1) % 20 == 0:
            log(f"  [{team}] {i + 1}/{len(LRES)}경기 (새로 계산 {new})")
        VER.progress(i + 1, len(LRES), f"그 경기 성적 {team}")      # 11-30 — 실행 시간 규칙(알림만)
    if log:
        log(f"[{team}] {len(rows)}경기 끝 — 새로 계산 {new}")
    return pd.DataFrame(rows)


SEVEN = ("① 실제 득점", "② 실제 라인업 · 예상(예측 운용)", "③ 실제 라인업 · 그 경기 성적", "④ 예상 라인업 · 예상(마르코프)",
         "⑤ 예상 라인업 · 그 경기 성적", "⑥ 최적 라인업 · 예상(마르코프)", "⑦ 최적 라인업 · 그 경기 성적", "(참고) 실제 라인업 · 복기(실제 운용 · 확률)")


def team_dists(RES_ALL, LRES, rep, team):
    """한 팀 — 일곱 열(+ 참고)마다 경기 합 득점 분포. ① 은 실제 점수 횟수, ② · 참고 는 7부 복기 분포(그 팀 쪽), ④ ⑥ 은 10부 마르코프 분포, ③ ⑤ ⑦ 은 replay 분포."""
    games = set(rep.game_id)
    d = {}
    d[SEVEN[0]] = np.bincount(rep.실제득점.astype(int).values, minlength=31).astype(float)
    pre, act = [], []
    for g in RES_ALL:
        if g["game_id"] not in games:
            continue
        side = "원정" if g["원정"] == team else "홈" if g["홈"] == team else None
        if side is None:
            continue
        pre.append(g["bullpen"]["분포"][side]); act.append(g["actual"]["분포"][side])
    d[SEVEN[1]] = pool_dist(pre); d[SEVEN[7]] = pool_dist(act)
    d[SEVEN[2]] = pool_dist(rep["실제라인업·그경기성적·분포"]) if "실제라인업·그경기성적·분포" in rep else None
    d[SEVEN[4]] = pool_dist(rep["예상라인업·그경기성적·분포"]) if "예상라인업·그경기성적·분포" in rep else None
    d[SEVEN[6]] = pool_dist(rep["최적라인업·그경기성적·분포"]) if "최적라인업·그경기성적·분포" in rep else None
    L = [g for g in (LRES or []) if g["game_id"] in games]
    d[SEVEN[3]] = pool_dist(g["예상"]["분포"] for g in L if g.get("예상") and "분포" in g["예상"])
    d[SEVEN[5]] = pool_dist(g["최적"]["분포"] for g in L if g.get("최적") and "분포" in g["최적"])
    return d


def lineup_summary(RES_ALL, LRES_T, REP_T, my):
    """팀마다 일곱 줄(평균 · 중앙값 · 최빈값 · P20 · P40 · P60 · P80 — 사용자 10-25 "실제 득점은 평균이니 최빈값 · 중앙값도" · "일곱 열 각각 분위수") × 일곱 열:
    ① 실제 득점 · ② 실제 라인업(예상 운용) 예상 · ③ 실제 라인업 그 경기 성적 · ④ 예상 라인업 예상(마르코프) · ⑤ 예상 라인업 그 경기 성적 ·
    ⑥ 최적 라인업 예상(마르코프) · ⑦ 최적 라인업 그 경기 성적, 참고로 복기(실제 운용 · 확률). 중앙값 · 최빈값은 그 팀 전 경기 득점 분포를 합친 것(한 경기 득점의 분포)."""
    rows, D = [], {}
    for t, rep in REP_T.items():
        D[t] = team_dists(RES_ALL, (LRES_T or {}).get(t), rep, t)

    def add(name, dists, n):
        for j, stat in enumerate(STATS):
            r = {"팀": name, "통계": stat, "경기": n}
            for c in SEVEN:
                r[c] = dist_stats(pool_dist(dists.get(c, [])))[j]
            rows.append(r)
    for t, rep in REP_T.items():
        add(t, {c: [p] for c, p in D[t].items()}, len(rep))
    if len(REP_T) > 1:                                               # 10-26 사용자 "자기 팀 제외 9개 팀도" — 팀마다 제외 줄 + 10구단
        nT = len(REP_T)
        for t in REP_T:
            others = [u for u in REP_T if u != t]
            add(f"{t} 제외 {nT - 1}구단", {c: [D[u].get(c) for u in others] for c in SEVEN}, sum(len(REP_T[u]) for u in others))
        add(f"{nT}구단", {c: [D[u].get(c) for u in REP_T] for c in SEVEN}, sum(len(rep) for rep in REP_T.values()))
    out = pd.DataFrame(rows).set_index(["팀", "통계"])
    out["경기"] = out.경기.astype(int)
    return out


# ============================================================ 6. 포스트시즌(5번 16부 · 뒤에 6번) — 다음 차전 재료
def ps_next_game(SEA, PA_reg, OPS, weights, fat, sp_rates, rnd, seed_rank, sp_plan, dates, ent, lineups, game_exclude=None, lu_rule="최근20", LU=None):
    """`_4_ps_forecast.forecast` 의 '다음 차전' 준비 부분만 — 반환 dict(차전, 날짜, 홈, 원정, 선발 {팀: 코드}, S, RR, X, 라인업 {팀: 코드 9}, 출처 {팀: 문구},
    불펜 {팀: [코드]}, 나올수있는확률 {코드: p}, 메모). 시리즈가 끝났으면 None. 6번 0부 · 5번 12부와 같은 함수(SC.pen_for · FC.lineup_for)."""
    import _4_ps_forecast as FC
    import _4_ps_sched as SC
    import _4_season_ind as IND
    import _4_season_run as RS
    hi, lo = sorted(seed_rank, key=lambda t: seed_rank[t])
    code = FC.ROUND_CODE[rnd]
    pat = SC.HOME[rnd]; need0 = dict(zip((hi, lo), SC.WINS[rnd]))
    played = SEA.games[SEA.games.game_id.astype(str).str[:4].eq(code) & SEA.games.home_team.isin([hi, lo]) & SEA.games.away_team.isin([hi, lo])]
    wins = {hi: 0, lo: 0}
    for d in played.itertuples(index=False):
        if d.final_home_score != d.final_away_score:
            wins[d.home_team if d.final_home_score > d.final_away_score else d.away_team] += 1
        elif rnd == "와일드카드":
            wins[hi] = need0[hi]
    k0 = len(played)
    memo = [f"{rnd} {hi}(상위) vs {lo} — 지금까지 {k0}경기 {hi} {wins[hi]}승 · {lo} {wins[lo]}승"]
    if need0[hi] - wins[hi] <= 0 or need0[lo] - wins[lo] <= 0 or k0 >= len(pat) or k0 >= len(dates):
        return None
    date0 = dates[k0]
    S = SEA.state(date0)
    RR = RS.runner_rates(OPS, weights, upto=str(date0).replace("-", ""), cur_season=SEA.season, k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
    X = IND.extras(PA_reg, OPS, SEA, S, weights, date0)
    app = SC.appearances(SEA.pa)
    sp_pool = set(app[(app.role == "선발") & (app.season == SEA.season)].groupby("p").size().loc[lambda s: s >= 5].index)
    home = hi if pat[k0] == "H" else lo
    away = lo if home == hi else hi
    sp = {t: sp_plan[t][k0] if k0 < len(sp_plan[t]) else sp_plan[t][-1] for t in (hi, lo)}
    recent = {t: [sp_plan[t][i] for i in range(max(0, k0 - 2), k0) if i < len(sp_plan[t]) and (pd.Timestamp(date0) - pd.Timestamp(dates[i])).days <= 2] for t in (hi, lo)}
    LUs, src, pens, av = {}, {}, {}, {}
    for t in (hi, lo):
        lu, s_, miss, sw = FC.lineup_for(SEA, S, t, ent, (lineups or {}).get(t), date0, rule=lu_rule, LU=LU)   # 10-25 — 첫 경기 규칙 스위치(5번 16부 시험 → 6번)
        gxd = (game_exclude or {}).get(k0 + 1, {}).get(t, {})
        gxb = {c for _, c in FC.codes(SEA.pa, SEA.season, t, gxd.get("타자", []))[0]}
        e = dict(ent.get(t, {}))
        if gxb & set(lu):
            bat = [c for c in e.get("타자", []) if c not in e.get("벤치", []) and c not in gxb]
            lu = SC._fill(S, [None if c in gxb else c for c in lu], bat)
        LUs[t], src[t] = lu, s_ + (f" · 못 찾음 {miss}" if miss else "") + (f" · 대체 {sw}" if sw else "")
        gx = [c for _, c in FC.codes(SEA.pa, SEA.season, t, gxd.get("투수", []))[0]]
        e["투수"] = [c for c in e.get("투수", []) if c not in e.get("불펜제외", []) and c not in recent[t] and c not in gx]
        pens[t], a_ = SC.pen_for(SEA, S, t, sp[t], e, sp_pool, app, date0, fat, sp_rates)
        av.update(a_)
    return {"차전": k0 + 1, "날짜": date0, "홈": home, "원정": away, "상위": hi, "선발": sp, "S": S, "RR": RR, "X": X, "라인업": LUs, "출처": src,
            "불펜": pens, "나올수있는확률": av, "메모": memo, "구장": FC.stadium_of(PA_reg, SEA.season, home)}


def ps_batter_vectors(SEA, S, cands, opp_sp, opp_pen, home_bat, opp):
    """포스트시즌 — 그 경기 선발 + 상대 불펜 후보(`pen_for` 순서, 무게 = 정규시즌 구원 빈도)로 섞은 타자 벡터(`SL.batter_vectors`, pen_w 없음)."""
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean()) if len(SEA.prior) else 0.57
    cands = [int(c) for c in cands if SS.has_rec(S, c, "b")]
    return SL.batter_vectors(SEA, S, cands, opp_sp, list(opp_pen), home_bat, s_share, opp)


def importance(SEA, S, LU, lineup, cands, vec, date, min_pos=5, min_share=0.10):
    """'빠지면 손해인 타자'(사용자 10-24) — 라인업 9명마다 그 선수를 빼고, 라인업 밖 후보 중 그 선수가 맡을 수 있는 자리(주로 뛴 자리 · 지명타자 포함)를
    맡을 수 있는 선수 가운데 넣었을 때 기대득점이 가장 높은 선수를 같은 타순 자리에 넣어 9이닝 기대득점(마르코프)이 얼마나 줄어드는지.
    맡을 선수가 없으면 리그 평균 타자. 벡터는 `lineup_vectors`(그 경기 선발 + 불펜 상대). 손해 큰 순."""
    Mk = SL.markov_tables(SEA)
    mats = {c: SL.player_matrix(v, Mk) for c, v in vec.items()}
    L = S["V"]["league"]; lm = SL.player_matrix(L / L.sum(), Mk)
    lineup = [int(c) for c in lineup]
    if any(c not in mats for c in lineup):
        return pd.DataFrame()
    base = SL.runs_of([mats[c] for c in lineup])
    pool = [int(c) for c in cands if int(c) in mats and int(c) not in lineup]
    el = LV.eligibility(LU, date, list(set(pool) | set(lineup)), min_pos, min_share)
    rows = []
    for i, c in enumerate(lineup):
        pos_c = el.get(c, set())
        bench = [b for b in pool if not pos_c or (el.get(b, set()) & pos_c)]
        best, who = None, "리그 평균 타자"
        for b in bench:
            r = SL.runs_of([mats[x] if j != i else mats[b] for j, x in enumerate(lineup)])
            if best is None or r > best:
                best, who = r, SEA.names.get(b, str(b))
        if best is None:
            best = SL.runs_of([mats[x] if j != i else lm for j, x in enumerate(lineup)])
        st = SS.vec_stats(vec[c])
        rows.append({"타순": i + 1, "선수": SEA.names.get(c, str(c)), "맡는 자리": " ".join(SL.POS.get(p, "?") for p in sorted(pos_c)) or "—",
                     "대체 선수": who, "빠지면 기대득점": round(best, 3), "손해(점/경기)": round(base - best, 3),
                     "타율": round(st["타율"], 3), "출루율": round(st["출루율"], 3), "장타율": round(st["장타율"], 3),
                     "홈런%": round(st["홈런%"], 2), "삼진%": round(st["삼진%"], 2), "볼넷%": round(st["볼넷%"], 2)})
    out = pd.DataFrame(rows).sort_values("손해(점/경기)", ascending=False).reset_index(drop=True)
    out.attrs["기대득점"] = base
    return out


def starter_vectors(SEA, S, codes, starter, home_bat):
    """타자마다 **그 선발만** 상대하는 타석 확률(`_4_season_lineup.batter_vectors` 의 mv 와 같음 — 불펜 섞지 않음)."""
    L = S["V"]["league"]; V = S["V"]
    homef = SEA.E["home"][home_bat]
    out = {}
    for b in codes:
        b = int(b)
        bv = V["bat"].get(b, (L,))[0]; pv = V["pit"].get(starter, (L,))[0]
        bh, ph = SS.side_of(*SS.hands_of(SEA, V), V, b, starter)       # 11-26 — 스위치히터: 선 쪽 고정 표 → 투수 반대쪽(엔진 `SS.bat_side` 와 같은 규칙)
        out[b] = SS.matchup(bv, pv, L, SEA.E["plat"].get((bh, ph), np.ones(SS.NO)), homef, S["H"].get((b, starter)), SEA.cfg["K_H2H"])
    return out


def starter_table(SEA, S, lineup, starter, home_bat):
    """선발 상대 타자별 기대 결과(타석당) — 타율 · 출루율 · 장타율 · 홈런% · 삼진% · 볼넷%, 그리고 리그 평균 타자가 같은 선발을 상대할 때와의 출루율 차."""
    vec = starter_vectors(SEA, S, lineup, starter, home_bat)
    L = S["V"]["league"]
    rows = []
    for i, c in enumerate(lineup):
        st = SS.vec_stats(vec[int(c)])
        rows.append({"타순": i + 1, "선수": SEA.names.get(int(c), str(c)), "손": SEA.hb.get(int(c), "R"), **{k: round(v, 3 if k in ("타율", "출루율", "장타율") else 2) for k, v in st.items()}})
    t = pd.DataFrame(rows)
    pv = S["V"]["pit"].get(starter, (L,))[0]
    lv = SS.matchup(L, pv, L, np.ones(SS.NO), SEA.E["home"][home_bat], None, None)
    ls = SS.vec_stats(lv)
    t["출루율 − 리그타자"] = (t.출루율 - ls["출루율"]).round(3)
    t.attrs["리그 평균 타자 vs 이 선발"] = {k: round(float(v), 3 if k in ("타율", "출루율", "장타율") else 2) for k, v in ls.items()}
    return t


def judge(exp_runs, BASE):
    """기준 표의 기준마다 비교 — 문구. 하나라도 아래면 '공략 분석 필요'."""
    parts, below = [], False
    for _, r in BASE.iterrows():
        mk, b = str(r["기준"]).split()[0], float(r["값"])
        parts.append(f"기준 {mk} {b:.3f} 보다 {'아래 ↓' if exp_runs < b else '위'}({exp_runs - b:+.3f})")
        below |= exp_runs < b
    return f"예상 득점 {exp_runs:.3f} — " + " · ".join(parts) + (" → 공략 분석 필요(최적 라인업 · 타자별 아래)" if below else "")


def baseline_fallback(path_now, path_prev, n_min, SC=None, my="LG"):
    """7번 — 올해 계산된 my 경기가 n_min 이상이면 올해 기준(SC), 아니면 지난 시즌 3번이 저장한 기준 파일. 반환 (DataFrame, 출처 문구)."""
    if SC is not None and len(SC) and (SC[(SC.방식 == "bullpen") & (SC.팀 == my)].shape[0] >= n_min):
        return baseline(SC, my), "올해 8부 복기"
    for p, lab in ((path_now, "올해 저장 파일"), (path_prev, "지난 시즌 3번 저장 파일")):
        if p and os.path.exists(p):
            T = pd.read_csv(p, encoding="utf-8-sig")
            if _enough(T, "팀-경기", n_min, first=True):           # 10-26 — 올해 파일이 몇 경기짜리면(시즌 초 8부) 건너뛰고 지난 시즌 파일
                return T, lab
    return None, "기준 없음(3번 7부 (2) 를 먼저 돌려 두세요)"


def _enough(T, col, n_min, first=False, key=None):
    """저장 파일의 경기 수가 n_min 이상인지 — first=True 면 첫 줄(my 줄), key 를 주면 그 index 줄. 열이 없으면 True(옛 파일)."""
    try:
        if col not in T.columns:
            return True
        v = T[col].iloc[0] if first else (T.loc[key, col] if key is not None and key in T.index else T[col].max())
        return int(v) >= n_min
    except Exception:
        return True


# ============================================================ 7. 7번(2027) — 전 구단 기준 득점 · 실점 기준 · 라인업 기록(예상 · 최적) · 일곱 열 (10-26 사용자 "7번 수정")
def baseline_for(BASE_ALL, team):
    """`baseline_all` 표 → 그 팀의 기준 세 줄(`baseline` 모양 — `judge` 가 읽음): ① 그 팀 경기 · ② 그 팀 제외 9구단 · ③ 10구단. 없으면 None."""
    if BASE_ALL is None or team not in BASE_ALL.index:
        return None
    n = sum(1 for k in BASE_ALL.index if "제외" not in str(k) and not str(k).endswith("구단"))
    keys = ((MARKS[0], f"{team} 경기 평균 예상 득점", team), (MARKS[1], f"{team} 제외 {n - 1}개 구단 평균 예상 득점", f"{team} 제외 {n - 1}구단"),
            (MARKS[2], f"{n}개 구단 평균 예상 득점", f"{n}구단"))
    rows = []
    for mk, lab, key in keys:
        if key not in BASE_ALL.index:
            continue
        r = BASE_ALL.loc[key]
        rows.append({"기준": f"{mk} {lab}", "값": float(r["평균 예상 득점"]), "팀-경기": int(r["팀-경기"]), "실제 득점 평균": float(r["실제 득점 평균"])})
    return pd.DataFrame(rows)


def baseline_all_fallback(path_now, path_prev, n_min, SC=None, my="LG"):
    """7번 — 올해 복기된 my 경기가 n_min 이상이면 올해(`baseline_all`), 아니면 저장 파일(올해 → 지난 시즌 3번 `3_기준_예상득점_전구단_*.csv`). 반환 (표, 출처)."""
    if SC is not None and len(SC) and (SC[(SC.방식 == "bullpen") & (SC.팀 == my)].shape[0] >= n_min):
        return baseline_all(SC, my), "올해 8부 복기"
    for p, lab in ((path_now, "올해 저장 파일"), (path_prev, "지난 시즌 3번 저장 파일")):
        if p and os.path.exists(p):
            T = pd.read_csv(p, encoding="utf-8-sig", index_col=0)
            if _enough(T, "팀-경기", n_min, key=my):               # 10-26 — 시즌 초 몇 경기짜리 올해 파일은 건너뜀
                return T, lab
    return None, "기준 없음(3번 7부 (3) · 7번 8부를 먼저 돌려 두세요)"


def parse_bins(row):
    """`conceded_scale` 표 한 줄(구간 문자열 '0~1' · '4' · '10+') → {라벨: (최소, 최대)}."""
    out = {}
    for lab in CONCEDE_LABELS:
        s = str(row[lab]).strip()
        if s.endswith("+"):
            out[lab] = (int(s[:-1]), None)
        elif "~" in s:
            a, b = s.split("~")
            out[lab] = (int(a), int(b))
        else:
            out[lab] = (int(s), int(s))
    return out


def conceded_fallback(path_now, path_prev, n_min, pa, season, my="LG"):
    """7번 — 올해 my 경기가 n_min 이상이면 올해 실점 분포(`conceded_scale`), 아니면 저장 파일(올해 → 지난 시즌 3번 `3_실점기준_*.csv`).
    반환 (표, {기준 이름: 구간}, 출처)."""
    g = pa[pa.season == season].drop_duplicates("game_id")
    n = int(((g.home_team == my) | (g.away_team == my)).sum())
    if n >= n_min:
        T, det = conceded_scale(pa, season, my)
        return T, {str(k): v[0] for k, v in det.items()}, f"올해 {n}경기"
    for p, lab in ((path_now, "올해 저장 파일"), (path_prev, "지난 시즌 3번 저장 파일")):
        if p and os.path.exists(p):
            T = pd.read_csv(p, encoding="utf-8-sig", index_col=0)
            if _enough(T, "경기", n_min, key=my):                   # 10-26 — 시즌 초 몇 경기짜리 올해 파일은 건너뜀
                return T, {str(k): parse_bins(r) for k, r in T.iterrows()}, lab
    return None, {}, "기준 없음"


def conceded_judge(exp_allowed, team, bins_of):
    """예상 실점(평균) → 세 기준(그 팀 · 그 팀 제외 9구단 · 10구단)의 구간 문구. 평균을 반올림한 정수 점수로 봄."""
    if not bins_of:
        return ""
    n = sum(1 for k in bins_of if "제외" not in k and not k.endswith("구단"))
    r = int(round(exp_allowed))
    parts = []
    for lab, key in (("팀", team), (f"{n - 1}구단", f"{team} 제외 {n - 1}구단"), (f"{n}구단", f"{n}구단")):
        if key in bins_of:
            parts.append(f"{lab} 기준 '{conceded_grade(r, bins_of[key])}'")
    return f"예상 실점 {exp_allowed:.3f}(≈ {r}점) — " + " · ".join(parts)


def markov_of(SEA, lineup, vec):
    """라인업(코드 9)의 마르코프 9이닝 기대득점 · 분포(`lineup_vectors` 벡터). 벡터 없는 선수가 있으면 None."""
    if not lineup or any(c is None or int(c) not in vec for c in lineup):
        return None
    Mk = SL.markov_tables(SEA)
    mats = [SL.player_matrix(vec[int(c)], Mk) for c in lineup]
    return {"기대득점": float(SL.runs_of(mats)), "분포": SL.run_dist(mats)}


LU_KEY = ["날짜", "원정", "홈", "팀", "종류"]


def lineup_rows(d, away, home, team, kind, lineup, mk=None):
    """7번 라인업 기록 한 줄 — 종류 = '예상' · '최적', mk = `markov_of` 결과(기대득점 · 분포)."""
    return {"날짜": str(d), "원정": away, "홈": home, "팀": team, "종류": kind, "타순": " ".join(str(c) for c in lineup),
            "기대득점": round(float(mk["기대득점"]), 4) if mk else "", "분포": "|".join(f"{float(v):.6f}" for v in mk["분포"]) if mk else ""}


def save_lineups(path, rows):
    """같은 (날짜, 원정, 홈, 팀, 종류)는 새것으로 바꿈."""
    new = pd.DataFrame(rows)
    if not len(new):
        return new
    if os.path.exists(path):
        old = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        key = set(tuple(str(v) for v in r) for r in new[LU_KEY].itertuples(index=False))
        old = old[[tuple(str(v) for v in r) not in key for r in old[LU_KEY].itertuples(index=False)]]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")
    return new


def live_lineups(pa, season, path, teams=None):
    """7번 라인업 기록(6부 ① 예상 · 최적) + 그 경기 실제 선발 라인업 → 팀마다 `season_replay` · `lineup_summary` 가 받는 목록(3번 10부 LRES 모양).
    기록은 (날짜, 원정, 홈)으로 수집된 경기와 맞춤(같은 날 같은 짝이 둘이면 첫 경기). 실제 라인업이 9명이 아니면 뺌."""
    if not os.path.exists(path):
        return {}
    L = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    G = game_list(pa, season)
    by = {}
    for r in G.itertuples(index=False):
        by.setdefault((str(r.game_date), r.away_team, r.home_team), []).append(r)
    out = {}
    for (d, a, h, t), grp in L.groupby(["날짜", "원정", "홈", "팀"]):
        if teams and t not in teams:
            continue
        lst = by.get((str(d)[:10], a, h))
        if not lst:
            continue
        row = lst[0]
        act, _, _ = SS.actual_side(pa, row.game_id, t)
        if not act or len(act) < 9 or any(c is None for c in act):
            continue
        e = {"game_id": row.game_id, "날짜": str(row.game_date), "상대": h if t == a else a, "홈": t == h,
             "실제득점": int(row.final_home_score if t == h else row.final_away_score), "실제": {"타순": [int(c) for c in act]}}
        for rr in grp.itertuples(index=False):
            dd = {"타순": [int(x) for x in str(rr.타순).split()]}
            if str(rr.기대득점):
                dd["기대득점"] = float(rr.기대득점)
            if str(rr.분포):
                dd["분포"] = np.array([float(v) for v in str(rr.분포).split("|")])
            e[str(rr.종류)] = dd
        out.setdefault(t, []).append(e)
    for t in out:
        out[t].sort(key=lambda e: (e["날짜"], e["game_id"]))
    return out


# ============================================================ 8. 예상 득점 평가 구간(제외 9구단 분위) · 경기별 조건부 실점 평가 (10-26 사용자 결정 — `인수인계_20261026_기준득점.md`)
RUNS_LABELS = ("붕괴", "못 침", "조금 못 침", "기준", "잘 침", "압도")    # 경기 전 예상 득점(시뮬 평균)의 여섯 구간 — 아래 P15 · P40 · P63 · P79 · P90 로 자름(실점 구간과 같은 누적 몫)


def runs_scale(SC, my, bands=CONCEDE_BANDS, mode="bullpen"):
    """팀마다(+ 그 팀 제외 9구단 · 10구단) 경기 전 예상 득점(팀-경기 시뮬 평균)의 분위 P15 · P40 · P63 · P79 · P90(소수).
    사용자 10-26: 판정 기준 = **그 팀 제외 9구단** 줄. 반환 (표, {분포 이름: [자르는 값 5개]})."""
    x = SC[SC.방식 == mode]
    teams = sorted(x.팀.unique())
    if my in teams:
        teams = [my] + [t for t in teams if t != my]
    bases = {t: x[x.팀 == t].예상득점.values for t in teams}
    for t in teams:
        bases[f"{t} 제외 {len(teams) - 1}구단"] = x[x.팀 != t].예상득점.values
    bases[f"{len(teams)}구단"] = x.예상득점.values
    rows, cuts = [], {}
    for name, v in bases.items():
        q = [float(np.percentile(v, b * 100)) for b in bands]
        cuts[name] = q
        rows.append({"분포": name, "팀-경기": len(v), "평균": round(float(np.mean(v)), 3), "중앙값": round(float(np.median(v)), 3),
                     **{f"P{int(round(b * 100))}": round(c, 3) for b, c in zip(bands, q)}})
    return pd.DataFrame(rows).set_index("분포"), cuts


def runs_grade(x, cuts):
    """예상 득점 하나 → 여섯 구간 라벨(cuts = 자르는 값 5개, 오름차순)."""
    for lab, c in zip(RUNS_LABELS, cuts):
        if x < c:
            return lab
    return RUNS_LABELS[-1]


def runs_judge(exp_runs, team, cuts_of):
    """경기 전 예상 득점 → 세 기준(그 팀 · 그 팀 제외 9구단 · 10구단)의 구간 문구. 기준 분포는 제외 9구단(사용자 10-26) — 아래 두 칸('붕괴' · '못 침')이면 공략 분석."""
    if not cuts_of:
        return ""
    n = sum(1 for k in cuts_of if "제외" not in k and not k.endswith("구단"))
    parts, flag = [], False
    for lab, key in (("팀", team), (f"{n - 1}구단", f"{team} 제외 {n - 1}구단"), (f"{n}구단", f"{n}구단")):
        if key in cuts_of:
            g = runs_grade(exp_runs, cuts_of[key])
            parts.append(f"{lab} 기준 '{g}'")
            if key != team and g in RUNS_LABELS[:2]:
                flag = True
    return f"예상 득점 {exp_runs:.3f} — " + " · ".join(parts) + (" → 공략 분석 필요(최적 라인업 · 타자별 아래)" if flag else "")


def runs_check(SC, my, cuts_of, mode="bullpen"):
    """my 경기마다 경기 전 예상 득점을 세 기준으로 평가 — 열 '평가(팀)' · '평가(9구단)' · '평가(10구단)'."""
    x = SC[(SC.방식 == mode) & (SC.팀 == my)].copy()
    n = sum(1 for k in cuts_of if "제외" not in k and not k.endswith("구단"))
    for lab, key in (("팀", my), (f"{n - 1}구단", f"{my} 제외 {n - 1}구단"), (f"{n}구단", f"{n}구단")):
        if key in cuts_of:
            x[f"평가({lab})"] = [runs_grade(v, cuts_of[key]) for v in x.예상득점]
    cols = ["game_id", "날짜", "상대", "홈", "예상득점", "실제득점", "예상실점", "실제실점"] + [c for c in x.columns if c.startswith("평가(")]
    return x[[c for c in cols if c in x.columns]].sort_values("날짜").reset_index(drop=True)


def runs_fallback(path_now, path_prev, n_min, SC=None, my="LG"):
    """7번 — 올해 복기된 my 경기가 n_min 이상이면 올해(`runs_scale`), 아니면 저장 파일(올해 → 지난 시즌 3번 `3_득점기준_*.csv`). 반환 (표, {이름: 자르는 값}, 출처)."""
    if SC is not None and len(SC) and (SC[(SC.방식 == "bullpen") & (SC.팀 == my)].shape[0] >= n_min):
        T, cuts = runs_scale(SC, my)
        return T, cuts, "올해 8부 복기"
    for p, lab in ((path_now, "올해 저장 파일"), (path_prev, "지난 시즌 3번 저장 파일")):
        if p and os.path.exists(p):
            T = pd.read_csv(p, encoding="utf-8-sig", index_col=0)
            if not _enough(T, "팀-경기", n_min, key=my):            # 10-26 — 시즌 초 몇 경기짜리 올해 파일은 건너뜀
                continue
            pc = [c for c in T.columns if c.startswith("P")]
            return T, {str(k): [float(r[c]) for c in pc] for k, r in T.iterrows()}, lab
    return None, {}, "기준 없음"


def conceded_conditional(res, my, bands=CONCEDE_BANDS, mode="bullpen"):
    """경기별 조건부 실점 평가(10-26) — 그 경기 경기 전 예상 실점 분포(상대 타선 · 우리 선발 · 구장 반영 시뮬)에서 실제 실점이 몇 분위인지 → 같은 여섯 구간.
    분위 = (실제 실점 미만 누적 + 실제 실점 이하 누적) ÷ 2. 시즌 분포 눈금(`conceded_scale`)과 달리 상대가 누구였는지가 들어감. 반환 my 경기별 표."""
    rows = []
    for g in res:
        if my not in (g["원정"], g["홈"]) or mode not in g:
            continue
        home = g["홈"] == my
        opp_side = "원정" if home else "홈"
        p = np.asarray(g[mode]["분포"][opp_side], dtype=float); p = p / p.sum()
        a = int(g["실제_원정"] if home else g["실제_홈"])
        cum = np.cumsum(p)
        lo = float(cum[a - 1]) if a >= 1 and a - 1 < len(cum) else (0.0 if a == 0 else 1.0)
        hi = float(cum[a]) if a < len(cum) else 1.0
        q = (lo + hi) / 2
        lab = CONCEDE_LABELS[-1]
        for L, b in zip(CONCEDE_LABELS, bands):
            if q <= b:
                lab = L; break
        rows.append({"game_id": g["game_id"], "날짜": g["날짜"], "상대": g["원정"] if home else g["홈"], "홈": "홈" if home else "원정",
                     "예상실점": round(float((np.arange(len(p)) * p).sum()), 3), "실제실점": a, "분위 %": round(q * 100, 2), "조건부 평가": lab})
    return pd.DataFrame(rows).sort_values("날짜").reset_index(drop=True)


# ============================================================ 9. 예상 실점 평가 구간 (10-27 사용자 — 사전점검 A-2)
# 예전 7번 6부 ① 은 예상 실점 '평균'(팀-경기 SD 약 0.5)을 반올림해 '실제 실점' 구간(SD 약 3)에 넣어 거의 전부 '기준' 이었음(`conceded_judge`).
# 이제 예상 득점과 같은 방식(사용자 10-27): 경기 전 예상 실점(시뮬 평균)을 **그 팀 제외 9구단** 분포의 분위로 여섯 구간 — 이름 · 경계는 실점과 같게
# (`CONCEDE_LABELS` 압도 · 잘 막음 · 기준 · 못 막음 · 많이 못 막음 · 붕괴, 낮은 쪽부터 누적 `CONCEDE_BANDS` 15 · 40 · 63 · 79 · 90 %), 나쁜 두 칸이면 경고.
ALLOW_WARN = "선발 · 불펜 운용 점검 필요"


def allowed_scale(SC, my, bands=CONCEDE_BANDS, mode="bullpen"):
    """팀마다(+ 그 팀 제외 9구단 · 10구단) 경기 전 예상 실점(팀-경기 시뮬 평균)의 분위 P15 · P40 · P63 · P79 · P90(소수).
    판정 기준 = 그 팀 제외 9구단 줄(사용자 10-27). 반환 (표, {분포 이름: [자르는 값 5개]})."""
    x = SC[SC.방식 == mode]
    teams = sorted(x.팀.unique())
    if my in teams:
        teams = [my] + [t for t in teams if t != my]
    bases = {t: x[x.팀 == t].예상실점.values for t in teams}
    for t in teams:
        bases[f"{t} 제외 {len(teams) - 1}구단"] = x[x.팀 != t].예상실점.values
    bases[f"{len(teams)}구단"] = x.예상실점.values
    rows, cuts = [], {}
    for name, v in bases.items():
        q = [float(np.percentile(v, b * 100)) for b in bands]
        cuts[name] = q
        rows.append({"분포": name, "팀-경기": len(v), "평균": round(float(np.mean(v)), 3), "중앙값": round(float(np.median(v)), 3),
                     **{f"P{int(round(b * 100))}": round(c, 3) for b, c in zip(bands, q)}})
    return pd.DataFrame(rows).set_index("분포"), cuts


def allowed_grade(x, cuts):
    """예상 실점 하나 → 여섯 구간 라벨(cuts = 자르는 값 5개, 오름차순 — 낮을수록 좋음)."""
    for lab, c in zip(CONCEDE_LABELS, cuts):
        if x < c:
            return lab
    return CONCEDE_LABELS[-1]


def allowed_judge(exp_allowed, team, cuts_of):
    """경기 전 예상 실점 → 세 기준(그 팀 · 그 팀 제외 9구단 · 10구단)의 구간 문구. 9구단 · 10구단 기준이 나쁜 두 칸(많이 못 막음 · 붕괴)이면 경고."""
    if not cuts_of:
        return ""
    n = sum(1 for k in cuts_of if "제외" not in k and not k.endswith("구단"))
    parts, flag = [], False
    for lab, key in (("팀", team), (f"{n - 1}구단", f"{team} 제외 {n - 1}구단"), (f"{n}구단", f"{n}구단")):
        if key in cuts_of:
            g = allowed_grade(exp_allowed, cuts_of[key])
            parts.append(f"{lab} 기준 '{g}'")
            if key != team and g in CONCEDE_LABELS[-2:]:
                flag = True
    return f"예상 실점 {exp_allowed:.3f} — " + " · ".join(parts) + (f" → {ALLOW_WARN}" if flag else "")


def allowed_check(SC, my, cuts_of, mode="bullpen"):
    """my 경기마다 경기 전 예상 실점을 세 기준으로 평가 — 열 '평가(팀)' · '평가(9구단)' · '평가(10구단)'."""
    x = SC[(SC.방식 == mode) & (SC.팀 == my)].copy()
    n = sum(1 for k in cuts_of if "제외" not in k and not k.endswith("구단"))
    for lab, key in (("팀", my), (f"{n - 1}구단", f"{my} 제외 {n - 1}구단"), (f"{n}구단", f"{n}구단")):
        if key in cuts_of:
            x[f"평가({lab})"] = [allowed_grade(v, cuts_of[key]) for v in x.예상실점]
    cols = ["game_id", "날짜", "상대", "홈", "예상득점", "실제득점", "예상실점", "실제실점"] + [c for c in x.columns if c.startswith("평가(")]
    return x[[c for c in cols if c in x.columns]].sort_values("날짜").reset_index(drop=True)


def allowed_fallback(path_now, path_prev, n_min, SC=None, my="LG"):
    """7번 — 올해 복기된 my 경기가 n_min 이상이면 올해(`allowed_scale`), 아니면 저장 파일(올해 → 지난 시즌 3번 `3_예상실점기준_*.csv`).
    반환 (표, {이름: 자르는 값}, 출처)."""
    if SC is not None and len(SC) and (SC[(SC.방식 == "bullpen") & (SC.팀 == my)].shape[0] >= n_min):
        T, cuts = allowed_scale(SC, my)
        return T, cuts, "올해 8부 복기"
    for p, lab in ((path_now, "올해 저장 파일"), (path_prev, "지난 시즌 3번 저장 파일")):
        if p and os.path.exists(p):
            T = pd.read_csv(p, encoding="utf-8-sig", index_col=0)
            if not _enough(T, "팀-경기", n_min, key=my):
                continue
            pc = [c for c in T.columns if c.startswith("P")]
            return T, {str(k): [float(r[c]) for c in pc] for k, r in T.iterrows()}, lab
    return None, {}, "기준 없음"


# ============================================================ 10. 7번 6부 ① — 3번 10부와 같은 엔진 (10-27 사용자 — 사전점검 A-3)
# 예전 7번 처방 · 빠지면 손해 · 라인업 기록은 `SL.batter_vectors`(리그 좌우만 · 홈 배율 · 구장 없음) + 보통 마르코프(리그 진루 전이)였고,
# 3번 10부(`SL.one_game_x`)는 `batter_vectors_x`(구장 · 개인 좌우) + `player_matrix_x`(개인 병살 · 고의4구) + 주자 신원 정확 계산(`_4_lineup_exact`).
# 사용자 10-27: 세 가지 다 3번 10부 방식으로, 빠지면 손해도 정확 계산. 아래 `*_x` 가 그것(예전 함수는 6번 0부 (1-3) 이 써서 그대로 둠).
LEAGUE_CODE = -1          # '리그 평균 타자'(빠지면 손해의 대체 선수가 없을 때) — 정확 계산용 가짜 코드(주루 · 병살 · 고의4구는 리그 값)


def lineup_vectors_x(SEA, S, cands, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, X, stadium, fatigue=True):
    """`lineup_vectors` 의 3번 10부 판 — 상대 불펜 · 무게는 같고(그날 명단 전원 · 타자 손별 확률 모형), 벡터는 `SL.batter_vectors_x`(구장 · 개인 좌우)."""
    import _4_pen_pick as PP
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean()) if len(SEA.prior) else 0.57
    cands = [int(c) for c in cands if SS.has_rec(S, c, "b")]
    side = SS.Side(opp, [], opp_sp, [])
    inf = PP.pen_side(side, S, opp_roster_p, B, SEA.season, date=date, fatigue=fatigue)
    pw = PP.pen_weights(M, inf, side.pen, PP.hp_at(B, SEA.season, S), ctx) if side.pen else None
    return SL.batter_vectors_x(SEA, S, cands, opp_sp, side.pen, home, s_share, opp, X, stadium, pen_w=pw), side.pen


def engine_x(SEA, S, vec, RR, X):
    """벡터 → (개인화 마르코프 행렬 {코드: 행렬}, 주자 신원 정확 계산기). 리그 평균 타자(`LEAGUE_CODE`)를 하나 더 넣음."""
    import _4_lineup_exact as LX
    L = S["V"]["league"]
    vec = {**{int(c): v for c, v in vec.items()}, LEAGUE_CODE: L / L.sum()}
    Mk = SL.markov_tables(SEA)
    mats = {c: SL.player_matrix_x(v, Mk, SEA, c, X) for c, v in vec.items()}
    return mats, LX.Exact(SEA, vec, RR, X)


def optimal_lineup_x(SEA, S, LU, cands, vec, date, RR, X, top_k=3, min_pos=5, min_share=0.10, eng=None):
    """최적 라인업(처방) — `SL.one_game_x` 와 같은 고르기: 수비 자리를 채우는 9명 조합을 간단 타순(출루 순) 개인화 마르코프로 걸러 상위 top_k,
    조합마다 9! 개인화 마르코프 상위 `SL.N_EXACT` 개 타순을 주자 신원 정확 계산으로 다시 봐서 가장 높은 것. 반환 dict(타순 · 위치 · 기대득점 · 분포 · 조합수) 또는 None."""
    mats, EX = eng or engine_x(SEA, S, vec, RR, X)
    cands = [int(c) for c in cands if int(c) in mats and int(c) != LEAGUE_CODE]
    el = LV.eligibility(LU, date, cands, min_pos, min_share)
    C = LV._combos(cands, el)
    if not C:
        return None
    quick = sorted(((SL.runs_of([mats[c] for c in sorted(k, key=lambda c: -vec[c][SL.OB].sum())]), k) for k in C), key=lambda t: -t[0])
    best = None
    for _, k in quick[:top_k]:
        nine = list(k)
        for o in SL._top_orders([mats[c] for c in nine], SL.N_EXACT):
            lu = [nine[i] for i in o]
            r, d = EX.expected(lu)
            if best is None or r > best[1]:
                best = (lu, r, d, C[k])
    return {"타순": best[0], "위치": {v: k for k, v in best[3].items()}, "기대득점": best[1], "분포": best[2], "조합수": len(C)}


def markov_of_x(SEA, S, lineup, vec, RR, X, eng=None):
    """라인업(코드 9)의 9이닝 기대득점 · 분포 — 주자 신원 정확 계산(3번 10부 ④ · ⑥ 과 같은 값). 벡터 없는 선수가 있으면 None."""
    if not lineup or any(c is None or int(c) not in vec for c in lineup):
        return None
    _, EX = eng or engine_x(SEA, S, vec, RR, X)
    r, d = EX.expected([int(c) for c in lineup])
    return {"기대득점": r, "분포": d}


def importance_x(SEA, S, LU, lineup, cands, vec, date, RR, X, min_pos=5, min_share=0.10, eng=None):
    """'빠지면 손해인 타자' 의 3번 10부 판 — `importance` 와 같은 규칙(같은 자리를 맡을 수 있는 라인업 밖 후보 중 가장 좋은 선수, 없으면 리그 평균 타자)이고
    기대득점은 모두 주자 신원 정확 계산(사용자 10-27). 손해 큰 순."""
    mats, EX = eng or engine_x(SEA, S, vec, RR, X)
    lineup = [int(c) for c in lineup]
    if any(c not in mats for c in lineup):
        return pd.DataFrame()
    base, _ = EX.expected(lineup)
    pool = [int(c) for c in cands if int(c) in mats and int(c) not in lineup and int(c) != LEAGUE_CODE]
    el = LV.eligibility(LU, date, list(set(pool) | set(lineup)), min_pos, min_share)
    rows = []
    for i, c in enumerate(lineup):
        pos_c = el.get(c, set())
        bench = [b for b in pool if not pos_c or (el.get(b, set()) & pos_c)]
        best, who = None, "리그 평균 타자"
        for b in bench:
            r, _ = EX.expected([x if j != i else b for j, x in enumerate(lineup)])
            if best is None or r > best:
                best, who = r, SEA.names.get(b, str(b))
        if best is None:
            best, _ = EX.expected([x if j != i else LEAGUE_CODE for j, x in enumerate(lineup)])
        st = SS.vec_stats(vec[c])
        rows.append({"타순": i + 1, "선수": SEA.names.get(c, str(c)), "맡는 자리": " ".join(SL.POS.get(p, "?") for p in sorted(pos_c)) or "—",
                     "대체 선수": who, "빠지면 기대득점": round(best, 3), "손해(점/경기)": round(base - best, 3),
                     "타율": round(st["타율"], 3), "출루율": round(st["출루율"], 3), "장타율": round(st["장타율"], 3),
                     "홈런%": round(st["홈런%"], 2), "삼진%": round(st["삼진%"], 2), "볼넷%": round(st["볼넷%"], 2)})
    out = pd.DataFrame(rows).sort_values("손해(점/경기)", ascending=False).reset_index(drop=True)
    out.attrs["기대득점"] = base
    return out

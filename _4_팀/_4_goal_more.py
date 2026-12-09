"""
100승 목표 — 더한 계산 (2026-11-15 사용자 "다 너의 의견대로")
====================================================================================================
`_4_goal100.py` 는 그대로 두고(그 파일의 일부 함수 소스가 저장 열쇠라 고치면 다시 계산), 4번 노트북에 새로 넣은 계산을 여기에 모읍니다.

  resplit          선발 · 구원 몫을 2번 53부 책임 규칙으로 — 선발이 남긴 주자가 뒤 투수에게서 들어온 점수 중 '받은 투수 몫' 은 구원 쪽으로(5부)
  extra_more       6부 더한 값에 대주자 가치(2번 54부) · 승계 주자 막음(2번 53부)
  best_seasons     득실비 상위 팀-시즌과 견주기(3부)
  flow / close_table / opp_table     접전 · 흐름 · 상대별(8부)
  one_page / next_page               한 장 요약(정리)

2번 결과(CSV)는 읽기만 합니다 — 없으면 그 계산은 건너뛰고 예전 값 그대로 둡니다.
"""

import glob
import os

import numpy as np
import pandas as pd

import _4_adjusted as _adj        # 11-22 — 승률(9.21(a) · 리그규정 제2조)도 `_4_adjusted.kbo_rate`(분수 그대로) — round() 는 짝수 쪽 반올림
import _4_csv_stamp as CSV_STAMP   # 12-04 사용자 5 — 읽는 2번 CSV 마다 만든 코드 지문 견주기(다르면 경고 줄 + 알림 CSV, 계속 돎)
import _1_eta as ETA               # 12-05 사용자 답 4 — 58부 CSV 가 없거나 다를 때 알림 한 줄(`ETA.alert_note`)

GAMES = 144
MOVED_CSV = "승계주자_옮긴실점.csv"         # 2번 53부 — 받은 투수 몫이 된 실점 하나 = 한 줄(game_id · 던진팀 · 공식 · 조정 · 자책)
IH_CSV = "승계주자_조정자책.csv"            # 2번 53부 — 투수 × 시즌(pcode · 승계주자 · 승계득점 · 기대)
PR_CSV = "대주자_교체.csv"                 # 2번 54부 — 대주자 교체 하나 = 한 줄(대주자코드 · 가치)
BLAME_KEYS = {"팀별": "58부 감독책임 팀별", "투수별": "58부 감독책임 투수별"}      # 12-05 사용자 답 4 — 2번 58부 감독 책임 횟수 CSV(`_4_csv_stamp` 대응표 이름)


def _digits(s):
    return pd.Series(s).astype(str).str.extract(r"(\d+)")[0].to_numpy()


# ------------------------------------------------------------ 감독 책임 팀별 · 투수별 횟수 — 2번 58부(12-05 사용자 답 4)
def blame_csv(out_dir, which, seasons):
    """58부 CSV 경로 — `결과/2_감독책임_{팀별|투수별}_{첫 시즌}_{끝 시즌}.csv`(2 · 4번이 같은 이름)."""
    ss = sorted(str(s) for s in seasons)
    return os.path.join(out_dir, f"2_감독책임_{which}_{ss[0]}_{ss[-1]}.csv")


def blame_counts(out_dir, rar, seasons):
    """4번 16부 — 감독 책임 팀별 · 투수별 횟수를 2번 58부 CSV 에서 읽음. 반환 (팀별, 투수별).
    CSV 가 없으면 이 셀에서 계산한 표(`rar`)를 쓰고 알림(경고 줄 + `결과/_실행알림.csv`). 있으면 지문을 견주고(`_4_csv_stamp.warn`),
    이 셀에서 계산한 표와 숫자가 다르면 알림(어느 쪽이 맞는지 가리지 않음 — 2번 · 4번을 같은 자료로 다시 돌리면 같아짐)."""
    mb = rar["감독 책임"]
    own = {"팀별": mb["팀별 횟수"].reset_index(), "투수별": mb["투수별 횟수"].reset_index(drop=True)}
    out = []
    for which in ("팀별", "투수별"):
        f, key = blame_csv(out_dir, which, seasons), BLAME_KEYS[which]
        if not os.path.exists(f):
            other = sorted(os.path.basename(p) for p in glob.glob(os.path.join(glob.escape(out_dir), f"2_감독책임_{which}_*.csv")) if not p.endswith(CSV_STAMP.SUFFIX))
            msg = (f"{os.path.basename(f)} 가 없어 이 셀에서 계산한 표를 씀 — " +
                   (f"시즌 범위가 다른 파일만 있음 {other}(2번 SEASONS_ALL 과 4번 SEASONS 를 맞춰 주세요)" if other else "2번 58부를 돌리면 생김"))
            print(f"⚠️ 알림 — 4번 16부 감독 책임 {which}: {msg}")
            ETA.alert_note("_4_goal_100wins", msg, first=f"16부 감독 책임 {which}")
            out.append(own[which])
            continue
        CSV_STAMP.warn(f, key, where=f"4번 16부 감독 책임 {which}")
        t = pd.read_csv(f, dtype={"season": str, "field_team": str}, encoding="utf-8-sig")
        b = own[which].copy()
        if "season" in b.columns:
            b["season"] = b.season.astype(str)
        k = ["season", "field_team"] if which == "팀별" else ["pit"]      # 12-05 묶음 3 리뷰 — 투수 코드(pit)까지 견줌 · 줄 순서와 무관하게(열쇠로 정렬)
        def _norm(z):
            z = z.copy()
            if "pit" in z.columns:
                z["pit"] = pd.to_numeric(z.pit, errors="coerce").astype(float)
            return z.sort_values(k).reset_index(drop=True)
        a, bb = _norm(t), _norm(b)
        same = list(a.columns) == list(bb.columns) and len(a) == len(bb) and all(
            a[c].astype(str).tolist() == bb[c].astype(str).tolist() for c in a.columns if c not in ("이름", "팀"))      # 이름(가장 최근 이름) · 팀 글은 표시용
        if not same:
            msg = f"{os.path.basename(f)}(2번 58부) 와 이 셀에서 방금 계산한 표가 다름 — 이 셀 계산값을 보여 줌(CSV 가 옛 것일 수 있음 · 2번 58부를 다시 돌리면 같아짐)"
            print(f"⚠️ 알림 — 4번 16부 감독 책임 {which}: {msg}")
            ETA.alert_note("_4_goal_100wins", msg, first=f"16부 감독 책임 {which}")
            out.append(b)
            continue
        out.append(t)
    return tuple(out)


# ------------------------------------------------------------ 선발 · 구원 몫 — 53부 책임 규칙(5부)
def moved_runs(out_dir):
    """2번 53부가 저장한 '받은 투수 몫이 된 실점' 표. 없으면 None."""
    f = os.path.join(out_dir, MOVED_CSV)
    if not os.path.exists(f):
        return None
    CSV_STAMP.warn(f, "53부 옮긴실점", where="4번 moved_runs")        # 12-04 사용자 5
    m = pd.read_csv(f, dtype=str)
    return m if {"game_id", "공식", "조정"} <= set(m.columns) else None


def resplit(tg, box, mv):
    """팀-경기 표의 선발엔진 · 구원엔진을 책임 규칙으로 다시 나눔. 반환 (tg, 시즌 × 팀 표).
    예전: 엔진 기준 실점 × (선발 공식 실점 ÷ 투수 공식 실점).
    지금: 선발 공식 실점에서 '선발이 남긴 주자가 뒤 투수에게서 들어온 점수 중 받은 투수 몫'(2번 53부 `IH_RULE`)을 뺀 뒤 같은 비율.
          구원끼리 옮긴 점수는 선발 · 구원 합에 닿지 않아 안 봅니다. 팀 실점 합은 그대로(선발 → 구원으로 옮기기만 함)."""
    g = tg.copy()
    b = box[box["role"] == "선발"]
    st = dict(zip(zip(b["game_id"].astype(str), _digits(b["pcode"])), b["team"]))        # (경기, 선발 코드) → 박스 팀 코드
    m = mv[mv["공식"] != mv["조정"]]
    hit = pd.Series([st.get(k) for k in zip(m["game_id"].astype(str), _digits(m["공식"]))], index=m.index)
    cnt = m[hit.notna()].assign(team=hit[hit.notna()]).groupby(["game_id", "team"]).size()
    code_of = box.drop_duplicates(["game_id", "team"])
    import _4_goal100 as G
    nm = code_of["team"].map(G.TEAM_NAME).fillna(code_of["team"])
    key = dict(zip(zip(code_of["game_id"].astype(str), nm), code_of["team"]))
    mvd = np.array([float(cnt.get((gid, key.get((gid, t))), 0)) for gid, t in zip(g["game_id"].astype(str), g["팀"])])
    g["선발→구원 옮긴 실점"] = np.minimum(mvd, g["선발실점"].to_numpy(float))
    sr = g["선발실점"].to_numpy(float) - g["선발→구원 옮긴 실점"].to_numpy(float)
    tot = g["투수실점"].to_numpy(float)
    share = np.where(tot > 0, sr / np.where(tot > 0, tot, 1), g["선발아웃"] / g["아웃"].where(g["아웃"] > 0, 1))
    old = g["선발엔진"].to_numpy(float)
    g["선발엔진"] = g["엔진실점"] * share
    g["구원엔진"] = g["엔진실점"] - g["선발엔진"]
    t = g.assign(_old=old).groupby(["시즌", "팀"]).agg(옮긴실점=("선발→구원 옮긴 실점", "sum"), 선발_예전=("_old", "sum"), 선발_지금=("선발엔진", "sum"),
                                                     구원_지금=("구원엔진", "sum"), 실점=("엔진실점", "sum")).reset_index()
    t["구원_예전"] = t["실점"] - t["선발_예전"]
    return g, t


def resplit_view(t, team):
    """`resplit` 의 시즌 × 팀 표 → 그 팀의 시즌마다 한 줄(리그 합도 같이)."""
    lg = t.groupby("시즌")[["옮긴실점", "선발_예전", "선발_지금"]].sum()
    me = t[t["팀"] == team].set_index("시즌")
    return pd.DataFrame({"리그 옮긴 실점": lg["옮긴실점"].astype(int), f"{team} 옮긴 실점": me["옮긴실점"].astype(int),
                         f"{team} 선발 몫(예전)": me["선발_예전"].round(1), f"{team} 선발 몫(책임 규칙)": me["선발_지금"].round(1),
                         f"{team} 구원 몫(예전)": me["구원_예전"].round(1), f"{team} 구원 몫(책임 규칙)": me["구원_지금"].round(1)}).reset_index()


# ------------------------------------------------------------ 6부 더한 값 — 대주자 · 승계 주자
def extra_more(out_dir, ext, pc, team):
    """`G.extra_values` 의 표(ext — pc 와 같은 줄 순서)에 두 열을 더 붙임. 반환 (표, 못 읽은 파일 안내).
        대주자(점)         2번 54부 `대주자_교체.csv` 의 가치 합(대주자로 나가 실제 득점 − 원래 주자였어도 득점할 확률) — 타자 줄
        승계 주자 막음(점)  2번 53부 `승계주자_조정자책.csv` 의 기대 − 승계득점(물려받은 주자를 리그 기대보다 덜 들여보낸 점수, + 가 좋은 쪽) — 투수(물량이 큰 줄에)
    '더한 값(점)' · '④ + 더한 값' 을 다시 더합니다."""
    t = ext.copy()
    code = pd.Series(_digits(pc["코드"]), index=pc.index).reindex(t.index)
    miss = []
    t["대주자(점)"], t["승계 주자 막음(점)"] = np.nan, np.nan
    f = os.path.join(out_dir, PR_CSV)
    if os.path.exists(f):
        CSV_STAMP.warn(f, "54부 대주자", where="4번 extra_more 대주자")      # 12-04 사용자 5
        r = pd.read_csv(f, dtype={"대주자코드": str, "season": str})
        r = r[r["팀"] == team]
        m = r.groupby(["season", "대주자코드"])["가치"].sum().to_dict()
        bat = t["구분"] == "타자"
        t.loc[bat, "대주자(점)"] = [m.get((s_, c_), 0.0) for s_, c_ in zip(t.loc[bat, "시즌"].astype(str), code[bat])]
    else:
        miss.append(f"{PR_CSV} (2번 54부)")
    f = os.path.join(out_dir, IH_CSV)
    if os.path.exists(f):
        CSV_STAMP.warn(f, "53부 승계주자", where="4번 extra_more 승계 주자")    # 12-04 사용자 5
    r = pd.read_csv(f, dtype={"pcode": str, "season": str}) if os.path.exists(f) else None
    if r is not None and "pcode" in r.columns:
        r = r[r["팀"] == team]
        m = (r["기대"] - r["승계득점"]).groupby([r["season"], _digits(r["pcode"])]).sum().to_dict()
        pit = t[t["구분"] != "타자"]
        top = pit.assign(_c=code[pit.index]).sort_values("물량", ascending=False).drop_duplicates(["시즌", "_c"]).index
        t.loc[top, "승계 주자 막음(점)"] = [m.get((s_, c_), np.nan) for s_, c_ in zip(t.loc[top, "시즌"].astype(str), code[top])]
    else:
        miss.append(f"{IH_CSV} 의 pcode 열 (2번 53부 — 11-15 판으로 다시 돌려야 생김)")
    ex = [c for c in ("주루(점)", "실책(점)", "폭투(점)", "폭투 · 포일 막음(점)", "대주자(점)", "승계 주자 막음(점)") if c in t.columns]
    base = [c for c in t.columns if c.startswith("같은 자리 주전 평균 대비(④)")]
    t["더한 값(점)"] = t[ex].fillna(0).sum(axis=1)
    if base:
        t["④ + 더한 값"] = t[base[0]] + t["더한 값(점)"]
    keep = [c for c in t.columns if c not in ex + ["더한 값(점)", "④ + 더한 값"]] + ex + ["더한 값(점)"] + (["④ + 더한 값"] if base else [])
    return t[keep], miss


# ------------------------------------------------------------ 최고 팀-시즌과 견주기(3부)
def best_seasons(ts, x, team, G, top=5, goal=100, games=GAMES):
    """다른 팀의 득실비 상위 `top` 팀-시즌(+ 최다 승 팀-시즌) + 그 팀의 시즌마다 — 승패 · 득실비 · 기대 승 · 100승 필요 득실비까지 · 부문별 평균 대비(점, 그 팀 구장 · 144경기).
    시즌마다 득점 수준이 달라 득점 · 실점은 지수(리그 평균 = 1)로 견줍니다. 반환 (표, 그 팀 마지막 시즌과의 차이 표)."""
    t = ts.sort_values("득실비", ascending=False).reset_index(drop=True)
    t["순위"] = np.arange(1, len(t) + 1)
    other = t[t["팀"] != team]
    pick = pd.concat([other.head(top), other.sort_values("승", ascending=False).head(1), t[t["팀"] == team]]).drop_duplicates(["시즌", "팀"])
    pick = pick.sort_values("순위")
    gaps = {tm: G.gap_table(ts, tm, x, games=games) for tm in pick["팀"].unique()}
    rows = []
    for r in pick.itertuples(index=False):
        d = dict(zip(pick.columns, r))
        xs = G.x_of(x, d["시즌"])
        k = games / d["경기"]
        dr = (d["승"] + d["패"]) / d["경기"]
        need = G.need_ratio(G.goal_wpct(goal, games, d["무"] / d["경기"]), xs)
        gp = gaps[d["팀"]]
        gp = gp[gp["시즌"] == d["시즌"]].set_index("부문")
        row = {"팀-시즌": f"{d['시즌']} {d['팀']}", "득실비 순위": f"{d['순위']}/{len(t)}", "승": d["승"], "패": d["패"], "무": d["무"], "승률": _adj.kbo_rate(_adj.Fraction(int(d["승"]), int(d["승"] + d["패"]))) if d["승"] + d["패"] else round(d["승률"], 3),
               "득점지수": round(d["득점지수"], 3), "실점지수": round(d["실점지수"], 3), "득실비": round(d["득실비"], 3),
               f"기대 승({games})": round(float(G.pythag(d["득점"] * k, d["실점"] * k, xs)) * dr * games, 3),
               f"{goal}승 필요 득실비": round(need, 3), "필요 득실비의 %": round(d["득실비"] / need * 100, 1)}
        for p in gp.index:
            if p != "합계":
                row[f"{p} 평균 대비(점)"] = int(gp.loc[p, "평균 대비(점)"])
        row["세 부문 합(점)"] = int(gp.loc["합계", "평균 대비(점)"]) if "합계" in gp.index else np.nan
        row["_me"] = d["팀"] == team
        rows.append(row)
    T = pd.DataFrame(rows)
    pc = [c for c in T.columns if c.endswith("평균 대비(점)")] + ["세 부문 합(점)"]
    last = max(ts.loc[ts["팀"] == team, "시즌"])
    me = T[T["팀-시즌"] == f"{last} {team}"].iloc[0]
    D = T[~T["_me"]][["팀-시즌", "득실비"] + pc].copy()
    for c in pc:
        D[c] = D[c] - me[c]
    D = D.rename(columns={c: c.replace("평균 대비(점)", f"— {last} {team} 보다(점)").replace("세 부문 합(점)", f"세 부문 합 — {last} {team} 보다(점)") for c in pc})
    return T.drop(columns="_me"), D.reset_index(drop=True)


# ------------------------------------------------------------ 접전 · 흐름 · 상대별(8부)
def flow(pa, tg):
    """타석표(3번 `pa_table` — game_id · pa_no · inning · bat_team · runs) → 팀-경기마다 점수 흐름.
    열: 선취(먼저 점수를 냄) · 앞선적 · 뒤진적 · 최대리드 · 최대열세 · n회끝(6 · 7 · 8회가 끝났을 때 +1 앞섬 / 0 동점 / −1 뒤짐) · 연장.
    타석표의 득점 합이 그 경기 최종 점수와 다른 경기는 뺍니다(반환 표의 '흐름' = False)."""
    p = pa[["game_id", "pa_no", "inning", "bat_team", "home_team", "away_team", "runs"]].copy()
    p["game_id"] = p["game_id"].astype(str)
    p = p.sort_values(["game_id", "pa_no"], kind="stable")
    home = p["bat_team"] == p["home_team"]
    p["_h"] = np.where(home, p["runs"], 0)
    p["_a"] = np.where(home, 0, p["runs"])
    p["ch"], p["ca"] = p.groupby("game_id")["_h"].cumsum(), p.groupby("game_id")["_a"].cumsum()
    p["d"] = p["ch"] - p["ca"]                                # 홈 팀 쪽에서 본 점수 차
    g = p.groupby("game_id")
    first = p[p["runs"] > 0].groupby("game_id").head(1).set_index("game_id")
    F = pd.DataFrame({"home": g["home_team"].first(), "away": g["away_team"].first(), "mx": g["d"].max().clip(lower=0), "mn": g["d"].min().clip(upper=0),
                      "inn": g["inning"].max(), "fh": g["ch"].last(), "fa": g["ca"].last()})
    F["first"] = first["bat_team"].reindex(F.index)
    for k in (6, 7, 8):
        e = p[p["inning"] <= k].groupby("game_id")["d"].last()
        F[f"e{k}"] = np.sign(e.reindex(F.index)).where(F["inn"] > k if k < 9 else True)       # k 회 뒤에도 경기가 이어진 경우만
    rows = []
    for side, sgn in (("home", 1), ("away", -1)):
        rows.append(pd.DataFrame({"game_id": F.index, "팀": F[side].to_numpy(), "선취": (F["first"] == F[side]).to_numpy(),
                                  "무득점경기": F["first"].isna().to_numpy(),
                                  "최대리드": (F["mx"] if sgn > 0 else -F["mn"]).to_numpy(), "최대열세": (-F["mn"] if sgn > 0 else F["mx"]).to_numpy(),
                                  **{f"{k}회끝": (F[f"e{k}"] * sgn).to_numpy() for k in (6, 7, 8)},
                                  "연장": (F["inn"] >= 10).to_numpy(), "_rs": (F["fh"] if sgn > 0 else F["fa"]).to_numpy()}))
    X = pd.concat(rows, ignore_index=True)
    X["앞선적"], X["뒤진적"] = X["최대리드"] > 0, X["최대열세"] > 0
    t = tg.assign(game_id=tg["game_id"].astype(str)).merge(X, on=["game_id", "팀"], how="left")
    t["흐름"] = t["_rs"].notna() & (t["_rs"] == t["득점"])
    return t.drop(columns="_rs")


def _bucket(t, mask, team):
    """묶음 하나 — 그 팀과 리그(전 팀)의 승 · 패 · 무 · 승률."""
    q = t[mask]
    me = q[q["팀"] == team]
    w, l, d = int(me["승"].sum()), int(me["패"].sum()), int(me["무"].sum())
    lw, ll = int(q["승"].sum()), int(q["패"].sum())
    p = w / (w + l) if w + l else np.nan
    lp = lw / (lw + ll) if lw + ll else np.nan
    return {"경기": len(me), "승": w, "패": l, "무": d, "승률": p, "리그 승률": lp, "리그였다면(승)": (p - lp) * (w + l) if w + l else 0.0}


def close_table(fl, team):
    """접전 · 흐름 — 시즌 × 묶음(긴 표). '리그 승률' = 같은 시즌 전 팀이 그 상황에서 거둔 승률, '리그였다면(승)' = (그 팀 승률 − 리그 승률) × 결정 경기
    (+ 면 그 상황에서 리그 평균보다 더 이긴 승수). 점수 차 묶음은 리그 승률이 늘 .500 이라(한 경기에 승 · 패가 하나씩) 그 팀 승률만 봅니다."""
    m = (fl["득점"] - fl["실점"]).abs()
    ok = fl["흐름"]
    B = [("점수 차", "1점 차", m == 1), ("점수 차", "2점 차", m == 2), ("점수 차", "3 ~ 4점 차", m.between(3, 4)), ("점수 차", "5점 이상", m >= 5),
         ("홈 / 원정", "홈", fl["홈원정"] == "홈"), ("홈 / 원정", "원정", fl["홈원정"] == "원정"),
         ("연장", "연장", ok & (fl["연장"] == True)), ("연장", "9회 안", ok & (fl["연장"] == False)),            # noqa: E712
         ("선취점", "먼저 냄", ok & (fl["선취"] == True)), ("선취점", "먼저 줌", ok & (fl["선취"] == False) & (fl["무득점경기"] == False))]      # noqa: E712
    for k in (6, 7, 8):
        for v, nm in ((1, "앞섬"), (0, "동점"), (-1, "뒤짐")):
            B.append((f"{k}회 끝", nm, ok & (fl[f"{k}회끝"] == v)))
    B += [("역전", "앞선 적 있는 경기(진 것 = 역전패)", ok & fl["앞선적"].fillna(False)), ("역전", "뒤진 적 있는 경기(이긴 것 = 역전승)", ok & fl["뒤진적"].fillna(False)),
          ("역전", "3점 이상 앞선 적", ok & (fl["최대리드"] >= 3)), ("역전", "3점 이상 뒤진 적", ok & (fl["최대열세"] >= 3))]
    rows = []
    for sn, t in list(fl.groupby("시즌")) + [("합", fl)]:
        for grp, nm, mask in B:
            rows.append({"시즌": sn, "묶음": grp, "구분": nm, **_bucket(t, mask.reindex(t.index), team)})
    return pd.DataFrame(rows)


def close_view(T, grp, vs_league=True):
    """`close_table` 의 한 묶음을 구분(행) × 시즌(열)으로 — '승-패 .승률' (+ 리그 승률 · 리그였다면 승)."""
    q = T[T["묶음"] == grp]

    def cell(r):
        if r["승"] + r["패"] == 0:
            return "—"
        s = f"{r['승']}-{r['패']}" + (f"-{r['무']}" if r["무"] else "") + f" {r['승률']:.3f}"
        return s + (f" (리그 {r['리그 승률']:.3f} · {r['리그였다면(승)']:+.1f}승)" if vs_league else "")

    order = list(dict.fromkeys(q["구분"]))
    return q.assign(_c=q.apply(cell, axis=1)).pivot(index="구분", columns="시즌", values="_c").reindex(order)


def close_carry(fl):
    """접전 · 흐름 성적이 다음 해로 이어지나 — 전 팀-시즌의 그 승률과 같은 팀 다음 시즌 승률의 상관(팀-짝 수). 0 에 가까우면 그해 결과일 뿐."""
    m = (fl["득점"] - fl["실점"]).abs()
    ok = fl["흐름"]
    items = [("1점 차 승률", m == 1), ("7회 끝 앞선 경기 승률", ok & (fl["7회끝"] == 1)), ("7회 끝 뒤진 경기 승률", ok & (fl["7회끝"] == -1)),
             ("앞선 적 있는 경기 승률", ok & fl["앞선적"].fillna(False)), ("연장 승률", ok & (fl["연장"] == True)), ("전체 승률", m >= 0)]      # noqa: E712
    rows = []
    for nm, mask in items:
        q = fl[mask].groupby(["시즌", "팀"])[["승", "패"]].sum()
        p = (q["승"] / (q["승"] + q["패"])).rename("p").reset_index()
        p["다음"] = (p["시즌"].astype(int) + 1).astype(str)
        z = p.merge(p[["시즌", "팀", "p"]].rename(columns={"시즌": "다음", "p": "p2"}), on=["다음", "팀"]).dropna()
        rows.append({"성적": nm, "다음 해 상관": round(float(z["p"].corr(z["p2"])), 3) if len(z) > 2 else np.nan, "팀-짝": len(z),
                     "팀-시즌 사이 흩어짐(표준편차)": round(float(p["p"].std()), 3)})
    return pd.DataFrame(rows)


def opp_table(tg, team, x, G, games=GAMES):
    """상대 팀별 — 시즌 × 상대: 경기 · 승 · 패 · 무 · 득점 · 실점(엔진 기준) · 득실점 기대 승 · 초과 승(실제 승 − 기대 승). 반환 (긴 표, 상대 × 시즌 '승-패-무' 표)."""
    q = tg[tg["팀"] == team]
    rc, ac = ("엔진득점", "엔진실점") if "엔진득점" in q.columns else ("득점", "실점")
    rows = []
    for (sn, op), t in q.groupby(["시즌", "상대"]):
        w, l, d = int(t["승"].sum()), int(t["패"].sum()), int(t["무"].sum())
        rs, ra = float(t[rc].sum()), float(t[ac].sum())
        ew = float(G.pythag(rs, ra, G.x_of(x, sn))) * (w + l) if ra > 0 else np.nan
        rows.append({"시즌": sn, "상대": op, "경기": len(t), "승": w, "패": l, "무": d, "승률": w / (w + l) if w + l else np.nan,
                     "득점": round(rs, 1), "실점": round(ra, 1), "득실차": round(rs - ra, 1), "기대 승": round(ew, 2), "초과 승": round(w - ew, 2)})
    L = pd.DataFrame(rows)
    P = L.assign(_c=L["승"].astype(str) + "-" + L["패"].astype(str) + "-" + L["무"].astype(str)).pivot(index="상대", columns="시즌", values="_c")
    tot = L.groupby("상대").agg(승=("승", "sum"), 패=("패", "sum"), 무=("무", "sum"), 득실차=("득실차", "sum"), 기대승=("기대 승", "sum"), 초과승=("초과 승", "sum"))
    P["합"] = tot["승"].astype(str) + "-" + tot["패"].astype(str) + "-" + tot["무"].astype(str)
    P["합 승률"] = _adj.kbo_rate(_adj.kbo_frac(tot["승"], tot["승"] + tot["패"]))
    P["합 득실차(엔진)"] = tot["득실차"].round(1)
    P["합 초과 승"] = tot["초과승"].round(2)
    return L, P.sort_values("합 승률")


# ------------------------------------------------------------ 한 장 요약(정리)
def one_page(st, gap, close=None, review=None, goal=100, games=GAMES):
    """시즌마다 한 줄씩 내려가는 폭포 표(열 = 시즌) — 리그 평균 팀에서 출발해 부문별 몫 · 운 · 실제 승 · 100승까지.
    st = `G.team_status`, gap = `G.gap_table`, close = `close_table`, review = `_4_review.season_summary`(없으면 그 줄은 뺌)."""
    S = st.set_index("시즌")
    out = {}
    for sn in S.index:
        g = gap[gap["시즌"] == sn].set_index("부문")
        ew, aw = float(S.loc[sn, f"기대 승({games})"]), float(S.loc[sn, f"실제 승({games} 환산)"])
        tot = float(g.loc["합계", "평균 대비(승)"])
        parts = [(p, float(g.loc[p, "평균 대비(승)"])) for p in g.index if p != "합계"]
        col = {"리그 평균 팀(그 시즌 득실점 · 그 구장)": round(ew - tot, 1)}
        for p, v in parts:
            col[f"+ {p}(평균 대비 승)"] = round(v, 1)
        col["+ 겹치는 몫(세 부문을 한꺼번에 바꿀 때의 차이)"] = round(tot - sum(v for _, v in parts), 1)
        col["= 득실점 기대 승"] = round(ew, 1)
        col["+ 운(초과 승 — 득실점으로 설명 안 되는 승)"] = round(aw - ew, 1)
        col["= 실제 승"] = round(aw, 1)
        col[f"{goal}승까지(승)"] = round(goal - aw, 1)
        col[f"{goal}승까지 필요한 득실차(점)"] = int(S.loc[sn, "필요 득실차 증가(점)"])
        col["  부문 평균 대비(점) — " + " · ".join(p for p, _ in parts)] = " · ".join(f"{int(g.loc[p, '평균 대비(점)']):+d}" for p, _ in parts)
        col["  한 점 차"] = S.loc[sn, "한 점 차"]
        if close is not None:
            c = close[(close["시즌"] == sn)].set_index(["묶음", "구분"])
            for k, lab in ((("7회 끝", "앞섬"), "  7회 끝 앞선 경기"), (("역전", "앞선 적 있는 경기(진 것 = 역전패)"), "  역전패(앞선 적 있는데 짐)")):
                if k in c.index:
                    r = c.loc[k]
                    col[lab] = (f"{r['승']}-{r['패']} (리그 평균보다 {r['리그였다면(승)']:+.1f}승)" if lab.startswith("  7") else f"{r['패']}패 (리그 평균보다 {r['리그였다면(승)']:+.1f}승)")
        if review is not None and len(review):
            rv = review.assign(시즌=review["시즌"].astype(str)).set_index("시즌")
            if sn in rv.index:
                col["  복기 — 판단을 바꿨다면 이겼을 경기(위쪽 끝)"] = int(rv.loc[sn, "이겼을 경기"])
                col["  복기 승(실제 승 + 이겼을 경기)"] = int(rv.loc[sn, "복기 승"])
        out[sn] = {k: (f"{v:+.1f}" if k.startswith("+") else f"{v:.1f}") if isinstance(v, float) else str(v) for k, v in col.items()}
    return pd.DataFrame(out)


def next_page(ny, rp_sum=None, summ=None, goal=100):
    """다음 해 — 출발점마다 기대 승과 100승까지. ny = `G.next_year`, rp_sum = `G.roster_projection` 의 둘째 표, summ = `G.engine_summary`."""
    rows = []
    for r in ny[ny["가정"] == "b 그대로"].itertuples(index=False):
        d = dict(zip(ny.columns, r))
        rows.append({"출발점": f"기준선 — {d['출발점']}(보강 없이 흘러감)", "기대 승": round(float(d["기준선 승"]), 1)})
    if rp_sum is not None:
        for r in rp_sum.itertuples(index=False):
            d = dict(zip(rp_sum.columns, r))
            rows.append({"출발점": f"로스터 — {d['구성']}", "기대 승": round(float(d["기대 승"]), 1)})
    if summ is not None:
        for r in summ.itertuples(index=False):
            d = dict(zip(summ.columns, r))
            if not str(d["판"]).startswith("바꿈: "):
                rows.append({"출발점": f"엔진으로 굴림 — {d['판']}", "기대 승": round(float(d["기대 승"]), 1)})
    T = pd.DataFrame(rows)
    T[f"{goal}승까지(승)"] = (goal - T["기대 승"]).round(1)
    return T

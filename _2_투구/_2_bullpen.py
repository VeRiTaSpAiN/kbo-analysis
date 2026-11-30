"""
불펜 운용 반영
==============
구원 투수를 등판 시점의 점수 상황으로 분류하고, 실제 경기처럼
상황에 맞는 불펜을 투입해 시뮬레이션합니다.

점수 상태 (수비팀 기준)
    SAVE    리드 1~3점, 8회 1아웃 이후 또는 9회   -> 마무리
    LEAD    그 외 리드                          -> 승리조
    CLOSE   동점 ~ 2점 뒤짐                      -> 추격조
    BEHIND  3점 이상 뒤짐                        -> 패전조

두 가지 경로
------------
1) 마르코프 (타순 전수탐색용)
   상태가 24개(주자 3비트 + 아웃)뿐이라 점수를 담을 수 없습니다.
   점수를 상태에 넣으면 9! 전수탐색이 불가능해집니다.
   대신 **이닝별 점수 상태 확률**을 실측에서 구해 불펜 벡터를 혼합합니다.
       7회 벡터 = 승리조×P(LEAD) + 추격조×P(CLOSE) + 패전조×P(BEHIND) + ...
   MatchupEvaluator 가 이닝별 벡터를 받으므로 구조 변경이 없습니다.

2) 몬테카를로 (1경기 재현용)
   점수를 실제로 추적하며 규칙대로 불펜을 바꿉니다.
   상대 득점은 실측 이닝별 득점 분포에서 뽑습니다.
"""

import numpy as np
import pandas as pd

import _1_namecheck as _nc
from _2_matchup import _vec, starts_table, _pick_starts, log5, linear
from _3_engine import (OUTCOMES, OutsOR, _is_advparams, _norm_params,
                       trans_id_pa)

ROLES = ("마무리", "승리조", "추격조", "패전조")

# 점수 상태 판정 경계 (수비팀 기준 점수차)
SAVE_MAX = 3            # 리드 1~3점이면 세이브 상황
CLOSE_MIN = -2          # 동점 ~ 2점 뒤짐이면 추격


def score_state(diff, inning, outs=0):
    """수비팀 기준 점수차 -> 상태.

    diff: 수비팀 점수 - 공격팀 점수
    세이브 상황은 8회 1아웃 이후 또는 9회 이후에만 성립한다.
    """
    late = (inning > 8) or (inning == 8 and outs >= 1)
    if 1 <= diff <= SAVE_MAX and late:
        return "SAVE"
    if diff >= 1:
        return "LEAD"
    if diff >= CLOSE_MIN:
        return "CLOSE"
    return "BEHIND"


STATE_ROLE = {"SAVE": "마무리", "LEAD": "승리조",
              "CLOSE": "추격조", "BEHIND": "패전조"}


# ------------------------------------------------------ 1. 구원 투수 분류
def appearances(p):
    """구원 등판 목록. 등판 시점의 이닝·아웃·점수차를 붙인다.

    투수 신원은 **코드**(pcode)로 묶습니다 — 이름으로 묶으면 같은 팀 동명이인
    (삼성 이승현 좌완·우완)이 한 투수가 됩니다. pitcher_name 열에는 표시이름
    (동명이인만 코드 뒷자리가 붙은 `_1_namecheck.labels`)이 들어가 박스스코어·
    `_2_matchup.pa_frame` 의 표기와 같습니다.
    """
    need = {"pitcher_role", "is_pitcher_change", "field_team",
            "away_score", "home_score", "half"}
    if not need <= set(p.columns):
        raise ValueError(f"필요 컬럼 누락: {sorted(need - set(p.columns))}")

    d = p.copy()
    for c in ("away_score", "home_score", "inning", "outs"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if "pitcher_code" in d.columns:
        d["pcode"] = _nc.code_str(d["pitcher_code"]).values
        lab = _nc.labels(d, "pitcher")
        d["pitcher_name"] = d["pcode"].map(lab).fillna(d["pitcher_name"])
    else:
        d["pcode"] = d["pitcher_name"]

    # 구원 투수의 첫 투구 = 등판 시점
    rel = d[(d.pitcher_role == "구원")]
    first = (rel.sort_values(["game_id", "inning", "pa_no", "pitch_no_in_pa"])
                .groupby(["game_id", "pcode"], as_index=False).first())
    if "game_date" in first.columns:
        first["game_date"] = first["game_date"].astype(str)

    # half=='T'(초)면 공격이 원정 -> 수비팀은 홈
    home_def = first["half"].eq("T")
    first["diff"] = np.where(home_def,
                             first.home_score - first.away_score,
                             first.away_score - first.home_score)
    first["state"] = [score_state(dd, ii, oo) for dd, ii, oo
                      in zip(first["diff"], first["inning"].fillna(1),
                             first["outs"].fillna(0))]
    cols = ["game_id", "pcode", "pitcher_name", "field_team", "inning",
            "outs", "diff", "state"]
    if "game_date" in first.columns:
        cols.insert(1, "game_date")
    return first[cols]


def saves_from_box(box, app):
    """박스스코어(`_2_kbo_pitching.add_save_hold` 뒤, SV 열)에서 세이브 한 건 = 한 행을
    뽑아 `appearances()` 의 팀 표기·표시이름에 맞춥니다. `classify(saves=)` 입력."""
    if "SV" not in box.columns:
        raise ValueError("box 에 SV 열이 없습니다 — _2_kbo_pitching.add_save_hold(box, pitch_df) 를 먼저 적용하세요")
    b = box[box["SV"] == 1][["game_id", "pcode"]].copy()
    b["pcode"] = _nc.code_str(b["pcode"]).values
    cols = ["game_id", "pcode", "field_team", "pitcher_name"] + (
        ["game_date"] if "game_date" in app.columns else [])
    m = b.merge(app[cols], on=["game_id", "pcode"], how="inner")
    if "game_date" not in m.columns:
        m["game_date"] = m["game_id"].str[:8]
    return m.sort_values(["field_team", "game_date"]).reset_index(drop=True)


def closer_periods(saves, window=4, need=3):
    """팀별 마무리 기간 — 세이브 기록을 날짜순으로 따라가며 '교체' 를 읽습니다.

    saves: DataFrame[field_team, pcode, pitcher_name, game_date] — 세이브 한 건 = 한 행
           (`_2_kbo_pitching.add_save_hold` 의 SV == 1 행).
    규칙: 현재 마무리가 아닌 투수가 팀의 **최근 window(4) 세이브 중 need(3) 개
          이상**을 올리면 그 투수의 첫 세이브 날짜부터 교체. 대타 세이브 1~2개는
          교체로 보지 않습니다. 시즌 첫 마무리도 같은 규칙으로 정합니다(처음으로
          4세이브 중 3개를 채운 투수) — 그 전의 세이브는 어느 기간에도 안 들어갑니다.

    반환: DataFrame[field_team, pcode, 마무리, 시작, 끝, 세이브, 기간내팀세이브]
    """
    rows = []
    for team, g in saves.sort_values("game_date").groupby("field_team"):
        seq = list(zip(g.game_date.astype(str), g.pcode, g.pitcher_name))
        if not seq:
            continue
        # 시즌 첫 마무리도 같은 규칙으로 — 처음으로 '최근 4세이브 중 3개' 를 채운 투수.
        # 그 전의 세이브(개막 직후 대타 세이브 1~2개)는 어느 기간에도 들어가지 않습니다.
        cur, cur_name, s_idx = None, None, 0
        periods = []           # (pcode, name, start_idx, end_idx)
        for i, (dt, pc, nm) in enumerate(seq):
            if pc == cur:
                continue
            lo = max(0, i - window + 1)
            recent = [seq[j][1] for j in range(lo, i + 1)]
            if recent.count(pc) >= need:
                first_i = next(j for j in range(lo, i + 1) if seq[j][1] == pc)
                if cur is not None:
                    periods.append((cur, cur_name, s_idx, first_i - 1))
                cur, cur_name, s_idx = pc, nm, first_i
        if cur is not None:
            periods.append((cur, cur_name, s_idx, len(seq) - 1))
        for pc, nm, a, b in periods:
            chunk = seq[a:b + 1]
            rows.append({"field_team": team, "pcode": pc, "마무리": nm,
                         "시작": chunk[0][0], "끝": chunk[-1][0],
                         "세이브": sum(1 for x in chunk if x[1] == pc),
                         "기간내팀세이브": len(chunk)})
    # 마무리 기간이 하나도 없으면(시즌 초반) 열 이름만 있는 빈 표 — 열이 없으면 classify 의 groupby 가 KeyError
    return pd.DataFrame(rows, columns=["field_team", "pcode", "마무리", "시작", "끝", "세이브", "기간내팀세이브"])


def classify(app, min_app=10, closer_share=0.35, saves=None, window=4, need=3):
    """투수별 역할. 등판 상태의 최빈값으로 정하되 마무리는 따로 본다.

    마무리 (saves 를 넘긴 경우 — 권장):
        세이브 기록(9.19)이 있는 투수는 누구나 마무리 후보이고, 팀 안에서 세이브
        수가 많은 순이 1순위(`마무리순위`)입니다. 시즌 중 마무리가 바뀐 것은
        `closer_periods` 가 일정에서 읽습니다(최근 4세이브 중 3개를 다른 투수가
        올리면 교체). 어느 기간이든 마무리였던 투수가 '마무리' 이고, `마무리기간`
        열에 그 기간이 적힙니다. (LG 2026: 유영찬 4/1~5/8 → 손주영 5/13~)
    마무리 (saves 를 넘기지 않은 경우):
        SAVE 상태 등판 비율이 closer_share 이상인 투수 전원.
    나머지: 등판 상태 최빈값 -> 승리조/추격조/패전조
    """
    key = ["field_team", "pcode"] if "pcode" in app.columns else ["field_team", "pitcher_name"]
    names = app.groupby(key).pitcher_name.last()
    tab = (app.groupby(key + ["state"]).size().unstack(fill_value=0))
    for s in ("SAVE", "LEAD", "CLOSE", "BEHIND"):
        if s not in tab.columns:
            tab[s] = 0
    tab["등판"] = tab[["SAVE", "LEAD", "CLOSE", "BEHIND"]].sum(axis=1)
    tab = tab[tab["등판"] >= min_app].copy()
    tab["SAVE%"] = (tab.SAVE / tab.등판 * 100).round(2)
    tab["세이브"] = 0
    tab["마무리순위"] = ""
    tab["마무리기간"] = ""

    closers = set()
    if saves is not None and len(saves):
        sv = saves.copy()
        if "pcode" not in sv.columns:
            sv["pcode"] = sv["pitcher_name"]
        cnt = sv.groupby(["field_team", "pcode"]).size()
        for k, v in cnt.items():
            if k in tab.index:
                tab.loc[k, "세이브"] = int(v)
        rank = cnt.groupby(level=0).rank(ascending=False, method="min").astype(int)
        for k, v in rank.items():
            if k in tab.index:
                tab.loc[k, "마무리순위"] = str(v)
        per = closer_periods(sv, window=window, need=need)
        for (t, pc), g in per.groupby(["field_team", "pcode"]):
            closers.add((t, pc))
            span = " · ".join(f"{a[5:]}~{b[5:]}" for a, b in zip(g.시작, g.끝))
            if (t, pc) in tab.index:
                tab.loc[(t, pc), "마무리기간"] = span
    else:
        closers = set(tab[tab["SAVE%"] >= closer_share * 100].index)

    roles = {}
    for k, r in tab.iterrows():
        if k in closers:
            roles[k] = "마무리"
        else:
            best = r[["LEAD", "CLOSE", "BEHIND"]].idxmax()
            roles[k] = STATE_ROLE[best]

    out = tab.reset_index()
    out["역할"] = [roles.get(tuple(k), "") for k in zip(*[out[c] for c in key])]
    if "pcode" in out.columns:
        out["pitcher_name"] = [names.get((t, c), c) for t, c in zip(out.field_team, out.pcode)]
    order = {"마무리": 0, "승리조": 1, "추격조": 2, "패전조": 3}
    out["_o"] = out["역할"].map(order)
    out = out.sort_values(["field_team", "_o", "세이브", "등판"],
                          ascending=[True, True, False, False]).drop(columns="_o")
    return out.reset_index(drop=True)


# ------------------------------------------------- 2. 역할별 확률벡터
def role_vectors(pa, roles_tab, team, infield_frac=0.0):
    """{역할: (확률벡터, 타석수)}. pa 는 matchup.pa_frame 결과.

    투수는 코드로 맞춥니다(pa 의 pitcher_code ↔ roles_tab 의 pcode). 코드가
    없으면 이름으로 맞춥니다.
    """
    g = pa[pa.field_team == team].copy()
    if "pcode" in roles_tab.columns and "pitcher_code" in g.columns:
        m = dict(zip(roles_tab.pcode, roles_tab.역할))
        g["역할"] = _nc.code_str(g["pitcher_code"]).map(m)
    else:
        m = dict(zip(roles_tab.pitcher_name, roles_tab.역할))
        g["역할"] = g.pitcher_name.map(m)
    g = g[g["역할"].notna()]

    out = {}
    for role, gg in g.groupby("역할"):
        v, n = _vec(gg.outcome.value_counts().to_dict(), infield_frac)
        if v:
            out[role] = (v, n)
    return out


def starter_outs(p, pitcher, starts=None):
    """선발의 실측 평균 '잡은 아웃' 과 등판 경기 수.

    교체 시점은 이 평균을 버림한 아웃 수입니다 — 15.42아웃이면 15(5회를 마치고 6회
    시작에 교체), 16 이상이면 6회 1사. pitcher 는 표시이름·원래 이름·'이름@팀'.
    starts: _2_matchup.starts_table(p) 결과(여러 번 부를 때 미리 만들어 넘기면 빠름).
    """
    st = starts if starts is not None else starts_table(p)
    g = _pick_starts(st, pitcher)
    if not len(g):
        return None, 0
    return float(g["아웃"].mean()), len(g)


def switch_label(switch_outs):
    """교체 아웃 수 → '6회 1사' 같은 말."""
    k, r = divmod(int(switch_outs), 3)
    return f"{k + 1}회 시작" if r == 0 else f"{k + 1}회 {r}사"


# --------------------------------------- 3. 이닝별 점수 상태 확률 (마르코프용)
def state_dist_by_inning(p, team, innings=9):
    """이닝 시작 시점의 점수 상태 분포. team 이 수비하는 이닝 기준.

    반환: {이닝: {상태: 확률}}
    """
    d = p.copy()
    for c in ("away_score", "home_score", "inning"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.field_team == team]

    # 이닝 첫 투구 = 이닝 시작 시점
    first = (d.sort_values(["game_id", "inning", "pa_no", "pitch_no_in_pa"])
               .groupby(["game_id", "inning"], as_index=False).first())
    home_def = first["half"].eq("T")
    first["diff"] = np.where(home_def,
                             first.home_score - first.away_score,
                             first.away_score - first.home_score)

    out = {}
    for inn in range(1, innings + 1):
        g = first[first.inning == inn]
        if not len(g):
            out[inn] = {"LEAD": 0.25, "SAVE": 0.25, "CLOSE": 0.25, "BEHIND": 0.25}
            continue
        st = [score_state(dd, inn, 0) for dd in g["diff"]]
        vc = pd.Series(st).value_counts(normalize=True)
        out[inn] = {s: float(vc.get(s, 0.0)) for s in
                    ("SAVE", "LEAD", "CLOSE", "BEHIND")}
    return out


def mix_vectors(vecs, weights):
    """확률벡터들을 가중 혼합."""
    tot = sum(weights.values())
    if tot <= 0:
        return None
    out = {o: 0.0 for o in OUTCOMES}
    for key, w in weights.items():
        v = vecs.get(key)
        if v is None or w <= 0:
            continue
        for o in OUTCOMES:
            out[o] += v.get(o, 0) * w / tot
    s = sum(out.values())
    return {o: x / s for o, x in out.items()} if s > 0 else None


def build_inning_rates(batter_rates, starter_vec, rvecs, dist,
                       switch_inning, lg, method="log5", alpha=0.5, switch_outs=None):
    """이닝별 매치업 확률벡터. 마르코프 전수탐색용.

    switch_inning: 선발이 던지는 마지막 이닝 (switch_outs 가 없을 때만 씀)
    switch_outs:   선발이 잡는 아웃 수(평균 잡은 아웃을 버림).
                   15 → 5회까지 선발. 16 → 6회 1사 교체: 마르코프는 이닝 단위라
                   교체 이닝(6회)만 선발 1/3 + 불펜 2/3 을 아웃 비율로 섞습니다.
    rvecs:         {역할: 확률벡터}
    dist:          {이닝: {상태: 확률}}
    """
    combine = log5 if method == "log5" else (lambda b, p_, l: linear(b, p_, alpha))

    innings = len(dist)
    full, part = (divmod(int(switch_outs), 3) if switch_outs is not None
                  else (int(switch_inning), 0))
    out, cache = [], {}
    for inn in range(1, innings + 1):
        if inn <= full:
            key = ("S",)
            pv = starter_vec
        else:
            w = {STATE_ROLE[s]: v for s, v in dist[inn].items()}
            key = tuple(round(w.get(r, 0), 3) for r in ROLES)
            pv = mix_vectors(rvecs, w) or starter_vec
            if inn == full + 1 and part:          # 교체 이닝 — 아웃 비율로 섞음
                a = part / 3
                pv = {o: a * starter_vec.get(o, 0) + (1 - a) * pv.get(o, 0) for o in OUTCOMES}
                _s = sum(pv.values()); pv = {o: v / _s for o, v in pv.items()}
                key = ("X", part) + key
        if key not in cache:
            cache[key] = [combine(b, pv, lg) for b in batter_rates]
        out.append(cache[key])
    return out


# ------------------------------------------- 4. 1경기 시뮬레이션 (점수 추적)
def opponent_runs_dist(p, team, innings=9):
    """상대(= team 이 수비할 때 공격팀)의 이닝별 득점 분포. 실측."""
    d = p.copy()
    for c in ("away_score", "home_score", "inning"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.field_team == team]

    # 이닝 시작/끝 점수차로 그 이닝 실점을 계산
    g = d.sort_values(["game_id", "inning", "pa_no", "pitch_no_in_pa"])
    agg = g.groupby(["game_id", "inning"]).agg(
        half=("half", "first"),
        a0=("away_score", "first"), h0=("home_score", "first"),
        a1=("away_score", "last"), h1=("home_score", "last"))
    home_def = agg["half"].eq("T")
    runs = np.where(home_def, agg.a1 - agg.a0, agg.h1 - agg.h0)
    runs = np.clip(runs, 0, None).astype(int)

    out = {}
    for inn in range(1, innings + 1):
        v = runs[agg.index.get_level_values(1) == inn]
        out[inn] = v if len(v) else np.array([0])
    return out


def simulate_game(lineup, batter_rates, params, starter_vec, rvecs,
                  switch_inning, opp_runs, lg, n_games=20000,
                  method="log5", alpha=0.5, innings=9, seed=0,
                  home=True, verbose=True, OR=OutsOR(), extra_max=11,
                  switch_outs=None):
    """점수를 추적하며 상황에 맞는 불펜을 투입하는 몬테카를로.

    매 이닝 시작 시 점수차로 상태를 정하고, 그 역할의 투수 벡터로
    타자 확률을 결합합니다. 8회 1아웃 이후·9회 세이브 상황이면 마무리.

    경기 틀 (2026 규정, A20):
      · 9회(정규 innings)를 마쳐 동점이면 연장. `extra_max`(11)회까지.
      · 말 공격 팀이 이기고 있으면 9회말(이후 말 공격)은 하지 않습니다.
      · 9회 이후 말 공격에서 앞서는 순간 끝내기 — 그 즉시 종료.
      · extra_max 회말까지 하고도 동점이면 무승부.
      home=True 면 우리가 말 공격(홈), False 면 초 공격(원정).
    상대 실점은 opp_runs 의 이닝별 실측 분포에서 뽑습니다. 연장(10회~)은
    분포가 없으면 9회 것을 씁니다. 상대의 끝내기는 '이기는 데 필요한 점수'
    까지로 잘라 근사합니다.

    switch_outs: 선발이 잡는 아웃 수. 주면 switch_inning 대신
      이걸 씁니다 — 선발이 그 아웃을 잡는 순간 그때의 점수 상태로 불펜 역할을 골라
      바꿉니다(16 이면 6회 1사 교체). 투입 집계는 이닝 몫(1/3 단위)으로 셉니다.

    반환: dict (평균득점·평균실점 = 실제 경기 틀 기준, 승률 = 승/(승+패) KBO식,
                무승부율, 이닝별 득점, 역할별 투입 횟수, 연장 비율)
    """
    combine = log5 if method == "log5" else (lambda b, p_, l: linear(b, p_, alpha))

    # 상태별 누적확률표를 미리 만들어 둔다 (매 타석 재계산 방지)
    def cum_for(pv):
        arr = []
        for b in batter_rates:
            m = combine(b, pv, lg)
            v = np.array([m.get(o, 0) for o in OUTCOMES])
            arr.append(np.cumsum(v / v.sum()))
        return arr

    tables = {"선발": cum_for(starter_vec)}
    for role, (v, _) in rvecs.items():
        tables[role] = cum_for(v)
    fallback = tables.get("추격조") or tables["선발"]

    n = len(batter_rates)
    if _is_advparams(params):
        params = [params] * n
    params = [_norm_params(x, OR) for x in params]   # 아웃카운트별 3개로 펼침
    rng = np.random.default_rng(seed)

    scores = np.zeros(n_games, dtype=np.int32)
    opp = np.zeros(n_games, dtype=np.int32)
    by_inn = np.zeros((n_games, extra_max), dtype=np.int32)
    n_inn = np.zeros(n_games, dtype=np.int16)
    role_used = {r: 0 for r in ("선발",) + ROLES}

    def opp_pool(inn):
        pool = opp_runs.get(inn)
        if pool is None or not len(pool):
            pool = opp_runs.get(innings)
        return pool

    for g in range(n_games):
        bat, mine, theirs = 0, 0, 0
        inn = 0
        while True:
            inn += 1
            # ---------- 초 공격
            if home:
                pool = opp_pool(inn)
                theirs += int(rng.choice(pool)) if pool is not None and len(pool) else 0
            # ---------- 우리 공격 (홈이면 말, 원정이면 초)
            runs = 0
            skip = home and inn >= innings and mine > theirs     # 이기고 있으면 9회말 생략
            if not skip:
                _sw = (switch_outs if switch_outs is not None else 3 * int(switch_inning))
                if 3 * (inn - 1) < _sw:
                    key = "선발"
                else:
                    st = score_state(theirs - mine, inn, outs=1)    # 수비팀(상대) 기준
                    key = STATE_ROLE[st]
                cum = tables.get(key, fallback)
                _seg_key, _seg_out = key, 0                       # 투입 집계(이닝 몫)
                walkoff = home and inn >= innings                 # 끝내기 가능 (9회말 이후)
                outs = 0
                base = [None, None, None]        # 각 베이스의 선수 번호
                while outs < 3:
                    # 선발이 교체 아웃을 잡은 순간 — 그때 점수 상태로 불펜 역할을 골라 바꿈
                    if key == "선발" and 3 * (inn - 1) + outs >= _sw:
                        role_used[_seg_key] = role_used.get(_seg_key, 0) + (outs - _seg_out) / 3
                        st = score_state(theirs - (mine + runs), inn, outs=outs)
                        key = STATE_ROLE[st]
                        cum = tables.get(key, fallback)
                        _seg_key, _seg_out = key, outs
                    pl = lineup[bat % 9]
                    oc = OUTCOMES[int(np.searchsorted(cum[pl], rng.random()))]
                    # 전이 규칙은 _3_engine.trans_id_pa 하나만 씁니다 — 따로 구현하면 엔진과 어긋납니다.
                    who = {0: pl, 1: base[0], 2: base[1], 3: base[2]}
                    def P(slot, o, _who=who):
                        w = _who[slot]
                        return None if w is None else params[w][min(o, 2)]
                    br = trans_id_pa(1 if base[0] is not None else 0,
                                     2 if base[1] is not None else 0,
                                     3 if base[2] is not None else 0, outs, oc, P)
                    cp = np.cumsum([x[0] for x in br])
                    j = min(int(np.searchsorted(cp / cp[-1], rng.random())), len(br) - 1)
                    _, n1, n2, n3, no, r_, pre = br[j]
                    if pre:                      # 도루사 3아웃 — 타석 없음, 같은 타자
                        outs = 3
                        continue
                    bat += 1
                    runs += r_
                    if walkoff and mine + runs > theirs:
                        break                    # 끝내기 — 그 즉시 종료
                    if no >= 3:
                        outs = 3
                        continue
                    outs = no
                    lab = {0: None, -1: pl, 1: base[0], 2: base[1], 3: base[2]}
                    base = [lab[n1], lab[n2], lab[n3]]
                # 투입 집계 — 교체가 없던 이닝은 1, 교체 이닝은 1/3 단위로 나눔
                role_used[_seg_key] = role_used.get(_seg_key, 0) + (3 - _seg_out) / 3
                mine += runs
            by_inn[g, inn - 1] = runs
            # ---------- 말 공격 (원정일 때 상대)
            if not home:
                if not (inn >= innings and theirs > mine):        # 이기고 있으면 말 생략
                    pool = opp_pool(inn)
                    t = int(rng.choice(pool)) if pool is not None and len(pool) else 0
                    if inn >= innings and theirs + t > mine:       # 상대 끝내기: 필요한 점수까지만
                        t = mine - theirs + 1
                    theirs += t
            # ---------- 종료 판정
            if inn >= innings and mine != theirs:
                break
            if inn >= extra_max:                                   # 연장 상한까지 동점 = 무승부
                break
        scores[g], opp[g], n_inn[g] = mine, theirs, inn

    wins, losses = (scores > opp).sum(), (scores < opp).sum()
    draws = n_games - wins - losses
    res = {
        "평균득점": float(scores.mean()),
        "평균실점": float(opp.mean()),
        "승률": float(wins / max(wins + losses, 1)),             # KBO식 승/(승+패)
        "무승부율": float(draws / n_games),
        "연장비율": float((n_inn > innings).mean()),
        "득점분포": np.bincount(scores, minlength=16)[:16] / n_games,
        "이닝별": by_inn.mean(axis=0),
        "역할투입": {k: v / n_games for k, v in role_used.items() if v},
        "scores": scores, "opp": opp, "innings": n_inn,
    }
    if verbose:
        print(f"평균 {res['평균득점']:.3f}득점 / {res['평균실점']:.3f}실점  "
              f"승률 {res['승률']*100:.2f}% (승/(승+패))  무승부 {res['무승부율']*100:.2f}%  "
              f"연장 {res['연장비율']*100:.2f}%  [{'홈' if home else '원정'}, 연장 {extra_max}회]")
        print("이닝별 득점:", np.round(res["이닝별"], 3))
        print("이닝당 투입:", {k: round(v, 3) for k, v in res["역할투입"].items()})
    return res

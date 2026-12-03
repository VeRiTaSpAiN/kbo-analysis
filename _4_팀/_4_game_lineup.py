"""
4-2번 — 경기별 타순 채점: 그날 선발 9명 안에서 실제 타순이 9! 중 몇 위였나
=========================================================================

`_4_offense_lineup`(4번)은 9명을 정해 두고 '시즌 전체로 가장 좋은 타순' 을 찾습니다. 4-2번은 **경기마다** 감독이 실제로 낸 타순을
그날 9명의 9! = 362,880 가지 순서와 견줍니다(선수 기용은 그대로, 순서만).

경기 하나의 재료 — 전부 **그 경기 전날까지** 기록(그날 감독이 알 수 있던 정보만)
  타자      그 시즌 전날까지 타석, 리그 쪽으로 K_BAT 타석 수축(4번과 같은 방식)
  상대 선발  그 시즌 전날까지 기록, K_PIT 수축 · log5(타자 × 투수 ÷ 리그). 우리 팀 상대 기록에 무게 1(따로 무게 없음)
  선발 이닝  그 선발의 전날까지 평균 잡은 아웃을 버림 ÷ 3 → 그 이닝까지 선발, 다음 이닝부터 불펜(이닝 단위로 바꿈 —
            벡터 세트가 2개라 9! 전수가 정확, 약 1분). 전날까지 선발 기록이 없으면 리그 선발 평균
  상대 불펜  그 팀 구원 타석 전체(전날까지), K_PIT 수축 · log5
  주루 · 병살 지난 시즌 전체 + 그 시즌 그 달 1일 전까지(달마다 새로 — 리그 단위라 날마다 거의 안 변함), 선수별 k=8 수축
  엔진      주자 신원 66상태(4번 3부 ④와 같은 재료, 실책 출루 = 타자 아웃 — 4번과 같은 설정), 9이닝 공격, 이닝당 18타석 절단

한 경기 결과 — 실제 타순 R/G · 9! 최고 · 평균 · 실제 순위(1 = 최고) · 위쪽 % · 손실(최고 − 실제) · 타순 효과(실제 − 평균) · 최고 타순.
값은 '그 9명 · 그 상대로 같은 경기를 무수히 했을 때의 평균 득점' 이라 실제 득점과 견주는 값이 아닙니다(실제 득점의 대부분은 운).

캐시: 경기마다 (그 날짜까지 기록 지문 · 설정 · 계산 코드 지문) 이 같으면 다시 계산하지 않습니다(`run`).
"""

import hashlib
import inspect
import os
import pickle
import time

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _1_naver_batters as NB
import _2_matchup as M
import _3_backtest as BT
import _3_baserun_actual as B
import _3_engine as E
import _4_postseason as PS
from _3_engine import OUTCOMES, MatchupIdEvaluator, evaluate_all_id

N_OC = len(OUTCOMES)


# ───────────────────────────────────────────────────────── 경기 목록
def team_games(p, season, team):
    """그 시즌 우리 팀 경기 — 한 경기 = 한 행: game_id · 날짜 · 홈/원정 · 상대 · 라인업(코드 9) · 상대 선발(코드) · 득점 · 실점."""
    G = PS.games_table(p, season)
    q = p[p["season"].astype(str) == str(season)]
    pn = q.assign(_pc=_nc.code_str(q["pitcher_code"]).fillna("").values).groupby("_pc")["pitcher_name"].first().to_dict()
    rows = []
    for g in G.itertuples(index=False):
        if team not in (g.home, g.away):
            continue
        home = g.home == team
        rows.append({"game_id": g.game_id, "날짜": g.날짜, "홈원정": "홈" if home else "원정",
                     "상대": g.away if home else g.home, "lu": list(g.home_lu if home else g.away_lu),
                     "상대선발": g.away_sp if home else g.home_sp, "상대선발이름": pn.get(g.away_sp if home else g.home_sp, ""),
                     "득점": g.홈득점 if home else g.원정득점, "실점": g.원정득점 if home else g.홈득점, "이닝": g.이닝})
    return pd.DataFrame(rows)


# ───────────────────────────────────────────────────────── 팀 이름
# 기록에 쓰는 팀 이름(투구 표 bat_team · field_team · home_team) ← 사람이 적을 수 있는 이름들. 대소문자 · 띄어쓰기 무시.
TEAM_ALIASES = {
    "KIA": ["KIA", "기아", "기아타이거즈", "KIA타이거즈", "타이거즈", "HT", "TIGERS", "KIATIGERS"],
    "LG":  ["LG", "엘지", "LG트윈스", "엘지트윈스", "트윈스", "TWINS", "LGTWINS"],
    "롯데": ["롯데", "LOTTE", "롯데자이언츠", "자이언츠", "LT", "GIANTS", "LOTTEGIANTS"],
    "삼성": ["삼성", "SAMSUNG", "삼성라이온즈", "라이온즈", "SS", "LIONS", "SAMSUNGLIONS"],
    "두산": ["두산", "DOOSAN", "두산베어스", "베어스", "OB", "BEARS", "DOOSANBEARS"],
    "한화": ["한화", "HANWHA", "한화이글스", "이글스", "HH", "EAGLES", "HANWHAEAGLES"],
    "히어로즈": ["히어로즈", "키움", "KIWOOM", "키움히어로즈", "넥센", "WO", "HEROES", "KIWOOMHEROES"],      # 12-02 사용자 — 기록 이름 '키움' → '히어로즈'(옛 이름은 별칭으로 받음)
    "SSG": ["SSG", "에스에스지", "SSG랜더스", "랜더스", "SK", "SK와이번스", "와이번스", "LANDERS", "SSGLANDERS"],
    "NC":  ["NC", "엔씨", "NC다이노스", "엔씨다이노스", "다이노스", "DINOS", "NCDINOS"],
    "KT":  ["KT", "케이티", "KT위즈", "케이티위즈", "위즈", "WIZ", "KTWIZ"],
}
_TEAM_KEY = {a.replace(" ", "").upper(): k for k, v in TEAM_ALIASES.items() for a in v}


def team(name):
    """팀 이름 → 기록에 쓰는 이름. '기아' · 'kia' · 'KIA' · 'HT' · '기아 타이거즈' → 'KIA'. 비어 있으면 그대로(None · '').
    모르는 이름이면 오류(가능한 이름을 같이 보여 줌)."""
    if name is None or str(name).strip() == "":
        return name
    k = _TEAM_KEY.get(str(name).replace(" ", "").upper())
    if k is None:
        raise ValueError(f"팀 이름 '{name}' 을(를) 모르겠습니다 — 예: " + " · ".join(TEAM_ALIASES))
    return k


# ───────────────────────────────────────────────────────── 좌우 상성
K_PLAT_BAT = {"L": 1000, "R": 2000}     # 개인 좌우 차이 수축(타석) — 좌타 · 우타(사용자 10-12 '리그 차이 + 개인은 크게 당김')
K_PLAT_PIT = 1000                       # 투수 개인 좌우 차이 수축(타석)


def platoon_table(pa):
    """리그 좌우 비율 — 결과마다 R[(타자 손, 투수 손)] = 그 조합 리그 비율 ÷ 전체 리그 비율, Rs[타자 손] = 투수 손 무관.
    pa = `M.pa_frame` 결과(여러 시즌 가능). 반환 dict(lg · lgst · R · Rs) 또는 표본이 없으면 None."""
    q = pa[pa["stance"].isin(["L", "R"]) & pa["throws"].isin(["L", "R"])]
    if len(q) < 1000:
        return None
    lg = PS._counts(q.assign(_a=1), ["_a"])[(1,)]
    lg = lg / lg.sum()
    C = PS._counts(q, ["stance", "throws"])
    Cs = PS._counts(q, ["stance"])
    eps = 1e-12
    lgst = {k: v / v.sum() for k, v in C.items()}
    R = {k: np.where(lg > eps, v / np.where(lg > eps, lg, 1.0), 1.0) for k, v in lgst.items()}
    Rs = {k[0]: np.where(lg > eps, (v / v.sum()) / np.where(lg > eps, lg, 1.0), 1.0) for k, v in Cs.items()}
    return dict(lg=lg, lgst=lgst, R=R, Rs=Rs, n=len(q))


def _hands(pa):
    """타자 코드 → 'L' · 'R' · 'S'(양손 — 적은 쪽이 20 % 이상), 투수 코드 → 'L' · 'R'."""
    x = pa[pa["stance"].isin(["L", "R", "S"])]
    tab = pd.crosstab(x["_bc"], x["stance"], normalize="index")
    stance = {}
    for c, row in tab.iterrows():
        d = row.to_dict()
        if d.get("S", 0) >= 0.5 or min(d.get("L", 0), d.get("R", 0)) >= 0.2:
            stance[c] = "S"
        else:
            stance[c] = "L" if d.get("L", 0) >= d.get("R", 0) else "R"
    throws = pa[pa["throws"].isin(["L", "R"])].groupby("_pc")["throws"].agg(lambda s: s.value_counts().index[0]).to_dict()
    return stance, throws


def _norm(v):
    return v / v.sum()


# ───────────────────────────────────────────────────────── 그날의 재료
def prior_counts(pp):
    """지난 시즌 투구 기록 → 선수별 카운트(타자 CB · 투수 CP · 팀 구원 CR · 팀 전체 투수 CT)와 그 시즌 리그 벡터. `_vec` 의 출발점."""
    pa = M.pa_frame(BT.ibb_as_bb(pp), report=False)      # 12-02 사용자 — 지난 시즌 쪽도 2-0 · 3-0 · 3-1 고의4구를 볼넷으로(올해 쪽 `BT.prep_batters` 와 같게)
    pa["_bc"] = _nc.code_str(pa["batter_code"]).fillna("").values
    pa["_pc"] = _nc.code_str(pa["pitcher_code"]).fillna("").values
    pa["_rpc"] = BT.rec_codes(pa)                      # 12-02 사용자 — 투수 결과 세기는 기록 투수(빈 값이면 멈춤)
    lg, _ = M.league_vector(pa)
    ps = pa.sort_values(["game_id", "pa_no"])
    _st = ps.groupby(["game_id", "field_team"])["_pc"].transform("first")
    rel = ps[(ps["_pc"] != _st) & (ps["_rpc"] != _st)]      # 12-02 사용자 — 기록 투수가 그 경기 선발이면(선발이 2-0 · 3-0 등에서 넘긴 볼넷) 구원 몫에서 뺌
    st = M.starts_table(pp)
    st["code"] = _nc.code_str(st["code"]).fillna("").values
    return dict(lg=np.array([lg.get(o, 0.0) for o in OUTCOMES]), CB=PS._counts(pa, ["_bc"]), CP=PS._counts(pa, ["_rpc"]),
                CR=PS._counts(rel, ["field_team"]) if len(rel) else {}, CT=PS._counts(pa, ["field_team"]),
                start_outs=st.groupby("code")["아웃"].agg(["mean", "size"]), hands=_hands(pa))


def _vec(S, kind, key, k):
    """선수(또는 팀) 확률벡터 — S['method'] 에 따라.
    방법 0  올해 기록 그대로(수축 없음, k 안 씀): 올해 카운트 ÷ 올해 타석. 올해 기록이 없으면 지난 시즌 기록 그대로, 그것도 없으면 올해 리그.
            표본이 작으면 확률 0 이 생김(예: 4타수 무안타 → 안타 · 볼넷 0) — 4-2 의 뜻대로 그대로 둠.
    방법 1  지난 시즌 값(지난 시즌 리그 쪽으로 k 수축)을 출발점으로, 올해 타석이 쌓일수록 올해 쪽으로: (올해 카운트 + k · 출발점) / (n + k).
            지난 시즌 기록이 없으면 출발점 = 올해 리그.
    방법 2  올해 기록이 있으면 올해 기록만(올해 리그 쪽으로 k 수축). 올해 기록이 없으면 지난 시즌 값(없으면 올해 리그).
    지난 시즌 재료(S['prior'])가 없으면 두 방법 모두 '올해 리그 쪽으로 k 수축' 하나."""
    lg = S["lg_arr"]
    cur = S[kind].get(key, np.zeros(N_OC))
    pr = S.get("prior") or {}
    c0 = pr.get(kind, {}).get(key)
    if S.get("method", 2) == 0:
        if cur.sum() > 0:
            return cur / cur.sum()
        if c0 is not None and c0.sum() > 0:
            return c0 / c0.sum()
        return lg / lg.sum()
    pv = PS._shrink(c0, pr["lg"], k) if c0 is not None and c0.sum() > 0 else None
    if S.get("method", 2) == 1:
        tgt = pv if pv is not None else lg
        out = (cur + k * tgt) / (float(cur.sum()) + k)
        return out / out.sum()
    if cur.sum() > 0 or pv is None:
        return PS._shrink(cur, lg, k)
    return pv


def inputs(q, season, baserun, starts, k_bat=150, k_pit=200, prior=None, method=2, plat=None):
    """q = 그 시즌 그 날짜 전까지 투구 기록, baserun = `BT.prep_baserun` 결과, starts = 그 시즌 `M.starts_table`(전날까지로 걸러 씀).
    prior = `prior_counts(지난 시즌)` — 주면 method(0 · 1 · 2, `_vec`)대로 지난 시즌 기록을 씀.
    plat = `platoon_table(...)` — 주면 좌우 상성을 넣음(`inning_rates`). None 이면 좌우 없음(예전과 같음). 반환 S."""
    S = dict(season=str(season), p=q, k_bat=k_bat, k_pit=k_pit, prior=prior, method=method, plat=plat)
    S.update(baserun)
    S.update(BT.prep_batters(q))
    pa = S["pa_mu"]
    pa["_bc"] = _nc.code_str(pa["batter_code"]).fillna("").values
    S["lg_arr"] = np.array([S["lg"].get(o, 0.0) for o in OUTCOMES])
    S["CB"] = PS._counts(pa, ["_bc"])
    S["CBT"] = PS._counts(pa, ["_bc", "field_team"])
    S["CH"] = PS._counts(pa, ["_bc", "_rpc"])           # 12-02 사용자 — 결과 · 맞대결은 기록 투수(`_rpc`, `_3_backtest.prep_batters` — `_4_postseason` 과 같게)
    S["CP"] = PS._counts(pa, ["_rpc"])
    S["CPT"] = PS._counts(pa, ["_rpc", "bat_team"])
    ps = pa.sort_values(["game_id", "pa_no"])
    _st = ps.groupby(["game_id", "field_team"])["_pc"].transform("first")
    rel = ps[(ps["_pc"] != _st) & (ps["_rpc"] != _st)]      # 12-02 사용자 — 기록 투수가 그 경기 선발이면(선발이 2-0 · 3-0 등에서 넘긴 볼넷) 구원 몫에서 뺌
    S["CR"] = PS._counts(rel, ["field_team"]) if len(rel) else {}          # 팀 구원 타석 카운트
    S["CT"] = PS._counts(pa, ["field_team"])                                # 팀 전체 투수 카운트(상대 선발 모를 때)
    if plat is not None:                                                    # 좌우 — 손 · 좌우별 카운트
        S["stance"], S["throws"] = _hands(pa)
        if prior is not None and prior.get("hands"):                        # 올해 기록이 없는 선수의 손은 지난 시즌에서
            for k, v in prior["hands"][0].items():
                S["stance"].setdefault(k, v)
            for k, v in prior["hands"][1].items():
                S["throws"].setdefault(k, v)
        S["CBH"] = PS._counts(pa[pa["throws"].isin(["L", "R"])], ["_bc", "throws"])
        S["CPH"] = PS._counts(pa[pa["stance"].isin(["L", "R"])], ["_rpc", "stance"])      # 12-02 — 결과는 기록 투수(손 `throws` 는 던진 투수 코드로 찾음)
    st = starts[starts["game_id"].isin(set(q["game_id"]))]
    S["start_outs"] = st.groupby(["code", "team"])["아웃"].agg(["mean", "size"])
    S["start_outs_lg"] = float(st["아웃"].mean()) if len(st) else 15.0
    _b = pa[["_bc", "batter_name"]]
    S["braw"] = _b.groupby("_bc")["batter_name"].agg(lambda x: x.value_counts().index[0]).to_dict()
    S["blab"] = _nc.labels(q, "batter")
    S["plab"] = _nc.labels(q, "pitcher")
    S["_par"] = {}
    return S


def _platoon_log5(S, b, bcode, p, pcode):
    """선발 log5 에 좌우를 넣음: log5(타자 vs 그 투수 손, 투수 vs 그 타자 손, 그 조합 리그).
    양손 타자는 투수 반대 손. 방법 0 은 리그 비율만 곱함(개인 좌우 안 씀). 방법 1 · 2 는 개인 좌우 기록을
    (좌우 카운트 + K × 전체 값 × 리그 비율) / (n + K) 로 크게 당김 — K = K_PLAT_BAT(타자 손) · K_PLAT_PIT.
    리그 비율 R 이 한 번만 들어감: b·R × p·R ÷ (lg·R) = b · p · R ÷ lg."""
    PL = S["plat"]
    t = S["throws"].get(pcode, "R")
    s = S["stance"].get(bcode, "R")
    if s == "S":
        s = "R" if t == "L" else "L"
    R = PL["R"].get((s, t))
    if R is None:
        return PS._log5(b, p, S["lg_arr"])
    bt, ps = _norm(b * R), _norm(p * R)
    if S.get("method", 2) != 0:
        cb = S["CBH"].get((bcode, t))
        if cb is not None and cb.sum() > 0:
            kb = K_PLAT_BAT.get(s, 2000)
            bt = _norm((cb + kb * bt) / (cb.sum() + kb))
        cp = S["CPH"].get((pcode, s))
        if cp is not None and cp.sum() > 0:
            ps = _norm((cp + K_PLAT_PIT * ps) / (cp.sum() + K_PLAT_PIT))
    lgst = S["lg_arr"] * R
    return PS._log5(bt, ps, _norm(lgst))


def inning_rates(S, lineup, bat_team, fld_team, starter):
    """이닝 9개의 확률벡터(선수 9명 dict) — 선발 이닝까지 선발 log5, 그 뒤 불펜 log5. 같은 리스트 객체를 공유(세트 2개).
    starter 가 None(상대 선발 모름)이면 9이닝 모두 상대 팀 투수 전체 평균(세트 1개).
    타자 · 투수 벡터는 `_vec`(S['method'] — 지난 시즌 재료가 없으면 올해 리그 쪽 수축). 우리 팀 상대 기록에 따로 무게 없음.
    반환 (per_inning, 선발 이닝 수, 선발 평균 잡은 아웃, 선발 등판 수)."""
    lg, kb, kp = S["lg_arr"], S["k_bat"], S["k_pit"]
    bat = [_vec(S, "CB", (b,), kb) for b in lineup]
    PL = S.get("plat")
    if PL is not None:                       # 좌우 — 투수 손을 모르는 이닝(불펜 · 팀 평균)은 타자 손 효과만(Rs)
        sl = [S["stance"].get(b, "R") for b in lineup]
        bat_s = [_norm(x * PL["Rs"].get(h, 1.0)) if h in ("L", "R") else x for x, h in zip(bat, sl)]
    else:
        bat_s = bat
    if not starter:
        tv = _vec(S, "CT", (fld_team,), kp)
        one = [dict(zip(OUTCOMES, map(float, PS._log5(x, tv, lg)))) for x in bat_s]
        return [one] * 9, 0, float("nan"), 0
    outs, avg, n = PS.exit_outs(S, starter, fld_team)
    so0 = (S.get("prior") or {}).get("start_outs")
    if S.get("method", 2) == 0 and n == 0 and so0 is not None and starter in so0.index:   # 방법 0 — 올해 선발 등판이 없으면 지난 시즌 평균
        avg, n = float(so0.loc[starter, "mean"]), 0
        outs = int(avg)
    k = max(0, min(9, outs // 3))
    pv = _vec(S, "CP", (starter,), kp)
    bv = _vec(S, "CR", (fld_team,), kp)
    if PL is None:
        sp = [dict(zip(OUTCOMES, map(float, PS._log5(x, pv, lg)))) for x in bat]
    else:
        sp = [dict(zip(OUTCOMES, map(float, _platoon_log5(S, x, b, pv, starter)))) for x, b in zip(bat, lineup)]
    bp = [dict(zip(OUTCOMES, map(float, PS._log5(x, bv, lg)))) for x in bat_s]
    return [sp] * k + [bp] * (9 - k), k, avg, n


def score_game(S, g, max_pa=18):
    """한 경기 — 그날 9명의 9! 전수(이닝별 벡터 · 주자 신원). 반환 dict(경기 한 줄)."""
    lu = list(g["lu"])
    per, k, avg, n = inning_rates(S, lu, g["팀"], g["상대"], g["상대선발"])
    inp = BT.batter_inputs(S, lu, S["braw"])
    par = [inp["엔진"][c] for c in lu]
    ev = MatchupIdEvaluator(per, par, max_pa=max_pa, OR=S["OR"])
    lus, vals = evaluate_all_id(ev)
    del ev
    key = {tuple(int(x) for x in r): i for i, r in enumerate(lus)}
    cur = float(vals[key[tuple(range(9))]])
    b = int(np.argmax(vals))
    rank = int((vals > cur + 1e-12).sum()) + 1
    nm = lambda c: S["blab"].get(c, S["braw"].get(c, c))
    return {"game_id": g["game_id"], "날짜": g["날짜"], "월": str(g["날짜"])[5:7], "홈원정": g["홈원정"], "상대": g["상대"],
            "상대선발": S["plab"].get(g["상대선발"]) or g.get("상대선발이름") or g["상대선발"], "선발이닝": k, "선발평균아웃": round(avg, 3), "선발등판": n,
            "실제R/G": round(cur, 4), "최고R/G": round(float(vals[b]), 4), "평균R/G": round(float(vals.mean()), 4),
            "중앙R/G": round(float(np.median(vals)), 4), "실제순위": rank, "위쪽%": round(100 * (rank - 1) / len(vals), 2),
            "손실": round(float(vals[b]) - cur, 4), "타순효과": round(cur - float(vals.mean()), 4),
            "득점": g["득점"], "실점": g["실점"],
            "실제타순": " → ".join(nm(c) for c in lu), "최고타순": " → ".join(nm(lu[i]) for i in lus[b])}


def fixed_value(S, lu, team, opp, starter, max_pa=18):
    """정해 둔 타순 하나(lu = 코드 9, 이 순서 그대로)를 그 경기 재료(S · 상대 선발 · 불펜)로 채점한 예상 득점(R/G)."""
    per, _, _, _ = inning_rates(S, list(lu), team, opp, starter)
    inp = BT.batter_inputs(S, list(lu), S["braw"])
    ev = MatchupIdEvaluator(per, [inp["엔진"][c] for c in lu], max_pa=max_pa, OR=S["OR"])
    return float(ev.expected_runs(tuple(range(9))))


# ───────────────────────────────────────────────────────── 경기마다 · 캐시
def _code_fp():
    """계산 코드 지문 — 이 모듈과 엔진 · 재료 모듈의 소스."""
    h = hashlib.md5()
    for mod in (inspect.getmodule(score_game), E, PS, BT, B, M, NB):
        h.update(inspect.getsource(mod).encode())
    return h.hexdigest()[:12]


def run(p_all, season, team, run_seasons, cache_path, raw_dir="raw", k_bat=150, k_pit=200, max_pa=18, verbose=True,
        every=5, limit=None, full=False, frozen=False, method=2, prior_season=None, platoon=True, fixed=None):
    """그 시즌 우리 팀 경기마다 채점. 반환 DataFrame(경기 한 줄).

    full=False  그 경기 전날까지 기록(주루 · 병살은 지난 시즌 + 그 달 1일 전까지). 첫 경기일은 지난 시즌 전체 기록으로(지난 시즌 자료가 없으면 뺌).
    full=True   그 시즌 **전체** 기록 한 벌로 모든 경기를 채점(주루 · 병살 = run_seasons 전체, 선발 이닝 = 시즌 평균) —
                이미 끝난 시즌을 '그 시즌 실력' 으로 돌아볼 때. 첫 경기일도 넣음.
    캐시(cache_path, pickle {game_id: (열쇠, 결과)}) — 열쇠 = (기록 지문 · 설정 · 계산 코드 지문). 기록 지문은 full 이면
    시즌 전체(어느 경기가 고쳐지면 그 시즌 전부 다시), 아니면 그 날짜까지. 같으면 다시 계산하지 않고, 하나 끝날 때마다 저장.
    method · prior_season  전날까지 채점에서 선수 확률을 만드는 방법(`_vec` — 0 그대로 · 1 지난 시즌 쪽 · 2 리그 쪽) · 출발점 시즌(없으면 season − 1). full 이면 안 씀.
    frozen=True  저장한 결과가 있는 경기는 설정만 같으면 기록 · 코드가 바뀌어도 그대로 씀(끝난 시즌 고정). 저장 결과가 없는 경기만 계산.
    platoon=True  좌우 상성 — 리그 좌우 비율은 그 시즌 **전 시즌들**(run_seasons 중 앞 시즌, 그날 뒤 기록 없음)로. 전 시즌이 없으면 좌우 없음.
    fixed = 코드 9개(이 순서) — 주면 경기마다 이 고정 타순도 같은 재료로 채점해 '고정R/G' 열을 붙임(`fixed_value`).
            저장은 같은 캐시 파일 안 ('고정', game_id) 칸 — 고정 타순만 바뀌면 9! 은 다시 하지 않고 고정 타순만 다시."""
    team = globals()["team"](team)
    s = str(season)
    ss = p_all["season"].astype(str)
    p = p_all[ss == s]
    prior = p_all[ss.isin([str(x) for x in run_seasons if str(x) < s])]
    G = team_games(p, s, team)
    G["팀"] = team
    fps = PS.asof_fingerprints(p, s, raw_dir)
    cfp = _code_fp()
    setting = (f"{team}|{k_bat}|{k_pit}|{max_pa}|{','.join(map(str, run_seasons))}|{'전체' if full else '전날까지'}"
               + ("" if full else f"|방법{method}" + ("|좌우" if platoon else "")))     # 시즌 전체(고정) 결과의 열쇠는 그대로
    fp_all = fps[max(fps)] if fps else None
    ps0 = str(prior_season or int(s) - 1)
    has_prior = bool((ss == ps0).any())
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
    first_day = min(p["game_date"]) if len(p) else None
    todo, out = [], []
    fx = tuple(fixed) if fixed else None
    for g in G.itertuples(index=False):
        if (g.날짜 == first_day and not full and not has_prior) or "" in g.lu or not g.상대선발:
            continue
        key = (fp_all if full else fps.get(g.날짜), setting, cfp)
        c = cache.get(g.game_id)
        main_ok = c is not None and (c[0] == key or (frozen and c[0][1] == setting))
        cf = cache.get(("고정", g.game_id))
        fix_ok = fx is None or (cf is not None and cf[0] == key + (fx,))
        if main_ok and fix_ok:
            out.append(c[1] if fx is None else dict(c[1], **{"고정R/G": cf[1]}))
        else:
            todo.append(dict(g._asdict(), _main=(c[1] if main_ok else None)))
    if limit is not None:
        todo = todo[:limit]
    if verbose:
        print(f"{team} {s} 경기 {len(G)} · 저장한 결과 {len(out)} · 새로 계산 {len(todo)}"
              + (f" (약 {len(todo) * 1.2:.0f}분)" if todo else ""))
    if todo:
        starts = M.starts_table(p)
        starts["code"] = _nc.code_str(starts["code"]).fillna("").values
        pp = p_all[ss == ps0]
        prior_c = None if full else (prior_counts(pp) if len(pp) else None)
        plat = platoon_table(M.pa_frame(BT.ibb_as_bb(prior), report=False)) if (platoon and not full and len(prior)) else None      # 12-02 사용자 — 좌우 표도 2-0 · 3-0 · 3-1 고의4구를 볼넷으로(`prior_counts` 와 같게)
        starts0 = None
        br_key, br, S_key, S, t0 = None, None, None, None, time.time()
        if full:
            pr = p_all[ss.isin([str(x) for x in run_seasons if str(x) <= s])]
            S, S_key = inputs(p, s, BT.prep_baserun(pr), starts, k_bat, k_pit, plat=plat), "전체"
        for k, g in enumerate(todo, 1):
            d = g["날짜"]
            if full:
                pass
            elif br_key != d[:7]:
                pr = pd.concat([prior, p[p["game_date"] < d[:7] + "-01"]])
                br, br_key = BT.prep_baserun(pr if len(pr) else p[p["game_date"] < d]), d[:7]
            if not full and S_key != d:
                q = p[p["game_date"] < d]
                if len(q):
                    S = inputs(q, s, br, starts, k_bat, k_pit, prior=prior_c, method=method, plat=plat)
                else:                                   # 첫 경기 — 올해 기록이 없어 지난 시즌 전체 기록으로
                    if starts0 is None:
                        starts0 = M.starts_table(pp)
                        starts0["code"] = _nc.code_str(starts0["code"]).fillna("").values
                    S = inputs(pp, ps0, br, starts0, k_bat, k_pit, method=method, plat=plat)
                S_key = d
            kk = (fp_all if full else fps.get(d), setting, cfp)
            r = g.pop("_main")
            if r is None:
                r = score_game(S, g, max_pa)
                cache[g["game_id"]] = (kk, r)
            if fx is not None:
                fv = round(fixed_value(S, fx, g["팀"], g["상대"], g["상대선발"], max_pa), 4)
                cache[("고정", g["game_id"])] = (kk + (fx,), fv)
                r = dict(r, **{"고정R/G": fv})
            out.append(r)
            with open(cache_path, "wb") as f:
                pickle.dump(cache, f)
            if verbose and (k % every == 0 or k == len(todo)):
                el = time.time() - t0
                print(f"  {k}/{len(todo)}  {d}  {el / 60:.0f}분 · 남은 약 {el / k * (len(todo) - k) / 60:.0f}분", flush=True)
    return pd.DataFrame(out).sort_values(["날짜", "game_id"]).reset_index(drop=True)


# ───────────────────────────────────────────────────────── 요약 · 시험
def summary(T, by=None):
    """경기 표 → 합계. by 를 주면 그 열(예: '월')로 나눠서. 손실 합 = 타순만 바꿨으면 더 났을 득점(기댓값)의 합."""
    def one(t):
        return pd.Series({"경기": len(t), "손실 합(점)": round(t["손실"].sum(), 3), "경기당 손실": round(t["손실"].mean(), 4),
                          "손실 SE": round(t["손실"].std(ddof=1) / np.sqrt(len(t)), 4) if len(t) > 1 else np.nan,
                          "타순효과 합(점)": round(t["타순효과"].sum(), 3), "경기당 타순효과": round(t["타순효과"].mean(), 4),
                          "실제순위 중앙": int(t["실제순위"].median()), "위쪽% 중앙": round(t["위쪽%"].median(), 2),
                          "상위 1%": int((t["위쪽%"] < 1).sum()), "하위 50%": int((t["위쪽%"] >= 50).sum())})
    if by is None:
        return one(T).to_frame("전체").T
    return T.groupby(by, sort=True).apply(one)


def calibration(T):
    """시험 — 엔진 값(실제 타순 R/G)이 경기 득점을 맞히나. 득점 = a + b · 엔진 R/G 최소제곱, b 의 HC1 표준오차.
    b 가 0 보다 확실히 크면(t > 2) 경기마다의 엔진 값에 정보가 있음 · 1 과 2 SE 안이면 크기도 맞음.
    평균 차(실제 − 엔진)는 실책 출루(엔진은 타자 아웃) · 9회말 생략 · 연장 때문에 0 이 아님."""
    x = T["실제R/G"].to_numpy(float)
    y = T["득점"].to_numpy(float)
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtX = np.linalg.inv(X.T @ X)
    V = XtX @ (X.T * e ** 2) @ X @ XtX * n / (n - 2)
    se = np.sqrt(np.diag(V))
    d = y - x
    return {"경기": n, "평균 득점": round(y.mean(), 3), "평균 엔진": round(x.mean(), 3),
            "평균 차": round(d.mean(), 3), "차 SE": round(d.std(ddof=1) / np.sqrt(n), 3),
            "기울기 b": round(beta[1], 3), "b SE": round(se[1], 3), "b/SE": round(beta[1] / se[1], 3),
            "(b−1)/SE": round((beta[1] - 1) / se[1], 3), "엔진 값 표준편차": round(x.std(ddof=1), 3),
            "정보 있음": bool(beta[1] / se[1] > 2), "크기 맞음": bool(abs(beta[1] - 1) <= 2 * se[1])}


# ───────────────────────────────────────────────────────── 다음 경기 — 경기 전 타순 짜기
POSITIONS = ["포수", "1루수", "2루수", "3루수", "유격수", "좌익수", "중견수", "우익수", "지명타자"]


def position_lineup(raw_dir, team, season, exclude=()):
    """그 시즌 경기별 선발 수비 자리(중계 원본)로 '자리별 최다 출전' 9명 — 포수 · 1 · 2 · 3루 · 유격 · 좌 · 중 · 우 · 지명.
    한 선수가 두 자리에서 최다면(예: 1루 · 지명) 9자리 선발 횟수 합이 가장 큰 배정(헝가리안).
    exclude = 뺄 선수(부상 · 2군 — 이름 또는 코드). 빠진 자리는 남은 선수 중 그 자리 선발이 많은 선수로(다른 자리도 다시 배정될 수 있음).
    반환 표(자리 · code · 이름 · 그 자리 선발)."""
    from scipy.optimize import linear_sum_assignment
    import _3_pick9 as P9
    team = globals()["team"](team)
    st = P9.starts(raw_dir, team, season)
    s1 = st[st["seq"] == 1]
    nm = s1.groupby("code")["name"].first()
    ex = set(map(str, exclude))
    s1 = s1[~s1["code"].isin(ex) & ~s1["name"].isin(ex)]
    t = s1.groupby(["code", "pos"]).size().unstack(fill_value=0).reindex(columns=POSITIONS, fill_value=0)
    ri, ci = linear_sum_assignment(-t.to_numpy())
    rows = [{"자리": POSITIONS[j], "code": t.index[i], "이름": nm.get(t.index[i], t.index[i]), "그 자리 선발": int(t.iat[i, j])}
            for i, j in zip(ri, ci)]
    return pd.DataFrame(rows).set_index("자리").reindex(POSITIONS).reset_index()


def fixed_lineup(p, raw_dir, team, season, max_pa=18, k_bat=150, method=2, verbose=True):
    """'한 타순으로 144경기' 의 9명과 순서(사용자 10-12).
    9명 — 그 시즌 타석이 많은 순으로 한 명씩, 그 선수가 선발로 나간 수비 자리(많은 순) 중 빈 자리에. 자리가 다 찼으면
          지명타자, 그것도 찼으면 뺌. 9자리가 다 차면 끝. 끝까지 빈 자리는 그 자리 선발이 가장 많은 남은 선수로.
    순서 — 그 시즌 전체 기록(방법 method)으로 리그 평균 투수 상대 9! 1위.
    반환 dict(codes = 순서대로 9 코드, 표 = 자리 · 이름 · 시즌 타석, R/G = 리그 평균 투수 상대 예상 득점)."""
    import _3_pick9 as P9
    team = globals()["team"](team)
    s = str(season)
    q = p[(p["season"].astype(str) == s)]
    x = q[(q["bat_team"] == team) & (q["pa_result"].fillna("").astype(str) != "")].drop_duplicates(["game_id", "pa_no"])
    pa = pd.Series(_nc.code_str(x["batter_code"]).values).value_counts()
    st = P9.starts(raw_dir, team, s)
    st = st[st["seq"] == 1]
    nm = st.groupby("code")["name"].first()
    cnt = st.groupby(["code", "pos"]).size()
    free, pick = set(POSITIONS), {}
    for c in pa.index:
        if len(pick) == 9:
            break
        if c not in nm.index:
            continue
        mine = cnt.loc[c].sort_values(ascending=False) if c in cnt.index.get_level_values(0) else pd.Series(dtype=int)
        pos = next((ps for ps in mine.index if ps in free and ps != "지명타자"), None) or ("지명타자" if "지명타자" in free else None)
        if pos:
            pick[pos] = c
            free.discard(pos)
    for ps in list(free):                               # 빈 자리 — 그 자리 선발이 가장 많은 남은 선수
        cand = [(n, c) for (c, p_), n in cnt.items() if p_ == ps and c not in pick.values()]
        if cand:
            pick[ps] = max(cand)[1]
            free.discard(ps)
    codes9 = [pick[ps] for ps in POSITIONS if ps in pick]
    tab = pd.DataFrame([{"자리": ps, "code": pick[ps], "이름": nm.get(pick[ps], pick[ps]), "시즌 타석": int(pa.get(pick[ps], 0))}
                        for ps in POSITIONS if ps in pick])
    # 순서 — 시즌 전체 기록, 리그 평균 투수 상대(선발 없음 · 상대 팀 없음 → 리그)
    pr = p[p["season"].astype(str).isin([str(int(s) - 1), s])]
    st2 = M.starts_table(q)
    st2["code"] = _nc.code_str(st2["code"]).fillna("").values
    S = inputs(q, s, BT.prep_baserun(pr), st2, k_bat, 200, method=method)
    per, _, _, _ = inning_rates(S, codes9, team, None, None)
    inp = BT.batter_inputs(S, codes9, S["braw"])
    ev = MatchupIdEvaluator(per, [inp["엔진"][c] for c in codes9], max_pa=max_pa, OR=S["OR"])
    lus, vals = evaluate_all_id(ev)
    b = int(np.argmax(vals))
    order = [codes9[i] for i in lus[b]]
    lab = S["blab"]
    tab["타순"] = [order.index(c) + 1 for c in tab["code"]]
    if verbose:
        print("고정 타순(시즌 타석 순 · 자리 겹치면 다음 자리 → 지명 → 뺌):",
              " → ".join(lab.get(c, nm.get(c, c)) for c in order), f"(리그 평균 투수 상대 {float(vals[b]):.3f} R/G)")
    return dict(codes=order, 표=tab.sort_values("타순").reset_index(drop=True), RG=float(vals[b]))


def find_pitcher(p, name, team):
    """이름(또는 표시이름) → 투수 코드. 그 팀 투구 기록(가장 최근 시즌부터)에서 하나뿐일 때만. 못 찾으면 None."""
    if not name:
        return None
    team = globals()["team"](team)
    for s in sorted(p["season"].astype(str).unique(), reverse=True):
        q = p[(p["season"].astype(str) == s) & (p["field_team"] == team)]
        lab = _nc.labels(q, "pitcher")
        hit = [c for c, v in lab.items() if v == name] or [c for c, v in lab.items() if v.split("(")[0] == name]
        if len(hit) == 1:
            return hit[0]
    return None


def next_game(p_all, season, team, run_seasons, lineup, opp, starter=None, method=2, prior_season=None, k_bat=150,
              k_pit=200, max_pa=18, top=10, platoon=True):
    """다음 경기 — 지금까지 기록으로 9명(코드 lineup)의 9! 전수, 최고 타순을 짬.
    season 기록이 아직 없으면(시즌 첫 경기 전) 지난 시즌 전체 기록 하나(방법 무관). starter = 상대 예고 선발 코드(None 이면 상대 팀 투수 평균).
    반환 dict(표 = 상위 top 타순, best, 평균 · 중앙, 쓴 기록)."""
    team, opp = globals()["team"](team), globals()["team"](opp)
    s = str(season)
    ss = p_all["season"].astype(str)
    p = p_all[ss == s]
    ps0 = str(prior_season or int(s) - 1)
    pp = p_all[ss == ps0]
    _pr = p_all[ss.isin([str(x) for x in run_seasons if str(x) <= s])]        # 좌우 비율 — 지금까지 기록 전부(경기 전이라 뒤 기록 없음)
    plat = platoon_table(M.pa_frame(BT.ibb_as_bb(_pr), report=False)) if platoon and len(_pr) else None      # 12-02 사용자 — 좌우 표도 고의4구 볼넷(위 `season_table` 쪽과 같게)
    if len(p):
        pr = p_all[ss.isin([str(x) for x in run_seasons if str(x) < s])]
        d = max(p["game_date"])
        br = BT.prep_baserun(pd.concat([pr, p[p["game_date"] < d[:7] + "-01"]]))
        st = M.starts_table(p)
        st["code"] = _nc.code_str(st["code"]).fillna("").values
        S = inputs(p, s, br, st, k_bat, k_pit, prior=prior_counts(pp) if len(pp) else None, method=method, plat=plat)
        used = f"{s} {d} 까지 + 방법 {method}" + (" + 좌우" if plat else "")
    else:
        pr = p_all[ss.isin([str(x) for x in run_seasons if str(x) <= ps0])]
        st = M.starts_table(pp)
        st["code"] = _nc.code_str(st["code"]).fillna("").values
        S = inputs(pp, ps0, BT.prep_baserun(pr), st, k_bat, k_pit, method=method, plat=plat)
        used = f"{ps0} 시즌 전체({s} 기록 없음)" + (" · 그대로(수축 없음)" if method == 0 else "")
    per, k, avg, n = inning_rates(S, list(lineup), team, opp, starter)
    inp = BT.batter_inputs(S, list(lineup), S["braw"])
    ev = MatchupIdEvaluator(per, [inp["엔진"][c] for c in lineup], max_pa=max_pa, OR=S["OR"])
    lus, vals = evaluate_all_id(ev)
    del ev
    nm = lambda c: S["blab"].get(c, S["braw"].get(c, c))
    o = np.argsort(-vals)[:top]
    tab = pd.DataFrame({"순위": range(1, len(o) + 1), "R/G": np.round(vals[o], 4),
                        "최고 대비": np.round(vals[o] - vals[o[0]], 4),
                        "타순": [" → ".join(nm(lineup[i]) for i in lus[j]) for j in o]})
    return dict(표=tab, best=[lineup[i] for i in lus[o[0]]], 최고=float(vals[o[0]]), 평균=float(vals.mean()),
                중앙=float(np.median(vals)), 선발이닝=k, 선발평균아웃=avg, 선발등판=n, 기록=used,
                상대선발=(S["plab"].get(starter) if starter else None))

"""
포스트시즌 한 경기 시뮬레이션 — 상대 전적 배율 · 양쪽 공격 · 역할별 불펜
========================================================================
(`_11_postseason` 노트북)

두 팀 라인업과 선발을 정해 한 경기를 여러 번 굴립니다. 타석마다 타자 벡터 × 투수 벡터를 log5 로 합쳐
결과(14개)를 뽑고, 주자 진루는 타순 엔진과 같은 `_3_engine.trans_id_pa` 로 굴립니다. 두 팀 공격을 다
실제로 굴립니다(`_2_bullpen.simulate_game` 은 상대 득점을 실측 분포에서 뽑음).

배율 — 같은 시즌 정규시즌 기록, 결과 14개 전부. 타석 수에 배율을 곱해 합친 뒤 리그 평균 쪽으로 수축합니다.
    타자 b 가 팀 T 의 선발 s 를 상대할 때
        타자   (시즌 − T 상대) × 1  +  (T 상대 − s 상대) × w_team  +  (s 상대) × w_h2h
        투수   (시즌 − b 의 팀 상대) × 1  +  (b 의 팀 상대) × w_team
    타자 b 가 팀 T 의 불펜을 상대할 때
        타자   (시즌 − T 상대) × 1  +  (T 상대) × w_team
        불펜   그 팀 그 역할 투수 전체의 시즌 기록 (`_2_bullpen.role_vectors`, 역할은 `_4_offense_lineup` 9부와 같은 규칙)
        선발전환  그날 구원으로 쓸 수 있는 선발 자원(`pen_available`)의 시즌 기록 × 첫 바퀴 비율(`tto_ratio`), 균등 평균
                 (선발 자원 = 그 팀 정규시즌 선발 10회 이상, 또는 5회 이상 · 등판의 절반 이상 선발)
    w_team = w_h2h = 1 이면 시즌 기록 그대로 — 타순 엔진과 같은 벡터입니다. 맞대결(그 타자 ↔ 그 투수) 타석은 타자 ·
    투수 양쪽 시즌 기록에 똑같이 들어 있으므로, 더 주는 무게(w_h2h)는 타자 쪽에만 한 번 줍니다.
    수축: 합친 타석 n_w = Σ 배율 × 타석 으로 (n_w · 비율 + K · 리그) / (n_w + K) — 타자 k_bat, 투수 k_pit.
    벡터는 '자유 타격 타석' 기준(`_2_matchup.pa_frame`): 희생 시도 · 고의4구 · 타격방해 제외, 그라운드홈런은 4루타(4B, 10-12).
    고의4구는 선수별 `AdvParams.ibb` 로 1루 빈 득점권에서만 다시 들어갑니다.

경기 틀 — 포스트시즌: 9회, 연장 15회까지, 그래도 동점이면 무승부. 홈 팀이 이기고 있으면 9회말 생략, 9회 이후 말
공격에서 앞서는 순간 끝내기. 승률 = 승 / (승 + 패).
선발은 잡은 아웃 `exit_outs` 에서 내려가고(그 순간 점수 상태로 역할 선택), 이후 매 이닝 시작 때 점수 상태로 역할
(`_2_bullpen.score_state` — 세이브 상황 마무리 · 리드 승리조 · 동점~2점 뒤짐 추격조 · 3점 이상 뒤짐 패전조).
진루 · 병살 · 고의4구 파라미터는 `_3_backtest.batter_inputs` 의 '실책포함'(실책 · 야수선택을 실측 비율로) —
실제 점수와 맞춰 보는 경기라서입니다(엔진 설정은 실책 = 아웃이라 득점이 낮게 나옴).
"""

import bisect
import gzip
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _2_bullpen as BP
import _2_kbo_pitching as KP
import _2_matchup as M
import _3_backtest as BT
import _3_re24 as RE24M
from _3_engine import OUTCOMES, IdEvaluator, OutsOR, _norm_params, evaluate_all_id, trans_id_pa

POST_ROUNDS = {"kbo_ps_wd": "와일드카드", "kbo_ps_sp": "준플레이오프",
               "kbo_ps_po": "플레이오프", "kbo_ps_ks": "한국시리즈"}
N_OC = len(OUTCOMES)
_Z = np.zeros(N_OC)

# 선발의 구원 등판 (2024 · 25 포스트시즌 분석, `결과/규칙감사_2026.md` '선발의 구원 등판')
SP_MIN_STARTS = 10     # 선발 자원 = 그 팀 정규시즌 선발 등판 10회 이상,
SP_MIN_LOW = 5         #   또는 5회 이상이면서 등판의 절반 이상이 선발(시즌 중 합류한 외국인 선발 — 2024 LG 에르난데스 9회)
SP_MIN_SHARE = 0.5
SP_REST_DAYS = 2       # 선발 등판 뒤 이 날수까지(날짜 기준 — 다음 날 · 그다음 날)는 구원 불가. 실측 0/56. 구원 등판 뒤엔 제한 없음
START_REST_WARN = 3    # 지정 선발의 휴식이 이 날수 이하면 경고 (포스트시즌 선발 64번 중 3일 이하 6번)
TTO_PSEUDO = "공개본에서 뺌"        # 첫 바퀴 비율 수축 — 결과마다 기대 건수(공개본에서 뺌)를 분자 · 분모에 더함(3루타처럼 드문 결과가 튀지 않게)
RUN_BANDS = (0.5, 1.4)  # 득점 판정 — 실제 ÷ 예측 득점 < 0.5 못 냄 · 0.5 ~ 1.4 적당 · ≥ 1.4 완벽
RUN_LABELS = ("못 냄", "적당", "완벽")
Q_LO, Q_UP = 0.05, 0.95  # 경기별 득점 범위 — 하한(이보다 적게 낼 확률 5% 미만) · 상한(이보다 많이 낼 확률 5% 이하)


# ------------------------------------------------------------ 시즌 재료
def _counts(pa, keys):
    x = pd.crosstab([pa[k] for k in keys], pa["outcome"]).reindex(columns=OUTCOMES, fill_value=0)
    return {(k if isinstance(k, tuple) else (k,)): v.astype(float) for k, v in zip(x.index, x.to_numpy())}


def season_inputs(p_all, season, run_seasons, raw_dir="raw", k_bat="공개본에서 뺌", k_pit="공개본에서 뺌", verbose=True, box=None, baserun=None,
                  platoon=False, park=False):
    """그 시즌 정규시즌 기록으로 시뮬레이션 재료를 만듭니다. 반환 dict.

    p_all       정규시즌 투구 기록(여러 시즌 가능, season 열은 문자열)
    run_seasons 주루 · 아웃 보정 · 실책 비율에 쓸 시즌(그 시즌까지만 — 예: 2025 면 2024 · 2025)
    box         그 시즌 박스스코어(`KP.build_boxscores`)를 이미 읽었으면 넘김 — p 의 경기만 골라 씀(`asof_game_runs`)
    baserun     `BT.prep_baserun` 결과를 이미 만들었으면 넘김 — 그러면 run_seasons 는 안 씀
    역할(등판 10 이상)에 '추격조' 가 없는 팀은 그 팀 구원 타석 전체로 '추격조' 를 채움(시즌 초반 — 없는 역할의 상태가 추격조로 감).
    platoon=True  좌우 상성(10-13 사용자) — run_seasons 기록(그 시즌까지 최대 3시즌)으로 개인 좌우 비율 · 리그 좌우 비율 · 맞대결(`plat_inputs`)
    park=True     구장 효과(10-13 사용자) — run_seasons 기록으로 구장 배율, 선수 기록은 그 시즌에 뛴 구장들을 걷어 냄(`park_inputs`)
    둘 다 False 면 예전과 똑같음(4-2 · 4-3 · 15번).
    """
    s = p_all["season"].astype(str)
    p = p_all[s == str(season)].copy()
    pr = p_all[s.isin([str(x) for x in run_seasons])]
    S = dict(season=str(season), p=p, k_bat=k_bat, k_pit=k_pit)
    S.update(baserun if baserun is not None else BT.prep_baserun(pr))   # opps · fc_eng · fc_real · OR
    S.update(BT.prep_batters(p))                       # bat · gr · lam · pa_mu · lg · n_lg
    pa = S["pa_mu"]
    pa["_bc"] = _nc.code_str(pa["batter_code"]).fillna("").values
    S["lg_arr"] = np.array([S["lg"].get(o, 0.0) for o in OUTCOMES])
    S["CB"] = _counts(pa, ["_bc"])
    S["CBT"] = _counts(pa, ["_bc", "field_team"])
    S["CH"] = _counts(pa, ["_bc", "_rpc"])              # 12-02 사용자 — 결과 · 맞대결은 기록 투수(`_rpc`, `_3_backtest.prep_batters`)
    S["CP"] = _counts(pa, ["_rpc"])
    S["CPT"] = _counts(pa, ["_rpc", "bat_team"])
    # 불펜 역할 — `_4_offense_lineup` 9부와 같은 규칙(세이브 기록 + 교체 감지, 등판 10 이상)
    if box is None:
        box = KP.build_boxscores(raw_dir, season=[str(season)], verbose=False)
    box = box[box["game_id"].isin(set(p["game_id"]))]
    box = KP.add_save_hold(box, pitch_df=p, verbose=False)
    app = BP.appearances(p)
    S["roles"] = BP.classify(app, min_app=10, saves=BP.saves_from_box(box, app))
    S["reg_mix"] = reg_role_mix(p, S["roles"])          # 그해 정규시즌 상태 × 역할 실측 비율 (BULLPEN = '정규시즌비율')
    S["role_vec"] = {}
    _ps = pa.sort_values(["game_id", "pa_no"])
    _rel = _ps[_ps["_pc"] != _ps.groupby(["game_id", "field_team"])["_pc"].transform("first")]
    _rc = _counts(_rel, ["field_team"]) if len(_rel) else {}
    for tm in sorted(p["field_team"].dropna().unique()):
        rv = BP.role_vectors(pa, S["roles"][S["roles"].field_team == tm], tm)
        S["role_vec"][tm] = {r: _shrink(_vec_counts(v, n), S["lg_arr"], k_pit) for r, (v, n) in rv.items()}
        if "추격조" not in S["role_vec"][tm]:
            S["role_vec"][tm]["추격조"] = _shrink(_rc.get((tm,), _Z), S["lg_arr"], k_pit)
    # 선발 잡은 아웃 (선발 등판 한 경기 = 한 행)
    st = M.starts_table(p)
    st["code"] = _nc.code_str(st["code"]).fillna("").values
    S["starts"] = st
    S["start_outs"] = st.groupby(["code", "team"])["아웃"].agg(["mean", "size"])
    S["start_outs_lg"] = float(st["아웃"].mean()) if len(st) else 15.0
    # 선발의 구원 등판 — 선발 자원 · 등판 날짜 · 첫 바퀴 비율
    S["apps"] = pitch_apps(p)
    S["sp_pool"] = sp_pool(st, S["apps"])
    S["tto1"] = tto_ratio(pa)
    S["blab"] = _nc.labels(p, "batter")
    S["plab"] = _nc.labels(p, "pitcher")
    _b = pa[["_bc", "batter_name"]]
    S["braw"] = _b.groupby("_bc")["batter_name"].agg(lambda x: x.value_counts().index[0]).to_dict()
    S["_par"] = {}
    if platoon or park:
        pa3 = M.pa_frame(BT.ibb_as_bb(pr), report=False)   # 12-02 검토 — 좌우 · 구장 재료도 주 벡터와 같게(2-0 · 3-0 · 3-1 고의4구 = 볼넷, 사본)
        pa3 = pa3[pa3["outcome"].isin(OUTCOMES)].copy()
        pa3["_bc"] = _nc.code_str(pa3["batter_code"]).fillna("").values
        pa3["_pc"] = _nc.code_str(pa3["pitcher_code"]).fillna("").values
        pa3["_rpc"] = BT.rec_codes(pa3)                    # 12-02 — 기록 투수(좌우 결과 세기, 빈 값이면 멈춤)
        if platoon:
            S["plat"] = plat_inputs(pa3, pa)
        if park:
            S.update(park_inputs(pa3, pa))
    if verbose:
        print(f"{season} 정규시즌 {p.game_id.nunique():,}경기 · 리그 {S['n_lg']:,}타석 · 주루 {sorted(pr.season.astype(str).unique())} · "
              f"불펜 분류 {len(S['roles'])}명 · 선발 등판 {len(st):,} (평균 {S['start_outs_lg']:.3f}아웃)")
    return S


def tto_ratio(pa, a=TTO_PSEUDO):
    """정규시즌 선발이 타순 첫 바퀴(그 경기에서 그 타자를 처음 상대)에서 낸 결과 ÷ 선발 전체 결과 — 결과 14개 비율.

    선발이 구원으로 나오면 타자를 한 번씩만 상대하므로 그 투수 벡터에 곱합니다. 선발 = 그 경기 그 팀의 첫 투수.
    비율 = (첫 바퀴 건수 + a) / (첫 바퀴 타석 × 선발 전체 비율 + a) — 드문 결과(3루타 등)는 1 쪽으로, 없는 결과는 1.
    """
    x = pa.sort_values(["game_id", "pa_no"])
    first = x.groupby(["game_id", "field_team"])["_pc"].transform("first")
    x = x[x["_pc"] == first]
    tto = x.groupby(["game_id", "_pc", "_bc"]).cumcount() + 1
    c_all = x["outcome"].value_counts().reindex(OUTCOMES, fill_value=0).to_numpy(float)
    c1 = x.loc[tto == 1, "outcome"].value_counts().reindex(OUTCOMES, fill_value=0).to_numpy(float)
    e1 = c1.sum() * c_all / max(c_all.sum(), 1.0)
    return (c1 + a) / (e1 + a)


def pitch_apps(*dfs):
    """투구 기록(여러 개) → 등판 표, 투수-경기 한 행: game_id · team · code · date(날짜) · 선발(그 경기 그 팀 첫 투수)."""
    parts = []
    for d in dfs:
        if d is None or not len(d):
            continue
        x = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
        if "play_date" in x.columns:                      # 11-14 — 등판 날짜는 실제로 던진 날(서스펜디드 경기: 재개한 날 나온 투수는 재개한 날). 칸이 없는 옛 자료는 game_date
            x = x.assign(game_date=x["play_date"].where(x["play_date"].notna() & (x["play_date"].astype(str) != ""), x["game_date"]))
        x = x[["game_id", "game_date", "field_team", "pitcher_code"]]
        x = x.assign(code=_nc.code_str(x["pitcher_code"]).fillna("").values)
        a = x.groupby(["game_id", "field_team", "code"], sort=False)["game_date"].first().rename("date").reset_index()
        fst = x.groupby(["game_id", "field_team"])["code"].first()
        a["선발"] = [fst.get((g, t)) == c for g, t, c in zip(a.game_id, a.field_team, a.code)]
        parts.append(a)
    a = pd.concat(parts, ignore_index=True).rename(columns={"field_team": "team"})
    a["date"] = pd.to_datetime(a["date"])
    a = a[a.code != ""]
    return a.drop_duplicates(["game_id", "code"]).reset_index(drop=True)


def sp_pool(starts, apps=None, min_starts=SP_MIN_STARTS, min_low=SP_MIN_LOW, min_share=SP_MIN_SHARE):
    """선발 자원 {팀: [코드, 선발 등판 많은 순]} — 그 팀 정규시즌 선발 등판 min_starts 회 이상, 또는 min_low 회 이상이면서
    그 팀 등판의 min_share 이상이 선발(apps = `pitch_apps` 표를 줄 때만; 정규시즌 경기만 셈)."""
    c = starts.groupby(["team", "code"]).size()
    keep = c >= min_starts
    if apps is not None:
        a = apps[apps.game_id.isin(set(starts.game_id))].groupby(["team", "code"]).size().reindex(c.index).fillna(0)
        keep = keep | ((c >= min_low) & (c >= min_share * a))
    c = c[keep].sort_values(ascending=False)
    out = {}
    for (t, code), _n in c.items():
        out.setdefault(t, []).append(code)
    return out


def pen_available(apps, pool, date, today_sp=None, rest_days=SP_REST_DAYS, labels=None):
    """그 날짜에 구원으로 쓸 수 있는 선발 자원. 오늘 선발, 그리고 마지막 등판이 선발이고 그 뒤 rest_days 일 이내(날짜 기준)인
    투수는 뺍니다. 구원 등판 뒤엔 제한 없음(포스트시즌에 불펜으로 돌린 선발은 다음 날도 나옴). 반환 (가능 코드 목록, 표)."""
    d = pd.Timestamp(date)
    labels = labels or {}
    ok, rows = [], []
    for c in pool:
        h = apps[(apps.code == c) & (apps.date < d)]
        if len(h):
            last = h.sort_values(["date", "선발"]).iloc[-1]
            rest, kind, ld = int((d - last.date).days), ("선발" if last.선발 else "구원"), last.date.date()
        else:
            rest, kind, ld = None, None, None
        if c == today_sp:
            why = "오늘 선발"
        elif kind == "선발" and rest <= rest_days:
            why = f"선발 {rest}일 전"
        else:
            why = ""
        if not why:
            ok.append(c)
        rows.append({"code": c, "투수": labels.get(c, c), "마지막 등판": ld, "직전": kind, "휴식일": rest,
                     "구원 가능": not why, "사유": why})
    return ok, pd.DataFrame(rows, columns=["code", "투수", "마지막 등판", "직전", "휴식일", "구원 가능", "사유"])


def start_rest(apps, code, date):
    """지정 선발의 휴식일(마지막 등판일 → 경기 날짜, 날짜 기준)과 직전 등판 종류. 기록이 없으면 (None, None)."""
    h = apps[(apps.code == code) & (apps.date < pd.Timestamp(date))]
    if not len(h):
        return None, None
    last = h.sort_values(["date", "선발"]).iloc[-1]
    return int((pd.Timestamp(date) - last.date).days), ("선발" if last.선발 else "구원")


def season_starts(p_reg, season):
    """그 시즌 정규시즌 선발 등판 표(`M.starts_table`, code 정리) — `post_pen` · `sp_usage` 에 넘기면 다시 안 만듭니다."""
    reg = p_reg[p_reg["season"].astype(str) == str(season)]
    st = M.starts_table(reg)
    st["code"] = _nc.code_str(st["code"]).fillna("").values
    return st


def _post_ctx(p_reg, p_post, season, starts=None, apps=None, min_starts=SP_MIN_STARTS):
    """post_pen · sp_usage 공통 재료: (등판 표, 선발 자원, 그 포스트시즌에 나온 (코드, 팀), 포스트시즌 투구, 표시이름)."""
    reg = p_reg[p_reg["season"].astype(str) == str(season)]
    q = p_post[p_post["season"].astype(str) == str(season)]
    if apps is None:
        apps = pitch_apps(reg, q)
    if starts is None:
        starts = season_starts(p_reg, season)
    pool = sp_pool(starts, apps, min_starts)
    qq = q[q["round_code"].isin(list(POST_ROUNDS))]
    ap = apps[apps.game_id.isin(set(qq.game_id))]
    on = set(zip(ap.code, ap.team))
    cols = ["pitcher_code", "pitcher_name"]
    lab = _nc.labels(pd.concat([reg[cols], q[cols]]), "pitcher")
    return apps, pool, on, qq, lab


def post_pen(p_reg, p_post, season, starts=None, apps=None, min_starts=SP_MIN_STARTS, rest_days=SP_REST_DAYS,
             roster=True):
    """지난 포스트시즌 경기마다 양 팀의 구원 가능 선발 자원.

    선발 자원 = `sp_pool` (그해 정규시즌 그 팀 선발 10회 이상, 또는 5회 이상 · 등판의 절반 이상 선발). roster=True 면 그 포스트시즌에 그 팀으로 한 번이라도 나온
    투수만(엔트리 대용 — '실제로 나온 선발'을 쓰는 것과 같은 수준의 사후 정보). 휴식은 그해 정규시즌 + 포스트시즌 등판 날짜로.
    반환 표, (경기, 팀) 한 행: game_id 날짜 팀 오늘선발 풀(코드 목록) 가능(코드 목록) 불가(사유 문자열).
    starts · apps 를 주면(`season_starts` · `pitch_apps`) 다시 만들지 않습니다.
    """
    apps, pool, on, _qq, lab = _post_ctx(p_reg, p_post, season, starts, apps, min_starts)
    rows = []
    for g in post_games(p_post, season).itertuples(index=False):
        for tm, sp in ((g.home, g.home_sp), (g.away, g.away_sp)):
            pl = [c for c in pool.get(tm, []) if not roster or (c, tm) in on]
            ok, tab = pen_available(apps, pl, g.날짜, sp, rest_days, lab)
            rows.append({"시즌": str(season), "game_id": g.game_id, "날짜": g.날짜, "팀": tm, "오늘선발": sp, "풀": pl,
                         "가능": ok, "가능이름": " ".join(lab.get(c, c) for c in ok),
                         "불가": " ".join(f"{r.투수}({r.사유})" for r in tab.itertuples() if r.사유 and r.사유 != "오늘 선발")})
    return pd.DataFrame(rows)


def sp_usage(p_reg, p_post, season, starts=None, apps=None, min_starts=SP_MIN_STARTS):
    """근거 표 — 지난 포스트시즌 경기마다 (그 팀 선발 자원 × 경기) 한 행: 휴식일(날짜 기준, 마지막 등판일 → 그 경기 날짜) ·
    직전(선발 · 구원) · 오늘(선발 · 구원 · 안 나옴) · 타석(오늘 상대한 타석). 선발 자원은 `post_pen` 과 같음(엔트리 대용 포함)."""
    apps, pool, on, qq, lab = _post_ctx(p_reg, p_post, season, starts, apps, min_starts)
    x = qq[qq["pa_result"].fillna("") != ""]
    npa = x.assign(_c=_nc.code_str(x["pitcher_code"]).fillna("").values).groupby(["game_id", "_c"]).size()
    ap = apps.set_index(["game_id", "code"])["선발"]
    rows = []
    for g in post_games(p_post, season).itertuples(index=False):
        d = pd.Timestamp(g.날짜)
        for tm in (g.home, g.away):
            for c in pool.get(tm, []):
                if (c, tm) not in on:
                    continue
                h = apps[(apps.code == c) & (apps.date < d)]
                if len(h):
                    last = h.sort_values(["date", "선발"]).iloc[-1]
                    rest, kind = int((d - last.date).days), ("선발" if last.선발 else "구원")
                else:
                    rest, kind = None, None
                t = ap.get((g.game_id, c))
                today = "안 나옴" if t is None else ("선발" if bool(t) else "구원")
                rows.append({"시즌": str(season), "라운드": g.라운드, "날짜": g.날짜, "팀": tm, "투수": lab.get(c, c),
                             "휴식일": rest, "직전": kind, "오늘": today, "타석": int(npa.get((g.game_id, c), 0))})
    return pd.DataFrame(rows)


def sp_relief_vector(S, codes, bat_team, w_team=1.0):
    """구원으로 나오는 선발 자원 벡터 — 각자 (시즌 − 상대팀) + 상대팀 × w_team 을 K_PIT 수축한 벡터에 첫 바퀴 비율
    (S['tto1'])을 곱해 맞춘 뒤 균등 평균. codes 가 비면 None."""
    lg, kp = S["lg_arr"], S["k_pit"]
    r = S.get("tto1")
    r = np.ones(N_OC) if r is None else r
    vs = []
    for c in codes or []:
        v = _shrink(pitcher_counts(S, c, bat_team, w_team), lg, kp) * r
        vs.append(v / v.sum())
    if not vs:
        return None
    v = np.mean(vs, axis=0)
    return v / v.sum()


def _relief_states(q):
    """투구 기록 → 구원 타석 표(game_id · field_team · _pc · 상태). 상태 = 그 타석 첫 투구 때 수비 팀 기준 점수차 · 이닝 · 아웃
    (`_2_bullpen.score_state`, 모델의 역할 선택과 같은 규칙). 구원 = 그 경기 그 팀의 첫 투수가 아닌 투수."""
    q = q.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    q = q.assign(_pc=_nc.code_str(q["pitcher_code"]).fillna("").values)
    first = q.groupby(["game_id", "field_team"])["_pc"].first()
    g = q.groupby(["game_id", "pa_no"], sort=False)
    a, z = g.first(), g.last()
    a = a.assign(_pc=z["_pc"].values, _res=z["pa_result"].fillna("").values).reset_index()
    a = a[a._res != ""]
    a = a[[first.get((gi, t)) != c for gi, t, c in zip(a.game_id, a.field_team, a._pc)]]
    if not len(a):
        return a.assign(상태=[])
    home = a.field_team == a.home_team
    hs = pd.to_numeric(a.home_score, errors="coerce").fillna(0)
    as_ = pd.to_numeric(a.away_score, errors="coerce").fillna(0)
    lead = np.where(home, hs - as_, as_ - hs).astype(int)
    inn = pd.to_numeric(a.inning, errors="coerce").fillna(9).astype(int)
    outs = pd.to_numeric(a.outs, errors="coerce").fillna(0).astype(int)
    a["상태"] = [BP.score_state(int(d), int(i), int(o)) for d, i, o in zip(lead, inn, outs)]
    return a[["game_id", "field_team", "_pc", "상태"]]


def reg_role_mix(p, roles):
    """그해 정규시즌 구원 타석의 (점수 상태 × 그 투수의 정규시즌 역할) 비율 → {상태: {역할: 비율}}.
    리그 전체로 세고 역할 없는 투수(등판 10 미만 · 선발)는 뺌. `BULLPEN = '정규시즌비율'` 이면 상태마다 이 비율로 그 팀 역할 벡터를
    섞습니다(`bullpen_vectors`) — 그해 기록만. 2024 · 25 정규시즌: 지고 있을 때 패전조 45 / 40% · 승리조 35 / 20% · 추격조 16 / 35% …"""
    if roles is None or not len(roles):
        return {}
    a = _relief_states(p)
    if not len(a):
        return {}
    rmap = dict(zip(zip(_nc.code_str(roles.pcode).values, roles.field_team), roles.역할))
    t = pd.DataFrame({"상태": a["상태"].values, "역할": [rmap.get((c, tm)) for c, tm in zip(a._pc, a.field_team)]}).dropna()
    t = t[t["역할"] != ""]
    out = {}
    for st, x in t.groupby("상태"):
        c = x["역할"].value_counts()
        out[st] = {r: float(v / c.sum()) for r, v in c.items()}
    return out


def _vec_counts(v, n):
    return np.array([v.get(o, 0.0) for o in OUTCOMES]) * n


def _shrink(c, lg, k):
    """카운트 c(배율을 곱한 타석) → (n·비율 + k·리그)/(n + k) = (c + k·리그)/(n + k)."""
    n = float(c.sum())
    out = (c + k * lg) / (n + k) if n + k > 0 else lg.copy()
    return out / out.sum()


def params(S, codes):
    """타자 코드별 AdvParams('실책포함'). 한 번 만든 선수는 다시 만들지 않습니다."""
    need = [c for c in codes if c not in S["_par"]]
    if need:
        inp = BT.batter_inputs(S, need, S["braw"])
        S["_par"].update(inp["실책포함"])
    return [S["_par"][c] for c in codes]


# ------------------------------------------------------------ 배율 결합
def batter_counts(S, b, opp, starter=None, w_team=1.0, w_h2h=1.0):
    """타자 b(코드)가 팀 opp 를 상대할 때의 배율 카운트. starter 를 주면 그 투수와의 맞대결에 w_h2h."""
    cb, cbt = S["CB"].get((b,), _Z), S["CBT"].get((b, opp), _Z)
    if starter is None:
        return (cb - cbt) + w_team * cbt
    ch = S["CH"].get((b, starter), _Z)
    return (cb - cbt) + w_team * (cbt - ch) + w_h2h * ch


def pitcher_counts(S, s, opp_bat, w_team=1.0):
    """투수 s(코드)가 팀 opp_bat 타선을 상대할 때의 배율 카운트(맞대결 무게는 타자 쪽에서만)."""
    cp, cpt = S["CP"].get((s,), _Z), S["CPT"].get((s, opp_bat), _Z)
    return (cp - cpt) + w_team * cpt


HOME_PSEUDO = "공개본에서 뺌"     # 홈 이점 비율 수축 — 결과마다 기대 건수(공개본에서 뺌)를 분자 · 분모에 더함(드문 결과가 튀지 않게)


def home_factors(pa, a=HOME_PSEUDO):
    """홈 이점(10-09, 11번 5부 (2)) — 홈 팀 공격 · 원정 팀 공격의 결과 비율 ÷ 전체 비율, 결과 14개.
    pa = 타석 표(`_2_matchup.pa_frame`, outcome · bat_team · home_team). 반환 {"홈": 배율, "원정": 배율}.
    `offense(hf=…)` 에 넘기면 log5 로 합친 확률에 곱하고 다시 1 로 맞춥니다."""
    is_home = (pa["bat_team"] == pa["home_team"]).to_numpy()
    tot = pd.Series(pa["outcome"]).value_counts().reindex(OUTCOMES, fill_value=0).to_numpy(float)
    p = tot / tot.sum()
    out = {}
    for lab, m in (("홈", is_home), ("원정", ~is_home)):
        c = pd.Series(pa["outcome"][m]).value_counts().reindex(OUTCOMES, fill_value=0).to_numpy(float)
        q = (c + a * p) / (c.sum() + a)
        out[lab] = np.where(p > 0, q / np.where(p > 0, p, 1.0), 1.0)
    return out


def _log5(b, p, lg):
    m = np.where(lg > 0, b * p / np.where(lg > 0, lg, 1.0), 0.0)
    t = m.sum()
    return m / t if t > 0 else b


def bullpen_vectors(S, fld_team, mix=None, extra=None):
    """수비 팀 불펜 — 점수 상태별로 쓸 벡터. 반환 {역할 이름: 벡터} (키는 `_2_bullpen.STATE_ROLE` 의 역할 이름).

    extra = {'선발전환': 벡터} — 그날 구원 가능한 선발 자원(`sp_relief_vector`). mix 에 '선발전환' 비율이 있을 때만 섞이고,
            없으면(쓸 선발 자원이 없는 날) 그 몫은 나머지 역할에 비율대로 나눕니다.

    mix=None   정규시즌식 — 상태마다 한 역할(세이브 마무리 · 리드 승리조 · 접전 추격조 · 지고 있음 패전조)
    mix={상태: {역할: 비율}}  포스트시즌식 — 그 상태에서 역할 벡터를 비율대로 섞음(`role_mix`). 그 팀에 없는 역할은 빼고
               나머지 비율을 다시 맞춤. 키는 그 상태의 역할 이름으로 둡니다(SAVE → '마무리' 칸에 SAVE 혼합).
    """
    roles = S["role_vec"].get(fld_team, {})
    if not mix:
        return dict(roles)
    if extra:
        roles = {**roles, **{k: v for k, v in extra.items() if v is not None}}
    out = {}
    for st, role in BP.STATE_ROLE.items():
        w = {r: x for r, x in mix.get(st, {}).items() if r in roles and x > 0}
        if not w:
            if role in roles:
                out[role] = roles[role]
            continue
        t = sum(w.values())
        v = sum(roles[r] * (x / t) for r, x in w.items())
        out[role] = v / v.sum()
    return out


def offense(S, lineup, bat_team, fld_team, starter, exit_outs, w_team=1.0, w_h2h=1.0, cache=None, mix=None,
            pen_sp=None, hf=None, park=None):
    """한 팀의 공격 재료: lineup(코드 9명)이 fld_team 의 선발(코드) · 불펜을 상대.

    exit_outs = 그 선발이 내려가는 잡은 아웃. cache = 같은 라인업끼리 나눠 쓰는 진루 전이 캐시(dict).
    mix = 포스트시즌식 불펜 비율(`bullpen_vectors`), None 이면 정규시즌식.
    pen_sp = fld_team 의 그날 구원 가능 선발 자원 코드(`pen_available`) — mix 에 '선발전환' 비율이 있을 때만 쓰임.
    hf = 홈 이점 배율(`home_factors(…)["홈"]` 또는 `["원정"]`) — 주면 결과 확률에 곱하고 1 로 맞춤. None 이면 홈 이점 없음(기본).
    park = 경기 구장(S 에 구장 재료가 있을 때만 쓰임 — `season_inputs(park=True)`). 좌우는 S 에 재료가 있으면 선발 상대에(`matchup`).
    반환 dict(cum={'선발' 또는 역할: [9명 누적확률]}, par, exit, cache, vec=…표시용)
    """
    lg, kb, kp = S["lg_arr"], S["k_bat"], S["k_pit"]
    pv = _shrink(pitcher_counts(S, starter, bat_team, w_team), lg, kp)
    extra = {"선발전환": sp_relief_vector(S, pen_sp, bat_team, w_team)} if (mix and pen_sp) else None
    roles = bullpen_vectors(S, fld_team, mix, extra)
    vec, cum = {"선발": []}, {"선발": []}
    for r in roles:
        vec[r], cum[r] = [], []
    for b in lineup:
        ms = [("선발", matchup(S, b, bat_team, fld_team, starter, w_team, w_h2h, hf=hf, park=park))]
        ms += [(r, role_matchup(S, b, fld_team, rv, w_team, hf=hf, park=park)) for r, rv in roles.items()]
        for key, m in ms:
            vec[key].append(m)
            c = np.cumsum(m)
            cum[key].append([float(x) for x in c / c[-1]])
    return dict(cum=cum, fb=cum.get("추격조") or cum["선발"], par=[_norm_params(x, S["OR"]) for x in params(S, lineup)],
                exit=int(exit_outs), cache={} if cache is None else cache, vec=vec, pv=pv,
                lineup=list(lineup), starter=starter, bat_team=bat_team, fld_team=fld_team, pen_sp=list(pen_sp or []))


# ------------------------------------------------------------ 좌우 상성 · 구장 효과 (10-13 사용자 — 11번)
def _ratio(sub, tot):
    """결과마다 (sub 비율) ÷ (tot 비율) — 실측 그대로. tot 이 0 인 결과 · sub 가 비면 1."""
    if sub is None or tot is None or sub.sum() <= 0 or tot.sum() <= 0:
        return np.ones(N_OC)
    a, b = sub / sub.sum(), tot / tot.sum()
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), 1.0)


_NOTED = set()                       # `plat_inputs` 가 이미 찍은 알림 글(같은 글을 경기일마다 다시 찍지 않게 — 알림에만 씀)


def plat_inputs(pa3, pa):
    """좌우 재료 — pa3 = 그 시즌까지 최대 3시즌 타석(개인 좌우 · 리그 좌우 · 맞대결), pa = 그 시즌 타석(손 판정).
    투수 손 = 가장 많이 던진 손, 타자 타석 쪽 = 그 손 투수를 상대로 가장 많이 선 쪽(양타는 대개 반대쪽)."""
    q = pa3[pa3["stance"].isin(["L", "R"]) & pa3["throws"].isin(["L", "R"])]
    side = q.groupby(["_bc", "throws"])["stance"].agg(lambda x: x.value_counts().index[0]).to_dict()
    throws = pa3[pa3["throws"].isin(["L", "R"])].groupby("_pc")["throws"].agg(lambda x: x.value_counts().index[0]).to_dict()
    _nh = sorted(set(pa["_rpc"] if "_rpc" in pa.columns else pa3["_rpc"]) - set(throws))      # 12-02 사용자 — 알림만(계산은 그대로): `matchup` 은 손을 못 찾으면 좌우 조정을 건너뜀. 그 시즌 타석의 기록 투수만 봄
    _msg = f"  알림 — 좌우 재료: 던지는 손을 못 찾은 기록 투수 {len(_nh)}명(그 투수 타석은 좌우 조정 없이 계산): " + " · ".join(_nh[:20]) + (" …" if len(_nh) > 20 else "")
    if _nh and _msg not in _NOTED:                                          # 경기일마다 다시 불려도(`season_inputs`) 같은 글은 한 번만
        _NOTED.add(_msg)
        print(_msg)
    return dict(CBH=_counts(q, ["_bc", "throws"]), CB3=_counts(pa3, ["_bc"]),
                CPS=_counts(q, ["_rpc", "stance"]), CP3=_counts(pa3, ["_rpc"]),      # 12-02 — 결과는 기록 투수(손 `throws` 는 던진 투수 코드로 찾음)
                LGSH=_counts(q, ["stance", "throws"]), LG3=_counts(q.assign(_a=1), ["_a"]).get((1,)),
                CH3=_counts(pa3, ["_bc", "_rpc"]), side=side, throws=throws, n=len(q))


PARK_MIN_GAMES = 30     # 구장 배율을 낼 최소 경기 수(그 구장 · 그 시즌까지) — 모자라면 배율 1(보조 구장: 울산 · 포항 · 청주 등)


def park_inputs(pa3, pa, min_games=PARK_MIN_GAMES):
    """구장 재료 — 구장 P 배율(결과마다) = P 를 홈으로 쓰는 팀들의 P 홈경기 타석 비율(양 팀) ÷ 같은 팀들의 원정경기 타석 비율(양 팀).
    실측 그대로, pa3(그 시즌까지 최대 3시즌). 선수 · 팀마다 그 시즌(pa) 구장별 타석 수(걷어 내기용)와 팀 홈 구장."""
    pf = {}
    g = pa3.drop_duplicates("game_id")
    for P, gp in g.groupby("stadium"):
        homes = set(gp["home_team"].value_counts().loc[lambda x: x >= max(5, 0.2 * len(gp))].index)
        if gp["game_id"].nunique() < min_games or not homes:
            continue
        at = pa3[(pa3["stadium"] == P) & pa3["home_team"].isin(homes)]
        road = pa3[(pa3["stadium"] != P) & ~pa3["home_team"].isin(homes)
                   & (pa3["bat_team"].isin(homes) | pa3["field_team"].isin(homes))]
        c_at = pd.Series(at["outcome"]).value_counts().reindex(OUTCOMES, fill_value=0).to_numpy(float)
        c_rd = pd.Series(road["outcome"]).value_counts().reindex(OUTCOMES, fill_value=0).to_numpy(float)
        pf[P] = _ratio(c_at, c_rd)
    hp = pa.drop_duplicates("game_id").groupby("home_team")["stadium"].agg(lambda x: x.value_counts().index[0]).to_dict()
    bpk = pa.groupby(["_bc", "stadium"]).size()
    ppk = pa.groupby(["_pc", "stadium"]).size()
    tpk = pa.groupby(["field_team", "stadium"]).size()
    return dict(pf=pf, home_park=hp, BPK={k: x.droplevel(0).to_dict() for k, x in bpk.groupby(level=0)},
                PPK={k: x.droplevel(0).to_dict() for k, x in ppk.groupby(level=0)},
                TPK={k: x.droplevel(0).to_dict() for k, x in tpk.groupby(level=0)})


def home_park(S, team):
    """그 팀 홈 구장(그 시즌 홈경기에서 가장 많이 쓴 구장) — 구장 재료가 없으면 None."""
    return (S.get("home_park") or {}).get(team)


def _park_mix(S, kind, key):
    """선수 · 팀이 그 시즌 뛴 구장들의 배율을 타석 수로 평균(결과마다) — 기록에서 구장 효과를 걷어 낼 때 나눔."""
    pf = S.get("pf")
    if not pf:
        return None
    cache = S.setdefault("_mix", {})
    if (kind, key) not in cache:
        d = S[kind].get(key) or {}
        n = sum(d.values())
        cache[(kind, key)] = (sum(v * pf.get(P, np.ones(N_OC)) for P, v in d.items()) / n) if n else None
    return cache[(kind, key)]


def _nz(v):
    t = v.sum()
    return v / t if t > 0 else v


def _neutral(v, mix):
    return v if mix is None else _nz(v / np.where(mix > 0, mix, 1.0))


def matchup(S, b, bat_team, fld_team, pitcher, w_team=1.0, w_h2h=1.0, hf=None, park=None):
    """타자 b × 투수 pitcher(코드) 한 타석의 결과 확률(OUTCOMES 순서).
    기본(S 에 좌우 · 구장 재료가 없으면) = 예전 `offense` 의 선발 계산 그대로: log5(수축(타자), 수축(투수), 리그) × hf.
    S['plat'] 이 있으면(10-13) — 맞대결은 그 시즌까지 3시즌(w_h2h), 타자는 그 손 투수 상대 개인 비율, 투수는 그 쪽 타자 상대 개인 비율,
      분모는 그 (타석 쪽, 투수 손) 리그 비율(모두 3시즌 실측 비율 ÷ 3시즌 전체 — 수준은 그 시즌 기록).
    S['pf'] 가 있으면(10-13) — 타자 · 투수 기록에서 그 시즌 뛴 구장들의 배율을 걷어 내고, 경기 구장 park 의 배율을 곱함."""
    lg, kb, kp = S["lg_arr"], S["k_bat"], S["k_pit"]
    PL = S.get("plat")
    bc = batter_counts(S, b, fld_team, pitcher, w_team, w_h2h)
    if PL is not None and pitcher:
        h3 = PL["CH3"].get((b, pitcher), _Z) - S["CH"].get((b, pitcher), _Z)      # 지난 시즌들의 맞대결
        bc = bc + w_h2h * np.maximum(h3, 0)
    bv = _neutral(_shrink(bc, lg, kb), _park_mix(S, "BPK", b))
    pv = _neutral(_shrink(pitcher_counts(S, pitcher, bat_team, w_team), lg, kp), _park_mix(S, "PPK", pitcher))
    lgx = lg
    if PL is not None and pitcher:
        h = PL["throws"].get(pitcher)
        sd = PL["side"].get((b, h)) if h else None
        if h and sd:
            bv = _nz(bv * _ratio(PL["CBH"].get((b, h)), PL["CB3"].get((b,))))
            pv = _nz(pv * _ratio(PL["CPS"].get((pitcher, sd)), PL["CP3"].get((pitcher,))))
            lgx = _nz(lg * _ratio(PL["LGSH"].get((sd, h)), PL["LG3"]))
    m = _log5(bv, pv, lgx)
    return _game_factors(S, m, hf, park)


def _game_factors(S, m, hf=None, park=None):
    """경기 조건 — 홈 이점 배율 hf, 구장 배율(S['pf'][park])을 곱하고 1 로 맞춤."""
    if hf is not None:
        m = _nz(m * hf)
    pf = (S.get("pf") or {}).get(park) if park else None
    if pf is not None:
        m = _nz(m * pf)
    return m


def role_matchup(S, b, fld_team, rv, w_team=1.0, hf=None, park=None):
    """타자 b × 불펜 벡터 rv(역할 · 섞은 벡터 — 투수 손을 모름, 좌우 없음). 구장 재료가 있으면 타자는 뛴 구장, 불펜은 그 팀이 뛴 구장을 걷어 냄."""
    lg, kb = S["lg_arr"], S["k_bat"]
    bb = _neutral(_shrink(batter_counts(S, b, fld_team, None, w_team), lg, kb), _park_mix(S, "BPK", b))
    rv = _neutral(rv, _park_mix(S, "TPK", fld_team))
    return _game_factors(S, _log5(bb, rv, lg), hf, park)


def exit_outs(S, starter, team, ratio=1.0):
    """선발이 내려가는 잡은 아웃 = 그 선발의 시즌 평균 잡은 아웃 × ratio 를 버림(`_4_offense_lineup` 9부와 같은 버림).
    시즌 선발 등판이 없으면 리그 선발 평균. 반환 (아웃, 시즌 평균, 선발 등판 수)."""
    key = (starter, team)
    so = S["start_outs"]
    if key in so.index:
        avg, n = float(so.loc[key, "mean"]), int(so.loc[key, "size"])
    else:
        avg, n = S["start_outs_lg"], 0
    return int(avg * ratio), avg, n


# ------------------------------------------------------------ 몬테카를로
def _trans(o, outs, b1, b2, b3, oc, pl):
    key = (outs, b1, b2, b3, oc, pl)
    hit = o["cache"].get(key)
    if hit is None:
        par = o["par"]
        who = {0: pl, 1: b1, 2: b2, 3: b3}

        def P(slot, oo, _w=who):
            w = _w[slot]
            return None if w is None else par[w][min(oo, 2)]
        br = trans_id_pa(1 if b1 is not None else 0, 2 if b2 is not None else 0,
                         3 if b3 is not None else 0, outs, OUTCOMES[oc], P)
        cp = np.cumsum([x[0] for x in br])
        hit = ([float(x) for x in cp / cp[-1]], [x[1:] for x in br])
        o["cache"][key] = hit
    return hit


def _half(o, inn, bat_i, lead, rnd, need=None):
    """반 이닝. lead = 수비 팀 점수 − 공격 팀 점수(이닝 시작). need = 끝내기에 필요한 점수(말 공격 9회 이후)."""
    if 3 * (inn - 1) < o["exit"]:
        key = "선발"
    else:
        key = BP.STATE_ROLE[BP.score_state(lead, inn, outs=1)]
    cum = o["cum"].get(key, o["fb"])
    outs, b1, b2, b3, runs = 0, None, None, None, 0
    while outs < 3:
        if key == "선발" and 3 * (inn - 1) + outs >= o["exit"]:
            key = BP.STATE_ROLE[BP.score_state(lead - runs, inn, outs=outs)]
            cum = o["cum"].get(key, o["fb"])
        pl = bat_i % 9
        c = cum[pl]
        oc = min(bisect.bisect_left(c, rnd()), N_OC - 1)
        cp, br = _trans(o, outs, b1, b2, b3, oc, pl)
        n1, n2, n3, no, r_, pre = br[min(bisect.bisect_left(cp, rnd()), len(br) - 1)]
        if pre:                              # 도루사 3아웃 — 타석 없음, 같은 타자가 다음 이닝 선두
            break
        bat_i += 1
        runs += r_
        if need is not None and runs >= need:
            break                            # 끝내기
        if no >= 3:
            break
        outs = no
        lab = {0: None, -1: pl, 1: b1, 2: b2, 3: b3}
        b1, b2, b3 = lab[n1], lab[n2], lab[n3]
    return runs, bat_i


def simulate(off_home, off_away, n_games=10000, seed=0, innings=9, extra_max=15):
    """한 경기를 n_games 번. off_home = 홈 팀 공격(원정 투수 상대), off_away = 원정 팀 공격.

    반환 dict(홈승률 = 홈 승/(승+패), 무승부율, 홈득점 · 원정득점 평균, 연장비율, home · away · inn 배열,
              home_inn · away_inn = 경기 × 이닝 득점(안 한 이닝 0 — 행 합 = 득점))
    같은 seed 면 같은 난수열 — 배율만 바꾼 비교는 같은 seed 로(공통 난수).
    """
    rnd = random.Random(seed).random
    H = np.zeros(n_games, dtype=np.int16)
    A = np.zeros(n_games, dtype=np.int16)
    I = np.zeros(n_games, dtype=np.int16)
    BH = np.zeros((n_games, extra_max), dtype=np.int8)        # 이닝별 득점 (안 한 이닝 = 0)
    BA = np.zeros((n_games, extra_max), dtype=np.int8)
    for g in range(n_games):
        sh = sa = ih = ia = 0
        inn = 0
        while True:
            inn += 1
            r, ia = _half(off_away, inn, ia, sh - sa, rnd)
            sa += r
            BA[g, inn - 1] = r
            if inn >= innings and sh > sa:
                break                                    # 홈이 이기고 있으면 말 공격 생략
            r, ih = _half(off_home, inn, ih, sa - sh, rnd, need=(sa - sh + 1) if inn >= innings else None)
            sh += r
            BH[g, inn - 1] = r
            if inn >= innings and sh != sa:
                break
            if inn >= extra_max:
                break                                    # 연장 상한까지 동점 = 무승부
        H[g], A[g], I[g] = sh, sa, inn
    w, l = int((H > A).sum()), int((H < A).sum())
    return {"홈승률": w / max(w + l, 1), "무승부율": (n_games - w - l) / n_games,
            "홈득점": float(H.mean()), "원정득점": float(A.mean()), "연장비율": float((I > innings).mean()),
            "home": H, "away": A, "inn": I, "home_inn": BH, "away_inn": BA}


# ------------------------------------------------------------ 포스트시즌 경기 · 라인업
def post_games(p_post, season):
    """그 시즌 포스트시즌 경기(와일드카드 · 준PO · PO · KS, 순위결정전 제외). 한 경기 = 한 행.
    열: game_id 날짜 라운드 home away 홈득점 원정득점 이닝 · home_lu/away_lu(실제 선발 라인업 코드 9) · home_sp/away_sp(선발 코드)."""
    return games_table(p_post, season, POST_ROUNDS)


def games_table(p, season, rounds=None):
    """그 시즌 경기 목록, 한 경기 = 한 행(열은 `post_games` 와 같음). rounds = {round_code: 이름} 이면 그 라운드만,
    None 이면 전부(라운드 = '정규시즌'). 라인업 자리가 비면(기록 누락) 그 자리 코드는 ''."""
    q = p[p["season"].astype(str) == str(season)].copy()
    if rounds is not None:
        q = q[q["round_code"].isin(list(rounds))]
    q = q.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    q["_bc"] = _nc.code_str(q["batter_code"]).fillna("").values
    q["_pc"] = _nc.code_str(q["pitcher_code"]).fillna("").values
    rows = []
    for gid, g in q.groupby("game_id", sort=False):
        r = {"game_id": gid, "날짜": g.game_date.iloc[0],
             "라운드": rounds[g.round_code.iloc[0]] if rounds is not None else "정규시즌",
             "home": g.home_team.iloc[0], "away": g.away_team.iloc[0],
             "홈득점": int(g.final_home_score.max()), "원정득점": int(g.final_away_score.max()),
             # 이닝 = 투구나 타석 결과가 있는 마지막 이닝(10-09) — 경기가 끝난 뒤 다음 반이닝 머리글만 붙은 경기(9이닝 경기가
             #   10이닝으로 읽히던 2경기 · 콜드 3경기)를 바로잡음
             "이닝": int(pd.to_numeric(g.loc[g.pitch_result.notna() | g.pa_result.notna(), "inning"], errors="coerce").max()),
             "stadium": g["stadium"].iloc[0] if "stadium" in g else None}
        for side in ("home", "away"):
            tm = r[side]
            b = g[(g.bat_team == tm) & (g.pa_result.fillna("") != "")]
            b = b.assign(_o=pd.to_numeric(b["bat_order"], errors="coerce"))
            first = b.groupby("_o", sort=True)["_bc"].first()
            r[f"{side}_lu"] = [first.get(k, "") for k in range(1, 10)]
            fx = g.loc[g.field_team == tm, "_pc"]
            r[f"{side}_sp"] = fx.iloc[0] if len(fx) else ""
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["날짜", "game_id"]).reset_index(drop=True)


def common_lineup(p, team):
    """정규시즌 '자리별 최다' 라인업 — 경기마다 타순 자리의 첫 타자(선발)를 세어, 횟수가 많은 (자리, 선수)부터
    채웁니다(이미 채운 자리 · 이미 쓴 선수는 건너뜀). 같은 선수가 두 자리에 걸리면 더 많이 선 자리에, 빈 자리는
    그 자리 다음 최다 선수로. 반환 (코드 9개, 표)."""
    x = p[(p["bat_team"] == team) & (p["pa_result"].fillna("") != "")].sort_values(["game_id", "pa_no"])
    x = x.assign(_bc=_nc.code_str(x["batter_code"]).fillna("").values)
    st = x.groupby(["game_id", "bat_order"])["_bc"].first().reset_index()
    cnt = st.groupby(["bat_order", "_bc"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    slot, used = {}, set()
    for o, c, n in zip(cnt.bat_order, cnt._bc, cnt.n):
        o = int(o)
        if 1 <= o <= 9 and o not in slot and c not in used:
            slot[o], used = (c, int(n)), used | {c}
        if len(slot) == 9:
            break
    games = st.game_id.nunique()
    lab = _nc.labels(p, "batter")
    tab = pd.DataFrame([{"타순": o, "선수": lab.get(slot[o][0], slot[o][0]), "선발 횟수": slot[o][1],
                         "비율": round(slot[o][1] / games, 3), "code": slot[o][0]} for o in range(1, 10)])
    return [slot[o][0] for o in range(1, 10)], tab


def post_exit_ratio(S, p_post_season):
    """포스트시즌 선발이 시즌 평균보다 얼마나 일찍 내려갔나 — 포스트시즌 잡은 아웃 ÷ 그 선발의 시즌 평균 잡은 아웃.
    S 는 'start_outs' 만 씀 — {"start_outs": season_starts(…).groupby(["code", "team"])["아웃"].agg(["mean", "size"])} 도 됨.
    반환 (표, 비율(아웃 합 ÷ 시즌 평균 합), 등판 평균 비율의 SE)."""
    q = p_post_season[p_post_season["round_code"].isin(list(POST_ROUNDS))]
    st = M.starts_table(q)
    st["code"] = _nc.code_str(st["code"]).fillna("").values
    so = S["start_outs"]
    st["시즌평균"] = [float(so.loc[(c, t), "mean"]) if (c, t) in so.index else np.nan for c, t in zip(st.code, st.team)]
    st = st.dropna(subset=["시즌평균"])
    r = st["아웃"] / st["시즌평균"]
    return st[["game_id", "team", "label", "아웃", "시즌평균"]], float(st["아웃"].sum() / st["시즌평균"].sum()), \
        float(r.std(ddof=1) / np.sqrt(len(r)))


Q_HI = 0.999     # 경기별 '최대 비율' = 시뮬레이션 득점의 이 분위 ÷ 예상 득점


def _qcut(cnt, q):
    """득점 분포(점수별 횟수) → 분위 = '그 점수 이하 비율이 q 이상인 가장 작은 점수'(정수, 이보다 많이 낼 확률 1 − q 이하)."""
    c = np.cumsum(np.asarray(cnt, float))
    return int(np.searchsorted(c, q * c[-1] - 1e-9))


def _tail(sim, actual, q_hi=Q_HI):
    """시뮬레이션 득점 분포 → (실제 득점 이하 비율, 하한 5%, 상한 95%, q_hi 분위, 분포 문자열 '0점 횟수|1점 횟수|…')."""
    sim = np.asarray(sim).astype(int)
    cnt = np.bincount(sim)
    return (float((sim <= actual).mean()), _qcut(cnt, Q_LO), _qcut(cnt, Q_UP), _qcut(cnt, q_hi),
            "|".join(map(str, cnt)))


def _tail_cols(r, hs, as_, q_hi=Q_HI):
    """simulate 결과 → 경기 행에 붙일 열(홈 · 원정 각각 백분위 · 하한 · 상한95 · 상한(q_hi) · 분포)."""
    out = {}
    for side, sim, a in (("홈", r["home"], hs), ("원정", r["away"], as_)):
        p_, lo, up, hi, dist = _tail(sim, a, q_hi)
        out.update({f"{side}백분위": p_, f"{side}하한": lo, f"{side}상한95": up, f"{side}상한": hi, f"{side}분포": dist})
    return out


# ------------------------------------------------------------ 백테스트 (지난 포스트시즌)
GRID = [(wt, wh) for wt in (0.5, 1.0, 2.0, 4.0) for wh in (0.5, 1.0, 2.0, 4.0)]


def backtest(S, G, common, sources=("자리별 최다", "실제"), ratios=(1.0,), grid=GRID, n_sims=2000, verbose=True, mix=None,
             pen=None):
    """지난 포스트시즌 경기마다 (라인업 출처 × 선발 교체 비율 × 배율) 로 n_sims 번 굴려 예측을 냅니다.

    S       그 시즌 `season_inputs`
    G       `post_games(…, 그 시즌)`
    common  {팀: 자리별 최다 라인업 코드 9} (`common_lineup`)
    선발은 실제로 나온 선발, 교체 아웃 = 시즌 평균 × ratio. 같은 경기는 같은 seed(공통 난수)라 배율 차이만 비교됩니다.
    ratios 의 항목은 숫자 또는 (이름표, 실제 값) — 예: (0.875, 0.916) 이면 '교체비율' 열은 0.875(설정 값 이름표),
    실제 교체는 0.916(시즌 교차로 다른 해 포스트시즌에서 잰 값), '교체비율실제' 열에 실제 값.
    pen = {(game_id, 팀): 구원 가능 선발 자원 코드} (`post_pen`) — mix 에 '선발전환' 비율이 있을 때만 쓰임.
    반환 경기 × 설정 한 행: 홈승률(예측) · 무승부율 · 홈득점예측 · 원정득점예측 + 실제 홈득점 · 원정득점.
    """
    import time
    rows, caches, t0 = [], {}, time.time()
    for src in sources:
        for i, g in G.iterrows():
            lu_h = list(common[g.home]) if src == "자리별 최다" else list(g.home_lu)
            lu_a = list(common[g.away]) if src == "자리별 최다" else list(g.away_lu)
            ch = caches.setdefault((src, g.home, tuple(lu_h)), {})
            ca = caches.setdefault((src, g.away, tuple(lu_a)), {})
            for ratio in ratios:
                rlab, rval = ratio if isinstance(ratio, tuple) else (ratio, ratio)
                eh = exit_outs(S, g.home_sp, g.home, rval)[0]
                ea = exit_outs(S, g.away_sp, g.away, rval)[0]
                for wt, wh in grid:
                    oh = offense(S, lu_h, g.home, g.away, g.away_sp, ea, wt, wh, cache=ch, mix=mix,
                                 pen_sp=(pen or {}).get((g.game_id, g.away)), park=g.get("stadium"))
                    oa = offense(S, lu_a, g.away, g.home, g.home_sp, eh, wt, wh, cache=ca, mix=mix,
                                 pen_sp=(pen or {}).get((g.game_id, g.home)), park=g.get("stadium"))
                    r = simulate(oh, oa, n_games=n_sims, seed=i)
                    rows.append({"시즌": S["season"], "game_id": g.game_id, "날짜": g.날짜, "라운드": g.라운드, "home": g.home,
                                 "away": g.away, "라인업": src, "교체비율": rlab, "교체비율실제": rval,
                                 "w_team": wt, "w_h2h": wh,
                                 "홈승률": r["홈승률"], "무승부율": r["무승부율"],
                                 "홈득점예측": r["홈득점"], "원정득점예측": r["원정득점"],
                                 "홈득점": g.홈득점, "원정득점": g.원정득점,
                                 "홈선발": S["plab"].get(g.home_sp, g.home_sp), "원정선발": S["plab"].get(g.away_sp, g.away_sp),
                                 **_tail_cols(r, g.홈득점, g.원정득점)})
            if verbose:
                print(f"  {S['season']} {src} {i + 1}/{len(G)} {g.away}@{g.home}  ({time.time() - t0:.0f}초)")
    return pd.DataFrame(rows)


def score(res, keys=("라인업", "교체비율", "w_team", "w_h2h"), base=(1.0, 1.0), n_boot=2000, seed=0):
    """설정마다 실제와의 거리. 브라이어 = (홈승률 − 실제 홈승)² 평균(무승부 경기 제외),
    득점MSE = (예측 − 실제 득점)² 평균(홈 · 원정 두 줄). 둘 다 작을수록 가깝습니다.
    '기준대비' = 그 설정 − 같은 라인업 · 교체비율의 배율 base(시즌 그대로) — 경기 단위 짝 차이의 평균 ± SE(음수면 더 가까움).
    '최선빈도' = 경기를 복원추출(n_boot 번)했을 때 그 설정이 1위인 비율 — 1위가 우연인지 보는 값."""
    r = res.copy()
    r["_y"] = np.where(r.홈득점 > r.원정득점, 1.0, np.where(r.홈득점 < r.원정득점, 0.0, np.nan))
    r["브라이어"] = (r.홈승률 - r._y) ** 2
    r["득점MSE"] = ((r.홈득점예측 - r.홈득점) ** 2 + (r.원정득점예측 - r.원정득점) ** 2) / 2
    keys = list(keys)
    out = r.groupby(keys).agg(경기=("game_id", "size"), 브라이어=("브라이어", "mean"),
                              득점MSE=("득점MSE", "mean"), 홈승률평균=("홈승률", "mean")).reset_index()
    gkey = [k for k in keys if k not in ("w_team", "w_h2h")]
    b = r[(r.w_team == base[0]) & (r.w_h2h == base[1])].set_index(gkey + ["game_id"])[["브라이어", "득점MSE"]]
    idx = pd.MultiIndex.from_frame(r[gkey + ["game_id"]])
    for m in ("브라이어", "득점MSE"):
        r[f"_{m}차"] = r[m].to_numpy() - b[m].reindex(idx).to_numpy()
    rr = r
    for m in ("브라이어", "득점MSE"):
        agg = rr.groupby(keys)[f"_{m}차"].agg(["mean", "std", "count"])
        out = out.merge(agg.rename(columns={"mean": f"{m}_기준대비", "std": "_s", "count": "_n"}).reset_index(), on=keys)
        out[f"{m}_SE"] = out["_s"] / np.sqrt(out["_n"])
        out = out.drop(columns=["_s", "_n"])
    # 복원추출 — 경기 묶음을 다시 뽑아 1위 빈도
    rng = np.random.default_rng(seed)
    for m in ("브라이어", "득점MSE"):
        freq = pd.Series(0.0, index=pd.MultiIndex.from_frame(out[keys]))
        for gv, x in r.groupby(gkey) if gkey else [((), r)]:
            piv = x.pivot_table(index="game_id", columns=["w_team", "w_h2h"], values=m)
            if m == "브라이어":
                piv = piv.dropna()
            arr, cols = piv.to_numpy(), piv.columns
            idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
            best = np.nanargmin(arr[idx].mean(axis=1), axis=1)
            cnt = np.bincount(best, minlength=len(cols)) / n_boot
            gv = gv if isinstance(gv, tuple) else (gv,)
            for (wt, wh), c in zip(cols, cnt):
                freq[gv + (wt, wh)] = c
        out[f"{m}_최선빈도"] = freq.reindex(pd.MultiIndex.from_frame(out[keys])).values
    return out.sort_values(keys).reset_index(drop=True)


# ------------------------------------------------------------ 노트북용
def find_codes(S, team, names, who="batter"):
    """표시이름(동명이인은 '이름(뒷자리)') → 코드. 그 시즌 그 팀에서 뛴 선수 중에서 찾습니다. 없으면 비슷한 이름과 함께 오류."""
    pa = S["pa_mu"]
    if who == "batter":
        x, lab = pa[pa["bat_team"] == team], S["blab"]
        cs = x["_bc"]
    else:
        x, lab = pa[pa["field_team"] == team], S["plab"]
        cs = x["_pc"]
    pool = {lab.get(c, c): c for c in cs.unique() if c}
    raw = {}
    for c, n in zip(cs, x[f"{who}_name"]):
        raw.setdefault(n, set()).add(c)
    out, miss = [], []
    for n in names:
        if n in pool:
            out.append(pool[n])
        elif n in raw and len(raw[n]) == 1:
            out.append(next(iter(raw[n])))
        else:
            miss.append(n)
    if miss:
        from _1_namecheck import similar
        hint = "\n".join(f"  '{m}' -> 혹시 " + ", ".join(sorted((p for p in pool if similar(m, p) >= 0.5),
                                                              key=lambda p: -similar(m, p))[:5] or ["(없음)"])
                         for m in miss)
        raise ValueError(f"{S['season']} {team} {'타자' if who == 'batter' else '투수'} 명단에 없음: {miss}\n{hint}")
    return out


_SHOW = {"삼진": ["K"], "볼넷·사구": ["BB", "HBP"], "안타": ["1Bi", "1B", "2B", "3B", "HR", "4B"], "홈런": ["HR"]}   # 홈런 = 담장 넘긴 것(4루타 4B 제외)


def _rate(v, keys):
    return float(sum(v[OUTCOMES.index(k)] for k in keys))


def blend_table(S, lineup, bat_team, fld_team, starter, w_team, w_h2h):
    """타자마다 표본(시즌 · 상대팀 · 그 선발 맞대결 타석)과, 그 선발 상대 결합 확률(시즌 그대로 vs 배율)."""
    lg, kb, kp = S["lg_arr"], S["k_bat"], S["k_pit"]
    pv1 = _shrink(pitcher_counts(S, starter, bat_team, 1.0), lg, kp)
    pvw = _shrink(pitcher_counts(S, starter, bat_team, w_team), lg, kp)
    rows = []
    for i, b in enumerate(lineup, 1):
        n_s = S["CB"].get((b,), _Z).sum()
        n_t = S["CBT"].get((b, fld_team), _Z).sum()
        ch = S["CH"].get((b, starter), _Z)
        m1 = _log5(_shrink(batter_counts(S, b, fld_team, starter, 1.0, 1.0), lg, kb), pv1, lg)
        mw = _log5(_shrink(batter_counts(S, b, fld_team, starter, w_team, w_h2h), lg, kb), pvw, lg)
        r = {"타순": i, "타자": S["blab"].get(b, b), "시즌타석": int(n_s), "상대팀타석": int(n_t),
             "선발맞대결": int(ch.sum()), "맞대결안타": int(sum(ch[OUTCOMES.index(k)] for k in _SHOW["안타"]))}
        for lab, keys in _SHOW.items():
            r[f"{lab}(시즌)"] = round(_rate(m1, keys), 3)
            r[f"{lab}(배율)"] = round(_rate(mw, keys), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def pitcher_line(S, starter, team, bat_team, w_team, ratio=1.0, exit_override=None):
    """선발 한 줄 — 시즌 · 상대팀 타석, 결합 전 확률(시즌 그대로 vs 배율), 교체 아웃."""
    lg, kp = S["lg_arr"], S["k_pit"]
    c, ct = S["CP"].get((starter,), _Z), S["CPT"].get((starter, bat_team), _Z)
    v1, vw = _shrink(c, lg, kp), _shrink(pitcher_counts(S, starter, bat_team, w_team), lg, kp)
    eo, avg, n = exit_outs(S, starter, team, ratio)
    if exit_override is not None:
        eo = int(exit_override)
    r = {"팀": team, "선발": S["plab"].get(starter, starter), "시즌타석": int(c.sum()), "상대팀타석": int(ct.sum()),
         "선발등판": n, "시즌평균아웃": round(avg, 3), "교체아웃": eo, "교체": BP.switch_label(eo)}
    for lab, keys in _SHOW.items():
        r[f"{lab}(시즌)"] = round(_rate(v1, keys), 3)
        r[f"{lab}(배율)"] = round(_rate(vw, keys), 3)
    return r


def score_dist(res, top=12):
    """가장 자주 나온 최종 점수(홈 : 원정)."""
    s = pd.Series(list(zip(res["home"], res["away"]))).value_counts().head(top)
    return pd.DataFrame({"점수(홈:원정)": [f"{h}:{a}" for h, a in s.index], "비율": (s.values / len(res["home"])).round(4)})


# ------------------------------------------------------------ 라인업 비교 (시즌 최다 · 실제 · 타순 최적화)
def linescore(raw_dir, game_id):
    """공식 기록판의 이닝별 득점(네이버 meta). 반환 {"home": [..], "away": [..]} — 안 한 이닝(9회말 생략 등)은 None."""
    import gzip
    import json
    import os
    with gzip.open(os.path.join(raw_dir, f"{game_id}.json.gz"), "rt", encoding="utf-8") as f:
        m = json.load(f).get("meta") or {}

    def conv(xs):
        return [int(x) if str(x).strip().lstrip("-").isdigit() else None for x in (xs or [])]
    return {"home": conv(m.get("homeTeamScoreByInning")), "away": conv(m.get("awayTeamScoreByInning"))}


def optimize_order(S, lineup, max_pa=18):
    """그 9명의 타순만 9! 전수로 최적화 — 투수 미반영, `_4_offense_lineup` 과 같은 엔진(수축 벡터 · 실책 = 아웃 ·
    66상태 주자 신원). 반환 (최적 순서 코드 9, 최적 R/G, 넘긴 순서 R/G)."""
    inp = BT.batter_inputs(S, list(lineup), S["braw"])
    ev = IdEvaluator([inp["수축"][c] for c in lineup], [inp["엔진"][c] for c in lineup], max_pa=max_pa, OR=S["OR"])
    lus, vals = evaluate_all_id(ev)
    k = int(np.argmax(vals))
    cur = float(ev.expected_runs(tuple(range(9))))
    return [lineup[i] for i in lus[k]], float(vals[k]), cur


BOX_SRC = ("실제", "시즌최다", "최적화")


def _box_row(B, mine, opp, innings=9):
    w, l = int((mine > opp).sum()), int((mine < opp).sum())
    r = {str(i + 1): float(B[:, i].mean()) for i in range(innings)}
    r["연장"] = float(B[:, innings:].sum(axis=1).mean())
    r["R"] = float(mine.mean())
    r["승률"] = w / max(w + l, 1)
    return r


def lineup_compare(S, G, common, opt, ratio=1.0, w_team=1.0, w_h2h=1.0, n_sims=10000, raw_dir="raw", verbose=True,
                   mix=None, pen=None, ratio_label=None):
    """경기마다 한 팀의 라인업만 바꿔(상대는 실제 라인업) 같은 난수로 굴린 이닝별 평균 득점 · 득점 · 승률.

    라인업  실제 = 그 경기 실제 선발 라인업, 시즌최다 = common[팀], 최적화 = opt[(팀, 실제 9명)] (실제 9명의 순서만 최적화)
    한 줄 = (경기, 팀, 라인업). '실제기록' 줄은 공식 기록판(안 한 이닝은 빈칸, 승률 = 1 · 0 · 0.5).
    시뮬레이션 줄의 1 ~ 9 = 그 이닝 평균 득점(안 한 이닝 0 — 합 = R), 승률 = 그 팀 승/(승+패).
    """
    import time
    rows, t0 = [], time.time()
    for i, g in G.iterrows():
        eo = {g.home: exit_outs(S, g.home_sp, g.home, ratio)[0], g.away: exit_outs(S, g.away_sp, g.away, ratio)[0]}
        sp = {g.home: g.home_sp, g.away: g.away_sp}
        other = {g.home: g.away, g.away: g.home}
        lus = {tm: {"실제": list(lu), "시즌최다": list(common[tm]), "최적화": list(opt[(tm, frozenset(lu))])}
               for tm, lu in ((g.home, g.home_lu), (g.away, g.away_lu))}
        caches = {}

        def off(tm, src):
            lu = lus[tm][src]
            fld = other[tm]
            return offense(S, lu, tm, fld, sp[fld], eo[fld], w_team, w_h2h,
                           cache=caches.setdefault((tm, tuple(lu)), {}), mix=mix,
                           pen_sp=(pen or {}).get((g.game_id, fld)), park=g.get("stadium"))
        ls = linescore(raw_dir, g.game_id)
        base = dict(시즌=S["season"], game_id=g.game_id, 날짜=g.날짜, 라운드=g.라운드, home=g.home, away=g.away,
                    교체비율=ratio if ratio_label is None else ratio_label, 교체비율실제=ratio,
                    w_team=w_team, w_h2h=w_h2h, n_sims=n_sims)
        for tm, side, sc, oc in ((g.away, "원정", g.원정득점, g.홈득점), (g.home, "홈", g.홈득점, g.원정득점)):
            inn = ls["away" if side == "원정" else "home"]
            r = {str(k + 1): (inn[k] if k < len(inn) else None) for k in range(9)}
            ex = [x for x in inn[9:] if x is not None]
            r.update({"연장": float(sum(ex)) if ex else None, "R": float(sc), "승률": 1.0 if sc > oc else (0.0 if sc < oc else 0.5)})
            rows.append({**base, "팀": tm, "홈원정": side, "라인업": "실제기록", **r,
                         "타순": " ".join(S["blab"].get(c, c) for c in lus[tm]["실제"]), "codes": "|".join(lus[tm]["실제"])})
        sims = {("실제", "실제"): simulate(off(g.home, "실제"), off(g.away, "실제"), n_sims, seed=i)}
        for tm in (g.away, g.home):
            for src in BOX_SRC[1:]:
                key = (src, "실제") if tm == g.home else ("실제", src)
                sims[key] = simulate(off(g.home, key[0]), off(g.away, key[1]), n_sims, seed=i)
        for tm, side in ((g.away, "원정"), (g.home, "홈")):
            for src in BOX_SRC:
                key = ("실제", src) if side == "원정" else (src, "실제")
                r_ = sims[key]
                if side == "홈":
                    row = _box_row(r_["home_inn"], r_["home"], r_["away"])
                else:
                    row = _box_row(r_["away_inn"], r_["away"], r_["home"])
                rows.append({**base, "팀": tm, "홈원정": side, "라인업": src, **row,
                             "타순": " ".join(S["blab"].get(c, c) for c in lus[tm][src]), "codes": "|".join(lus[tm][src])})
        if verbose:
            print(f"  {S['season']} {i + 1}/{len(G)} {g.away}@{g.home} ({time.time() - t0:.0f}초)")
    return pd.DataFrame(rows)


def lineup_effect(box):
    """시즌최다 · 최적화가 실제 라인업보다 승률 · 득점을 얼마나 바꾸는가 — 팀-경기 짝 차이의 평균 ± SE."""
    b = box[box.라인업 != "실제기록"].pivot_table(index=["game_id", "팀"], columns="라인업", values=["승률", "R"])
    out = []
    for src in BOX_SRC[1:]:
        for m in ("승률", "R"):
            d = b[(m, src)] - b[(m, "실제")]
            out.append({"라인업": src, "지표": m, "실제 대비": round(float(d.mean()), 4),
                        "SE": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
                        "최소": round(float(d.min()), 4), "최대": round(float(d.max()), 4), "팀-경기": int(len(d))})
    return pd.DataFrame(out)


# ------------------------------------------------------------ 포스트시즌식 불펜 (역할 비율 실측)
def season_roles(p, raw_dir="raw", season=None):
    """그 시즌 정규시즌 불펜 역할 — `_4_offense_lineup` 9부와 같은 규칙(세이브 기록 + 교체 감지, 등판 10 이상)."""
    season = str(season or p["season"].astype(str).iloc[0])
    box = KP.build_boxscores(raw_dir, season=[season], verbose=False)
    box = KP.add_save_hold(box, pitch_df=p, verbose=False)
    app = BP.appearances(p)
    return BP.classify(app, min_app=10, saves=BP.saves_from_box(box, app))


def role_mix(p_post, season, roles, starters=None, pen=None):
    """그 시즌 포스트시즌 구원 타석을 (점수 상태 × 그 투수의 정규시즌 역할)로 셉니다.

    점수 상태 = 그 타석 첫 투구 때 수비 팀 기준 점수차 · 이닝 · 아웃으로 `_2_bullpen.score_state`(모델의 역할 선택과 같은 규칙).
    역할 = 정규시즌 분류(roles: pcode · field_team · 역할), 분류가 없으면 '시즌선발'(starters = {(코드, 팀)}) 또는 '미분류'(등판 10 미만).
    starters 를 안 주면 둘을 '선발·미분류' 하나로 둡니다(mix_weights 가 어차피 뺌).
    구원 = 그 경기 그 팀의 첫 투수(선발)가 아닌 투수. 반환 표: 시즌 상태 역할 타석.
    pen = `post_pen` 표를 주면 두 열을 더 붙입니다 — 선발자원(그 투수가 그 팀 선발 자원인가), 가능(그 경기 그 팀에 구원 가능한
          선발 자원이 한 명이라도 있었나). `mix_weights(mode='선발전환')` 이 씁니다.
    """
    q = p_post[(p_post["season"].astype(str) == str(season)) & p_post["round_code"].isin(list(POST_ROUNDS))].copy()
    q = q.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    q["_pc"] = _nc.code_str(q["pitcher_code"]).fillna("").values
    first = q.groupby(["game_id", "field_team"])["_pc"].first()
    g = q.groupby(["game_id", "pa_no"], sort=False)
    a, z = g.first(), g.last()
    a = a.assign(_pc=z["_pc"].values, _res=z["pa_result"].fillna("").values).reset_index()
    a = a[a._res != ""]
    a = a[[first.get((gi, t)) != c for gi, t, c in zip(a.game_id, a.field_team, a._pc)]]
    home = a.field_team == a.home_team
    hs, as_ = pd.to_numeric(a.home_score, errors="coerce").fillna(0), pd.to_numeric(a.away_score, errors="coerce").fillna(0)
    lead = np.where(home, hs - as_, as_ - hs).astype(int)
    inn = pd.to_numeric(a.inning, errors="coerce").fillna(9).astype(int)
    outs = pd.to_numeric(a.outs, errors="coerce").fillna(0).astype(int)
    rmap = dict(zip(zip(_nc.code_str(roles.pcode).values, roles.field_team), roles.역할))
    st = [BP.score_state(int(d), int(i), int(o)) for d, i, o in zip(lead, inn, outs)]
    rl = [rmap.get((c, t)) or ("선발·미분류" if starters is None else "시즌선발" if (c, t) in starters else "미분류")
          for c, t in zip(a._pc, a.field_team)]
    t = pd.DataFrame({"시즌": str(season), "상태": st, "역할": rl})
    if pen is None:
        return t.groupby(["시즌", "상태", "역할"]).size().rename("타석").reset_index()
    pz = pen[pen["시즌"].astype(str) == str(season)]
    pool = {(gi, tm): set(x) for gi, tm, x in zip(pz.game_id, pz.팀, pz.풀)}
    avail = {(gi, tm): len(x) > 0 for gi, tm, x in zip(pz.game_id, pz.팀, pz.가능)}
    t["선발자원"] = [c in pool.get((gi, tm), ()) for gi, tm, c in zip(a.game_id, a.field_team, a._pc)]
    t["가능"] = [avail.get((gi, tm), False) for gi, tm in zip(a.game_id, a.field_team)]
    return t.groupby(["시즌", "상태", "역할", "선발자원", "가능"]).size().rename("타석").reset_index()


def mix_weights(tab, seasons=None, drop=("시즌선발", "미분류", "선발·미분류"), mode="포스트시즌"):
    """role_mix 표 → {상태: {역할: 비율}}. seasons 로 고른 시즌만 합치고, drop 역할은 빼고 남은 비율을 다시 맞춤.

    mode='포스트시즌'  선발 자원의 구원 등판은 그 투수의 정규시즌 구원 역할로(없으면 '선발·미분류' → 뺌) — 이전과 같음
    mode='선발전환'    선발 자원의 구원 타석은 전부 '선발전환' 으로, 구원 가능 선발 자원이 있던 (경기, 팀)의 타석만 셈
                       (쓸 선발이 없는 날은 시뮬레이션에서 그 몫을 나머지 역할에 나누므로, 비율은 '있을 때' 기준)
    """
    t = tab if seasons is None else tab[tab["시즌"].astype(str).isin([str(x) for x in seasons])]
    if mode == "선발전환":
        if "선발자원" not in t.columns:
            raise ValueError("역할 비율 표에 '선발자원' 열이 없습니다 — 1부를 다시 돌려 표를 새로 만드세요")
        t = t[t["가능"].astype(str).isin(["True", "true", "1"])]
        t = t.assign(역할=np.where(t["선발자원"].astype(str).isin(["True", "true", "1"]), "선발전환", t["역할"]))
    t = t[~t["역할"].isin(drop)]
    out = {}
    for st, x in t.groupby("상태"):
        c = x.groupby("역할")["타석"].sum()
        out[st] = {r: float(v / c.sum()) for r, v in c.items()}
    return out


# ------------------------------------------------------------ 실제와 얼마나 차이 났나
def relief_check(S, p_post, season, mix, pen=None, w_team=1.0):
    """지난 포스트시즌 구원 타석마다 모델 확률(그 점수 상태의 불펜 벡터 × 타자, log5)과 실제 결과.

    타자 = (시즌 − 상대팀) + 상대팀 × w_team, 불펜 = `bullpen_vectors(S, 팀, mix, 선발전환)` 의 그 상태 역할(없으면 추격조).
    반환 타석 표: 시즌 game_id 라운드 상태 선발자원(실제 던진 투수가 선발 자원) 예측_/실제_ 안타 · 출루 · 삼진 · 루타.
    """
    lg, kb = S["lg_arr"], S["k_bat"]
    ix = lambda ks: [OUTCOMES.index(k) for k in ks]
    G_ = {"안타": ix(["1Bi", "1B", "2B", "3B", "HR", "4B"]), "출루": ix(["BB", "HBP", "IBB", "1Bi", "1B", "2B", "3B", "HR", "4B", "K1B"]),
          "삼진": ix(["K"])}
    tb = np.zeros(N_OC)
    for k, v in (("1Bi", 1), ("1B", 1), ("2B", 2), ("3B", 3), ("HR", 4), ("4B", 4)):
        tb[OUTCOMES.index(k)] = v
    q = p_post[(p_post["season"].astype(str) == str(season)) & p_post["round_code"].isin(list(POST_ROUNDS))]
    q = q.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    pa = M.pa_frame(q, report=False)
    pa = pa[pa.outcome.isin(OUTCOMES)].copy()
    pa["bc"] = _nc.code_str(pa.batter_code).fillna("").values
    pa["pc"] = _nc.code_str(pa.pitcher_code).fillna("").values
    first = q.assign(_p=_nc.code_str(q.pitcher_code).values).groupby(["game_id", "field_team"])["_p"].first()
    pa = pa[[first.get((g, t)) != c for g, t, c in zip(pa.game_id, pa.field_team, pa.pc)]]
    f = q.groupby(["game_id", "pa_no"]).first()
    key = list(zip(pa.game_id, pa.pa_no))
    hs = pd.to_numeric(f.home_score, errors="coerce").reindex(key).fillna(0).to_numpy()
    as_ = pd.to_numeric(f.away_score, errors="coerce").reindex(key).fillna(0).to_numpy()
    ou = pd.to_numeric(f.outs, errors="coerce").reindex(key).fillna(0).to_numpy()
    lead = np.where((pa.field_team == pa.home_team).to_numpy(), hs - as_, as_ - hs)
    inn = pd.to_numeric(pa.inning, errors="coerce").fillna(9).to_numpy()
    pz = {} if pen is None else {(gi, tm): (x, set(pl)) for gi, tm, x, pl in zip(pen.game_id, pen.팀, pen.가능, pen.풀)}
    vcache, rows = {}, []
    for r, d, i, o in zip(pa.itertuples(index=False), lead, inn, ou):
        st = BP.score_state(int(d), int(i), int(o))
        T, B = r.field_team, r.bat_team
        k = (r.game_id, T, B)
        if k not in vcache:
            ok = pz.get((r.game_id, T), ([], set()))[0]
            ex = {"선발전환": sp_relief_vector(S, ok, B, w_team)} if (mix and ok) else None
            vcache[k] = bullpen_vectors(S, T, mix, ex)
        pen_v = vcache[k]
        pv = pen_v.get(BP.STATE_ROLE[st], pen_v.get("추격조"))
        if pv is None:
            continue
        bv = _shrink(batter_counts(S, r.bc, T, None, w_team), lg, kb)
        m = _log5(bv, pv, lg)
        y = OUTCOMES.index(r.outcome)
        row = {"시즌": str(season), "game_id": r.game_id, "라운드": POST_ROUNDS[r.round_code], "상태": st,
               "선발자원": r.pc in pz.get((r.game_id, T), ([], set()))[1]}
        for lab, idx in G_.items():
            row[f"예측_{lab}"] = float(m[idx].sum())
            row[f"실제_{lab}"] = float(y in idx)
        row["예측_루타"], row["실제_루타"] = float(m @ tb), float(tb[y])
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_se(d, groups):
    """평균의 표준오차 — 같은 묶음(경기) 안의 값끼리는 독립이 아님(10-12). 묶음마다 (값 − 전체 평균)을 더해
    SE = √(G/(G−1) · Σ_g (Σ_i e_gi)²) / N. groups 가 None 이면 보통 SE(√(분산/N))."""
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return float("nan")
    if groups is None:
        return float(d.std(ddof=1) / np.sqrt(n))
    e = pd.Series(d - d.mean()).groupby(np.asarray(groups)).sum().to_numpy()
    g = len(e)
    if g < 2:
        return float("nan")
    return float(np.sqrt(g / (g - 1) * (e ** 2).sum()) / n)


def relief_summary(rc, by=("시즌",)):
    """relief_check 표 요약 — 묶음마다 타석 · 예측 · 실제 · 차(실제 − 예측)/SE.
    SE 는 (실제 − 예측)의 평균에 대해 **경기 단위로 묶은 오차**(같은 경기 · 같은 투수의 타석은 독립이 아님, 10-12).
    game_id 열이 없는 예전 파일이면 타석 단위(작게 잡힘)."""
    out = []
    for key, x in ([((), rc)] if not by else rc.groupby(list(by))):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["타석"] = len(x)
        for lab in ("안타", "출루", "삼진", "루타"):
            a, p = x[f"실제_{lab}"], x[f"예측_{lab}"]
            r[f"{lab} 예측"], r[f"{lab} 실제"] = round(p.mean(), 3), round(a.mean(), 3)
            se = cluster_se((a - p).to_numpy(), x["game_id"].to_numpy() if "game_id" in x else None)
            r[f"{lab} 차/SE"] = round((a.mean() - p.mean()) / se, 3) if se and se > 0 else np.nan
        r["SE 단위"] = f"경기 묶음({x['game_id'].nunique()}경기)" if "game_id" in x else "타석(예전 파일)"
        out.append(r)
    return pd.DataFrame(out)


def run_judge(actual, pred, bands=RUN_BANDS, labels=RUN_LABELS):
    """실제 득점 ÷ 예측(또는 기대) 득점 → 못 냄(< 0.5) · 적당(0.5 ~ 1.4) · 완벽(≥ 1.4). 반환 판정 Series."""
    r = np.asarray(actual, float) / np.asarray(pred, float)
    return pd.Series(pd.cut(r, [-np.inf, bands[0], bands[1], np.inf], right=False, labels=list(labels)))


def run_judge_base(p_reg, seasons, bands=RUN_BANDS, labels=RUN_LABELS):
    """기준선 — 정규시즌 팀-경기 득점 ÷ 그 팀 시즌 평균 득점(평균을 정확히 안다고 해도 한 경기는 이만큼 흩어짐).
    반환 (판정 비율 Series, 팀-경기 수)."""
    out = []
    for s in seasons:
        g = p_reg[p_reg["season"].astype(str) == str(s)].drop_duplicates("game_id")
        x = pd.concat([pd.DataFrame({"팀": g.home_team, "득점": g.final_home_score}),
                       pd.DataFrame({"팀": g.away_team, "득점": g.final_away_score})]).dropna()
        x["기대"] = x.groupby("팀")["득점"].transform("mean")
        out.append(x)
    x = pd.concat(out)
    j = run_judge(x["득점"], x["기대"], bands, labels)
    return j.value_counts(normalize=True).reindex(list(labels)), len(x)

# ------------------------------------------------------------ 경기별 득점 판정
def game_runs(S, G, ratio=1.0, w_team=1.0, w_h2h=1.0, n_sims=2000, mix=None, pen=None, extra_max=15, q_hi=Q_HI,
              verbose=True, every=50, hf=None):
    """경기마다 실제 라인업 · 실제 선발로 n_sims 번 굴린 예상 득점 — 판정(`judge_rows`)의 재료. 한 경기 = 한 행.

    seed = game_id 의 crc32 라 경기 순서 · 추가와 상관없이 같은 경기는 같은 난수. 라인업 자리나 선발이 비면 건너뜀.
    열은 `backtest` 행과 같음(시즌 game_id 날짜 라운드 home away 홈선발 원정선발 홈승률 … 홈백분위 원정백분위 홈상한 원정상한).
    """
    import time
    import zlib
    rows, caches, t0, skip = [], {}, time.time(), []
    for k, g in enumerate(G.itertuples(index=False), 1):
        if "" in g.home_lu or "" in g.away_lu or not g.home_sp or not g.away_sp:
            skip.append(g.game_id)
            continue
        eh = exit_outs(S, g.home_sp, g.home, ratio)[0]
        ea = exit_outs(S, g.away_sp, g.away, ratio)[0]
        oh = offense(S, list(g.home_lu), g.home, g.away, g.away_sp, ea, w_team, w_h2h,
                     cache=caches.setdefault((g.home, tuple(g.home_lu)), {}), mix=mix,
                     pen_sp=(pen or {}).get((g.game_id, g.away)), hf=(hf or {}).get("홈"), park=getattr(g, "stadium", None))
        oa = offense(S, list(g.away_lu), g.away, g.home, g.home_sp, eh, w_team, w_h2h,
                     cache=caches.setdefault((g.away, tuple(g.away_lu)), {}), mix=mix,
                     pen_sp=(pen or {}).get((g.game_id, g.home)), hf=(hf or {}).get("원정"), park=getattr(g, "stadium", None))
        r = simulate(oh, oa, n_games=n_sims, seed=zlib.crc32(str(g.game_id).encode()) % (2 ** 31), extra_max=extra_max)
        rows.append({"시즌": S["season"], "game_id": g.game_id, "날짜": g.날짜, "라운드": g.라운드, "home": g.home,
                     "away": g.away, "교체비율": ratio, "w_team": w_team, "w_h2h": w_h2h, "n_sims": n_sims,
                     "홈승률": r["홈승률"], "무승부율": r["무승부율"], "홈득점예측": r["홈득점"], "원정득점예측": r["원정득점"],
                     "홈득점": g.홈득점, "원정득점": g.원정득점,
                     "홈선발": S["plab"].get(g.home_sp, g.home_sp), "원정선발": S["plab"].get(g.away_sp, g.away_sp),
                     **_tail_cols(r, g.홈득점, g.원정득점, q_hi)})
        if len(caches) > 400:                   # 정규시즌은 라인업이 많아 진루 캐시가 커짐 — 주기적으로 비움
            caches.clear()
        if verbose and (k % every == 0 or k == len(G)):
            print(f"  {S['season']} {k}/{len(G)} ({time.time() - t0:.0f}초)")
    if skip and verbose:
        print(f"  라인업 · 선발 기록이 빠져 건너뛴 경기 {len(skip)}: {skip[:5]}{' …' if len(skip) > 5 else ''}")
    return pd.DataFrame(rows)


def judge_rows(df, kind="", bands=RUN_BANDS, labels=RUN_LABELS):
    """경기 행(`game_runs` · `backtest`) → 팀-경기 행: 예상득점 · 실제득점 · 비율(실제 ÷ 예상) · 판정 · 백분위 · 최대비율.

    판정 = 비율 < 0.5 못 냄 · 0.5 ~ 1.4 적당 · ≥ 1.4 완벽. 백분위 = 그 경기 시뮬레이션에서 실제 득점 이하가 나온 비율
    (0.99 면 100번에 1번 나올 만큼 많이 냄). 최대비율 = 시뮬레이션 99.9% 득점 ÷ 예상 득점(그 경기에서 현실적인 상한).
    승률예측 = 그 팀 승/(승+패) 예측, 결과 = 승 · 패 · 무.
    """
    out = []
    for side, opp in (("홈", "원정"), ("원정", "홈")):
        me, ot = ("home", "away") if side == "홈" else ("away", "home")
        x = pd.DataFrame({
            "시즌": df["시즌"].astype(str).values, "구분": kind, "game_id": df["game_id"].values,
            "날짜": df["날짜"].values if "날짜" in df else None, "라운드": df["라운드"].values,
            "팀": df[me].values, "상대": df[ot].values, "홈원정": side,
            "상대선발": df[f"{opp}선발"].values if f"{opp}선발" in df else None,
            "예상득점": df[f"{side}득점예측"].values, "실제득점": df[f"{side}득점"].values,
            "실점": df[f"{opp}득점"].values,
            "백분위": df[f"{side}백분위"].values if f"{side}백분위" in df else np.nan,
            "하한": df[f"{side}하한"].values if f"{side}하한" in df else np.nan,
            "상한95": df[f"{side}상한95"].values if f"{side}상한95" in df else np.nan,
            "상한": df[f"{side}상한"].values if f"{side}상한" in df else np.nan,
            "분포": df[f"{side}분포"].values if f"{side}분포" in df else None,
            "기준일": df["기준일"].values if "기준일" in df else None,
            "승률예측": (df["홈승률"] if side == "홈" else 1 - df["홈승률"]).values})
        out.append(x)
    t = pd.concat(out, ignore_index=True)
    t["비율"] = t["실제득점"] / t["예상득점"]
    t["판정"] = run_judge(t["실제득점"], t["예상득점"], bands, labels).values
    t["최대비율"] = t["상한"] / t["예상득점"]          # 그 경기 시뮬 자체의 99.9% — `add_ranges` 가 모은 분포로 다시 계산
    t["결과"] = np.where(t["실제득점"] > t["실점"], "승", np.where(t["실제득점"] < t["실점"], "패", "무"))
    cols = ["시즌", "구분", "날짜", "라운드", "팀", "상대", "홈원정", "상대선발", "예상득점", "실제득점", "비율", "판정",
            "백분위", "하한", "상한95", "최대비율", "승률예측", "결과", "실점", "기준일", "상한", "분포", "game_id"]
    return t[cols].sort_values(["날짜", "game_id", "홈원정"]).reset_index(drop=True)


def judge_summary(t, by=("구분",), labels=RUN_LABELS):
    """묶음마다 판정 비율(못 냄 · 적당 · 완벽) · 비율 중앙값 · 예상 / 실제 평균 득점, `add_ranges` 를 했으면 범위를 벗어난 비율
    (하한 미만 5% 미만 · 상한 초과 5% 이하 · 최대 초과 0.1% 이하가 모델이 맞을 때 기대치)."""
    rows = []
    for key, x in (t.groupby(list(by), observed=True) if by else [((), t)]):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["팀경기"] = len(x)
        vc = x["판정"].value_counts(normalize=True)
        for lab in labels:
            r[lab] = round(float(vc.get(lab, 0.0)), 3)
        r["비율 중앙값"] = round(float(x["비율"].median()), 3)
        r["예상 평균"], r["실제 평균"] = round(float(x["예상득점"].mean()), 3), round(float(x["실제득점"].mean()), 3)
        if "범위" in x and x["범위"].notna().any():
            v = x["범위"].dropna()
            r["하한 미만"] = round(float((v == "하한 미만").mean()), 3)
            r["상한 초과"] = round(float(v.isin(["상한 초과", "최대 초과"]).mean()), 3)
            r["최대 초과(경기)"] = int((v == "최대 초과").sum())
        rows.append(r)
    return pd.DataFrame(rows)


def judge_check(J, p_reg, k=2.0, alpha=0.05, labels=RUN_LABELS, verdict=False, margin=0.5, z=1.645):
    """예측과 실제 — 시즌마다, 그리고 합쳐서
    ① 평균 득점 차(실제 − 예측, 팀-경기)와 SE
    ② 판정 분포(못 냄 · 적당 · 완벽) vs 그해 정규시즌 기준선(`run_judge_base`) — 카이제곱(자유도 2, p = e^(−χ²/2))
    ③ 최대(99.9%) 초과 경기 수 — `add_ranges` 를 한 표일 때
    ①②③ 다 통과(사용자 기준 2026-10-06, 시즌별) = **'다르다고 할 수 없음'** — 같다는 증명이 아님(10-12 이름 바꿈, 예전 '비슷함').
    SE 는 **경기 단위로 묶은 오차**(한 경기의 두 팀은 독립이 아님, 10-12 — 예전엔 팀-경기를 독립으로 봐 작게 잡힘).
    '같은가' 는 미리 정한 허용 폭 ±margin 점/경기로 — 차의 90 % 범위(z = 1.645)가 폭 안이면 비슷함, 밖이면 다름, 걸치면 판정 불가.
    '합' 줄은 참고(한 해의 큰 차이를 다른 해가 덮을 수 있음).
    J = `judge_rows` 표(시즌 열 필요). 반환 표."""
    rows = []
    seasons = sorted(J["시즌"].astype(str).unique())
    for key in seasons + (["합"] if len(seasons) > 1 else []):
        x = J if key == "합" else J[J["시즌"].astype(str) == key]
        base, _n = run_judge_base(p_reg, seasons if key == "합" else [key])
        d = x["실제득점"] - x["예상득점"]
        se = cluster_se(d.to_numpy(), x["game_id"].to_numpy() if "game_id" in x else None)
        obs = x["판정"].value_counts().reindex(list(labels)).fillna(0).to_numpy(float)
        exp = base.reindex(list(labels)).fillna(0).to_numpy(float) * len(x)
        chi = float(((obs - exp) ** 2 / np.where(exp > 0, exp, np.nan)).sum())
        p = float(np.exp(-chi / 2))
        ok1, ok2 = abs(d.mean()) <= k * se, p > alpha
        n_over = int((x["범위"] == "최대 초과").sum()) if "범위" in x else None
        ok3 = n_over == 0 if n_over is not None else True
        r = {"시즌": key, "팀경기": len(x), "예측 평균": round(float(x["예상득점"].mean()), 3),
             "실제 평균": round(float(x["실제득점"].mean()), 3), "차(실제−예측)": round(float(d.mean()), 3),
             "SE": round(se, 3), "차/SE": round(float(d.mean()) / se, 3) if se > 0 else np.nan,
             "SE 단위": f"경기 묶음({x['game_id'].nunique()}경기)" if "game_id" in x else "팀-경기"}
        if verdict:
            r[f"① 득점 ±{k:g}SE"] = "통과" if ok1 else "미달"
        for lab, o, e in zip(labels, obs, exp):
            r[f"{lab} 실제/기준"] = f"{o / len(x):.3f}/{e / len(x):.3f}"
        r.update({"카이제곱": round(chi, 3), "p": round(p, 3), "최대 초과": n_over})
        if verdict:
            lo, hi = float(d.mean()) - z * se, float(d.mean()) + z * se
            eq = "비슷함" if (lo >= -margin and hi <= margin) else ("다름" if (hi < -margin or lo > margin) else "판정 불가(경기 수 부족)")
            lean = "" if lo <= 0 <= hi else (" — 예상이 높은 쪽" if hi < 0 else " — 예상이 낮은 쪽")
            r.update({f"② 판정분포 p>{alpha:g}": "통과" if ok2 else "미달", "③ 최대 초과 0": "통과" if ok3 else "미달",
                      "①②③": ("다르다고 할 수 없음" if (ok1 and ok2 and ok3) else "차이 있음") + (" (참고)" if key == "합" else ""),
                      "90% 범위": f"{lo:+.3f} ~ {hi:+.3f}",
                      f"결론(허용 ±{margin:g}점)": eq + lean + (" (참고)" if key == "합" else "")})
        rows.append(r)
    return pd.DataFrame(rows)

# ------------------------------------------------------------ 경기별 득점 범위 (최소 · 최대)
RANGE_WIDTH = 0.5   # 예상 득점대 폭 — 이 칸 안 경기들의 시뮬레이션 분포를 합쳐 99.9% 꼬리를 잼


def _hist(s):
    return np.array([int(x) for x in str(s).split("|")], float) if isinstance(s, str) and s else None


def add_ranges(J, width=RANGE_WIDTH, q_hi=Q_HI):
    """`judge_rows` 표에 경기별 득점 범위를 붙입니다(사용자 요청 — 최소 이 정도는 냈어야 하고, 최대 이 정도까지 가능, 그 이상은 불가능).

    하한 = 그 경기 시뮬레이션에서 '이보다 적게 낼 확률 5% 미만'인 점수, 상한95 = '이보다 많이 낼 확률 5% 이하'.
    최대 = 예상 득점대(width 점 폭) 안 모든 경기의 시뮬레이션을 합친 분포의 99.9% — 한 경기 2,000번으로는 0.1% 꼬리가 2번뿐이라
           흔들려서 비슷한 예상의 경기를 모아 잼(1,000경기에 1번 미만 = 사실상 불가능). 최대비율 = 최대 ÷ 예상득점.
    범위 = 하한 미만 · 범위 안 · 상한 초과(상위 5%) · 최대 초과(사실상 불가능).
    """
    J = J.copy()
    J["예상득점대"] = (np.floor(J["예상득점"] / width) * width).round(2)
    J["최대"] = np.nan
    for b, idx in J.groupby("예상득점대").groups.items():
        hs = [h for h in (_hist(x) for x in J.loc[idx, "분포"]) if h is not None]
        if not hs:
            continue
        m = max(len(h) for h in hs)
        tot = sum(np.pad(h, (0, m - len(h))) for h in hs)
        J.loc[idx, "최대"] = _qcut(tot, q_hi)
    J["최대비율"] = J["최대"] / J["예상득점"]
    a = J["실제득점"]
    J["범위"] = np.select([a < J["하한"], a > J["최대"], a > J["상한95"]], ["하한 미만", "최대 초과", "상한 초과"], "범위 안")
    J.loc[J["하한"].isna(), "범위"] = None
    return J


def range_table(J, by=("구분",), width=RANGE_WIDTH, q_hi=Q_HI):
    """예상 득점대마다 — 합친 시뮬레이션 분포의 하한 5% · 상한 95% · 최대 99.9%(점수)와 실제 득점(최소 · 최대),
    범위를 벗어난 경기 비율(모델이 맞으면 하한 미만 5% 미만 · 상한 초과 5% 이하 · 최대 초과 0.1% 이하)."""
    rows = []
    x = J.dropna(subset=["하한"])
    for key, g in x.groupby(list(by) + ["예상득점대"]):
        hs = [h for h in (_hist(s) for s in g["분포"]) if h is not None]
        m = max(len(h) for h in hs)
        tot = sum(np.pad(h, (0, m - len(h))) for h in hs)
        r = dict(zip(list(by) + ["예상득점대"], key if isinstance(key, tuple) else (key,)))
        r.update({"팀경기": len(g), "시뮬 수": int(tot.sum()), "예상 평균": round(float(g["예상득점"].mean()), 3),
                  "하한(5%)": _qcut(tot, Q_LO), "상한(95%)": _qcut(tot, Q_UP), f"최대({q_hi * 100:g}%)": _qcut(tot, q_hi),
                  "실제 최소": int(g["실제득점"].min()), "실제 최대": int(g["실제득점"].max()),
                  "하한 미만": round(float((g["범위"] == "하한 미만").mean()), 3),
                  "상한 초과": round(float(g["범위"].isin(["상한 초과", "최대 초과"]).mean()), 3),
                  "최대 초과": int((g["범위"] == "최대 초과").sum())})
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 그때의 예상 득점 (경기 날짜마다 그 전날까지의 기록)
def asof_fingerprints(p, season, raw_dir=None):
    """그 시즌 정규시즌 경기 날짜마다 '그 날짜까지(그날 경기 포함)의 기록' 지문 {날짜: 해시} — 그날 경기의 라인업 · 선발 · 실제 점수와
    그 전날까지의 재료가 다 들어감.

    경기마다 투구 기록 **전체**(모든 열 · 행 순서, 숫자 열은 실수로 맞춤)의 해시 + raw 파일 지문(크기 · 수정 시각)을 만들어
    날짜 순으로 누적합니다. 어떤 경기 기록이 고쳐지거나 더해지면 그 경기 날짜부터의 지문만 달라짐 — 그 날짜들만 다시 계산(`asof_game_runs`)."""
    import hashlib
    import os
    q = p[p["season"].astype(str) == str(season)]
    if not len(q):
        return {}
    X = pd.DataFrame({c: (q[c].astype("float64") if pd.api.types.is_numeric_dtype(q[c]) else q[c])
                      for c in sorted(q.columns)})
    X["_i"] = q.groupby("game_id", sort=False).cumcount().to_numpy()
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    gids = q["game_id"].astype(str).to_numpy()
    pos = pd.Series(np.arange(len(q))).groupby(gids, sort=False).indices
    first = q.groupby("game_id", sort=False)["game_date"].first()
    games = sorted(((str(first[g]), str(g)) for g in first.index))
    ghash = {}
    for d, g in games:
        x = hashlib.md5(h[pos[g]].tobytes())
        if raw_dir:
            try:
                st = os.stat(os.path.join(raw_dir, f"{g}.json.gz"))
                x.update(f"{st.st_size}-{st.st_mtime_ns}".encode())
            except OSError:
                x.update(b"-")
        ghash[g] = x.hexdigest()
    out, acc, i = {}, hashlib.md5(), 0
    for d in sorted({d for d, _ in games}):
        while i < len(games) and games[i][0] <= d:
            acc.update(f"{games[i][1]}:{ghash[games[i][1]]};".encode())
            i += 1
        out[d] = acc.hexdigest()[:12]
    return out


def asof_game_runs(p_all, season, run_seasons, raw_dir="raw", k_bat="공개본에서 뺌", k_pit="공개본에서 뺌", w_team=1.0, w_h2h=1.0,
                   n_sims=2000, extra_max=11, ratio=1.0, skip_ids=(), save=None, prev=None, verbose=True, every=10,
                   bullpen="정규시즌", fps=None):
    """그 시즌 정규시즌 경기마다 **그 경기 날짜 전날까지의 기록만**으로 재료(`season_inputs`)를 다시 만들어 그날 경기를 굴림 — 그때의 예상 득점.

    선수 · 리그 · 불펜 역할 · 선발 잡은 아웃 = 그 시즌 그 날짜 전까지(다른 해 기록 없음).
    주루 · 실책 비율(`BT.prep_baserun`) = run_seasons 의 지난 시즌 전체 + 그 시즌 그 달 1일 전까지 — 한 번에 약 30초라 달마다 새로 만듦
    (리그 단위 비율이라 날마다 거의 안 변함, 그 날짜 이후 기록은 안 들어감).
    박스스코어는 시즌 한 번 읽고 날짜로 거름. 첫 경기일은 전날까지 기록이 없어 건너뜀.
    skip_ids = 이미 계산한 game_id(이어하기), prev = 그 결과 표, save(df) = 날짜마다 지금까지 결과를 넘겨 저장(중간에 멈춰도 이어함).
    bullpen = '정규시즌'(상태마다 한 역할) 또는 '정규시즌비율'(그때까지의 그해 정규시즌 상태 × 역할 실측 비율, `reg_role_mix`).
    fps = `asof_fingerprints` — 날짜마다 '기준지문' 열로 남겨, 다음 실행 때 지문이 같은 날짜는 다시 안 계산(`_11_postseason` 10부).
    반환 `game_runs` 형식 + '기준일'(이 날짜 전날까지의 기록) · '불펜' · '기준지문'.
    """
    import time
    s = str(season)
    ss = p_all["season"].astype(str)
    p = p_all[ss == s]
    prior = p_all[ss.isin([str(x) for x in run_seasons if str(x) < s])]
    G = games_table(p, s)
    done = set(skip_ids)
    dates = sorted(G["날짜"].unique())
    todo = [d for d in dates[1:] if not set(G.loc[G["날짜"] == d, "game_id"]) <= done]
    out = [] if prev is None or not len(prev) else [prev]
    if verbose:
        print(f"  {s} 경기일 {len(dates)}일 중 계산할 날 {len(todo)}일 (첫 경기일 {dates[0]} 은 전날까지 기록이 없어 뺌)")
    if not todo:
        return prev if prev is not None else pd.DataFrame()
    box = KP.build_boxscores(raw_dir, season=[s], verbose=False)
    br_key, br, t0 = None, None, time.time()
    for k, d in enumerate(todo, 1):
        q = p[p["game_date"] < d]
        if br_key != d[:7]:
            pr = pd.concat([prior, p[p["game_date"] < d[:7] + "-01"]])
            br, br_key = BT.prep_baserun(pr if len(pr) else q), d[:7]
        S = season_inputs(q, s, [s], raw_dir, k_bat, k_pit, verbose=False, box=box, baserun=br)
        g = G[(G["날짜"] == d) & ~G["game_id"].isin(done)]
        mix = (S.get("reg_mix") or None) if bullpen == "정규시즌비율" else None
        r = game_runs(S, g, ratio, w_team, w_h2h, n_sims, mix, None, extra_max, verbose=False)
        r["기준일"], r["불펜"] = d, bullpen
        r["기준지문"] = (fps or {}).get(d)
        out.append(r)
        if save is not None:
            save(pd.concat(out, ignore_index=True))
        if verbose and (k % every == 0 or k == len(todo)):
            print(f"  {d} 까지 {k}/{len(todo)}일 ({time.time() - t0:.0f}초)")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ------------------------------------------------------------ 이닝별 — 몇 회까지 비슷한가
def inning_check(box, cum=True, k=2.0):
    """`_11_postseason` 9부 기록판(`lineup_compare` 결과) → 실제 라인업 예측 vs 실제 기록. 시즌마다 · 합쳐서, 이닝마다(cum=False) 또는
    1회부터 누적(cum=True)한 평균 득점 · 차(실제 − 예측) · SE(팀-경기 짝 차이를 경기 단위로 묶음, 10-12) · 차/SE. 안 한 이닝(9회말 생략)은 둘 다 0점.
    '전체' 줄 = 연장 포함 최종 득점. 반환 표(시즌 · 이닝 · 예측 · 실제 · 차 · SE · 차/SE · ±k SE)."""
    inn = [str(i) for i in range(1, 10)]
    P = box[box["라인업"] == "실제"].set_index(["game_id", "팀"])
    A = box[box["라인업"] == "실제기록"].set_index(["game_id", "팀"]).reindex(P.index)
    cols = inn + ["연장"]
    Pv, Av = P[cols].astype(float).fillna(0), A[cols].astype(float).fillna(0)
    ss = P["시즌"].astype(str)
    rows = []
    for key in sorted(ss.unique()) + (["합"] if ss.nunique() > 1 else []):
        m = (ss == key).to_numpy() if key != "합" else np.ones(len(P), bool)
        for j in range(1, 11):
            cs = (inn[:j] if cum else [inn[j - 1]]) if j <= 9 else cols
            lab = (f"1~{j}회" if cum else f"{j}회") if j <= 9 else "전체(연장 포함)"
            p_, a_ = Pv.loc[m, cs].sum(axis=1), Av.loc[m, cs].sum(axis=1)
            d = a_ - p_
            se = cluster_se(d.to_numpy(), d.index.get_level_values("game_id"))     # 경기 묶음(10-12 — 한 경기의 두 팀은 독립 아님)
            rows.append({"시즌": key, "이닝": lab, "팀경기": int(m.sum()), "예측": round(float(p_.mean()), 3),
                         "실제": round(float(a_.mean()), 3), "차": round(float(d.mean()), 3), "SE": round(se, 3),
                         "차/SE": round(float(d.mean()) / se, 3) if se > 0 else np.nan,
                         f"±{k:g}SE": "안" if abs(float(d.mean())) <= k * se else "밖"})
    return pd.DataFrame(rows)


def inning_until(ic, k=2.0):
    """inning_check(cum=True) → 시즌마다 '1회부터 몇 회까지 누적 차가 ±k SE 안인가'(처음 벗어나는 이닝 전까지)."""
    out = {}
    for key, t in ic[ic["이닝"].str.startswith("1~")].groupby("시즌", sort=False):
        last = 0
        for j, r in enumerate(t.itertuples(index=False), 1):
            if abs(r.차) > k * r.SE:
                break
            last = j
        out[key] = last
    return out


# ------------------------------------------------------------ 포스트시즌 선발 · 불펜 · 엔트리 (사용자 결정, 2026-10-08)
# 여기 함수들은 `season_inputs` 결과 S 를 받아 쓰기만 합니다. `season_inputs` 와 정규시즌용 함수는 건드리지 않습니다
# (10부 '그때의 예상' 은 정규시즌 경기라 세이브 기록 기준 역할을 그대로 씁니다).
PS_SP_GAMES = 30         # 그 팀의 마지막 이 경기 수 안에서 선발 후보 · 불펜 후보 · 마무리를 봅니다
PS_SP_MIN_RECENT = 3     # 선발 후보 = 그 안에 선발 등판이 이 횟수 이상(한두 번 임시 선발 · 한 달 전에 빠진 투수는 제외)
PS_CL_MIN_SV = 3         # 확실한 마무리 = 그 안의 팀 세이브 중 이 개수 이상이면서
PS_CL_SHARE = 0.5        #                 이 비율 이상을 올린 투수. 없으면 불펜 중 기대 실점이 가장 낮은 투수
PS_TEAM_NAME = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG",
                "SS": "삼성", "WO": "히어로즈"}


def ps_team_window(p, team, games=PS_SP_GAMES):
    """그 팀의 마지막 games 경기 game_id 집합(game_id 가 날짜로 시작해 문자열 순서 = 경기 순서)."""
    ids = sorted(p.loc[p["field_team"] == team, "game_id"].astype(str).unique())
    return set(ids[-int(games):])


def ps_starters(S, team, n=4, games=PS_SP_GAMES, min_recent=PS_SP_MIN_RECENT, exclude=()):
    """포스트시즌 선발 n 명 — 그 팀의 마지막 games 경기 안에 선발 등판이 min_recent 번 이상인 투수 중
    시즌 선발 등판 많은 순(같으면 최근 순). exclude = 못 뛰는 투수 코드.
    반환 (코드 리스트, 표[선발 · 최근 · 마지막 · 평균아웃], 코드가 색인).
    S['ps_sp_fix'][team] 이 있으면(`ps_bullpen(fix_roles=…)` — 사용자가 선발을 정함, 10-12) 그 투수들만 적은 순서대로(n · 문턱 무시)."""
    win = ps_team_window(S["p"], team, games)
    st = S["starts"]
    fix = (S.get("ps_sp_fix") or {}).get(team)
    st = st[(st["team"] == team) & (st["code"].isin(set(fix)) if fix else ~st["code"].isin(set(exclude)))]
    gid = st["game_id"].astype(str)
    st = st.assign(_d=pd.to_datetime(gid.str[:8], format="%Y%m%d").values, _in=gid.isin(win).values)
    g = st.groupby("code").agg(선발=("game_id", "nunique"), 최근=("_in", "sum"), 마지막=("_d", "max"), 평균아웃=("아웃", "mean"))
    g["최근"] = g["최근"].astype(int)
    if fix:
        return list(fix), g.reindex(list(fix))
    g = g[g["최근"] >= min_recent].sort_values(["선발", "마지막"], ascending=False).head(int(n))
    return list(g.index), g


def ps_run_values(S):
    """결과(OUTCOMES)마다의 득점 가치 — 그해 리그 기대득점 표로 잰 타석별 RE24 의 결과별 평균(리그 평균 타석 = 0 근처).
    반환 (가치 배열, 9이닝당 타석, 9이닝당 실점). 결과 분포 v 인 투수의 9이닝당 기대 실점 = 9이닝당 실점 + (v · 가치) × 9이닝당 타석."""
    st = RE24M.pa_states(S["p"], season=None, verbose=False)
    res = RE24M.re24(st, RE24M.re_table(st, verbose=False), verbose=False)
    m = S["pa_mu"][["game_id", "pa_no", "outcome"]].merge(res[["game_id", "pa_no", "RE24"]],
                                                          on=["game_id", "pa_no"], how="left")
    w = m.groupby("outcome")["RE24"].mean().dropna()
    nh = st["half_id"].nunique()
    return (np.array([float(w.get(o, 0.0)) for o in OUTCOMES]), float(len(st) / nh * 9), float(st["_runs"].sum() / nh * 9))


# 11-25 사용자 승인 — 원본에 벤치 명단(homeEntry · awayEntry)이 비어 출전 선수만 있는 경기는 같은 시리즈의 명단으로 채움.
#   {채울 경기: 명단을 가져올 경기}. **여기 적힌 경기만 채움**(자동으로 채우지 않음 — 2027 부터는 채우기 전에 사용자 확인).
#   2022 플레이오프 3차전(10-27 LG @ 히어로즈): 히어로즈 15명 · LG 21명뿐 → 4차전 명단(30명, 1 · 2 · 4차전이 서로 같고 3차전 출전자를 모두 포함).
ENTRY_FILL = {"55551027LGWO02022": "55551028LGWO02022"}
PS_ENTRY_N = 30          # 포스트시즌 출장자 명단 인원(2022 ~ 26 포스트시즌 76경기 확인) — 이보다 적으면 `entry_check` 가 알림


def _entry_rows(raw_dir, gid):
    """한 경기 원본의 양 팀 명단 {(팀, 코드 글자): 줄}. 원본 파일이 없으면 None."""
    fn = os.path.join(raw_dir, f"{gid}.json.gz")
    if not os.path.exists(fn):
        return None
    with gzip.open(fn, "rt", encoding="utf-8") as fh:
        o = json.load(fh)
    m = o.get("meta") or {}
    inns = o.get("innings") or {}
    seen = {}
    for inn in (inns.values() if isinstance(inns, dict) else inns):
        for side in ("home", "away"):
            tm = PS_TEAM_NAME.get(m.get(f"{side}TeamCode"), m.get(f"{side}TeamName"))
            for src in ("Lineup", "Entry"):
                d = inn.get(side + src) or {}
                for kind in ("batter", "pitcher"):
                    for pl in d.get(kind) or []:
                        r = seen.setdefault((tm, str(pl.get("pcode"))),
                                            {"game_id": gid, "팀": tm, "code": pl.get("pcode"), "이름": pl.get("name"),
                                             "투수": False, "출전": False})
                        r["투수"] = r["투수"] or kind == "pitcher"
                        r["출전"] = r["출전"] or src == "Lineup"
    return seen


def ps_entries(raw_dir, game_ids):
    """경기마다 양 팀 엔트리(그날 출장자 명단) — raw 중계 원본의 출전 선수(homeLineup · awayLineup)와 벤치(homeEntry ·
    awayEntry)를 합친 것. 포스트시즌은 팀마다 30명이고 한 시리즈 안에서는 같습니다(2024 · 25 포스트시즌 64개 명단 확인).
    반환 표: game_id · 팀 · code · 이름 · 투수(그 경기 투수 명단에 있었나) · 출전(그 경기에 나왔나).
    원본이 없는 경기는 건너뜀(6번이 아직 안 열린 경기에도 부르기 때문) — 빠진 경기 · 인원이 모자란 팀은 `entry_check` 로 확인.
    `ENTRY_FILL` 에 적힌 경기는 가져올 경기의 명단에서 빠진 선수를 더함(출전 = False, 11-25)."""
    rows = []
    for gid in dict.fromkeys(game_ids):          # 같은 경기가 두 번 와도 한 번만
        seen = _entry_rows(raw_dir, gid)
        if seen is None:
            continue
        src = ENTRY_FILL.get(str(gid))
        if src is not None:
            more = _entry_rows(raw_dir, src)
            if more is None:
                raise FileNotFoundError(f"엔트리를 가져올 경기의 원본이 없습니다: {src} (채울 경기 {gid})")
            for k, r in more.items():
                if k not in seen:
                    seen[k] = {**r, "game_id": gid, "출전": False}
        rows += list(seen.values())
    E = pd.DataFrame(rows, columns=["game_id", "팀", "code", "이름", "투수", "출전"])
    E["code"] = _nc.code_str(E["code"]).fillna("").values
    return E[E["code"] != ""].reset_index(drop=True)


def entry_check(E, game_ids, raw_dir):
    """`ps_entries` 결과 점검 → (원본이 없는 경기, 명단이 PS_ENTRY_N 명에 못 미치는 (game_id, 팀, 인원), 채운 경기 {경기: 가져온 경기}).
    명단에 아예 없는 팀 · 팀 이름을 못 찾은 줄도 잡히게 경기마다 팀 수(꼭 2)와 팀 이름이 빈 줄도 봄."""
    gids = [str(g) for g in game_ids]
    gset = set(gids)
    no_raw = [g for g in gids if not os.path.exists(os.path.join(raw_dir, f"{g}.json.gz"))]
    n = E.groupby(["game_id", "팀"]).size()
    short = [(str(g), t, int(v)) for (g, t), v in n.items() if str(g) in gset and v < PS_ENTRY_N]
    teams = E.groupby("game_id")["팀"].nunique()
    short += [(g, "(팀 수가 2 가 아님)", int(teams.get(g, 0))) for g in gids if g not in no_raw and int(teams.get(g, 0)) != 2]
    short += [(str(g), "(팀 이름 없는 줄)", int(v)) for g, v in E[E["팀"].isna()].groupby("game_id").size().items() if str(g) in gset]
    filled = {g: ENTRY_FILL[g] for g in gids if g in ENTRY_FILL}
    return no_raw, sorted(short), filled


def entries_fp(E):
    """엔트리 표 내용 지문(저장 열쇠용) — (경기, 팀, 코드, 투수) 줄을 정렬해 md5 12자. 원본 · 채우기가 바뀌면 달라짐."""
    lines = sorted(f"{g}|{t}|{c}|{int(bool(p))}" for g, t, c, p in zip(E["game_id"], E["팀"], E["code"], E["투수"]))
    return hashlib.md5("\n".join(lines).encode("utf-8")).hexdigest()[:12]


def ps_recent_batters(p, team, games=PS_SP_GAMES):
    """그 팀의 마지막 games 경기에 타석에 선 타자 코드 집합 — 엔트리를 모를 때 '지금 뛸 수 있는 타자' 의 대용."""
    win = ps_team_window(p, team, games)
    x = p[(p["bat_team"] == team) & p["game_id"].astype(str).isin(win)]
    return set(_nc.code_str(x["batter_code"]).fillna("").values) - {""}


def ps_common_lineup(p, team, allowed=None):
    """`common_lineup`(정규시즌 '자리별 최다' 라인업)과 같은 규칙인데 allowed(코드 집합)에 있는 선수만으로 채웁니다 —
    엔트리에 없는 선수(부상 · 방출)는 그 자리에 다음으로 많이 선 선수로 바뀝니다. allowed = None 이면 `common_lineup` 과 같습니다.
    반환 (코드 9개, 표)."""
    x = p[(p["bat_team"] == team) & (p["pa_result"].fillna("") != "")].sort_values(["game_id", "pa_no"])
    x = x.assign(_bc=_nc.code_str(x["batter_code"]).fillna("").values)
    st = x.groupby(["game_id", "bat_order"])["_bc"].first().reset_index()
    cnt = st.groupby(["bat_order", "_bc"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    if allowed is not None:
        cnt = cnt[cnt["_bc"].isin(set(allowed))]
    slot, used = {}, set()
    for o, c, n in zip(cnt.bat_order, cnt._bc, cnt.n):
        o = int(o)
        if 1 <= o <= 9 and o not in slot and c not in used:
            slot[o], used = (c, int(n)), used | {c}
        if len(slot) == 9:
            break
    if len(slot) < 9:                               # 그 자리에 선 적 있는 선수가 남지 않은 자리 — 선발 횟수가 많은 남은 선수로
        rest = cnt[~cnt["_bc"].isin(used)].groupby("_bc")["n"].sum().sort_values(ascending=False)
        for o in range(1, 10):
            if o not in slot and len(rest):
                c = rest.index[0]
                slot[o], used, rest = (c, 0), used | {c}, rest.iloc[1:]
    if len(slot) < 9:
        raise ValueError(f"{team}: 뛸 수 있는 선수로 9명을 채우지 못했습니다({len(slot)}명)")
    games = st.game_id.nunique()
    lab = _nc.labels(p, "batter")
    tab = pd.DataFrame([{"타순": o, "선수": lab.get(slot[o][0], slot[o][0]), "선발 횟수": slot[o][1],
                         "비율": round(slot[o][1] / games, 3), "code": slot[o][0]} for o in range(1, 10)])
    return [slot[o][0] for o in range(1, 10)], tab


def ps_prep(S, raw_dir="raw", box=None):
    """`ps_bullpen` 이 여러 번 불려도 한 번만 만드는 재료(S['_ps'] 에 둠) — 구원 등판 · 세이브 표 · 투수별 구원 타석 카운트 ·
    결과별 득점 가치. 구원 타석 = 그 경기 그 팀의 첫 투수가 아닌 투수가 던진 타석."""
    c = S.get("_ps")
    if c is None:
        p, pa = S["p"], S["pa_mu"]
        if box is None:
            box = KP.build_boxscores(raw_dir, season=[str(S["season"])], verbose=False)
        box = box[box["game_id"].isin(set(p["game_id"]))]
        box = KP.add_save_hold(box, pitch_df=p, verbose=False)
        app = BP.appearances(p)
        q = pa.sort_values(["game_id", "pa_no"])
        rel = q[q["_pc"] != q.groupby(["game_id", "field_team"])["_pc"].transform("first")]
        W, pa9, r9 = ps_run_values(S)
        c = S["_ps"] = {"app": app, "sv": BP.saves_from_box(box, app),
                        "relc": _counts(rel, ["_pc", "field_team"]) if len(rel) else {}, "W": W, "pa9": pa9, "r9": r9}
    return c


def ps_bullpen(S, exclude=None, games=PS_SP_GAMES, n_sp=4, min_recent=PS_SP_MIN_RECENT, raw_dir="raw", box=None, verbose=True,
               entry=None, fix_roles=None, split_roles=True):
    """포스트시즌용 불펜 — `season_inputs` 결과 S 는 그대로 두고, 역할 벡터(role_vec)만 바꾼 새 dict 를 돌려줍니다.

    누가 뛸 수 있나
        entry = {팀: 코드 집합} 을 주면 그 팀은 **엔트리에 있는 투수만**(`ps_entries` — 지난 포스트시즌 백테스트).
        entry 에 없는 팀(엔트리를 모름 — 올해)은 **마지막 games 경기에 선발 포함 한 번이라도 등판한 투수만**
        (부상 · 방출로 빠진 투수 제외. 2024 · 25: 마지막 30경기에 안 나온 구원 투수 17명 중 포스트시즌 등판 0명).
        exclude = {팀: [표시이름]} — 그 밖에 못 뛰는 투수(등록 마감 뒤 합류 등).
    불펜 묶음  뛸 수 있는 투수 중 선발 n_sp 명(`ps_starters`)을 뺀 나머지. 구원 등판이 10 미만이라 정규시즌 역할이 없는
               투수도 넣습니다(등판 상태 최빈값). 역할마다 그 투수들의 **구원 타석만** 합쳐 수축(k_pit)합니다 —
               선발로 던진 타석은 불펜 기록이 아니라서 뺍니다(정규시즌용 `season_inputs` 는 시즌 전체 타석).
    마무리     팀마다 한 명.
               ① 확실한 마무리 — 그 팀 마지막 games 경기의 팀 세이브 중 PS_CL_MIN_SV 개 이상이면서 PS_CL_SHARE 이상을 올린 투수.
               ② 없으면(여럿이 나눠 맡음) 후보 중 9이닝당 기대 실점이 가장 낮은 투수.
               후보 = 불펜 묶음 중 마지막 games 경기 안에 구원 등판이 있는 투수.
               기대 실점 = 구원 타석의 결과 분포를 리그 쪽으로 수축(k_pit)한 뒤 결과별 득점 가치(`ps_run_values`)를 곱한 값.
               실측 값으로 1등을 고르면 표본이 작아 운이 좋았던 투수가 뽑히므로(선택 편향) 고를 때도 · 굴릴 때도 수축한 값을 씁니다.
               세이브 기록이 있던 나머지 투수는 등판 상태 최빈값(승리조 · 추격조 · 패전조)으로 옮깁니다.
    점수 상태마다 역할을 섞는 비율(S['reg_mix'])은 그대로 — 정규시즌에 '마무리' 들이 던진 몫을 이 한 명이 던진다고 봅니다.
    fix_roles = {팀: {"선발": [코드 …], "마무리": 코드}} (10-12 사용자) — 적은 팀은 선발을 그 투수들로(나머지 투수는 전부 불펜),
               마무리를 그 투수로 고정합니다(규칙으로 고르지 않음, 근거 '사용자 지정'). 선발 고정은 S2['ps_sp_fix'] 로 남아
               뒤의 `ps_starters` 도 그 투수들을 씁니다.
    split_roles=False (10-14 사용자 "투수 분리 자체를 하지 마") — 불펜을 역할로 나누지 않고 마무리도 고르지 않습니다. 선발을 뺀 투수
               전원의 구원 타석을 합쳐 수축한 **한 벡터**를 네 역할 이름(마무리 · 승리조 · 추격조 · 패전조)에 모두 넣어, 점수 상태 ×
               역할 비율(reg_mix)로 섞어도 같은 벡터가 나옵니다(뒤 코드는 그대로). ps_closer 는 None, ps_roles 의 역할은 '불펜'.
    반환 dict 에 role_vec(바뀜) · ps_closer{팀: 코드} · ps_tab(팀마다 한 줄) · ps_cand(투수 전원) · ps_roles(새 역할 표) ·
    ps_exclude{팀: [코드]} · ps_out{팀: [빠진 투수 코드]} · ps_rule 이 붙습니다.
    """
    c = ps_prep(S, raw_dir, box)
    app, sv, relc, W, pa9, r9 = c["app"], c["sv"], c["relc"], c["W"], c["pa9"], c["r9"]
    p, lg, kp = S["p"], S["lg_arr"], S["k_pit"]
    exc = {t: list(find_codes(S, t, list(ns), who="pitcher")) for t, ns in (exclude or {}).items() if ns}
    roles, apps_all = S["roles"], S["apps"]
    cols = ["팀", "code", "투수", "정규시즌역할", "구원타석", "최근구원", "선발", "최근세이브", "실측", "기대실점"]
    vecs, closer, tab, cand, new_roles, out_map = {}, {}, [], [], [], {}
    for tm in sorted(p["field_team"].dropna().unique()):
        win = ps_team_window(p, tm, games)
        ex = set(exc.get(tm, ()))
        ent = set(entry[tm]) if (entry is not None and tm in entry) else None
        a_all = apps_all[apps_all["team"] == tm]
        everyone = set(a_all["code"])
        seen = set(a_all.loc[a_all["game_id"].astype(str).isin(win), "code"])       # 마지막 games 경기에 선발 포함 등판
        can = (everyone & ent) if ent is not None else seen
        out = (everyone - can) | ex                                                 # 못 뛰는 투수
        fix = (fix_roles or {}).get(tm) or {}
        sp = set(fix["선발"]) if fix.get("선발") else set(ps_starters(S, tm, n_sp, games, min_recent, exclude=out)[0])
        a = app[app["field_team"] == tm]
        r = roles[roles["field_team"] == tm]
        more = a[~a["pcode"].isin(set(r["pcode"]))]                                 # 구원 등판 10 미만 — 역할이 없던 투수
        if len(more):
            r = pd.concat([r, BP.classify(more, min_app=1)], ignore_index=True)
        gone = r[r["pcode"].isin(out)]
        r = r[~r["pcode"].isin(out)].copy()
        recent = set(a.loc[a["game_id"].astype(str).isin(win), "pcode"])
        s = sv[(sv["field_team"] == tm) & sv["game_id"].astype(str).isin(win)]
        n_sv, team_sv = s.groupby("pcode").size(), int(len(s))
        rows = []
        for pc, nm, role in zip(r["pcode"], r["pitcher_name"], r["역할"]):
            cn = relc.get((pc, tm), _Z)
            n = float(cn.sum())
            rows.append({"팀": tm, "code": pc, "투수": nm, "정규시즌역할": role, "구원타석": int(n), "최근구원": pc in recent,
                         "선발": pc in sp, "최근세이브": int(n_sv.get(pc, 0)),
                         "실측": round(r9 + float((cn / n) @ W) * pa9, 3) if n > 0 else np.nan,
                         "기대실점": round(r9 + float(_shrink(cn, lg, kp) @ W) * pa9, 3)})
        ct = pd.DataFrame(rows, columns=cols)
        ok = ct[ct["최근구원"].astype(bool) & ~ct["선발"].astype(bool) & (ct["구원타석"] > 0)]
        pick, why = None, "후보 없음"
        if not split_roles:
            why = "역할 나누지 않음 — 선발을 뺀 투수 전원의 구원 타석을 한 벡터로(마무리 없음)"
        elif fix.get("마무리"):
            pick, why = fix["마무리"], "사용자 지정(PS_ROLES)"
        elif len(ok):
            top = ok.sort_values(["최근세이브", "구원타석"], ascending=False).iloc[0]
            if top["최근세이브"] >= PS_CL_MIN_SV and top["최근세이브"] >= PS_CL_SHARE * team_sv:
                pick, why = top["code"], f"확실한 마무리 — 최근 {games}경기 팀 세이브 {team_sv}개 중 {int(top['최근세이브'])}개"
            else:
                top = ok.sort_values(["기대실점", "구원타석"], ascending=[True, False]).iloc[0]
                pick, why = top["code"], f"정해진 마무리 없음(최근 {games}경기 팀 세이브 {team_sv}개가 나뉨) — 불펜 중 기대 실점 최저"
        r2 = r[~r["pcode"].isin(sp)].copy()                                         # 불펜 묶음 = 선발 n_sp 명을 뺀 나머지
        if fix.get("마무리") and pick not in set(r2["pcode"]):
            why += " — ⚠ 이 투수는 구원 등판 기록이 없거나 선발로 지정돼 마무리 벡터를 만들 수 없음"
        if pick is not None and len(r2):
            alt = r2[["LEAD", "CLOSE", "BEHIND"]].astype(float).idxmax(axis=1).map(BP.STATE_ROLE)
            r2["역할"] = np.where(r2["pcode"] == pick, "마무리", np.where(r2["역할"] == "마무리", alt, r2["역할"]))
        vec = {}
        if not split_roles:                          # 한 벡터 — 불펜 전원의 구원 타석(역할 이름 넷에 같은 벡터)
            r2["역할"] = "불펜"
            cn = sum((relc.get((pc, tm), _Z) for pc in r2["pcode"]), np.zeros(N_OC))
            one = _shrink(cn, lg, kp) if cn.sum() > 0 else lg / lg.sum()
            vec = {role: one for role in ("마무리", "승리조", "추격조", "패전조")}
        for role, x in (r2.groupby("역할") if split_roles else ()):
            cn = sum((relc.get((pc, tm), _Z) for pc in x["pcode"]), np.zeros(N_OC))
            if cn.sum() > 0:
                vec[role] = _shrink(cn, lg, kp)
        if "추격조" not in vec:                      # 추격조가 없으면 남은 불펜 전체의 구원 타석으로(season_inputs 와 같은 뜻)
            cn = sum((relc.get((pc, tm), _Z) for pc in r2["pcode"]), np.zeros(N_OC))
            old = S["role_vec"].get(tm, {})
            vec["추격조"] = _shrink(cn, lg, kp) if cn.sum() > 0 else (old["추격조"] if "추격조" in old else lg / lg.sum())
        vecs[tm], closer[tm], out_map[tm] = vec, pick, sorted(out & everyone)
        new_roles.append(r2)
        cand.append(ct.assign(후보=ct["code"].isin(set(ok["code"])).values, 마무리=(ct["code"] == pick).values))
        me = ct[ct["code"] == pick]
        big = gone[pd.to_numeric(gone["등판"], errors="coerce").fillna(0) >= 10]       # 정규시즌 역할이 있던 투수 중 빠진 투수
        tab.append({"팀": tm, "마무리": me["투수"].iloc[0] if len(me) else "", "근거": why,
                    "구원타석": int(me["구원타석"].iloc[0]) if len(me) else 0,
                    "기대실점": float(me["기대실점"].iloc[0]) if len(me) else np.nan,
                    "실측": float(me["실측"].iloc[0]) if len(me) else np.nan,
                    "후보수": int(len(ok)), "명단": "엔트리" if ent is not None else f"최근 {games}경기 등판",
                    "빠진 투수": ", ".join(big["pitcher_name"]), "제외": ", ".join(S["plab"].get(x, x) for x in exc.get(tm, []))})
    S2 = dict(S)
    S2["role_vec"] = vecs
    S2["ps_closer"], S2["ps_exclude"], S2["ps_out"] = closer, exc, out_map
    S2["ps_sp_fix"] = {t: list(v["선발"]) for t, v in (fix_roles or {}).items() if v.get("선발")}
    S2["ps_tab"] = pd.DataFrame(tab)
    S2["ps_cand"] = pd.concat(cand, ignore_index=True) if cand else pd.DataFrame(columns=cols + ["후보", "마무리"])
    S2["ps_roles"] = pd.concat(new_roles, ignore_index=True) if new_roles else roles.iloc[:0].copy()
    S2["ps_rule"] = {"games": int(games), "n_sp": int(n_sp), "min_recent": int(min_recent), "r9": r9, "pa9": pa9}
    S2["ps_split"] = bool(split_roles)
    if verbose:
        print(f"포스트시즌 불펜 — 뛸 수 있는 투수만(엔트리, 없으면 최근 {games}경기 등판) · "
              + ("팀마다 마무리 한 명" if split_roles else "역할 나누지 않음(선발 뺀 전원 한 벡터)")
              + (" · 제외 " + ", ".join(f"{t} {S['plab'].get(x, x)}" for t, cs in exc.items() for x in cs) if exc else ""))
    return S2


def ps_rounds(S, G, raw_dir="raw", mode="엔트리", games=PS_SP_GAMES, n_sp=4, min_recent=PS_SP_MIN_RECENT):
    """포스트시즌 경기 표 G(`post_games`)를 라운드마다 나눠 [(라운드, 그 라운드 경기, 그 라운드용 재료, {팀: 예상 라인업 코드 9})].

    mode '엔트리'  그 시리즈 출장자 명단(`ps_entries`)에 있는 선수만 — 불펜은 `ps_bullpen(entry=…)`, 예상 라인업은 엔트리 안의
                   '자리별 최다'(`ps_common_lineup`). 엔트리는 시리즈마다 다시 내므로 라운드마다 따로 만듭니다.
    mode '최근'    엔트리를 모른다고 보고(올해와 같은 처지) 정규시즌 마지막 games 경기에 나온 선수만 — 투수는 등판, 타자는 타석.
    경기 표는 원래 색인을 그대로 둡니다(`backtest` 가 색인을 난수 seed 로 써서, 방식끼리 같은 난수로 비교됩니다)."""
    out = []
    E = ps_entries(raw_dir, list(G["game_id"])) if mode == "엔트리" else None
    S_all = None if mode == "엔트리" else ps_bullpen(S, games=games, n_sp=n_sp, min_recent=min_recent, raw_dir=raw_dir, verbose=False)
    for rd, G_r in G.groupby("라운드", sort=False):
        teams = sorted(set(G_r["home"]) | set(G_r["away"]))
        if mode == "엔트리":
            x = E[E["game_id"].isin(set(G_r["game_id"]))]
            ent = {tm: set(x.loc[x["팀"] == tm, "code"]) for tm in teams}
            bad = [f"{tm} {len(ent[tm])}명" for tm in teams if len(ent[tm]) < 25]
            if bad:
                raise ValueError(f"{S['season']} {rd}: 엔트리를 raw 에서 읽지 못했습니다 — {bad}")
            S_r = ps_bullpen(S, entry=ent, games=games, n_sp=n_sp, min_recent=min_recent, raw_dir=raw_dir, verbose=False)
            common = {tm: ps_common_lineup(S["p"], tm, ent[tm])[0] for tm in teams}
        else:
            S_r = S_all
            common = {tm: ps_common_lineup(S["p"], tm, ps_recent_batters(S["p"], tm, games))[0] for tm in teams}
        out.append((rd, G_r, S_r, common))
    return out


# ------------------------------------------------------------ 경기별 예상 득점 · 실점 — 라인업 3 × 투수 운용 2 (사용자 정의, 2026-10-08)
PS_LINEUPS = ("실제", "최적화", "시즌최다")          # 그 경기 선발 라인업 · 그 9명의 순서 최적화 · 그 시즌 자리별 최다(엔트리 안)
PS_PITCHING = ("실제 운용", "예측 운용")            # 실제로 던진 투수 · 교체 시점 그대로 / 선발 예상 이닝 뒤 엔트리 불펜을 예측


def ps_usage(p_post, game_ids=None):
    """경기에서 팀마다 실제로 던진 투수 순서와 교체 시점 — {(game_id, 팀): [(코드, 물러난 시점의 누적 잡은 아웃, 상대한 타자 수)]}.
    교체 시점 = 다음 투수의 첫 투구 때 (이닝 − 1) × 3 + 아웃카운트. 마지막 투수는 None(경기 끝까지)."""
    q = p_post if game_ids is None else p_post[p_post["game_id"].isin(set(game_ids))]
    q = q.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    q = q.assign(_pc=_nc.code_str(q["pitcher_code"]).fillna("").values,
                 _cum=(3 * (pd.to_numeric(q["inning"], errors="coerce") - 1) + pd.to_numeric(q["outs"], errors="coerce")).fillna(0))
    out = {}
    for (gid, tm), x in q.groupby(["game_id", "field_team"], sort=False):
        first = x.drop_duplicates("_pc")
        bf = x.drop_duplicates("pa_no", keep="last").groupby("_pc", sort=False).size()        # 그 타석을 끝낸 투수 기준
        seq, ent = list(first["_pc"]), [int(v) for v in first["_cum"]]
        out[(gid, tm)] = [(c, (ent[j + 1] if j + 1 < len(seq) else None), int(bf.get(c, 0))) for j, c in enumerate(seq)]
    return out


def ps_offense_usage(S, lineup, bat_team, fld_team, usage, w_team=1.0, w_h2h=1.0, cache=None, hf=None, park=None):
    """한 팀의 공격 재료 — 수비 팀이 **실제로 쓴 투수를 실제 교체 시점 그대로** 올립니다(usage = `ps_usage` 의 한 항목).
    투수마다 그 투수의 시즌 기록(수축 k_pit), 타자는 그 투수와의 맞대결에 w_h2h — `offense` 가 선발을 다루는 방식 그대로입니다.
    정규시즌 기록이 없는 투수는 리그 평균. 반환 dict 는 `ps_simulate` 용(sched = 투수마다 물러나는 누적 아웃)."""
    cums = []
    for pc, _e, _n in usage:
        row = []
        for b in lineup:
            c = np.cumsum(matchup(S, b, bat_team, fld_team, pc, w_team, w_h2h, hf=hf, park=park))      # 좌우 · 구장(재료 있으면) · hf
            row.append([float(x) for x in c / c[-1]])
        cums.append(row)
    ends = [e for _, e, _ in usage]
    zero = [e is not None and e == (ends[j - 1] if j else 0) for j, e in enumerate(ends)]     # 아웃을 못 잡고 내려간 투수
    return dict(sched=ends, zero=zero, bf=[n for _, _, n in usage], cums=cums,
                par=[_norm_params(x, S["OR"]) for x in params(S, lineup)], cache={} if cache is None else cache,
                lineup=list(lineup), bat_team=bat_team, fld_team=fld_team, pitchers=[c for c, _, _ in usage])


def _ps_half(o, inn, bat_i, lead, rnd, need=None):
    """`_half` 와 같은 반 이닝. 재료에 sched(실제 교체 시점)가 있으면 누적 아웃을 따라 그 투수로 바꿉니다 —
    아웃을 못 잡고 내려간 투수는 그 시점에 실제로 상대한 타자 수만큼 던집니다. sched 가 없으면 `_half` 그대로(예측 운용)."""
    ends = o.get("sched")
    if ends is None:
        return _half(o, inn, bat_i, lead, rnd, need)
    cums, zero, bfs, last = o["cums"], o["zero"], o["bf"], len(ends) - 1
    base, j, left = 3 * (inn - 1), 0, 0
    outs, b1, b2, b3, runs = 0, None, None, None, 0
    while outs < 3:
        cur = base + outs
        if left <= 0:
            while j < last and cur >= ends[j]:
                j += 1
                if j < last and zero[j] and ends[j] == cur and bfs[j] > 0:
                    left = bfs[j]
                    break
        pl = bat_i % 9
        c = cums[j][pl]
        oc = min(bisect.bisect_left(c, rnd()), N_OC - 1)
        cp, br = _trans(o, outs, b1, b2, b3, oc, pl)
        n1, n2, n3, no, r_, pre = br[min(bisect.bisect_left(cp, rnd()), len(br) - 1)]
        if pre:                              # 도루사 3아웃 — 타석 없음, 같은 타자가 다음 이닝 선두
            break
        bat_i += 1
        left -= 1
        runs += r_
        if need is not None and runs >= need:
            break                            # 끝내기
        if no >= 3:
            break
        outs = no
        lab = {0: None, -1: pl, 1: b1, 2: b2, 3: b3}
        b1, b2, b3 = lab[n1], lab[n2], lab[n3]
    return runs, bat_i


def ps_simulate(off_home, off_away, n_games=10000, seed=0, innings=9, extra_max=15):
    """`simulate` 와 같은 경기 틀(9회 · 연장 · 끝내기 · 같은 seed = 같은 난수열)인데 반 이닝을 `_ps_half` 로 굴립니다 —
    공격 재료가 `ps_offense_usage`(실제 투수 운용)든 `offense`(예측 운용)든 받습니다. 반환은 `simulate` 와 같습니다."""
    rnd = random.Random(seed).random
    H = np.zeros(n_games, dtype=np.int16)
    A = np.zeros(n_games, dtype=np.int16)
    I = np.zeros(n_games, dtype=np.int16)
    for g in range(n_games):
        sh = sa = ih = ia = 0
        inn = 0
        while True:
            inn += 1
            r, ia = _ps_half(off_away, inn, ia, sh - sa, rnd)
            sa += r
            if inn >= innings and sh > sa:
                break
            r, ih = _ps_half(off_home, inn, ih, sa - sh, rnd, need=(sa - sh + 1) if inn >= innings else None)
            sh += r
            if inn >= innings and sh != sa:
                break
            if inn >= extra_max:
                break
        H[g], A[g], I[g] = sh, sa, inn
    w, l = int((H > A).sum()), int((H < A).sum())
    return {"홈승률": w / max(w + l, 1), "무승부율": (n_games - w - l) / n_games,
            "홈득점": float(H.mean()), "원정득점": float(A.mean()), "연장비율": float((I > innings).mean()),
            "home": H, "away": A, "inn": I}


def ps_game_table(S, G, p_post, opt, raw_dir="raw", ratio=1.0, w_team=1.0, w_h2h=1.0, n_sims=5000, mix=None, pen=None,
                  games=PS_SP_GAMES, n_sp=4, min_recent=PS_SP_MIN_RECENT, extra_max=15, verbose=True):
    """포스트시즌 경기마다 팀별 **예상 득점 · 예상 실점** — 라인업 3가지 × 투수 운용 2가지(사용자 정의 2026-10-08). 그해 정규시즌 기록만.

    라인업(양 팀 모두 같은 종류로)
        실제      그 경기 실제 선발 라인업
        최적화    그 9명의 순서만 9! 전수로 최적화한 타순 — opt[(팀, frozenset(실제 9명))] (`optimize_order`)
        시즌최다  그 시리즈 엔트리 선수 안에서 정규시즌 '자리별 최다'(`ps_common_lineup`)
    투수 운용
        실제 운용  그 경기에서 실제로 던진 투수를 실제 교체 시점(누적 아웃) 그대로(`ps_usage` · `ps_offense_usage`)
        예측 운용  실제 선발이 '시즌 평균 잡은 아웃 × ratio' 에서 내려가고, 그 뒤는 엔트리 투수로 만든 불펜을 점수 상태에 따라(`offense` · `ps_bullpen(entry=…)`)
    한 경기의 여섯 조합은 같은 난수(seed = 경기 표 색인)로 굴립니다.
    반환 한 줄 = (경기, 팀, 라인업, 투수운용): 예상득점 · 예상실점 · 승률 · 실제득점 · 실제실점.

    읽을 때 — '실제 운용' 은 경기가 끝나야 아는 정보(누가 언제 나왔나)를 넣은 것이고, 그 정보는 경기 흐름에 따라 정해집니다(이기고 있으면
    필승조, 크게 지면 패전조, 선발이 맞으면 일찍 교체). 그래서 예측이 아니라 '투수 운용을 다 알았다면 얼마나 가까운가' 를 보는 진단입니다.
    실제 득점과 견줄 수 있는 것은 실제 라인업 줄뿐입니다 — 최적화 · 시즌최다는 실제로 치른 적이 없는 라인업입니다.
    """
    import time
    use = ps_usage(p_post, list(G["game_id"]))
    rows, t0 = [], time.time()
    for rd, G_r, S_r, common in ps_rounds(S, G, raw_dir=raw_dir, mode="엔트리", games=games, n_sp=n_sp, min_recent=min_recent):
        for i, g in G_r.iterrows():
            lus = {"실제": (list(g.home_lu), list(g.away_lu)),
                   "최적화": (list(opt[(g.home, frozenset(g.home_lu))]), list(opt[(g.away, frozenset(g.away_lu))])),
                   "시즌최다": (list(common[g.home]), list(common[g.away]))}
            eh, ea = exit_outs(S_r, g.home_sp, g.home, ratio)[0], exit_outs(S_r, g.away_sp, g.away, ratio)[0]
            caches = {}
            for src in PS_LINEUPS:
                lh, la = lus[src]
                ch, ca = caches.setdefault((g.home, tuple(lh)), {}), caches.setdefault((g.away, tuple(la)), {})
                pk = g.get("stadium")
                offs = {"실제 운용": (ps_offense_usage(S_r, lh, g.home, g.away, use[(g.game_id, g.away)], w_team, w_h2h, cache=ch, park=pk),
                                     ps_offense_usage(S_r, la, g.away, g.home, use[(g.game_id, g.home)], w_team, w_h2h, cache=ca, park=pk)),
                        "예측 운용": (offense(S_r, lh, g.home, g.away, g.away_sp, ea, w_team, w_h2h, cache=ch, mix=mix,
                                             pen_sp=(pen or {}).get((g.game_id, g.away)), park=pk),
                                     offense(S_r, la, g.away, g.home, g.home_sp, eh, w_team, w_h2h, cache=ca, mix=mix,
                                             pen_sp=(pen or {}).get((g.game_id, g.home)), park=pk))}
                for how in PS_PITCHING:
                    r = ps_simulate(offs[how][0], offs[how][1], n_games=n_sims, seed=i, extra_max=extra_max)
                    H, A = r["home"], r["away"]
                    for tm, opp, side, mine, theirs, a_my, a_op, lu in ((g.home, g.away, "홈", H, A, g.홈득점, g.원정득점, lh),
                                                                      (g.away, g.home, "원정", A, H, g.원정득점, g.홈득점, la)):
                        w, l = int((mine > theirs).sum()), int((mine < theirs).sum())
                        rows.append({"시즌": S["season"], "game_id": g.game_id, "날짜": g.날짜, "라운드": g.라운드, "팀": tm, "상대": opp,
                                     "홈원정": side, "라인업": src, "투수운용": how,
                                     "예상득점": round(float(mine.mean()), 3), "예상실점": round(float(theirs.mean()), 3),
                                     "승률": round(w / max(w + l, 1), 4), "실제득점": int(a_my), "실제실점": int(a_op),
                                     "선발": S["plab"].get(g.home_sp if side == "홈" else g.away_sp, ""),
                                     "상대선발": S["plab"].get(g.away_sp if side == "홈" else g.home_sp, ""),
                                     "상대투수수": len(use[(g.game_id, opp)]), "교체아웃(예측)": int(ea if side == "홈" else eh),
                                     "상대선발교체(실제)": use[(g.game_id, opp)][0][1],
                                     "타순": " ".join(S["blab"].get(c, c) for c in lu), "n_sims": int(n_sims)})
            if verbose:
                print(f"  {S['season']} {rd} {g.away}@{g.home} ({time.time() - t0:.0f}초)")
    return pd.DataFrame(rows)


def ps_game_summary(T, by=("시즌",)):
    """`ps_game_table` 요약 — (by, 투수운용, 라인업)마다 팀-경기 평균: 예상 득점 · 실제 득점 · 차(실제 − 예상) · SE · 차/SE ·
    평균 절대 오차 · 예상과 실제의 상관. SE 는 두 가지 — 팀-경기를 따로 본 값과, 한 경기의 두 팀을 한 묶음으로 본 값(경기 묶음,
    같은 경기의 두 팀은 날씨 · 구장 · 연장을 같이 겪어 독립이 아님 — 이쪽이 맞는 형식)."""
    rows = []
    keys = list(by) + ["투수운용", "라인업"]
    for key, x in T.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        d = x["실제득점"] - x["예상득점"]
        dg = d.groupby(x["game_id"]).mean()
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
        seg = float(dg.std(ddof=1) / np.sqrt(len(dg))) if len(dg) > 1 else np.nan
        r = dict(zip(keys, key))
        r.update({"팀경기": len(x), "예상 득점": round(float(x["예상득점"].mean()), 3), "실제 득점": round(float(x["실제득점"].mean()), 3),
                  "차(실제−예상)": round(float(d.mean()), 3), "SE": round(se, 3), "차/SE": round(float(d.mean()) / se, 3) if se else np.nan,
                  "SE(경기 묶음)": round(seg, 3), "차/SE(경기 묶음)": round(float(d.mean()) / seg, 3) if seg else np.nan,
                  "평균 절대 오차": round(float(d.abs().mean()), 3),
                  "상관": round(float(np.corrcoef(x["예상득점"], x["실제득점"])[0, 1]), 3) if len(x) > 2 else np.nan})
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 최근 N경기 '자리별 최다' 라인업 (11번 5 · 6 · 7부, 10-10)
RECENT_N = 20


def recent_games(p, team, n=RECENT_N):
    """그 팀의 마지막 n경기 game_id(날짜 · id 순) — p 는 한 시즌 정규시즌 투구 기록."""
    g = p[p["bat_team"] == team].drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    return list(g["game_id"].tail(n))


def recent_lineup(p, team, n=RECENT_N):
    """최근 n경기 '자리별 최다' 라인업 — `common_lineup` 과 같은 규칙을 그 팀의 마지막 n경기에만. 반환 (코드 9개, 표).
    표의 '비율' 은 n경기 중 그 자리 선발 비율. 표시 이름은 시즌 전체 기준(동명이인 코드 뒷자리)."""
    ids = set(recent_games(p, team, n))
    lu, tab = common_lineup(p[p["game_id"].isin(ids)], team)
    lab = _nc.labels(p, "batter")
    tab["선수"] = [lab.get(c, c) for c in tab["code"]]
    return lu, tab


def lineup_match_test(p_reg, p_post, seasons, n=RECENT_N):
    """시험 — 포스트시즌 경기마다 양 팀 실제 선발 라인업과 '시즌 자리별 최다' · '최근 n경기 자리별 최다'(그해 정규시즌)를 견줌.
    자리 일치 = 같은 자리에 같은 선수(0 ~ 9), 선수 일치 = 9명 중 겹치는 선수(순서 무관). 한 행 = 한 경기 한 팀."""
    rows = []
    for s in seasons:
        reg = p_reg[p_reg["season"].astype(str) == str(s)]
        G = post_games(p_post, s)
        memo = {}
        for g in G.itertuples():
            for tm, lu in ((g.home, g.home_lu), (g.away, g.away_lu)):
                if tm not in memo:
                    memo[tm] = (common_lineup(reg, tm)[0], recent_lineup(reg, tm, n)[0])
                a = list(lu)
                if sum(1 for c in a if c) < 9:
                    continue
                cs, cr = memo[tm]
                rows.append({"시즌": str(s), "라운드": g.라운드, "팀": tm, "game_id": g.game_id,
                             "시리즈": f"{s}|{g.라운드}|{tm}",
                             "자리 일치 · 시즌": sum(x == y for x, y in zip(a, cs)),
                             "자리 일치 · 최근": sum(x == y for x, y in zip(a, cr)),
                             "선수 일치 · 시즌": len(set(a) & set(cs)), "선수 일치 · 최근": len(set(a) & set(cr))})
    return pd.DataFrame(rows)


def lineup_match_summary(t):
    """최근 − 시즌 차이의 평균 ± SE — 같은 시리즈 경기는 라인업이 거의 같아 서로 독립이 아니므로 시리즈(시즌 · 라운드 · 팀) 단위로 묶은 SE."""
    out = []
    for what in ("자리 일치", "선수 일치"):
        d = t[f"{what} · 최근"] - t[f"{what} · 시즌"]
        cl = d.groupby(t["시리즈"]).sum()
        k, n = len(cl), len(d)
        m = float(d.mean())
        se = float(np.sqrt(k / (k - 1) * ((cl - cl.index.map(t.groupby("시리즈").size()) * m) ** 2).sum()) / n) if k > 1 else np.nan
        out.append({"보는 것": what, "경기 · 팀": n, "시리즈": k, "시즌 최다 평균": round(float(t[f"{what} · 시즌"].mean()), 3),
                    "최근 평균": round(float(t[f"{what} · 최근"].mean()), 3), "최근 − 시즌": round(m, 3), "SE": round(se, 3),
                    "÷SE": round(m / se, 3) if se and se > 0 else np.nan})
    return pd.DataFrame(out)


def lineup_match_verdict(s, n=RECENT_N):
    r = s.set_index("보는 것").loc["자리 일치"]
    head = (f"실제 포스트시즌 선발과 같은 자리 · 같은 선수 — 시즌 최다 {r['시즌 최다 평균']:.3f} · 최근 {n}경기 {r['최근 평균']:.3f} / 9 "
            f"(최근 − 시즌 {r['최근 − 시즌']:+.3f} ± {r['SE']:.3f}, {r['÷SE']:+.3f} SE, 시리즈 {int(r['시리즈'])}개)")
    if r["÷SE"] >= 2:
        return head + f" → 최근 {n}경기 최다가 실제 포스트시즌 라인업에 더 가까움"
    if r["÷SE"] <= -2:
        return head + f" → 시즌 최다가 더 가까움 — 최근 {n}경기 최다는 참고로만(수정 필요)"
    return head + " → 구분 안 됨 — 두 라인업을 나란히 보는 지금 방식 유지"

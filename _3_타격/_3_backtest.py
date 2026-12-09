"""
전반기 기록으로 후반기 예측 — 타순 엔진 · 상대 선발 매치업 백테스트
==================================================================
(`_10_backtest` 노트북)

리그 공통 날짜 D 전의 기록만으로 엔진 입력을 다시 만들고, D 이후 경기에서 **실제로 쓴 타순**과
**실제 상대 선발**로 기대득점을 내 실제 득점과 비교합니다. D = 10개 팀이 각자 CUT+1 번째 경기를
치른 날짜의 중앙값 — 팀마다 학습 경기가 CUT 안팎이 되고, 어느 팀의 평가 경기도 학습에 들어가지 않습니다.

학습 (D 전)
    타자 확률벡터   그 시즌 · 선수 코드별(시즌 중 이적은 합침) → K_BAT 수축 (`_4_offense_lineup` 과 같은 규칙)
    병살 · 야수선택  같은 표(`_3_state_value.gidp_rates`)
    주루 · 아웃 보정  RUN_SEASONS 중 D 전 (`_3_baserun_actual`)
    실책 · 야수선택 리그 값  같은 기간 — 엔진 설정(실책 = 아웃)과 실책포함(실측 비율) 두 가지
    리그 평균 · 투수 · 불펜 · 선발 몫   그 시즌 D 전 (`_2_matchup`)
평가 (D 이후, 그 시즌)
    타순 엔진   실제 타순(교체 반영, `_3_lineup_actual.pa_stream`)마다 실제 득점 / 아웃 × 27 vs 기대득점
    매치업      경기마다 선발 타순 · 상대 선발로 기대득점(투수 미반영 / 상대 팀 선발진 / 그 선발 log5 · linear)
                vs 그 경기 실제 득점 / 아웃 × 27

실제 득점에는 상대 실책이 벌어 준 점수가 들어 있으므로 수준(평균)을 맞춰 볼 값은 '실책포함' 입니다.
최적 타순은 실제로 쓴 적이 없어 직접 맞춰 볼 수 없습니다 — 여기서는 엔진이 실제 타순들의 득점을
얼마나 맞히는지(수준 · 순서)를 봅니다.
"""

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _1_naver_batters as NB
import _2_matchup as M
import _3_baserun_actual as B
if NB.IBB_AS_BB != B.IBB_AS_BB:          # 12-05 리뷰 — 분석 볼넷 카운트 사본이 엔진 사본(`_3_baserun_actual` — `_4_season_run` 이 엔진과 대조)과 같은지
    raise ImportError(f"_1_naver_batters.IBB_AS_BB {NB.IBB_AS_BB} ≠ _3_baserun_actual.IBB_AS_BB {B.IBB_AS_BB}")
import _3_lineup_actual as LA
def _need_col(r, c):
    """12-05 리뷰 — 옛 타자 표(분석볼넷 칸 없음)를 조용히 0 으로 읽지 않게 멈춤."""
    if c not in r.index:
        raise KeyError(f"타자 표에 '{c}' 칸이 없습니다 — 12-05 뒤의 `_1_naver_batters.build` 로 다시 만드세요")
    return r[c]


from _3_engine import (IdEvaluator, MatchupIdEvaluator, AdvParams, rates_from_counts, excl_from_row,
                       shrink_vector)
from _3_state_value import gidp_rates

VARIANTS = (("수축·실책포함", "수축", "실책포함"), ("실측·실책포함", "실측", "실책포함"),
            ("리그평균·실책포함", "리그", "실책포함"), ("수축·엔진설정", "수축", "엔진"))
MODELS = ("상대팀선발진", "상대선발_log5", "상대선발_linear")


# ------------------------------------------------------------ 기간 나누기
def team_games(p):
    """팀마다 경기 순서 (날짜 · game_id). 반환 {팀: DataFrame[game_id, game_date, n]}."""
    out = {}
    g = p[["game_id", "game_date", "bat_team"]].drop_duplicates()
    for tm, x in g.groupby("bat_team"):
        x = (x[["game_id", "game_date"]].drop_duplicates()
             .sort_values(["game_date", "game_id"]).reset_index(drop=True))
        x["n"] = np.arange(1, len(x) + 1)
        out[tm] = x
    return out


def cutoff(p, cut=70):
    """리그 공통 날짜 D = 팀마다 (cut+1) 번째 경기 날짜의 중앙값. 반환 (D, 팀별 표)."""
    tg = team_games(p)
    d_next = sorted(x.game_date.iloc[cut] for x in tg.values() if len(x) > cut)
    D = d_next[(len(d_next) - 1) // 2]
    rows = [{"팀": tm, "학습경기": int((x.game_date < D).sum()), "평가경기": int((x.game_date >= D).sum()),
             f"{cut + 1}번째 경기": x.game_date.iloc[cut] if len(x) > cut else ""}
            for tm, x in tg.items()]
    return D, pd.DataFrame(rows)


# ------------------------------------------------------------ 학습 재료
def split(p_all, season, run_seasons, D):
    """(그 시즌 D 전, 그 시즌 D 이후, 주루용 RUN_SEASONS 중 D 전)."""
    s = p_all["season"].astype(str)
    p_s = p_all[s == str(season)]
    rs = [str(x) for x in run_seasons]
    pr = p_all[s.isin(rs) & ((s != str(season)) | (p_all.game_date < D))]
    return p_s[p_s.game_date < D].copy(), p_s[p_s.game_date >= D].copy(), pr


def prep_baserun(pr):
    """주루 기회 · 실책/야수선택 리그 값(엔진 설정 · 실책포함) · 아웃카운트 보정."""
    _, opps, _ = B.run(pr, verbose=False)
    fc_eng = {k: v for k, v in B.measure_fcroe(pr, verbose=False).items() if k not in ("gidp", "fc")}
    fc_real = {k: v for k, v in B.measure_fcroe(pr, verbose=False, errors_as_outs=False).items()
               if k not in ("gidp", "fc")}
    OR, _ = B.build_outs_or(opps, verbose=False)
    return dict(opps=opps, fc_eng=fc_eng, fc_real=fc_real, OR=OR)


def rec_codes(pa):
    """기록 투수 코드 글자(12-02) — 빈 값이 있으면 멈춤(빈 '' 투수로 묶여 어느 투수 몫에도 안 들어가지 않게)."""
    if "rec_pitcher_code" not in pa.columns:
        raise KeyError("타석표에 `rec_pitcher_code`(기록 투수) 칸이 없습니다 — 1번(_1_collect)을 다시 돌려 `kbo_*.csv` 를 새로 만드세요")
    c = _nc.code_str(pa["rec_pitcher_code"]).fillna("")
    if c.eq("").any():
        raise ValueError(f"기록 투수 칸이 빈 타석 {int(c.eq('').sum())}개 — 1번이 끝까지 돌았는지 확인해 주세요")
    return c.values


def ibb_as_bb(p):
    """12-02 사용자 — 2-0 · 3-0 · 3-1 고의4구를 볼넷으로(`B.IBB_AS_BB`, 엔진 `_4_season_sim.pa_table` 과 같게) — 투구 표 **사본**을 돌려줌.
    `M.pa_frame` 은 고의4구 줄을 모형 밖(None)으로 먼저 버리므로(12-02 검토) 그 앞에서, 해당 타석 결과 글의 '고의4구' 를 '볼넷' 으로 바꾼 사본을 넘김
    (`_1_outcomes` 가 '볼넷' 을 BB 로 읽음). 공식 기록 표(`NB.build`)에는 원본을 그대로 씀."""
    _i = p["pa_result"].astype(str).str.contains("고의4구", regex=False).values
    if pd.isna(pd.to_numeric(p["balls"], errors="coerce").values[_i]).any():
        raise ValueError("고의4구 타석의 카운트(balls)가 빈칸 — 볼넷으로 셀지 못 가림")
    _w = _i & np.array([(b, s) in B.IBB_AS_BB for b, s in zip(pd.to_numeric(p["balls"], errors="coerce").fillna(0).astype(int),
                                                            pd.to_numeric(p["strikes"], errors="coerce").fillna(0).astype(int))], dtype=bool)
    q = p.copy()
    q.loc[_w, "pa_result"] = q.loc[_w, "pa_result"].astype(str).str.replace("자동 고의4구", "볼넷", regex=False).str.replace("고의4구", "볼넷", regex=False)
    return q


def prep_batters(p_tr):
    """타자 표(코드별, 이적 합침) · 병살/야수선택 · 리그 평균 벡터(자유 타격 타석, `_4_` 의 LG_VEC 와 같은 정의)."""
    bat = NB.build(p_tr, min_pa=1, by="code")
    bat["code"] = _nc.code_str(bat["code"]).fillna("").values
    gr, lam = gidp_rates(bat)
    pa_mu = M.pa_frame(ibb_as_bb(p_tr), report=False)              # 12-02 — 2-0 · 3-0 · 3-1 고의4구 = 볼넷(사본)
    pa_mu["_pc"] = _nc.code_str(pa_mu["pitcher_code"]).fillna("").values          # 던진 투수 — 구원 판별 · 첫 투수 흐름
    if "rec_pitcher_code" not in pa_mu.columns:                                    # 12-02 사용자 — 결과 세기는 기록 투수(규칙 9.16⒣, 1번이 만든 칸)
        raise KeyError("타석표에 `rec_pitcher_code`(기록 투수) 칸이 없습니다 — 1번(_1_collect)을 다시 돌려 `kbo_*.csv` 를 새로 만드세요")
    pa_mu["_rpc"] = rec_codes(pa_mu)
    lg, n_lg = M.league_vector(pa_mu)
    return dict(bat=bat.drop_duplicates("code").set_index("code"),
                gr=gr.drop_duplicates("code").set_index("code"), lam=float(lam),
                pa_mu=pa_mu, lg=lg, n_lg=n_lg)


def prep_starts(p):
    st = M.starts_table(p)
    st["code"] = _nc.code_str(st["code"]).fillna("").values
    return st


def prepare(p_all, season, run_seasons, D, k_bat="공개본에서 뺌", k_pit="공개본에서 뺌", verbose=True):
    """D 전 기록으로 엔진 재료를 만듭니다. 반환 dict."""
    p_tr, p_te, pr = split(p_all, season, run_seasons, D)
    out = dict(season=str(season), D=D, p_tr=p_tr, p_te=p_te, k_bat=k_bat, k_pit=k_pit)
    out.update(prep_baserun(pr))
    out.update(prep_batters(p_tr))
    out["st_tr"], out["st_te"] = prep_starts(p_tr), prep_starts(p_te)
    if verbose:
        print(f"학습 {season} {p_tr.game_id.nunique():,}경기(D={D} 전) · 주루 {sorted(pr.season.astype(str).unique())} "
              f"{pr.game_id.nunique():,}경기 · 타자 {len(out['bat']):,}명 · 리그 {out['n_lg']:,}타석 · "
              f"학습 선발 {len(out['st_tr']):,}등판")
        print(f"평가 {season} {p_te.game_id.nunique():,}경기(D 이후) · 평가 선발 {len(out['st_te']):,}등판")
    return out


def batter_inputs(prep, codes, raw_names, k_run=B.RUN_K):
    """코드별 확률벡터(실측 · 수축 · 리그)와 AdvParams(엔진 설정 · 실책포함). 학습에 없는 선수는 리그 평균."""
    bat, gr, lg = prep["bat"], prep["gr"], prep["lg"]
    rows, _ = B.build_params([raw_names.get(c, "?") for c in codes], prep["opps"], k=k_run, codes=codes)
    gv = [float(gr.loc[c, "gidp"]) if c in gr.index else prep["lam"] for c in codes]
    fv = [float(gr.loc[c, "fc"]) if c in gr.index else AdvParams().fc for c in codes]
    p_eng = B.to_advparams(rows, gidp_values=gv, fc_values=fv, league=prep["fc_eng"])
    p_real = B.to_advparams(rows, gidp_values=gv, fc_values=fv, league=prep["fc_real"])
    inp = {"실측": {}, "수축": {}, "리그": {}, "pa": {}, "name": {},
           "엔진": dict(zip(codes, p_eng)), "실책포함": dict(zip(codes, p_real))}
    for c in codes:
        v, n = None, 0
        if c in bat.index:
            r = bat.loc[c]
            try:
                v, n = rates_from_counts(int(r.BB) + int(_need_col(r, '분석볼넷')),       # 12-05 사용자 답 ⑭ — 분석 볼넷(2-0 · 3-0 · 3-1 고의4구)은 볼넷으로
                                     int(r.SO), int(r.GO), int(r.FO), int(r.H1), int(r.H2),
                                         int(r.H3), int(r.HR), H1i=int(r.H1i), K1B=int(r.K1B), FOi=int(r.FOi),
                                         HBP=int(r.HBP), IBB=int(r.IBB) - int(_need_col(r, '분석볼넷')), CI=int(r.CI), excl=excl_from_row(r))
            except ValueError:            # 자유 타격 타석 0(희생 시도 · 고의4구만 — 시즌 초반) → 아래에서 리그 평균
                v, n = None, 0
            inp["name"][c] = str(r["name"])
        else:
            inp["name"][c] = raw_names.get(c, c)
        if v is None or n <= 0:
            v, n = dict(lg), 0
        inp["실측"][c], inp["pa"][c] = v, int(n)
        inp["수축"][c] = shrink_vector(v, n, lg, prep["k_bat"]) if n else dict(lg)
        inp["리그"][c] = dict(lg)
    return inp


# ------------------------------------------------------------ 타순 엔진
def _stream(prep, which, team):
    p = prep[which]
    gids = set(p.loc[p.bat_team == team, "game_id"])
    return LA.pa_stream(p[p.game_id.isin(gids)], team)


def lineup_backtest(prep, team, max_pa=18):
    """한 팀 — 평가 기간 실제 타순별 실제 R/G vs 기대득점.
    반환 dict(타순=표, t=평가 타석표, inp=입력, 전반기=전반기 실제 R/G, 학습경기, 평가경기)."""
    t = _stream(prep, "p_te", team)
    a = LA.aggregate(t)
    codes = sorted({c for lu in a.타순 for c in lu})
    raw = t.groupby("batter_code").batter_name.agg(lambda s: s.value_counts().index[0]).to_dict()
    inp = batter_inputs(prep, codes, raw)
    for lab, vk, pk in VARIANTS:
        vals = []
        for lu in a.타순:
            ev = IdEvaluator([inp[vk][c] for c in lu], [inp[pk][c] for c in lu], max_pa=max_pa, OR=prep["OR"])
            vals.append(float(ev.expected_runs(tuple(range(9)))))
        a[lab] = np.round(vals, 4)
    a["학습없는선수"] = [sum(inp["pa"][c] == 0 for c in lu) for lu in a.타순]
    a["타순이름"] = [" ".join(inp["name"][c] for c in lu) for lu in a.타순]
    t0 = _stream(prep, "p_tr", team)
    first = float(t0.득점.sum() / t0.아웃.sum() * 27) if t0.아웃.sum() else np.nan
    return dict(타순=a, t=t, inp=inp, 전반기=first, 학습경기=int(t0.game_id.nunique()),
                평가경기=int(t.game_id.nunique()))


def team_row(team, res):
    a = res["타순"]
    w = a.아웃.astype(float)
    r = {"팀": team, "학습경기": res["학습경기"], "평가경기": res["평가경기"], "평가아웃": int(w.sum()),
         "실제R/G": round(float(a.득점.sum() / w.sum() * 27), 3), "전반기실제R/G": round(res["전반기"], 3)}
    for lab, _, _ in VARIANTS:
        r[lab] = round(float((a[lab] * w).sum() / w.sum()), 3)
    return r


def team_compare(tt, actual="실제R/G", preds=("전반기실제R/G",) + tuple(v[0] for v in VARIANTS)):
    """팀 수준 — 예측마다 평균 차이(편향) · MAE · RMSE · 상관 · 편향 뺀 RMSE(순서·폭만)."""
    a = tt[actual].to_numpy(float)
    rows = []
    for c in preds:
        x = tt[c].to_numpy(float)
        e = a - x
        rows.append({"예측": c, "편향(실제−예측)": round(float(e.mean()), 3),
                     "MAE": round(float(np.abs(e).mean()), 3), "RMSE": round(float(np.sqrt((e ** 2).mean())), 3),
                     "편향뺀RMSE": round(float(np.sqrt(((e - e.mean()) ** 2).mean())), 3),
                     "상관": round(float(np.corrcoef(a, x)[0, 1]), 3) if np.std(x) > 0 else np.nan})
    return pd.DataFrame(rows)


def lineup_compare(a, min_outs=27, preds=tuple(v[0] for v in VARIANTS)):
    """타순 수준 (모든 팀 합침) — 아웃 min_outs 이상 쓴 타순만, 아웃 가중 상관. 팀 평균을 뺀 '팀 안' 상관도."""
    q = a[a.아웃 >= min_outs].copy()
    w = q.아웃.to_numpy(float)

    def wcorr(x, y):
        mx, my = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
        return float((w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum()))

    rows = []
    y = q["실제R/G"].to_numpy(float)
    yd = y - q.groupby("팀")["실제R/G"].transform(lambda s: np.average(s, weights=q.loc[s.index, "아웃"])).to_numpy(float)
    for c in preds:
        x = q[c].to_numpy(float)
        xd = x - q.groupby("팀")[c].transform(lambda s: np.average(s, weights=q.loc[s.index, "아웃"])).to_numpy(float)
        rows.append({"예측": c, "타순수": len(q), "상관(전체)": round(wcorr(x, y), 3),
                     "상관(팀 안)": round(wcorr(xd, yd), 3) if np.abs(xd).sum() > 0 else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 상대 선발 매치업
def _pvec(pa_mu, mask, lg, k):
    g = pa_mu[mask]
    v, n = M._vec(g["outcome"].value_counts().to_dict())
    if v is None or n <= 0:
        return dict(lg), 0
    return shrink_vector(v, n, lg, k), int(n)


def _share(st, mask, fallback):
    g = st[mask]
    if not len(g):
        return fallback, 0
    return M.starter_share(None, starts=g), len(g)


def matchup_backtest(prep, team, res, max_pa=18, min_pa_pit=50, pit_q=None):
    """한 팀 — 평가 경기마다 선발 타순 · 상대 선발로 기대득점. 반환 경기표.
    상대 선발 벡터는 학습 기간 그 투수(코드 · 팀)의 타석으로 만듭니다. 벡터를 쓸지는
    pit_q(학습 기간 `_1_qualify.pitchers(p_tr, m).set_index("code")` — 규정이닝 완화)가 있으면 그 표의 '규정',
    없으면 학습 타석 min_pa_pit 이상. 못 넘으면 벡터 없음(리그 평균 = 보정 없음).
    선발 몫은 그 투수의 학습 등판으로(없으면 그 팀 선발 전체), 불펜은 그 팀 구원 투수 전체(그 선발 제외)."""
    t, inp = res["t"], res["inp"]
    pa_mu, lg, kp, st_tr, st_te, OR = (prep["pa_mu"], prep["lg"], prep["k_pit"], prep["st_tr"],
                                       prep["st_te"], prep["OR"])
    lg_share, _ = _share(st_tr, st_tr.code != "", np.ones(9))
    team_cache = {}
    rows = []
    for gid, g in t.groupby("game_id", sort=False):
        outs = int(g.아웃.sum())
        opp = g.field_team.iloc[0]
        s = st_te[(st_te.game_id == gid) & (st_te.team == opp)]
        if outs <= 0 or not len(s):
            continue
        lu = g.타순.iloc[0]
        sc, slab = s.code.iloc[0], s.label.iloc[0]
        rates = [inp["수축"][c] for c in lu]
        params = [inp["실책포함"][c] for c in lu]
        base = float(IdEvaluator(rates, params, max_pa=max_pa, OR=OR).expected_runs(tuple(range(9))))
        if opp not in team_cache:
            tv, _ = _pvec(pa_mu, (pa_mu.field_team == opp) & (pa_mu.pitcher_role == "선발"), lg, kp)
            team_cache[opp] = (tv, _share(st_tr, st_tr.team == opp, lg_share)[0])
        tv, team_share = team_cache[opp]
        m_sp = (pa_mu._rpc == sc) & (pa_mu.field_team == opp)          # 12-02 사용자 — 상대 선발 벡터는 기록 투수(규칙 9.16⒣ — 새 길과 같게)
        n_sp = int(m_sp.sum())
        has = bool(pit_q["규정"].get(sc, False)) if pit_q is not None else n_sp >= min_pa_pit
        sv = _pvec(pa_mu, m_sp, lg, kp)[0] if has else dict(lg)
        bv, _ = _pvec(pa_mu, (pa_mu.field_team == opp) & (pa_mu.pitcher_role == "구원") & (pa_mu._rpc != sc), lg, kp)      # 구원 여부는 던진 투수 흐름 그대로, 그 선발 몫(기록 투수)만 뺌
        sh, n_st = _share(st_tr, (st_tr.code == sc) & (st_tr.team == opp), team_share)
        r = {"팀": team, "game_id": gid, "날짜": g.game_date.iloc[0], "상대": opp, "상대선발": slab,
             "선발학습타석": n_sp, "선발학습등판": n_st, "선발벡터": has,
             **({"선발학습아웃": int(pit_q["아웃"].get(sc, 0))} if pit_q is not None else {}), "아웃": outs, "득점": int(g.득점.sum()),
             "실제R/G": float(g.득점.sum() / outs * 27), "투수미반영": base}
        for lab, svec, shr, meth in (("상대팀선발진", tv, team_share, "log5"), ("상대선발_log5", sv, sh, "log5"),
                                     ("상대선발_linear", sv, sh, "linear")):
            per = M.build_game_rates(rates, svec, bv, lg, shr, method=meth, alpha=0.5)
            r[lab] = float(MatchupIdEvaluator(per, params, max_pa=max_pa, OR=OR).expected_runs(tuple(range(9))))
        r["선발타순"] = " ".join(inp["name"][c] for c in lu)
        rows.append(r)
    return pd.DataFrame(rows)


def _w(x, w):
    return float((np.asarray(x, float) * w).sum() / w.sum())


def compare_games(gm, base="투수미반영", models=MODELS):
    """경기별 예측 비교 (아웃 가중).
    MSE 개선 = MSE(투수 미반영) − MSE(모델) (+ 면 모델이 실제에 더 가까움), SE 는 경기 단위.
    기울기 = (실제 − 투수 미반영) 을 (모델 − 투수 미반영) 에 회귀 — 1 이면 보정 폭이 맞음, 0 이면 보정이 정보 없음,
    1 보다 크면 보정이 모자람. 보정량SD = 모델이 투수 미반영에서 경기마다 움직인 폭."""
    w = gm.아웃.to_numpy(float)
    a = gm["실제R/G"].to_numpy(float)
    b = gm[base].to_numpy(float)
    rows = []
    for m in (base,) + tuple(models):
        x = gm[m].to_numpy(float)
        r = {"모델": m, "평균 예측": round(_w(x, w), 3), "평균 실제": round(_w(a, w), 3),
             "RMSE": round(float(np.sqrt(_w((a - x) ** 2, w))), 3)}
        if m != base:
            d = (a - b) ** 2 - (a - x) ** 2
            md = _w(d, w)
            r["MSE 개선"] = round(md, 4)
            r["SE"] = round(float(np.sqrt((w ** 2 * (d - md) ** 2).sum()) / w.sum()), 4)
            adj, res = x - b, a - b
            sxx = float((w * adj ** 2).sum())
            if sxx > 0:
                beta = float((w * adj * res).sum() / sxx)
                e = res - beta * adj
                r["기울기"] = round(beta, 3)
                r["기울기SE"] = round(float(np.sqrt((w ** 2 * adj ** 2 * e ** 2).sum()) / sxx), 3)
            r["보정량SD"] = round(float(np.sqrt(_w((adj - _w(adj, w)) ** 2, w))), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def by_starter(gm, min_games=3, base="투수미반영", model="상대선발_log5"):
    """상대 선발별 — 그 선발을 만난 경기의 평균 보정량(모델 − 투수 미반영) vs 평균 실제 잔차(실제 − 투수 미반영)."""
    g = gm.assign(보정=gm[model] - gm[base], 잔차=gm["실제R/G"] - gm[base])
    rows = []
    for (opp, lab), x in g.groupby(["상대", "상대선발"]):
        if len(x) < min_games:
            continue
        w = x.아웃.to_numpy(float)
        rows.append({"상대": opp, "상대선발": lab, "경기": len(x), "선발학습타석": int(x.선발학습타석.iloc[0]),
                     "보정(예측)": round(_w(x.보정, w), 3), "잔차(실제)": round(_w(x.잔차, w), 3),
                     "실제R/G": round(_w(x["실제R/G"], w), 3), "예측R/G": round(_w(x[model], w), 3)})
    return pd.DataFrame(rows).sort_values("보정(예측)").reset_index(drop=True) if rows else pd.DataFrame()


def lineup_noise(a, min_outs=27, col="수축·실책포함"):
    """팀 안 타순 사이 예측 차이 vs 실제 R/27 의 흩어짐 (아웃 가중 SD, 팀 평균을 뺀 값).
    예측이 완벽해도 '팀 안' 상관은 대략 예측 SD / 실제 SD 를 넘기 어렵습니다 — 실제 쪽은 타순 하나당
    아웃이 적어 우연이 대부분이기 때문입니다."""
    q = a[a.아웃 >= min_outs]
    num_p = num_a = den = 0.0
    for _, g in q.groupby("팀"):
        w = g.아웃.to_numpy(float)
        for c, acc in ((col, "p"), ("실제R/G", "a")):
            x = g[c].to_numpy(float)
            v = float((w * (x - (w * x).sum() / w.sum()) ** 2).sum())
            if acc == "p":
                num_p += v
            else:
                num_a += v
        den += float(w.sum())
    sp, sa = np.sqrt(num_p / den), np.sqrt(num_a / den)
    return {"타순수": int(len(q)), "평균아웃": round(float(q.아웃.mean()), 3),
            "팀 안 예측 SD": round(float(sp), 3), "팀 안 실제 SD": round(float(sa), 3),
            "완벽해도 기대 상관": round(float(sp / sa), 3) if sa > 0 else np.nan,
            "아웃 비중": round(float(q.아웃.sum() / a.아웃.sum()), 3)}

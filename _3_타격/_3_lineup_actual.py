"""
실제 타순별 득점 vs 마르코프 기대득점 — 모델 검증
=================================================

경기 안에서 매 타석의 **현재 타순**(9개 타순 자리에 마지막으로 선 선수 9명)을 추적해,
그 타순이 유효한 동안 난 득점과 아웃을 그 타순에 쌓습니다. 대타·교체로 9명 중
하나라도 바뀌면 그 타석부터는 새 타순입니다.

    실제 R/G   = 득점 / 아웃 × 27          (이닝 도중 교체도 정확히 나뉨)
    마르코프   = IdEvaluator(그 9명·그 순서).expected_runs  (9이닝, 1번부터)

세 기대득점을 냅니다.
    실측       본인 기록 그대로 — 타순 엔진 설정 (실책·전원세이프 야수선택 = 타자 아웃 간주, A9·A11)
    리그대체   분석타석 < min_pa_sub 인 선수는 리그 평균 벡터 (대타·백업의 잡음 제거)
    실책포함   실책 출루·전원세이프 야수선택을 **실측 비율대로** 넣은 것
               (`measure_fcroe(errors_as_outs=False)`). 실제 득점에는 상대 실책이 들어
               있으므로 실제와 맞춰 볼 값은 이것이고, '실측 − 실책포함' 이 실책이 벌어 준 점수.

득점 귀속: 타석 시작 점수와 **그 경기의 다음 타석**(상대 타석 포함) 시작 점수의 차.
타석 결과 밖에서 난 점수(폭투·보크)도 그 타석의 타순 몫입니다. 아웃 귀속: 같은
반이닝 다음 타석의 아웃 − 이 타석의 아웃, 반이닝 마지막 타석은 3 − 아웃
(끝내기로 끝난 반이닝은 결과가 만든 아웃만).

마르코프 쪽 주의: `expected_runs` 는 9이닝을 1번 타자부터 시작하는 값입니다.
실제 이닝은 아무 타순 자리에서나 시작하지만 여러 이닝을 합치면 평균이 맞습니다.
타순 하나가 유효한 아웃 수가 적으면(1~2경기) 실제 R/G 의 잡음이 커서 비교는
아웃 수로 가중해 보십시오.

사용 (타순 노트북 _4_offense_lineup 에서 2부가 만든 opps·LEAGUE_FCROE·OR 로):
    import _3_lineup_actual as LA, _3_baserun_actual as B
    real = {k: v for k, v in B.measure_fcroe(_pr, errors_as_outs=False, verbose=False).items()
            if k not in ("gidp", "fc")}
    res = LA.run_all(_p, opps, LEAGUE_FCROE, OR, league_real=real, team=MY_TEAM,
                     max_pa=MAX_PA, base_dir=_paths.OUT)
    res["타순"]  타순별 표   res["요약"] dict   res["보정"] 기대득점 구간별 실제   res["타석"] 타석별 귀속표
"""

import os
import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _1_naver_batters as NB
import _3_baserun_actual as B
if NB.IBB_AS_BB != B.IBB_AS_BB:          # 12-05 리뷰 — 분석 볼넷 카운트 사본이 엔진 사본(`_3_baserun_actual` — `_4_season_run` 이 엔진과 대조)과 같은지
    raise ImportError(f"_1_naver_batters.IBB_AS_BB {NB.IBB_AS_BB} ≠ _3_baserun_actual.IBB_AS_BB {B.IBB_AS_BB}")
import _3_kbo_offense as O
import _3_walkoff as WO          # 12-05 사용자 답 ⑩
def _need_col(r, c):
    """12-05 리뷰 — 옛 타자 표(분석볼넷 칸 없음)를 조용히 0 으로 읽지 않게 멈춤."""
    if c not in r.index:
        raise KeyError(f"타자 표에 '{c}' 칸이 없습니다 — 12-05 뒤의 `_1_naver_batters.build` 로 다시 만드세요")
    return r[c]


from _3_engine import IdEvaluator, AdvParams, rates_from_counts, excl_from_row
from _3_state_value import gidp_rates, _rates as _sv_rates, _cols as _sv_cols

OUTS_OF = {"OUT": 1, "SO": 1, "SF": 1, "SH": 1, "GIDP": 2, "TP": 3}


# ------------------------------------------------------------ 타석 귀속
def pa_stream(p, team):
    """팀의 타석 하나 = 한 행. 그 타석에 귀속되는 득점·아웃과 현재 타순(코드 9개)."""
    pa = O.pa_table(p, verbose=False)
    pa["inn"] = pd.to_numeric(pa["inning"], errors="coerce")
    pa["ord"] = pa["half"].map({"T": 0, "B": 1})
    pa = pa.sort_values(["game_id", "inn", "ord", "pa_no"]).reset_index(drop=True)
    for c in ("home_score", "away_score", "final_home_score", "final_away_score", "outs"):
        pa[c] = pd.to_numeric(pa[c], errors="coerce")

    home = pa.bat_team == pa.home_team
    our = np.where(home, pa.home_score, pa.away_score)
    g = pa.groupby("game_id", sort=False)
    nh, na = g.home_score.shift(-1), g.away_score.shift(-1)
    last_game = nh.isna()
    end_our = np.where(home, nh, na)
    end_our = np.where(last_game, np.where(home, pa.final_home_score, pa.final_away_score), end_our)
    pa["득점"] = np.clip(end_our - our, 0, None).astype(int)

    same_half = ((pa.game_id == pa.game_id.shift(-1)) & (pa.inn == pa.inn.shift(-1))
                 & (pa.ord == pa.ord.shift(-1)))
    nxt_outs = pa.outs.shift(-1)
    outs_rec = np.where(same_half, nxt_outs - pa.outs, 3 - pa.outs)
    # 끝내기: 경기 마지막 타석이 홈팀 공격이고 홈팀이 이겼으면 반이닝이 3아웃 전에 끝남
    _wt = WO.walkoff_pas(p.reset_index(drop=True))                       # 12-05 사용자 답 ⑩ — 끝내기 판정은 `_3_walkoff` 한 함수(비 · 콜드로 끝난 말 공격은 끝내기 아님)
    walkoff = (np.asarray(WO.mask(pa, _wt), dtype=bool) | (last_game & pa.game_id.astype(str).isin(set(_wt.attrs.get("타석 아닌 끝내기", []))).to_numpy())) & last_game
    if len(_wt) and team in set(pa.bat_team) and not np.asarray(walkoff).any() and pa.game_id.isin(set(_wt.game_id.astype(str))).any():
        raise ValueError("pa_stream: 끝내기를 타석 줄에 하나도 못 맞춤(game_id · pa_no 꼴 확인)")
    outs_rec = np.where(walkoff, pa.evt.map(OUTS_OF).fillna(0), outs_rec)
    pa["아웃"] = np.clip(outs_rec, 0, 3).astype(int)

    t = pa[pa.bat_team == team].copy()
    t["slot"] = pd.to_numeric(t.bat_order, errors="coerce")
    t = t[t.slot.notna()].copy()
    t["slot"] = t.slot.astype(int)
    t["batter_code"] = _nc.code_str(t.batter_code).values

    lus = []
    for _, gg in t.groupby("game_id", sort=False):
        cur = {}
        for s, c in zip(gg.slot, gg.batter_code):      # 자리별 첫 타자 = 선발
            cur.setdefault(s, c)
        for s, c in zip(gg.slot, gg.batter_code):
            cur[s] = c
            lus.append(tuple(cur.get(k) for k in range(1, 10)))
    t["타순"] = lus
    t = t[[all(x is not None for x in lu) for lu in t.타순]]
    return t


def aggregate(t):
    """타순별 실제 득점·아웃·타석·경기."""
    a = (t.groupby("타순")
           .agg(경기=("game_id", "nunique"), 타석=("pa_no", "size"),
                아웃=("아웃", "sum"), 득점=("득점", "sum"),
                첫경기=("game_date", "min"), 끝경기=("game_date", "max"))
           .reset_index())
    a["이닝"] = [f"{int(o) // 3}.{int(o) % 3}" for o in a.아웃]      # 11-25 사용자 — 이닝 표기(N이닝 1아웃 = N.1 · 2아웃 = N.2). 예전 (아웃 / 3).round(1) 은 6⅓ 이 6.3
    a["실제R/G"] = (a.득점 / a.아웃.replace(0, np.nan) * 27).round(4)
    return a.sort_values("아웃", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------ 선수 재료
def player_inputs(p, t, opps, league_fcroe, team, min_pa_sub=50, k_run=B.RUN_K):
    """코드별 확률벡터(실측·리그대체)·AdvParams·표시이름. 반환 dict."""
    bat = NB.build(p, min_pa=1)
    lg_vec = _sv_rates(bat[_sv_cols(bat)].sum())
    bt = bat[bat.team == team].drop_duplicates("code").copy()
    bt["code"] = _nc.code_str(bt["code"]).values
    # 병살 · 야수선택 수축 목표 = 리그 전체(10-12 시험 — 팀 목표보다 잘 맞힘). 리그 표로 내고 우리 팀만 고름.
    _ga = bat.copy()
    _ga["code"] = _nc.code_str(_ga["code"]).values
    gr, lam = gidp_rates(_ga)
    gr = gr[gr.team == team].drop_duplicates("code").set_index("code")
    bt = bt.set_index("code")

    codes = sorted({c for lu in t.타순 for c in lu})
    raw = t.groupby("batter_code").batter_name.agg(lambda s: s.value_counts().index[0])
    rows, _ = B.build_params([raw.get(c, "?") for c in codes], opps, k=k_run, codes=codes)
    gv = [float(gr.loc[c, "gidp"]) if c in gr.index else float(lam) for c in codes]
    fv = [float(gr.loc[c, "fc"]) if c in gr.index else AdvParams().fc for c in codes]
    ps = B.to_advparams(rows, gidp_values=gv, fc_values=fv, league=league_fcroe)

    vec, vec_sub, pa_n, name = {}, {}, {}, {}
    for c, pr in zip(codes, ps):
        if c in bt.index:
            r = bt.loc[c]
            v, n = rates_from_counts(int(r.BB) + int(_need_col(r, '분석볼넷')),       # 12-05 사용자 답 ⑭ — 분석 볼넷(2-0 · 3-0 · 3-1 고의4구)은 볼넷으로
                                     int(r.SO), int(r.GO), int(r.FO), int(r.H1), int(r.H2),
                                     int(r.H3), int(r.HR), H1i=int(r.H1i), K1B=int(r.K1B),
                                     FOi=int(r.FOi), HBP=int(r.HBP), IBB=int(r.IBB) - int(_need_col(r, '분석볼넷')), CI=int(r.CI),
                                     excl=excl_from_row(r))
            name[c] = str(r["name"])
        else:
            v, n = None, 0
            name[c] = raw.get(c, c)
        if v is None or n <= 0:
            v, n = dict(lg_vec), 0
        vec[c], pa_n[c] = v, int(n)
        vec_sub[c] = dict(lg_vec) if n < min_pa_sub else v
    return {"vec": vec, "vec_sub": vec_sub, "pa": pa_n, "name": name,
            "params": dict(zip(codes, ps)), "lg_vec": lg_vec, "lam_gidp": lam}


# ------------------------------------------------------------ 마르코프
def expected(lineups, inp, OR, max_pa=18, which="vec"):
    """타순(코드 9개)별 9이닝 기대득점."""
    out = []
    for lu in lineups:
        rates = [inp[which][c] for c in lu]
        params = [inp["params"][c] for c in lu]
        ev = IdEvaluator(rates, params, max_pa=max_pa, OR=OR)
        out.append(float(ev.expected_runs(tuple(range(9)))))
    return out


MARKOV_COLS = ("마르코프_실측", "마르코프_리그대체", "마르코프_실책포함")


def calibration(a, col="마르코프_실책포함", bins=5):
    """기대득점 구간별 보정 표 — 타순을 기대득점 순으로 아웃 가중 5등분해 실제 평균과 비교."""
    q = a.sort_values(col).copy()
    cw = q.아웃.cumsum() / q.아웃.sum()
    q["구간"] = np.minimum((cw * bins).astype(int) + 1, bins)
    # 경계 타순이 두 구간에 걸치지 않게 누적 비율의 상한으로 자릅니다
    rows = []
    for b, g in q.groupby("구간"):
        w = g.아웃.sum()
        rows.append({"구간": int(b), "타순수": len(g), "아웃": int(w),
                     "기대범위": f"{g[col].min():.3f}~{g[col].max():.3f}",
                     "기대평균": round(float((g[col] * g.아웃).sum() / w), 3),
                     "실제평균": round(float(g.득점.sum() / w * 27), 3)})
    t = pd.DataFrame(rows)
    t["차이"] = (t.실제평균 - t.기대평균).round(3)
    return t


def summarize(a, min_outs=54):
    """아웃 가중 비교 요약. min_outs 이상 쓰인 타순으로 상관을 냅니다."""
    w = a.아웃.astype(float)
    res = {"타순수": int(len(a)), "총아웃": int(a.아웃.sum()), "총득점": int(a.득점.sum()),
           "실제R/G": round(float(a.득점.sum() / a.아웃.sum() * 27), 4)}
    for col in [c for c in MARKOV_COLS if c in a.columns]:
        res[f"{col}_가중평균"] = round(float((a[col] * w).sum() / w.sum()), 4)
        res[f"{col}_기대득점합"] = round(float((a[col] * w / 27).sum()), 3)
        q = a[a.아웃 >= min_outs]
        if len(q) >= 3:
            res[f"{col}_상관(아웃≥{min_outs})"] = round(float(np.corrcoef(q["실제R/G"], q[col])[0, 1]), 3)
            res[f"{col}_RMSE(아웃≥{min_outs})"] = round(float(np.sqrt(((q["실제R/G"] - q[col]) ** 2).mean())), 3)
    res[f"타순수(아웃≥{min_outs})"] = int((a.아웃 >= min_outs).sum())
    return res


def run_all(p, opps, league_fcroe, OR, league_real=None, team="LG", max_pa=18,
            min_pa_sub=50, min_outs=54, bins=5, base_dir=".", season="", verbose=True):
    t = pa_stream(p, team)
    a = aggregate(t)
    inp = player_inputs(p, t, opps, league_fcroe, team, min_pa_sub=min_pa_sub)
    a["마르코프_실측"] = np.round(expected(a.타순, inp, OR, max_pa, "vec"), 4)
    a["마르코프_리그대체"] = np.round(expected(a.타순, inp, OR, max_pa, "vec_sub"), 4)
    inp_real = None
    if league_real is not None:
        inp_real = player_inputs(p, t, opps, league_real, team, min_pa_sub=min_pa_sub)
        a["마르코프_실책포함"] = np.round(expected(a.타순, inp_real, OR, max_pa, "vec"), 4)
    for col in [c for c in MARKOV_COLS if c in a.columns]:
        a["차이" + col[4:]] = (a["실제R/G"] - a[col]).round(4)
    a["소표본선수"] = [sum(inp["pa"][c] < min_pa_sub for c in lu) for lu in a.타순]
    a["타순이름"] = [" ".join(inp["name"][c] for c in lu) for lu in a.타순]
    res = summarize(a, min_outs=min_outs)
    cal_col = "마르코프_실책포함" if "마르코프_실책포함" in a.columns else "마르코프_실측"
    cal = calibration(a, col=cal_col, bins=bins)

    os.makedirs(base_dir, exist_ok=True)
    suf = f"_{season}" if season else ""
    mk = [c for c in MARKOV_COLS if c in a.columns]
    cols = (["타순이름", "경기", "타석", "이닝", "아웃", "득점", "실제R/G"] + mk
            + ["차이" + c[4:] for c in mk] + ["소표본선수", "첫경기", "끝경기"])
    a[cols].to_csv(os.path.join(base_dir, f"타순검증_{team}{suf}.csv"),
                   index=False, encoding="utf-8-sig")
    cal.to_csv(os.path.join(base_dir, f"타순검증_보정_{team}{suf}.csv"),
               index=False, encoding="utf-8-sig")
    if verbose:
        print(f"{team} 타석 {len(t):,} · 실제 타순 {len(a)}개 (아웃 {min_outs} 이상 {res[f'타순수(아웃≥{min_outs})']}개) · "
              f"선수 {len(inp['vec'])}명 (분석타석 {min_pa_sub} 미만 {sum(v < min_pa_sub for v in inp['pa'].values())}명)")
        line = f"  실제 {res['실제R/G']:.3f} R/G  vs  마르코프(아웃 가중) 실측 {res['마르코프_실측_가중평균']:.4f} · " \
               f"리그대체 {res['마르코프_리그대체_가중평균']:.4f}"
        if "마르코프_실책포함_가중평균" in res:
            line += f" · 실책포함 {res['마르코프_실책포함_가중평균']:.4f}"
        print(line + f"  →  타순검증_{team}{suf}.csv · 타순검증_보정_{team}{suf}.csv")
    return {"타순": a, "요약": res, "보정": cal, "타석": t, "입력": inp, "입력_실책포함": inp_real}

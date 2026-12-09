"""
지난 포스트시즌 다시 굴리기 — 2026 예측과 같은 방식으로 경기마다 (11번 9부 (3), 10-12 사용자 정의)
====================================================================================================
2026 포스트시즌 예측(11번 5부)과 **같은 재료 · 같은 방식**으로 2024 · 25 포스트시즌 경기를 하나씩 굴려, 경기마다
'경기 전에 예상한 라인업' 의 예상 득점과 '실제 라인업' 의 예상 득점, 그리고 실제 득점을 나란히 봅니다.

재료 — 그해 정규시즌 기록만(주루 · 실책 비율만 그 시즌까지). 선발은 그 경기에 실제로 나온 양 팀 선발.
라인업(양 팀 같은 종류)
    실제          그 경기 실제 선발 라인업
    시즌최다      그 시리즈 엔트리 선수 안에서 정규시즌 '자리별 최다'(11번 5부 '시즌' 과 같은 규칙)
    최근{N}       같은 규칙을 그 팀의 정규시즌 마지막 N경기에만(11번 5부 '최근 N경기' 와 같은 규칙)
    최적9         (best9=True) 엔트리 타자 중 수비 자리를 맞춘 최적 9명 · 타순 — 그 경기 상대 선발 · 불펜에 맞춤(`_4_ps_best9`, 10-13)
홈 이점 — 홈 · 원정 공격의 결과 비율 배율(`PS.home_factors`), 잰 시즌을 바꿔 가며(사용자: 2024 = 2024, 2025 = 2024 · 25 와 2025)
         + '없음'. 정규시즌 타석으로 잰 값이라 포스트시즌 결과는 섞이지 않음.
투수 운용
    예측 운용     실제 선발이 시즌 평균 잡은 아웃 × ratio 에서 내려가고, 그 뒤 엔트리 불펜을 점수 상태로 — 2026 예측과 같음
    실제 운용     그 경기에서 실제로 던진 투수를 실제 교체 시점 그대로 — 경기가 끝나야 아는 정보라 예측이 아니라 진단
한 경기의 모든 조합은 같은 seed(경기 표 색인)로 굴려 조합끼리 짝 비교가 됩니다.
"""

import time

import numpy as np
import pandas as pd

import _4_postseason as PS
import _4_ps_best9 as B9


def usage_offense(S, lineup, bat_team, fld_team, usage, w_team=1.0, w_h2h=1.0, cache=None, hf=None, park=None):
    """실제 투수 · 실제 교체 시점 — `PS.ps_offense_usage`(10-13 부터 hf · 구장 · 좌우를 그쪽에서 받음)."""
    return PS.ps_offense_usage(S, lineup, bat_team, fld_team, usage, w_team, w_h2h, cache=cache, hf=hf, park=park)


def replay(S, G, p_post, hfs, raw_dir="raw", ratio=1.0, w_team=1.0, w_h2h=1.0, n_sims=5000, mix=None, pen=None,
           games=PS.PS_SP_GAMES, n_sp=4, min_recent=PS.PS_SP_MIN_RECENT, recent_n=PS.RECENT_N, extra_max=15, verbose=True,
           best9=False, b9_top_a=10, b9_top_b=3, b9_cache=None, b9_tag=None, kinds=None, usages=None):
    """한 시즌 포스트시즌 경기마다 — 라인업 3(실제 · 시즌최다 · 최근N) × 홈 이점(hfs = {이름: {"홈": 배율, "원정": 배율} 또는 None})
    × 투수 운용 2. 반환 한 줄 = (경기, 팀, 라인업, 홈이점, 투수운용): 예상득점 · 예상실점 · 승률 · 실제득점 · 실제실점 · 분포(득점 0, 1, … 횟수).
    best9=True 면 라인업 '최적9'(엔트리 최적 9명 · 타순, 그 경기 상대 선발에 맞춤)를 더하고, 그 줄에 엔진 R/G · 자리 · 시험을 붙임.
    b9_cache = {(시즌, 라운드, 팀, 상대 선발, 교체 아웃, b9_tag): best9 결과} — 넘기면 같은 조건은 다시 고르지 않음(경기마다 저장 · 이어하기용).
    b9_tag   = 최적9 를 고른 재료 · 설정의 지문(수축 · 좌우 · 구장 · 배율 · 불펜 …) — 설정이 바뀌면 예전에 고른 9명을 다시 쓰지 않게(10-14).
    kinds    = 굴릴 라인업 종류만 고름(예: ("실제",)) — None 이면 전부. usages = 굴릴 투수 운용만(예: ("예측 운용",)) — None 이면 둘 다."""
    use = PS.ps_usage(p_post, list(G["game_id"]))
    E = PS.ps_entries(raw_dir, list(G["game_id"]))
    rec_lab = f"최근{recent_n}"
    rows, t0 = [], time.time()
    for rd, G_r, S_r, common in PS.ps_rounds(S, G, raw_dir=raw_dir, mode="엔트리", games=games, n_sp=n_sp, min_recent=min_recent):
        teams = sorted(set(G_r["home"]) | set(G_r["away"]))
        x = E[E["game_id"].isin(set(G_r["game_id"]))]
        ent = {tm: set(x.loc[x["팀"] == tm, "code"]) for tm in teams}
        recent = {}
        for tm in teams:
            ids = set(PS.recent_games(S["p"], tm, recent_n))
            recent[tm] = PS.ps_common_lineup(S["p"][S["p"]["game_id"].isin(ids)], tm, ent[tm])[0]
        if best9:
            pri = {tm: B9.positions(raw_dir, tm, S["season"], recent_n) for tm in teams}
            cand = {tm: B9.candidates(S, tm, ent[tm]) for tm in teams}
        for i, g in G_r.iterrows():
            lus = {"실제": (list(g.home_lu), list(g.away_lu)),
                   "시즌최다": (list(common[g.home]), list(common[g.away])),
                   rec_lab: (list(recent[g.home]), list(recent[g.away]))}
            eh, ea = PS.exit_outs(S_r, g.home_sp, g.home, ratio)[0], PS.exit_outs(S_r, g.away_sp, g.away, ratio)[0]
            b9 = {}
            if best9:
                for tm, opp, sp, ex in ((g.home, g.away, g.away_sp, ea), (g.away, g.home, g.home_sp, eh)):
                    key = (str(S["season"]), rd, tm, sp, int(ex)) + ((b9_tag,) if b9_tag is not None else ())
                    if b9_cache is not None and key in b9_cache:
                        b9[tm] = b9_cache[key]
                    else:
                        b9[tm] = B9.best9(S_r, cand[tm], pri[tm], tm, opp, sp, ex, w_team, w_h2h, mix=mix,
                                          top_a=b9_top_a, top_b=b9_top_b, verbose=verbose, park=g.get("stadium"))
                        if b9_cache is not None:
                            b9_cache[key] = b9[tm]
                lus["최적9"] = (list(b9[g.home]["lineup"]), list(b9[g.away]["lineup"]))
            if kinds is not None:
                lus = {k: v for k, v in lus.items() if k in set(kinds)}
            caches = {}
            for src, (lh, la) in lus.items():
                ch, ca = caches.setdefault((g.home, tuple(lh)), {}), caches.setdefault((g.away, tuple(la)), {})
                for hl, hf in hfs.items():
                    fh, fa = (hf["홈"], hf["원정"]) if hf else (None, None)
                    pk = g.get("stadium")
                    offs = {"예측 운용": (PS.offense(S_r, lh, g.home, g.away, g.away_sp, ea, w_team, w_h2h, cache=ch, mix=mix,
                                                     pen_sp=(pen or {}).get((g.game_id, g.away)), hf=fh, park=pk),
                                         PS.offense(S_r, la, g.away, g.home, g.home_sp, eh, w_team, w_h2h, cache=ca, mix=mix,
                                                    pen_sp=(pen or {}).get((g.game_id, g.home)), hf=fa, park=pk)),
                            "실제 운용": (usage_offense(S_r, lh, g.home, g.away, use[(g.game_id, g.away)], w_team, w_h2h, cache=ch, hf=fh, park=pk),
                                         usage_offense(S_r, la, g.away, g.home, use[(g.game_id, g.home)], w_team, w_h2h, cache=ca, hf=fa, park=pk))}
                    for how, (oh, oa) in offs.items():
                        if usages is not None and how not in set(usages):
                            continue
                        r = PS.ps_simulate(oh, oa, n_games=n_sims, seed=i, extra_max=extra_max)
                        H, A = r["home"], r["away"]
                        for tm, opp, side, mine, theirs, a_my, a_op, lu in ((g.home, g.away, "홈", H, A, g.홈득점, g.원정득점, lh),
                                                                          (g.away, g.home, "원정", A, H, g.원정득점, g.홈득점, la)):
                            w, l = int((mine > theirs).sum()), int((mine < theirs).sum())
                            rows.append({"시즌": str(S["season"]), "game_id": g.game_id, "날짜": g.날짜, "라운드": g.라운드,
                                         "팀": tm, "상대": opp, "홈원정": side, "라인업": src, "홈이점": hl, "투수운용": how,
                                         "예상득점": round(float(mine.mean()), 3), "예상실점": round(float(theirs.mean()), 3),
                                         "승률": round(w / max(w + l, 1), 4), "실제득점": int(a_my), "실제실점": int(a_op),
                                         "선발": S["plab"].get(g.home_sp if side == "홈" else g.away_sp, ""),
                                         "상대선발": S["plab"].get(g.away_sp if side == "홈" else g.home_sp, ""),
                                         "타순": " ".join(S["blab"].get(c, c) for c in lu),
                                         "분포": "|".join(str(int(v)) for v in np.bincount(mine.astype(int))), "n_sims": int(n_sims),
                                         **({"엔진R/G": round(b9[tm]["value"], 4), "자리": " ".join(b9[tm]["pos"]),
                                             "최적9시험": "통과" if b9[tm]["test"]["통과"] else
                                             f"① {b9[tm]['test']['1위의 ① 순위']} · ② {b9[tm]['test']['1위의 ② 순위']}",
                                             "조합수": b9[tm]["n_combos"]} if src == "최적9" else {})})
            if verbose:
                print(f"  {S['season']} {rd} {g.away}@{g.home} ({time.time() - t0:.0f}초)")
    return pd.DataFrame(rows)


def mid_pit(dist, y):
    """중간 백분위 P(시뮬 < 실제) + ½·P(시뮬 = 실제) — 득점이 정수라 '실제 이하' 는 위로 치우침."""
    c = np.array([float(v) for v in str(dist).split("|")])
    y = int(y)
    return float((c[:y].sum() + 0.5 * (c[y] if y < len(c) else 0.0)) / c.sum())


def summary(T, by=("시즌", "투수운용", "홈이점", "라인업")):
    """묶음마다 팀-경기 평균 — 예상 · 실제 · 차(실제 − 예상) ± SE(경기 묶음) · 평균 절대 오차."""
    rows = []
    for key, x in T.groupby(list(by), sort=False):
        d = x["실제득점"] - x["예상득점"]
        se = PS.cluster_se(d.to_numpy(), x["game_id"].to_numpy())
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        r.update({"팀경기": len(x), "예상": round(float(x["예상득점"].mean()), 3), "실제": round(float(x["실제득점"].mean()), 3),
                  "차(실제−예상)": round(float(d.mean()), 3), "SE(경기 묶음)": round(se, 3),
                  "차/SE": round(float(d.mean()) / se, 3) if se and se > 0 else np.nan,
                  "평균 절대 오차": round(float(d.abs().mean()), 3)})
        rows.append(r)
    return pd.DataFrame(rows)


def paired(T, a, b, col="라인업", by=("시즌", "투수운용", "홈이점")):
    """같은 경기 · 같은 난수에서 col 이 a 인 줄 − b 인 줄의 예상 득점 차 — 평균 ± SE(경기 묶음)."""
    keys = ["game_id", "팀"] + [k for k in by if k != col]
    A = T[T[col] == a].set_index(keys)["예상득점"]
    B = T[T[col] == b].set_index(keys)["예상득점"]
    d = (A - B).dropna().reset_index()
    rows = []
    for key, x in d.groupby([k for k in by if k != col], sort=False):
        se = PS.cluster_se(x["예상득점"].to_numpy(), x["game_id"].to_numpy())
        r = dict(zip([k for k in by if k != col], key if isinstance(key, tuple) else (key,)))
        r.update({"비교": f"{a} − {b}", "팀경기": len(x), "평균 차": round(float(x["예상득점"].mean()), 3),
                  "SE(경기 묶음)": round(se, 3), "평균 절대 차": round(float(x["예상득점"].abs().mean()), 3)})
        rows.append(r)
    return pd.DataFrame(rows)


def log_score(dist, y, floor=1e-3):
    """분포(득점 0, 1, … 횟수 문자열)에서 실제 득점 y 의 로그 확률. 시뮬에 한 번도 안 나온 득점은 floor(기본 0.001)로 — 0 이면 −∞."""
    c = np.array([float(v) for v in str(dist).split("|")])
    y = int(y)
    p = (c[y] / c.sum()) if y < len(c) else 0.0
    return float(np.log(max(p, floor)))


def crps(dist, y):
    """연속 순위 확률 점수 — 예측 분포와 실제 한 점 사이 거리(점 단위, 작을수록 좋음). Σ_k (F(k) − 1{y ≤ k})², k = 0 … 최대."""
    c = np.array([float(v) for v in str(dist).split("|")])
    y = int(y)
    n = max(len(c), y + 1)
    F = np.cumsum(np.r_[c, np.zeros(n - len(c))]) / c.sum()
    H = (np.arange(n) >= y).astype(float)
    return float(((F - H) ** 2).sum())


def variant_scores(T):
    """다시 굴리기 표 T(한 변형) → 팀-경기마다 편향(실제 − 예상) · 절대 오차 · 로그 점수 · CRPS 열을 붙인 표."""
    T = T.copy()
    T["편향"] = T["실제득점"] - T["예상득점"]
    T["절대오차"] = T["편향"].abs()
    T["로그점수"] = [log_score(d, y) for d, y in zip(T["분포"], T["실제득점"])]
    T["CRPS"] = [crps(d, y) for d, y in zip(T["분포"], T["실제득점"])]
    return T


def compare_variants(R, base, metrics=("로그점수", "CRPS", "절대오차", "편향"), by=("투수운용",)):
    """R = 변형별 표를 합친 것(열 '변형' 포함, 같은 경기 · 같은 난수). 변형마다 기준 base 와의 팀-경기 짝 차이 평균 ± SE(경기 묶음) + Holm 보정 p.
    로그점수는 + 가 좋음(기준보다 잘 맞힘), CRPS · 절대오차는 − 가 좋음, 편향은 0 에 가까울수록 좋음(차이는 변형 − 기준)."""
    from scipy import stats
    keys = ["game_id", "팀"] + list(by)
    out = []
    for grp, Rg in R.groupby(list(by), sort=False):
        B = Rg[Rg["변형"] == base].set_index(["game_id", "팀"])
        for var, X in Rg.groupby("변형", sort=False):
            if var == base:
                continue
            X = X.set_index(["game_id", "팀"])
            idx = X.index.intersection(B.index)
            row = dict(zip(by, grp if isinstance(grp, tuple) else (grp,)))
            row.update({"변형": var, "팀경기": len(idx)})
            for m in metrics:
                d = (X.loc[idx, m] - B.loc[idx, m]).to_numpy(float)
                se = PS.cluster_se(d, idx.get_level_values("game_id").to_numpy())
                z = float(d.mean()) / se if se and se > 0 else np.nan
                row[f"{m} 차"] = round(float(d.mean()), 4)
                row[f"{m} SE"] = round(se, 4)
                row[f"{m} p"] = round(float(2 * stats.norm.sf(abs(z))), 4) if np.isfinite(z) else np.nan
            out.append(row)
    out = pd.DataFrame(out)
    if len(out):
        for m in metrics:                                         # 변형 여러 개를 한 번에 보니 Holm 보정(지표마다 따로)
            p = out[f"{m} p"].to_numpy(float)
            order = np.argsort(p); n = len(p); adj = np.empty(n)
            run = 0.0
            for r, j in enumerate(order):
                run = max(run, (n - r) * p[j]); adj[j] = min(run, 1.0)
            out[f"{m} p(Holm)"] = np.round(adj, 4)
    return out


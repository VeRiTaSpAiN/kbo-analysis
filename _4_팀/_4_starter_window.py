"""
선발이 던지는 구간만 채점 — 불펜 운용 예측 오차를 빼고 보기 (2026-10-16 사용자: '선발이 내려가기 전까지의 예측만')
=================================================================================================================
두 가지 구간(사용자 10-16 선택):
  1 ~ 3회      예측 = 시뮬레이션의 1 ~ 3회 득점, 실제 = 1 ~ 3회 엔진 기준 득점. 고정 구간이라 '언제 자르나' 가 결과에 좌우되지 않음.
               (포스트시즌 선발이 3회를 끝까지 던진 비율 88 %, 정규시즌 2026 93 % — 나머지는 불펜이 섞임)
  선발 구간    예측 = 시뮬레이션에서 **모델이 정한 교체 시점까지** 선발이 마운드에 있던 타석의 득점,
               실제 = 실제 선발이 마운드에 있던 타석의 엔진 기준 득점(교체된 반이닝은 교체 직전까지, 남은 주자가 뒤에 들어온 득점은 빼고).
               교체 시점 예측 오차가 섞입니다(선발 아웃 수도 나란히 보여 줌).
통계적으로 짚을 점
  - 선발 구간의 실제 길이는 그 경기 결과로 정해집니다(맞으면 일찍 내려감). 그래서 '선발 구간' 의 실제 득점은 길이 · 내용이 얽혀 있고,
    예측도 모델의 교체 규칙으로 같은 방식으로 얽혀야 공정합니다 — 실제 교체 시점에 맞춰 시뮬레이션을 자르면 안 되는 이유.
  - 1 ~ 3회는 경기당 득점이 작아(약 1.3점) CRPS · 편향의 절대 크기가 전체 경기보다 작습니다 — 단계 · 구간끼리만 비교.
"""

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_season_sim as SS

NO = SS.NO
INN = 3


def sim_windows(sim, away, home, mode, n):
    """n 경기 — 팀(away/home) 공격마다 1 ~ INN 회 득점 · 선발 구간 득점(상대 선발이 던진 타석) · 상대 선발 아웃."""
    out = {k: {"이닝": np.zeros(n), "선발": np.zeros(n), "선발아웃": np.zeros(n), "전체": np.zeros(n)} for k in ("away", "home")}
    for i in range(n):
        score, R, bat, pit, _ = sim.game(away, home, mode)
        for k, opp in (("away", home), ("home", away)):
            P = pit.get(opp.starter)
            out[k]["이닝"][i] = sum(R[k][:INN])
            out[k]["선발"][i] = P[NO + 2] if P is not None else 0
            out[k]["선발아웃"][i] = P[NO + 1] if P is not None else 0
            out[k]["전체"][i] = score[k]
    return out


def base_parts(SEA, pa_game, info, RR, X, vec):
    """팀(공격)마다 엔진 기준 {'이닝': 1 ~ INN 회, '선발': 상대 선발 구간} + 실제(원본) 같은 구간 득점 · 상대 선발 아웃."""
    BR = BRB.BaseRuns(SEA, vec, RR, X)
    x = pa_game.merge(info, on=["game_id", "pa_no"], how="left").sort_values("pa_no")
    out = {}
    for team, tx in x.groupby("bat_team", sort=False):
        order = {int(r.bat_order): int(r.batter_code) for _, r in tx.drop_duplicates("bat_order", keep="first").iterrows()}
        lu = [order.get(k) for k in range(1, 10)]
        slot = {}
        res = {"이닝": 0.0, "선발": 0.0, "실제_이닝": 0, "실제_선발": 0,
               "선발아웃": float(tx[tx.pitcher_role.eq("선발")].outs_made.fillna(0).sum())}
        sp_on = True
        for (inn, half), h in tx.groupby(["inning", "half"], sort=False):
            h = h.sort_values("pa_no")
            dist, runs_m, last, sp_part = None, 0.0, None, None
            for r in h.itertuples(index=False):
                if sp_on and not (r.pitcher_role == "선발"):
                    sp_on = False                             # 상대 선발이 내려감 — 이 타석 직전까지가 선발 구간
                    sp_part = runs_m + (sum(e for _, e in dist.values()) if dist else 0.0)
                b = int(r.batter_code); slot[int(r.bat_order)] = b; last = int(r.bat_order)
                rr = int(r.runs) if r.runs == r.runs else 0
                if inn <= INN:
                    res["실제_이닝"] += rr
                if sp_on:
                    res["실제_선발"] += rr
                oc, oci, ci = BRB.pa_outcome(r)      # 11-25 — `_4_base_runs` 와 같은 규칙(파울 플라이 포구 실책 · '포구 실패' 안타 · 타격방해)
                if dist is None:
                    occ = tuple(slot.get(int(v)) if v and v == v and int(v) > 0 else None for v in (r.on_1b, r.on_2b, r.on_3b))
                    clean = (not bool(r.지울)) and r.s1 == r.s1 and bool(r.score_ok) and oci is not None and oc == r.oc
                    if clean:
                        runs_m += rr; continue
                    if oci is None and not ci:
                        continue
                    dist = {(int(r.s0), occ): (1.0, 0.0)}
                if oci is None or ci:
                    continue
                dist = BR._apply(dist, oci, b)
            ht = runs_m
            if dist is not None:
                nxt = (last % 9) if last else 0
                for (s, occ), (p, e) in dist.items():
                    ht += e
                    if s != BRB.OVER and p > 0 and all(c is not None for c in lu):
                        ht += p * BR._rest(s, occ, lu, nxt)
            if inn <= INN:
                res["이닝"] += ht
            if sp_part is not None:
                res["선발"] += sp_part
            elif sp_on:
                res["선발"] += ht
        out[team] = res
    return out


def season_parts(SEA, raw, games, RR_of, X_of):
    info = BRB.pa_info(raw[raw.game_id.isin(set(games.game_id))])
    rows = []
    for g in games.itertuples(index=False):
        S = SEA.state(g.game_date)
        vec = {c: v[0] for c, v in S["V"]["bat"].items()}
        pg = SEA.pa[SEA.pa.game_id == g.game_id]
        for tm, v in base_parts(SEA, pg, info[info.game_id == g.game_id], RR_of(g.game_date), X_of(g.game_date, S), vec).items():
            rows.append({"game_id": g.game_id, "팀": tm, **v})
    return pd.DataFrame(rows)


def crps_real(sims, y):
    """시뮬레이션 표본과 실수 y 의 CRPS = E|X − y| − ½E|X − X'|."""
    s = np.sort(np.asarray(sims, float)); n = len(s); i = np.arange(1, n + 1)
    return float(np.abs(s - y).mean() - (2 * i - n - 1).dot(s) / n ** 2)

"""
홈 이점 — 홈 공격 · 원정 공격의 결과 비율을 시뮬레이션에 넣으면 실제에 더 가까워지나 (10-09, 11번 5부 (2))
=============================================================================================================
사용자 결정(10-09): 기존 셀은 그대로 두고 **따로 셀**로 · 값은 **3시즌 합침** · 시험은 **2024 · 25 정규시즌**.

값 (`_4_postseason.home_factors`)
    홈 팀 공격의 결과 비율 ÷ 전체 비율(결과 14개, 결과마다 기대 건수 200 으로 수축). 3시즌: 홈 공격은 홈런 ×1.02 · 2루타 ×1.02 ·
    내야안타 ×1.04 · 땅볼 ×0.99, 원정은 그 반대쪽. 실측 정규시즌 홈 승률 .514(2,100경기).
    `PS.offense(hf=…)` 가 log5 로 합친 확률에 곱하고 다시 1 로 맞춥니다.

시험 (`test`) — 2024 · 25 정규시즌 경기마다(실제 라인업 · 실제 선발), **그해 정규시즌 기록**으로 만든 재료에
    홈 이점 없음 / 있음 두 번 굴려 실제 홈 승패와 견줍니다. 시험하는 해의 경기가 홈 이점 값에 섞이지 않게
    **그해를 뺀 나머지 두 시즌**으로 잰 값을 씁니다(2024 시험 = 2025 · 2026 값).
        ① 평균 예측 홈 승률 vs 실제 홈 승률(경기 단위 SE)
        ② 브라이어(예측 홈 승률 − 실제 홈 승)² — 있음 − 없음, 경기 단위 짝 차이 ± SE. −2 SE 보다 작으면 '나아짐'.
    같은 경기는 같은 난수(공통 난수)라 차이는 홈 이점 몫만 남습니다. 그해 선수 기록이 그해 경기에 들어가는(표본 안) 비교라
    수준 자체는 맞추기 쉽지만, 홈 이점의 **차이**만 보는 시험이라 공정합니다.
"""

import math

import numpy as np
import pandas as pd

import _2_matchup as M
import _4_postseason as PS


def factors(p_all, seasons):
    """seasons 정규시즌 타석으로 잰 홈 이점 배율 {"홈": …, "원정": …}."""
    p = p_all[p_all["season"].astype(str).isin([str(s) for s in seasons])]
    return PS.home_factors(M.pa_frame(p, report=False))


def test(p_all, seasons=("2024", "2025"), all_seasons=("2024", "2025", "2026"), run_seasons=None, n_sims=500,
         k_bat=150, k_pit=200, w_team=1.0, w_h2h=1.0, raw_dir="raw", verbose=True):
    """시즌마다 경기별 예측 홈 승률(없음 · 있음)과 실제 — 한 경기 = 한 행."""
    out = []
    for sn in seasons:
        others = [s for s in all_seasons if s != sn]
        hf = factors(p_all, others)
        run = [s for s in (run_seasons or all_seasons) if s <= sn]
        S = PS.season_inputs(p_all[p_all.season.astype(str).isin(run)], sn, run, raw_dir=raw_dir, k_bat=k_bat, k_pit=k_pit,
                             verbose=verbose)
        G = PS.games_table(S["p"], sn)
        a = PS.game_runs(S, G, w_team=w_team, w_h2h=w_h2h, n_sims=n_sims, extra_max=11, verbose=False)
        b = PS.game_runs(S, G, w_team=w_team, w_h2h=w_h2h, n_sims=n_sims, extra_max=11, verbose=False, hf=hf)
        m = a[["시즌", "game_id", "날짜", "home", "away", "홈득점", "원정득점", "홈승률", "홈득점예측", "원정득점예측"]].merge(
            b[["game_id", "홈승률", "홈득점예측", "원정득점예측"]], on="game_id", suffixes=(" 없음", " 있음"))
        m["홈 이점 값"] = "·".join(others)
        out.append(m)
        if verbose:
            print(f"  {sn} {len(m)}경기")
    return pd.concat(out, ignore_index=True)


def summarize(t):
    """시즌 · 합 — 예측 홈 승률 평균(없음 · 있음) vs 실제, 브라이어 짝 차이 ± SE."""
    t = t[t["홈득점"] != t["원정득점"]].copy()
    t["실제"] = (t["홈득점"] > t["원정득점"]).astype(float)
    rows = []
    for key, x in list(t.groupby("시즌")) + [("합", t)]:
        n = len(x)
        d = (x["홈승률 있음"] - x["실제"]) ** 2 - (x["홈승률 없음"] - x["실제"]) ** 2
        md, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(n))
        rows.append({"시즌": key, "경기": n, "실제 홈 승률": round(x["실제"].mean(), 3),
                     "± (실제)": round(math.sqrt(x["실제"].mean() * (1 - x["실제"].mean()) / n), 3),
                     "예측 없음": round(x["홈승률 없음"].mean(), 3), "예측 있음": round(x["홈승률 있음"].mean(), 3),
                     "브라이어 없음": round(float(((x["홈승률 없음"] - x["실제"]) ** 2).mean()), 4),
                     "브라이어 있음 − 없음": md, "SE": se, "÷SE": md / se if se > 0 else np.nan})
    return pd.DataFrame(rows)


def verdict(s):
    r = s[s["시즌"] == "합"].iloc[0]
    z = r["÷SE"]
    head = (f"2024 · 25 합 {int(r['경기'])}경기 — 실제 홈 승률 {r['실제 홈 승률']:.3f} ± {r['± (실제)']:.3f}, 예측 평균 없음 {r['예측 없음']:.3f} → "
            f"있음 {r['예측 있음']:.3f} · 브라이어 차 {r['브라이어 있음 − 없음']:+.5f} ± {r['SE']:.5f} ({z:+.3f} SE)")
    if z <= -2:
        return head + " → 홈 이점을 넣으면 안 본 시즌 값으로도 더 잘 맞힘 — 넣을 근거 있음"
    if z >= 2:
        return head + " → 넣으면 오히려 못 맞힘 — 넣지 말 것"
    return head + " → 구분 안 됨: 경기 승패로는 차이를 가릴 수 없음(홈 승률 수준이 실제에 가까워지는지는 위 '예측 평균' 으로 봄)"

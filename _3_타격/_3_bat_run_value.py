"""
타격 + 주루 득점 가치 — 전 선수 (2번 47부, 2026-11-05)
==========================================================
처음 = 홍창기 FA 검토(10-16, `결과/코드_홍창기FA_20261016/` — 홍창기 · 대체 외야수만 비교). 11-05 사용자: '전 선수 지표로',
RE 표 = 2번 13부(그 시즌 리그 RE24 표 — `_3_re24`). (10-16 은 엔진 기준 RE 표 — 실책 · 폭투 지운 '남은 엔진 득점'의 평균. 11-05 에 13부 표로 바꿈.)

타격(RE24)  = 타석마다 RE(끝) − RE(시작) + 그 타석 득점(`_3_re24.re24` 그대로), 선수 합.
주루        = 주루 기회마다 실제 가치 − 리그 같은 아웃의 기대 가치(10-16 `br.py` 그대로) — 가치는 같은 RE 표로.
              항목: 단타 1→3 · 단타 2→홈 · 2루타 1→홈 · 뜬공 태그업(1→2 · 2→3 · 3→홈) · 땅볼 진루(2→3 · 3→홈) · 도루(2루 · 3루).
              진루 시도하다 아웃(주루사)은 *_outc 항목으로 음수. 견제사 · 폭투 진루는 넣지 않음(10-16).
합          = 타격 + 주루. 승리 = 합 ÷ 그 시즌 1승당 득점(11-14 사용자 '시즌별로' — `runs_per_win`).
              1승당 득점 = 4r ÷ x, r = 그 시즌 리그 팀당 경기당 득점, x = (2r)^0.287 (Pythagenpat).
              11-14 전에는 시즌과 상관없이 10.4(2026 값, 10-16)로 나눴음.
"""

import numpy as np
import pandas as pd

import _3_re24 as RE
import _4_season_run as RS

def runs_per_win(d, season):
    """그 시즌 1승당 득점 — 리그 득점 합(경기 최종 점수) ÷ 팀 경기 수 = r, 4r ÷ (2r)^0.287. 반환 (1승당 득점, 득점 합, 팀 경기 수)."""
    g = d[d.season.astype(int).astype(str) == str(season)].drop_duplicates("game_id")
    runs = float(pd.to_numeric(g.final_away_score, errors="coerce").sum() + pd.to_numeric(g.final_home_score, errors="coerce").sum())
    tg = 2 * len(g)
    r = runs / tg
    return 4 * r / (2 * r) ** 0.287, runs, tg


def _st(o, b1=0, b2=0, b3=0):
    return 24 if o >= 3 else o * 8 + b1 + 2 * b2 + 4 * b3


def _values(R):
    """항목 · 아웃마다 (성공 가치, 실패(아웃) 가치, 실패 항목) — 10-16 br.py."""
    r = lambda o, *b: 0.0 if o >= 3 else R[_st(o, *b)]
    V = {}
    for o in range(3):
        V[("s1_to3", o)] = (r(o, 1, 0, 1) - r(o, 1, 1, 0), r(o + 1, 1, 0, 0) - r(o, 1, 1, 0), "s1_outc")
        V[("s2_score", o)] = (1 + r(o, 1, 0, 0) - r(o, 1, 0, 1), r(o + 1, 1, 0, 0) - r(o, 1, 0, 1), "s2_outc")
        V[("d1_score", o)] = (1 + r(o, 0, 1, 0) - r(o, 0, 1, 1), r(o + 1, 0, 1, 0) - r(o, 0, 1, 1), "d1_outc")
        if o < 2:
            V[("t12", o)] = (r(o + 1, 0, 1, 0) - r(o + 1, 1, 0, 0), r(o + 2) - r(o + 1, 1, 0, 0), "t12_outc")
            V[("tag23", o)] = (r(o + 1, 0, 0, 1) - r(o + 1, 0, 1, 0), r(o + 2) - r(o + 1, 0, 1, 0), "t23_outc")
            V[("sac_fly", o)] = (1 + r(o + 1) - r(o + 1, 0, 0, 1), r(o + 2) - r(o + 1, 0, 0, 1), "sf_outc")
            V[("g23_free", o)] = (r(o + 1, 0, 0, 1) - r(o + 1, 0, 1, 0), None, None)
            V[("g34_free", o)] = (1 + r(o + 1) - r(o + 1, 0, 0, 1), None, None)
        V[("sb", o)] = (r(o, 0, 1, 0) - r(o, 1, 0, 0), r(o + 1) - r(o, 1, 0, 0))
        V[("sb2", o)] = (r(o, 0, 0, 1) - r(o, 0, 1, 0), r(o + 1) - r(o, 0, 1, 0))
    return V


ITEM_KR = {"s1_to3": "단타 1→3", "s2_score": "단타 2→홈", "d1_score": "2루타 1→홈", "t12": "태그업 1→2", "tag23": "태그업 2→3",
           "sac_fly": "태그업 3→홈", "g23_free": "땅볼 2→3", "g34_free": "땅볼 3→홈", "sb": "도루 2루", "sb2": "도루 3루"}


def runner_runs(O, R):
    """주루 기회 표 O(`_4_season_run.opps_by_date`) · RE 표 R(상태 0 ~ 23) → 기회마다 실제 − 기대(10-16 br.py)."""
    V = _values(R)
    O = O.dropna(subset=["code"]).copy()
    O["code"] = O.code.astype(int)
    lg = O.groupby(["item", "outs"]).ok.mean()
    rows = []
    for (it, o), (vs, vo, oc) in [(k, v) for k, v in V.items() if k[0] not in ("sb", "sb2")]:
        x = O[(O.item == it) & (O.outs == o)]
        if not len(x):
            continue
        pS = lg.get((it, o), 0.0)
        pO = lg.get((oc, o), 0.0) if oc else 0.0
        e = pS * vs + (1 - pS) * pO * (vo or 0)
        rows.append(pd.DataFrame({"code": x.code, "항목": it, "실제": x.ok * vs, "기대": e}))
        if oc:
            y = O[(O.item == oc) & (O.outs == o)]
            rows.append(pd.DataFrame({"code": y.code, "항목": it, "실제": y.ok * vo, "기대": 0.0}))
    for t, s, k in (("sb_try", "sb_safe", "sb"), ("sb2_try", "sb2_safe", "sb2")):
        for o in range(3):
            vs, vf = V[(k, o)]
            pT = lg.get((t, o), 0.0)
            pSf = lg.get((s, o), 0.0)
            e = pT * (pSf * vs + (1 - pSf) * vf)
            x = O[(O.item == t) & (O.outs == o)]
            rows.append(pd.DataFrame({"code": x.code, "항목": k, "실제": 0.0, "기대": e}))
            y = O[(O.item == s) & (O.outs == o)]
            rows.append(pd.DataFrame({"code": y.code, "항목": k, "실제": np.where(y.ok == 1, vs, vf), "기대": 0.0}))
    D = pd.concat(rows, ignore_index=True)
    D["주루득점"] = D.실제 - D.기대
    return D


def season(d, season, rpw=None, verbose=True):
    """그 시즌 선수마다 — 타석 · 타격(RE24) · 주루 · 합 · 승리 · 타석당 · 주루 항목별. 반환 (선수 표, RE 표, 주루 기회 표).
    rpw = 1승당 득점 — 안 주면 그 시즌 값(`runs_per_win`)."""
    s = str(season)
    rpw_runs = rpw_tg = None
    if rpw is None:
        rpw, rpw_runs, rpw_tg = runs_per_win(d, s)
    pa = RE.pa_states(d, season=s, verbose=False)
    tab = RE.re_table(pa, verbose=False)
    res = RE.re24(pa, tab, verbose=False)
    res = res.dropna(subset=["RE24"])
    res["batter_code"] = pd.to_numeric(res.batter_code, errors="coerce")
    res = res.dropna(subset=["batter_code"])
    res["batter_code"] = res.batter_code.astype(int)
    B = res.groupby("batter_code").agg(이름=("batter_name", "last"), 팀=("bat_team", "last"), 타석=("RE24", "size"), 타격=("RE24", "sum"))
    R = {int(k): float(v) for k, v in tab.RE.items()}
    O = RS.opps_by_date(d, s)
    D = runner_runs(O, R)
    run = D.groupby("code").주루득점.sum().rename("주루")
    items = D.pivot_table(index="code", columns="항목", values="주루득점", aggfunc="sum").rename(columns=ITEM_KR)
    B = B.join(run, how="left").fillna({"주루": 0.0})
    B["합"] = B.타격 + B.주루
    B["승리"] = B.합 / rpw
    B["1승당 득점"] = rpw
    B["타석당 합(×100)"] = B.합 / B.타석 * 100
    B = B.join(items, how="left")
    B.insert(0, "시즌", s)
    if verbose:
        print(f"{s} — 타자 {len(B)}명 · 타격 합 {B.타격.sum():+.3f} · 주루 합 {B.주루.sum():+.3f}(주루 기회 {len(D):,}) · "
              f"RE 무사 주자없음 {R[0]:.3f} · 2사 만루 {R[23]:.3f} · 1승당 득점 {rpw:.3f}"
              + (f"(리그 득점 {rpw_runs:,.0f} ÷ 팀 경기 {rpw_tg:,})" if rpw_tg else "(넘겨받은 값)"))
    return B, tab, D

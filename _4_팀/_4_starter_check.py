"""
선발 예상 vs 실제 — 경기마다 양 팀 선발 (2026-10-16 시험을 노트북에서 되풀이하도록)
====================================================================================
10-16 시험: 2026 와일드카드 · 2025 포스트시즌 32번 · 2026 정규시즌 LG 경기 288번 — 실점은 맞음(분포 양 끝 10 % 밖 약 11 ~ 12 %),
볼넷 · 사구만 −0.47 ± 0.08 과대 예상(보류), LG 선발 이닝 −0.37 ± 0.11(예상보다 일찍 내려감).

  regular(...)    — 정규시즌(3 · 7번): 경기 전 쪽(`SS.pregame_side` — 실제 발표 라인업 · 선발, 예측 불펜) · `RS.make_sim`(개인 값 X · 구장)
  postseason(...) — 포스트시즌(6번): 실제 라인업 · 선발, 예측 불펜(피로 · 접전 순 · 실측 좌우) · 포스트시즌 교체 규칙(`_4_ps_sched.make_sim`)
  summary(df)     — 항목마다 예상 · 실제 · 차이 ± 95 %(t 분포 · 경기 묶음) · 실점 분포 양 끝 10 % 밖 비율

실제 쪽: 원본 실점(그 선발이 던진 타석의 득점) + **엔진 기준 실점**(`_4_starter_window.base_parts` 의 상대 선발 구간 —
실책 · 폭투 · 포일 · 보크 등은 지우고 견제사 등은 되돌림, 갈라진 반이닝은 엔진 확률로 펼친 기대값이라 소수).
통계적으로 짚을 점
  - 선발 이닝은 그 경기 결과로 정해짐(맞으면 일찍 내려감) — 실점 차이를 이닝 차이와 떼어 읽으려면 아웃당 실점도 같이 볼 것.
  - 같은 경기 두 선발은 같은 날씨 · 구장 · 심판이라 독립이 아님 → ± 는 경기 묶음 95 %(t 분포, 11-28 — 예전 2 SE).
  - 실점분위 = P(예상 < 실제) + ½ P(예상 = 실제)(이산 분포의 중간 PIT) — 잘 맞으면 0 ~ 1 고르게, 양 끝 10 % 밖이 약 20 %.
  - 예고 선발에 기록이 없어 경기 전 쪽에서 다른 선발로 바뀐 경우(`같은선발` False)는 요약에서 뺌.
"""

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_season_run as RS
import _4_season_sim as SS
import _4_starter_window as SW
import _4_score as SCO        # 11-28 7번 점검 — ± 95 %(t 분포)

NO, IDX = SS.NO, SS.IDX
_HIT = [IDX[o] for o in ("1Bi", "1B", "2B", "3B", "HR", "4B")]
_HR = [IDX["HR"], IDX["4B"]]
_BB = [IDX["BB"], IDX["HBP"], NO]
_K = [IDX["K"], IDX["K1B"]]
COLS = ["이닝", "실점", "피안타", "피홈런", "볼넷·사구", "삼진", "투구"]


def sim_starters(sim, A, H, mode, n):
    """n번 굴려 양 팀 선발의 경기마다 [이닝, 실점, 피안타, 피홈런, 볼넷·사구, 삼진, 투구] — {코드: n × 7}."""
    rec = {A.starter: [], H.starter: []}
    for _ in range(n):
        _, _, _, pit, _ = sim.game(A, H, mode)
        for p in rec:
            v = pit[p]
            rec[p].append([v[NO + 1] / 3, v[NO + 2], v[_HIT].sum(), v[_HR].sum(), v[_BB].sum(), v[_K].sum(), v[NO + 3]])
    return {p: np.asarray(v, float) for p, v in rec.items()}


def _actual(pg, team):
    x = pg[(pg.field_team == team) & (pg.pitcher_role == "선발")]
    oc = x.oc
    y = [x.outs_made.fillna(0).sum() / 3, x.runs.fillna(0).sum(), oc.isin(["1Bi", "1B", "2B", "3B", "HR", "4B"]).sum(),
         oc.isin(["HR", "4B"]).sum(), oc.isin(["BB", "HBP", "IBB"]).sum(), oc.isin(["K", "K1B"]).sum(), (x["시작투구"] + x["끝투수투구"] + x["도중투구"]).max() if len(x) else 0]      # 11-30 — 선발이 던진 공 = 마지막 줄의 타석 뒤 투구 수(기록판)
    code = int(x.pitcher_code.iloc[0]) if len(x) else None
    return code, (x.pitcher_name.iloc[0] if len(x) else None), np.asarray(y, float)


def _pit(s, y):
    if y != y:
        return np.nan
    return float((s < y).mean() + 0.5 * (s == round(y)).mean())


def rows_for(row, A, H, sims, pg, bp, names):
    out = []
    for side, opp in ((A, H), (H, A)):
        a = sims[side.starter]
        code, nm, y = _actual(pg, side.team)
        yb = bp.get(opp.team, {}).get("선발", np.nan)
        r = {"game_id": row.game_id, "날짜": row.game_date, "팀": side.team, "상대": opp.team,
             "홈원정": "홈" if side is H else "원정", "투수": names.get(side.starter, side.starter), "실제선발": nm,
             "같은선발": code == side.starter}
        for j, c in enumerate(COLS):
            r[f"예상_{c}"] = float(a[:, j].mean())
            r[f"실제_{c}"] = float(y[j])
        r["예상_실점중앙"] = float(np.median(a[:, 1]))
        r["실제_엔진기준실점"] = float(yb)
        r["무실점확률"] = float((a[:, 1] == 0).mean())
        r["5이닝확률"] = float((a[:, 0] >= 5).mean())
        r["실점분위"] = _pit(a[:, 1], y[1])
        r["엔진기준분위"] = _pit(a[:, 1], yb)
        r["CRPS_엔진기준"] = SW.crps_real(a[:, 1], yb) if yb == yb else np.nan
        out.append(r)
    return out


def regular(SEA, ENT, RR_of, X_of, raw, n, folder, key, log=print):
    """정규시즌 — SEA.games(우리 팀 경기)마다 양 팀 선발. 경기마다 저장."""
    info = BRB.pa_info(raw)
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        def calc(row=row, i=i):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            A, _ = SS.pregame_side(SEA, S, row.game_id, row.away_team, ENT)
            H, _ = SS.pregame_side(SEA, S, row.game_id, row.home_team, ENT)
            sims = sim_starters(RS.make_sim(SEA, S, i * 7, RR, X, row.stadium), A, H, "bullpen", n)
            pg = SEA.pa[SEA.pa.game_id == row.game_id]
            vec = {c: v[0] for c, v in S["V"]["bat"].items()}
            bp = SW.base_parts(SEA, pg, info[info.game_id == row.game_id], RR, X, vec)
            return rows_for(row, A, H, sims, pg, bp, SEA.names)
        o, _ = SS.cached(folder, f"선발예상_{row.game_id}", SS.key(key, row.game_id, n), calc)
        rows += o
        if log and (i + 1) % 20 == 0:
            log(f"  선발 예상 vs 실제 {i + 1}/{len(SEA.games)}경기")
    return pd.DataFrame(rows)


def postseason(SEA, PA_reg, OPS, weights, E_of, fat, sp_rates, pull_c, crisis, raw, n, folder, key, log=print, fp_g=None, rules=None, only=None):
    """포스트시즌(5위 결정전 제외) — 실제 라인업 · 선발 + 예측 불펜(피로 · 접전 순 · 실측 좌우) · 포스트시즌 교체 규칙.
    fp_g = {game_id: 경기 자료 지문}(10-28 — `_4_ver.ps_fp`). None 이면 열쇠가 예전과 같음.
    `BRB.pa_info(raw)` 는 저장 안 된 경기를 계산할 때만(10-28 — 값 같음)."""
    import _4_ps_sched as SC
    import _4_season_ind as IND
    box = {}

    def info_of(gid):
        if "d" not in box:
            box["d"] = BRB.pa_info(raw)
        return box["d"][box["d"].game_id == gid]
    app = SC.appearances(SEA.pa)
    G = SEA.games[SEA.games.game_id.map(SC.is_ps)]
    rows = []
    for i, row in enumerate(G.itertuples(index=False)):
        def calc(row=row, i=i):
            gid, date = row.game_id, row.game_date
            S = SEA.state(date)
            RR = RS.runner_rates(OPS, weights, upto=str(date).replace("-", ""), cur_season=SEA.season,
                                 k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
            X = IND.extras(PA_reg, OPS, SEA, S, weights, date)
            ent = E_of(gid)
            sp_pool = set(app[(app.role == "선발") & (app.season == SEA.season)].groupby("p").size().loc[lambda s: s >= 5].index)
            lu = {t: SS.actual_side(SEA.pa, gid, t) for t in (row.home_team, row.away_team)}
            pens, av = {}, {}
            for t in lu:
                pens[t], a_ = SC.pen_for(SEA, S, t, lu[t][1], ent.get(t, {}), sp_pool, app, date, fat, sp_rates)
                av.update(a_)
            act = {t: SC._fill(S, list(lu[t][0]), ent.get(t, {}).get("타자", [])) for t in lu}
            A = SS.Side(row.away_team, act[row.away_team], lu[row.away_team][1], pens[row.away_team])
            H = SS.Side(row.home_team, act[row.home_team], lu[row.home_team][1], pens[row.home_team])
            if rules is not None:                                         # 11-04 — 포스트시즌 운용 규칙(`_4_ps_pull.Rules`)
                rg = rules.game({row.home_team: list(pens[row.home_team]), row.away_team: list(pens[row.away_team])}, av)
                sim = SC.make_sim(SEA, S, i, RR, X, row.stadium, {p: 1.0 for p in av} if rg.get("bull") else av, pull_c, crisis, rules=rg)
            else:
                sim = SC.make_sim(SEA, S, i, RR, X, row.stadium, av, pull_c, crisis)
            sims = sim_starters(sim, A, H, "bullpen", n)
            pg = SEA.pa[SEA.pa.game_id == gid]
            vec = {c: v[0] for c, v in S["V"]["bat"].items()}
            bp = SW.base_parts(SEA, pg, info_of(gid), RR, X, vec)
            return rows_for(row, A, H, sims, pg, bp, SEA.names)
        if only is not None and row.game_id not in only:              # (11-04 — 고른 경기만, 6번 복기 = 방금 끝난 경기. None 이면 예전과 같음 · 열쇠 · 시드 그대로) — i(시드)는 전체 순번 그대로
            continue
        k = SS.key(key, row.game_id, n)
        if fp_g is not None:
            k = SS.key(k, fp_g.get(row.game_id))
        if rules is not None:
            k = SS.key(k, rules.key())
        o, hit = SS.cached(folder, f"선발예상_{row.game_id}", k, calc)
        rows += o
        if log and not hit:
            log(f"  선발 예상 vs 실제 {row.game_id} 계산")
    return pd.DataFrame(rows)


def _cm(v, g):
    s = pd.Series(np.asarray(v, float), index=np.asarray(g)).groupby(level=0).sum()
    n = len(v)
    if n < 2 or len(s) < 2:
        return float(np.mean(v)) if n else np.nan, np.nan
    return s.sum() / n, SCO.t95(len(s) - 1) * s.std(ddof=1) * np.sqrt(len(s)) / n     # 11-28 — 95 % 반폭(t 분포, 예전 2 SE)


def summary(df):
    """항목마다 예상 · 실제 평균, 실제 − 예상 ± 95 %(t 분포 · 경기 묶음)."""
    d = df[df.같은선발]
    out = []
    for c in COLS + ["엔진기준실점"]:
        e = d["예상_실점"] if c == "엔진기준실점" else d[f"예상_{c}"]
        y = d[f"실제_{c}"]
        ok = y.notna()
        m, se = _cm((y - e)[ok], d.game_id[ok])
        out.append({"항목": c, "선발 수": int(ok.sum()), "예상": e[ok].mean(), "실제": y[ok].mean(), "실제 − 예상": m, "± 95 %(t)": se})
    t = pd.DataFrame(out)
    tail = lambda s: float(((s < 0.1) | (s > 0.9)).mean())
    note = (f"실점 분포 양 끝 10 % 밖 — 원본 {tail(d.실점분위.dropna()):.2%} · 엔진 기준 {tail(d.엔진기준분위.dropna()):.2%} "
            f"(잘 맞으면 약 20 %) · 아웃당 실점 예상 {d.예상_실점.sum() / max(d.예상_이닝.sum() * 3, 1e-9):.3f} · "
            f"실제 {d.실제_실점.sum() / max(d.실제_이닝.sum() * 3, 1e-9):.3f}")
    return t, note


def game_table(df):
    """경기마다 선발 한 줄(보기용)."""
    d = df.copy()
    keep = ["날짜", "팀", "상대", "홈원정", "투수"]
    for c in ("이닝", "실점", "피안타", "볼넷·사구", "삼진", "투구"):
        d[f"{c} 예상"] = d[f"예상_{c}"].round(3 if c != "투구" else 0)
        d[f"{c} 실제"] = d[f"실제_{c}"].round(3)
        keep += [f"{c} 예상", f"{c} 실제"]
    d["엔진기준 실점"] = d.실제_엔진기준실점.round(3)
    d["실점 중앙"] = d.예상_실점중앙
    d["무실점 %"] = (d.무실점확률 * 100).round(2)
    d["실점분위"] = d.실점분위.round(3)
    return d[keep + ["엔진기준 실점", "실점 중앙", "무실점 %", "실점분위", "같은선발"]]

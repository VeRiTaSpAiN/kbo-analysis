"""
3번 8부 (2) — 정규시즌 채점 셋 (2026-10-16 사용자: 정규시즌은 3번 노트북에 반영)
==========================================================================
  ① 엔진 기준 득점 채점 — 7부 예상(경기 전 불펜 반영 · 선발만 · 복기)을 실제 득점이 아니라 엔진 기준 득점(실책 · 폭투 · 포일 · 보크 등은
     지우고 견제사 등은 되돌림, `_4_base_runs`)으로 채점. CRPS 는 실수 y 그대로, 로그점수는 위 · 아래 정수 섞음(근사).
  ② 선발 구간 — 1 ~ 3회 득점 · 모델이 정한 교체 시점까지(선발 구간) 득점 · 선발 아웃(`_4_starter_window`). 실제 라인업 + 예측 불펜.
  ③ 불펜 맞대결 — 실제 구원 등판마다 그 상황에서 그 투수 vs 실제 타순을 그 이닝 안에서(엔진 구원 교체 확률로 강판), 피로 없음
     (`_4_relief_matchup`). 실점 · 아웃 · 9이닝당 실점.
모든 경기 계산은 경기마다 저장(코드 · 자료가 같으면 읽기만).
"""

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_relief_matchup as RM
import _4_season_run as RS
import _4_season_sim as SS
import _4_starter_window as SW
import _4_score as SCO        # 11-28 7번 점검 — ± 95 %(t 분포, `SCO.t95`)
import _4_ver as VER          # 10-24 — 옮겨 쓰기(규칙에 안 걸리는 경기)

MODES = {"bullpen": "경기 전 · 불펜 반영", "starter": "경기 전 · 선발만", "actual": "복기(진단)"}


def base_scores(RES, base, my):
    """7부 결과 × 엔진 기준 득점 → 경기 · 방식 · 쪽(득점 · 실점) 한 줄."""
    B = base.set_index(["game_id", "팀"]).엔진기준득점
    rows = []
    for g in RES:
        for mode, lab in MODES.items():
            if mode not in g or not isinstance(g[mode], dict):
                continue
            for side, team in (("원정", g["원정"]), ("홈", g["홈"])):
                y = B.get((g["game_id"], team))
                if y is None or np.isnan(y):
                    continue
                p = np.asarray(g[mode]["분포"][side], float)
                rows.append({"game_id": g["game_id"], "날짜": g["날짜"], "방식": lab, "쪽": "득점" if team == my else "실점",
                             "팀": team, "예상": float((np.arange(len(p)) * p).sum() / p.sum()), "엔진기준": float(y),
                             "실제": g["실제_" + side], "CRPS": BRB._crps_real(p, float(y)), "로그점수": BRB._logp_real(p, float(y))})
    return pd.DataFrame(rows)


def paired(d, col, a, b, by="game_id"):
    """방식 a − b 의 짝 차이(경기 묶음) — (평균, 95 % 반폭 — t 분포 · 자유도 = 경기 수 − 1, 11-28 예전 2 SE)."""
    w = d.pivot_table(index=[by, "쪽"], columns="방식", values=col)
    x = (w[a] - w[b]).dropna().groupby(level=0).sum()
    n = len(w[[a, b]].dropna())
    return x.sum() / n, SCO.t95(len(x) - 1) * x.std(ddof=1) * np.sqrt(len(x)) / n


def windows(SEA, ENT, RR_of, X_of, raw, n, folder, key, log=print):
    """경기마다 — 시뮬레이션(실제 라인업 + 예측 불펜) 1 ~ 3회 · 선발 구간 · 선발 아웃 · 전체, 실제(엔진 기준) 같은 구간."""
    info = BRB.pa_info(raw)
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        def calc(row=row, i=i):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            A, _ = SS.pregame_side(SEA, S, row.game_id, row.away_team, ENT)
            H, _ = SS.pregame_side(SEA, S, row.game_id, row.home_team, ENT)
            w = SW.sim_windows(RS.make_sim(SEA, S, i * 7, RR, X, row.stadium), A, H, "bullpen", n)
            vec = {c: v[0] for c, v in S["V"]["bat"].items()}
            act = SW.base_parts(SEA, SEA.pa[SEA.pa.game_id == row.game_id], info[info.game_id == row.game_id], RR, X, vec)
            out = []
            for k, tm in (("away", row.away_team), ("home", row.home_team)):
                a = act.get(tm, {})
                out.append({"game_id": row.game_id, "팀": tm, **{f"예상_{c}": float(w[k][c].mean()) for c in w[k]},
                            **{f"CRPS_{c}": SW.crps_real(w[k][c], a.get(c, np.nan)) for c in ("이닝", "선발") if c in a},
                            **{f"실제_{c}": a.get(c, np.nan) for c in ("이닝", "선발", "선발아웃")}})
            return out
        o, _ = SS.cached(folder, f"선발구간_{row.game_id}", SS.key(key, row.game_id, n), calc)
        rows += o
        if log and (i + 1) % 20 == 0:
            log(f"  선발 구간 {i + 1}/{len(SEA.games)}경기")
    return pd.DataFrame(rows)


def relief(SEA, RR_of, X_of, raw, n, folder, key, log=print, fp=None):
    """경기마다 — 실제 구원 등판(그 이닝 안)마다 예상 · 실제(엔진 기준) 실점 · 아웃.
    fp = {game_id: 경기 자료 지문}(10-27 사전점검 B-1 — 7번이 넘김). None 이면 열쇠가 예전과 같음."""
    box = {}                          # 10-28 사전점검 C — 저장 안 된 경기를 계산할 때만 `BRB.pa_info(raw)`(값은 예전과 같음)

    def info_of(gid):
        if "d" not in box:
            box["d"] = BRB.pa_info(raw)
        return box["d"][box["d"].game_id == gid]
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        def calc(row=row):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            sim_of = lambda seed: RS.make_sim(SEA, S, seed, RR, X, row.stadium)
            r = RM.game_outings(SEA, S, sim_of, RR, X, SEA.pa[SEA.pa.game_id == row.game_id],
                                info_of(row.game_id), n)
            for x in r:
                x["CRPS"] = RM.crps_real(x.pop("_R"), x["실제실점"]); x.pop("_O", None)
            return r
        k = SS.key(key, row.game_id, n)
        if fp is not None:
            k = SS.key(k, fp.get(row.game_id))
        k = VER.carry(folder, f"불펜맞대결_{row.game_id}", k, row.game_id)     # 10-24
        o, _ = SS.cached(folder, f"불펜맞대결_{row.game_id}", k, calc)
        rows += o
        if log and (i + 1) % 20 == 0:
            log(f"  불펜 맞대결 {i + 1}/{len(SEA.games)}경기")
    return pd.DataFrame(rows)


def base_runs_games(SEA, raw, games, RR_of, X_of, folder, key, fp=None, log=None):
    """엔진 기준 득점(`_4_base_runs.season_base_runs`)을 경기마다 저장(10-28 사전점검 C · B-2 — 3번 8부 (2) ①).
    7번 9부 ① 과 같은 방식: 저장 이름 '엔진기준득점_{game_id}', 열쇠 = key + 경기 + 그 경기 타석 수 + 경기 자료 지문(fp).
    예전 3번은 시즌 통째 한 파일 + `kbo_all_regular.csv` 파일 지문이라 새 경기 하나 · 정정 하나에도 전 경기를 다시 계산했음.
    경기 하나씩 부르는 것과 통째로 부르는 것의 값이 같음(`season_base_runs` 는 경기끼리 독립 — 10-28 클라우드 확인).
    `_4_base_runs.py` 를 고치지 않으려고(6번 0부 (2) 열쇠가 그 파일 전체) 여기에 둠."""
    out = []
    for g in games.itertuples(index=False):
        k = SS.key(key, g.game_id, int((SEA.pa.game_id == g.game_id).sum()), None if fp is None else fp.get(g.game_id))
        o, _ = SS.cached(folder, f"엔진기준득점_{g.game_id}", k,
                         lambda g=g: BRB.season_base_runs(SEA, raw, games[games.game_id == g.game_id], RR_of, X_of))
        out.append(o)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def cluster_mean(v, g):
    """평균 · 95 % 반폭(경기 묶음 — t 분포 · 자유도 = 묶음 수 − 1, 11-28 예전 2 SE)."""
    s = pd.Series(np.asarray(v, float), index=np.asarray(g)).groupby(level=0).sum()
    n = len(v)
    return s.sum() / n, SCO.t95(len(s) - 1) * s.std(ddof=1) * np.sqrt(len(s)) / n


def log_base_scores(L, pa, season, base, my="LG"):
    """7번 예측 기록(주간 · ① · ②, `_4_live.save_log`)을 엔진 기준 득점으로 채점 (10-16 추가).
    맞추는 규칙은 `_4_live.score_log` 와 같음(기준 경기 다음 순번째 LG 경기, 상대가 같을 때만).
    반환 한 줄 = 예측 한 개: 실제 · 엔진 기준 득점 · 실점, CRPS(원본 · 기준, 득점 + 실점 합), 로그점수(기준, 합 — 위 · 아래 정수 섞음 근사)."""
    g = pa[(pa.season == season) & ((pa.home_team == my) | (pa.away_team == my))].drop_duplicates("game_id") \
        .sort_values(["game_date", "game_id"]).reset_index(drop=True)
    pos = {gid: i for i, gid in enumerate(g.game_id)}
    B = base.set_index(["game_id", "팀"]).엔진기준득점
    cnt = lambda s: np.array([float(v) for v in str(s).split("|")])
    rows = []
    for x in L.to_dict("records"):
        j = (pos[x["기준경기"]] if x["기준경기"] in pos else -1) + int(x["순번"])
        if j >= len(g):
            continue
        row = g.iloc[j]
        home = row.home_team == my
        opp = row.away_team if home else row.home_team
        if opp != x["상대"]:
            continue
        a, o = (row.final_home_score, row.final_away_score) if home else (row.final_away_score, row.final_home_score)
        ya, yo = B.get((row.game_id, my), np.nan), B.get((row.game_id, opp), np.nan)
        cf, ca = cnt(x["득점분포"]), cnt(x["실점분포"])
        ok = ya == ya and yo == yo
        rows.append({**{k: x[k] for k in ("노트북", "기준경기", "단계", "순번", "상대")}, "game_id": row.game_id, "날짜": row.game_date,
                     "예상득점": float(x["예상득점"]), "실제득점": int(a), "엔진기준득점": ya,
                     "예상실점": float(x["예상실점"]), "실제실점": int(o), "엔진기준실점": yo,
                     "CRPS(원본)": BRB._crps_real(cf, float(a)) + BRB._crps_real(ca, float(o)),
                     "CRPS(기준)": BRB._crps_real(cf, ya) + BRB._crps_real(ca, yo) if ok else np.nan,
                     "로그점수(기준)": BRB._logp_real(cf, ya) + BRB._logp_real(ca, yo) if ok else np.nan})
    return pd.DataFrame(rows)

"""
경기 예측 채점 — 3번 8부 · 7번 7 · 8부가 같은 잣대로 (2026-10-27 사전점검 A-7, 사용자 결정)
============================================================================================
- 로그점수 = −log(max(p, 0.001)) — **작을수록 좋음**. 득점 · 실점 분포를 같이 볼 때는 둘의 합(그 팀 기준).
  (예전: 3번 `SS.score_rows` 는 −log(p + 0.001), 7번 `LG.score_log` 는 log(max(p, 0.001)) 로 부호 · 하한이 달랐음.)
- 승률 채점(한 줄 = 한 경기, 무승부 뺌) — 브라이어 · 로그 손실(−log(max(그 결과에 준 확률, 0.001))), 기준선 둘과의 차이 ± 95 %(t 분포 · 경기, 11-28 — 예전 2 SE):
    늘 50 %  — 브라이어 0.25 · 로그 손실 0.693
    단순 기준 — 홈 팀에 '전년도 리그 홈 승률'(무승부 뺌), 원정 팀에 1 − 그 값(경기마다 같은 숫자 — 모형이 이보다 나아야 의미가 있음)
- 구간별 표 — 예측 승률 구간마다 경기 수 · 예측 평균 · 실제 승률 · 95 % 범위(Wilson).
  (사용자 10-27: 40 ~ 60 % 는 실책 · 투수 기용 등으로 갈려 운에 가깝고, 60 % 넘거나 40 % 밑도 무조건 맞는 건 아님 — 구간마다 예측 평균과 실제가 비슷한지만 봄)
이 모듈은 어떤 저장 열쇠에도 들어가지 않음(표 · 채점만 — 고쳐도 다시 계산 없음).
"""
import numpy as np
import pandas as pd
from scipy import stats

import _4_adjusted as AD          # 11-28 7번 점검 — 실제 승률 범위 = Wilson(`AD.wilson`)

FLOOR = 1e-3
BINS = (0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 1.0)


def lp(p):
    """−log(max(p, 0.001)) — 작을수록 좋음."""
    return float(-np.log(max(float(p), FLOOR)))


def _pdist(d, y):
    d = np.asarray(d, dtype=float)
    y = int(y)
    tot = d.sum()
    if tot <= 0:
        return 0.0
    return float(d[min(y, len(d) - 1)] / tot) if y >= 0 else 0.0


def score_rows(res, my):
    """`_4_season_sim.score_rows` 와 같은 표(한 줄 = 경기 · 방식, my 기준), 로그점수만 새 정의."""
    import _4_season_sim as SS
    t = SS.score_rows(res, my)
    lps, homes = [], []
    for g in res:
        my_home = g["홈"] == my
        ar, ao = (g["실제_홈"], g["실제_원정"]) if my_home else (g["실제_원정"], g["실제_홈"])
        for mode in ("bullpen", "starter", "actual"):
            m = g[mode]
            dm = m["분포"]["홈" if my_home else "원정"]; do = m["분포"]["원정" if my_home else "홈"]
            lps.append(lp(_pdist(dm, ar)) + lp(_pdist(do, ao)))
            homes.append("홈" if my_home else "원정")
    t["로그점수"] = lps
    t["홈"] = homes                                   # 우리 팀이 홈인가(승률 단순 기준에 씀)
    return t


def score_rows_all(res, my=None, teams=None):
    """`_4_league.score_rows_all` 와 같은 표(한 줄 = 경기 · 팀 · 방식), 로그점수만 새 정의."""
    import _4_league as LG
    t = LG.score_rows_all(res, my, teams)
    lps = []
    for g in res:
        for team in (g["원정"], g["홈"]):
            if teams and team not in teams:
                continue
            home = g["홈"] == team
            ar, ao = (g["실제_홈"], g["실제_원정"]) if home else (g["실제_원정"], g["실제_홈"])
            for mode in ("bullpen", "starter", "actual"):
                if mode not in g:
                    continue
                dm = g[mode]["분포"]["홈" if home else "원정"]; do = g[mode]["분포"]["원정" if home else "홈"]
                lps.append(lp(_pdist(dm, ar)) + lp(_pdist(do, ao)))
    t["로그점수"] = lps
    return t


def score_log(L, pa, season):
    """`_4_league.score_log`(7번 예측 기록 ↔ 실제)와 같은 표, 로그점수만 새 정의(작을수록 좋음)."""
    import _4_league as LG
    t = LG.score_log(L, pa, season)
    if not len(t):
        return t
    # LG.score_log 의 로그점수 = log(max(P득점, .001)) + log(max(P실점, .001)) → 부호만 바꾸면 새 정의와 같음(하한 같음)
    t["로그점수"] = -t["로그점수"]
    return t


def home_rate(pa, season):
    """그 시즌 리그 홈 승률(무승부 뺌). 그 시즌 경기가 없으면 None."""
    g = pa[pa.season == str(season)].drop_duplicates("game_id")
    if not len(g):
        return None
    h, a = g.final_home_score.astype(float), g.final_away_score.astype(float)
    w, l = int((h > a).sum()), int((h < a).sum())
    return w / max(w + l, 1)


def _one_per_game(SC, mode=None):
    x = SC if mode is None or "방식" not in SC else SC[SC.방식 == mode]
    if "홈" in x.columns and x["홈"].isin(["홈", "원정"]).any() and x.groupby("game_id").size().max() > 1:
        x = x[x["홈"] == "홈"]                       # 양 팀 줄이 다 있으면 홈 팀 줄 하나만(같은 경기 두 번 세지 않게)
    return x[x["승"].notna()].copy()


def win_report(SC, pa, prior, mode="bullpen", p_col="승확률"):
    """승률 채점 — 모형 vs 늘 50 % · 단순 기준(전년도 홈 승률). 한 줄 = 경기. 반환 (표, 설명 문자열)."""
    x = _one_per_game(SC, mode)
    if not len(x):
        return pd.DataFrame(), "끝난 경기 없음"
    hr = home_rate(pa, prior)
    hr = 0.5 if hr is None else hr
    if "홈" in x.columns and x["홈"].isin(["홈", "원정"]).any():
        is_home = x["홈"].eq("홈").to_numpy()
    else:
        is_home = np.ones(len(x), bool)                 # 홈 여부 열이 없으면 홈으로 봄(이 모듈의 score_rows · score_rows_all · score_log 는 늘 '홈' 열이 있음)
    p = x[p_col].astype(float).clip(0, 1).to_numpy()
    y = x["승"].astype(float).to_numpy()
    base = {"늘 50 %": np.full(len(x), 0.5), f"단순 기준(전년도 홈 승률 {hr:.3f})": np.where(is_home, hr, 1 - hr)}
    def bri(q): return (q - y) ** 2
    def ll(q): return -np.log(np.maximum(np.where(y == 1, q, 1 - q), FLOOR))
    rows = [{"예측": "모형", "경기": len(x), "브라이어": bri(p).mean(), "로그 손실": ll(p).mean(), "브라이어 차(모형 − 기준) ± 95 %(t)": "", "로그 손실 차 ± 95 %(t)": ""}]
    for nm, q in base.items():
        db, dl = bri(p) - bri(q), ll(p) - ll(q)
        se = lambda d: t95(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan     # 11-28 — 95 % 반폭(t 분포)
        rows.append({"예측": nm, "경기": len(x), "브라이어": bri(q).mean(), "로그 손실": ll(q).mean(),
                     "브라이어 차(모형 − 기준) ± 95 %(t)": f"{db.mean():+.4f} ± {se(db):.4f}", "로그 손실 차 ± 95 %(t)": f"{dl.mean():+.4f} ± {se(dl):.4f}"})
    note = "차이가 음수 = 모형이 그 기준보다 나음. ± 95 %(t 분포) 안이면 기준과 구분 안 됨(한 시즌 몇백 경기로는 승률 예측 차이가 잘 안 드러남)."
    return pd.DataFrame(rows).set_index("예측"), note


def t95(df):
    """95 % 범위의 t 값(자유도 df — 표본 · 경기 묶음 수 − 1). 11-28 7번 점검 — ± 를 상수 2 대신 t 분포로(통계 방법 1 '늘 t 분포'). df < 1 이면 NaN."""
    df = np.asarray(df, float)
    return np.where(df >= 1, stats.t.ppf(0.975, np.maximum(df, 1)), np.nan) if df.ndim else (float(stats.t.ppf(0.975, df)) if df >= 1 else np.nan)


def calib(SC, mode="bullpen", p_col="승확률", bins=BINS):
    """예측 승률 구간마다 — 경기 수 · 예측 평균 · 실제 승률 · 실제 승률 95 % 범위(Wilson — 11-28 7번 점검, 예전 ± 2SE 이항 근사)."""
    x = _one_per_game(SC, mode)
    if not len(x):
        return pd.DataFrame()
    x["구간"] = pd.cut(x[p_col].astype(float), list(bins), include_lowest=True)
    c = x.groupby("구간", observed=True).agg(경기=("승", "size"), 예측평균=(p_col, "mean"), 실제승률=("승", "mean"))
    lo, hi = AD.wilson(c.실제승률 * c.경기, c.경기)
    c["실제 95 % 아래(Wilson)"], c["실제 95 % 위(Wilson)"] = lo.to_numpy(), hi.to_numpy()
    return c

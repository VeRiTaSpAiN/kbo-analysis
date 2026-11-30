"""
포스트시즌 시험 결과를 시리즈별 · 경기별로 (5번 11부, 2026-10-16 사용자: '32경기를 한꺼번에 보지 말고 시리즈별 · 경기별로')
==================================================================================================================
8부(새 수축 비교) · 9부(3번 엔진) · 10부(3단계) 가 저장한 팀-경기 CSV 를 읽어 다시 계산 없이 나눠 봅니다.

시리즈 = 시즌 × 라운드(와일드카드 · 준플레이오프 · 플레이오프 · 한국시리즈). 경기 = 그 시리즈의 1차전, 2차전 …
통계적으로 짚을 점: 시리즈 하나는 2 ~ 5경기(팀-경기 4 ~ 10개)라 시리즈끼리의 차이 · 시리즈 안의 설정 비교는 거의 다 우연 범위입니다
(경기 득점 표준편차 약 3점 → 5경기 평균의 SE 약 1.3점). 시리즈별 표는 '어디서 크게 빗나갔나' 를 보는 진단용이고,
설정을 고르는 판정은 경기를 모두 모은 짝 비교(8 · 9 · 10부)로 합니다.
"""

import numpy as np
import pandas as pd

ROUND_ORDER = {"5위 결정전": 0, "와일드카드": 1, "준플레이오프": 2, "플레이오프": 3, "한국시리즈": 4}


def _series(d):
    d = d[~d["game_id"].astype(str).str[:4].isin(["6666"])].copy()     # 5위 결정전은 포스트시즌이 아님(사용자 10-16)
    d["시즌"] = d["시즌"].astype(str)
    d["_r"] = d["라운드"].map(ROUND_ORDER).fillna(9)
    teams = d.groupby(["시즌", "라운드"])["팀"].agg(lambda s: " · ".join(sorted(set(s))))
    d["시리즈"] = [f"{s} {r} ({teams[(s, r)]})" for s, r in zip(d["시즌"], d["라운드"])]
    g = d.drop_duplicates(["시즌", "라운드", "game_id"]).sort_values(["시즌", "_r", "날짜", "game_id"])
    no = {gid: i + 1 for _, x in g.groupby(["시즌", "라운드"]) for i, gid in enumerate(x["game_id"])}
    d["차전"] = d["game_id"].map(no)
    return d


def _win(x):
    """팀-경기 행 → 승 예측 맞춤(승률 > 0.5 와 실제 승 · 무승부 제외) · 브라이어."""
    a, b = ("승패득점", "승패실점") if "승패득점" in x else ("실제득점", "실제실점")     # 자책 기준 표도 승패는 실제 결과
    y = np.where(x[a] > x[b], 1.0, np.where(x[a] < x[b], 0.0, np.nan))
    p = x["승률"].to_numpy(float) if "승률" in x else np.full(len(x), np.nan)
    ok = ~np.isnan(y) & ~np.isnan(p)
    hit = ok & (np.abs(p - 0.5) > 1e-9)                              # 승률이 딱 50 % 면 예측 없음(맞춤에서만 뺌)
    return pd.Series({"승패 맞춤": float(((p > 0.5) == (y == 1))[hit].mean()) if hit.any() else np.nan,
                      "브라이어": float(((p - y) ** 2)[ok].mean()) if ok.any() else np.nan})


def series_table(d, by, ops=("예측 운용", "실제 운용")):
    """시리즈 × by(단계 · 변형) — 경기 수 · 예상 / 실제 득점 · 편향 · 로그점수 · CRPS · 승패 맞춤 · 브라이어(팀-경기 평균)."""
    d = _series(d[d["투수운용"].isin(ops)])
    rows = []
    for (srs, b), x in d.groupby(["시리즈", by], sort=False):
        r = {"시리즈": srs, by: b, "경기": x["game_id"].nunique(), "예상득점": x["예상득점"].mean(), "실제득점": x["실제득점"].mean(),
             "편향(실제−예상)": (x["실제득점"] - x["예상득점"]).mean(), "로그점수": x["로그점수"].mean(), "CRPS": x["CRPS"].mean()}
        r.update(_win(x).to_dict())
        rows.append(r)
    t = pd.DataFrame(rows)
    key = d.drop_duplicates("시리즈").set_index("시리즈")[["시즌", "_r"]]
    t = t.join(key, on="시리즈").sort_values(["시즌", "_r", by]).drop(columns=["시즌", "_r"])
    return t.round(3)


def game_table(d, by, ops=("예측 운용", "실제 운용")):
    """경기별 — 시리즈 · 차전 · 날짜 · 원정 @ 홈 · 실제 점수, by 값마다 홈 승률 · 예상 점수(원정 : 홈) · 로그점수(두 팀 합).
    엔진 기준으로 바꾼 표(`_4_base_runs.as_base`, '승패득점' 열 있음)면 '실제' = 실제 경기 점수, '엔진 기준' 열을 따로(10-26 —
    예전엔 '실제' 칸에 엔진 기준 득점을 정수로 잘라 보여 줘 PO 1차전 KIA 5 : 1 이 '4 : 1' 로 보였음)."""
    d = _series(d[d["투수운용"].isin(ops)])
    h = d[d["홈원정"] == "홈"].copy()
    a = d[d["홈원정"] == "원정"][["game_id", by, "예상득점", "로그점수"]].rename(columns={"예상득점": "원정예상", "로그점수": "원정로그"})
    h = h.merge(a, on=["game_id", by])
    h["경기"] = h["상대"] + " @ " + h["팀"]
    if "승패득점" in h:
        h["실제"] = h["승패실점"].astype(int).astype(str) + " : " + h["승패득점"].astype(int).astype(str)
        h["엔진 기준"] = h["실제실점"].astype(float).map("{:.2f}".format) + " : " + h["실제득점"].astype(float).map("{:.2f}".format)
        keys = ["시리즈", "차전", "날짜", "경기", "실제", "엔진 기준"]
    else:
        h["실제"] = h["실제실점"].astype(int).astype(str) + " : " + h["실제득점"].astype(int).astype(str)
        keys = ["시리즈", "차전", "날짜", "경기", "실제"]
    h["예상"] = h["원정예상"].round(3).astype(str) + " : " + h["예상득점"].round(3).astype(str)
    h["홈승률"] = h["승률"].round(3)
    h["로그점수"] = (h["로그점수"] + h["원정로그"]).round(3)
    w = h.pivot_table(index=keys, columns=by, values=["홈승률", "예상", "로그점수"], aggfunc="first")
    w = w.swaplevel(0, 1, axis=1).sort_index(axis=1, level=0)
    rk = h.drop_duplicates("시리즈").set_index("시리즈")[["시즌", "_r"]]
    w = w.reset_index()
    w.columns = [c if isinstance(c, str) else (c[0] if not c[1] else f"{c[0]} {c[1]}") for c in w.columns]
    w = w.join(rk, on="시리즈").sort_values(["시즌", "_r", "차전"]).drop(columns=["시즌", "_r"])
    return w.set_index(keys)

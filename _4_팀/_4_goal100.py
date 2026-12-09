"""
100승 목표 — 무엇이 얼마나 모자란가
====================================
(4번 노트북 `_4_goal_100wins` — 옛 `_12_goal_100wins`)

한 시즌 100승 44패(승률 .694)를 **득점 · 실점으로 번역**하고, 팀의 지금 위치와의 차이를 부문 · 선수로 나눕니다.

    import _2_kbo_pitching as KP, _4_goal100 as G
    box = KP.build_boxscores("raw", season=["2024", "2025", "2026"])
    PA  = G.pa_tables(["2024", "2025", "2026"])        # 경기마다 구장 · 타자마다 RE24 · 타석마다 RE24
    tg  = G.team_games(box, PA["games"])               # 팀-경기 한 줄
    ts  = G.add_park(G.season_table(tg), G.park_factors(tg))   # 팀-시즌 한 줄 + 구장 계수
    fit = G.fit_exponent(ts)                           # 피타고리안 지수

쓰는 식
-------
    기대 승률 = 득점^x / (득점^x + 실점^x)          (피타고리안, x 는 그 리그 자료에 맞춘 지수)
    목표 승률 p 에 필요한 득실비(득점 ÷ 실점) = (p / (1 − p))^(1/x)

**득점 · 실점 = 실책을 뺀 점수(2026-10-21 사용자).** 실점 = 우리 투수들의 자책, 득점 = 그 경기 상대 투수들의 자책 합.
양쪽을 같이 바꿔야 리그 전체 득점 = 실점이 되어 평균 팀의 기대 승률이 .500 입니다(실점만 자책으로 바꾸면 득점에 남은 상대 실책 몫 때문에
.54 근처로 치우침). 승패는 실제 경기 결과 그대로이고, 실책이 낀 점수까지 넣은 실제 득점 · 실점은 '실제 득점' · '실제 실점' 열로 남깁니다
— `basis_compare` 가 세 방식(실제 · 실점만 자책 · 양쪽 자책)의 치우침과 승수 오차를 나란히 보여 줍니다.

선수 가치(6 · 10부, 10-21) = 9번 노트북 보정 성적 ④(공 + 카운트 × 상대 — 타자 '반대', 투수 '공1 실투책임')를 그 시즌 결과별
득점가치(그 결과 타석들의 RE24 평균, 리그 평균 타석 = 0)로 센 값. 비교 기준 = **같은 자리 선수**(타자 = 그 시즌 선발로 가장 많이 나간
포지션, 투수 = 선발 · 구원)와 **LG 대체 선수**(같은 자리의 LG 비주전). 12부 = 3번 엔진으로 2026 144경기를 실제 라인업 · 실제 투수 운용으로
굴린 승수(LG 선수 = ④ 확률, 상대 = 그 시즌 기록 그대로) — `engine_*`.

운의 크기
---------
144경기 승수는 진짜 실력이 같아도 표준편차 약 6승만큼 흔들립니다(이항분포). 그래서 '100승을 했는가' 는 실력만으로
정해지지 않고, 진짜 실력 승률이 정확히 .694 여도 100승 이상은 절반쯤입니다 — `goal_prob`.
득실점이 말하는 기대 승수와 실제 승수의 차이(초과 승)는 대부분 다음 해로 이어지지 않습니다.

구장
----
잠실처럼 점수가 덜 나는 구장을 홈으로 쓰면 타선은 실제보다 약해 보이고 투수는 좋아 보입니다. 승패(득실비)에는 양쪽이
같이 걸려 영향이 없지만, **부문을 나눠 리그 평균 · 다른 팀과 견줄 때**는 구장을 걷어 내야 합니다 — `park_factors`.
"""

import hashlib
import inspect
import _1_auto as AUTO            # 12-05 사용자 답 4 · 12-04 14번 — ④ 보정 열쇠(`adj_code`)가 타석표 규칙 코드를 모듈을 넘나들며 따라가게(`AUTO.calc_hash`)
import math
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd

import _3_re24 as RE
try:
    import _4_engine_cfg as ECFG_M     # 12-05 사용자 — 3번 설정 숫자(`cfg_from_nb3`)
except ImportError as _e:              # 리뷰 — .gitignore 파일이라 다른 PC · 클론에는 없을 수 있음
    raise ImportError("`_4_팀/_4_engine_cfg.py`(엔진 설정 숫자 — .gitignore 대상)가 없습니다. C:\\KBO 의 그 파일을 같은 자리에 복사하세요") from _e
import _4_adjusted as _adj        # 11-22 — 승률(9.21(a) · 리그규정 제2조)도 `_4_adjusted.kbo_rate`(분수 그대로) — round() 는 짝수 쪽 반올림
import _digits
import _4_ver as VER            # 11-30 — 엔진 제외 판정표(`VER.exc_table`) · 모듈 맨 위 import(계산 함수 지문이 따라가게)
import _4_csv_stamp as CSV_STAMP   # 12-04 사용자 5 — '④ 에 없는 값' 이 읽는 2번 CSV 마다 만든 코드 지문 견주기(다르면 경고 줄 + 알림 CSV, 계속 돎)

TEAM_NAME = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG",
             "SS": "삼성", "WO": "히어로즈"}
GAMES = 144
BOX_COLS = ["game_id", "game_date", "season", "team", "opp", "side", "pcode", "name", "role", "outs", "er", "run",
            "team_score", "opp_score"]


# ------------------------------------------------------------ 경기 · 시즌 표
def _keep_games(d, games):
    """games(쓸 game_id 목록 — `_1_refresh.game_ids`)가 있으면 그 경기만. None 이면 그대로."""
    if games is None:
        return d
    return d[d["game_id"].astype(str).isin(set(map(str, games)))].reset_index(drop=True)


def _drop_exc_games(d):
    """11-30 사용자 — 엔진 제외 판정표(`판정표/엔진제외_경기등판.csv`)의 '경기째' 경기를 득점 가치 재료에서 통째로 뺌(기대득점 표 · 결과별 값 · 선수 합계).
    등판 단위(헤드샷 퇴장 다음 투수)는 그대로 둠. 이 표를 쓰는 저장 열쇠에는 `VER.exc_stamp()` 를 넣을 것."""
    ex = set(VER.exc_table()["games"])
    return d[~d["game_id"].astype(str).isin(ex)].reset_index(drop=True) if ex else d


def pa_tables(seasons, folder=".", verbose=True, games_keep=None):
    """투구 기록(`kbo_{시즌}_regular.csv`) → dict
    games : 경기마다 구장 (game_id · 구장)
    bat   : 타자-시즌-팀마다 타석 · RE24(리그 기대득점 표로 채점 — 같은 상황의 리그 평균 타자보다 몇 점, `_3_re24`)
    lg    : 시즌마다 리그 타석 · 득점(타석당 득점)
    re    : 타석마다 RE24(시즌 · game_id · pa_no · RE24 · _last) — 결과별 득점가치(`event_values`)를 재는 데(_last = 3아웃 전에 끝난 반이닝, 11-28)
    games_keep: 쓸 경기 목록(기록 갱신 간격 — `_1_refresh.game_ids`). None 이면 파일의 경기 전부."""
    games, bat, lg, rep = [], [], [], []
    for sn in map(str, seasons):
        d = pd.read_csv(os.path.join(folder, f"kbo_{sn}_regular.csv"), low_memory=False)
        d = _keep_games(d, games_keep)
        d["season"] = d["season"].astype(int).astype(str)
        _g = d.drop_duplicates("game_id")                    # 경기 · 구장 목록은 전부(실제 있었던 경기)
        games.append(pd.DataFrame({"game_id": _g.game_id.to_numpy(), "구장": VER.park_names(_g.stadium, _g.game_date)}))   # 12-02 사용자 — 옛 대전 · 한밭 = '한밭' · 새 구장 = '대전 볼파크'(`_4_ver.park_name`)
        d = _drop_exc_games(d)                                # 11-30 — 득점 가치 재료에서 '경기째' 5경기 뺌
        pa = RE.pa_states(d, season=sn, verbose=False)
        res = RE.re24(pa, RE.re_table(pa, verbose=False), verbose=False).dropna(subset=["RE24"])
        b = res.groupby(["bat_team", "batter_code"]).agg(타자=("batter_name", "last"), 타석=("RE24", "size"),
                                                         RE24=("RE24", "sum")).reset_index()
        b = b.rename(columns={"bat_team": "팀", "batter_code": "코드"})
        b["코드"] = b["코드"].astype(str)
        dup = b.groupby(["팀", "타자"])["코드"].transform("nunique") > 1          # 같은 팀 동명이인은 코드 뒷자리를 붙임
        b["타자"] = np.where(dup, b["타자"] + "(" + b["코드"].str[-4:] + ")", b["타자"])
        b.insert(0, "시즌", sn)
        bat.append(b)
        lg.append({"시즌": sn, "타석": int(len(res)), "득점": float(res["_runs"].sum())})
        rep.append(pd.DataFrame({"시즌": sn, "game_id": res["game_id"].astype(str).to_numpy(), "pa_no": res["pa_no"].astype(float).to_numpy(),
                                 "RE24": res["RE24"].astype(float).to_numpy(),
                                 "_last": res["_last"].astype(bool).to_numpy()}))     # 11-28 사용자 — 3아웃 전에 끝난 반이닝(끝내기 · 콜드) 표시, `event_values` 가 뺌
        if verbose:
            print(f"  {sn}: {d['game_id'].nunique():,}경기 · {len(res):,}타석")
    lg = pd.DataFrame(lg)
    lg["타석당 득점"] = lg["득점"] / lg["타석"]
    return {"games": pd.concat(games, ignore_index=True), "bat": pd.concat(bat, ignore_index=True), "lg": lg,
            "re": pd.concat(rep, ignore_index=True)}


def team_games(box, games=None, eng=None):
    """박스스코어(`_2_kbo_pitching.build_boxscores`) → 팀-경기 한 줄.
    열: 시즌 game_id 날짜 팀 상대 홈원정 (구장) 득점 실점 자책 비자책 득점자책 · 아웃(잡은 아웃) · 선발/구원 아웃 · 실점 · 자책 · 승 패 무 한점차.
    득점자책 = 그 경기 상대 투수들의 자책 합(우리 득점 중 실책이 끼지 않은 점수 — 10-21 '실책 뺀 득점').
    games(`pa_tables` 의 games — game_id · 구장)를 주면 구장 열이 붙습니다(`park_factors` 용).
    자책 = KBO 팀 자책(게임센터 리뷰 투수 표 TOTAL 줄 — `_4_er.kbo_team_er`, 11-14 사용자). 표에 없는 경기는 예전처럼 그 경기 투수들의 자책 합
      (투수 합은 9.16⒤ 때문에 팀 자책보다 큼 — 시즌 리그 합 10 ~ 46점). '투수자책합' 열 = 예전 값. 구원자책 = 팀 자책 − 선발자책. 비자책 = 실점 − 자책.
    투수들의 실점 합 = 그 경기 실점입니다(2024 ~ 2026 4,298 팀-경기 전부 일치).
    eng(`engine_basis_season` 의 표 — game_id · 팀 · 엔진기준득점, 11-14)을 주면 엔진득점 · 엔진실점(= 상대의 엔진득점) · 선발엔진 · 구원엔진 열이 붙습니다.
      엔진 기준 실점을 선발 · 구원에 나누는 법 = 그 경기 공식 실점 비율(선발실점 ÷ 투수실점). 공식 실점이 0 인 경기는 잡은 아웃 비율."""
    b = box.copy()
    b["팀"] = b["team"].map(TEAM_NAME).fillna(b["team"])
    b["상대"] = b["opp"].map(TEAM_NAME).fillna(b["opp"])
    sp = (b["role"] == "선발").to_numpy()
    b["_so"], b["_sr"], b["_se"] = np.where(sp, b["outs"], 0), np.where(sp, b["run"], 0), np.where(sp, b["er"], 0)
    g = b.groupby(["season", "game_id", "팀"], sort=False).agg(
        날짜=("game_date", "first"), 상대=("상대", "first"), 홈원정=("side", "first"),
        득점=("team_score", "first"), 실점=("opp_score", "first"), 자책=("er", "sum"), 아웃=("outs", "sum"),
        선발아웃=("_so", "sum"), 선발실점=("_sr", "sum"), 선발자책=("_se", "sum"), 투수실점=("run", "sum"),
        투수수=("pcode", "nunique")).reset_index().rename(columns={"season": "시즌"})
    g["시즌"] = g["시즌"].astype(str)
    g["홈원정"] = g["홈원정"].map({"home": "홈", "away": "원정"})
    g["투수자책합"] = g["자책"]
    import _4_er as _ER                                       # 11-14 — 팀 자책은 KBO TOTAL(없는 경기는 투수 합 그대로)
    _K = _ER.kbo_team_er()
    if _K:
        g["자책"] = [_K.get((gid, tm), e) for gid, tm, e in zip(g["game_id"], g["팀"], g["자책"])]
    g["비자책"] = g["실점"] - g["자책"]
    g["구원아웃"] = g["아웃"] - g["선발아웃"]
    g["구원실점"] = g["투수실점"] - g["선발실점"]
    g["구원자책"] = g["자책"] - g["선발자책"]
    er_of = g.set_index(["game_id", "팀"])["자책"]
    g["득점자책"] = er_of.reindex(list(zip(g["game_id"], g["상대"]))).to_numpy()
    g["승"] = (g["득점"] > g["실점"]).astype(int)
    g["패"] = (g["득점"] < g["실점"]).astype(int)
    g["무"] = (g["득점"] == g["실점"]).astype(int)
    g["한점차"] = ((g["득점"] - g["실점"]).abs() == 1).astype(int)
    if games is not None:
        g["구장"] = g["game_id"].map(games.drop_duplicates("game_id").set_index("game_id")["구장"])
    if eng is not None:                                       # 11-14 — 엔진 기준 득점(3번 채점과 같은 기준)
        e = eng.drop_duplicates(["game_id", "팀"]).set_index(["game_id", "팀"])["엔진기준득점"]
        g["엔진득점"] = e.reindex(list(zip(g["game_id"], g["팀"]))).to_numpy(float)
        g["엔진실점"] = e.reindex(list(zip(g["game_id"], g["상대"]))).to_numpy(float)
        share = np.where(g["투수실점"] > 0, g["선발실점"] / g["투수실점"].where(g["투수실점"] > 0, 1), g["선발아웃"] / g["아웃"].where(g["아웃"] > 0, 1))
        g["선발엔진"] = g["엔진실점"] * share
        g["구원엔진"] = g["엔진실점"] - g["선발엔진"]
    return g


def season_table(tg, basis="자책"):
    """팀-시즌 한 줄 — 승패 · 득점 · 실점 · 자책 · 비자책 · 선발/구원 · 한 점 차 성적 · 리그 평균 대비 지수.
    basis='엔진'(11-14 사용자 — 이 노트북의 기준) — **득점 · 실점 = 엔진 기준 득점**(`_4_base_runs` — 실책 · 폭투 · 포일 · 보크로 생긴 진루 · 득점을 지우고
      견제사를 되돌린 득점, 3번 채점과 같은 기준. tg 에 엔진득점 · 엔진실점 열이 있어야 함). 선발 · 구원 몫 = 선발엔진 · 구원엔진. '기준' 열에 적어 둠.
    basis='자책'(10-21 사용자, 예전 기준) — **득점 = 상대 투수 자책 합, 실점 = 우리 투수 자책**(양쪽 모두 실책 뺀 점수). 실책이 낀 점수까지 넣은
    실제 점수는 '실제 득점' · '실제 실점' 열에 남습니다. basis='실제' 면 득점 · 실점 = 실제 점수(예전 방식).
    득점지수 = 팀 경기당 득점 ÷ 그해 리그 경기당 득점(1 보다 크면 평균보다 많이 냄), 실점지수도 같은 식(1 보다 작으면 평균보다 덜 줌).
    해마다 리그 득점 수준이 달라서(2024 5.4점 · 2025 4.7점) 시즌끼리는 지수로 견줍니다."""
    x = tg.assign(한점승=tg["승"] * tg["한점차"], 한점패=tg["패"] * tg["한점차"])
    cols = ["승", "패", "무", "득점", "실점", "자책", "비자책", "득점자책", "아웃", "선발아웃", "선발실점", "선발자책", "구원아웃", "구원실점",
            "구원자책", "한점승", "한점패"]
    cols = cols + [c for c in ("엔진득점", "엔진실점", "선발엔진", "구원엔진") if c in x.columns]
    t = x.groupby(["시즌", "팀"])[cols].sum().reset_index()
    t.insert(2, "경기", x.groupby(["시즌", "팀"]).size().to_numpy())
    t["실제 득점"], t["실제 실점"] = t["득점"], t["실점"]
    t["상대 비자책"] = t["실제 득점"] - t["득점자책"]
    if basis == "자책":
        t["득점"], t["실점"] = t["득점자책"], t["자책"]
    elif basis == "엔진":
        t["득점"], t["실점"] = t["엔진득점"], t["엔진실점"]
    t["기준"] = basis
    t["승률"] = t["승"] / (t["승"] + t["패"])
    t["득점/G"], t["실점/G"] = t["득점"] / t["경기"], t["실점"] / t["경기"]
    t["득실비"] = t["득점"] / t["실점"]
    lg = t.groupby("시즌")["득점"].transform("sum") / t.groupby("시즌")["경기"].transform("sum")
    t["리그득점/G"] = lg
    t["득점지수"], t["실점지수"] = t["득점/G"] / lg, t["실점/G"] / lg
    return t


# ------------------------------------------------------------ 피타고리안
def pythag(rs, ra, x):
    """기대 승률 = 득점^x / (득점^x + 실점^x)."""
    rs, ra = np.asarray(rs, float), np.asarray(ra, float)
    return rs ** x / (rs ** x + ra ** x)


def need_ratio(wpct, x):
    """승률 wpct 에 필요한 득실비(득점 ÷ 실점)."""
    return (wpct / (1.0 - wpct)) ** (1.0 / x)


def tie_rate(ts, team=None, season=None):
    """무승부 비율(무 ÷ 경기) — 11-01 사용자: 실제 시즌 = 그 팀 그 시즌 비율, 가상(다음 해 · 일반) = 리그 평균(ts 전체 시즌).
    team · season 을 주면 그 팀-시즌, 안 주면 ts 전체의 리그 평균."""
    q = ts if team is None else ts[(ts["팀"] == team) & (ts["시즌"] == season)]
    return float(q["무"].sum() / q["경기"].sum())


def goal_wpct(goal, games, tie=0.0):
    """goal 승에 필요한 **결정 경기(승 + 패) 승률** — 무승부 비율 tie 만큼 결정 경기가 줄어듦(11-01). 예: 100승 · 무 3 → 100 ÷ 141."""
    return goal / (games * (1.0 - tie))


def fit_exponent(ts, lo=1.2, hi=2.8, step=0.005, n_boot=2000, seed=0, ra_col="실점", rs_col="득점"):
    """피타고리안 지수를 팀-시즌 승률에 맞춥니다 — 결정 경기(승 + 패) 수를 무게로 한 제곱오차 최소(격자 탐색).
    반환 dict: x(지수) · x_se(팀-시즌을 복원추출한 표준오차) · x_lo/x_hi(95% 범위) · rmse_w(144경기 승수로 본 오차) ·
              n(팀-시즌 수) · mean_exp(평균 기대 승률 — .500 이어야 치우침이 없음) · pat_rmse_w(지수 = (양 팀 경기당 득점)^0.287 일 때의 오차).
    rs_col · ra_col 로 득점 · 실점 자리에 넣을 열을 고릅니다(`basis_compare` 용 — 기본은 ts 의 득점 · 실점)."""
    xs = np.arange(lo, hi + 1e-9, step)
    w = (ts["승"] + ts["패"]).to_numpy(float)
    y = ts["승률"].to_numpy(float)
    rs, ra = ts[rs_col].to_numpy(float), ts[ra_col].to_numpy(float)
    pred = rs[:, None] ** xs / (rs[:, None] ** xs + ra[:, None] ** xs)
    E = w[:, None] * (pred - y[:, None]) ** 2
    k = int(E.sum(0).argmin())
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(len(y), np.full(len(y), 1.0 / len(y)), size=n_boot).astype(float)
    xb = xs[(cnt @ E).argmin(1)]
    p = pred[:, k]
    pat = ((ts[rs_col] + ts[ra_col]) / ts["경기"]).to_numpy(float) ** 0.287
    p_pat = rs ** pat / (rs ** pat + ra ** pat)
    return {"x": float(xs[k]), "x_se": float(xb.std(ddof=1)), "x_lo": float(np.quantile(xb, 0.025)),
            "x_hi": float(np.quantile(xb, 0.975)), "rmse_w": float(np.sqrt(np.mean((p - y) ** 2)) * GAMES), "n": int(len(y)),
            "mean_exp": float(p.mean()), "pat_rmse_w": float(np.sqrt(np.mean((p_pat - y) ** 2)) * GAMES)}


def x_of(x, season=None):
    """지수(또는 시즌마다 다른 값) 고르기 — x 가 {시즌: 값, "합": 합친 값} 이면 그 시즌 값(없는 시즌 · season=None 은 '합'), 숫자면 그대로.
    11-14 사용자 "지수도 시즌별" — 지난 시즌 표는 그 시즌 지수로, 다음 해 · 가상 표는 합친 지수로."""
    if isinstance(x, dict):
        return float(x.get(str(season), x["합"])) if season is not None else float(x["합"])
    return float(x)


def fit_by_season(ts, **kw):
    """피타고리안 지수를 **시즌마다 따로**(그 시즌 10 팀) + 전 시즌을 합쳐('합') 맞춤(11-14 사용자 "지수도 시즌별").
    반환 {"합": fit, "2022": fit, …} — 각 fit 은 `fit_exponent` 의 dict. '합' 에는 rmse_w_시즌별(팀-시즌마다 그 시즌 지수로 본 기대 승률의
    승수 오차 — 전 팀-시즌)도 넣음. 한 시즌은 10 팀뿐이라 시즌 지수의 범위는 넓습니다(표의 95% 범위를 같이 볼 것)."""
    out = {"합": fit_exponent(ts, **kw)}
    rs_col, ra_col = kw.get("rs_col", "득점"), kw.get("ra_col", "실점")
    err = []
    kws = {"lo": 0.8, "hi": 4.0, **kw}                         # 한 시즌 지수는 넓게 흔들리므로 탐색 범위를 넓힘(범위 끝에 걸리지 않게)
    for sn, t in ts.groupby("시즌"):
        f = fit_exponent(t, **kws)
        out[str(sn)] = f
        err.append(np.asarray(pythag(t[rs_col], t[ra_col], f["x"]), float) - t["승률"].to_numpy(float))
    out["합"]["rmse_w_시즌별"] = float(np.sqrt(np.mean(np.concatenate(err) ** 2)) * GAMES)
    return out


def runs_per_win(rpg, x, games=GAMES):
    """승 1개에 드는 득실차(점) — 득점 = 실점 = 리그 평균 근처에서의 기울기. rpg = 리그의 팀 경기당 득점."""
    return 4.0 * rpg / x


def p_at_least(n, k, p):
    """n 경기에서 k 승 이상일 확률 — 경기마다 이길 확률 p, 서로 독립(이항분포). 무승부가 있으면 p = 결정 경기 승률 × (1 − 무승부 비율)을 넘김(11-01)."""
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def p_at_least_normal(k, mean, sd):
    """평균 mean · 표준편차 sd 인 정규분포로 본 k 승 이상일 확률(k − 0.5 이상 — 연속성 보정)."""
    return float(0.5 * math.erfc((k - 0.5 - mean) / (sd * math.sqrt(2.0))))


def goal_prob(goal=100, games=GAMES, ps=(0.55, 0.60, 0.64, 0.66, 0.68, 0.694, 0.72, 0.74), x=1.9, tie=0.0):
    """진짜 실력 승률(결정 경기 승률)별 — 기대 승수 · 승수 표준편차 · goal 승 이상일 확률 · 그 실력에 필요한 득실비.
    tie = 무승부 비율(11-01 — 리그 평균): 경기마다 이길 확률 = 승률 × (1 − tie)."""
    rows = []
    for p in ps:
        q = p * (1.0 - tie)
        rows.append({"진짜 실력 승률": round(p, 3), "기대 승수": round(games * q, 3),
                     "승수 표준편차": round(math.sqrt(games * q * (1 - q)), 3),
                     f"{goal}승 이상 확률%": round(p_at_least(games, goal, q) * 100, 2),
                     "필요 득실비": round(need_ratio(p, x), 3)})
    return pd.DataFrame(rows)


def basis_compare(ts):
    """득점 · 실점 자리에 무엇을 넣느냐 — 방식마다 그 방식에 맞춘 지수 · 평균 기대 승률(치우침) · 승수 오차(144경기).
    ① 실제 득점 · 실제 실점(실책이 낀 점수 포함)  ② 실점만 자책(득점은 실제 — 치우침이 생김)  ③ 양쪽 자책(득점 = 상대 투수 자책 합, 10-21 사용자 — 이 노트북의 기준)
    승패는 실책이 낀 점수까지로 갈리므로 ③ 의 승수 오차는 ① 보다 조금 큽니다 — 그 차이가 '실책 몫을 뺀 대가' 입니다."""
    y = ts["승률"].to_numpy(float)
    eng = "엔진득점" in ts.columns
    cases = [("① 실제 득점 · 실제 실점", "실제 득점", "실제 실점"), ("② 실점만 자책 (득점은 실제)", "실제 득점", "자책"),
             ("③ 양쪽 자책" + (" (예전 기준)" if eng else " (이 노트북의 기준)"), "득점자책", "자책")]
    if eng:                                                   # 11-14 — 엔진 기준 득점(3번 채점과 같은 기준)
        cases.append(("④ 양쪽 엔진 기준 득점 (이 노트북의 기준)", "엔진득점", "엔진실점"))
    rows = []
    for name, rc, ac in cases:
        f = fit_exponent(ts, rs_col=rc, ra_col=ac, n_boot=10)
        p = pythag(ts[rc].to_numpy(float), ts[ac].to_numpy(float), f["x"])
        rows.append({"방식": name, "지수(그 방식에 맞춤)": round(f["x"], 3), "평균 기대 승률": round(float(p.mean()), 3),
                     "평균 치우침(승/144)": round(float((p - y).mean()) * GAMES, 3),
                     "승수 오차 RMSE(승/144)": round(float(np.sqrt(np.mean((p - y) ** 2))) * GAMES, 3),
                     "리그 득점 합 − 실점 합": int(round(ts[rc].sum() - ts[ac].sum()))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 팀의 지금 위치
def team_status(ts, team, x, resid_sd, goal=100, games=GAMES):
    """그 팀의 시즌마다 — 승패 · 득점 · 실점(ts 의 기준 — 기본은 실책 뺀 점수) · 실제 득점 · 실제 실점 · 득실비 · 기대 승수 · 초과 승 · 한 점 차 성적 · 목표까지의 거리.
    초과 승 = 144경기로 환산한 실제 승 − 득실점 기대 승. 11-01(사전점검 A-6) — 실제 승 = 승 ÷ 경기 × 144(예전 승 ÷ (승 + 패) × 144 는 무승부 팀을
    1 ~ 2승 부풀림), 기대 승 = 기대 승률 × (승 + 패) ÷ 경기 × 144(같은 무승부 비율을 빼고 견줌). resid_sd(리그 팀-시즌의 그 차이 표준편차, `fit_exponent` 의 rmse_w)로 나눈 값이
    ±2 안이면 운으로 설명되는 범위입니다. 필요 득실차 = 지금 득점 + d, 실점 − d 로 목표 득실비를 맞추는 d 의 두 배
    (목표 득실비 = 그 시즌 무승부 비율로 goal 승이 되는 결정 경기 승률의 득실비, 11-01)."""
    q = ts[ts["팀"] == team].sort_values("시즌")
    rows = []
    for r in q.itertuples(index=False):
        d = dict(zip(q.columns, r))
        xs = x_of(x, d["시즌"])                              # 11-14 — 그 시즌 지수(x 가 시즌별 dict 일 때)
        need = need_ratio(goal_wpct(goal, games, d["무"] / d["경기"]), xs)     # 11-01 — 그 시즌 무승부 비율로 goal 승
        k = games / d["경기"]
        rs, ra = d["득점"] * k, d["실점"] * k
        exp = float(pythag(rs, ra, xs))
        dr = (d["승"] + d["패"]) / d["경기"]                  # 11-01 — 결정 경기 비율(무승부 뺌)
        w_act, w_exp = d["승"] / d["경기"] * games, exp * dr * games
        dd = (need * ra - rs) / (1 + need)
        rows.append({"시즌": d["시즌"], "경기": d["경기"], "승": d["승"], "패": d["패"], "무": d["무"], "승률": _adj.kbo_rate(_adj.Fraction(int(d["승"]), int(d["승"] + d["패"]))) if d["승"] + d["패"] else np.nan,
                     "득점": d["득점"], "실점": d["실점"], "실제 득점": d.get("실제 득점", d["득점"]), "실제 실점": d.get("실제 실점", d["실점"]),
                     "비자책(실점 쪽)": d["비자책"], "상대 비자책(득점 쪽)": d.get("상대 비자책", np.nan),
                     "득점지수": round(d["득점지수"], 3), "실점지수": round(d["실점지수"], 3), "득실비": round(d["득실비"], 3),
                     "지수": round(xs, 3), "기대 승률": round(exp, 3), f"기대 승({games})": round(w_exp, 3), f"실제 승({games} 환산)": round(w_act, 3),
                     "초과 승": round(w_act - w_exp, 3), "초과 승 ÷ 표준편차": round((w_act - w_exp) / x_of(resid_sd, d["시즌"]), 3),
                     "한 점 차": f"{d['한점승']}승 {d['한점패']}패",
                     f"{goal}승 필요 득실비": round(need, 3), "필요 득실차 증가(점)": round(2 * dd),
                     "= 득점 +": round(dd), "실점 −": round(dd)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 구장
def park_factors(tg, n_boot=2000, seed=0):
    """구장의 득점 환경과 팀-시즌마다의 **구장 계수** — 그 팀이 한 시즌 치른 구장들이 리그 평균 구장보다 점수가 몇 배 나는 곳이었나.

    구장 S 의 득점 비 r = (S 에서 열린 경기의 양 팀 합계 득점/경기) ÷ (S 를 홈으로 쓰는 팀이 **다른 구장**에서 치른 경기의 같은 값).
        같은 팀들의 안 · 밖 경기를 견주므로 팀 전력은 상쇄됩니다. 같은 구장을 홈으로 쓰는 두 팀(LG · 두산)끼리의 경기는 뺍니다
        (밖 경기가 없는 대진이라 상대 구성이 달라짐). tg 에 있는 시즌을 전부 합쳐 구합니다 — 한 시즌(홈 약 70경기)으로는 오차가 ±0.07 ~ 0.08.
        구장 이름이 바뀌면(한화 2024 한밭 → 2025 대전 볼파크(12-02 — 구장 이름은 `_4_ver.park_name`: 옛 대전 · 한밭 = '한밭')) 다른 구장으로 따로 구합니다.
    구장 값 p(리그 평균 구장 = 1) · 다른 구장들의 평균 o : r = p / o, (m·p + (N − m)·o) / N = 1 (N = 팀 수, m = 그 구장을 홈으로 쓰는 팀 수)
    시즌 계수 f = h·p + (1 − h)·o, h = 그 팀 경기 중 그 구장에서 치른 비중(LG 는 두산 원정도 잠실이라 약 80/144).
        시즌마다 10개 팀 평균이 1 이 되게 맞춥니다. 팀의 득점 · 실점을 f 로 나누면 '평균 구장에서였다면' 의 값입니다.
    반환: 팀-시즌 한 줄 — 구장 · 그 구장 경기 수 · 다른 구장 경기 수 · 경기당 득점(양 팀) 두 값 · 득점 비 r · r 의 표준오차(경기 복원추출) ·
          구장 값 p · 그 구장 비중 h · 시즌 계수 f · f 의 표준오차.
    구장마다 오차가 ±0.03 ~ 0.05 라서 f 로 3 ~ 4% 움직인 숫자의 ±1 ~ 2% 는 구장 추정 오차입니다."""
    if "구장" not in tg.columns:
        raise ValueError("tg 에 구장 열이 없습니다 — team_games(box, PA['games']) 로 만드세요")
    hg = tg[(tg["홈원정"] == "홈") & tg["구장"].notna()].copy()                 # 경기마다 한 줄(홈 팀 쪽)
    hg["합"] = (hg["득점"] + hg["실점"]).astype(float)
    prim = hg.groupby(["시즌", "팀"])["구장"].agg(lambda s: s.value_counts().index[0])     # 팀-시즌의 주 구장
    n_teams = int(tg.groupby("시즌")["팀"].nunique().max())
    key_h = list(zip(hg["시즌"], hg["팀"]))
    key_a = list(zip(hg["시즌"], hg["상대"]))
    rng = np.random.default_rng(seed)
    park = {}
    for S in sorted(set(prim)):
        own = {k for k, v in prim.items() if v == S}
        ho = np.array([k in own for k in key_h])
        ao = np.array([k in own for k in key_a])
        at = (hg["구장"] == S).to_numpy()
        a = hg["합"].to_numpy()[at & ho & ~ao]
        b = hg["합"].to_numpy()[~at & ao & ~ho]
        m = max(Counter(sn for sn, _ in own).values())
        r = a.mean() / b.mean()
        rb = np.array([rng.choice(a, len(a)).mean() / rng.choice(b, len(b)).mean() for _ in range(n_boot)])
        park[S] = {"n_in": len(a), "n_out": len(b), "in": a.mean(), "out": b.mean(), "r": r, "r_se": float(rb.std(ddof=1)), "m": m}

    def _po(r, m):
        o = n_teams / (m * r + n_teams - m)
        return r * o, o

    rows = []
    for (sn, tm), S in prim.items():
        k = park[S]
        q = tg[(tg["시즌"] == sn) & (tg["팀"] == tm)]
        h = float((q["구장"] == S).mean())
        p, o = _po(k["r"], k["m"])
        f = h * p + (1 - h) * o
        fs = []
        for rr in (k["r"] - k["r_se"], k["r"] + k["r_se"]):
            p2, o2 = _po(rr, k["m"])
            fs.append(h * p2 + (1 - h) * o2)
        rows.append({"시즌": sn, "팀": tm, "구장": S, "그 구장 경기": k["n_in"], "다른 구장 경기": k["n_out"],
                     "그 구장 경기당 득점(양 팀)": k["in"], "다른 구장 경기당 득점(양 팀)": k["out"], "득점 비": k["r"],
                     "득점 비 표준오차": k["r_se"], "구장 값": p, "그 구장 비중": h, "구장계수": f, "구장계수 표준오차": abs(fs[1] - fs[0]) / 2})
    out = pd.DataFrame(rows)
    out["구장계수"] = out["구장계수"] / out.groupby("시즌")["구장계수"].transform("mean")
    return out.sort_values(["시즌", "팀"]).reset_index(drop=True)


def add_park(ts, pf):
    """팀-시즌 표에 구장 계수(`park_factors`)와 구장을 걷어 낸 지수(득점지수 · 실점지수 ÷ 구장 계수)를 붙입니다."""
    t = ts.drop(columns=[c for c in ("구장", "구장계수", "득점지수(구장 보정)", "실점지수(구장 보정)") if c in ts.columns])
    t = t.merge(pf[["시즌", "팀", "구장", "구장계수"]], on=["시즌", "팀"], how="left")
    t["구장계수"] = t["구장계수"].fillna(1.0)
    t["득점지수(구장 보정)"], t["실점지수(구장 보정)"] = t["득점지수"] / t["구장계수"], t["실점지수"] / t["구장계수"]
    return t


# ------------------------------------------------------------ 부문별
PARTS = (("타선", "경기당 득점(실책 뺀)", 1), ("선발 자책", "9이닝당 자책", -1), ("구원 자책", "9이닝당 자책", -1))   # 10-21 — 비자책 부문 뺌(실점 = 자책)


def _part(t, name):
    """팀-시즌 표 t → 그 부문의 (비율, 물량). 비율 × 물량 = 점수.
    타선: 경기당 득점(ts 의 득점 — 기본은 상대 투수 자책 합) × 경기 / 선발 · 구원 자책: 9이닝당 자책 × 이닝 ÷ 9 / (예전) 비자책: 경기당 비자책 × 경기"""
    if name == "타선":
        return t["득점"] / t["경기"], t["경기"].astype(float)
    if name == "비자책":
        return t["비자책"] / t["경기"], t["경기"].astype(float)
    role = name.split()[0]
    col = f"{role}엔진" if _is_eng(t) else f"{role}자책"      # 11-14 — 엔진 기준이면 선발 · 구원 몫 엔진 기준 실점
    return t[col] / t[f"{role}아웃"] * 27.0, t[f"{role}아웃"] / 27.0


def _is_eng(t):
    return "기준" in t.columns and len(t) > 0 and (t["기준"] == "엔진").all()


ENG_PART = {"타선": ("타선", "경기당 득점(엔진 기준)"), "선발 자책": ("선발 실점", "9이닝당 실점(엔진 기준)"), "구원 자책": ("구원 실점", "9이닝당 실점(엔진 기준)")}


def _gap_core(t, team, games):
    """한 시즌 — 부문마다 그 팀의 값 · 리그 평균 · 구장을 걷어 낸 리그 1위와, 144경기로 환산한 '평균 대비' · '1위가 되면' 점수."""
    me = t[t["팀"] == team].iloc[0]
    k = games / me["경기"]
    f_all = t["구장계수"] if "구장계수" in t.columns else pd.Series(1.0, index=t.index)
    f = float(f_all[t["팀"] == team].iloc[0])
    out = []
    for name, unit, sign in PARTS:
        rate, vol = _part(t, name)
        mine, v = float(rate[t["팀"] == team].iloc[0]), float(vol[t["팀"] == team].iloc[0]) * k
        avg = float((rate * vol).sum() / vol.sum())
        neutral = rate / f_all
        i = neutral.idxmax() if sign > 0 else neutral.idxmin()
        best = float(neutral[i])
        if _is_eng(t):
            name, unit = ENG_PART.get(name, (name, unit))
        out.append({"부문": name, "단위": unit, "sign": sign, "mine": mine, "f": f, "avg": avg, "best": best, "best_tm": t.loc[i, "팀"],
                    "vs_avg": sign * (mine - avg * f) * v, "to_best": sign * (best * f - mine) * v})
    return me, k, out


def gap_table(ts, team, x, games=GAMES):
    """부문마다 그 팀 · 리그 평균 · 리그 1위 — 실점(자책)을 **선발 자책 + 구원 자책**으로 나눠 타선(실책 뺀 득점)과 나란히 봅니다(144경기 환산).

    평균 대비(점)   그 팀이 그 부문에서 리그 평균보다 벌어 준 점수. + 가 좋은 쪽(타선은 더 냄, 나머지는 덜 줌).
                    세 부문의 합은 그 팀의 (실책 뺀) 득실차와 거의 같습니다(선발 · 구원 이닝 배분이 리그와 달라 몇 점 어긋남).
    1위가 되면(점)  **그 팀의 이닝 · 경기 수를 그대로 두고** 그 부문만 리그 1위 수준이 되면 더 벌리는 점수.
    (승)            그 점수만큼 득점 · 실점을 바꿨을 때 피타고리안 기대 승수의 변화(다른 부문은 그대로, 그 시즌 무승부 비율을 뺀 승 — 11-01). 합계 줄은 세 부문을 한꺼번에 바꾼 값.
    ts 에 구장계수(`add_park`)가 있으면 구장을 걷어 내고 견줍니다 — 리그 평균 · 1위를 그 팀 구장의 점수로 옮겨 놓고 비교.
    리그 1위는 10개 팀 중 가장 좋았던 값이라 운이 좋았던 몫이 섞여 있습니다 — 낙관적인 위쪽 끝으로 읽습니다.
    자책 · 비자책의 경계는 기록원의 실책 판정이고, 수비 범위(잡을 수 있었던 타구)는 자책 쪽에 들어 있습니다 — 자책 = 투수만의 책임은 아닙니다."""
    rows = []
    for sn, t in ts.groupby("시즌"):
        if not (t["팀"] == team).any():
            continue
        me, k, parts = _gap_core(t.reset_index(drop=True), team, games)
        rs, ra = me["득점"] * k, me["실점"] * k
        dr = 1.0 - me["무"] / me["경기"]                 # 11-01 — 그 팀-시즌 결정 경기 비율(무승부 뺌)
        xs = x_of(x, sn)                                 # 11-14 — 그 시즌 지수
        base = float(pythag(rs, ra, xs)) * dr * games

        def w(d_rs, d_ra, dr=dr, xs=xs):
            return float(pythag(rs + d_rs, ra + d_ra, xs)) * dr * games

        tot = {"a_rs": 0.0, "a_ra": 0.0, "b_rs": 0.0, "b_ra": 0.0}
        for p in parts:
            off = p["sign"] > 0
            wa = base - (w(-p["vs_avg"], 0) if off else w(0, p["vs_avg"]))
            wb = (w(p["to_best"], 0) if off else w(0, -p["to_best"])) - base
            tot["a_rs" if off else "a_ra"] += -p["vs_avg"] if off else p["vs_avg"]
            tot["b_rs" if off else "b_ra"] += p["to_best"] if off else -p["to_best"]
            rows.append({"시즌": sn, "부문": p["부문"], "단위": p["단위"], team: round(p["mine"], 3),
                         f"{team}(구장 보정)": round(p["mine"] / p["f"], 3), "리그 평균": round(p["avg"], 3),
                         "리그 1위(구장 보정)": round(p["best"], 3), "1위 팀": p["best_tm"],
                         "평균 대비(점)": round(p["vs_avg"]), "평균 대비(승)": round(wa, 3),
                         "1위가 되면(점)": round(p["to_best"]), "1위가 되면(승)": round(wb, 3)})
        rows.append({"시즌": sn, "부문": "합계", "단위": "", team: np.nan, f"{team}(구장 보정)": np.nan, "리그 평균": np.nan,
                     "리그 1위(구장 보정)": np.nan, "1위 팀": "",
                     "평균 대비(점)": round(sum(p["vs_avg"] for p in parts)), "평균 대비(승)": round(base - w(tot["a_rs"], tot["a_ra"]), 3),
                     "1위가 되면(점)": round(sum(p["to_best"] for p in parts)), "1위가 되면(승)": round(w(tot["b_rs"], tot["b_ra"]) - base, 3)})
    return pd.DataFrame(rows)


def best_of_all(ts, team, x, goal=100, games=GAMES):
    """부문마다 리그 1위 수준을 **전부** 모으면 — 타선 1위 + 선발 자책 1위 + 구원 자책 1위(그 팀의 이닝 · 경기 수, 그 팀 구장).
    그 득실비의 기대 승수와 goal 승 이상 확률. 각 부문 1위는 운이 좋았던 몫이 섞인 값이고 세 개를 동시에 고른 것이라
    이 줄은 '이보다 좋기는 어렵다' 는 위쪽 끝입니다.
    11-01 — 기대 승 · goal 승 확률 · 필요 득실비는 그 팀-시즌 무승부 비율로(같은 시즌 경기를 바꿔 보는 것이라 두 줄 모두 같은 비율 — 차이에 무승부가 섞이지 않게)."""
    rows = []
    for sn, t in ts.groupby("시즌"):
        if not (t["팀"] == team).any():
            continue
        me, k, parts = _gap_core(t.reset_index(drop=True), team, games)
        rs, ra = me["득점"] * k, me["실점"] * k
        tie = me["무"] / me["경기"]
        xs = x_of(x, sn)                                 # 11-14 — 그 시즌 지수
        need = need_ratio(goal_wpct(goal, games, tie), xs)
        rs_b = rs + sum(p["to_best"] for p in parts if p["sign"] > 0)
        ra_b = ra - sum(p["to_best"] for p in parts if p["sign"] < 0)
        for name, a, b in ((f"{team} 실제", rs, ra), ("부문 1위를 전부 모음", rs_b, ra_b)):
            p = float(pythag(a, b, xs))
            rows.append({"시즌": sn, "구성": name, "득점(144)": round(a), "실점(144)": round(b), "득실비": round(a / b, 3),
                         "기대 승률": round(p, 3), "기대 승": round(p * (1 - tie) * games, 3),
                         f"{goal}승 이상 확률%": round(p_at_least(games, goal, p * (1 - tie)) * 100, 2),
                         f"{goal}승 필요 득실비": round(need, 3)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 선수별 — ④ 보정 성적 · 득점가치 (6 · 10 · 12부, 10-21 사용자)
ADJ_CATS = ["GO", "K", "BB", "HBP", "1B", "2B", "3B", "HR", "FO"]       # 9번 보정 모형의 결과 9종(`_4_adjusted.CATS`)
ADJ_SRC = "kbo_all_regular.csv"
ADJ_W_MAX = "공개본에서 뺌"                         # 9번과 같음 — 결과 하나의 무게 상한
POSITIONS = ["포수", "1루수", "2루수", "3루수", "유격수", "좌익수", "중견수", "우익수", "지명타자"]
POS_OF = {2: "포수", 3: "1루수", 4: "2루수", 5: "3루수", 6: "유격수", 7: "좌익수", 8: "중견수", 9: "우익수", 0: "지명타자"}
TEAM_CODE = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "히어로즈"}
NO_POS = "대타 · 대수비"                 # 선발로 나간 적 없는 타자의 자리


def adjusted_counts(seasons, src=ADJ_SRC, folder9=None, w_max=ADJ_W_MAX):
    """9번 노트북 8부 ④(공 + 카운트 × 상대)와 **같은 계산** — 시즌마다 타자('반대') · 투수('공1 실투책임')의 타석마다 보정 개수.
    9번의 저장 결과(`결과/_자동_9_adjusted` — 타석표 · 공표 · 공모형시험)를 9번과 같은 열쇠로 읽고, 없거나 바뀌었으면 계산해 같은 자리에 저장합니다
    (그래서 9번을 먼저 돌려 두면 몇십 초, 아니면 처음 한 번 몇 분). seasons 는 9번의 SEASONS 와 같아야 저장 결과를 같이 씁니다.
    반환 dict: pa = 모형 타석표(시즌 · game_id · pa_no · 타자 · 투수 · 결과(cat) · 공격 팀 · 수비 팀 · 이름),
              타자 / 투수 = {시즌: 타석마다 결과 9종 보정 개수(`_4_pitchdiff.pa_counts` — 선수마다 합 = 모형 타석 수)},
              vec = {시즌: {'타자' / '투수': {코드: (결과 9종 비율, 모형 타석)}}} — 12부 엔진 확률용,
              배율 표 = {시즌: {'타자' / '투수': 기용 수준 배율 표}} — 알림(빈 칸 · 0 칸 · 큰 배율 · 작은 칸)은 노트북이 설정 셀 TIER_SMALL 로 `adj_notes` 를 불러 찍음(11-28 검토 — 모듈은 기준 값을 안 정함),
              알림 = 이 계산 안의 저장본(타석표 · 공표 · 공모형시험)을 못 읽어 다시 계산한 알림 줄(일꾼 프로세스에서 돌아도 노트북이 찍게 결과와 같이 돌려줌, 11-28 검토)."""
    import _1_auto as AUTO
    import _4_season_sim as SS
    import _4_adjusted as AD
    import _4_pitchdiff as BD
    import _paths
    seasons = list(map(str, seasons))
    folder9 = folder9 or os.path.join(_paths.OUT, "_자동_9_adjusted")
    k = AD.src_key(AD.pa_records, AD.CAT_OF, AD.walkoff_shares, AD.WO_COLS, AD.WO_MIN, AD.WO_HIT, AD._RX_DIR.pattern)   # 11-28 — 끝내기 안타 몫 규칙도 열쇠에
    st = AUTO.file_stamp(src)
    D, notes = {}, []

    def raw():
        if "d" not in D:
            d = pd.read_csv(src, low_memory=False)
            d["season"] = d.season.astype(str).str.replace(r"\.0$", "", regex=True)
            D["d"] = d
        return D["d"]
    ps = [SS.cached(folder9, f"타석표_{s}", SS.key(k, st, s), lambda s=s: AD.pa_records(raw()[raw().season == s]), notes=notes)[0] for s in seasons]
    D.clear()
    pa = pd.concat(ps, ignore_index=True)
    kb = AD.src_key(BD.pitch_table, BD.RAW_COLS)

    def raw_pitch():
        d = pd.read_csv(src, low_memory=False, usecols=lambda c: c in set(BD.RAW_COLS))
        d["season"] = d.season.astype(str).str.replace(r"\.0$", "", regex=True)
        return d[d.season.isin(seasons)]
    ptb = SS.cached(folder9, "공표", SS.key(kb, k, st, seasons), lambda: BD.pitch_table(raw_pitch(), pa), notes=notes)[0]
    km = AD.src_key(BD._spec, BD._fit_levels, BD._predict_levels, BD.model_cv, BD.K_GRID, BD.KINDS, BD._learn)   # 11-28 검토 — 학습에서 빼는 공 규칙도
    bp = {}
    for kind in ("친공", "삼진카운트", "볼넷카운트"):
        _r, ks = SS.cached(folder9, f"공모형시험_{kind}", SS.key(km, kb, k, st, seasons), lambda kind=kind: BD.model_cv(ptb, kind), notes=notes)[0]
        bp[kind] = BD.cross_probs(ptb, kind, list(ks))
    probs = {"친공": bp["친공"], "삼진": bp["삼진카운트"], "볼넷": bp["볼넷카운트"]}
    out = {"타자": {}, "투수": {}, "vec": {}, "배율 표": {}, "알림": [f"{n} — ④ 보정을 계산할 때" for n in notes]}
    for s in seasons:
        rb = BD.ball_adjusted(ptb, probs, pa, s, "타자", "반대", w_max)
        rp = BD.ball_adjusted(ptb, probs, pa, s, "투수", "실투책임", w_max)
        out["배율 표"][s] = {"타자": rb[2], "투수": rp[2]}
        out["타자"][s], out["투수"][s] = BD.pa_counts(rb, "타자"), BD.pa_counts(rp, "투수")
        out["vec"][s] = {"타자": rb[0], "투수": rp[0]}
    cols = ["season", "game_id", "pa_no", "batter_code", "pitcher_code", "rec_pitcher_code", "rec_pitcher_name", "batter_name", "pitcher_name", "bat_team", "field_team", "cat", *AD.WO_COLS]   # 11-28 — 끝내기 안타 몫 · 12-02 기록 투수
    q = pa[[c for c in cols if c in pa.columns or c in AD.WO_COLS]].copy()      # 11-28 검토 — 끝내기 몫 칸은 꼭 있어야(없으면 여기서 멈춤)
    q["pa_no"] = q["pa_no"].astype(float)
    out["pa"] = q
    return out


RUN_NOTES = []      # 11-28 사용자 — 이번 실행에서 ④ 보정을 계산할 때 나온 '저장본 못 읽음' 알림(저장 결과에는 안 남김 — `take_notes`)


def take_notes(r):
    """`adjusted_counts` 결과에서 '알림' 을 떼어 이번 실행 목록 RUN_NOTES 로 옮기고 나머지만 돌려줌 — 4번 MEMO 저장본에 알림이 남아
    다음 실행마다 다시 찍히지 않게(11-28 사용자). 일꾼에서 계산해도 부모의 뒤처리(`memo_parallel` 다섯째 칸)로 불러 부모가 찍음."""
    RUN_NOTES.extend(r.get("알림", []))
    return {k: v for k, v in r.items() if k != "알림"}


def adj_notes(adj, small):
    """1부 ④ 보정(`adjusted_counts` 결과)의 알림 줄 — 이번 실행에서 계산할 때 저장본을 못 읽은 알림(RUN_NOTES, 찍고 비움) + 시즌마다 기용 수준 배율 표 알림
    (`_4_pitchdiff.tier_notes`, small = 노트북 설정 셀 TIER_SMALL). 옛 저장본이라 '배율 표' 가 없으면 그렇다고 알림(11-28 검토). 화면 알림만(계산 결과와 무관)."""
    import _4_pitchdiff as BD
    out = []
    if "배율 표" not in adj:
        out.append("  ⚠️ 알림 — ④ 보정 저장본에 배율 표 정보가 없음(옛 저장본) — 그 알림은 못 함")
    out += RUN_NOTES
    RUN_NOTES.clear()
    for s, t in adj.get("배율 표", {}).items():
        out += BD.tier_notes(t["타자"], "타자 보정의 투수 배율 목표", f"④ 보정 {s}", small) + BD.tier_notes(t["투수"], "투수 보정의 타자 배율 목표", f"④ 보정 {s}", small)
    return out


def event_values(adj, re_pa):
    """시즌마다 결과 9종의 **득점가치** = 그 결과로 끝난 (모형) 타석들의 RE24 평균(`pa_tables` 의 re). 리그 평균 타석의 값(평균)도 함께 —
    선수 값 = Σ 결과 개수 × 득점가치 − 타석 × 평균 이라 리그 평균 타석이 0 입니다(보정 성적 보고서 10-19 와 같은 값).
    반환: 시즌 × (결과 9종 + '평균') 표.
    11-28 사용자 — 3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드 — `_3_re24` 의 `_last`)의 타석은 평균에서 뺌(기대 득점 표 · 10번 wOBA 계수와 같은 모집단).
    선수 값을 셀 때는 그 타석도 그대로 셈(값만 이 평균으로) — 그래서 리그 전체 합이 정확히 0 이 아니라 거의 0(그 타석 시즌 약 200개 몫)."""
    if "_last" not in re_pa.columns:
        raise ValueError("event_values: 타석별 RE24 표에 '_last'(3아웃 전에 끝난 반이닝) 칸이 없음 — 옛 저장본. '구장 · 타자 RE24' 를 다시 계산해야 함")
    p = adj["pa"][adj["pa"]["cat"].isin(ADJ_CATS)][["season", "game_id", "pa_no", "cat"]]
    r = re_pa[~re_pa["_last"].astype(bool)].drop(columns="_last").rename(columns={"시즌": "season"})
    m = p.merge(r, on=["season", "game_id", "pa_no"], how="inner")
    lw = m.groupby(["season", "cat"])["RE24"].mean().unstack().reindex(columns=ADJ_CATS)
    lw["평균"] = [float(m[m["season"] == s]["cat"].map(lw.loc[s]).mean()) for s in lw.index]
    lw.index.name = "시즌"
    return lw


def _pa_values(adj, lw):
    """타석마다 기록 · ④ 값(리그 평균 타석 대비, 그 타석을 친 쪽 기준 — + 면 점수가 더 남) — 타자 쪽 · 투수 쪽 따로."""
    out = {}
    base = adj["pa"]
    for who, me in (("타자", "batter_code"), ("투수", "rec_pitcher_code")):      # 12-02 사용자 — 투수 몫은 기록 투수(타석 · 삼진 · 볼넷)
        rows = []
        for s, pc in adj[who].items():
            w = lw.loc[s, ADJ_CATS].to_numpy(float)
            z = float(lw.loc[s, "평균"])
            A = pc[ADJ_CATS].to_numpy(float)
            q = pc[["game_id", "pa_no", "batter_code", "pitcher_code", "rec_pitcher_code", "cat"]].copy()
            q["pa_no"] = q["pa_no"].astype(float)
            q["시즌"] = s
            q["④"] = A @ w - A.sum(1) * z
            q["기록"] = q["cat"].map(dict(zip(ADJ_CATS, w))).astype(float) - z
            rows.append(q)
        x = pd.concat(rows, ignore_index=True)
        x = x.merge(base[["season", "game_id", "pa_no", "bat_team", "field_team"]].rename(columns={"season": "시즌"}),
                    on=["시즌", "game_id", "pa_no"], how="left")
        out[who] = x
    return out


def positions(lu):
    """원본 선발 라인업(`_4_season_lineup.raw_lineups`) → (시즌 · 선수)마다 **주 자리**(그 시즌 선발로 가장 많이 나간 포지션, 팀을 가리지 않음)와
    (시즌 · 팀)마다 **자리 9곳의 주전**(자리별 선발 횟수 합이 가장 큰 배정 — 한 선수가 두 자리에서 최다면 헝가리안으로 나눔).
    반환 (main, slots): main = 시즌 · 코드 · 주 자리 · 선발 수, slots = 시즌 · 팀 · 자리 · 코드 · 그 자리 선발."""
    from scipy.optimize import linear_sum_assignment
    x = lu[lu["pos"].isin(POS_OF)].copy()
    x["자리"] = x["pos"].map(POS_OF)
    x["팀"] = x["팀코드"].map(TEAM_CODE).fillna(x["팀코드"])
    x["코드"] = x["code"].astype(str)
    x["시즌"] = x["season"].astype(str)
    c = x.groupby(["시즌", "코드", "자리"]).size().rename("n").reset_index()
    main = c.sort_values(["시즌", "코드", "n"], ascending=[True, True, False]).drop_duplicates(["시즌", "코드"])
    main = main.rename(columns={"자리": "주 자리", "n": "주 자리 선발"})
    main["선발"] = main.set_index(["시즌", "코드"]).index.map(c.groupby(["시즌", "코드"])["n"].sum())
    rows = []
    for (s, t), g in x.groupby(["시즌", "팀"]):
        m = g.groupby(["코드", "자리"]).size().unstack(fill_value=0).reindex(columns=POSITIONS, fill_value=0)
        ri, ci = linear_sum_assignment(-m.to_numpy())
        for i, j in zip(ri, ci):
            rows.append({"시즌": s, "팀": t, "자리": POSITIONS[j], "코드": m.index[i], "그 자리 선발": int(m.iat[i, j])})
    return main.reset_index(drop=True), pd.DataFrame(rows)


def player_values(adj, lw, box, ts, lg, lu, min_pos_pa=288):
    """리그 전체 선수-시즌-팀 한 줄(타자 · 선발 · 구원 따로) — 기록 · ④ 득점가치와 구장을 걷어 낸 값(+ 가 좋은 쪽), 자리 · 주전 · 기준군.

    값(④) · 값(기록)  리그 평균 타석 대비 점수, 구장을 걷어 냄(평균 구장에서였다면). + 가 좋은 쪽(타자는 더 냄, 투수는 덜 줌).
                        타자 (원값 + 타석 × 리그 타석당 득점) ÷ 구장계수 − 타석 × 리그 타석당 득점
                        투수 타석 × 리그 타석당 득점 − (원값 + 타석 × 리그 타석당 득점) ÷ 구장계수     (원값 = 내준 쪽 기준, + 면 더 줌)
    물량            타자 = 모형 타석, 투수 = 그 역할로 던진 이닝(박스스코어). 투수의 선발 · 구원은 그 경기 역할(박스스코어)로 나눔.
    자리            타자 = 주전이면 그 팀에서 맡은 자리(`positions` 의 배정), 아니면 그 시즌 주 자리 · 투수 = 선발 / 구원
    주전            타자 = 그 팀 자리 9곳의 주전, 투수 = 그 팀 그 역할 물량 상위 SPOT_N(선발 5 · 구원 7)
    기준군          '같은 자리' 수준을 재는 무리 — 타자 = 주 자리가 그 자리이고 그 시즌 모형 타석이 min_pos_pa(규정타석 완화 288 = 팀 경기 × 2) 이상,
                    투수 = 주전(리그 선발 50 · 구원 70자리)"""
    fmap = ts.set_index(["시즌", "팀"])["구장계수"].to_dict() if "구장계수" in ts.columns else {}
    rpa = lg.set_index("시즌")["타석당 득점"].to_dict()
    pv = _pa_values(adj, lw)
    names_b = adj["pa"].drop_duplicates(["season", "batter_code"], keep="last").set_index(["season", "batter_code"])["batter_name"]
    _np = adj["pa"].drop_duplicates(["season", "rec_pitcher_code"], keep="last")          # 12-02 — 기록 투수 이름(`AD.pa_records` 가 투구 줄에서 붙임)
    names_p = pd.Series(_np["rec_pitcher_name"].to_numpy(), index=pd.MultiIndex.from_arrays([_np["season"], _np["rec_pitcher_code"].astype("int64")]))
    # 타자
    b = pv["타자"].groupby(["시즌", "bat_team", "batter_code"]).agg(n=("④", "size"), 원보정=("④", "sum"), 원기록=("기록", "sum")).reset_index()
    b = b.rename(columns={"bat_team": "팀", "batter_code": "코드"})
    b["선수"] = [names_b.get((s, c), str(c)) for s, c in zip(b["시즌"], b["코드"])]
    b["구분"] = "타자"
    b["물량"] = b["n"].astype(float)
    # 투수 — 역할은 박스스코어
    bx = box[["game_id", "pcode", "role", "outs", "season", "team"]].copy()
    bx["팀"] = bx["team"].map(TEAM_NAME).fillna(bx["team"])
    role = bx.drop_duplicates(["game_id", "pcode"]).set_index(["game_id", "pcode"])["role"]
    p = pv["투수"].copy()
    p["rec_pitcher_code"] = p["rec_pitcher_code"].astype("int64")          # 12-02 검토 — 기록 투수 칸은 실수(float)라 글자로 바꾸면 '12345.0' 이 되어 박스 코드와 안 맞음
    p["role"] = role.reindex(list(zip(p["game_id"], p["rec_pitcher_code"].astype(str)))).to_numpy()      # 12-02 — 기록 투수의 그 경기 역할(박스)
    if p["role"].isna().mean() > 0.01:                                      # 12-02 검토 — 박스에서 역할을 못 찾은 타석이 많으면(코드 꼴 어긋남 등) 조용히 줄지 않게 멈춤
        raise ValueError(f"④ 투수 — 박스스코어에서 역할을 못 찾은 타석 {int(p['role'].isna().sum())}/{len(p)}")
    if p["role"].isna().any():                                              # 12-02 사용자 — 1 % 이하라 멈추지 않고 빼는 타석도 알림 한 줄
        print(f"  알림 — ④ 투수: 박스스코어에서 역할을 못 찾아 뺀 타석 {int(p['role'].isna().sum())}/{len(p)}"
              f"(기록 투수 코드 {sorted(set(p.loc[p['role'].isna(), 'rec_pitcher_code'].astype(int).tolist()))[:10]})")
    p = p[p["role"].notna()]
    p = p.groupby(["시즌", "field_team", "rec_pitcher_code", "role"]).agg(n=("④", "size"), 원보정=("④", "sum"), 원기록=("기록", "sum")).reset_index()
    p = p.rename(columns={"field_team": "팀", "rec_pitcher_code": "코드", "role": "구분"})
    ip = bx.groupby([bx["season"].astype(str), "팀", "pcode", "role"])["outs"].sum() / 3.0
    p["물량"] = ip.reindex(list(zip(p["시즌"], p["팀"], p["코드"].astype(str), p["구분"]))).to_numpy(float)
    p["선수"] = [names_p.get((s, c), str(c)) for s, c in zip(p["시즌"], p["코드"])]
    o = pd.concat([b, p], ignore_index=True)
    o["코드"] = o["코드"].astype(str)
    f = np.array([fmap.get(k, 1.0) for k in zip(o["시즌"], o["팀"])])
    base = o["n"].to_numpy(float) * o["시즌"].map(rpa).to_numpy(float)
    bat = (o["구분"] == "타자").to_numpy()
    for lab, col in (("값", "원보정"), ("값 기록", "원기록")):
        v = o[col].to_numpy(float)
        o[lab] = np.where(bat, (v + base) / f - base, base - (v + base) / f)
    o["구장계수"] = f
    # 자리 · 주전 · 기준군
    main, slots = positions(lu)
    mz = main.set_index(["시즌", "코드"])["주 자리"]
    o["주 자리"] = [mz.get((s, c), NO_POS) if g == "타자" else g for s, c, g in zip(o["시즌"], o["코드"], o["구분"])]
    sl = slots.set_index(["시즌", "팀", "코드"])["자리"]
    slot = [sl.get((s, t, c)) if g == "타자" else None for s, t, c, g in zip(o["시즌"], o["팀"], o["코드"], o["구분"])]
    o["순위"] = o.groupby(["시즌", "팀", "구분"])["물량"].rank(method="first", ascending=False).astype(int)
    o["주전"] = np.where(bat, pd.notna(pd.Series(slot, dtype=object)).to_numpy(), o["순위"] <= o["구분"].map(SPOT_N))
    o["자리"] = [sp if sp is not None else m for sp, m in zip(slot, o["주 자리"])]
    tot = o[bat].groupby(["시즌", "코드"])["n"].sum()
    big = np.array([tot.get((s, c), 0) >= min_pos_pa for s, c in zip(o["시즌"], o["코드"])])
    o["기준군"] = np.where(bat, big & (o["주 자리"] != NO_POS), o["주전"])
    o["비율"] = o["값"] / o["물량"].where(o["물량"] > 0)
    o["비율 기록"] = o["값 기록"] / o["물량"].where(o["물량"] > 0)
    cols = ["시즌", "팀", "구분", "코드", "선수", "자리", "주 자리", "물량", "n", "값", "값 기록", "비율", "비율 기록", "순위", "주전", "기준군", "구장계수"]
    order = {p_: i for i, p_ in enumerate(POSITIONS + [NO_POS, "선발", "구원"])}
    return o[cols].assign(_o=o["자리"].map(order)).sort_values(["시즌", "팀", "구분", "_o", "순위"]).drop(columns="_o").reset_index(drop=True)


def _group_rate(lp, season, spot, col="값", base="기준군"):
    """그 시즌 리그 '같은 자리' 무리(기준군)의 물량당 값(물량 가중 평균). spot = 자리 이름(타자 9자리 · 선발 · 구원)."""
    r = lp[(lp["시즌"] == season) & lp[base] & (lp["물량"] > 0)]
    r = r[(r["주 자리"] == spot)] if spot in POSITIONS else r[r["구분"] == spot] if spot in ("선발", "구원") else r[r["구분"] == "타자"]
    return float(r[col].sum() / r["물량"].sum()) if len(r) else np.nan


def _sub_rate(lp, season, team, spot, col="값"):
    """그 팀 · 그 시즌 **대체 선수**(같은 자리의 비주전)의 물량당 값 — 타자 = 그 팀 비주전 중 주 자리가 spot, 투수 = 그 역할의 비주전."""
    r = lp[(lp["시즌"] == season) & (lp["팀"] == team) & ~lp["주전"] & (lp["물량"] > 0)]
    r = r[(r["구분"] == "타자") & (r["주 자리"] == spot)] if spot in POSITIONS else r[r["구분"] == spot]
    return (float(r[col].sum() / r["물량"].sum()) if len(r) else np.nan), int(len(r)), float(r["물량"].sum())


def player_compare(lp, team):
    """그 팀 선수-시즌마다 — 물량 · 값(기록 · ④) · **같은 자리 주전 평균 대비** · **LG 대체 대비**(④, 그 팀 구장의 점수).
    같은 자리 주전 평균 대비 = (그 선수 물량당 값 − 리그 같은 자리 기준군의 물량당 값) × 물량 × 구장계수.
    대체 대비      = (그 선수 물량당 값 − 그 팀 같은 자리 비주전의 물량당 값) × 물량 × 구장계수 — 주전만(비주전은 비움). 대체 선수가 없으면 비움.
                    대체 선수의 물량이 작으면(몇십 타석 · 몇 이닝) 그 물량당 값이 크게 흔들려 이 열도 크게 움직입니다 — '대체(인원 · 물량)' 을 같이 보세요.
    타자의 '같은 자리' 는 주전이면 그 팀에서 맡은 자리(예: 1루가 주 자리여도 지명으로 배정되면 지명), 아니면 그 시즌 주 자리. 투수는 선발 · 구원 줄이 따로."""
    q = lp[lp["팀"] == team]
    rows = []
    for r in q.to_dict("records"):
        spot = r["자리"] if r["구분"] == "타자" else r["구분"]
        g = _group_rate(lp, r["시즌"], spot)
        g0 = _group_rate(lp, r["시즌"], spot, col="값 기록")
        sub, nsub, vsub = _sub_rate(lp, r["시즌"], team, spot) if r["주전"] else (np.nan, 0, 0.0)
        f, v = r["구장계수"], r["물량"]
        ok = v > 0
        rows.append({"시즌": r["시즌"], "구분": r["구분"], "선수": r["선수"], "코드": r["코드"], "자리": r["자리"], "주 자리": r["주 자리"],
                     "주전": bool(r["주전"]), "물량": round(v, 3), "값 기록": round(r["값 기록"] * f, 3), "값 ④": round(r["값"] * f, 3),
                     "같은 자리 주전 평균 대비(기록)": round((r["비율 기록"] - g0) * v * f, 3) if ok and pd.notna(g0) else np.nan,
                     "같은 자리 주전 평균 대비(④)": round((r["비율"] - g) * v * f, 3) if ok and pd.notna(g) else np.nan,
                     "LG 대체 대비(④)": round((r["비율"] - sub) * v * f, 3) if ok and pd.notna(sub) else np.nan,
                     "대체(인원 · 물량)": f"{nsub}명 · {vsub:.0f}" if nsub else ""})
    out = pd.DataFrame(rows).rename(columns={"LG 대체 대비(④)": f"{team} 대체 대비(④)"})
    out["_o"] = out["구분"].map({"타자": 0, "선발": 1, "구원": 2})
    return out.sort_values(["시즌", "_o", "주전", "물량"], ascending=[True, True, False, False]).drop(columns="_o").reset_index(drop=True)


def player_wide(tab, who, vol, val="평균 대비(점)", min_vol=0, lab=None):
    """선수-시즌 표(`player_compare` 등) → 선수 한 줄에 시즌을 옆으로 — 시즌마다 물량(vol: 이닝 · 타석)과 값(val — 열 이름은 lab, 없으면 val),
    마지막 두 시즌 사이의 변화. 어느 한 시즌이라도 물량이 min_vol 이상인 선수만, 마지막 시즌 값이 큰 순(그 시즌에 없던 선수는 뒤).
    맨 아래 '합계' 는 걸러 내기 전 그 팀 전원의 합입니다."""
    lab = lab or val
    sns = sorted(tab["시즌"].unique())
    keep = tab.groupby("코드")[vol].transform("max") >= min_vol
    name = tab.sort_values("시즌").groupby("코드")[who].last()
    w = pd.DataFrame({who: name})
    for s in sns:
        q = tab[tab["시즌"] == s].set_index("코드")
        w[f"{s} {vol}"], w[f"{s} {lab}"] = q[vol], q[val]
    if len(sns) >= 2:
        w[f"변화({sns[-2]} → {sns[-1]})"] = (w[f"{sns[-1]} {lab}"] - w[f"{sns[-2]} {lab}"]).round(3)
    tot = {who: "합계(전원)"}
    for s in sns:
        tot[f"{s} {vol}"], tot[f"{s} {lab}"] = round(float(w[f"{s} {vol}"].sum()), 3), round(float(w[f"{s} {lab}"].sum()), 3)
    w = w[w.index.isin(tab["코드"][keep])].sort_values(f"{sns[-1]} {lab}", ascending=False, na_position="last")
    return pd.concat([w, pd.DataFrame([tot])], ignore_index=True)


# ------------------------------------------------------------ 다음 해 기준선
def carry_over(ts, x, n_boot=4000, seed=0):
    """올해 득실점 기대 승률이 다음 해에 얼마나 이어지나 — 같은 팀의 이어진 두 시즌 짝으로 (다음 해 − .5) = b × (올해 − .5).
    반환 dict: b(기울기) · b_se · b_lo/b_hi(팀-짝 복원추출 95%) · n(짝 수) · pairs(짝 표) ·
              resid_w(다음 해 **실제 승수**가 이 예측선에서 벗어난 크기, 144경기 승 — 전력 변화 · 부상 · 운이 다 들어 있음).
    b 가 1 보다 작은 만큼 평균으로 돌아갑니다. 짝이 20개뿐이라 기울기의 오차가 큽니다 — 범위를 같이 보세요."""
    xv = ts["시즌"].map(lambda s_: x_of(x, s_)).to_numpy(float)      # 11-14 — 시즌마다 그 시즌 지수
    t = ts.assign(기대=pythag(ts["득점"], ts["실점"], xv), _y=ts["시즌"].astype(int),
                  _wr=ts["승"] / ts["경기"], _dr=1.0 - ts["무"] / ts["경기"])      # 11-01 — 실제 승 = 승 ÷ 경기, 결정 경기 비율
    a = t[["팀", "_y", "기대", "승률", "_wr", "_dr"]]
    m = a.merge(a.assign(_y=a["_y"] - 1), on=["팀", "_y"], suffixes=("", "_다음"))
    u, v = (m["기대"] - 0.5).to_numpy(float), (m["기대_다음"] - 0.5).to_numpy(float)
    b = float((u * v).sum() / (u * u).sum()) if len(u) else np.nan
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot if len(u) > 2 else 0):
        i = rng.integers(0, len(u), len(u))
        den = (u[i] * u[i]).sum()
        if den > 0:
            bs.append((u[i] * v[i]).sum() / den)
    bs = np.array(bs) if bs else np.array([np.nan])
    res_w = (m["_wr_다음"].to_numpy(float) - (0.5 + b * u) * m["_dr_다음"].to_numpy(float)) * GAMES     # 다음 해 실제 승 − 예측(그 해 무승부 비율 뺌)
    m = m.drop(columns=["_wr", "_dr", "_wr_다음", "_dr_다음"])
    pairs = m.rename(columns={"_y": "올해", "기대": "올해 기대 승률", "기대_다음": "다음 해 기대 승률", "승률": "올해 승률", "승률_다음": "다음 해 승률"})
    by = []                                                    # 11-14 — 짝 시즌마다 따로(한 짝 = 10 팀이라 크게 흔들림 — 참고)
    for y, g in pairs.groupby("올해"):
        uu, vv = (g["올해 기대 승률"] - 0.5).to_numpy(float), (g["다음 해 기대 승률"] - 0.5).to_numpy(float)
        by.append({"짝": f"{y} → {y + 1}", "팀": len(g), "이어지는 정도 b": round(float((uu * vv).sum() / (uu * uu).sum()), 3),
                   "상관": round(float(np.corrcoef(uu, vv)[0, 1]), 3)})
    return {"by_pair": pd.DataFrame(by), "b": b, "b_se": float(np.nanstd(bs, ddof=1)) if len(bs) > 1 else np.nan, "b_lo": float(np.nanquantile(bs, 0.025)),
            "b_hi": float(np.nanquantile(bs, 0.975)), "n": int(len(u)), "pairs": pairs,
            "resid_w": float(np.sqrt((res_w ** 2).sum() / max(len(u) - 1, 1))) if len(u) else np.nan}


def baseline_runs(wpct, rpg, x, games=GAMES):
    """승률 wpct 인 팀의 득점 · 실점(리그 평균 득점 수준 rpg 에서 — 득점 + 실점 = 2 × rpg × 경기)."""
    ratio = need_ratio(wpct, x)
    ra = rpg * games * 2 / (1 + ratio)
    return ratio * ra, ra


def next_year(ts, team, x, b, goal=100, games=GAMES, weights=(5, 4, 3, 2, 1), tie=0.0):
    """다음 해 기준선 — 그 팀의 득실점 기대 승률을 평균(.5) 쪽으로 b 만큼만 남긴 값, 그리고 거기서 goal 승까지 필요한 득실차.
    출발점 두 가지: '올해만'(b 를 잰 방식 그대로) · '최근 시즌 가중'(최근일수록 무겁게 5 · 4 · 3 — 한 해보다 덜 흔들리지만 b 를 잰 방식과는 다름).
    가정마다 b 그대로 · 95% 범위의 낮은 쪽 · 높은 쪽. 특별한 보강 없이 흘러가는 경우의 눈금입니다.
    goal 승 이상 확률 두 가지 — '실력 = 기준선' 은 다음 해 진짜 실력이 기준선과 똑같다고 보고 경기 운만 더한 값(이항분포)이라 너무 작게 나옵니다.
    '해마다의 변동 포함' 은 리그 팀들이 실제로 예측선에서 벗어난 크기(b['resid_w'] — 전력 변화 · 부상 · 운)를 표준편차로 한 정규분포 꼬리입니다.
    tie = 다음 해 무승부 비율(11-01 — 리그 평균): 기준선 승 = 기준선 승률 × (1 − tie) × games, goal 승 득실비도 그만큼 결정 경기가 줄어든 승률로."""
    q = ts[ts["팀"] == team].sort_values("시즌", ascending=False)
    e = np.asarray(pythag(q["득점"], q["실점"], q["시즌"].map(lambda s_: x_of(x, s_)).to_numpy(float)), float)   # 11-14 — 지난 시즌은 그 시즌 지수
    x = x_of(x)                                                # 다음 해(가상) = 합친 지수
    w = np.array(weights[:len(q)], float)
    last = q["시즌"].iloc[0]
    rpg = float(ts[ts["시즌"] == last]["득점"].sum() / ts[ts["시즌"] == last]["경기"].sum())
    need = need_ratio(goal_wpct(goal, games, tie), x)
    dr = 1.0 - tie
    rows = []
    for start, now in ((f"{last}만", float(e[0])), (f"최근 {len(q)}시즌 가중", float((e * w).sum() / w.sum()))):
        for name, bb in (("b 그대로", b["b"]), ("낮은 쪽(95%)", b["b_lo"]), ("높은 쪽(95%)", b["b_hi"])):
            base = 0.5 + bb * (now - 0.5)
            rs0, ra0 = baseline_runs(base, rpg, x, games)
            dd = (need * ra0 - rs0) / (1 + need)
            rows.append({"출발점": start, "가정": name, "이어지는 정도 b": round(bb, 3), "출발점 기대 승률": round(now, 3),
                         "다음 해 기준선 승률": round(base, 3), "기준선 승": round(base * dr * games, 3), f"{goal}승까지(승)": round(goal - base * dr * games, 3),
                         "필요 득실차 증가(점)": round(2 * dd),
                         f"{goal}승 이상 확률% (실력 = 기준선)": round(p_at_least(games, goal, base * dr) * 100, 2),
                         f"{goal}승 이상 확률% (해마다의 변동 포함)": round(p_at_least_normal(goal, base * dr * games, b["resid_w"]) * 100, 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 목표가 되는 조합
def goal_mix(rs, ra, x, rpg, goal=100, games=GAMES, tie=0.0):
    """득점 rs · 실점 ra(144경기)에서 goal 승의 득실비로 가는 네 가지 길 — 필요한 득점 · 실점과 리그 평균 대비 지수.
    타선만(실점 그대로) · 실점만(득점 그대로) · 같은 점수씩(득점 + d, 실점 − d) · 같은 비율씩(득점 × k, 실점 ÷ k)
    tie = 무승부 비율(11-01 — 리그 평균, goal 승 득실비를 정함)."""
    need = need_ratio(goal_wpct(goal, games, tie), x)
    d = (need * ra - rs) / (1 + need)
    k = math.sqrt(need / (rs / ra))
    lg = rpg * games
    rows = []
    for name, a, b in (("타선만", need * ra, ra), ("실점만", rs, rs / need), ("같은 점수씩", rs + d, ra - d), ("같은 비율씩", rs * k, ra / k)):
        rows.append({"길": name, "득점": round(a), "실점": round(b), "득점 증가": round(a - rs), "실점 감소": round(ra - b),
                     "득점지수": round(a / lg, 3), "실점지수": round(b / lg, 3), "득실비": round(a / b, 3)})
    return pd.DataFrame(rows)


def goal_grid(rs, ra, x, goal=100, games=GAMES, step=50, n=7, tie=0.0):
    """득점을 0 ~ step × (n − 1) 점 늘리고(행) 실점을 같은 폭으로 줄였을 때(열) — (기대 승수 표, goal 승 이상 확률% 표). tie = 무승부 비율(11-01 — 리그 평균)."""
    idx = [step * i for i in range(n)]
    W = pd.DataFrame(index=[f"득점 +{a}" for a in idx], columns=[f"실점 −{b}" for b in idx], dtype=float)
    P = W.copy()
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            p = float(pythag(rs + a, max(ra - b, 1.0), x))
            W.iloc[i, j], P.iloc[i, j] = round(p * (1 - tie) * games, 3), round(p_at_least(games, goal, p * (1 - tie)) * 100, 2)
    return W, _digits.pct(P)


# ------------------------------------------------------------ 자리별 (선수 단위 처방의 틀) — 10-21: ④ 값 · 같은 자리 기준
SPOT_N = {"타자": 9, "선발": 5, "구원": 7}            # 팀마다 '주전 자리' 수 — 타자 = 포지션 9곳(`positions`), 투수 = 그 역할 물량(이닝) 상위
SPOT_FULL = {"타자": 600, "선발": 144, "구원": 144}   # 풀시즌 물량(타석 · 이닝) — 수준을 '한 시즌 몇 점' 으로 읽기 위한 환산(10-17 사용자: 타자 600타석 · 투수 144이닝)
SPOT_UNIT = {"타자": "타석", "선발": "이닝", "구원": "이닝"}
SPOT_BEST_MIN = {"타자": 300, "선발": 72, "구원": 30}   # spot_levels 의 '최고' — 이 물량 이상인 선수 중에서
SPOT_LEVELS = (("같은 자리 평균", None), ("같은 자리 중앙값", 0.5), ("같은 자리 상위 25%", 0.75), ("같은 자리 상위 10%", 0.9))
SPOTS = POSITIONS + ["선발", "구원"]


def _part_of(spot):
    return spot if spot in ("선발", "구원") else "타자"


def _wq(v, w, q):
    """무게(물량)를 준 분위 — 기준군 물량 중 q 만큼이 이 값 아래."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    i = np.argsort(v)
    v, w = v[i], w[i]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))


def _base_rows(lp, season, spot):
    r = lp[(lp["시즌"] == season) & lp["기준군"] & (lp["물량"] > 0)]
    if spot in ("선발", "구원"):
        return r[r["구분"] == spot]
    if spot in POSITIONS:
        return r[r["주 자리"] == spot]
    return r[r["구분"] == "타자"]


def _spot_rate(lp, season, spot, q):
    """그 시즌 리그 같은 자리(spot — 포지션 9곳 · 선발 · 구원) 기준군의 수준 — 물량당 값의 q 분위(물량 가중). q 가 None 이면 기준군 평균."""
    if q is None:
        return _group_rate(lp, season, spot)
    r = _base_rows(lp, season, spot)
    return _wq(r["비율"], r["물량"], q) if len(r) else np.nan


def spot_levels(lp):
    """시즌 · 자리마다 리그 같은 자리 기준군의 수준 — 풀시즌 물량(타자 600타석 · 투수 144이닝)으로 환산한 ④ 값(리그 평균 타석 대비, 평균 구장).
    기준군 = 타자는 주 자리가 그 자리이고 288타석 이상, 투수는 리그 주전(선발 50 · 구원 70자리). 분위는 물량 가중.
    한 시즌 **관측값**의 분위라서 위쪽 끝(상위 10% · 최고)에는 그해 운이 좋았던 몫이 들어 있습니다 — `player_carry` 참고."""
    rows = []
    for sn in sorted(lp["시즌"].unique()):
        for spot in SPOTS:
            r = _base_rows(lp, sn, spot)
            if not len(r):
                continue
            part = _part_of(spot)
            full = SPOT_FULL[part]
            row = {"시즌": sn, "자리": spot, "기준군 인원": len(r), "환산 물량": f"{full}{SPOT_UNIT[part]}",
                   "같은 자리 평균": round(float(r["값"].sum() / r["물량"].sum()) * full, 3)}
            for name, q in SPOT_LEVELS[1:]:
                row[name] = round(_wq(r["비율"], r["물량"], q) * full, 3)
            big = r[r["물량"] >= SPOT_BEST_MIN[part]]
            row["최고"] = round(float(big["비율"].max()) * full, 3) if len(big) else np.nan
            row["최고 선수"] = f"{big.loc[big['비율'].idxmax(), '선수']}({big.loc[big['비율'].idxmax(), '팀']})" if len(big) else ""
            rows.append(row)
    return pd.DataFrame(rows)


def _team_slots(lp, team, season):
    """그 팀 · 그 시즌의 주전 줄 — 포지션 9곳(배정 순) · 선발 1 ~ 5 · 구원 1 ~ 7, 그리고 구분마다 비주전."""
    q = lp[(lp["시즌"] == season) & (lp["팀"] == team)]
    b = q[(q["구분"] == "타자") & q["주전"]].copy()
    b["_o"] = b["자리"].map({p: i for i, p in enumerate(POSITIONS)})
    b = b.sort_values("_o").drop(columns="_o")
    b["자리 이름"] = b["자리"]
    ps = []
    for part in ("선발", "구원"):
        p = q[(q["구분"] == part) & q["주전"]].sort_values("순위").copy()
        p["자리 이름"] = [f"{part} {i}" for i in p["순위"]]
        ps.append(p)
    return pd.concat([b] + ps, ignore_index=True), q[~q["주전"]]


def spot_table(lp, ts, team, season, games=GAMES):
    """그 팀 · 그 시즌의 자리마다 — 선수 · 물량 · ④ 값 · 같은 자리 주전 평균 대비 · 대체 선수 대비, 그리고 **그 자리가 최소한 그 수준이었다면** 더 벌리는 점수.
    자리 = 포지션 9곳(그 팀에서 맡은 자리) · 선발 1 ~ 5 · 구원 1 ~ 7(물량 순), 그 밖의 선수는 구분마다 '나머지' 한 줄.
    점수는 그 팀 구장의 점수 · games 경기 환산. 물량(타석 · 이닝)은 그 선수가 실제로 나온 만큼 그대로 둡니다.
        → 같은 자리 평균  그 선수가 평균 아래일 때만 평균까지의 차이(나머지 줄 = 비주전 **전체 합**이 각자 주 자리 평균 아래일 때 그 차이 — 한 명씩 고르지 않음:
                          물량이 적은 선수는 운으로도 평균 아래가 되므로 아래인 선수만 골라 더하면 운이 나빴던 몫까지 셉니다)
        → 같은 자리 중앙값 …  같은 자리 기준군의 그 분위(`spot_levels`)보다 아래일 때만 그 차이. 이미 그 위면 0. 나머지 줄은 0(백업은 그대로)"""
    me = ts[(ts["팀"] == team) & (ts["시즌"] == season)].iloc[0]
    f = float(me["구장계수"]) if "구장계수" in ts.columns else 1.0
    k = games / float(me["경기"]) * f
    main, rest = _team_slots(lp, team, season)
    rows = []
    for r in main.to_dict("records"):
        spot = r["자리"] if r["구분"] == "타자" else r["구분"]
        part = r["구분"]
        ok = r["물량"] > 0
        sub, nsub, vsub = _sub_rate(lp, season, team, spot)
        row = {"구분": part, "자리": r["자리 이름"], "선수": r["선수"], "물량": round(r["물량"], 3), "④ 값(점)": round(r["값"] * k, 3),
               "기록 값(점)": round(r["값 기록"] * k, 3), "풀시즌 환산": round(r["비율"] * SPOT_FULL[part] * f, 3) if ok else np.nan,
               "같은 자리 주전 평균 대비": round((r["비율"] - _group_rate(lp, season, spot)) * r["물량"] * k, 3) if ok else np.nan,
               f"{team} 대체 대비": round((r["비율"] - sub) * r["물량"] * k, 3) if ok and pd.notna(sub) else np.nan,
               f"{team} 대체(인원 · 물량)": f"{nsub}명 · {vsub:.0f}" if nsub else "없음"}
        for name, q in SPOT_LEVELS:
            lv = _spot_rate(lp, season, spot, q)
            row[f"→ {name}"] = round(max(0.0, lv - r["비율"]) * r["물량"] * k, 3) if ok and pd.notna(lv) else 0.0
        rows.append(row)
    for part in ("타자", "선발", "구원"):
        rr = rest[(rest["구분"] == part) & (rest["물량"] > 0)]
        gap = 0.0
        for r in rr.to_dict("records"):
            g = _group_rate(lp, season, r["주 자리"] if part == "타자" else part)
            gap += (g - r["비율"]) * r["물량"] if pd.notna(g) else 0.0
        row = {"구분": part, "자리": f"{part} 나머지({len(rr)}명)", "선수": "", "물량": round(float(rr["물량"].sum()), 3),
               "④ 값(점)": round(float(rr["값"].sum()) * k, 3), "기록 값(점)": round(float(rr["값 기록"].sum()) * k, 3),
               "풀시즌 환산": round(float(rr["값"].sum() / rr["물량"].sum()) * SPOT_FULL[part] * f, 3) if rr["물량"].sum() > 0 else np.nan,
               "같은 자리 주전 평균 대비": round(-gap * k, 3), f"{team} 대체 대비": np.nan, f"{team} 대체(인원 · 물량)": ""}
        for name, q in SPOT_LEVELS:
            row[f"→ {name}"] = round(max(0.0, gap) * k, 3) if q is None else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def spot_scenarios(spot, rs, ra, x, goal=100, games=GAMES, tie=0.0):
    """자리 표(`spot_table`)의 '→ 수준' 열을 다 더하면 — 시나리오마다 득점 · 실점 · 기대 승 · goal 승 이상 확률.
    rs · ra = 그 팀의 득점 · 실점(games 경기 환산, ts 의 기준 — 기본은 실책 뺀 점수). 타자 몫은 득점에 더하고 선발 · 구원 몫은 실점에서 뺍니다.
    ④ 값은 RE24 득점가치(실책 출루는 아웃 쪽)라 실책 뺀 득점 · 자책과 같은 눈금에 가깝습니다.
    tie = 그 팀-시즌 무승부 비율(11-01 — 같은 시즌을 바꿔 보는 것이라 실제 줄과 같은 비율)."""
    names = [("실제", None), ("평균 아래인 주전 자리 · 비주전 전체가 같은 자리 평균", "→ 같은 자리 평균")] + \
            [(f"주전 자리가 전부 최소 {n}", f"→ {n}") for n, q in SPOT_LEVELS if q is not None]
    rows = []
    for name, col in names:
        g = {p: (float(spot.loc[spot["구분"] == p, col].sum()) if col else 0.0) for p in ("타자", "선발", "구원")}
        a, b = rs + g["타자"], ra - g["선발"] - g["구원"]
        p = float(pythag(a, max(b, 1.0), x))
        rows.append({"시나리오": name, "타자 +": round(g["타자"]), "선발 −": round(g["선발"]), "구원 −": round(g["구원"]),
                     "득점": round(a), "실점": round(b), "득실비": round(a / b, 3), "기대 승": round(p * (1 - tie) * games, 3),
                     f"{goal}승 이상 확률%": round(p_at_least(games, goal, p * (1 - tie)) * 100, 2)})
    return pd.DataFrame(rows)


def spot_goal_level(lp, ts, team, season, x, goal=100, games=GAMES):
    """그 팀의 주전 자리(포지션 9 · 선발 5 · 구원 7)가 **전부 최소 같은 자리 상위 몇 %** 수준이어야 goal 승 득실비가 되나.
    반환 dict: q(분위 — 0.9 면 상위 10%) · 상위% · 기대 승 · 닿음(False 면 같은 자리 최고 쪽으로도 못 닿음) ·
              수준(자리마다 풀시즌 환산 점수) · 인원(구분마다 (기준군 인원, 그중 그 수준 이상, 그중 그 팀)).
    물량 · 백업은 그대로 둡니다. 분위는 한 시즌 관측값 기준이라 실제로 그런 선수를 모으기는 이 숫자보다 어렵습니다."""
    me = ts[(ts["팀"] == team) & (ts["시즌"] == season)].iloc[0]
    f = float(me["구장계수"]) if "구장계수" in ts.columns else 1.0
    k = games / float(me["경기"])
    rs, ra = float(me["득점"]) * k, float(me["실점"]) * k
    dr = 1.0 - float(me["무"]) / float(me["경기"])        # 11-01 — 그 팀-시즌 무승부 비율을 뺀 승으로 goal 과 견줌
    main, _ = _team_slots(lp, team, season)
    main = main[main["물량"] > 0]
    spots = [r["자리"] if r["구분"] == "타자" else r["구분"] for r in main.to_dict("records")]

    def wins(q):
        a, b = rs, ra
        for r, spot in zip(main.to_dict("records"), spots):
            lv = _spot_rate(lp, season, spot, q)
            g = max(0.0, lv - r["비율"]) * r["물량"] * k * f if pd.notna(lv) else 0.0
            a, b = (a + g, b) if r["구분"] == "타자" else (a, b - g)
        return float(pythag(a, max(b, 1.0), x)) * dr * games

    lo, hi = 0.5, 0.999
    ok = wins(hi) >= goal
    if ok and wins(lo) < goal:
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if wins(mid) < goal else (lo, mid)
    q = hi if ok else 0.999
    if ok and wins(0.5) >= goal:
        q = 0.5
    cnt = {}
    for part in ("타자", "선발", "구원"):
        n = a_ = t_ = 0
        for spot in (POSITIONS if part == "타자" else [part]):
            r = _base_rows(lp, season, spot)
            lv = _spot_rate(lp, season, spot, q)
            n += len(r); a_ += int((r["비율"] >= lv).sum()); t_ += int(((r["비율"] >= lv) & (r["팀"] == team)).sum())
        cnt[part] = (n, a_, t_)
    lev = {spot: round(_spot_rate(lp, season, spot, q) * SPOT_FULL[_part_of(spot)] * f, 3) for spot in SPOTS}
    return {"q": q, "상위%": round(100 * (1 - q), 2), "기대 승": round(wins(q), 3), "닿음": bool(ok), "수준": lev, "인원": cnt}


def player_carry(lp, min_vol=None, n_boot=2000, seed=0):
    """선수의 ④ 값(풀시즌 환산 점수)이 **다음 해로 얼마나 이어지나** — 구분마다 같은 선수의 이어진 두 시즌 짝으로
    다음 해 = a + b × 올해 (보통의 직선 맞추기). 두 시즌 모두 물량이 min_vol(타자 300타석 · 선발 80이닝 · 구원 30이닝) 이상인 짝만.
    반환: 구분 · 짝 수 · b · b 표준오차(선수 단위 복원추출) · 절편 a · 상관 · 올해 +20점 → 다음 해 기대 · 올해 −20점 → 다음 해 기대.
    b 가 1 보다 작은 만큼 평균 쪽으로 돌아갑니다(올해 값에 운이 섞여 있었고 기량도 변함). 두 해 모두 많이 뛴 선수만 남으므로
    (크게 부진한 선수는 이듬해 출전이 줄어 빠짐) 이 표는 실제보다 '잘 이어지는' 쪽으로 치우쳐 있습니다."""
    min_vol = min_vol or {"타자": 300, "선발": 80, "구원": 30}
    g = lp.groupby(["시즌", "구분", "코드"]).agg(물량=("물량", "sum"), 값=("값", "sum")).reset_index()
    g["_y"] = g["시즌"].astype(int)
    g = g[g["물량"] >= g["구분"].map(min_vol)]
    g["v"] = g["값"] / g["물량"] * g["구분"].map(SPOT_FULL)
    m = g.merge(g.assign(_y=g["_y"] - 1), on=["구분", "코드", "_y"], suffixes=("", "_다음"))
    rng = np.random.default_rng(seed)
    rows = []
    for part in ("타자", "선발", "구원"):
        q = m[m["구분"] == part]
        if len(q) < 5:
            continue
        u, v = q["v"].to_numpy(float), q["v_다음"].to_numpy(float)
        b, a = np.polyfit(u, v, 1)
        codes = q["코드"].to_numpy()
        uniq = np.unique(codes)
        idx = {c: np.where(codes == c)[0] for c in uniq}
        bs = []
        for _ in range(n_boot):
            ii = np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq))])
            if np.ptp(u[ii]) > 0:
                bs.append(np.polyfit(u[ii], v[ii], 1)[0])
        rows.append({"구분": part, "기준": f"두 해 모두 {min_vol[part]}{SPOT_UNIT[part]} 이상", "짝 수": len(q), "이어지는 정도 b": round(float(b), 3),
                     "b 표준오차": round(float(np.std(bs, ddof=1)), 3), "절편 a": round(float(a), 3),
                     "상관": round(float(np.corrcoef(u, v)[0, 1]), 3), "올해 +20점 → 다음 해": round(float(a + 20 * b), 3),
                     "올해 −20점 → 다음 해": round(float(a - 20 * b), 3), "올해 값의 표준편차": round(float(u.std(ddof=1)), 3)})
    return pd.DataFrame(rows)


def spot_multi(lp, ts, team, season):
    """그 팀 · 그 시즌 주전 자리의 선수마다 **가진 시즌을 전부 합친** ④ 값 — 한 해에 튄 값과 여러 해에 걸친 수준을 가려 보기 위한 표.
    그 선수의 기록은 팀을 가리지 않고 같은 구분(타자 · 선발 · 구원)끼리 모읍니다. 점수는 풀시즌 물량(SPOT_FULL) 환산 · 그 팀 구장 기준.
    열: 자리 · 선수 · 시즌마다 (물량, 풀시즌 환산) · 합친 물량 · 합친 풀시즌 환산 · 그 시즌 − 합친 값(+ 면 그 시즌이 평소보다 좋았음).
    합친 값이 한 시즌 값보다 믿을 만합니다(표본이 2 ~ 3배). 다만 나이 · 부상으로 기량이 변한 선수는 옛 시즌이 지금을 말해 주지 않습니다."""
    me = ts[(ts["팀"] == team) & (ts["시즌"] == season)].iloc[0]
    f = float(me["구장계수"]) if "구장계수" in ts.columns else 1.0
    sns = sorted(lp["시즌"].unique())
    g = lp.groupby(["구분", "코드", "시즌"]).agg(물량=("물량", "sum"), 값=("값", "sum")).reset_index()
    main, _ = _team_slots(lp, team, season)
    rows = []
    for r in main.to_dict("records"):
        part = r["구분"]
        full = SPOT_FULL[part] * f
        h = g[(g["구분"] == part) & (g["코드"] == r["코드"])].set_index("시즌")
        row = {"자리": r["자리 이름"], "선수": r["선수"]}
        for s in sns:
            ok = s in h.index and h.loc[s, "물량"] > 0
            row[f"{s} 물량"] = round(float(h.loc[s, "물량"]), 3) if ok else np.nan
            row[f"{s} 풀시즌 환산"] = round(float(h.loc[s, "값"] / h.loc[s, "물량"]) * full, 3) if ok else np.nan
        tot = float(h["값"].sum() / h["물량"].sum()) * full if h["물량"].sum() > 0 else np.nan
        row["합친 물량"] = round(float(h["물량"].sum()), 3)
        row["합친 풀시즌 환산"] = round(tot, 3)
        row[f"{season} − 합친 값"] = round(row[f"{season} 풀시즌 환산"] - tot, 3)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------ ④ 에 없는 값 — 주루 · 실책 · 폭투 / 포일 (11-14, 2번 결과를 읽어 붙임)
def extra_values(out_dir, pc, team):
    """그 팀 선수-시즌 표(`player_compare`) 옆에 **④ 보정 성적에 없는 값**을 붙임 — 2번 노트북이 저장한 CSV 를 읽기만 함(없으면 그 열은 비움).
        주루(점)            2번 47부 `2_타격주루득점_*.csv` 의 주루(기회마다 실제 − 리그 기대, 득점) — 타자 줄
        실책(점)            2번 45부 `2_조정실책_선수_{시즌}.csv` 의 (b) 실책 순간 기대 실점에 − 를 붙인 값(준 만큼 −, 리그 평균 대비가 아님) — 타자 줄
        폭투(점)            2번 49부 `2_폭투포일_투수_*.csv` — 리그 율이었다면의 값 − 실제 준 득점 가치(+ 가 덜 줌) — 투수(물량이 큰 줄에)
        폭투 · 포일 막음(점) 2번 49부 `2_폭투포일_포수_*.csv` 의 막은 득점(리그 대비) — 그 팀 포수(이름으로 맞춤)
    '④ + 더한 값' = 같은 자리 주전 평균 대비(④) + 위 값들(빈 칸은 0). 값마다 기준이 달라(리그 기대 대비 / 그대로) 참고용 합입니다.
    반환 (표, 못 읽은 파일 안내 리스트)."""
    t = pc.copy()
    t["_code"] = t["코드"].astype(str).str.extract(r"(\d+)")[0]
    miss = []
    for c in ("주루(점)", "실책(점)", "폭투(점)", "폭투 · 포일 막음(점)"):
        t[c] = np.nan
    # 12-04 사용자 5 — 실제로 읽는 파일마다 만든 코드 지문 견주기(`CSV_STAMP.warn` — 다르거나 지문 파일이 없으면 경고 줄 + `결과/_실행알림.csv`, 계속 돎) ·
    #   47 · 49부 파일 고르기 = `CSV_STAMP.pick`(대응표 글 꼴 · '_합_' 뺌 · 이름순 마지막 — 후보가 여럿이면 경고, 예전 49부는 '_합_' 를 안 뺐음)
    f = CSV_STAMP.pick(out_dir, "47부 타격주루", where="4번 extra_values 주루")
    if f:
        CSV_STAMP.warn(f, "47부 타격주루", where="4번 extra_values 주루")
        r = pd.read_csv(f, dtype={"batter_code": str, "시즌": str})
        m = r.groupby(["시즌", "batter_code"])["주루"].sum().to_dict()
        bat = t["구분"] == "타자"
        t.loc[bat, "주루(점)"] = [m.get((s_, c_), np.nan) for s_, c_ in zip(t.loc[bat, "시즌"], t.loc[bat, "_code"])]
    else:
        miss.append("2_타격주루득점_*.csv (2번 47부)")
    for sn in sorted(t["시즌"].unique()):
        f = os.path.join(out_dir, f"2_조정실책_선수_{sn}.csv")
        if not os.path.exists(f):
            miss.append(f"2_조정실책_선수_{sn}.csv (2번 45부 — 그 시즌으로 돌려야 생김)")
            continue
        CSV_STAMP.warn(f, "45부 조정실책", where=f"4번 extra_values 실책 {sn}")       # 12-04 사용자 5 — 45부 시즌 파일 하나하나
        r = pd.read_csv(f, dtype={"야수코드": str})
        m = r[r["팀"] == team].groupby("야수코드")["(b) 기대 실점"].sum().to_dict()
        q = (t["시즌"] == sn) & (t["구분"] == "타자")
        t.loc[q, "실책(점)"] = [-m[c_] if c_ in m else 0.0 for c_ in t.loc[q, "_code"]]
    f = CSV_STAMP.pick(out_dir, "49부 폭투포일 투수", where="4번 extra_values 폭투")
    if f:
        CSV_STAMP.warn(f, "49부 폭투포일 투수", where="4번 extra_values 폭투")
        r = pd.read_csv(f, dtype={"투수코드": str, "시즌": str})
        r["투수코드"] = r["투수코드"].str.extract(r"(\d+)")[0]
        lg = (r.groupby("시즌")["득점가치"].sum() / r.groupby("시즌")["주자 있을 때 공"].sum()).to_dict()
        r["_v"] = r["시즌"].map(lg) * r["주자 있을 때 공"] - r["득점가치"]
        m = r.groupby(["시즌", "투수코드"])["_v"].sum().to_dict()
        pit = t[t["구분"] != "타자"]
        top = pit.sort_values("물량", ascending=False).drop_duplicates(["시즌", "_code"]).index
        t.loc[top, "폭투(점)"] = [m.get((s_, c_), np.nan) for s_, c_ in zip(t.loc[top, "시즌"], t.loc[top, "_code"])]
    else:
        miss.append("2_폭투포일_투수_*.csv (2번 49부)")
    f = CSV_STAMP.pick(out_dir, "49부 폭투포일 포수", where="4번 extra_values 폭투 · 포일 막음")
    if f:
        CSV_STAMP.warn(f, "49부 폭투포일 포수", where="4번 extra_values 폭투 · 포일 막음")
        r = pd.read_csv(f, dtype={"시즌": str})
        m = r[r["팀"] == team].groupby(["시즌", "포수"])["막은 득점(리그 대비)"].sum().to_dict()
        nm = t["선수"].astype(str).str.replace(r"\(.*\)$", "", regex=True)
        bat = t["구분"] == "타자"
        t.loc[bat, "폭투 · 포일 막음(점)"] = [m.get((s_, n_), np.nan) for s_, n_ in zip(t.loc[bat, "시즌"], nm[bat])]
    else:
        miss.append("2_폭투포일_포수_*.csv (2번 49부)")
    base = [c for c in t.columns if c.startswith("같은 자리 주전 평균 대비(④)")]
    ex = ["주루(점)", "실책(점)", "폭투(점)", "폭투 · 포일 막음(점)"]
    t["더한 값(점)"] = t[ex].fillna(0).sum(axis=1)
    if base:
        t["④ + 더한 값"] = t[base[0]] + t["더한 값(점)"]
    keep = ["시즌", "구분", "선수", "자리", "주전", "물량"] + base + ex + ["더한 값(점)"] + (["④ + 더한 값"] if base else [])
    return t[[c for c in keep if c in t.columns]], miss


# ------------------------------------------------------------ 2027 로스터 (11-14 — 13부)
def entry_from_nb7(path, team):
    """7번 노트북의 `ENTRY = {팀: {"투수": [...], "타자": [...]}}` 에서 그 팀 명단을 글자 그대로 읽음. 없거나 비었으면 None."""
    import ast
    import json
    try:
        nb = json.load(open(path, encoding="utf-8"))
    except OSError:
        return None
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        try:
            tree = ast.parse("".join(c["source"]))
        except SyntaxError:
            continue
        for st in tree.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and getattr(st.targets[0], "id", "") == "ENTRY":
                try:
                    e = ast.literal_eval(st.value).get(team) or {}
                except (ValueError, SyntaxError):
                    return None
                return e if (e.get("투수") or e.get("타자")) else None
    return None


def _level(lp, part, code, weights):
    """그 선수의 **가진 시즌을 합친** 물량당 ④ 값 — 최근 시즌일수록 무겁게(weights: 최근부터). 같은 구분(타자 · 선발 · 구원)의 기록만, 팀은 가리지 않음."""
    h = lp[(lp["구분"] == part) & (lp["코드"].astype(str) == str(code)) & (lp["물량"] > 0)].groupby("시즌").agg(물량=("물량", "sum"), 값=("값", "sum"))
    if not len(h):
        return np.nan, 0.0, ""
    h = h.sort_index(ascending=False)
    w = np.array(list(weights[:len(h)]) + [weights[-1]] * max(len(h) - len(weights), 0), float)
    return float((h["값"] * w).sum() / (h["물량"] * w).sum()), float(h["물량"].sum()), " · ".join(h.index[::-1])


def roster_projection(lp, ts, team, last, x, roster=None, entry=None, goal=100, games=GAMES, tie=0.0, weights=(5, 4, 3)):
    """**2027 로스터**를 마지막 시즌(last) 자리 틀에 앉혀 본 득점 · 실점 · 기대 승(11-14 사용자 — 처방을 실제 명단으로).

    틀 = last 시즌 그 팀의 주전 자리 21곳(포지션 9 · 선발 5 · 구원 7)과 그 자리의 물량(타석 · 이닝) — 물량 · 비주전(백업)은 last 그대로.
    자리마다 앉는 선수:
        roster = {"포수": "이름", …, "선발 1": "이름", …, "구원 7": "이름"} 에 적은 자리는 그 선수,
        안 적은 자리는 entry(7번 `ENTRY` 의 그 팀 {"투수": […], "타자": […]})가 있으면 명단 안에서 자동으로
            (타자 = 그 자리가 가장 최근 주 자리였던 선수 중 합친 수준이 가장 높은 선수, 투수 = 최근 구분이 그 역할인 투수를 합친 수준 순으로),
        그래도 없으면 last 시즌 그 자리 선수 그대로.
    선수 수준 = 그 선수의 가진 시즌(④ 가 있는 시즌)을 합친 물량당 ④ 값(최근일수록 무겁게 weights) — **한 해 값이 아니라 여러 해 수준**.
        리그 평균 쪽으로 당기지 않습니다(값 그대로). 기록이 없는 선수(새 외국인 · 신인)는 같은 자리 기준군 평균으로 두고 표에 표시.
    득점 · 실점 = last 시즌 (엔진 기준) 득점 · 실점 + Σ (새 수준 − last 그 자리 실제 수준) × 물량(그 팀 구장 · games 경기 환산). 타자 몫은 득점에, 투수 몫은 실점에서 뺌.
    기대 승 = 피타고리안(x — 다음 해라 합친 지수) × (1 − tie) × games, goal 승 이상 확률은 경기 운만.
    반환 (자리 표, 요약 표)."""
    me = ts[(ts["팀"] == team) & (ts["시즌"] == last)].iloc[0]
    f = float(me["구장계수"]) if "구장계수" in ts.columns else 1.0
    k = games / float(me["경기"])
    rs0, ra0 = float(me["득점"]) * k, float(me["실점"]) * k
    main, _ = _team_slots(lp, team, last)
    roster = dict(roster or {})
    names = lp.sort_values("시즌").drop_duplicates(["코드", "구분"], keep="last")
    by_name = {}
    for r in names.to_dict("records"):
        by_name.setdefault(str(r["선수"]), []).append(r)
        by_name.setdefault(re.sub(r"\(.*\)$", "", str(r["선수"])), []).append(r)

    def find(nm, part):
        c = [r for r in by_name.get(str(nm), []) if (r["구분"] == "타자") == (part == "타자")]
        c = [r for r in c if r["구분"] == part] or c
        codes = {str(r["코드"]) for r in c}
        if len(codes) > 1:
            raise ValueError(f"'{nm}' — 같은 이름이 여러 명({sorted(codes)}). '이름(코드 뒷자리)' 로 적어 주세요")
        return str(c[0]["코드"]) if c else None

    auto = {}
    if entry:                                                   # 7번 ENTRY — 명단 안에서 자리를 자동으로
        used = set()
        cand = []
        for nm in entry.get("타자", []):
            c = find(nm, "타자")
            if c:
                h = lp[(lp["구분"] == "타자") & (lp["코드"].astype(str) == c)].sort_values("시즌")
                cand.append((nm, c, h["주 자리"].iloc[-1] if len(h) else None, _level(lp, "타자", c, weights)[0]))
        for r in main[main["구분"] == "타자"].to_dict("records"):
            best = max((x_ for x_ in cand if x_[2] == r["자리"] and x_[1] not in used and x_[3] == x_[3]), key=lambda z: z[3], default=None)
            if best:
                auto[r["자리 이름"]] = best[0]; used.add(best[1])
        for part in ("선발", "구원"):
            pc = []
            for nm in entry.get("투수", []):
                c = find(nm, part)
                if c and c not in used:
                    h = lp[(lp["구분"] != "타자") & (lp["코드"].astype(str) == c)].sort_values(["시즌", "물량"])
                    if len(h) and h["구분"].iloc[-1] == part:
                        pc.append((nm, c, _level(lp, part, c, weights)[0]))
            pc = sorted([z for z in pc if z[2] == z[2]], key=lambda z: -z[2])
            for r, z in zip(main[main["구분"] == part].to_dict("records"), pc):
                auto[r["자리 이름"]] = z[0]; used.add(z[1])
    rows, d_rs, d_ra = [], 0.0, 0.0
    for r in main.to_dict("records"):
        part, spot = r["구분"], (r["자리"] if r["구분"] == "타자" else r["구분"])
        nm = roster.get(r["자리 이름"], auto.get(r["자리 이름"]))
        src = "직접 적음" if r["자리 이름"] in roster else ("7번 명단(자동)" if r["자리 이름"] in auto else f"{last} 그대로")
        code = find(nm, part) if nm is not None else str(r["코드"])
        who = nm if nm is not None else r["선수"]
        lv, vol, sns = _level(lp, part, code, weights) if code else (np.nan, 0.0, "")
        if not lv == lv:
            lv, src = _group_rate(lp, last, spot), src + " · 기록 없음 → 같은 자리 평균"
        gain = (lv - r["비율"]) * r["물량"] * k * f if r["물량"] > 0 and lv == lv else 0.0
        if part == "타자":
            d_rs += gain
        else:
            d_ra += gain
        full = SPOT_FULL[part] * f
        rows.append({"구분": part, "자리": r["자리 이름"], f"{last} 선수": r["선수"], f"{last} 풀시즌 환산": round(r["비율"] * full, 3) if r["물량"] > 0 else np.nan,
                     "앉힌 선수": who, "어디서": src, "합친 시즌": sns, "합친 물량": round(vol, 1), "합친 풀시즌 환산": round(lv * full, 3) if lv == lv else np.nan,
                     "물량(틀)": round(r["물량"], 1), "더 벌리는 점수": round(gain, 3)})
    out = []
    for name, a, b in ((f"{last} 실제(엔진 기준)", rs0, ra0), ("2027 로스터(자리 틀 = " + str(last) + ")", rs0 + d_rs, ra0 - d_ra)):
        p = float(pythag(a, max(b, 1.0), x))
        out.append({"구성": name, "득점": round(a, 1), "실점": round(b, 1), "득실비": round(a / b, 3), "기대 승률": round(p, 3),
                    "기대 승": round(p * (1 - tie) * games, 3), f"{goal}승 이상 확률%": round(p_at_least(games, goal, p * (1 - tie)) * 100, 2),
                    f"{goal}승 필요 득실비": round(need_ratio(goal_wpct(goal, games, tie), x), 3)})
    return pd.DataFrame(rows), pd.DataFrame(out)


# ------------------------------------------------------------ 성분 (삼진 · 볼넷 · 홈런 / 인플레이 / 나머지)
EV_TTO = ("SO", "BB", "HBP", "HR")          # 수비가 끼지 않는 결과 — 삼진 · 볼넷 · 몸에 맞는 볼 · 홈런
EV_NOBIP = EV_TTO + ("CI",)                 # 인플레이 타구가 아닌 결과(타격방해 포함 — 시즌에 한두 번). 그 밖의 결과는 전부 인플레이 타구
COMP = ("삼진 · 볼넷 · 홈런", "인플레이", "나머지")


def event_tables(seasons, folder=".", verbose=True, games_keep=None):
    """투구 기록(`kbo_{시즌}_regular.csv`) → 타석 결과(evt)별 개수와 RE24 합. dict
    bat : 시즌 · 팀(공격) · 코드 · 타자 · 결과 · n · re
    pit : 시즌 · 팀(수비) · 코드 · 투수 · 구분(선발 · 구원) · 결과 · n · re
    val : 시즌 · 결과 · n · 값(그 결과의 리그 평균 RE24 — 그 결과 하나가 평균적으로 바꾸는 기대득점).
          11-28 사용자 — 끝내기 · 콜드 등 3아웃 전에 끝난 반이닝(`_last`)의 타석은 값에서 뺌(`event_values` 와 같은 정의 — 이닝이 끊겨 RE24 가 틀어짐).
          bat · pit 은 그 타석도 그대로 셈(선수 타석 수 · 합계는 그대로).
    RE24 는 `_3_re24`(리그 기대득점 표)로 채점한 타석별 값입니다. games_keep 은 `pa_tables` 와 같음."""
    bat, pit, val = [], [], []
    for sn in map(str, seasons):
        d = pd.read_csv(os.path.join(folder, f"kbo_{sn}_regular.csv"), low_memory=False)
        d = _drop_exc_games(_keep_games(d, games_keep))      # 11-30 — '경기째' 5경기 뺌(`pa_tables` 와 같은 기준)
        d["season"] = d["season"].astype(int).astype(str)
        pa = RE.pa_states(d, season=sn, verbose=False)
        res = RE.re24(pa, RE.re_table(pa, verbose=False), verbose=False).dropna(subset=["RE24"])
        _nm = dict(zip(res["pitcher_code"].astype(str), res["pitcher_name"]))
        res = res.assign(batter_code=res["batter_code"].astype(str),
                         pitcher_code=res["rec_pitcher_code"].astype(res["pitcher_code"].dtype).astype(str))     # 12-02 사용자 — 투수 몫은 기록 투수(규칙 9.16⒣)
        res["pitcher_name"] = res["pitcher_code"].map(_nm).fillna(res["pitcher_name"])
        b = res.groupby(["bat_team", "batter_code", "evt"]).agg(타자=("batter_name", "last"), n=("RE24", "size"), re=("RE24", "sum")).reset_index()
        b = b.rename(columns={"bat_team": "팀", "batter_code": "코드", "evt": "결과"})
        p = res.groupby(["field_team", "pitcher_code", "pitcher_role", "evt"]).agg(투수=("pitcher_name", "last"), n=("RE24", "size"),
                                                                                    re=("RE24", "sum")).reset_index()
        p = p.rename(columns={"field_team": "팀", "pitcher_code": "코드", "pitcher_role": "구분", "evt": "결과"})
        for t, who in ((b, "타자"), (p, "투수")):                       # 같은 팀 동명이인은 코드 뒷자리를 붙임
            dup = t.groupby(["팀", who])["코드"].transform("nunique") > 1
            t[who] = np.where(dup, t[who] + "(" + t["코드"].str[-4:] + ")", t[who])
            t.insert(0, "시즌", sn)
        if "_last" not in res.columns:
            raise ValueError(f"event_tables: {sn} — 타석표에 '_last'(3아웃 전에 끝난 반이닝) 칸이 없음(`_3_re24.pa_states` 옛 판?) — 멈춤")
        if res["_last"].isna().any():
            raise ValueError(f"event_tables: {sn} — '_last' 칸에 빈 값 {int(res['_last'].isna().sum())}개 — 멈춤")
        core = res[~res["_last"].astype(bool)]          # 11-28 사용자 — 끝내기 · 콜드 반이닝 타석은 결과별 값에서 뺌
        v = core.groupby("evt").agg(n=("RE24", "size"), 값=("RE24", "mean")).reset_index().rename(columns={"evt": "결과"})
        miss = sorted(set(res["evt"].dropna()) - set(v["결과"]))
        if miss:
            raise ValueError(f"event_tables: {sn} — 끝내기 · 콜드 반이닝 밖에는 없는 결과 {miss} 라 값을 못 잼 — 멈춤")
        v.insert(0, "시즌", sn)
        bat.append(b), pit.append(p), val.append(v)
        if verbose:
            print(f"  {sn}: {len(res):,}타석 · 결과 {len(v)}가지")
    return {"bat": pd.concat(bat, ignore_index=True), "pit": pd.concat(pit, ignore_index=True), "val": pd.concat(val, ignore_index=True)}


def components(t, val, keys):
    """결과별 표(`event_tables` 의 bat · pit) → keys 묶음마다 타석 수 n 과 **리그 평균 타석 대비 점수**(공격 쪽 부호 — + 면 점수가 더 남)의 세 성분.

        합계               = RE24 합 − n × 리그 타석당 RE24
        삼진 · 볼넷 · 홈런  = 그 네 가지 결과(삼진 · 볼넷 · 몸에 맞는 볼 · 홈런)를 리그 평균 가치로 셈 + 인플레이 타구 **개수** × 인플레이 평균 가치
                             (공을 맞혀 내보낸 횟수까지 — 타구가 안타가 됐는지는 보지 않음)
        인플레이           = 인플레이 타구가 무엇이 됐나(안타 · 장타 · 아웃 · 병살 · 실책 …)를 리그 평균 가치로 센 값 − 개수 × 인플레이 평균 가치
        나머지             = 실제 RE24 − 결과를 리그 평균 가치로 센 값 — 같은 결과가 주자 있을 때 몰렸나, 그리고 타석 중 도루 · 폭투 · 추가 진루
    세 성분의 합 = 합계. 리그 전체로는 세 성분 모두 거의 0 입니다(11-28 — 결과별 값이 끝내기 · 콜드 반이닝 타석을 빼고 잰 평균이라 정확히 0 은 아님). 열: keys · n · 합계 · COMP 세 열 · 결과별 개수(SO BB HBP HR 안타 타구)
    — 타구 = 인플레이 타구 수에서 희생번트를 뺀 것(인플레이 안타율의 분모)."""
    x = t.merge(val[["시즌", "결과", "값"]], on=["시즌", "결과"], how="left")
    x["lw"] = x["n"] * x["값"]
    bip = ~x["결과"].isin(EV_NOBIP)
    x["n_bip"], x["lw_bip"] = np.where(bip, x["n"], 0), np.where(bip, x["lw"], 0.0)
    for e in EV_TTO:
        x[e] = np.where(x["결과"] == e, x["n"], 0)
    x["안타"] = np.where(x["결과"].isin(("1B", "2B", "3B")), x["n"], 0)
    x["_den"] = np.where(bip & (x["결과"] != "SH"), x["n"], 0)          # 인플레이 안타율의 분모(희생번트 제외)
    lg = x.groupby("시즌").agg(n=("n", "sum"), re=("re", "sum"), n_bip=("n_bip", "sum"), lw_bip=("lw_bip", "sum"))
    zero, vbip = (lg["re"] / lg["n"]).to_dict(), (lg["lw_bip"] / lg["n_bip"]).to_dict()
    g = x.groupby(list(keys))[["n", "re", "lw", "n_bip", "lw_bip", *EV_TTO, "안타", "_den"]].sum().reset_index()
    z = g["시즌"].map(zero).to_numpy(float)
    vb = g["시즌"].map(vbip).to_numpy(float)
    g["합계"] = g["re"] - g["n"] * z
    g[COMP[0]] = (g["lw"] - g["lw_bip"]) + g["n_bip"] * vb - g["n"] * z
    g[COMP[1]] = g["lw_bip"] - g["n_bip"] * vb
    g[COMP[2]] = g["re"] - g["lw"]
    return g.rename(columns={"_den": "타구"}).drop(columns=["re", "lw", "n_bip", "lw_bip"])


def _pit_components(ev, keys):
    """투수 쪽 성분 — **같은 역할(선발 · 구원)의 리그 평균 투수 대비**, + 가 좋은 쪽(덜 줌)으로 부호를 뒤집음. keys 에 '구분' 이 있어야 합니다."""
    c = components(ev["pit"], ev["val"], keys)
    r = components(ev["pit"], ev["val"], ["시즌", "구분"])
    cols = ["합계", *COMP]
    rate = r.set_index(["시즌", "구분"])[cols].div(r.set_index(["시즌", "구분"])["n"], axis=0)
    base = rate.reindex(list(zip(c["시즌"], c["구분"]))).to_numpy(float) * c["n"].to_numpy(float)[:, None]
    c[cols] = -(c[cols].to_numpy(float) - base)
    return c


def team_components(ev, lg, ts, team, games=GAMES):
    """그 팀의 시즌 · 부문(타선 · 선발 · 구원)마다 — 리그 평균 대비 점수(+ 가 좋은 쪽 · games 경기 환산)를 세 성분으로.
    타선은 리그 평균 타자 대비, 선발 · 구원은 같은 역할의 리그 평균 투수 대비(실책이 낀 점수 포함 — 실점 전체).
    구장 = 그 팀 구장이 리그 평균보다 점수가 덜(더) 나는 몫(타선은 +, 투수는 − 로 돌려놓음 — 5부의 구장 보정과 같은 값).
    **성분에는 구장을 나눠 넣지 않았습니다**(홈런 · 인플레이 어느 쪽에 얼마인지 가를 자료가 없어서). 그래서 한 시즌의 성분 크기보다
    같은 팀의 **시즌 사이 변화**를 읽는 것이 안전합니다 — 구장은 해마다 같아서 변화에서는 지워집니다."""
    fmap = ts.set_index(["시즌", "팀"])["구장계수"].to_dict() if "구장계수" in ts.columns else {}
    gm = ts.set_index(["시즌", "팀"])["경기"].to_dict()
    rpa = lg.set_index("시즌")["타석당 득점"].to_dict()
    b = components(ev["bat"], ev["val"], ["시즌", "팀"]).assign(부문="타선")
    p = _pit_components(ev, ["시즌", "팀", "구분"]).rename(columns={"구분": "부문"})
    rows = []
    for part, q in (("타선", b), ("선발", p[p["부문"] == "선발"]), ("구원", p[p["부문"] == "구원"])):
        for r in q[q["팀"] == team].sort_values("시즌").itertuples(index=False):
            d = dict(zip(q.columns, r))
            k = games / gm[(d["시즌"], team)]
            park = d["n"] * rpa[d["시즌"]] * (1 - fmap.get((d["시즌"], team), 1.0)) * (1 if part == "타선" else -1)
            rows.append({"시즌": d["시즌"], "부문": part, "타석": int(d["n"]), "합계": round(d["합계"] * k, 3),
                         **{c: round(d[c] * k, 3) for c in COMP}, "구장": round(park * k, 3), "합계 + 구장": round((d["합계"] + park) * k, 3)})
    out = pd.DataFrame(rows)
    return out.assign(_o=out["부문"].map({"타선": 0, "선발": 1, "구원": 2})).sort_values(["시즌", "_o"]).drop(columns="_o").reset_index(drop=True)


def team_rates(ev, team):
    """그 팀과 리그의 비율 — 시즌 · 부문(타선 · 선발 · 구원)마다 삼진% · 볼넷%(몸에 맞는 볼 포함) · 홈런% · 인플레이 안타율.
    인플레이 안타율 = (1루타 + 2루타 + 3루타) ÷ (인플레이 타구 − 희생번트). 타선은 높을수록, 투수는 낮을수록 좋습니다(삼진% 는 반대)."""
    b = components(ev["bat"], ev["val"], ["시즌", "팀"]).assign(부문="타선")
    p = components(ev["pit"], ev["val"], ["시즌", "팀", "구분"]).rename(columns={"구분": "부문"})
    x = pd.concat([b, p], ignore_index=True)
    cnt = ["n", *EV_TTO, "안타", "타구"]
    lgq = x.groupby(["시즌", "부문"])[cnt].sum()
    me = x[x["팀"] == team].set_index(["시즌", "부문"])[cnt]

    def rates(q):
        return pd.DataFrame({"삼진%": q["SO"] / q["n"] * 100, "볼넷%": (q["BB"] + q["HBP"]) / q["n"] * 100, "홈런%": q["HR"] / q["n"] * 100,
                             "인플레이 안타율": q["안타"] / q["타구"]})
    a, l = rates(me), rates(lgq).reindex(me.index)
    out = pd.DataFrame({"타석": me["n"]})
    for c in a.columns:
        d = 3 if c == "인플레이 안타율" else 2
        out[f"{team} {c}"], out[f"리그 {c}"] = a[c].round(d), l[c].round(d)
    out = out.reset_index()
    return out.assign(_o=out["부문"].map({"타선": 0, "선발": 1, "구원": 2})).sort_values(["시즌", "_o"]).drop(columns="_o").reset_index(drop=True)


def _player_components(ev):
    """선수-시즌 한 줄(팀 · 역할을 합침) — 타자 · 투수 따로. 투수는 역할별 리그 평균 대비 · + 가 좋은 쪽."""
    cols = ["n", "합계", *COMP]
    b = components(ev["bat"], ev["val"], ["시즌", "코드"])[["시즌", "코드", *cols]].assign(구분="타자")
    p = _pit_components(ev, ["시즌", "코드", "구분"]).groupby(["시즌", "코드"])[cols].sum().reset_index().assign(구분="투수")
    return pd.concat([b, p], ignore_index=True)


def component_carry(ev, min_n=None, full=600, n_boot=2000, seed=0):
    """성분마다 **다음 해로 이어지는 정도** — 리그 전체, 같은 선수의 이어진 두 시즌 짝(두 해 모두 타석 min_n 이상: 타자 300 · 투수 250)으로
    다음 해 = a + b × 올해 (타석 full 개당 점수). 반환: 구분 · 성분 · 짝 수 · b · b 표준오차(선수 단위 복원추출) · 상관 · 올해 값의 표준편차.
    b 가 클수록 그 성분은 선수의 기량이고, 0 에 가까울수록 한 해의 운입니다. 두 해 모두 많이 뛴 선수만 세므로 조금 높게 나옵니다."""
    min_n = min_n or {"타자": 300, "투수": 250}
    g = _player_components(ev)
    g = g[g["n"] >= g["구분"].map(min_n)].copy()
    cols = ["합계", *COMP]
    for c in cols:
        g[c] = g[c] / g["n"] * full
    g["_y"] = g["시즌"].astype(int)
    m = g.merge(g.assign(_y=g["_y"] - 1), on=["구분", "코드", "_y"], suffixes=("", "_다음"))
    rng = np.random.default_rng(seed)
    rows = []
    for part in ("타자", "투수"):
        q = m[m["구분"] == part]
        if len(q) < 5:
            continue
        codes = q["코드"].to_numpy()
        uniq = np.unique(codes)
        idx = {c: np.where(codes == c)[0] for c in uniq}
        draws = [np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq))]) for _ in range(n_boot)]
        for c in cols:
            u, v = q[c].to_numpy(float), q[f"{c}_다음"].to_numpy(float)
            b = np.polyfit(u, v, 1)[0]
            bs = [np.polyfit(u[i], v[i], 1)[0] for i in draws if np.ptp(u[i]) > 0]
            rows.append({"구분": part, "성분": c, "짝 수": len(q), "이어지는 정도 b": round(float(b), 3), "b 표준오차": round(float(np.std(bs, ddof=1)), 3),
                         "상관": round(float(np.corrcoef(u, v)[0, 1]), 3), f"올해 값의 표준편차(점/{full}타석)": round(float(u.std(ddof=1)), 3)})
    return pd.DataFrame(rows)


def player_change(ev, team, season, min_n=150):
    """그 팀 · 그 시즌 선수마다 — 직전 시즌과 견준 변화를 성분으로. 타자 · 투수(+ 가 좋은 쪽) 따로, 그 시즌 타석(상대 타자) min_n 이상.
    '작년 수준이었다면' = 직전 시즌의 타석당 값 × 올해 타석 수(출전량의 변화는 빼고 타석당 내용의 변화만 봄).
    차이 = 올해 합계 − 작년 수준이었다면, 그리고 그 차이를 세 성분으로. 직전 시즌 타석이 min_n 미만이면 비워 둡니다.
    선수 기록은 팀을 가리지 않고 모읍니다(직전 시즌에 다른 팀이었어도 포함). 구장은 감안하지 않은 값입니다."""
    g = _player_components(ev)
    prev = str(int(season) - 1)
    names = pd.concat([ev["bat"][["시즌", "팀", "코드", "타자"]].rename(columns={"타자": "선수"}).assign(구분="타자"),
                       ev["pit"][["시즌", "팀", "코드", "투수"]].rename(columns={"투수": "선수"}).assign(구분="투수")])
    mine = names[(names["시즌"] == season) & (names["팀"] == team)].drop_duplicates(["구분", "코드"])
    now = g[g["시즌"] == season].merge(mine[["구분", "코드", "선수"]], on=["구분", "코드"])
    old = g[g["시즌"] == prev].set_index(["구분", "코드"])
    rows = []
    for r in now[now["n"] >= min_n].itertuples(index=False):
        d = dict(zip(now.columns, r))
        row = {"구분": d["구분"], "선수": d["선수"], f"{prev} 타석": np.nan, f"{season} 타석": int(d["n"]), f"{season} 합계": round(d["합계"], 3),
               **{f"{season} {c}": round(d[c], 3) for c in COMP}, "작년 수준이었다면": np.nan, "차이": np.nan, **{f"차이: {c}": np.nan for c in COMP}}
        key = (d["구분"], d["코드"])
        if key in old.index and old.loc[key, "n"] >= min_n:
            o = old.loc[key]
            sc = d["n"] / o["n"]
            row[f"{prev} 타석"] = int(o["n"])
            row["작년 수준이었다면"] = round(o["합계"] * sc, 3)
            row["차이"] = round(d["합계"] - o["합계"] * sc, 3)
            for c in COMP:
                row[f"차이: {c}"] = round(d[c] - o[c] * sc, 3)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["구분", "차이"], ascending=[True, True], na_position="last").reset_index(drop=True)


def luck_layers(ts, tc, team, x, games=GAMES, rs_col="득점", ra_col="실점"):
    """운을 한 겹씩 걷어 낸 기대 승 — 시즌마다 (games 경기 환산). rs_col · ra_col = 출발 득점 · 실점 열(11부는 성분이 실제 점수의 RE24 라
    '실제 득점' · '실제 실점' 과 그 기준으로 맞춘 지수를 씀 — 10-21).
        실제 승               승 ÷ 경기 × games(11-01 — 무승부 팀을 부풀리지 않게, 아래 기대 승도 결정 경기 비율을 곱함)
        득실점 기대 승         실제 득점 · 실점의 피타고리안 (한 점 차 승부 · 대승에 몰린 득점을 걷어 냄)
        '나머지' 를 걷어 냄    득점 · 실점에서 `team_components` 의 나머지(같은 안타 · 볼넷이 주자 있을 때 몰린 몫 · 타석 중 주루 · 폭투)를 뺀 값의 피타고리안
        인플레이까지 걷어 냄    거기서 인플레이 성분도 뺀 값 — 삼진 · 볼넷 · 홈런과 타구를 내보낸 횟수만의 팀. 인플레이에는 타자의 타구 질 · 수비 실력도
                               들어 있어서 전부 운으로 볼 수는 없습니다(`component_carry` 의 b 만큼은 기량) — 아래쪽 끝이 아니라 '참고선' 으로 읽습니다."""
    rows = []
    for sn, q in tc[tc["부문"].isin(("타선", "선발", "구원"))].groupby("시즌"):
        me = ts[(ts["팀"] == team) & (ts["시즌"] == sn)].iloc[0]
        k = games / me["경기"]
        rs, ra = me[rs_col] * k, me[ra_col] * k
        off, dfn = q[q["부문"] == "타선"], q[q["부문"] != "타선"]
        s_off, s_def = float(off[COMP[2]].sum()), float(dfn[COMP[2]].sum())
        b_off, b_def = float(off[COMP[1]].sum()), float(dfn[COMP[1]].sum())
        dr = (me["승"] + me["패"]) / me["경기"]               # 11-01 — 결정 경기 비율(무승부 뺌)
        xs = x_of(x, sn)                                 # 11-14 — 그 시즌 지수
        w0 = float(pythag(rs, ra, xs)) * dr * games
        w1 = float(pythag(rs - s_off, ra + s_def, xs)) * dr * games
        w2 = float(pythag(rs - s_off - b_off, ra + s_def + b_def, xs)) * dr * games
        rows.append({"시즌": sn, "실제 승": round(me["승"] / me["경기"] * games, 3), "득실점 기대 승": round(w0, 3),
                     "나머지 몫(타선)": round(s_off, 3), "나머지 몫(투수 · + 가 덕 본 쪽)": round(s_def, 3), "'나머지' 를 걷어 낸 기대 승": round(w1, 3),
                     "인플레이 몫(타선)": round(b_off, 3), "인플레이 몫(투수)": round(b_def, 3), "인플레이까지 걷어 낸 기대 승": round(w2, 3)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 12부 — 3번 엔진으로 시즌 굴리기 (10-21 사용자)
ENG_GROUPS = {"K": ("K", "K1B"), "BB": ("BB",), "HBP": ("HBP",), "1B": ("1Bi", "1B"), "2B": ("2B",), "3B": ("3B",), "HR": ("HR",)}
ENG_REST = ("GO", "FO", "FOi", "4B")      # ④ 가 보정하지 않는 칸 — 남은 몫을 그 선수 기록 비율대로


def engine_vector(rec, adj_v):
    """그 선수의 기록(엔진 결과 13칸 개수) + ④ 비율(결과 9종) → 엔진 확률 13칸(10-21 사용자).
    ④ 가 보정한 7가지(삼진 · 볼넷 · 사구 · 1루타 · 2루타 · 3루타 · 홈런)는 ④ 비율. 한 칸이 엔진에서 둘로 나뉜 것(삼진 = 삼진 + 낫아웃 출루,
    1루타 = 내야안타 + 1루타)은 그 선수 기록의 비율로 나눔. 나머지 몫(1 − 7가지 합)은 땅볼 · 뜬공 · 내야 뜬공 · 그라운드 홈런에 그 선수 기록 비율대로."""
    import _4_season_sim as SS
    rec = np.asarray(rec, float)
    r = rec / max(rec.sum(), 1e-12)
    av = np.asarray(adj_v, float)
    a = dict(zip(ADJ_CATS, av / max(av.sum(), 1e-12)))
    p = np.zeros(SS.NO)
    for g, subs in ENG_GROUPS.items():
        ii = [SS.IDX[s] for s in subs]
        sh = r[ii]
        sh = sh / sh.sum() if sh.sum() > 0 else np.eye(len(ii))[0]
        p[ii] = a[g] * sh
    rest = max(0.0, 1.0 - p.sum())
    ii = [SS.IDX[s] for s in ENG_REST]
    sh = r[ii]
    sh = sh / sh.sum() if sh.sum() > 0 else np.array([0.5, 0.5, 0.0, 0.0])
    p[ii] = rest * sh
    return p / p.sum()


ENG_MIN_PA = "공개본에서 뺌"      # 그 시즌 타석(투수는 상대 타자)이 이보다 적은 선수는 벡터 없이 — 그 경기 실제 결과로(3번 복기의 '기록 없음' 규칙, MIN_CUR_PA 와 같은 값)


def engine_state(SEA, min_pa=ENG_MIN_PA):
    """3번 엔진의 경기 재료 S — 선수 벡터를 **그 시즌 기록 그대로**(전년도 섞기 · 수축 없음, 시즌 전체)로. 리그 = 그 시즌 리그 비율(log5 의 분모).
    그 시즌 min_pa 타석(투수는 상대 타자) 미만인 선수는 벡터를 두지 않습니다 — 3번 복기처럼 그 경기 실제 결과를 차례대로 씀.
    설정 BAT_NEW_START='집단'(10-22)이면 타자만 예외 — min_pa 미만 타자도 집단 출발 벡터(투수는 그대로 실제 결과).
    (몇 타석짜리 기록을 그대로 확률로 쓰면 타자 · 투수 둘 다 0 인 칸만 겹쳐 확률이 0 ÷ 0 이 되는 맞대결이 생겨 엔진이 멈춤.)
    맞대결 · 투구 수 · 구원 빈도는 3번과 같은 함수(전년도 + 그 시즌). 반환 (S, C) — C = {'bat' / 'pit': {코드: 엔진 결과 13칸 개수}}."""
    import _4_season_sim as SS
    cur = SEA.pa_m[SEA.pa_m.season == SEA.season]
    V = {"league": SS._rates(cur), "bat": {}, "pit": {}}
    C = {}
    for who, key in (("bat", "batter_code"), ("pit", SS.PIT_KEY)):          # 12-02 — 투수는 기록 투수(엔진과 같게)
        C[who] = {int(k): v for k, v in SS._counts(cur, key).items()}
        V[who] = {k: (v / v.sum(), float(v.sum()), 0.0) for k, v in C[who].items() if v.sum() >= max(min_pa, 1)}
    c = SEA.cfg
    if c.get("BAT_NEW_START") == "집단" and c.get("K_NEW") is not None:
        # 10-22 사용자 — 타자는 '기록 없음'을 없앰: 그 시즌 min_pa 타석 미만 타자도 실제 결과 대신
        # (그 시즌 + K_NEW × 집단) ÷ (그 시즌 타석 + K_NEW), 집단 = 전년도 MIN_PRIOR_PA 타석 미만 타자들의 전년도 결과 합(3번 · `SS.vectors` 와 같은 집단)
        cp = SS._counts(SEA.prior_m, "batter_code")
        sm = [v for v in cp.values() if v.sum() < c.get("MIN_PRIOR_PA", 0)]
        Gv = np.sum(sm, axis=0) if sm else np.zeros(SS.NO)
        Gv = Gv / Gv.sum() if Gv.sum() > 0 else V["league"]
        for k, v in C["bat"].items():
            if k not in V["bat"]:
                x = (v + c["K_NEW"] * Gv) / (v.sum() + c["K_NEW"])
                V["bat"][k] = (x / x.sum(), float(v.sum()), 0.0)
    cur_f = SEA.pa_f[SEA.pa_f.season == SEA.season]          # 11-30 — 흐름용(구원 등판 횟수 · 옛 표본은 안에서 거름)
    S = {"cur": cur, "V": V, "H": SS.h2h(SEA.prior_m, cur), "pl": SS.pitch_lists(SEA.prior_f, cur_f), "freq": SS.relief_freq(SEA.prior_f, cur_f)}
    return S, C


def engine_extras(X):
    """`_4_season_ind.extras` 의 구장 배율 손질 — 그 시즌 기록 그대로의 벡터에선 어떤 구장의 어떤 칸(예: 그라운드 홈런)이 예측 0 이라
    배율이 0 ÷ 0(또는 실제 ÷ 0)이 됩니다. 그 칸은 견줄 정보가 없으므로 배율 1(구장 보정 없음)로 둡니다. 다른 값은 그대로."""
    X = dict(X)
    X["park"] = {k: np.where(np.isfinite(v), v, 1.0) for k, v in X.get("park", {}).items()}
    return X


def engine_override(S, C, adj_vec=None, bat_codes=(), pit_codes=(), swap=None):
    """S 의 선수 벡터를 바꾼 사본 — bat_codes · pit_codes(그 팀 선수)는 ④ 확률(`engine_vector`)로, swap = {('bat' / 'pit', 코드): 확률 13칸} 은 그 확률로."""
    V = {"league": S["V"]["league"], "bat": dict(S["V"]["bat"]), "pit": dict(S["V"]["pit"])}
    for who, codes, k in (("bat", bat_codes, "타자"), ("pit", pit_codes, "투수")):
        for c in codes:
            c = int(c)
            a = (adj_vec or {}).get(k, {}).get(c)
            if a is None or c not in C[who] or c not in V[who]:
                continue
            V[who][c] = (engine_vector(C[who][c], a[0]), V[who][c][1], 0.0)
    for (who, c), p in (swap or {}).items():
        c = int(c)
        V[who][c] = (np.asarray(p, float), V[who].get(c, (None, 0.0))[1], 0.0)
    return {**S, "V": V}


def engine_basis_season(PA3, raw, ops, season, cfg, log=None):
    """그 시즌 정규시즌 전 경기의 **엔진 기준 득점**(11-14 사용자 — 4번의 '실책 뺀 점수' 를 3번 채점과 같은 기준으로).
    `_4_base_runs.game_base_runs` 그대로 — 실책 · 폭투 · 포일 · 보크 · 주루방해 · 타격방해로 생긴 진루 · 득점을 지우고 견제사를 되돌림.
    갈라진 뒤를 펼치는 확률 = **그 시즌 기록 그대로**(시즌 끝 기준 — 12부 '기록 그대로' 와 같은 `engine_state`, 주루 = 그 시즌 2 · 전년 0.75 · 전전년 0.5).
    3번은 경기마다 전날까지의 확률을 쓰지만 여기는 예측 채점이 아니라 지난 시즌 회계라 시즌 전체 기록을 씀(값 차이는 갈라진 반이닝의 기대값 부분뿐).
    PA3 = 3번 타석표(전 시즌), raw = 투구 단위 원본, ops = 주루 기회(가진 시즌 전부). 반환: game_id · 팀(공격) · 엔진기준득점 · 타석표득점 · 갈라진반이닝."""
    import _4_season_pit as SP, _4_season_run as RS, _4_season_ind as IND, _3_baserun_actual as BR, _4_base_runs as BRB
    season = str(season)
    prior = str(int(season) - 1)
    run_w = {season: 2, prior: 0.75, str(int(season) - 2): 0.5}
    SEA = SP.Season(PA3, season, prior, cfg)
    S, _ = engine_state(SEA)
    end = f"{int(season) + 1}-01-01"
    RR = RS.runner_rates(ops, run_w, upto=end.replace("-", ""), cur_season=season, k=IND.runner_k(BR.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = engine_extras(IND.extras(SP.drop_pos(PA3), ops, SEA, S, run_w, end))
    vec = {c: v[0] for c, v in S["V"]["bat"].items()}
    pa = SEA.pa[SEA.pa.season.astype(str) == season]
    gids = list(pa.game_id.drop_duplicates())
    info = BRB.pa_info(raw[raw.game_id.isin(set(gids))])
    pg, ig = dict(tuple(pa.groupby("game_id", sort=False))), dict(tuple(info.groupby("game_id", sort=False)))
    rows = []
    for i, gid in enumerate(gids):
        res = BRB.game_base_runs(SEA, pg[gid], ig[gid], RR, X, vec)
        for tm, (br, act, sp) in res.items():
            rows.append({"시즌": season, "game_id": gid, "팀": tm, "엔진기준득점": float(br), "타석표득점": int(act), "갈라진반이닝": int(sp)})
        if log and (i + 1) % 180 == 0:
            log(f"    {season} 엔진 기준 득점 {i + 1}/{len(gids)}경기")
        VER.progress(i + 1, len(gids), f"엔진 기준 득점 {season}")      # 11-30 — 실행 시간 규칙(알림만)
    return pd.DataFrame(rows)


def _vfp(S):
    h = hashlib.md5()
    for who in ("bat", "pit"):
        for c in sorted(S["V"][who]):
            h.update(str(c).encode()); h.update(np.round(S["V"][who][c][0], 10).tobytes())
    return h.hexdigest()[:16]


def _eng_code():
    """12부 엔진 열쇠의 코드 부분 — 3번 엔진 모듈 판 번호(`_4_ver.MOD`, 11-01 사전점검 B-2: 예전 = 모듈 파일 전체 → 주석 한 줄에도 1.8시간)
    + 이 파일의 `engine_games` 글자."""
    import _4_season_sim as SS, _4_season_run as RS, _4_season_ind as IND, _4_season_pit as SP
    import _4_ver as VER
    h = hashlib.md5()
    h.update(repr(VER.code(SS, RS, IND, SP, "_4_pitchseq")).encode())      # 11-30 — 4번도 공 하나씩을 켜므로 `_4_pitchseq` 판도
    h.update(VER.exc_stamp().encode())                       # 11-30 — 엔진 제외 판정표(강판 표 · 공 한 줄 표가 바뀌는데 선수 벡터 지문에는 안 잡히는 '투구수만' 줄까지)
    h.update(inspect.getsource(engine_games).encode())
    return h.hexdigest()[:12]


def adj_code():
    """1부 ④ 보정 저장(MEMO) 열쇠의 코드 부분(11-01 사전점검 B-2) — `_4_adjusted` · `_4_pitchdiff` 파일 + `adjusted_counts` 글자.
    (안쪽 타석표 · 공표 · 공모형은 9번과 같은 열쇠로 따로 저장되지만, 보정 개수 계산 `ball_adjusted` · `pa_counts` 는 바깥 MEMO 만 지키므로)"""
    import _4_adjusted as AD
    import _4_pitchdiff as BD
    h = hashlib.md5()
    for m in (AD, BD):
        h.update(open(m.__file__, "rb").read())
    h.update(inspect.getsource(adjusted_counts).encode())
    h.update(AUTO.calc_hash(AD.pa_records).encode())      # 12-05 사용자 답 4 · 12-04 14번 — 타석표 규칙이 부르는 `_1_naver_batters` · `_1_rule915` · `_1_outcomes` · `_1_namecheck` · 구장 이름(`_4_ver.park_names`) · 끝내기(`_3_walkoff`) 코드(주석 빼고)
    return h.hexdigest()[:12]


def season_games_fp(seasons, src, pitch_dir):
    """src(통합 CSV)에서 그 시즌들 경기 목록을 읽어 `games_fp` — 1부 ④ 보정 열쇠의 자료 부분(11-01 — 예전 통합 CSV 전체 지문은
    다른 시즌 경기가 붙기만 해도 바뀜)."""
    d = pd.read_csv(src, usecols=["season", "game_id"], low_memory=False)
    d = d[d.season.astype(str).str.replace(r"\.0$", "", regex=True).isin(set(map(str, seasons)))]
    return games_fp(d.game_id.astype(str).unique(), pitch_dir)


def games_fp(game_ids, pitch_dir):
    """경기 묶음 자료 지문(11-01 — ★ 저장 원칙) — 경기마다 경기별 CSV(`pitches/{game_id}.csv`)의 크기 · 수정 시각을 이어 붙인 해시.
    한 경기라도 정정되면(1번이 그 경기 CSV 를 다시 만들면) 지문이 바뀜. 예전 `file_stamp(kbo_all_regular.csv)` 대신."""
    import _1_auto as AUTO
    h = hashlib.md5()
    for g in sorted(set(map(str, game_ids))):
        h.update(f"{g}|{AUTO.file_stamp(os.path.join(pitch_dir, g + '.csv'))};".encode())
    return h.hexdigest()[:16]


CFG_STAMPS = {"SPEED_GROUP": "_3_speed_group", "PINCH_RUN": "_3_pinch_run"}     # 3번 설정에서 `SG.stamp()` · `PRN.stamp()` 로 적는 값
CFG_OFF = ("PITCH_SEQ",)      # 11-19 사용자 — 3번에서 읽되 여기(4번 · 2번 19-3부)서는 끄는 설정: 공 하나씩은 공 한 줄 표(`_4_pitchseq.ROWS`)가 있어야 하고, 투구 수는 이 계산(실제 투수 운용)에 안 쓰임


_NOVAL = object()


def _ecfg_value(node, path):
    """`ECFG.이름`(또는 그 튜플) → `_4_engine_cfg.of(노트북 이름)` 의 값. 그 꼴이 아니면 _NOVAL."""
    import ast
    nb = os.path.splitext(os.path.basename(path))[0]
    one = lambda n: isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "ECFG"
    if one(node):
        return getattr(ECFG_M.of(nb), node.attr)
    if isinstance(node, ast.Tuple) and node.elts and all(one(e) for e in node.elts):
        return tuple(getattr(ECFG_M.of(nb), e.attr) for e in node.elts)
    return _NOVAL


def cfg_from_nb3(path, my_team, off=CFG_OFF):
    """3번 노트북 설정 셀의 엔진 설정을 그대로 읽어 12부 `ENG_CFG` 로(11-01 사용자 '3번과 같게' — 3번을 고치면 4번도 따라감).
    3번 코드 셀의 `CFG = dict(이름=값 이름, …)` 에 들어가는 이름들을 찾고, 각 이름의 값을 그 앞 대입문에서 글자 그대로(ast.literal_eval) 읽음
    (3번에 설정이 새로 붙어도 따라옴). 그 뒤의 `CFG.update(이름=값 이름, …)`(11-14 주루 · 작전 새 규칙)도 같이 읽음(11-14 — 예전엔 `CFG = dict(...)` 만).
    `CFG["이름"] = 값 이름` 꼴(11-17 `GROUP_BASE` · `PULL_P` · `PULL_CTX` · `PITCH_SEQ` · `PEN_3DAY`)도 같이 읽음(11-19 — 예전엔 못 읽어 11-14 규칙으로 굴렀음).
    `CFG_OFF` 의 설정(공 하나씩)은 읽은 뒤 False 로 둠. MY_TEAM 은 4번 값, 3번처럼 `PIT_CODE` = 투수 모듈 판을 붙임. 값을 못 찾으면 오류(조용히 옛 값으로 돌지 않게)."""
    import ast
    import json
    import _4_ver as VER
    import _4_season_pit as SP
    nb = json.load(open(path, encoding="utf-8"))
    vals, keys = {}, None
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        try:
            tree = ast.parse("".join(c["source"]))
        except SyntaxError:
            continue
        for st in tree.body:
            if (keys is not None and isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute)
                    and st.value.func.attr == "update" and getattr(st.value.func.value, "id", "") == "CFG"):
                keys.update({kw.arg: kw.value for kw in st.value.keywords if kw.arg})      # 11-14 — CFG.update(...) 도 3번과 같게
                continue
            if not isinstance(st, ast.Assign) or len(st.targets) != 1:
                continue
            t = st.targets[0]
            if (keys is not None and isinstance(t, ast.Subscript) and getattr(t.value, "id", "") == "CFG"
                    and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str)):
                keys[t.slice.value] = st.value                                              # 11-19 — CFG["이름"] = 값 꼴도 3번과 같게
                continue
            if (isinstance(t, ast.Name) and t.id == "CFG" and isinstance(st.value, ast.Call)
                    and getattr(st.value.func, "id", "") == "dict" and keys is None):
                keys = {kw.arg: kw.value for kw in st.value.keywords if kw.arg}
                continue
            names = [t.id] if isinstance(t, ast.Name) else ([e.id for e in t.elts if isinstance(e, ast.Name)] if isinstance(t, ast.Tuple) else [])
            v = _ecfg_value(st.value, path)                       # 12-05 사용자 — 설정 숫자를 `_4_engine_cfg` 로 옮김(`이름 = ECFG.이름` 꼴)
            if v is _NOVAL:
                try:
                    v = ast.literal_eval(st.value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    continue
            vs = list(v) if len(names) > 1 else [v]
            if len(vs) == len(names) and keys is None:      # CFG 보다 앞(설정 셀)의 값만
                vals.update(zip(names, vs))
    if not keys:
        raise ValueError("3번 노트북에서 `CFG = dict(...)` 를 못 찾음")
    out, miss = {"MY_TEAM": my_team}, []
    for k, node in keys.items():
        if k in ("MY_TEAM", "PIT_CODE"):                           # PIT_CODE 는 3번처럼 맨 끝에서 붙임(`CFG["PIT_CODE"] = VER.code(SP)`)
            continue
        if isinstance(node, ast.Name):
            if node.id in vals:
                out[k] = vals[node.id]
            else:
                miss.append(k)
        else:
            try:
                out[k] = ast.literal_eval(node)
            except ValueError:
                miss.append(k)
    for k in list(miss):                                       # 11-14 — 값이 자료 지문(`모듈.stamp()`)인 설정은 같은 모듈에서 직접
        if k in CFG_STAMPS:
            import importlib
            out[k] = importlib.import_module(CFG_STAMPS[k]).stamp()
            miss.remove(k)
    if miss:
        raise ValueError(f"3번 설정에서 값을 못 읽음: {miss} — 3번 설정 셀을 확인")
    for k in off:                                              # 11-19 — 공 하나씩은 여기서 끔(공 한 줄 표가 없으면 `_4_season_ind.pitch_seq` 가 멈춤). 11-30 사용자 — 끄는 목록은 부르는 쪽이 정함(off — 4번은 () 로 켬 · 2번 19-3부는 기본값 그대로)
        if k in out:
            out[k] = False
    out["PIT_CODE"] = VER.code(SP)
    return out


def engine_games(SEA, S, RR, X, n, seed=0, log=None):
    """그 시즌 MY_TEAM 경기마다 — **실제 라인업 · 실제 투수 운용**(3번 복기와 같은 'actual': 투수마다 실제 상대 타자 수)으로 n 번 굴린
    승 · 무 확률과 평균 득실점. 같은 seed 면 판끼리 같은 난수 줄기를 써서(경기마다 seed + 7i + 1) 판 사이 차이가 덜 흔들립니다."""
    import _4_season_sim as SS
    import _4_season_run as RS
    my = SEA.cfg["MY_TEAM"]
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        a, _ = SS.postgame_side(SEA, S, row.game_id, row.away_team)
        h, _ = SS.postgame_side(SEA, S, row.game_id, row.home_team)
        r = RS.run_game(RS.make_sim(SEA, S, seed + i * 7 + 1, RR, X, row.stadium), a, h, "actual", n)
        home = row.home_team == my
        me, op = (r["home"], r["away"]) if home else (r["away"], r["home"])
        fm, fo = (row.final_home_score, row.final_away_score) if home else (row.final_away_score, row.final_home_score)
        rows.append({"game_id": row.game_id, "날짜": row.game_date, "상대": row.away_team if home else row.home_team, "홈원정": "홈" if home else "원정",
                     "승 확률": float((me > op).mean()), "무 확률": float((me == op).mean()), "득점": float(me.mean()), "실점": float(op.mean()),
                     "실제 결과": "승" if fm > fo else ("패" if fm < fo else "무")})
        if log and (i + 1) % 36 == 0:
            log(f"    {i + 1}/{len(SEA.games)}경기")
        VER.progress(i + 1, len(SEA.games), f"엔진 굴리기 {SEA.season}")      # 11-30 — 실행 시간 규칙(알림만)
    return pd.DataFrame(rows)


def engine_cached(folder, label, SEA, S, RR, X, n, seed=0, log=None, extra=None):
    """`engine_games` 를 판(label)마다 저장 — 엔진 코드 · 선수 벡터 · 굴리는 수 · seed · 그 시즌 타석표가 같으면 저장한 결과를 읽음.
    extra(11-01 사전점검 B-1) = 열쇠에 더 넣을 것 — 노트북이 주루 무게(ENG_RUN_W) · 주루 k(RUN_K) · 경기 자료 지문(RR · X 의 재료)을 넘김."""
    import _4_season_sim as SS
    cur = S["cur"]
    k = SS.key(_eng_code(), _vfp(S), n, seed, len(cur), float(cur.runs.fillna(0).sum()) if "runs" in cur else 0.0, VER.cfg_key(SEA.cfg, keep=("K_NEW",)),
               *([extra] if extra is not None else []))
    t0 = time.time()
    out, hit = SS.cached(folder, f"엔진_{label}", k, lambda: engine_games(SEA, S, RR, X, n, seed, log))
    if log:
        log(f"  {label} — {'저장한 결과' if hit else f'새로 굴림 {time.time() - t0:.0f}초'}")
    return out


def wins_dist(p):
    """경기마다 승 확률 p(서로 독립) → 승수 분포(포아송-이항). 무승부는 승이 아님."""
    d = np.zeros(len(p) + 1)
    d[0] = 1.0
    for q in p:
        d[1:] = d[1:] * (1 - q) + d[:-1] * q
        d[0] *= (1 - q)
    return d


def engine_summary(tabs, goal=100, games=GAMES):
    """판마다(이름 → `engine_games` 표) — 기대 승 · 무 · 패(144경기 환산), 승수 표준편차, goal 승 이상 확률(경기 운만), 평균 득실점."""
    rows = []
    for name, t in tabs.items():
        k = games / len(t)
        d = wins_dist(t["승 확률"].to_numpy(float))
        w = float((np.arange(len(d)) * d).sum())
        sd = float(np.sqrt((((np.arange(len(d)) - w) ** 2) * d).sum()))
        need = int(math.ceil(goal / k - 1e-9))
        cd = np.cumsum(d)
        qs = [int(np.searchsorted(cd, q)) * k for q in (0.05, 0.5, 0.95)]        # 11-14 — 승수 분포의 5 · 50 · 95 % 자리(경기 운만)
        rows.append({"판": name, "경기": len(t), "기대 승": round(w * k, 3), "기대 무": round(float(t["무 확률"].sum()) * k, 3),
                     "기대 패": round((len(t) - w - float(t["무 확률"].sum())) * k, 3), "승수 표준편차": round(sd * k, 3),
                     "승수 5%": round(qs[0]), "승수 중앙": round(qs[1]), "승수 95%": round(qs[2]),
                     f"{goal}승 이상 확률%": round(float(d[need:].sum()) * 100, 2),
                     "경기당 득점": round(float(t["득점"].mean()), 3), "경기당 실점": round(float(t["실점"].mean()), 3)})
    return pd.DataFrame(rows)


def engine_ratio_check(tabs, x, games=GAMES):
    """엔진으로 굴린 판마다 — 엔진 득점 · 실점(games 경기 환산) · 득실비 · 엔진 기대 승 vs 같은 득실점의 피타고리안 승(11-14 사용자 — 100승 득실비는
    가진 팀-시즌 밖의 외삽이라, 강한 판을 엔진으로 굴려 그 득실비에서 식이 맞는지 확인). x = 지수(숫자) 또는 {이름: 지수}.
    엔진이 말하는 지수 = ln(승 ÷ 패) ÷ ln(득점 ÷ 실점) — 득실비가 1 에 가까운 판은 값이 크게 흔들림."""
    xs = x if isinstance(x, dict) else {"지수": x}
    rows = []
    for name, t in tabs.items():
        k = games / len(t)
        w, tie = float(t["승 확률"].sum()) * k, float(t["무 확률"].sum()) * k
        l = games - w - tie
        rs, ra = float(t["득점"].sum()) * k, float(t["실점"].sum()) * k
        row = {"판": name, "엔진 득점": round(rs, 1), "엔진 실점": round(ra, 1), "득실비": round(rs / ra, 3), "엔진 기대 승": round(w, 3)}
        for nm, xv in xs.items():
            pw = float(pythag(rs, ra, xv)) * (w + l)
            row[f"피타고리안 승({nm} {xv:.3f})"] = round(pw, 3)
            row[f"엔진 − 식({nm})"] = round(w - pw, 3)
        row["엔진이 말하는 지수"] = round(math.log(w / l) / math.log(rs / ra), 3) if abs(math.log(rs / ra)) > 0.03 and w > 0 and l > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def engine_rep(lp, adj_vec, C, season, spot, q, exclude_team=None):
    """같은 자리 기준군에서 물량당 ④ 값이 q 분위(물량 가중)에 가장 가까운 실제 선수 — 자리 바꾸기에 넣을 확률.
    exclude_team 의 선수는 넣을 선수 후보에서 뺍니다(수준은 기준군 전체로 잼 — 같은 팀 선수를 넣으면 그 선수가 두 번 나오는 셈).
    반환 dict: 코드 · 선수 · 팀 · 풀시즌 환산(④ · 평균 구장) · 수준(그 분위의 풀시즌 환산) · p(엔진 확률 13칸) — 후보가 없으면 None."""
    r = _base_rows(lp, season, spot)
    if not len(r):
        return None
    lv = _wq(r["비율"], r["물량"], q)
    if exclude_team is not None:
        r = r[r["팀"] != exclude_team]
    who, k = ("bat", "타자") if spot in POSITIONS else ("pit", "투수")
    for i in (r["비율"] - lv).abs().sort_values().index:
        c = int(r.loc[i, "코드"])
        if c in C[who] and c in adj_vec[k]:
            full = SPOT_FULL[_part_of(spot)]
            return {"코드": c, "선수": r.loc[i, "선수"], "팀": r.loc[i, "팀"], "풀시즌 환산": round(float(r.loc[i, "비율"]) * full, 3),
                    "수준": round(lv * full, 3), "p": engine_vector(C[who][c], adj_vec[k][c][0])}
    return None

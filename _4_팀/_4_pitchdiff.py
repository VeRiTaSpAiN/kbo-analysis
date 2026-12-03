"""
공 난이도 보정(공1) — 9번 노트북 (2026-10-18 사용자)
====================================================
사용자 뜻: **그 공**의 난이도로 결과를 다시 셈 — 배팅볼(야수 등판)을 넘긴 홈런은 거의 0개, 홈런이 거의 안 나오는 공을 넘긴 홈런은 약 3개.
같은 아빌라라도 정가운데 직구를 넘긴 홈런과 존 끝 변화구를 넘긴 홈런은 다름. 결과 9종 모두. 기록용(다음 해 예측과 같을 필요 없음).
**좌우 · 홈은 빼고 공 정보 + 상대 선수 수준만**(사용자 10-18 22:04). 세 단계(22:29):
    1단계 — 공 + 상대. 삼진 · 볼넷도 마지막 공의 구종 · 위치로(걸친 스트 삼진 < 1 < 정가운데 삼진, 크게 빠진 볼넷 < 1 < 걸친 볼넷), 카운트 구분 없음.
    2단계 — 1단계 + 볼카운트(삼진 · 볼넷만: 그 카운트에서 그 공).
    (3단계 구장 배율 · ④ 비거리 홈런은 10-19 사용자 결정으로 지움 — 10-27 사전점검 D 로 남은 코드도 지움.)

공 난이도 모형 — 공 하나의 결과 확률. 특징 = 구종 × 코스(타자 기준 가로 0.25 피트 · 존 높이 비율 0.15 칸) × 무브먼트(구종 안 팔 쪽 · 수직 3 × 3).
  칸이 잘게 나뉘므로 위 단계 쪽으로 차례로 수축(각 단계 k 공 분량, 2024 ~ 26 홀 · 짝 경기 교차검증으로 고름). 보정에는 **교차 맞춤** 예측
  (그 공이 없는 절반으로 맞춘 모형 — 그 홈런 자체가 그 칸 홈런 확률을 올려 무게를 깎는 일을 막음). 모형 다섯:
    친 공          — 모든 공, 결과 10칸(안 끝남 · 결과 9종). 단계: 코스 → 구종 × 코스 → × 무브먼트.
    삼진 · 카운트 없음 — 2스트라이크 공만(삼진이 날 수 있는 공), 삼진인가. 단계: 코스 → 구종 × 코스 → × 무브먼트(볼 수는 안 나눔).
    볼넷 · 카운트 없음 — 3볼 공만(볼넷이 날 수 있는 공), 볼넷인가. 단계: 같음(스트라이크 수는 안 나눔).
    삼진 · 카운트   — 2스트라이크 공만. 단계: 코스 → 구종 × 코스 → × 무브먼트 → × 볼 수(0 ~ 3)(교차검증: 카운트를 앞에 두면 더 나빴음).
    볼넷 · 카운트   — 3볼 공만. 단계: 코스 → 스트라이크 수(0 ~ 2) × 코스 → × 구종 → × 무브먼트.

타석 기대(결과가 난 마지막 공으로):
    땅볼 · 1 ~ 3루타 · 홈런 · 뜬공 — P(c | 그 공, 타석이 끝남) 를 인플레이 몫으로.
    삼진 — 마지막 공이 2스트라이크 공이면 P(삼진 | 그 공, 그 카운트), 아니면 0 → 리그 삼진 비율에 맞춤(정가운데에 당한 삼진 = 확률 낮음 =
           무게 큼, 걸친 공 · 존 밖 루킹 삼진 = 확률 높음 = 무게 작음).
    볼넷 — 마지막 공이 3볼 공이면 P(볼넷 | 그 공, 그 카운트), 아니면 0 → 리그 볼넷 비율에 맞춤(크게 빠진 공 = 무게 작음, 경계 볼 = 무게 큼).
    사구 — 공 정보 없음(리그 비율).
상대 선수 배율 — 같은 공이어도 상대마다 남는 차이(실제 ÷ 공 기대), 올해 + 2025 · 2024 무게 + 수축 k(결과 종류마다 교차검증),
    **수축 목표 = 그 상대의 기용 수준 무리 평균**(그 시즌 1 ~ 30 · 31 ~ 100 · 101 ~ 300 · 301 + 타석) — 적게 던진 투수 · 적게 뛴 타자는 실제로 약함.
    11-17 사용자 — groups 를 주면 무리 = 기용 수준 × 묶음(국내 · 외국인 · 아시아쿼터 · 신인, `group_labels`). 9번 ③ 에서 시험(홀 · 짝 경기 교차 로그우도, 기용만 대비):
      타자 보정(상대 투수) 2024 · 25 · 26 +36 ± 12 · +49 ± 12 · +36 ± 12, 투수 보정(상대 타자) +25 ± 9 · +18 ± 9 · +30 ± 9(묶음 칸 GROUP_SM 100) → ③ 에 씀.
      ④(공 기대를 걷어 낸 뒤)는 +49 ± 20 · −12 ± 32(타자 2026 · 2025), +11 ± 36 · +6 ± 23(투수) — 뚜렷하지 않아 안 씀. 묶음만(기용 없이)은 손해(−22 ~ −57).
본인 제외 난이도(11-17 사용자 — 10-21 9 · 11번 12부 임시 계산을 정식으로, `cross_probs_self_out`): 공 난이도를 그 선수 본인(타자 · 투수)의 공을 칸마다 뺀 나머지로 잼.
    교차 맞춤으로 그 공 자체는 빠지지만 같은 선수의 반대쪽 절반 공은 들어가 있어 홈런을 많이 친 타자는 자기 홈런이 칸을 '쉬운 공' 으로 보이게 했음.
    11-17 시험(2025 보정 → 2026 기록 wOBA 상관, 150타석 이상): 타자 .4863 → .4895 · 투수 공1 .3345 → .3375 · 공1-2 .1259 → .1225 — 예측 차이는 잡음 안쪽(기록용이라 뜻은 원리 쪽).
무게
    타자 공1          = 기준 ÷ (공 기대 × 투수 배율) — 어려운 공 · 좋은 투수에게 낸 결과일수록 큼.
    투수 공1(실투책임) = 기준 × 공 배율 ÷ 타자 배율 — 실투에 맞은 결과는 크게, 좋은 공 · 강타자에게 맞은 결과는 작게.
    투수 공1-2(반대)  = 기준 ÷ (공 기대 × 타자 배율) — 정가운데 맞은 결과는 작게(그 공이면 흔한 일), 좋은 공을 맞은 결과는 크게.
    상한 w_max(3)와 결과마다 리그 합계 맞춤을 번갈아 → 선수마다 실제 타석 수로 다시 나눔.

통계적으로 짚을 점
  - 마지막 공은 결과와 엉켜 있음(내생성 — 그 공이 결과를 만들었음). 그래서 무게의 절대 크기는 뜻이 없고, 결과마다 리그 합계를 기록과 같게
    맞춘 뒤 '같은 결과끼리 상대적으로 어려웠나' 만 씀.
  - 타자 공1 은 '칠 공을 골라 친 능력'(실투를 놓치지 않음)을 깎음 — 기록용 목적상 사용자 선택.
  - 삼진의 '걸친 공 루킹' 은 심판 판정 몫도 포함(공 위치만 봄, 심판은 모름).
"""

import numpy as np
import pandas as pd

import _4_adjusted as AD
import _4_season_pit as SP          # 11-27 — group_labels 안에 있던 import 를 맨 위로(계산에 쓰는 모듈은 맨 위 import — CLAUDE.md 3절)

if tuple(AD.IBB_AS_BB) != tuple(SP.SS.IBB_AS_BB):      # 12-02 — 고의4구를 볼넷으로 세는 카운트: 정본(`_4_season_sim`)과 사본(`_4_adjusted`)이 다르면 멈춤
    raise ValueError(f"IBB_AS_BB 가 다름 — _4_season_sim {SP.SS.IBB_AS_BB} · _4_adjusted {AD.IBB_AS_BB}")

CATS = AD.CATS
C = AD.C
NCL = C + 1                                   # 0 = 타석이 안 끝남, 1 ~ 9 = CATS
TYPES = ["직구", "투심", "커터", "슬라이더", "스위퍼", "커브", "체인지업", "포크"]
NT = len(TYPES) + 1                           # 마지막 = 그 밖
XB = (-2.5, 0.25, 20)                         # 타자 기준 가로(피트, 바깥쪽 +): 시작 · 폭 · 칸 수
ZR = (-1.0, 0.15, 20)                         # 존 높이 비율((높이 − 아래) ÷ (위 − 아래)): 시작 · 폭 · 칸 수
NLOC = XB[2] * ZR[2]
TIERS = [30, 100, 300]                        # 기용 수준(그 시즌 타석 수) 경계
TIER_NAMES = ["1~30", "31~100", "101~300", "301+"]
K_GRID = [5, 25, 100, 400, 1600, 6400]
RAW_COLS = ["game_id", "season", "pa_no", "pitch_no_in_pa", "pitcher_code", "batter_code", "throws", "stance", "balls", "strikes",
            "pitch_type", "plate_x", "plate_z", "top_sz", "bottom_sz", "pfx_x", "pfx_z", "pitch_result"]
BIP = [CATS.index(c) for c in ("GO", "1B", "2B", "3B", "HR", "FO")]
IK, IBB = CATS.index("K"), CATS.index("BB")
IHBP = CATS.index("HBP")


# ============================================================ 1. 공 표
def pitch_table(raw, pa):
    """원본 투구 → 공 표: 특징 칸 · 볼카운트(던지기 전) · 결과(cls: 0 = 안 끝남, 1 ~ 9 = 결과, −1 = 모형 밖 타석의 마지막 공) · 홀짝(half)."""
    d = raw[[c for c in RAW_COLS if c in raw.columns]].copy()
    d = d[d.pitch_result.notna()]
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).reset_index(drop=True)
    d["season"] = d.season.astype(str).str.replace(r"\.0$", "", regex=True)
    d["pa_no"] = d.pa_no.astype(float)
    ph = np.where(d.throws.isin(["L", "R"]), d.throws, "R")
    bh = np.where(d.stance.eq("S"), np.where(ph == "R", "L", "R"), np.where(d.stance.isin(["L", "R"]), d.stance, "R"))
    d["ok"] = d.plate_x.notna() & d.plate_z.notna() & d.pfx_x.notna() & d.pfx_z.notna() & d.top_sz.notna()
    xb = d.plate_x.values * np.where(bh == "R", 1.0, -1.0)
    zr = (d.plate_z - d.bottom_sz).values / np.maximum((d.top_sz - d.bottom_sz).values, 0.5)
    t = d.pitch_type.map({k: i for i, k in enumerate(TYPES)}).fillna(NT - 1).astype(int).values
    xi = np.clip(np.floor((xb - XB[0]) / XB[1]), 0, XB[2] - 1)
    zi = np.clip(np.floor((zr - ZR[0]) / ZR[1]), 0, ZR[2] - 1)
    loc = np.where(d.ok, xi * ZR[2] + zi, 0).astype(int)
    arm = d.pfx_x.values * np.where(ph == "R", -1.0, 1.0)              # 팔 쪽 수평 무브먼트 +
    vz = d.pfx_z.values
    mb = np.zeros(len(d), int)
    for k in range(NT):                                                 # 구종 안에서 3분위 × 3분위
        m = (t == k) & d.ok.values
        if m.sum() < 30:
            continue
        qa = np.nanquantile(arm[m], [1 / 3, 2 / 3]); qz = np.nanquantile(vz[m], [1 / 3, 2 / 3])
        mb[m] = np.searchsorted(qa, arm[m]) * 3 + np.searchsorted(qz, vz[m])
    d["loc"] = loc; d["tloc"] = t * NLOC + loc; d["tlm"] = d.tloc.values * 9 + mb
    # 원본 balls · strikes = 그 공을 던진 **뒤** 카운트 → 같은 타석 바로 앞 공의 값 = 던지기 전 카운트(첫 공 0-0, 앞 공 값이 없으면 −1)
    first = d.groupby(["game_id", "pa_no"]).cumcount().eq(0).values
    for col, hi in (("balls", 3), ("strikes", 2)):
        pre = pd.to_numeric(d[col], errors="coerce").groupby([d.game_id, d.pa_no]).shift(1)
        d[col] = np.where(first, 0, pre.fillna(-1).clip(-1, hi)).astype(int)
    last = d.groupby(["game_id", "pa_no"]).pitch_no_in_pa.transform("max").eq(d.pitch_no_in_pa).values
    o = pa[["game_id", "pa_no", "cat"]].copy(); o["pa_no"] = o.pa_no.astype(float)
    if AD.WO_COLS[0] in pa.columns:                                    # 11-28 사용자 — 끝내기 안타 타석(결과가 잘린 공 → 공 난이도 모형 학습에서 뺌)
        o["_wo"] = pa[AD.WO_COLS[0]].notna().values
    elif pa["cat"].isna().all():                                       # 결과 없는 타석표(`_2_discipline_adj.pitch_table` — 공 표의 결과를 안 씀)
        o["_wo"] = False
    else:
        raise KeyError(f"pitch_table: 타석표에 끝내기 안타 몫 칸 {AD.WO_COLS} 이 없습니다(옛 타석표 — `_4_adjusted.pa_records` 로 다시 만들어야 함)")
    d = d.merge(o, on=["game_id", "pa_no"], how="left")
    cls = np.zeros(len(d), int)
    cat_i = d.cat.map({c: i + 1 for i, c in enumerate(CATS)})
    cls[last] = np.where(cat_i[last].notna(), cat_i[last].fillna(0), -1).astype(int)
    d["cls"] = cls
    d["wo"] = last & d["_wo"].fillna(False).astype(bool).values         # 끝내기 안타 타석의 마지막 공(앞 공들은 그대로 배움) — 예측은 그대로 함
    d = d.drop(columns=["_wo"])
    d["half"] = d.game_id.map({g: i % 2 for i, g in enumerate(sorted(d.game_id.unique()))}).values
    d["판정"] = d.pitch_result.astype("category")                       # 그 공의 판정(볼 · 스트라이크(루킹) · 헛스윙 · 파울 · 타격 …)
    return d.drop(columns=["pitch_result", "cat"])


# ============================================================ 2. 공 난이도 모형(단계 수축)
KINDS = {"친공": ("친공", False), "삼진": ("삼진", False), "볼넷": ("볼넷", False), "삼진카운트": ("삼진", True), "볼넷카운트": ("볼넷", True)}


def _spec(d, kind):
    """모형마다 (쓸 공 마스크, 단계 키 목록(거친 → 고운), 결과(정수), 칸 수). kind = KINDS 의 이름."""
    kind, cnt = KINDS[kind]
    ok = d.ok.values & (d.cls.values >= 0)
    if kind == "친공":
        return ok, [d["loc"].values, d.tloc.values, d.tlm.values], d.cls.values, NCL
    if kind == "삼진":
        m = ok & (d.strikes.values == 2) & (d.balls.values >= 0); c = d.balls.values
        y = (d.cls.values == IK + 1).astype(int)
    else:                                                               # 볼넷
        m = ok & (d.balls.values == 3) & (d.strikes.values >= 0); c = d.strikes.values
        y = (d.cls.values == IBB + 1).astype(int)
    if not cnt:                                                         # 카운트 구분 없음 — 친 공과 같은 3단계
        return m, [d["loc"].values, d.tloc.values, d.tlm.values], y, 2
    big = NT * NLOC * 9
    c = np.maximum(c, 0).astype(np.int64)
    # 카운트를 어느 단계에 넣을지는 교차검증으로 고름(10-18, 공당 로그우도):
    #   볼넷 — 코스 → 카운트 × 코스 → × 구종 → × 무브먼트: −0.2510 (카운트 없음 −0.2753, 끝에만 카운트 −0.2706) — 카운트가 크게 도움.
    #   삼진 — 코스 → 구종 × 코스 → × 무브먼트 → × 카운트: −0.42732 (카운트 없음 −0.42733, 코스 다음 카운트 −0.4319) — 카운트는 거의 안 도움.
    if kind == "삼진":
        return m, [d["loc"].values, d.tloc.values, d.tlm.values, c * big + d.tlm.values], y, 2
    return m, [d["loc"].values, c * NLOC + d["loc"].values, c * NT * NLOC + d.tloc.values, c * big + d.tlm.values], y, 2


def _fit_levels(keys, y, ncl, ks):
    """단계마다 (칸 키, 수축한 확률) — 각 칸 = (그 칸 수 + k × 위 단계 확률) ÷ (그 칸 공 수 + k)."""
    G = np.bincount(y, minlength=ncl) / max(len(y), 1)
    tabs = []
    for l, (kk, k) in enumerate(zip(keys, ks)):
        u, inv = np.unique(kk, return_inverse=True)
        N = np.zeros((len(u), ncl)); np.add.at(N, (inv, y), 1.0)
        if l == 0:
            par = np.broadcast_to(G, N.shape)
        else:
            first = np.zeros(len(u), int); first[inv] = np.arange(len(inv))
            pu, pp = tabs[-1]
            par = pp[np.searchsorted(pu, keys[l - 1][first])]
        tabs.append((u, (N + k * par) / (N.sum(1, keepdims=True) + k)))
    return G, tabs


def _predict_levels(model, keys, n):
    G, tabs = model
    P = np.broadcast_to(G, (n, len(G))).copy()
    for (u, post), kk in zip(tabs, keys):
        i = np.minimum(np.searchsorted(u, kk), len(u) - 1)
        hit = u[i] == kk
        P[hit] = post[i[hit]]
    return P


def _learn(d):
    """공 난이도 모형이 배우는 공 — 끝내기 안타 타석의 마지막 공은 뺌(규칙 9.06(f)로 결과가 잘림, 사용자 11-28). 공 표에 'wo' 가 없으면(옛 공 표) 멈춤."""
    return ~d["wo"].values


def model_cv(d, kind, grid=K_GRID):
    """홀 · 짝 경기 교차검증 — 공당 로그우도, 단계별 k 격자(카운트 모형은 첫 코스 단계 k = 5 고정, 나머지 3단계 격자).
    11-27 — 칸 찾기 · 세기는 겹마다 한 번(안쪽 함수 `_cv_prep` — 이 함수 글자를 저장 열쇠로 쓰는 곳(`_4_goal100`)이 같이 따라가게 안에 둠), k 조합마다는 수축 식과 시험 공의 실제 결과 확률만 다시 계산(값은 예전과 같음)."""
    m, keys, y, ncl = _spec(d, kind)
    m = m & _learn(d)                                                   # 11-28 — 끝내기 안타 마지막 공은 학습 · 시험 모두에서 뺌
    hv = d.half.values

    def _cv_prep(keys, y, ncl, tr, te):
        """`model_cv` 한 겹(학습 tr · 시험 te)에서 k 와 무관한 것을 한 번만 구함(11-27 시간 줄이기 — 예전엔 k 조합 216개마다 다시 구함).
        단계마다 (칸마다 결과 수 N, 칸 공 수, 위 단계 칸 자리, 시험 공 중 그 칸이 있는 공의 칸 자리 · 결과, 그 공 마스크) — `_fit_levels` · `_predict_levels` 와 같은 값."""
        ytr, yte = y[tr], y[te]
        G = np.bincount(ytr, minlength=ncl) / max(len(ytr), 1)
        lv, pu, pk = [], None, None
        for kk in keys:
            ktr, kte = kk[tr], kk[te]
            u, inv = np.unique(ktr, return_inverse=True)
            N = np.zeros((len(u), ncl)); np.add.at(N, (inv, ytr), 1.0)
            par = None
            if pu is not None:
                first = np.zeros(len(u), int); first[inv] = np.arange(len(inv))
                par = np.searchsorted(pu, pk[first])
            i = np.minimum(np.searchsorted(u, kte), len(u) - 1)
            hit = u[i] == kte
            lv.append((N, N.sum(1, keepdims=True), par, i[hit], yte[hit], hit))
            pu, pk = u, ktr
        return G, lv, yte, te.sum()

    folds = [_cv_prep(keys, y, ncl, m & (hv != f), m & (hv == f)) for f in (0, 1)]
    rows = []
    for a in grid:
        for b in grid:
            for c in grid:
                ks = [5, a, b, c] if KINDS[kind][1] else [a, b, c]
                ll, n = 0.0, 0
                for G, lv, yte, nte in folds:
                    p = G[yte]                                          # 칸이 없는 공 = 리그 비율
                    post = None
                    for (N, Ns, par, ih, yh, hit), k in zip(lv, ks):
                        post = (N + k * (G if par is None else post[par])) / (Ns + k)
                        p[hit] = post[ih, yh]
                    ll += float(np.log(np.maximum(p, 1e-12)).sum()); n += nte
                rows.append({"k": tuple(ks), "로그우도(공당)": ll / n})
    R = pd.DataFrame(rows)
    return R, R.loc[R["로그우도(공당)"].idxmax(), "k"]


def cross_probs(d, kind, ks):
    """교차 맞춤 예측 — 공마다 그 공이 없는 절반으로 맞춘 모형(쓰지 않는 공 · 특징 없는 공은 NaN)."""
    m, keys, y, ncl = _spec(d, kind)
    hv = d.half.values
    P = np.full((len(d), ncl), np.nan)
    for f in (0, 1):
        tr = m & (hv != f) & _learn(d); te = m & (hv == f)            # 11-28 — 배울 때만 끝내기 안타 마지막 공을 뺌(그 공의 예측은 함)
        mod = _fit_levels([k[tr] for k in keys], y[tr], ncl, ks)
        P[te] = _predict_levels(mod, [k[te] for k in keys], te.sum())
    return P


def cross_probs_self_out(d, kind, ks, who="batter_code"):
    """`cross_probs` 와 같은 홀짝 교차 맞춤 + 공마다 **그 선수 본인(who — 'batter_code' · 'pitcher_code')의 학습 쪽 공을 칸마다 빼고** 맞춘 확률(본인 제외한 난이도).
    단계마다 (그 칸 수 − 본인 몫 + k × 위 단계 확률) ÷ (그 칸 공 수 − 본인 몫 + k), 맨 위(리그)도 본인을 뺌. (10-21 9 · 11번 12부 계산 그대로 옮김, 11-17)"""
    m, keys, y, ncl = _spec(d, kind)
    hv, me = d.half.values, d[who].values.astype(np.int64)
    Y1 = np.eye(ncl)[np.clip(y, 0, ncl - 1)]
    P = np.full((len(d), ncl), np.nan)
    for f in (0, 1):
        tr, te = m & (hv != f) & _learn(d), m & (hv == f)            # 11-28 — 배울 때만 끝내기 안타 마지막 공을 뺌
        ytr, btr, bte = Y1[tr], me[tr], me[te]
        ub, ib = np.unique(btr, return_inverse=True)
        Gb = np.zeros((len(ub), ncl)); np.add.at(Gb, ib, ytr)
        j = np.minimum(np.searchsorted(ub, bte), len(ub) - 1)
        Gb_te = np.where((ub[j] == bte)[:, None], Gb[j], 0.0)
        p = (ytr.sum(0)[None, :] - Gb_te) / np.maximum(tr.sum() - Gb_te.sum(1, keepdims=True), 1e-12)
        for kk, k in zip(keys, ks):
            ktr, kte = kk[tr].astype(np.int64), kk[te].astype(np.int64)
            u, inv = np.unique(ktr, return_inverse=True)
            N = np.zeros((len(u), ncl)); np.add.at(N, inv, ytr)
            i = np.minimum(np.searchsorted(u, kte), len(u) - 1)
            Nc = np.where((u[i] == kte)[:, None], N[i], 0.0)
            c2 = btr * np.int64(10 ** 12) + ktr                        # (선수, 칸)
            u2, inv2 = np.unique(c2, return_inverse=True)
            N2 = np.zeros((len(u2), ncl)); np.add.at(N2, inv2, ytr)
            q = bte * np.int64(10 ** 12) + kte
            i2 = np.minimum(np.searchsorted(u2, q), len(u2) - 1)
            Nc = Nc - np.where((u2[i2] == q)[:, None], N2[i2], 0.0)
            p = (Nc + k * p) / (Nc.sum(1, keepdims=True) + k)
        P[te] = p
    return P


# ============================================================ 3. 타석 기대 · 무게
def calibrate(W, Y, w_max, iters=50):
    """상한 w_max 와 결과마다 리그 합계(Σ 무게 × 실제 = Σ 실제)를 번갈아 맞춤 — 맞춘 뒤에도 상한 이하."""
    W = np.minimum(W, w_max)
    for _ in range(iters):
        W = W * (Y.sum(0) / np.maximum((Y * W).sum(0), 1e-12))
        if (W <= w_max + 1e-9).all():
            break
        W = np.minimum(W, w_max)
    return W


def pa_expect(pt, probs, pa, season):
    """그 시즌 모형 타석마다 공 기대 결과 비율(타석 × 9) — 위 머리말 '타석 기대'. 마지막 공 정보가 없는 타석은 리그 비율.
    probs = {"친공": …, "삼진": …, "볼넷": …} — 1단계는 카운트 없는 삼진 · 볼넷 모형, 2 · 3단계는 카운트 모형을 이 이름으로 넘김."""
    x, Y = AD._yr(pa, season)
    key = pd.MultiIndex.from_arrays([x.game_id.values, x.pa_no.astype(float).values])
    s = (pt.season == season).values
    q = pt[s]
    # 투구 기록이 빠진 타석(대타 · 중간 교체 등으로 삼진인데 마지막 공이 2스트라이크 공이 아님 · 볼넷인데 3볼 공이 아님, 3시즌 약 40타석) = 공 정보 없음
    bad = ((q.cls.values == IK + 1) & (q.strikes.values != 2)) | ((q.cls.values == IBB + 1) & (q.balls.values != 3))
    last = (q.cls.values >= 1) & q.ok.values & ~bad
    k = pd.MultiIndex.from_arrays([q.game_id.values[last], q.pa_no.values[last]])
    Pm = probs["친공"][s][last]; Pk = probs["삼진"][s][last]; Pb = probs["볼넷"][s][last]
    Lpa = Y.mean(0)
    E = np.zeros((len(k), C))
    E[:, BIP] = Lpa[BIP].sum() * Pm[:, 1:][:, BIP] / np.maximum(Pm[:, 1:][:, BIP].sum(1, keepdims=True), 1e-12)
    E[:, IK] = np.nan_to_num(Pk[:, 1], nan=0.0)                         # 2스트라이크 공이 아니면 0
    E[:, IBB] = np.nan_to_num(Pb[:, 1], nan=0.0)                        # 3볼 공이 아니면 0
    E = pd.DataFrame(E, index=k).reindex(key).to_numpy(copy=True)
    miss = np.isnan(E).any(1)
    for c in (IK, IBB):                                                 # 리그 비율에 맞춤
        E[~miss, c] *= Lpa[c] / max(E[~miss, c].mean(), 1e-12)
    for c in range(C):
        if c not in BIP and c not in (IK, IBB):
            E[:, c] = Lpa[c]                                            # 사구 — 공 정보 없음
    E[miss] = Lpa
    return x, Y, E, miss


GAMES_FULL = 720    # 한 시즌 경기 수(10팀 × 144 ÷ 2)


def season_frac(x):
    """그 시즌 진행 비율 = 치른 경기 ÷ 720(95 % 넘으면 1 — 끝난 시즌)."""
    f = x.game_id.nunique() / GAMES_FULL
    return 1.0 if f > 0.95 else max(f, 1e-9)


GROUPS = ["국내", "외국인", "아시아쿼터", "신인"]
TIER_BIG = 10.0       # 11-28 검토 — 기용 수준(× 묶음) 배율이 이보다 크면 알림(아주 작은 기대 개수 → 큰 배율, 값은 그대로)
CAT_KO = {"GO": "땅볼", "K": "삼진", "BB": "볼넷", "HBP": "사구", "1B": "1루타", "2B": "2루타", "3B": "3루타", "HR": "홈런", "FO": "뜬공"}   # 알림 글용 결과 이름
TIER_TINY = 0.1       # 11-28 검토 — 기용 수준(× 묶음) 배율이 이보다 작으면 알림(값은 그대로). 작은 칸 기준 타석(TIER_SMALL)은 노트북 설정 셀에서만 정함(9 · 11 · 4번)
NOG_STOP = 0.01       # 11-28 — 묶음 표시가 없는 상대 타석이 그 시즌 타석의 이 비율보다 많으면 멈춤(2024 ~ 26 은 모두 0 — 묶음 표는 그 시즌 타석표의 선수로 만들므로 0 이 정상)
GROUP_SM = 100        # 묶음 칸 배율을 그 기용 수준 배율 쪽으로 당기는 세기(타석) — 0 · 100 · 300 · 1000 시험(11-17): 0 이 가장 높지만 빈 칸이 0 배율이 됨, 100 은 거의 같음


def group_labels(pa, season, col, birth=None):
    """시즌 season 의 선수 묶음 {코드: GROUPS 번호} (11-17 사용자) — 외국인 · 아시아쿼터 = 이름(`_4_season_pit.pitcher_group`),
    신인 = 국내 · pa 의 그 전 시즌 누계 타자 60타석 / 투수 30이닝 이내(표창규정 제7조) · 나이(시즌 − 생년) 25 이하(생년을 모르면 나이 조건 없이), 나머지 국내.
    col = 'batter_code' · 'pitcher_code'. pa 에 누계용 지난 시즌(2022 ~)이 같이 있어야 함."""
    birth = birth or {}
    s = str(season)
    nmc, kind = ("batter_name", "b") if col == "batter_code" else ("rec_pitcher_name" if col == "rec_pitcher_code" else "pitcher_name", "p")      # 12-02 사용자 — 기록 투수 칸으로 부르면 이름도 기록 투수 이름
    se = pa.season.astype(str)
    prev = pa[se < s]
    car = (prev.groupby(col).size() if kind == "b" else prev.groupby(col).outs_made.sum() / 3.0).to_dict()
    nm = pa[se == s].groupby(col)[nmc].first()
    out = {}
    for c, n in nm.items():
        g = SP.pitcher_group(n, s)
        if g == "국내":
            b = birth.get(int(c))
            if car.get(c, 0) <= (60 if kind == "b" else 30) and (b is None or int(s) - b <= 25):
                g = "신인"
        out[c] = GROUPS.index(g)
    return out


def _tier(x, col):
    """기용 수준 무리 — 그 시즌 타석 수를 한 시즌 분량으로 늘려서(시즌 중엔 ÷ 진행 비율, 11번 노트북 10-19: 시즌 초에 모두 '1 ~ 30' 무리로 몰리는 것을 막음)."""
    n = x[col].value_counts() / season_frac(x)
    return pd.Series(np.searchsorted(TIERS, n.values, side="left"), index=n.index)


def _expect_once(ecache, pt, probs, pa, y):
    """`pa_expect` 를 같은 (공 표 · 타석표 · 확률 셋 · 시즌)에 한 번만(11-27 시간 줄이기). ecache = 부르는 쪽이 들고 있는 dict(None 이면 매번 계산).
    같은 재료인지는 객체 자체(is)로 확인 — 재료를 붙잡아 두므로 id 가 다른 객체에 다시 쓰이지 않음. 저장하는 것은 공 기대 E · 빠진 타석 표시뿐(읽기만 — 고치지 말 것)."""
    if ecache is None:
        return pa_expect(pt, probs, pa, y)
    objs = (pt, pa, probs["친공"], probs["삼진"], probs["볼넷"])
    key = tuple(id(o) for o in objs) + (y,)
    hit = ecache.get(key)
    if hit is None or any(a is not b for a, b in zip(hit[0], objs)):
        x, Y, E0, miss = pa_expect(pt, probs, pa, y)
        ecache[key] = (objs, E0, miss)
        return x, Y, E0, miss
    x, Y = AD._yr(pa, y)
    return x, Y, hit[1], hit[2]


def _tier_codes(x, opp, groups, y, nog=None):
    """그 해 타석마다 상대 기용 수준(× 묶음) 칸 번호(`_tier_table` 과 같은 칸).
    nog = dict 를 주면 묶음 표시가 없는 상대(예전처럼 '국내' 칸으로 셈)를 {시즌: {타석, 선수, 전체 타석}} 로 적음(11-28 검토 — 알림용, 값은 그대로).
    11-28 — groups 에 그 시즌이 통째로 없거나, 묶음 표시 없는 상대 타석이 NOG_STOP 비율보다 많으면 멈춤."""
    tr = x[opp].map(_tier(x, opp)).values
    if groups is not None:                                          # 11-17 — 기용 수준 × 묶음
        if y not in groups:
            raise ValueError(f"_tier_codes: 묶음 정보(groups)에 {y} 시즌이 통째로 없습니다 — 묶음 표(GROUPS)를 만든 시즌 확인")
        g = x[opp].map(groups[y])
        miss = g.isna().values
        if miss.any():
            if nog is not None:
                nog[str(y)] = {"타석": int(miss.sum()), "선수": len(set(x[opp].values[miss].tolist())), "전체 타석": int(len(miss))}
            if miss.mean() > NOG_STOP:
                raise ValueError(f"_tier_codes: {y} 시즌 묶음 표시 없는 상대 타석이 {miss.sum():,}/{len(miss):,}({miss.mean() * 100:.2f} %)로 "
                                 f"{NOG_STOP * 100:g} % 를 넘습니다 — 묶음 표(GROUPS)와 타석표의 선수가 맞는지 확인")
        tr = tr * len(GROUPS) + g.fillna(0).values.astype(int)
    return tr


def _one_if_zero(O, Ex, where, fixes, y, cell, n, why, strict=True):
    """11-28 사용자 — 결과별 배율 O ÷ Ex 가 0(그 결과 0개)이면 '그 결과 1개로 보고' 1 ÷ 기대 개수로. 바꾼 결과는 fixes 에 적음(알림용)."""
    tm = O / np.maximum(Ex, 1e-9)
    for c in np.flatnonzero(O <= 0):
        if Ex[c] <= 0:
            if not strict:                                          # 계산에 안 쓰는 표(상대 배율 끔) — 시즌 첫 경기처럼 그 결과가 아직 0개면 그대로 둠
                continue
            raise ValueError(f"_tier_table: {y} 시즌 {cell} 칸 {CATS[c]} 의 기대 개수가 0 이라 '1개로 보고' 계산을 못 합니다({where})")
        tm[c] = 1.0 / Ex[c]
        fixes.append({"종류": "0 칸", "시즌": str(y), "칸": cell, "결과": CATS[c], "타석": int(n), "바꾸기 전": 0.0, "바꾼 값": float(tm[c]), "이유": why})
    return tm


def _tier_table(x, Y, E, opp, groups, y, fixes=None, strict=True, nog=None):
    """그 해 상대 기용 수준(× 묶음) 칸 tr 과 칸마다 배율 TM(실제 ÷ 공 기대) · 칸마다 타석 수 NT. `ball_adjusted` 안에서 쓰던 계산을 그대로 뺌(11-28).
    11-28 사용자 — 배율 0 칸 · 빈 칸 규칙(바꾼 칸은 fixes 리스트에 {시즌 · 칸 · 결과 · 타석 · 바꾸기 전 · 바꾼 값 · 이유}):
      · 결과 0개라 배율 0 인 칸 → '그 결과 1개로 보고' 1 ÷ 그 칸 기대 개수('절대 안 나옴'이 되지 않게).
        묶음이 있으면 먼저 묶음 없는 같은 기용 수준 값 tt 에 이 규칙을 쓰고, 묶음 칸은 그 tt 쪽으로 GROUP_SM 타석 분량 당김(예전 식 그대로).
      · 빈 칸(타석 0 — 예전엔 배율 1.000) → 묶음 없는 같은 기용 수준 값 tt(위 규칙을 거친 값). 기용 수준 전체가 비면 대체값이 없어 멈춤.
    strict=False = 이 표를 계산에 쓰지 않는 판(상대 배율 끔 — ① 공 · ② 카운트): 기용 수준 전체가 빈 칸은 멈추지 않고 1.000 으로 둠(11-28 — 시즌 개막 직후 11번이 멈추지 않게).
    11-28 검토 — fixes 기록마다 '종류'(0 칸 · 빈 칸 · 큰 배율), 빈 칸은 칸당 한 줄. strict 이면 NaN · 무한대 배율에서 멈춤, TIER_BIG 넘는 배율은 '큰 배율'로 적음(값은 그대로).
    nog = 묶음 표시 없는 상대 기록(`_tier_codes`)."""
    fixes = [] if fixes is None else fixes
    tr = _tier_codes(x, opp, groups, y, nog)
    ng = len(GROUPS) if groups is not None else 1
    names = _tier_names(groups)
    K = (len(TIERS) + 1) * ng
    TM = np.ones((K, C))
    NT = np.zeros(K, int)
    TT = {}                                                         # 묶음 없는 같은 기용 수준 값(묶음이 있을 때만)
    if ng > 1:
        for ti in range(len(TIERS) + 1):
            mt = (tr // ng) == ti
            if mt.any():
                TT[ti] = _one_if_zero(Y[mt].sum(0), E[mt].sum(0), "묶음 없는 값", fixes, y, TIER_NAMES[ti], mt.sum(), "묶음 없는 같은 기용 수준 값 0 → 1개로 보고", strict)
    for t in range(K):
        mk = tr == t
        NT[t] = int(mk.sum())
        if ng == 1:
            if not mk.any():
                if not strict:
                    continue
                raise ValueError(f"_tier_table: {y} 시즌 기용 수준 {names[t]} 에 타석이 하나도 없어 대체값(묶음 없는 같은 기용 수준 값)이 없습니다")
            TM[t] = _one_if_zero(Y[mk].sum(0), E[mk].sum(0), "칸", fixes, y, names[t], NT[t], "결과 0개 → 1개로 보고", strict)
            continue
        tt = TT.get(t // ng)
        if tt is None:
            if not strict:
                continue
            raise ValueError(f"_tier_table: {y} 시즌 기용 수준 {TIER_NAMES[t // ng]} 에 타석이 하나도 없어 {names[t]} 칸의 대체값이 없습니다")
        if not mk.any():                                            # 빈 칸 — 묶음 없는 같은 기용 수준 값
            TM[t] = tt
            fixes.append({"종류": "빈 칸", "시즌": str(y), "칸": names[t], "결과": "전부", "타석": 0, "바꾸기 전": 1.0, "바꾼 값": None, "이유": "빈 칸 → 묶음 없는 같은 기용 수준 값"})
            continue
        eb = E[mk].mean(0)                                          # 묶음 칸은 작아서(예: 1 ~ 30타석 외국인) 그 기용 수준 배율 쪽으로 GROUP_SM 타석 분량 당김
        TM[t] = (Y[mk].sum(0) + GROUP_SM * tt * eb) / np.maximum(E[mk].sum(0) + GROUP_SM * eb, 1e-9)
    if strict and not np.isfinite(TM).all():                      # 11-28 검토 — NaN · 무한대(실제 · 기대 개수에 NaN 등)
        i, c = map(int, np.argwhere(~np.isfinite(TM))[0])
        raise ValueError(f"_tier_table: {y} 시즌 {names[i]} 칸 {CATS[c]} 배율이 NaN · 무한대입니다(실제 · 기대 개수 확인)")
    if strict and (TM <= 0).any():
        i, c = map(int, np.argwhere(TM <= 0)[0])
        raise ValueError(f"_tier_table: {y} 시즌 {names[i]} 칸 {CATS[c]} 배율이 규칙을 거친 뒤에도 0 입니다(기대 개수 확인)")
    if strict:                                                      # 11-28 · 29 검토 — 아주 작은 기대 개수에서 나온 큰 배율 · 아주 작은 배율(값은 그대로 · 알림만, '배율 알림')
        for kind, cond, why in (("큰 배율", TM > TIER_BIG, f"배율이 {TIER_BIG:g} 넘음 — 값은 그대로"), ("작은 배율", TM < TIER_TINY, f"배율이 {TIER_TINY:g} 미만 — 값은 그대로")):
            for i, c in map(tuple, np.argwhere(cond)):
                fixes.append({"종류": kind, "시즌": str(y), "칸": names[int(i)], "결과": CATS[int(c)], "타석": int(NT[int(i)]), "값": float(TM[i, c]), "이유": why})
    return tr, TM, NT


def _tier_names(groups):
    """기용 수준(× 묶음) 칸 이름 — 배율 표의 줄 순서."""
    return TIER_NAMES if groups is None else [f"{a} · {b}" for a in TIER_NAMES for b in GROUPS]


ALERT_KINDS = ("큰 배율", "작은 배율")      # 11-28 — 값을 안 바꾸고 알림만 하는 기록(attrs '배율 알림'), 나머지(0 칸 · 빈 칸)는 '바꾼 칸'


def _tier_frame(TM, NT, groups, season, fixes=None, nog=None, who=None, ball=None, calc=None):
    """배율 표(줄 = 기용 수준(× 묶음) 칸, 칸 = 결과 9종)와 attrs — 타석 · 시즌(표 시즌) · 바꾼 칸 · 배율 알림 · 묶음 없음,
    11-28 검토: 쪽(타자 · 투수 = 이 표로 보정하는 쪽) · 공(공 난이도 썼나) · 계산 시즌(이 표를 쓴 보정의 시즌)."""
    tn = _tier_names(groups)
    out = pd.DataFrame(TM, columns=CATS, index=tn)
    out.attrs["타석"] = {} if NT is None else {n: int(v) for n, v in zip(tn, NT)}            # 칸마다 그 해 타석 수(0 = 빈 칸 — 묶음 없는 같은 기용 수준 값으로 둠, 11-28)
    out.attrs["시즌"] = str(season)
    seen, fx = set(), []
    for f in fixes or []:                                                                  # 11-28 — 0 칸 · 빈 칸 규칙으로 바꾼 것(`_tier_table` fixes) — 같은 것은 한 번만(11번: 받은 지난 시즌 표 · 지난해 표가 겹침)
        k = tuple(sorted(f.items()))
        if k not in seen:
            seen.add(k); fx.append(dict(f))
    out.attrs["바꾼 칸"] = [f for f in fx if f.get("종류") not in ALERT_KINDS]                # 기록마다 '종류' = 0 칸 · 빈 칸(값을 바꿈)
    out.attrs["배율 알림"] = [f for f in fx if f.get("종류") in ALERT_KINDS]                 # 11-28 검토 — 큰 배율 · 작은 배율(값은 그대로 · 알림만 — 예전엔 '바꾼 칸' 안에 있었음)
    out.attrs["묶음 없음"] = {k: dict(v) for k, v in sorted((nog or {}).items())}            # 11-28 검토 — 묶음 표시가 없어 '국내' 칸으로 센 상대 {시즌: {타석, 선수, 전체 타석}}
    out.attrs["쪽"] = who
    out.attrs["공"] = None if ball is None else bool(ball)
    out.attrs["계산 시즌"] = str(season if calc is None else calc)
    return out


def _kind(f):
    """배율 표 기록 하나의 종류(0 칸 · 빈 칸 · 큰 배율 · 작은 배율, 없으면 '')."""
    return f.get("종류", "")


def tier_notes(t, name, lab, small):
    """11-28 — 기용 수준(× 묶음) 배율 표 하나의 알림 줄 목록(9 · 11번 `tier_alert` · 4번 노트북이 같이 씀). small = 작은 칸 기준 타석(노트북 설정 셀 TIER_SMALL — 11-28 모듈 기본값 없앰).
    빈 칸(묶음 없는 같은 기용 수준 값으로 바꿈) · 배율 0 칸('그 결과 1개로 보고' 1 ÷ 기대 개수로 바꿈) · 큰 배율(TIER_BIG 넘음) · 작은 배율(TIER_TINY 미만 — 둘 다 값 그대로) ·
    작은 칸(small 타석 미만) · 묶음 표시 없는 상대(이번 시즌 선수 · 지난 표 선수 나눠서) · 종류 표시 없는 기록(옛 저장본)."""
    n = t.attrs.get("타석") or {}
    fx = t.attrs.get("바꾼 칸", [])
    al = t.attrs.get("배율 알림")
    empty = sorted({(f["시즌"], f["칸"]) for f in fx if _kind(f) == "빈 칸"})
    zero = [f for f in fx if _kind(f) == "0 칸"]
    odd = [f for f in fx if _kind(f) not in ("0 칸", "빈 칸")] + [f for f in al or [] if _kind(f) not in ALERT_KINDS]   # 11-28 검토 — '바꾼 칸' 안의 큰 배율(옛 위치) · 종류 없는 기록
    big = [f for f in al or [] if _kind(f) == "큰 배율"]
    tiny = [f for f in al or [] if _kind(f) == "작은 배율"]
    zk = {(f["시즌"], f["칸"], f["결과"]) for f in zero}
    small_c = [f"{k} {v}" for k, v in n.items() if 0 < v < small]
    nog = t.attrs.get("묶음 없음", {})
    calc = t.attrs.get("계산 시즌")
    head = f"  ⚠️ 알림 — [{lab}] {name}(쓴 배율 = {t.attrs.get('시즌')} 시즌 표 · 아래 목록은 표 시즌 · 그 전해 · 그 전전해 표에서 나온 것)"
    out = []
    if not n:
        out.append(f"  ⚠️ 알림 — [{lab}] {name}: 칸마다 타석 수 정보 없음 — 빈 칸 · 작은 칸 알림 못 함")
    if al is None:
        out.append(f"{head}: 큰 배율 · 작은 배율 정보(attrs '배율 알림') 없음 — 옛 저장본일 수 있어 그 알림은 못 함")
    if odd:
        out.append(f"{head}: 종류 표시가 없거나 옛 자리에 있는 기록 {len(odd)}개(옛 저장본일 수 있음): "
                   + ", ".join(f"{f.get('시즌', '?')} {f.get('칸', '?')} · {CAT_KO.get(f.get('결과'), f.get('결과', '?'))} · 종류 {_kind(f) or '없음'}" for f in odd))
    if empty:
        out.append(f"{head}: 빈 칸 {len(empty)}(타석 0 — 묶음 없는 같은 기용 수준 값으로 바꿈: " + ", ".join(f"{s} {c}" for s, c in empty) + ")")
    if zero:
        out.append(f"{head}: 배율 0 칸 {len(zero)}('그 결과 1개로 보고' 1 ÷ 기대 개수로 바꿈: "
                   + ", ".join(f"{f['시즌']} {f['칸']} · {CAT_KO.get(f['결과'], f['결과'])} {f['타석']}타석 → {f['바꾼 값']:.3f}" for f in zero) + ")")
    for lst, what in ((big, f"배율 {TIER_BIG:g} 넘는 칸"), (tiny, f"배율 {TIER_TINY:g} 미만 칸")):
        if lst:
            out.append(f"{head}: {what} {len(lst)}(값은 그대로: " + ", ".join(
                f"{f['시즌']} {f['칸']} · {CAT_KO.get(f['결과'], f['결과'])} {f['타석']}타석 {f['값']:.3f}{' — 0 칸에서 바꾼 값' if (f['시즌'], f['칸'], f['결과']) in zk else ''}" for f in lst) + ")")
    if small_c:
        out.append(f"{head}: {small}타석 미만 칸 {len(small_c)}({', '.join(small_c)})")
    parts = (("이번 시즌 선수", lambda s_: s_ == calc), ("지난 표 선수", lambda s_: s_ != calc)) if calc else (("이번 시즌 · 지난 표 못 나눔(계산 시즌 정보 없음)", lambda s_: True),)
    for who_, pick in parts:
        part = {s_: v for s_, v in nog.items() if pick(s_)}
        if part:
            out.append(f"{head}: 묶음 표시 없는 상대 — {who_}('국내' 칸으로 셈): " + ", ".join(
                f"{s_} 시즌 {v['선수']}명 · {v['타석']}타석" + (f"({v['타석'] / v['전체 타석'] * 100:.2f} %)" if v.get("전체 타석") else "") for s_, v in part.items()))
    return out


def tier_alert(lab, st, small):
    """9 · 11번 판(`_stage`)의 알림(11-28 — 노트북 코드 셀 4 의 `_tier_alert` 를 옮김). 타자 보정 표 · 투수 보정 표(공1 · 공1-2 는 같은 표여야 함 — 다르면 멈춤)."""
    tabs = [("타자 보정의 투수 배율 목표", st["타자"][2])] + [(f"투수 보정{(' ' + m) if m else ''}의 타자 배율 목표", r[2]) for m, r in st["투수"].items()]
    if len(tabs) == 3:                         # 투수 두 판(공1 · 공1-2)은 같은 표여야 함(mode 와 무관한 계산) — 다르면 멈춤, 같으면 하나만 알림
        _a, _b = tabs[1][1], tabs[2][1]
        if not (_a.equals(_b) and _a.attrs == _b.attrs):
            raise ValueError(f"[{lab}] 투수 보정 두 판(공1 · 공1-2)의 기용 수준 배율 표가 다릅니다 — 같은 표여야 합니다")
    for nm, t in tabs[:2]:
        for line in tier_notes(t, nm, lab, small):
            print(line)


def tier_multipliers(pt, probs, pa, season, who="타자", ball=True, groups=None, ecache=None):
    """그 시즌의 상대 기용 수준(× 묶음) 배율 표(`ball_adjusted` 가 돌려주는 셋째 값과 같은 것)만 — 11번 시즌 중에 지난 시즌 것을 쓰려고(사용자 11-28)."""
    opp = "rec_pitcher_code" if who == "타자" else "batter_code"        # 12-02 사용자 — 투수는 기록 투수
    y = str(season)
    if y not in set(pa.season) or (ball and y not in set(pt.season)):          # 11-28 검토 — 지난 시즌 자료가 없으면 멈춤(빈 표를 넘기지 않게)
        raise ValueError(f"tier_multipliers: {y} 시즌 자료가 타석표{' · 공 표' if ball else ''}에 없습니다")
    if ball:
        x, Y, E0, _ = _expect_once(ecache, pt, probs, pa, y)
    else:
        x, Y = AD._yr(pa, y); E0 = np.tile(Y.mean(0), (len(x), 1))
    fixes, nog = [], {}
    _, TM, NT = _tier_table(x, Y, E0, opp, groups, y, fixes, nog=nog)
    return _tier_frame(TM, NT, groups, y, fixes, nog, who=who, ball=ball)


def ball_adjusted(pt, probs, pa, season, who="타자", mode="반대", w_max=3.0, kgrid=AD.WK_GRID, wgrid=AD.WW_GRID,
                  pick=None, tune_only=False, ball=True, opp=True, groups=None, ecache=None, tm=None):
    """공1 — who = 타자(상대 = 투수) · 투수(상대 = 타자). 투수의 mode = '실투책임'(공1) · '반대'(공1-2), 타자는 mode 무시.
    ball · opp = 공 난이도 · 상대 배율을 쓰나(사용자 10-19: 공만 · 상대만 · 둘 다 따로) — ball=False 면 기대 = 리그 비율(상대 배율은 실제 ÷ 리그 비율),
    opp=False 면 상대 배율 1(조합표 안 고름). 상대만이면 투수 두 판(실투책임 · 반대)은 같음.
    pick = 상대 배율 조합표(k · w1 · w2)를 고르지 않고 이것을 씀(11번: 시즌 중엔 지난 시즌에서 고른 값), tune_only = 조합표만 고르고 끝.
    groups = {시즌: {상대 코드: 묶음 번호}}(11-17, `group_labels`) — 주면 상대 배율의 수축 목표 = 기용 수준 × 묶음 무리(없으면 기용 수준만).
    ecache = 공 기대(`pa_expect`)를 여러 호출이 같이 쓰게 하는 dict(11-27, `_expect_once` — 값은 같음, None 이면 매번 계산).
    tm = 이 시즌(season)의 기용 수준(× 묶음) 배율 대신 쓸 표(`tier_multipliers` — 11번 시즌 중엔 지난 시즌 것, 사용자 11-28). None 이면 이 시즌 것을 계산(예전과 같음).
         칸 수(groups 유무)가 맞아야 함. 지난해 · 지지난해 배율은 늘 그 해 것.
    반환 ({선수 코드: (비율 9, 타석)}, 상대 배율 조합표, 상대 기용 수준(× 묶음) 배율(attrs["타석"] = 칸마다 타석 수 · ["시즌"] · ["바꾼 칸"] = 0 칸 · 빈 칸 규칙으로 바꾼 것 — 11-28), 타석마다 무게 표)."""
    use_opp = bool(opp)                                                  # (아래에서 opp 는 상대 코드 열 이름으로 다시 씀)
    me, opp = ("batter_code", "rec_pitcher_code") if who == "타자" else ("rec_pitcher_code", "batter_code")      # 12-02 사용자 — 투수는 기록 투수(타석 · 삼진 · 볼넷)
    yrs = [str(int(season) - d) for d in (0, 1, 2)]
    data, NT0, FIX, NOG = [], None, [], {}                                     # FIX = 0 칸 · 빈 칸 규칙으로 바꾼 칸(이 시즌 · 지난해 · 지지난해, 11-28)
    for y in yrs:
        if y not in set(pa.season) or (ball and y not in set(pt.season)):
            x, Y = AD._yr(pa, y); data.append((x, Y, np.zeros((0, C)), None, None, None, None)); continue
        if ball:
            x, Y, E0, miss = _expect_once(ecache, pt, probs, pa, y)
        else:                                                          # 상대만 — 공 정보 없이 리그 비율
            x, Y = AD._yr(pa, y); E0 = np.tile(Y.mean(0), (len(x), 1)); miss = np.zeros(len(x), bool)
        E = E0                                                          # 공 기대
        if y == yrs[0] and tm is not None:                              # 11-28 — 이 시즌 배율 대신 받은 표(11번 시즌 중 = 지난 시즌 것). 이 시즌 표는 만들지 않음(시즌 초 빈 기용 수준에서 멈추지 않게)
            tr = _tier_codes(x, opp, groups, y, NOG)
            K = (len(TIERS) + 1) * (len(GROUPS) if groups is not None else 1)
            if tm.shape != (K, C):
                raise ValueError(f"ball_adjusted: 받은 기용 수준 배율 표의 칸 수 {tm.shape} 가 이 계산 {(K, C)} 와 다릅니다(묶음 유무 확인)")
            _miss = [a for a in ("타석", "바꾼 칸", "배율 알림", "시즌", "쪽", "공") if a not in tm.attrs]   # 11-28 검토 — `tier_multipliers` 가 만든 표인지
            if _miss or list(tm.index) != list(_tier_names(groups)) or list(tm.columns) != list(CATS):
                raise ValueError(f"ball_adjusted: 받은 기용 수준 배율 표가 `tier_multipliers` 모양이 아닙니다(빠진 정보 {_miss} · 줄 · 칸 순서 확인)")
            if tm.attrs["쪽"] != who or tm.attrs["공"] != bool(ball) or not str(tm.attrs["시즌"]).isdigit() or int(tm.attrs["시즌"]) >= int(season):   # 11-28 검토 — 이번 호출과 같은 표인지
                raise ValueError(f"ball_adjusted: 받은 기용 수준 배율 표가 이번 호출과 다릅니다 — 표(쪽 {tm.attrs['쪽']} · 공 {tm.attrs['공']} · 시즌 {tm.attrs['시즌']}) · "
                                 f"이번 호출(쪽 {who} · 공 {bool(ball)} · 시즌 {season} — 표는 이보다 앞 시즌이어야 함)")
            TM = tm.values.astype(float)
            if not np.isfinite(TM).all() or (TM <= 0).any():
                raise ValueError("ball_adjusted: 받은 기용 수준 배율 표에 NaN · 무한대 · 0 이하 값이 있습니다")
            NT0 = np.array([tm.attrs["타석"].get(n, 0) for n in tm.index])
            FIX += list(tm.attrs["바꾼 칸"]) + list(tm.attrs["배율 알림"])
            NOG.update({k: dict(v) for k, v in tm.attrs.get("묶음 없음", {}).items()})
        else:
            tr, TM, NT = _tier_table(x, Y, E, opp, groups, y, FIX, strict=use_opp, nog=NOG)   # 상대 배율을 끈 판은 이 표를 안 씀 → 빈 기용 수준에서 멈추지 않음
            if y == yrs[0]:
                NT0 = NT                                                # 11-28 — 이 시즌 칸마다 타석 수(빈 칸 · 작은 칸 알림용)
        data.append((x, Y, E * TM[tr], E, TM, E0, miss))
    omap = AD._codes([dd[0] for dd in data], opp)
    x, Y, Et, E, TM0, E0, MISS = data[0]
    ent = x[opp].map(omap).values.astype(int); hv = AD._halves(x)
    pri = [(dd[0][opp].map(omap).values.astype(int), dd[1], dd[2]) for dd in data[1:]]
    L = Y.mean(0)
    if pick is None and use_opp:
        rows = []
        for c, lab in enumerate(CATS):
            tr_ = [(ent[hv != f], Y[hv != f, c], Et[hv != f, c]) for f in (0, 1)]
            te_ = [(ent[hv == f], Y[hv == f, c], Et[hv == f, c]) for f in (0, 1)]
            rows += AD._tune(len(omap), tr_, te_, [(p[0], p[1][:, c], p[2][:, c]) for p in pri], L[c], lab, kgrid, wgrid)
        pick = AD.wt_pick(pd.DataFrame(rows))
    if tune_only:
        return pick
    if not use_opp:
        pick = pd.DataFrame(index=CATS, columns=["k", "w1", "w2"], dtype=float)
    no = len(omap)
    pmap = {cc: i for i, cc in enumerate(sorted(x[me].unique()))}
    pl = x[me].map(pmap).values.astype(int)
    pair, pinv = np.unique(pl.astype(np.int64) * no + ent, return_inverse=True); pinv = pinv.ravel()
    W = np.zeros_like(E)
    for c, lab in enumerate(CATS):
        if use_opp:
            k, w1, w2 = pick.loc[lab, ["k", "w1", "w2"]]
            O = np.bincount(ent, Y[:, c], no); Ee = np.bincount(ent, Et[:, c], no)
            Op = [np.bincount(p[0], p[1][:, c], no) for p in pri]; Ep = [np.bincount(p[0], p[2][:, c], no) for p in pri]
            Oq = np.bincount(pinv, Y[:, c], len(pair)); Eq = np.bincount(pinv, Et[:, c], len(pair))
            th = AD._theta(O[ent] - Oq[pinv], Ee[ent] - Eq[pinv], [o[ent] for o in Op], [q[ent] for q in Ep], k, w1, w2, L[c])
            o = Et[:, c] / np.maximum(E[:, c], 1e-12) * th               # 상대 배율(기용 수준 × 개인)
            o = o / max(o.mean(), 1e-12)
        else:
            o = np.ones(len(x))
        g = E0[:, c] / max(E0[:, c].mean(), 1e-12)                      # 공 배율(쉬운 공 = 큼, 상대만이면 1)
        if who == "투수" and mode == "실투책임":
            W[:, c] = g / np.maximum(o, 1e-9)
        else:
            W[:, c] = 1.0 / np.maximum(g * o, 1e-9)
        # 마지막 공 정보가 없는 타석(특징 없는 공 · 투구 기록이 빠진 타석)의 결과 = 같은 결과의 평균 무게(중립). 리그 비율을 기대로 두면
        # 결과가 난 공의 기대(예: 볼넷 타석 마지막 공의 볼넷 확률)보다 훨씬 작아 무게가 상한 3 으로 튐(10-18).
        hit = Y[:, c] > 0
        if (hit & MISS).any() and (hit & ~MISS).any():
            W[hit & MISS, c] = W[hit & ~MISS, c].mean()
    W = calibrate(W, Y, w_max)
    n = len(pmap)
    W[Y[:, IHBP] > 0, IHBP] = 1.0                                     # 사구 — 보정 없음(타자가 만든 결과가 아니라 맞은 것, 사용자 10-21). 타자 · 투수 모두
    YW = Y * W
    A = np.vstack([np.bincount(pl, YW[:, c], n) for c in range(C)]).T
    N = np.bincount(pl, minlength=n).astype(float)
    H = A[:, IHBP]                                                     # 사구는 기록 개수 그대로, 나머지 8종만 (타석 − 사구)로 다시 나눔
    S = A.sum(1) - H
    V = A / np.maximum(S, 1e-12)[:, None] * np.maximum(N - H, 0.0)[:, None] / np.maximum(N, 1e-12)[:, None]
    V[:, IHBP] = H / np.maximum(N, 1e-12)
    inv = {i: cc for cc, i in pmap.items()}
    adj = {inv[i]: (V[i], N[i]) for i in range(n)}
    w = pd.DataFrame(W, columns=CATS)
    for col in ("batter_code", "pitcher_code", "rec_pitcher_code", "game_id", "cat", *AD.WO_COLS):     # 11-28 — 끝내기 안타 몫(pa_counts 가 씀)
        w[col] = x[col].values
    w["pa_no"] = x.pa_no.astype(float).values
    tmf = _tier_frame(TM0, NT0, groups, season if tm is None else tm.attrs["시즌"], FIX, NOG, who=who, ball=ball, calc=season)
    return adj, pick, tmf, w


def event_weights(tables, pt, pa, season, cat="HR"):
    """그 결과(기본 홈런)마다 무게 표 — 날짜 · 타자 · 팀 · 투수 · 투수팀 · 구종 · 볼카운트(던지기 전) · 마지막 공 판정 · 코스(타자 기준 가로 피트 · 존 높이 비율, 칸 가운데) · 무게.
    tables = {열 이름: ball_adjusted 의 마지막 반환값}. 무게는 상한 · 리그 합계 맞춤 뒤 값."""
    c = CATS.index(cat)
    q = pt[(pt.season == season) & (pt.cls == c + 1)][["game_id", "pa_no", "pitch_type", "loc", "balls", "strikes", "판정"]].copy()
    q["판정"] = q["판정"].astype(str)
    xi, zi = q["loc"] // ZR[2], q["loc"] % ZR[2]
    q["가로(바깥+)"] = (XB[0] + XB[1] * (xi + 0.5)).round(2)
    q["높이 비율"] = (ZR[0] + ZR[1] * (zi + 0.5)).round(2)
    q["카운트"] = q.balls.astype(str) + "-" + q.strikes.astype(str)
    x = pa[(pa.season == season) & (pa.cat == cat)][["game_id", "pa_no", "game_date", "batter_name", "bat_team", "pitcher_name", "field_team", "stadium"]].copy()
    x["pa_no"] = x.pa_no.astype(float)
    t = x.merge(q.drop(columns=["loc", "balls", "strikes"]), on=["game_id", "pa_no"], how="left")
    for name, W in tables.items():
        w = W[W.cat == cat][["game_id", "pa_no", cat]].rename(columns={cat: name})
        t = t.merge(w, on=["game_id", "pa_no"], how="left")
    return t.drop(columns=["game_id", "pa_no"]).rename(columns={"game_date": "날짜", "batter_name": "타자", "bat_team": "팀", "pitcher_name": "투수",
                                                               "field_team": "투수팀", "stadium": "구장", "pitch_type": "구종"})


# ============================================================ 4. 경기별 · 타석별(9번 9부, 사용자 10-18 22:54)
def pa_counts(res, who):
    """보정 결과(ball_adjusted 반환값) → 타석마다 보정 개수(결과 9종). 무게 × (그 선수 실제 타석 수 ÷ 그 선수 무게 합) —
    시즌 보정 성적과 같은 다시 나누기라 경기별 합 = 시즌 보정 개수. 사구는 보정 없음(무게 1, 사용자 10-21) — 나머지 8종만 (타석 − 사구)로 다시 나눔."""
    W = res[3]
    me = "batter_code" if who == "타자" else "rec_pitcher_code"          # 12-02 — 투수는 기록 투수
    Y = AD.cat_matrix(W)                                               # 11-28 — 끝내기 안타 타석은 1 · 2 · 3루타 몫
    A = Y * W[CATS].to_numpy()
    hbp = Y[:, IHBP] > 0
    A[hbp, :] = 0.0; A[hbp, IHBP] = 1.0
    s = pd.Series(np.where(hbp, 0.0, A.sum(1)))
    key = W[me].values
    tot = s.groupby(key).transform("sum").values
    n = pd.Series((~hbp).astype(float)).groupby(key).transform("sum").values
    f = np.where(hbp, 1.0, n / np.maximum(tot, 1e-12))
    out = W[["game_id", "pa_no", "batter_code", "pitcher_code", "rec_pitcher_code", "cat"]].copy()
    out[CATS] = A * f[:, None]
    return out


def last_pitch(pt, season):
    """그 시즌 타석마다 결과가 난 마지막 공 — 구종 · 카운트(던지기 전) · 판정 · 코스(타자 기준 가로 피트 · 존 높이 비율, 칸 가운데)."""
    q = pt[(pt.season == season) & (pt.cls >= 1)][["game_id", "pa_no", "pitch_type", "loc", "balls", "strikes", "판정", "ok"]].copy()
    xi, zi = q["loc"] // ZR[2], q["loc"] % ZR[2]
    q["가로(바깥+)"] = np.where(q.ok, (XB[0] + XB[1] * (xi + 0.5)).round(2), np.nan)
    q["높이 비율"] = np.where(q.ok, (ZR[0] + ZR[1] * (zi + 0.5)).round(2), np.nan)
    q["카운트"] = q.balls.astype(str) + "-" + q.strikes.astype(str)
    q["판정"] = q["판정"].astype(str)
    return q.rename(columns={"pitch_type": "구종"})[["game_id", "pa_no", "구종", "카운트", "판정", "가로(바깥+)", "높이 비율"]]

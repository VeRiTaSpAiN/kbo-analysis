"""
손별(좌우) 분리 — 10번 노트북 (2026-10-18 사용자)
====================================================
사용자 문제 제기: '같은 손이어도 우투가 우타에게 슬라이더를 던지다 몰리면 타격 궤적과 같아져 오히려 잘 맞을 것 — 반대도 같음.
바깥쪽으로 잘 던지는 투수면 모르지만.' → 두 갈래로 확인하고, 반영할 만하면 엔진(3 · 6 · 7번)에 넣음.

※ 10-18 결론: 개인 좌우는 엔진(3번)에 넣지 않음 — 시간순 시험(2025 로 고른 값 → 2026)에서 지금 엔진 대비 +0.5 ± 16.9(프로젝트 문서
   `claude/개인좌우_엔진시험_20261018.md`). 이 모듈은 선수 카드(좌 · 우 상대 기록 · 배율 · 구종 · 코스) 분석용(사용자 10-18).

1. 개인 좌우 — 선수마다 '상대 손별 배율' π 를 따로 둘 가치가 있나
     그 타석 기대 = 상황 기대(리그 좌우 4칸 × 홈 원정 × 구장, 9번 가중 2 와 같음) × 그 선수 배율 θ(9번 가중 2) × 개인 좌우 π
     π_j,h,c = (O26 + w1·O25 + w2·O24 + k·L_c) ÷ (E'26 + w1·E'25 + w2·E'24 + k·L_c)
       O = 상대 손 h 일 때 결과 c 실제 수, E' = 그 해 그 선수 전체 수준(그 해 O ÷ E)으로 본 상대 손 h 기대 수
       → π 는 '그 선수 안에서' 좌우 몫만 봄(그 해 전체가 잘했나 못했나와 무관).
     k = 리그 평균 좌우(π = 1) 쪽으로 당기는 세기(타석 수), k = ∞ 면 개인 좌우 없음(리그 좌우만 — 지금 9번 가중 2).
     고르기 = 2026 홀 · 짝 경기 교차검증(타석당 로그우도) — 결과 9종마다 따로. '개인 좌우 없음' 대비 얼마나 더 맞히나가 핵심.
     지금 3번 엔진(`_4_season_ind.platoon`)은 투수 k 1000 · 타자 k 4000(결과 13종 한 값, 전년도 무게 없음)이라 견줘 봄.

2. 구종 · 코스 — 같은 손 / 반대 손 × 구종 × 코스(9칸)별 결과
     코스 — 타자 기준(바깥쪽 +): 존 가로 · 세로를 공 반지름만큼 넓혀 3등분.
       존 안: 한가운데 · 가운데 높게 · 가운데 낮게 · 바깥쪽 존 · 몸쪽 존 / 존 밖: 바깥쪽 빠짐 · 몸쪽 빠짐 · 위로 빠짐 · 아래로 빠짐
       (존 밖 모서리는 더 많이 벗어난 방향으로). 좌표는 포수 시점 피트 — 우타 몸쪽 = 음수(몸에 맞는 공 위치로 확인, 10-18).
     결과 — 투구 수 · 그 구종 안에서 그 코스 비율 · 스윙률 · 헛스윙률(헛스윙 ÷ 스윙) · 인플레이 안타율 · 인플레이 장타율 ·
       100구당 안타 · 100구당 홈런(± 95 % 구간).
       헛스윙+/스윙%(11-16 사용자) = (헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`)) ÷ 스윙 — 헛스윙/스윙% 옆에.

통계적으로 짚을 점
  - 코스별 비교는 '몰린 공이 맞는다'를 보여 줄 뿐, 같은 손 맞대결 전체가 불리하다는 뜻은 아님 — 전체 = 코스별 결과 × 코스 비율.
    그래서 같은 손 · 반대 손 전체 합계도 같이 봄.
  - 볼카운트가 섞여 있음(2스트라이크 뒤 유인구는 바깥 빠짐에 몰림) — 코스 차이 일부는 카운트 차이.
  - 인플레이 안타율은 타구 수가 적은 칸에서 크게 흔들림 → 구간을 같이 표시.
"""

import numpy as np
import pandas as pd
from scipy import stats

import _4_adjusted as AD
import _2_popup as PP
import _3_re24 as RE

CATS = AD.CATS
C = AD.C
KP_GRID = AD.WK_GRID[1:] + [51200, 102400, np.inf]
WW_GRID = AD.WW_GRID
LOCS = ["한가운데", "가운데 높게", "가운데 낮게", "바깥쪽 존", "몸쪽 존", "바깥쪽 빠짐", "몸쪽 빠짐", "위로 빠짐", "아래로 빠짐"]
SMALL_PA = 25           # 카드 — 그 손 상대 타석이 이 수 미만이면 '표본 적음'(docs/통계_방법.md 3절 '좌우 순위 25타석')
BH_Q = 0.10             # 여러 결과를 한꺼번에 검정할 때 틀린 비율 한도(BH — 사용자 11-25: 운용 근거는 BH 통과한 것만)
BALL_R = 0.121          # 공 반지름(피트)
PLATE_HALF = 0.708      # 홈플레이트 반폭(피트)


# ============================================================ 1. 개인 좌우
def _who(who):
    """who = 개인 좌우를 재는 쪽. 반환 (그 선수 열, 상대 손 열, 9번에서 그 선수 배율 θ 를 재는 role)."""
    return ("rec_pitcher_code", "bhand", "타자") if who == "투수" else ("batter_code", "phand", "투수")      # 12-02 사용자 — 투수 몫은 기록 투수(9 · 11번 모형과 같게)


def _yrdata(pa, season, PF):
    out = []
    for d in (0, 1, 2):
        y = str(int(season) - d)
        x, Y = AD._yr(pa, y)
        ctx = AD.wt_context(pa, y)
        out.append((x, Y, AD._expect(x, ctx, 2, PF), ctx))
    return out


def _theta_base(ent, Y, e, pri, n, pick):
    """선수 배율 θ(9번 가중 2 와 같은 식, 결과 9종) — ent 별."""
    L = None
    th = np.ones((n, C))
    for c, lab in enumerate(CATS):
        k, w1, w2 = pick.loc[lab, ["k", "w1", "w2"]]
        O = np.bincount(ent, Y[:, c], n); E = np.bincount(ent, e[:, c], n)
        Op = [np.bincount(p[0], p[1][:, c], n) for p in pri]; Ep = [np.bincount(p[0], p[2][:, c], n) for p in pri]
        Lc = Y[:, c].mean() if L is None else L[c]
        th[:, c] = AD._theta(O, E, Op, Ep, k, w1, w2, Lc)
    return th


def _split_oe(ent, hand, Y, e, n):
    """그 해 — (선수, 상대 손) 칸마다 O 와 E'(= E × 그 해 그 선수 O ÷ E)."""
    idx = ent * 2 + hand
    O = np.vstack([np.bincount(idx, Y[:, c], 2 * n) for c in range(C)]).T
    E = np.vstack([np.bincount(idx, e[:, c], 2 * n) for c in range(C)]).T
    Ot = O.reshape(n, 2, C).sum(1); Et = E.reshape(n, 2, C).sum(1)
    r = np.where(Et > 0, Ot / np.where(Et > 0, Et, 1), 0.0)
    Ep = E * np.repeat(r, 2, axis=0)
    return O, Ep


def _pi(O, Ep, Opr, Epr, k, w1, w2, Lc):
    if np.isinf(k):
        return np.ones_like(O)
    num = O + w1 * Opr[0] + w2 * Opr[1] + k * Lc
    den = Ep + w1 * Epr[0] + w2 * Epr[1] + k * Lc
    return np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)


def plat_cv(pa, season, who, base_pick, PF, kgrid=KP_GRID, wgrid=WW_GRID):
    """개인 좌우 교차검증 — 결과 종류 × (k, w1, w2). base_pick = 9번 가중 2 에서 고른 그 선수 배율 θ 조합(WPICK[(role, 2)])."""
    col, hcol, _ = _who(who)
    data = _yrdata(pa, season, PF)
    cmap = AD._codes([d[0] for d in data], col)
    n = len(cmap)
    x, Y, e, ctx = data[0]
    ent = x[col].map(cmap).values.astype(int)
    hand = (x[hcol].values == "L").astype(int)
    hv = AD._halves(x)
    pri_t = [(d[0][col].map(cmap).values.astype(int), d[1], d[2]) for d in data[1:]]
    pri_s = [_split_oe(d[0][col].map(cmap).values.astype(int), (d[0][hcol].values == "L").astype(int), d[1], d[2], n) for d in data[1:]]
    rows = []
    folds = []
    for f in (0, 1):
        tr, te = hv != f, hv == f
        th = _theta_base(ent[tr], Y[tr], e[tr], pri_t, n, base_pick)
        O, Ep = _split_oe(ent[tr], hand[tr], Y[tr], e[tr], n)
        folds.append((th, O, Ep, ent[te], hand[te], Y[te], e[te]))
    n_te = len(x)
    for c, lab in enumerate(CATS):
        Lc = ctx["L"][c]
        for k in kgrid:
            for w1 in (wgrid if not np.isinf(k) else [0.0]):
                for w2 in (wgrid if not np.isinf(k) else [0.0]):
                    if w2 > w1:
                        continue
                    ll = 0.0
                    for th, O, Ep, et, ht, Yt, eT in folds:
                        pi = _pi(O[:, c], Ep[:, c], [p[0][:, c] for p in pri_s], [p[1][:, c] for p in pri_s], k, w1, w2, Lc)
                        p = np.clip(eT[:, c] * th[et, c] * pi[et * 2 + ht], 1e-5, 1 - 1e-5)
                        y = Yt[:, c]
                        ll += float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
                    rows.append({"결과": lab, "k": k, "w1": w1, "w2": w2, "로그우도 합": ll})
    R = pd.DataFrame(rows)
    R.attrs["n"] = n_te
    return R


def plat_pick(R, engine_k=None):
    """결과 종류마다 가장 좋은 (k, w1, w2) — '개인 좌우 없음(k = ∞)' 대비 · 엔진 k(전년도 무게 0) 대비 로그우도 합 차이."""
    out = []
    for lab, g in R.groupby("결과", sort=False):
        b = g.loc[g["로그우도 합"].idxmax()]
        none = g[np.isinf(g.k)]["로그우도 합"].iloc[0]
        row = {"결과": lab, "k": b.k, "w1": b.w1, "w2": b.w2, "개인 좌우 없음 대비": b["로그우도 합"] - none}
        if engine_k is not None:
            ge = g[(g.w1 == 0) & (g.w2 == 0)]
            ke = ge.k.values[np.argmin(np.abs(np.log(np.where(np.isinf(ge.k.values), 1e12, ge.k.values)) - np.log(engine_k)))]
            row[f"엔진 k {engine_k} 대비"] = b["로그우도 합"] - ge[ge.k == ke]["로그우도 합"].iloc[0]
        out.append(row)
    return pd.DataFrame(out).set_index("결과")


def plat_check(pa, season, who, base_pick, PF, pick):
    """고른 조합(pick — `plat_pick` 표)의 개인 좌우가 '개인 좌우 없음'보다 더 맞히는지 — 그 시즌 경기 홀 · 짝 교차 맞춤(`plat_cv` 와 같은 식)으로
    경기마다 로그우도 차를 내고 경기 묶음으로 판정(docs/통계_방법.md 1절 · 3절: 합의 오차 = 표준편차 × √경기 수, 항상 t분포 · 자유도 = 경기 수 − 1).
    pick 을 다른 시즌에서 고른 것이면 '고른 해와 채점한 해를 나눈' 값(11-27 — 같은 시즌에서 고른 조합은 낙관적).
    반환: index = 결과 9종 + '합', 칸 = k · 차이(로그우도 합) · 2SE · t · 우연일 확률% · BH 통과(결과 9종을 한꺼번에 — 틀린 비율 `BH_Q`, 차이가 + 인 것만) · 경기.
    BH 는 양쪽 확률로 돌리고 그 뒤 + 인 결과만 '통과'로 적음(사용자 11-27 — 운용 근거라 보수적으로). '합' 줄은 BH 에 넣지 않음(보여 주기용).
    검정을 못 한 결과(경기 1개 · 차이가 모두 0 — k = ∞ 등)는 t · 우연일 확률이 NaN 이고 통과로 치지 않음 — 9종이 모두 그러면 부르는 쪽이 '검정 못 함'으로 알림."""
    col, hcol, _ = _who(who)
    data = _yrdata(pa, season, PF)
    cmap = AD._codes([d[0] for d in data], col)
    n = len(cmap)
    x, Y, e, ctx = data[0]
    ent = x[col].map(cmap).values.astype(int)
    hand = (x[hcol].values == "L").astype(int)
    hv = AD._halves(x)
    pri_t = [(d[0][col].map(cmap).values.astype(int), d[1], d[2]) for d in data[1:]]
    pri_s = [_split_oe(d[0][col].map(cmap).values.astype(int), (d[0][hcol].values == "L").astype(int), d[1], d[2], n) for d in data[1:]]
    D = np.zeros((len(x), C))
    for f in (0, 1):
        tr, te = hv != f, hv == f
        th = _theta_base(ent[tr], Y[tr], e[tr], pri_t, n, base_pick)
        O, Ep = _split_oe(ent[tr], hand[tr], Y[tr], e[tr], n)
        for c, lab in enumerate(CATS):
            k, w1, w2 = pick.loc[lab, ["k", "w1", "w2"]]
            pi = _pi(O[:, c], Ep[:, c], [p[0][:, c] for p in pri_s], [p[1][:, c] for p in pri_s], k, w1, w2, ctx["L"][c])
            b = e[te, c] * th[ent[te], c]
            y = Y[te, c]
            p1, p0 = np.clip(b * pi[ent[te] * 2 + hand[te]], 1e-5, 1 - 1e-5), np.clip(b, 1e-5, 1 - 1e-5)
            D[te, c] = (y * np.log(p1) + (1 - y) * np.log(1 - p1)) - (y * np.log(p0) + (1 - y) * np.log(1 - p0))
    G = pd.DataFrame(D, columns=CATS).groupby(x.game_id.values).sum()
    ng = len(G)
    rows = []
    for lab in CATS + ["합"]:
        v = G.sum(1) if lab == "합" else G[lab]
        tot, se = float(v.sum()), float(v.std(ddof=1) * np.sqrt(ng))
        t = tot / se if se > 0 else np.nan
        rows.append({"결과": lab, "k": np.nan if lab == "합" else pick.loc[lab, "k"], "차이(로그우도 합)": tot, "2SE": 2 * se, "t": t,
                     "우연일 확률%": float(stats.t.sf(abs(t), ng - 1) * 2 * 100) if se > 0 else np.nan, "경기": ng})
    R = pd.DataFrame(rows).set_index("결과")
    p = (R.loc[CATS, "우연일 확률%"] / 100).fillna(1.0).values
    o = np.argsort(p, kind="stable")
    hit = np.where(p[o] <= np.arange(1, len(p) + 1) / len(p) * BH_Q)[0]
    ok = np.zeros(len(p), bool)
    if len(hit):
        ok[o[:hit.max() + 1]] = True
    R["BH 통과"] = ""
    R.loc[CATS, "BH 통과"] = np.where(ok & (R.loc[CATS, "차이(로그우도 합)"].values > 0), "통과", "")
    return R


def plat_factors(pa, season, who, pick, base_pick, PF):
    """개인 좌우 배율 π — index (선수 코드, 상대 손 'L'/'R'), 결과 9종 + 그 해 타석 수 n."""
    col, hcol, _ = _who(who)
    data = _yrdata(pa, season, PF)
    cmap = AD._codes([d[0] for d in data], col)
    n = len(cmap)
    x, Y, e, ctx = data[0]
    ent = x[col].map(cmap).values.astype(int)
    hand = (x[hcol].values == "L").astype(int)
    O, Ep = _split_oe(ent, hand, Y, e, n)
    pri = [_split_oe(d[0][col].map(cmap).values.astype(int), (d[0][hcol].values == "L").astype(int), d[1], d[2], n) for d in data[1:]]
    P = np.ones((2 * n, C))
    for c, lab in enumerate(CATS):
        k, w1, w2 = pick.loc[lab, ["k", "w1", "w2"]]
        P[:, c] = _pi(O[:, c], Ep[:, c], [p[0][:, c] for p in pri], [p[1][:, c] for p in pri], k, w1, w2, ctx["L"][c])
    cnt = np.bincount(ent * 2 + hand, minlength=2 * n)
    inv = {i: c for c, i in cmap.items()}
    idx = pd.MultiIndex.from_tuples([(inv[i // 2], "L" if i % 2 else "R") for i in range(2 * n)], names=[col, "상대손"])
    out = pd.DataFrame(P, index=idx, columns=CATS)
    out["n"] = cnt
    return out[out.n > 0]


def split_table(pa, season, who, codes):
    """기록 그대로 — 상대 손별 타석 · 타율 · 출루율 · 장타율 · OPS · 삼진 % · 볼넷 % · 홈런 %."""
    col, hcol, _ = _who(who)
    x = pa[(pa.season == season) & pa[col].isin(codes)]
    t = AD.counts(x.assign(_k=list(zip(x[col], x[hcol]))), "_k")
    t.index = pd.MultiIndex.from_tuples(t.index, names=[col, "상대손"])
    t["삼진%"] = t.SO / t.PA * 100; t["볼넷%"] = (t.BB + t.IBB) / t.PA * 100; t["홈런%"] = t.HR / t.PA * 100
    return t[["PA", "타율", "출루율", "장타율", "OPS", "삼진%", "볼넷%", "홈런%"]]


# ============================================================ 2. 구종 · 코스
PITCH_COLS = ["game_id", "season", "pa_no", "pitch_no_in_pa", "pitcher_code", "pitcher_name", "batter_code", "batter_name", "field_team", "bat_team",
              "stance", "throws", "pitch_type", "speed_kmh", "plate_x", "plate_z", "top_sz", "bottom_sz", "pitch_result", "balls", "strikes",
              "pa_result"]                                                       # 11-16 — 빗맞은 타구(헛스윙+)를 가리려고
HIT_TB = {"1B": 1, "2B": 2, "3B": 3, "HR": 4}


def pitch_records(raw, pa, info=None):
    """투구 df(원본) + 타석표 → 투구마다 손 · 같은 손 · 코스 · 스윙 · 헛스윙 · 인플레이 결과.
    원본에 `PITCH_COLS` 칸이 하나라도 없으면 멈춤(ValueError — 예전엔 말없이 건너뜀, 11-27).
    구종 · 좌표(plate_x · plate_z)가 없는 줄은 뺌 — info(dict)를 주면 뺀 수를 적어 줌: '공이 아닌 줄'(pitch_result 없음 — 교체 등) ·
    '뺀 공'({시즌: 수} — 실제 공인데 추적이 없음) · '통째로 빠진 경기'(그 경기 공이 모두 빠짐)."""
    miss = [c for c in PITCH_COLS if c not in raw.columns]
    if miss:
        raise ValueError(f"투구표에 필요한 칸이 원본에 없습니다: {miss}")
    d = raw[PITCH_COLS].copy()
    d["season"] = d.season.astype(str).str.replace(r"\.0$", "", regex=True)
    keep = d.pitch_type.notna() & d.plate_x.notna() & d.plate_z.notna()
    if info is not None:
        real = d.pitch_result.notna()
        lost = d[real & ~keep]
        n_all, n_lost = d[real].groupby("game_id").size(), lost.groupby("game_id").size()
        info.update({"공이 아닌 줄": int((~real).sum()), "공이 아닌데 남은 줄": int((~real & keep).sum()),
                     "뺀 공": {str(k): int(v) for k, v in lost.groupby("season").size().items()},
                     "통째로 빠진 경기": sorted(str(g) for g in n_lost.index if n_lost[g] == n_all[g])})
    d = d[keep]
    d["phand"] = np.where(d.throws.isin(["L", "R"]), d.throws, "R")
    d["bhand"] = np.where(d.stance.eq("S"), np.where(d.phand.eq("R"), "L", "R"), np.where(d.stance.isin(["L", "R"]), d.stance, "R"))
    d["같은손"] = d.bhand.eq(d.phand)
    d["손"] = np.where(d.bhand.eq("R"), "우타", "좌타") + " vs " + np.where(d.phand.eq("R"), "우투", "좌투")
    d["코스"] = locate(d)
    pr = d.pitch_result.astype(str)
    d["스윙"] = pr.isin(["헛스윙", "파울", "타격", "번트파울", "번트헛스윙"])
    d["헛스윙"] = pr.isin(["헛스윙", "번트헛스윙"])
    d["헛스윙+"] = d.헛스윙.values | PP.popup(d)                                 # 11-16 — 헛스윙 + 빗맞은 타구
    d["인플레이"] = pr.eq("타격")
    # 인플레이 결과 — 그 타석 마지막 투구가 '타격'이면 타석 결과(공식 판정)를 붙임
    wmiss = [c for c in AD.WO_COLS if c not in pa.columns]
    if wmiss:                                                                    # 11-28 사용자 — 끝내기 안타 루타 몫(9번과 같게), 옛 타석표면 멈춤
        raise ValueError(f"투구표: 타석표에 끝내기 몫 칸이 없습니다(옛 타석표): {wmiss}")
    o = pa[["game_id", "pa_no", "outcome", "extra", "is_sac", *AD.WO_COLS]].copy()
    o["결과"] = o.outcome.map({"1B": "1B", "1Bi": "1B", "2B": "2B", "3B": "3B", "HR": "HR", "GO": "아웃", "FO": "아웃", "FOi": "아웃"})
    o.loc[o.extra.eq("ROE"), "결과"] = "실책"
    d = d.merge(o[["game_id", "pa_no", "결과", "is_sac", *AD.WO_COLS]], on=["game_id", "pa_no"], how="left")
    last = d.groupby(["game_id", "pa_no"]).pitch_no_in_pa.transform("max").eq(d.pitch_no_in_pa)
    d.loc[~(d.인플레이 & last), "결과"] = None
    d = d[~d.is_sac.fillna(False).astype(bool)]                                   # 희생 시도 번트 뺌
    d["안타"] = d.결과.isin(list(HIT_TB))
    d["루타"] = d.결과.map(HIT_TB).fillna(0)
    wo = d.결과.isin(["1B", "2B", "3B"]) & d[AD.WO_COLS[0]].notna()               # 끝내기 안타 마지막 공 — 루타 = 1 · 2 · 3루타 몫의 기대 루타(기록 루타 이상만 남긴 몫, `AD.walkoff_shares`)
    d.loc[wo, "루타"] = d.loc[wo, AD.WO_COLS].to_numpy(float) @ np.array([1.0, 2.0, 3.0])
    d["홈런"] = d.결과.eq("HR")
    return d.drop(columns=["is_sac", "pa_result", *AD.WO_COLS])


def locate(d):
    """코스 9칸(타자 기준). 존 = 가로 ±(반폭 + 공 반지름), 세로 [아래 − 공 반지름, 위 + 공 반지름]을 3등분."""
    side = np.where(d.bhand.values == "R", 1.0, -1.0)                              # 바깥쪽 = +
    xb = d.plate_x.values * side
    h = (d.top_sz - d.bottom_sz).values
    lo = d.bottom_sz.values - BALL_R; hi = d.top_sz.values + BALL_R
    z = d.plate_z.values
    e = PLATE_HALF + BALL_R
    t = 2 * e / 3
    ex_h = np.maximum(np.abs(xb) - e, 0)
    ex_v = np.maximum(np.maximum(z - hi, lo - z), 0)
    zr = (z - lo) / (hi - lo)
    out = np.where(ex_h > 0, np.where(xb > 0, "바깥쪽 빠짐", "몸쪽 빠짐"), "")
    out = np.where((ex_v > 0) & (ex_v >= ex_h), np.where(z > hi, "위로 빠짐", "아래로 빠짐"), out)
    inz = (ex_h == 0) & (ex_v == 0)
    mid = np.abs(xb) <= t / 2
    inner = np.where(mid, np.where(zr > 2 / 3, "가운데 높게", np.where(zr < 1 / 3, "가운데 낮게", "한가운데")),
                     np.where(xb > 0, "바깥쪽 존", "몸쪽 존"))
    return np.where(inz, inner, out)


def loc_summary(d, by):
    """묶음(by)마다 결과 — 투구 · 비율(그 구종 · 손 안에서) · 스윙% · 헛스윙/스윙 · 인플레이 · 인플레이 안타율 · 인플레이 장타율 · 100구당 안타 · 홈런.
    인플레이 안타율 · 장타율은 `AD.kbo_rate`(5 는 올림), 범위는 Wilson 95 %(`AD.wilson_text` — 11-27, 예전 정규 근사 ± 는 타구 몇 개짜리 칸에서 틀림)."""
    g = d.groupby(by, observed=True)
    t = pd.DataFrame({"투구": g.size(), "스윙": g.스윙.sum(), "헛스윙": g.헛스윙.sum(), "헛스윙+": g["헛스윙+"].sum(), "인플레이": g.결과.count(),
                      "안타": g.안타.sum(), "루타": g.루타.sum(), "홈런": g.홈런.sum()})
    t["스윙%"] = t.스윙 / t.투구 * 100
    t["헛스윙/스윙%"] = t.헛스윙 / t.스윙.where(t.스윙 > 0) * 100
    t["헛스윙+/스윙%"] = t["헛스윙+"] / t.스윙.where(t.스윙 > 0) * 100
    t["인플레이 안타율"] = AD.kbo_rate(t.안타 / t.인플레이.where(t.인플레이 > 0))
    t["인플레이 안타율 95% 범위"] = AD.wilson_text(t.안타, t.인플레이).values
    t["인플레이 장타율"] = AD.kbo_rate(t.루타 / t.인플레이.where(t.인플레이 > 0))
    t["100구당 안타"] = t.안타 / t.투구 * 100
    t["100구당 안타 95% 범위"] = AD.wilson_text(t.안타, t.투구, pct=True).values
    t["100구당 홈런"] = t.홈런 / t.투구 * 100
    return t


def hang_rate(d, pitch_types, min_n=100):
    """투수마다 같은 손 타자에게 던진 그 구종 중 '한가운데 + 가운데 높게' 비율(몰림 비율)과 개수."""
    x = d[d.pitch_type.isin(pitch_types) & d.같은손]
    g = x.groupby("pitcher_code")
    t = pd.DataFrame({"투수": g.pitcher_name.last(), "팀": g.field_team.agg(lambda s: "/".join(dict.fromkeys(s))), "같은손 투구": g.size(),
                      "몰림": g.코스.apply(lambda s: s.isin(["한가운데", "가운데 높게"]).sum())})
    t["몰림 비율%"] = t.몰림 / t["같은손 투구"] * 100
    return t[t["같은손 투구"] >= min_n]


WOBA_ON = ["BB", "HBP", "1B", "2B", "3B", "HR"]            # wOBA 분자에 들어가는 결과(볼넷은 고의4구 뺀 것)
WOBA_OUT = ["K", "GO", "FO"]                                # 아웃(실책 출루 = 아웃 — 타석표 cat 기준)
WOBA_FG2013 = {"BB": .690, "HBP": .722, "1B": .888, "2B": 1.271, "3B": 1.616, "HR": 2.101}   # 처음 쓰던 값의 출처 — FanGraphs MLB 2013(11-27 까지 8부가 둘째 자리로 줄여 씀)


def woba_weights(raw, pa, season=None, min_n=30):
    """한 시즌의 wOBA 계수를 KBO 자료로(사용자 11-27 — 8부). raw = 그 시즌 투구 원본(통합 CSV 의 그 시즌 줄, 전 칸), pa = 그 시즌 타석표.
    season = 멈춤 문구에 붙일 시즌 이름(11-28), min_n = 24상황 기대 득점 표에서 이 타석 미만인 칸을 '표본 부족'으로 셈(10번 설정 셀 `WOBA_MIN_N`).
    ① 24상황 기대 득점(`_3_re24.re_table` — 그 시즌 리그, 3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드)은 뺌) ② 타석마다 RE24 = 기대 득점(뒤) − 기대 득점(앞) + 그 타석 득점
    ③ 결과별 득점 가치 = 그 결과로 끝난 모형 타석(타석표 cat 있음 — 고의4구 · 희생번트 · 희생 시도 번트(안타가 돼도) · 타격방해 뺌, 실책 출루 = 아웃, 희생 시도가 아닌 번트안타 = 1루타)의 RE24 평균.
       3아웃 전에 끝난 반이닝의 타석은 이 평균에서도 뺌(사용자 11-28 — 기대 득점 표와 같은 모집단. 그 반이닝은 남은 주자의 기대 득점이 0 으로 끊겨 RE24 가 한쪽으로 치우침)
    ④ 아웃 가치 = 삼진 · 땅볼 · 뜬공 타석의 RE24 평균 ⑤ 계수 = (결과 가치 − 아웃 가치) × 눈금, 눈금 = 리그 출루율 ÷ 눈금 전 리그 wOBA(리그 wOBA 가 리그 출루율과 같아지게).
       여기 '리그 출루율' = 계수를 낸 타석(③)에서 (볼넷 + 사구 + 안타) ÷ 타석 — 고의4구 · 희생번트 등이 빠진 모형 타석 기준이라 공식 출루율과 조금 다름.
    반환 dict: 계수({결과: 값}) · 득점 가치 · 아웃 가치 · 눈금 · 리그 출루율 · 모형 타석(계수를 낸 타석 수) · 못 붙인 타석(기대 득점을 못 붙인 모형 타석 수 — 0 이어야 정상)
       · 뺀 타석(3아웃 전에 끝난 반이닝의 모형 타석 수) · 뺀 반이닝(그 반이닝 수) · 표본 부족 칸(24상황 중 타석 min_n 미만 칸 수 — 시즌 초에 생김, 그 칸의 기대 득점은 흔들림) · 표본 부족 기준(min_n).
    멈춤(ValueError): 기대 득점 표나 타석표에 같은 (경기, 타석 번호)가 두 번 · 계수에 없는 결과 종류 · 그 시즌에 없는 결과 · 눈금이나 계수가 양수가 아님."""
    st = RE.pa_states(raw, season=None, verbose=False)
    tab = RE.re_table(st, min_n=min_n, verbose=False)
    who = f"wOBA 계수({season})" if season is not None else "wOBA 계수"
    res = RE.re24(st, tab, verbose=False).dropna(subset=["RE24"])
    p = pa[pa.cat.notna()][["game_id", "pa_no", "cat"]].copy()
    p["game_id"] = p.game_id.astype(str); p["pa_no"] = p.pa_no.astype(float)
    if p.duplicated(["game_id", "pa_no"]).any():
        raise ValueError(f"{who}: 타석표에 같은 (경기, 타석 번호)가 두 번 있습니다")
    r = pd.DataFrame({"game_id": res.game_id.astype(str).values, "pa_no": res.pa_no.astype(float).values, "RE24": res.RE24.astype(float).values,
                      "short": res._last.astype(bool).values})
    if r.duplicated(["game_id", "pa_no"]).any():
        raise ValueError(f"{who}: 기대 득점 표에 같은 (경기, 타석 번호)가 두 번 있습니다")
    m = p.merge(r, on=["game_id", "pa_no"], how="left")
    miss = int(m.RE24.isna().sum())
    m = m[m.RE24.notna()]
    short = m.short.astype(bool).values
    cut = int(short.sum())
    m = m[~short]                                             # 3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드)의 타석 — 기대 득점 표와 같은 모집단으로
    odd = sorted(set(m.cat) - set(WOBA_ON + WOBA_OUT))
    if odd:
        raise ValueError(f"{who}: 계수에 없는 결과 종류가 타석표에 있습니다: {odd} — `WOBA_ON` · `WOBA_OUT` 에 넣을지 정해야 합니다")
    rv, n = m.groupby("cat").RE24.mean(), m.groupby("cat").size()
    lack = [c for c in WOBA_ON + WOBA_OUT if c not in n.index]
    if lack:
        raise ValueError(f"{who}: 그 시즌 타석표에 {lack} 결과가 없습니다(기대 득점을 붙인 모형 타석 {len(m):,} · 못 붙인 타석 {miss:,} · 뺀 타석 {cut:,})")
    out = float((rv[WOBA_OUT] * n[WOBA_OUT]).sum() / n[WOBA_OUT].sum())
    raw_w = {c: float(rv[c] - out) for c in WOBA_ON}
    obp = float(sum(n[c] for c in WOBA_ON) / len(m))
    scale = obp / (sum(raw_w[c] * n[c] for c in WOBA_ON) / len(m))
    if not (np.isfinite(scale) and scale > 0) or not all(np.isfinite(v) and v > 0 for v in raw_w.values()):
        raise ValueError(f"{who}: 눈금이나 계수가 양수가 아닙니다(눈금 {scale}, 눈금 전 계수 {raw_w}, 모형 타석 {len(m):,} · 뺀 타석 {cut:,}) — 타석이 너무 적거나 자료가 이상합니다")
    return {"계수": {c: raw_w[c] * scale for c in WOBA_ON}, "득점 가치": {c: float(rv[c]) for c in WOBA_ON + WOBA_OUT}, "아웃 가치": out, "눈금": float(scale),
            "리그 출루율": obp, "모형 타석": int(len(m)), "못 붙인 타석": miss, "뺀 타석": cut, "뺀 반이닝": int(st.loc[st._last.astype(bool), "half_id"].nunique()),
            "표본 부족 칸": int(tab.표본부족.sum()), "표본 부족 기준": int(min_n)}


# ============================================================ 3. 선수 카드(분석용, 10-18 사용자 — 엔진에는 안 넣음)
PITCH_ORDER = ["직구", "투심", "커터", "슬라이더", "스위퍼", "커브", "체인지업", "포크"]
_KO9 = {"GO": "땅볼", "K": "삼진", "BB": "볼넷", "HBP": "사구", "1B": "1루타", "2B": "2루타", "3B": "3루타", "HR": "홈런", "FO": "뜬공"}


def _cols(who):
    """who = 카드 주인. (선수 코드 열, 이름 열, 팀 열, 상대 손 열(타석표), 상대 손 열(투구표)) — 앞 셋은 **타석표** 열.
    12-02 사용자 — 투수의 타석표 집계(카드 ① 기록 · 이름 → 코드 · 마지막 팀)는 기록 투수(`rec_pitcher_code`, 규칙 9.16⒣ — `_who` · 9 · 11번 모형과 같게).
    투구표(공 하나씩 — 구종 · 코스)는 그 공을 실제로 던진 투수라 `_pt_col` 을 따로 씀."""
    return ("rec_pitcher_code", "rec_pitcher_name", "field_team", "bhand", "bhand") if who == "투수" else \
           ("batter_code", "batter_name", "bat_team", "phand", "phand")


def _pt_col(who):
    """투구표의 선수 코드 열 — 투수는 던진 투수(`pitcher_code`, 투구표에는 기록 투수 칸이 없음)."""
    return "pitcher_code" if who == "투수" else "batter_code"


def find_codes(pa, season, names, who, team=None):
    """이름 → 코드(그 시즌 기록 기준, 팀을 주면 그 팀에서). 반환 (코드 목록, 못 찾은 이름, 동명이인 표)."""
    col, nm, tm, _, _ = _cols(who)
    x = pa[pa.season == season]
    if team:
        x = x[x[tm] == team]
    g = x.groupby([nm, col]).size().rename("타석").reset_index()
    codes, miss, dup = [], [], []
    for n in names:
        base = n.split("(")[0]
        h = g[g[nm] == base]
        if "(" in n:                                                   # '김민석(3554)' — 코드 뒷자리
            tail = n.split("(")[1].rstrip(")")
            h = h[h[col].astype("int64").astype(str).str.endswith(tail)]      # 12-02 — 기록 투수 칸은 실수(float)라 그대로 글자로 바꾸면 '12345.0'
        if not len(h):
            miss.append(n)
            continue
        if len(h) > 1:
            dup.append(h)
        codes.append(int(h.sort_values("타석").iloc[-1][col]))
    return codes, miss, (pd.concat(dup) if dup else None)


def guess_role(pa, season, name):
    """이름만으로 투수인지 타자인지 — 그 시즌 투수 타석 수와 타자 타석 수 중 많은 쪽."""
    x = pa[pa.season == season]
    np_ = (x.rec_pitcher_name == name.split("(")[0]).sum(); nb = (x.batter_name == name.split("(")[0]).sum()      # 12-02 사용자 — 투수 타석 수는 기록 투수로
    return "투수" if np_ >= nb else "타자"


BB_NAME = "볼넷%(고의4구 포함)"          # 9번 3부와 같은 이름(11-27) — (볼넷 + 고의4구) ÷ 타석
PI_SHOW = ["K", "BB", "GO", "FO", "1B", "HR"]   # 카드에 보이는 π 칸. '리그 좌우 대비' 문구는 이 중 BH 를 통과한 결과만(사용자 11-27 — 투수 · 타자 같은 규칙, 시즌마다 자동)


def card_records(pa, season, who, codes):
    """상대 손별 기록 — 개수 칸(`AD.counts`) + 삼진 % · 볼넷%(고의4구 포함) · 홈런 % · 땅볼/뜬공 · 타율 · 출루율 · 장타율 · OPS(`AD.kbo_rate` — 5 는 올림,
    OPS 는 분수로 더한 뒤 한 번만 반올림). 투수는 삼진 − 볼넷 % = (삼진 − 볼넷 − 사구) ÷ 상대타자(고의4구 뺌 · 사구 포함 — 9번 3부 · 4번 16부와 같은 정의)도.
    보여 줄 칸 고르기 · 이름 · Wilson 범위는 `card_platoon` 이 함."""
    col, nm, tm, hcol, _ = _cols(who)
    x = pa[(pa.season == season) & pa[col].isin(codes)]
    if not len(x):
        return pd.DataFrame()
    t = AD.counts(x.assign(_k=list(zip(x[col], x[hcol]))), "_k")
    t.index = pd.MultiIndex.from_tuples(t.index, names=[col, "상대손"])
    t = AD._kbo_rates(t)
    t["삼진%"] = t.SO / t.PA * 100; t[BB_NAME] = (t.BB + t.IBB) / t.PA * 100
    if who == "투수":
        t["삼진 − 볼넷 %"] = AD.kbb_pct(t.SO, t.BB, t.HBP, t.PA)
    t["땅볼/뜬공"] = t.GO / t.FO.where(t.FO > 0)
    t["홈런%"] = t.HR / t.PA * 100
    return t


def card_platoon(rec, pfac, who, check, small=SMALL_PA, same_year=False):
    """카드 ① — 기록 + Wilson 95 % 범위(삼진% · 볼넷% · (피)타율 · (피)출루율) + '표본'(그 손 상대 small 타석 미만 = 표본 적음)
    + 개인 좌우 배율 π(삼진 · 볼넷 · 땅볼 · 뜬공 · 1루타 · 홈런) + 요약 문구.
    check = `plat_check` 표 — π 칸 이름에 'BH 통과' / '참고'(우연과 구분 안 됨)를 붙이고, 문구는 BH 를 통과한 결과만(π 가 ±5 % 넘을 때).
    검정을 못 한 결과(우연일 확률이 NaN)는 '참고' 가 아니라 따로 적음(11-28) — 고른 k 가 ∞ 면 '개인 좌우 없음'(π 가 모두 1 이라 견줄 차이가 없음), 그 밖이면 '검정 못 함'.
    'BH 통과'는 그 결과 종류에서 개인 좌우를 넣는 것이 리그 전체로 더 맞혔다는 뜻(선수 한 명의 π 가 확인됐다는 뜻이 아님).
    pfac 은 check 를 낸 것과 같은 조합으로 만든 π 여야 함(판정과 보여 주는 값이 같은 조합 — 사용자 11-27).
    same_year = 고른 해와 채점한 해가 같음(지난 시즌 조합을 못 골라 대신한 것 — 낙관적) → 통과 칸 이름이 'BH 통과 · 같은 해'.
    투수 카드는 칸 이름이 피타율 · 피출루율 · 피장타율 · 피OPS · 피홈런%."""
    show = PI_SHOW
    ok = {c for c in CATS if check.loc[c, "BH 통과"] == "통과"}
    passed = "BH 통과 · 같은 해" if same_year else "BH 통과"
    def tag(c):
        if c in ok:
            return passed
        if pd.isna(check.loc[c, "우연일 확률%"]):                     # 검정을 못 함 — '우연과 구분 안 됨(참고)'과 다름
            return "개인 좌우 없음" if np.isinf(check.loc[c, "k"]) else "검정 못 함"
        return "참고"
    pn = {c: f"π {_KO9[c]}({tag(c)})" for c in show}
    t = rec.join(pfac[show].rename(columns=pn), how="left")
    def note(r):
        out = []
        for c in show:
            v = r.get(pn[c])
            if c in ok and pd.notna(v) and abs(v - 1) >= 0.05:
                out.append(f"{_KO9[c]} {(v - 1) * 100:+.0f}%")
        return " · ".join(out)
    t["리그 좌우 대비"] = t.apply(note, axis=1)
    t["표본"] = np.where(t.PA < small, "표본 적음", "")
    pre = "피" if who == "투수" else ""
    t = t.rename(columns={c: pre + c for c in ("타율", "출루율", "장타율", "OPS", "홈런%")})
    out = t[["PA", "표본", "삼진%", BB_NAME] + (["삼진 − 볼넷 %"] if who == "투수" else []) +
            [pre + "홈런%", "땅볼/뜬공", pre + "타율", pre + "출루율", pre + "장타율", pre + "OPS"] + [pn[c] for c in show] + ["리그 좌우 대비"]]
    return AD.add_wilson(out, [("삼진%", t.SO, t.PA, True), (BB_NAME, t.BB + t.IBB, t.PA, True), (pre + "타율", t.H, t.AB, False),
                               (pre + "출루율", t.H + t.BB + t.IBB + t.HBP, t.AB + t.BB + t.IBB + t.HBP + t.SF, False)])


def hand_label(who, h):
    return ("좌타" if h == "L" else "우타") if who == "투수" else ("좌투" if h == "L" else "우투")


def pitch_mix(pt, who, codes):
    """상대 손별 구종 비율(%) — 행 (선수, 상대손), 열 구종 + 투구 수."""
    col, hcol = _pt_col(who), _cols(who)[4]
    x = pt[pt[col].isin(codes)]
    if not len(x):
        return pd.DataFrame()
    t = pd.crosstab([x[col], x[hcol]], x.pitch_type)
    t = t[[c for c in PITCH_ORDER if c in t.columns] + [c for c in t.columns if c not in PITCH_ORDER]]
    n = t.sum(1)
    t = t.div(n, axis=0) * 100
    t.insert(0, "투구", n)
    t.index.names = [col, "상대손"]
    return t


def pitch_results(pt, who, codes, min_share=5.0):
    """상대 손별 × 구종 결과 — 투구 · 비율 · 스윙% · 헛스윙/스윙% · 인플레이 안타율 · 장타율 · 100구당 안타 · 홈런(그 손 상대 비율 min_share % 이상 구종만)."""
    col, hcol = _pt_col(who), _cols(who)[4]
    x = pt[pt[col].isin(codes)]
    if not len(x):
        return pd.DataFrame()
    t = loc_summary(x, [col, hcol, "pitch_type"])
    t["비율%"] = t.투구 / t.groupby(level=[0, 1]).투구.transform("sum") * 100
    t = t[t["비율%"] >= min_share]
    t.index.names = [col, "상대손", "구종"]
    return t[["투구", "비율%", "스윙%", "헛스윙/스윙%", "헛스윙+/스윙%", "인플레이", "인플레이 안타율", "인플레이 안타율 95% 범위", "인플레이 장타율", "100구당 안타", "100구당 홈런"]]


def loc_mix(pt, who, codes, slider_types=("슬라이더", "스위퍼")):
    """상대 손별 코스 9칸 비율(%) + 몰림 비율(한가운데 + 가운데 높게, 전체 구종) + 같은 손 슬라이더류 몰림 비율."""
    col, hcol = _pt_col(who), _cols(who)[4]
    x = pt[pt[col].isin(codes)]
    if not len(x):
        return pd.DataFrame()
    t = pd.crosstab([x[col], x[hcol]], x.코스).reindex(columns=LOCS, fill_value=0)
    n = t.sum(1)
    t = t.div(n, axis=0) * 100
    t.insert(0, "투구", n)
    t["몰림%(전체)"] = t["한가운데"] + t["가운데 높게"]
    s = x[x.pitch_type.isin(slider_types)]
    g = s.groupby([col, hcol])
    t["슬라이더류 투구"] = g.size().reindex(t.index).fillna(0).astype(int)
    t["슬라이더류 몰림%"] = (g.코스.apply(lambda v: v.isin(["한가운데", "가운데 높게"]).mean() * 100)).reindex(t.index)
    t.index.names = [col, "상대손"]
    return t

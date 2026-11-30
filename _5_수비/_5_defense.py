"""
수비 위치 분석 — 투구 위치 · 궤적 × 타구 방향 (12번 노트북)
=============================================================
투수가 어떤 공을 어디에 던졌을 때, 타자가 치면 어느 쪽으로 가는지.

흐름(사용자 결정 2026-11-20)
1. 타구 표       : 타석 마지막 공 + 타구 분류(_5_batted)
2. 타자 기준 좌표 : 몸쪽(+) / 바깥쪽(-) · 존 높이 비율(타자별 top_sz · bottom_sz)
3. 구종 묶음      : 구종 이름이 아니라 궤적(구속 · 옆 휨 · 떨어짐)으로 잘게 나눈 뒤,
                   궤적이 가깝고 타구 결과도 비슷한 묶음끼리 합침
                   (우투 체인지업과 좌투 슬라이더가 한 묶음이 될 수 있음)
4. 칸 지도        : 7×7 격자에서 시작해, 붙어 있는 칸끼리 타구 결과가 비슷하면 합침
                   지도는 타자 좌우(× 구종 묶음)마다 따로
5. 시즌별 확인    : 2024 · 2025 · 2026 을 따로 계산해 시즌끼리 얼마나 비슷한지
                   (섞는 방법은 이 결과를 보고 사용자가 정함)

위치 자료는 ABS 이후(2024 ~ )만 씀. 정규시즌만.
"""

import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import chi2

import _5_batted as BB

USECOLS = ["game_id", "season", "game_type", "pa_no", "pitch_no_in_pa",
           "bat_team", "field_team", "pitcher_code", "pitcher_name",
           "batter_code", "batter_name", "stance", "throws",
           "pitch_type", "speed_kmh", "pitch_result", "pa_result",
           "plate_x", "plate_z", "top_sz", "bottom_sz",
           "x0", "z0", "pfx_x", "pfx_z"]

# 타구 범주 = 종류 × 갈래 (칸 · 묶음을 합칠 때 비교하는 단위)
CATS = [f"{t}|{d}" for t in BB.TYPES for d in BB.DIRS]


# ─────────────────────────────────────────────────────────────
# 1. 자료 읽기 · 타구 표
# ─────────────────────────────────────────────────────────────
def load_pitches(path, regular_only=True):
    df = pd.read_csv(path, usecols=lambda c: c in USECOLS, low_memory=False)
    if regular_only and "game_type" in df.columns:
        df = df[df["game_type"] == "정규시즌"]
    # 타자 좌우가 L · R 이 아닌 공(S · 0, 한 시즌 70개 정도)은 뺌
    return df[df["stance"].isin(["L", "R"])]


def batter_frame(df):
    """타자 기준 좌표를 붙입니다.

    u : 몸쪽이 + (피트). 포수 시점 plate_x 는 1루 쪽이 + 라서
        우타자(3루 쪽에 섬)는 -plate_x, 좌타자는 +plate_x.
        부호는 check_sign() 으로 사구 공을 보고 확인합니다.
    v : 존 높이 비율 — 0 = 존 아래 끝, 1 = 존 위 끝.
    """
    out = df.copy()
    s = np.where(out["stance"] == "L", 1.0, -1.0)
    out["u"] = out["plate_x"] * s
    h = out["top_sz"] - out["bottom_sz"]
    out["v"] = (out["plate_z"] - out["bottom_sz"]) / h.where(h > 0)
    return out


def check_sign(df):
    """사구(몸에 맞는 볼) 타석 마지막 공의 u 가 + 쪽이어야 부호가 맞습니다."""
    last = last_pitch(df)
    hbp = last[last["pa_result"].astype(str).str.contains("몸에 맞는", na=False)]
    hbp = batter_frame(hbp).dropna(subset=["u"])
    return {"사구 수": len(hbp), "u>0 비율": float((hbp["u"] > 0).mean()) if len(hbp) else None,
            "u 중앙값": float(hbp["u"].median()) if len(hbp) else None}


def last_pitch(df):
    """타석마다 마지막 공 한 줄(타석 결과 문장은 타석 안 어느 줄이든 채움)."""
    d = df.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    res = (d.dropna(subset=["pa_result"]).groupby(["game_id", "pa_no"])["pa_result"].last())
    lp = d.groupby(["game_id", "pa_no"], sort=False).tail(1).drop(columns=["pa_result"])
    return lp.merge(res.rename("pa_result"), left_on=["game_id", "pa_no"], right_index=True, how="inner")


def batted_balls(df):
    """분석에 넣는 타구 한 줄씩 + 뺀 타석 이유 집계.

    방향이 반씩 나뉘는 타구(좌중간 등)는 무게 0.5 로 두 줄.
    """
    lp = last_pitch(df)
    rows, why = [], {}
    for r in lp.itertuples(index=False):
        typ, w, reason = BB.classify(r.pa_result)
        if typ is None:
            why[reason] = why.get(reason, 0) + 1
            continue
        for d, wt in w.items():
            rows.append((r.game_id, r.pa_no, typ, d, wt))
    bb = pd.DataFrame(rows, columns=["game_id", "pa_no", "bb_type", "dir", "w"])
    bb = bb.merge(lp, on=["game_id", "pa_no"], how="left")
    bb["cat"] = bb["bb_type"] + "|" + bb["dir"]
    return batter_frame(bb), pd.Series(why, dtype=float).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────
# 2. 검정 · 거리 (칸 · 묶음 합치기에 공통)
# ─────────────────────────────────────────────────────────────
def g_test(a, b):
    """두 범주 분포가 같은지(동질성 G 검정). a, b = 범주별 건수 벡터. p 값을 돌려줌.

    둘 다 0 인 범주는 뺍니다. 표본이 아주 작으면 p 가 크게 나와 합쳐지기 쉬움 —
    그래서 칸 합치기는 '표본 최소' 를 먼저 채운 뒤에 이 검정을 씁니다.
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    keep = (a + b) > 0
    a, b = a[keep], b[keep]
    if len(a) < 2 or a.sum() == 0 or b.sum() == 0:
        return 1.0
    tot = a + b
    ea = tot * a.sum() / tot.sum(); eb = tot * b.sum() / tot.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 2 * (np.nansum(np.where(a > 0, a * np.log(a / ea), 0))
                 + np.nansum(np.where(b > 0, b * np.log(b / eb), 0)))
    return float(chi2.sf(g, len(a) - 1))


def tvd(p, q):
    """두 분포의 차이(전체 변동 거리) — 0 이면 같음, 1 이면 전혀 다름."""
    p = np.asarray(p, float); q = np.asarray(q, float)
    if p.sum() == 0 or q.sum() == 0:
        return np.nan
    return 0.5 * np.abs(p / p.sum() - q / q.sum()).sum()


def cat_counts(bb, by):
    """by 묶음마다 타구 범주(CATS) 건수 표."""
    t = bb.pivot_table(index=by, columns="cat", values="w", aggfunc="sum", fill_value=0)
    return t.reindex(columns=CATS, fill_value=0)


# ─────────────────────────────────────────────────────────────
# 3. 구종 묶음 — 궤적으로 잘게 → 비슷하면 합침
# ─────────────────────────────────────────────────────────────
SHAPE = ["speed_kmh", "pfx_x", "pfx_z"]


def pitch_units(df, min_pitches=20):
    """투수 × 구종(이름) 단위의 평균 궤적. 이 단위를 묶습니다.

    옆 휨 pfx_x 는 포수 시점 그대로 둡니다 — 우투 체인지업과 좌투 슬라이더는
    둘 다 3루 쪽으로 휘어 같은 부호가 되므로, 이름이 달라도 가까이 놓입니다.
    """
    d = df.dropna(subset=SHAPE + ["throws", "pitch_type"])
    g = d.groupby(["pitcher_code", "throws", "pitch_type"])
    u = g[SHAPE + ["x0", "z0"]].mean()
    u["n"] = g.size()
    u = u[u["n"] >= min_pitches].reset_index()
    return u


def _kmeans(X, w, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    # k-means++ 시작점(무게 반영)
    c = [X[rng.choice(len(X), p=w / w.sum())]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(c)[None]) ** 2).sum(-1), axis=1)
        pr = w * d2
        c.append(X[rng.choice(len(X), p=pr / pr.sum())])
    c = np.array(c)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([np.average(X[lab == j], axis=0, weights=w[lab == j]) if (lab == j).any() else c[j]
                        for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab, c


FINE_FEAT = ["speed_kmh", "pfx_x", "pfx_z", "x0abs", "z0"]


def shape_groups(units, k_fine=None, seed=0):
    """1단계: 투수 좌 · 우를 나눈 상태에서 궤적으로 잘게 나눕니다(무게 = 공 수).

    잘게 나눌 때는 구속 · 옆 휨 · 떨어짐에 더해 던지는 위치(릴리스 좌우 거리 |x0| · 높이 z0)도
    씁니다 — 같은 손이라도 옆으로 던지는 투수와 위에서 던지는 투수는 공이 들어오는 각도가 다름.
    """
    k_fine = k_fine or {"R": 14, "L": 8}
    u = units.copy()
    u["x0abs"] = u["x0"].abs()
    X = u[FINE_FEAT].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    u["fine"] = ""
    for hand, k in k_fine.items():
        m = (u["throws"] == hand).to_numpy()
        lab, _ = _kmeans(Z[m], u.loc[m, "n"].to_numpy(float), k, seed=seed)
        u.loc[m, "fine"] = [f"{hand}{i}" for i in lab]
    # 손을 넘어 합칠 때 비교하는 궤적 = 움직임만(구속 · 옆 휨 · 떨어짐) — 던지는 위치 차이는
    # 타구 결과 검정이 가려냄
    M = u[SHAPE].to_numpy(float)
    mmu, msd = M.mean(0), M.std(0)
    cent = {}
    for f, x in u.groupby("fine"):
        w = x["n"].to_numpy(float)
        cent[f] = (np.average(x[SHAPE].to_numpy(float), axis=0, weights=w) - mmu) / msd
    return u, cent


def merge_shape_groups(units, cent, bb, alpha=0.05, max_dist=0.5, min_bb=150):
    """2단계: 궤적이 가까운 묶음부터 차례로, 타구 결과도 비슷하면 합칩니다.

    - 궤적 거리 = 표준화한 (구속 · 옆 휨 · 떨어짐) 사이 거리. 두 묶음 안의 잘게 나눈 조각끼리
      가장 먼 거리로 잼(조금씩 이어 붙어 멀리 있는 것까지 끌려오지 않게). max_dist 이하만 후보
    - 타구 결과 = 타자 좌 · 우 각각 G 검정 p ≥ alpha 여야 합침(둘 다 비슷해야)
    - 타구가 min_bb 개보다 적은 묶음은 결과 비교 없이 궤적이 가장 가까운 묶음에 붙임
    """
    key = units.set_index(["pitcher_code", "throws", "pitch_type"])["fine"]
    b = bb.join(key, on=["pitcher_code", "throws", "pitch_type"], how="inner")
    groups = {g: {g} for g in units["fine"].unique()}
    nb = b.groupby("fine")["w"].sum().to_dict()

    def counts(members, hand):
        x = b[(b["fine"].isin(members)) & (b["stance"] == hand)]
        return x.groupby("cat")["w"].sum().reindex(CATS, fill_value=0).to_numpy()

    def n_bb(members):
        return sum(nb.get(m, 0) for m in members)

    def dist(a, c):
        return max(np.linalg.norm(cent[x] - cent[y]) for x in groups[a] for y in groups[c])

    log = []
    while len(groups) > 1:
        keys = list(groups)
        best = None
        small = [g for g in keys if n_bb(groups[g]) < min_bb]
        if small:
            g = min(small, key=lambda s: n_bb(groups[s]))
            h = min((k for k in keys if k != g), key=lambda k: dist(g, k))
            best = (h, g, f"표본 적음(궤적 거리 {dist(g, h):.2f})", np.nan)
        else:
            pairs = sorted((dist(a, c), a, c) for a, c in itertools.combinations(keys, 2))
            for d, a, c in pairs:
                if d > max_dist:
                    break
                ps = [g_test(counts(groups[a], h), counts(groups[c], h)) for h in ("R", "L")]
                if min(ps) >= alpha:
                    best = (a, c, f"궤적 거리 {d:.2f}", min(ps))
                    break
        if best is None:
            break
        a, c, why, p = best
        log.append({"합침": f"{sorted(groups[c])} → {sorted(groups[a])}", "이유": why,
                    "p(좌우 중 작은 값)": p})
        groups[a] |= groups.pop(c)

    order = sorted(groups, key=lambda g: -units[units["fine"].isin(groups[g])]["n"].sum())
    gid = {m: new for new, g in enumerate(order) for m in groups[g]}
    out = units.copy()
    out["group"] = out["fine"].map(gid)
    return out, pd.DataFrame(log)


def group_table(units):
    """묶음마다: 공 수, 평균 궤적, 들어간 (투수 좌우 · 구종 이름) 구성 비율."""
    rows = []
    for g, x in units.groupby("group"):
        n = x["n"].sum()
        comp = (x.assign(lbl=x["throws"].map({"R": "우투", "L": "좌투"}) + " " + x["pitch_type"])
                 .groupby("lbl")["n"].sum().sort_values(ascending=False))
        top = ", ".join(f"{k} {v / n:.0%}" for k, v in comp.head(4).items())
        rows.append({"묶음": g, "공": int(n),
                     "구속": round(np.average(x["speed_kmh"], weights=x["n"]), 1),
                     "옆휨(포수시점)": round(np.average(x["pfx_x"], weights=x["n"]), 1),
                     "떨어짐": round(np.average(x["pfx_z"], weights=x["n"]), 1),
                     "구성": top})
    return pd.DataFrame(rows).sort_values("공", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 4. 칸 지도 — 7×7 격자 → 붙은 칸끼리 비슷하면 합침
# ─────────────────────────────────────────────────────────────
# 가로(u, 피트): 존 너비 = 홈플레이트 17인치 + 공 반지름 양쪽 → 반폭 약 0.83
U_EDGES = [-np.inf, -1.38, -0.83, -0.277, 0.277, 0.83, 1.38, np.inf]
# 세로(v, 존 높이 비율): 존을 3등분 + 위아래 두 칸씩
V_EDGES = [-np.inf, -1 / 3, 0, 1 / 3, 2 / 3, 1, 4 / 3, np.inf]
NU, NV = len(U_EDGES) - 1, len(V_EDGES) - 1


def cell_of(bb):
    """타구마다 격자 칸 번호(가로 0 = 가장 바깥쪽 … 6 = 가장 몸쪽, 세로 0 = 가장 낮음)."""
    iu = pd.cut(bb["u"], U_EDGES, labels=False)
    iv = pd.cut(bb["v"], V_EDGES, labels=False)
    return iu, iv


def merge_cells(bb, alpha=0.05, min_n=40):
    """한 지도(예: 우타자 · 묶음 3)의 칸 합치기.

    - 처음: 7×7 = 49칸
    - 먼저 타구가 min_n 보다 적은 칸을, 붙어 있는 칸 중 결과가 가장 비슷한 칸에 붙임
    - 그다음 붙어 있는 두 영역 중 결과가 가장 비슷한(G 검정 p 가 가장 큰) 쌍부터 합치고,
      가장 큰 p 가 alpha 보다 작아지면 멈춤
    돌려주는 것: 7×7 영역 번호 배열(-1 = 타구 없음), 영역별 건수 표
    """
    iu, iv = cell_of(bb)
    b = bb.assign(iu=iu, iv=iv).dropna(subset=["iu", "iv"])
    cnt = {}
    for (a, c), x in b.groupby(["iu", "iv"]):
        cnt[(int(a), int(c))] = x.groupby("cat")["w"].sum().reindex(CATS, fill_value=0).to_numpy()
    region = {cell: i for i, cell in enumerate(cnt)}
    members = {i: {cell} for cell, i in region.items()}
    tot = {i: cnt[next(iter(m))].copy() for i, m in members.items()}

    def neighbors(i):
        out = set()
        for (x, y) in members[i]:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = region.get((x + dx, y + dy))
                if j is not None and j != i:
                    out.add(j)
        return out

    def merge(i, j):
        for cell in members[j]:
            region[cell] = i
        members[i] |= members.pop(j)
        tot[i] = tot[i] + tot.pop(j)

    while True:
        small = [i for i in members if tot[i].sum() < min_n and neighbors(i)]
        if small:
            i = min(small, key=lambda k: tot[k].sum())
            j = max(neighbors(i), key=lambda k: g_test(tot[i], tot[k]))
            merge(j, i)
            continue
        best = None
        for i in list(members):
            for j in neighbors(i):
                if i < j:
                    p = g_test(tot[i], tot[j])
                    if best is None or p > best[0]:
                        best = (p, i, j)
        if best is None or best[0] < alpha:
            break
        merge(best[1], best[2])

    grid = np.full((NV, NU), -1)
    ids = {old: new for new, old in enumerate(sorted(members, key=lambda k: -tot[k].sum()))}
    for (x, y), i in region.items():
        grid[y, x] = ids[i]
    tab = pd.DataFrame({ids[i]: tot[i] for i in members}, index=CATS).T.sort_index()
    return grid, tab


# ─────────────────────────────────────────────────────────────
# 5. 시즌별 확인
# ─────────────────────────────────────────────────────────────
def pull_share(bb_one_batter_hand):
    """당겨친 비율 — 우타자: 3루수 · 유격수 · 좌익수, 좌타자: 1루수 · 2루수 · 우익수 쪽."""
    x = bb_one_batter_hand
    pull = np.where(x["stance"] == "R",
                    x["dir"].isin(["3루수", "유격수", "좌익수"]),
                    x["dir"].isin(["1루수", "2루수", "우익수"]))
    return (x["w"] * pull).sum() / x["w"].sum()


def batter_season_table(bb, min_bb=80):
    """타자 × 시즌: 땅볼 · 뜬공(라인드라이브 포함) · 안타 각각 당겨친 비율."""
    rows = []
    for (code, name, hand, season), x in bb.groupby(["batter_code", "batter_name", "stance", "season"]):
        if x["w"].sum() < min_bb:
            continue
        r = {"batter_code": code, "타자": name, "좌우": hand, "season": season, "타구": x["w"].sum()}
        for lbl, types in (("땅볼", ["땅볼"]), ("뜬공·라인", ["뜬공", "라인드라이브"]), ("안타", ["안타"])):
            y = x[x["bb_type"].isin(types)]
            r[f"당겨침_{lbl}"] = pull_share(y) if y["w"].sum() >= 15 else np.nan
        r["당겨침_전체"] = pull_share(x)
        rows.append(r)
    return pd.DataFrame(rows)


def season_corr(tab, col, s1, s2):
    """같은 타자의 s1 시즌 값과 s2 시즌 값의 상관(타자 수와 함께)."""
    a = tab[tab["season"] == s1].set_index(["batter_code", "좌우"])[col]
    b = tab[tab["season"] == s2].set_index(["batter_code", "좌우"])[col]
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    return (float(j["a"].corr(j["b"])) if len(j) > 2 else np.nan), len(j)


def split_half_corr(bb, col_types, min_bb=80, seed=0):
    """같은 시즌 안에서 타구를 무작위 반으로 나눠 본 상관 — 시즌 사이 상관의 비교 기준.

    시즌 사이 상관이 이 값과 비슷하면 '성향이 시즌마다 그대로' (차이는 표본 흔들림),
    훨씬 낮으면 '시즌마다 성향이 바뀜'.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for season, s in bb.groupby("season"):
        a_, b_ = [], []
        for _, x in s[s["bb_type"].isin(col_types)].groupby(["batter_code", "stance"]):
            if x["w"].sum() < min_bb / 2:
                continue
            m = rng.random(len(x)) < 0.5
            if x[m]["w"].sum() < 10 or x[~m]["w"].sum() < 10:
                continue
            a_.append(pull_share(x[m])); b_.append(pull_share(x[~m]))
        r = np.corrcoef(a_, b_)[0, 1] if len(a_) > 2 else np.nan
        # 반쪽 상관 → 한 시즌 전체 기준으로 바꿈(스피어먼-브라운)
        out[season] = (2 * r / (1 + r) if r == r else np.nan, len(a_))
    return out


def mix_stability(mix_by_season, s1, s2, min_pitches=300):
    """같은 투수의 s1 · s2 시즌 비율 차이(TVD) vs 다른 투수끼리의 차이.

    mix 의 줄 = (투수 코드, 타자 좌우, 투수 좌우). 다른 투수끼리는 타자 좌우 · 투수 좌우가
    같은 짝만 비교(우투와 좌투는 원래 구종 묶음이 달라 차이가 부풀려짐). 모든 짝의 중앙값.
    같은 투수 차이가 다른 투수끼리 차이보다 훨씬 작으면 '투수 성향이 시즌마다 유지'.
    """
    A, B = mix_by_season[s1], mix_by_season[s2]
    cols = sorted(set(A.columns) | set(B.columns))
    A = A.reindex(columns=cols, fill_value=0); B = B.reindex(columns=cols, fill_value=0)
    A = A[A.sum(axis=1) >= min_pitches]; B = B[B.sum(axis=1) >= min_pitches]
    common = A.index.intersection(B.index)
    same = [tvd(A.loc[i], B.loc[i]) for i in common]
    other = [tvd(A.loc[i], B.loc[j]) for i in common for j in common
             if i[0] != j[0] and i[1:] == j[1:]]
    return {"투수(좌우별)": len(common),
            "같은 투수 차이(중앙값)": float(np.median(same)) if same else np.nan,
            "다른 투수 차이(중앙값)": float(np.median(other)) if other else np.nan}


# ─────────────────────────────────────────────────────────────
# 6. 그림 — 칸 지도(당겨친 비율)
# ─────────────────────────────────────────────────────────────
PULL_DIRS = {"R": ["3루수", "유격수", "좌익수"], "L": ["1루수", "2루수", "우익수"]}


def plot_maps(maps, seasons, path=None):
    """maps[(시즌, 'R'|'L')] = (grid, tab). 칸마다 당겨친 타구 비율을 색으로.

    빨강 = 그 시즌 평균보다 더 당김, 파랑 = 더 밀어침, 점선 = 스트라이크존, 굵은 선 = 합친 칸 경계.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f0efec", "#e34948"])
    fig, axes = plt.subplots(2, len(seasons), figsize=(4.4 * len(seasons), 10), facecolor="#fcfcfb",
                             squeeze=False)
    for r, h in enumerate("RL"):
        for c, s in enumerate(seasons):
            ax = axes[r, c]
            ax.set_facecolor("#fcfcfb")
            grid, tab = maps[(s, h)]
            pc = [x for x in tab.columns if x.split("|")[1] in PULL_DIRS[h]]
            share = tab[pc].sum(axis=1) / tab.sum(axis=1)
            overall = tab[pc].sum().sum() / tab.sum().sum()
            val = np.where(grid >= 0, share.reindex(range(grid.max() + 1)).to_numpy()[np.clip(grid, 0, None)],
                           np.nan)
            norm = TwoSlopeNorm(vcenter=overall, vmin=overall - 0.2, vmax=overall + 0.2)
            ax.imshow(val, origin="lower", cmap=cmap, norm=norm, extent=(0, NU, 0, NV))
            for y in range(NV):
                for x in range(NU):
                    if x < NU - 1 and grid[y, x] != grid[y, x + 1]:
                        ax.plot([x + 1, x + 1], [y, y + 1], color="#2b2b29", lw=1.6)
                    if y < NV - 1 and grid[y, x] != grid[y + 1, x]:
                        ax.plot([x, x + 1], [y + 1, y + 1], color="#2b2b29", lw=1.6)
            ax.add_patch(plt.Rectangle((2, 2), 3, 3, fill=False, ls="--", lw=1.2, color="#6b6b66"))
            for g in range(grid.max() + 1):
                ys, xs = np.where(grid == g)
                if len(xs) == 0:
                    continue
                k = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
                ax.text(xs[k] + 0.5, ys[k] + 0.5, f"{share[g] * 100:.0f}", ha="center", va="center",
                        fontsize=9, color="#1f1f1d")
            ax.set_xticks([0.5, NU - 0.5]); ax.set_xticklabels(["바깥쪽", "몸쪽"], fontsize=9, color="#6b6b66")
            ax.set_yticks([0.5, NV - 0.5]); ax.set_yticklabels(["낮음", "높음"], fontsize=9, color="#6b6b66")
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{s} {'우타자' if h == 'R' else '좌타자'} · {tab.shape[0]}칸 · 당겨침 평균 {overall * 100:.0f}%",
                         fontsize=11, color="#1f1f1d", pad=10)
    fig.suptitle("공 위치별 당겨친 타구 비율(%) — 7×7에서 결과가 비슷한 이웃 칸끼리 합친 지도\n"
                 "빨강 = 그 시즌 평균보다 더 당김 · 파랑 = 더 밀어침 · 점선 = 스트라이크존 · 굵은 선 = 합친 칸 경계",
                 fontsize=12, color="#1f1f1d")
    plt.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3)
    if path:
        plt.savefig(path, dpi=130, facecolor="#fcfcfb")
    return fig


# ─────────────────────────────────────────────────────────────
# 7. 시즌별 확인 — 한 번에
# ─────────────────────────────────────────────────────────────
def pitcher_stability(P, BBs, seasons, alpha=0.05, cell_min_n=40, max_dist=0.5, min_bb=150, seed=0):
    """투수 쪽: 같은 투수의 시즌끼리 비율 차이 vs 다른 투수끼리 차이 vs 같은 시즌 반반 차이.

    시즌마다 묶음 · 칸이 달라지면 비교가 안 되므로, 여기서만 세 시즌을 합쳐 만든
    구종 묶음 · 칸 지도 하나를 기준으로 씁니다.
    """
    allp = pd.concat([P[s] for s in seasons]); allb = pd.concat([BBs[s] for s in seasons])
    u = pitch_units(allp)
    u, c = shape_groups(u, seed=seed)
    ug, _ = merge_shape_groups(u, c, allb, alpha=alpha, max_dist=max_dist, min_bb=min_bb)
    maps = {h: merge_cells(allb[allb["stance"] == h].dropna(subset=["u", "v"]), alpha, cell_min_n)[0]
            for h in "RL"}
    key = ug.set_index(["pitcher_code", "throws", "pitch_type"])["group"]
    d = batter_frame(allp).join(key, on=["pitcher_code", "throws", "pitch_type"], how="inner")
    d = d.dropna(subset=["u", "v"])
    iu, iv = cell_of(d)
    d = d.assign(iu=iu, iv=iv).dropna(subset=["iu", "iv"])
    d["region"] = [maps[h][int(y), int(x)] for h, x, y in zip(d["stance"], d["iu"], d["iv"])]
    d["gr"] = d["group"].astype(str) + "_" + d["region"].astype(str)
    rng = np.random.default_rng(seed)
    res = []
    for col, label in (("group", "구종 묶음"), ("region", "칸"), ("gr", "구종 묶음×칸")):
        mix = {s: d[d["season"] == s].groupby(["pitcher_code", "stance", "throws", col]).size()
               .unstack(col, fill_value=0)
               for s in seasons}
        for s1, s2 in itertools.combinations(seasons, 2):
            r = mix_stability(mix, s1, s2)
            r.update({"비교": label, "시즌": f"{s1}→{s2}"})
            res.append(r)
        half = []
        for s in seasons:
            for _, y in d[d["season"] == s].groupby(["pitcher_code", "stance", "throws"]):
                if len(y) < 600:
                    continue
                m = rng.random(len(y)) < 0.5
                a = y[m][col].value_counts(); b = y[~m][col].value_counts()
                idx = a.index.union(b.index)
                half.append(tvd(a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)))
        res.append({"비교": label, "시즌": "같은 시즌 반반", "투수(좌우별)": len(half),
                    "같은 투수 차이(중앙값)": float(np.median(half)) if half else np.nan})
    cols = ["비교", "시즌", "투수(좌우별)", "같은 투수 차이(중앙값)", "다른 투수 차이(중앙값)"]
    return pd.DataFrame(res)[cols]


def batter_stability(BBs, seasons):
    """타자 쪽: 같은 타자의 당겨친 비율 — 시즌 사이 상관 vs 같은 시즌 안 신뢰도."""
    allb = pd.concat([BBs[s] for s in seasons])
    tab = batter_season_table(allb)
    rows = []
    for col, types in (("당겨침_전체", None), ("당겨침_땅볼", ["땅볼"]),
                       ("당겨침_뜬공·라인", ["뜬공", "라인드라이브"]), ("당겨침_안타", ["안타"])):
        r = {"항목": col}
        for s1, s2 in itertools.combinations(seasons, 2):
            cval, n = season_corr(tab, col, s1, s2)
            r[f"{s1}→{s2}"] = cval
            r[f"타자수 {s1}→{s2}"] = n
        sh = split_half_corr(allb, types or BB.TYPES)
        for s, (v, n) in sh.items():
            r[f"같은 시즌 {s}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 8. 시즌 섞기(타자 쪽) · 묶음 이름 · 비슷한 타자 묶음
# ─────────────────────────────────────────────────────────────
def decay_weight(bb, last_season, lam):
    """타구 무게에 시즌 감쇠를 곱합니다: 올해 1, 1년 전 lam, 2년 전 lam² …"""
    out = bb.copy()
    out["w"] = out["w"] * lam ** (last_season - out["season"])
    return out


def decay_test(BBs, target, prior, lams=(0, 0.3, 0.5, 0.7, 0.8, 1.0, 1.5, 2.0), min_bb=150):
    """lam 고르기 시험: prior 두 시즌(가까운 것 무게 1, 먼 것 lam)으로 target 시즌 타구 범주를 맞힘.

    두 시즌 모두 타구 min_bb 이상인 타자만. lam 마다 합친 양을 같게 맞춰(300개) 표본 크기
    차이가 점수에 끼지 않게 함. 점수 = 타구 하나당 평균 로그 우도(클수록 잘 맞힘).
    """
    near, far = prior
    T = {s: BBs[s].groupby(["batter_code", "stance", "cat"])["w"].sum().unstack("cat", fill_value=0)
         .reindex(columns=CATS, fill_value=0) for s in (target, near, far)}
    tgt = T[target][T[target].sum(axis=1) >= 80]
    common = [i for i in tgt.index if i in T[near].index and i in T[far].index
              and T[near].loc[i].sum() >= min_bb and T[far].loc[i].sum() >= min_bb]
    rows = []
    for lam in lams:
        ll = n = 0.0
        for i in common:
            pr = T[near].loc[i].to_numpy() + lam * T[far].loc[i].to_numpy()
            pr = pr / pr.sum() * 300
            q = (pr + 0.5) / (300 + 0.5 * len(CATS))
            row = tgt.loc[i].to_numpy()
            ll += (row * np.log(q)).sum(); n += row.sum()
        rows.append({"lam": lam, "타구당 로그우도": ll / n, "타자": len(common)})
    return pd.DataFrame(rows)


def group_names(units):
    """구종 묶음 이름 — 구성 상위 구종(누적 70 % 까지, 최대 2개) + 팔 높이(언더 · 사이드).

    이름이 겹치면 옆으로 휘는 양으로 '(많이 휨)' · '(덜 휨)' 을 붙임.
    """
    u = units.assign(x0abs=units["x0"].abs())
    info = {}
    for g, x in u.groupby("group"):
        w = x["n"]
        z0 = np.average(x["z0"], weights=w); xa = np.average(x["x0abs"], weights=w)
        comp = x.groupby(["throws", "pitch_type"])["n"].sum().sort_values(ascending=False) / w.sum()
        hand = "우투" if comp.index[0][0] == "R" else "좌투"
        kinds, cum = [], 0
        for (t, k), v in comp.items():
            if t != comp.index[0][0]:
                continue
            kinds.append(k); cum += v
            if cum >= 0.7 or len(kinds) == 2:
                break
        slot = "언더 " if z0 < 4.0 else ("사이드 " if (z0 < 5.0 or xa >= 2.3) else "")
        info[g] = {"name": f"{hand} {slot}{'·'.join(kinds)}",
                   "bend": abs(np.average(x["pfx_x"], weights=w))}
    names = pd.Series({g: v["name"] for g, v in info.items()})
    for nm, gs in names.groupby(names):
        if len(gs) > 1:
            order = sorted(gs.index, key=lambda g: -info[g]["bend"])
            tags = ["(많이 휨)", "(덜 휨)"] if len(order) == 2 else [f"({i + 1})" for i in range(len(order))]
            for g, t in zip(order, tags):
                names[g] = f"{nm} {t}"
    return names.to_dict()


def pull_bins(bbw, n_bins=9, min_raw=100):
    """비슷한 타자 묶음 — 타자 좌우마다 당겨친 비율로 1(가장 밂) ~ 9(가장 당김) 묶음.

    타구(무게 전) min_raw 개 이상 타자만 나눔. 돌려주는 값: {(타자 코드, 좌우): 묶음 번호}.
    """
    out = {}
    for h, x in bbw.groupby("stance"):
        rows = []
        for code, y in x.groupby("batter_code"):
            if len(y) >= min_raw:
                rows.append((code, pull_share(y)))
        if not rows:
            continue
        t = pd.DataFrame(rows, columns=["code", "pull"])
        t["bin"] = pd.qcut(t["pull"].rank(method="first"), n_bins, labels=False) + 1
        out.update({(c, h): int(b) for c, b in zip(t["code"], t["bin"])})
    return out


def batter_dirs(bbw, code, hand, bins, need=80, key_cols=None, key_val=None):
    """한 타자의 갈래별 비율. 타구(무게 전)가 need 개보다 적으면 모자란 만큼 비슷한 타자 묶음으로 채움.

    비슷한 타자 = 같은 좌우, 당겨침 묶음이 같거나 이웃(1 · 9 는 자기 묶음만), 본인 제외.
    key_cols / key_val 로 구종 묶음 · 칸 같은 조건을 걺. 돌려주는 값: (비율 dict, 본인 타구 수, 채운 몫)
    """
    x = bbw[bbw["stance"] == hand]
    if key_cols is not None:
        for c, v in zip(key_cols, key_val):
            x = x[x[c] == v]
    me = x[x["batter_code"] == code]
    n = len(me)
    p_me = (me.groupby("dir")["w"].sum() / me["w"].sum()) if n else pd.Series(dtype=float)
    fill = max(0.0, (need - n) / need)
    if fill > 0:
        b = bins.get((code, hand))
        if b is None:
            peers = x[x["batter_code"] != code]
        else:
            near = {b} if b in (1, 9) else {b - 1, b, b + 1}
            peers = x[(x["batter_code"] != code) &
                      x["batter_code"].map(lambda c: bins.get((c, hand)) in near)]
        p_peer = peers.groupby("dir")["w"].sum() / peers["w"].sum()
        p = (p_me.reindex(BB.DIRS, fill_value=0) * (1 - fill)
             + p_peer.reindex(BB.DIRS, fill_value=0) * fill)
    else:
        p = p_me.reindex(BB.DIRS, fill_value=0)
    return p.to_dict(), n, fill


def team_regulars(P_last, team, k=9):
    """그 시즌 그 팀 타석 수 상위 k 명(주전). 돌려주는 값: [(코드, 이름, 타석)]."""
    pa = (P_last[P_last["bat_team"] == team].drop_duplicates(["game_id", "pa_no"])
          .groupby(["batter_code", "batter_name"]).size().sort_values(ascending=False).head(k))
    return [(c, nm, int(n)) for (c, nm), n in pa.items()]


# ─────────────────────────────────────────────────────────────
# 9. 타자별 구장 그림 (5 · 6 · 7부)
# ─────────────────────────────────────────────────────────────
SIDE_NAMES = ["몸쪽", "가운데", "바깥쪽"]


def add_side(bb):
    """몸쪽 · 가운데 · 바깥쪽 (스트라이크존 3등분 중 안쪽 · 가운데 · 바깥쪽 + 존 밖은 그쪽에 붙임)."""
    out = bb.dropna(subset=["u"]).copy()
    out["side"] = np.select([out["u"] > 0.277, out["u"] < -0.277], ["몸쪽", "바깥쪽"], "가운데")
    return out


def _batter_rows(bbw, P_last, team, min_bb=30):
    rows = []
    for code, name, _ in team_regulars(P_last, team):
        me = bbw[bbw["batter_code"] == code]
        for h in me.groupby("stance").size().sort_values(ascending=False).index:
            if (me["stance"] == h).sum() >= min_bb:      # 스위치히터는 타석별로 따로
                rows.append((code, name, h))
    return rows


def plot_batters(bbw, bins, P_last, team, panels, title, path=None, need=80, vmax=0.30):
    """팀 주전마다 한 줄. panels(code, hand) → [(제목 꼬리, key_cols, key_val), …]."""
    import matplotlib.pyplot as plt
    import _5_field as F
    rows = _batter_rows(bbw, P_last, team)
    ncol = max(len(panels(c, h)) for c, _, h in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(4.2 * ncol, 3.9 * len(rows)), facecolor=F.BG,
                             squeeze=False)
    table = []
    for r, (code, name, h) in enumerate(rows):
        ps = panels(code, h)
        for c in range(ncol):
            ax = axes[r, c]
            if c >= len(ps):
                ax.set_visible(False)
                continue
            tail, kc, kv = ps[c]
            sh, n, fill = batter_dirs(bbw, code, h, bins, need=need, key_cols=kc, key_val=kv)
            side = "우" if h == "R" else "좌"
            sub = f"타구 {n}개" + (f" · 비슷한 타자로 {fill * 100:.0f}% 채움" if fill > 0 else "")
            F.draw_field(ax, sh, title=f"{name}({side}) · {tail}", sub=sub, vmax=vmax, scale=0.76)
            table.append({"타자": name, "타석": side, "그림": tail, "타구": n, "채움%": round(fill * 100),
                          "당겨침%": round(sum(sh.get(d, 0) for d in PULL_DIRS[h]) * 100, 1)})
    fig.suptitle(title, color=F.INK, fontsize=14, x=0.01, ha="left", y=0.997)
    plt.tight_layout(rect=(0, 0, 1, 0.99), pad=0.4)
    if path:
        plt.savefig(path, dpi=85, facecolor=F.BG)
    return fig, pd.DataFrame(table)

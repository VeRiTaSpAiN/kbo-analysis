"""
투수 무브먼트 묶음 (2026-11-05 사용자 — 2번 44부)
================================================
"무브먼트가 똑같은 사람끼리 묶어야, 묶음별로 로케이션과 구종사용률이 어떻게 다른지 · 뭐 때문에 성적이 차이 나는지 알 수 있다."

정한 것(11-05 사용자)
  · 기준      투수마다 구종별 평균 무브먼트(가로 pfx_x · 세로 pfx_z) + 구속 — '구종별 무브먼트 전체'.
  · 짝짓기    구종 이름 대신 모양으로 — 두 투수의 구종들을 무브먼트 · 구속이 가장 가까운 것끼리 짝지어 거리를 냄
              (슬라이더 / 커터 / 스위퍼처럼 이름 표기가 달라도 같은 모양이면 가깝게). 사용률은 묶는 데 안 씀(비교할 대상이라서).
  · 대상      그 시즌 리그 투수 전원(11-05 오전 — 처음엔 300구 이상), 좌투 / 우투 따로(무브먼트 방향이 반대).
  · 투구 수   같은 무브먼트로 묶고, 그 안에서 투구 수로도 나눔 — 50구 이하 · 51 ~ 100구 · 101 ~ 299구 · 300구 이상.
  · 묶음 수   처음엔 자료로(실루엣) 고르려 했으나 실루엣이 낮아(좌 0.24 · 우 0.17 — 무브먼트가 끊어진 무리보다 이어진 분포)
              2묶음만 나옴 → 묶음 수 고정(좌 K_L · 우 K_R, Ward) + 투수마다 가장 비슷한 투수 N_NEAR 명. 실루엣 표는 참고로 찍음.
  · 동명이인  이름 옆에 코드 뒷자리(`_1_namecheck.labels` — 노트북 전체 같은 규칙). 표 · 그림 모두 투수 코드로 나눔.
  · 단위      무브먼트는 자료가 inch — 표 · 글 · 그림은 cm(11-05 사용자 '단위 싹다 SI'). 구속 km/h.
  · 비교      지금은 묶기만(성적 비교는 다음에).

방법
  · 구종 하나 = 그 투수 그 구종의 평균(가로 · 세로 무브먼트, 구속). 그 투수 공의 MIN_SHARE 이상 · MIN_N 공 이상인 구종만
    (어느 구종도 MIN_N 에 못 미치는 투수는 가장 많이 던진 구종 하나).
  · 눈금 = 같은 투수 같은 구종 안에서 공끼리 흩어지는 정도(합친 표준편차) — 가로 · 세로 · 구속을 같은 '흔들림 단위'로.
  · 두 투수 거리 = 서로의 구종마다 상대 투수의 가장 가까운 구종까지 거리의 평균을 양쪽으로 낸 뒤 평균(챔퍼 거리).
    구종 수가 달라도 됨 — 한쪽에만 있는 모양(예: 커브)이 있으면 그 구종의 '가장 가까운 것'이 멀어서 거리가 커짐.
  · 묶기 = 공이 넉넉한 투수(CORE_MIN 구 이상)로 묶음을 만들고(Ward), 나머지 투수는 그 묶음 투수들과 평균 거리가
    가장 가까운 묶음에 넣음(공이 적은 투수의 흔들리는 평균이 묶음 모양을 끌고 가지 않게). 묶음 번호 = 묶음 평균 최고 구속 빠른 순.
11-05 낮 사용자 — "변화구까지 모든 구종 무브먼트를 같다고 분리하기는 어려운 면이 있다" → 두 가지로 바꿈
  ① same_groups   모든 구종이 실제로 같은 투수끼리만 — 던지는 구종 이름 구성이 같고, 구종마다 가로 · 세로 무브먼트 ·
                  구속 차이가 모두 눈금 1 안(SAME_TOL). 묶음 안 '모든 두 투수'가 이 조건을 만족(완전 연결) — 아무와도
                  안 맞으면 혼자. 묶음 수는 정하지 않음(자료가 정함).
  ② pitch_groups  구종 하나씩(기록된 구종 이름) — 그 구종을 던지는 투수끼리 같은 기준(차이 모두 눈금 1 안)으로 묶고,
                  투수마다 그 구종이 가장 비슷한 투수 N_NEAR 명(거리 = 눈금으로 나눈 3차원 거리).
                  예: 임찬규 직구 ↔ 이태양, 체인지업 ↔ 원태인.
  좌투 · 우투 따로(사용자). 위의 '모양 짝짓기 + 묶음 수 고정'(group)은 참고로 남김.
11-05 낮(2) 사용자 — "구속은 뺄게. 구속 제외 비슷한 선수끼리 묶고 그 안에서 구속별로 묶기"
  · ① · ② 모두 무브먼트(가로 · 세로)만으로 묶음 · 비슷한 투수 거리를 냄.
  · 그 안에서 구속은 고정 구간(SPEED_BIN km/h — 140~145, 145~150 …)으로 나눔. ①은 모든 구종 구속의 구간이 다 같아야 같은 구속 묶음.
  · 비슷한 투수는 무브먼트 거리로 고르고 구속 차이(상대 − 나)를 옆에 적음.
"""
import numpy as np
import pandas as pd

FEATS = ("pfx_x", "pfx_z", "speed_kmh")
IN_CM = 2.54             # 무브먼트 inch → cm(보여 줄 때만 — 거리는 눈금으로 나눠 단위와 무관)
MIN_PITCHES = 1          # 대상 투수 — 1구 이상 전원(11-05)
CORE_MIN = 300           # 묶음을 만드는 투수(공이 넉넉한 투수)
MIN_SHARE = 0.03
MIN_N = 15
K_MAX = 12
K_L, K_R = 5, 8          # 묶음 수(좌 · 우)
N_NEAR = 5
SAME_TOL = 1.0         # '같다' = 가로 · 세로 · 구속 차이가 모두 눈금 이만큼 안(11-05 사용자 '눈금 1')
SPEED_BIN = 5.0        # 구속 구간 폭(km/h) — 11-05 사용자 '고정 구간'
MOVE = ("pfx_x", "pfx_z")   # 묶는 데 쓰는 것 — 무브먼트만(구속은 묶음 안 구간으로)
NEAR_MIN_PITCH = 30   # ② 비슷한 투수 후보 — 그 구종을 이 공 수 이상 던진 투수(평균이 흔들리지 않게)
TIERS = [(0, 50, "50구 이하"), (51, 100, "51~100구"), (101, 299, "101~299구"), (300, 10 ** 9, "300구 이상")]


def tier_of(n):
    for lo, hi, lab in TIERS:
        if lo <= n <= hi:
            return lab
    return TIERS[-1][2]


def arsenal(P, min_pitches=MIN_PITCHES, min_share=MIN_SHARE, min_n=MIN_N):
    """공 단위 표(그 시즌) → (투수 표, 구종 표). 구종 표 = 투수 × 구종 평균 무브먼트 · 구속 · 공 수 · 사용률(자료 단위)."""
    import _1_namecheck as NC
    x = P.dropna(subset=list(FEATS) + ["pitch_type"])
    x = x[x.pitch_type.astype(str).str.len() > 0]
    n = x.groupby("pitcher_code").size()
    keep = n[n >= min_pitches].index
    x = x[x.pitcher_code.isin(keep)]
    g = x.groupby(["pitcher_code", "pitch_type"])
    A = g[list(FEATS)].mean()
    A["공"] = g.size()
    A = A.reset_index()
    A["사용률"] = A.공 / A.groupby("pitcher_code").공.transform("sum")
    ok = (A.공 >= min_n) & (A.사용률 >= min_share)
    top = A.공 == A.groupby("pitcher_code").공.transform("max")
    none_ok = ~A.pitcher_code.isin(A.loc[ok, "pitcher_code"])
    A = A[ok | (none_ok & top)].copy()
    A = A[~(none_ok.loc[A.index] & A.duplicated("pitcher_code"))].copy()      # 못 미치는 투수는 가장 많이 던진 구종 하나만
    A["사용률"] = A.공 / A.groupby("pitcher_code").공.transform("sum")          # 남은 구종 안에서 다시
    info = (x.sort_values("game_date").groupby("pitcher_code")
             .agg(투수=("pitcher_name", "last"), 팀=("field_team", "last"), 손=("throws", "last"), 공=("pitch_type", "size")))
    lab = NC.labels(P, "pitcher")                                              # 동명이인만 코드 뒷자리
    info["표시"] = [lab.get(str(c), lab.get(c, info.loc[c, "투수"])) for c in info.index]
    info["투구 수 구간"] = info.공.map(tier_of)
    info["구종수"] = A.groupby("pitcher_code").size()
    w = x.merge(A[["pitcher_code", "pitch_type"]], on=["pitcher_code", "pitch_type"])
    dev = w[list(FEATS)] - w.groupby(["pitcher_code", "pitch_type"])[list(FEATS)].transform("mean")
    A.attrs["눈금"] = np.sqrt((dev ** 2).mean()).to_dict()
    return info, A


def _items(A, code, scale):
    a = A[A.pitcher_code == code]
    return a[list(FEATS)].to_numpy(float) / np.array([scale[f] for f in FEATS])


def distance_matrix(A, codes, scale):
    """챔퍼 거리 — 양쪽으로 '내 구종마다 상대의 가장 가까운 구종까지' 평균의 평균."""
    I = [_items(A, c, scale) for c in codes]
    n = len(codes)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M = np.sqrt(((I[i][:, None, :] - I[j][None, :, :]) ** 2).sum(-1))
            D[i, j] = D[j, i] = 0.5 * (M.min(1).mean() + M.min(0).mean())
    return D


def group(info, A, hand, k=None, k_max=K_MAX, core_min=CORE_MIN):
    """한 손(L · R) 투수들 묶기 → (투수 표 + '묶음' · '묶음 안 평균 거리', 실루엣 표(참고 — 묶음 만든 투수들), 거리표 전원).
    묶음은 core_min 구 이상 투수로 만들고(Ward), 나머지는 그 묶음 투수들과의 평균 거리가 가장 가까운 묶음에."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score
    codes = list(info[info.손 == hand].index)
    D = distance_matrix(A, codes, A.attrs["눈금"])
    dd = pd.DataFrame(D, index=codes, columns=codes)
    core = [c for c in codes if info.loc[c, "공"] >= core_min]
    Dc = dd.loc[core, core].to_numpy()
    Z = linkage(squareform(Dc, checks=False), method="ward")
    sil = []
    for kk in range(2, min(k_max, len(core) - 1) + 1):
        lab = fcluster(Z, kk, criterion="maxclust")
        if len(set(lab)) > 1:
            sil.append({"묶음 수": kk, "실루엣": silhouette_score(Dc, lab, metric="precomputed"),
                        "가장 작은 묶음": int(np.unique(lab, return_counts=True)[1].min())})
    kk = k or (K_L if hand == "L" else K_R)
    lab = pd.Series(fcluster(Z, kk, criterion="maxclust"), index=core)
    sp = A.groupby("pitcher_code").speed_kmh.max()
    order = sp.reindex(core).groupby(lab).mean().sort_values(ascending=False).index
    ren = {old: f"{hand}{i + 1}" for i, old in enumerate(order)}
    lab = lab.map(ren)
    members = {g: list(lab.index[lab == g]) for g in lab.unique()}
    out = info.loc[codes].copy()
    out["묶음"] = [lab[c] if c in lab.index else min(members, key=lambda g: dd.loc[c, members[g]].mean()) for c in codes]
    out["묶음 만든 투수"] = out.index.isin(core)
    out["묶음 안 평균 거리"] = [dd.loc[c, [m for m in members[out.loc[c, "묶음"]] if m != c]].mean() for c in codes]
    return out, pd.DataFrame(sil), dd


def neighbors(G, dd, n=N_NEAR, min_pitches=0):
    """투수마다 무브먼트가 가장 비슷한 n 명(같은 손, 거리 — 0 에 가까울수록 같음). min_pitches = 비교 상대의 최소 공 수."""
    rows = []
    pool = [c for c in G.index if G.loc[c, "공"] >= min_pitches]
    for c in G.index:
        s = dd.loc[c, [p for p in pool if p != c]].nsmallest(n)
        rows.append({"pitcher_code": c,
                     "비슷한 투수(팀 · 거리)": " · ".join(f"{G.loc[i, '표시']}({G.loc[i, '팀']} {v:.3f})" for i, v in s.items())})
    return pd.DataFrame(rows).set_index("pitcher_code")


def summary(G, A):
    """묶음마다 — 투구 수 구간별 투수 수 · 대표 투수(묶음 만든 투수 중 묶음 안 평균 거리 최소) · 공통 구종 모양."""
    rows = []
    for g, x in G.groupby("묶음"):
        xc = x[x["묶음 만든 투수"]]
        base = xc if len(xc) else x
        rep = base["묶음 안 평균 거리"].idxmin() if len(base) > 1 else base.index[0]
        a = A[A.pitcher_code.isin(base.index)]
        t = (a.groupby("pitch_type").apply(lambda q: pd.Series({
                "투수": q.pitcher_code.nunique(),
                "가로": np.average(q.pfx_x, weights=q.공) * IN_CM, "세로": np.average(q.pfx_z, weights=q.공) * IN_CM,
                "구속": np.average(q.speed_kmh, weights=q.공)}), include_groups=False)
             .sort_values("투수", ascending=False))
        t = t[t.투수 >= max(1, 0.4 * len(base))]                        # 묶음 만든 투수 40 % 이상이 던지는 구종
        row = {"묶음": g, "투수 수": len(x)}
        for _, _, lab in TIERS[::-1]:
            row[lab] = int((x["투구 수 구간"] == lab).sum())
        row.update({"대표 투수": f"{x.loc[rep, '표시']}({x.loc[rep, '팀']})",
                    "공통 구종(가로 cm, 세로 cm, 구속 km/h)": " · ".join(f"{pt}({r.가로:+.0f}, {r.세로:+.0f}, {r.구속:.0f})" for pt, r in t.iterrows()),
                    "투수들(공 많은 순)": " · ".join(x.sort_values("공", ascending=False).표시.head(12)) + (" …" if len(x) > 12 else "")})
        rows.append(row)
    return pd.DataFrame(rows)


def tier_table(G):
    """묶음 × 투구 수 구간 — 투수 수."""
    t = pd.crosstab(G.묶음, G["투구 수 구간"]).reindex(columns=[lab for _, _, lab in TIERS[::-1]], fill_value=0)
    t["합"] = t.sum(axis=1)
    return t


def pitcher_rows(G, A):
    """투수마다 한 줄 — 묶음 · 투구 수 구간 · 구종별(사용률 % · 가로 cm · 세로 cm · 구속 km/h)."""
    a = A.copy()
    a["구종"] = a.apply(lambda r: f"{r.pitch_type} {r.사용률 * 100:.0f}% ({r.pfx_x * IN_CM:+.0f}, {r.pfx_z * IN_CM:+.0f}, {r.speed_kmh:.0f})", axis=1)
    s = a.sort_values("사용률", ascending=False).groupby("pitcher_code").구종.agg(" · ".join)
    out = G.join(s.rename("구종(사용률, 가로 cm, 세로 cm, 구속 km/h)"))
    tier_rank = {lab: i for i, (_, _, lab) in enumerate(TIERS[::-1])}
    out["_t"] = out["투구 수 구간"].map(tier_rank)
    return out.sort_values(["묶음", "_t", "묶음 안 평균 거리"]).drop(columns="_t")


def figures(dv, G, codes, ncol=3, figsize=(5, 5.6), title=None):
    """투수 코드로 무브먼트 그림 나란히(동명이인도 따로) — 33부 `_2_kbo_pitch_viz.movement_chart`(cm)."""
    import matplotlib.pyplot as plt
    import _2_kbo_pitch_viz as V
    codes = [c for c in codes if (dv.pitcher_code == c).any()]
    if not codes:
        return None
    nrow = (len(codes) + ncol - 1) // ncol
    nc = min(ncol, len(codes))
    fig, axes = plt.subplots(nrow, nc, figsize=(figsize[0] * nc, figsize[1] * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, codes):
        V.movement_chart(dv[dv.pitcher_code == c], f"{G.loc[c, '표시']}({G.loc[c, '팀']} · {G.loc[c, '공']}구)", ax=ax)
    for ax in axes[len(codes):]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.show()
    return fig


# ══ ① 모든 구종이 같은 투수끼리 ═════════════════════════════════════════════════════════════════
def _complete_groups(M, tol):
    """M = 두 투수 사이 '가장 큰 차이'(눈금 단위). 완전 연결로 tol 에서 자름 → 묶음 안 모든 두 투수가 tol 이하."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    if len(M) == 1:
        return np.array([1])
    Z = linkage(squareform(M, checks=False), method="complete")
    return fcluster(Z, tol, criterion="distance")


def _name_groups(lab, codes, info, prefix):
    """번호 — 둘 이상인 묶음만, 큰 묶음 먼저(같으면 공 많은 순). 혼자는 ''."""
    s = pd.Series(lab, index=codes)
    cnt = s.value_counts()
    multi = [g for g in cnt.index if cnt[g] > 1]
    multi.sort(key=lambda g: (-cnt[g], -info.loc[s.index[s == g], "공"].sum()))
    ren = {g: f"{prefix}{i + 1}" for i, g in enumerate(multi)}
    return s.map(lambda g: ren.get(g, ""))


def speed_band(v, width=SPEED_BIN):
    """구속 → 고정 구간 이름(예: 143.2 → '140~145')."""
    lo = int(np.floor(v / width) * width)
    return f"{lo}~{lo + int(width)}"


def same_groups(info, A, hand, tol=SAME_TOL, width=SPEED_BIN):
    """① 던지는 구종 이름 구성이 같고 구종마다 가로 · 세로 무브먼트 차이가 모두 눈금 tol 안인 투수끼리(구속 제외) →
    투수 표 + '같은 묶음' · '묶음 인원' · '묶음 안 가장 큰 차이' · '구속 구간'(구종마다) · '구속 묶음'(같은 묶음 + 모든 구종 구속 구간이 같음)."""
    sc = A.attrs["눈금"]
    w = np.array([sc[f] for f in MOVE])
    codes = list(info[info.손 == hand].index)
    a = A[A.pitcher_code.isin(codes)].sort_values(["pitcher_code", "pitch_type"])
    sets = a.groupby("pitcher_code").pitch_type.agg(tuple).reindex(codes)
    V = {c: q[list(MOVE)].to_numpy(float) / w for c, q in a.groupby("pitcher_code")}
    band = a.assign(b=a.speed_kmh.map(lambda v: speed_band(v, width))).groupby("pitcher_code").apply(
        lambda q: " · ".join(f"{p} {b}" for p, b in zip(q.pitch_type, q.b)), include_groups=False)
    out = info.loc[codes].copy()
    out["구종 구성"] = sets.map(lambda t: " · ".join(t))
    out["구속 구간"] = band.reindex(codes)
    out["같은 묶음"] = ""
    out["묶음 인원"] = 1
    out["묶음 안 가장 큰 차이"] = np.nan
    k = 0
    for st, cs in sets.groupby(sets):
        cs = list(cs.index)
        if len(cs) < 2:
            continue
        X = np.stack([V[c] for c in cs])                                   # 투수 × 구종 × 2(가로 · 세로)
        M = np.abs(X[:, None] - X[None, :]).max(axis=(2, 3))               # 두 투수 사이 가장 큰 차이(눈금)
        lab = _complete_groups(M, tol)
        for g in np.unique(lab):
            idx = list(np.where(lab == g)[0])
            if len(idx) < 2:
                continue
            k += 1
            m = [cs[i] for i in idx]
            out.loc[m, "같은 묶음"] = f"_{k}"
            out.loc[m, "묶음 인원"] = len(m)
            out.loc[m, "묶음 안 가장 큰 차이"] = M[np.ix_(idx, idx)].max()
    g = out[out["같은 묶음"] != ""]
    order = g.groupby("같은 묶음").agg(n=("공", "size"), p=("공", "sum")).sort_values(["n", "p"], ascending=False).index
    ren = {old: f"{hand}-{i + 1}" for i, old in enumerate(order)}
    out["같은 묶음"] = out["같은 묶음"].map(lambda x: ren.get(x, ""))
    out["구속 묶음"] = ""
    out["구속 묶음 인원"] = 1
    for gg, x in out[out["같은 묶음"] != ""].groupby("같은 묶음"):
        for j, (b, y) in enumerate(sorted(x.groupby("구속 구간"), key=lambda t: (-len(t[1]), -t[1].공.sum()))):
            out.loc[y.index, "구속 묶음"] = f"{gg}-{chr(97 + j)}" if len(y) > 1 else ""
            out.loc[y.index, "구속 묶음 인원"] = len(y)
    return out


def same_summary(S, A):
    """① 무브먼트 묶음마다 — 인원 · 투구 수 구간별 인원 · 구종별 평균(가로 cm, 세로 cm) · 그 안 구속 구간별 투수들."""
    rows = []
    for g, x in S[S["같은 묶음"] != ""].groupby("같은 묶음", sort=False):
        a = A[A.pitcher_code.isin(x.index)]
        t = a.groupby("pitch_type").apply(lambda q: pd.Series({
            "가로": np.average(q.pfx_x, weights=q.공) * IN_CM, "세로": np.average(q.pfx_z, weights=q.공) * IN_CM,
            "공": q.공.sum()}), include_groups=False).sort_values("공", ascending=False)
        row = {"같은 묶음": g, "인원": len(x)}
        for _, _, lab in TIERS[::-1]:
            row[lab] = int((x["투구 수 구간"] == lab).sum())
        sp = sorted(x.groupby("구속 구간"), key=lambda q: (-len(q[1]), -q[1].공.sum()))
        row.update({"가장 큰 차이(눈금)": round(float(x["묶음 안 가장 큰 차이"].iloc[0]), 3),
                    "구종(가로 cm, 세로 cm)": " · ".join(f"{pt}({r.가로:+.0f}, {r.세로:+.0f})" for pt, r in t.iterrows()),
                    "구속 묶음 수": len(sp),
                    "구속 구간별 투수들(km/h)": "  /  ".join(f"[{b}] " + " · ".join(f"{r.표시}({r.팀} {r.공})" for r in y.sort_values("공", ascending=False).itertuples()) for b, y in sp)})
        rows.append(row)
    rows = pd.DataFrame(rows)
    if len(rows):
        rows["_o"] = rows["같은 묶음"].str.split("-").str[1].astype(int)
        rows = rows.sort_values("_o").drop(columns="_o")
    return rows


# ══ ② 구종 하나씩 ════════════════════════════════════════════════════════════════════════════════
def pitch_groups(info, A, hand, tol=SAME_TOL, n=N_NEAR, near_min=NEAR_MIN_PITCH, width=SPEED_BIN):
    """② 구종(기록 이름)마다 그 구종 던지는 같은 손 투수끼리 — 가로 · 세로 무브먼트 차이가 모두 눈금 tol 안이면 같은 묶음(완전 연결, 구속 제외),
    그 안에서 구속 고정 구간(width km/h)으로 '구속 묶음'. 투수마다 그 구종 무브먼트가 가장 비슷한 n 명(2차원 거리, 상대는 그 구종 near_min 구 이상)
    + 구속 차이(상대 − 나). → 투수 × 구종 한 줄 표."""
    sc = A.attrs["눈금"]
    w = np.array([sc[f] for f in MOVE])
    codes = set(info[info.손 == hand].index)
    a = A[A.pitcher_code.isin(codes)].copy()
    rows = []
    for pt, q in a.groupby("pitch_type"):
        q = q.set_index("pitcher_code")
        cs = list(q.index)
        X = q[list(MOVE)].to_numpy(float) / w
        M = np.abs(X[:, None] - X[None, :]).max(-1)                         # 가장 큰 차이(눈금)
        E = np.sqrt(((X[:, None] - X[None, :]) ** 2).sum(-1))               # 무브먼트 거리
        lab = _name_groups(_complete_groups(M, tol), cs, info, f"{pt}{hand}-")
        bands = q.speed_kmh.map(lambda v: speed_band(v, width))
        sub = pd.Series("", index=cs)
        for g in lab[lab != ""].unique():
            m = lab.index[lab == g]
            for j, (b, y) in enumerate(sorted(bands[m].groupby(bands[m]), key=lambda t: (-len(t[1]), t[0]))):
                if len(y) > 1:
                    sub[y.index] = f"{g}-{chr(97 + j)}"
        pool = np.array([q.loc[c, "공"] >= near_min for c in cs])
        sp = q.speed_kmh
        for i, c in enumerate(cs):
            e = pd.Series(E[i], index=cs)[pool & (np.arange(len(cs)) != i)].nsmallest(n)
            rows.append({"pitcher_code": c, "표시": info.loc[c, "표시"], "팀": info.loc[c, "팀"], "투구 수 구간": info.loc[c, "투구 수 구간"],
                         "구종": pt, "그 구종 공": int(q.loc[c, "공"]), "사용률": q.loc[c, "사용률"],
                         "가로(cm)": q.loc[c, "pfx_x"] * IN_CM, "세로(cm)": q.loc[c, "pfx_z"] * IN_CM, "구속(km/h)": sp[c],
                         "같은 묶음": lab[c], "묶음 인원": int((lab == lab[c]).sum()) if lab[c] else 1,
                         "구속 구간": bands[c], "구속 묶음": sub[c], "구속 묶음 인원": int((sub == sub[c]).sum()) if sub[c] else 1,
                         "가장 비슷한 투수": e.index[0] if len(e) else None, "가장 비슷한 거리": e.iloc[0] if len(e) else np.nan,
                         "가장 비슷한 구속 차이": sp[e.index[0]] - sp[c] if len(e) else np.nan,
                         "비슷한 투수(팀 · 거리 · 구속 차이)": " · ".join(
                             f"{info.loc[j, '표시']}({info.loc[j, '팀']} {v:.3f} · {sp[j] - sp[c]:+.0f} km/h)" for j, v in e.items())})
    return pd.DataFrame(rows)


def pitch_summary(PT):
    """② 구종마다 — 던지는 투수 · 무브먼트 묶음 수 · 묶음에 든 투수 · 혼자 · 가장 큰 묶음 · 구속 묶음 수."""
    rows = []
    for pt, x in PT.groupby("구종"):
        m = x[x["같은 묶음"] != ""]
        big = m["같은 묶음"].value_counts()
        rows.append({"구종": pt, "던지는 투수": len(x), "무브먼트 묶음 수": m["같은 묶음"].nunique(), "묶음에 든 투수": len(m),
                     "혼자": len(x) - len(m), "가장 큰 묶음(인원)": f"{big.index[0]}({big.iloc[0]})" if len(big) else "",
                     "구속 묶음 수(2명 이상)": x.loc[x["구속 묶음"] != "", "구속 묶음"].nunique()})
    return pd.DataFrame(rows).sort_values("던지는 투수", ascending=False)


def pitch_groups_table(PT, pt):
    """② 한 구종의 무브먼트 묶음마다 — 인원 · 평균(가로 cm, 세로 cm) · 그 안 구속 구간별 투수들."""
    x = PT[(PT.구종 == pt) & (PT["같은 묶음"] != "")]
    rows = []
    for g, y in x.groupby("같은 묶음", sort=False):
        wt = y["그 구종 공"]
        sp = sorted(y.groupby("구속 구간"), key=lambda t: (-len(t[1]), t[0]))
        rows.append({"같은 묶음": g, "인원": len(y),
                     "평균(가로 cm, 세로 cm)": f"({np.average(y['가로(cm)'], weights=wt):+.0f}, {np.average(y['세로(cm)'], weights=wt):+.0f})",
                     "구속 묶음 수": len(sp),
                     "구속 구간별 투수들(km/h · 투수 옆 숫자 = 그 구종 공 수)": "  /  ".join(
                         f"[{b}] " + " · ".join(f"{a}({t} {n})" for a, t, n in z.sort_values("그 구종 공", ascending=False)[["표시", "팀", "그 구종 공"]].itertuples(index=False))
                         for b, z in sp)})
    r = pd.DataFrame(rows)
    if len(r):
        r["_o"] = r["같은 묶음"].str.split("-").str[-1].astype(int)
        r = r.sort_values("_o").drop(columns="_o")
    return r


def pitcher_card(PT, info):
    """② 투수마다 한 줄 — 구종마다 그 구종 무브먼트가 가장 비슷한 투수 + 구속 차이(예: 임찬규 — 직구 ↔ ○○ · 체인지업 ↔ ○○)."""
    def one(x):
        x = x.sort_values("사용률", ascending=False)
        parts = []
        for pt, u, j, v, d in zip(x.구종, x.사용률, x["가장 비슷한 투수"], x["가장 비슷한 거리"], x["가장 비슷한 구속 차이"]):
            who = f"{info.loc[j, '표시']}({info.loc[j, '팀']} {v:.3f} · {d:+.0f} km/h)" if pd.notna(j) and j in info.index else "없음"
            parts.append(f"{pt} {u * 100:.0f}% ↔ {who}")
        return " · ".join(parts)
    c = PT.groupby("pitcher_code").apply(one, include_groups=False).rename("구종마다 가장 비슷한 투수(팀 · 거리 · 구속 차이)")
    out = info.loc[c.index, ["표시", "팀", "손", "공", "투구 수 구간"]].join(c)
    return out.sort_values("공", ascending=False)

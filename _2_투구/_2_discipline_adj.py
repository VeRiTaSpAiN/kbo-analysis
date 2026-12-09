"""
보정 헛스윙률 · 보정 선구안 — 2번 46부 (정의 = 프로젝트 문서 `claude/새지표_보정헛스윙률_보정선구안_20261029.md`, 10-29 채택)
==========================================================================================================================
사용자 뜻(10-29): 삼진 · 볼넷을 타석 마지막 공만이 아니라 **모든 공**으로 — 정가운데 스트라이크를 헛스윙하면 타자가 못한 것,
누가 와도 거를 볼을 거른 것은 선구안에서 덜 셈. 그때 계산 코드는 사라져 정의대로 새로 짬(11-05).

지표 셋(타자만, 2026)
    보정 헛스윙률   = 스윙한 공(타격 · 파울 · 헛스윙, 번트 제외) 중 헛스윙.
    존 밖 지켜봄    = ABS 존 밖 공 중 지켜본 공(볼 골라냄 — 높을수록 좋음).
    존 안 루킹      = ABS 존 안 공 중 지켜본 공(칠 공을 보냄 — 낮을수록 좋음).
    보정 헛스윙률+  = 같은 것을 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`)로(11-16 사용자 — 원래 헛스윙률은 그대로 옆에).
    (합친 선구안 · 카운트별 무게(나)는 10-29 시험에서 덜 안정적이라 안 씀.)

투수(11-16 사용자, 9번 13부) — 헛스윙률 · 헛스윙률+ 를 **상대 타자 수준만으로** 보정(`pitcher_adjust`).
    공 난이도는 걷어 내지 않음(투수의 공 = 투수 실력 — 사용자 "투수 보정으로 난이도 바뀌는 건 두자").
    기대 = 그 시즌 리그 비율 × 그 공을 친 타자 수준 [(실제 − 그 투수와의 대결 몫 + k) ÷ (기대 − 그 몫 + k)], k = 홀 · 짝 경기 교차검증(0 = 안 씀도 후보).
    무게 · 상한 · 리그 합계 맞춤은 타자와 같음 — 잘 헛치는 타자에게서 뺏은 헛스윙은 작게, 잘 안 헛치는 타자에게서 뺏은 것은 크게.

ABS 존(지켜본 공 판정과 가장 잘 맞게 맞춘 것, 10-29): 타자 기준 가로 반폭 0.89 ft, 높이 비율 −0.04 ~ 1.06(bottom_sz · top_sz 기준).
존 끝 빼기: 존 경계에서 실제 거리 ≤ 0.12 ft(공 반 개, 약 3.7 cm)인 공은 존 밖 · 존 안 지표에서 뺌(우연 · 판정 몫). 모형은 뺀 공도 넣어 맞춤.

평균 타자 확률 — 같은 공에서 평균 타자도 같은 결과가 났을 확률(지표마다 따로)
    공 = 2024 ~ 26 리그 전체, **그 타자 본인 공은 전부 뺌**(본인 제외 — 그 타자 결과가 기준을 끌지 않게).
    단계 수축: 카운트(12, 던지기 전) → × 코스 → × 구종 · 코스 → × 무브먼트(구종 안 3 × 3) — 칸 = (칸 수 + k × 위 단계) ÷ (칸 공 + k).
    코스 · 구종 · 무브먼트 칸은 9번 공 난이도(`_4_pitchdiff.pitch_table`)와 같음. k 는 본인 뺀 예측 로그우도로 고름.
상대 투수 수준 — 2026 그 투수 실제 ÷ 기대(그 타자와의 대결은 뺌), (실제 + k) ÷ (기대 + k), k 는 홀 · 짝 경기 교차검증(0 = 안 씀도 후보).
    드문 쪽 결과에 곱함(헛스윙 · 존 안 루킹은 그대로, 존 밖 지켜봄은 따라감(스윙) 쪽에 곱하고 되돌림 — 77 % 에 곱하면 1 을 넘음).
    전년도 · 기용 수준 배율은 안 넣음(10-29).
무게(보정 성적과 같은 방식) — 결과마다 리그 비율 ÷ 확률(헛스윙이면 L ÷ p, 아니면 (1 − L) ÷ (1 − p)), 상한(공개본에서 뺌)과 리그 합계 맞춤을
    번갈아 → 선수마다 보정 개수 = Σ 무게 × 결과, 보정 비율 = 보정 개수 ÷ (두 결과 보정 개수 합).
"""

import numpy as np
import pandas as pd

import _4_pitchdiff as BD
import _2_popup as PP

HALF_W = 0.89                    # ABS 존 가로 반폭(ft, 타자 기준)
ZR_LO, ZR_HI = -0.04, 1.06       # ABS 존 높이 비율
EDGE = 0.12                      # 존 끝 빼기(ft) — 공 반 개
K_GRID = [5, 25, 100, 400, 1600, 6400]
PK_GRID = [5, 25, 100, 400, 1600]
W_MAX = "공개본에서 뺌"
SWING = {"타격", "파울", "헛스윙"}
TAKE = {"볼", "스트라이크"}
METRICS = {"헛스윙률": "스윙한 공 중 헛스윙", "헛스윙률+": "스윙한 공 중 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼)",
           "존 밖 지켜봄": "존 밖 공 중 지켜봄(높을수록 좋음)", "존 안 루킹": "존 안 공 중 지켜봄(낮을수록 좋음)"}
WHIFF_METRICS = ("헛스윙률", "헛스윙률+")      # 스윙 대상(존 끝 빼기 없음) — 투수 보정도 이 둘


# ============================================================ 1. 공 표
def pitch_table(d):
    """통합 CSV → 공 표(9번 공 난이도와 같은 칸) + 존 안 · 존 경계 거리 · 번트 · 지표마다 대상 · 결과."""
    raw = d.copy()
    pa = raw.groupby(["game_id", "pa_no"]).size().reset_index()[["game_id", "pa_no"]].assign(cat=None)
    pt = BD.pitch_table(raw, pa)
    j = raw[["game_id", "pa_no", "pitch_no_in_pa", "pitch_result", "pa_result"]].copy()
    j["pa_no"] = j.pa_no.astype(float)
    pt = pt.merge(j, on=["game_id", "pa_no", "pitch_no_in_pa"], how="left")
    ph = np.where(pt.throws.isin(["L", "R"]), pt.throws, "R")
    bh = np.where(pt.stance.eq("S"), np.where(ph == "R", "L", "R"), np.where(pt.stance.isin(["L", "R"]), pt.stance, "R"))
    xb = pt.plate_x.values * np.where(bh == "R", 1.0, -1.0)
    lo = pt.bottom_sz.values + ZR_LO * (pt.top_sz - pt.bottom_sz).values
    hi = pt.bottom_sz.values + ZR_HI * (pt.top_sz - pt.bottom_sz).values
    z = pt.plate_z.values
    inside = (np.abs(xb) <= HALF_W) & (z >= lo) & (z <= hi)
    dx_out = np.maximum(np.abs(xb) - HALF_W, 0.0); dz_out = np.maximum(np.maximum(lo - z, z - hi), 0.0)
    d_out = np.hypot(dx_out, dz_out)
    d_in = np.minimum(HALF_W - np.abs(xb), np.minimum(z - lo, hi - z))
    pt["존 안"] = inside
    pt["경계 거리"] = np.where(inside, d_in, d_out)                       # 존 경계까지 실제 거리(ft)
    last = pt.groupby(["game_id", "pa_no"]).pitch_no_in_pa.transform("max").eq(pt.pitch_no_in_pa).values
    bunt = pt.pitch_result.astype(str).str.startswith("번트") | (last & pt.pa_result.fillna("").str.contains("번트").values
                                                               & pt.pitch_result.eq("타격").values)
    pt["번트"] = bunt.values
    pt["count"] = np.where((pt.balls >= 0) & (pt.strikes >= 0), pt.balls * 3 + pt.strikes, -1)
    r = pt.pitch_result.values
    swing = np.isin(r, list(SWING)) & ~pt.번트.values
    take = np.isin(r, list(TAKE))
    base = pt.ok.values & (pt["count"].values >= 0) & pt.batter_code.notna().values
    pt["m_헛스윙률"] = base & swing
    pt["y_헛스윙률"] = (r == "헛스윙").astype(int)
    pt["m_헛스윙률+"] = pt["m_헛스윙률"]
    pt["y_헛스윙률+"] = ((r == "헛스윙") | PP.is_popup(r, pt.pa_result.values)).astype(int)     # 11-16 — 헛스윙 + 빗맞은 타구
    pt["m_존 밖 지켜봄"] = base & ~inside & (swing | take)
    pt["y_존 밖 지켜봄"] = take.astype(int)
    pt["m_존 안 루킹"] = base & inside & (swing | take)
    pt["y_존 안 루킹"] = take.astype(int)
    pt["끝 아님"] = (pt["경계 거리"].values > EDGE)
    return pt


def _keys(pt):
    c = pt["count"].values.astype(np.int64)
    big = BD.NT * BD.NLOC * 9
    return [c, c * BD.NLOC + pt["loc"].values, c * BD.NT * BD.NLOC + pt.tloc.values, c * big + pt.tlm.values]


# ============================================================ 2. 평균 타자 확률(본인 제외)
def _cell_sums(key, who, y):
    """공마다 (칸 결과 합 − 그 타자 몫, 칸 공 − 그 타자 몫)."""
    _, ci = np.unique(key, return_inverse=True)
    Yc = np.bincount(ci, y); Nc = np.bincount(ci)
    pk = ci.astype(np.int64) * (who.max() + 1) + who
    _, pi = np.unique(pk, return_inverse=True)
    Yp = np.bincount(pi, y); Np = np.bincount(pi)
    return Yc[ci] - Yp[pi], Nc[ci] - Np[pi]


def loo_prep(pt, metric):
    """모형 재료 — 그 지표 대상 공(2024 ~ 26)마다 단계별 (칸 결과 − 본인, 칸 공 − 본인)."""
    m = pt[f"m_{metric}"].values
    q = pt[m]
    y = q[f"y_{metric}"].values.astype(float)
    who = pd.factorize(q.batter_code.astype(str))[0].astype(np.int64)
    G = _cell_sums(np.zeros(len(q), np.int64), who, y)
    lv = [_cell_sums(k[m], who, y) for k in _keys(pt)]
    return {"idx": np.where(m)[0], "y": y, "G": G, "lv": lv}


def loo_predict(prep, ks):
    Yg, Ng = prep["G"]
    p = Yg / np.maximum(Ng, 1)
    for (Yc, Nc), k in zip(prep["lv"], ks):
        p = (Yc + k * p) / (Nc + k)
    return np.clip(p, 1e-4, 1 - 1e-4)


def _ll(p, y):
    return float((y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def pick_k(prep, grid=K_GRID, passes=2):
    """단계마다 k — 본인 뺀 예측 로그우도(공당)가 가장 큰 값을 한 단계씩 차례로(두 번 돌림)."""
    ks = [100, 100, 100, 100]
    for _ in range(passes):
        for l in range(len(ks)):
            best = max(grid, key=lambda g: _ll(loo_predict(prep, ks[:l] + [g] + ks[l + 1:]), prep["y"]))
            ks[l] = best
    return ks, _ll(loo_predict(prep, ks), prep["y"])


# ============================================================ 3. 상대 투수 수준 · 무게
def _theta(pit, bat, y, e, k):
    """투수마다 (실제 − 그 타자 몫 + k) ÷ (기대 − 그 타자 몫 + k), 공마다."""
    pi = pd.factorize(pit)[0]; bi = pd.factorize(bat)[0]
    O = np.bincount(pi, y); E = np.bincount(pi, e)
    pk = pi.astype(np.int64) * (bi.max() + 1) + bi
    _, qi = np.unique(pk, return_inverse=True)
    Oq = np.bincount(qi, y); Eq = np.bincount(qi, e)
    return (O[pi] - Oq[qi] + k) / (E[pi] - Eq[qi] + k)


def pitcher_k(q, p, y, half, grid=PK_GRID, opp="pitcher_code"):
    """상대 수준 k — 홀 · 짝 경기 교차검증(한 절반으로 상대 수준, 다른 절반에서 로그우도). opp = 상대 열(타자 보정 = 투수 · 투수 보정 = 타자)."""
    rows = []
    for k in [0.0] + list(grid):
        ll, n = 0.0, 0
        for f in (0, 1):
            tr, te = half != f, half == f
            if k == 0.0:
                th = np.ones(te.sum())
            else:
                pc = q[opp].astype(str).values
                O = pd.Series(y[tr]).groupby(pc[tr]).sum(); E = pd.Series(p[tr]).groupby(pc[tr]).sum()
                s = (O + k) / (E + k)                                          # 한 절반의 투수 수준
                th = s.reindex(pc[te]).fillna(1.0).values
            pp = np.clip(p[te] * th, 1e-4, 1 - 1e-4)
            ll += float((y[te] * np.log(pp) + (1 - y[te]) * np.log(1 - pp)).sum()); n += te.sum()
        rows.append({"k": k, "로그우도(공당)": ll / n})
    R = pd.DataFrame(rows)
    return R, float(R.loc[R["로그우도(공당)"].idxmax(), "k"])


def adjust(pt, metric, season, ks=None, pk=None, w_max=W_MAX, verbose=True):
    """그 시즌 타자마다 기록 · 보정 비율. 반환 (선수 표, 정보 dict)."""
    prep = loo_prep(pt, metric)
    if ks is None:
        ks, ll = pick_k(prep)
    else:
        ll = _ll(loo_predict(prep, ks), prep["y"])
    p_all = loo_predict(prep, ks)
    q = pt.iloc[prep["idx"]].copy()
    q["p"] = p_all
    q = q[(q.season == str(season))]
    if metric not in WHIFF_METRICS:
        q = q[q["끝 아님"]]                                              # 존 끝 반 개 뺌
    y = q[f"y_{metric}"].values.astype(float)
    p = q.p.values
    # 투수 수준은 드문 쪽 결과에 곱함(존 밖 지켜봄은 77 % 라 배율을 곱하면 1 을 넘음 → 따라감(23 %)에 곱하고 되돌림)
    flip = y.mean() > 0.5
    yy, pp = (1 - y, 1 - p) if flip else (y, p)
    if pk is None:
        PK, pk = pitcher_k(q, pp, yy, q.half.values)
    th = _theta(q.pitcher_code.astype(str).values, q.batter_code.astype(str).values, yy, pp, pk) if pk > 0 else np.ones(len(q))
    pe = np.clip(pp * th, 1e-4, 1 - 1e-4)
    if flip:
        pe = 1 - pe
    L = y.mean()
    W = np.column_stack([L / pe, (1 - L) / (1 - pe)])
    Y = np.column_stack([y, 1 - y])
    W = BD.calibrate(W, Y, w_max)
    q["무게"] = np.where(y > 0, W[:, 0], W[:, 1])
    q["보정"] = y * W[:, 0]
    q["보정 반대"] = (1 - y) * W[:, 1]
    g = q.groupby("batter_code")
    P = pd.DataFrame({"공": g.size(), "기록": g[f"y_{metric}"].mean() * 100,
                      "보정": g.보정.sum() / (g.보정.sum() + g["보정 반대"].sum()) * 100})
    P["차이"] = P.보정 - P.기록
    info = {"k": ks, "로그우도": ll, "투수 k": pk, "리그 비율": L * 100, "공": len(q)}
    if verbose:
        print(f"  {metric}: 대상 공 {len(q):,}({season}{', 존 끝 반 개 뺌' if metric not in WHIFF_METRICS else ''}) · 리그 {L * 100:.1f} % · "
              f"평균 타자 모형 k {ks} (본인 뺀 공당 로그우도 {ll:.4f}) · 투수 수준 k {pk:g}")
    return P, info, q


def pitcher_adjust(pt, metric, season, pk=None, w_max=W_MAX, verbose=True):
    """그 시즌 투수마다 기록 · 보정 비율(상대 타자 수준만 — 공 난이도는 그대로). metric = 헛스윙률 · 헛스윙률+. 반환 (투수 표, 정보 dict, 공 표)."""
    m = pt[f"m_{metric}"].values & pt.pitcher_code.notna().values & (pt.season.astype(str).values == str(season))
    q = pt[m].copy()
    y = q[f"y_{metric}"].values.astype(float)
    L = y.mean()
    p = np.full(len(q), L)
    if pk is None:
        PK, pk = pitcher_k(q, p, y, q.half.values, opp="batter_code")
    th = _theta(q.batter_code.astype(str).values, q.pitcher_code.astype(str).values, y, p, pk) if pk > 0 else np.ones(len(q))
    pe = np.clip(p * th, 1e-4, 1 - 1e-4)
    W = np.column_stack([L / pe, (1 - L) / (1 - pe)])
    Y = np.column_stack([y, 1 - y])
    W = BD.calibrate(W, Y, w_max)
    q["무게"] = np.where(y > 0, W[:, 0], W[:, 1])
    q["보정"] = y * W[:, 0]
    q["보정 반대"] = (1 - y) * W[:, 1]
    g = q.groupby("pitcher_code")
    P = pd.DataFrame({"공": g.size(), "기록": g[f"y_{metric}"].mean() * 100,
                      "보정": g.보정.sum() / (g.보정.sum() + g["보정 반대"].sum()) * 100})
    P["차이"] = P.보정 - P.기록
    info = {"타자 수준 k": pk, "리그 비율": L * 100, "공": len(q)}
    if verbose:
        print(f"  투수 {metric}: 대상 공 {len(q):,}({season}) · 리그 {L * 100:.1f} % · 상대 타자 수준 k {pk:g}")
    return P, info, q


def whiff_tables(d, season, verbose=True):
    """9번 13부 — 헛스윙률 · 헛스윙률+ 를 타자(공 난이도 본인 제외 × 상대 투수)와 투수(상대 타자만)로. 반환 (타자 표, 투수 표, 정보)."""
    pt = pitch_table(d)
    bt, pt_, info = [], [], {}
    for mtr in WHIFF_METRICS:
        B, ib, _ = adjust(pt, mtr, season, verbose=verbose)
        Q, ip, _ = pitcher_adjust(pt, mtr, season, verbose=verbose)
        B.columns = pd.MultiIndex.from_product([[mtr], B.columns])
        Q.columns = pd.MultiIndex.from_product([[mtr], Q.columns])
        bt.append(B); pt_.append(Q); info[mtr] = {"타자": ib, "투수": ip}
    return pd.concat(bt, axis=1), pd.concat(pt_, axis=1), info


def record_rates(d, season):
    """9번 3부 — 기록 그대로의 스윙 · 헛스윙 · 빗맞은 타구 · 헛스윙률 · 헛스윙률+ (번트 뺌, 위치 · 궤적 결측도 넣음). 반환 (타자 표, 투수 표)."""
    x = d[d.season.astype(str) == str(season)]
    x = x.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    r = x.pitch_result.astype(str).values
    last = ~x.duplicated(["game_id", "pa_no"], keep="last").values
    bunt = pd.Series(r).str.startswith("번트").values | (last & x.pa_result.fillna("").str.contains("번트").values & (r == "타격"))
    sw = np.isin(r, list(SWING)) & ~bunt
    wh = (r == "헛스윙")
    pop = PP.is_popup(r, x.pa_result.values)
    z = pd.DataFrame({"b": x.batter_code.values, "p": x.pitcher_code.values, "스윙": sw, "헛스윙": wh & sw, "빗맞은 타구": pop & sw})
    out = []
    for c in ("b", "p"):
        g = z[z.스윙].groupby(c)[["스윙", "헛스윙", "빗맞은 타구"]].sum().astype(int)
        g["헛스윙률"] = g.헛스윙 / g.스윙 * 100
        g["헛스윙률+"] = (g.헛스윙 + g["빗맞은 타구"]) / g.스윙 * 100
        g.index.name = "batter_code" if c == "b" else "pitcher_code"
        out.append(g)
    return out[0], out[1]


def all_metrics(d, season, verbose=True):
    """세 지표 → 타자마다 한 줄(공 · 기록 · 보정 · 차이 × 3) + 정보."""
    pt = pitch_table(d)
    out, infos, qs = [], {}, {}
    for mtr in METRICS:
        P, info, q = adjust(pt, mtr, season, verbose=verbose)
        P.columns = pd.MultiIndex.from_product([[mtr], P.columns])
        out.append(P); infos[mtr] = info; qs[mtr] = q
    T = pd.concat(out, axis=1)
    return T, infos, qs


def odd_even(qs, mins):
    """홀 · 짝 경기 안정성 — 두 절반 각각 보정 비율, 선수 상관(지표마다 최소 공 수 이상)."""
    rows = []
    for mtr, q in qs.items():
        r = {}
        for f in (0, 1):
            x = q[q.half == f]
            g = x.groupby("batter_code")
            r[f] = pd.DataFrame({"n": g.size(), "기록": g[f"y_{mtr}"].mean(),
                                 "보정": g.보정.sum() / (g.보정.sum() + g["보정 반대"].sum())})
        j = r[0].join(r[1], lsuffix="0", rsuffix="1", how="inner")
        j = j[(j.n0 >= mins[mtr] / 2) & (j.n1 >= mins[mtr] / 2)]
        rows.append({"지표": mtr, "선수": len(j), "기록 상관": j.기록0.corr(j.기록1), "보정 상관": j.보정0.corr(j.보정1)})
    return pd.DataFrame(rows)

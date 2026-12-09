"""
선발 투구 수와 직구 구속 — 구속이 떨어지면 삼진이 준다 (2026-11-15 사용자: "확실하게 차이 나는 것만")
====================================================================================================
무엇을 보나
  ① 선발의 직구 구속이 투구 수에 따라 얼마나 떨어지나(그 경기 첫 15구 대비) — 투수마다 다르고, 그 차이가 이어지는 특성인가.
  ② 구속이 떨어지면 결과가 달라지나 — **확실히 달라지는 것만** 표에 넣음(|z| ≥ `Z_CLEAR`). 달라지지 않는 것(피안타율 · 장타)은 한 줄로만.
  ③ 공 하나 단위 — 같은 투수 · 시즌 · 던지기 전 볼카운트에서 직구가 빠를수록 헛스윙이 느나(①②가 구속 자체 때문인지 확인).

재는 법
  구간 = 투구 수 15구씩(1~15 … 76~90 · 91+). 구속 차 = 그 구간 직구 평균 − 그 경기 첫 15구 직구 평균(두 구간 모두 직구 3개 이상).
     → 구장 · 날씨 · 그날 컨디션은 같은 경기 안의 차이라 빠짐.
  효과(②) = 같은 투수 · 시즌 · 구간 안에서(그 묶음 평균을 뺌) 타석 결과 ~ 구속 차, 타자의 시즌 삼진율 · 점수 차를 같이 넣음. ± = 경기 묶음 1 SE.
     `같은 경기 안` = 경기 고정 + 구간 고정(그날 컨디션까지 뺌).
  투수 기울기(①) = 경기 안에서 직구 구속 ~ 투구 수(15구당 km/h), ± = 경기 묶음 1 SE. 확실히 떨어짐 = z ≤ −`Z_CLEAR`.
  헛스윙(③) = 직구에 스윙한 공 가운데 헛스윙. 볼카운트는 그 공을 던지기 전 값(자료의 볼 · 스트라이크는 던진 뒤 값이라 한 공 앞에서 가져옴).
     헛스윙+(11-16) = 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`) — 같은 계산을 옆에 같이('전체+' · '선발+' · '구원+' · '평균 헛스윙+%').

통계적으로 짚을 점
  - 실험이 아니라 기록 — 구속이 떨어지는 구간에는 변화구도 같이 무뎌질 수 있어 타석 단위 효과가 전부 직구 구속 몫은 아님. ③(직구 한 공)이 구속 자체에 가장 가까움.
  - 투수가 수십 명이라 z 기준을 3 으로 둠(2 로 두면 우연히 넘는 투수가 섞임).
  - '삼진율 변화(추정)' = 그 투수의 61구 이후 구속 차 × 리그 효과 — 그 투수에게서 직접 잰 값이 아님(투수 한 명의 삼진 변화는 표본이 작아 못 잼).
"""

import numpy as np
import pandas as pd

import _1_namecheck as _nc
from _1_outcomes import outcome_of
import _2_popup as PP

BIN = 15
LAB = ["1~15", "16~30", "31~45", "46~60", "61~75", "76~90", "91+"]
Z_CLEAR = 3.0
MIN_FB = 3
OUTCOMES = [("삼진", ("K",)), ("볼넷 · 사구", ("BB", "HBP")), ("뜬공 아웃", ("FO", "FOi")), ("땅볼 아웃", ("GO",)),
            ("단타", ("1B", "1Bi")), ("장타(2루타 이상)", ("2B", "3B", "HR")), ("안타(전부)", ("1B", "1Bi", "2B", "3B", "HR"))]


def build(d, verbose=True):
    """투구 표(정규시즌) → dict: "직구"(선발 직구 한 공) · "구간"(경기 × 투수 × 구간 구속 차) · "타석"(선발 타석 + 그 구간 구속 차)."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    d = d.assign(pcode=_nc.code_str(d["pitcher_code"]).values, season=d["season"].astype(str).str[:4])
    st = d[d["pitcher_role"] == "선발"]
    fb = st[(st["pitch_type"] == "직구") & (st["speed_kmh"] > 120)][["game_id", "season", "pcode", "pitcher_name", "field_team", "pitcher_pitch_no", "speed_kmh"]].copy()
    fb["bin"] = np.minimum((fb["pitcher_pitch_no"] - 1) // BIN, len(LAB) - 1).astype(int)
    fb["gid"] = fb["game_id"].astype(str) + "_" + fb["pcode"]
    f0 = fb[fb["bin"] == 0].groupby("gid")["speed_kmh"].agg(f0="mean", n0="size")
    b = fb.groupby(["gid", "bin"])["speed_kmh"].agg(v="mean", n="size").reset_index().join(f0, on="gid")
    b = b[(b["n"] >= MIN_FB) & (b["n0"] >= MIN_FB)]
    b["구속 차"] = b["v"] - b["f0"]
    fb = fb.join(f0, on="gid")
    fb["d0"] = fb["speed_kmh"] - fb["f0"]
    end = st[st["pa_result"].fillna("") != ""]
    q = end[["game_id", "season", "pa_no", "pcode", "batter_code", "pitcher_pitch_no", "half", "home_score", "away_score", "pa_result"]].copy()
    q["oc"] = [outcome_of(t, full=True) for t in q["pa_result"]]
    q = q[q["oc"].notna()]
    q["bin"] = np.minimum((q["pitcher_pitch_no"] - 1) // BIN, len(LAB) - 1).astype(int)
    q["gid"] = q["game_id"].astype(str) + "_" + q["pcode"]
    q = q.merge(b[["gid", "bin", "구속 차"]], on=["gid", "bin"])
    q = q[q["bin"] >= 1]
    q["점수 차"] = np.where(q["half"].astype(str) == "B", q["away_score"] - q["home_score"], q["home_score"] - q["away_score"]).clip(-5, 5)
    allk = d[d["pa_result"].fillna("") != ""].assign(k=lambda x: x["pa_result"].str.contains("삼진").astype(float)).groupby(["season", "batter_code"])["k"].agg(["sum", "size"])
    q = q.join(allk, on=["season", "batter_code"])
    q["k"] = (q["oc"] == "K").astype(float)
    q["타자 삼진율"] = (q["sum"] - q["k"]) / (q["size"] - 1).clip(lower=1)
    q["psb"] = q["season"] + "_" + q["pcode"] + "_" + q["bin"].astype(str)
    if verbose:
        print(f"선발 직구 {len(fb):,}구 · 등판 {fb['gid'].nunique():,} · 구속 차를 붙인 타석(16구 이후) {len(q):,}")
    return {"직구": fb, "구간": b, "타석": q.drop(columns=["sum", "size", "k"])}


def _fe(D, y, x, keys, ctrl=()):
    D = D.dropna(subset=[y, x] + list(ctrl))
    cols = [y, x] + list(ctrl)
    V = D[cols].astype(float).copy()
    for k in keys:
        V = V - V.groupby(D[k].values).transform("mean")
    X, Y = V[[x] + list(ctrl)].to_numpy(), V[y].to_numpy()
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    r = Y - X @ beta
    xr = V[x].to_numpy()
    if ctrl:
        Z = V[list(ctrl)].to_numpy()
        xr = xr - Z @ np.linalg.lstsq(Z, xr, rcond=None)[0]
    s = pd.Series(xr * r).groupby(D["gid"].values).sum()
    return float(beta[0]), float(np.sqrt((s ** 2).sum()) / (xr ** 2).sum()), len(D)


def effects(B, within_game=False):
    """구속이 1 km/h **떨어질 때** 타석 결과 변화(%p) — 결과마다 한 줄. '확실' = |z| ≥ Z_CLEAR."""
    q = B["타석"].copy()
    q["_bin"] = q["bin"].astype(str)
    keys = ["gid", "_bin"] if within_game else ["psb"]
    rows = []
    for nm, ocs in OUTCOMES:
        q["_y"] = q["oc"].isin(ocs).astype(float)
        b, se, n = _fe(q, "_y", "구속 차", keys, ("타자 삼진율", "점수 차"))
        rows.append({"결과": nm, "평균(%)": q["_y"].mean() * 100, "1 km/h 떨어질 때(%p)": -b * 100, "±": se * 100, "z": -b / se, "확실": abs(b / se) >= Z_CLEAR})
    t = pd.DataFrame(rows)
    t.attrs["타석"] = len(q)
    return t


def by_season(B):
    q = B["타석"].assign(_y=lambda x: (x["oc"] == "K").astype(float))
    rows = []
    for s, x in q.groupby("season"):
        b, se, n = _fe(x, "_y", "구속 차", ["psb"], ("타자 삼진율", "점수 차"))
        rows.append({"시즌": s, "타석": n, "삼진율 변화(%p)": -b * 100, "±": se * 100, "z": -b / se})
    return pd.DataFrame(rows)


def shuffle_test(B, n=1000, seed=7):
    """경기끼리 구속 차를 섞어도(같은 투수 · 시즌 · 구간 안에서) 이만한 값이 나오나 — (실제, 섞은 값의 가장 큰 절댓값, 실제 이상인 횟수)."""
    q = B["타석"].assign(_y=lambda x: (x["oc"] == "K").astype(float))
    for c in ("_y", "구속 차"):
        q[c] = q[c] - q.groupby("psb")[c].transform("mean")
    g = q.groupby(["psb", "gid"]).agg(sk=("_y", "sum"), n=("_y", "size"), dv=("구속 차", "first")).reset_index()
    obs = (g["sk"] * g["dv"]).sum() / (g["n"] * g["dv"] ** 2).sum()
    rng = np.random.default_rng(seed)
    idx = [ix for ix in g.groupby("psb").indices.values() if len(ix) > 1]
    sk, nn, dv0 = g["sk"].to_numpy(), g["n"].to_numpy(), g["dv"].to_numpy()
    vals = []
    for _ in range(n):
        dv = dv0.copy()
        for ix in idx:
            dv[ix] = dv[rng.permutation(ix)]
        vals.append((sk * dv).sum() / (nn * dv * dv).sum())
    vals = np.abs(np.array(vals))
    return -obs * 100, vals.max() * 100, int((vals >= abs(obs)).sum())


def league_curve(B):
    """리그 — 구간마다 직구 구속 차(첫 15구 대비) · 시즌별."""
    fb = B["직구"].dropna(subset=["d0"])
    t = fb.groupby(["season", "bin"])["d0"].mean().unstack()
    t.loc["전체"] = fb.groupby("bin")["d0"].mean()
    t.columns = [LAB[i] for i in t.columns]
    return t.drop(columns=LAB[0])


def pitchers(B, min_games=10, min_fb=400):
    """투수 × 시즌 — 15구당 기울기(km/h) ± · z · 구간별 구속 차 · 처음 1 km/h 넘게 떨어지는 구간 · 61구 이후 구속 차."""
    fb = B["직구"]
    rows = []
    for (s, pc), x in fb.groupby(["season", "pcode"]):
        if x["gid"].nunique() < min_games or len(x) < min_fb:
            continue
        n = x["pitcher_pitch_no"] - x.groupby("gid")["pitcher_pitch_no"].transform("mean")
        y = x["speed_kmh"] - x.groupby("gid")["speed_kmh"].transform("mean")
        sl = (n * y).sum() / (n * n).sum()
        g = (n * (y - sl * n)).groupby(x["gid"]).sum()
        se = np.sqrt((g ** 2).sum()) / (n * n).sum()
        xx = x.dropna(subset=["d0"])
        bm, bn = xx.groupby("bin")["d0"].mean(), xx.groupby("bin").size()
        late = xx[xx["bin"] >= 4]
        r = {"season": s, "pcode": pc, "투수": x["pitcher_name"].iloc[-1], "팀": x["field_team"].iloc[-1], "선발": x["gid"].nunique(), "직구": len(x),
             "평균 구속": x["speed_kmh"].mean(), "15구당": sl * BIN, "±": se * BIN, "z": sl / se if se > 0 else np.nan}
        for i in range(1, len(LAB)):
            r[LAB[i]] = bm.get(i, np.nan) if bn.get(i, 0) >= 30 else np.nan
        r["−1 km/h 넘는 구간"] = next((LAB[i] for i in range(1, len(LAB)) if bn.get(i, 0) >= 30 and bm.get(i, 0) <= -1.0), "")
        r["61구 이후 구속 차"] = late["d0"].mean() if len(late) >= 30 else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    t["확실"] = np.where(t["z"] <= -Z_CLEAR, "떨어짐", np.where(t["z"] >= Z_CLEAR, "오름", ""))
    return t


def persistence(B, min_games=10, min_fb=400):
    """기울기가 그 투수의 특성인가 — 같은 시즌 홀 · 짝 경기 상관, 다음 시즌 상관."""
    fb = B["직구"]
    fb = fb.assign(odd=fb.groupby(["season", "pcode"])["gid"].transform(lambda g: pd.factorize(g)[0] % 2))

    def sl(x):
        n = x["pitcher_pitch_no"] - x.groupby("gid")["pitcher_pitch_no"].transform("mean")
        y = x["speed_kmh"] - x.groupby("gid")["speed_kmh"].transform("mean")
        return (n * y).sum() / (n * n).sum() * BIN

    ok = fb.groupby(["season", "pcode"]).agg(g=("gid", "nunique"), n=("gid", "size"))
    ok = set(ok[(ok["g"] >= min_games) & (ok["n"] >= min_fb)].index)
    rows = []
    for (s, pc), x in fb.groupby(["season", "pcode"]):
        if (s, pc) in ok:
            rows.append({"season": s, "pcode": pc, "전체": sl(x), "홀": sl(x[x["odd"] == 1]), "짝": sl(x[x["odd"] == 0])})
    t = pd.DataFrame(rows)
    t["nx"] = (t["season"].astype(int) + 1).astype(str)
    z = t.merge(t, left_on=["pcode", "nx"], right_on=["pcode", "season"], suffixes=("", "_n"))
    return {"절반 상관": float(t["홀"].corr(t["짝"])), "투수-시즌": len(t), "다음 시즌 상관": float(z["전체"].corr(z["전체_n"])) if len(z) > 2 else np.nan, "쌍": len(z)}


def whiff(d):
    """공 하나 단위 — 직구에 스윙했을 때 헛스윙 ~ 구속(같은 투수 · 시즌 · 던지기 전 볼카운트 안). 반환 (요약 dict, 구속 묶음 표)."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = d.groupby(["game_id", "pa_no"])
    b0, s0 = g["balls"].shift(1).fillna(0), g["strikes"].shift(1).fillna(0)
    p = d.assign(b0=b0, s0=s0)
    p = p[(p["pitch_type"] == "직구") & (p["speed_kmh"] > 120) & (p["s0"] < 3) & (p["b0"] < 4) & p["pitch_result"].isin(["헛스윙", "파울", "타격"])].copy()
    p["pcode"] = _nc.code_str(p["pitcher_code"]).values
    p["season"] = p["season"].astype(str).str[:4]
    p["gid"] = p["game_id"].astype(str) + "_" + p["pcode"]
    p["wh"] = (p["pitch_result"] == "헛스윙").astype(float)
    p["whp"] = ((p["wh"] > 0) | PP.popup(p)).astype(float)                       # 11-16 — 헛스윙+
    p["k"] = p["season"] + "_" + p["pcode"] + "_" + p["b0"].astype(int).astype(str) + p["s0"].astype(int).astype(str)
    out = {"스윙": len(p), "평균 헛스윙%": p["wh"].mean() * 100, "평균 헛스윙+%": p["whp"].mean() * 100}
    for nm, x in (("전체", p), ("선발", p[p["pitcher_role"] == "선발"]), ("구원", p[p["pitcher_role"] != "선발"])):
        b, se, n = _fe(x, "wh", "speed_kmh", ["k"])
        out[nm] = (b * 100, se * 100, b / se)
        b, se, n = _fe(x, "whp", "speed_kmh", ["k"])
        out[nm + "+"] = (b * 100, se * 100, b / se)
    p["dw"] = p["wh"] - p.groupby("k")["wh"].transform("mean")
    p["dx"] = p["speed_kmh"] - p.groupby("k")["speed_kmh"].transform("mean")
    cut = pd.cut(p["dx"], [-99, -3, -2, -1, 0, 1, 2, 3, 99], labels=["−3 아래", "−3 ~ −2", "−2 ~ −1", "−1 ~ 0", "0 ~ 1", "1 ~ 2", "2 ~ 3", "3 위"])
    p["dwp"] = p["whp"] - p.groupby("k")["whp"].transform("mean")
    tp = p.groupby(cut, observed=True)["dwp"].mean()
    t = p.groupby(cut, observed=True)["dw"].agg(["mean", "size"])
    t = pd.DataFrame({"헛스윙률 차(%p)": t["mean"] * 100, "헛스윙률+ 차(%p)": tp * 100, "스윙": t["size"]}).T
    t.columns.name = "자기 평균 대비 구속(km/h)"
    return out, t

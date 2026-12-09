"""
중요도(레버리지)별 성적 (2026-11-15 사용자)
====================================================================================================
무엇을 묻나 — 승부에 크게 걸린 타석(중요도 높음)에서 타자 · 투수 성적이 평소와 다른가.

중요도 = 그 상황(이닝 · 초/말 · 아웃 · 주자 · 점수 차)에서 타석 하나가 승리 확률을 움직이는 크기의 평균 ÷ 전체 평균.
  승리 확률 · WPA 는 `_3_wpa` 실측 표 그대로. 칸 = `_3_wpa.FALLBACK` 과 같은 단계(표본 30 미만이면 굵은 칸으로).
  1 = 보통, 2 = 평균 타석의 두 배만큼 승부가 걸림.
묶음(`TIERS`) — 낮음 < 0.85 ≤ 보통 < 2.0 ≤ 높음 (널리 쓰는 구분).

표
  `batters` / `pitchers`  선수 × 시즌 — 묶음마다 타석 · 타율 · 출루율 · 장타율 · OPS, 높음 − 그 밖 OPS, 그 차의 ±(1 SE, 이항 근사)
  `persistence`           그 차가 실력인지 — 홀 · 짝 경기 절반끼리, 그리고 다음 시즌과의 상관

통계적으로 짚을 점
  - 무승부 경기는 승리 확률 표에서 빠지므로(`_3_wpa`) 그 경기 타석은 여기에도 없습니다.
  - 중요도 높은 타석은 한 선수에 한 시즌 수십 번이라 OPS 차의 ± 가 0.1 을 넘는 것이 보통 — 차이가 ± 의 2배 안이면 우연과 구분 안 됨.
  - 중요도 높은 타석은 주자가 있는 상황이 많아 리그 OPS 자체가 다릅니다(5시즌 실측: 높음이 0.04 ~ 0.07 높음 — 고의4구 · 희생플라이 · 전진 수비)
    → 선수 차이는 리그의 묶음 간 차를 뺀 값(`리그 대비`)으로 봅니다.
  - ± 는 타석을 독립으로 본 근사라 조금 작게 나옵니다(2026 타자 80명 중 15 % 가 ± 의 2배 밖 — 우연이면 5 %).
"""

import numpy as np
import pandas as pd

import _3_kbo_offense as K
import _3_wpa as W
import _1_namecheck as _nc

TIERS = [(-1, 0.85, "낮음"), (0.85, 2.0, "보통"), (2.0, 1e9, "높음")]
MIN_N = 30
REN = {"inn": "inn", "ing": "ing", "half": "half_b", "outs": "outs", "bases": "bases", "diff": "diff_c"}


def leverage(res):
    """타석별 WPA 표(`_3_wpa.wpa`) → 중요도 열을 붙임."""
    r = res.dropna(subset=["WPA"]).copy()
    r["_a"] = r["WPA"].abs()
    base = r["_a"].mean()
    li = pd.Series(np.nan, index=r.index)
    for lvl, keys in enumerate(W.FALLBACK):
        cols = [REN[k] for k in keys]
        g = r.groupby(cols)["_a"].agg(["mean", "size"])
        g = g[g["size"] >= (MIN_N if lvl < len(W.FALLBACK) - 1 else 1)]
        todo = li.isna()
        if not todo.any():
            break
        sub = r.loc[todo, cols]
        idx = pd.MultiIndex.from_frame(sub) if len(cols) > 1 else pd.Index(sub[cols[0]])
        li.loc[todo] = g["mean"].reindex(idx).values
    r["중요도"] = li / base
    r["묶음"] = ""
    for lo, hi, nm in TIERS:
        r.loc[(r["중요도"] >= lo) & (r["중요도"] < hi), "묶음"] = nm
    return r.drop(columns="_a")


def table(d, season=None, verbose=True):
    """투구 표 → 타석마다 중요도 · 결과(타수 · 안타 · 루타 · 4사구 · 희생플라이) · 투수 코드."""
    pa = W.pa_states(d, season=season, verbose=False)
    res = leverage(W.wpa(pa, W.build_wp(pa, verbose=False), verbose=False))
    p = d if season is None else d[d.season.astype(int).astype(str).isin([str(s) for s in ([season] if isinstance(season, (str, int)) else season)])]
    t = K.pa_table(p.copy(), verbose=False)
    t = t[["game_id", "pa_no", "season", "evt", "is_ab", "is_hit", "tb", "pitcher_name", "field_team", "bat_team", "batter_name", "batter_code"]].copy()
    last = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).groupby(["game_id", "pa_no"])["pitcher_code"].last().rename("pitcher_code").reset_index()
    t = t.merge(last, on=["game_id", "pa_no"], how="left")
    t["pitcher_code"] = _nc.code_str(t["pitcher_code"]).values
    t["batter_code"] = _nc.code_str(t["batter_code"]).values
    t["bb"] = t.evt.isin(["BB", "IBB", "HBP"]).astype(int)
    t["sf"] = (t.evt == "SF").astype(int)
    out = t.merge(res[["game_id", "pa_no", "중요도", "묶음", "WPA", "inn", "outs", "bases", "diff"]], on=["game_id", "pa_no"], how="inner")
    if verbose:
        print(f"타석 {len(out):,} — " + " · ".join(f"{k} {v:,}({v / len(out) * 100:.1f}%)" for k, v in out["묶음"].value_counts().reindex([x[2] for x in TIERS]).items()))
    return out


def _line(x):
    ab, h, tb, bb, sf = x.is_ab.sum(), x.is_hit.sum(), x.tb.sum(), x.bb.sum(), x.sf.sum()
    obp = (h + bb) / (ab + bb + sf) if ab + bb + sf else np.nan
    slg = tb / ab if ab else np.nan
    return pd.Series({"타석": len(x), "타율": h / ab if ab else np.nan, "출루율": obp, "장타율": slg, "OPS": obp + slg})


def league(T):
    """리그 — 시즌 × 묶음."""
    return T.groupby(["season", "묶음"]).apply(_line).reset_index()


def _ops_se(x):
    """OPS 의 ±(1 SE) — 출루 · 루타를 타석마다 독립으로 본 근사."""
    n = len(x)
    if n < 2:
        return np.nan
    on = (x.is_hit + x.bb).clip(upper=1).values
    ab = x.is_ab.sum()
    v1 = on.var(ddof=1) / n
    v2 = x.loc[x.is_ab == 1, "tb"].var(ddof=1) / ab if ab > 1 else 0
    return float(np.sqrt(v1 + (v2 if v2 == v2 else 0)))


def players(T, who="batter", min_pa=100, min_high=20):
    """선수 × 시즌 — 묶음별 OPS 와 높음 − 그 밖. who = 'batter' | 'pitcher'(피OPS — 낮을수록 좋음)."""
    code, name, team = (("batter_code", "batter_name", "bat_team") if who == "batter" else ("pitcher_code", "pitcher_name", "field_team"))
    lg = {(s, hi): _line(x)["OPS"] for (s, hi), x in T.assign(_hi=T["묶음"] == "높음").groupby(["season", "_hi"])}
    rows = []
    for (s, c), x in T.groupby(["season", code]):
        if len(x) < min_pa:
            continue
        hi, lo = x[x["묶음"] == "높음"], x[x["묶음"] != "높음"]
        r = {"season": s, "code": c, "선수": x[name].iloc[-1], "팀": x[team].iloc[-1], "타석": len(x), "OPS": _line(x)["OPS"]}
        for nm in ("낮음", "보통", "높음"):
            y = x[x["묶음"] == nm]
            r[nm + " 타석"] = len(y)
            r[nm + " OPS"] = _line(y)["OPS"] if len(y) else np.nan
        if len(hi) >= min_high and len(lo):
            dv = _line(hi)["OPS"] - _line(lo)["OPS"]
            r["높음 − 그 밖"] = dv
            r["리그 대비"] = dv - (lg.get((s, True), np.nan) - lg.get((s, False), np.nan))
            r["±"] = np.sqrt(_ops_se(hi) ** 2 + _ops_se(lo) ** 2)
            r["WPA"] = x["WPA"].sum() * (1 if who == "batter" else -1)
        rows.append(r)
    return pd.DataFrame(rows)


def persistence(T, who="batter", min_high=20):
    """'높음 − 그 밖' 이 이어지나 — ① 같은 시즌 홀 · 짝 경기 절반 ② 다음 시즌. 반환 dict."""
    code = "batter_code" if who == "batter" else "pitcher_code"
    T = T.assign(_odd=pd.factorize(T["game_id"])[0] % 2)

    def gap(x):
        hi, lo = x[x["묶음"] == "높음"], x[x["묶음"] != "높음"]
        return _line(hi)["OPS"] - _line(lo)["OPS"] if len(hi) >= min_high and len(lo) >= min_high else np.nan

    h = T.groupby(["season", code, "_odd"]).apply(gap).unstack("_odd").dropna()
    y = T.groupby(["season", code]).apply(gap).dropna().rename("gap").reset_index()
    y["nx"] = (y["season"].astype(int) + 1).astype(str)
    z = y.merge(y, left_on=[code, "nx"], right_on=[code, "season"], suffixes=("", "_다음"))
    ov = T.groupby(["season", code]).apply(lambda x: _line(x)["OPS"] if len(x) >= 200 else np.nan).dropna().rename("ops").reset_index()
    ov["nx"] = (ov["season"].astype(int) + 1).astype(str)
    oz = ov.merge(ov, left_on=[code, "nx"], right_on=[code, "season"], suffixes=("", "_다음"))
    return {"절반 상관": float(h[0].corr(h[1])) if len(h) > 2 else np.nan, "절반 쌍": len(h),
            "다음 시즌 상관": float(z["gap"].corr(z["gap_다음"])) if len(z) > 2 else np.nan, "다음 시즌 쌍": len(z),
            "(참고) OPS 자체의 다음 시즌 상관": float(oz["ops"].corr(oz["ops_다음"])) if len(oz) > 2 else np.nan, "(참고) 쌍": len(oz)}

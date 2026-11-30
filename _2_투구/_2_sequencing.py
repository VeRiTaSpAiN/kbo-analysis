"""
볼배합 · 삼진 구종 (Pitch Sequencing)
====================================
투수가 어떤 순서로 무엇을 던지는지, 그 안에 규칙이 있는지 찾습니다.

    import _2_sequencing as SQ
    SQ.report(d, season="2026", team="LG")

⚠️ 볼카운트 보정 — 반드시 읽으세요
---------------------------------
수집 데이터의 balls / strikes 는 **그 공을 던진 뒤**의 값입니다.
확인 근거(2026):

    '0-0' 이 4,973건뿐   타석은 48,730개이므로 투구 전 값이라면
                        모든 타석의 초구가 여기 들어와야 합니다.
                        실제로는 '초구를 쳐서 카운트가 그대로 끝난 타석'입니다.
    '0-3' 이 2,008건     투구 전 값이라면 3스트라이크는 존재할 수 없습니다.
    '0-0' 의 SwStr 0%    헛스윙했다면 0-1 이 되므로 당연합니다.

그래서 타석 안에서 한 칸 밀어 투구 전 카운트를 복원합니다. 1구째는 항상
0-0 이므로 shift 결과가 비면 0-0 으로 채웁니다.

볼배합을 카운트로 나누는 분석에서 이 보정을 빼면 한 칸씩 밀린 표를 읽게
됩니다 — '0-1 에 무엇을 던지나'가 실제로는 '0-0 에 던져 스트라이크가 된 공'이
됩니다.

무엇을 보는가
------------
결정구      2스트라이크에서 삼진을 잡은 구종. 투수의 주무기.
승부구 효율  2스트라이크에서 그 구종을 던졌을 때 삼진으로 끝난 비율.
전이        직전 구종 -> 다음 구종. 볼배합의 뼈대.
예측가능성   카운트와 직전 구종을 알면 다음 공을 얼마나 맞힐 수 있나.
            읽히는 투수는 타자에게 불리합니다.
규칙        리그 평균 대비 특정 상황에서 한 구종에 쏠리는 조합을 자동 추출.

헛스윙+ (11-16 사용자) — 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`). 헛스윙% 옆에 헛스윙+% 를 같이 둡니다
(삼진 결정구의 '헛스윙삼진%' 는 삼진 중 헛스윙이라 빗맞은 타구와 상관없어 그대로).
"""

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _digits
import _2_popup as PP

BUNT = ("번트파울", "번트헛스윙")
WHIFF = ("헛스윙",)
SWING = ("타격", "파울", "헛스윙")


def prep(d, season=None, min_type_n=200, verbose=True):
    """투구 df -> 볼배합 분석용. 투구 전 카운트와 직전 구종을 붙입니다."""
    p = d
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(x) for x in s])]
    p = p.copy()
    # 투수·타자 신원은 코드로 — 이름 열을 표시이름(동명이인만 코드 뒷자리)으로 바꿔
    # 이름 기준 집계가 코드 기준이 되게 합니다. transition(pitcher=)·
    # by_count 에 동명이인을 넘길 때는 '이승현(0146)' 처럼 뒷자리를 붙입니다.
    p = _nc.attach(p, ("batter", "pitcher"))
    for w in ("batter", "pitcher"):
        if f"{w}_label" in p.columns:
            p[f"{w}_name"] = p[f"{w}_label"]

    for c in ("pa_no", "pitch_no_in_pa", "balls", "strikes"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["pa_no", "pitch_no_in_pa"])
    p["pitch_type"] = p.pitch_type.fillna("").astype(str).str.strip()

    # ── 투구 전 카운트 · 직전 구종 — 번트 · 구종 없는 공을 빼기 **전**의 모든 공 순서로(10-09 고침, 43 · 27번).
    #    예전에는 뺀 뒤에 밀어서, 빠진 공 다음 공의 카운트와 직전 구종이 한 칸 어긋났습니다.
    from _2_edge_zone import pre_count
    p["b_pre"], p["s_pre"] = pre_count(p)
    p = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    _g0 = p.groupby(["game_id", "pa_no"], sort=False)
    _prev = _g0.pitch_type.shift(1)
    _prev_bunt = _g0.pitch_result.shift(1).isin(BUNT)
    p["prev_type"] = np.where(_prev.isna(), "(초구)",
                              np.where((_prev.fillna("") == "") | _prev_bunt, "(모름)", _prev.fillna("")))

    p = p[~p.pitch_result.isin(BUNT)]
    p = p[p.pitch_type != ""]

    # 구종 표기가 드물게 섞여 들어오면 전이행렬이 지저분해집니다.
    vc = p.pitch_type.value_counts()
    keep = set(vc[vc >= min_type_n].index)
    dropped = vc[vc < min_type_n]
    p = p[p.pitch_type.isin(keep)]

    p = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = p.groupby(["game_id", "pa_no"], sort=False)

    p["count"] = p.b_pre.astype(int).astype(str) + "-" + p.s_pre.astype(int).astype(str)
    # 직전 공이 드문 구종(위에서 뺌)이면 그 이름 그대로 남지만 전이 표에서는 '(모름)' 으로 묶습니다
    p.loc[~p.prev_type.isin(list(keep) + ["(초구)"]), "prev_type"] = "(모름)"
    p["same_as_prev"] = (p.prev_type == p.pitch_type)

    # ── 타석 결과를 그 타석 모든 행에 퍼뜨림 (결정구 판정용)
    res = g.pa_result.transform("last").fillna("")
    p["pa_result_full"] = res.values
    p["is_last"] = (p.pitch_no_in_pa == g.pitch_no_in_pa.transform("max")).values
    p["k_pa"] = res.str.contains("삼진|낫 아웃|낫아웃", na=False).values
    p["putaway"] = p.k_pa & p.is_last            # 삼진 결정구

    p["whiff"] = p.pitch_result.isin(WHIFF).values
    p["whiff_p"] = p.whiff.values | PP.popup(p)          # 11-16 — 헛스윙+ (헛스윙 + 빗맞은 타구)
    p["swing"] = p.pitch_result.isin(SWING).values
    p["two_strike"] = (p.s_pre == 2).values

    if verbose:
        print(f"투구 {len(p):,}  타석 {g.ngroups:,}  구종 {len(keep)}종")
        if len(dropped):
            print(f"  표본 {min_type_n} 미만으로 제외: "
                  f"{dict(dropped.head(6))}")
        chk = p[p.pitch_no_in_pa == 1]["count"].value_counts()
        print(f"  카운트 보정 검증 — 1구째가 전부 0-0 인가: "
              f"{dict(chk.head(3))}")
        print(f"  삼진 결정구 {int(p.putaway.sum()):,}건")
    return p


# ------------------------------------------------------------ ① 결정구
def putaway_types(p, by_pitcher=False, min_k=30):
    """삼진을 잡은 구종. 투수의 주무기가 무엇인가."""
    k = p[p.putaway]
    if not by_pitcher:
        g = k.pitch_type.value_counts().rename_axis("구종").reset_index(name="삼진")
        g["비중%"] = (g.삼진 / g.삼진.sum() * 100).round(2)
        w = k.groupby("pitch_type").whiff.mean() * 100
        g["헛스윙삼진%"] = g.구종.map(w).round(2)     # 나머지는 루킹
        return g
    t = (k.groupby(["pitcher_name", "field_team", "pitch_type"]).size()
          .rename("삼진").reset_index())
    tot = t.groupby(["pitcher_name", "field_team"]).삼진.transform("sum")
    t["비중%"] = (t.삼진 / tot * 100).round(2)
    t["총삼진"] = tot
    return (t[t.총삼진 >= min_k]
            .rename(columns={"pitcher_name": "투수", "field_team": "팀",
                             "pitch_type": "구종"})
            .sort_values(["총삼진", "삼진"], ascending=False))


def putaway_rate(p, min_n=200):
    """2스트라이크에서 그 구종을 던졌을 때 삼진으로 끝난 비율.

    비중(얼마나 자주 쓰나)과 효율(쓰면 먹히나)은 다른 이야기입니다.
    """
    two = p[p.two_strike]
    g = two.groupby("pitch_type").agg(
        투구=("putaway", "size"), 삼진=("putaway", "sum"),
        헛스윙=("whiff", "mean"), 헛p=("whiff_p", "mean"), 스윙=("swing", "mean")).reset_index()
    g = g[g.투구 >= min_n]
    g["삼진전환%"] = (g.삼진 / g.투구 * 100).round(2)
    g["헛스윙%"] = (g.헛스윙 * 100).round(2)
    g["헛스윙+%"] = (g.헛p * 100).round(2)
    g["스윙%"] = (g.스윙 * 100).round(2)
    return (g.rename(columns={"pitch_type": "구종"})
             [["구종", "투구", "삼진", "삼진전환%", "헛스윙%", "헛스윙+%", "스윙%"]]
             .sort_values("삼진전환%", ascending=False).reset_index(drop=True))


# ------------------------------------------------------------ ② 전이
def transition(p, pitcher=None, normalize=True):
    """직전 구종 -> 다음 구종. 볼배합의 뼈대입니다."""
    q = p if pitcher is None else p[p.pitcher_name == pitcher]
    q = q[~q.prev_type.isin(["(초구)", "(모름)"])]
    m = pd.crosstab(q.prev_type, q.pitch_type)
    if normalize:
        m = _digits.pct((m.div(m.sum(axis=1), axis=0) * 100).round(2))
    m.index.name = "직전 →"
    return m


def repeat_rate(p, min_n=300):
    """같은 구종을 연속으로 던지는 비율. 낮을수록 섞어 던짐."""
    q = p[~p.prev_type.isin(["(초구)", "(모름)"])]
    g = q.groupby(["pitcher_name", "field_team"]).agg(
        투구=("same_as_prev", "size"), 연속=("same_as_prev", "mean")).reset_index()
    g = g[g.투구 >= min_n]
    g["연속%"] = (g.연속 * 100).round(2)
    return (g.rename(columns={"pitcher_name": "투수", "field_team": "팀"})
             [["투수", "팀", "투구", "연속%"]]
             .sort_values("연속%", ascending=False).reset_index(drop=True))


# ------------------------------------------------------------ ③ 카운트별
def by_count(p, stance=None):
    """투구 전 카운트별 구종 분포(%)."""
    q = p if stance is None else p[p.stance == stance]
    m = pd.crosstab(q["count"], q.pitch_type, normalize="index") * 100
    n = q["count"].value_counts()
    m = _digits.pct(m.round(2))
    m.insert(0, "투구", [n.get(i, 0) for i in m.index])
    m.index.name = "카운트"
    return m.sort_index()


def count_summary(p):
    """카운트별로 존에 넣는 비율·헛스윙률. 유불리에 따른 행동 변화."""
    g = p.groupby("count").agg(
        투구=("whiff", "size"), 헛스윙=("whiff", "mean"), 헛p=("whiff_p", "mean"),
        스윙=("swing", "mean")).reset_index()
    if "in_zone" in p.columns:
        z = pd.to_numeric(p.in_zone, errors="coerce")
        g["Zone%"] = (p.assign(z=z).groupby("count").z.mean() * 100).round(2).values
    g["헛스윙%"] = (g.헛스윙 * 100).round(2)
    g["헛스윙+%"] = (g.헛p * 100).round(2)
    g["스윙%"] = (g.스윙 * 100).round(2)
    return g.drop(columns=["헛스윙", "헛p", "스윙"]).sort_values("count")


# ------------------------------------------------------------ ④ 예측가능성
def _entropy(probs):
    q = np.asarray(probs, float)
    q = q[q > 0]
    return float(-(q * np.log2(q)).sum())


def predictability(p, min_n=400, ctx=("count", "prev_type")):
    """볼배합이 얼마나 읽히는가.

    H0      구종 분포만 아는 상태의 불확실성 (bit)
    H1      카운트·직전 구종까지 아는 상태의 불확실성
    정보이득  H0 - H1.  클수록 '상황을 알면 예측이 쉬워진다'
    적중%    각 상황에서 최빈 구종을 찍었을 때 맞히는 비율

    적중%가 높다고 반드시 나쁜 투수는 아닙니다. 구종이 둘뿐인 투수는
    구조적으로 높게 나옵니다. H0 와 같이 보세요.
    """
    rows = []
    for (nm, tm), q in p.groupby(["pitcher_name", "field_team"]):
        if len(q) < min_n:
            continue
        h0 = _entropy(q.pitch_type.value_counts(normalize=True))
        h1, hit, tot = 0.0, 0, len(q)
        for _, sub in q.groupby(list(ctx), observed=True):
            w = len(sub) / tot
            vc = sub.pitch_type.value_counts()
            h1 += w * _entropy(vc / len(sub))
            hit += vc.iloc[0]
        rows.append({"투수": nm, "팀": tm, "투구": tot,
                     "구종수": q.pitch_type.nunique(),
                     "H0": round(h0, 3), "H1": round(h1, 3),
                     "정보이득": round(h0 - h1, 3),
                     "적중%": round(hit / tot * 100, 2)})
    return pd.DataFrame(rows).sort_values("적중%", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------ ⑤ 규칙 추출
def rules(p, min_n=40, lift=1.5, top=30, scope="own"):
    """'이 상황이면 이 구종' 이 강하게 나타나는 조합을 자동으로 찾습니다.

    lift = 그 상황에서의 구종 비율 / 기준선 비율
    기준선은 scope 에 따라 리그 전체 또는 그 투수 자신입니다.
    lift 2.0 이면 평소보다 두 배로 쏠린다는 뜻입니다.
    """
    keys = ["count", "prev_type"] + (["stance"] if "stance" in p.columns else [])
    if scope == "own":                 # 기본(10-09) — 그 투수 · 그 경기 구종 비율이 기준선, 경기 단위 SE
        t = own_lift(p, keys=tuple(keys), min_n=min_n)
        return t[(t.lift >= lift) & (t.판정 == "쏠림 있음")].head(top).reset_index(drop=True)
    p = p[~p.prev_type.isin(["(모름)"])]
    if scope == "pitcher":
        keys = ["pitcher_name", "field_team"] + keys
        base = p.groupby(["pitcher_name", "field_team"]).pitch_type.value_counts(
            normalize=True).rename("base").reset_index()
        merge_on = ["pitcher_name", "field_team", "pitch_type"]
    else:
        base = p.pitch_type.value_counts(normalize=True).rename("base").reset_index()
        base.columns = ["pitch_type", "base"]
        merge_on = ["pitch_type"]

    t = (p.groupby(keys + ["pitch_type"], observed=True).size()
          .rename("n").reset_index())
    tot = t.groupby(keys, observed=True).n.transform("sum")
    t["상황투구"] = tot
    t["비율"] = t.n / tot
    t = t[t.상황투구 >= min_n].merge(base, on=merge_on, how="left")
    t["lift"] = (t.비율 / t.base).round(3)
    t["비율%"] = (t.비율 * 100).round(2)
    t = t[t.lift >= lift]
    ren = {"count": "카운트", "prev_type": "직전구종", "pitch_type": "구종",
           "stance": "타자", "pitcher_name": "투수", "field_team": "팀"}
    return (t.rename(columns=ren)
             .sort_values("lift", ascending=False)
             .head(top)[[ren.get(k, k) for k in keys] +
                        ["구종", "n", "상황투구", "비율%", "lift"]]
             .reset_index(drop=True))


# ------------------------------------------------------------ 투수 자신의 기준으로 본 쏠림(10-09, 27번)
def own_lift(p, keys=("prev_type",), min_n=40, exclude_first=True):
    """'이 상황이면 이 구종' 의 쏠림을 **그 투수가 그 경기에 던진 구종 비율**을 기준선으로 잽니다.

    리그 전체 비율을 기준선으로 하면 '스위퍼를 던지는 투수만 스위퍼 다음 상황에 있다' 는 투수 구성 효과가
    쏠림처럼 보입니다(직전 스위퍼 → 스위퍼 lift 6.5 가 투수 자신 기준으로는 1.4). 그래서
        기대(상황, 구종 j) = Σ_그 상황의 공  (그 투수 · 그 경기에서 j 의 비율 — 그 공 자신은 뺌)
        lift = 실제 개수 ÷ 기대 개수
    직전 구종은 **같은 타석 안**의 바로 앞 공만 씁니다(초구는 따로 — exclude_first 면 뺌, 직전 공이 번트 · 구종 없음이면 '(모름)' 으로 뺌).
    SE 는 경기 단위로 묶은 비율 추정 오차(같은 경기의 공들은 독립이 아님). |lift − 1| ÷ SE ≥ 2 인 것만 '쏠림 있음'.
    """
    q = p.copy()
    if exclude_first and "prev_type" in keys:
        q = q[~q.prev_type.isin(["(초구)", "(모름)"])]
    keys = [k for k in keys if k in q.columns]
    pg = ["game_id", "pitcher_name"]
    tot = p.groupby(pg).size().rename("n_pg")
    cnt = p.groupby(pg + ["pitch_type"]).size().rename("c_pg")
    # 상황 × 경기투수 안의 공 수(m) · 그중 구종 j 인 공 수(o)
    m = q.groupby(keys + pg).size().rename("m").reset_index()
    o = q.groupby(keys + pg + ["pitch_type"]).size().rename("o").reset_index()
    types = sorted(p.pitch_type.unique())
    rows = m.merge(pd.DataFrame({"pitch_type": types}), how="cross")
    rows = rows.merge(tot.reset_index(), on=pg, how="left").merge(cnt.reset_index(), on=pg + ["pitch_type"], how="left")
    rows = rows.merge(o, on=keys + pg + ["pitch_type"], how="left")
    rows["c_pg"] = rows["c_pg"].fillna(0); rows["o"] = rows["o"].fillna(0)
    den = (rows["n_pg"] - 1).clip(lower=1)
    rows["e"] = (rows["m"] * rows["c_pg"] - rows["o"]) / den            # 그 공 자신을 뺀 그 투수 · 그 경기 비율
    agg = rows.groupby(keys + ["pitch_type"]).agg(n=("o", "sum"), 기대=("e", "sum")).reset_index()
    sit = q.groupby(keys).size().rename("상황투구").reset_index()
    agg = agg.merge(sit, on=keys)
    agg = agg[(agg.상황투구 >= min_n) & (agg.기대 > 0)]
    agg["lift"] = agg.n / agg.기대
    # 경기 단위로 묶은 SE: Σ_g (O_g − lift·E_g)² · G/(G−1) 의 제곱근 ÷ E
    gsum = rows.groupby(keys + ["pitch_type", "game_id"]).agg(O=("o", "sum"), E=("e", "sum")).reset_index()
    gsum = gsum.merge(agg[keys + ["pitch_type", "lift", "기대"]], on=keys + ["pitch_type"])
    gsum["r2"] = (gsum.O - gsum.lift * gsum.E) ** 2
    gg = gsum.groupby(keys + ["pitch_type"]).agg(r2=("r2", "sum"), G=("game_id", "nunique")).reset_index()
    agg = agg.merge(gg, on=keys + ["pitch_type"])
    agg["SE"] = np.sqrt(agg.r2 * agg.G / (agg.G - 1).clip(lower=1)) / agg.기대
    agg["z"] = (agg.lift - 1) / agg.SE.replace(0, np.nan)
    agg["비율%"] = (agg.n / agg.상황투구 * 100).round(2)
    agg["기대%"] = (agg.기대 / agg.상황투구 * 100).round(2)
    agg["판정"] = np.where(agg.z >= 2, "쏠림 있음", np.where(agg.z <= -2, "덜 던짐", "구분 안 됨"))
    ren = {"count": "카운트", "prev_type": "직전구종", "pitch_type": "구종", "stance": "타자"}
    out = agg.rename(columns=ren)
    cols = [ren.get(k, k) for k in keys] + ["구종", "n", "상황투구", "비율%", "기대%", "lift", "SE", "z", "판정"]
    out["lift"] = out.lift.round(3); out["SE"] = out.SE.round(3); out["z"] = out.z.round(3)
    return out[cols].sort_values("z", ascending=False).reset_index(drop=True)


def own_transition(p, min_n=200):
    """직전 구종 → 다음 구종 lift — 투수 자신(그 경기) 구종 비율 기준, 같은 타석 안의 앞 공만(초구 제외). 행렬 둘(lift · z)."""
    t = own_lift(p, keys=("prev_type",), min_n=min_n)
    lift = t.pivot(index="직전구종", columns="구종", values="lift")
    z = t.pivot(index="직전구종", columns="구종", values="z")
    lift.index.name = z.index.name = "직전 →"
    return lift, z


def report(d, season="2026", team=None, top=20):
    p = prep(d, season=season)

    print("\n" + "=" * 74); print("① 삼진 결정구 — 무엇으로 삼진을 잡나")
    print("=" * 74)
    print(putaway_types(p).to_string(index=False))

    print("\n" + "=" * 74); print("② 승부구 효율 — 2스트라이크에서 던졌을 때")
    print("=" * 74)
    print(putaway_rate(p).to_string(index=False))

    print("\n" + "=" * 74); print("③ 전이행렬 — 직전 구종 → 다음 구종 (%) · 같은 타석 안의 앞 공만")
    print("=" * 74)
    print(transition(p).to_string())
    _l, _z = own_transition(p)
    print("\n③-2 같은 표를 '그 투수가 그 경기에 던진 구종 비율' 기준 lift 로 (1 = 평소대로, 리그 % 표의 큰 값은 대부분 투수 구성 효과)")
    print(_l.to_string())
    print("\n③-3 lift 의 z (경기 단위 SE) — |z| ≥ 2 만 평소와 다름")
    print(_z.to_string())

    print("\n" + "=" * 74); print("④ 카운트별 구종 분포 (%) · 투구 전 카운트")
    print("=" * 74)
    print(by_count(p).to_string())

    print("\n" + "=" * 74); print("⑤ 카운트별 행동")
    print("=" * 74)
    print(count_summary(p).to_string(index=False))

    print("\n" + "=" * 74); print(f"⑥ 볼배합 규칙 — 투수 자신(그 경기) 기준 쏠림 상위 {top} · z ≥ 2 만")
    print("=" * 74)
    print(rules(p, top=top).to_string(index=False))

    pr = predictability(p)
    print("\n" + "=" * 74); print(f"⑦ 예측가능성 — 읽히는 투수 상위 {top}")
    print("=" * 74)
    print(pr.head(top).to_string(index=False))
    print("\n가장 안 읽히는 투수 10")
    print(pr.tail(10).to_string(index=False))

    rp = repeat_rate(p)
    print("\n" + "=" * 74); print("⑧ 같은 구종 연속 비율")
    print("=" * 74)
    print(rp.head(10).to_string(index=False))
    print("\n가장 안 겹치는 투수 10")
    print(rp.tail(10).to_string(index=False))

    if team:
        print("\n" + "=" * 74); print(f"⑨ {team} 투수")
        print("=" * 74)
        print(pr[pr.팀 == team].to_string(index=False))
        print()
        print(putaway_types(p, by_pitcher=True)
              .query("팀 == @team").to_string(index=False))
    return p, pr

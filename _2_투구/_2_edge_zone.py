"""
경계존 (Edge Zone) — 제구 분석
==============================
스트라이크 존 테두리 안팎의 좁은 띠에 던진 공만 모아 분석합니다.

    import _2_edge_zone as EZ
    EZ.report(d, season="2026", team="LG")

왜 테두리인가
------------
존 한가운데는 맞기 쉽고 크게 빠진 공은 볼입니다. 승부가 갈리는 곳은
경계입니다. 여기에 넣을 수 있느냐가 제구력이고, ABS 도입 이후에는
심판 성향이 사라져 경계가 물리적으로 고정되었기 때문에 더 중요해졌습니다.

띠 정의
------
존 테두리에서 안팎으로 각각 **공 1.4개**(지름 기준 0.343 ft ≈ 10.5 cm).

    edge_dist = 존 경계까지의 부호 있는 거리
        양수 = 존 안쪽 깊이,  음수 = 존 밖 거리
    띠 = |edge_dist| <= BAND

존을 두 가지로 계산하는 이유
---------------------------
규칙 <용어의 정의> STRIKE ZONE 은 "공의 일부라도" 존을 통과하면 스트라이크
입니다. 그런데 KBO ABS 가 실제로 어느 기준을 쓰는지는 규정만 봐서는
확정할 수 없습니다. 그래서 두 가지를 다 계산해 **실제 판정과 대조**합니다.

    zone_strict   공 중심이 존 안        (|x| <= 0.7083)
    zone_loose    공이 스치기만 해도     (|x| <= 0.7083 + 0.1225)

어느 쪽 일치율이 높은지가 곧 KBO ABS 의 실제 기준입니다. 이 결과는
선구안(_2_plate_discipline) 계산에도 그대로 영향을 줍니다.

주의
----
판정 대조는 **타자가 안 휘두른 공**으로만 합니다. 스윙하면 볼/스트라이크
판정 자체가 없어지기 때문입니다(헛스윙·파울·타격으로 기록).

헛스윙+ (11-16 사용자) — 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`). 헛스윙 열 옆에 '+' 열(헛스윙+% · 스윙중헛+% · SwStr+% · 띠헛스윙+%)을 같이 둡니다.
"""

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _2_popup as PP

PLATE_HALF = 0.7083          # 플레이트 반폭 (ft)
BALL_R = 0.1225              # 공 반지름
BALL_D = BALL_R * 2          # 공 지름 0.245 ft
BAND_BALLS = 1.4             # 테두리 안팎 각 공 몇 개
BAND = BALL_D * BAND_BALLS   # 0.343 ft ≈ 10.5 cm

TAKE = ("볼", "스트라이크")                  # 안 휘두름 = 판정이 남는 공
SWING = ("타격", "파울", "헛스윙")
WHIFF = ("헛스윙",)
BUNT = ("번트파울", "번트헛스윙")


def pre_count(d):
    """투구 전 볼카운트(볼 0~3 · 스트라이크 0~2) — d 의 행 순서 그대로 배열 둘을 돌려줍니다.

    수집 데이터의 balls / strikes 는 **그 공을 던진 뒤**의 값입니다. 그대로 쓰면 '볼이 된 공 → 1-0'
    처럼 결과로 묶은 표가 되고, 헛스윙 모델에 넣으면 정답이 새어 들어갑니다(투구 후 3스트라이크 =
    헛스윙). 타석 안에서 한 칸 밀어 그 공을 던지기 전 값으로 만듭니다. 번트 · 트래킹 결측 투구를
    빼기 **전**의 전체 투구로 불러야 타석 안 순서가 끊기지 않습니다.
    """
    o = pd.DataFrame({
        "g": d["game_id"].astype(str).values,
        "pa": pd.to_numeric(d["pa_no"], errors="coerce").values,
        "n": pd.to_numeric(d["pitch_no_in_pa"], errors="coerce").values,
        "b": pd.to_numeric(d["balls"], errors="coerce").values,
        "s": pd.to_numeric(d["strikes"], errors="coerce").values})
    o = o.sort_values(["g", "pa", "n"], kind="mergesort")
    gb = o.groupby(["g", "pa"], sort=False)
    b = gb["b"].shift(1).fillna(0).clip(0, 3).astype(int).sort_index().values
    k = gb["s"].shift(1).fillna(0).clip(0, 2).astype(int).sort_index().values
    return b, k


def _prep(p, season=None, verbose=True):
    d = p
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        d = d[d.season.astype(int).astype(str).isin([str(x) for x in s])]
    d = d.copy()
    # 투수·타자 신원은 코드로 — 이름 열을 표시이름(동명이인만 코드 뒷자리)으로 바꿔
    # 이 모듈·_2_walk_type 의 이름 기준 집계가 코드 기준이 되게 합니다.
    # 기록표(_1_naver_batters.build)의 name 과 같은 표기라 OPS 조회가 맞습니다.
    d = _nc.attach(d, ("batter", "pitcher"))
    for w in ("batter", "pitcher"):
        if f"{w}_label" in d.columns:
            d[f"{w}_name"] = d[f"{w}_label"]
    # 투구 전 볼카운트 — 번트 · 결측 투구를 빼기 전에 붙입니다(pre_count 설명 참고).
    d["balls_pre"], d["strikes_pre"] = pre_count(d)
    n0 = len(d)
    d = d[~d.pitch_result.isin(BUNT)]
    d = d.dropna(subset=["plate_x", "plate_z", "top_sz", "bottom_sz"])

    x, z = d.plate_x.abs(), d.plate_z
    lo, hi = d.bottom_sz, d.top_sz

    # 존 경계까지의 부호 있는 거리. 양수 = 안쪽 깊이, 음수 = 바깥 거리.
    inside = (x <= PLATE_HALF) & (z >= lo) & (z <= hi)
    depth = np.minimum.reduce([(PLATE_HALF - x).values,
                               (z - lo).values, (hi - z).values])
    ox = np.maximum(x - PLATE_HALF, 0).values
    oz = np.maximum.reduce([(lo - z).values, (z - hi).values,
                            np.zeros(len(d))])
    outside = -np.sqrt(ox ** 2 + oz ** 2)
    d["edge_dist"] = np.where(inside.values, depth, outside)

    d["zone_strict"] = inside.values
    d["zone_loose"] = ((x <= PLATE_HALF + BALL_R)
                       & (z >= lo - BALL_R) & (z <= hi + BALL_R)).values

    d["band"] = d.edge_dist.abs() <= BAND
    d["band_in"] = d.band & (d.edge_dist >= 0)      # 테두리 안쪽 띠
    d["band_out"] = d.band & (d.edge_dist < 0)      # 테두리 바깥 띠

    # 어느 변에 가장 가까운가. 띠를 상하좌우로 쪼개 봅니다.
    dists = np.vstack([(PLATE_HALF - x).abs().values,
                       (z - lo).abs().values, (hi - z).abs().values])
    side = np.argmin(dists, axis=0)                  # 0=좌우 1=아래 2=위
    d["edge_side"] = np.where(side == 0,
                              np.where(d.plate_x.values >= 0, "우", "좌"),
                              np.where(side == 1, "하", "상"))

    # 컬럼명을 take 로 두면 DataFrame.take() 메서드와 충돌합니다.
    d["is_take"] = d.pitch_result.isin(TAKE).values
    d["called_strike"] = (d.pitch_result == "스트라이크").values
    d["swing"] = d.pitch_result.isin(SWING).values
    d["whiff"] = d.pitch_result.isin(WHIFF).values
    d["whiff_p"] = d.whiff.values | PP.popup(d)          # 11-16 — 헛스윙+ (헛스윙 + 빗맞은 타구)

    if verbose:
        print(f"투구 {n0:,} → 분석 {len(d):,}  "
              f"(번트·트래킹 결측 {n0-len(d):,} 제외)")
        print(f"띠 폭 ±{BAND*30.48:.3f} cm (공 {BAND_BALLS}개)  "      # 11-05 — 보여 주는 단위 cm(계산은 ft 그대로)
              f"→ 띠 안 투구 {int(d.band.sum()):,} ({d.band.mean()*100:.2f}%)")
    return d


# ------------------------------------------------------------ ① ABS 판정 기준
def abs_check(d, verbose=True):
    """실제 판정과 두 존 정의를 대조. 어느 쪽이 KBO ABS 인지 알아냅니다.

    타자가 안 휘두른 공만 씁니다 — 스윙하면 판정이 안 남습니다.
    """
    t = d[d.is_take]
    out = {}
    for nm, col in (("엄격(공 중심)", "zone_strict"), ("관대(공 스침)", "zone_loose")):
        agree = (t[col] == t.called_strike)
        out[nm] = {
            "일치율%": round(agree.mean() * 100, 2),
            "존인데 볼": int((t[col] & ~t.called_strike).sum()),
            "존밖인데 스트": int((~t[col] & t.called_strike).sum()),
        }
    if verbose:
        print(f"안 휘두른 공 {len(t):,}건 기준\n")
        print(pd.DataFrame(out).T.to_string())
        best = max(out, key=lambda k: out[k]["일치율%"])
        print(f"\n→ KBO ABS 는 '{best}' 기준에 가깝습니다")

        # 띠 안에서만 다시. 경계는 원래 애매하므로 일치율이 떨어집니다.
        tb = t[t.band]
        print(f"\n띠 안({len(tb):,}건)에서만")
        for nm, col in (("엄격", "zone_strict"), ("관대", "zone_loose")):
            print(f"  {nm:4s} 일치율 {(tb[col] == tb.called_strike).mean()*100:5.2f}%")

        # 거리별 스트라이크 판정률 — ABS 라면 0 근처에서 급격히 갈려야 합니다
        bins = np.arange(-0.6, 0.61, 0.1)
        tt = t.copy()
        tt["구간"] = pd.cut(tt.edge_dist, bins)
        g = tt.groupby("구간", observed=True).agg(
            투구=("called_strike", "size"),
            스트판정=("called_strike", "mean")).reset_index()
        g["스트판정%"] = (g.스트판정 * 100).round(2)
        print("\n존 경계 거리별 스트라이크 판정률 "
              "(음수=존 밖, ABS 라면 0 에서 급격히 갈립니다)")
        print(g[["구간", "투구", "스트판정%"]].to_string(index=False))
    return out


# ------------------------------------------------------------ ② 띠 안 결과
def band_outcome(d):
    """띠 안 / 존 한가운데 / 크게 벗어남 — 세 구역의 결과 비교."""
    d = d.copy()
    d["구역"] = np.where(d.band,
                        np.where(d.edge_dist >= 0, "띠(안)", "띠(밖)"),
                        np.where(d.edge_dist > 0, "존 중앙", "크게 벗어남"))
    g = d.groupby("구역").agg(
        투구=("swing", "size"),
        스윙=("swing", "mean"),
        헛스윙=("whiff", "mean"), 헛p=("whiff_p", "mean")).reset_index()
    g["비중%"] = (g.투구 / len(d) * 100).round(2)
    g["스윙%"] = (g.스윙 * 100).round(2)
    g["헛스윙%"] = (g.헛스윙 * 100).round(2)      # 전체 대비
    g["헛스윙+%"] = (g.헛p * 100).round(2)
    sw = d[d.swing].groupby("구역").whiff.mean() * 100
    g["스윙중헛%"] = g.구역.map(sw).round(2)
    g["스윙중헛+%"] = g.구역.map(d[d.swing].groupby("구역").whiff_p.mean() * 100).round(2)
    cs = d[d.is_take].groupby("구역").called_strike.mean() * 100
    g["스트판정%"] = g.구역.map(cs).round(2)
    order = ["존 중앙", "띠(안)", "띠(밖)", "크게 벗어남"]
    g["_o"] = g.구역.map({k: i for i, k in enumerate(order)})
    return g.sort_values("_o").drop(columns=["_o", "스윙", "헛스윙", "헛p"])


def band_by_side(d):
    """띠를 상하좌우로 쪼갬. 어느 변이 유리한가."""
    b = d[d.band]
    g = b.groupby(["edge_side", np.where(b.edge_dist >= 0, "안", "밖")]).agg(
        투구=("swing", "size"), 스윙=("swing", "mean"),
        헛스윙=("whiff", "mean"), 헛p=("whiff_p", "mean")).reset_index()
    g.columns = ["변", "안밖", "투구", "스윙", "헛스윙", "헛p"]
    g["스윙%"] = (g.스윙 * 100).round(2)
    g["헛스윙%"] = (g.헛스윙 * 100).round(2)
    g["헛스윙+%"] = (g.헛p * 100).round(2)
    cs = (b[b.is_take].groupby(["edge_side",
                             np.where(b[b.is_take].edge_dist >= 0, "안", "밖")])
            .called_strike.mean() * 100)
    g["스트판정%"] = [round(cs.get((r.변, r.안밖), np.nan), 2)
                   for r in g.itertuples()]
    return g.drop(columns=["스윙", "헛스윙", "헛p"])


# ------------------------------------------------------------ ③ 투수별
def pitchers(d, min_pitch=300):
    """투수별 경계 제구력.

    Edge%  전체 투구 중 띠에 넣은 비율.  높을수록 경계를 노림
    띠스트% 띠에 던진 공 중 스트라이크 판정을 받은 비율 (안 휘두른 공 기준)
    """
    g = d.groupby(["pitcher_name", "field_team"]).agg(
        투구=("band", "size"), 띠=("band", "sum"),
        띠안=("band_in", "sum"), 띠밖=("band_out", "sum"),
        Zone=("zone_strict", "mean"), 헛스윙=("whiff", "mean"), 헛p=("whiff_p", "mean")).reset_index()
    g = g[g.투구 >= min_pitch]
    g["Edge%"] = (g.띠 / g.투구 * 100).round(2)
    g["띠안%"] = (g.띠안 / g.투구 * 100).round(2)
    g["Zone%"] = (g.Zone * 100).round(2)
    g["SwStr%"] = (g.헛스윙 * 100).round(2)
    g["SwStr+%"] = (g.헛p * 100).round(2)

    b = d[d.band & d.is_take]
    cs = b.groupby(["pitcher_name", "field_team"]).called_strike.mean() * 100
    bw = d[d.band & d.swing].groupby(["pitcher_name", "field_team"]).whiff.mean() * 100
    key = list(zip(g.pitcher_name, g.field_team))
    g["띠스트%"] = [round(cs.get(k, np.nan), 2) for k in key]
    g["띠헛스윙%"] = [round(bw.get(k, np.nan), 2) for k in key]
    bwp = d[d.band & d.swing].groupby(["pitcher_name", "field_team"]).whiff_p.mean() * 100
    g["띠헛스윙+%"] = [round(bwp.get(k, np.nan), 2) for k in key]

    return (g.rename(columns={"pitcher_name": "투수", "field_team": "팀"})
             [["투수", "팀", "투구", "Edge%", "띠안%", "Zone%",
               "띠스트%", "띠헛스윙%", "SwStr%", "띠헛스윙+%", "SwStr+%"]]
             .sort_values("Edge%", ascending=False).reset_index(drop=True))


# ------------------------------------------------------------ ④ 구종·볼카운트
def by_pitch_type(d, min_n=200):
    b = d[d.band]
    g = d.groupby("pitch_type").agg(투구=("band", "size"), 띠=("band", "sum"))
    g = g[g.투구 >= min_n].reset_index()
    g["Edge%"] = (g.띠 / g.투구 * 100).round(2)
    w = b[b.swing].groupby("pitch_type").whiff.mean() * 100
    c = b[b.is_take].groupby("pitch_type").called_strike.mean() * 100
    g["띠헛스윙%"] = g.pitch_type.map(w).round(2)
    g["띠헛스윙+%"] = g.pitch_type.map(b[b.swing].groupby("pitch_type").whiff_p.mean() * 100).round(2)
    g["띠스트%"] = g.pitch_type.map(c).round(2)
    return (g.rename(columns={"pitch_type": "구종"})
             .sort_values("Edge%", ascending=False).reset_index(drop=True))


def by_count(d):
    """볼카운트별(볼-스트라이크, **투구 전** 카운트). 몰리면 존 가운데로, 유리하면 경계로 가는지.

    balls / strikes(투구 후 값)로 묶으면 '0-3' · '4-0' 같은 줄이 생기고 '1-0 의 Zone%' 가 '볼이 된
    공의 Zone%' 가 됩니다 — _prep 이 붙인 balls_pre / strikes_pre 를 씁니다.
    """
    x = d.copy()
    x["카운트"] = (x.balls_pre.astype(int).astype(str) + "-"
                + x.strikes_pre.astype(int).astype(str))
    g = x.groupby("카운트").agg(투구=("band", "size"), 띠=("band", "mean"),
                              존=("zone_strict", "mean"),
                              헛=("whiff", "mean"), 헛p=("whiff_p", "mean")).reset_index()
    g["Edge%"] = (g.띠 * 100).round(2)
    g["Zone%"] = (g.존 * 100).round(2)
    g["SwStr%"] = (g.헛 * 100).round(2)
    g["SwStr+%"] = (g.헛p * 100).round(2)
    return g[["카운트", "투구", "Edge%", "Zone%", "SwStr%", "SwStr+%"]].sort_values("카운트")


def report(d, season="2026", team=None, min_pitch=300, top=20):
    p = _prep(d, season=season)

    print("\n" + "=" * 76); print("① ABS 판정 기준 — 어느 존 정의가 맞나")
    print("=" * 76)
    abs_check(p)

    print("\n" + "=" * 76); print("② 구역별 결과"); print("=" * 76)
    print(band_outcome(p).to_string(index=False))

    print("\n" + "=" * 76); print("③ 띠 상하좌우"); print("=" * 76)
    print(band_by_side(p).to_string(index=False))

    print("\n" + "=" * 76); print("④ 구종별"); print("=" * 76)
    print(by_pitch_type(p).to_string(index=False))

    print("\n" + "=" * 76); print("⑤ 볼카운트별"); print("=" * 76)
    print(by_count(p).to_string(index=False))

    pt = pitchers(p, min_pitch=min_pitch)
    print("\n" + "=" * 76); print(f"⑥ 경계 제구력 Edge% 상위 {top}")
    print("=" * 76)
    print(pt.head(top).to_string(index=False))
    print("\nEdge% 하위 10")
    print(pt.tail(10).to_string(index=False))

    if team:
        print("\n" + "=" * 76); print(f"⑦ {team} 투수")
        print("=" * 76)
        print(pt[pt.팀 == team].to_string(index=False))
    return p, pt

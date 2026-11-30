"""
볼넷 유형 분류 (Walk Typing)
============================
볼넷을 세 갈래로 나눕니다.

    import _2_walk_type as WT
    WT.report(d, season="2026", team="LG")

    회피        존에 거의 안 넣고 일관되게 멀리 던진 볼넷.
                투수가 이 타자와 승부할 생각이 없었던 경우입니다.
    승부하다 진   2스트라이크까지 갔는데 볼넷이 되었거나, 파울을 섞어가며
                길게 끌려간 볼넷. 투수가 붙었는데 타자가 이긴 경우입니다.
    제구실패     존 근처에서 아깝게 빠진 볼이 쌓인 볼넷.

고의4구(자동 고의4구 포함)는 분류 대상에서 **제외**합니다. 이미 라벨이
붙어 있어 분류할 필요가 없고, 섞으면 '회피'의 기준이 그쪽으로 끌려갑니다.

왜 나누는가
----------
볼넷 개수만 세면 세 가지가 한 덩어리가 됩니다. 그런데 투수 평가에서
의미가 전혀 다릅니다.

    회피        상황 판단. 만루가 아니고 1루가 비었으면 합리적 선택입니다.
                많다고 제구가 나쁜 게 아닙니다.
    제구실패     순수한 기술 문제. 줄여야 하는 볼넷입니다.
    승부하다 진   타자가 잘한 것. 투수 책임이 상대적으로 작습니다.

존 거리 계산
-----------
_2_edge_zone 의 계산을 그대로 씁니다. 그 모듈에서 KBO ABS 가 '공이 스치기만
해도 스트라이크'(관대) 기준임을 실측으로 확인했으므로(일치율 97.1%),
존 경계가 정확합니다.

    edge_dist  존 경계까지의 부호 있는 거리. 양수 = 안쪽, 음수 = 바깥
    miss       볼이 존 밖으로 빗나간 거리 = max(0, -edge_dist)

판정 기준은 전부 인자로 노출되어 있습니다. profile() 로 세 유형의 실제
프로필을 보고 조정하세요.
"""

import numpy as np
import pandas as pd

import _2_edge_zone as EZ
import _1_naver_batters as NB

BALL_D = EZ.BALL_D            # 공 지름 0.245 ft

# 기본 임계값. 전부 report()/classify() 인자로 바꿀 수 있습니다.
AVOID_ZONE = 0.25             # 존 통과 비율이 이 이하
AVOID_MISS = 0.35             # 볼의 평균 빗나간 거리(ft)가 이 이상 — 공 1.4개
AVOID_SWING = 1               # 타자 스윙이 이 이하
FIGHT_PITCH = 6               # 이 이상 던졌고 파울이 있으면 '승부'


def walk_pas(d, season=None, verbose=True):
    """볼넷으로 끝난 타석 하나 = 한 행. 특징과 상황을 붙입니다."""
    p = EZ._prep(d, season=season, verbose=False)
    for c in ("pa_no", "pitch_no_in_pa", "balls", "strikes",
              "outs", "on_1b", "on_2b", "on_3b", "inning",
              "away_score", "home_score"):
        if c in p.columns:
            p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["pa_no", "pitch_no_in_pa"])
    p = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = p.groupby(["game_id", "pa_no"], sort=False)

    res = g.pa_result.transform("last").fillna("")
    # 고의4구는 제외 — 이미 라벨이 있고, 섞으면 '회피' 기준이 끌려갑니다.
    is_bb = res.str.contains("볼넷", na=False) & ~res.str.contains("고의", na=False)
    w = p[is_bb.values].copy()
    if not len(w):
        raise SystemExit("볼넷 타석이 없습니다")

    # 투구 전 카운트 — EZ._prep 이 번트 · 트래킹 결측 투구를 빼기 **전**의 모든 공 순서로 구한 값(`pre_count`)을 씁니다.
    # (예전에는 뺀 뒤에 밀어서 빠진 공 다음 공의 카운트가 한 칸 어긋났음 — 10-09 고침, 43번)
    w["s_pre"] = pd.to_numeric(w["strikes_pre"], errors="coerce").fillna(0).astype(int).clip(0, 2)

    w["is_ball"] = (w.pitch_result == "볼").values
    w["is_foul"] = (w.pitch_result == "파울").values
    w["miss"] = np.maximum(0.0, -w.edge_dist.values)      # 존 밖 빗나간 거리
    w["far_ball"] = (w.is_ball & (w.miss > BALL_D)).values  # 공 한 개 넘게 빠짐

    gw = w.groupby(["game_id", "pa_no"], sort=False)
    t = gw.agg(
        투구=("pitch_result", "size"),
        볼=("is_ball", "sum"),
        파울=("is_foul", "sum"),
        스윙=("swing", "sum"),
        헛스윙=("whiff", "sum"),
        존=("zone_loose", "mean"),
        최대스트=("s_pre", "max"),
        inning=("inning", "first"),
        outs=("outs", "first"),
        on_1b=("on_1b", "first"),
        on_2b=("on_2b", "first"),
        on_3b=("on_3b", "first"),
        away_score=("away_score", "first"),
        home_score=("home_score", "first"),
        half=("half", "first"),
        pitcher_name=("pitcher_name", "last"),
        field_team=("field_team", "last"),
        batter_name=("batter_name", "last"),
        bat_team=("bat_team", "last"),
        bat_order=("bat_order", "last"),
    ).reset_index()

    # 볼만 골라 평균 빗나간 거리 — 회피 판정의 핵심 신호
    b = w[w.is_ball]
    gm = b.groupby(["game_id", "pa_no"]).miss.mean()
    fb = b.groupby(["game_id", "pa_no"]).far_ball.mean()
    key = list(zip(t.game_id, t.pa_no))
    t["평균빗나감"] = [round(gm.get(k, np.nan), 3) for k in key]
    t["멀리빠진볼%"] = [round(fb.get(k, np.nan) * 100, 2) for k in key]
    t["존%"] = (t.존 * 100).round(2)

    # 상황
    t["1루비었나"] = (t.on_1b.fillna(0) == 0)
    t["득점권"] = ((t.on_2b.fillna(0) > 0) | (t.on_3b.fillna(0) > 0))
    t["만루"] = ((t.on_1b.fillna(0) > 0) & (t.on_2b.fillna(0) > 0)
                & (t.on_3b.fillna(0) > 0))
    is_home_bat = t.half.astype(str) == "B"
    t["점수차"] = np.where(is_home_bat, t.home_score - t.away_score,
                        t.away_score - t.home_score) * -1   # 투수 팀 기준

    if verbose:
        print(f"볼넷 타석 {len(t):,}건 (고의4구 제외)")
    return t.drop(columns=["존"])


def classify(t, avoid_zone=AVOID_ZONE, avoid_miss=AVOID_MISS,
             avoid_swing=AVOID_SWING, fight_pitch=FIGHT_PITCH):
    """세 유형으로 나눕니다. 순서가 중요합니다.

    ① 회피        위치 증거가 가장 강합니다. 먼저 걸러냅니다.
    ② 승부하다 진   2스트라이크까지 갔거나 길게 끌려간 경우.
    ③ 제구실패     나머지.
    """
    t = t.copy()
    avoid = ((t["존%"] <= avoid_zone * 100)
             & (t["평균빗나감"] >= avoid_miss)
             & (t["스윙"] <= avoid_swing))
    fight = (t["최대스트"] >= 2) | ((t["투구"] >= fight_pitch) & (t["파울"] >= 1))
    t["유형"] = np.where(avoid, "회피",
                       np.where(fight, "승부하다 진", "제구실패"))
    return t


def profile(t):
    """세 유형의 프로필. 기준이 말이 되는지 여기서 확인하세요.

    회피는 존%·스윙이 낮고 평균빗나감이 커야 합니다. 승부하다 진 볼넷은
    투구·파울이 많아야 합니다. 그렇지 않으면 임계값을 조정하세요.
    """
    g = t.groupby("유형").agg(
        건수=("투구", "size"), 투구=("투구", "mean"), 볼=("볼", "mean"),
        파울=("파울", "mean"), 스윙=("스윙", "mean"),
        헛스윙=("헛스윙", "mean"), **{"존%": ("존%", "mean")},
        평균빗나감=("평균빗나감", "mean"),
        **{"멀리빠진볼%": ("멀리빠진볼%", "mean")},
        최대스트=("최대스트", "mean")).reset_index()
    g["비중%"] = (g.건수 / g.건수.sum() * 100).round(2)
    return g[["유형", "건수", "비중%", "투구", "볼", "파울", "스윙", "헛스윙",
              "존%", "평균빗나감", "멀리빠진볼%", "최대스트"]]


def by_situation(t):
    """상황별 유형 분포. 회피가 '1루 비었을 때'에 몰려야 정상입니다."""
    out = []
    for lab, m in (("1루 비었음", t["1루비었나"]),
                   ("1루 주자 있음", ~t["1루비었나"]),
                   ("득점권", t["득점권"]),
                   ("만루", t["만루"]),
                   ("2아웃", t.outs == 2),
                   ("7회 이후", t.inning >= 7),
                   ("투수팀 리드", t["점수차"] > 0),
                   ("투수팀 뒤짐", t["점수차"] < 0)):
        sub = t[m]
        if not len(sub):
            continue
        vc = sub.유형.value_counts(normalize=True) * 100
        out.append({"상황": lab, "건수": len(sub),
                    "회피%": round(vc.get("회피", 0), 2),
                    "제구실패%": round(vc.get("제구실패", 0), 2),
                    "승부하다 진%": round(vc.get("승부하다 진", 0), 2)})
    return pd.DataFrame(out)


def pitchers(t, min_bb=15):
    """투수별. 회피가 많은 건 흠이 아니지만 제구실패는 줄여야 합니다."""
    g = (t.groupby(["pitcher_name", "field_team"]).유형
           .value_counts().unstack(fill_value=0).reset_index())
    for c in ("회피", "제구실패", "승부하다 진"):
        if c not in g.columns:
            g[c] = 0
    g["볼넷"] = g[["회피", "제구실패", "승부하다 진"]].sum(axis=1)
    g = g[g.볼넷 >= min_bb]
    for c in ("회피", "제구실패", "승부하다 진"):
        g[c + "%"] = (g[c] / g.볼넷 * 100).round(2)
    return (g.rename(columns={"pitcher_name": "투수", "field_team": "팀"})
             [["투수", "팀", "볼넷", "회피", "제구실패", "승부하다 진",
               "회피%", "제구실패%", "승부하다 진%"]]
             .sort_values("제구실패%", ascending=False).reset_index(drop=True))


def batters(t, min_bb=15):
    """타자별. 회피 볼넷이 많다 = 투수가 상대를 피한다 = 존중받는 타자."""
    g = (t.groupby(["batter_name", "bat_team"]).유형
           .value_counts().unstack(fill_value=0).reset_index())
    for c in ("회피", "제구실패", "승부하다 진"):
        if c not in g.columns:
            g[c] = 0
    g["볼넷"] = g[["회피", "제구실패", "승부하다 진"]].sum(axis=1)
    g = g[g.볼넷 >= min_bb]
    for c in ("회피", "제구실패", "승부하다 진"):
        g[c + "%"] = (g[c] / g.볼넷 * 100).round(2)
    return (g.rename(columns={"batter_name": "타자", "bat_team": "팀"})
             [["타자", "팀", "볼넷", "회피", "제구실패", "승부하다 진",
               "회피%", "승부하다 진%"]]
             .sort_values("회피%", ascending=False).reset_index(drop=True))


def report(d, season="2026", team=None, min_bb=15, top=15, **kw):
    t = classify(walk_pas(d, season=season), **kw)

    print("\n" + "=" * 78); print("① 유형별 프로필 — 기준이 말이 되는지 확인")
    print("=" * 78)
    print(profile(t).to_string(index=False))

    print("\n" + "=" * 78); print("② 상황별 — 회피가 '1루 비었음'에 몰려야 정상")
    print("=" * 78)
    print(by_situation(t).to_string(index=False))

    pt = pitchers(t, min_bb=min_bb)
    print("\n" + "=" * 78); print(f"③ 제구실패 비율 높은 투수 {top}")
    print("=" * 78)
    print(pt.head(top).to_string(index=False))
    print(f"\n회피 비율 높은 투수 {top}")
    print(pt.sort_values("회피%", ascending=False).head(top).to_string(index=False))

    bt = batters(t, min_bb=min_bb)
    print("\n" + "=" * 78); print(f"④ 회피 볼넷을 많이 얻은 타자 {top} — 존중받는 타자")
    print("=" * 78)
    print(bt.head(top).to_string(index=False))

    if team:
        print("\n" + "=" * 78); print(f"⑤ {team} 투수")
        print("=" * 78)
        print(pt[pt.팀 == team].to_string(index=False))
        print(f"\n{team} 타자")
        print(bt[bt.팀 == team].to_string(index=False))
    return t, pt, bt


# ══════════════════════════════════════════════════════════════════════
#  A · 위치 기준 — '의도'를 주장하지 않는 분류
# ══════════════════════════════════════════════════════════════════════
#
# classify() 의 '회피' 기준은 2026 실측에서 반증되었습니다. 임계값 18조합
# 전부에서 '1루 비었음'보다 '1루 주자 있음'의 회피율이 높게 나왔고, 만루
# 에서도 평균과 같았습니다. 만루에서 일부러 거르면 실점이므로, 위치만으로는
# 의도를 읽을 수 없다는 뜻입니다.
#
# 실제로 재고 있던 것은 '거르기'가 아니라 '주자가 있을 때의 신중함'이었습니다.
#
# 그래서 A 는 의도를 주장하지 않고 관측된 것만 말합니다.
#
#     승부하다 진   2스트라이크 도달 또는 길게 끌림.  타자 공로.
#     크게 벗어남   볼이 존에서 멀리 빠짐.           확실한 제구 문제.
#     아깝게        볼이 존 근처에서 빠짐.           경계 승부의 결과.
#
# 투수 교정 관점에서도 이쪽이 쓸모 있습니다. 크게 빠지는 투수와 아깝게
# 빠지는 투수는 손봐야 할 곳이 다릅니다.

WIDE_MISS = 0.55              # 볼 평균 빗나감이 이 이상이면 '크게 벗어남'


def classify_a(t, wide_miss=WIDE_MISS, fight_pitch=FIGHT_PITCH):
    """A. 위치 기준 3분류. 의도를 추정하지 않습니다."""
    t = t.copy()
    fight = (t["최대스트"] >= 2) | ((t["투구"] >= fight_pitch) & (t["파울"] >= 1))
    t["유형"] = np.where(fight, "승부하다 진",
                       np.where(t["평균빗나감"] >= wide_miss,
                                "크게 벗어남", "아깝게"))
    return t


# ══════════════════════════════════════════════════════════════════════
#  B · 상황 기준 — 야구 논리로 '거를 만했나'를 묻는다
# ══════════════════════════════════════════════════════════════════════
#
# 위치 대신 상황으로 회피를 정의합니다.
#
#     회피 = 1루가 비어 있고, 득점권에 주자가 있고, 다음 타자가 더 약한
#            상황에서 나온 볼넷
#
# ⚠️ 이 정의는 '1루 비었음'을 조건에 넣으므로, by_situation() 의 1루 검증이
#    의미를 잃습니다(정의상 100%). 대신 **다음 타자와의 OPS 격차**로
#    검증합니다. 진짜 회피라면 다음 타자가 확실히 약해야 합니다.


def attach_next_batter(t, d, season=None, ops_map=None):
    """다음 타순 타자와 그 OPS 를 붙입니다.

    ops_map 을 주지 않으면 _1_naver_batters 로 그 시즌 OPS 를 만듭니다.
    """
    t = t.copy()
    t["bat_order"] = pd.to_numeric(t.bat_order, errors="coerce")
    t["다음타순"] = (t.bat_order % 9 + 1).astype("Int64")

    if ops_map is None:
        p = d
        if season is not None:
            p = p[p.season.astype(int).astype(str) == str(season)]
        p = p.copy()
        p["season"] = p.season.astype(int).astype(str)
        b = NB.build(p, min_pa=1, fail_on_unclassified=False)
        ops_map = dict(zip(zip(b.name, b.team), b.OPS))

    # 그 경기 그 타순에 마지막으로 섰던 타자 — 표시이름(동명이인만 코드 뒷자리)으로,
    # 기록표의 name 과 맞춥니다.
    pp = d
    if season is not None:
        pp = pp[pp.season.astype(int).astype(str) == str(season)]
    pp = EZ._nc.attach(pp, "batter")
    if "batter_label" in pp.columns:
        pp = pp.assign(batter_name=pp["batter_label"])
    lu = (pp.dropna(subset=["bat_order"])
            .assign(bat_order=lambda x: pd.to_numeric(x.bat_order, errors="coerce"))
            .dropna(subset=["bat_order"])
            .sort_values(["game_id", "pa_no"])
            .groupby(["game_id", "bat_team", "bat_order"])
            .batter_name.last())

    key_n = list(zip(t.game_id, t.bat_team, t["다음타순"].astype(float)))
    t["다음타자"] = [lu.get(k, None) for k in key_n]
    t["OPS"] = [ops_map.get((n, tm), np.nan)
                for n, tm in zip(t.batter_name, t.bat_team)]
    t["다음OPS"] = [ops_map.get((n, tm), np.nan)
                   for n, tm in zip(t["다음타자"], t.bat_team)]
    t["OPS차"] = (t.OPS - t["다음OPS"]).round(3)
    return t


def classify_b(t, fight_pitch=FIGHT_PITCH):
    """B. 상황 기준 3분류. attach_next_batter() 를 먼저 돌려야 합니다."""
    if "OPS차" not in t.columns:
        raise KeyError("attach_next_batter() 를 먼저 실행하세요")
    t = t.copy()
    fight = (t["최대스트"] >= 2) | ((t["투구"] >= fight_pitch) & (t["파울"] >= 1))
    avoid = (t["1루비었나"] & t["득점권"] & (t["OPS차"] > 0)
             & (t["존%"] <= 40))
    t["유형"] = np.where(avoid, "회피",
                       np.where(fight, "승부하다 진", "제구실패"))
    return t


def profile_ab(t):
    """A/B 공통 프로필. 유형 라벨이 무엇이든 같은 열을 냅니다."""
    cols = dict(건수=("투구", "size"), 투구=("투구", "mean"),
                파울=("파울", "mean"), 스윙=("스윙", "mean"))
    g = t.groupby("유형").agg(**cols)
    for c in ("존%", "평균빗나감", "멀리빠진볼%", "최대스트"):
        g[c] = t.groupby("유형")[c].mean()
    if "OPS차" in t.columns:
        g["OPS차"] = t.groupby("유형")["OPS차"].mean()
    g = g.reset_index()
    g["비중%"] = (g.건수 / g.건수.sum() * 100).round(2)
    front = ["유형", "건수", "비중%"]
    return g[front + [c for c in g.columns if c not in front]]


def compare(d, season="2026", wide_miss=WIDE_MISS, verbose=True):
    """A 와 B 를 나란히 돌려 비교합니다."""
    w = walk_pas(d, season=season, verbose=verbose)
    a = classify_a(w, wide_miss=wide_miss)
    wb = attach_next_batter(w, d, season=season)
    b = classify_b(wb)

    print("\n" + "=" * 78)
    print("A · 위치 기준 — 의도를 주장하지 않음")
    print("=" * 78)
    print(profile_ab(a).to_string(index=False))
    print("\n상황별")
    print(by_situation(a).rename(columns=lambda c: c).to_string(index=False))

    print("\n" + "=" * 78)
    print("B · 상황 기준 — 1루 비었고 득점권이고 다음 타자가 약함")
    print("=" * 78)
    print(profile_ab(b).to_string(index=False))
    print("\n검증 — 회피로 분류된 타석의 OPS 격차가 커야 합니다")
    print(b.groupby("유형")[["OPS", "다음OPS", "OPS차"]].mean().round(3).to_string())

    print("\n두 분류가 얼마나 겹치나")
    print(pd.crosstab(a.유형, b.유형).to_string())
    return a, b

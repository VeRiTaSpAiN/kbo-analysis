"""
6번 2 · 3부 시험 — 볼넷 유형 · Stuff+ 가 안 본 기간에도 맞나 (10-10, 시험 원칙)
==============================================================================
시험은 한 번만(`_1_testrule`) — 경기 10 % 늘거나 코드가 바뀔 때만 다시.

2부 ① 제구실패% 지속성 — 시즌을 날짜 가운데에서 둘로 나눠, 앞 반의 투수별 제구실패%(볼넷 중)가 뒤 반을 맞히나
       (`_1_persist.test`, 비율 · 표본 = 볼넷 수). 유형은 노트북과 같은 B 기준으로 시즌 전체에서 한 번 매기고 날짜로만 나눕니다
       (회피 판정에 쓰는 OPS 가 시즌 전체 값이라 앞 · 뒤가 조금 섞이지만, 제구실패 ↔ 승부하다 진 구분은 OPS 를 안 씀).

2부 ② 회피 판정 검증 다시 — 기존 검증('회피 볼넷의 OPS차가 다른 유형보다 크다')은 **순환**입니다.
       회피의 정의에 'OPS차 > 0' 이 들어 있으므로 회피 묶음의 OPS차가 큰 것은 정의 그대로 나온 결과이지 투수가 피했다는 증거가 아닙니다.
       게다가 볼넷만 골라 보면(결과로 고른 표본) '피했다' 와 '못 넣었다' 가 섞입니다.
       → **볼넷이 아닌 것까지 모든 타석**에서, 결과와 상관없는 신호인 **초구 존 투구율**(0-0 카운트라 카운트 영향 없음)을 봅니다.
             1루 빔 + 득점권:      다음 타자가 약할 때(OPS차 > 0) − 강할 때      = 피하는 효과 + 그 밖의 차이
             1루 주자 있음(대조):  같은 차이                                       = 그 밖의 차이(피할 이유가 없는 상황)
             차이의 차이(DiD)가 음수(약한 다음 타자 앞에서만 존에 덜 넣음)이고 −2 SE 보다 작으면 '회피 상황 조건이 실제 투수 행동과 맞음'.
         SE 는 경기 단위로 묶음(같은 경기 타석들은 독립이 아님). 시즌마다 따로(2024 · 2025 는 규칙을 만들 때 안 본 시즌).

3부 ③ Stuff+ 가 앞으로의 헛스윙을 맞히나 — 2026 을 날짜로 둘로 나눔. **앞 반만으로** 헛스윙 모델을 학습해(교차검증 확률)
       투수별 기대 헛스윙률(=Stuff+ × 리그 ÷ 100)을 내고, 뒤 반 실제 헛스윙률(스윙 중)을 세 예측으로 맞혀 봅니다.
             리그        앞 반 리그 헛스윙률
             실제(당김)  앞 반 그 투수의 실제 헛스윙률을 리그 쪽으로 당긴 값(경험적 베이즈, `_1_persist` 와 같은 식)
             Stuff       앞 반 그 투수의 기대 헛스윙률(공 자체로 낸 값, 당기지 않음)
       점수 = 뒤 반 스윙 수로 가중한 제곱 오차, 차이는 투수 단위 SE. Stuff 가 리그보다 +2 SE 넘게 나으면 'Stuff+ 에 정보 있음',
       Stuff 가 실제(당김)보다 나으면 '공 자체가 결과 기록보다 앞날을 더 잘 맞힘'.
       11-16 — `stuff_forward(p, plus=True)` = 같은 시험을 헛스윙+(헛스윙 + 빗맞은 타구) · Stuff+(헛스윙+) 로.
"""

import math

import numpy as np
import pandas as pd

import _1_persist as PST
import _2_edge_zone as EZ
import _2_walk_type as WT
import _2_kbo_analysis as A
import _2_rule1202 as R12          # 12-04 사용자 6 — 2-0 · 3-0 · 3-1 고의4구 = 볼넷(같은 판정 `ibb_bb_mask`)
import _4_season_sim as SS         # 그 카운트의 정본(`SS.IBB_AS_BB`) — 부르기만


# ───────────────────────────────────────────── 2부 ① 제구실패% 지속성
def walk_persist(B, min_n=8):
    """B: classify_b 결과(볼넷 타석, game_id 앞 8자 = 날짜)."""
    B = B.copy()
    _g = B["game_id"].astype(str)
    B["날짜"] = _g.str[:4] + "-" + _g.str[4:6] + "-" + _g.str[6:8]
    mid = PST.split_date(B["날짜"])
    h = []
    for part in (B[B["날짜"] <= mid], B[B["날짜"] > mid]):
        g = part.groupby(["pitcher_name", "field_team"])["유형"].agg(
            볼넷="size", 제구실패=lambda s: int((s == "제구실패").sum()))
        g["제구실패%"] = g["제구실패"] / g["볼넷"] * 100
        h.append(g)
    return {"기준": mid, "결과": PST.test(h[0], h[1], "제구실패%", "볼넷", scale=100.0, min_n=min_n, kind="rate")}


# ───────────────────────────────────────────── 2부 ② 회피 상황 검증(모든 타석 · 초구)
def first_pitch_table(d, season):
    """모든 타석의 초구(0-0) — 존 여부 · 상황 · 지금 타자와 다음 타자의 OPS."""
    p = EZ._prep(d, season=season, verbose=False)
    for c in ("pa_no", "on_1b", "on_2b", "on_3b", "balls_pre", "strikes_pre"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    res = p.groupby(["game_id", "pa_no"])["pa_result"].transform("last").fillna("").astype(str)
    # 12-04 사용자 6 — 고의4구 타석은 빼되, 2-0 · 3-0 · 3-1 에서 준 고의4구(규칙상 볼넷 — 초구는 실제로 던진 공)는 남김(예전엔 '고의' 글이 있으면 모두 뺌)
    _bbk = p.loc[R12.ibb_bb_mask(p, SS.IBB_AS_BB).to_numpy(), ["game_id", "pa_no"]]
    _keep = pd.MultiIndex.from_frame(p[["game_id", "pa_no"]]).isin(pd.MultiIndex.from_frame(_bbk))
    p = p[~res.str.contains("고의", na=False).to_numpy() | _keep]
    f = p[(p.balls_pre == 0) & (p.strikes_pre == 0)].drop_duplicates(["game_id", "pa_no"])
    t = f[["game_id", "pa_no", "on_1b", "on_2b", "on_3b", "batter_name", "bat_team", "bat_order", "zone_loose"]].copy()
    # 참고 신호 — 2스트라이크 전 모든 공의 존 비율(카운트가 섞이지만 대조군과의 차이로 상쇄)
    z2 = p[p.strikes_pre < 2].groupby(["game_id", "pa_no"])["zone_loose"].mean().rename("존2S전")
    t = t.merge(z2.reset_index(), on=["game_id", "pa_no"], how="left")
    t = WT.attach_next_batter(t, d, season=season)
    t = t.dropna(subset=["OPS차"])
    t["1루빔"] = t.on_1b.fillna(0) == 0
    t["득점권"] = (t.on_2b.fillna(0) > 0) | (t.on_3b.fillna(0) > 0)
    t["존"] = t["zone_loose"].astype(float)
    t["약함"] = t["OPS차"] > 0
    return t


def _cl_mean_diff(x, g_col="game_id"):
    """약함 − 강함 의 존 비율 차와 경기 묶음 SE(선형화)."""
    a, b = x[x["약함"]], x[~x["약함"]]
    pa, pb = a["존"].mean(), b["존"].mean()
    # 영향 함수: 각 타석이 차이에 미치는 몫 → 경기별 합의 분산
    inf = np.where(x["약함"], (x["존"] - pa) / len(a), -(x["존"] - pb) / len(b))
    s = pd.Series(inf, index=x.index).groupby(x[g_col]).sum()
    G = len(s)
    se = math.sqrt(G / max(G - 1, 1) * float((s ** 2).sum()))
    return pa - pb, se, s


def avoid_check(t, col="존"):
    """1루 빔 + 득점권(회피 조건) vs 1루 주자 있음(대조) — 약한 다음 타자 앞 존 비율 차와 그 차이(DiD).
    col="존" 초구(판정에 씀) · "존2S전" 2스트라이크 전 모든 공(참고)."""
    t = t.dropna(subset=[col]).copy()
    t["존"] = t[col].astype(float)
    A = t[t["1루빔"] & t["득점권"]]
    C = t[~t["1루빔"]]
    da, se_a, sa = _cl_mean_diff(A)
    dc, se_c, sc = _cl_mean_diff(C)
    s = pd.concat([sa, -sc], axis=1).fillna(0).sum(axis=1)       # 같은 경기의 두 몫은 함께 움직임
    G = len(s)
    se = math.sqrt(G / max(G - 1, 1) * float((s ** 2).sum()))
    rows = [{"상황": "1루 빔 + 득점권(회피 조건)", "타석": len(A), "약함 존%": A[A["약함"]]["존"].mean() * 100,
             "강함 존%": A[~A["약함"]]["존"].mean() * 100, "차(%p)": da * 100, "SE": se_a * 100},
            {"상황": "1루 주자 있음(대조)", "타석": len(C), "약함 존%": C[C["약함"]]["존"].mean() * 100,
             "강함 존%": C[~C["약함"]]["존"].mean() * 100, "차(%p)": dc * 100, "SE": se_c * 100},
            {"상황": "차이의 차이(DiD)", "타석": len(A) + len(C), "약함 존%": np.nan, "강함 존%": np.nan,
             "차(%p)": (da - dc) * 100, "SE": se * 100}]
    r = pd.DataFrame(rows)
    r["÷SE"] = r["차(%p)"] / r["SE"]
    return r


def avoid_verdict(r, season, what="초구 존%"):
    x = r.iloc[2]
    z = x["÷SE"]
    head = f"{season} {what} — 회피 조건에서 약한 다음 타자 앞 {r.iloc[0]['차(%p)']:+.2f}%p, 대조 {r.iloc[1]['차(%p)']:+.2f}%p → DiD {x['차(%p)']:+.2f} ± {x['SE']:.2f}%p ({z:+.3f} SE)"
    if z <= -2:
        return head + " → 회피 조건에서만 존에 덜 넣음: 상황 기준(B)의 '회피' 가정이 투수 행동과 맞음"
    if z >= 2:
        return head + " → 반대로 움직임: 회피 가정이 맞지 않음(수정 필요)"
    return head + " → 구분 안 됨: 약한 다음 타자 앞에서 존에 덜 넣는다는 증거 없음 — '회피' 는 상황 이름표로만 읽을 것"


# ───────────────────────────────────────────── 3부 ③ Stuff+ 예측력
def stuff_forward(p, min_sw=100, plus=False):
    """p: 한 시즌 투구(기준 날짜까지). 앞 반으로 학습한 기대 헛스윙률 vs 뒤 반 실제.
    plus=True(11-16) — 헛스윙+(헛스윙 + 빗맞은 타구) 목표 모델 · 실제 헛스윙+ 로 같은 시험."""
    yc, pc_, mk = ("is_whiff_p", "p_whiffp_stuff", "stuff+") if plus else ("is_whiff", "p_whiff_stuff", "stuff")
    dates = p["game_date"].astype(str)
    mid = PST.split_date(dates)
    p1, p2 = p[dates <= mid], p[dates > mid]
    sc, scores, _ = A.whiff_model(p1, verbose=False)
    sw1 = sc[sc["is_swing"] == 1].dropna(subset=[pc_])
    g1 = sw1.groupby(["pitcher_name", "field_team"]).agg(n1=(yc, "size"), v1=(yc, "mean"),
                                                         stuff=(pc_, "mean"))
    x2 = A.prepare(p2)
    sw2 = x2[x2["is_swing"] == 1]
    g2 = sw2.groupby(["pitcher_name", "field_team"]).agg(n2=(yc, "size"), v2=(yc, "mean"))
    m = g1.join(g2, how="inner")
    m = m[(m.n1 >= min_sw) & (m.n2 >= min_sw)].copy()
    lg = float(sw1[yc].mean())
    s2 = lg * (1 - lg) / m.n1
    tau2 = max(float(np.average((m.v1 - lg) ** 2, weights=m.n1) - np.average(s2, weights=m.n1)), 0.0)
    m["당김"] = lg + tau2 / (tau2 + s2) * (m.v1 - lg)
    w = m.n2 / m.n2.sum()
    e = {"리그": (m.v2 - lg) ** 2, "실제(당김)": (m.v2 - m["당김"]) ** 2, "Stuff": (m.v2 - m["stuff"]) ** 2}
    rows = []
    for a_, b_ in (("리그", "Stuff"), ("리그", "실제(당김)"), ("실제(당김)", "Stuff")):
        d = e[a_] - e[b_]
        md = float((w * d).sum())
        se = math.sqrt(float((w ** 2 * (d - md) ** 2).sum()) * len(m) / max(len(m) - 1, 1))
        rows.append({"비교": f"{a_} − {b_} (양수 = 뒤가 나음)", "오차² 차": md, "SE": se, "÷SE": md / se if se > 0 else np.nan})
    summ = pd.DataFrame(rows)
    info = {"기준": mid, "투수": len(m), "목표": "헛스윙+" if plus else "헛스윙", "AUC(앞 반 교차검증)": scores.get(mk, {}).get("AUC"),
            "상관 Stuff ↔ 뒤 실제": float(np.corrcoef(m.stuff, m.v2)[0, 1]),
            "상관 앞 실제 ↔ 뒤 실제": float(np.corrcoef(m.v1, m.v2)[0, 1]),
            "오차²": {k: float((w * v).sum()) for k, v in e.items()}}
    return {"요약": summ, "정보": info, "투수": m.reset_index()}


def stuff_verdict(r):
    s, i = r["요약"], r["정보"]
    z1 = s.iloc[0]["÷SE"]
    z3 = s.iloc[2]["÷SE"]
    head = (f"투수 {i['투수']}명(반 시즌 스윙 100 이상) · 상관: Stuff ↔ 뒤 실제 {i['상관 Stuff ↔ 뒤 실제']:+.3f}, "
            f"앞 실제 ↔ 뒤 실제 {i['상관 앞 실제 ↔ 뒤 실제']:+.3f} · 리그 − Stuff {z1:+.3f} SE · 실제(당김) − Stuff {z3:+.3f} SE")
    if z1 < 2:
        return head + " → Stuff+ 가 리그 평균보다 낫다고 말할 수 없음(수정 필요)"
    if z3 >= 2:
        return head + " → Stuff+ 가 앞날 헛스윙을 맞히고, 실제 헛스윙 기록(당김)보다도 나음 — 순위에 정보 있음"
    if z3 <= -2:
        return head + " → Stuff+ 에 정보는 있지만 실제 헛스윙 기록(당김)이 더 잘 맞힘 — Stuff+ 는 '공 자체' 몫으로만 읽을 것"
    return head + " → Stuff+ 에 정보 있음 · 실제 헛스윙 기록(당김)과는 구분 안 됨"

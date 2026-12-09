"""
카운트 역전 — 유리한 카운트를 지나고도 뒤집힌 타석
==================================================

타석 중 한 번이라도 어떤 카운트를 **지나간** 타석을 모아, 그 뒤 결과를 봅니다.

    타자 쪽   3-0(덤으로 2-0 · 3-1)까지 갔는데 아웃당한 타석
    투수 쪽   0-2(덤으로 1-2)까지 잡아 놓고 출루를 허용한 타석

12개 카운트 전부의 리그 표를 내고, 선수별 순위는 위 카운트로 냅니다.

정의
----
  지나간 카운트   투구 전 카운트. 수집 데이터의 balls/strikes 는 투구 **후** 값이라
                 타석 안에서 한 칸 밀어 복원합니다 — 첫 투구 전은 0-0, 그다음은 직전
                 투구의 결과 카운트. 마지막 투구의 결과(4볼·3스트라이크)는 카운트가 아닙니다.
                 12-04 사용자 ㉠ — 볼넷으로 바꾼 고의4구(`_2_rule1202.view` 의 'IBB볼넷' 표시)는 그 고의4구를 준 카운트도 지나간 카운트로 셈:
                 3-0 에서 고의4구를 받은 타석은 3-0 도달 · 결과 출루(2-0 · 3-0 · 3-1 고의4구는 2번 셀이 볼넷으로 바꿔 넘김 — 출루로 셈).
  출루 (투수 허용) 안타 · 볼넷 · 사구. 실책·야수선택 출루는 투수 책임이 아니라 뺍니다.
  아웃 (타자)     타자가 루에 못 남은 것 — 땅볼·뜬공·삼진·병살·희생플라이.
                 실책·야수선택 출루는 출루도 아웃도 아닌 '나머지' 입니다.
  제외            희생번트(작전)·고의4구(카운트가 없음)·타격방해 타석. 12-04 — 2-0 · 3-0 · 3-1 에서 준 고의4구는 2번 셀이 볼넷으로 바꿔 넘김(12-02 규칙 · `_2_rule1202`) → 남은 고의4구만 뺌.

선수 신원은 코드로 묶고 표시이름은 동명이인만 코드 뒷자리를 붙입니다(_1_namecheck).

사용:
    import _paths, pandas as pd
    import _2_count_flip as CF
    d = pd.read_csv("kbo_all_regular.csv", low_memory=False)
    out = CF.run_all(d, season="2026", team="LG", base_dir=_paths.OUT)
    out["리그"] · out["타자"] · out["투수"] · out["타자_LG"] · out["투수_LG"]
"""

import os
import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _2_rule1202 as R12          # 12-04 사용자 6 — 타석 도중 투수 교체 타석(`mid_change`)은 뺌(투수별 표에 두 투수 공이 섞이지 않게)
import _3_kbo_offense as O         # 12-04 — `build` 안에 있던 import 를 맨 위로(계산 지문이 따라가게 — 규칙 10)

COUNTS = [(b, s) for b in range(4) for s in range(3)]
LABEL = {c: f"{c[0]}-{c[1]}" for c in COUNTS}
BAT_FAV = [(3, 0), (2, 0), (3, 1)]          # 타자 유리 — 아웃당하면 역전
PIT_FAV = [(0, 2), (1, 2)]                  # 투수 유리 — 출루 허용하면 역전
OUT_EVT = ("OUT", "SO", "GIDP", "TP", "SF")
RATE = {"출루": "출루율", "아웃": "아웃률"}
EXCLUDE_EVT = ("SH", "CI")


def _col(c):
    return f"c{c[0]}{c[1]}"


def reached_counts(d):
    """타석별 '지나간 카운트' 플래그. 반환: DataFrame[game_id, pa_no, c00 … c32]."""
    nop = None
    if "IBB볼넷" in d.columns:                                    # 12-04 ㉠ — 볼넷으로 바꾼 2-0 · 3-0 · 3-1 고의4구 결과 줄(`_2_rule1202.view` 가 붙인 표시)의 카운트
        y = d.loc[d["IBB볼넷"].fillna(False).astype(bool), ["game_id", "pa_no", "balls", "strikes"]].copy()   #   그 줄은 마지막 공(볼) 줄이거나 공 없는 줄 — 고의4구를 준 카운트(4볼 전)라 실제로 지나간 카운트
        for c in ("pa_no", "balls", "strikes"):
            y[c] = pd.to_numeric(y[c], errors="coerce")
        y = y[y.pa_no.notna() & (y.balls < 4) & (y.strikes < 3)]
        y["pa_no"] = y["pa_no"].astype(int)
        nop = y
    x = d[["game_id", "pa_no", "pitch_no_in_pa", "balls", "strikes"]].copy()
    for c in ("pa_no", "pitch_no_in_pa", "balls", "strikes"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=["pa_no", "pitch_no_in_pa"])
    x["pa_no"] = x["pa_no"].astype(int)
    x = x.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = x.groupby(["game_id", "pa_no"], sort=False)
    x["_last"] = x["pitch_no_in_pa"] == g["pitch_no_in_pa"].transform("max")
    keys = g.size().reset_index()[["game_id", "pa_no"]]

    # 마지막 투구를 뺀 투구들의 '투구 후' 카운트 = 다음 투구의 '투구 전' 카운트
    mid = x[~x["_last"] & (x["balls"] < 4) & (x["strikes"] < 3)].copy()
    if nop is not None and len(nop):
        mid = pd.concat([mid, nop[["game_id", "pa_no", "balls", "strikes"]]], ignore_index=True)
    for c in COUNTS:
        mid[_col(c)] = (mid["balls"] == c[0]) & (mid["strikes"] == c[1])
    cols = [_col(c) for c in COUNTS]
    flags = mid.groupby(["game_id", "pa_no"])[cols].max().reset_index()
    out = keys.merge(flags, on=["game_id", "pa_no"], how="left")
    for c in cols:
        out[c] = out[c].eq(True)             # NaN(투구 1개짜리 타석) → False
    out["c00"] = True                        # 첫 투구 전은 늘 0-0
    return out


def build(d, season=None, verbose=True):
    """타석 하나 = 한 행. 지나간 카운트 플래그 + 결과 + 타자·투수(코드 기준 표시이름).
    12-04 사용자 6 — 타석 도중 투수 교체 타석은 뺌(희생번트 · 고의4구 · 타격방해처럼)."""
    p = d
    if season is not None:
        s = [season] if isinstance(season, (str, int)) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(v) for v in s])]
    pa = O.pa_table(p, verbose=False)
    pa = _nc.attach(pa, ("batter", "pitcher"))
    pa["pa_no"] = pd.to_numeric(pa["pa_no"], errors="coerce").astype(int)
    t = pa[["game_id", "pa_no", "bat_team", "field_team", "batter_code", "batter_label",
            "pitcher_code", "pitcher_label", "evt", "is_hit", "pa_result"]].copy()
    t = t.rename(columns={"batter_label": "타자", "pitcher_label": "투수"})
    t = t.merge(reached_counts(p), on=["game_id", "pa_no"], how="left")
    for c in COUNTS:
        t[_col(c)] = t[_col(c)].eq(True)

    full = t["pa_result"].fillna("")
    mid = R12.mid_mask(t, R12.mid_change(p))                       # 12-04 사용자 6
    drop = t["evt"].isin(EXCLUDE_EVT) | full.str.contains("고의4구", regex=False) | mid
    n0 = len(t)
    t = t[~drop].copy()
    t["출루"] = (t["is_hit"].astype(bool) | t["evt"].isin(["BB", "HBP"])).astype(int)
    t["안타"] = t["is_hit"].astype(int)
    t["볼넷"] = t["evt"].eq("BB").astype(int)
    t["삼진"] = t["evt"].eq("SO").astype(int)
    t["아웃"] = t["evt"].isin(OUT_EVT).astype(int)
    if verbose:
        print(f"타석 {n0:,} → 희생번트·고의4구·타격방해 · 타석 도중 투수 교체({int(mid.sum()):,}, 12-04) 제외 {len(t):,}  "
              f"(3-0 도달 {int(t[_col((3, 0))].sum()):,} · 0-2 도달 {int(t[_col((0, 2))].sum()):,})")
    return t


# ------------------------------------------------------------ 집계
def league(t):
    """카운트별 리그 표 — 그 카운트를 지난 타석의 결과 분포."""
    rows = []
    for c in COUNTS:
        g = t[t[_col(c)]]
        n = len(g)
        if not n:
            continue
        rows.append({"카운트": LABEL[c], "도달타석": n,
                     "출루": int(g.출루.sum()), "출루율": round(g.출루.mean(), 3),
                     "안타율": round(g.안타.mean(), 3), "볼넷률": round(g.볼넷.mean(), 3),
                     "아웃": int(g.아웃.sum()), "아웃률": round(g.아웃.mean(), 3),
                     "삼진률": round(g.삼진.mean(), 3)})
    return pd.DataFrame(rows)


def _per(t, who, team_col, counts, stat, min_n):
    """선수별 — counts 각각에 대해 도달·stat 합·비율. min_n 은 첫 번째 카운트 기준."""
    lg = {c: float(t.loc[t[_col(c)], stat].mean()) for c in counts}
    base = t.groupby([who, team_col]).size().rename("타석").reset_index()
    for c in counts:
        g = t[t[_col(c)]].groupby([who, team_col])[stat].agg(["size", "sum"]).reset_index()
        lab = LABEL[c]
        g = g.rename(columns={"size": f"{lab}_도달", "sum": f"{lab}_{stat}"})
        base = base.merge(g, on=[who, team_col], how="left")
        base[f"{lab}_도달"] = base[f"{lab}_도달"].fillna(0).astype(int)
        base[f"{lab}_{stat}"] = base[f"{lab}_{stat}"].fillna(0).astype(int)
        base[f"{lab}_{RATE[stat]}"] = (base[f"{lab}_{stat}"] / base[f"{lab}_도달"].replace(0, np.nan)).round(3)
    first = LABEL[counts[0]]
    base = base[base[f"{first}_도달"] >= min_n].copy()
    base[f"{first}_리그{RATE[stat]}"] = round(lg[counts[0]], 3)
    base[f"{first}_차이"] = (base[f"{first}_{RATE[stat]}"] - lg[counts[0]]).round(3)
    return base


def by_batter(t, counts=BAT_FAV, min_n=10):
    """타자별 — 유리한 카운트를 지나고 아웃당한 타석. 3-0 아웃 수 → 아웃률 순."""
    g = _per(t, "타자", "bat_team", counts, "아웃", min_n)
    first = LABEL[counts[0]]
    return (g.rename(columns={"bat_team": "팀"})
             .sort_values([f"{first}_아웃", f"{first}_아웃률"], ascending=[False, False])
             .reset_index(drop=True))


def by_pitcher(t, counts=PIT_FAV, min_n=10):
    """투수별 — 유리한 카운트를 잡고도 출루를 허용한 타석. 0-2 출루 수 → 출루율 순."""
    g = _per(t, "투수", "field_team", counts, "출루", min_n)
    first = LABEL[counts[0]]
    return (g.rename(columns={"field_team": "팀"})
             .sort_values([f"{first}_출루", f"{first}_출루율"], ascending=[False, False])
             .reset_index(drop=True))


def by_team(t):
    """팀별 — 타자(3-0 아웃률)와 투수(0-2 출루율)."""
    b = t[t[_col((3, 0))]].groupby("bat_team").아웃.agg(["size", "mean"]).reset_index()
    b.columns = ["팀", "3-0_도달", "3-0_아웃률"]
    p = t[t[_col((0, 2))]].groupby("field_team").출루.agg(["size", "mean"]).reset_index()
    p.columns = ["팀", "0-2_도달", "0-2_출루율"]
    out = b.merge(p, on="팀", how="outer")
    for c in ("3-0_아웃률", "0-2_출루율"):
        out[c] = out[c].round(3)
    return out.sort_values("3-0_아웃률").reset_index(drop=True)


def run_all(d, season="2026", team="LG", base_dir=".", min_n=10, verbose=True):
    """리그·타자·투수·팀 표를 만들고 CSV 로 씁니다."""
    t = build(d, season=season, verbose=verbose)
    out = {"타석": t, "리그": league(t),
           "타자": by_batter(t, min_n=min_n), "투수": by_pitcher(t, min_n=min_n),
           "팀별": by_team(t)}
    out[f"타자_{team}"] = out["타자"][out["타자"].팀 == team].reset_index(drop=True)
    out[f"투수_{team}"] = out["투수"][out["투수"].팀 == team].reset_index(drop=True)

    os.makedirs(base_dir, exist_ok=True)
    suf = f"_{season}" if season else ""
    for k in ("리그", "타자", "투수", "팀별"):
        out[k].to_csv(os.path.join(base_dir, f"카운트역전_{k}{suf}.csv"),
                      index=False, encoding="utf-8-sig")
    if verbose:
        print(f"  타자 {len(out['타자'])}명(3-0 도달 {min_n}회 이상) · "
              f"투수 {len(out['투수'])}명(0-2 도달 {min_n}회 이상) → 카운트역전_*.csv 4개")
    return out

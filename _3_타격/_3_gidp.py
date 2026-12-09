"""
기회중립 병살 (Opportunity-Neutral GIDP)
========================================
"주자가 있었다면 병살이었을 땅볼"을 추정해 병살 성향을 비교합니다.

    import _3_gidp as G
    G.report(d, season="2026", team="LG")

왜 필요한가
----------
기록상 병살타는 **1루에 주자가 있고 2아웃 미만**일 때만 나옵니다. 그래서
같은 타구를 쳐도 상황에 따라 기록이 달라집니다.

    1번 타자   이닝 선두로 서는 일이 많아 병살 기회 자체가 적습니다.
               (2026 LG 실측: 1번 무주자 61.3%)
    4번 타자   앞에 주자가 자주 있어 기회가 많습니다.

GDP / GDP_OPP(병살률)로 보정하면 되지만, 기회가 적은 타자는 분모가 작아
비율이 크게 튑니다. 그래서 **타구 자체**를 세는 쪽이 안정적입니다.

방법
----
① 실제 병살 기회(1루주자 有 · 2아웃 미만)에서 야수별 병살 성립 확률을 구합니다.

       P(병살 | 유격수 땅볼) 은 P(병살 | 투수 땅볼) 보다 훨씬 높습니다.

② 기회가 없던 땅볼에 그 확률을 곱해 '숨은 병살'을 추정합니다.
③ 실제 병살 + 숨은 병살 = 기회중립 병살.

병살 기회에 넣는 타구
--------------------
땅볼 아웃뿐 아니라 **실책 출루·야수선택 출루도 포함**합니다. 실책이 없었다면
아웃이었을 타구이고, 야수선택은 선행주자를 잡은 것이므로 둘 다 '병살이 될 수
있었던 땅볼'입니다.

    포함  땅볼 아웃 / 병살타('병살타로 출루' 포함) / 삼중살 / 야수선택 출루 / 땅볼 실책 출루
          (옵션) 내야안타
    제외  번트 계열 — 작전 수행이지 타자의 스윙 결과가 아닙니다 (B2, 원문 전체로 판정)
          '병살 실책으로 출루' — 실책은 변수라 분석 제외 (C4, 엔진 GDP 와 같은 정의)
          뜬공·직선타 — 규칙 9.02⒜⒄[주1] 상 병살타가 아닙니다

⚠️ 한계 두 가지
--------------
타구 속도·각도가 없습니다. 같은 유격수 땅볼이라도 강한 타구와 느린 땅볼은
병살 확률이 완전히 다른데, 우리 데이터에는 투구 트래킹만 있고 타구 트래킹이
없습니다. 야수 위치만으로 근사합니다.

타자 주력이 빠집니다. 발이 빠르면 같은 타구에서도 병살을 덜 당합니다.
좌타는 1루에 가까워 유리하므로 stance 로 보정하지만, 주력 자체는 못 잡습니다.

그래서 **절대값이 아니라 선수 간 비교로** 읽으세요.
"""

import re

import numpy as np
import pandas as pd

from _1_outcomes import is_gidp_model, is_bunt

# 내야수만. 외야수가 잡힌 타구는 땅볼 병살 대상이 아닙니다.
POS = ("유격수", "2루수", "3루수", "1루수", "투수", "포수")
_POS_RE = re.compile("|".join(POS))

# 병살이 될 수 있었던 땅볼인가
SCOPE = ("땅볼", "병살", "삼중살", "야수선택")
# 번트는 작전 수행이라 제외합니다 — 원문 전체(괄호 포함)로 봅니다(_1_outcomes.is_bunt).
EXCLUDE = ("희생",)
# 병살 정의는 엔진의 분석용 GDP 와 같습니다(C4): 'N루수 병살타로 출루'
# (주자 2명 아웃·타자 1루)는 병살, '병살 실책으로 출루'(제2아웃 송구 실책) 6건은
# 실책이 변수라 병살에도 기회에도 넣지 않고 타석째 뺍니다.


def _core(text):
    """'이름 : 결과 (부연)' -> 괄호 없는 결과 부분."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\(.*?\)", "", text.split(":", 1)[-1]).strip()


def _fielder(core):
    """타구를 처리한 야수. '투수 맞고 유격수 병살타' 는 유격수입니다."""
    m = _POS_RE.findall(core)
    return m[-1] if m else None


def ground_balls(d, season=None, include_infield_hit=True, verbose=True):
    """병살이 될 수 있었던 땅볼 하나 = 한 행."""
    p = d
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(x) for x in s])]
    p = p.copy()
    for c in ("pa_no", "pitch_no_in_pa", "outs", "on_1b", "on_2b", "on_3b"):
        if c in p.columns:
            p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["pa_no", "pitch_no_in_pa"])
    p = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = p.groupby(["game_id", "pa_no"], sort=False)

    first, last = g.first(), g.last()
    t = pd.DataFrame({
        "game_id": first.index.get_level_values(0),
        "pa_no": first.index.get_level_values(1),
        "타자": last["batter_name"].values,
        "팀": first["bat_team"].values,
        "stance": first["stance"].values if "stance" in first.columns else "",
        "타순": first["bat_order"].values if "bat_order" in first.columns else np.nan,
        "outs": first["outs"].values,
        "on_1b": first["on_1b"].fillna(0).values,
        "pa_result": pd.Series(last["pa_result"].values).fillna("").values,
    })
    if "batter_code" in last.columns:
        t["code"] = last["batter_code"].values

    t["core"] = t.pa_result.map(_core)
    kw = t.core.str.contains("|".join(SCOPE), na=False)
    if include_infield_hit:
        kw = kw | t.core.str.contains("내야안타", na=False)
    _bunt = t.pa_result.map(is_bunt)
    _dp_err = (t.core.str.contains("병살", na=False)
               & t.core.str.contains("실책", na=False))
    t = t[kw & ~t.core.str.contains("|".join(EXCLUDE), na=False) & ~_bunt & ~_dp_err]

    t["야수"] = t.core.map(_fielder)
    t = t[t.야수.notna()]

    t["병살"] = t.pa_result.map(is_gidp_model).astype(int)
    # 1루에 주자가 있고 2아웃 미만일 때만 병살이 성립합니다.
    t["기회"] = ((t.on_1b > 0) & (t.outs < 2)).astype(int)
    t["stance"] = t.stance.fillna("").replace("", "?")

    if verbose:
        print(f"땅볼 {len(t):,}  (기회 {int(t.기회.sum()):,} / "
              f"병살 {int(t.병살.sum()):,})")
        print(f"내야안타 포함: {include_infield_hit}")
    return t.reset_index(drop=True)


def dp_rates(gb, by_stance=True, min_n=50, verbose=True):
    """실제 병살 기회에서의 야수별 병살 성립 확률."""
    opp = gb[gb.기회 == 1]
    keys = ["야수"] + (["stance"] if by_stance else [])
    r = opp.groupby(keys).agg(기회=("병살", "size"),
                              병살=("병살", "sum")).reset_index()
    r["병살률"] = (r.병살 / r.기회).round(4)

    # 표본이 얇으면 stance 를 합쳐서 물러납니다.
    fb = opp.groupby("야수").병살.mean()
    r["사용률"] = np.where(r.기회 >= min_n, r.병살률,
                        r.야수.map(fb).round(4))
    r["표본부족"] = r.기회 < min_n
    if verbose:
        print(f"\n야수별 병살 성립 확률 (기회 {len(opp):,}건 기준)")
        print(r.sort_values("사용률", ascending=False).to_string(index=False))
    return r


def neutral(gb, rates, by_stance=True, min_gb=50):
    """타자별 기회중립 병살.

        숨은병살   기회가 없던 땅볼 × 그 야수의 병살 확률
        중립병살   실제 병살 + 숨은 병살
        중립병살률 중립병살 / 전체 땅볼.  이게 비교용 지표입니다.
    """
    keys = ["야수"] + (["stance"] if by_stance else [])
    m = rates.set_index(keys)["사용률"]
    idx = (pd.MultiIndex.from_frame(gb[keys]) if by_stance
           else pd.Index(gb.야수))
    gb = gb.assign(p=m.reindex(idx).values)
    gb["p"] = gb.p.fillna(gb.p.mean())
    # 기회가 있었던 땅볼은 실제 결과가 이미 있으므로 추정하지 않습니다.
    gb["숨은"] = np.where(gb.기회 == 1, 0.0, gb.p)

    g = (gb.groupby(["타자", "팀"])
           .agg(땅볼=("병살", "size"), 기회=("기회", "sum"),
                실제병살=("병살", "sum"), 숨은병살=("숨은", "sum"))
           .reset_index())
    g = g[g.땅볼 >= min_gb]
    g["숨은병살"] = g.숨은병살.round(3)
    g["중립병살"] = (g.실제병살 + g.숨은병살).round(3)
    g["중립병살률%"] = (g.중립병살 / g.땅볼 * 100).round(2)
    g["실제병살률%"] = np.where(g.기회 > 0,
                            (g.실제병살 / g.기회 * 100).round(2), np.nan)
    g["기회%"] = (g.기회 / g.땅볼 * 100).round(2)
    return g.sort_values("중립병살률%", ascending=False).reset_index(drop=True)


def by_fielder(gb):
    """야수별 분포. 어디로 치느냐가 병살을 좌우합니다."""
    g = gb.groupby("야수").agg(땅볼=("병살", "size"), 기회=("기회", "sum"),
                             병살=("병살", "sum")).reset_index()
    g["비중%"] = (g.땅볼 / g.땅볼.sum() * 100).round(2)
    g["기회당병살%"] = np.where(g.기회 > 0,
                            (g.병살 / g.기회 * 100).round(2), np.nan)
    return g.sort_values("기회당병살%", ascending=False)


def by_order(gb, rates, by_stance=True):
    """타순별. 1번이 기회가 적고 4번이 많아야 정상입니다."""
    keys = ["야수"] + (["stance"] if by_stance else [])
    m = rates.set_index(keys)["사용률"]
    idx = (pd.MultiIndex.from_frame(gb[keys]) if by_stance
           else pd.Index(gb.야수))
    gb = gb.assign(p=m.reindex(idx).values)
    gb["p"] = gb.p.fillna(gb.p.mean())
    gb["숨은"] = np.where(gb.기회 == 1, 0.0, gb.p)
    o = pd.to_numeric(gb.타순, errors="coerce")
    g = (gb.assign(타순=o).dropna(subset=["타순"])
           .groupby(gb.assign(타순=o).타순.astype("Int64"))
           .agg(땅볼=("병살", "size"), 기회=("기회", "sum"),
                실제병살=("병살", "sum"), 숨은병살=("숨은", "sum"))
           .reset_index())
    g["숨은병살"] = g.숨은병살.round(3)
    g["기회%"] = (g.기회 / g.땅볼 * 100).round(2)
    g["중립병살"] = (g.실제병살 + g.숨은병살).round(3)
    g["중립병살률%"] = (g.중립병살 / g.땅볼 * 100).round(2)
    return g


def report(d, season="2026", team=None, min_gb=50, top=20,
           by_stance=True, include_infield_hit=True):
    gb = ground_balls(d, season=season,
                      include_infield_hit=include_infield_hit)

    print("\n" + "=" * 76); print("① 야수별 — 어디로 치면 병살이 되나")
    print("=" * 76)
    print(by_fielder(gb).to_string(index=False))

    r = dp_rates(gb, by_stance=by_stance)

    print("\n" + "=" * 76); print("② 타순별 — 1번은 기회가 적어야 정상")
    print("=" * 76)
    print(by_order(gb, r, by_stance=by_stance).to_string(index=False))

    n = neutral(gb, r, by_stance=by_stance, min_gb=min_gb)
    print("\n" + "=" * 76)
    print(f"③ 기회중립 병살률 높은 타자 {top} — 땅볼 {min_gb} 이상")
    print("=" * 76)
    print(n.head(top).to_string(index=False))
    print(f"\n낮은 타자 {top}")
    print(n.tail(top).to_string(index=False))

    print("\n" + "=" * 76)
    print("④ 기록과 가장 어긋나는 타자 — 기회가 적어 병살이 덜 잡힌 경우")
    print("=" * 76)
    q = n[n.기회 >= 20].copy()
    q["차"] = (q["중립병살률%"] - q["실제병살률%"]).round(2)
    print(q.nsmallest(10, "차").to_string(index=False))

    if team:
        print("\n" + "=" * 76); print(f"⑤ {team}")
        print("=" * 76)
        print(n[n.팀 == team].to_string(index=False))
    return gb, r, n

"""
조정 희생플라이 · 조정 병살타 (2번 48부, 2026-11-11 사용자)
==========================================================
사용자 가치관(11-10): 병살타 · 희생플라이도 '상황이 만든 변수' — 타구가 같아도 주자가 어디 있었느냐로 기록이 갈림.
→ 결과가 아니라 **타구**를 셈: "3루에 주자가 있었다면 희생플라이였을 외야 뜬공", "1루에 주자가 있었다면 병살이었을 땅볼".

    import _3_sacfly as SF
    T = SF.table(d, season="2026")          # 타자마다 조정 병살타 · 조정 희생플라이 한 표

조정 병살타 = 11부 '기회중립 병살'(`_3_gidp`)과 **같은 계산**(실제 병살 + 기회가 없던 땅볼 × 그 야수 · 타석 방향의 병살 확률) — 여기서는 선수 코드로 묶어 옆에 붙일 뿐.

조정 희생플라이(새로 넣음) — 같은 틀
  ① 외야 뜬공 = 외야수(좌익수 · 중견수 · 우익수)가 잡은 플라이 · 희생플라이 · 파울플라이 · 라인드라이브 아웃 + 외야 '플라이 실책으로 출루'(12-04 사용자 ㉦-2).
     외야 뜬공 실책 출루는 외야 뜬공 수에 넣되, 3루 주자 기회가 있었든 없었든 실제 희생플라이로는 세지 않고 그 외야수 타구의 성립 확률만큼만 더함
     (기회 칸 0 — 그래서 야수별 성립 확률 재료 · '희생 기회' 수 · 57부 재료는 그대로). 11-11 ~ 12-04 에는 실책 출루를 아예 뺐음.
  ② 기회 = 타구가 나온 공 때 3루에 주자가 있고 2아웃 전(타석 중에 3루로 간 주자 포함). 성립 = 기록이 희생플라이(3루 주자가 태그업으로 득점).
  ③ 실제 기회에서 야수별 성립 확률 → 기회가 없던 외야 뜬공 × 그 확률 = 숨은 희생플라이.
  ④ 조정 희생플라이 = 실제 + 숨은, 조정 희생플라이율 = ÷ 외야 뜬공 전체.

⚠️ 한계 — 병살보다 훨씬 큼
  타구 깊이가 없습니다. 희생플라이는 '얼마나 깊은 뜬공인가' 가 거의 전부인데 문자중계에는 잡은 야수만 있고, 야수별 성립 확률이 서로 비슷합니다
  (2026: 우익수 0.77 · 좌익수 0.80 · 중견수 0.86 — 11-10 시험에서도 야수로는 갈리지 않았음). 그래서 지금의 조정 희생플라이는 사실상 '외야 뜬공 수 × 약 0.8' 이고,
  타자 사이 차이는 대부분 외야 뜬공을 얼마나 치느냐에서 나옵니다. 3루 주자의 발 · 외야수 어깨도 빠져 있습니다.
  2027 부터 사용자가 타구마다 직접 판정(희생 가능 / 아님)을 넣으면 그 값이 ③ 의 확률 자리에 들어가야 제 뜻이 됩니다(이중평가).
"""

import re

import numpy as np
import pandas as pd

import _3_gidp as G
import _3_walkoff as WO               # 12-04 사용자 6 — 끝내기 조건 한 함수(희생플라이 성립 확률 재료에서 끝내기 타석을 뺌)

OF = ("좌익수", "중견수", "우익수")
_OF_RE = re.compile("|".join(OF))
_FLY_RE = re.compile("플라이|라인드라이브 아웃")


def fly_balls(d, season=None, verbose=True):
    """희생플라이가 될 수 있었던 외야 뜬공 하나 = 한 행(타자 코드 · 야수 · 기회 · 희생)."""
    p = d
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(x) for x in s])]
    p = p.copy()
    for c in ("pa_no", "pitch_no_in_pa", "outs", "on_3b"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["pa_no", "pitch_no_in_pa"]).sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = p.groupby(["game_id", "pa_no"], sort=False)
    first, last = g.first(), g.last()
    t = pd.DataFrame({"game_id": first.index.get_level_values(0), "pa_no": first.index.get_level_values(1),
                      "code": last["batter_code"].values, "타자": last["batter_name"].values, "팀": first["bat_team"].values,
                      "outs": last["outs"].values, "on_3b": last["on_3b"].fillna(0).values,      # 타구가 나온 공(타석 마지막 공) 때의 상황 — 타석 중 도루 · 폭투로 3루에 간 주자 포함
                      "pa_result": pd.Series(last["pa_result"].values).fillna("").values})
    t["core"] = t.pa_result.map(G._core)
    t = t[t.core.str.contains(_FLY_RE) & t.core.str.contains(_OF_RE)]
    t["야수"] = t.core.map(lambda c: _OF_RE.findall(c)[-1])
    t["실책"] = t.core.str.contains("실책으로 출루", na=False).astype(int)            # 12-04 사용자 ㉦-2 — 외야 뜬공 실책 출루(타구 수에는 넣음)
    t["희생"] = (t.core.str.contains("희생플라이") & (t.실책 == 0)).astype(int)      # 실책 출루는 실제 희생플라이로 세지 않음
    t["기회"] = ((t.on_3b > 0) & (t.outs < 2) & (t.실책 == 0)).astype(int)          # 실책 출루는 기회 0 → `_neutral` 이 그 야수 성립 확률만큼 더함(기회가 있었든 없었든)
    t["끝내기"] = WO.mask(t, WO.drop_pas(p.reset_index(drop=True)))              # 12-05 사용자 답 ⑥ ⑦ — 새 원칙: 불확실 끝내기만 뺌(안타 아닌 끝내기 희생플라이 · 뜬공은 넣음 — 12-04 '전부 뺌'을 되돌림)
    if verbose:
        print(f"외야 뜬공 {len(t):,}(그중 외야 뜬공 실책 출루 {int(t.실책.sum())})  (기회 {int(t.기회.sum()):,} / 희생플라이 {int(t.희생.sum()):,} — 기회 밖에서 적힌 희생플라이 {int((t.희생 & (t.기회 == 0)).sum())}건)")
    return t.reset_index(drop=True)


def sf_rates(fb, min_n=50, verbose=True):
    """실제 기회(3루 주자 · 2아웃 전)에서 야수별 희생플라이 성립 확률. 표본이 min_n 미만인 야수는 전체 값.
    12-05 사용자 답 ⑥ ⑦ — '끝내기' 칸 = 불확실 끝내기(`_3_walkoff.drop_pas`)만 — 끝내기 희생플라이(3루 주자 득점)는 성립 1 로 넣음. 칸이 없으면 멈춤."""
    if "끝내기" not in fb.columns:
        raise KeyError("sacfly.sf_rates: 외야 뜬공 표에 '끝내기' 칸이 없습니다 — `fly_balls` 로 다시 만드세요(12-04)")
    opp = fb[(fb.기회 == 1) & ~fb.끝내기.astype(bool)]
    r = opp.groupby("야수").agg(기회=("희생", "size"), 희생플라이=("희생", "sum")).reset_index()
    r["성립률"] = (r.희생플라이 / r.기회).round(4)
    r["사용률"] = np.where(r.기회 >= min_n, r.성립률, round(float(opp.희생.mean()), 4) if len(opp) else np.nan)
    if verbose:
        print(f"\n야수별 희생플라이 성립 확률 (기회 {len(opp):,}건 · 전체 {opp.희생.mean():.3f} — 불확실 끝내기 기회 {int(((fb.기회 == 1) & fb.끝내기.astype(bool)).sum())}건은 재료에서 뺌)")
        print(r.to_string(index=False))
    return r


def _neutral(x, hit, p):
    """타구 표(code · 기회 · hit 열) + 타구마다 확률 p → 선수 코드마다 타구 · 기회 · 실제 · 숨은 · 조정."""
    x = x.assign(_p=p)
    x["_숨은"] = np.where(x.기회 == 1, 0.0, x._p)          # 기회가 있었던 타구는 실제 결과가 있으므로 추정하지 않음
    g = x.groupby("code").agg(타구=(hit, "size"), 기회=("기회", "sum"), 실제=(hit, "sum"), 숨은=("_숨은", "sum"))
    g["조정"] = g.실제 + g.숨은
    return g


def table(d, season="2026", min_gb=0, verbose=True, sf_judge=None):
    """타자(선수 코드)마다 조정 병살타 · 조정 희생플라이 한 표. season = 한 시즌 또는 목록(확률은 그 시즌들에서).
    sf_judge(2027 ~ 사용자 직접 판정 자리, 12-04 — 50부 `B24_JUDGE` 와 같은 꼴) = 표(칸 game_id · pa_no · 확률 0 ~ 1) — 있는 외야 뜬공은 야수별 성립 확률 대신 그 값(실제 기회 타구는 그대로 실제 결과).
    열: 타자 · 팀 · 땅볼 · 병살 기회 · 실제 병살 · 조정 병살 · 조정 병살률% · 실제 병살률% / 외야 뜬공 · 희생 기회 · 실제 희생플라이 · 조정 희생플라이 · 조정 희생플라이율% · 실제 성립률%."""
    gb = G.ground_balls(d, season=season, verbose=verbose)
    r = G.dp_rates(gb, by_stance=True, verbose=verbose)
    m = r.set_index(["야수", "stance"])["사용률"]
    p = pd.Series(m.reindex(pd.MultiIndex.from_frame(gb[["야수", "stance"]])).values)
    a = _neutral(gb, "병살", p.fillna(p.mean()).values)        # `_3_gidp.neutral` 과 같은 식(선수 코드로)
    fb = fly_balls(d, season=season, verbose=verbose)
    rf = sf_rates(fb, verbose=verbose)
    pf = fb.야수.map(rf.set_index("야수")["사용률"])
    if pf.isna().any():                                                    # 검토 — 확률이 빈 야수는 0 으로 더해지므로 멈춤
        raise ValueError(f"sacfly.table: 성립 확률이 빈 외야 뜬공 {int(pf.isna().sum())}개(야수 {sorted(set(fb.야수[pf.isna()]))})")
    if sf_judge is not None and len(sf_judge):
        jk = list(zip(sf_judge.game_id.astype(str), pd.to_numeric(sf_judge.pa_no, errors="coerce").astype(float)))
        if len(set(jk)) != len(jk) or any(n != n for _, n in jk):            # 검토 — 같은 타석 두 번 · 숫자 아닌 pa_no 는 멈춤
            raise ValueError("sf_judge: 같은 타석이 두 번이거나 pa_no 가 숫자가 아닌 줄이 있습니다")
        jv = dict(zip(jk, pd.to_numeric(sf_judge["확률"], errors="coerce").astype(float)))
        if any(not 0 <= v <= 1 for v in jv.values()):
            raise ValueError("sf_judge 의 확률은 0 ~ 1 이어야 합니다")
        k = [(str(g), float(n)) for g, n in zip(fb.game_id, fb.pa_no)]
        miss = set(jv) - set(k)
        if miss:                                                           # 검토 — 외야 뜬공 표에 없는 판정 줄은 알림
            print(f"  알림 — sf_judge {len(miss)}줄이 외야 뜬공 표에 없음(반영 안 됨): {sorted(miss)[:5]}")
        pf = pd.Series([jv.get(k_, v) for k_, v in zip(k, pf)], index=pf.index)
    b = _neutral(fb, "희생", pf.values)
    b["외야 뜬공 실책 출루"] = fb.groupby("code").실책.sum().reindex(b.index).fillna(0)
    name = pd.concat([gb[["code", "타자", "팀"]], fb[["code", "타자", "팀"]]]).groupby("code").agg(타자=("타자", "last"), 팀=("팀", "last"))
    T = name.join(a.rename(columns={"타구": "땅볼", "기회": "병살 기회", "실제": "실제 병살", "숨은": "숨은 병살", "조정": "조정 병살"}), how="left") \
            .join(b.rename(columns={"타구": "외야 뜬공", "기회": "희생 기회", "실제": "실제 희생플라이", "숨은": "숨은 희생플라이", "조정": "조정 희생플라이"}), how="left").fillna(0)
    T["조정 병살률%"] = np.where(T.땅볼 > 0, T["조정 병살"] / T.땅볼.where(T.땅볼 > 0, 1) * 100, np.nan)
    T["실제 병살률%"] = np.where(T["병살 기회"] > 0, T["실제 병살"] / T["병살 기회"].where(T["병살 기회"] > 0, 1) * 100, np.nan)
    T["조정 희생플라이율%"] = np.where(T["외야 뜬공"] > 0, T["조정 희생플라이"] / T["외야 뜬공"].where(T["외야 뜬공"] > 0, 1) * 100, np.nan)
    T["실제 성립률%"] = np.where(T["희생 기회"] > 0, T["실제 희생플라이"] / T["희생 기회"].where(T["희생 기회"] > 0, 1) * 100, np.nan)
    for c in ("땅볼", "병살 기회", "실제 병살", "외야 뜬공", "희생 기회", "실제 희생플라이", "외야 뜬공 실책 출루"):
        T[c] = T[c].astype(int)
    T = T[T.땅볼 >= min_gb]
    cols = ["타자", "팀", "땅볼", "병살 기회", "실제 병살", "조정 병살", "조정 병살률%", "실제 병살률%",
            "외야 뜬공", "희생 기회", "실제 희생플라이", "조정 희생플라이", "조정 희생플라이율%", "실제 성립률%", "외야 뜬공 실책 출루"]
    return T[cols], {"땅볼": gb, "병살 확률": r, "외야 뜬공": fb, "희생 확률": rf}


def split_half(d, season="2026", min_n=60):
    """믿을 만한가 — 홀 · 짝 경기로 나눠 타자마다 값을 따로 구했을 때 두 반쪽이 이어지는가(상관). 조정 값과 실제 값을 나란히.
    반환 표(지표 · 타자 수 · 반쪽 상관)."""
    gb = G.ground_balls(d, season=season, verbose=False); fb = fly_balls(d, season=season, verbose=False)
    r = G.dp_rates(gb, by_stance=True, verbose=False); rf = sf_rates(fb, verbose=False)
    m = r.set_index(["야수", "stance"])["사용률"]
    gb = gb.assign(p=pd.Series(m.reindex(pd.MultiIndex.from_frame(gb[["야수", "stance"]])).values).fillna(r.사용률.mean()).values)
    fb = fb.assign(p=fb.야수.map(rf.set_index("야수")["사용률"]).values)
    rows = []
    for nm, x, hit in (("병살", gb, "병살"), ("희생플라이", fb, "희생")):
        h = pd.factorize(x.game_id)[0] % 2
        A = [_neutral(x[h == k], hit, x.p[h == k].values) for k in (0, 1)]
        j = A[0].join(A[1], lsuffix="0", rsuffix="1", how="inner")
        k1 = j[(j.타구0 >= min_n // 2) & (j.타구1 >= min_n // 2)]
        rows.append((f"조정 {nm}률(÷ 타구)", len(k1), np.corrcoef(k1.조정0 / k1.타구0, k1.조정1 / k1.타구1)[0, 1] if len(k1) > 2 else np.nan))
        k2 = j[(j.기회0 >= 10) & (j.기회1 >= 10)]
        rows.append((f"실제 {nm}률(÷ 기회, 반쪽마다 기회 10 이상)", len(k2), np.corrcoef(k2.실제0 / k2.기회0, k2.실제1 / k2.기회1)[0, 1] if len(k2) > 2 else np.nan))
        if nm == "희생플라이":
            rows.append(("외야 뜬공 수(반쪽끼리)", len(k1), np.corrcoef(k1.타구0, k1.타구1)[0, 1] if len(k1) > 2 else np.nan))
    return pd.DataFrame(rows, columns=["지표", "타자 수", "반쪽 상관"])

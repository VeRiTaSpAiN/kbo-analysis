"""
병살회피 득점++ · 희생 득점++ (2번 57부, 2026-11-22 사용자) — 사용자 지표(이름 끝 ++ = 사용자가 만든 지표)
================================================================================================
기록이 아닌 **분석 지표**입니다. 분석 판에서는 병살타 · 희생플라이를 땅볼 · 뜬공으로 합치므로(엔진 · 48부),
타자가 '타구에 비해' 병살을 피한 몫(희생을 만든 몫)을 득점 단위로 따로 냅니다(노션 10번 '타석 외 기여 — 병살회피').

    import _3_dp_value as DV
    T, S, V = DV.season_table(d, eng, "2026")       # 선수 표 · 시작 상황별 리그 평균 · 기회 한 줄씩

병살회피 득점++ (시즌마다)
  기회   병살 기회 땅볼 = 11 · 48부와 같은 땅볼(`_3_gidp.ground_balls` — 땅볼 아웃 · 병살 · 야수선택 · 땅볼 실책 출루 · 내야안타,
         번트 · '병살 실책으로 출루' 제외) 가운데 타석 시작 때 1루 주자 · 2아웃 전.
         타석 중에 주자 · 아웃이 바뀐 타석(도루 · 폭투 등 — 엔진 타석표 '타석중상태변화')은 뺌(11-22 사용자 — 13부 RE24 가 타석 단위라
         타석 중 사건 값이 섞이므로).
  p      그 타구의 가능 병살 확률 — 48부 · 11부 '기회중립 병살'과 같은 잡은 야수 × 타석 방향 확률(`_3_gidp.dp_rates` 의 '사용률', 그 시즌).
  실제   13부 RE24(`_3_re24` — 그 시즌 리그 RE 표, 11-22 '3아웃 전에 끝난 반이닝만 뺌') 그대로.
         실책이 낀 땅볼(땅볼 실책 출루)은 분석 판 기준(11-22 사용자): 실제 병살 = 엔진 타석표 '병살값'(그 타구가 병살이었을 확률),
         실제 RE24 = 병살값 × A + (1 − 병살값) × B — 실책 몫은 타자에게 주지 않음.
  기대   p × A + (1 − p) × B. A · B = 그 시즌 · 그 시작 상황(1루 · 1·2루 · 1·3루 · 만루 × 0 · 1아웃)에서 병살이 된 · 안 된 땅볼의
         리그 평균 RE24(실책이 낀 땅볼은 평균에 넣지 않음).
  값     기회마다 (실제 − 기대)의 선수 합. + = 타구에 비해 병살을 피함(또는 병살이 안 된 땅볼로 더 많이 진루시킴).
         리그 합은 0 근처(상황 · 야수마다 기대가 리그 평균이라 — 확인 줄을 같이 냄).

희생 득점++ — 자리만(값은 비워 둠)
  같은 식: 3루 주자 · 2아웃 전 외야 뜬공(48부 `_3_sacfly.fly_balls` 의 기회), p = 가능 희생 확률.
  2027 직접 판정(희생 가능 / 아님)이 들어오면 계산 — 지금은 야수별 확률이 0.74 ~ 0.88 로 비슷해 사실상 외야 뜬공 수.

⚠️ 타구 속도 · 각도 · 주력이 없습니다(11부와 같은 한계) — 절대값보다 선수 사이 비교로 읽으세요.
"""
import numpy as np
import pandas as pd

import _3_gidp as G
import _3_re24 as RE
import _3_sacfly as SF
import _3_wo_expect as WOX     # 12-04 사용자 — 끝내기 안타 기대 RE24(끝내기 내야안타 병살 기회 타석)

# 시작 상황(아웃, 주자 비트 — 1 = 1루 · 2 = 2루 · 4 = 3루) → 이름. 병살 기회 = 1루 주자 · 2아웃 전.
STATE_LABEL = {(o, b): f"{o}사 {RE.BASE_LABEL[b]}" for o in (0, 1) for b in (1, 3, 5, 7)}
COLS = ["타자", "팀", "병살 기회", "실제 병살", "기대 병살(Σp)", "병살회피 득점++"]
SAC_COLS = ["타자", "팀", "희생 기회", "실제 희생플라이", "기대 희생(Σp)", "희생 득점++"]


def _key(df):
    """경기 · 타석 열쇠 — 타석 번호는 소수일 수 있음(보정으로 끼운 타석 146.5 등) → 숫자로 읽어 같은 모양 글자로."""
    return df.game_id.astype(str) + "_" + pd.to_numeric(df.pa_no, errors="coerce").astype(float).map("{:g}".format)


def opportunities(d, eng, season):
    """병살 기회 땅볼 한 줄 = 한 타석(그 시즌) — 시작 상황 · p · 실제 병살 · 실제 RE24 · 실책 여부. eng = 엔진 타석표(병살값 · 타석중상태변화).
    p = 48부 · 11부와 같은 함수(`_3_gidp.dp_rates` — 잡은 야수 × 타석 방향)를 **이 지표의 기회**로 잰 값: 타석 중 상태가 바뀐 타석은 기회에서 빼고,
    실책이 낀 땅볼은 병살값으로(실제와 같은 기준 — 그래야 야수 · 방향마다 Σp = 실제 병살, 11-22 미리 보기에서 확인)."""
    s = str(season)
    gb = G.ground_balls(d, season=s, verbose=False)
    gb["_k"] = _key(gb).values
    e = eng.assign(_k=_key(eng)).drop_duplicates("_k").set_index("_k")
    gb["_chg"] = e["타석중상태변화"].reindex(gb._k).fillna(False).astype(bool).values
    gb["실책"] = gb.core.str.contains("실책", na=False).values
    dpv = pd.to_numeric(e["병살값"].reindex(gb._k), errors="coerce").values
    gb["병살값"] = np.where(gb.실책, dpv, gb.병살.astype(float))
    n_err_nan = int((gb.실책 & (gb.기회 == 1) & gb.병살값.isna()).sum())
    gb["병살값"] = gb.병살값.fillna(0.0)                              # 엔진 타석표에 없는 실책 땅볼(드묾) — 병살 아님으로
    n_chg = int((gb._chg & (gb.기회 == 1)).sum())
    gr = gb.assign(병살=gb.병살값, 기회=np.where(gb._chg, 0, gb.기회))
    r = G.dp_rates(gr, by_stance=True, verbose=False)
    m = r.set_index(["야수", "stance"])["사용률"]                     # 48부 `_3_sacfly.table` 과 같은 찾기(표본이 얇으면 야수 전체 값)
    p = pd.Series(m.reindex(pd.MultiIndex.from_frame(gb[["야수", "stance"]])).values)
    gb["p"] = p.fillna(p.mean()).values
    gb = gb[(gb.기회 == 1) & ~gb._chg].copy()

    pa = RE.pa_states(d, season=s, verbose=False)                    # 13부와 같은 RE 표 · RE24
    tab = RE.re_table(pa, verbose=False)
    res = RE.re24(pa, tab, verbose=False)
    res = WOX.expect(res, d, s, verbose=False)  # 12-04 사용자 — 끝내기 안타는 실제 친 만큼(루타 · 득점 가치 — `_3_wo_expect` 기대 RE24, 13부 · 9 · 10 · 11번과 같은 몫)
    res = res.assign(_k=_key(res)).drop_duplicates("_k").set_index("_k")
    n0 = len(gb)
    gb = gb[gb._k.isin(res.index)].copy()
    gb["outs0"] = res.loc[gb._k, "outs"].astype(int).values
    gb["bases0"] = res.loc[gb._k, "bases"].astype(int).values
    gb["RE24 기록"] = res.loc[gb._k, "RE24"].astype(float).values         # 기록 그대로(끝내기 타석은 잘린 값)
    gb["RE24"] = res.loc[gb._k, "기대 RE24"].astype(float).values         # 12-04 — 계산은 끝내기 안타 몫을 넣은 값
    gb = gb[(gb.bases0 % 2 == 1) & (gb.outs0 < 2) & gb.RE24.notna()]  # 13부 타석표로도 1루 주자 · 2아웃 전인 타석만
    n_state = n0 - len(gb)
    gb["상황"] = [STATE_LABEL[(o, b)] for o, b in zip(gb.outs0, gb.bases0)]
    gb = gb.reset_index(drop=True)
    gb.attrs.update({"13부 타석표와 안 맞아 뺀 타석": n_state, "타석 중 상태 변화(뺌)": n_chg,
                     "실책이 낀 땅볼": int(gb.실책.sum()), "병살값이 없는 실책 땅볼(0 으로)": n_err_nan})
    return gb


def league_by_state(x):
    """시작 상황마다 리그 평균 RE24 — A(병살이 된 땅볼) · B(안 된 땅볼). 실책이 낀 땅볼은 평균에 넣지 않음."""
    c = x[~x.실책]
    g = c.groupby("상황")
    S = pd.DataFrame({"땅볼": g.size(), "병살": g.병살.sum(), "Σp": g.p.sum(),
                      "A 병살 RE24": c[c.병살 == 1].groupby("상황").RE24.mean(),
                      "B 병살 아님 RE24": c[c.병살 == 0].groupby("상황").RE24.mean()})
    S["병살률"] = S.병살 / S.땅볼
    return S.reindex([v for v in STATE_LABEL.values() if v in S.index])


def values(x, S):
    """기회마다 실제 · 기대 RE24 와 (실제 − 기대)."""
    A = x.상황.map(S["A 병살 RE24"]).astype(float)
    B = x.상황.map(S["B 병살 아님 RE24"]).astype(float)
    exp = x.p * A + (1 - x.p) * B
    actual = np.where(x.실책, x.병살값 * A + (1 - x.병살값) * B, x.RE24)
    return x.assign(실제=actual, 기대=exp, 값=actual - exp)


def players(v):
    """선수(코드)마다 — 선수 | 팀 | 병살 기회 | 실제 병살 | 기대 병살(Σp) | 병살회피 득점++."""
    g = v.groupby("code")
    T = pd.DataFrame({"타자": g.타자.last(), "팀": g.팀.last(), "병살 기회": g.size(), "실제 병살": g.병살값.sum(),
                      "기대 병살(Σp)": g.p.sum(), "병살회피 득점++": g.값.sum()})
    return T[COLS].sort_values("병살회피 득점++", ascending=False)


def season_table(d, eng, season):
    """그 시즌 — (선수 표, 시작 상황별 리그 평균, 기회 한 줄씩). 선수 표 attrs 에 리그 합 확인 · 뺀 타석 수."""
    x = opportunities(d, eng, season)
    S = league_by_state(x)
    v = values(x, S)
    T = players(v)
    T.attrs.update(x.attrs)
    T.attrs["기회"] = len(v)
    T.attrs["리그 합 병살회피 득점++ (0 근처)"] = float(v.값.sum())
    T.attrs["리그 실제 병살 − Σp"] = float(v.병살값.sum() - v.p.sum())
    T.insert(0, "시즌", str(season))
    return T, S, v


def split_half(v, min_opp=20):
    """믿을 만한가 — 홀 · 짝 경기로 나눠 타자마다 따로 구한 값이 이어지는가(반쪽 상관, 48부와 같은 나눔). 반쪽마다 기회 min_opp // 2 이상.
    병살회피 득점++ 는 기회당 값, 비교로 실제 병살률 · (실제 − 기대) 병살 수 기회당을 나란히."""
    h = pd.factorize(v.game_id)[0] % 2
    parts = []
    for k in (0, 1):
        x = v[h == k].groupby("code")
        parts.append(pd.DataFrame({"n": x.size(), "값": x.값.sum(), "병살": x.병살값.sum(), "p": x.p.sum()}))
    j = parts[0].join(parts[1], lsuffix="0", rsuffix="1", how="inner")
    j = j[(j.n0 >= min_opp // 2) & (j.n1 >= min_opp // 2)]
    rows = []
    for nm, a, b in (("병살회피 득점++ ÷ 기회", j.값0 / j.n0, j.값1 / j.n1),
                     ("실제 병살률(÷ 기회)", j.병살0 / j.n0, j.병살1 / j.n1),
                     ("(실제 − 기대) 병살 ÷ 기회", (j.병살0 - j.p0) / j.n0, (j.병살1 - j.p1) / j.n1)):
        rows.append((nm, len(j), np.corrcoef(a, b)[0, 1] if len(j) > 2 else np.nan))
    return pd.DataFrame(rows, columns=["지표", "타자 수", "반쪽 상관"])


def sac_table(d, season):
    """희생 득점++ — 자리만. 3루 주자 · 2아웃 전 외야 뜬공(48부 `_3_sacfly.fly_balls` 의 기회), p = 가능 희생 확률(`sf_rates`).
    '희생 득점++' 값은 비워 둠(NaN) — 2027 직접 판정(희생 가능 / 아님)이 들어오면 병살회피와 같은 식으로 계산.
    지금은 야수별 확률이 0.74 ~ 0.88 로 비슷해 사실상 외야 뜬공 수."""
    fb = SF.fly_balls(d, season=str(season), verbose=False)
    rf = SF.sf_rates(fb, verbose=False)
    fb = fb.assign(p=fb.야수.map(rf.set_index("야수")["사용률"]).values)
    x = fb[fb.기회 == 1]
    g = x.groupby("code")
    T = pd.DataFrame({"타자": g.타자.last(), "팀": g.팀.last(), "희생 기회": g.size(), "실제 희생플라이": g.희생.sum(),
                      "기대 희생(Σp)": g.p.sum()})
    T["희생 득점++"] = np.nan
    T.insert(0, "시즌", str(season))
    return T[["시즌"] + SAC_COLS].sort_values("희생 기회", ascending=False)

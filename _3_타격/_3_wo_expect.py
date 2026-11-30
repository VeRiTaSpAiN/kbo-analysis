"""
끝내기 안타의 기대 득점 · 기대 타점 · 기대 RE24 — 2번 13부(선수 RE24) · 19-3부(재생 타점)의 **새 열**(2026-11-28 사용자)
=====================================================================================================
규칙 9.06(f): 끝내기 안타는 결승 주자가 간 만큼만 루타 · 타점이 기록됩니다(2루타성 타구가 1루타로, 뒤 주자의 득점이 안 들어감).
공식 열(득점 · 타점 · RE24)은 그대로 두고, '끝내기가 아니었다면' 의 값을 새 열로 더합니다. 끝내기 안타가 아닌 타석은 새 열 = 기록 그대로.

몫 — 끝내기 안타 타석의 1 · 2 · 3루타 몫(`_4_adjusted.walkoff_shares` — 9 · 10 · 11번 · 4번 ④ 와 같은 값: 같은 시즌 · 같은 방향 ·
  끝내기 아닌 안타의 비율, 9회 이후 · 3점 차 이내 · 주자 있음으로 좁힌 비율(30개 이상일 때), 기록 루타 이상만 남겨 다시 나눔).
기대 득점 — 몫 k 마다: 실제로 들어온 주자(앞 주자부터 기록 득점 수만큼)는 1, 그 뒤 주자는 '리그 주자 득점 비율'
  = 같은 시즌 · 끝내기 아닌 · 3아웃 전에 끝난 반이닝 아닌 · 경기 마지막 타석 아닌 k루타에서, 같은 (아웃 · 주자 상황)의 그 루 주자가 홈을 밟은 비율
  (주자는 앞 주자부터 들어온다고 봄 — 득점 수만큼 앞 주자). 표본이 `REF_MIN`(30) 미만이면 아웃을 합친 (주자 상황) 칸, 그래도 모자라면 그 루 전체.
  타자 자신은 세지 않음(1 ~ 3루타에서 타자가 홈을 밟는 것은 실책 — 분석 규칙상 아웃).
기대 타점 — 기록 타점 + (기대 득점 − 기록 득점). 뒤 주자의 득점을 타점으로 봄(안타 때 들어온 주자 = 타점, 지난 보고와 같은 방식).
기대 RE24 — 기대 득점 − 타석 전 기대 득점 + 몫별 '그 상황 k루타 뒤 기대 득점'(같은 기준 타석의 RE_after 평균, 표본이 모자라면 위와 같이 넓힘).
  끝내기 타석의 기록 RE24 는 RE_after = 0(경기가 끝남)이라 잘린 값입니다.
이 모듈은 `_3_re24` · `_4_runner_value` 를 고치지 않고 그 결과에 열만 더합니다(다른 노트북의 저장 열쇠가 안 바뀌게 — 11-28 영향 조사).
"""

import numpy as np
import pandas as pd

import _3_re24 as RE
import _4_adjusted as AD

REF_MIN = 30                                     # 기준 칸 최소 표본(지난 타점 보고의 '30 미만이면 아웃 합침'과 같은 값)
HIT_K = {"1B": 1, "1Bi": 1, "2B": 2, "3B": 3}     # 나누는 안타(타석표 outcome) → 기록 루타
NEW_COLS = ["기대 득점", "기대 타점", "기대 RE24", "끝내기 몫 기준"]
_KEY = ["game_id", "pa_no"]


def _keyed(t):
    return t.assign(game_id=t["game_id"].astype(str), pa_no=pd.to_numeric(t["pa_no"], errors="coerce").astype(float))


def walkoff_rows(d, season):
    """투구 df(여러 시즌이어도 됨) → 그 시즌 타석의 outcome · 끝내기 몫(`AD.WO_COLS` · an_wo_기준). `_4_adjusted.pa_records` 를 그대로 씀."""
    p = RE._slice(d, season)
    pr = AD.pa_records(p.copy())
    miss = [c for c in ["outcome", *AD.WO_COLS, "an_wo_기준"] if c not in pr.columns]
    if miss:
        raise ValueError(f"walkoff_rows: 타석표에 칸이 없습니다: {miss}")
    return _keyed(pr[[*_KEY, "outcome", *AD.WO_COLS, "an_wo_기준"]])


def _runners(x):
    """타석 첫 공의 주자(1 · 2 · 3루 있음) — (n, 3) bool."""
    return np.stack([(pd.to_numeric(x[c], errors="coerce").fillna(0).values != 0) for c in ("on_1b", "on_2b", "on_3b")], axis=1)


def _scored(on, runs):
    """앞 주자부터 runs 명이 들어왔다고 보고 루마다 들어옴(0/1) — (n, 3)."""
    out = np.zeros(on.shape, float)
    left = np.asarray(runs, float).copy()
    for b in (2, 1, 0):                                                  # 3루 → 2루 → 1루
        hit = on[:, b] & (left > 0.5)
        out[hit, b] = 1.0
        left = left - hit
    return out


def _cell(ref, k, outs, bases, col, min_n, keep_outs=False):
    """기준 타석(ref — k · outs · bases · col 칸)에서 (k, outs, bases) 평균 → 모자라면 넓힘. 반환 (값, 기준 이름).
    주자 득점 비율(keep_outs=False): (k, bases) '아웃 합침' → (k) — 지난 타점 보고와 같은 방식.
    안타 뒤 기대 득점(keep_outs=True, 11-28 검토 — 아웃에 따라 두 배 가까이 달라 섞지 않음): (k, outs) '주자 합침' → (k, outs) 가 모자라면 멈춤."""
    steps = ((("같은 아웃 · 주자", (ref.k == k) & (ref.outs == outs) & (ref.bases == bases)),
              ("주자 합침", (ref.k == k) & (ref.outs == outs))) if keep_outs else
             (("같은 아웃 · 주자", (ref.k == k) & (ref.outs == outs) & (ref.bases == bases)),
              ("아웃 합침", (ref.k == k) & (ref.bases == bases)),
              ("그 루타 전체", ref.k == k)))
    for lab, m in steps:
        v = ref.loc[m, col].dropna()
        if len(v) >= min_n:
            return float(v.mean()), lab
    raise ValueError(f"기대 득점 기준 칸 표본 부족: {k}루타 · {outs}아웃 · {col} — 마지막 넓힌 칸도 {min_n}개 미만")


def expect(res, d, season, min_n=REF_MIN, verbose=True):
    """`RE.re24` 결과(그 시즌 타석표 — RE24 · RE_before · RE_after · _runs · _last · rbi · on_1b~3b · outs · bases)에
    새 열(기대 득점 · 기대 타점 · 기대 RE24 · 끝내기 몫 기준)과 몫 칸을 더한 **새 표**를 돌려줌(res 는 그대로). 끝내기 안타가 아닌 타석은 기록 그대로."""
    need = ["RE24", "RE_before", "RE_after", "_runs", "_last", "rbi", "on_1b", "on_2b", "on_3b", "outs", "bases", *_KEY]
    miss = [c for c in need if c not in res.columns]
    if miss:
        raise ValueError(f"expect: 타석표(res)에 칸이 없습니다: {miss}")
    w = walkoff_rows(d, season)
    x = _keyed(res).merge(w, on=_KEY, how="left", validate="one_to_one")
    if len(x) != len(res):
        raise ValueError(f"expect: 몫을 붙이면서 줄 수가 바뀜 {len(res)} → {len(x)}")
    x["k"] = x["outcome"].map(HIT_K)
    wo = x[AD.WO_COLS[0]].notna().values
    n_w = int(w[AD.WO_COLS[0]].notna().sum())
    if int(wo.sum()) != n_w:                                            # 검토 — 줄 맞추기에서 끝내기 타석이 빠지면 말없이 '기록 그대로'가 되지 않게
        raise ValueError(f"expect: 끝내기 안타 몫 {n_w}타석 중 {int(wo.sum())}타석만 RE24 타석표에 붙음(game_id · pa_no 가 어긋남)")
    no_out = wo & x["outcome"].isna().values
    if no_out.any():
        raise ValueError(f"expect: 끝내기 몫이 있는데 타석 결과(outcome)가 없는 줄 {int(no_out.sum())}개")
    on = _runners(x)
    g_last = (x.groupby("game_id")["pa_no"].transform("max") == x["pa_no"]).values
    ref = x[x["k"].notna().values & ~wo & ~x["_last"].astype(bool).values & ~g_last].copy()
    on_r = _runners(ref)
    sc_r = _scored(on_r, ref["_runs"].fillna(0).values)
    for b in range(3):
        ref[f"_s{b}"] = np.where(on_r[:, b], sc_r[:, b], np.nan)        # 그 루에 주자가 있었던 타석만
    x["기대 득점"] = x["_runs"].astype(float)
    x["기대 타점"] = pd.to_numeric(x["rbi"], errors="coerce").astype(float)
    x["기대 RE24"] = x["RE24"].astype(float)
    x["끝내기 몫 기준"] = None
    nan_rr = wo & (pd.to_numeric(x["rbi"], errors="coerce").isna() | x["_runs"].isna()).values
    if nan_rr.any():                                                    # 검토 — 끝내기 타석 타점 · 득점이 비면 기대 값이 조용히 비지 않게
        raise ValueError(f"expect: 끝내기 안타 타석의 타점 · 득점 칸이 빔 {list(x.loc[nan_rr, 'game_id'])[:5]}")
    for i in np.flatnonzero(wo):
        r = x.iloc[i]
        o, bs = int(r.outs), int(r.bases)
        done = _scored(on[i:i + 1], [r._runs])[0]                         # 실제로 들어온 주자(앞 주자부터)
        er = ea = 0.0
        labs = set()
        for k, s in zip((1, 2, 3), (r[c] for c in AD.WO_COLS)):
            if not s > 0:
                continue
            runs = 0.0
            for b in range(3):
                if on[i, b]:
                    if done[b]:
                        runs += 1.0
                    else:
                        v, lab = _cell(ref, k, o, bs, f"_s{b}", min_n)
                        runs += v
                        labs.add(lab)
            after, lab = _cell(ref, k, o, bs, "RE_after", min_n, keep_outs=True)
            labs.add("뒤 상황 " + lab)
            er += s * runs
            ea += s * after
        j = x.index[i]
        x.loc[j, "기대 득점"] = er
        x.loc[j, "기대 타점"] = float(r.rbi) + (er - float(r._runs))
        x.loc[j, "기대 RE24"] = er - float(r.RE_before) + ea
        x.loc[j, "끝내기 몫 기준"] = f"몫 {r['an_wo_기준']} · 기준 칸 {' / '.join(sorted(labs))}"
    if verbose:
        n = int(wo.sum())
        print(f"  끝내기 안타 {n}타석(시즌 {season}) — 득점 {x.loc[wo, '_runs'].sum():.0f} → 기대 {x.loc[wo, '기대 득점'].sum():.2f} · "
              f"타점 {pd.to_numeric(x.loc[wo, 'rbi'], errors='coerce').sum():.0f} → 기대 {x.loc[wo, '기대 타점'].sum():.2f} · "
              f"RE24 {x.loc[wo, 'RE24'].sum():+.3f} → 기대 {x.loc[wo, '기대 RE24'].sum():+.3f} (기준 타석 {len(ref):,})")
    return x.drop(columns="k")


def walkoff_list(x):
    """끝내기 안타 타석 목록(기록 → 기대)."""
    w = x[x[AD.WO_COLS[0]].notna()]
    c = ["game_id", "inning", "outs", "bases", "batter_name", "bat_team", "pa_result", *AD.WO_COLS, "_runs", "기대 득점", "rbi", "기대 타점",
         "RE24", "기대 RE24", "끝내기 몫 기준"]
    t = w[[k for k in c if k in w.columns]].copy()
    t["bases"] = t["bases"].map(RE.BASE_LABEL)
    return t.rename(columns={"batter_name": "타자", "bat_team": "팀", "pa_result": "타석 결과", "_runs": "득점", "rbi": "타점",
                             "bases": "주자", "inning": "회", "outs": "아웃"}).reset_index(drop=True)


def add_to_leaders(lb, x):
    """`RE.leaders` 표(타자 · 팀 · RE24 …)에 기대 RE24 · 차를 더한 새 표 — 같은 열쇠(타자 이름 · 팀, `RE.leaders` 와 같게)."""
    q = x.dropna(subset=["RE24"]).assign(_d=lambda t: t["기대 RE24"] - t["RE24"])
    g = q.groupby(["batter_name", "bat_team"]).agg(**{"기대 RE24": ("기대 RE24", "sum"), "_d": ("_d", "sum")}).reset_index()
    g = g.rename(columns={"batter_name": "타자", "bat_team": "팀"})
    out = lb.merge(g, on=["타자", "팀"], how="left", validate="one_to_one")
    if out["기대 RE24"].isna().any():
        raise ValueError(f"add_to_leaders: 기대 RE24 를 못 붙인 줄 {int(out['기대 RE24'].isna().sum())}개")
    out["기대 RE24 − RE24"] = out.pop("_d").round(3)                         # 반올림 전 합으로 낸 차(끝내기 없는 선수는 0)
    out["기대 RE24"] = out["기대 RE24"].round(3)
    c = list(lb.columns)
    c[c.index("RE24") + 1:c.index("RE24") + 1] = ["기대 RE24", "기대 RE24 − RE24"]
    return out[c]


def add_rbi(rbt, x, team):
    """`_4_runner_value.rbi_table` 표(code · 공식타점 · 조정 타점 …)에 끝내기 기대 타점 열을 더한 새 표.
    끝내기 더함 = 그 팀 타자의 끝내기 안타 타석에서 (기대 타점 − 기록 타점) 합, 기대 조정 타점 = 조정 타점 + 끝내기 더함."""
    w = x[(x["bat_team"] == team) & x[AD.WO_COLS[0]].notna()]
    bad = pd.to_numeric(w["batter_code"], errors="coerce").isna()
    if bad.any():                                                       # 검토 — 코드 빈 끝내기 타자는 이유를 찍고 멈춤
        raise ValueError(f"add_rbi: 타자 코드가 빈 끝내기 안타 타석 {list(zip(w.loc[bad, 'game_id'], w.loc[bad, 'batter_name']))}")
    add = (w["기대 타점"] - pd.to_numeric(w["rbi"], errors="coerce")).groupby(pd.to_numeric(w["batter_code"], errors="coerce").astype(int)).sum()
    out = rbt.copy()
    out["끝내기 더함(기대 타점)"] = out["code"].astype(int).map(add).fillna(0.0).round(3)
    miss = set(add.index) - set(out["code"].astype(int))
    if miss:
        raise ValueError(f"add_rbi: 재생 타점 표에 없는 끝내기 타자 코드 {sorted(miss)}")
    out["기대 조정 타점"] = (out["조정 타점"] + out["끝내기 더함(기대 타점)"]).round(3)
    return out

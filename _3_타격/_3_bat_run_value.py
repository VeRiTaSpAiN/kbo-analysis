"""
타격 + 주루 득점 가치 — 전 선수 (2번 47부, 2026-11-05)
==========================================================
처음 = 홍창기 FA 검토(10-16, `결과/코드_홍창기FA_20261016/` — 홍창기 · 대체 외야수만 비교). 11-05 사용자: '전 선수 지표로',
RE 표 = 2번 13부(그 시즌 리그 RE24 표 — `_3_re24`). (10-16 은 엔진 기준 RE 표 — 실책 · 폭투 지운 '남은 엔진 득점'의 평균. 11-05 에 13부 표로 바꿈.)

타격        = 12-04 사용자 6(분석 판정) 부터 RE24++(`_3_re24pp.per_pa` — 13부와 같은 공식 표 · 같은 함수: 실책 출루 = 타자 아웃 · 외야수가 잡은 땅볼 = 안타 등
              엔진 분석 판정으로 바뀐 타석만 다시 셈, 끝내기는 경기가 계속됐다고 봄). 선수 합.
              예전(12-04 오전) 타격 = RE24 + 끝내기 안타만 실제 친 만큼(`_3_wo_expect` 기대 RE24) → '타격(기대 RE24)' 칸. 기록 그대로의 합은 '타격(기록 RE24)' 칸.
주루        = 주루 기회마다 실제 가치 − 리그 같은 아웃의 기대 가치(10-16 `br.py` 그대로) — 가치는 같은 RE 표로.
              항목: 단타 1→3 · 단타 2→홈 · 2루타 1→홈 · 뜬공 태그업(1→2 · 2→3 · 3→홈) · 땅볼 진루(2→3 · 3→홈) · 도루(2루 · 3루).
              진루 시도하다 아웃(주루사)은 *_outc 항목으로 음수. 견제사 · 폭투 진루는 넣지 않음(10-16).
합          = 타격 + 주루. 승리 = 합 ÷ 그 시즌 1승당 득점(11-14 사용자 '시즌별로' — `runs_per_win`).
              1승당 득점 = 4r ÷ x, r = 그 시즌 리그 팀당 경기당 득점, x = (2r)^0.287 (Pythagenpat).
              11-14 전에는 시즌과 상관없이 10.4(2026 값, 10-16)로 나눴음.
대주자 주루(12-03 사용자 — 겹쳐 세지 않음): 대주자가 나가 있는 동안의 주루 기회는 **모두** 선수 몫에서 뺌 — 2번 54부(대주자 득점 나누기)의 도루 몫 · 발 몫이 맡음.
              처음(12-03 셋째 답)에는 도루(시도 · 성공 · 실패)만 뺐고, 12-03 넷째 답으로 안타 때 한 베이스 더(단타 1→3 · 단타 2→홈 · 2루타 1→홈) ·
              태그업 · 땅볼 진루 · 그 주루사(*_outc)도 뺌(54부 발 몫과 겹치지 않게).
              리그 기대(같은 아웃의 성공률 · 시도율)는 그대로 전 주자로 셈. 대주자 = 그 타순 자리에 대주자로 들어와 아직 타석에 서지 않은 주자
              (`_3_baserun_actual.attach_runners` 와 같은 자리 따라가기).
끝내기 타석 주루(12-04 사용자 ㉥): 끝내기 타석(`_3_walkoff` — 끝내기 조건 한 함수)의 주루 기회는 선수 몫 · 리그 기대 둘 다에서 뺌
              (끝내기 안타 때 2루 주자가 3루에서 멈춘 것 등 — 경기가 끝나 더 가지 않은 것을 실패로 세지 않게).
"""

import numpy as np
import pandas as pd

import _3_re24 as RE
import _3_wo_expect as WOX       # 12-04 사용자 — 끝내기 안타 기대 RE24
import _3_re24pp as PP           # 12-04 사용자 6 — 타격 = RE24++(13부와 같은 분석 판정 · 같은 공식 표)
import _4_season_run as RS
import _3_walkoff as WO               # 12-04 사용자 ㉥ — 끝내기 타석의 주루 기회는 셈에서 뺌(끝내기 조건 한 함수)
import _3_baserun_actual as BA         # 12-03 — 대주자 도루를 가리려고 주루 기회 표를 여기서 만듦(`RS.opps_by_date` 와 같은 식)

STEAL_ITEMS = ("sb_try", "sb_safe", "sb2_try", "sb2_safe")     # 도루 항목(12-03 넷째 답부터 대주자 가리기에는 안 씀 — 대주자 주루 전부를 뺌, 이름은 남김)

def runs_per_win(d, season):
    """그 시즌 1승당 득점 — 리그 득점 합(경기 최종 점수) ÷ 팀 경기 수 = r, 4r ÷ (2r)^0.287. 반환 (1승당 득점, 득점 합, 팀 경기 수)."""
    g = d[d.season.astype(int).astype(str) == str(season)].drop_duplicates("game_id")
    runs = float(pd.to_numeric(g.final_away_score, errors="coerce").sum() + pd.to_numeric(g.final_home_score, errors="coerce").sum())
    tg = 2 * len(g)
    r = runs / tg
    return 4 * r / (2 * r) ** 0.287, runs, tg


def _pinch_flags(pa):
    """`BA.attach_runners` 를 거친 타석표(그 함수가 정렬한 순서 그대로) → 1 · 2 · 3루 주자가 대주자인가(그 자리에 대주자로 들어와 아직 타석에 서지 않음)."""
    cur, flag, pend = {}, {}, {}
    f1, f2, f3 = [], [], []
    for r in pa.itertuples():
        key = (r.game_id, r.bat_team)
        left = []
        for a, b in pend.pop(key, []) + list(r.pinch or []):
            slot = next((s for s in range(1, 10) if cur.get((key[0], key[1], s)) == a), None)
            if slot is None or a == r.batter:
                left.append((a, b))
            else:
                cur[(key[0], key[1], slot)] = b
                flag[(key[0], key[1], slot)] = True
        if left:
            pend[key] = left
        for base, lst in ((r.on_1b, f1), (r.on_2b, f2), (r.on_3b, f3)):
            lst.append(bool(flag.get((key[0], key[1], int(base)))) if base else False)
        if r.bat_order and not pd.isna(r.bat_order):
            cur[(key[0], key[1], int(r.bat_order))] = r.batter
            flag[(key[0], key[1], int(r.bat_order))] = False
    return np.array(f1), np.array(f2), np.array(f3)


def opps_pinch(d, season):
    """주루 기회 표(`RS.opps_by_date` 와 같은 식 — 엔진 제외 경기 뺌) + `대주자` 칸(그 기회의 주자가 대주자인가 — 모든 주루 항목, 12-03 넷째 답)."""
    drop = set(RS.SS.VER.exc_table()["games"])
    p = d[~d["game_id"].astype(str).isin(drop)] if drop else d
    pa = BA.attach_runners(BA.build_pa_table(p[p["season"].astype(str) == str(season)]))
    f1, f2, f3 = _pinch_flags(pa)
    pa2 = pa.copy()                                    # 대주자 자리 코드를 비운 표 — 같은 줄 순서로 기회를 다시 뽑아 어느 줄이 대주자인지 가림
    for col, f in (("runner_1b_code", f1), ("runner_2b_code", f2), ("runner_3b_code", f3)):
        pa2.loc[f, col] = None
    # 12-04 사용자 ㉥ — 끝내기 타석의 주루 기회(도루 · 안타 때 진루 · 태그업 · 땅볼 진루 · 그 주루사)는 셈에서 뺌: 경기가 끝나 주자가 더 가지 않은 것이 실패로 잡히지 않게.
    #   선수 몫과 리그 기대(같은 아웃의 성공률) 둘 다에서 뺌. 대주자 자리 따라가기(`_pinch_flags`)는 모든 타석으로 한 뒤에 뺌. 기회는 그 타석 줄의 글로만 정해져 다른 타석 기회는 그대로.
    _ps = p[p["season"].astype(str) == str(season)].reset_index(drop=True)
    wo_t = WO.walkoff_pas(_ps)
    wo, pa, _wn = WO.opp_marks(pa, _ps, strict=False)                 # 12-05 사용자 답 ⑥ ⑦ — `opps_by_date` 와 같은 새 원칙(뺄 타석 · 득점 안 한 주자만 뺌)
    for _b in (1, 2, 3):
        pa2[f"_skip_{_b}"] = pa[f"_skip_{_b}"].to_numpy()
    n_wo_opp = len(BA.opportunities(pa[wo])) if wo.any() else 0
    pa, pa2 = pa[~wo].copy(), pa2[~wo].copy()
    pa["d"] = pa["game_id"].str[:8]
    pa2["d"] = pa["d"].to_numpy()
    O, O2 = [], []
    for (dd, g), (_, g2) in zip(pa.groupby("d"), pa2.groupby("d")):
        o, o2 = BA.opportunities(g), BA.opportunities(g2)
        o["d"] = dd
        O.append(o)
        O2.append(o2)
    O, O2 = pd.concat(O, ignore_index=True), pd.concat(O2, ignore_index=True)
    if len(O) != len(O2) or not (O["item"].to_numpy() == O2["item"].to_numpy()).all():
        raise ValueError("대주자 가리기 — 두 기회 표의 줄이 맞지 않음(같은 순서여야 함)")
    same = O2["runner_code"].isna() | (O2["runner_code"].astype(str).to_numpy() == O["runner_code"].astype(str).to_numpy())
    if "outs" in O.columns and not ((O["outs"].to_numpy() == O2["outs"].to_numpy()) & same.to_numpy()).all():      # 12-03 검토 — 항목만이 아니라 아웃 · 주자도 같은 줄인지
        raise ValueError("대주자 가리기 — 두 기회 표의 아웃 · 주자가 줄마다 맞지 않음(같은 순서여야 함)")
    O["season"] = str(season)
    O["code"] = pd.to_numeric(O["runner_code"], errors="coerce")
    O["대주자"] = O["runner_code"].notna() & O2["runner_code"].isna()          # 12-03 넷째 답 — 도루만이 아니라 대주자 주루 기회 전부(54부 발 몫과 겹치지 않게)
    O.attrs["뺀 끝내기 타석"] = int(wo.sum())
    O.attrs["뺀 끝내기 주루 기회"] = n_wo_opp
    O.attrs["끝내기 알림"] = WO.note(wo_t)
    return O


def _st(o, b1=0, b2=0, b3=0):
    return 24 if o >= 3 else o * 8 + b1 + 2 * b2 + 4 * b3


def _values(R):
    """항목 · 아웃마다 (성공 가치, 실패(아웃) 가치, 실패 항목) — 10-16 br.py."""
    r = lambda o, *b: 0.0 if o >= 3 else R[_st(o, *b)]
    V = {}
    for o in range(3):
        V[("s1_to3", o)] = (r(o, 1, 0, 1) - r(o, 1, 1, 0), r(o + 1, 1, 0, 0) - r(o, 1, 1, 0), "s1_outc")
        V[("s2_score", o)] = (1 + r(o, 1, 0, 0) - r(o, 1, 0, 1), r(o + 1, 1, 0, 0) - r(o, 1, 0, 1), "s2_outc")
        V[("d1_score", o)] = (1 + r(o, 0, 1, 0) - r(o, 0, 1, 1), r(o + 1, 0, 1, 0) - r(o, 0, 1, 1), "d1_outc")
        if o < 2:
            V[("t12", o)] = (r(o + 1, 0, 1, 0) - r(o + 1, 1, 0, 0), r(o + 2) - r(o + 1, 1, 0, 0), "t12_outc")
            V[("tag23", o)] = (r(o + 1, 0, 0, 1) - r(o + 1, 0, 1, 0), r(o + 2) - r(o + 1, 0, 1, 0), "t23_outc")
            V[("sac_fly", o)] = (1 + r(o + 1) - r(o + 1, 0, 0, 1), r(o + 2) - r(o + 1, 0, 0, 1), "sf_outc")
            V[("g23_free", o)] = (r(o + 1, 0, 0, 1) - r(o + 1, 0, 1, 0), None, None)
            V[("g34_free", o)] = (1 + r(o + 1) - r(o + 1, 0, 0, 1), None, None)
        V[("sb", o)] = (r(o, 0, 1, 0) - r(o, 1, 0, 0), r(o + 1) - r(o, 1, 0, 0))
        V[("sb2", o)] = (r(o, 0, 0, 1) - r(o, 0, 1, 0), r(o + 1) - r(o, 0, 1, 0))
    return V


ITEM_KR = {"s1_to3": "단타 1→3", "s2_score": "단타 2→홈", "d1_score": "2루타 1→홈", "t12": "태그업 1→2", "tag23": "태그업 2→3",
           "sac_fly": "태그업 3→홈", "g23_free": "땅볼 2→3", "g34_free": "땅볼 3→홈", "sb": "도루 2루", "sb2": "도루 3루"}


def runner_runs(O, R):
    """주루 기회 표 O(`opps_pinch` — 또는 `_4_season_run.opps_by_date`) · RE 표 R(상태 0 ~ 23) → 기회마다 실제 − 기대(10-16 br.py).
    12-03 사용자 — O 에 `대주자` 칸이 있으면 대주자 주루 기회(12-03 넷째 답 — 도루만이 아니라 전부)는 선수 몫에서 뺌(리그 기대 `lg` 는 그대로 전 주자로 셈)."""
    V = _values(R)
    O = O.dropna(subset=["code"]).copy()
    O["code"] = O.code.astype(int)
    lg = O.groupby(["item", "outs"]).ok.mean()
    if "대주자" in O.columns:
        O = O[~O["대주자"].astype(bool)]
    rows = []
    for (it, o), (vs, vo, oc) in [(k, v) for k, v in V.items() if k[0] not in ("sb", "sb2")]:
        x = O[(O.item == it) & (O.outs == o)]
        if not len(x):
            continue
        pS = lg.get((it, o), 0.0)
        pO = lg.get((oc, o), 0.0) if oc else 0.0
        e = pS * vs + (1 - pS) * pO * (vo or 0)
        rows.append(pd.DataFrame({"code": x.code, "항목": it, "실제": x.ok * vs, "기대": e}))
        if oc:
            y = O[(O.item == oc) & (O.outs == o)]
            rows.append(pd.DataFrame({"code": y.code, "항목": it, "실제": y.ok * vo, "기대": 0.0}))
    for t, s, k in (("sb_try", "sb_safe", "sb"), ("sb2_try", "sb2_safe", "sb2")):
        for o in range(3):
            vs, vf = V[(k, o)]
            pT = lg.get((t, o), 0.0)
            pSf = lg.get((s, o), 0.0)
            e = pT * (pSf * vs + (1 - pSf) * vf)
            x = O[(O.item == t) & (O.outs == o)]
            rows.append(pd.DataFrame({"code": x.code, "항목": k, "실제": 0.0, "기대": e}))
            y = O[(O.item == s) & (O.outs == o)]
            rows.append(pd.DataFrame({"code": y.code, "항목": k, "실제": np.where(y.ok == 1, vs, vf), "기대": 0.0}))
    D = pd.concat(rows, ignore_index=True)
    D["주루득점"] = D.실제 - D.기대
    return D


def season(d, season, rpw=None, verbose=True, epa=None):
    """그 시즌 선수마다 — 타석 · 타격 · 타격(기대 RE24) · 타격(기록 RE24) · 주루 · 합 · 승리 · 타석당 · 주루 항목별. 반환 (선수 표, RE 표, 주루 기회 표).
    타격(12-04 사용자 6 — 분석 판정) = RE24++(`_3_re24pp.per_pa` — 13부와 같은 공식 표, 실책 출루 = 타자 아웃 · 외야수가 잡은 땅볼 = 안타 등
      엔진 분석 판정 · 끝내기는 계속 가정). epa = 엔진 타석표(2번 `engine_pa()`) — 없으면 멈춤.
      예전 '타격'(끝내기 안타만 기대 RE24 — 12-04 전) = '타격(기대 RE24)' 칸, 기록 그대로 = '타격(기록 RE24)' 칸.
    rpw = 1승당 득점 — 안 주면 그 시즌 값(`runs_per_win`)."""
    if epa is None:                                    # 12-04 사용자 6 — 조용히 공식 RE24 로 돌아가지 않게
        raise ValueError("bat_run_value.season: 엔진 타석표(epa — 2번 engine_pa())를 넘기세요(타격 = RE24++ 분석 판정)")
    s = str(season)
    rpw_runs = rpw_tg = None
    if rpw is None:
        rpw, rpw_runs, rpw_tg = runs_per_win(d, s)
    pa = RE.pa_states(d, season=s, verbose=False)
    tab = RE.re_table(pa, verbose=False)
    res = RE.re24(pa, tab, verbose=False)
    res = WOX.expect(res, d, s, verbose=False)  # 12-04 사용자 — 끝내기 안타는 실제 친 만큼(루타 · 득점 가치 — `_3_wo_expect` 기대 RE24, 13부 · 9 · 10 · 11번과 같은 몫)
    res = PP.per_pa(res, epa[epa.season.astype(str) == s], tab, d)      # 12-04 사용자 6 — RE24++(분석 판정 · 13부와 같은 표 · 같은 함수)
    res = res.dropna(subset=["RE24"])
    res["batter_code"] = pd.to_numeric(res.batter_code, errors="coerce")
    res = res.dropna(subset=["batter_code"])
    res["batter_code"] = res.batter_code.astype(int)
    B = res.groupby("batter_code").agg(이름=("batter_name", "last"), 팀=("bat_team", "last"), 타석=("RE24", "size"), 타격=("RE24++", "sum"),
                                         **{"타격(기대 RE24)": ("기대 RE24", "sum"), "타격(기록 RE24)": ("RE24", "sum")})      # 12-04 사용자 6 — 타격 = RE24++ · 예전 타격(끝내기 안타 몫만) · 기록 그대로는 따로 칸
    R = {int(k): float(v) for k, v in tab.RE.items()}
    O = opps_pinch(d, s)                               # 12-03 사용자 — 대주자 주루(도루 · 안타 때 진루 등 전부)는 54부가 맡음(여기서는 뺌)
    D = runner_runs(O, R)
    run = D.groupby("code").주루득점.sum().rename("주루")
    items = D.pivot_table(index="code", columns="항목", values="주루득점", aggfunc="sum").rename(columns=ITEM_KR)
    B = B.join(run, how="left").fillna({"주루": 0.0})
    B["합"] = B.타격 + B.주루
    B["승리"] = B.합 / rpw
    B["1승당 득점"] = rpw
    B["타석당 합(×100)"] = B.합 / B.타석 * 100
    B = B.join(items, how="left")
    B.insert(0, "시즌", s)
    B.attrs["뺀 대주자 주루 기회"] = int(O["대주자"].sum())
    B.attrs["그중 도루 기회"] = int((O["대주자"] & O["item"].isin(STEAL_ITEMS)).sum())
    B.attrs["뺀 끝내기 타석"] = O.attrs["뺀 끝내기 타석"]                    # 12-04 ㉥(검토 — 없으면 멈춤, 0 으로 숨기지 않음)
    B.attrs["뺀 끝내기 주루 기회"] = O.attrs["뺀 끝내기 주루 기회"]
    B.attrs["끝내기 알림"] = O.attrs["끝내기 알림"]
    B.attrs["RE24++ 알림"] = res.attrs.get("RE24++ 알림", "")         # 12-04 사용자 6
    if verbose:
        print(f"{s} — 타자 {len(B)}명 · 타격 합 {B.타격.sum():+.3f} · 주루 합 {B.주루.sum():+.3f}(주루 기회 {len(D):,}) · "
              f"RE 무사 주자없음 {R[0]:.3f} · 2사 만루 {R[23]:.3f} · 1승당 득점 {rpw:.3f}"
              + (f"(리그 득점 {rpw_runs:,.0f} ÷ 팀 경기 {rpw_tg:,})" if rpw_tg else "(넘겨받은 값)"))
    return B, tab, D

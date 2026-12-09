"""
RE24 — 상황을 감안한 타석 가치
==============================
각 타석이 팀의 기대득점을 얼마나 바꿨는지 계산합니다.

    import _3_re24 as RE
    RE.report(d, season="2026", team="LG")

무엇을 재는가
------------
같은 안타라도 상황에 따라 가치가 다릅니다. 무사 만루의 단타와 2사 주자없음의
단타는 팀에 주는 이득이 전혀 다른데, 타율이나 OPS 는 둘을 같게 봅니다.

RE24 는 24개 상태(아웃 3 × 주자 8)마다 '이 상태에서 이닝 끝까지 평균 몇 점이
나는가'를 실측으로 구한 뒤, 타석 전후의 차이로 가치를 매깁니다.

    RE24 = RE(타석 후 상태) - RE(타석 전 상태) + 그 타석에서 난 득점

    예) 무사 주자없음(0.566) 에서 단타로 무사 1루(0.976) 가 되면
        RE24 = 0.976 - 0.566 + 0 = +0.410
        2사 만루(0.891) 에서 삼진으로 이닝이 끝나면
        RE24 = 0 - 0.891 + 0 = -0.891
    (숫자 = 2026 리그, 3아웃으로 끝난 반이닝만 — 우분투 저장소 kbo_values 의 re24 표(11-22). 이 모듈은 투구 CSV 로
     세므로 소수 셋째 자리가 조금 다를 수 있습니다.)

득점이 나면 그만큼 더해집니다. 이닝이 끝나면 이후 기대득점은 0 입니다.

기대득점 테이블
--------------
LG 실측과 리그 실측을 둘 다 냅니다.

    LG   팀 공격 특성이 반영되지만 표본이 얇습니다. 2026 LG 타석이 약
         5,300개인데 24칸으로 나누면 칸당 평균 220개이고, 만루 같은
         희귀 상태는 50개 미만일 수 있습니다.
    리그  5만 타석이라 안정적이지만 LG 특성은 없습니다.

둘을 나란히 놓고 표본이 얇아 튄 칸을 눈으로 걸러내세요. min_n 미만인 칸은
표에 표시됩니다.

어느 표로 채점하나
-----------------
    RE24       **리그 표**. 기준이 '리그 평균 타선' 하나라 다른 팀 선수와 한 줄로
               세울 수 있습니다. 결과 유형(④) · 순위표(⑤ ⑥) · 큰 타석(⑦) 이 이 값입니다.
    팀내RE24   그 팀 표(표본 부족 칸은 리그 값). 기준이 '그 팀 평균 타자'라 **같은 팀
               선수끼리만** 비교합니다. ⑥ 에 참고 열로만 붙습니다.

한 팀의 표로 다른 팀 타자까지 채점하면 안 됩니다. 기준이 달라지고(같은 삼진이
표에 따라 -0.92 도 -0.59 도 됨), 표본이 1/10 이라 칸마다 오차가 약 3배입니다.
팀마다 자기 표로 채점해도 순위표는 못 만듭니다 — 팀 합계가 어느 팀이든 0 근처가
되어 강한 타선의 선수는 깎이고 약한 타선의 선수는 올라갑니다.

⚠️ 3아웃 전에 끝난 반이닝 제외 (11-22 사용자 — 우분투 저장소 kbo_values 와 같은 규칙)
-------------------------------------------------------------------------------
홈팀이 마지막 이닝에 결승점을 내면 규칙 5.08⒝ 에 따라 3아웃 전에 경기가
끝납니다(끝내기). 강우 콜드도 이닝 도중에 끝날 수 있습니다. 이런 반이닝을 넣으면 '남은 득점'이
실제보다 작게 잡혀 기대득점이 낮아집니다. 그래서 **3아웃 전에 끝난 반이닝만** 뺍니다:
  ① 끝내기 — 말 공격 · 최종 점수 홈 > 원정 · 그 반이닝 시작 때 홈팀이 앞서지 않음
  ② 경기가 중간에 끝난 마지막 반이닝(9회 전이거나, 초 공격인데 홈팀이 앞서지 않음 — 콜드 등) 가운데
     마지막 타석의 시작 아웃 + 그 타석부터 끝까지 글의 '아웃'(괄호 밖) 수가 3 미만인 것
경기 중간 반이닝과, 3아웃까지 간 마지막 반이닝(9회 이후 말 공격에서 원정이 이기거나 비김 · 9회초로 끝난 경기)은 남깁니다.
같은 규칙을 우분투 저장소 DB(game_play · game_runner)로 시험했을 때 2022 ~ 26 정규시즌 3,600경기에서 고른 반이닝
241개(끝내기 231 · 콜드 10)가 DB 의 '3아웃으로 끝나지 않은 마지막 반이닝'(inn_complete = 0)과 한 경기도 다르지 않았습니다
(11-22). 이 모듈(투구 CSV)로는 VS Code 로 돌려 '3아웃 전에 끝난 반이닝 N개' 출력이 시즌마다 그 수와 같은지 확인합니다
(2022 53 · 2023 49 · 2024 49 · 2025 42 · 2026 48).
예전 규칙(10-09 ~ 11-22)은 '잘릴 수 있는 마지막 반이닝'(9회 이후 말 공격 전부 · 9회 전에 끝난 경기의 마지막 반이닝,
시즌마다 약 400개)을 뺐는데, 그 대부분(2026: 405개 중 357개)은 3아웃까지 간 반이닝이었습니다.
결과 칸 이름 `_last` 는 그대로 둡니다(_2_times_through · _3_bunt 가 씀) — 뜻은 '표에서 뺀 반이닝(3아웃 전에 끝남)'.
"""

import re

import numpy as np
import pandas as pd

import _3_kbo_offense as K
import _3_walkoff as WO       # 12-04 사용자 8 — ① 끝내기 반이닝 = 끝내기 조건 한 함수(+ 타석 아닌 끝내기 경기의 마지막 반이닝)
import _1_qualify as _q

# 상태 인코딩: state = outs*8 + bases,  bases 3비트(1=1루, 2=2루, 4=3루)
BASE_LABEL = {0: "---", 1: "1--", 2: "-2-", 3: "12-",
              4: "--3", 5: "1-3", 6: "-23", 7: "123"}
_PAREN = re.compile(r"\([^)]*\)")


def _n_outs(text):
    """글의 '아웃' 수 — 괄호 안 설명('(2루수->유격수 2루 터치아웃)')과 '낫아웃'(타자가 사는 것)은 세지 않습니다(_1_fix_outs 와 같은 셈)."""
    t = _PAREN.sub("", text or "")
    return t.count("아웃") - t.count("낫아웃")


def _short_halves(pa, p):
    """3아웃 전에 끝난 반이닝의 half_id 집합 — 위 '⚠️ 3아웃 전에 끝난 반이닝 제외' 규칙 ① ②.
    pa = pa_states 의 타석 표(상태 = 타석 첫 투구 값), p = 같은 경기의 투구 행(마지막 타석 뒤 주자 글까지 보려고)."""
    out, check = set(), {}
    # 12-04 사용자 8 — ① 끝내기 = `_3_walkoff`(끝내기 타석이 있는 반이닝 + 타석 아닌 끝내기(폭투 · 보크 등) 경기의 마지막 반이닝).
    #   예전 사본(마지막 반이닝이 말 공격 · 그 반이닝 첫 타석 때 홈이 앞서지 않음 · 홈팀 승)과 같은 반이닝이어야 함.
    _wt = WO.walkoff_pas(p.reset_index(drop=True))
    _wk = set(zip(_wt.game_id.astype(str), _wt.pa_no.astype(float)))
    _wlost = set(_wt.attrs.get("타석 아닌 끝내기", []))
    n_wo = 0
    for gid, g in pa.groupby("game_id", sort=False):
        h = g[g.half_id == g.half_id.iloc[-1]]
        f, l = h.iloc[0], h.iloc[-1]
        fh = pd.to_numeric(l.get("final_home_score"), errors="coerce")
        fa = pd.to_numeric(l.get("final_away_score"), errors="coerce")
        if pd.isna(fh) or pd.isna(fa):
            continue
        if str(l.half) == "B":
            _is_wo = str(gid) in _wlost or any((str(gid), float(n)) in _wk for n in pd.to_numeric(h.pa_no, errors="coerce"))
            if fh > fa and _is_wo:                             # ① 끝내기(12-04 — `_3_walkoff`)
                out.add(l.half_id)
                n_wo += 1
                continue
        if l.inning < 9 or (str(l.half) != "B" and not fh > fa):   # ② 경기가 중간에 끝남(콜드 등)
            check[l.half_id] = (gid, l.inning, str(l.half), l.pa_no, l.outs, l.pa_result)
    if (_wk or _wlost) and n_wo == 0:                         # 검토 — 끝내기 판정을 하나도 못 맞추면(열쇠 꼴 등) 멈춤
        raise ValueError(f"_short_halves: 끝내기 {len(_wk) + len(_wlost)}개를 반이닝에 하나도 못 맞춤(game_id · pa_no 꼴 확인)")
    if check:
        q = p[p.game_id.isin({v[0] for v in check.values()})].copy()
        for c in ("inning", "pa_no"):
            q[c] = pd.to_numeric(q[c], errors="coerce")
        cols = [c for c in ("runner_moves", "runner_events") if c in q.columns]
        pre = [c for c in ("runner_moves_pre", "runner_events_pre") if c in q.columns]   # 첫 투구 앞 글 — 마지막 타석 뒤 블록 것만
        for hid, (gid, inn, half, pa_no, outs, res) in check.items():
            rows = q[(q.game_id == gid) & (q.inning == inn) & (q.half.astype(str) == half) & (q.pa_no >= pa_no)]
            n = _n_outs(res) + sum(_n_outs(t) for c in cols for t in rows[c].fillna("").astype(str))
            n += sum(_n_outs(t) for c in pre for t in rows.loc[rows.pa_no > pa_no, c].fillna("").astype(str))
            if "병살타" in str(res) and _n_outs(res) == 0 and "출루" not in str(res):
                n += 1                                         # 병살타 글에는 타자 아웃이 따로 없음('병살타로 출루' 는 타자가 삶)
            if outs + n < 3:
                out.add(hid)
    return out


def pa_states(d, season=None, verbose=True):
    """타석별 상태와 그 타석에서 난 득점."""
    p = d
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        p = p[p.season.astype(int).astype(str).isin([str(x) for x in s])]
    pa = K.pa_table(p.copy(), verbose=False)

    for c in ("outs", "on_1b", "on_2b", "on_3b", "inning", "pa_no"):
        pa[c] = pd.to_numeric(pa[c], errors="coerce")
    pa = pa.dropna(subset=["outs", "inning", "pa_no"])
    pa = pa[pa.outs < 3]                       # 3아웃은 타석 상황이 아님

    pa["bases"] = ((pa.on_1b.fillna(0) > 0).astype(int)
                   + (pa.on_2b.fillna(0) > 0).astype(int) * 2
                   + (pa.on_3b.fillna(0) > 0).astype(int) * 4)
    pa["state"] = (pa.outs.astype(int) * 8 + pa.bases).astype(int)
    pa["half_id"] = (pa.game_id.astype(str) + "_"
                     + pa.inning.astype(int).astype(str) + "_"
                     + pa.half.astype(str))

    pa = pa.sort_values(["game_id", "pa_no"]).reset_index(drop=True)

    # 3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드)만 제외합니다(위 주석 참고, 11-22 사용자).
    # 11-22 전 규칙: 경기 마지막 반이닝이 9회 이후 말 공격이거나 9회 전에 끝난 경기의 마지막 반이닝(대부분 3아웃까지 간 반이닝).
    # 그 전(10-09 전)에는 경기 마지막 반이닝을 통째로 뺐음. 2026 0사 무주자(우분투 DB 로 잰 값): 통째 0.571 · 10-09 규칙 0.573 ·
    # 지금 규칙 0.566(이 모듈의 CSV 값과 소수 셋째 자리가 다를 수 있음 — 10-09 규칙의 설명문 값은 0.574 였음).
    pa["_last"] = pa.half_id.isin(_short_halves(pa, p))

    # 반이닝 안에서 '이 타석 이후 끝까지 난 득점'
    r = pa.runs_scored_on_pa.fillna(0).values
    pa["_runs"] = r
    g = pa.groupby("half_id", sort=False)
    total = g._runs.transform("sum")
    before = g._runs.cumsum() - pa._runs          # 이 타석 시작 전까지
    pa["remain"] = total - before                 # 이 타석부터 끝까지

    if verbose:
        print(f"타석 {len(pa):,}  반이닝 {pa.half_id.nunique():,}  "
              f"(3아웃 전에 끝난 반이닝 {pa[pa._last].half_id.nunique():,}개 · {int(pa._last.sum()):,}타석 테이블에서 제외)")
    return pa


def re_table(pa, teams=None, min_n=30, verbose=True):
    """24개 상태의 기대득점. 3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드)은 빼고 계산합니다."""
    q = pa[~pa._last]
    if teams:
        q = q[q.bat_team.isin([teams] if isinstance(teams, str) else list(teams))]
    t = q.groupby("state").remain.agg(["mean", "size"])
    t = t.reindex(range(24))
    t.columns = ["RE", "N"]
    t["아웃"] = t.index // 8
    t["주자"] = (t.index % 8).map(BASE_LABEL)
    t["RE"] = t.RE.round(3)
    t["N"] = t.N.fillna(0).astype(int)
    t["표본부족"] = t.N < min_n
    if verbose and t.표본부족.any():
        print(f"  표본 {min_n} 미만인 칸 {int(t.표본부족.sum())}개 "
              f"— 그 값은 믿지 마세요")
    return t[["아웃", "주자", "N", "RE", "표본부족"]]


def re_matrix(t):
    """읽기 쉬운 3×8 표."""
    m = t.pivot_table(index="아웃", columns="주자", values="RE")
    return m[[BASE_LABEL[i] for i in range(8) if BASE_LABEL[i] in m.columns]]


def re24(pa, table, verbose=True):
    """타석별 RE24.

    타석 후 상태는 **같은 반이닝 다음 타석의 상태**에서 읽습니다. 그 타석의
    아웃·진루·득점이 전부 반영된 값이기 때문입니다. 이닝의 마지막 타석이면
    이후 기대득점은 0 입니다.
    """
    re = table.RE
    pa = pa.sort_values(["game_id", "pa_no"]).reset_index(drop=True)
    pa = pa.assign(RE_before=pa.state.map(re).values)

    nxt = pa.state.shift(-1)
    same = pa.half_id.shift(-1) == pa.half_id
    after = np.where(same, nxt.map(re).values, 0.0)    # 이닝 끝나면 0
    pa["RE_after"] = after
    pa["RE24"] = (pa.RE_after - pa.RE_before + pa._runs).round(4)

    if verbose:
        cov = pa.RE_before.notna().mean() * 100
        in_tab = pa.RE24[~pa._last].sum()
        last = pa.RE24[pa._last].sum()
        print(f"기대득점 적용 {cov:.2f}%  RE24 합계 {pa.RE24.sum():+.3f}")
        print(f"  = 표를 만든 반이닝 {in_tab:+.3f}  (0 근처여야 정상 — 이득과 손실이 상쇄)")
        print(f"  + 3아웃 전에 끝난 반이닝 {last:+.3f}  (끝내기 · 이닝 도중 콜드 — 표에 넣지 않은 반이닝. "
              f"3아웃 전에 끝나 남은 주자의 기대득점이 0 이 됩니다)")
    return pa


def by_event(res):
    """결과 유형별 평균 RE24. 홈런이 가장 높고 병살이 가장 낮아야 정상입니다."""
    g = (res.dropna(subset=["RE24"]).groupby("evt")
           .agg(타석=("RE24", "size"), 평균RE24=("RE24", "mean"),
                합계=("RE24", "sum")).reset_index())
    g["평균RE24"] = g.평균RE24.round(3)
    g["합계"] = g.합계.round(3)
    return g.sort_values("평균RE24", ascending=False).reset_index(drop=True)


def _slice(d, season):
    """pa_states 와 같은 시즌 자르기 — 규정타석의 경기수 · 타석을 같은 기간으로 셉니다."""
    if season is None:
        return d
    s = [season] if isinstance(season, str) else list(season)
    return d[d.season.astype(int).astype(str).isin([str(x) for x in s])]


def _min_label(min_pa):
    return f"규정타석 완화: {min_pa.label()} 이상" if _q.is_rule(min_pa) else f"타석 {min_pa} 이상"


def leaders(res, min_pa=100, team=None, p=None):
    """타자별 RE24.

    RE24 는 기회의 함수이기도 합니다. 좋은 상황에 자주 서면 쌓기 쉬우므로
    타석당 값(RE24/PA)을 같이 보세요.
    min_pa: 숫자면 줄의 타석. `_1_qualify.PerGame(m)` 이면 규정타석(완화) — 그 기간 합계 타석 ≥
            마지막 소속 팀 경기수 × m 인 선수의 줄(팀마다). 이때 p(같은 기간 투구 기록)가 필요합니다.
    """
    q = res.dropna(subset=["RE24"])
    if team:
        q = q[q.bat_team == team]
    # pa_table 은 타자 이름을 batter_name 으로 둡니다.
    g = (q.groupby(["batter_name", "bat_team"])
           .agg(PA=("RE24", "size"), RE24=("RE24", "sum"),
                최고=("RE24", "max"), 최저=("RE24", "min")).reset_index())
    g = g[_q.mask_name(g, p, min_pa, "batter_name", "bat_team")] if _q.is_rule(min_pa) else g[g.PA >= min_pa]
    g["RE24"] = g.RE24.round(3)
    g["RE24/PA"] = (g.RE24 / g.PA).round(4)
    g["최고"] = g.최고.round(3)
    g["최저"] = g.최저.round(3)
    return (g.rename(columns={"batter_name": "타자", "bat_team": "팀"})
             .sort_values("RE24", ascending=False).reset_index(drop=True))


def biggest(res, n=15):
    """RE24 가 가장 큰 타석과 가장 나쁜 타석."""
    c = ["game_id", "inning", "half", "outs", "bases", "batter_name",
         "bat_team", "pa_result", "RE_before", "RE_after", "_runs", "RE24"]
    q = res.dropna(subset=["RE24"]).copy()
    q["RE_before"] = q.RE_before.round(3)
    q["RE_after"] = q.RE_after.round(3)
    c = [x for x in c if x in q.columns]
    return q.nlargest(n, "RE24")[c], q.nsmallest(n, "RE24")[c]


def report(d, season="2026", team="LG", min_pa=100, min_n=30, top=20):
    pa = pa_states(d, season=season)

    print("\n" + "=" * 74); print(f"① 기대득점 테이블 — {team} 실측")
    print("=" * 74)
    t_team = re_table(pa, teams=team, min_n=min_n)
    print(re_matrix(t_team).to_string())
    print("\n표본")
    print(t_team.pivot_table(index="아웃", columns="주자",
                             values="N").to_string())

    print("\n" + "=" * 74); print("② 기대득점 테이블 — 리그 전체")
    print("=" * 74)
    t_lg = re_table(pa, min_n=min_n)
    print(re_matrix(t_lg).to_string())

    print("\n" + "=" * 74); print(f"③ 차이 ({team} − 리그)")
    print("=" * 74)
    print((re_matrix(t_team) - re_matrix(t_lg)).round(3).to_string())

    # 채점은 리그 표로 합니다 — 기준이 하나라야 다른 팀 선수와 비교가 됩니다.
    res = re24(pa, t_lg)
    # 팀 표(표본 부족 칸은 리그 값)는 ⑥ 의 '팀내RE24' 에만 씁니다.
    own = None
    if team:
        tab = t_team.copy()
        tab.loc[tab.표본부족, "RE"] = t_lg.loc[tab.표본부족, "RE"]
        own = leaders(re24(pa[pa.bat_team == team], tab, verbose=False), min_pa=1)

    print("\n" + "=" * 74); print("④ 결과 유형별 평균 RE24 — 검증")
    print("=" * 74)
    print(by_event(res).to_string(index=False))

    lb = leaders(res, min_pa=min_pa, p=_slice(d, season))
    print("\n" + "=" * 74); print(f"⑤ RE24 상위 {top} (리그 표 기준 · {_min_label(min_pa)})")
    print("=" * 74)
    print(lb.head(top).to_string(index=False))
    print("\n하위 10")
    print(lb.tail(10).to_string(index=False))

    print("\n" + "=" * 74)
    print(f"⑥ {team} — RE24 = 리그 표 기준 · 팀내RE24 = {team} 표 기준(같은 팀끼리만 비교)")
    print("=" * 74)
    mine = lb[lb.팀 == team]
    if own is not None:
        mine = mine.merge(own[["타자", "팀", "RE24"]].rename(columns={"RE24": "팀내RE24"}),
                          on=["타자", "팀"], how="left")
        c = list(lb.columns)
        c.insert(c.index("RE24") + 1, "팀내RE24")
        mine = mine[c]
    print(mine.to_string(index=False))

    hi, lo = biggest(res)
    print("\n" + "=" * 74); print("⑦ 가장 큰 타석 15")
    print("=" * 74)
    print(hi.to_string(index=False))
    print("\n가장 나쁜 타석 15")
    print(lo.to_string(index=False))
    return pa, t_lg, res, lb

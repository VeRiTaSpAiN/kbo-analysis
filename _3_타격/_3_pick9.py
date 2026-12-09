"""
선발 9명 고르기 — 우리 팀 1군 타자 중 엔진 기대 득점이 가장 높은 9명(수비 자리를 맞춰서)
====================================================================================

4번 노트북 설정 셀의 `LINEUP = None` 일 때 씁니다(9명을 적으면 그 9명을 그대로 씀).

후보      그 시즌 우리 팀 타석 MIN_PA 이상 + 최근 RECENT_N 경기에 출전(교체 포함) — 부상 · 2군 제외
수비 자리 중계 원본(raw/*.json.gz)의 경기별 선발 수비 자리. 그 시즌 그 자리에 선발로 1경기라도 나갔으면 '볼 수 있음'.
          포수 · 1 · 2 · 3루 · 유격 · 좌 · 중 · 우 각 1명 + 지명타자 1명(누구나).
자리 우선순위  선수마다 '최근 RECENT_N 경기 선발 횟수 → 시즌 선발 횟수' 순(지명타자 포함, 지명 선발이 없으면 맨 끝 —
          POS_PRIORITY 로 덮어쓸 수 있음).
          득점 계산은 수비와 상관없으므로, 우선순위는 고른 9명을 자리에 앉힐 때만 씁니다(순위가 높은 자리부터).
반드시 넣을 선수  MUST_PLAY.

고르는 방법(9명 조합 수천 개 × 9! 은 너무 많아 세 단계)
  ① 거르기  자리를 맞출 수 있는 조합마다 24상태 마르코프(선수별 타석 확률 · 진루는 팀 공통)로
            출루 순 타순에서 두 자리 맞바꾸기를 더 나아지지 않을 때까지 → 그 조합의 근사 최고 득점
  ② 좁히기  상위 TOP_A 조합만 24상태 9! 전수
  ③ 정하기  상위 TOP_B 조합만 4번 3부와 같은 정확 계산(주자 신원 66상태 · 선수별 병살 · 주루 · 아웃카운트 보정) 9! 전수 → 1위
  시험: ③ 1위가 ① · ② 에서 몇 위였는지 — 마지막 칸(TOP_B 위)이면 TOP 을 늘려야 함.

기준 타순(4번의 '현재 타순') = 고른 9명을 최근 RECENT_N 경기에 가장 많이 선 타순 자리에 앉힌 순서(자리별 최다, 겹치면 배정).
"""

import glob
import gzip
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import _1_namecheck as _nc
import _3_baserun_actual as B
from _3_engine import (AdvParams, LineupEvaluator, IdEvaluator, evaluate_all, evaluate_all_id,
                       estimate_gidp, estimate_fc, gidp_opportunity_rate)

TEAM_CODE = {"한화": "HH", "KIA": "HT", "KT": "KT", "LG": "LG", "롯데": "LT", "NC": "NC", "두산": "OB",
             "SSG": "SK", "삼성": "SS", "히어로즈": "WO"}
FIELD = ["포수", "1루수", "2루수", "3루수", "유격수", "좌익수", "중견수", "우익수"]
DH = "지명타자"


# ───────────────────────────────────────────────────────── 경기별 선발 수비 자리
def starts(raw_dir, team, season):
    """그 시즌 우리 팀 경기마다 선발(seqno 1) 타자의 코드 · 이름 · 수비 자리 · 타순. 반환 DataFrame(gid, code, name, pos, order)."""
    tc = TEAM_CODE.get(team, team)
    rows = []
    for f in sorted(glob.glob(os.path.join(raw_dir, f"{season}*{season}.json.gz"))):
        gid = os.path.basename(f)[:17]
        away, home = gid[8:10], gid[10:12]
        if tc not in (away, home):
            continue
        side = "away" if away == tc else "home"
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            j = json.load(fh)
        inns = j.get("innings") or {}
        if not inns:
            continue
        last = inns[str(max(int(k) for k in inns))]
        for b in (last.get(f"{side}Lineup") or {}).get("batter", []):
            rows.append(dict(gid=gid, code=str(b.get("pcode") or ""), name=b.get("name"),
                             pos=b.get("posName"), order=b.get("batOrder"), seq=b.get("seqno")))
    d = pd.DataFrame(rows, columns=["gid", "code", "name", "pos", "order", "seq"])
    return d


def position_table(st, recent_n=20):
    """선수(코드) × 자리 선발 횟수 — 시즌 · 최근 recent_n 경기. 반환 (시즌표, 최근표, 최근 경기 목록)."""
    s1 = st[st.seq == 1]
    games = sorted(st.gid.unique())
    rec = set(games[-recent_n:])
    season = s1.groupby(["code", "pos"]).size().unstack(fill_value=0)
    recent = s1[s1.gid.isin(rec)].groupby(["code", "pos"]).size().unstack(fill_value=0)
    return season, recent.reindex(index=season.index, columns=season.columns, fill_value=0), games[-recent_n:]


def priorities(season, recent, override=None, names=None):
    """선수(코드) → 자리 우선순위 목록(볼 수 있는 자리만, 지명타자는 맨 끝에 항상). override = {이름: [자리, …]}."""
    out = {}
    inv = {v: k for k, v in (names or {}).items()}
    for c in season.index:
        ok = [p for p in season.columns if (p in FIELD or p == DH) and season.loc[c, p] >= 1]
        ok.sort(key=lambda p: (-recent.loc[c, p], -season.loc[c, p]))      # 지명타자도 선발 횟수대로(없으면 맨 끝)
        nm = (names or {}).get(c)
        if override and nm in override:
            pri = [p for p in override[nm] if p in FIELD or p == DH]
            ok = pri + [p for p in ok if p not in pri]
        if DH not in ok:
            ok.append(DH)
        out[c] = ok
    for nm, pri in (override or {}).items():          # 시즌 선발 기록이 없는 선수도 덮어쓰기는 받음
        c = inv.get(nm)
        if c is not None and c not in out:
            out[c] = list(pri) + ([DH] if DH not in pri else [])
    return out


def assign(codes, pri):
    """9명 → 9자리(8 + 지명). 우선순위 순번 합이 가장 작은 배정. 못 맞추면 None. 반환 {코드: 자리}."""
    slots = FIELD + [DH]
    big = 1e6
    cost = np.full((len(codes), len(slots)), big)
    for i, c in enumerate(codes):
        for r, p in enumerate(pri.get(c, [DH])):
            if p in slots:
                cost[i, slots.index(p)] = r
    ri, ci = linear_sum_assignment(cost)
    if cost[ri, ci].max() >= big:
        return None
    return {codes[i]: slots[j] for i, j in zip(ri, ci)}


def batting_order(codes, st, recent_games):
    """최근 경기 타순 자리(1 ~ 9) 선발 횟수가 가장 많게 9명을 자리에 앉힘. 반환 코드 목록(1번부터)."""
    s1 = st[(st.seq == 1) & st.gid.isin(set(recent_games))]
    cnt = np.zeros((9, 9))
    for i, c in enumerate(codes):
        v = s1[s1.code == c]["order"].value_counts()
        for o, n in v.items():
            if 1 <= int(o) <= 9:
                cnt[i, int(o) - 1] = n
    ri, ci = linear_sum_assignment(-cnt)
    order = [None] * 9
    for i, j in zip(ri, ci):
        order[j] = codes[i]
    return order


# ───────────────────────────────────────────────────────── 고르기
def _hill(ev, start):
    """24상태 기대 득점 — 두 자리 맞바꾸기를 더 나아지지 않을 때까지."""
    cur = tuple(start)
    best = ev.expected_runs(cur)
    while True:
        imp = False
        for a, b in itertools.combinations(range(9), 2):
            t = list(cur); t[a], t[b] = t[b], t[a]; t = tuple(t)
            v = ev.expected_runs(t)
            if v > best + 1e-12:
                cur, best, imp = t, v, True
        if not imp:
            return best, cur


def pick(cand, rates, pas, gdp, gopp, fcf, gbf, br_rows, pri, must=(), league_fcroe=None, team_br=None, OR=None,
         max_pa=18, top_a=10, top_b=3, verbose=True):
    """cand = 후보 코드 목록(rates 등과 같은 순서). 반환 dict(best = 고른 9명 코드, table = 단계별 표, test = 시험)."""
    n = len(cand)
    idx = {c: i for i, c in enumerate(cand)}
    must_i = [idx[c] for c in must if c in idx]
    if len(must_i) > 9:
        raise ValueError("반드시 넣을 선수가 9명보다 많습니다")
    rest = [i for i in range(n) if i not in must_i]
    combos = []
    for extra in itertools.combinations(rest, 9 - len(must_i)):
        s = tuple(sorted(must_i + list(extra)))
        if assign([cand[i] for i in s], pri) is not None:
            combos.append(s)
    if not combos:
        raise ValueError("수비 자리를 맞출 수 있는 9명 조합이 없습니다 — 후보 문턱이나 POS_PRIORITY 를 확인하세요")
    if verbose:
        print(f"후보 {n}명 · 9명 조합 {sum(1 for _ in itertools.combinations(rest, 9 - len(must_i))):,}개 중 "
              f"자리를 맞출 수 있는 조합 {len(combos):,}개")

    # ① 거르기 — 24상태, 진루는 팀 공통(9명 평균 병살 · 야수선택)
    base = AdvParams(**(team_br or {}), **(league_fcroe or {}))
    obp = np.array([1 - r["K"] - r["GO"] - r["FO"] - r["FOi"] for r in rates])
    import time as _time
    t0 = _time.time()
    s1 = []
    for k, s in enumerate(combos):
        if verbose and k and k % 500 == 0:
            print(f"  ① {k:,}/{len(combos):,}  {_time.time() - t0:.0f}초", flush=True)
        ev = LineupEvaluator([rates[i] for i in s], params=base, max_pa=max_pa, OR=OR)
        start = tuple(np.argsort(-obp[list(s)]))
        v, lu = _hill(ev, start)
        s1.append((v, s))
    s1.sort(key=lambda x: -x[0])
    rank1 = {s: k + 1 for k, (_, s) in enumerate(s1)}
    if verbose:
        print(f"  ① 끝 {_time.time() - t0:.0f}초 — ② 상위 {top_a}개 24상태 9! 전수", flush=True)

    # ② 좁히기 — 24상태 9! 전수
    s2 = []
    for v1, s in s1[:top_a]:
        _, vals = evaluate_all(LineupEvaluator([rates[i] for i in s], params=base, max_pa=max_pa, OR=OR))
        s2.append((float(vals.max()), s))
    s2.sort(key=lambda x: -x[0])
    rank2 = {s: k + 1 for k, (_, s) in enumerate(s2)}
    if verbose:
        print(f"  ② 끝 {_time.time() - t0:.0f}초 — ③ 상위 {top_b}개 정확 계산 9! 전수", flush=True)

    # ③ 정하기 — 정확 계산(4번 3부 ④ 전부와 같은 재료)
    s3 = []
    for v2, s in s2[:top_b]:
        rt = [rates[i] for i in s]
        ev0 = LineupEvaluator(rt)
        opp = gidp_opportunity_rate(ev0, tuple(range(9)))
        sub = lambda a: [a[i] for i in s]
        gi = [v for v, _, _ in estimate_gidp(sub(gdp), sub(pas), rt, opp, gdp_opps=sub(gopp), gb_force=sub(gbf))]
        fc = [v for v, _, _ in estimate_fc(sub(fcf), sub(pas), rt, opp, gdp_opps=sub(gopp), gb_force=sub(gbf))]
        ps = B.to_advparams([br_rows[i] for i in s], gidp_values=gi, fc_values=fc, league=league_fcroe)
        ev = IdEvaluator(rt, ps, max_pa=max_pa, OR=OR)
        ev.prepare_all()
        lus, vals = evaluate_all_id(ev)
        s3.append((float(vals.max()), s, tuple(int(x) for x in lus[vals.argmax()])))
        del ev
    s3.sort(key=lambda x: -x[0])
    if verbose:
        print(f"  ③ 끝 {_time.time() - t0:.0f}초", flush=True)

    rows = []
    for k, (v3, s, lu) in enumerate(s3):
        rows.append({"순위": k + 1, "정확 최고 R/G": round(v3, 4), "② 9! 순위": rank2[s], "① 거르기 순위": rank1[s],
                     "9명": " · ".join(cand[i] for i in s)})
    for v2, s in s2[top_b:]:
        rows.append({"순위": None, "정확 최고 R/G": None, "② 9! 순위": rank2[s], "① 거르기 순위": rank1[s],
                     "② 24상태 R/G": round(v2, 4), "9명": " · ".join(cand[i] for i in s)})
    win = s3[0][1]
    test = {"1위의 ② 순위": rank2[win], "1위의 ① 순위": rank1[win], "top_b": top_b, "top_a": top_a,
            "통과": rank2[win] < top_b and rank1[win] < top_a,
            "1 · 2위 차(점/시즌)": round((s3[0][0] - s3[1][0]) * 144, 3) if len(s3) > 1 else None}
    return dict(best=[cand[i] for i in win], best_val=s3[0][0], table=pd.DataFrame(rows), test=test,
                n_combos=len(combos))

"""
단계별 최적 라인업 — 사용자 명단 · 세 단계 · 같은 seed 시뮬 (2026-10-29 사용자 설계)
================================================================================
명단 = `결과/후보명단_초안_2026.xlsx`(시트마다 그 팀 — 사용자가 노란 칸을 고침): 구분(선발 가능 · 주전 · 백업 · (1군 아님) · (방출)),
주포지션 · 부포지션 · 비상 포지션, 지명 가능(O · X). 그날 1군 명단에 있는 선수만 후보.

세 단계(10-29 사용자 "11명 중 9명 → 13명 중 9명 → 1군 전부")
  A 선발 가능 · B 주전까지(+ 주전) · C 1군 전부(+ 백업). '(1군 아님)' · '(방출)' 은 후보 아님.
  단계마다 수비 자리를 채우는 9명 조합 전부 → 간단 타순(출루 순) 보통 마르코프 상위 TOPQ → 조합마다 9! 상위 `SL.N_EXACT` 타순을
  주자 신원 정확 계산(3번 10부 `one_game_x` 와 같은 고르기) → 단계마다 상위 TOPK.
  그 라인업들 + 실제(3번) · 예상(7번) · 지금 규칙 최적(데이터 자리 자격)을 **같은 seed 로 n 번씩**(공통 난수 — 라인업끼리 차이의 흔들림이 작음).
  단계마다 1위(정확 계산 기대득점 — 지금 규칙 최적과 같은 기준) = '최적A · 최적B · 최적C'.

자리 규칙(10-29 사용자)
  - 9명 안에서 주 → 부 → 비상 순으로 자리를 줌(자리 단계 합이 가장 작은 배치). 주포지션 선수를 벤치에 두고 부포지션 선수를 세우는 것은 됨.
  - 비상 포지션은 그 자리를 주 · 부로 가진 후보가 벤치에 아무도 없을 때만(땜빵 — 예: 이영빈).
  - 지명타자 = '지명 가능' O 만.
  - 고정(팀마다, 그날 후보에 있을 때만 — 출전 불가면 빠짐): LG 박해민 = 중견, 오스틴 = 1루 아니면 지명(늘 라인업).

표(10-29 사용자) — 득점 · 승률 둘 다, 각각 1위 대비 차이 ± 95 %(t 분포 — 11-28, 예전 2SE)(같은 seed 짝 비교), 점수별 확률(0점부터 1점 단위 — 라인업 하나라도
1 % 미만인 점수부터 아래는 한 줄로 합침).

통계적으로 짚을 점
  - 실제 라인업과의 비교는 모델 안의 비교(선수 실력 추정 오차 · 같은 모델로 고른 몫이 들어 있음 — 고른 라인업이 모델 안에서 유리해 보임).
  - 승률 = 승 ÷ (승 + 패), 무는 따로. 승률 차의 ± 95 % 는 두 라인업 모두 승패가 난 시뮬끼리 짝지어 셈.
"""

import copy
import hashlib
import itertools
import os
import time

import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_season_lineup as SL
import _4_ver as VER
import _4_score as SCO        # 11-28 7번 점검 — ± 95 %(t 분포)

PN = {"포수": 2, "1루": 3, "2루": 4, "3루": 5, "유격": 6, "좌익": 7, "중견": 8, "우익": 9, "지명": 0}
PNAME = {v: k for k, v in PN.items()}
TIERS = (("A", "선발 가능", ("선발 가능",)), ("B", "주전까지", ("선발 가능", "주전")), ("C", "1군 전부", ("선발 가능", "주전", "백업")))
NOT_POOL = ("(1군 아님)", "(방출)")
CUT_PCT = 1.0          # 점수별 확률 표 — 라인업 하나라도 이 % 미만인 점수부터 아래는 한 줄로


# ============================================================ 1. 명단(엑셀)
def _split(v):
    return [x.strip() for x in str(v or "").replace(",", "·").split("·") if x.strip()]


def read_roster(path):
    """엑셀 → {팀: {코드: {이름, 구분, 주, 부, 비상(자리 번호 frozenset), 지명(bool)}}}. 시트 이름 = 팀 이름('설명' 시트는 건너뜀)."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    out = {}
    for ws in wb.worksheets:
        if ws.title == "설명":
            continue
        rows = list(ws.iter_rows(values_only=True))
        hi = next((i for i, r in enumerate(rows) if r and r[0] == "선수"), None)
        if hi is None:
            continue
        H = {v: j for j, v in enumerate(rows[hi]) if v}
        team, nocode = {}, []
        for r in rows[hi + 1:]:
            if not r or r[0] in (None, ""):
                continue
            if r[H["코드"]] in (None, ""):
                nocode.append(str(r[0]).strip()); continue
            lv = {}
            for col, k in (("주포지션", "주"), ("부포지션", "부"), ("비상 포지션", "비상")):
                xs = _split(r[H[col]])
                bad = [x for x in xs if x not in PN or x == "지명"]
                if bad:
                    raise ValueError(f"{ws.title} 시트 {r[0]} {col}: 모르는 자리 {bad} — 쓸 수 있는 것 {' · '.join(k_ for k_ in PN if k_ != '지명')}")
                lv[k] = frozenset(PN[x] for x in xs)
            team[int(r[H["코드"]])] = {"이름": str(r[0]).strip(), "구분": str(r[H["구분"]] or "").strip(), **lv,
                                      "지명": str(r[H["지명 가능"]] or "").strip().upper() == "O"}
        out[ws.title] = team
        if nocode:                                        # 11-28 7번 점검 — 코드 빈 선수는 후보에서 빠짐(예전엔 말없이)
            print(f"  ⚠ 알림 — {ws.title} 시트 코드 빈 선수 {len(nocode)}명은 라인업 후보에서 빠짐: {', '.join(nocode)}")
    wb.close()
    return out


def fix_codes(R, fix):
    """fix = {이름: "중견" 또는 "1루 · 지명"} → {코드: 자리 frozenset}. 명단에 없는 이름은 오류."""
    out = {}
    for nm, ps in (fix or {}).items():
        cs = [c for c, r in R.items() if r["이름"] == nm]
        if len(cs) != 1:
            raise ValueError(f"고정 규칙 '{nm}' — 명단 시트에서 {'못 찾음' if not cs else '같은 이름이 여럿'}")
        xs = _split(ps)
        bad = [x for x in xs if x not in PN]
        if bad or not xs:
            raise ValueError(f"고정 규칙 '{nm}' 자리 {ps!r} — 쓸 수 있는 것 {' · '.join(PN)}")
        out[cs[0]] = frozenset(PN[x] for x in xs)
    return out


def roster_fp(R, codes, fixc):
    """저장 열쇠용 — 그날 후보(codes)의 명단 줄 · 고정 규칙 지문(다른 날 · 다른 선수 줄을 고쳐도 이 경기는 그대로)."""
    rows = sorted((int(c), R[c]["구분"], tuple(sorted(R[c]["주"])), tuple(sorted(R[c]["부"])), tuple(sorted(R[c]["비상"])), R[c]["지명"])
                  for c in set(int(x) for x in codes) if c in R)
    return SS.key(rows, sorted((c, tuple(sorted(p))) for c, p in fixc.items()))


def pools(R, codes):
    """그날 후보(codes, 1군 명단 · 확률 있는 타자) → {단계: [코드]}."""
    codes = [int(c) for c in codes]
    return {t: [c for c in codes if c in R and R[c]["구분"] in kinds] for t, _, kinds in TIERS}


def out_of_roster(R, codes):
    """명단 시트의 선발 가능 · 주전 · 백업 중 그날 후보에 없는 선수(이름)."""
    s = set(int(c) for c in codes)
    return [r["이름"] for c, r in R.items() if r["구분"] in TIERS[-1][2] and c not in s]


# ============================================================ 2. 자리 — 9명 조합
def _levels(nine, bench, R, fixc):
    """{코드: {자리: 단계}} — 주 0 · 부 1 · 비상 2(그 자리를 주 · 부로 가진 벤치 후보가 없을 때만) · 지명 0(지명 가능 O). 고정 선수는 고정 자리만."""
    bpos = set()
    for b in bench:
        bpos |= R[b]["주"] | R[b]["부"]
    L = {}
    for c in nine:
        if c in fixc:
            L[c] = {p: 0 for p in fixc[c]}
            continue
        r, d = R[c], {}
        for p in r["비상"]:
            if p not in bpos:
                d[p] = 2
        for p in r["부"]:
            d[p] = 1
        for p in r["주"]:
            d[p] = 0
        if r["지명"]:
            d[0] = 0
        L[c] = d
    return L


def _assign(nine, L):
    """9자리(수비 8 + 지명) — 단계 합이 가장 작은 배치 ({자리: 코드}, 합), 못 채우면 (None, None)."""
    pos = sorted(SL.FIELD + [0], key=lambda p: sum(p in L[c] for c in nine))
    best = [None, 10 ** 6]

    def bt(i, used, cost, asg):
        if cost >= best[1]:
            return
        if i == len(pos):
            best[0], best[1] = dict(asg), cost
            return
        p = pos[i]
        for c in sorted((c for c in nine if c not in used and p in L[c]), key=lambda c: L[c][p]):
            asg[p] = c
            bt(i + 1, used | {c}, cost + L[c][p], asg)
            del asg[p]
    bt(0, frozenset(), 0, {})
    return (best[0], best[1]) if best[0] else (None, None)


def combos_tier(pool, R, fixc):
    """후보(pool)에서 9자리를 채우는 9명 조합 전부 {frozenset: ({자리: 코드}, 자리 단계 합)}. 고정 선수(후보에 있으면)는 늘 들어감."""
    fx = [c for c in pool if c in fixc]
    rest = [c for c in pool if c not in fixc]
    k = 9 - len(fx)
    out = {}
    if k < 0 or len(rest) < k:
        return out
    ps = set(pool)
    for sub in itertools.combinations(rest, k):
        nine = fx + list(sub)
        asg, cost = _assign(nine, _levels(nine, ps.difference(nine), R, fixc))
        if asg:
            out[frozenset(nine)] = (asg, cost)
    return out


# ============================================================ 3. 고르기 — 빠른 마르코프 → 정확 계산
def exact_best(nine, mats, EX):
    """9명 → 9! 보통 마르코프 상위 `SL.N_EXACT` 타순을 주자 신원 정확 계산 — (타순, 기대득점, 분포)."""
    best = None
    for o in SL._top_orders([mats[c] for c in nine], SL.N_EXACT):
        lu = [nine[i] for i in o]
        r, d = EX.expected(lu)
        if best is None or r > best[1]:
            best = (lu, r, d)
    return best


def tier_tops(P, R, fixc, vec, mats, EX, topq=10, topk=3):
    """단계마다 {이름, 후보, 조합, 상위: [{타순, 위치 {코드: 자리}, 정확, 분포, 빠른, 빠른순위, 자리단계}]} — 상위 = 정확 계산 순 topk 개.
    같은 9명은 단계끼리 한 번만 정확 계산."""
    memo, out = {}, {}
    for t, name, _ in TIERS:
        pool = [c for c in P[t] if c in mats and c in vec]
        C = combos_tier(pool, R, fixc)
        quick = sorted(((SL.runs_of([mats[c] for c in sorted(k, key=lambda c: -vec[c][SL.OB].sum())]), k) for k in C),
                       key=lambda x: -x[0])
        tops = []
        for qi, (qr, k) in enumerate(quick[:topq]):
            if k not in memo:
                memo[k] = exact_best(sorted(k), mats, EX)
            lu, r, d = memo[k]
            asg, cost = C[k]
            tops.append({"타순": [int(c) for c in lu], "위치": {int(c): int(p) for p, c in asg.items()}, "정확": float(r), "분포": np.asarray(d),
                         "빠른": float(qr), "빠른순위": qi + 1, "자리단계": int(cost)})
        tops.sort(key=lambda e: -e["정확"])
        out[t] = {"이름": name, "후보": len(pool), "조합": len(C), "상위": tops[:topk]}
    return out


def candidates(tiers, extra, EX):
    """세 단계 상위 + extra [(출처, 타순, 위치 {코드: 자리} 또는 None)] → 굴릴 라인업 목록(같은 타순은 하나로, 출처를 합침).
    출처 = 'A1'(A 단계 1위) · '실제' · '예상' · '지금 규칙 최적' 등."""
    out = {}
    for t, d in tiers.items():
        for i, e in enumerate(d["상위"]):
            o = out.setdefault(tuple(e["타순"]), {"타순": list(e["타순"]), "출처": [], "위치": dict(e["위치"]), "정확": e["정확"], "분포": e["분포"]})
            o["출처"].append(f"{t}{i + 1}")
    for lab, lu, pos in extra:
        if not lu or len(lu) != 9 or any(c is None for c in lu):
            continue
        lu = [int(c) for c in lu]
        if tuple(lu) not in out:
            try:
                r, d = EX.expected(lu)
            except (KeyError, IndexError):          # 확률 없는 선수가 있는 라인업(7번 예상 라인업 등) — 표에서 뺌
                continue
            out[tuple(lu)] = {"타순": lu, "출처": [], "위치": {int(c): int(p) for c, p in (pos or {}).items() if p is not None}, "정확": float(r), "분포": np.asarray(d)}
        out[tuple(lu)]["출처"].append(lab)
    return list(out.values())


def best_of(cands, t):
    """단계 t 의 1위(출처 't1') 라인업 번호 — 없으면 None."""
    return next((i for i, c in enumerate(cands) if f"{t}1" in c["출처"]), None)


def label_of(cands, lab):
    return next((i for i, c in enumerate(cands) if lab in c["출처"]), None)


# ============================================================ 4. 같은 seed 시뮬 · 요약
def summarize(res):
    """res = [(내 득점 배열, 상대 득점 배열)](같은 seed, 같은 n) → [{득점, 실점, 승률, 무, 점수분포, 득점차 · SE(득점 1위 대비), 승률차 · SE(승률 1위 대비), 순위}]."""
    my = [np.asarray(m, float) for m, _ in res]
    op = [np.asarray(o, float) for _, o in res]
    W = [np.where(m != o, (m > o).astype(float), np.nan) for m, o in zip(my, op)]
    rows = []
    for m, o, w in zip(my, op, W):
        dec = ~np.isnan(w)
        rows.append({"득점": float(m.mean()), "실점": float(o.mean()), "승률": float(np.nanmean(w) * 100) if dec.any() else np.nan,
                     "무": float((~dec).mean() * 100), "점수분포": np.bincount(m.astype(int), minlength=31).astype(np.int64), "n": len(m)})
    if not rows:
        return rows
    ir = int(np.argmax([r["득점"] for r in rows]))
    iw = int(np.nanargmax([r["승률"] for r in rows]))
    for i, r in enumerate(rows):
        d = my[i] - my[ir]
        r["득점차"], r["득점차SE"] = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if i != ir else 0.0
        k = ~np.isnan(W[i]) & ~np.isnan(W[iw])
        dw = (W[i][k] - W[iw][k]) * 100
        r["승률차"], r["승률차SE"] = (float(dw.mean()), float(dw.std(ddof=1) / np.sqrt(k.sum()))) if i != iw and k.sum() > 1 else (0.0, 0.0)
    for col in ("득점", "승률"):
        o = np.argsort([-(r[col] if r[col] == r[col] else -1e9) for r in rows], kind="stable")
        for rank, i in enumerate(o, 1):
            rows[i][f"{col}순위"] = rank
    return rows


def sim_lineup(SEA, S, row, ent, B, M, RR, X, team, lu, n, seed):
    """3번 — 그 경기(지난 경기) 상대 = 실제 선발 · 라인업 · 그날 불펜(경기 전 예측 운용, 7부 'bullpen' 과 같음), team 쪽 라인업만 lu 로. → (내 득점, 상대 득점)."""
    import _4_pen_pick as PP
    import _4_season_run as RS
    A, H, pinfo = PP._sides(SEA, S, row, ent, B)
    side = H if row.home_team == team else A
    side.lineup = [int(c) for c in lu]
    r = RS.run_game(PP.make_sim(SEA, S, seed, RR, X, row.stadium, M, pinfo), A, H, "bullpen", n)
    h, a = np.asarray(r["home"], np.int16), np.asarray(r["away"], np.int16)
    return (h, a) if row.home_team == team else (a, h)


def _play_task(i):
    """7번 자식 — `LVX.play` 하나(재료는 `_4_par_games._P`)."""
    import _4_par_games as PAR
    import _4_live_ind as LVX
    P = PAR._P
    hlu, alu = P["jobs"][i]
    r, _, _ = LVX.play(P["SEA"], P["S"], P["RR"], P["home"], P["away"], True, hlu, alu, P["hsp"], P["asp"], P["ent"], P["n"], seed=P["seed"],
                       X=P["X"], stadium=P["stadium"], pick=P["pick"], date=P["date"])
    return i, np.asarray(r["home"], np.int16), np.asarray(r["away"], np.int16)


def play_many(SEA, S, RR, home, away, jobs, hsp, asp, ent, n, X, stadium, pick, date, seed=0, n_workers=1, log=print):
    """7번 — jobs = [(홈 라인업, 원정 라인업)] 를 같은 seed 로 n 번씩(`LVX.play`, 기본 seed 0 = 6부 ① 예상 라인업과 같은 방식).
    반환 [(홈 득점, 원정 득점)]. n_workers > 1 이면 동시에(`_4_par_games._pool`) — 결과는 하나씩과 같음."""
    import _4_live_ind as LVX
    import _4_par_games as PAR
    t0 = time.time()
    out = [None] * len(jobs)
    nw = max(1, min(int(n_workers or 1), len(jobs)))
    if nw > 1:
        payload = {"SEA": SEA, "S": S, "RR": RR, "home": home, "away": away, "jobs": jobs, "hsp": hsp, "asp": asp, "ent": ent, "n": n,
                   "seed": seed, "X": X, "stadium": stadium, "pick": pick, "date": date}
        cnt = [0]

        def _done(t, r):
            out[r[0]] = (r[1], r[2]); cnt[0] += 1
            if log:
                log(f"    시뮬 {cnt[0]}/{len(jobs)} · 경과 {PAR._fmt(time.time() - t0)}")
        PAR._pool(_play_task, list(range(len(jobs))), nw, payload, _done)
    else:
        for i, (hlu, alu) in enumerate(jobs):
            r, _, _ = LVX.play(SEA, S, RR, home, away, True, hlu, alu, hsp, asp, ent, n, seed=seed, X=X, stadium=stadium, pick=pick, date=date)
            out[i] = (np.asarray(r["home"], np.int16), np.asarray(r["away"], np.int16))
            if log:
                log(f"    시뮬 {i + 1}/{len(jobs)} · 경과 {PAR._fmt(time.time() - t0)}")
    return out


def _peak_gb():
    """이 프로세스가 지금까지 쓴 메모리 최대(GB) — Windows 최대 작업 집합 · 리눅스 최대 RSS. 못 재면 None. (11-18 — 동시 개수를 정할 실제 값)"""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        v = getattr(mi, "peak_wset", None)
        if v:
            return v / 1e9
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            m = _PMC(); m.cb = ctypes.sizeof(_PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(m), m.cb):
                return m.PeakWorkingSetSize / 1e9
        except Exception:
            return None
        return None
    try:                                                                          # 11-19 — 리눅스는 이 프로세스 메모리 최대(VmHWM). ru_maxrss 는 spawn 직전 부모 크기가 섞임
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except Exception:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9      # 리눅스 = KB
    except Exception:
        return None


def _job_task(i):
    """7번 6 · 7부 자식 — 경기 · 라인업 하나(`LVX.play`, 재료는 `_4_par_games._P`). 11-18.
    job 의 full=True 면 (결과 r 전체, 원정 Side, 홈 Side) — 7부 타자 · 투수 표 · 상대 선발 몫, 아니면 (홈 득점, 원정 득점).
    반환 (번호, 결과, 이 자식 메모리 최대 GB — 재료 읽기 포함)."""
    import _4_par_games as PAR
    P = PAR._P
    out = _one(P["SEA"], P["S"], P["RR"], P["ent"], P["X"], P["pick"], P["date"], P["jobs"][i])
    return i, out, _peak_gb()


def _one(SEA, S, RR, ent, X, pick, date, j):
    import _4_live_ind as LVX
    r, a, h = LVX.play(SEA, S, RR, j["home"], j["away"], True, j["hlu"], j["alu"], j["hsp"], j["asp"], ent, j["n"],
                       seed=j.get("seed", 0), X=X, stadium=j["stadium"], pick=pick, date=date,
                       fatigue=j.get("fatigue", True))      # 11-19 — 7번 5부(`_4_league.week_games`)는 둘째 날부터 fatigue=False. 안 주면 예전과 같은 True
    if j.get("full"):
        return r, a, h
    return np.asarray(r["home"], np.int16), np.asarray(r["away"], np.int16)


def play_jobs(SEA, S, RR, ent, X, pick, date, jobs, n_workers=None, per_worker_gb=1.0, log=print, slim=True):
    """7번 6 · 7부(11-18 사용자 「6부는 동시 계산으로」 · 「7부도」) — 여러 경기 · 여러 라인업을 한꺼번에 동시에.
    jobs = [dict(home, away, hlu, alu, hsp, asp, n, stadium, seed=0)] — 하나씩 `LVX.play` 와 같은 seed 라 결과는 하나씩 굴린 것과 같음.
    n_workers = None 이면 자동(`_4_par_games.auto_workers` — 논리 프로세서 · 남은 메모리), 1 이면 하나씩. 긴 것(n 큰 것)부터 넘김.
    반환 jobs 순서대로 (홈 득점, 원정 득점)(int16) — job 에 full=True 면 (결과 r 전체, 원정 Side, 홈 Side)(7부).
    slim=True(11-19 사용자 「메모리 줄이자」) — 자식에게 SEA · S 의 쓰는 칸만(`_4_par_games.pool_slim`, 결과 같음). False = 예전(전부)."""
    import _4_par_games as PAR
    t0 = time.time()
    out = [None] * len(jobs)
    if not jobs:
        return out
    nw, why = PAR.auto_workers(len(jobs), per_worker_gb) if n_workers is None else (max(1, min(int(n_workers), len(jobs))), "직접 지정")
    order = sorted(range(len(jobs)), key=lambda i: -int(jobs[i]["n"]))
    tot = sum(int(j["n"]) for j in jobs)
    if log:
        log(f"  동시 계산 — 경기 · 라인업 {len(jobs)}개(모두 {tot:,}번) · 동시 {nw}개 ({why})")
    cnt, peak = [0], []

    def _done(t, r):
        out[r[0]] = r[1]; cnt[0] += 1
        if len(r) > 2 and r[2]:
            peak.append(r[2])
        if log:
            j = jobs[r[0]]
            log(f"    {cnt[0]}/{len(jobs)} 끝 — {j.get('tag', '')} {int(j['n']):,}번 · 경과 {PAR._fmt(time.time() - t0)}"
                + (f" · 이 자식 메모리 최대 {r[2]:.2f}GB" if len(r) > 2 and r[2] else ""))
    if nw > 1:
        payload = {"SEA": SEA, "S": S, "RR": RR, "ent": ent, "X": X, "pick": pick, "date": date, "jobs": jobs}
        t1 = time.time()
        info = PAR.pool_slim(_job_task, order, nw, payload, _done) if slim else {"thr": PAR._pool(_job_task, order, nw, payload, _done)}
        if log:                                                      # 11-18 — 동시 개수를 정할 실제 값(하나당 메모리)
            log(f"  동시 계산 끝 {PAR._fmt(time.time() - t1)} — 자식 하나당 메모리 최대 "
                + (f"{max(peak):.2f}GB(평균 {np.mean(peak):.2f}GB) · 지금 가정 {per_worker_gb:g}GB · 지금 남은 메모리 {PAR.avail_gb() or float('nan'):.1f}GB" if peak else "못 잼"))
            _slim_log(info, log)
    else:
        for i in order:
            _done(i, (i, _one(SEA, S, RR, ent, X, pick, date, jobs[i])))
    return out


def _slim_log(info, log):
    """11-19 — 자식에게 넘긴 재료 크기(줄이기 전 → 뒤) · 줄인 재료에 없어 전체에서 채운 칸(있으면 `_4_par_games.SEA_KEEP` · `S_KEEP` 에 더할 것)."""
    if "full_mb" in info:
        log(f"  자식 재료 SEA · S {info['full_mb']:.0f}MB → {info['slim_mb']:.0f}MB(쓰는 칸만, 11-19)")
    if info.get("missed"):
        log(f"  ⚠ 자식이 줄인 재료에 없는 칸을 써서 전체를 읽음(결과는 같음, 그 자식 메모리만 예전만큼): {', '.join(info['missed'])}")


def _open_task(i):
    """7번 6부 가-3 자식 — 개막 예상 라인업 하나(`_4_live_pen.opening_lineup`, 재료는 `_4_par_games._P`). 11-19.
    반환 (번호, 타순 또는 None, 이 자식 메모리 최대 GB)."""
    import _4_par_games as PAR
    P = PAR._P
    return i, _open_one(P, P["tasks"][i]), _peak_gb()


def _open_one(P, t):
    import _4_live_pen as LP
    return LP.opening_lineup(P["SEA"], P["S"], t["R"], t["fixc"], t["cands"], t["opp"], t["opp_sp"], t["opp_roster_p"], t["home"],
                             P["B"], P["M"], P["ctx"], P["date"], P["X"], t["stadium"], P["RR"], t["topq"], t["topk"], s_share=t["s_share"])


def opening_many(SEA, S, RR, X, B, M, ctx, date, tasks, n_workers=None, per_worker_gb=1.0, log=print, slim=True):
    """7번 6부 가-3(11-19 사용자 「동시 계산하자」) — 그 시즌 경기가 없는 팀(개막)의 예상 라인업(`_4_live_pen.opening_lineup` — 후보명단 A 1위)을
    팀마다 한꺼번에 동시에. tasks = [dict(R, fixc, cands, opp, opp_sp, opp_roster_p, home, stadium, topq, topk, s_share, tag)].
    난수 없는 계산이라 하나씩 한 것과 같은 타순(numpy 스레드 수만 달라 소수 15째 자리가 다를 수는 있음 — `_4_par_games` 머리글).
    예전: 경기마다 차례로(03-28 리허설 10팀 1시간 33분). 반환 tasks 순서대로 타순(또는 None)."""
    import _4_par_games as PAR
    t0 = time.time()
    out = [None] * len(tasks)
    if not tasks:
        return out
    nw, why = PAR.auto_workers(len(tasks), per_worker_gb) if n_workers is None else (max(1, min(int(n_workers), len(tasks))), "직접 지정")
    if log:
        log(f"  개막 예상 라인업 동시 계산 — {len(tasks)}팀 · 동시 {nw}개 ({why})")
    cnt, peak = [0], []

    def _done(t, r):
        out[r[0]] = r[1]; cnt[0] += 1
        if len(r) > 2 and r[2]:
            peak.append(r[2])
        if log:
            log(f"    {cnt[0]}/{len(tasks)} 끝 — {tasks[r[0]].get('tag', '')} · 경과 {PAR._fmt(time.time() - t0)}"
                + (f" · 이 자식 메모리 최대 {r[2]:.2f}GB" if len(r) > 2 and r[2] else ""))
    if nw > 1:
        payload = {"SEA": SEA, "S": S, "RR": RR, "X": X, "B": B, "M": M, "ctx": ctx, "date": date, "tasks": tasks}
        info = PAR.pool_slim(_open_task, list(range(len(tasks))), nw, payload, _done) if slim else {"thr": PAR._pool(_open_task, list(range(len(tasks))), nw, payload, _done)}
        if log:
            log(f"  개막 예상 라인업 끝 {PAR._fmt(time.time() - t0)} — 자식 하나당 메모리 최대 "
                + (f"{max(peak):.2f}GB(평균 {np.mean(peak):.2f}GB) · 지금 가정 {per_worker_gb:g}GB" if peak else "못 잼"))
            _slim_log(info, log)
    else:
        P = {"SEA": SEA, "S": S, "RR": RR, "X": X, "B": B, "M": M, "ctx": ctx, "date": date}
        for i, t in enumerate(tasks):
            _done(i, (i, _open_one(P, t)))
    return out


# ============================================================ 5. 표
def _lu_txt(c, names):
    return " ".join(f"{names.get(x, x)}" + (f"({PNAME[c['위치'][x]]})" if x in c.get("위치", {}) else "") for x in c["타순"])


def compare_table(v, names):
    """라인업 비교 표(승률 순) — 출처 · 타순(자리) · 정확 계산 · 득점(순위, 득점 1위 대비 ± 95 %) · 승률(순위, 승률 1위 대비 ± 95 %) · 무."""
    rows = []
    for c, s in zip(v["후보라인업"], v["시뮬"]):
        rows.append({"출처": " · ".join(c["출처"]), "타순(자리)": _lu_txt(c, names), "정확 계산": round(c["정확"], 3),
                     "득점": round(s["득점"], 3), "득점 순위": s["득점순위"], "득점 차(1위 대비 ± 95 %)": f"{s['득점차']:+.3f} ± {SCO.t95(s['n'] - 1) * s['득점차SE']:.3f}",
                     "승률 %": round(s["승률"], 2), "승률 순위": s["승률순위"], "승률 차 %p(1위 대비 ± 95 %)": f"{s['승률차']:+.3f} ± {SCO.t95(s['n'] - 1) * s['승률차SE']:.3f}",
                     "무 %": round(s["무"], 2)})
    df = pd.DataFrame(rows)
    df.index = range(1, len(df) + 1)
    return df.sort_values(["승률 순위"]).rename_axis("번호")


def score_table(v, cut=CUT_PCT):
    """점수별 확률(%) — 0점부터 1점 단위, 라인업 하나라도 cut % 미만인 점수부터 아래는 'k점 이상' 한 줄. 열 = 비교 표의 번호 · 출처(승률 순)."""
    S = v["시뮬"]
    L = max(len(s["점수분포"]) for s in S)
    P = np.array([np.pad(s["점수분포"], (0, L - len(s["점수분포"]))) / max(s["점수분포"].sum(), 1) * 100 for s in S])
    k = next((j for j in range(L) if P[:, j].min() < cut), L)
    order = sorted(range(len(S)), key=lambda i: S[i]["승률순위"])
    cols = {f"{i + 1} {' · '.join(v['후보라인업'][i]['출처'])}": list(P[i, :k]) + ([P[i, k:].sum()] if k < L else []) for i in order}
    idx = [f"{j}점" for j in range(k)] + ([f"{k}점 이상"] if k < L else [])
    return pd.DataFrame(cols, index=idx)


# ============================================================ 6. 3번 10부 (3) — 지난 경기마다(LG)
_MK = {}


def _markov(SEA):
    k = id(SEA)
    if k not in _MK:
        _MK.clear()
        _MK[k] = SL.markov_tables(SEA)
    return _MK[k]


def game_3(SEA, row, ent, R, fixc, g10, B, M, ctx, RR, X, n, seed, n_rep, topq, topk, team):
    """한 경기 — 3번 10부(`one_game_x`)와 같은 선수 벡터(그날 상대 선발 + 그날 불펜 · 타자 손별 무게, 구장 · 개인 좌우 · 병살 · 고의4구),
    세 단계 상위 + 실제 · 지금 규칙 최적(10부 결과 g10)을 같은 seed 로 n 번, 실제 · 지금 규칙 최적 · 최적A · B · C 를 그 경기 성적으로 n_rep 번(같은 seed)."""
    import _4_pen_pick as PP
    import _4_lineup_exact as LX
    import _4_league as LG
    S = SEA.state(row.game_date)
    my_home = row.home_team == team
    opp = row.away_team if my_home else row.home_team
    side, note = SS.pregame_side(SEA, S, row.game_id, opp, ent)
    pw = PP.pen_w_of(B, M, ctx, SEA.season, gid=row.game_id, ent=ent)(side, S)
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean())
    roster_b = [int(c) for c in ent.get(team, {}).get("타자", []) if SS.has_rec(S, c, "b")]
    act = [int(c) for c in g10["실제"]["타순"]]
    opt0 = (g10.get("최적") or {}).get("타순")
    allc = sorted(set(roster_b) | set(act) | set(int(c) for c in (opt0 or [])))
    vec = SL.batter_vectors_x(SEA, S, allc, side.starter, side.pen, my_home, s_share, opp, X, row.stadium, pen_w=pw)
    Mk = _markov(SEA)
    mats = {c: SL.player_matrix_x(v, Mk, SEA, c, X) for c, v in vec.items()}
    EX = LX.Exact(SEA, vec, RR, X)
    tiers = tier_tops(pools(R, roster_b), R, fixc, vec, mats, EX, topq, topk)
    extra = [("실제", act, g10["실제"].get("위치")), ("지금 규칙 최적", opt0, (g10.get("최적") or {}).get("위치"))]
    cands = candidates(tiers, extra, EX)
    summ = summarize([sim_lineup(SEA, S, row, ent, B, M, RR, X, team, c["타순"], n, seed) for c in cands])
    rep = {}
    for lab, i in [("실제", label_of(cands, "실제")), ("지금 규칙 최적", label_of(cands, "지금 규칙 최적"))] + [(f"최적{t}", best_of(cands, t)) for t, _, _ in TIERS]:
        if i is not None:
            rep[lab] = LG.replay_runs(SEA, row, team, {lab: cands[i]["타순"]}, RR, X, n_rep, seed)[lab]   # 같은 seed(라벨마다 따로 불러 seed 같게)
    mine, theirs = (row.final_home_score, row.final_away_score) if my_home else (row.final_away_score, row.final_home_score)
    return {"game_id": row.game_id, "날짜": str(row.game_date), "상대": opp, "홈": my_home, "상대선발": side.starter, "메모": list(note),
            "실제득점": int(mine), "실제실점": int(theirs), "명단밖": out_of_roster(R, roster_b),
            "단계": {t: {k: d[k] for k in ("이름", "후보", "조합")} for t, d in tiers.items()},
            "후보라인업": cands, "시뮬": summ, "n": n, "seed": seed, "그경기성적": rep, "n_rep": n_rep}


def season_3(SEA, E, B, M, ctx, LRES, R_team, fix, folder, RR_of, X_of, n, seed=777, n_rep=1000, topq=10, topk=3, team=None,
             key=None, fp=None, log=print):
    """3번 10부 (3) — 10부 결과(LRES, 경기마다 실제 · 지금 규칙 최적)마다 `game_3`(경기마다 저장 '단계최적_{팀}_{game_id}').
    열쇠 = 엔진 판 · 불펜 모형 · 설정 · 그날 명단 · 그날 후보의 명단 시트 줄 · 고정 규칙 · 굴리는 수 · seed · 경기 전 기록 수 · 경기 자료 지문 ·
    주루 k(key) · 실제 · 지금 규칙 최적 타순 — 새 경기가 붙어도 지난 경기 열쇠는 그대로(그 경기 전 기록 · 그 경기 지문만 봄).
    `_4_par_games.cached_parallel(prefix='단계최적_{팀}_')` 로 경기를 동시에."""
    import _4_pen_pick as PP
    import _4_roster as RO
    import _4_league as LG
    team = team or SEA.cfg["MY_TEAM"]
    fixc = fix_codes(R_team, fix)
    ch = SS.key(PP.lineup_ch(M, ctx), VER.code("_4_lineup_tier"), LG.REPLAY_VER, VER.own_hash("_4_league", LG.replay_runs, LG.actual_replay_sides))      # 12-05 사용자 답 4 · 12-04 13번 후보 7
    cfg = VER.cfg_key(SEA.cfg)
    G = SEA.games.set_index("game_id")
    out, new, t0 = [], 0, time.time()
    for i, g in enumerate(LRES):
        gid = g["game_id"]
        if gid not in G.index or not g.get("실제") or not g["실제"].get("타순"):
            continue
        row = pd.Series({**G.loc[gid].to_dict(), "game_id": gid})
        ent = E(row)
        codes = ent.get(team, {}).get("타자", [])
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp_ = (len(cur), int(cur.runs.fillna(0).sum()), int((SEA.pa.game_id == gid).sum()))
        k = SS.key(ch, cfg, RO.ekey(ent), gid, roster_fp(R_team, codes, fixc), topq, topk, SL.N_EXACT, n, seed, n_rep, fp_,
                   None if fp is None else fp.get(gid), key, tuple(g["실제"]["타순"]), tuple((g.get("최적") or {}).get("타순") or ()))
        v, hit = SS.cached(folder, f"단계최적_{team}_{gid}", k,
                           lambda: game_3(SEA, row, ent, R_team, fixc, g, B, M, ctx, RR_of(row.game_date), X_of(row.game_date, SEA.state(row.game_date)),
                                          n, seed, n_rep, topq, topk, team))
        new += (not hit)
        if v:
            out.append(v)
        if log and not hit:
            log(f"  [{team}] {i + 1}/{len(LRES)} {gid} 새로 계산 · 경과 {time.time() - t0:.0f}초")
    if log:
        log(f"[{team}] 단계 최적 {len(out)}경기 — 새로 계산 {new}")
    return out


def _pick(v, lab):
    if lab.startswith("최적") and len(lab) == 3:
        return best_of(v["후보라인업"], lab[-1])
    return label_of(v["후보라인업"], lab)


LABS = ("실제", "지금 규칙 최적", "최적A", "최적B", "최적C")


def season_table(TRES, names):
    """경기마다 한 줄 — 실제 · 지금 규칙 최적 · 최적A · B · C 의 정확 계산 · 시뮬 득점 · 승률, 득점 1위 · 승률 1위 출처, 단계별 후보 · 조합 수."""
    rows = []
    for v in TRES:
        r = {"날짜": v["날짜"], "상대": v["상대"], "홈": "홈" if v["홈"] else "원정", "실제득점": v["실제득점"], "실제실점": v["실제실점"],
             "명단밖": " · ".join(v["명단밖"])}
        for t, d in v["단계"].items():
            r[f"{t} 후보 · 조합"] = f"{d['후보']} · {d['조합']}"
        for lab in LABS:
            i = _pick(v, lab)
            r[f"{lab} 정확"] = v["후보라인업"][i]["정확"] if i is not None else np.nan
            r[f"{lab} 득점"] = v["시뮬"][i]["득점"] if i is not None else np.nan
            r[f"{lab} 승률"] = v["시뮬"][i]["승률"] if i is not None else np.nan
        S = v["시뮬"]
        r["득점 1위"] = " · ".join(v["후보라인업"][int(np.argmin([s["득점순위"] for s in S]))]["출처"])
        r["승률 1위"] = " · ".join(v["후보라인업"][int(np.argmin([s["승률순위"] for s in S]))]["출처"])
        for lab in ("최적A", "최적B", "최적C"):
            i = _pick(v, lab)
            r[f"{lab} 타순"] = " ".join(str(names.get(c, c)) for c in v["후보라인업"][i]["타순"]) if i is not None else ""
        rows.append(r)
    return pd.DataFrame(rows)


def vs_actual(TRES):
    """최적A · B · C · 지금 규칙 최적 − 실제 — 경기 평균 ± 95 %(t 분포)(경기끼리 흔들림, 시뮬 잡음 포함) · 144경기 환산.
    정확 계산 · 시뮬 득점 · 시뮬 승률(%p) · 그 경기 성적(⑦ − ③, 같은 seed). 모델 안의 비교."""
    rows = []
    for lab in ("최적A", "최적B", "최적C", "지금 규칙 최적"):
        d = {"정확": [], "득점": [], "승률": [], "그경기": []}
        for v in TRES:
            i, a = _pick(v, lab), label_of(v["후보라인업"], "실제")
            if i is None or a is None:
                continue
            d["정확"].append(v["후보라인업"][i]["정확"] - v["후보라인업"][a]["정확"])
            d["득점"].append(v["시뮬"][i]["득점"] - v["시뮬"][a]["득점"])
            d["승률"].append(v["시뮬"][i]["승률"] - v["시뮬"][a]["승률"])
            if lab in v["그경기성적"] and "실제" in v["그경기성적"]:
                d["그경기"].append(v["그경기성적"][lab]["득점"] - v["그경기성적"]["실제"]["득점"])
        r = {"비교": f"{lab} − 실제", "경기": len(d["득점"])}
        for k_, nm in (("정확", "정확 계산 득점"), ("득점", "시뮬 득점"), ("승률", "시뮬 승률 %p"), ("그경기", "그 경기 성적 득점")):
            x = np.asarray(d[k_], float)
            r[nm] = round(x.mean(), 3) if len(x) else np.nan
            r[f"{nm} ± 95 %"] = round(SCO.t95(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)), 3) if len(x) > 1 else np.nan     # 11-28 — t 분포(예전 2SE)
        r["144경기 환산 득점(시뮬)"] = round(r["시뮬 득점"] * 144, 3) if r["경기"] else np.nan
        r["144경기 환산 승(시뮬)"] = round(r["시뮬 승률 %p"] / 100 * 144, 3) if r["경기"] else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def seven_tier(RES_ALL, LRES, rep, TRES, team):
    """3번 10부 (2) 일곱 열(`LG.team_dists`) + ⑥A ⑦A ⑥B ⑦B ⑥C ⑦C(최적A · B · C 의 정확 계산 분포 · 그 경기 성적 분포) — 단계 최적을 계산한 경기만.
    행 = 평균 · 중앙값 · 최빈값 · P15 · P40 · P63 · P79 · P90."""
    import _4_league as LG
    games = {v["game_id"] for v in TRES}
    rep = rep[rep.game_id.isin(games)]
    D = LG.team_dists(RES_ALL, [g for g in (LRES or []) if g["game_id"] in games], rep, team)
    for t, _, _ in TIERS:
        six, sev = [], []
        for v in TRES:
            i = best_of(v["후보라인업"], t)
            if i is not None:
                six.append(v["후보라인업"][i]["분포"])
                if f"최적{t}" in v["그경기성적"]:
                    sev.append(v["그경기성적"][f"최적{t}"]["분포"])
        D[f"⑥{t} 최적{t} · 예상(마르코프)"] = LG.pool_dist(six)
        D[f"⑦{t} 최적{t} · 그 경기 성적"] = LG.pool_dist(sev)
    new = [c for c in D if c not in LG.SEVEN]
    cols = [c for c in LG.SEVEN[:7] if c in D] + new + [c for c in LG.SEVEN[7:] if c in D]   # ① ~ ⑦ · ⑥A ⑦A … · (참고)
    rows = []
    for j, stat in enumerate(LG.STATS):
        rows.append({"통계": stat, **{c: LG.dist_stats(D[c])[j] for c in cols}})
    out = pd.DataFrame(rows).set_index("통계")
    out.attrs["경기"] = len(rep)
    return out


def detail(v, names):
    """한 경기 머리말 문구."""
    tx = " · ".join(f"{t} {d['이름']} 후보 {d['후보']}명 · 조합 {d['조합']}" for t, d in v["단계"].items())
    return (f"{v['날짜']} {'홈' if v['홈'] else '원정'} vs {v['상대']} · 상대 선발 {names.get(v['상대선발'], v['상대선발'])} · 실제 {v['실제득점']} : {v['실제실점']}"
            f" · 명단 밖 {' · '.join(v['명단밖']) or '없음'}\n  {tx} · 라인업 {len(v['후보라인업'])}개 × {v['n']:,}번(같은 seed {v['seed']})")


# ============================================================ 7. 7번 6부 ① — 다음 경기(팀마다 그 팀 시트)
def next_game(SEA, S, R_team, fixc, cands, vec, eng, topq=10, topk=3):
    """7번 — 오늘 후보(cands = 1군 타자 + 예상 라인업)로 세 단계 상위. eng = `LG.engine_x` 결과(mats, EX). 반환 (tiers, P)."""
    mats, EX = eng
    codes = [int(c) for c in cands if int(c) in vec]
    P = pools(R_team, codes)
    return tier_tops(P, R_team, fixc, vec, mats, EX, topq, topk), P


TIER_COLS = ["날짜", "원정", "홈", "팀", "번호", "출처", "타순", "정확", "득점", "실점", "승률", "무", "득점순위", "승률순위", "득점차", "득점차SE",
             "승률차", "승률차SE", "n"]


def log_rows(d, away, home, team, v):
    """7번 기록 줄(`결과/7_단계최적_{시즌}.csv`) — 라인업마다."""
    out = []
    for i, (c, s) in enumerate(zip(v["후보라인업"], v["시뮬"]), 1):
        out.append({"날짜": str(d), "원정": away, "홈": home, "팀": team, "번호": i, "출처": " · ".join(c["출처"]), "타순": " ".join(str(x) for x in c["타순"]),
                    **{k: (round(c["정확"], 4) if k == "정확" else round(s[k], 4) if isinstance(s[k], float) else s[k])
                       for k in ("정확", "득점", "실점", "승률", "무", "득점순위", "승률순위", "득점차", "득점차SE", "승률차", "승률차SE", "n")}})
    return out


def save_log(path, rows):
    """같은 (날짜, 원정, 홈, 팀)은 새것으로 바꿈."""
    new = pd.DataFrame(rows, columns=TIER_COLS)
    if not len(new):
        return new
    if os.path.exists(path):
        old = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        key = set(tuple(str(x) for x in r) for r in new[["날짜", "원정", "홈", "팀"]].itertuples(index=False))
        old = old[[tuple(str(x) for x in r) not in key for r in old[["날짜", "원정", "홈", "팀"]].itertuples(index=False)]]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")
    return new

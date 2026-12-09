"""
복기 — 진 경기 · 비긴 경기를 "이랬다면" 으로 다시 (2026-11-15 사용자, 4번 14부)
====================================================================================================
사용자: "위기에 투수 교체를 안 해서 더 실점한 뒤 교체한 상황, 무사 1루에 번트를 안 해서 병살 · 번트 실패로 점수를 못 낸 상황 —
이런 것들을 종합해서 '이랬다면 이 경기는 이겼다'. 2022 ~ 2026 복기."  계산 = "자책점과 같은 것 — 그 경기 그대로 굴려서".

대상 = 그 팀(MY_TEAM)이 지거나 비긴 정규시즌 경기. 바꾸는 판단(가상 경기로 사용자가 정함):

공격(그 팀 타석)
  번트 실패 → 성공   무사 1루 · 무사 2루 · 무사 1·2루에서 번트를 시도했는데(번트로 끝남, 또는 번트 파울 · 헛스윙 뒤 다른 결과) 결과가
                     번트 성공(타자 아웃 · 주자 한 베이스씩)보다 나쁘면 번트 성공으로. 이닝 · 점수 차 · 타자 무관.
                     (번트 안타 · 야수선택으로 모두 삶 · 강공으로 바꿔 안타처럼 성공보다 좋은 결과는 그대로.)
  강공 병살 → 번트    같은 상황에서 번트를 안 대고 병살(그 타석에 아웃 2개 이상)이면 번트 성공으로. 1회부터 전부.
                     병살이 아닌 아웃(삼진 · 뜬공 · 진루 못 시킨 땅볼)은 그대로(`NOADV` 를 True 로 하면 이것도 바꿈).
  도루 실패 · 견제사 · 주루사   그 주자가 죽지 않았다고 봄(도루 · 견제 = 그 자리, 주루사 = 안타만큼 간 자리). 아웃 수는 실제 그대로,
                     그 반이닝의 실제 뒤 타석으로 그 주자가 들어올 확률이 0.5 를 넘으면 1점(2번 19-3부 재생 타점과 같은 계산).
수비(그 팀 투수)
  투수 교체          위기 = 그 이닝에 그 투수가 한 타자 이상 상대한 뒤 득점권 주자 또는 주자 2명 이상이 된 첫 타석 앞.
                     거기서 안 바꾸고 → 그 투수가 더 실점하고 → 같은 이닝에 교체된 경우만. 그 위기 시작에 **실제로 다음에 올라온 투수**를 올림.
                     그 투수 vs 실제 다음 타자들을 3번 엔진의 맞대결 확률로 이닝 끝까지 `N_SIM` 번 무작위로 굴려, 가장 흔한 쪽(중앙값) 실점을 씀.
                     교체 없이 이닝을 마친 경우 · 위기에서 바로 바꾼 경우 · 주자 없이 맞은 경우 · 고의4구는 그대로.

번트로 바꾼 뒤 = 그 반이닝의 실제 뒤 타석 결과를 그대로 적용(진루만 엔진 전이). 병살이 번트가 되어 아웃이 남으면 실제 다음 타자들로
  엔진 확률로 이닝 끝까지. 그 반이닝 득점 분포의 중앙값(정수) − 실제 득점 = 더 낸 점수. 반이닝 밖(뒤 이닝)은 실제 그대로.
경기 판정 = (실제 득점 + 더 낸 점수) 와 (실제 실점 − 덜 준 점수) — 많으면 '이겼을 경기', 같으면 '비겼을 경기'. 손해가 되는 바꿈(음수)은 0 으로.

통계적으로 짚을 점
  - **결과를 알고 고른 복기입니다.** 나쁘게 끝난 판단만 좋은 쪽으로 바꾸므로(잘 풀린 강공 · 잘 막은 '안 바꿈' 은 그대로) 더한 승수는
    '그때 그렇게 했다면 평균적으로 얻었을 승' 이 아니라 닿을 수 있었던 위쪽 끝입니다. 상대 팀도 같은 복기를 하면 승이 늘어납니다.
  - 번트 성공을 100 % 로 둡니다(실측 무사 1루 희생번트 시도의 성공은 80 % 안팎). 번트를 못 대는 타자에게도 같은 가정.
  - 바뀐 점수로 뒤 이닝 운용(대타 · 마무리 투입 · 9회말 생략)이 달라졌을 것은 넣지 못합니다.
  - 선수 확률 = 그 시즌 기록 그대로(시즌 끝 기준, 1부 (2) · 12부와 같음) — 그 경기 뒤의 기록도 들어 있습니다.
  - 일찍 올린 투수는 그 이닝을 끝까지 던진다고 봅니다(다시 바꾸지 않음). 연투 · 준비 시간은 넣지 않습니다.
"""

import bisect

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_runner_value as RV
import _4_season_ind as IND     # 12-05 사용자 1-1 14번 — 번트 규칙(`bunt_prob`)
import _4_season_run as RS
import _4_season_sim as SS

OVER, NO, IBB = SS.OVER, SS.NO, SS.IBB
SIT = {1: "무사 1루", 2: "무사 2루", 3: "무사 1·2루"}     # 번트 상황(아웃 0 · 주자 칸)
NOADV = False          # True 면 번트 상황에서 주자를 못 보낸 강공 아웃(병살 아님)도 번트 성공으로
N_SIM = "공개본에서 뺌"           # 일찍 올린 투수를 굴리는 수
MAX_PA = 18
KINDS = ["번트 실패", "강공 병살", "도루 실패 · 견제사", "주루사", "투수 교체"]
GROUP = {"번트 실패": "번트", "강공 병살": "번트", "도루 실패 · 견제사": "주루", "주루사": "주루", "투수 교체": "투수 교체"}


# ════════════════════════════════════════════════════════════════ 재료
def bunt_set(raw):
    """번트를 시도한 타석 — 번트로 끝났거나(타석 결과에 '번트') 번트 파울 · 번트 헛스윙이 있던 타석의 (game_id, pa_no)."""
    r = raw[["game_id", "pa_no", "pitch_result", "pa_result"]]
    m = r["pitch_result"].fillna("").str.contains("번트") | r["pa_result"].fillna("").str.contains("번트")
    return set(zip(r.loc[m, "game_id"], r.loc[m, "pa_no"]))


def re_table(pa):
    """24상황 기대 득점(그 시즌 타석표) — 번트 성공보다 나쁜 결과인지 견주는 데만 씀."""
    x = pa.sort_values(["game_id", "pa_no"])
    hid = x["game_id"].astype(str) + "_" + x["inning"].astype(str) + x["half"].astype(str)
    r = x["runs"].fillna(0)
    rem = r.groupby(hid.values).transform("sum") - (r.groupby(hid.values).cumsum() - r)
    t = rem.groupby(x["s0"].astype(int).values).mean()
    return np.array([float(t.get(s, 0.0)) for s in range(24)])


def materials(PA3, raw, ops, season, cfg):
    """그 시즌 엔진 재료 — `_4_goal100.engine_basis_season` 과 같은 기준(그 시즌 기록 그대로, 주루 = 그 시즌 2 · 전년 0.75 · 전전년 0.5)."""
    import _4_goal100 as G
    import _4_season_pit as SP, _4_season_ind as IND, _3_baserun_actual as BR
    season = str(season)
    prior = str(int(season) - 1)
    run_w = {season: 2, prior: 0.75, str(int(season) - 2): 0.5}
    SEA = SP.Season(PA3, season, prior, cfg)
    S, _ = G.engine_state(SEA)
    end = f"{int(season) + 1}-01-01"
    RR = RS.runner_rates(ops, run_w, upto=end.replace("-", ""), cur_season=season, k=IND.runner_k(BR.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = G.engine_extras(IND.extras(SP.drop_pos(PA3), ops, SEA, S, run_w, end))
    pa = SEA.pa[SEA.pa.season.astype(str) == season]
    return {"SEA": SEA, "S": S, "RR": RR, "X": X, "pa": pa, "RE": re_table(pa), "season": season}


# ════════════════════════════════════════════════════════════════ 공격 — 번트
def _occ(r, slot):
    return tuple(slot.get(int(v)) if v == v and int(v) > 0 else None for v in (r.on_1b, r.on_2b, r.on_3b))


def _bunt_ok(s, occ, R):
    """번트 성공 — 타자 아웃, 주자 한 베이스씩."""
    return (8 + ((s % 8) << 1), (None, occ[0], occ[1]), R)


def bunt_flags(h, attempts, RE, noadv=NOADV):
    """반이닝 타석(정렬) → {줄 번호: 종류}. 번트 상황 = 무사 · 주자 1루/2루/1·2루."""
    out = {}
    for i, r in enumerate(h.itertuples(index=False)):
        s0 = int(r.s0)
        if s0 // 8 != 0 or (s0 % 8) not in SIT:
            continue
        om = int(r.outs_made) if r.outs_made == r.outs_made else 0
        runs = int(r.runs) if r.runs == r.runs else 0
        s1 = OVER if (r.s1 != r.s1) else int(r.s1)
        val = runs + (0.0 if s1 >= 24 else RE[s1])
        target = RE[8 + ((s0 % 8) << 1)]
        if (r.game_id, r.pa_no) in attempts:
            if val < target - 1e-9:
                out[i] = "번트 실패"
        elif om >= 2:
            out[i] = "강공 병살"
        elif noadv and om == 1 and runs == 0 and s1 < 24 and (s1 % 8) == (s0 % 8):
            out[i] = "강공 병살"
    return out


def bunt_replay(BR, h, slot0, flags):
    """flags 의 타석을 번트 성공으로 바꾸고 그 반이닝을 다시 — 반환 (득점 분포 {득점: 확률}, 실제 득점).
    바꾸기 전 타석은 실제 그대로, 바꾼 뒤 타석은 실제 결과를 엔진 전이로, 실제 타석이 끝났는데 아웃이 남으면 다음 타자들을 엔진 확률로."""
    slot = dict(slot0)
    dist, runs_m, actual, last = None, 0, 0, None
    for i, r in enumerate(h.itertuples(index=False)):
        b = int(r.batter_code)
        slot[int(r.bat_order)] = b
        last = int(r.bat_order)
        rr = int(r.runs) if r.runs == r.runs else 0
        actual += rr
        oci = BRB._oc_index(r.oc) if isinstance(r.oc, str) else None
        if dist is None:
            if i not in flags:
                runs_m += rr
                continue
            dist = {(int(r.s0), _occ(r, slot), runs_m): 1.0}
        nd = {}
        for (s, occ, R), p in dist.items():
            if s == OVER:
                nd[(s, occ, R)] = nd.get((s, occ, R), 0.0) + p
                continue
            if i in flags and s // 8 == 0 and (s % 8) in SIT:
                k = _bunt_ok(s, occ, R)
                nd[k] = nd.get(k, 0.0) + p
                continue
            if oci is None:
                nd[(s, occ, R)] = nd.get((s, occ, R), 0.0) + p
                continue
            for pb, ns, r_, nocc in BR._branches(oci, s, occ, b):
                k = (ns, (None, None, None) if ns == OVER else nocc, R + r_)
                nd[k] = nd.get(k, 0.0) + p * pb
        dist = nd
    if dist is None:
        return {actual: 1.0}, actual
    lu = [slot.get(k) for k in range(1, 10)]
    nxt = (last % 9) if last else 0
    if all(c is not None for c in lu):
        for k_ in range(MAX_PA):
            live = {k: p for k, p in dist.items() if k[0] != OVER}
            if not live:
                break
            b = lu[(nxt + k_) % 9]
            nd = {k: p for k, p in dist.items() if k[0] == OVER}
            for (s, occ, R), p in live.items():
                for q, ns, r_, no in BR._pa_out(b, s, occ):
                    k = (ns, (None, None, None) if ns == OVER else no, R + r_)
                    nd[k] = nd.get(k, 0.0) + p * q
            dist = nd
    runs = {}
    for (s, occ, R), p in dist.items():
        runs[R] = runs.get(R, 0.0) + p
    return runs, actual


def median_of(dist):
    """{값: 확률} 의 중앙값(누적 확률이 절반에 닿는 가장 작은 값)과 평균."""
    tot = sum(dist.values())
    acc, med = 0.0, None
    for v in sorted(dist):
        acc += dist[v]
        if med is None and acc >= tot / 2 - 1e-12:
            med = v
    return int(med), sum(v * p for v, p in dist.items()) / tot


# ════════════════════════════════════════════════════════════════ 수비 — 투수 교체
def relief_runs(sim, p, lineup, pos, s, occ, home_bat, n, inn, lead):
    """구원 p 가 상태 s · 주자 occ · 다음 타자 lineup[pos] 에서 올라와 그 이닝 끝까지 던질 때 실점 n 번(무작위, 타자 × 그 투수 맞대결 확률).
    `_4_relief_matchup.outing` 과 같은 타석 규칙(도루 · 고의4구 · 상황 배율) — 강판만 없음(이닝 끝까지)."""
    R = np.zeros(n, int)
    rng = sim.rng
    X2 = sim.X if getattr(sim, "X", None) is not None else {}
    new_sb = bool(X2.get("sb13") or X2.get("sb2o") or X2.get("sb_ban") or X2.get("sb12") or X2.get("sb_diff"))
    ibbr = X2.get("ibbr")
    bnt = X2.get("bunt") if (inn is not None and lead is not None) else None      # 12-05 사용자 1-1 14번 — 엔진과 같은 번트 규칙
    cum_of = getattr(sim, "_cum_ctx", None) or (lambda b_, p_, hb_, s_, ds_: sim._cum(b_, p_, hb_))
    need0 = (1 - lead) if (ibbr is not None and home_bat and inn >= 9 and lead <= 0) else None
    for i in range(n):
        st, oc_, ps = s, list(occ), pos
        runs = bf = 0
        for _ in range(60):
            b = lineup[ps]
            if new_sb:
                s2, o2, sr = sim._steal2(st, oc_, lead + runs, inn)
                runs += sr or 0
            else:
                s2, o2 = sim._steal(st, oc_)
            if s2 != st or o2 != oc_:
                if s2 == OVER:
                    break
                st, oc_ = s2, o2
            bk = None
            if bnt is not None and st in (1, 2, 3):        # 12-05 사용자 1-1 14번 — 희생 번트(엔진과 같은 확률 · 결과 분포)
                pbn = IND.bunt_prob(bnt, st, inn, lead + runs, ps, b)
                if pbn > 0 and rng.random() < pbn:
                    cu_, lab_ = bnt["res"][st]
                    s1_, r1_, bk = lab_[min(bisect.bisect_right(cu_, rng.random()), len(lab_) - 1)]
            if bk is not None:
                isib = False
            elif ibbr is not None:
                pib = sim._ibb2(ibbr, st, b, lineup[(ps + 1) % 9], p, inn, lead + runs, need0, runs)
                isib = pib > 0 and rng.random() < pib
            else:
                isib = sim.q[st] and rng.random() < sim._ibb(st, b)
            if bk is not None:
                oc = SS.IDX["1Bi"] if bk == "번트안타" else SS.IDX["GO"]
            elif isib:
                oc = IBB
            else:
                oc = min(int(np.searchsorted(cum_of(b, p, home_bat, st, {"role": "구원", "bf": bf}), rng.random(), side="right")), NO - 1)
            (ns, r) = (s1_, r1_) if bk is not None else sim._trans(oc, st, oc_, b)[0]
            oc_, _ = RS.move(oc_, st, ns, r, SS.ALL[oc] if oc < len(SS.ALL) else "IBB", b)
            bf += 1
            runs += r
            ps = (ps + 1) % 9
            if ns == OVER:
                break
            st = ns
        R[i] = runs
    return R


def change_points(h):
    """수비 반이닝 타석(정렬) → [(위기 시작 줄, 교체된 줄, 내려간 투수, 올라온 투수)] — 그 이닝 첫 번째 것만.
    위기 시작 = 그 투수가 이 이닝에 한 타자 이상 상대한 뒤, 타석 시작 주자가 득점권 또는 2명 이상인 첫 타석."""
    pit = [int(p) for p in h.pitcher_code]
    seg_start = 0
    for c in range(1, len(pit)):
        if pit[c] == pit[c - 1]:
            continue
        a0, a1 = seg_start, c - 1                      # 내려간 투수의 이 이닝 구간
        seg_start = c
        j = next((i for i in range(a0 + 1, a1 + 1) if (int(h.s0.iloc[i]) % 8) not in (0, 1)), None)
        if j is None:
            continue
        if float(h.runs.iloc[j:a1 + 1].fillna(0).sum()) < 1:
            continue
        return [(j, c, pit[a1], pit[c])]
    return []


# ════════════════════════════════════════════════════════════════ 한 경기
def review_game(M, pa_game, info, events, attempts, team, n_sim=N_SIM, seed=0, noadv=NOADV):
    """한 경기 복기 — 바꾼 판단마다 한 줄(dict 목록). M = `materials`, events = 그 경기 `runout_events` 줄."""
    S, SEA = M["S"], M["SEA"]
    V = S["V"]
    x = pa_game.merge(info, on=["game_id", "pa_no"], how="left").sort_values("pa_no")
    codes = set(x.batter_code.astype(int))
    vec = {c: v[0] for c, v in V["bat"].items()}
    for c in codes:
        vec.setdefault(c, V["league"])
    RT = RV.RunnerTrack(SEA, vec, M["RR"], M["X"], league=V["league"])
    rows = []
    r_all = x.runs.fillna(0)
    own = r_all.groupby(x.bat_team).cumsum() - r_all
    lead_of = dict(zip(x.pa_no, (2 * own - (r_all.cumsum() - r_all)).astype(int)))
    stadium = x.stadium.iloc[0] if "stadium" in x else None
    base = {"game_id": x.game_id.iloc[0], "날짜": x.game_date.iloc[0]}
    # ── 주루(도루 실패 · 견제사 · 주루사) — 재생 타점과 같은 계산
    if events is not None and len(events):
        got = {}
        for ei, pa_no, b, q in RV.game_rbi(RT, pa_game, info, events):
            got[ei] = got.get(ei, 0.0) + q
        for e in events.itertuples():
            p = got.get(e.Index, 0.0)
            rows.append({**base, "이닝": int(e.이닝), "half": e.half, "종류": "도루 실패 · 견제사" if e.갈래 == "도루·견제" else "주루사", "쪽": "공격",
                         "누구": e.타자, "내용": f"{e.시작베이스}루 주자 — 죽지 않았다면 들어올 확률 {p:.2f}", "실제": 0, "복기": int(p > RV.RBI_TH),
                         "더 낸 점수": int(p > RV.RBI_TH), "덜 준 점수": 0, "확률": p})
    for team_bat, tx in x.groupby("bat_team", sort=False):
        slot = {}
        order = {int(r.bat_order): int(r.batter_code) for r in tx.drop_duplicates("bat_order", keep="first").itertuples(index=False)}
        home_bat = bool(tx.is_home_bat.iloc[0]) if "is_home_bat" in tx else (tx.half.iloc[0] == "B")
        for (inn, half), h in tx.groupby(["inning", "half"], sort=False):
            h = h.sort_values("pa_no").reset_index(drop=True)
            before = dict(slot)
            for r in h.itertuples(index=False):
                slot[int(r.bat_order)] = int(r.batter_code)
            if team_bat == team:
                # ── 번트
                fl = bunt_flags(h, attempts, M["RE"], noadv)
                if fl:
                    dist, actual = bunt_replay(RT, h, before, fl)
                    med, mean = median_of(dist)
                    kinds = sorted(set(fl.values()), key=KINDS.index)
                    who = " · ".join(f"{h.batter_name.iloc[i]}({SIT[int(h.s0.iloc[i]) % 8]})" for i in sorted(fl))
                    rows.append({**base, "이닝": int(inn), "half": half, "종류": kinds[0] if len(kinds) == 1 else "번트 실패", "쪽": "공격", "누구": who,
                                 "내용": " · ".join(f"{h.batter_name.iloc[i]} {fl[i]}({h.oc.iloc[i]}) → 번트 성공" for i in sorted(fl)),
                                 "실제": int(actual), "복기": int(med), "더 낸 점수": max(int(med) - int(actual), 0), "덜 준 점수": 0,
                                 "확률": float(sum(p for v, p in dist.items() if v > actual)), "복기 평균": mean})
            else:
                # ── 투수 교체(그 팀이 수비)
                for j, c, pa_, pb_ in change_points(h):
                    if not SS.has_rec(S, pb_, "p"):
                        rows.append({**base, "이닝": int(inn), "half": half, "종류": "투수 교체", "쪽": "수비", "누구": str(h.pitcher_name.iloc[c]),
                                     "내용": "올라온 투수의 기록이 모자라 굴리지 못함", "실제": np.nan, "복기": np.nan, "더 낸 점수": 0, "덜 준 점수": 0, "확률": np.nan})
                        continue
                    cur = dict(before)
                    cur.update({int(r.bat_order): int(r.batter_code) for r in h.iloc[:j].itertuples(index=False)})
                    runner_slot = dict(cur)
                    cur.update({int(r.bat_order): int(r.batter_code) for r in h.iloc[j:].itertuples(index=False)})
                    lineup = [cur.get(k) or order.get(k) for k in range(1, 10)]
                    r0 = h.iloc[j]
                    occ = [runner_slot.get(int(v)) if v == v and int(v) > 0 else None for v in (r0.on_1b, r0.on_2b, r0.on_3b)]
                    if any(b is None or not SS.has_rec(S, b, "b") for b in lineup):
                        continue
                    sim = RS.make_sim(SEA, S, seed + int(r0.pa_no), M["RR"], M["X"], stadium)
                    R = relief_runs(sim, pb_, lineup, int(r0.bat_order) - 1, int(r0.s0), occ, home_bat, n_sim, int(inn), int(lead_of.get(r0.pa_no, 0)))
                    actual = int(h.runs.iloc[j:].fillna(0).sum())
                    med = int(np.median(R))
                    st = int(r0.s0)
                    rows.append({**base, "이닝": int(inn), "half": half, "종류": "투수 교체", "쪽": "수비",
                                 "누구": f"{h.pitcher_name.iloc[c - 1]} → {h.pitcher_name.iloc[c]}",
                                 "내용": f"{('무사', '1사', '2사')[st // 8]} {('·'.join(n_ for k_, n_ in ((1, '1'), (2, '2'), (4, '3')) if (st % 8) & k_))}루, {h.batter_name.iloc[j]} 타석 앞에서 교체했다면"
                                         f"(실제는 {c - j}타자 뒤 교체)",
                                 "실제": actual, "복기": med, "더 낸 점수": 0, "덜 준 점수": max(actual - med, 0),
                                 "확률": float((R < actual).mean()), "복기 평균": float(R.mean())})
    return rows


# ════════════════════════════════════════════════════════════════ 한 시즌 · 표
def review_season(M, raw, team, rr, n_sim=N_SIM, seed=0, noadv=NOADV, log=None):
    """그 시즌 team 이 지거나 비긴 경기 전부 — (바꾼 판단 표, 경기 표). rr = `_3_reach_runs.track` 결과 {'추적': 추적 표, '타석': 타석표}."""
    pa = M["pa"]
    g = pa.drop_duplicates("game_id")[["game_id", "game_date", "home_team", "away_team", "final_home_score", "final_away_score"]]
    g = g[(g.home_team == team) | (g.away_team == team)].copy()
    home = g.home_team == team
    g["득점"] = np.where(home, g.final_home_score, g.final_away_score).astype(int)
    g["실점"] = np.where(home, g.final_away_score, g.final_home_score).astype(int)
    g["상대"] = np.where(home, g.away_team, g.home_team)
    g["홈원정"] = np.where(home, "홈", "원정")
    g["결과"] = np.where(g["득점"] > g["실점"], "승", np.where(g["득점"] < g["실점"], "패", "무"))
    lost = g[g["결과"] != "승"].sort_values(["game_date", "game_id"])
    gids = set(lost.game_id)
    rawg = raw[raw.game_id.isin(gids)]
    info = BRB.pa_info(rawg)
    attempts = bunt_set(rawg)
    ev = RV.runout_events(rr, team)
    ev = ev[ev.game_id.isin(gids)]
    pg, ig, eg = dict(tuple(pa.groupby("game_id", sort=False))), dict(tuple(info.groupby("game_id", sort=False))), dict(tuple(ev.groupby("game_id")))
    rows = []
    for i, gid in enumerate(lost.game_id):
        rows += review_game(M, pg[gid], ig[gid], eg.get(gid), attempts, team, n_sim, seed, noadv)
        if log and (i + 1) % 20 == 0:
            log(f"    {M['season']} 복기 {i + 1}/{len(lost)}경기")
    cols = ["game_id", "날짜", "이닝", "half", "종류", "쪽", "누구", "내용", "실제", "복기", "더 낸 점수", "덜 준 점수", "확률", "복기 평균"]
    E = pd.DataFrame(rows, columns=cols)
    E.insert(0, "시즌", M["season"])
    E["묶음"] = E["종류"].map(GROUP)
    G_ = games_table(lost, E)
    G_.insert(0, "시즌", M["season"])
    g.insert(0, "시즌", M["season"])
    return E, G_, g[["시즌", "game_id", "결과"]]


def _verdict(rs, ra):
    return np.where(rs > ra, "이겼을 경기", np.where(rs == ra, "비겼을 경기", "그대로 패"))


def games_table(lost, E):
    """진 · 비긴 경기마다 — 실제 점수, 묶음(번트 · 주루 · 투수 교체)별 바뀐 점수, 전부 합친 복기 점수와 판정, 묶음 하나만 바꿨을 때 판정."""
    t = lost[["game_id", "game_date", "상대", "홈원정", "득점", "실점", "결과"]].rename(columns={"game_date": "날짜"}).copy()
    for grp, col in (("번트", "더 낸 점수"), ("주루", "더 낸 점수"), ("투수 교체", "덜 준 점수")):
        s = E[E["묶음"] == grp].groupby("game_id")[col].sum() if len(E) else pd.Series(dtype=float)
        t[grp] = t["game_id"].map(s).fillna(0).astype(int)
    t["복기 득점"] = t["득점"] + t["번트"] + t["주루"]
    t["복기 실점"] = t["실점"] - t["투수 교체"]
    t["판정"] = _verdict(t["복기 득점"], t["복기 실점"])
    t.loc[(t["결과"] == "무") & (t["판정"] == "비겼을 경기"), "판정"] = "그대로 무"
    for grp in ("번트", "주루", "투수 교체"):
        rs = t["득점"] + (t[grp] if grp != "투수 교체" else 0)
        ra = t["실점"] - (t[grp] if grp == "투수 교체" else 0)
        v = pd.Series(_verdict(rs, ra), index=t.index)
        v[(t["결과"] == "무") & (v == "비겼을 경기")] = "그대로 무"
        t[grp + "만"] = v
    t["바꾼 판단"] = t["game_id"].map(E.groupby("game_id").size() if len(E) else pd.Series(dtype=float)).fillna(0).astype(int)
    return t.reset_index(drop=True)


def season_summary(Gm, res):
    """시즌마다 — 실제 승 · 무 · 패, 복기로 이겼을 · 비겼을 경기(전부 합침 / 묶음 하나만), 복기 승수.
    Gm = 경기 표(전 시즌), res = 전 경기 결과 표(시즌 · game_id · 결과)."""
    rows = []
    for s, r in res.groupby("시즌"):
        g = Gm[Gm["시즌"] == s]
        w, l, d = int((r["결과"] == "승").sum()), int((r["결과"] == "패").sum()), int((r["결과"] == "무").sum())
        row = {"시즌": s, "승": w, "패": l, "무": d, "이겼을 경기": int((g["판정"] == "이겼을 경기").sum()),
               "비겼을 경기(패 → 무)": int(((g["판정"] == "비겼을 경기") & (g["결과"] == "패")).sum())}
        row["복기 승"] = w + row["이겼을 경기"]
        for grp in ("번트", "주루", "투수 교체"):
            row[grp + "만 바꾸면 이겼을"] = int((g[grp + "만"] == "이겼을 경기").sum())
        for grp in ("번트", "주루", "투수 교체"):
            row[grp + " 점수"] = int(g[grp].sum())
        rows.append(row)
    t = pd.DataFrame(rows)
    tot = {c: (t[c].sum() if c != "시즌" else "합") for c in t.columns}
    return pd.concat([t, pd.DataFrame([tot])], ignore_index=True)


def kind_table(E):
    """종류마다 — 바꾼 판단 수 · 점수가 달라진 수 · 바뀐 점수(시즌별)."""
    if not len(E):
        return pd.DataFrame()
    E = E.assign(점수=E["더 낸 점수"] + E["덜 준 점수"])
    t = E.groupby(["종류", "시즌"]).agg(바꾼판단=("점수", "size"), 점수달라짐=("점수", lambda v: int((v > 0).sum())), 바뀐점수=("점수", "sum")).reset_index()
    a = t.pivot(index="종류", columns="시즌", values="바뀐점수").fillna(0).astype(int)
    a["합"] = a.sum(axis=1)
    n = E.groupby("종류").agg(**{"바꾼 판단": ("점수", "size"), "점수가 달라진 판단": ("점수", lambda v: int((v > 0).sum()))})
    return n.join(a).reindex([k for k in KINDS if k in n.index])

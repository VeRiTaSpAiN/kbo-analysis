"""
불펜 투수 한 명 vs 상대 타선 — 맞대결로 보기 (2026-10-16 사용자: '불펜 투수 각각 vs 엘지 타자들, 타순을 생각하면서')
==================================================================================================================
불펜 운용(누가 언제 나오나)은 예측하지 않고, '이 투수가 이 상황에 올라오면' 만 봅니다.
  - 한 번 등판 = 그 이닝 안에서만(최대 1이닝, 사용자 10-16). 시작 상황(아웃 · 주자 · 주자 신원 · 다음 타자 · 그 이닝 앞선 실점)에서
    타순대로 이어서 굴림 — 타자는 독립이 아님(앞 타자가 나가면 다음 타자는 주자 있는 상황에서 침, 주자 신원 · 주루 능력 그대로).
  - 타석마다 결과 = 3번 엔진의 타자 × 그 투수 결합(개인 좌우 · 맞대결 · 구장 · 병살 · 진루 · 고의4구 · 도루 개인값).
  - 강판 = 엔진의 구원 교체 확률(정규시즌 실측 교체표 × 팀 성향 × 포스트시즌 구원 배율) — 타석마다 그 확률로 끝냄(사용자 10-16).
  - 피로는 넣지 않음(사용자 10-16 — '정상일 때').
채점(2024 · 25 포스트시즌)
  - 실제 구원 등판마다(그 이닝 안 구간): 예상 실점(그 투수가 마운드에 있던 타석의 득점) · 잡은 아웃 vs 실제(엔진 기준 득점 —
    실책 · 폭투 · 포일 · 보크는 지우고 견제사 등은 되돌림, 사용자 10-16).
  - 투수마다 9이닝당 실점 = 27 × 실점 ÷ 아웃(예상 · 실제 같은 정의).
통계적으로 짚을 점
  - 여기 '실점' 은 그 투수가 마운드에 있는 동안 들어온 득점(물려받은 주자 포함, 내려간 뒤 남긴 주자 득점 제외) — 공식 자책점과
    정의가 다릅니다. 예상과 실제가 같은 정의라 비교는 공정합니다.
  - 투수 한 명의 포스트시즌 등판은 몇 번뿐이라 투수별 9이닝당 실점은 매우 흔들림(1이닝 1실점 = 9.00). 판정은 등판을 모두 모은 편향 · CRPS로.
"""

import bisect

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_season_ind as IND     # 12-05 사용자 1-1 14번 — 번트 규칙(`bunt_prob`)
import _4_season_run as RS
import _4_season_sim as SS

NO, IBB, OVER = SS.NO, SS.IBB, SS.OVER


def outing(sim, team_def, p, lineup, pos, s, occ, ir0, home_bat, n, inn=None, lead=None):
    """구원 p 가 상태 s(0 ~ 23) · 주자 occ(코드) · 다음 타자 lineup[pos] · 그 이닝 앞선 실점 ir0 에서 올라와 그 이닝 안에서 던짐.
    반환 (실점 n, 아웃 n, 타자 n, 강판 여부 n).
    11-14 사용자 — 주루 · 작전 새 규칙(엔진 X 에 켜져 있으면): 1·3루 도루 · 3루 도루 아웃 수 · 점수 차 도루 금지 · 고의4구 규칙도 7부 경기 예측과 같게.
      inn = 이닝, lead = 그 등판이 시작될 때 공격 팀 점수 차(둘 다 주면 점수 차 도루 금지 · 고의4구 규칙까지, 안 주면 그 둘만 빠짐). 대주자는 넣지 않음(한 이닝 토막 — 벤치 없음).
      발 묶음 · 땅볼 3루 주자 팀+개인 · 도루 5시즌은 `sim._trans` · `sim._p` 가 이미 씀.
    11-14 사용자 — 상황 배율(설정 CTX_MULT: 주자 × 아웃 9칸 · 구원 칸)도 타석 확률에 곱함(예전에는 이 점검에만 빠져 있었음)."""
    R, O, B, P = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    rng = sim.rng
    X2 = sim.X if getattr(sim, "X", None) is not None else {}
    new_sb = bool(X2.get("sb13") or X2.get("sb2o") or X2.get("sb_ban") or X2.get("sb12") or X2.get("sb_diff"))
    ibbr = X2.get("ibbr") if (inn is not None and lead is not None) else None
    bnt = X2.get("bunt") if (inn is not None and lead is not None) else None      # 12-05 사용자 1-1 14번 — 엔진과 같은 번트 규칙
    cum_of = getattr(sim, "_cum_ctx", None) or (lambda b_, p_, hb_, s_, ds_: sim._cum(b_, p_, hb_))      # 상황 배율(X['ctx'], 설정 CTX_MULT) — 없으면 `_cum` 과 같음
    need0 = (1 - lead) if (ibbr is not None and home_bat and inn >= 9 and lead <= 0) else None      # 끝내기 주자가 나가 있는 동점인가(고의4구 규칙)
    for i in range(n):
        st, oc_, ps = s, list(occ), pos
        pc = gr = runs = outs = bf = 0
        ir = ir0
        while True:
            b = lineup[ps]
            if new_sb:
                s2, o2, sr = sim._steal2(st, oc_, None if lead is None else lead + runs, inn)
                if sr:                                       # 1·3루 도루에서 3루 주자 득점
                    runs += sr; gr += sr; ir += sr
            else:
                s2, o2 = sim._steal(st, oc_)
            if s2 != st or o2 != oc_:
                if s2 == OVER:
                    outs += 3 - st // 8; break
                outs += s2 // 8 - st // 8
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
                oc = min(int(np.searchsorted(cum_of(b, p, home_bat, st, {"role": "구원", "bf": bf}), rng.random(), side="right")), NO - 1)   # 11-14 — 상황 배율(주자 × 아웃 · 구원 칸)도
            (ns, r) = (s1_, r1_) if bk is not None else sim._trans(oc, st, oc_, b)[0]
            oc_, _ = RS.move(oc_, st, ns, r, SS.ALL[oc] if oc < len(SS.ALL) else "IBB", b)
            pc += (bnt["pc"][st] if bk is not None else (sim._npc(b, p, home_bat, oc) if hasattr(sim, "_npc") else sim._pitches(p))); bf += 1     # 11-17 공 하나씩(PITCH_SEQ — 꺼지면 예전 `_pitches`)
            outs += (3 if ns == OVER else ns // 8) - st // 8
            runs += r; gr += r; ir += r
            ps = (ps + 1) % 9
            if ns == OVER:
                break
            if hasattr(sim, "_pctx"):                     # 11-17 강판 이닝 · 점수 차(PULL_CTX) — 이 등판의 이닝 · 수비 팀 리드(모르면 안 씀)
                sim._pctx = None if (inn is None or lead is None) else (inn, -(lead + runs))
            if sim._pull_t(team_def, "구원", pc, gr, ir, 0, p):
                P[i] = True; break
            st = ns
        R[i], O[i], B[i] = runs, outs, bf
    return R, O, B, P


# ---------------------------------------------------------------- 실제 구원 등판(그 이닝 안 구간)
def relief_segments(pa_game):
    """한 경기 타석표 → 구원 등판마다(그 투수의 첫 이닝 구간): 시작 타석 · 끝 타석 · 상태 · 앞선 실점 · 다음 타자 칸 · 아웃 · 실점(원본)."""
    out = []
    for (team, inn, half), h in pa_game.sort_values("pa_no").groupby(["field_team", "inning", "half"], sort=False):
        h = h.sort_values("pa_no")
        prev_runs = 0
        for p, g in h.groupby((h.pitcher_code != h.pitcher_code.shift()).cumsum(), sort=False):
            r0 = g.iloc[0]
            if r0.pitcher_role != "선발":
                first_inn = pa_game[(pa_game.pitcher_code == r0.pitcher_code) & (pa_game.game_id == r0.game_id)].inning.min()
                if inn == first_inn:
                    out.append(dict(game_id=r0.game_id, 팀=team, 투수=int(r0.pitcher_code), 이닝=int(inn), half=half,
                                    시작=r0.pa_no, 끝=g.pa_no.iloc[-1], s0=int(r0.s0), 앞선실점=int(prev_runs),
                                    다음칸=int(r0.bat_order), 아웃=float(g.outs_made.fillna(0).sum()),
                                    실점_원본=float(g.runs.fillna(0).sum()), 타자=len(g), 이닝끝=bool(g.s1.iloc[-1] == OVER)))
            prev_runs += float(g.runs.fillna(0).sum())
    return pd.DataFrame(out)


def half_cums(BR, h, lu, slot):
    """반이닝 타석(정렬) → {pa_no: 그 타석 전까지의 엔진 기준 누적 득점}, 반이닝 엔진 기준 합. slot 은 갱신됨(타순 칸 → 타자)."""
    cum, dist, runs_m, last = {}, None, 0.0, None
    for r in h.itertuples(index=False):
        cum[r.pa_no] = runs_m + (sum(e for _, e in dist.values()) if dist else 0.0)
        b = int(r.batter_code); slot[int(r.bat_order)] = b; last = int(r.bat_order)
        rr = int(r.runs) if r.runs == r.runs else 0
        oc, oci, ci = BRB.pa_outcome(r)      # 11-25 — `_4_base_runs` 와 같은 규칙(파울 플라이 포구 실책 · '포구 실패' 안타 · 타격방해)
        if dist is None:
            occ = tuple(slot.get(int(v)) if v and v == v and int(v) > 0 else None for v in (r.on_1b, r.on_2b, r.on_3b))
            clean = (not bool(r.지울)) and r.s1 == r.s1 and bool(r.score_ok) and oci is not None and oc == r.oc
            if clean:
                runs_m += rr; continue
            if oci is None and not ci:
                continue
            dist = {(int(r.s0), occ): (1.0, 0.0)}
        if oci is None or ci:
            continue
        dist = BR._apply(dist, oci, b)
    ht = runs_m
    if dist is not None:
        nxt = (last % 9) if last else 0
        for (s, occ), (p, e) in dist.items():
            ht += e
            if s != OVER and p > 0 and all(c is not None for c in lu):
                ht += p * BR._rest(s, occ, lu, nxt)
    return cum, ht


def game_outings(SEA, S, sim_of, RR, X, pa_game, info, n, seed=0):
    """한 경기 — 구원 등판마다 예상(시뮬레이션 n) · 실제(엔진 기준 · 원본) 한 줄."""
    vec = {c: v[0] for c, v in S["V"]["bat"].items()}
    BR = BRB.BaseRuns(SEA, vec, RR, X)
    x = pa_game.merge(info, on=["game_id", "pa_no"], how="left").sort_values("pa_no")
    seg = relief_segments(pa_game)
    _r = x.runs.fillna(0)                                    # 11-14 — 타석 전 공격 팀 점수 차(새 규칙: 점수 차 도루 금지 · 고의4구 규칙)
    _own = _r.groupby(x.bat_team).cumsum() - _r
    lead_of = dict(zip(x.pa_no, (2 * _own - (_r.cumsum() - _r)).astype(int)))
    rows = []
    for team_bat, tx in x.groupby("bat_team", sort=False):
        order = {int(r.bat_order): int(r.batter_code) for _, r in tx.drop_duplicates("bat_order", keep="first").iterrows()}
        lu0 = [order.get(k) for k in range(1, 10)]
        slot = {}
        home_bat = bool(tx.is_home_bat.iloc[0]) if "is_home_bat" in tx else (tx.half.iloc[0] == "B")
        for (inn, half), h in tx.groupby(["inning", "half"], sort=False):
            h = h.sort_values("pa_no")
            before = dict(slot)
            cum, ht = half_cums(BR, h, lu0, slot)
            sg = seg[(seg.이닝 == inn) & (seg.half == half) & (seg.팀 != team_bat)]
            for g in sg.itertuples(index=False):
                # 그 시점 타순(칸 → 타자): 그 등판 전까지 나온 타자, 그 등판 중 실제로 친 타자로 덮음
                hb = h[h.pa_no < g.시작]
                cur = dict(before); cur.update({int(r.bat_order): int(r.batter_code) for r in hb.itertuples(index=False)})
                runner_slot = dict(cur)
                faced = h[(h.pa_no >= g.시작) & (h.pa_no <= g.끝)]
                cur.update({int(r.bat_order): int(r.batter_code) for r in faced.itertuples(index=False)})
                lineup = [cur.get(k) or order.get(k) for k in range(1, 10)]
                r0 = h[h.pa_no == g.시작].iloc[0]
                occ = [runner_slot.get(int(v)) if v == v and int(v) > 0 else None for v in (r0.on_1b, r0.on_2b, r0.on_3b)]
                if any(c is None or not SS.has_rec(S, c, "b") for c in lineup) or not SS.has_rec(S, g.투수, "p"):
                    continue
                end_cum = ht if g.이닝끝 or g.끝 == h.pa_no.max() else cum[h[h.pa_no > g.끝].pa_no.min()]
                sim = sim_of(seed + int(g.시작))
                Rr, Oo, Bb, Pp = outing(sim, g.팀, g.투수, lineup, g.다음칸 - 1, g.s0, occ, g.앞선실점, home_bat, n,
                                        inn=int(inn), lead=int(lead_of.get(g.시작, 0)))
                rows.append(dict(game_id=g.game_id, 수비=g.팀, 공격=team_bat, 투수=g.투수, 이닝=inn, 시작상태=g.s0,
                                 예상실점=Rr.mean(), 예상아웃=Oo.mean(), 예상타자=Bb.mean(), 예상강판=Pp.mean(),
                                 실제실점=end_cum - cum[g.시작], 실제실점_원본=g.실점_원본, 실제아웃=g.아웃, 실제타자=g.타자,
                                 _R=Rr, _O=Oo))
    return rows


def crps_real(sims, y):
    s = np.sort(np.asarray(sims, float)); n = len(s); i = np.arange(1, n + 1)
    return float(np.abs(s - y).mean() - (2 * i - n - 1).dot(s) / n ** 2)


# ---------------------------------------------------------------- 24가지 상황 표
STATES = [(o, b) for o in range(3) for b in range(8)]


def state_name(s):
    o, b = s // 8, s % 8
    bases = "주자 없음" if b == 0 else "·".join(n for k, n in ((1, "1"), (2, "2"), (4, "3")) if b & k) + "루"
    return f"{o}사 {bases}"


def state_table(sim_of, team_def, p, lineup, home_bat, n_per_slot=100, seed=0):
    """투수 p vs 그 타선 — 24가지 상태(주자는 앞 타순 타자로 채움)마다, 다음 타자 1 ~ 9번 고르게 → 예상 실점 · 무실점 확률 · 아웃."""
    rows = []
    for s in range(24):
        R, O = [], []
        for pos in range(9):
            b = s % 8
            occ = [lineup[(pos - k) % 9] if b & m else None for k, m in ((1, 1), (2, 2), (3, 4))]
            sim = sim_of(seed + s * 9 + pos)
            r, o, _, _ = outing(sim, team_def, p, lineup, pos, s, occ, 0, home_bat, n_per_slot)
            R.append(r); O.append(o)
        R, O = np.concatenate(R), np.concatenate(O)
        rows.append({"상태": s, "상황": state_name(s), "예상실점": R.mean(), "무실점": (R == 0).mean(), "예상아웃": O.mean()})
    return pd.DataFrame(rows)

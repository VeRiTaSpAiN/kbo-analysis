"""
포스트시즌 엔트리 투수별 '구원으로 올라오면' 성적 — 맞대결 (2026-10-16 사용자)
================================================================================
사용자 정의: 불펜 운용(누가 · 언제)은 보지 않고 **엔트리 투수 각자의 구원 성적**만 봄. 선발과 구분하는 이유는 등판 상황 —
구원은 1번 타자 · 주자 없음에서 시작하지 않음. 그래서 모든 투수(선발 포함)를 **같은 구원 등판 상황 묶음**에 똑같이 올려 비교.

  entry_states(...)  — 등판 상황 묶음 = **지난 포스트시즌 실제 구원 등판**(사용자 10-16: 포스트시즌으로만 — 정규시즌과 운용이 다름),
                       5위 결정전 제외, 그 경기 날짜 전까지. 등판마다 (이닝 · 아웃 · 주자 · 주자 타순 칸 · 다음 타자 타순 칸 · 그 이닝 앞선 실점).
  bullpen_table(...) — 투수마다 그 묶음의 등판 하나하나를 m 번씩 굴림(상대 = 그 차전 예상 라인업, 타순대로 이어서,
                       주자 = 그 타순 칸의 타자 — 주루 능력 개인값). 한 번 등판 = 그 이닝 안(최대 1이닝), 타석마다 엔진의 구원 교체 확률
                       (정규시즌 교체표 × 팀 성향 × 포스트시즌 구원 칸별 배율)로 강판. 피로 없음('정상일 때').
통계적으로 짚을 점
  - 모든 투수가 같은 상황 묶음이라 투수끼리 비교는 공정(상황 차이가 섞이지 않음). 대신 '그 투수가 실제로 올라올 상황'(필승조는
    접전 · 주자 있음 쪽)과는 다를 수 있음 — 이 표는 운용이 아니라 투수 실력 비교.
  - 등판 상황 묶음은 포스트시즌 두 시즌 남짓(약 200 등판)이라 상황 비율 자체에도 표집 오차가 있음 — 모든 투수에 같이 작용해 순위에는 영향 작음.
  - '실점' = 그 투수가 마운드에 있는 동안 들어온 득점(물려받은 주자 득점 포함, 남긴 주자 득점 제외) — 공식 자책점과 다름.
  - ± 는 시뮬레이션 흔들림뿐(선수 실력 추정 오차 없음). 9이닝당 실점 차이 0.3 ~ 0.5점 안쪽은 실력 추정 오차 안이라 구분 안 됨.
"""

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_relief_matchup as RM
import _4_season_ind as IND
import _4_season_run as RS
import _4_season_sim as SS
import _4_ps_sched as SC

NO, IBB, OVER, IDX = SS.NO, SS.IBB, SS.OVER, SS.IDX
_HIT = {IDX[o] for o in ("1Bi", "1B", "2B", "3B", "HR", "4B")}
_BB = {IDX["BB"], IDX["HBP"], IBB}
_K = {IDX["K"], IDX["K1B"]}


def entry_states(PA_post, raw_post, before_date):
    """지난 포스트시즌 실제 구원 등판(첫 이닝) — 상황 표."""
    G = PA_post[(PA_post.game_date < str(before_date)) & PA_post.game_id.map(SC.is_ps)]
    info = BRB.pa_info(raw_post[raw_post.game_id.isin(set(G.game_id))]).set_index(["game_id", "pa_no"])
    rows, bad = [], 0
    for gid, pg in G.groupby("game_id"):
        for g in RM.relief_segments(pg).itertuples(index=False):
            try:
                r = info.loc[(gid, g.시작)]
            except KeyError:
                bad += 1; continue
            slots = tuple(int(v) if v == v and int(v) > 0 else 0 for v in (r.on_1b, r.on_2b, r.on_3b))
            bits = g.s0 % 8
            if tuple(int(bool(bits & (1 << i))) for i in range(3)) != tuple(int(s > 0) for s in slots):
                bad += 1; continue                                # 주자 칸 기록과 상태가 안 맞는 타석은 뺌
            rows.append({"game_id": gid, "시즌": str(pg.season.iloc[0]), "이닝": g.이닝, "s0": int(g.s0), "주자칸": slots,
                         "다음칸": int(g.다음칸), "앞선실점": int(g.앞선실점)})
    d = pd.DataFrame(rows)
    d.attrs["뺀 등판"] = bad
    return d


def _outing(sim, team_def, p, lineup, pos, s, occ, ir0, home_bat, m):
    """`_4_relief_matchup.outing` 과 같은 굴림 + 피안타 · 볼넷·사구 · 삼진 · 투구. 반환 (m, 7) — 실점 · 아웃 · 타자 · 피안타 · 볼넷 · 삼진 · 투구."""
    out = np.zeros((m, 7))
    rng = sim.rng
    for i in range(m):
        st, oc_, ps = s, list(occ), pos
        pc = gr = runs = outs = bf = h = bb = k = 0
        ir = ir0
        while True:
            b = lineup[ps]
            s2, o2 = sim._steal(st, oc_)
            if s2 != st or o2 != oc_:
                if s2 == OVER:
                    outs += 3 - st // 8; break
                outs += s2 // 8 - st // 8
                st, oc_ = s2, o2
            if sim.q[st] and rng.random() < sim._ibb(st, b):
                oc = IBB
            else:
                oc = min(int(np.searchsorted(sim._cum(b, p, home_bat), rng.random(), side="right")), NO - 1)
            (ns, r), _ = sim._trans(oc, st, oc_, b)
            oc_, _ = RS.move(oc_, st, ns, r, SS.ALL[oc] if oc < len(SS.ALL) else "IBB", b)
            pc += sim._npc(b, p, home_bat, oc) if hasattr(sim, "_npc") else sim._pitches(p); bf += 1   # 11-17 공 하나씩(새 엔진 PITCH_SEQ — 꺼지면 예전 `_pitches`)
            h += oc in _HIT; bb += oc in _BB; k += oc in _K
            outs += (3 if ns == OVER else ns // 8) - st // 8
            runs += r; gr += r; ir += r
            ps = (ps + 1) % 9
            if ns == OVER:
                break
            if sim._pull_t(team_def, "구원", pc, gr, ir, 0, p):          # 11-17 — 투수 코드(새 엔진 투수별 강판, 옛 엔진은 받기만)
                break
            st = ns
        out[i] = (runs, outs, bf, h, bb, k, pc)
    return out


def bullpen_table(SEA, PA_reg, OPS, weights, pull_c, crisis, date, staff, lineups, home_team, stadium, states, m=20, seed=0, log=print, rules=None):
    """staff = {수비 팀: [투수 코드]}, lineups = {공격 팀: 9명}, home_team = 그 차전 홈 팀. 투수마다 states 의 등판을 m 번씩.
    rules = `_4_ps_new.NewRules`(11-17 새 엔진) — 강판 = 3번 엔진(투수별 · 이닝 + 포스트시즌 보정), 투구 수 = 공 하나씩. None 이면 예전 그대로."""
    S = SEA.state(date)
    RR = RS.runner_rates(OPS, weights, upto=str(date).replace("-", ""), cur_season=SEA.season,
                         k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
    X = IND.extras(PA_reg, OPS, SEA, S, weights, date)
    rg = rules.game({t: list(v) for t, v in staff.items()}) if getattr(rules, "NEW", False) else None
    sim = SC.make_sim(SEA, S, seed, RR, X, stadium, {}, pull_c, crisis, rules=rg)
    rows, raw = [], {}
    st = states.to_dict("records")
    for t, ps in staff.items():
        opp = [o for o in lineups if o != t][0]
        lu = list(lineups[opp])
        home_bat = opp == home_team
        for p in ps:
            if not SS.has_rec(S, p, "p"):
                if log:
                    log(f"  {t} {p} — 기록 없음, 뺌")
                continue
            res = []
            for e in st:
                occ = [lu[c - 1] if c > 0 else None for c in e["주자칸"]]
                o = _outing(sim, t, p, lu, e["다음칸"] - 1, e["s0"], occ, e["앞선실점"], home_bat, m)
                res.append(np.column_stack([o, np.full(m, e["s0"])]))
            a = np.vstack(res)
            raw[(t, p)] = a
            R, O = a[:, 0], a[:, 1]
            on = (a[:, 7] % 8) > 0
            rows.append({"팀": t, "code": p, "등판(시뮬)": len(a), "등판당 아웃": O.mean(), "등판당 실점": R.mean(),
                         "± 실점": R.std(ddof=1) / np.sqrt(len(a)), "무실점 %": 100 * (R == 0).mean(),
                         "9이닝당 실점": 27 * R.sum() / max(O.sum(), 1e-9), "이닝 끝까지 %": 100 * (O + a[:, 7] // 8 >= 3).mean(),
                         "상대타자": a[:, 2].mean(), "피안타": a[:, 3].mean(), "볼넷·사구": a[:, 4].mean(), "삼진": a[:, 5].mean(),
                         "투구": a[:, 6].mean(),
                         "주자 없을 때 실점": R[~on].mean() if (~on).any() else np.nan, "주자 있을 때 실점": R[on].mean() if on.any() else np.nan})
        if log:
            log(f"  {t} 투수 {len(ps)}명 끝")
    return pd.DataFrame(rows), raw

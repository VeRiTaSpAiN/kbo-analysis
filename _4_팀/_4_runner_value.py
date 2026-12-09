"""
출루 주자의 득점 — 실측 재생 가상 조정 득점 · 출루 기대 득점 · 득점률 (2026-10-16 사용자)
=====================================================================================
가상 조정 득점(재생)
  타자의 타구로 지워진 주자(병살 · 땅볼 · 야수선택)를 '지워지지 않았다면' 으로 — 그 플레이에서 그 주자의 아웃만 지우고
  (19-2부 정의: 그 주자는 다음 베이스, 나머지 주자 · 타자 · 다른 아웃은 실제 그대로), 그 뒤는 **그 반이닝에 실제로 이어진 타석 결과를 그대로** 적용(진루만 엔진 전이 × 주자 개인 능력),
  실제 반이닝이 끝났는데 아웃이 남으면 실제 다음 타자들로 엔진 계산. 그 주자가 홈을 밟을 확률을 더함.
  리그 평균 득점 확률(이전 19-2부)을 쓰지 않음.
출루 기대 득점
  출루한 순간(다음 타석 시작 상태 · 주자 신원)에서 실제 다음 타자들로 엔진 계산한 그 주자의 득점 확률(실제 뒤 결과는 안 봄).
  실제 득점 − 기대 득점 = 출루 뒤 운 · 주루 · 뒤 타자들의 그날 결과.
득점률 = 주자 득점 ÷ 출루(홈런 제외 — 홈런은 출루가 아님). 가상 득점률 = (주자 득점 + 재생 가상 더함) ÷ 출루.
재생 타점(11-14 사용자 — "도루실패로 아웃됐는데 타자가 홈런을 쳤다면 실제 1타점을 2타점으로")
  도루 실패 · 견제사 · 주루사로 지워진 주자만 살려서(타구로 지워진 주자는 넣지 않음) 그 반이닝의 **실제 뒤 타석 결과를 그대로** 재생하고,
  살린 주자가 홈을 밟은 타석의 타자에게 타점. **아웃 수는 실제 그대로**(그 주자의 아웃도 센 채로 — 아웃을 하나 줄이면 뒤 전이가 실제와 너무 달라짐),
  실제 반이닝이 끝난 뒤의 가상 타석은 보지 않음(같은 이유). 그 아웃으로 이닝이 끝났으면 0.
  살린 주자의 자리 = 도루 실패 · 견제사는 서 있던 베이스(그 타석의 타자 결과부터 재생), 주루사는 안타 루타 수만큼 간 베이스(1루타 +1 · 2루타 +2, 3루까지 —
  다음 타석부터 재생). 그 자리에 다른 주자가 있으면 한 베이스 앞. 진루는 엔진 전이 × 주자 개인 능력이라 확률로 나오고,
  **확률이 `RBI_TH`(0.5)를 넘으면 타점 1, 못 넘으면 0**(정수). 병살타 때 들어온 득점도 타점으로 줌(사용자 — 공식 규칙 9.04(b) 와 다름).
통계적으로 짚을 점
  - 뒤 타자 실력은 그 타자의 시즌 기록(경기 전날까지, 3번 확정 수축 규칙) — 상대 투수는 넣지 않음(엔진 기준 득점과 같은 근사).
  - 재생은 실제 뒤 타석 결과를 그대로 쓰므로, 주자가 하나 더 있었다면 달라졌을 투구 · 작전(고의4구 · 번트)은 반영 못 함.
  - 기록이 전혀 없는 타자(첫 출전)는 리그 벡터로 대신함(드묾).
"""

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_season_run as RS
import _4_season_sim as SS

NO, IBB, OVER = SS.NO, SS.IBB, SS.OVER
MAX_PA = 18
RBI_TH = 0.5                       # 재생 타점 — 살린 주자가 그 타석에 들어올 확률이 이 값을 넘으면 타점 1, 못 넘으면 0(11-14 사용자 "50퍼 넘으면 1")
RUNOUT = ("도루·견제", "주루사")    # 재생 타점에서 살리는 주자(11-14 사용자 — 도루 실패 + 견제사 + 주루사만)
HIT_ADV = {"1B": 1, "2B": 2, "3B": 3}


class RunnerTrack(BRB.BaseRuns):
    def __init__(self, *a, league=None, **kw):
        super().__init__(*a, **kw)
        self.league = league
        self._b2, self._p2 = {}, {}

    def _vec(self, b):
        v = self.vec.get(b)
        return v if v is not None else self.league

    def _br(self, oc, s, occ, b):
        """전이 갈래 + 득점한 주자 — [(확률, 다음 상태, 다음 occ, 득점한 코드들)]."""
        k = (oc, s, occ, b)
        out = self._b2.get(k)
        if out is not None:
            return out
        name = SS.ALL[oc] if oc < len(SS.ALL) else "IBB"
        out = []
        for p, ns, r, nocc in self._branches(oc, s, occ, b):
            _, scored = RS.move(list(occ), s, ns, r, name, b)
            out.append((p, ns, (None, None, None) if ns == OVER else nocc, tuple(scored)))
        self._b2[k] = out
        return out

    def _pa_full(self, b, s, occ):
        """도루 · 고의4구 · 타석 결과까지 한 타석 — [(확률, 상태, occ, 득점한 코드들)]."""
        k = (b, s, occ)
        out = self._p2.get(k)
        if out is not None:
            return out
        acc = {}
        v = self._vec(b)
        for ps, s1, occ1 in self._steal(s, occ):
            if s1 == OVER:
                kk = (OVER, (None, None, None), ()); acc[kk] = acc.get(kk, 0.0) + ps; continue
            qi = self._ibb(s1, b)
            items = ([(IBB, qi)] if qi else []) + [(oc, (1 - qi) * v[oc]) for oc in range(NO) if v[oc] > 0]
            for oc, po in items:
                for pb, ns, nocc, sc in self._br(oc, s1, occ1, b):
                    kk = (ns, nocc, sc); acc[kk] = acc.get(kk, 0.0) + ps * po * pb
        out = [(p, ns, o, sc) for (ns, o, sc), p in acc.items()]
        self._p2[k] = out
        return out

    def forward(self, dist, lineup, start, target):
        """상태 분포 {(s, occ): p}(target 이 루에 있는 것만) → 실제 다음 타자들로 엔진 — target 이 홈을 밟을 확률."""
        got = 0.0
        cur = dist
        for k in range(MAX_PA):
            if not cur:
                break
            b = lineup[(start + k) % 9]
            nxt = {}
            for (s, occ), p in cur.items():
                for q, ns, no, sc in self._pa_full(b, s, occ):
                    if target in sc:
                        got += p * q
                    elif ns != OVER and target in no:
                        nxt[(ns, no)] = nxt.get((ns, no), 0.0) + p * q
            cur = nxt
        return got

    def replay(self, dist, rows, target):
        """실제 타석들(rows — oc · batter_code) 을 차례로 — 반환 (그동안 득점한 확률, 남은 분포)."""
        got = 0.0
        for oc, b in rows:
            if oc is None:
                continue
            nxt = {}
            for (s, occ), p in dist.items():
                for q, ns, no, sc in self._br(oc, s, occ, b):
                    if target in sc:
                        got += p * q
                    elif ns != OVER and target in no:
                        nxt[(ns, no)] = nxt.get((ns, no), 0.0) + p * q
            dist = nxt
            if not dist:
                break
        return got, dist


def _occ(r, slot):
    return tuple(slot.get(int(v)) if v == v and int(v) > 0 else None for v in (r.on_1b, r.on_2b, r.on_3b))


def game_values(RT, pa_game, info, reaches, erased):
    """한 경기 — 출루마다 기대 득점, 지워진 주자마다 재생 가상 득점. reaches/erased = 그 경기 추적 행."""
    x = pa_game.merge(info, on=["game_id", "pa_no"], how="left").sort_values("pa_no")
    out_r, out_e = [], []
    team_slots = {}                                     # 팀마다 칸 → 타자 — 처음엔 선발 라인업(칸마다 첫 타자), 교체되면 덮어씀
    for t_, g_ in x.sort_values("pa_no").groupby("bat_team"):
        team_slots[t_] = {int(r.bat_order): int(r.batter_code) for r in g_.drop_duplicates("bat_order").itertuples(index=False)}
    for (inn, half), h in x.groupby(["inning", "half"], sort=False):
        h = h.sort_values("pa_no").reset_index(drop=True)
        team = h.bat_team.iloc[0]
        slot_hist = []                                  # 타석마다 그 시점 칸 → 타자(그 타석 반영 후)
        slot = dict(team_slots.get(team, {}))
        pre = dict(slot)                                # 이 반이닝 첫 타석 전
        for r in h.itertuples(index=False):
            slot[int(r.bat_order)] = int(r.batter_code)
            slot_hist.append(dict(slot))
        team_slots[team] = dict(slot)
        pa_idx = {int(p): i for i, p in enumerate(h.pa_no)}
        # 출루 기대 득점 — 출루 타석 다음 타석 시작 상태에서
        for rc in reaches[(reaches.이닝 == inn) & (reaches.half == half)].itertuples():
            i = pa_idx.get(int(rc.pa_no))
            if i is None:
                continue
            tgt = int(rc.code)
            if i + 1 >= len(h):
                out_r.append((rc.Index, 0.0)); continue
            n = h.iloc[i + 1]
            sl = slot_hist[i]
            occ = _occ(n, sl)
            if tgt not in occ:
                out_r.append((rc.Index, np.nan)); continue
            lu = [sl.get(k) for k in range(1, 10)]
            if any(c is None for c in lu):
                out_r.append((rc.Index, np.nan)); continue
            out_r.append((rc.Index, RT.forward({(int(n.s0), occ): 1.0}, lu, int(n.bat_order) - 1, tgt)))
        # 재생 가상 득점 — 그 플레이에서 그 주자의 아웃만 지움(19-2부 정의: 나머지는 실제 그대로, 그 주자는 다음 베이스),
        # 그 뒤는 실제 타석 결과를 그대로 재생 → 실제 반이닝이 끝나면 실제 다음 타자들로 엔진
        rset = set(zip(reaches.pa_no.astype(int), reaches.code.astype(int)))
        for e in erased[(erased.이닝 == inn) & (erased.half == half)].itertuples():
            i = pa_idx.get(int(e.pa_no))
            if i is None:
                out_e.append((e.Index, np.nan)); continue
            tgt, b0 = int(e.code), int(e.원래베이스)
            r0 = h.iloc[i]
            if i + 1 < len(h):                                   # 다음 타석 시작 상태(실제) + 그 주자, 아웃 하나 적게
                n = h.iloc[i + 1]
                occ = [c if c != tgt else None for c in _occ(n, slot_hist[i])]
                outs = max(int(n.s0) // 8 - 1, 0)
            else:                                                # 그 플레이로 이닝 끝 — 아웃 2, 타자가 살았으면 1루(밀린 주자 진루)
                sl0 = slot_hist[i - 1] if i > 0 else pre
                occ = [c if c != tgt else None for c in _occ(r0, sl0)]
                outs = 2
                if (int(r0.pa_no), int(r0.batter_code)) in rset:
                    carry = int(r0.batter_code)
                    for k in range(3):
                        if occ[k] is None:
                            occ[k] = carry; carry = None; break
                        occ[k], carry = carry, occ[k]
            pos = b0                                             # 0 기준 칸 b0 = 그 주자의 다음 베이스
            while pos < 3 and occ[pos] is not None:
                pos += 1
            if pos >= 3:
                out_e.append((e.Index, 1.0)); continue
            occ[pos] = tgt
            st = outs * 8 + sum(m for m, c in zip((1, 2, 4), occ) if c is not None)
            rows = [(BRB._oc_index(rr.oc) if isinstance(rr.oc, str) else None, int(rr.batter_code)) for rr in h.iloc[i + 1:].itertuples(index=False)]
            g2, rest = RT.replay({(st, tuple(occ)): 1.0}, rows, tgt)
            sl = slot_hist[-1]
            lu = [sl.get(k) for k in range(1, 10)]
            nxt = int(h.bat_order.iloc[-1]) % 9
            g3 = RT.forward(rest, lu, nxt, tgt) if rest and all(c is not None for c in lu) else 0.0
            out_e.append((e.Index, g2 + g3))
    return out_r, out_e


# ============================================================ 재생 타점 (11-14)
def runout_events(rr, team=None):
    """주자 추적(`_3_reach_runs.run_all` 의 rr)에서 도루 실패 · 견제사 · 주루사로 잡힌 주자 — 잡힌 타석 · 서 있던 베이스 · 그 타석 결과.
    돌려줌: game_id · 이닝 · half · pa_no(잡힌 타석) · 팀 · code · 타자 · 갈래 · 시작베이스(1 ~ 3) · evt."""
    import _3_kbo_offense as K
    t, pa = rr["추적"].reset_index(drop=True), rr["타석"]
    t = t[(t["끝상태"] == "아웃") & t["아웃유형"].isin(RUNOUT)]
    if team is not None:
        t = t[t["팀"] == team]
    Pa = pa.set_index(["game_id", "pa_no"])
    rows = []
    for (gid, inn, half), g in t.groupby(["game_id", "이닝", "half"]):
        q = pa[(pa.game_id == gid) & (pa.inning == inn) & (pa.half == half)].sort_values("pa_no")
        for r in g.itertuples(index=False):
            nm = {Pa.loc[(gid, r.pa_no), "batter_name"] if (gid, r.pa_no) in Pa.index else None, r.대주자} - {"", None}
            hit = None
            for x in q[q.pa_no >= r.pa_no].itertuples(index=False):
                for a, b in ((getattr(x, "runner_moves_pre", None), getattr(x, "runner_events_pre", None)), (x.runner_moves, x.runner_events)):
                    for base, n, act in K._both(a, b):
                        if n in nm and "아웃" in act and base != "타자주자":
                            hit = (x, int(base[0]))
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                x, b0 = hit
                rows.append({"game_id": gid, "이닝": inn, "half": half, "pa_no": int(x.pa_no), "팀": r.팀, "code": int(r.code), "타자": r.타자,
                             "갈래": r.아웃유형, "시작베이스": b0, "evt": x.evt})
    return pd.DataFrame(rows, columns=["game_id", "이닝", "half", "pa_no", "팀", "code", "타자", "갈래", "시작베이스", "evt"])


def game_rbi(RT, pa_game, info, events):
    """한 경기 — 도루 실패 · 견제사 · 주루사로 지워진 주자를 살려 실제 뒤 타석을 재생했을 때, 그 주자가 들어온 타석의 타자와 확률.
    아웃 수는 실제 그대로, 실제 반이닝 안에서만(11-14 사용자). 돌려줌 [(사건 색인, 타점 타석 pa_no, 타자 코드, 확률)]."""
    x = pa_game.merge(info, on=["game_id", "pa_no"], how="left").sort_values("pa_no")
    out = []
    team_slots = {}
    for t_, g_ in x.groupby("bat_team"):
        team_slots[t_] = {int(r.bat_order): int(r.batter_code) for r in g_.drop_duplicates("bat_order").itertuples(index=False)}
    for (inn, half), h in x.groupby(["inning", "half"], sort=False):
        h = h.sort_values("pa_no").reset_index(drop=True)
        team = h.bat_team.iloc[0]
        slot, slot_hist = dict(team_slots.get(team, {})), []
        for r in h.itertuples(index=False):
            slot[int(r.bat_order)] = int(r.batter_code)
            slot_hist.append(dict(slot))
        team_slots[team] = dict(slot)
        pa_idx = {int(p): i for i, p in enumerate(h.pa_no)}
        for e in events[(events.이닝 == inn) & (events.half == half)].itertuples():
            i = pa_idx.get(int(e.pa_no))
            if i is None:
                continue
            tgt, b0 = int(e.code), int(e.시작베이스)
            r0 = h.iloc[i]
            if e.갈래 == "도루·견제":                    # 타석 중에 잡힘 — 그 타석의 타자 결과부터, 아웃 = 타석 시작 아웃 + 1(실제 그대로)
                occ, outs, first, pos = list(_occ(r0, slot_hist[i])), int(r0.s0) // 8 + 1, i, b0 - 1
            else:                                       # 주루사 — 타구 플레이에서 잡힘: 다음 타석부터, 아웃 = 실제 다음 타석 시작 아웃
                if i + 1 >= len(h):
                    continue
                n = h.iloc[i + 1]
                occ, outs, first = list(_occ(n, slot_hist[i])), int(n.s0) // 8, i + 1
                pos = min(b0 + HIT_ADV.get(e.evt, 0), 3) - 1
            if outs >= 3:
                continue                                # 그 아웃으로 이닝 끝 — 재생할 타석 없음
            occ = [c if c != tgt else None for c in occ]
            while pos < 3 and occ[pos] is not None:
                pos += 1
            if pos >= 3:
                continue
            occ[pos] = tgt
            dist = {(outs * 8 + sum(m for m, c in zip((1, 2, 4), occ) if c is not None), tuple(occ)): 1.0}
            for rr_ in h.iloc[first:].itertuples(index=False):
                oc = BRB._oc_index(rr_.oc) if isinstance(rr_.oc, str) else None
                if oc is None:
                    continue
                b, got, nxt = int(rr_.batter_code), 0.0, {}
                for (s, oc_), p in dist.items():
                    for q, ns, no, sc in RT._br(oc, s, oc_, b):
                        if tgt in sc:
                            got += p * q                         # 병살타 때 들어온 득점도 타점으로(11-14 사용자 — 공식 9.04(b) 와 다름)
                        elif ns != OVER and tgt in no:
                            nxt[(ns, no)] = nxt.get((ns, no), 0.0) + p * q
                if got > 0:
                    out.append((e.Index, int(rr_.pa_no), b, got))
                dist = nxt
                if not dist:
                    break
    return out


def rbi_table(rb, pa_team, th=RBI_TH):
    """선수별 재생 타점 — 공식 타점 · 재생으로 더한 타점(확률이 th 를 넘는 타석 = 1, 정수) · 조정 타점 · (참고) 확률 합.
    rb = `team_values` 의 셋째 값(사건 × 타점 타석), pa_team = 그 팀 타석표(rr["타석"])."""
    p = pa_team.assign(code=pa_team.batter_code.astype(int))
    t = p.groupby("code").agg(타자=("batter_name", "last"), 공식타점=("rbi", "sum"))
    t["공식타점"] = t["공식타점"].fillna(0).astype(int)
    if len(rb):
        rb = rb.assign(타점=(rb["확률"] > th).astype(int))
        t["재생 타점"] = rb.groupby("타점타자")["타점"].sum()
        t["재생 타점 확률 합"] = rb.groupby("타점타자")["확률"].sum()
        t["살린 주자 타석"] = rb.groupby("타점타자").size()
    for c, v in (("재생 타점", 0), ("재생 타점 확률 합", 0.0), ("살린 주자 타석", 0)):
        t[c] = (t[c] if c in t else pd.Series(v, index=t.index)).fillna(v)
    t["재생 타점"], t["살린 주자 타석"] = t["재생 타점"].astype(int), t["살린 주자 타석"].astype(int)
    t["조정 타점"] = t["공식타점"] + t["재생 타점"]
    return (t.reset_index()[["code", "타자", "공식타점", "재생 타점", "조정 타점", "재생 타점 확률 합", "살린 주자 타석"]]
            .sort_values(["재생 타점", "재생 타점 확률 합"], ascending=False).reset_index(drop=True))


# ============================================================ 한 팀 · 한 시즌 (2번 19-3부, 11-14)
def team_values(raw, PA, season, team, cfg, rr, run_w=None, log=None):
    """한 팀의 한 시즌 — 출루마다 기대 득점, 지워진 주자마다 재생 가상 득점(3번 규칙: 그 경기 전날까지의 기록).

    raw = 통합 투구 표(전 시즌), PA = 엔진 타석표(`_4_season_sim.pa_table`), cfg = 3번 엔진 설정(`_4_goal100.cfg_from_nb3`),
    rr = 2번 18부 `_3_reach_runs.run_all` 결과(그 팀 주자 추적). 주루 시즌 무게 run_w 기본 = 3번 RUN_W(값은 공개본에서 뺌).
    돌려줌: (출루 표 + '기대', 지워진 주자 표 + '재생' · '이닝끝', 재생 타점 표). 그 플레이로 이닝이 끝난 지워짐은 더하지 않음(10-16) — `player_table` 이 뺌.
    재생 타점 표(11-14) = 도루 실패 · 견제사 · 주루사로 지워진 주자를 살렸을 때 그 주자가 들어온 타석마다 한 줄(주자 · 갈래 · 타점 타석 · 타점타자 · 확률) — `rbi_table`."""
    import time
    import _3_adj_runs as AR
    import _3_baserun_actual as BR
    import _4_season_ind as IND
    import _4_season_pit as SP
    season = str(season)
    prior = str(int(season) - 1)
    run_w = run_w or {season: "공개본에서 뺌", prior: "공개본에서 뺌", str(int(season) - 2): "공개본에서 뺌"}
    reach = rr["주자"]
    reach = reach[reach["팀"] == team] if "팀" in reach.columns else reach
    er = AR.virtual(rr["추적"], rr["타석"], {})
    er = er[er["팀"] == team].dropna(subset=["원래베이스"]).copy()
    er["원래베이스"] = er["원래베이스"].astype(int)
    OPS = pd.concat([RS.opps_by_date(raw, s) for s in run_w if s in set(PA.season)], ignore_index=True)
    SEA = SP.Season(PA, season, prior, cfg)
    paS = PA[PA.season == season]
    games = paS.drop_duplicates("game_id")[["game_id", "game_date", "home_team", "away_team"]]
    games = games[(games.home_team == team) | (games.away_team == team)].sort_values(["game_date", "game_id"])
    info = BRB.pa_info(raw[raw.game_id.isin(set(games.game_id))])
    kk, items = IND.runner_k(BR.RUN_K), RS.ITEMS + IND.RUN_ITEMS
    PAx = SP.drop_pos(PA)
    gpa, ginfo = dict(tuple(paS.groupby("game_id"))), dict(tuple(info.groupby("game_id")))
    greach, ger = dict(tuple(reach.groupby("game_id"))), dict(tuple(er.groupby("game_id")))
    ev = runout_events(rr, team)                               # 11-14 재생 타점 — 도루 실패 · 견제사 · 주루사로 잡힌 주자
    gev = dict(tuple(ev.groupby("game_id")))
    out_b = []
    out_r, out_e, RT, cur, t0 = {}, {}, None, None, time.time()
    for n, g in enumerate(games.itertuples(index=False)):
        if RT is None or g.game_date != cur:
            S = SEA.state(g.game_date)
            V = S["V"]
            RRt = RS.runner_rates(OPS, run_w, upto=str(g.game_date).replace("-", ""), cur_season=season, k=kk, items=items)
            with np.errstate(divide="ignore", invalid="ignore"):
                X = IND.extras(PAx, OPS, SEA, S, run_w, g.game_date)
            RT = RunnerTrack(SEA, {c: v[0] for c, v in V["bat"].items()}, RRt, X, league=V["league"])
            cur = g.game_date
        a, b = game_values(RT, gpa[g.game_id], ginfo[g.game_id], greach.get(g.game_id, reach.iloc[0:0]), ger.get(g.game_id, er.iloc[0:0]))
        out_r.update(dict(a)); out_e.update(dict(b))
        if g.game_id in gev:
            out_b += game_rbi(RT, gpa[g.game_id], ginfo[g.game_id], gev[g.game_id])
        if log and n % 20 == 0:
            log(f"  {n + 1}/{len(games)} {g.game_date} [{time.time() - t0:.0f}초]")
    reach = reach.assign(기대=pd.Series(out_r, dtype=float))
    er = er.assign(재생=pd.Series(out_e, dtype=float))
    s1 = paS.set_index(["game_id", "pa_no"]).s1
    er["이닝끝"] = [s1.get((g, p)) == SS.OVER for g, p in zip(er.game_id, er.pa_no)]
    rb = pd.DataFrame([{"game_id": ev.at[i, "game_id"], "이닝": ev.at[i, "이닝"], "half": ev.at[i, "half"], "잡힌타석": ev.at[i, "pa_no"],
                        "주자": ev.at[i, "타자"], "주자코드": ev.at[i, "code"], "갈래": ev.at[i, "갈래"], "타점타석": p_, "타점타자": b_, "확률": q_}
                       for i, p_, b_, q_ in out_b],
                      columns=["game_id", "이닝", "half", "잡힌타석", "주자", "주자코드", "갈래", "타점타석", "타점타자", "확률"])
    rb.attrs["사건"] = len(ev)
    return reach, er, rb


def player_table(reach, er, pa_team):
    """선수별 — 출루 · 주자 득점 · 출루 기대 득점 · 득점 − 기대 · 지워진 횟수 · 재생으로 더한 득점 · 재생 가상 조정 득점.
    pa_team = 그 팀 타석표(`rr["타석"]` — 홈런 수용). 공식 득점 = 주자 득점 + 홈런."""
    r = reach[~reach["삼아웃동시"]].copy() if "삼아웃동시" in reach.columns else reach.copy()
    r["code"] = r["code"].astype(int)
    e = er.copy()
    e["code"] = e["code"].astype(int)
    g = r.groupby("code").agg(타자=("타자", "last"), 출루=("기대", "size"), 주자득점=("결과", lambda x: int((x == "득점").sum())), 출루기대득점=("기대", "sum"))
    x = e.groupby("code").agg(지워짐=("재생", "size"), 이닝안끝남=("이닝끝", lambda v: int((~v).sum())))
    x["재생 더함"] = e[~e["이닝끝"]].groupby("code")["재생"].sum()
    p = pa_team.assign(batter_code=pa_team.batter_code.astype(int))
    hr = p.groupby("batter_code").evt.agg(lambda v: int((v == "HR").sum())).rename("홈런")
    t = g.join(x, how="left").join(hr, how="left").fillna({"지워짐": 0, "이닝안끝남": 0, "재생 더함": 0.0, "홈런": 0})
    t["공식득점"] = (t["주자득점"] + t["홈런"]).astype(int)
    t["재생 가상 조정득점"] = t["공식득점"] + t["재생 더함"]
    t["득점 − 기대"] = t["주자득점"] - t["출루기대득점"]
    t["득점률"] = t["주자득점"] / t["출루"]
    t["기대 득점률"] = t["출루기대득점"] / t["출루"]
    for c in ("지워짐", "이닝안끝남", "홈런"):
        t[c] = t[c].astype(int)
    cols = ["타자", "출루", "주자득점", "출루기대득점", "득점 − 기대", "득점률", "기대 득점률", "지워짐", "이닝안끝남", "재생 더함", "공식득점", "재생 가상 조정득점"]
    return t.reset_index()[["code"] + cols].sort_values("재생 더함", ascending=False).reset_index(drop=True)

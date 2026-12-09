"""
시즌 엔진 + 선수 개인 주루 · 도루 (2026-10-15 사용자 — 3번 엔진에 '리그 평균 주루'만 있던 것을 고침)
====================================================================================================
`_4_season_sim.Sim` 과 같은 타석 · 진루 전이(리그 실측)를 쓰되, **베이스마다 누가 서 있는지 따라가며**
  ① 타석 전 도루 — 1루 주자(2루 빔)가 그 주자의 시도율 `sb_try` 로 뛰고 성공률 `sb_safe` 로 2루, 실패면 아웃(도루사)
                   2루 주자(3루 빔)의 3루 도루도 그 주자의 `sb2_try` · `sb2_safe`(10-15 사용자: 엔진에 리그 평균값을 쓰지 않음 —
                   건수가 적어 수축 k 는 2루 도루와 같은 값)
  ② 타석 결과의 진루를 그 주자의 능력으로 다시 정함 — 리그 전이에서 '그 주자가 한 베이스 더 갔나(A)' 와 '아니다(N)' 를 나누고,
     A 쪽 확률의 승산을 (주자 승산 ÷ 리그 승산) 배로 바꿈. 리그 평균 주자면 전이가 그대로.
        단타 · 1루 주자(2루 빔) → 3루 이상 `s1_to3`      단타 · 2루 주자 → 득점 `s2_score`
        2루타 · 1루 주자 → 득점 `d1_score`              외야 뜬공(2아웃 전) · 3루 주자 → 득점 `sac_fly`
        외야 뜬공(2아웃 전) · 2루 주자(3루 빔) → 3루 `tag23`
     정의는 `_3_baserun_actual.opportunities` 와 같음(기회 = 그 상황의 타석).
주자 능력 = 시즌 가중 합(사용자 10-15) — (Σ 무게 × 성공 + k × 리그) ÷ (Σ 무게 × 기회 + k), k = 항목별 `_3_baserun_actual.RUN_K`.
  가중 합은 1시즌으로 줄이지 않음(2026 시험: 줄이면 리그 쪽으로 너무 당겨져 나빠짐). 무게는 설정(`RUN_W`).

주자 신원을 따라가는 규칙(리그 전이에는 '누가' 가 없어서 정한 근사):
  득점은 앞 주자부터, 남은 사람은 순서를 지켜 앞 베이스부터 채움. 베이스보다 사람이 많으면(플레이 중 아웃) —
  타자가 아웃되는 타석(삼진 · 땅볼 · 뜬공)이면 타자 먼저, 그다음 뒤 주자(병살의 1루 주자처럼),
  타자가 산 타석(안타 · 볼넷)이면 앞 주자(추가 진루하다 아웃).
통계적으로 짚을 점: 리그 전이는 도루 · 폭투가 있던 타석을 빼고 만든 것이라(`ERRORS_AS_OUTS`), 도루를 따로 넣어도 두 번 세지 않음.
  폭투 · 포일 · 견제사 등 다른 타석 중 진루는 여전히 없음.
"""

import bisect
import math

import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_season_ind as IND
import _4_pitchseq as PSQ
import _3_baserun_actual as B
import _3_walkoff as WO               # 12-04 사용자 8 — 끝내기 조건 한 함수(주루 기회에서 끝내기 타석을 뺌)

if tuple(B.IBB_AS_BB) != tuple(SS.IBB_AS_BB):        # 12-02 — 고의4구를 볼넷으로 세는 카운트: 정본(`_4_season_sim`)과 사본(`_3_baserun_actual`)이 다르면 멈춤
    raise ValueError(f"IBB_AS_BB 가 다름 — _4_season_sim {SS.IBB_AS_BB} · _3_baserun_actual {B.IBB_AS_BB}")

ITEMS = ("s1_to3", "s2_score", "d1_score", "tag23", "sac_fly", "sb_try", "sb_safe", "sb2_try", "sb2_safe")
LEAGUE_ITEMS = ()
K_ALIAS = {"sb2_try": "sb_try", "sb2_safe": "sb_safe"}    # RUN_K 에 없는 항목 — 같은 성격 항목의 k
OUT_OCS = {"K", "GO", "FO", "FOi"}
NO, IBB, OVER = SS.NO, SS.IBB, SS.OVER
_CLS_OC = [PSQ.cls_of(o) for o in SS.ALL]               # 결과 번호 → 공 하나씩의 끝(0 삼진 · 1 볼넷 · 2 사구 · 3 인플레이)


# ============================================================ 1. 주루 기회 · 선수 능력
def opps_by_date(p, season, extra=False):
    """그 시즌 정규시즌 투구 기록 → 주루 기회 표(경기 날짜 d 열 포함, 주자 코드는 정수).
    extra=True(11-14) = 1·3루 도루 분리 항목(sb1_* · sb13_*)도 — `_3_baserun_actual.opportunities`.
    11-30 사용자 — 엔진 제외 판정표의 '경기째' 경기는 주루 기회에서 통째로 뺌(4번 득점 가치와 같은 기준 — 등판 단위는 안 뺌). 저장 열쇠에 `VER.exc_stamp()` 를 넣을 것."""
    drop = set(SS.VER.exc_table()["games"])
    if drop:
        p = p[~p["game_id"].astype(str).isin(drop)]
    ps = p[p["season"].astype(str) == str(season)]
    pa = B.attach_runners(B.build_pa_table(ps))      # 11-26 시간 — `B.run` 이 같이 만들던 기회 표 · 리그 표(안 씀)를 안 만듦. pa 는 같은 식
    # 12-04 사용자 8 — 끝내기 타석(`_3_walkoff`)의 주루 기회는 뺌(경기가 끝나 주자가 더 가지 않은 것이 진루 실패로 배워지지 않게 — 2번 47부 `opps_pinch` 와 같음).
    #   주자 따라가기(`attach_runners`)는 모든 타석으로 한 뒤에 뺌 — 다른 타석의 기회는 그대로.
    # 12-05 사용자 답 ⑥ ⑦ — 새 원칙: 뺄 타석 = 불확실 끝내기 · 끝 상태 애매, 안타 아닌 끝내기에서 득점하지 않은 주자는 그 주자 기회만 뺌(`WO.opp_marks` — 못 찾으면 멈춤)
    wo, pa, _wn = WO.opp_marks(pa, ps.reset_index(drop=True))
    n_wo = int(wo.sum())
    pa = pa[~wo].copy()
    pa["d"] = pa["game_id"].str[:8]
    parts = []
    for d, g in pa.groupby("d"):
        o = B.opportunities(g, extra=extra) if extra else B.opportunities(g)
        o["d"] = d
        parts.append(o)
    O = pd.concat(parts, ignore_index=True)
    O["season"] = str(season)
    O["code"] = pd.to_numeric(O["runner_code"], errors="coerce")
    O.attrs["뺀 끝내기 타석"] = n_wo
    O.attrs["끝내기 주자만 뺌"] = _wn["주자만 뺌"]                               # 12-04 사용자 8
    return O


def runner_rates(opps, weights, upto=None, cur_season=None, k=None, items=None):
    """opps = 시즌별 기회 표 합친 것, weights = {시즌: 무게}. cur_season 은 upto(YYYYMMDD) 전 기록만.
    반환 (선수 {코드: {항목: 확률}}, 리그 {항목: 확률}) — 리그도 같은 무게의 가중 평균."""
    k = k or B.RUN_K
    items = tuple(items or ITEMS)
    x = opps[opps["season"].isin(list(weights)) & opps["item"].isin(items + LEAGUE_ITEMS)]
    if upto is not None and cur_season is not None:
        x = x[(x["season"] != str(cur_season)) | (x["d"] < str(upto))]
    w = x["season"].map(weights).astype(float)
    x = x.assign(_w=w, _ws=w * x["ok"])
    lg = x.groupby("item")[["_ws", "_w"]].sum()
    L = (lg["_ws"] / lg["_w"]).to_dict()
    for it in items + LEAGUE_ITEMS:                     # 기록이 없으면 리그 기본값
        L.setdefault(it, getattr(B, "LEAGUE_DEFAULT", {}).get(it, {"sb_try": 0.05, "sb_safe": 0.75, "sb2_try": 0.01,
                                                                     "sb2_safe": 0.8}.get(it, 0.3)))
    pl = x[x["item"].isin(items)].dropna(subset=["code"]).groupby(["code", "item"])[["_ws", "_w"]].sum()
    R = {}
    for (c, it), r in pl.iterrows():
        kk = k.get(it, k.get(K_ALIAS.get(it, ""), k.get("기본", 20)))
        R.setdefault(int(c), {})[it] = (r["_ws"] + kk * L[it]) / (r["_w"] + kk)
    return R, L


# ============================================================ 2. 주자 신원 · A/N 나누기
def _bits(s):
    b = s % 8
    return b & 1, (b >> 1) & 1, (b >> 2) & 1


def item_of(oc, s):
    """그 결과 · 상태에서 주자 능력이 갈리는 항목과 그 주자 베이스(1 · 2 · 3). 없으면 None."""
    o = s // 8
    on1, on2, on3 = _bits(s)
    if oc == "1B":
        if on2:
            return "s2_score", 2
        if on1:
            return "s1_to3", 1
    elif oc == "2B" and on1:
        return "d1_score", 1
    elif oc == "FO" and o < 2:
        if on3:
            return "sac_fly", 3
        if on2:
            return "tag23", 2
    return None


def is_adv(item, s, ns, r):
    """리그 전이 한 갈래 (ns, r) 에서 그 주자가 한 베이스 더 갔나."""
    on1, on2, on3 = _bits(s)
    nb = 0 if ns == OVER else ns % 8
    if item == "s2_score":
        return r >= on3 + 1
    if item == "s1_to3":
        return bool(nb & 4) or r >= on3 + 1
    if item == "d1_score":
        return r >= on2 + on3 + 1
    if item == "sac_fly":
        return r >= 1
    if item == "tag23":
        return bool(nb & 4)
    return False


def item_of_x(oc, s):
    """개인화(X) 쪽 — `item_of` + 땅볼(병살 = 타자, 2루→3루 · 3루→홈 = 주자) · 외야 뜬공 1루 주자 · 내야 뜬공.
    반환 (항목, 베이스) — 베이스 0 = 타자."""
    it = item_of(oc, s)
    if it is not None:
        return it
    o = s // 8
    on1, on2, on3 = _bits(s)
    if o >= 2:
        return None
    if oc == "GO":
        if on1:
            return "gidp", 0
        if on3:
            return "g34_free", 3
        if on2:
            return "g23_free", 2
    elif oc == "FO" and on1 and not on2:
        return "t12", 1
    elif oc == "FOi":
        if on3:
            return "sac_fly_i", 3
        if on2:
            return "tag23_i", 2
    return None


def is_adv_x(item, s, ns, r):
    on1, on2, on3 = _bits(s)
    nb = 0 if ns == OVER else ns % 8
    if item == "gidp":
        o1 = 3 if ns == OVER else ns // 8
        return o1 - s // 8 >= 2
    if item in ("g34_free", "sac_fly_i"):
        return r >= 1
    if item in ("g23_free", "tag23_i"):
        return bool(nb & 4)
    if item == "t12":
        return bool(nb & 2) or (bool(nb & 4) and not on3)
    return is_adv(item, s, ns, r)


def _odds(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return p / (1 - p)


def move(occ, s, ns, r, oc, batter):
    """주자 신원 갱신 — occ = [1루, 2루, 3루] 코드(None = 빈). 반환 (새 occ, 득점한 사람들)."""
    on1, on2, on3 = _bits(s)
    front = [occ[2] if on3 else None, occ[1] if on2 else None, occ[0] if on1 else None]
    people = [c for c, on in zip(front, (on3, on2, on1)) if on] + [batter]
    scored = people[:r]
    rest = people[r:]
    if ns == OVER:
        return [None, None, None], scored
    nb = ns % 8
    bases = [b for b in (3, 2, 1) if nb & (1 << (b - 1))]
    extra = len(rest) - len(bases)
    if extra > 0:
        if oc in OUT_OCS and batter in rest:
            rest.remove(batter); extra -= 1
            if extra > 0:
                rest = rest[:len(rest) - extra]          # 뒤 주자(포스 · 병살)
        else:
            rest = rest[extra:]                          # 앞 주자(추가 진루하다 아웃)
    new = [None, None, None]
    for b, c in zip(bases, rest + [None] * len(bases)):
        new[b - 1] = c
    return new, scored


# ============================================================ 3. 시뮬레이터
class RunSim(SS.Sim):
    """`SS.Sim` + 주자 신원 · 개인 주루 · 도루. RR = (선수 능력, 리그) — `runner_rates`."""
    def __init__(self, *a, RR=None, X=None, stadium=None, **kw):
        super().__init__(*a, **kw)
        self.R, self.L = RR if RR else ({}, {})
        self.X, self.stadium = X, stadium                # X = `_4_season_ind.extras` — 주면 리그 평균 대신 개인 · 팀 · 구장 값(3번)
        self.rs = {}                                      # 경기 하나의 주루 기록 {코드: {항목: [기회, 성공]}}
        self._trc, self._trX = {}, None                       # 11-26 — 진루 누적 확률 저장(`_trans`)과 그때의 재료(X)
        self._pvc, self._pvX, self._pvT = {}, None, None      # 11-26 — 강판 확률 저장(`_pull_t`)과 그때의 재료(X · 전년도 표)
        self._pcum = {}                                       # 11-26 — (타자, 투수, 홈 여부)별 공 하나씩 경로 누적표(`_npc`)
        self._tg, self._ptal, self._pctx = {}, {}, None   # 11-17 공 하나씩(X['pseq']) — 맞대결 목표 · 경기 하나의 투수별 공 결과 · 강판 판단 때 (이닝, 수비 팀 리드)

    def _p(self, code, item):
        X = self.X
        if X is not None:
            sb = X.get("sb")                              # 11-14 STEAL5 — 도루 시도 · 성공은 선수 개인 5시즌(`_4_season_ind.run2`)
            if sb is not None and item in sb:
                d, L = sb[item]
                return d.get(code, L)
        return self.R.get(code, {}).get(item, self.L.get(item, 0.0))

    def _cnt(self, code, item, ok):
        if code is None:
            return
        d = self.rs.setdefault(code, {})
        v = d.setdefault(item, [0, 0]); v[0] += 1; v[1] += int(ok)

    # ---------------- 개인화(X) — 타석 결과 · 고의4구 · 투구 수 · 교체
    def _cum(self, b, p, home_bat):
        X = self.X
        if X is None:
            return super()._cum(b, p, home_bat)
        key = (b, p, home_bat)
        c = self.cache.get(key)
        if c is None:
            L = self.V["league"]
            bv = self.V["bat"].get(b, (L,))[0]
            pv = self.V["pit"].get(p, (L,))[0]
            bh, ph = SS.bat_side(self, b, p)                 # 11-26 — 스위치히터: 복기는 실제 선 쪽, 예측은 고정 표 · 투수 반대쪽
            pl = self.E["plat"].get((bh, ph), np.ones(NO))
            pl = pl * X["plat"].get(("b", b, ph), 1.0) * X["plat"].get(("p", p, bh), 1.0)
            pk = X["park"].get(self.stadium, np.ones(NO))
            v = SS.matchup(bv, pv, L, pl, pk, self.H2H.get((b, p)), self.k_h2h)
            c = np.cumsum(v); c[-1] = 1.0
            c = c.tolist(); self.cache[key] = c
        return c

    def _cum_ctx(self, b, p, home_bat, s, ds):
        """상황 배율(11-11, X['ctx'] — `_4_season_ind.ctx_mult`)을 곱한 타석 결과 누적 확률 — 주자 × 아웃 칸 · 선발 바퀴(구원) 칸마다.
        X['ctx'] 가 없으면 `_cum` 그대로. 선발 = 교체 규칙 방식은 역할 '선발', 실제 운용 방식은 운용 목록의 첫 투수."""
        cx = self.X.get("ctx") if self.X is not None else None
        if not cx:
            return self._cum(b, p, home_bat)
        rc = IND.run_class(s)
        tc = IND.tto_class((ds.get("i", 0) == 0) if "seq" in ds else (ds.get("role") == "선발"), ds.get("bf", 0))
        key = (b, p, home_bat, rc, tc)
        c = self.cache.get(key)
        if c is None:
            v = np.diff(np.r_[0.0, np.asarray(self._cum(b, p, home_bat), float)]) * cx["run"][rc] * cx["tto"][tc]
            c = np.cumsum(v / v.sum()); c[-1] = 1.0
            c = c.tolist(); self.cache[key] = c
        return c

    def _ibb(self, s, b):
        qs = self.q[s]
        X = self.X
        if X is None or not qs:
            return qs
        L = X["ibb_L"]
        if not L:
            return qs
        o = _odds(qs) * _odds(X["ibb"].get(b, L)) / _odds(L)
        return o / (1 + o)

    def _ibb2(self, R, s, b, nb, p, inn, lead, need, runs):
        """11-14 고의4구 규칙(X['ibbr'] — `_4_season_ind.ibb_rule`) — 주자 · 아웃 × 이닝 · 점수 차 × 다음 타자와의 세기 차 × 좌우 × 끝내기.
        nb = 다음 타자, lead = 공격 팀 점수 차(그 반 이닝에 낸 점수 포함), need − runs = 1 이면 끝내기 주자가 나가 있는 동점."""
        st = R.get("str") or {}
        ph = self.hp.get(p, "R")

        def adv(c):
            return int(SS.bat_side(self, c, p)[0] != ph)     # 11-26 — 스위치히터도 실제로 서는 쪽으로(고정 표 기간에 같은 쪽이면 유리하지 않음). 예전: "S" 면 늘 유리
        wo = 0
        if need is not None and need - runs == 1:
            wo = 2 if (s % 8) & 4 else 1
        return IND.ibb_prob(R, s, inn, lead, st.get(b, IND.IBB_STR_DEF), st.get(nb, IND.IBB_STR_DEF), adv(b), adv(nb), wo)

    def _pitches(self, p):
        """옛 표본 길 — 5번 옛 운용 규칙 비교 전용(설정 OLD_PITCH 를 켠 엔진만, 아니면 멈춤 — `SS.Sim._old_pitch_stop`)."""
        X = self.X
        if X is None:
            return super()._pitches(p)
        self._old_pitch_stop()
        a = X["pitch_own"].get(p)
        n = 0 if a is None else len(a)
        if n and self.rng.random() < n / (n + X["pitch_k"]):
            return int(a[int(self.rng.random() * n)])
        lg = self.pl[1]
        return int(lg[int(self.rng.random() * len(lg))])

    def _pull_t(self, team, role, pc, gr, ir, ie, p=None):
        X = self.X
        if X is not self._pvX or self.pull is not self._pvT:        # 11-26 시간 줄이기 — 강판 확률 저장(아래 `_pull_v`). 재료(X · 전년도 표)가 바뀌면 비움
            self._pvc, self._pvX, self._pvT = {}, X, self.pull
        k = (team, role, pc, gr, ir, ie, p, self._pctx)
        v = self._pvc.get(k)
        if v is None:
            v = self._pvc[k] = self._pull_v(team, role, pc, gr, ir, ie, p)
        return self.rng.random() < v

    def _pull_v(self, team, role, pc, gr, ir, ie, p=None):
        """강판 확률(난수 비교 전) — `_pull_t` 가 (팀, 역할, 투구 수, 경기 실점, 이닝 실점, 이닝 끝, 투수, (이닝, 리드))별로 한 번만 계산."""
        X = self.X
        v, lt, b = SS.pull_v(self.pull, role, pc, gr, ir, ie)       # 11-26 — 역할별 두 겹 칸(잔 칸 → 넓은 칸 쪽으로 당김), b = 넓은 칸(팀 배율 표의 칸)
        if X is not None and 0 < v < 1 and 0 < lt < 1:
            sn = X["pull"].get((team, role, b, ie))
            if sn:
                tr = (sn[0] + X["pull_k"] * lt) / (sn[1] + X["pull_k"])
                o = _odds(v) * _odds(tr) / _odds(lt)
                v = o / (1 + o)
        dz = 0.0
        if X is not None and p is not None and X.get("pull_p"):         # 11-17 — 투수별 강판(설정 PULL_P, `_4_season_ind.pull_pitcher`)
            b = X["pull_p"].get((int(p), role))
            if b is not None:
                if role == "선발":                                      # `IND.pull_feats` 와 같은 식(빠르게)
                    f1, f2 = min(max((pc - 85) / 15, -4.0), 3.0), min(max(gr, 0), 6) / 3
                else:
                    f1, f2 = float(ie), min(max((pc - 15) / 10, -2.0), 4.0)
                dz += float(b[0] + b[1] * f1 + b[2] * f2)
        cb = X.get("pull_ctx") if X is not None else None
        if cb is not None and self._pctx is not None and role in cb:      # 11-17 — 강판에 이닝 · 점수 차(구원은 상황 일곱 칸까지, 설정 PULL_CTX, 리그 공통 `IND.pull_ctx`)
            dz += IND.ctx_z(cb[role], self._pctx[0], self._pctx[1], ie)
        pp_ = X.get("ps_pull") if X is not None else None
        if pp_ is not None and role in pp_:                             # 11-17 — 포스트시즌 강판 보정(5번 시험 — 정규시즌 엔진 위 로그 오즈, 이닝 끝 따로)
            dz += pp_[role][0] + (pp_[role][1] if ie else 0.0)
        if dz:
            vv = min(max(v, 1e-6), 1 - 1e-6)
            z = math.log(vv / (1 - vv)) + dz
            v = 1.0 / (1.0 + math.exp(-z))
        return v

    def _npc(self, b, p, home_bat, oc):
        """그 타석 투구 수. 11-17 공 하나씩(X['pseq'], 설정 PITCH_SEQ): 결과 oc 로 끝나는 공 순서를 그 맞대결 카운트 확률로 뽑아 길이 = 투구 수,
        공마다 결과(볼 · 루킹 · 헛스윙 · 파울 · 사구 · 타격)를 투수별로 셈(`self._ptal`). X 없음 · 설정 꺼짐 = 예전(`_pitches`).
        11-30 사용자 — 고의4구 = 늘 0구(엔진은 타석 시작 때 거를지 정하므로 '상대하다 중간에 거르기'가 없음, 예전엔 평소 투구 수를 더했음)."""
        if oc >= NO:
            return 0
        ps = self.X.get("pseq") if self.X is not None else None
        if ps is None:
            return self._pitches(p)
        key = (b, p, home_bat)
        ent = self._pcum.get(key)                              # 11-26 시간 줄이기 — (그 표를 만든 ps, 결과별 경로 누적표). ps 가 바뀌면 다시 찾음
        if ent is None or ent[0] is not ps:
            tg = self._tg.get(key)
            if tg is None:
                c = np.asarray(self._cum(b, p, home_bat), float)
                tg = self._tg[key] = PSQ.target_of(np.diff(np.r_[0.0, c]), SS.IDX)
            ent = self._pcum[key] = (ps, ps.matchup(b, p, tg)[2])
        path = PSQ.walk(ent[1][_CLS_OC[oc]], self.rng)
        t = self._ptal.get(p)
        if t is None:
            t = self._ptal[p] = [0] * 6
        for c in path:
            t[c] += 1
        return len(path)

    def _steal(self, s, occ):
        """타석 전 도루. 반환 (상태, occ, 아웃 늘었나). 3아웃이면 상태 OVER."""
        on1, on2, on3 = _bits(s)
        o = s // 8
        rng = self.rng
        if on1 and not on2 and occ[0] is not None:
            c = occ[0]
            t = rng.random() < self._p(c, "sb_try")
            self._cnt(c, "sb_try", t)
            if t:
                ok = rng.random() < self._p(c, "sb_safe")
                self._cnt(c, "sb_safe", ok)
                if ok:
                    return o * 8 + (s % 8 - 1) + 2, [None, c, occ[2]]
                o += 1
                return (OVER if o == 3 else o * 8 + (s % 8 - 1)), [None, occ[1], occ[2]]
        elif on2 and not on3 and occ[1] is not None:
            c = occ[1]
            t = rng.random() < self._p(c, "sb2_try")
            self._cnt(c, "sb2_try", t)
            if t:
                ok = rng.random() < self._p(c, "sb2_safe")
                self._cnt(c, "sb2_safe", ok)
                if ok:
                    return o * 8 + (s % 8 - 2) + 4, [occ[0], None, occ[1]]
                o += 1
                return (OVER if o == 3 else o * 8 + (s % 8 - 2)), [occ[0], None, occ[2]]
        return s, occ

    def _steal2(self, s, occ, lead, inn=None):
        """11-14 — 타석 전 도루(새 규칙). 반환 (상태, occ, 득점). `_steal` 과 같되
          · 점수 차가 X['sb_ban'] 이상이면(앞서든 뒤지든) 안 뜀(6점 차부터 도루가 거의 없음 — 실제/기대 0.1 ~ 0.2)
          · 1루만(X['sb_diff']): 시도율에 점수 차 · 이닝 배율(뒤지면 덜 뛰고 앞서면 더 뜀 — `_4_season_ind.run2` STEAL_DIFF)
          · 1·3루(X['sb13']): 1루 주자가 자기 1·3루 시도율(아웃 수 승산비)로 뛰고, 결과는 리그 5칸에서 뽑음 —
              0 2루 세이프 · 3루주자 그대로 / 1 2루 세이프 · 3루주자 아웃 / 2 1루주자 아웃 · 3루주자 그대로 / 3 둘 다 성공(득점) / 4 1루주자 아웃 · 3루주자 득점
            (포수가 2루로 잘 안 던져 성공이 주자 발과 무관 — 느린 묶음 1 ~ 2 도 94 %)
          · 3루 도루(X['sb2o']): 시도 · 성공에 아웃 수 승산비(2사에는 1사의 3분의 1만 뜀).
          · 1·2루(X['sb12']): 2루 주자가 3루 도루를 하면 1루 주자도 리그 비율로 움직임(이중도루) — 2루 주자가 살면 1루 주자는 2루로 · 그대로 · 아웃,
            2루 주자가 잡히면 2루로 · 그대로. 2루 주자의 성공 여부는 그 주자 확률 그대로."""
        X = self.X
        ban = X.get("sb_ban")
        if ban and lead is not None and abs(lead) >= ban:
            return s, occ, 0
        on1, on2, on3 = _bits(s)
        o = s // 8
        rng = self.rng
        if on1 and not on2 and occ[0] is not None:
            c = occ[0]
            s13 = X.get("sb13") if on3 else None
            if s13:
                d, L = s13["try"]
                pt = d.get(c, L)
                orr = s13["outs"].get(o, 1.0)
                if orr != 1.0 and 0 < pt < 1:
                    x = _odds(pt) * orr
                    pt = x / (1 + x)
                t = rng.random() < pt
                self._cnt(c, "sb_try", t)
                if not t:
                    return s, occ, 0
                j = min(bisect.bisect_right(s13["res"][o], rng.random()), 4)
                c3 = occ[2]
                self._cnt(c, "sb_safe", j in (0, 1, 3))
                if j == 0:
                    return o * 8 + 6, [None, c, c3], 0
                if j == 1:
                    o += 1
                    return (OVER if o == 3 else o * 8 + 2), [None, c, None], 0
                if j == 2:
                    o += 1
                    return (OVER if o == 3 else o * 8 + 4), [None, None, c3], 0
                al = getattr(self, "_alias", None)
                self._cnt(al.pop(c3, c3) if al else c3, "득점", True)
                if j == 3:
                    return o * 8 + 2, [None, c, None], 1
                o += 1
                return (OVER if o == 3 else o * 8), [None, None, None], 1
            pt = self._p(c, "sb_try")
            sd = X.get("sb_diff")
            if sd and lead is not None and inn is not None and not on3 and 0 < pt < 1:      # 11-14 — 점수 차별 시도 배율(1루만 있을 때)
                orr = sd.get((inn >= 7, IND.sb_dcls(lead)), 1.0)
                if orr != 1.0:
                    x = _odds(pt) * orr
                    pt = x / (1 + x)
            t = rng.random() < pt
            self._cnt(c, "sb_try", t)
            if t:
                ok = rng.random() < self._p(c, "sb_safe")
                self._cnt(c, "sb_safe", ok)
                if ok:
                    return o * 8 + (s % 8 - 1) + 2, [None, c, occ[2]], 0
                o += 1
                return (OVER if o == 3 else o * 8 + (s % 8 - 1)), [None, occ[1], occ[2]], 0
        elif on2 and not on3 and occ[1] is not None:
            c = occ[1]
            d2 = X.get("sb2o") or {}
            pt = self._p(c, "sb2_try")
            orr = d2.get("try", {}).get(o, 1.0)
            if orr != 1.0 and 0 < pt < 1:
                x = _odds(pt) * orr
                pt = x / (1 + x)
            t = rng.random() < pt
            self._cnt(c, "sb2_try", t)
            if t:
                ps = self._p(c, "sb2_safe")
                orr = d2.get("safe", {}).get(o, 1.0)
                if orr != 1.0 and 0 < ps < 1:
                    x = _odds(ps) * orr
                    ps = x / (1 + x)
                ok = rng.random() < ps
                self._cnt(c, "sb2_safe", ok)
                s12 = X.get("sb12") if (on1 and occ[0] is not None) else None
                if s12:                                      # 1·2루 이중도루 — 1루 주자의 움직임(리그 비율)
                    c1 = occ[0]
                    if ok:
                        j = min(bisect.bisect_right(s12["safe"], rng.random()), 2)
                        if j == 0:                           # 둘 다 세이프 → 2·3루
                            self._cnt(c1, "sb_try", True); self._cnt(c1, "sb_safe", True)
                            return o * 8 + 6, [None, c1, c], 0
                        if j == 2:                           # 1루 주자가 2루에서 잡힘 → 3루만
                            self._cnt(c1, "sb_try", True); self._cnt(c1, "sb_safe", False)
                            o += 1
                            return (OVER if o == 3 else o * 8 + 4), [None, None, c], 0
                        return o * 8 + 5, [c1, None, c], 0   # 1루 주자 그대로 → 1·3루
                    o += 1
                    if min(bisect.bisect_right(s12["out"], rng.random()), 1) == 0:      # 2루 주자 아웃 · 1루 주자는 2루로
                        self._cnt(c1, "sb_try", True); self._cnt(c1, "sb_safe", True)
                        return (OVER if o == 3 else o * 8 + 2), [None, c1, None], 0
                    return (OVER if o == 3 else o * 8 + 1), [c1, None, None], 0
                if ok:
                    return o * 8 + (s % 8 - 2) + 4, [occ[0], None, occ[1]], 0
                o += 1
                return (OVER if o == 3 else o * 8 + (s % 8 - 2)), [occ[0], None, occ[2]], 0
        return s, occ, 0

    def _trans(self, oc, s, occ, batter=None, prop=None):
        """리그 전이에서 한 갈래 — 그 주자(병살은 타자) 능력으로 A/N 확률을 바꿔서.
        prop = (성질항목, 성질값, 타구) — 복기에서 그 타석의 실제 타구 성질(11-10). 시뮬이 만난 항목이 실제 항목과 같으면 실제 결과 그대로,
        다르면 타구(잡은 야수 · 안타 방향)별 리그 비율로. 주자 · 타자 능력 대신 타구 성질이 정함."""
        tc, tr = self.T[oc][s]
        name = SS.ALL[oc] if oc < len(SS.ALL) else None
        it = (item_of_x if self.X is not None else item_of)(name, s)
        bt = self.X.get("ball_trans") if (prop is not None and self.X is not None) else None
        if bt and prop[2] is not None:                               # 11-12 BALL24 — 그 타구가 이 상황에서 나왔을 때의 리그 분포(타구 × 24상황 표)
            cell = bt.get((oc, prop[2], s))
            if cell is not None:
                return cell[1][min(bisect.bisect_right(cell[0], self.rng.random()), len(cell[1]) - 1)], None
        if prop is not None and it is not None and len(tc) > 1 and self.X is not None:
            item = it[0]
            pr = np.diff(np.r_[0.0, np.asarray(tc, float)])
            adv = np.array([is_adv_x(item, s, ns, r) for ns, r in tr])
            pA = float(pr[adv].sum())
            qA = None
            if prop[0] == item and prop[1] is not None and not bt:     # BALL24 에서는 '같은 종류 상황이면 실제 판정' 을 안 씀 — 똑같은 상황만 실제 결과(`_half`), 나머지는 표 · 비율
                qA = float(prop[1])                                    # 실제 경기에서 이미 판정된 성질
            else:
                br = self.X.get("ball_rate")
                if br and prop[2] is not None and (item, prop[2]) in br[0] and 0 < br[1].get(item, 0) < 1:
                    oA = _odds(pA) * _odds(br[0][(item, prop[2])]) / _odds(br[1][item])
                    qA = oA / (1 + oA)
            if qA is not None and 0 < pA < 1:
                pr = np.where(adv, pr * qA / pA, pr * (1 - qA) / (1 - pA))
                c = np.cumsum(pr); c[-1] = 1.0
                j = min(int(np.searchsorted(c, self.rng.random(), side="right")), len(tr) - 1)
                who = batter if it[1] == 0 else occ[it[1] - 1]
                return tr[j], (None if (item == "gidp" or who is None) else (who, item, bool(adv[j])))
        who = None if it is None else (batter if it[1] == 0 else occ[it[1] - 1])
        if it is None or len(tc) <= 1 or who is None:
            return tr[bisect.bisect_right(tc, self.rng.random())] if len(tc) > 1 else tr[0], None
        item, base = it
        code = who
        if self.X is not self._trX:                                    # 11-26 시간 줄이기 — 진루 누적 확률 저장(아래 `_trans_c`). 재료(X)가 바뀌면 비움
            self._trc, self._trX = {}, self.X
        k = (oc, s, code, batter, getattr(self, "_bt", None))
        e = self._trc.get(k)
        if e is None:
            e = self._trc[k] = self._trans_c(tc, tr, item, s, code, batter)
        c, adv = e
        j = int(np.searchsorted(c, self.rng.random(), side="right"))
        j = min(j, len(tr) - 1)
        return tr[j], (None if item == "gidp" else (code, item, bool(adv[j])))

    def _trans_c(self, tc, tr, item, s, code, batter):
        """`_trans` 의 보통 갈래(타구 성질 없음)에서 난수를 뽑기 전까지 — (누적 확률, 갈래마다 진루인지).
        같은 (결과, 상황, 주자(병살은 타자), 타자, 공격 팀)이면 값이 같아 `_trans` 가 한 번만 계산."""
        pr = np.diff(np.r_[0.0, np.asarray(tc, float)])
        adv = np.array([(is_adv_x if self.X is not None else is_adv)(item, s, ns, r) for ns, r in tr])
        pA = float(pr[adv].sum())
        gr = self.X.get("grp") if self.X is not None else None           # 11-14 SPEED_GROUP — 발 묶음 배율(`_3_speed_group`)
        go = None
        if item == "gidp":
            pi, Li = self.X["gidp"].get(code, self.X["gidp_L"]), self.X["gidp_L"]
            if gr and "gidp" in gr:
                go = gr["gidp"].get(code, 1.0)                            # 병살 — 지금 값(타구 성향 + 개인) 위에 타자 묶음 몫을 곱함
        elif gr and item in gr:
            pi, Li, go = 0.5, 0.5, gr[item].get(code, 1.0)                # 진루 6항목 — 리그 전이 × 주자 묶음(개인 기록 대신, 표에 없는 주자는 1)
        elif item == "g34_free" and self.X is not None and self.X.get("g34"):
            g34 = self.X["g34"]                                           # 11-14 G34_TEAM — 땅볼 때 3루 주자 득점: 팀 + 개인(기록 없는 주자는 그 팀 확률)
            pi = g34[0].get(code)
            if pi is None:
                pi = g34[1].get(getattr(self, "_bt", None), g34[2])
            Li = g34[2]
        else:
            pi, Li = self._p(code, item), self.L.get(item, pA)
        if 0 < pA < 1 and 0 < Li < 1:
            oA = _odds(pA) * _odds(pi) / _odds(Li)
            if go is not None:
                oA *= go
            ba = self.X.get("bat_adv") if self.X is not None else None      # 11-10 가능 타구 — 2루 주자 진루(땅볼 · 외야 뜬공)에 타자 타구 분포 승산비
            if ba and item in ba and batter is not None:
                pb_, Lb_ = ba[item][0].get(batter), ba[item][1]
                if pb_ is not None and 0 < Lb_ < 1:
                    oA *= _odds(pb_) / _odds(Lb_)
            qA = oA / (1 + oA)
            pr = np.where(adv, pr * qA / pA, pr * (1 - qA) / (1 - pA))
        c = np.cumsum(pr); c[-1] = 1.0
        return c, adv

    def game(self, away, home, mode="bullpen"):
        self.rs = {}
        self._ptal = {}                                       # 11-17 — 경기 하나의 투수별 공 결과(공 하나씩)
        self._gc = {"n": 0, "sc": {"away": 0, "home": 0}}      # 11-14 — 이닝 · 점수(도루 금지 점수 차 · 고의4구 규칙 · 대주자가 씀). 반 이닝 순서 → 이닝
        self._alias = {}
        if self.X is None or not self.X.get("pr") or mode == "actual":
            return super().game(away, home, mode)
        # 11-14 대주자(PINCH_RUN) — 경기 중에 라인업이 바뀌므로 경기가 끝나면 처음 라인업으로 되돌림. 실제 결과를 그대로 쓰는 복기(mode 'actual')에는 안 넣음
        la, lh = away.lineup, home.lineup
        away.lineup, home.lineup = list(la), list(lh)
        self._prout = {"away": set(), "home": set()}
        self._prin = set()                                   # 이 경기에 대주자로 들어온 선수
        try:
            return super().game(away, home, mode)
        finally:
            away.lineup, home.lineup = la, lh

    def _pinch(self, pr, sb, k, occ, b, pos, inn, lead, outs):
        """11-14 대주자 — 방금 출루한 타자 b 를 벤치 선수로 바꿀지. 바꾸면 occ · 라인업(그 타순 자리)을 고치고 True.
        확률 = 나간 주자 발 칸 × 이닝 칸 × 점수 차 칸 × 아웃 배율(`_3_pinch_run`). 후보 = 그 날짜 1군 타자 중 라인업에 없고 아직 안 빠진 선수 —
        대주자 기록이 있는 후보가 있으면 통산 횟수에 비례해, 없으면 발 묶음이 가장 높은 선수(나간 주자보다 빠를 때만)."""
        if inn < 6 or abs(lead) > 5 or b not in occ:
            return False
        G = pr["G"]
        g = G.get(b, 0)
        gc = g if g <= 5 else 6 if g <= 7 else 7
        dc = 0 if lead <= -4 else 1 if lead == -3 else 2 if lead == -2 else 3 if lead == -1 else 4 if lead == 0 else 5 if lead <= 2 else 6
        if self.rng.random() >= pr["tab"][gc, min(inn, 10) - 6, dc] * pr["outs"][min(outs, 2)]:
            return False
        lu, gone = sb.lineup, self._prout[k]
        cand = [c for c in pr["roster"].get(sb.team, ()) if c not in lu and c not in gone]
        if not cand:
            return False
        w = [pr["who"].get(c, 0) for c in cand]
        tot = sum(w)
        if tot > 0:
            u, acc, new = self.rng.random() * tot, 0.0, cand[-1]
            for c, wi in zip(cand, w):
                acc += wi
                if u < acc:
                    new = c; break
        else:
            new = max(cand, key=lambda c: G.get(c, 0))
            if G.get(new, 0) <= g:
                return False
        occ[occ.index(b)] = new
        lu[pos] = new
        gone.add(b)
        self._prin.add(new)
        self._alias[new] = b                                # 대주자가 낸 점수는 처음 출루한 타자의 득점
        self._cnt(b, "대주자", True)
        return True

    def _half(self, k, sb, sd, ds, sp, bmat, pit, mode, need):
        """반 이닝 — 11-14: 이닝 · 공격 팀 점수 차를 `_half_run` 에 넘김(경기 틀 `game` 을 거치지 않은 호출이면 None — 새 규칙 없이 예전 그대로)."""
        gc = getattr(self, "_gc", None)
        if gc is None:
            return self._half_run(k, sb, sd, ds, sp, bmat, pit, mode, need, None)
        inn = gc["n"] // 2 + 1
        gc["n"] += 1
        r = self._half_run(k, sb, sd, ds, sp, bmat, pit, mode, need, (inn, gc["sc"][k] - gc["sc"]["home" if k == "away" else "away"]))
        gc["sc"][k] += r
        return r

    def _half_run(self, k, sb, sd, ds, sp, bmat, pit, mode, need, gx):
        s, runs, ir = 0, 0, 0
        occ = [None, None, None]
        home_bat = (k == "home")
        T, q = self.T, self.q
        X2 = self.X if self.X is not None else {}
        self._bt = sb.team                                   # 공격 팀(땅볼 3루 주자 득점의 팀 확률)
        new_sb = bool(X2.get("sb13") or X2.get("sb2o") or X2.get("sb_ban") or X2.get("sb12") or X2.get("sb_diff"))
        ibbr = X2.get("ibbr") if gx is not None else None
        bnt = X2.get("bunt") if (gx is not None and mode != "actual") else None      # 12-05 사용자 1-1 — 희생 번트 규칙(BUNT_RULE)
        prn = X2.get("pr") if (gx is not None and mode != "actual" and getattr(self, "_prout", None) is not None) else None
        al = getattr(self, "_alias", None)
        if al:
            al.clear()                                       # 대주자 득점 연결은 그 반 이닝 안에서만
        # 11-14 사용자 — 책임 주자(야구규칙 9.16(g)): 주자가 득점하면 그 주자를 내보낸 투수의 실점. {주자 코드: 내보낸 투수}.
        #   남긴 주자가 야수선택(땅볼)으로 잡히고 타자가 살면 그 타자가 앞 투수의 책임 주자를 이어받음. 도루사 · 견제사로 없어진 주자는 그냥 없어짐.
        #   투수 기록 배열 끝에 칸을 하나 더 둠: NO + 2 = 던지는 동안 들어온 점수(예전 그대로 — 선발 시험 · 교체 판단이 씀), NO + 4 = 책임 주자 기준 실점(공식 기록 방식).
        #   설정 RESP_RUNNER 가 꺼져 있으면 NO + 4 는 NO + 2 와 같은 값.
        resp = {} if X2.get("resp") else None
        while True:
            b = sb.lineup[sp["pos"]]
            p = ds["p"]
            # 타석 전 도루
            if new_sb:                                       # 11-14 — 1·3루 도루 · 3루 도루 아웃 수 · 점수 차 도루 금지
                s2, occ2, sr = self._steal2(s, occ, None if gx is None else gx[1] + runs, None if gx is None else gx[0])
                if sr:                                       # 1·3루 도루에서 3루 주자 득점
                    runs += sr; ir += sr; ds["gr"] += sr
                    pit.setdefault(p, np.zeros(NO + 5))[NO + 2] += sr
                    pit.setdefault(resp.get(occ[2], p) if resp is not None else p, np.zeros(NO + 5))[NO + 4] += sr
                    if need is not None and runs >= need:
                        return need
            else:
                s2, occ2 = self._steal(s, occ)
            if s2 != s or occ2 != occ:
                if s2 == OVER:
                    return runs                          # 도루사 3아웃 — 다음 이닝 선두는 같은 타자
                s, occ = s2, occ2
            u = self.rng.random()
            rp = None
            if mode == "actual":
                if p in sd.replay:
                    rp = ("p", p, sd.replay[p])
                elif b in sb.replay:
                    rp = ("b", b, sb.replay[b])
            oc = None
            prop = None
            if rp is not None and rp[2]:
                i = self._rp.get(rp[:2], 0)
                # 10-25 — replay_cycle(기본 True) = 실제 결과를 다 쓰면 처음부터 되돌려 씀(예전 그대로). False(3번 10부 (2) 라인업 × 그 경기 성적) =
                #   다 쓴 뒤의 타석(타순을 바꿔 생긴 타석)은 그 선수의 전날까지 확률로(사용자 10-25 "4타수 1안타 결과에서 가져오지 말고 실측값으로 예측")
                if i < len(rp[2]) or getattr(sd if rp[0] == "p" else sb, "replay_cycle", True):
                    oc = rp[2][i % len(rp[2])]
                    self._rp[rp[:2]] = i + 1
                    _pp = getattr(sd if rp[0] == "p" else sb, "replay_prop", None)      # 11-10 — 그 타석 타구의 성질(복기)
                    if _pp:
                        _pl = _pp.get(rp[1])
                        if _pl and len(_pl) == len(rp[2]):
                            prop = _pl[i % len(_pl)]
            forced = None
            if prn is not None and oc is None and b in self._prin and b not in self.V["bat"]:
                # 12-05 사용자 1-1 13번 — 타격 기록 없는 대주자의 타석: 예전 '무사 1루 무조건 번트 · 그 밖 삼진'을 없앰. 그 날짜 1군 명단 선수는 ROSTER_START 출발 벡터가 있어
                #   여기 오지 않고, 벡터가 없는 선수(명단 밖)만 리그 벡터(`_cum` 의 기본값)로 침 — 그런 타석 수를 셈. 무사 세 상황은 번트 규칙(BUNT_RULE)이 켜졌으면 그 규칙 그대로
                self._cnt(b, "벡터 없는 대주자 타석", False)
            bk = None
            if bnt is not None and oc is None and forced is None and s in (1, 2, 3):      # 12-05 사용자 1-1 — 희생 번트(규칙이 꺼지면 이 줄을 안 지나 난수도 안 뽑음)
                pbn = IND.bunt_prob(bnt, s, gx[0], gx[1] + runs, sp["pos"], b)
                self._cnt(b, "번트 기회", False)
                if pbn > 0 and self.rng.random() < pbn:
                    cu_, lab_ = bnt["res"][s]
                    s1_, r1_, bk = lab_[min(bisect.bisect_right(cu_, self.rng.random()), len(lab_) - 1)]
                    forced = (s1_, r1_)
                    oc = SS.IDX["1Bi"] if bk == "번트안타" else SS.IDX["GO"]      # 기록 칸: 번트안타 = 안타 · 타수(1Bi), 실패 · 병살 · 희생번트 = 땅볼 칸(희생번트는 따로 센 칸으로 타수에서 뺌 — 가 단계 답 ⑮)
                    self._cnt(b, "번트 시도", True); self._cnt(b, "번트 " + bk, True)
            if oc is None:
                if ibbr is not None:                         # 11-14 고의4구 규칙(IBB_RULE)
                    pib = self._ibb2(ibbr, s, b, sb.lineup[(sp["pos"] + 1) % 9], p, gx[0], gx[1] + runs, need, runs)
                    isib = pib > 0 and u < pib
                else:
                    isib = q[s] and u < self._ibb(s, b)
                if isib:
                    oc = IBB
                else:
                    oc = bisect.bisect_right(self._cum_ctx(b, p, home_bat, s, ds), self.rng.random())      # 11-11 — 상황 배율(없으면 _cum 과 같음)
                    if oc >= NO:
                        oc = NO - 1
            if forced is not None:
                (ns, r), adv = forced, None
            elif prop is not None and len(prop) > 3 and prop[3] is not None and prop[3] == s:
                (ns, r), adv = (prop[4], prop[5]), None          # 11-12 BALL24 — 시뮬 상황이 실제와 똑같으면(아웃 수 · 주자) 실제 결과 그대로
            else:
                (ns, r), adv = self._trans(oc, s, occ, b, prop) if prop is not None else self._trans(oc, s, occ, b)
            if adv:
                self._cnt(adv[0], adv[1], adv[2])
            occ0 = occ
            occ, scored = move(occ, s, ns, r, SS.ALL[oc] if oc < len(SS.ALL) else "IBB", b)
            moved_runs = None
            if resp is not None:
                moved_runs = [resp.get(c, p) for c in scored if c != b and resp.get(c, p) != p]      # 앞 투수 몫 득점
                on_now = {c for c in occ if c is not None}
                if b in on_now:
                    who = p
                    if oc < len(SS.ALL) and SS.ALL[oc] == "GO":      # 야수선택 — 잡힌 주자가 앞 투수 책임이면 타자가 이어받음
                        for c in occ0:
                            if c is not None and c not in on_now and c not in scored and resp.get(c, p) != p:
                                who = resp[c]; break
                    resp[b] = who
                for c in [c for c in resp if c not in on_now]:
                    del resp[c]
            for c in scored:
                self._cnt(al.pop(c, c) if al else c, "득점", True)
            bmat[sp["pos"], oc] += 1
            if bk is not None:                               # 12-05 사용자 1-1 — 번트 타석 투구 수 = 상황별 실측 평균(공 하나씩을 굴리지 않음)
                npc = bnt["pc"][s]
            else:
                npc = self._npc(b, p, home_bat, oc)             # 11-17 — 공 하나씩(설정 PITCH_SEQ, 꺼지면 예전 `_pitches`)
            ds["pc"] += npc; ds["bf"] += 1
            o0 = s // 8
            dout = (3 if ns == OVER else ns // 8) - o0
            runs += r; ir += r; ds["gr"] += r
            P = pit.setdefault(p, np.zeros(NO + 5))              # 결과 13 + 고의4구 + 아웃 + 실점(던지는 동안) + 투구 + 실점(책임 주자 — 공식 기록 방식)
            P[oc] += 1; P[NO + 1] += dout; P[NO + 2] += r; P[NO + 3] += npc; P[NO + 4] += r
            if bk == "희생번트":                              # 가 단계 답 ⑮ — 결과 칸은 땅볼 그대로(타석 · 상대 타자 맞음), 타수에서 뺄 희생번트는 따로 센 칸(타자 '번트 희생번트' · 투수 '희생번트 허용')
                self._cnt(p, "희생번트 허용", True)
            if moved_runs:                                   # 책임 주자 득점은 내보낸 투수에게(NO + 4 칸만 — NO + 2 는 예전 그대로)
                P[NO + 4] -= len(moved_runs)
                for q_ in moved_runs:
                    pit.setdefault(q_, np.zeros(NO + 5))[NO + 4] += 1
            walk = need is not None and runs >= need
            end = ns == OVER
            if prn is not None and not walk and not end:      # 11-14 대주자 — 방금 출루한 타자를 바꿀지
                if self._pinch(prn, sb, k, occ, b, sp["pos"], gx[0], gx[1] + runs, ns // 8) and resp is not None and b in resp:
                    for c in occ:                            # 대주자는 바뀐 주자의 책임 투수를 이어받음
                        if c is not None and c not in resp and al and al.get(c) == b:
                            resp[c] = resp.pop(b); break
            sp["pos"] = (sp["pos"] + 1) % 9
            if walk and (oc >= NO or SS.OUTS[oc] not in ("HR", "4B")):
                runs = need
            if mode == "bullpen" and not walk:
                self._pctx = None if gx is None else (gx[0], -(gx[1] + runs))     # 11-17 — 강판 판단 때 이닝 · 수비 팀 리드(설정 PULL_CTX)
                if (self._pull_t(sd.team, ds.get("role", "구원"), ds["pc"], ds["gr"], ir, int(end), ds.get("p")) if self.X is not None
                        else self._pull(ds.get("role", "구원"), ds["pc"], ds["gr"], ir, int(end))):
                    nxt = self._next_pitcher(sd, ds["used"], sb.lineup[sp["pos"]])
                    if nxt is not None:
                        ds.update(p=nxt, role="구원", pc=0, gr=0, bf=0); ds["used"].add(nxt)
            elif mode == "actual" and not walk:
                seq = ds["seq"]
                if ds["i"] < len(seq) - 1 and ds["bf"] >= seq[ds["i"]][1]:
                    ds["i"] += 1
                    ds.update(p=seq[ds["i"]][0], pc=0, gr=0, bf=0)
            if walk or end:
                return runs
            s = ns


BAT_STATS = ("타석", "안타", "2루타", "홈런", "볼넷·사구", "삼진")
_HIT = [SS.IDX[o] for o in ("1Bi", "1B", "2B", "3B", "HR", "4B")]
_K = [SS.IDX["K"], SS.IDX["K1B"]]
_BB = [SS.IDX["BB"], SS.IDX["HBP"], NO]              # NO = 고의4구 칸
_HR = [SS.IDX["HR"], SS.IDX["4B"]]


def _bat_counts(m):
    """한 경기 (9, NO+1) 타석 결과 수 → (9, 6) 타석 · 안타 · 2루타 · 홈런 · 볼넷·사구 · 삼진."""
    return np.stack([m.sum(1), m[:, _HIT].sum(1), m[:, SS.IDX["2B"]], m[:, _HR].sum(1), m[:, _BB].sum(1), m[:, _K].sum(1)], 1)


def run_game(sim, away, home, mode, n):
    """`SS.run_game` 과 같고, 주루 기록 평균(경기당)과 **경기당 중앙값**(선수별 — 사용자 10-15)을 더함.
    out['run'] = {코드: {항목: (기회, 성공)}} 평균, out['bat_med'] = {away/home: (9, 6) 타순 자리별 중앙값(BAT_STATS 순서)},
    out['run_med'] = {코드: {'도루시도', '도루성공', '득점'}} 중앙값. 중앙값은 n 경기 각각의 그 선수 기록(정수)의 중앙값."""
    acc = {}
    A = np.zeros(n, int); Hh = np.zeros(n, int)
    inn_sum = {"away": np.zeros(sim.max_inn), "home": np.zeros(sim.max_inn)}
    bsum = {"away": np.zeros((9, NO + 1)), "home": np.zeros((9, NO + 1))}
    bper = {"away": np.zeros((n, 9, len(BAT_STATS)), np.int16), "home": np.zeros((n, 9, len(BAT_STATS)), np.int16)}
    codes = list(dict.fromkeys([c for c in list(away.lineup) + list(home.lineup) if c is not None]))
    rper = {c: np.zeros((n, 3), np.int16) for c in codes}       # 도루시도 · 도루성공 · 득점
    psum, papp, ptal = {}, {}, {}
    for g in range(n):
        score, R, bat, pit, inn = sim.game(away, home, mode)
        for p, t in getattr(sim, "_ptal", {}).items():          # 11-17 공 하나씩 — 투수별 공 결과(볼 · 루킹 · 헛스윙 · 파울 · 사구 · 타격)
            ptal[p] = ptal.get(p, 0) + np.asarray(t, float)
        A[g], Hh[g] = score["away"], score["home"]
        for kk in ("away", "home"):
            inn_sum[kk] += np.array(R[kk]); bsum[kk] += bat[kk]
            bper[kk][g] = _bat_counts(bat[kk])
        for p, v in pit.items():
            psum[p] = psum.get(p, 0) + v; papp[p] = papp.get(p, 0) + 1
        for c, d in sim.rs.items():
            a = acc.setdefault(c, {})
            for it, (m, s_) in d.items():
                x = a.setdefault(it, [0.0, 0.0]); x[0] += m; x[1] += s_
            if c in rper:
                rper[c][g] = (d.get("sb_try", (0, 0))[1] + d.get("sb2_try", (0, 0))[1],
                              d.get("sb_safe", (0, 0))[1] + d.get("sb2_safe", (0, 0))[1], d.get("득점", (0, 0))[1])
    return {"away": A, "home": Hh, "inn": {kk: v / n for kk, v in inn_sum.items()},
            "bat": {kk: v / n for kk, v in bsum.items()}, "pit": {p: v / n for p, v in psum.items()},
            "papp": {p: c / n for p, c in papp.items()}, "n": n,
            "ptal": {p: v / n for p, v in ptal.items()},
            "run": {c: {it: (m / n, s_ / n) for it, (m, s_) in d.items()} for c, d in acc.items()},
            "bat_med": {kk: np.median(v, axis=0) for kk, v in bper.items()},
            "run_med": {c: dict(zip(("도루시도", "도루성공", "득점"), np.median(v, axis=0))) for c, v in rper.items()}}


def make_sim(SEA, S, seed, RR, X=None, stadium=None):
    """X(`_4_season_ind.extras`) · stadium 을 주면 개인 · 팀 · 구장 값(3번), 안 주면 예전(7번)."""
    c = SEA.cfg
    return RunSim(S["V"], S["H"], SEA.E, SEA.T, SEA.q, SEA.pull, S["pl"], SEA.hb, SEA.hp, c["K_H2H"],
                  max_inn=c["MAX_INN"], seed=seed, RR=RR, X=X, stadium=stadium, old_pitch=c.get("OLD_PITCH"))


# ============================================================ 4. 시즌 전 예측(2026 처음 10경기 확인용, 사용자 10-15)
def last_lineup(pa, season, team, n_games=20):
    """그 시즌 그 팀 마지막 n경기 타순 자리별 최다(겹치지 않게)."""
    x = pa[(pa.season == season) & (pa.bat_team == team)].sort_values(["game_date", "game_id", "pa_no"])
    ids = list(dict.fromkeys(x.game_id))[-n_games:]
    st = x[x.game_id.isin(ids)].groupby(["game_id", "bat_order"]).batter_code.first().reset_index()
    cnt = st.groupby(["bat_order", "batter_code"]).size().sort_values(ascending=False)
    slot, used = {}, set()
    for (o, c), _ in cnt.items():
        o, c = int(o), int(c)
        if 1 <= o <= 9 and o not in slot and c not in used:
            slot[o] = c; used.add(c)
    return [slot.get(o) for o in range(1, 10)]


def team_pen(SEA, S, team, starter, season):
    """그 팀 불펜 후보 — 그 시즌(전년도) 그 팀 구원 등판이 많은 순, 기록 있는 투수."""
    fr = S["freq"]
    cand = [(int(n), int(p)) for (t, p), n in fr.items() if t == team and int(p) != starter]
    return [p for n, p in sorted(cand, reverse=True) if p in S["V"]["pit"]]

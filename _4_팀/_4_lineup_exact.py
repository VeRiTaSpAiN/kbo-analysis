"""
라인업 기대득점 — 주자 신원까지 따라가는 정확 계산(3번 9 · 10부, 2026-10-16 사용자: '엔진에서 리그 평균값은 쓰지 말 것')
=====================================================================================================================
보통 마르코프(24상태)는 '1루에 누가 있나' 를 모르므로 진루 · 도루를 리그 값으로 둘 수밖에 없음. 여기서는 상태를
(아웃, 1루 주자, 2루 주자, 3루 주자 — 선수 코드) 로 넓혀, 시뮬레이터(`_4_season_run.RunSim` + `_4_season_ind`)와 **같은 규칙**을
확률로 정확히 펼침(난수 없음):
  타석 전 도루(1루 주자 2루 · 2루 주자 3루, 그 주자의 시도율 · 성공률) → 고의4구(상태 비율 × 타자 승산비) →
  타석 결과(그 타자 벡터) → 진루 전이 갈래를 그 주자(병살은 타자)의 능력으로 승산 보정 → 주자 신원 갱신(`move`).
이닝마다 선두 타자별로 (이닝 득점 분포, 다음 이닝 선두) 를 구해 9이닝을 이어 붙임 — 기대득점 · 득점 분포 전체.

9! 전수는 이 계산으로 하면 너무 느려(타순 하나 약 0.2 ~ 1초) — 9명의 타순 후보는 보통 마르코프(타자 개인 값은 다 들어감:
선수 벡터 · 개인 좌우 · 구장 · 병살 · 고의4구)로 9! 을 돌려 상위 `N_EXACT` 개를 고르고, 그 후보끼리 이 정확 계산으로 최종 결정.
통계적으로 짚을 점: 주루 차이는 타순 사이에서 경기당 0.01 ~ 0.05점 수준이라 보통 마르코프 상위 몇 개 안에 정답이 거의 들어감
(상위 밖이 정확 계산에서 이길 가능성은 남음 — 근사). 9이닝 고정 · 대타 · 교체 없음은 보통 마르코프와 같음.
"""

import numpy as np

import _4_season_run as RS
import _4_season_sim as SS

NO, IBB, OVER = SS.NO, SS.IBB, SS.OVER
RI = 25          # 한 이닝 최대 득점
MAX_PA = 18


class Exact:
    """한 경기(같은 선수들) — 전이 갈래를 (타자, 상태, 주자들) 로 저장해 타순이 바뀌어도 다시 씀."""
    def __init__(self, SEA, vec, RR, X):
        self.T, self.q = SEA.T, SEA.q
        self.vec = vec                                   # {코드: 결과 13 확률}
        self.R, self.L = RR
        self.X = X
        self._pa = {}
        self._st = {}

    # ---- 주자 · 타자 능력
    def _p(self, c, it):
        return self.R.get(c, {}).get(it, self.L.get(it, 0.0))

    def _steal(self, s, occ):
        """타석 전 도루 갈래 [(확률, 상태, occ)] — `RunSim._steal` 과 같은 규칙."""
        k = (s, occ)
        out = self._st.get(k)
        if out is not None:
            return out
        on1, on2, on3 = RS._bits(s)
        o = s // 8
        out = []
        if on1 and not on2 and occ[0] is not None:
            c = occ[0]; t = self._p(c, "sb_try"); sf = self._p(c, "sb_safe")
            out.append((1 - t, s, occ))
            out.append((t * sf, o * 8 + (s % 8 - 1) + 2, (None, c, occ[2])))
            o2 = o + 1
            out.append((t * (1 - sf), OVER if o2 == 3 else o2 * 8 + (s % 8 - 1), (None, occ[1], occ[2])))
        elif on2 and not on3 and occ[1] is not None:
            c = occ[1]; t = self._p(c, "sb2_try"); sf = self._p(c, "sb2_safe")
            out.append((1 - t, s, occ))
            out.append((t * sf, o * 8 + (s % 8 - 2) + 4, (occ[0], None, occ[1])))
            o2 = o + 1
            out.append((t * (1 - sf), OVER if o2 == 3 else o2 * 8 + (s % 8 - 2), (occ[0], None, occ[2])))
        else:
            out.append((1.0, s, occ))
        out = [x for x in out if x[0] > 0]
        self._st[k] = out
        return out

    def _ibb(self, s, b):
        qs = self.q[s]
        X = self.X
        if not qs or X is None or not X["ibb_L"]:
            return qs
        L = X["ibb_L"]
        o = RS._odds(qs) * RS._odds(X["ibb"].get(b, L)) / RS._odds(L)
        return o / (1 + o)

    def _branches(self, oc, s, occ, b):
        """전이 갈래 [(확률, 다음 상태, 득점, 득점한 사람 수 아님 — occ)] — `RunSim._trans` 와 같은 승산 보정."""
        tc, tr = self.T[oc][s]
        pr = np.diff(np.r_[0.0, np.asarray(tc, float)])
        name = SS.ALL[oc] if oc < len(SS.ALL) else "IBB"
        it = RS.item_of_x(name, s) if oc < len(SS.ALL) else None
        who = None if it is None else (b if it[1] == 0 else occ[it[1] - 1])
        if it is not None and who is not None and len(tr) > 1:
            item = it[0]
            adv = np.array([RS.is_adv_x(item, s, ns, r) for ns, r in tr])
            pA = float(pr[adv].sum())
            if item == "gidp":
                pi, Li = (self.X["gidp"].get(who, self.X["gidp_L"]), self.X["gidp_L"]) if self.X else (pA, pA)
            else:
                pi, Li = self._p(who, item), self.L.get(item, pA)
            if 0 < pA < 1 and 0 < Li < 1:
                oA = RS._odds(pA) * RS._odds(pi) / RS._odds(Li)
                qA = oA / (1 + oA)
                pr = np.where(adv, pr * qA / pA, pr * (1 - qA) / (1 - pA))
        out = []
        for p, (ns, r) in zip(pr, tr):
            if p <= 0:
                continue
            nocc, _ = RS.move(list(occ), s, ns, r, name, b)
            out.append((float(p), int(ns), int(r), tuple(nocc)))
        return out

    def _pa_out(self, b, s, occ):
        """타자 b, 상태 (s, occ) 에서 한 타석(도루 포함) 뒤 [(확률, 상태, 득점, occ)] — 저장해 다시 씀."""
        k = (b, s, occ)
        out = self._pa.get(k)
        if out is not None:
            return out
        acc = {}
        v = self.vec[b]
        for ps, s1, occ1 in self._steal(s, occ):
            if s1 == OVER:
                key = (OVER, 0, (None, None, None))
                acc[key] = acc.get(key, 0.0) + ps
                continue
            qi = self._ibb(s1, b)
            items = [(IBB, qi)] if qi else []
            items += [(oc, (1 - qi) * v[oc]) for oc in range(NO) if v[oc] > 0]
            for oc, po in items:
                for pb, ns, r, nocc in self._branches(oc, s1, occ1, b):
                    key = (ns, r, (None, None, None) if ns == OVER else nocc)
                    acc[key] = acc.get(key, 0.0) + ps * po * pb
        out = [(p, ns, r, o) for (ns, r, o), p in acc.items()]
        self._pa[k] = out
        return out

    # ---- 이닝 · 경기
    def inning(self, order, lead):
        """선두 lead(0 ~ 8) — 반환 (다음 선두 9, 득점 RI+1) 확률표."""
        res = np.zeros((9, RI + 1))
        cur = {(0, (None, None, None)): np.eye(1, RI + 1, 0).ravel()}
        for k in range(MAX_PA):
            b = order[(lead + k) % 9]
            nxt = {}
            for (s, occ), dist in cur.items():
                for p, ns, r, nocc in self._pa_out(b, s, occ):
                    add = np.zeros(RI + 1)
                    if r:
                        add[r:] = dist[:RI + 1 - r] * p
                    else:
                        add = dist * p
                    if ns == OVER:
                        res[(lead + k + 1) % 9] += add
                    else:
                        key = (ns, nocc)
                        if key in nxt:
                            nxt[key] += add
                        else:
                            nxt[key] = add
            cur = nxt
            if not cur:
                break
        return res

    def game_dist(self, order, innings=9, max_runs=40):
        inn = [self.inning(order, i) for i in range(9)]
        game = np.zeros((9, max_runs + 1)); game[0, 0] = 1.0
        for _ in range(innings):
            ng = np.zeros_like(game)
            for i in range(9):
                if game[i].sum() == 0:
                    continue
                for j in range(9):
                    ng[j] += np.convolve(game[i], inn[i][j])[:max_runs + 1]
            game = ng
        d = game.sum(0)
        return d / d.sum()

    def expected(self, order):
        d = self.game_dist(order)
        return float((np.arange(len(d)) * d).sum()), d

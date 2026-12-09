"""
엔진 기준 득점 — 엔진이 다루지 않는 일을 실제 기록에서 지운 득점 (2026-10-16 사용자: '변수를 제거한 본 득점으로 비교')
====================================================================================================================
3번 엔진은 타석 결과 · 진루(주자 개인 능력) · 타석 전 도루만 굴리고, 실책은 아웃, 폭투 · 포일 · 보크 · 견제사 등은 없음.
그래서 채점 기준도 실제 경기에서 그런 일을 지운 득점이어야 공정합니다.

| 사건 | 처리 |
|---|---|
| 실책 출루 · 실책으로 추가 진루 · 실책 끼인 도루 | 지움 — 실책 출루는 아웃, 실책 진루는 없던 일 |
| 폭투 · 포일 · 보크(낫아웃 폭투 · 포일 출루 = 삼진 아웃) | 지움 — 그 진루 · 득점은 없던 일 |
| 견제사 · 그 밖의 타석 밖 아웃 | 되돌림 — 그 아웃이 없었다고 보고 이닝을 이어 감 ('도루실패아웃 (투수 견제…)' 는 도루실패라 그대로, 11-08) |
| 도루 · 도루 실패, 안타 때 추가 진루하다 생긴 주루사 | 그대로(엔진에 있음, 사용자 10-16) |
| 타격방해(11-25) | 지움 — 공식 기록상 포수 실책. 그 타석은 없던 일(주자 · 아웃 그대로)로 보고 그 타석부터 엔진 확률로 이어 감 |
| 파울 플라이 포구 실책(11-25) | 실책 — 그 타석은 파울 플라이 아웃(내야수 · 포수 = 내야 뜬공, 외야수 = 외야 뜬공) |
| '포구 실패' 가 붙은 안타(11-25) | 기록되지 않은 실책(공을 못 잡음)으로 봄 — 그 타석은 아웃(외야수 포구 실패 = 외야 뜬공, 그 밖 = 땅볼) |
| '실책성 송구' 가 붙은 안타(11-25) | 안타는 그대로(송구가 좋았어도 안타) — 송구 실책으로 더 간 진루만 지움: 타자 1루, 주자는 밀려서 가는 진루만 |
| 안내문(경고 · 비디오 판독 · 항의 등, other_events 종류 7) | 사건으로 안 봄(11-25 — '보크 판정 항의' 같은 글자에 안 걸리게) |

기준(사용자 11-25): 엔진 예상과 같은 세상 — 엔진에 없는 사건은 지우고 있는 사건은 둠. 야수 맞고 안타 · 야수선택 · 송구 사이 진루는 실책이 아님(그대로).

투수별 '실책 뺀 실점'(11-25, `pit_out` · `season_base_runs(pit_rows=…)`) — 위 득점을 내보낸 투수에게 나눔. 책임 주자 = 공식 9.16
(엔진 `_4_season_run._half_run` 의 RESP_RUNNER 와 같은 규칙: 주자가 득점하면 그 주자를 내보낸 투수, 땅볼로 앞 투수의 주자가 잡히고
타자가 살면 타자가 그 책임을 이어받음). 엔진 확률로 이어 간 몫도 같은 규칙 — 남은 주자는 내보낸 투수, 그 뒤 타자는 그 반이닝 마지막 투수.
누가 들어왔는지는 앞선 주자부터(`_4_season_run.move` 와 같음). 팀 합은 팀의 실책 뺀 득점과 같음.

반이닝마다 다시 굴림
  1. 실제 타석을 순서대로. 상황이 실제와 같고 그 타석에 지울 사건이 없으면 실제 진루 · 득점 그대로.
  2. 지울 사건이 있는 타석부터는(또는 상황이 갈라진 뒤에는) 실제 타석 결과를 **엔진과 같은 진루 확률**(리그 전이 × 그 주자 ·
     타자 개인 승산비 — `_4_lineup_exact`)로 펼쳐 상황 분포 · 기대 득점을 이어 감(사용자 10-16).
  3. 실제 반이닝이 끝났는데 되돌린 기준으로는 아웃이 남은 몫 → 다음 타자부터 엔진과 같은 규칙(그 타자 기록 벡터, 도루 · 고의4구
     포함)으로 이닝이 끝날 때까지의 기대 득점을 더함. 되돌린 기준으로 먼저 3아웃이 된 몫은 그 뒤 실제 타석을 셈하지 않음.
결과는 기대값(소수) — 상황이 한 번도 갈라지지 않은 반이닝은 실제 득점과 같음.

직접 수정(11-14 사용자 — `판정표/직접수정`, 타석표 '직접' 칸): 그 타석은 엔진 확률로 펼치지 않고 사용자가 정한 끝 상황
(타석표 s1a · runs_a · outs_made_a)을 그대로 씀 — 그 타석부터 상황이 갈라진 것으로 보고 뒤 타석은 위 2 · 3단계대로.
주자가 누구인지는 앞선 주자부터 차례로(득점 수만큼 앞 주자가 홈인, 남은 주자를 끝 주자 칸의 앞 베이스부터, 모자라면 타자가 빠짐).

통계적으로 짚을 점
  - 2 · 3단계는 엔진 확률을 쓰므로 그 부분은 엔진에 유리한 기준(실제 운이 아니라 기대값). 지우는 사건이 적어 영향은 작음.
  - 주자 신원은 원본의 주자 타순 칸 → 그때 그 칸 타자(대주자는 못 구분 — 그 칸 타자로 봄).
  - 끝내기 · 콜드 등으로 실제 경기가 끝난 반이닝에도 3단계를 그대로 적용(드묾).
"""

import re
from collections import defaultdict

import numpy as np
import pandas as pd

import _4_lineup_exact as LX
import _4_season_sim as SS

# 견제는 '견제사'만(11-08) — '도루실패아웃 (투수 견제->…)' 은 공식 기록 · 엔진(`_1_outcomes.steal_result`) 모두 도루실패라 그대로 둠
#   (예전 '견제' 는 이 도루실패까지 지워 엔진엔 있는 아웃을 기준에서 뺐음 — 2026 16타석).
DIRTY = ("실책", "폭투", "포일", "보크", "견제사", "주루방해", "타격방해")
TEXT_COLS = ("pa_result", "runner_moves", "runner_events", "runner_moves_pre", "runner_events_pre", "other_events")
OVER = SS.OVER
ERR_HIT = ("포구 실패", "실책성")          # 11-25 사용자 — 안타로 기록됐지만 실책이 낀 문구(타석 결과 글, 2022 ~ 26 정규시즌 포구 실패 4건 · 실책성 송구 1건)
FORCED = "IBB"                            # '밀려서 가는 진루만' 을 엔진 전이로 — 고의4구와 같은 주자 이동(타자 1루, 막힌 주자만 한 칸)
FOUL_ERR = "파울 플라이 포구 실책"         # other_events 종류 44 — 그 타석은 파울 플라이 아웃으로(11-25)
NOTE_TYPE = "7|"                           # other_events 종류 7 = 안내문(피치클락 경고 · 비디오 판독 · 항의 · MVP …) — 사건 글자 찾기에서 뺌(11-25)
_OUTFIELD = re.compile(r"(좌익수|중견수|우익수)")
_OVER_K = (OVER, (None, None, None), (None, None, None))


def _no_notes(s):
    """other_events 글('종류|글' 을 ' | ' 로 이은 것)에서 안내문(종류 7)을 뺀 것."""
    return " | ".join(x for x in str(s).split(" | ") if not x.startswith(NOTE_TYPE))


def _foul_err(s):
    """파울 플라이 포구 실책이 있는 타석 → 그 타석의 결과 칸('FOi' 내야 뜬공 · 'FO' 외야 뜬공), 없으면 ''."""
    for x in s.split(" | "):
        if FOUL_ERR in x:
            return "FO" if _OUTFIELD.search(x) else "FOi"
    return ""


def _err_hit(s):
    """타석 결과 글이 '포구 실패' · '실책성' 이 붙은 안타 → 실책이 없었다면 엔진에 넣을 결과 칸, 아니면 ''.
    '포구 실패'(공을 못 잡음) = 아웃('FO' 외야수 · 'GO' 그 밖). '실책성'(송구) = 안타 그대로, 주자는 밀려서 가는 진루만(FORCED)."""
    if not any(k in s for k in ERR_HIT) or not ("안타" in s or "루타" in s):
        return ""
    if "포구 실패" in s:
        return "FO" if re.search(r"(좌익수|중견수|우익수)\s*포구 실패", s) else "GO"
    return FORCED


def pa_info(raw):
    """투구 단위 원본 → 타석마다 (game_id, pa_no) 시작 주자 타순 칸 · 지울 사건 여부 · 낫아웃 폭투/포일 여부
    · 타격방해(bool) · 파울실책('' / 'FOi' / 'FO') · 실책안타('' / 'GO' / 'FO' / 'IBB') — 뒤 세 칸은 11-25, 쓰는 법은 `pa_outcome`."""
    r = raw.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    tx = r[[c for c in TEXT_COLS if c in r]].fillna("").astype(str)
    if "other_events" in tx:
        tx = tx.assign(other_events=tx["other_events"].map(_no_notes))          # 11-25 — 안내문은 사건으로 안 봄
    r = r.assign(_t=tx.agg(" ".join, axis=1), _o=tx["other_events"] if "other_events" in tx else "",
                 _p=tx["pa_result"] if "pa_result" in tx else "")
    g = r.groupby(["game_id", "pa_no"], sort=False)
    first = g[["on_1b", "on_2b", "on_3b"]].first()
    t = g["_t"].agg(" ".join)
    eh = g["_p"].agg(" ".join).map(_err_hit)
    out = first.assign(지울=t.map(lambda s: any(k in s for k in DIRTY)) | (eh != ""),
                       낫아웃실책=t.map(lambda s: ("낫아웃" in s or "낫 아웃" in s) and ("폭투" in s or "포일" in s)),
                       타격방해=t.map(lambda s: "타격방해" in s),                 # 11-25 — 그 타석부터 지움(포수 실책)
                       파울실책=g["_o"].agg(" | ".join).map(_foul_err),             # 11-25 — '' · 'FOi' · 'FO'
                       실책안타=eh)                                              # 11-25 — '' · 'GO' · 'FO' · 'IBB'(실책성 송구 — 밀려 가는 진루만)
    return out.reset_index()


class BaseRuns(LX.Exact):
    """`_4_lineup_exact.Exact` 의 전이(개인 승산 보정)를 그대로 써서 반이닝을 다시 굴림."""

    def _apply(self, dist, oc, b):
        """상황 분포 {(s, occ): (확률, 기대득점 누적)} 에 타석 결과 oc(타자 b)를 엔진 전이로."""
        nd = {}
        for (s, occ), (p, er) in dist.items():
            if s == OVER:
                k = (OVER, (None, None, None)); q, e = nd.get(k, (0.0, 0.0)); nd[k] = (q + p, e + er); continue
            for pb, ns, r, nocc in self._branches(oc, s, occ, b):
                k = (ns, (None, None, None) if ns == OVER else nocc)
                q, e = nd.get(k, (0.0, 0.0))
                nd[k] = (q + p * pb, e + er * pb + p * pb * r)   # 누적 득점도 갈래 비율로 나눔
        return nd

    def _apply_pit(self, pd_, oc, b, pcur):
        """`_apply` 의 투수별 판 — 칸 (상황, 주자, 책임 투수들) → (확률, {투수: 기대 실점}). 같은 갈래 · 같은 확률."""
        name = SS.ALL[oc] if oc < len(SS.ALL) else "IBB"
        nd = {}
        for (s, occ, rp), (p, ev) in pd_.items():
            if s == OVER:
                _padd(nd, _OVER_K, p, ev); continue
            rmap = {c: q for c, q in zip(occ, rp) if c is not None}
            ppl = _people(s, occ, b)
            for pb, ns, r, nocc in self._branches(oc, s, occ, b):
                scored = ppl[:r]
                _padd(nd, _resp_key(ns, nocc, occ, scored, b, rmap, pcur, name), p * pb, ev, pb, _charge(scored, b, rmap, pcur))
        return nd

    def _rest_pit(self, s, occ, rp, order, start, pcur):
        """`_rest` 의 투수별 판 — 남은 주자는 내보낸 투수, 그 뒤 타자는 pcur(그 반이닝 마지막 투수). 반환 {투수: 기대 실점}, 합 = `_rest`."""
        cur = {(s, occ, rp): 1.0}
        out = {}
        for k in range(LX.MAX_PA):
            b = order[(start + k) % 9]
            if b not in self.vec:
                continue
            v = self.vec[b]
            nxt = {}
            for (s0, o0, r0), p in cur.items():
                rmap = {c: q for c, q in zip(o0, r0) if c is not None}
                for ps, s1, o1 in self._steal(s0, o0):
                    if s1 == OVER:
                        continue
                    qi = self._ibb(s1, b)
                    items = [(LX.IBB, qi)] if qi else []
                    items += [(oc, (1 - qi) * v[oc]) for oc in range(LX.NO) if v[oc] > 0]
                    ppl = _people(s1, o1, b)
                    for oc, po in items:
                        name = SS.ALL[oc] if oc < len(SS.ALL) else "IBB"
                        for pb, ns, r, nocc in self._branches(oc, s1, o1, b):
                            w = p * ps * po * pb
                            scored = ppl[:r]
                            for q, n_ in _charge(scored, b, rmap, pcur).items():
                                out[q] = out.get(q, 0.0) + w * n_
                            if ns != OVER:
                                key = _resp_key(ns, nocc, o1, scored, b, rmap, pcur, name)
                                nxt[key] = nxt.get(key, 0.0) + w
            cur = nxt
            if not cur:
                break
        return out

    def _rest(self, s, occ, order, start):
        """상황 (s, occ) 에서 order[start] 타자부터 이닝 끝까지 기대 득점(도루 · 고의4구 포함, 최대 18타석)."""
        cur = {(s, occ): 1.0}
        exp = 0.0
        for k in range(LX.MAX_PA):
            b = order[(start + k) % 9]
            if b not in self.vec:
                continue
            nxt = {}
            for (s0, o0), p in cur.items():
                for q, ns, r, no in self._pa_out(b, s0, o0):
                    exp += p * q * r
                    if ns != OVER:
                        nxt[(ns, no)] = nxt.get((ns, no), 0.0) + p * q
            cur = nxt
            if not cur:
                break
        return exp


def _people(s, occ, b):
    """홈에 들어오는 순서(앞선 주자부터) — `_4_season_run.move` 와 같은 줄: 3루 · 2루 · 1루 주자, 타자. 신원을 모르는 주자는 None."""
    return [occ[i] for i in (2, 1, 0) if (s % 8) & (1 << i)] + [b]


def _padd(nd, k, p, ev, scale=1.0, add=None):
    """투수별 분포 칸 더하기 — 값 (확률, {투수: 기대 실점 누적}). ev 는 scale 배로, add({투수: 점수})는 이 갈래 확률 p 배로."""
    q, e = nd.get(k, (0.0, None))
    e = {} if e is None else e
    for c, v in ev.items():
        e[c] = e.get(c, 0.0) + v * scale
    for c, v in (add or {}).items():
        e[c] = e.get(c, 0.0) + v * p
    nd[k] = (q + p, e)


def _pstart(s0, occ, resp, pcur):
    """갈라지는 순간의 투수별 분포 — 칸 (상황, 주자, 주자마다 책임 투수). 신원을 모르는 주자는 지금 투수 몫."""
    return {(int(s0), occ, tuple(None if c is None else resp.get(c, pcur) for c in occ)): (1.0, {})}


def _charge(scored, b, rmap, pcur):
    add = {}
    for c in scored:
        q = pcur if (c is None or c == b) else rmap.get(c, pcur)
        add[q] = add.get(q, 0.0) + 1.0
    return add


def _resp_key(ns, nocc, occ, scored, b, rmap, pcur, name):
    """새 칸 — 타자가 살았으면 지금 투수 책임. 단 땅볼로 앞 투수의 주자가 잡혔으면 그 책임을 이어받음(9.16(g) · 엔진과 같음)."""
    if ns == OVER:
        return _OVER_K
    who = pcur
    if name == "GO" and b in nocc:
        for c in occ:
            if c is not None and c not in nocc and c not in scored and rmap.get(c, pcur) != pcur:
                who = rmap[c]; break
    return (ns, nocc, tuple(None if c is None else (who if c == b else rmap.get(c, pcur)) for c in nocc))


def _matched_pit(pt, resp, n, s0, occ, b, pcur, occ_next, oci):
    """실제대로 간 타석 — 득점 n 을 책임 투수에게, 책임 표(resp {주자: 내보낸 투수})를 다음 타석 시작 주자(occ_next)에 맞춰 갱신."""
    scored = _people(s0, occ, b)[:n]
    for c in scored:
        pt[pcur if (c is None or c == b) else resp.get(c, pcur)] += 1.0
    if len(scored) < n:
        pt[pcur] += n - len(scored)
    if occ_next is None:
        return
    on = {c for c in occ_next if c is not None}
    if b in on:
        who = pcur
        if oci is not None and oci < len(SS.ALL) and SS.ALL[oci] == "GO":
            for c in occ:
                if c is not None and c not in on and c not in scored and resp.get(c, pcur) != pcur:
                    who = resp[c]; break
        resp[b] = who
    for c in [c for c in resp if c not in on]:
        del resp[c]


def _direct_pit(pd_, r, b, pcur):
    """`_direct` 의 투수별 판 — 득점한 주자(앞선 주자부터)의 책임 투수에게."""
    ao = int(r.outs_made_a) if r.outs_made_a == r.outs_made_a else 0
    ar = int(r.runs_a) if r.runs_a == r.runs_a else 0
    mask = 0 if (r.s1a != r.s1a or r.s1a == OVER) else int(r.s1a) % 8
    nd = {}
    for (s, occ, rp), (p, ev) in pd_.items():
        if s == OVER:
            _padd(nd, _OVER_K, p, ev); continue
        rmap = {c: q for c, q in zip(occ, rp) if c is not None}
        ppl = [c for c in (occ[2], occ[1], occ[0], b) if c is not None]
        scored, left = ppl[:ar], ppl[ar:]
        add = _charge(scored, b, rmap, pcur)
        if len(scored) < ar:
            add[pcur] = add.get(pcur, 0.0) + (ar - len(scored))
        nocc = [None, None, None]
        for base in (2, 1, 0):
            if mask & (1 << base) and left:
                nocc[base] = left.pop(0)
        no = s // 8 + ao
        if no >= 3:
            k = _OVER_K
        else:
            k = (no * 8 + sum(1 << i for i in range(3) if nocc[i] is not None), tuple(nocc),
                 tuple(None if c is None else (pcur if c == b else rmap.get(c, pcur)) for c in nocc))
        _padd(nd, k, p, ev, 1.0, add)
    return nd


def _direct(dist, r, b):
    """직접 수정 타석 — 상황 분포에 사용자가 정한 끝 상황(아웃 수 · 주자 칸 · 득점)을 그대로."""
    ao = int(r.outs_made_a) if r.outs_made_a == r.outs_made_a else 0
    ar = int(r.runs_a) if r.runs_a == r.runs_a else 0
    mask = 0 if (r.s1a != r.s1a or r.s1a == OVER) else int(r.s1a) % 8
    nd = {}
    for (s, occ), (p, er) in dist.items():
        if s == OVER:
            k = (OVER, (None, None, None)); q, e = nd.get(k, (0.0, 0.0)); nd[k] = (q + p, e + er); continue
        left = [c for c in (occ[2], occ[1], occ[0], b) if c is not None][ar:]      # 앞선 주자부터 — 득점한 주자를 뺌
        nocc = [None, None, None]
        for base in (2, 1, 0):
            if mask & (1 << base) and left:
                nocc[base] = left.pop(0)
        no = s // 8 + ao
        if no >= 3:
            k = (OVER, (None, None, None))
        else:
            k = (no * 8 + sum(1 << i for i in range(3) if nocc[i] is not None), tuple(nocc))
        q, e = nd.get(k, (0.0, 0.0))
        nd[k] = (q + p, e + er + p * ar)
    return nd


def pa_outcome(r):
    """그 타석을 엔진에 넣을 결과 — (결과 칸, 결과 번호(엔진 밖이면 None), 타격방해인가). `game_base_runs` · `_4_starter_window.base_parts` ·
    `_4_relief_matchup.half_cums` 가 같이 씀(11-25 — 세 곳의 규칙이 어긋나지 않게).
    낫아웃 폭투 · 포일 출루 = 삼진, 파울 플라이 포구 실책 타석 = 파울 플라이 아웃, '포구 실패' 안타 = 아웃, '실책성 송구' 안타 = 밀려 가는 진루만,
    타격방해 = 그 타석은 없던 일(건너뛰되 그 타석부터 갈라짐 — NaN 은 False)."""
    oc = "K" if getattr(r, "낫아웃실책", False) else r.oc
    fix = getattr(r, "파울실책", "") or getattr(r, "실책안타", "")
    if isinstance(fix, str) and fix:
        oc = fix
    return oc, (_oc_index(oc) if isinstance(oc, str) else None), getattr(r, "타격방해", False) == True


def _oc_index(oc):
    if oc == "IBB":
        return SS.IBB
    return SS.IDX.get(oc)


def game_base_runs(SEA, pa_game, info, RR, X, vec, pit_out=None):
    """한 경기 — 팀(공격)마다 엔진 기준 득점. pa_game = 그 경기 3번 타석표 줄, info = `pa_info` 의 그 경기 줄.
    반환 {팀: (엔진 기준 득점, 실제 득점, 갈라진 반이닝 수)}.
    pit_out(dict)을 주면(11-25) {공격 팀: {상대 투수 코드: 실책 뺀 실점}} 을 채움 — 책임 주자 9.16, 합 = 그 팀의 엔진 기준 득점."""
    BR = BaseRuns(SEA, vec, RR, X)
    x = pa_game.merge(info, on=["game_id", "pa_no"], how="left").sort_values("pa_no")
    out = {}
    for team, tx in x.groupby("bat_team", sort=False):
        slot = {}
        total, actual, split = 0.0, 0, 0
        order = {}
        pt = defaultdict(float) if pit_out is not None else None
        for _, r in tx.drop_duplicates("bat_order", keep="first").iterrows():
            order[int(r.bat_order)] = int(r.batter_code)
        for (inn, half), h in tx.groupby(["inning", "half"], sort=False):
            h = h.sort_values("pa_no")
            dist = None                     # None = 실제와 같음(matched)
            runs_matched = 0.0
            last_order = None
            occs, resp, pdist, pcur = None, {}, None, None
            if pt is not None:              # 타석마다 시작 주자(실제) — 실제대로 간 타석에서 타자가 살았는지 · 누가 남았는지
                sl, occs = dict(slot), []
                for r in h.itertuples(index=False):
                    sl[int(r.bat_order)] = int(r.batter_code)
                    occs.append(tuple(sl.get(int(v)) if v and v == v and int(v) > 0 else None for v in (r.on_1b, r.on_2b, r.on_3b)))
            for i, r in enumerate(h.itertuples(index=False)):
                b = int(r.batter_code)
                slot[int(r.bat_order)] = b
                last_order = int(r.bat_order)
                actual += int(r.runs) if r.runs == r.runs else 0
                if pt is not None:
                    pcur = int(r.pitcher_code)
                oc, oci, ci = pa_outcome(r)                         # 11-25 — 파울 플라이 포구 실책 · '포구 실패' 안타 · 타격방해
                if bool(getattr(r, "직접", False)):                 # 11-14 직접 수정 — 사용자가 정한 끝 상황 그대로
                    if dist is None:
                        occ = tuple(slot.get(int(v)) if v and v == v and int(v) > 0 else None
                                    for v in (r.on_1b, r.on_2b, r.on_3b))
                        dist = {(int(r.s0), occ): (1.0, 0.0)}
                        split += 1
                        if pt is not None:
                            pdist = _pstart(r.s0, occ, resp, pcur)
                    dist = _direct(dist, r, b)
                    if pt is not None:
                        pdist = _direct_pit(pdist, r, b, pcur)
                    continue
                if dist is None:
                    occ = tuple(slot.get(int(v)) if v and v == v and int(v) > 0 else None
                                for v in (r.on_1b, r.on_2b, r.on_3b))
                    clean = (not bool(r.지울)) and r.s1 == r.s1 and bool(r.score_ok) and oc == r.oc     # 희생 시도 등 엔진 밖 결과도 깨끗하면 실제대로
                    if clean:
                        n = int(r.runs) if r.runs == r.runs else 0
                        runs_matched += n
                        if pt is not None:
                            _matched_pit(pt, resp, n, int(r.s0), occ, b, pcur, occs[i + 1] if i + 1 < len(occs) else None, oci)
                        continue
                    if oci is None and not ci:
                        if pt is not None:                          # 득점은 안 세고(팀 쪽과 같음) 책임 표만 다음 타석 주자에 맞춤
                            _matched_pit(pt, resp, 0, int(r.s0), occ, b, pcur, occs[i + 1] if i + 1 < len(occs) else None, None)
                        continue
                    dist = {(int(r.s0), occ): (1.0, 0.0)}
                    split += 1
                    if pt is not None:
                        pdist = _pstart(r.s0, occ, resp, pcur)
                if oci is None or ci:
                    continue
                dist = BR._apply(dist, oci, b)
                if pt is not None:
                    pdist = BR._apply_pit(pdist, oci, b, pcur)
            ht = runs_matched
            if dist is not None:
                lu = [order.get(k) for k in range(1, 10)]
                nxt = (last_order % 9) if last_order else 0          # 다음 타자 칸(0 = 1번)
                for (s, occ), (p, e) in dist.items():
                    ht += e
                    if s != OVER and p > 0 and all(c is not None for c in lu):
                        ht += p * BR._rest(s, occ, lu, nxt)
                if pt is not None:
                    for (s, occ, rp), (p, ev) in pdist.items():
                        for q, v_ in ev.items():
                            pt[q] += v_
                        if s != OVER and p > 0 and all(c is not None for c in lu):
                            for q, v_ in BR._rest_pit(s, occ, rp, lu, nxt, pcur).items():
                                pt[q] += p * v_
            total += ht
        out[team] = (total, actual, split)
        if pit_out is not None:
            if abs(sum(pt.values()) - total) > 1e-6:          # 투수 합 = 팀 합(같은 갈래 · 같은 확률) — 어긋나면 나눔이 틀린 것
                raise ValueError(f"투수별 실책 뺀 실점의 합({sum(pt.values()):.6f})이 팀 엔진 기준 득점({total:.6f})과 다릅니다: {team}")
            pit_out[team] = dict(pt)
    return out


def season_base_runs(SEA, raw, games, RR_of, X_of, log=None, pit_rows=None):
    """경기 목록(game_id · game_date)마다 엔진 기준 득점 표 — 팀(공격) 한 줄.
    pit_rows(list)를 주면(11-25) 투수마다 한 줄을 더함: game_id · 팀(수비) · code · 선발(그 팀 첫 투수) · 실책뺀실점(책임 주자 9.16)."""
    info = pa_info(raw[raw.game_id.isin(set(games.game_id))])
    rows = []
    for g in games.itertuples(index=False):
        S = SEA.state(g.game_date)
        vec = {c: v[0] for c, v in S["V"]["bat"].items()}
        pg = SEA.pa[SEA.pa.game_id == g.game_id]
        po = {} if pit_rows is not None else None
        res = game_base_runs(SEA, pg, info[info.game_id == g.game_id], RR_of(g.game_date), X_of(g.game_date, S), vec, pit_out=po)
        for tm, (br, act, sp) in res.items():
            rows.append({"game_id": g.game_id, "팀": tm, "엔진기준득점": round(br, 3), "타석표득점": act, "갈라진반이닝": sp})
        if pit_rows is not None:
            pgs = pg.sort_values("pa_no")
            for bt, d in po.items():
                f = pgs[pgs.bat_team == bt]
                ft, codes = f.field_team.iloc[0], [int(c) for c in dict.fromkeys(f.pitcher_code)]
                for c in codes:
                    pit_rows.append({"game_id": g.game_id, "팀": ft, "code": c, "선발": c == codes[0], "실책뺀실점": round(float(d.get(c, 0.0)), 3)})
                lost = sum(v for c, v in d.items() if c not in codes)
                if abs(lost) > 1e-9:
                    raise ValueError(f"투수별 실책 뺀 실점이 그 팀 투수 밖으로 새었습니다: {g.game_id} {ft} {lost:.3f}")
        if log:
            log(f"  {g.game_date} {g.game_id} " + " · ".join(f"{t} {v[0]:.2f}({v[1]})" for t, v in res.items()))
    return pd.DataFrame(rows)


# ---- 채점 (2026-10-16) ------------------------------------------------------------------------------------------
def _crps_real(cnt, y):
    """득점 횟수 분포(정수 칸) 와 실수 y 의 CRPS = ∫ (F(x) − 1{x ≥ y})² dx. y 가 정수면 `_4_er._crps_counts` 와 같음."""
    c = np.asarray(cnt, float); n = c.sum()
    if n <= 0:
        return np.nan
    F = np.cumsum(c) / n
    top = int(max(len(c), np.ceil(y) + 1)) + 1
    tot = 0.0
    for k in range(top):
        Fk = F[min(k, len(F) - 1)]
        lo, hi = k, k + 1                       # 이 칸에서 F 는 Fk 로 일정
        cut = min(max(y, lo), hi)               # [lo, cut) 는 지시함수 0, [cut, hi) 는 1
        tot += (cut - lo) * Fk ** 2 + (hi - cut) * (Fk - 1) ** 2
    return float(tot)


def _logp_real(cnt, y):
    """실수 y — 아래 · 위 정수의 로그확률을 거리 비율로 섞음(기대값 기준 근사, 아래 '통계적으로' 참고)."""
    c = np.asarray(cnt, float); n = c.sum()
    f = int(np.floor(y)); w = y - f
    lp = lambda k: float(np.log(max((c[k] if k < len(c) else 0.0) / n, 1e-3)))
    return lp(f) if w < 1e-9 else (1 - w) * lp(f) + w * lp(f + 1)


def rescore(df, base):
    """팀-경기 행(분포 '|' 문자열) + `season_base_runs` 표 → 엔진 기준 득점 · 실점과 그 기준 로그점수 · CRPS · 편향 열.
    통계적으로: 엔진 기준 득점은 갈라진 반이닝을 엔진 확률로 펼친 **기대값**(소수). CRPS 는 실수 y 에도 정의되어 그대로,
    로그점수는 정수에서만 정의되므로 위 · 아래 정수 섞음(근사 — 갈라진 반이닝이 경기당 1 ~ 2개라 차이 작음)."""
    b = base[["game_id", "팀", "엔진기준득점"]]
    d = df.merge(b, on=["game_id", "팀"], how="left")
    d = d.merge(b.rename(columns={"팀": "상대", "엔진기준득점": "엔진기준실점"}), on=["game_id", "상대"], how="left")
    lp, cr = [], []
    for s, y in zip(d["분포"], d["엔진기준득점"]):
        if pd.isna(y) or not isinstance(s, str):
            lp.append(np.nan); cr.append(np.nan); continue
        c = np.array([float(v) for v in s.split("|")])
        lp.append(_logp_real(c, float(y))); cr.append(_crps_real(c, float(y)))
    d["로그점수(기준)"] = lp; d["CRPS(기준)"] = cr
    d["편향(기준−예상)"] = d["엔진기준득점"] - d["예상득점"]
    return d


def as_base(d):
    """`rescore` 결과를 엔진 기준으로 바꿔 끼운 표 — `_4_ps_series` 시리즈 · 경기 표에 그대로(승패는 실제 경기 결과)."""
    x = d.copy()
    if "승패득점" not in x:
        x["승패득점"], x["승패실점"] = x["실제득점"], x["실제실점"]
    x["실제득점"], x["실제실점"] = x["엔진기준득점"], x["엔진기준실점"]
    x["로그점수"], x["CRPS"] = x["로그점수(기준)"], x["CRPS(기준)"]
    return x.dropna(subset=["실제득점"])

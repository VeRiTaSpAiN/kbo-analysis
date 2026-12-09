"""
LG 라인업 최적화 — 3번 노트북 `_3_season_sim` 9 · 10부 (2026-10-15 사용자 설계)
================================================================================
경기마다(그 경기 전날까지의 기록, 3번 노트북과 같은 선수 확률 · 좌우 · 홈 · 맞대결 · 리그 진루 전이) LG 라인업 네 가지의
**기대득점(마르코프 체인 정확 계산 — 시뮬레이션 잡음 없음)** 을 비교합니다.

  최적 라인업        후보(엔트리 LG 타자 중 기록 있는 선수) 중 수비 위치를 채우는 9명 + 9! 타순
  예상 라인업        위치마다 그때까지 최다 선발(개막 = 2025, 그 뒤 = 2026 그 경기 전까지) + 타순 자리마다 최다
  실제 라인업        그날 실제 선발 라인업 · 타순
  실제 9명 최적 타순 실제 9명은 그대로, 타순만 9! — '사람 고르기' 효과(최적 − 이것)와 '타순' 효과(이것 − 실제)를 나눔

사용자 결정(10-15)
  후보 = 엔트리 + 기록 있는 선수(3번 확정 타자 규칙의 '기록 없음'은 뺌 — 설정 BAT_NEW_START='집단'(10-22)이면 '기록 없음'을 없앰 — 올해 타석이 있거나 그날 경기에 나온 엔트리 타자 전원. 올해 0타석이고 그날도 안 나온 선수만 벡터가 없어 빠짐)
  수비 위치 = '주로 뛴 자리'(10-15 수정) — 3시즌(전전년도 ~ 올해 그 경기 전까지) 그 자리 선발 MIN_POS(5)경기 이상이면서
             그 선수 선발의 MIN_SHARE(10 %) 이상, **지명타자도 같은 기준**(예전 '지명타자는 누구나' 는 박해민 지명타자 같은
             안 나오는 배치를 만들어 사람 효과를 부풀렸음 — `_4_live.eligibility` 와 같은 규칙)
  매 경기 · 상대 = 그날 선발 + 그 팀 불펜(경기 전 예상과 같은 불펜 후보, 구원 빈도 가중)

방법 · 통계적으로 짚을 점
  - 타순끼리의 차이는 경기당 0.01 ~ 0.1점이라 몬테카를로로 고르면 잡음이 큰 타순이 뽑힘(승자의 저주) → 9! 은 정확 계산
    (`_3_engine.LineupEvaluator` 의 이닝 표 · 회전 계산을 그대로 쓰고, 전이 행렬만 3번의 리그 실측 전이 · 상태별 고의4구로 바꿈).
  - 9명 고르기: 위치를 채우는 조합마다 간단한 타순(출루 확률 순) 하나로 기대득점 → 상위 TOP_K 조합만 9! 전수.
    사람 효과(경기당 0.3 ~ 1점)가 타순 효과보다 훨씬 커서 거의 놓치지 않음 — 그래도 근사(상위 TOP_K 밖의 조합이 9! 뒤에
    더 좋을 가능성은 남음).
  - 타자 벡터 = 선발 타석 비율(전년도 리그, 약 0.57) × (그날 선발과의 맞대결) + 나머지 × (불펜 투수들과의 맞대결 가중 평균).
    이닝마다 선발 · 불펜을 나누지 않고 한 벡터로 섞은 근사(기대득점은 벡터에 대해 선형이 아니라 아주 작은 차이가 남음).
  - 9이닝 고정(끝내기 · 연장 · 홈 9회말 생략 없음), 수비 가치 없음, 대타 · 교체 없음.
  - 3번(10-16 개인화, `one_game_x`): 9! 은 보통 마르코프(타자 개인 값 — 개인 좌우 · 구장 · 병살 · 고의4구)로 거르고, 상위 타순을
    주자 신원까지 따라가는 정확 계산(`_4_lineup_exact`)으로 최종 결정. 개인화 없이 부르면(7번) 예전 그대로 — 리그 진루 전이.
  - 실제 라인업과의 비교는 **모델 안의 비교**입니다 — '최적이었으면 실제로 몇 점 더 났을까'는 관찰할 수 없음. 실제 득점은 채점용.
"""

import gzip
import re
import hashlib
import json
import os

import numpy as np
import pandas as pd

import _3_engine as EN
import _4_season_run as RS
import _4_season_sim as SS
import _4_ver as VER          # 12-05 사용자 답 4 — 설정 열쇠(`VER.cfg_key` — 감쇠에서 안 쓰는 값 뺌)

POS = {2: "포수", 3: "1루수", 4: "2루수", 5: "3루수", 6: "유격수", 7: "좌익수", 8: "중견수", 9: "우익수", 0: "지명타자"}
FIELD = [2, 3, 4, 5, 6, 7, 8, 9]
NO = SS.NO
OB = [SS.IDX[o] for o in ("BB", "HBP", "K1B", "1Bi", "1B", "2B", "3B", "HR", "4B")]


def code_hash():
    h = hashlib.md5(open(__file__, "rb").read())
    h.update(open(SS.__file__, "rb").read())
    h.update(open(RS.__file__, "rb").read())
    return h.hexdigest()[:12]


# ============================================================ 1. 선발 라인업 · 수비 위치(원본 기록)
POS_KO = {"투수": 1, "포수": 2, "1루수": 3, "2루수": 4, "3루수": 5, "유격수": 6, "좌익수": 7, "중견수": 8, "우익수": 9, "지명타자": 0}
START_POS_VER = "10-23 v1"     # 선발 수비 위치 = 경기 시작 때 위치(문자중계 교체 · 수비위치 변경으로 되돌림). 규칙을 고치면 올림


_CHG = re.compile(r"^(\S+) (.+?) : ")


def start_positions(inn, name2code=None):
    """한 경기 문자중계 → {선수 코드: 경기 시작 때 수비 위치}(10-23 사용자). 원본 라인업의 위치는 **경기가 끝났을 때** 위치라
    (예: 2026-05-06 구본혁 유격수 선발 → 7회 3루수로 변경 → 원본엔 3루수) 교체 · 수비위치 변경 기록에서 그 선수가 처음 나온
    때의 위치(그 전에는 옮긴 적이 없으니 = 시작 위치)를 씀. 처음 나온 때가 대타 · 대주자로 빠질 때('9번타자' · '1루주자')면
    옮긴 적 없이 빠진 것이라 여기 넣지 않음(원본 위치 그대로가 맞음).
    교체 기록에 선수 칸(shiftPlayer · outPlayer)이 없고 글만 있는 경우('유격수 오지환 : 1루수 이영빈 (으)로 교체')는 글에서
    '위치 이름 :' 을 읽고 name2code(그 경기 양 팀 라인업 이름 → 코드, 두 팀에 같은 이름이면 뺌)로 코드를 찾음."""
    ev = []
    for b in inn.values():
        if not isinstance(b, dict):
            continue
        for tr in b.get("textRelays") or []:
            for o in tr.get("textOptions") or []:
                pc = o.get("playerChange")
                if not pc:
                    continue
                got = False
                for who in ("shiftPlayer", "outPlayer"):
                    q = pc.get(who)
                    if q and q.get("playerId"):
                        ev.append((o.get("seqno") or 0, int(q["playerId"]), q.get("playerPos"))); got = True
                if not got and name2code:
                    m = _CHG.match(str(pc.get("liveText") or o.get("text") or ""))
                    if m and m.group(2).strip() in name2code:
                        ev.append((o.get("seqno") or 0, name2code[m.group(2).strip()], m.group(1)))
    out, seen = {}, set()
    for _, pid, pos in sorted(ev):
        if pid in seen:
            continue
        seen.add(pid)
        if pos in POS_KO:
            out[pid] = POS_KO[pos]
    return out


def raw_lineups(raw_dir, seasons):
    """원본(네이버) 기록의 선발 라인업 — 경기 · 팀 · 타순 · 선발 수비 위치(타순 자리마다 seqno 가장 작은 선수).
    위치는 **경기 시작 때 위치**(10-23 — `start_positions`; 예전엔 원본의 경기 끝 위치를 그대로 써서 2024 ~ 26 선발 2,366명이
    다른 자리로 들어가 있었음, 2026 LG 71명)."""
    rows = []
    for f in sorted(os.listdir(raw_dir)):
        if not f.endswith(".json.gz") or f[-12:-8] not in seasons:
            continue
        try:
            d = json.load(gzip.open(os.path.join(raw_dir, f), "rt", encoding="utf-8"))
        except Exception:
            continue
        gid, meta, inn = d.get("gameId", f[:-8]), d.get("meta") or {}, d.get("innings") or {}
        lu = None
        for k in sorted(inn, key=lambda x: int(x) if str(x).isdigit() else 99):
            if isinstance(inn[k], dict) and inn[k].get("homeLineup"):
                lu = inn[k]; break
        if lu is None:
            continue
        nm = {}
        for side in ("home", "away"):
            for x in (lu.get(f"{side}Lineup") or {}).get("batter") or []:
                if x.get("pcode") and x.get("name"):
                    nm.setdefault(str(x["name"]).strip(), set()).add(int(x["pcode"]))
        sp = start_positions(inn, {k: next(iter(v)) for k, v in nm.items() if len(v) == 1})
        for side, tc in (("home", meta.get("homeTeamCode")), ("away", meta.get("awayTeamCode"))):
            bat = (lu.get(f"{side}Lineup") or {}).get("batter") or []
            first = {}
            for x in bat:
                o = x.get("batOrder")
                if o is None:
                    continue
                if o not in first or (x.get("seqno") or 99) < (first[o].get("seqno") or 99):
                    first[o] = x
            for o, x in first.items():
                c = int(x["pcode"])
                rows.append({"game_id": gid, "날짜": gid[:8], "season": gid[-4:], "side": side, "팀코드": tc,
                             "code": c, "이름": x.get("name"), "타순": int(o), "pos": sp.get(c, int(x.get("pos") or 0))})
    return pd.DataFrame(rows)


def raw_stamp(raw_dir, seasons):
    fs = [f for f in os.listdir(raw_dir) if f.endswith(".json.gz") and f[-12:-8] in seasons]
    return (len(fs), sum(os.path.getsize(os.path.join(raw_dir, f)) for f in fs))


def eligibility(LU, date, codes, min_pos=5, min_share=0.10):
    """주로 뛴 자리 — LU(3시즌 원본 선발 라인업)에서 그 경기 전까지 그 자리 선발 ≥ min_pos 이면서 그 선수 선발의 min_share 이상.
    지명타자(0)도 같은 기준(10-15 사용자: 박해민은 2024 ~ 26 지명타자 선발 0). 예: 홍창기 중견수 15경기(선발의 3 %) → 안 됨."""
    d = str(date).replace("-", "")[:8]
    x = LU[(LU.날짜 < d) & LU.code.isin(codes) & LU.pos.isin(FIELD + [0])]
    c = x.groupby(["code", "pos"]).size()
    tot = x.groupby("code").size()
    el = {int(k): set() for k in codes}
    for (k, p), n in c.items():
        if n >= min_pos and n >= min_share * tot[k]:
            el[int(k)].add(int(p))
    return el


# ============================================================ 2. 마르코프 — 3번의 전이 · 고의4구로
MAXR = 4          # 한 타석 최대 득점(만루 홈런)


def markov_tables(SEA):
    """결과마다 상태 전이 (결과 14 = 13 + 고의4구, 24, 26) · 그 타석 기대득점 (14, 24) · 득점별 전이 (14, 24, 26, 5).
    열 24 = 3아웃, 25 = 타석 전 종료(안 씀)."""
    TT = np.zeros((NO + 1, 24, 26)); RR = np.zeros((NO + 1, 24)); TR = np.zeros((NO + 1, 24, 26, MAXR + 1))
    for oc in range(NO + 1):
        for s in range(24):
            c, tr = SEA.T[oc][s]
            pr = np.diff(np.r_[0.0, np.asarray(c, float)])
            for p, (ns, r) in zip(pr, tr):
                TT[oc, s, int(ns)] += p; RR[oc, s] += p * r; TR[oc, s, int(ns), min(int(r), MAXR)] += p
    return TT, RR, np.asarray(SEA.q, float), TR


def player_matrix(v, M):
    """선수 하나 — (전이 (24, 26), 기대득점 (24,), 득점별 전이 (24, 26, 5)). 고의4구는 상태별 비율로."""
    TT, RR, q, TR = M
    T = np.einsum("o,osj->sj", v, TT[:NO]); R = v @ RR[:NO]; W = np.einsum("o,osjr->sjr", v, TR[:NO])
    return (q[:, None] * TT[NO] + (1 - q)[:, None] * T, q * RR[NO] + (1 - q) * R,
            q[:, None, None] * TR[NO] + (1 - q)[:, None, None] * W)


class Evaluator(EN.LineupEvaluator):
    """`_3_engine.LineupEvaluator` 의 이닝 표 · 회전 계산을 그대로 — 행렬만 바깥에서 받음."""
    def __init__(self, mats, max_pa=18, innings=9):
        self.max_pa, self.innings = max_pa, innings
        self._idx = [(np.arange(9) + k) % 9 for k in range(9)]
        self.T = np.stack([m[0] for m in mats]); self.R = np.stack([m[1] for m in mats])


def run_dist(mats, innings=9, max_pa=18, max_runs=40):
    """그 타순(mats 순서)의 9이닝 **득점 분포 전체**를 정확히(마르코프) — 반환 확률 배열(0 ~ max_runs점).
    이닝마다 (선두 타자, 그 이닝 득점, 다음 이닝 선두) 를 구하고 9이닝을 이어 붙임. 시뮬레이션 잡음 없음."""
    W = [m[2] for m in mats]
    RI = 25                                              # 한 이닝 최대 득점(이보다 많은 확률은 버림 — 사실상 0)
    inn = np.zeros((9, 9, RI + 1))                       # [선두, 다음 선두, 이닝 득점]
    for i in range(9):
        vec = np.zeros((24, RI + 1)); vec[0, 0] = 1.0
        for k in range(max_pa):
            b = (i + k) % 9
            nv = np.zeros((26, RI + 1))
            for r in range(MAXR + 1):
                x = np.einsum("sa,sj->ja", vec, W[b][:, :, r])
                if r:
                    nv[:, r:] += x[:, :RI + 1 - r]
                else:
                    nv += x
            inn[i, (b + 1) % 9] += nv[24]
            vec = nv[:24]
    game = np.zeros((9, max_runs + 1)); game[0, 0] = 1.0
    for _ in range(innings):
        ng = np.zeros_like(game)
        for i in range(9):
            if game[i].sum() == 0:
                continue
            for j in range(9):
                ng[j] += np.convolve(game[i], inn[i, j])[:max_runs + 1]
        game = ng
    d = game.sum(axis=0)
    return d / d.sum()


def dist_stats(d):
    """득점 분포 → 평균 · 중앙값 · 최빈값 · 80 % 구간 · 무득점 확률."""
    c = np.cumsum(d); k = np.arange(len(d))
    return {"평균": float((k * d).sum()), "중앙값": int(np.searchsorted(c, 0.5)), "최빈값": int(np.argmax(d)),
            "10%": int(np.searchsorted(c, 0.1)), "90%": int(np.searchsorted(c, 0.9)), "무득점": float(d[0])}


def best_order(mats):
    """9! 전수 — (최적 순서(인덱스), 기대득점)."""
    ev = Evaluator(mats)
    lus, vals = EN.evaluate_all(ev)
    i = int(np.argmax(vals))
    return [int(x) for x in lus[i]], float(vals[i])


def runs_of(mats, order=None):
    ev = Evaluator([mats[i] for i in (order or range(9))])
    return float(ev.expected_runs(list(range(9))))


# ============================================================ 3. 타자 벡터 — 그날 선발 + 불펜
def _need_side(SEA, V, codes):
    """멈춤 장치(11-27 사용자) — 스위치히터("S")가 있는데 날짜 재료에 'side' 칸(선 쪽 고정 표, `Season.state` 가 넣음) 자체가 없으면 멈춤.
    칸이 없으면 `SS.side_of` · `side_fixed` 가 조용히 '고정 없음'으로 넘어가 고정 기간이 빠짐. 칸은 있는데 비어 있으면(그 날짜에 고정된 선수 없음) 정상."""
    if "side" not in V:
        sw = [b for b in codes if SS.hands_of(SEA, V)[0].get(b) == "S"]
        if sw:
            raise ValueError(f"날짜 재료 S['V'] 에 'side' 칸이 없습니다(스위치히터 {sw[:5]}) — `SEA.state(날짜)` 로 만든 재료를 넘겨야 선 쪽 고정 표를 봅니다")


def _pen_w(S, pen, team_fld, pen_w, bh, b=None):
    """불펜 섞기 무게 — pen_w(10-18, `_4_pen_pick.pen_weights`: 타자 손별 {"L": 무게, "R": 무게})가 있으면 그 타자 손 것, 없으면 예전(구원 등판 수 비율).
    스위치히터(bh "S", 11-27 사용자 — 엔진의 불펜 고르기와 같게): 그 날짜에 선 쪽이 고정돼 있으면(`SS.side_fixed`) 고정된 쪽 무게, 아니면 좌타 몫 `SS.SWITCH_L`(0.72)로 섞음. b = 타자 코드."""
    if pen_w is not None:
        if bh in pen_w:
            return pen_w[bh]
        if bh == "S":
            if b is None:
                raise ValueError("_pen_w — 스위치히터는 타자 코드 b 를 넘겨야 합니다(선 쪽 고정 표를 그 선수로 찾음)")
            fx = SS.side_fixed(S["V"], b)
            if fx is not None:
                return pen_w[fx]
            return SS.SWITCH_L * pen_w["L"] + (1 - SS.SWITCH_L) * pen_w["R"]
        return (pen_w["L"] + pen_w["R"]) / 2
    fr = S["freq"]
    w = np.array([float(fr.get((team_fld, p), 0)) for p in pen])
    return w / w.sum() if w.sum() > 0 else (np.ones(len(pen)) / len(pen) if pen else w)


def batter_vectors(SEA, S, codes, starter, pen, home_bat, s_share, team_fld, pen_w=None):
    L = S["V"]["league"]; V = S["V"]
    homef = SEA.E["home"][home_bat]
    _need_side(SEA, V, codes)

    def mv(b, p):
        bv = V["bat"].get(b, (L,))[0]; pv = V["pit"].get(p, (L,))[0]
        bh, ph = SS.side_of(*SS.hands_of(SEA, V), V, b, p)          # 11-27 — 스위치히터: 선 쪽 고정 표 → 투수 반대쪽(엔진 `SS.bat_side` · `_4_league.starter_vectors` 와 같은 규칙)
        return SS.matchup(bv, pv, L, SEA.E["plat"].get((bh, ph), np.ones(NO)), homef, S["H"].get((b, p)), SEA.cfg["K_H2H"])
    out = {}
    for b in codes:
        w = _pen_w(S, pen, team_fld, pen_w, SS.hands_of(SEA, V)[0].get(b, "R"), b)      # 12-01 — 그 날짜 전 손 표
        vs = mv(b, starter) if starter else L
        vp = sum(wi * mv(b, p) for wi, p in zip(w, pen)) if len(pen) else L
        v = s_share * vs + (1 - s_share) * vp
        out[b] = v / v.sum()
    return out


# ============================================================ 4. 조합 · 예상 라인업
def combos(cands, el, cap=20000):
    """수비 위치(8) + 지명타자 — 모두 '그 자리를 맡을 수 있는' 선수로 채운 9명 조합 {frozenset: {위치: 코드}}
    (같은 9명은 처음 찾은 배치 하나). 지명타자도 자격이 있어야 함(10-15)."""
    order = sorted(FIELD + [0], key=lambda p: sum(p in el[c] for c in cands))
    out = {}

    def bt(i, used, asg):
        if len(out) >= cap:
            return
        if i == len(order):
            out.setdefault(frozenset(used), dict(asg)); return
        for c in cands:
            if c not in used and order[i] in el[c]:
                bt(i + 1, used | {c}, {**asg, order[i]: c})
    bt(0, frozenset(), {})
    return out


def _greedy(counts, keys_a, keys_b):
    """(a, b) 쌍 표에서 큰 것부터 겹치지 않게 짝 — {a: b}."""
    pairs = sorted(((n, a, b) for (a, b), n in counts.items() if a in keys_a and b in keys_b), key=lambda t: -t[0])
    ua, ub, out = set(), set(), {}
    for n, a, b in pairs:
        if a not in ua and b not in ub:
            out[a] = b; ua.add(a); ub.add(b)
    return out


def expected_lineup(LU, date, team_code, cands, season, prior, vec):
    """예상 라인업 — 위치마다 최다 선발(그 경기 전 올해 기록, 없으면 전년도) · 타순 자리마다 최다. 반환 ([코드 9 타순], {위치: 코드})."""
    d = str(date).replace("-", "")[:8]
    x = LU[(LU.팀코드 == team_code) & (LU.날짜 < d) & LU.code.isin(cands)]
    cur = x[x.season == season]; pri = x[x.season == prior]
    asg = {}
    for base in (cur, pri):
        c = base.groupby(["pos", "code"]).size().to_dict()
        free_pos = [p for p in FIELD + [0] if p not in asg]
        used = set(asg.values())
        g = _greedy(c, set(free_pos), set(cands) - used)
        asg.update(g)
    left = [c for c in sorted(cands, key=lambda c: -vec[c][OB].sum()) if c not in asg.values()]
    for p in FIELD + [0]:
        if p not in asg and left:
            asg[p] = left.pop(0)
    nine = list(asg.values())
    slots = {}
    for base in (cur, pri):
        c = base.groupby(["code", "타순"]).size().to_dict()
        g = _greedy(c, set(nine) - set(slots), set(range(1, 10)) - set(slots.values()))
        slots.update(g)
    rest = [c for c in sorted(nine, key=lambda c: -vec[c][OB].sum()) if c not in slots]
    for o in range(1, 10):
        if o not in slots.values() and rest:
            slots[rest.pop(0)] = o
    order = [c for c, o in sorted(slots.items(), key=lambda t: t[1])]
    return order, asg


# ============================================================ 5. 경기 하나
TEAM_CODE = {"LG": "LG", "한화": "HH", "KIA": "HT", "두산": "OB", "롯데": "LT", "삼성": "SS", "SSG": "SK", "NC": "NC", "KT": "KT", "히어로즈": "WO"}


def one_game(SEA, row, entry, LU, M, top_k=3, min_pos=5, min_share=0.10):
    my = SEA.cfg["MY_TEAM"]; tc = TEAM_CODE.get(my, my)
    gid, date = row.game_id, row.game_date
    S = SEA.state(date)
    my_home = row.home_team == my
    opp = row.away_team if my_home else row.home_team
    side, note = SS.pregame_side(SEA, S, gid, opp, entry)          # 상대 — 선발 · 불펜 후보(경기 전 예상과 같음)
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean())
    act, _, _ = SS.actual_side(SEA.pa, gid, my)
    cands = [c for c in entry.get(my, {}).get("타자", []) if SS.has_rec(S, c, "b")]
    vec = batter_vectors(SEA, S, sorted(set(cands) | set(act)), side.starter, side.pen, my_home, s_share, opp)
    mats = {c: player_matrix(v, M) for c, v in vec.items()}
    el = eligibility(LU, date, cands, min_pos, min_share)
    out = {"game_id": gid, "날짜": date, "상대": opp, "홈": my_home, "상대선발": side.starter,
           "상대선발손": SS.hands_of(SEA, S["V"])[1].get(side.starter, "R"), "후보": len(cands), "메모": list(note)}
    a_runs, o_runs = (row.final_home_score, row.final_away_score) if my_home else (row.final_away_score, row.final_home_score)
    out["실제득점"] = int(a_runs)
    # 최적 — 조합 거르기 → 상위 top_k 9!
    C = combos(cands, el)
    out["조합수"] = len(C)
    if C:
        quick = []
        for key, asg in C.items():
            nine = sorted(key, key=lambda c: -vec[c][OB].sum())
            quick.append((runs_of([mats[c] for c in nine]), key))
        quick.sort(key=lambda t: -t[0])
        best, memo = None, {}
        for _, key in quick[:top_k]:
            nine = list(key)
            o, r = best_order([mats[c] for c in nine])
            memo[key] = ([nine[i] for i in o], r)
            if best is None or r > best[1]:
                best = ([nine[i] for i in o], r, C[key])
        out["최적"] = {"타순": best[0], "위치": {v: k for k, v in best[2].items()}, "기대득점": best[1]}
    else:
        out["최적"] = None; out["메모"].append("수비 위치를 채우는 조합 없음")
    # 예상
    if len(cands) >= 9:
        eo, easg = expected_lineup(LU, date, tc, cands, SEA.season, SEA.prior_season, vec)
        out["예상"] = {"타순": eo, "위치": {v: k for k, v in easg.items()}, "기대득점": runs_of([mats[c] for c in eo])}
    else:
        out["예상"] = None
    # 실제 · 실제 9명 최적
    alu = LU[(LU.game_id == gid) & (LU.팀코드 == tc)].set_index("code").pos.to_dict()
    out["실제"] = {"타순": act, "위치": {c: alu.get(c) for c in act}, "기대득점": runs_of([mats[c] for c in act])}
    hit = (locals().get("memo") or {}).get(frozenset(act))                 # 실제 9명이 위에서 이미 9! 을 돈 조합이면 그대로
    if hit:
        order9, r = hit
    else:
        o, r = best_order([mats[c] for c in act]); order9 = [act[i] for i in o]
    out["실제9최적"] = {"타순": order9, "위치": out["실제"]["위치"], "기대득점": r}
    for lab in ("최적", "예상", "실제", "실제9최적"):           # 고른 라인업마다 득점 분포 전체(평균으로 고르고, 중앙값 등은 보기만)
        if out.get(lab):
            out[lab]["분포"] = run_dist([mats[c] for c in out[lab]["타순"]])
    return out


def season_lineups(SEA, entry, LU, folder, upto=None, top_k=3, min_pos=5, min_share=0.10, log=print, RR_of=None, X_of=None):
    """RR_of(날짜) · X_of(날짜, S) 를 주면 개인화(`one_game_x` — 리그 평균 대신 개인 · 팀 · 구장 값, 주자 신원 정확 계산)."""
    """LG 경기마다 — 저장(코드 · 설정 · 엔트리 · 그 경기 전날까지 자료 · top_k · min_pos 가 같으면 저장한 결과)."""
    M = markov_tables(SEA)
    G = SEA.games if upto is None else SEA.games.head(upto)
    ch, cfg = code_hash(), VER.cfg_key(SEA.cfg)
    if X_of is not None:
        import _4_lineup_exact as LX
        import _4_season_ind as IND
        ch = SS.key(ch, open(LX.__file__, "rb").read(), open(IND.__file__, "rb").read(), "개인화", N_EXACT)
    ek = SS.key(sorted((t, tuple(v["투수"]), tuple(v["타자"])) for t, v in entry.items()))
    lk = SS.key(len(LU), int(LU.code.sum()), int(LU.pos.sum()))
    res, new = [], 0
    for i, row in enumerate(G.itertuples(index=False)):
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
        k = SS.key(ch, cfg, ek, lk, row.game_id, top_k, min_pos, min_share, fp)
        if X_of is None:
            fn = lambda: one_game(SEA, row, entry, LU, M, top_k, min_pos, min_share)
        else:
            fn = lambda: one_game_x(SEA, row, entry, LU, M, top_k, min_pos, min_share, RR_of(row.game_date),
                                    X_of(row.game_date, SEA.state(row.game_date)))
        out, hit = SS.cached(folder, f"라인업_{row.game_id}", k, fn)
        new += (not hit)
        res.append(out)
        if log and (i + 1) % 5 == 0:
            log(f"  {i + 1}/{len(G)}경기 (새로 계산 {new})")
    if log:
        log(f"{len(G)}경기 끝 — 새로 계산 {new} · 저장한 결과 {len(G) - new}")
    return res


# ============================================================ 6. 표
def lineup_table(g, names):
    """한 경기 — 네 라인업을 타순마다 나란히."""
    cols = {}
    for lab in ("최적", "예상", "실제", "실제9최적"):
        x = g.get(lab)
        if not x:
            continue
        cols[f"{lab} ({x['기대득점']:.3f})"] = [f"{names.get(c, c)}({POS.get(x['위치'].get(c), '?')})" for c in x["타순"]]
    return pd.DataFrame(cols, index=range(1, 10))


def dist_table(g):
    """한 경기 — 라인업마다 득점 분포 요약(평균 = 기대득점, 중앙값 · 최빈값 · 80 % 구간 · 무득점 확률)."""
    rows = []
    for lab in ("최적", "예상", "실제", "실제9최적"):
        x = g.get(lab)
        if x and "분포" in x:
            st = dist_stats(x["분포"])
            rows.append({"라인업": lab, "평균": round(st["평균"], 3), "중앙값": st["중앙값"], "최빈값": st["최빈값"],
                         "80% 구간": f"{st['10%']} ~ {st['90%']}", "무득점 %": round(st["무득점"] * 100, 2)})
    return pd.DataFrame(rows)


def season_dist_table(res):
    """144경기 — 라인업마다 시즌 득점: 경기 평균의 합 · **시즌 합계 분포**의 중앙값 · 80 % 구간 vs 경기 중앙값의 합(이건 쓰면 안 되는 값,
    비교용 — 중앙값은 더할 수 없음)."""
    rows = []
    for lab in ("최적", "예상", "실제", "실제9최적"):
        ds = [g[lab]["분포"] for g in res if g.get(lab) and "분포" in g[lab]]
        if not ds:
            continue
        tot = np.array([1.0])
        for d in ds:
            tot = np.convolve(tot, d)
        c = np.cumsum(tot)
        rows.append({"라인업": lab, "경기": len(ds), "평균의 합": round(sum(dist_stats(d)["평균"] for d in ds), 3),
                     "시즌 합계 중앙값": int(np.searchsorted(c, 0.5)),
                     "시즌 합계 80% 구간": f"{int(np.searchsorted(c, 0.1))} ~ {int(np.searchsorted(c, 0.9))}",
                     "경기 중앙값의 합(쓰면 안 됨)": sum(dist_stats(d)["중앙값"] for d in ds)})
    return pd.DataFrame(rows)


def season_table(res, names):
    rows = []
    for g in res:
        r = {"날짜": g["날짜"], "상대": g["상대"], "홈": "홈" if g["홈"] else "원정",
             "상대선발": f"{names.get(g['상대선발'], g['상대선발'])}({g['상대선발손']})", "후보": g["후보"], "조합": g.get("조합수", 0)}
        for lab in ("최적", "예상", "실제", "실제9최적"):
            r[lab] = round(g[lab]["기대득점"], 3) if g.get(lab) else np.nan
            r[lab + " 중앙값"] = dist_stats(g[lab]["분포"])["중앙값"] if g.get(lab) and "분포" in g[lab] else np.nan
        r["사람효과"] = r["최적"] - r["실제9최적"]
        r["타순효과"] = r["실제9최적"] - r["실제"]
        r["실제득점"] = g["실제득점"]
        r["최적라인업"] = " ".join(names.get(c, str(c)) for c in g["최적"]["타순"]) if g.get("최적") else ""
        r["메모"] = " · ".join(g["메모"])[:100]
        rows.append(r)
    return pd.DataFrame(rows)


def mc_compare(SEA, row, entry, g, n, seed=0, RR=None, X=None):
    """한 경기 — 네 라인업을 3번 시뮬레이터(불펜 반영)로 n번씩: 예상 득점 · 승률(같은 상대 · 같은 시드).
    RR(`RS.runner_rates`)을 주면 선수 개인 주루 · 도루 시뮬레이터(`RS.RunSim`, 10-15) — 3번 7부와 같은 엔진."""
    my = SEA.cfg["MY_TEAM"]
    S = SEA.state(row.game_date)
    a, _ = SS.pregame_side(SEA, S, row.game_id, row.away_team, entry)
    h, _ = SS.pregame_side(SEA, S, row.game_id, row.home_team, entry)
    rows = []
    for lab in ("최적", "예상", "실제", "실제9최적"):
        x = g.get(lab)
        if not x:
            continue
        side = h if row.home_team == my else a
        keep = side.lineup
        side.lineup = list(x["타순"])
        if RR is None:
            r = SS.run_game(SEA.sim(S, seed), a, h, "bullpen", n)
        else:
            r = RS.run_game(RS.make_sim(SEA, S, seed, RR, X, row.stadium if X is not None else None), a, h, "bullpen", n)
        side.lineup = keep
        s = SS.summary(r, row.home_team == my)
        rows.append({"라인업": lab, "마르코프 기대득점": round(x["기대득점"], 3), "시뮬 득점": round(s["예상득점"], 3),
                     "시뮬 득점 SE": round(float(np.std(r['home'] if row.home_team == my else r['away']) / np.sqrt(n)), 3),
                     "승%": round(s["승"] * 100, 2), "승 SE %p": round(s["승_SE"] * 100, 2)})
    return pd.DataFrame(rows)


# ============================================================ 8. 개인화(3번 — 10-16 사용자: 엔진에 리그 평균값을 쓰지 않음)
N_EXACT = 5        # 9명 조합마다 보통 마르코프 9! 상위 몇 개를 주자 신원 정확 계산(`_4_lineup_exact`)으로 다시 볼지


def batter_vectors_x(SEA, S, codes, starter, pen, home_bat, s_share, team_fld, X, stadium, pen_w=None):
    """`batter_vectors` 와 같고 — 좌우는 리그 배율 × 타자 · 투수 개인 좌우, 홈 배율 대신 구장 배율(`_4_season_ind`).
    pen_w(10-18) = 타자 손별 불펜 무게 — 없으면 예전(구원 등판 수 비율)."""
    L = S["V"]["league"]; V = S["V"]
    pk = X["park"].get(stadium, np.ones(NO))
    _need_side(SEA, V, codes)

    def mv(b, p):
        bv = V["bat"].get(b, (L,))[0]; pv = V["pit"].get(p, (L,))[0]
        bh, ph = SS.side_of(*SS.hands_of(SEA, V), V, b, p)          # 11-27 — 스위치히터: 선 쪽 고정 표 → 투수 반대쪽(`batter_vectors` 와 같음)
        pl = SEA.E["plat"].get((bh, ph), np.ones(NO)) * X["plat"].get(("b", b, ph), 1.0) * X["plat"].get(("p", p, bh), 1.0)
        return SS.matchup(bv, pv, L, pl, pk, S["H"].get((b, p)), SEA.cfg["K_H2H"])
    out = {}
    for b in codes:
        w = _pen_w(S, pen, team_fld, pen_w, SS.hands_of(SEA, V)[0].get(b, "R"), b)      # 12-01 — 그 날짜 전 손 표
        vs = mv(b, starter) if starter else L
        vp = sum(wi * mv(b, p) for wi, p in zip(w, pen)) if len(pen) else L
        v = s_share * vs + (1 - s_share) * vp
        out[b] = v / v.sum()
    return out


def player_matrix_x(v, M, SEA, b, X):
    """`player_matrix` + 그 타자의 병살(땅볼 · 1루 주자 · 2아웃 전 갈래 승산 보정) · 고의4구(상태 비율 × 타자 승산비)."""
    TT, RR, q, TR = M
    go = SS.IDX["GO"]
    TTg, RRg, TRg = TT[go].copy(), RR[go].copy(), TR[go].copy()
    pi, Li = X["gidp"].get(b, X["gidp_L"]), X["gidp_L"]
    if 0 < Li < 1:
        for s in range(24):
            if not (s % 8 & 1) or s // 8 >= 2:
                continue
            c, tr = SEA.T[go][s]
            pr = np.diff(np.r_[0.0, np.asarray(c, float)])
            adv = np.array([RS.is_adv_x("gidp", s, ns, r) for ns, r in tr])
            pA = float(pr[adv].sum())
            if not 0 < pA < 1:
                continue
            oA = RS._odds(pA) * RS._odds(pi) / RS._odds(Li); qA = oA / (1 + oA)
            pr = np.where(adv, pr * qA / pA, pr * (1 - qA) / (1 - pA))
            TTg[s] = 0; RRg[s] = 0; TRg[s] = 0
            for p, (ns, r) in zip(pr, tr):
                TTg[s, int(ns)] += p; RRg[s] += p * r; TRg[s, int(ns), min(int(r), MAXR)] += p
    TTb, RRb, TRb = TT.copy(), RR.copy(), TR.copy()
    TTb[go], RRb[go], TRb[go] = TTg, RRg, TRg
    qb = q.copy()
    if X["ibb_L"]:
        L = X["ibb_L"]; f = RS._odds(X["ibb"].get(b, L)) / RS._odds(L)
        for s in range(24):
            if qb[s] > 0:
                o = RS._odds(qb[s]) * f; qb[s] = o / (1 + o)
    return player_matrix(v, (TTb, RRb, qb, TRb))


def _top_orders(mats, n):
    """9! 전수(보통 마르코프) — 상위 n 개 타순(인덱스)."""
    ev = Evaluator(mats)
    lus, vals = EN.evaluate_all(ev)
    vals = np.asarray(vals)
    idx = np.argsort(-vals)[:n]
    return [[int(x) for x in lus[i]] for i in idx]


def one_game_x(SEA, row, entry, LU, M, top_k, min_pos, min_share, RR, X, pen_w_of=None):
    """`one_game` 의 개인화 판 — 9명 · 타순 후보는 보통 마르코프(타자 개인 값 전부), 최종 값 · 분포는 주자 신원 정확 계산.
    pen_w_of(side, S) 를 주면(10-18 `_4_pen_pick`) 상대 불펜 = 그날 명단 전원, 섞기 무게 = 타자 손별 확률 모형 몫."""
    import _4_lineup_exact as LX
    my = SEA.cfg["MY_TEAM"]; tc = TEAM_CODE.get(my, my)
    gid, date = row.game_id, row.game_date
    S = SEA.state(date)
    my_home = row.home_team == my
    opp = row.away_team if my_home else row.home_team
    side, note = SS.pregame_side(SEA, S, gid, opp, entry)
    pw = pen_w_of(side, S) if pen_w_of else None
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean())
    act, _, _ = SS.actual_side(SEA.pa, gid, my)
    cands = [c for c in entry.get(my, {}).get("타자", []) if SS.has_rec(S, c, "b")]
    allc = sorted(set(cands) | set(act))
    vec = batter_vectors_x(SEA, S, allc, side.starter, side.pen, my_home, s_share, opp, X, row.stadium, pen_w=pw)
    mats = {c: player_matrix_x(v, M, SEA, c, X) for c, v in vec.items()}
    EX = LX.Exact(SEA, vec, RR, X)
    el = eligibility(LU, date, cands, min_pos, min_share)
    out = {"game_id": gid, "날짜": date, "상대": opp, "홈": my_home, "상대선발": side.starter,
           "상대선발손": SS.hands_of(SEA, S["V"])[1].get(side.starter, "R"), "후보": len(cands), "메모": list(note), "개인화": True}
    a_runs, _ = (row.final_home_score, row.final_away_score) if my_home else (row.final_away_score, row.final_home_score)
    out["실제득점"] = int(a_runs)

    def exact_best(nine):
        best = None
        for o in _top_orders([mats[c] for c in nine], N_EXACT):
            lu = [nine[i] for i in o]
            r, d = EX.expected(lu)
            if best is None or r > best[1]:
                best = (lu, r, d)
        return best
    C = combos(cands, el)
    out["조합수"] = len(C)
    if C:
        quick = []
        for key, asg in C.items():
            nine = sorted(key, key=lambda c: -vec[c][OB].sum())
            quick.append((runs_of([mats[c] for c in nine]), key))
        quick.sort(key=lambda t: -t[0])
        best = None
        for _, key in quick[:top_k]:
            lu, r, d = exact_best(list(key))
            if best is None or r > best[1]:
                best = (lu, r, d, C[key])
        out["최적"] = {"타순": best[0], "위치": {v: k for k, v in best[3].items()}, "기대득점": best[1], "분포": best[2]}
    else:
        out["최적"] = None; out["메모"].append("수비 위치를 채우는 조합 없음")
    if len(cands) >= 9:
        eo, easg = expected_lineup(LU, date, tc, cands, SEA.season, SEA.prior_season, vec)
        r, d = EX.expected(eo)
        out["예상"] = {"타순": eo, "위치": {v: k for k, v in easg.items()}, "기대득점": r, "분포": d}
    else:
        out["예상"] = None
    alu = LU[(LU.game_id == gid) & (LU.팀코드 == tc)].set_index("code").pos.to_dict()
    r, d = EX.expected(act)
    out["실제"] = {"타순": act, "위치": {c: alu.get(c) for c in act}, "기대득점": r, "분포": d}
    lu, r9, d9 = exact_best(list(act))
    if r9 < r:                                              # 실제 타순이 상위 후보보다 나으면 실제 타순 그대로
        lu, r9, d9 = list(act), r, d
    out["실제9최적"] = {"타순": lu, "위치": out["실제"]["위치"], "기대득점": r9, "분포": d9}
    return out

"""
4번 16부 · 자책 판정(규칙 9.16 — 반이닝 다시 짜기) · 투수가 맞은 비자책 표 (12-03 넷째 답 — 사용자 물음 1 '권장대로')
==========================================================================================
득점 표(`_4_runs_allowed.run_table` 의 '표' — 원문에서 득점 하나 = 한 줄)의 득점마다 자책 · 비자책 · 모름을 가르고,
비자책 득점을 **득점 플레이**로 나눠 '투수가 맞은 비자책' 을 셈. 4번 16부 ⑩(감독 책임)의 자책 여부도 이 판정을 씀.

판정(득점 하나마다 — `judge_half`)
- 반이닝을 규칙 9.16 으로 다시 짬: `_3_타격/_3_error_adj.py`(2번 45부 실책 보정)의 `trace_half` · `errors_of` · `counterfactual` 을 그대로 부르고,
  `replay` 만 '누가 득점했는지' 를 돌려주게 옮겨 적음(`replay2` — 규칙은 같음). 마지막 공의 주자 줄에만 적힌 폭투 · 포일 · 도루 · 보크 · 견제 글은
  타자 결과 '전' 일로 옮김 — 12-04 사용자 결정 5 부터 2번 45부와 같은 함수 `_3_error_adj.pre_first`(원 모듈도 '전' 으로 옮기고 `replay` 도 그 득점을 남김).
- 순서: ① 그 투수 등판 뒤 득점 때까지 실책 · 포일 · 방해 없음 → 자책(9.16⒜) ② 득점 주자가 실책 · 방해 · 낫아웃 포일로 출루(9.16⒝) ·
  실책이 없었다면 아웃됐을 주자(9.16⒞) · 실책으로 나간 주자를 잡는 야수선택으로 출루한 주자(9.16⒝[주]) → 비자책
  ③ 아웃 기회 셋 뒤의 득점(9.16⒜[주1]) → 비자책 ④ 실책 도움 진루가 없고 다시 짜도 득점 → 자책, 홈런으로 득점 → 자책(9.16⒟[주1]),
  그 밖(기록원 판단이 필요한 곳) → 모름(근거 칸에 어느 쪽인지).
- 공식 수로 채우기(`official_fill`): 등판(경기 × 투수)마다 공식 리뷰의 실점 − 자책(= 공식 비자책)과 견줘, 모름이 모두 자책 · 모두 비자책으로
  정해지는 등판은 채움('공식 수 맞춤'). 남은 등판에서 '다시 짜면 득점 못 함' 인 모름 수가 남은 공식 비자책 수와 딱 같으면 그쪽대로(약함 —
  '공식 수 + 다시 짜기 쪽'). 자동 비자책이 공식보다 많거나 · 자동 비자책 + 모름이 공식보다 적은 등판은 '안 맞음'(표에서 못 가림으로 셈).

투수가 맞은 비자책 표(`unearned_table`) — 득점 플레이 기준(12-03 넷째 답: 실책으로 출루한 주자가 홈런에 득점 = 투수가 맞음)
- 투수: 홈런 · 안타 · 볼넷 · 사구 밀어내기 · 폭투 · 보크 / 아웃 타구: 희생플라이 · 땅볼 · 야수선택 · 번트 / 수비: 실책 · 포일 · 방해 플레이로 홈인 ·
  실책 출루 타석에서 홈인 / 그 밖: 도루(홈스틸 · 이중도루) 등 / 못 가림: 득점 플레이를 못 붙였거나 '안 맞음' 등판.
- 감독 책임 칸 = 그 비자책 득점 가운데 16부 ⑩ 감독 책임(`_4_runs_allowed.manager_blame`)에 걸린 것.
이 표의 '투수가 맞은 비자책++' 은 어디에도 없는 사용자 지표(정의 · 기회 · 계산 · 읽는 법은 4번 16부 셀 설명).
엔진(3 · 5 · 6 · 7 · 8번) 저장 열쇠에 들어가지 않음 — 4번 16부만 다시 계산.
"""

import re
from collections import Counter

import numpy as np
import pandas as pd

import _3_error_adj as EA

H, O = EA.H, EA.O
OUT_KINDS = ("타자 출루", "파울 플라이", "포스 송구 놓침", "희생플라이 실책")       # '실책이 없었다면 아웃 하나' 인 종류(+ 낫아웃 포일)
WALK_T = re.compile(r"^(볼넷|고의4구|자동 고의4구|몸에 맞는 볼|타격방해)")
FC_T = re.compile(r"땅볼로 출루|야수선택")
NOBAT_OUT = re.compile(r"도루실패|견제사|주루사|진루실패")
PA_COLS = ["season", "game_id", "pa_no", "pitch_no_in_pa", "inning", "half", "bat_team", "field_team", "batter_code", "batter_name", "pitcher_code",
           "pitcher_name", "pa_result", "runner_moves", "runner_events", "runner_events_pre", "other_events", "outs", "on_1b", "on_2b", "on_3b", "subs"]
WEAK = "공식 수 + 다시 짜기 쪽"
ERR_STOP = 0.01                     # 다시 짜기 오류 반이닝이 이 비율을 넘으면 멈춤(코드 고장 신호 — 12-03 검토)


def _is_out_err(e):
    return e.종류 in OUT_KINDS or (e.종류 == "포일" and "낫아웃" in str(e.글))


def _push2(occ):
    """`_3_error_adj._push` 와 같음 — 밀려 득점한 주자의 순서 번호도 돌려줌."""
    scored = []
    changed = True
    while changed:
        changed = False
        byb = {}
        for i, (k, b) in enumerate(occ):
            byb.setdefault(b, []).append(i)
        for b, idx in sorted(byb.items()):
            if b in (1, 2, 3) and len(idx) > 1:
                lead = min(idx, key=lambda i: occ[i][0])
                k, _ = occ[lead]
                nb = b + 1
                if nb > 3:
                    scored.append(k)
                    occ.pop(lead)
                else:
                    occ[lead] = (k, nb)
                changed = True
                break
    return occ, scored


def replay2(trips, cf, outs0=None):
    """`_3_error_adj.replay` 와 같은 규칙 — 반환 [(타석 색인, 득점 주자 이름, 관례로 움직인 적 있나)…]."""
    occ, outs, seq = {}, 0, 0
    who, conv, out = {}, {}, []
    for i, trip in enumerate(trips):
        t = cf.get(i, trip)
        names = list(getattr(trip, "names", ())) or [None] * len(t)
        for k_, nm_ in list(who.items()):
            if nm_ in getattr(trip, "renames", {}):
                who[k_] = trip.renames[nm_]
        bat_end = next((e for s_, e, _ in t if s_ == 0), None)
        hit = 0 if bat_end in (O, None) else getattr(trip, "hit", 0)
        by_start = {}
        for (s, e, n_), nm in zip(t, names):
            by_start.setdefault(s, []).append((e, n_, nm))
        forced, moved_conv = False, False
        bat0 = (by_start.get(0) or [(None, None, None)])[0]
        btxt = next((str(x[0]) for x in (bat0[1] or []) if x[1] == "타자"), "")
        bfirst = next((x[3] for x in (bat0[1] or []) if x[1] == "타자"), None)
        walk = bfirst == 1 and bool(WALK_T.search(btxt.split(" : ", 1)[-1]))
        lost = 0                               # 다시 짠 판에 없는 주자를 잡은 실제 아웃(타자의 타구로 잡은 것) — 타자 아웃으로 옮김
        for s_, cl in by_start.items():
            for (e_, n_, nm_) in cl:
                if s_ in (1, 2, 3) and e_ == O and not (s_ in occ and who.get(occ[s_]) == nm_):
                    if any(x[3] == O and x[1] == "뒤" and not NOBAT_OUT.search(str(x[0])) for x in n_):
                        lost += 1
        new, made, sc, early, real = [], 0, [], [], []
        for b in (3, 2, 1):
            if b not in occ:
                continue
            k = occ[b]
            cand = by_start.get(b) or []
            same_man = [c for c in cand if c[2] is not None and c[2] == who.get(k)]
            if same_man:
                e, n_, _ = same_man[0]
                if e == O and any("포스아웃" in str(x[0]) for x in n_):
                    forced = True
                if walk and e in (1, 2, 3, H):
                    # 볼넷 · 사구 타석 — 밀려서 간 한 베이스는 다시 짠 판에서 밀릴 때만(아래 _push2)
                    pe = b
                    for x in n_:
                        if x[1] == "전" and x[3] is not None:
                            pe = x[3]
                    rk = {1: 1, 2: 2, 3: 3, H: 4}
                    if pe in (1, 2, 3) and rk[e] == rk[pe] + 1:
                        e = pe
                if e == H and any(x[3] == H and x[1] == "전" for x in n_):
                    early.append(k)              # 타자 결과 전(폭투 · 도루 · 보크 등)에 홈인 — 제3아웃이 타자 아웃이어도 득점
            else:
                moved_conv = True
                conv[k] = True
                e = b + hit if hit else b
                if e >= 4:
                    e = H
            if e == H:
                sc.append(k)
                if same_man:
                    real.append(k)
            elif e == O:
                made += 1
            else:
                new.append((k, e))
        bat = (by_start.get(0) or [(None, None, None)])[0]
        be = bat[0]
        seq += 1
        who[seq] = bat[2]
        if moved_conv and be in (2, 3) and be > (hit or 1):
            be = hit or 1
            conv[seq] = True
        if lost and be == 1 and FC_T.search(btxt):
            be = O                              # 야수선택 · 포스로 잡힌 주자가 다시 짠 판에 없음 → 그 타구는 타자 아웃(9.16⒜[주1]④ 의 둘째 아웃 기회)
        if be == H:
            sc.append(seq)
        elif be == O:
            made += 1
        elif be is not None:
            new.append((seq, be))
        new, pushed = _push2(new)
        for k in pushed:
            conv[k] = True                       # 밀려서 득점 — 실제 이동이 아니라 다시 짠 판에서 밀린 것
        sc += pushed
        if outs + made >= 3:
            bb_first = next((x[3] for x in (bat[1] or []) if x[1] == "타자"), be)       # 타자의 첫 도착(안타 뒤 주루사면 1 · 2 · 3)
            if i not in cf and outs0 is not None and outs == int(outs0[i]):
                # 실제와 같은 아웃 수 · 실제 그대로인 타석 — 실제로 홈을 밟은 같은 주자의 득점은 실제대로(병살 중 런다운보다 먼저 홈인 등)
                sc = [k for k in sc if k in early or k in real or not (bb_first == O or forced)]
            elif bb_first == O or forced:
                sc = [k for k in sc if k in early]
            out += [(i, who.get(k), bool(conv.get(k))) for k in sc]
            return out
        outs += made
        out += [(i, who.get(k), bool(conv.get(k))) for k in sc]
        occ = {b: k for k, b in new}
    return out


def _origin(trips, i, name):
    """이름 name 인 주자가 i 번째 타석에서 득점 → 그 주자가 타자였던 타석 색인(대주자면 원래 주자의 타석)과 지나온 이름들. 못 찾으면 None."""
    cur, seen = name, [name]
    for j in range(i, -1, -1):
        t = trips[j]
        for (s, e, n_), nm in zip(t, t.names):
            if nm == cur and s == 0:
                return j, seen
        inv = {v: k for k, v in t.renames.items()}
        if cur in inv:
            cur = inv[cur]
            seen.append(cur)
    return None, seen


def _notes_of(trips, lo, hi, names):
    """lo ~ hi 타석에서 names(이름들) 주자의 글 [(타석 색인, 글, 전/타자/뒤, 출발, 도착)…]."""
    out = []
    for j in range(lo, hi + 1):
        t = trips[j]
        for (s, e, n_), nm in zip(t, t.names):
            if nm in names:
                out += [(j, x[0], x[1], x[2], x[3]) for x in n_]
    return out


def _blank():
    return dict(판정="모름", 근거="", 쪽="", i=None, 출루="", 플레이="", 출루종류="", 득점글="", 실책앞=0)


def judge_half(h, runs, own_first=None):
    """h = 반이닝 타석 기록(순서대로 — `pa_records` + evt 칸), runs = 그 반이닝 득점 줄 [(runner, pit 코드, 따라감, 맞춤)…](득점 순서).
    반환 (줄마다 dict, 실책 표 E, trips, h). dict: 판정(자책 · 비자책 · 모름) · 근거 · 쪽(다시 짜기 쪽) · i(득점 타석 색인) · 출루 · 플레이 …"""
    h = h.reset_index(drop=True).copy()
    _pp = [EA.pre_first(a, p) for a, p in zip(h.pre, h.post)]       # 12-04 사용자 결정 5 — 2번 45부와 같은 함수(`EA.pa_records` 가 이미 옮겼으면 바뀌는 것 없음)
    h["pre"] = [a for a, _ in _pp]
    h["post"] = [p for _, p in _pp]
    trips, _bad = EA.trace_half(h)
    E = EA.errors_of(h)
    if len(E):
        # 그 타석에 포스아웃이 이미 있으면(병살을 노린 송구가 빠진 것 등) 놓친 포스가 아니라 진루 실책 — 9.12⒟
        k2 = []
        for e in E.itertuples(index=False):
            made = any(s_ != 0 and e_ == O and any("포스아웃" in str(x[0]) for x in n_) for (s_, e_, n_) in trips[e.i])
            k2.append("진루" if e.종류 == "포스 송구 놓침" and made else e.종류)
        E = E.assign(원종류=E.종류, 종류=k2)
    act = replay2(trips, {}, list(h.outs0))
    pool = list(act)
    pit_of = [int(p) for p in h.pitcher_code]
    res = []
    cache = {}
    for (runner, pit, ok, fit) in runs:
        d = _blank()
        res.append(d)
        m = next((k for k, a in enumerate(pool) if a[1] == runner), None)
        if m is None or not ok or fit:
            d["근거"] = "득점 주자를 이닝 다시 짜기와 못 맞춤(득점 표가 공식 실점에 맞춘 줄이거나 주자 이름이 어긋남)"
            continue
        i = pool.pop(m)[0]
        d["i"] = i
        ent = next((k for k, p in enumerate(pit_of) if p == int(pit)), 0)
        if ent > 0 and own_first is not None and own_first.get(int(pit)) is not None:
            ent = min(ent, own_first[int(pit)])
        mid = ent > 0
        Ep = [e for e in E.itertuples(index=False) if e.i >= ent] if len(E) else []
        # 득점 주자의 출루 · 득점 플레이
        j, nmset = _origin(trips, i, runner)
        notes = _notes_of(trips, j if j is not None else 0, i, set(nmset))
        home = [n for n in notes if n[0] == i and n[4] == H]
        d["득점글"] = home[-1][1] if home else ""
        d["플레이"] = f"{h.batter_name[i]} 타석: {h.result[i].split(' : ', 1)[-1] if h.result[i] else '(타석 도중)'}" + (f" / {d['득점글']}" if d["득점글"] and d["득점글"] != h.result[i] else "")
        if j is not None:
            d["출루"] = f"{h.batter_name[j]} {h.result[j].split(' : ', 1)[-1]}" + (f" → 대주자 {runner}" if len(nmset) > 1 else "")
            d["출루종류"] = str(h.evt[j])
        else:
            d["출루"] = "못 찾음"
        before = [e for e in Ep if e.i <= i]
        d["실책앞"] = len(before)
        pre = " (이닝 도중 등판 — 등판 전 실책은 9.16⒤ 로 혜택 없음)" if mid and any(e.i < ent for e in E.itertuples(index=False)) else ""
        if not before:
            d["판정"], d["근거"] = "자책", "득점 때까지 그 이닝(그 투수 등판 뒤)에 실책 · 포일 · 방해 없음 — 9.16⒜" + pre
            continue
        # ① 실책으로 출루(9.16⒝) · 실책으로 아웃을 면한 주자(9.16⒞)
        own = [e for e in Ep if j is not None and e.i == j and (e.종류 in ("타자 출루", "파울 플라이", "희생플라이 실책") or (e.종류 == "포일" and "낫아웃" in str(e.글)))]
        if own:
            if own[0].종류 == "파울 플라이":
                d["판정"], d["근거"] = "비자책", "파울 플라이 실책으로 타격이 이어진 타자가 출루해 득점 — 9.16⒝⑴"
            else:
                d["판정"], d["근거"] = "비자책", f"득점 주자가 실책 · 방해 · 낫아웃 포일로 출루({own[0].글}) — 9.16⒝"
            continue
        txt = {n[1] for n in notes}
        saved = [e for e in Ep if e.종류 == "포스 송구 놓침" and e.i <= i and set(e.묶음) & txt]
        if saved:
            d["판정"], d["근거"] = "비자책", f"실책이 없었다면 아웃됐을 주자가 득점({saved[0].글}) — 9.16⒞"
            continue
        if j is not None and h.evt[j] in ("FC",) or (j is not None and "땅볼로 출루" in h.result[j]):
            outs_here = [nm for (s, e, n_), nm in zip(trips[j], trips[j].names) if s != 0 and e == O]
            for nm in outs_here:
                jj, _ = _origin(trips, j, nm)
                if jj is not None and any(e.i == jj and e.종류 == "타자 출루" for e in Ep):
                    d["판정"], d["근거"] = "비자책", f"실책으로 나간 주자({nm})를 잡는 야수선택 · 포스로 출루한 주자가 득점 — 9.16⒝[주]"
                    break
            if d["판정"] == "비자책":
                continue
        # ② 아웃 기회 셋 뒤의 득점(9.16⒜)
        ch, four = int(h.outs0[i]), False
        for e in before:
            if not _is_out_err(e):
                continue
            be_ = next((x[1] for x in trips[e.i] if x[0] == 0), None)
            if e.종류 == "파울 플라이" and be_ == O:
                continue                                       # 놓친 뒤 결국 아웃 — 기회 한 번(9.16⒜[주1]②)
            m_ = EA._ENT.match(e.묶음[0]) if e.종류 == "포스 송구 놓침" else None
            cn = m_.group(2) if m_ else h.batter_name[e.i]     # 아웃 기회가 한 번 있었던 주자
            later = _notes_of(trips, e.i + 1, i - 1, {cn}) if i - 1 >= e.i + 1 else []
            lo = next((n for n in later if n[4] == O), None)
            if lo is not None:
                bo = next((x[1] for x in trips[lo[0]] if x[0] == 0), None)
                if NOBAT_OUT.search(lo[1]) or bo == O:
                    continue                                   # 그 주자가 도루 실패 등으로 아웃(③) · 타자와 함께 병살(⑤) — 기회를 더 세지 않음
                four = True                                    # 다른 타자의 야수선택 · 포스로 아웃(④) — 기회 두 번
            ch += 1
        d["_pick"] = (ch, sum(1 for e in before if e.종류 == "진루" and "견제" in str(e.글) and e.i < i))
        key = ent
        if key not in cache:
            cf = {}
            for e in Ep:
                cf[e.i] = EA.counterfactual(cf.get(e.i, trips[e.i]), e.종류, e.묶음 if e.종류 in ("진루", "포일") else e.글)
            sc = replay2(trips, cf, list(h.outs0))
            cache[key] = [Counter(n for _, n, _ in sc), {n: c for _, n, c in sc}]
        cnt, cv = cache[key]
        inp = cnt.get(runner, 0) > 0
        if inp:
            cnt[runner] -= 1
        d["쪽"] = "다시 짜면 득점함(자책 쪽)" if inp else "다시 짜면 득점 못 함(비자책 쪽)"
        if ch >= 3:
            d["판정"], d["근거"] = "비자책", f"아웃 기회 셋(실제 아웃 {int(h.outs0[i])} + 실책으로 못 잡은 아웃 {ch - int(h.outs0[i])}) 뒤의 득점 — 9.16⒜[주1]" + pre
            if inp and four:
                d["근거"] += " · 실책으로 산 주자가 뒤에 야수선택 · 포스로 아웃돼 기회 두 번(9.16⒜[주1]④ — 다시 짜기는 이 아웃을 못 셈)"
            elif inp:
                d["판정"], d["근거"] = "모름", d["근거"] + " 인데 다시 짜기에서는 득점 — 아웃 기회 세기가 애매"
            continue
        # ③ 실책 도움 진루가 있었나
        errtxt = set()
        for e in before:
            if e.종류 in ("진루", "포일"):
                errtxt |= set(e.묶음)
        helped = [n[1] for n in notes if n[1] in errtxt]
        on_err_pa = [n[1] for n in notes if n[2] != "전" and n[4] is not None and n[3] != n[4] and any(e.i == n[0] and _is_out_err(e) for e in before) and n[0] != j]
        if not helped and not on_err_pa:
            if inp and not cv.get(runner):
                d["판정"], d["근거"] = "자책", "득점 주자의 출루 · 진루에 실책 도움 없음 · 아웃 기회 셋 전 · 실책을 지우고 다시 짜도 득점 — 9.16⒜" + pre
            elif inp:
                d["근거"] = "출루 · 진루에 실책 도움은 없으나, 실책을 지우면 누상 자리가 달라져 관례(단타 1 · 2루타 2 베이스)로만 득점 — 9.16⒟ 기록원 판단"
            else:
                d["근거"] = "출루 · 진루에 실책 글은 없으나, 실책을 지우고 다시 짜면 득점 못 함(실책 주자에게 밀린 득점 · 이닝이 먼저 끝남 등) — 9.16⒟[예2]"
            continue
        why = (helped or on_err_pa)[0]
        if inp and h.evt[i] == "HR":
            d["판정"], d["근거"] = "자책", f"실책 도움 진루({why})가 있었지만 홈런으로 득점 — 실책이 없어도 득점(9.16⒟[주1])"
        elif inp:
            d["근거"] = f"실책 · 포일 도움 진루({why}) 뒤 득점 — 다시 짜면 그래도 득점, 9.16⒟ 기록원 판단(KBO 관례: 뒤에 2루타 이상이 있으면 자책)"
        else:
            d["근거"] = f"실책 · 포일 도움 진루({why}) 뒤 득점 — 다시 짜면 득점 못 함, 9.16⒟ · ⒡(의심스러우면 투수에게 유리)"
    for d in res:
        ch_, pk = d.pop("_pick", (0, 0))
        if d["판정"] == "자책" and pk and ch_ + pk >= 3:
            d["판정"] = "모름"
            d["근거"] = f"앞선 견제 송구 실책 때 그 주자가 아웃됐을 것으로 보면 아웃 기회 셋(실제 아웃 {ch_} + 견제 {pk}) 뒤의 득점 — 9.16⒞ 기록원 판단 | 그렇게 안 보면: " + d["근거"]
    return res, E, trips, h


def pa_records(d, season):
    """정규시즌 그 시즌 원본(공 단위 — 통합 CSV) → 반이닝 다시 짜기에 쓰는 타석 기록(`_3_error_adj.pa_records` + 그 타석 마지막 공의 투수 이름).
    시즌 하나 약 1분(공 줄 약 22만)."""
    x = d[d.season.astype(str) == str(season)]
    x = x[x.pa_no.notna()][[c for c in PA_COLS if c in x.columns]]
    pn = x.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).groupby(["game_id", "pa_no"]).pitcher_name.last().rename("pitcher_name").reset_index()
    P = EA.pa_records(x, season).merge(pn, on=["game_id", "pa_no"], how="left")
    P["game_id"] = P.game_id.astype(str)
    return P


def load_pa(root, seasons):
    """시즌 CSV(`kbo_{시즌}_regular.csv`)에서 필요한 칸(`PA_COLS`)만 읽어 시즌마다 `pa_records` — {시즌: 타석 기록}. 4번 16부가 저장해 둠(처음 한 번 약 5분).
    통합 CSV(`kbo_all_regular.csv`)가 아니라 시즌 CSV 를 읽는 까닭(12-03 확인): 득점 표의 득점 주자 이름은 원문(그때 이름)인데, 통합 CSV 는
    개명 선수를 지금 이름으로 바꿔 둠(1번 코드 셀 13 — 11-09 사용자: 신용수 → 신윤후 · 장지수 → 장유호 등, 시즌 CSV 는 원본 이름 그대로)
    → 통합 CSV 로 짜면 주자를 못 맞춰 8득점이 '모름' 이 됨."""
    out = {}
    for s in seasons:
        path = f"{root}/kbo_{s}_regular.csv"
        cols = pd.read_csv(path, nrows=0).columns
        d = pd.read_csv(path, usecols=[c for c in PA_COLS if c in cols], low_memory=False, dtype={"game_id": str})
        d = d[d.season.notna()].copy()
        d["season"] = d.season.astype(int).astype(str)
        out[str(s)] = pa_records(d, s)
    return out


def judge_all(R, X, P):
    """득점 표 R(`run_table` 의 '표') · 타석 분류 X(game_id · pa_no · evt — `prep` 의 타석표) · 타석 기록 P({시즌: `pa_records`})
    → (R 의 줄마다 판정 칸을 붙인 표, 정보). 색인은 R 그대로."""
    xc = ["game_id", "pa_no", "evt"] + (["batter_code"] if "batter_code" in X.columns else [])      # 12-03 검토 — 타자로 번호 어긋남 확인
    X = X[xc].rename(columns={"batter_code": "_x_bat"}).assign(game_id=X.game_id.astype(str), pa_no=X.pa_no.astype(float))
    Rs = R.sort_values(["game_id", "inn", "home_bat", "n"])
    out, stat = {}, {"반이닝": 0, "다시 짠 득점 수가 득점 표와 같은 반이닝": 0, "타석 분류를 못 붙인 타석": 0, "다시 짜기 오류 반이닝": [],
                     "타석 기록에 없는 반이닝의 득점": 0, "다시 짜기 오류 종류": {}, "타석 번호는 맞는데 타자가 다른 타석": 0}
    for s in sorted(set(Rs.season.astype(str))):
        if s not in P:
            raise ValueError(f"자책 판정 — {s} 시즌 타석 기록(pa_records)이 없음")
        p = P[s].assign(game_id=P[s].game_id.astype(str), pa_no=P[s].pa_no.astype(float)).merge(X, on=["game_id", "pa_no"], how="left", validate="many_to_one")
        stat["타석 분류를 못 붙인 타석"] += int((p.evt.isna() & (p.result != "")).sum())
        if "_x_bat" in p.columns:
            bm = p._x_bat.notna() & p.batter_code.notna() & (pd.to_numeric(p._x_bat, errors="coerce") != pd.to_numeric(p.batter_code, errors="coerce"))
            stat["타석 번호는 맞는데 타자가 다른 타석"] += int(p.loc[bm, ["game_id", "pa_no"]].drop_duplicates().shape[0])
            p = p.drop(columns="_x_bat")
        p["evt"] = p.evt.fillna("")
        p = p.sort_values(["game_id", "pa_no"])
        p["hb"] = p.half.eq("B")
        G = {k: g for k, g in p.groupby(["game_id", "inning", "hb"], sort=False)}
        rs = Rs[Rs.season.astype(str) == s]
        for key, rg in rs.groupby([rs.game_id.astype(str), rs.inn.astype(int), rs.home_bat.astype(bool)], sort=False):
            h = G.get(key)
            if h is None:
                stat["타석 기록에 없는 반이닝의 득점"] += len(rg)
                for ix in rg.index:
                    out[ix] = dict(_blank(), 근거="타석 기록에 그 반이닝이 없음", 이닝실책수=0, 득점타석결과="")
                continue
            runs = [(r.runner, r.pit if r.pit == r.pit and str(r.pit) != "" else -1, bool(r.따라감), bool(r.맞춤)) for r in rg.itertuples()]
            try:
                res, E, trips, hh = judge_half(h, runs)
            except (KeyError, IndexError, ValueError, TypeError, AttributeError) as ex:      # 그 반이닝만 '모름'(이유를 근거 칸에) — 조용히 넘기지 않게 정보에 목록
                stat["다시 짜기 오류 반이닝"].append(f"{key[0]} {key[1]}회{'말' if key[2] else '초'}({type(ex).__name__})")
                stat["다시 짜기 오류 종류"][type(ex).__name__] = stat["다시 짜기 오류 종류"].get(type(ex).__name__, 0) + 1
                for ix in rg.index:
                    out[ix] = dict(_blank(), 근거=f"다시 짜기 오류({type(ex).__name__}: {ex})", 이닝실책수=0, 득점타석결과="")
                continue
            stat["반이닝"] += 1
            stat["다시 짠 득점 수가 득점 표와 같은 반이닝"] += len(replay2(trips, {}, list(hh.outs0))) == len(rg)
            for ix, d in zip(rg.index, res):
                d["이닝실책수"] = len(E)
                d["득점타석결과"] = hh.evt[d["i"]] if d["i"] is not None else ""
                out[ix] = d
    n_err = len(stat["다시 짜기 오류 반이닝"])
    if n_err > ERR_STOP * max(1, stat["반이닝"] + n_err):      # 오류가 많으면 코드가 잘못된 것 — '모름' 으로 숨기지 않고 멈춤
        raise RuntimeError(f"자책 판정 — 다시 짜기 오류 반이닝 {n_err}(종류 {stat['다시 짜기 오류 종류']}) · 처음 다섯 {stat['다시 짜기 오류 반이닝'][:5]}")
    J = R.join(pd.DataFrame.from_dict(out, orient="index"))
    stat["득점 주자 이름을 못 맞춘 득점"] = int(J.근거.astype(str).str.startswith("득점 주자를 이닝 다시 짜기와 못 맞춤").sum())
    J["pit"] = pd.to_numeric(J.pit, errors="coerce")
    J["game_id"] = J.game_id.astype(str)
    return J, stat


def _check(r):
    if r.비자책 > r.공식비자책:
        return "안 맞음(자동 비자책이 공식보다 많음)"
    if r.비자책 + r.모름 < r.공식비자책:
        return "안 맞음(자동 비자책 + 모름이 공식보다 적음)"
    if r.모름 == 0:
        return "맞음(모름 없음)"
    if r.비자책 == r.공식비자책:
        return "맞음 — 모름은 모두 자책으로 정해짐"
    if r.비자책 + r.모름 == r.공식비자책:
        return "맞음 — 모름은 모두 비자책으로 정해짐"
    return "범위 안 — 모름 가운데 일부만 비자책(못 정함)"


def official_fill(J, off):
    """자동 판정(J — `judge_all`)을 등판(경기 × 투수)마다 공식 리뷰의 실점 · 자책(off — `official_lines` 의 투수 줄, pit · run · er 칸)과 견줌.
    반환 (J + 칸 '최종'(규칙 + 공식 수 맞춤) · '최종2'(+ 약한 셋째 길) · '정해진길' · '검산', 등판 표 A). J 의 색인은 그대로."""
    o = off[off.pit.notna()]
    og = o.groupby([o.game_id.astype(str), o.pit.astype(float)]).agg(공식실점=("run", "sum"), 공식자책=("er", "sum")).reset_index()
    og.columns = ["game_id", "pit", "공식실점", "공식자책"]
    og["공식비자책"] = og.공식실점 - og.공식자책
    dup = o.groupby([o.game_id.astype(str), o.pit.astype(float)]).size()
    a = J.groupby(["game_id", "pit"]).판정.agg(득점표="size", 자책=lambda s: int((s == "자책").sum()), 비자책=lambda s: int((s == "비자책").sum()),
                                             모름=lambda s: int((s == "모름").sum())).reset_index()
    AA = a.merge(og, on=["game_id", "pit"], how="outer", indicator=True)
    A = AA[AA._merge == "both"].drop(columns="_merge").reset_index(drop=True)
    only_r, only_o = AA[AA._merge == "left_only"], AA[(AA._merge == "right_only") & (AA.공식실점 > 0)]
    A["검산"] = A.apply(_check, axis=1) if len(A) else pd.Series(dtype=str)
    keep = J.index
    J = J.merge(A[["game_id", "pit", "공식실점", "공식자책", "공식비자책", "검산", "비자책", "모름"]].rename(columns={"비자책": "등판_자동비자책", "모름": "등판_모름"}),
                on=["game_id", "pit"], how="left")
    J.index = keep
    J["검산"] = J.검산.fillna("공식 줄 없음")
    J["최종"] = J.판정
    J["정해진길"] = np.where(J.판정 == "모름", "", "규칙")
    for word, v in (("모두 자책", "자책"), ("모두 비자책", "비자책")):
        m = (J.판정 == "모름") & J.검산.str.contains(word)
        J.loc[m, "최종"] = v
        J.loc[m, "정해진길"] = "공식 수 맞춤"
    J["쪽비자책"] = (J.판정 == "모름") & J.쪽.fillna("").str.contains("비자책")
    rng = J.검산.str.startswith("범위 안")
    g = J[rng].groupby(["game_id", "pit"]).agg(k=("쪽비자책", "sum"), u=("공식비자책", "first"), s=("등판_자동비자책", "first"))
    ok = set(g[g.k == g.u - g.s].index)
    m = (J.판정 == "모름") & rng & pd.Series([t in ok for t in zip(J.game_id, J.pit)], index=J.index)
    J["최종2"] = J.최종
    J.loc[m, "최종2"] = np.where(J.loc[m, "쪽비자책"], "비자책", "자책")
    J.loc[m, "정해진길"] = WEAK
    A.attrs["맞춤"] = {"득점 표에만 있는 등판(공식 줄 없음)": len(only_r), "그 득점": int(only_r.득점표.sum()),
                     "공식에만 있고 실점 있는 등판(득점 표에 없음)": len(only_o), "그 공식 실점": int(only_o.공식실점.sum()),
                     "공식 줄 투수 코드 빈 줄의 실점": int(off[off.pit.isna()].run.sum()) if "run" in off.columns else 0,
                     "공식 줄이 한 경기 한 투수에 둘 이상": int((dup > 1).sum()),
                     "목록(득점 표에만)": [f"{g} {int(p) if p == p else p}" for g, p in zip(only_r.game_id, only_r.pit)][:10],
                     "목록(공식에만)": [f"{g} {int(p)}" for g, p in zip(only_o.game_id, only_o.pit)][:10]}
    return J, A


def _play(r):
    g, ev, p = str(r.득점글 or ""), str(r.득점타석결과 or ""), str(r.플레이 or "")
    if r.i is None or r.i != r.i:
        return "못 가림: 득점 플레이를 못 붙임"
    if "실책" in g or "포일" in g or "주루방해" in g:
        return "수비: 실책 · 포일 · 방해 플레이로 홈인"
    if "폭투" in g:
        return "투수: 폭투"
    if "보크" in g:
        return "투수: 보크"
    if "도루" in g:
        return "그 밖: 도루(홈스틸 · 이중도루)"
    if ev == "HR":
        return "투수: 홈런"
    if ev in ("1B", "2B", "3B"):
        return "투수: 안타"
    if ev in ("BB", "HBP", "IBB"):
        return "투수: 볼넷 · 사구 밀어내기"
    if ev in ("ROE", "CI") or "실책으로 출루" in p or "타격방해" in p:
        return "수비: 실책 출루 타석에서 홈인"
    if ev == "SF" or "희생플라이" in p:
        return "아웃 타구: 희생플라이"
    if ev in ("OUT", "FC", "GIDP", "SH", "SO") or "땅볼" in p or "번트" in p:
        return "아웃 타구: 땅볼 · 야수선택 · 번트 등"
    return "그 밖: " + ev


def _why(r):
    s = str(r.근거)
    if "9.16⒝" in s:
        return "실책 · 방해로 나간 주자의 득점(9.16⒝)"
    if "9.16⒞" in s and r.판정 == "비자책":
        return "실책으로 아웃을 면한 주자의 득점(9.16⒞)"
    if "아웃 기회 셋" in s:
        return "아웃 기회 셋 뒤의 득점 — 끝났어야 할 이닝(9.16⒜)"
    if "도움 진루" in s:
        return "실책 · 포일로 더 간 주자의 득점(9.16⒟)"
    if "밀린" in s or "관례" in s:
        return "실책 주자에게 밀리거나 자리가 달라진 득점(9.16⒟)"
    return "그 밖 · 못 가림"


def play_kind(J):
    """득점 플레이(득점이 난 플레이 — 12-03 넷째 답 '득점 플레이 기준') · 큰 갈래 · 비자책인 까닭 칸을 붙인 새 표."""
    J = J.copy()
    J["득점플레이"] = [_play(r) for r in J.itertuples()]
    J["큰갈래"] = J.득점플레이.str.split(":").str[0]
    J["비자책까닭"] = [_why(r) for r in J.itertuples()]
    return J


def verdicts(J):
    """{(경기, 회, 말 공격인가, 득점 순번 n): (판정, 근거)} — 16부 ⑩ 감독 책임의 자책 여부에 씀('안 맞음' · '공식 줄 없음' 등판과 모름은 넣지 않음)."""
    m = J.최종2.isin(("자책", "비자책")) & ~J.검산.str.startswith("안 맞음") & ~J.검산.eq("공식 줄 없음")
    y = J[m]
    k = list(zip(y.game_id, y.inn.astype(int), y.home_bat.astype(bool), y.n.astype(int)))
    if len(k) != len(set(k)):
        raise ValueError(f"자책 판정 — 같은 득점 열쇠(경기 · 회 · 초말 · n)가 둘 이상: {[t for t in k if k.count(t) > 1][:5]}")
    return {(g, int(i), bool(h), int(n)): (v, f"자동 판정({w} — {str(c)[:40]})")
            for g, i, h, n, v, w, c in zip(y.game_id, y.inn, y.home_bat, y.n, y.최종2, y.정해진길, y.근거)}


def unearned_table(J, A, blame=None):
    """투수가 맞은 비자책 표 — 시즌 × 팀 × 투수마다 공식 실점 · 자책 · 비자책 합(공식 실점 − 자책)과 그 비자책을 득점 플레이로 나눈 수.
    blame = 16부 ⑩ 감독 책임 득점 열쇠 {(경기, 회, 말 공격인가, n)} — '감독 책임 비자책'(그 비자책 가운데 감독 책임에 걸린 것) · '그중 투수가 맞은(감독 책임)'.
    가린 비자책 = 최종2(약한 셋째 길까지) · '안 맞음' 등판의 비자책은 '못 가린 점수'. 반환 표(한 줄 = 시즌 · 팀 · 투수, 비자책이 있는 투수만)."""
    k = ["season", "field_team", "pit"]
    who = J.drop_duplicates(["game_id", "pit"])[["game_id", "pit", "season", "field_team"]]
    Ax = A.merge(who, on=["game_id", "pit"], how="left").assign(season=lambda v: v.season.astype(str))
    o = Ax.groupby(k).agg(공식실점=("공식실점", "sum"), 공식자책=("공식자책", "sum"), 비자책=("공식비자책", "sum")).reset_index()
    t = J[(J.최종2 == "비자책") & ~J.검산.str.startswith("안 맞음") & ~J.검산.eq("공식 줄 없음")].assign(season=lambda v: v.season.astype(str))
    bset = set(blame or ())
    t = t.assign(감독=[(g, int(i), bool(h), int(n)) in bset for g, i, h, n in zip(t.game_id, t.inn, t.home_bat, t.n)])
    p = t.pivot_table(index=k, columns="득점플레이", values="n", aggfunc="size", fill_value=0).reset_index()
    o = o.merge(p, on=k, how="left").fillna(0)
    pc = sorted(c for c in o.columns if str(c).startswith("투수:"))
    oc = sorted(c for c in o.columns if str(c).startswith("아웃 타구") or str(c).startswith("그 밖"))
    fc = sorted(c for c in o.columns if str(c).startswith("수비"))
    o["투수가 맞은 비자책++"] = o[pc].sum(axis=1)
    o["아웃 타구 · 그 밖"] = o[oc].sum(axis=1)
    o["수비가 준 점수"] = o[fc].sum(axis=1)
    o["못 가린 점수"] = o.비자책 - o["투수가 맞은 비자책++"] - o["아웃 타구 · 그 밖"] - o["수비가 준 점수"]
    if (o["못 가린 점수"] < 0).any():                     # 가린 비자책이 공식 비자책보다 많음 — 나머지로 숨지 않게 멈춤
        raise ValueError(f"투수가 맞은 비자책 — 가린 비자책이 공식보다 많은 투수: {o[o['못 가린 점수'] < 0][k].values.tolist()[:5]}")
    if Ax.field_team.isna().any():
        print(f"  ⚠️ 알림 — 투수가 맞은 비자책: 팀을 못 붙인 등판 {int(Ax.field_team.isna().sum())}(표에서 빠짐)")
    o = o.merge(t.groupby(k).감독.sum().rename("감독 책임 비자책").reset_index(), on=k, how="left")
    o = o.merge(t[t.감독 & (t.큰갈래 == "투수")].groupby(k).size().rename("그중 투수가 맞은(감독 책임)").reset_index(), on=k, how="left")
    nm = J.sort_values("game_id").assign(season=lambda v: v.season.astype(str)).groupby(k).이름.last().rename("이름").reset_index()
    o = o.merge(nm, on=k, how="left")
    o = o[o.비자책 > 0].copy()
    o.insert(0, "투수(코드)", o.이름.astype(str) + "(" + o.pit.astype(int).astype(str) + ")")
    num = ["공식실점", "공식자책", "비자책", "투수가 맞은 비자책++"] + pc + ["아웃 타구 · 그 밖"] + oc + ["수비가 준 점수"] + fc + \
          ["못 가린 점수", "감독 책임 비자책", "그중 투수가 맞은(감독 책임)"]
    o[num] = o[num].fillna(0).astype(int)
    o = o.rename(columns={"season": "시즌", "field_team": "팀", "비자책": "비자책 실점 합(공식 실점 − 자책)"})
    cols = ["투수(코드)", "시즌", "팀"] + ["비자책 실점 합(공식 실점 − 자책)" if c == "비자책" else c for c in num]
    return o[cols].sort_values(["시즌", "팀", "비자책 실점 합(공식 실점 − 자책)"], ascending=[True, True, False]).reset_index(drop=True)


def summary(J, A):
    """다섯 시즌 정리 — 공식 비자책 합 · 어느 득점인지 가린 수(규칙만 · 공식 수 맞춤까지 · 약한 셋째 길까지) · 등판 검산 갈래별 수."""
    return {"공식 비자책(실점 − 자책 합)": int(A.공식비자책.sum()),
            "가린 비자책 — 규칙만": int((J.판정 == "비자책").sum()),
            "공식 수 맞춤까지": int((J.최종 == "비자책").sum()),
            "약한 셋째 길까지": int((J.최종2 == "비자책").sum()),
            "등판 검산": A.검산.value_counts().to_dict() if len(A) else {},
            "공식 줄 없는 등판의 득점(표 · 감독 책임 자동 판정에 안 씀)": int(J.검산.eq("공식 줄 없음").sum()),
            "공식과 맞춤": A.attrs.get("맞춤", {}),
            "판정(최종2)": J.최종2.value_counts().to_dict()}

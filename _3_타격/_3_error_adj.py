"""
조정 실책 — 실책한 야수 몫 (2026 전용 규칙, 2026-11-05 2번 45부)
===================================================================
문서 `claude/새지표_실책보정_20261031.md`(10-31 ~ 11-01 채팅)의 정의를 노트북용으로 다시 만든 것.
그때 계산 코드는 VM 임시 공간에 있어 사라짐 → 정의대로 새로 짬(11-05 사용자: (a) 다시 짜기 규칙 새로, (b) RE24 = 2번 13부 표).

누구 몫   실책한 야수(송구 실책 = 던진 선수, 'A->B 포구 실책' = 받은 B, 포일 = 포수, 투수 견제 송구 실책 = 투수).
실수 범위 실책 + 포일 + 타격방해 · 주루방해(공식은 둘 다 야수 실책 · 비자책 — 11-08). 폭투는 넣지 않음.
종류      타자 출루(실책으로 출루 · 낫아웃 실책 · 번트 · 타격방해) · 희생플라이 실책(11-08 — 안 했다면 타자만 아웃) · 포스 송구 놓침('땅볼로 출루' + 그 타석 진루 실책)
          · 진루(원히트 원에러 · 견제 · 송구 실책 등 주자 진루 실책) · 포일 · 파울 플라이 놓침.
          한 실책 = 기록 괄호 하나(예: '(투수 견제 송구 실책->1루수)'), 포일 = 공 하나(주자 여럿이 움직여도 하나).
          스트라이크 낫아웃 포일 = 포일(안 했다면 삼진 아웃).
          11-14 사용자 '한 공 = 한 건' — 포일 글을 공(투구 줄)마다 묶음(`pa_records` 의 pb_groups). 예전 '이어진 글 묶음' 과 다른 곳:
            · 낫아웃 포일 타석에서 같은 공에 주자도 포일로 움직였으면 그 주자 글은 낫아웃 포일 한 건에 들어감(예전엔 두 건으로 셈)
            · 한 줄에 같은 주자가 포일로 두 번 갔으면 공 두 개 = 두 건(예: 2026-06-25 두산@한화 심우준 — KBO 요약 '윤준호2')
            · 그 공에 주자가 잡혔으면('포일사이 진루실패아웃') 포일 아님 — 공식 기록도 포일을 안 줌(9.13[주]), 그 아웃 · 다른 주자 진루는 그대로
          2022 ~ 26 정규시즌 경기별 포일 수 = KBO 리뷰 요약과 전부 같음(81 · 93 · 101 · 93 · 81, 예전 87 · 97 · 110 · 95 · 87).
'실책 안 했다면'
          타자 출루 · 파울 플라이 · 포스 송구 놓침 → 실책을 아웃 하나로, 주자는 실책 전 자리에 그대로(포스 = 그 주자가 아웃, 타자는 1루).
          진루 · 포일 → 그 진루만 없는 것으로(주자는 그 진루 전 자리, 안타 등 나머지는 그대로).
(b) 실책 순간 기대 실점 = RE(실제 그 타석 끝 상태) + 그 타석 실제 득점 − [RE(실책 안 했다면의 끝 상태) + 그때 득점].
    같은 타석 같은 종류 두 번째 이후는 0(문서 규칙 5). 표 = `re_tab`(부르는 쪽이 줌 — 12-04 사용자 1: 2번 45부는 `_3_re24pp.analysis_re_table`
    — 실책 출루 = 아웃으로 본 분석 기대 득점 표(엔진 전이 → 마르코프), '실책이 없던 세상의 기대 비용'. 없으면 그 시즌 공식 리그 RE24 표 — 11-05 판).
(a) 다시 짠 비자책 실점 = 반이닝을 실제 주자 이동 그대로 다시 짜되, 실책을 앞에서부터 하나씩 지우며(위 '안 했다면')
    다시 짠 득점이 줄어든 만큼을 그 실책 몫으로. 이닝이 끝났어야 할 아웃(3아웃) 뒤의 득점은 모두 줄어든 몫.
    지운 뒤의 타석은 '같은 루에 있던 주자의 실제 이동'을 그대로 옮김(그 루에 실제 주자가 없었으면 밀려서만 감,
    실제로는 있었는데 다시 짠 판에 없는 주자의 아웃은 없어짐). 타자 결과는 그대로.
    12-04 사용자 결정 5(폭투 · 포일 순서 — 4번 16부 `_4_er_judge` 와 같은 함수 `pre_first`): 마지막 공의 주자 줄에만 적힌 폭투 · 포일 · 도루 ·
    보크 · 견제 글은 타자 결과 '전' 일. 타자 결과 전에 홈인한 같은 주자의 득점은 그 타석 제3아웃이 타자(1루 전) · 포스 아웃이어도 남김
    (규칙 5.08⒜ — 아웃보다 먼저 들어온 득점, 예전엔 '뒤' 로 둬 0 점). 안 했다면의 자리도 그 진루 뒤('전' 일까지)로 봄.
야수      그 순간 그 자리 선수 — 원본(raw) 첫 이닝 표의 선발(타순마다 가장 작은 seqno, 자리는 교체 기록에 처음 나오는
          'POS 이름 :' 의 POS 가 있으면 그것) + 교체 기록('… (으)로 교체' · '수비위치 변경')으로 따라감. 투수 = 그때 투수.
"""
import os
import re

import numpy as np
import pandas as pd

import _3_re24 as RE24          # 11-22 — build 안에 있던 것을 맨 위로(calc_hash 가 따라가게 · 순환 import 없음 확인)

# 2027 부터 사용자 직접 판정 자리(12-04 사용자 4 — `_3_walkoff` 끝내기 판정과 같은 꼴):
#   `판정표/실책_판정.csv`(칸 game_id · pa_no · 글 · 실수(1/0) · 메모 — '글' 은 `결과/2_조정실책_실수_{시즌}.csv` 의 '글' 칸 그대로)가 있으면
#   그 시즌 ≥ JUDGE_FROM 경기의 그 실수는 표 값을 따름(0 = 실수 아님 — 지우지 않고 그대로 둠 · 1 = 실수로 셈). 2022 ~ 26 은 표를 보지 않음.
#   표에 없는 실수는 자동 판정 그대로. 저장 이름표(45부 CSV 지문 파일)에 `stamp()` 를 넣음.
JUDGE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "판정표", "실책_판정.csv")
JUDGE_FROM = 2027

KINDS = ("타자 출루", "포스 송구 놓침", "진루", "포일", "파울 플라이", "희생플라이 실책")
POS = {"투수": 1, "포수": 2, "1루수": 3, "2루수": 4, "3루수": 5, "유격수": 6, "좌익수": 7, "중견수": 8, "우익수": 9, "지명타자": 0}
_ENT = re.compile(r"^([123])루주자\s+(.+?)\s*:\s*(.+)$")
_PRE_WORDS = ("도루", "견제", "폭투", "포일", "보크")
_PAREN_ERR = re.compile(r"\(([^()]*실책[^()]*)\)")
_POSRE = "(" + "|".join(sorted([k for k in POS if k != "지명타자"], key=len, reverse=True)) + ")"
H, O = 4, -1                                  # 홈인 · 아웃


# ───────────────────────────────────────── 글 읽기
def _txt(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def _split(s):
    return [e.strip() for e in _txt(s).split(" | ") if e.strip()]


def _dest(desc):
    """주자 한 줄의 도착 — 1 · 2 · 3루, H(홈인), O(아웃), None(이동 없음 · 교체 등)."""
    if "홈인" in desc:
        return H
    m = re.search(r"([123])루까지", desc)
    if m:
        return int(m.group(1))
    if re.search(r"아웃|견제사|도루실패|주루사|태그아웃|포스아웃|사$", desc):
        return O
    return None


def fielder_pos(txt):
    """실책 글 → 포지션 번호. '(A 송구 실책->B)' = A, '(A->B 포구 실책)' = B, '(B 포구 실책)' = B, 포일 = 포수."""
    if "포일" in txt and "실책" not in txt:
        return 2
    m = _PAREN_ERR.search(txt)
    s = m.group(1) if m else txt
    m2 = re.search(_POSRE + r"(?:\s*견제)?\s*송구\s*실책", s)       # 송구 실책 — 던진 선수
    if m2:
        return POS[m2.group(1)]
    m3 = re.search(_POSRE + r"\s*포구\s*실책", s)                    # 포구 실책 — 받은 선수
    if m3:
        return POS[m3.group(1)]
    m4 = re.search(_POSRE + r"[^|]*?실책", s)                        # 그 밖 — '실책' 앞 처음 포지션('포수 파울 플라이 포구 실책' 등)
    if m4:
        return POS[m4.group(1)]
    m5 = re.search(_POSRE, s)
    return POS[m5.group(1)] if m5 else None


# ───────────────────────────────────────── 타석 묶기
def _split_pb(grp):
    """한 공(투구 줄)의 포일 글 → 포일 묶음들. 같은 주자가 두 번 나오면 그 자리에서 나눔(한 줄에 포일 두 개가 적힌 경우),
    그 공에 주자가 잡힌 묶음('포일사이 진루실패아웃' 이 낀 것)은 포일이 아니라 뺌 — 규칙 9.13[주]: 주자가 진루하기 전에 수비가
    아웃을 잡으면 포일을 주지 않고 다른 주자의 진루는 야수선택(11-14, KBO 요약과 같음 — 예: 2022-04-21 KT@LG 2회)."""
    out, cur, names = [], [], set()
    for e in grp:
        m = _ENT.match(e)
        nm = m.group(2) if m else e
        if nm in names:
            out.append(tuple(cur)); cur, names = [], set()
        cur.append(e); names.add(nm)
    if cur:
        out.append(tuple(cur))
    return [g for g in out if not any("아웃" in e for e in g)]


def pre_first(pre, post):
    """폭투 · 포일 순서 한 함수(12-04 사용자 결정 5 — 2번 45부 · 4번 16부 `_4_er_judge` 가 같이 씀).
    '뒤' 글(post) 가운데 폭투 · 포일 · 도루 · 보크 · 견제 글(`_PRE_WORDS`)은 타자 결과 '전'(pre) 끝으로 옮김 — 마지막 공의 주자 줄(runner_moves)에만
    적힌 글은 그 공 때 일어난 일이라 타자 결과보다 먼저(예: 2사 3루 삼진 낫아웃 아닌 폭투 득점 — 그 공에 3루 주자가 먼저 홈인).
    반환 (새 pre, 새 post) — 받은 리스트는 바꾸지 않음."""
    mv = [e for e in post if any(w in e for w in _PRE_WORDS)]
    return list(pre) + mv, [e for e in post if e not in mv]


def pa_records(d, season):
    """정규시즌 그 시즌 원본(공 단위) → 타석마다 [전 일(도루 · 견제 · 폭투 · 포일 · 보크), 타자 결과, 뒤 일] 과 상태."""
    x = d[(d.season.astype(str) == str(season))].sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    out = []
    for (gid, pa_no), g in x.groupby(["game_id", "pa_no"], sort=False):
        rows = list(g.itertuples(index=False))
        last = rows[-1]
        pre, post, seen, pb_rows, pb_groups, pb_last = [], [], set(), 0, [], ()
        for i, r in enumerate(rows):
            is_last = i == len(rows) - 1
            row_pb = False
            grp = []                                   # 이 공의 포일 글(11-14 — 포일은 공마다 한 건)
            for col in ("runner_events_pre", "runner_events"):
                for e in _split(getattr(r, col)):
                    if e in seen:
                        continue
                    seen.add(e)
                    if not is_last or any(w in e for w in _PRE_WORDS):
                        pre.append(e)
                    else:
                        post.append(e)
                    row_pb = row_pb or "포일" in e
                    if "포일" in e and "실책" not in e:
                        grp.append(e)
            pb_rows += row_pb
            if is_last:                                # 마지막 공의 주자 줄(runner_moves)에만 적힌 포일 글도 그 공의 포일
                grp += [e for e in _split(r.runner_moves) if e not in seen and "포일" in e and "실책" not in e]
            for g in _split_pb(grp):
                pb_groups.append(g)
                if is_last:
                    pb_last = pb_last + g
        for e in _split(last.runner_moves):
            if e not in seen:
                seen.add(e); post.append(e)
        pre, post = pre_first(pre, post)              # 12-04 사용자 결정 5 — 마지막 공 줄에만 적힌 폭투 · 포일 · 도루 · 보크 · 견제 글은 타자 결과 '전'(`_4_er_judge` 와 같은 함수)
        ff = [r for r in rows if "파울 플라이 포구 실책" in _txt(r.other_events)]
        first = rows[0]
        out.append(dict(game_id=gid, pa_no=pa_no, inning=int(last.inning), half=last.half, bat_team=last.bat_team,
                        field_team=last.field_team, batter_code=int(last.batter_code), batter_name=last.batter_name,
                        pitcher_code=int(last.pitcher_code), result=_txt(last.pa_result), pre=pre, post=post,
                        foul_err=_txt(ff[0].other_events) if ff else "", pb_rows=pb_rows, pb_groups=pb_groups, pb_last=pb_last,
                        outs0=int(first.outs), occ0=tuple(int(bool(float(v or 0))) for v in (first.on_1b, first.on_2b, first.on_3b)),
                        subs=[s for r in rows for s in _split(r.subs)]))
    return pd.DataFrame(out)


def batter_base(res, evt):
    """타자의 첫 도착 — 결과 종류 · 글."""
    core = res.split(" : ", 1)[-1]
    if evt == "HR":
        return H
    if evt == "2B":
        return 2
    if evt == "3B":
        return 3
    if evt in ("1B", "BB", "HBP", "CI", "FC", "ROE") or "출루" in core or re.search(r"낫\s?아웃\s*(포일|폭투)", core):
        return 1                                  # 스트라이크 낫아웃 포일 · 폭투 = 타자 1루(기록은 삼진)
    return O


# ───────────────────────────────────────── 반이닝 따라가기
class _Trip(list):
    """이동표 [(시작 루, 도착, 글)] + names(줄마다 주자 이름) · hit(그 타석 안타 루타 1 ~ 4, 아니면 0)."""
    names = ()
    hit = 0
    renames = {}


HIT_BASES = {"1B": 1, "2B": 2, "3B": 3, "HR": 4}


def trace_half(H_pa):
    """반이닝 타석들(순서대로) → 타석마다 이동표 [(시작 루 0=타자 · 1 · 2 · 3, 도착 1 · 2 · 3 · H · O, 글, 전/뒤)] 와 검사값.
    이름으로 주자를 따라감(대주자 교체는 이름을 넘김)."""
    bases = {}                                   # 이름 → 루
    trips, bad = [], 0
    for r in H_pa.itertuples(index=False):
        renames = {}
        for s in r.subs:                         # 대주자 — 'N루주자 A : 대주자 B (으)로 교체'
            m = re.match(r"^[123]루주자\s+(.+?)\s*:\s*대주자\s+(.+?)\s*\(으\)로 교체", s)
            if m and m.group(1) in bases:
                bases[m.group(2)] = bases.pop(m.group(1))
                renames[m.group(1)] = m.group(2)
        start = {n: b for n, b in bases.items()}
        moves = {n: [b, b, []] for n, b in start.items()}            # 이름 → [시작, 지금, 글들]

        def apply(e, phase):
            m = _ENT.match(e)
            if not m:
                return
            b, nm, desc = int(m.group(1)), m.group(2), m.group(3)
            if "대주자" in desc:
                return
            t = _dest(desc)
            if nm not in moves:
                moves[nm] = [b, b, []]
            moves[nm][2].append((e, phase, moves[nm][1], t))
            if t is not None:
                moves[nm][1] = t
        for e in r.pre:
            apply(e, "전")
        if r.result:                                 # 타석이 끝나지 않은 줄(도루 실패 등으로 이닝 끝) — 타자 없음
            bb = batter_base(r.result, r.evt)
            bname = r.batter_name
            moves.setdefault(bname, [0, 0, []])
            moves[bname][0] = 0
            moves[bname][1] = bb
            moves[bname][2].append((r.result, "타자", 0, bb))
        for e in r.post:
            apply(e, "뒤")
        trip = _Trip((v[0], v[1], v[2]) for v in moves.values())
        trip.names = list(moves.keys())                       # 이동표 줄마다 주자 이름(같은 순서) — KBO 관례 다시 짜기에 씀(11-08)
        trip.hit = HIT_BASES.get(getattr(r, "evt", ""), 0) if r.result else 0   # 그 타석 안타의 루타(아니면 0)
        trip.renames = renames                                # 그 타석 앞 대주자 교체 {나간 사람: 들어온 사람}
        trips.append(trip)
        bases = {n: v[1] for n, v in moves.items() if v[1] in (1, 2, 3)}
        if len(set(bases.values())) != len(bases):
            bad += 1
    return trips, bad


# ───────────────────────────────────────── 다시 짜기
def _push(occ):
    """occ = [(앞선 순서, 루)] — 같은 루에 둘이면 앞선 주자를 한 루 밀기(3루 넘으면 득점)."""
    runs = 0
    changed = True
    while changed:
        changed = False
        seen = {}
        for i, (k, b) in enumerate(sorted(occ, key=lambda t: -t[1])):
            pass
        byb = {}
        for i, (k, b) in enumerate(occ):
            byb.setdefault(b, []).append(i)
        for b, idx in sorted(byb.items()):
            if b in (1, 2, 3) and len(idx) > 1:
                lead = min(idx, key=lambda i: occ[i][0])            # 먼저 나간 주자(순서 작은)
                k, _ = occ[lead]
                nb = b + 1
                if nb > 3:
                    runs += 1; occ.pop(lead)
                else:
                    occ[lead] = (k, nb)
                changed = True
                break
    return occ, runs


def replay(trips, cf):
    """반이닝 다시 짜기 — cf = {타석 색인: '안 했다면' 이동표}(없으면 실제). 반환 득점. 아웃 셋에서 끝.
    다시 짠 판의 루 주자가 **실제로 그 루에 있던 같은 주자**면 실제 이동 그대로.
    실책을 지워 자리가 달라진 주자(그 루 실제 주자가 없거나 다른 사람)는 **KBO 자책점 재구성 관례**(규칙 9.16⒟[예1] · ⒡,
    11-05 사용자 결정 · 11-08 '자리 달라진 주자만'): 단타 1 · 2루타 2 · 3루타 3 · 홈런 4베이스, 안타가 아니면 밀려날 때만 진루,
    도루 · 폭투 등 실제 주자의 일은 따르지 않음."""
    occ, outs, runs, seq = {}, 0, 0, 0      # 루 → 들어온 순서
    who = {}                                # 들어온 순서 → 이름
    for i, trip in enumerate(trips):
        t = cf.get(i, trip)
        names = list(getattr(trip, "names", ())) or [None] * len(t)
        for k_, nm_ in list(who.items()):                       # 대주자 교체 — 다시 짠 판의 그 주자도 이름을 바꿈
            if nm_ in getattr(trip, "renames", {}):
                who[k_] = trip.renames[nm_]
        bat_end = next((e for s_, e, _ in t if s_ == 0), None)
        hit = 0 if bat_end in (O, None) else getattr(trip, "hit", 0)     # 안 했다면 타자가 아웃이면 안타 아님(파울 플라이 놓침 등)
        by_start = {}
        for (s, e, n_), nm in zip(t, names):
            by_start.setdefault(s, []).append((e, n_, nm))
        forced = False                        # 이 타석에서 포스 아웃된 주자가 있나(규칙 5.08⒜[부기]⑵ — 제3아웃이면 득점 없음)
        moved_conv = False                    # 이 타석에 관례로 움직인(자리가 달라진) 주자가 있었나
        new, made, sc, early = [], 0, 0, 0
        for b in (3, 2, 1):
            if b not in occ:
                continue
            k = occ[b]
            cand = by_start.get(b) or []
            same_man = [c for c in cand if c[2] is not None and c[2] == who.get(k)]
            if same_man:                       # 같은 주자 — 실제 이동
                e, n_, _ = same_man[0]
                if e == O and any("포스아웃" in str(x[0]) for x in n_):
                    forced = True
                if e == H and any(x[3] == H and x[1] == "전" for x in n_):
                    early += 1                 # 12-04 결정 5 — 타자 결과 전(폭투 · 포일 · 도루 · 보크)에 홈인: 제3아웃이 타자 · 포스 아웃이어도 득점(`_4_er_judge.replay2` 와 같은 규칙)
            else:                              # 자리가 달라진 주자 — 관례
                moved_conv = True
                e = b + hit if hit else b      # 안타가 아니면 그대로(아래 _push 에서 밀릴 때만 진루)
                if e >= 4:
                    e = H
            if e == H:
                sc += 1
            elif e == O:
                made += 1
            else:
                new.append((k, e))
        bat = (by_start.get(0) or [(None, None, None)])[0]
        be = bat[0]
        if moved_conv and be in (2, 3) and be > (hit or 1):
            be = hit or 1                      # 자리가 달라진 주자가 있으면 타자도 관례대로(송구 틈 추가 진루는 없던 일 — 앞 주자를 밀어 득점시키지 않게)
        seq += 1
        who[seq] = bat[2]
        if be == H:
            sc += 1
        elif be == O:
            made += 1
        elif be is not None:
            new.append((seq, be))
        new, pr = _push(new)
        sc += pr
        if outs + made >= 3:
            # 3아웃 — 타자가 1루 전에 아웃되거나 주자가 포스 아웃되어 제3아웃이면 이 타석 득점은 없음(규칙 5.08⒜[부기]①②).
            #   그 밖(태그 아웃 등)은 득점이 아웃보다 먼저였다고 봄. (11-08 — 예전엔 타자 아웃만 0)
            if be == O or forced:
                sc = early                     # 12-04 결정 5 — 그 타석 결과 전에 들어온 득점만 남김(예전 0)
            runs += sc
            return runs
        outs += made
        runs += sc
        occ = {b: k for k, b in new}
    return runs


def counterfactual(trip, kind, err_text):
    """그 실책을 안 했다면의 이동표."""
    out = []
    texts0 = err_text if isinstance(err_text, (tuple, list)) else (err_text,)
    if kind in ("타자 출루", "파울 플라이") or (kind == "포일" and any("낫아웃" in t for t in texts0)):
        for s, e, notes in trip:
            if s == 0:
                out.append((0, O, notes))
            else:
                pre_end = s                                      # 그 타석 '전' 일까지의 자리(도루 등은 남김)
                for (_txt, ph, frm, to) in notes:
                    if ph == "전" and to is not None and _txt not in texts0:     # 낫아웃 포일과 같은 공의 포일 진루는 같이 없앰(11-14)
                        pre_end = to
                out.append((s, pre_end, notes))
        return out
    if kind == "희생플라이 실책":
        return [((0, O, notes) if s == 0 else (s, e, notes)) for s, e, notes in trip]
    if kind == "포스 송구 놓침":
        hit = False
        for s, e, notes in trip:
            errs = [n for n in notes if n[1] == "뒤" and "실책" in n[0]]
            if s != 0 and errs and not hit:
                out.append((s, O, list(notes) + [("포스아웃(실책 안 했다면)", "뒤", s, O)])); hit = True
            elif s != 0:
                pre_end = s
                for (_txt, ph, frm, to) in notes:
                    if ph == "전" and to is not None:
                        pre_end = to
                out.append((s, pre_end if errs else e, notes))
            else:
                out.append((s, 1, notes))
        return out
    # 진루 · 포일 — 그 실책의 진루(같은 실책으로 움직인 글 전부)만 없앰(그 이동 전 자리, 뒤 이동은 버림)
    texts = set(err_text) if isinstance(err_text, (tuple, list)) else {err_text}
    rank = {1: 1, 2: 2, 3: 3, H: 4}
    for s, e, notes in trip:
        ne = e
        for txt, ph, frm, to in notes:
            if txt in texts:
                # 그 진루 전 자리로 — 앞서 지운 실책으로 이미 더 뒤에 있으면 그대로(같은 주자가 실책 여러 개로 잇달아 간 경우, 11-08)
                if e == O or rank.get(frm, 0) < rank.get(e, 9):     # 실책 진루 뒤 아웃된 주자도 그 진루 전 자리로(예전과 같음)
                    ne = frm
                break
        out.append((s, ne, notes))
    out, _ = _settle(out)
    return out


def _settle(trip):
    """되돌린 뒤 같은 루에 둘이면 앞선 주자를 밀어 줌(이동표 그대로 · 밀린 만큼 도착을 바꿈)."""
    ends = {}
    for k, (s, e, n) in enumerate(trip):
        if e in (1, 2, 3):
            ends.setdefault(e, []).append(k)
    trip = list(trip)
    moved = True
    while moved:
        moved = False
        ends = {}
        for k, (s, e, n) in enumerate(trip):
            if e in (1, 2, 3):
                ends.setdefault(e, []).append(k)
        for b in (1, 2, 3):
            ks = ends.get(b, [])
            if len(ks) > 1:
                lead = max(ks, key=lambda k: trip[k][0])               # 더 앞 루에서 시작한 주자가 앞으로
                s, e, n = trip[lead]
                trip[lead] = (s, b + 1 if b < 3 else H, n)
                moved = True
                break
    return trip, 0


# ───────────────────────────────────────── 실책 목록
def errors_of(R):
    """타석 표 R → 실책 줄들(종류 · 글(묶음) · 포지션). 한 실책 = 괄호 글 하나((A 포구 실책) 등) — 같은 실책으로 움직인
    괄호 없는 '실책으로 …' 글은 그 실책에 묶음. 타자 출루 · 포스 송구 놓침의 뒤따른 진루는 그 실책에 들어감.
    포일 = 공 하나(`pa_records` 의 pb_groups — 투구 줄마다, 11-14). 낫아웃 포일과 같은 공의 주자 포일 글은 그 한 건에."""
    rows = []
    for i, r in enumerate(R.itertuples(index=False)):
        res = r.result
        kinds = []
        ents = r.pre + r.post
        lead = None
        if "희생플라이" in res and "실책" in res:
            # 희생플라이 실책(9.08⒠⑵ — 뜬공을 떨어뜨렸으나 주자는 득점할 수 있었음) — 안 했다면 타자 아웃, 주자 진루는 실제 그대로(11-08)
            lead = ("희생플라이 실책", (res,), res)
        elif "실책으로 출루" in res or "타격방해로 출루" in res:          # 타격방해 = 포수 실책(규칙 9.16 — 비자책 요소, 11-08)
            lead = ("타자 출루", (res,), res)
        elif "땅볼로 출루" in res and any("실책" in e for e in ents):
            cand = [e for e in r.post + r.pre if "실책" in e]
            # 포스를 놓친 실책 = 타자가 아닌 주자의 실책 진루 글(11-08 — 예전엔 타자주자의 송구 실책 진루 글을 집어
            #   같은 실책을 두 번 지우고 서로 되돌린 경우가 있었음, 예: 2026-07-23 한화@KIA 33타석)
            #   타자가 아닌 주자의 실책 글이 없으면(포스는 됐고 타자주자만 실책으로 더 감) 포스 놓침이 아님 → 아래 '진루' 로.
            #   괄호(누구 실책인지)가 있는 글만 — 괄호 없는 '실책으로 홈인' 은 다른 실책(송구 실책 등)에 딸린 진루
            #   (예: 2026-10-04 두산@삼성 75타석 — 포스는 됐고 송구 실책 하나로 타자 · 3루주자가 감, 공식 실책 1).
            other = [e for e in cand if (_ENT.match(e) and _ENT.match(e).group(2) != r.batter_name) and _PAREN_ERR.search(e)]
            if other:
                e0 = other[0]
                lead = ("포스 송구 놓침", (e0,), e0)

        if lead:
            kinds.append(lead)
        pb_groups = list(getattr(r, "pb_groups", None) or [])
        if re.search(r"낫\s?아웃\s*포일", res):          # 스트라이크 낫아웃 포일 — 포수 몫, 안 했다면 삼진 아웃
            last = tuple(getattr(r, "pb_last", None) or ())          # 같은 공에 포일로 움직인 주자 글 — 같은 포일 한 건(11-14)
            kinds.append(("포일", (res,) + last, res))
            pb_groups = [g for g in pb_groups if not set(g) <= set(last)] if last else pb_groups
        if r.foul_err:
            kinds.append(("파울 플라이", (r.foul_err,), r.foul_err))
        lead_par = set()
        if lead:
            m = _PAREN_ERR.search(lead[2])
            if m:
                lead_par.add(m.group(1))
            elif lead[0] == "타자 출루" and fielder_pos(lead[2]):
                # 결과 글에 괄호가 없으면(KBO 정정을 반영해 고친 글 등) 같은 야수의 주자 진루 실책 괄호는 같은 실책으로 묶음
                #   (11-08 — 2026-07-29 롯데@한화 심우준: KBO 정정 '전민재 실책 0→1' 인데 두 개로 셌음)
                for e in ents:
                    m2 = _PAREN_ERR.search(e)
                    if m2 and fielder_pos(e) == fielder_pos(lead[2]):
                        lead_par.add(m2.group(1))
                        j = kinds.index(lead)
                        lead = (lead[0], lead[1] + (e,), lead[2])
                        kinds[j] = lead
                        break
        # 포일 — 공(투구 줄)마다 한 건(11-14 — 예전엔 이어진 글 묶음)
        for g in pb_groups:
            kinds.append(("포일", g, g[0]))
        # 진루 실책 — 괄호 글마다 한 실책
        errs = [e for e in ents if "실책" in e and (not lead or e not in lead[1])]
        groups, loose = {}, []
        # 주루방해 진루 — 공식 기록은 방해한 야수의 실책(9.12⒜⑴(F)) · 비자책 요소(9.16). 글에 야수가 없어 '(주루방해)' 한 묶음(11-08)
        obs = [e for e in ents if "주루방해" in e and "실책" not in e]
        if obs:
            groups["(주루방해)"] = obs
        for e in errs:
            m = _PAREN_ERR.search(e)
            if m:
                if m.group(1) in lead_par:
                    continue
                groups.setdefault(m.group(1), []).append(e)
            else:
                loose.append(e)
        res_par = _PAREN_ERR.search(res) if not lead else None              # 예: '중견수 희생플라이 (중견수 실책)'
        if res_par and loose and res_par.group(1) not in groups:
            groups[res_par.group(1)] = []
            res_key = res_par.group(1)
        else:
            res_key = None
        if loose and not lead:
            if res_key:                                  # 결과 줄의 실책이 주자를 더 보냄
                groups[res_key].extend(loose)
            elif groups:                                   # 괄호 없는 글 → 그 뒤(없으면 앞) 가장 가까운 괄호 실책
                keys = list(groups)
                for e in loose:
                    pos_e = ents.index(e)
                    after = [k for k in keys if ents.index(groups[k][0]) > pos_e]
                    groups[after[0] if after else keys[-1]].append(e)
            else:
                groups["(괄호 없음)"] = loose
        for k, g in groups.items():
            shown = res if k == res_key else next((e for e in g if _PAREN_ERR.search(e)), g[0])
            if k == "(괄호 없음)" and ("실패" in res or "실책" in res) and fielder_pos(res):
                shown = res                              # 예: '3루수 포구 실패 내야안타' + '실책으로 2루까지 진루'

            kinds.append(("진루", tuple(g), shown))
        for k, texts, shown in kinds:
            rows.append(dict(i=i, game_id=r.game_id, pa_no=r.pa_no, inning=r.inning, half=r.half, field_team=r.field_team,
                             pitcher_code=r.pitcher_code, 종류=k, 묶음=texts, 글=shown, pos=fielder_pos(shown)))
    return pd.DataFrame(rows)


# ───────────────────────────────────────── 실책 순간 그 자리 야수
_RX_SUB = re.compile(r"^(\S+)\s+(.+?)\s*:\s*(\S+)\s+(.+?)\s*\(으\)로 교체")
_RX_MOV = re.compile(r"^(\S+)\s+(.+?)\s*:\s*(\S+?)\(으\)로 수비위치 변경")
_TEAM = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "히어로즈"}
_FPOS = {k: v for k, v in POS.items() if v >= 1}


def fielders(X, d, raw_dir):
    """실책 표 X(game_id · pa_no · field_team · pos · pitcher_code) → 야수 · 야수코드 · 비고 열을 붙임."""
    import gzip
    import json
    import os
    x = d[d.game_id.isin(set(X.game_id))].sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    subs = {}
    for g, pa, s_, ft, bt in zip(x.game_id, x.pa_no, x.subs, x.field_team, x.bat_team):
        for s in _split(s_):
            subs.setdefault(g, []).append((int(pa), s, ft, bt))
    pit = x.groupby(["game_id", "pa_no"]).agg(n=("pitcher_name", "last"), c=("pitcher_code", "last"))
    out = {}
    for g, E in X.groupby("game_id"):
        try:
            dd = json.load(gzip.open(os.path.join(raw_dir, f"{g}.json.gz"), "rt", encoding="utf-8"))
        except Exception:
            for i in E.index:
                out[i] = (None, None, "원본 없음")
            continue
        inn = dd.get("innings") or {}
        m = dd.get("meta") or {}
        ks = sorted((k for k in inn if str(k).isdigit() and isinstance(inn[k], dict) and inn[k].get("homeLineup")), key=int)
        S = subs.get(g, [])
        firstpos = {}
        for _, s, _, _ in S:
            mm = re.match(r"^(\S+)\s+(.+?)\s*:", s)
            if mm and mm.group(1) in _FPOS and mm.group(1) != "투수" and mm.group(2) not in firstpos:
                firstpos[mm.group(2)] = _FPOS[mm.group(1)]
        code, pos, team_of = {}, {}, {}
        for side in ("home", "away"):
            t = _TEAM.get(m.get(side + "TeamCode"), m.get(side + "TeamCode"))
            code[t], pos[t] = {}, {}
            for k in (ks[0], ks[-1]):
                for b in (inn[k].get(side + "Lineup") or {}).get("batter") or []:
                    code[t].setdefault(b["name"], b.get("pcode"))
                    team_of.setdefault(b["name"], set()).add(t)
            first = {}
            for b in (inn[ks[0]].get(side + "Lineup") or {}).get("batter") or []:      # 선발 = 타순마다 가장 작은 seqno
                o = b.get("batOrder")
                if o not in first or (b.get("seqno") or 99) < (first[o].get("seqno") or 99):
                    first[o] = b
            for b in sorted(first.values(), key=lambda b: 0 if b["name"] in firstpos else 1):
                p = firstpos.get(b["name"]) or _FPOS.get(b.get("posName"))
                if p and p != 1 and p not in pos[t] and b["name"] not in pos[t].values():
                    pos[t][p] = b["name"]

        def which(nm, prefix, ft, bt):
            ts = team_of.get(nm, set())
            if len(ts) == 1:
                return next(iter(ts))
            if prefix in _FPOS:
                for t in ts:
                    if pos.get(t, {}).get(_FPOS[prefix]) == nm:
                        return t
                return ft
            return bt
        j = 0
        for i, e in E.sort_values("pa_no").iterrows():
            pa = int(e.pa_no)
            while j < len(S) and S[j][0] <= pa:
                _, s, ft, bt = S[j]
                j += 1
                m1, m2 = _RX_SUB.match(s), _RX_MOV.match(s)
                if m1:
                    P, A, Q, B = m1.groups()
                    t = which(A, P, ft, bt)
                    team_of.setdefault(B, set()).add(t)
                    for k in [k for k, v in pos.setdefault(t, {}).items() if v == A]:
                        pos[t].pop(k)
                    if Q in _FPOS:
                        pos[t][_FPOS[Q]] = B
                elif m2:
                    P, A, Q = m2.groups()
                    t = which(A, P, ft, bt)
                    for k in [k for k, v in pos.setdefault(t, {}).items() if v == A]:
                        pos[t].pop(k)
                    if Q in _FPOS:
                        pos[t][_FPOS[Q]] = A
            if pd.isna(e.pos):
                out[i] = (None, None, "자리 모름")
                continue
            p = int(e.pos)
            if p == 1:
                r = pit.loc[(g, e.pa_no)] if (g, e.pa_no) in pit.index else None
                out[i] = (r.n, str(int(r.c)) if r is not None else None, "") if r is not None else (None, None, "투수 모름")
                continue
            nm = pos.get(e.field_team, {}).get(p)
            out[i] = (nm, code.get(e.field_team, {}).get(nm), "") if nm else (None, None, "못 찾음")
    X = X.copy()
    X["야수"] = [out[i][0] for i in X.index]
    X["야수코드"] = [None if out[i][1] is None else str(out[i][1]) for i in X.index]
    X["비고"] = [out[i][2] for i in X.index]
    return X


# ───────────────────────────────────────── 2027 직접 판정 자리
def stamp():
    """2027 실책 판정 표 지문(크기 + 수정 시각, 없으면 None) — 저장 이름표에 넣음(`_3_walkoff.stamp` 와 같은 꼴)."""
    try:
        st = os.stat(JUDGE_FILE)
    except OSError:
        return None
    return f"{st.st_size}-{st.st_mtime_ns // 1_000_000_000}"


def judge():
    """2027 실책 판정 표 → {(game_id 글, pa_no 실수, 글): 0/1}. 없으면 빈 dict. 칸 · 값이 틀리면 멈춤."""
    if not os.path.exists(JUDGE_FILE):
        return {}
    j = pd.read_csv(JUDGE_FILE, dtype={"game_id": str, "글": str}, encoding="utf-8-sig")
    miss = [c for c in ("game_id", "pa_no", "글", "실수") if c not in j.columns]
    if miss:
        raise ValueError(f"실책 판정 표에 칸이 없습니다: {miss} — {JUDGE_FILE}")
    v = pd.to_numeric(j["실수"], errors="coerce")
    if not v.isin([0, 1]).all():
        raise ValueError(f"실책 판정 표의 '실수' 칸은 1 또는 0 이어야 합니다 — {JUDGE_FILE}")
    p = pd.to_numeric(j.pa_no, errors="coerce")
    if p.isna().any():
        raise ValueError(f"실책 판정 표에 숫자가 아닌 pa_no 가 있습니다 — {JUDGE_FILE}")
    k = list(zip(j.game_id.astype(str), p.astype(float), j["글"].astype(str)))
    if len(set(k)) != len(k):
        raise ValueError(f"실책 판정 표에 같은 실수(경기 · 타석 · 글)가 두 번 있습니다 — {JUDGE_FILE}")
    return dict(zip(k, v.astype(int)))


# ───────────────────────────────────────── 한 번에
def _val(RE, outs, ends):
    o = outs + sum(1 for e in ends if e == O)
    r = sum(1 for e in ends if e == H)
    if o >= 3:
        return r
    b = sum(v for k, v in ((1, 1), (2, 2), (3, 4)) if k in ends)
    return RE[o * 8 + b] + r


def build(d, season, raw_dir, pa_re=None, re_tab=None, verbose=True):
    """그 시즌 실수(실책 + 포일) 한 줄씩 — 종류 · 글 · 포지션 · 야수 · (a) 다시 짠 비자책 실점 · (b) 실책 순간 기대 실점.
    pa_re / re_tab = `_3_re24.pa_states` · `re_table`(없으면 그 시즌으로 만듦 — 2번 13부 리그 표와 같음)."""
    if pa_re is None:
        pa_re = RE24.pa_states(d, season=str(season), verbose=False)
    if re_tab is None:
        re_tab = RE24.re_table(pa_re, verbose=False)
    REd = re_tab.RE.to_dict()
    R = pa_records(d, season)
    ev = pa_re[pa_re.season.astype(str) == str(season)][["game_id", "pa_no", "evt", "runs_scored_on_pa"]]
    R = R.merge(ev, on=["game_id", "pa_no"], how="left").sort_values(["game_id", "pa_no"]).reset_index(drop=True)
    R["evt"] = R.evt.fillna("")
    J = judge() if int(str(season)[:4]) >= JUDGE_FROM else {}           # 12-04 사용자 4 — 2027 부터 직접 판정
    used, n_off = set(), 0
    rows, nh, same = [], 0, 0
    for key, h in R.groupby(["game_id", "inning", "half"], sort=False):
        t, _ = trace_half(h)
        nh += 1
        same += replay(t, {}) == int(h.runs_scored_on_pa.fillna(0).sum())
        E = errors_of(h)
        if J and len(E):
            jk = [(str(g), float(p), str(s)) for g, p, s in zip(E.game_id, E.pa_no, E.글)]
            used |= {k for k in jk if k in J}
            keep = np.array([J.get(k, 1) == 1 for k in jk], dtype=bool)
            n_off += int((~keep).sum())
            E = E[keep]
        if not len(E):
            continue
        hh = h.reset_index(drop=True)
        prev, cf, seen = replay(t, {}), {}, set()
        base = prev                       # 다시 짠 득점은 실제(실책 그대로 다시 짠) 득점을 넘지 않음 — 일어나지 않은 득점은 셈하지 않음(9.16, 11-08)
        for e in E.itertuples(index=False):
            i = e.i
            tr = cf.get(i, t[i])
            new = counterfactual(tr, e.종류, e.묶음 if e.종류 in ("진루", "포일") else e.글)
            o0 = int(hh.loc[i, "outs0"])
            b = _val(REd, o0, [x[1] for x in tr]) - _val(REd, o0, [x[1] for x in new])
            if (i, e.종류) in seen:
                b = 0.0
            seen.add((i, e.종류))
            cf[i] = new
            r = min(replay(t, cf), base)
            rows.append({**e._asdict(), "bat_team": hh.loc[i, "bat_team"], "a": prev - r, "b": b})
            prev = r
    X = pd.DataFrame(rows)
    X = fielders(X, d, raw_dir)
    X.attrs["다시 짜기 검사"] = (same, nh)
    if J:
        X.attrs["판정표로 뺀 실수"] = n_off
        nf = sorted(k for k in J if k[0][:4] == str(season)[:4] and k not in used)
        X.attrs["판정표 못 찾은 줄"] = len(nf)                          # 검토 — 2번 45부 셀이 0 이 아니면 알림 CSV 에도 남김
        print(f"  {'⚠️ 경고 — ' if nf else ''}{season} 실책 판정 표(`판정표/실책_판정.csv`) — 실수 아님으로 뺀 것 {n_off}건"
              + (f" · ⚠️ 이 시즌 줄 가운데 자동 실수 목록에서 못 찾은 {len(nf)}줄(경기 · 타석 · 글 확인): {nf[:5]}" if nf else ""))
    if verbose:
        print(f"{season} 실수 {len(X):,}건 — " + " · ".join(f"{k} {v}" for k, v in X.종류.value_counts().items())
              + f" · 야수 못 붙임 {int(X.야수.isna().sum())}건")
        print(f"검사 — 실책 그대로 다시 짠 득점 = 실제 득점인 반이닝 {same:,} / {nh:,} ({same / nh:.1%})")
    return X


def by_player(X):
    """선수마다 — 실수 · (a) 비자책 실점 · (b) 기대 실점 · 종류별 실수(야수를 못 붙인 실수는 빼고 — attrs['못 붙임'] 에 건수)."""
    n_out = int(X.야수.isna().sum())
    X = X[X.야수.notna()]
    g = X.groupby(["field_team", "야수코드", "야수"], dropna=False)
    P = g.agg(실수=("a", "size"), a=("a", "sum"), b=("b", "sum")).reset_index()
    k = X.pivot_table(index=["field_team", "야수코드", "야수"], columns="종류", values="a", aggfunc="size", fill_value=0)
    P = P.merge(k.reset_index(), on=["field_team", "야수코드", "야수"], how="left")
    P = P.rename(columns={"field_team": "팀", "a": "(a) 비자책 실점", "b": "(b) 기대 실점"})
    P = P.sort_values(["(a) 비자책 실점", "(b) 기대 실점"], ascending=False).reset_index(drop=True)
    P.attrs["못 붙임"] = n_out
    return P


def check_official(X, er):
    """팀 · 경기마다 우리 (a) 합 vs 공식 비자책(득점 − 자책, `_4_er.er_table`).
    ⚠️ 공식 쪽 '자책' 은 투수 자책의 합이라 규칙 9.16⒤(반자책점 — 구원투수 자책이지만 팀 자책 아님)만큼 팀 자책보다 큼
       → 이 '공식 비자책' 은 실제 팀 비자책보다 작게 나옴(원본에 팀 자책이 따로 없음, 11-08)."""
    ours = X.groupby(["game_id", "bat_team"]).a.sum().rename("우리")
    e = er.assign(공식=er["득점_원본"] - er["자책득점"]).set_index(["game_id", "팀"])["공식"]
    e.index = e.index.set_names(["game_id", "bat_team"])
    M = pd.concat([e, ours], axis=1).fillna(0)
    M = M[(M.공식 > 0) | (M.우리 > 0) | M.index.isin(ours.index)]
    return M

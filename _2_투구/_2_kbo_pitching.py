"""
KBO 투수 기록 · 공식 박스스코어 추출

수집기가 저장한 raw/*.json.gz 안에는 textRelays 외에
경기별 기록판(homeLineup/awayLineup)이 들어 있습니다.
여기에는 기록원이 판정한 이닝·자책점·실점이 그대로 담겨 있어
텍스트에서 재구성할 필요가 없습니다.

  pitcher: inn, er, run, hit, hr, bb, hbp, kk, wp, ballCount, seqno, pcode
  batter : ab, hit, ... (우리 파싱 결과 검증용)

승 · 패 · 세이브 · 홀드는 KBO 게임센터 리뷰(공식) 투수 표의 '결과' 를 선수 코드로 붙여 씁니다(11-12, `_2_kbo_decisions.KBO_DEC`).
리뷰 페이지가 아직 없는 경기만 예전 방식 — 승 · 패는 meta 의 winPitcherName / losePitcherName(이름, 같은 팀 동명이인은 DECISION_FIX),
세이브 · 홀드는 야구규칙대로 계산. 어느 쪽인지는 열 dec_src('KBO' · '이름').

사용:
    import kbo_pitching as P
    box = P.build_boxscores("raw")           # 경기×투수 단위 (몇 분)
    box.to_csv("박스스코어_투수.csv", index=False, encoding="utf-8-sig")
    P.run_all(box, base_dir=".")
    # KBO 리뷰 페이지(공식페이지/전경기/)를 새로 받았으면 공식 결과 표를 다시 만듦(경기 3,677개 약 5분):
    P.write_kbo_decisions("공식페이지/전경기", "raw")
"""

import os
import re
import gzip
import json
import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _4_adjusted as _adj        # 11-22 — 평균자책 · WHIP 반올림은 `_4_adjusted.kbo_rate` 하나로(9.21[주] · 분수 그대로)
from _2_kbo_decisions import KBO_DEC

# ---------------------------------------------------------------- 이닝 변환
def inn_to_outs(v):
    """'6.0' → 18, '3.2' → 11. 소수부는 1/3 이닝 단위(0,1,2)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 0
    t = str(v).strip()
    if not t or t in ("None", "nan"):
        return 0
    if "." in t:
        whole, frac = t.split(".", 1)
        frac = frac[:1] or "0"
    else:
        whole, frac = t, "0"
    try:
        return int(whole) * 3 + int(frac)
    except ValueError:
        return 0


def outs_to_inn(o):
    """18 → '6.0'. 표시용."""
    return f"{o // 3}.{o % 3}"


# ------------------------------------------------------- 원본에서 기록판 추출
PITCH_KEYS = ["inn", "er", "run", "hit", "hr", "bb", "hbp", "kk", "wp",
              "ballCount", "seqno", "pcode", "name"]
# 'pa' 는 기록원이 계산해 둔 공식 타석입니다. 이게 있으면 타수 대신 타석으로
# 바로 대조할 수 있어, 희생번트·희생플라이 때문에 타수가 어긋나는 걸 피합니다.
BAT_KEYS = ["pa", "ab", "hit", "bb", "hbp", "so", "hr", "rbi", "run", "sb",
            "batOrder", "seqno", "pcode", "name"]


def _load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _score_track(obj):
    """중계 글 줄마다 (seqno, 공격 쪽 'home'/'away', 그때 마운드 투수 코드, 홈 점수, 원정 점수, 줄 종류) — seqno 순서(11-22).
    공격 쪽 = textRelays[].homeOrAway('1' = 홈 공격), 투수 = currentGameState.pitcher(수비 팀 투수).
    12-02 — 줄 종류(textOptions[].type 글자)를 같이 돌려줌: 반이닝 머리 줄('0' — "8회말 LG 공격")의 투수 코드는 그때 마운드 투수가 아니고(원본 전 경기의
    약 76 % 가 그 팀의 경기 마지막 투수), 타자 소개 줄('8')은 투수 교체 줄 바로 앞이면 교체 전 투수가 남음 → `decide_917` 이 이 두 종류를 빼고 봄(`_threw`)."""
    ev = []
    for inn in (obj.get("innings") or {}).values():
        for tr in (inn or {}).get("textRelays") or []:
            side = "home" if str(tr.get("homeOrAway")) == "1" else "away"
            for o in tr.get("textOptions") or []:
                g = o.get("currentGameState") or {}
                if o.get("seqno") is None or g.get("homeScore") in (None, "") or g.get("awayScore") in (None, ""):
                    continue
                ev.append((float(o["seqno"]), side, str(g.get("pitcher") or ""), int(g["homeScore"]), int(g["awayScore"]), str(o.get("type"))))
    ev.sort()
    return ev


NO_THROW_TYPES = ("0", "8")      # 12-02 사용자 — 투수 코드를 믿지 않는 줄 종류: 반이닝 머리 줄 · 타자 소개 줄(실제로 안 던진 동명이인 코드가 적힘)


def _threw(e):
    """`_score_track` 줄 e 의 투수 코드를 '그때 마운드 투수' 로 봐도 되는가 — 머리 줄 · 타자 소개 줄이 아니면 참."""
    return e[5] not in NO_THROW_TYPES


_RX_917_RUN = re.compile(r"^([123])루주자\s*(.+?)\s*:\s*(.*)$")
_RX_917_PR = re.compile(r"^([123])루주자\s*(.+?)\s*:\s*대주자\s*(.+?)\s*\(으\)로 교체")
_RX_917_ADV = re.compile(r"([123])루까지 진루")
_WALK_COUNTS = {(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)}        # 9.16⒣⑴ — 이 볼카운트에서 바뀌고 타자가 4구면 앞 투수 책임
_PA_T, _RUN_T = ("13", "23"), ("14", "24")


class _Stop917(Exception):
    """반이닝을 더 따라갈 수 없음 — 사유를 들고 올라가 '못 가림' 이 됨(틀리게 고르지 않게)."""


def _bat_kind_917(res):
    """타자 결과 글 → 'hr'(홈런) · 'hit'(안타) · 'bb'(4구) · 'own'(몸에 맞는 볼 · 실책 · 낫아웃 폭투/포일 · 타격방해 — 그 타석 투수 책임으로 출루)
    · 'fc'(땅볼로 출루 · 야수선택 · 병살타로 출루 — 앞 주자가 아웃되며 삶) · 'k'(삼진) · 'out'(그 밖의 아웃) · None(모르는 글)."""
    if re.search(r"낫아웃\s*(폭투|포일)", res):                  # '스트라이크 낫아웃 폭투' — 글에 '출루' 가 없지만 살아 나감
        return "own"
    if "출루" in res:
        return "own" if ("실책" in res or "타격방해" in res) else "fc"
    if "아웃" in res:
        return "k" if ("삼진" in res or "낫 아웃" in res or "낫아웃" in res or "쓰리번트" in res) else "out"
    if "홈런" in res:
        return "hr"
    if re.search(r"1루타|2루타|3루타|내야안타|번트안타", res):
        return "hit"
    if re.search(r"볼넷|4구", res):
        return "bb"
    if "몸에 맞는" in res:
        return "own"
    if "희생플라이" in res:                                     # '희생플라이 (좌익수 실책)' — 실책으로 타자도 삶
        return "own" if "실책" in res else "out"
    return None


def _bat_pitcher_917(H, pa_start, i, kind, res):
    """타자의 책임 투수(9.16⒣). 타석 도중 투수가 바뀌었으면
      ⑴ 바뀔 때 볼카운트가 2-0 · 2-1 · 3-0 · 3-1 · 3-2 이고 타자가 4구 → 앞 투수(자동 고의4구는 구원 투수 — 2022 ~ 26 의 18타석이 모두 그렇게 적힘)
      ⑵ 그 볼카운트였어도 안타 · 실책 · 야수선택 · 포스아웃 · 몸에 맞는 볼로 나가면 구원 투수   ⑶ 그 밖의 볼카운트 → 구원 투수."""
    e = H[i]
    pit = [x for x in H[pa_start:i] if x[2] == "1" and x[3]]
    if not pit or all(x[3] == e[3] for x in pit):
        return e[3]
    ch = [x for x in H[pa_start:i] if x[2] == "2" and x[4].startswith("투수 ") and "투수" in x[4].split(" : ", 1)[-1]]
    if len({x[3] for x in pit} | {e[3]}) != 2 or len(ch) != 1:
        raise _Stop917("타석 도중 투수 교체를 읽지 못함")
    try:
        cnt = (int(ch[0][5]), int(ch[0][6]))
    except (TypeError, ValueError):
        raise _Stop917("타석 도중 교체 — 볼카운트를 읽지 못함")
    if cnt in _WALK_COUNTS and kind == "bb" and "고의" not in res:
        return pit[0][3]
    return e[3]


def _trace_916(H):
    """반이닝 줄 H(`_charged_917` 이 만든 줄) → (plays, 멈춘 사유 또는 None). plays = [{'last': 그 플레이 마지막 줄 seqno, 'dif': 그 줄의 점수 차, 'runs': [(득점 주자, 책임 투수)…]}].
    누상 주자 R(앞선 주자부터 — [이름, 루, 그 주자를 남긴 투수])와 책임 투수 줄 q 를 나란히 들고 감. 9.16⒢ 는 '주자 개개인보다 남긴 주자의 수' 라
    득점은 **앞선 주자부터 책임 줄 앞 칸** 을 씀(누가 홈을 밟았는지가 아니라 몇 번째 득점인지).
      · 타자가 살아 나가면 책임 줄 끝에 그 타석 투수(9.16⒣ — `_bat_pitcher_917`).
      · 야수선택 · 포스아웃으로 타자가 살고 앞 주자가 아웃 → 책임 줄 그대로(9.16⒢ [예2][예3][예5][예6]). 타자주자가 아웃된 주자의 '남긴 투수' 를 이어받음.
        그 플레이에서 주자 둘이 아웃이면 하나만 뺌([주2] '이때는 1을 뺀다').
      · 타자 행위와 관계없는 주자 아웃(도루실패 · 견제사 · 폭투 사이 진루실패 · 삼진 때 도루실패)과 더 가려다 아웃(안타 때 · 한 플레이에서 진루한 뒤 아웃)
        → **그 주자를 남긴 투수의 칸** 하나를 뺌(9.16⒢ [부기] · [예4] · [예7] · [주2]).
      · 타자도 아웃되는 병살(땅볼 병살 · 뜬공 뒤 주자 아웃) → **책임 줄 맨 끝 칸**(가장 늦게 나온 투수 몫)을 뺌 = 앞 투수 몫은 그대로.
        ⚠ 원문 [주2] 는 '남긴 주자가 타자와 함께 병살되면 남긴 주자 수가 준다' 인데, KBO 기록판은 그렇게 적지 않음 — 2022 ~ 26 에 이 차이가 실점에
        드러난 3경기(2022-05-29 삼성@LG 7회초 · 2022-10-05 LG@KIA 7회초 · 2026-08-12 LG@히어로즈 8회말, 모두 만루 투수 → 포수 → 1루수 병살)에서 앞 투수 실점이
        줄지 않았고, 2026-08-12 는 패전도 앞 투수(김진수). 원문대로 하려면 아래 `_drop(…, "dp")` 의 'last' 를 'owner' 로(그러면 이 3경기 실점 · 1경기 패전이 KBO 와 달라짐).
      · 대주자는 원래 주자 자리. 같은 이름 주자가 둘이면 주자 줄의 '몇 루주자' 로 가리고, 그래도 못 가리면 멈춤.
    검산(12-02, 읽기만): 2022 ~ 26 원본 3,677경기 가운데 끝까지 따라간 3,674경기에서 투수별 실점이 기록판(run)과 같은 경기 3,672(다른 2경기 = 2023-08-18 LG@SSG 7회초 · 2026-05-30 롯데@NC 7회말 — 기록원 판단), 패전 있는 3,604경기의 패전 투수는 모두 KBO 와 같음."""
    R, q, plays = [], [], []
    pa_start, i = 0, 0

    def _find(name, base, pool, batter=None, once=False):
        c = [r for r in pool if r[0] == name]
        if len(c) > 1:                                          # 같은 반이닝에 같은 이름 주자 둘 — 주자 줄의 '몇 루주자' 로 가림
            c = [r for r in c if r[1] == base]
            if len(c) == 2 and once and batter is not None and any(r is batter for r in c):
                c = [r for r in c if r is not batter]           # 타자와 같은 루 · 같은 이름이고 그 줄이 하나뿐 — 자리를 비워 줘야 하는 앞 주자의 줄
            if len(c) != 1:
                raise _Stop917(f"같은 이름 주자가 둘 — 가리지 못함({name})")
        if not c:
            raise _Stop917(f"주자 줄의 이름을 누상에서 못 찾음({name})")
        return c[0]

    def _drop(k, how):
        if how == "last":
            j2 = len(q) - 1
        else:                                                   # 'owner' — 그 주자를 남긴 투수의 칸(그 자리 칸이 그 투수면 그 칸)
            j2 = k if q[k] == R[k][2] else (q.index(R[k][2]) if R[k][2] in q else k)
        del q[j2]
        del R[k]

    try:
        while i < len(H):
            e = H[i]
            t = e[4]
            if e[2] == "8":                                     # 타자 소개 줄 = 타석의 첫 줄
                pa_start = i
            elif e[2] == "2":
                pr = _RX_917_PR.match(t)
                if pr:
                    _find(pr.group(2), int(pr.group(1)), R)[0] = pr.group(3)
            if e[2] not in _PA_T + _RUN_T:
                i += 1
                continue
            j = i + 1                                           # 한 플레이 = 타자 결과 줄(있으면) + 딸린 주자 줄
            while j < len(H) and H[j][2] in _RUN_T:
                j += 1
            play = H[i:j]
            bat, res, kind = None, "", None
            if e[2] in _PA_T:
                if " : " not in t:
                    raise _Stop917("타자 결과 줄을 읽지 못함")
                bat, res = (s.strip() for s in t.split(" : ", 1))
                kind = _bat_kind_917(res)
                if kind is None:
                    raise _Stop917(f"모르는 타자 결과({res[:20]})")
            bp = None
            if kind in ("hr", "hit", "bb", "own", "fc"):
                bp = _bat_pitcher_917(H, pa_start, i, kind, res)
                if not bp:
                    raise _Stop917(f"{bat} 타석의 투수 코드가 비어 있음")
            B = [bat, 3 if "3루타" in res else 2 if "2루타" in res else 1, bp] if (bp and kind != "hr") else None
            pool = R + ([B] if B else [])                       # 타자주자도 같은 플레이의 주자 줄에 나옴('1루주자 타자 : 2루까지 진루')
            st, moved = {}, set()
            heads = [x[4].split(":", 1)[0].split() for x in play if x[2] in _RUN_T]      # 주자 줄 머리('1루주자', 이름) — 같은 머리가 몇 줄인지
            for x in play:
                if x[2] not in _RUN_T:
                    continue
                m = _RX_917_RUN.match(x[4])
                if not m:
                    raise _Stop917(f"주자 줄을 읽지 못함({x[4][:20]})")
                r = _find(m.group(2), int(m.group(1)), [p for p in pool if id(p) not in st], B,
                          heads.count(x[4].split(":", 1)[0].split()) == 1)
                if "홈인" in m.group(3):
                    st[id(r)] = "home"
                elif "아웃" in m.group(3):
                    st[id(r)] = "out"
                else:
                    a = _RX_917_ADV.search(m.group(3))
                    if not a:
                        raise _Stop917(f"모르는 주자 줄({m.group(3)[:20]})")
                    r[1] = int(a.group(1))
                    moved.add(id(r))
            # 득점 = 앞선 주자부터(원본의 홈인 줄 순서는 실제 순서가 아님), 타자(홈런 등)는 마지막 — 아웃 처리보다 먼저
            home = [k for k, r in enumerate(R) if st.get(id(r)) == "home"]
            runs = [(R[k][0], q[k]) for k in home]
            for k in reversed(home):
                del R[k], q[k]
            outs = [r for r in R if st.get(id(r)) == "out"]
            for r in [r for r in outs if id(r) in moved]:       # 한 플레이에서 진루한 뒤 아웃 = 더 가려다 아웃
                outs.remove(r)
                _drop(R.index(r), "owner")
            b_st = st.get(id(B)) if B else None
            if kind == "fc" and outs and b_st != "out":
                B[2] = outs[0][2]
                R.remove(outs[0])
                R.append(B)
                for r in outs[1:]:
                    _drop(R.index(r), "last")
                if b_st == "home":
                    runs.append((bat, q[-1]))
                    del R[-1], q[-1]
            else:
                for r in outs:
                    _drop(R.index(r), "last" if kind in ("out", "fc") else "owner")
                if kind == "hr" or b_st == "home":
                    runs.append((bat, bp))
                elif B and b_st != "out":
                    R.append(B)
                    q.append(bp)
            if len(R) != len(q) or len(R) > 3:
                raise _Stop917("누상 주자 수가 맞지 않음")
            plays.append({"last": play[-1][0], "dif": play[-1][7], "runs": runs})
            i = j
    except _Stop917 as s:
        return plays, str(s)
    return plays, None


def _charged_917(obj, seq, win_side):
    """결승 득점(리드를 넘겨주고 다시 못 찾은 그 득점)의 책임 투수 → (투수 코드 또는 None, 사유). 12-02 사용자 "KBO 규칙으로 가리면 되지".
    seq = `_score_track` 에서 마지막으로 리드가 넘어간 줄의 seqno(그 줄이 든 반이닝을 처음부터 따라감 — `_trace_916`).
    결승 플레이 = 그 반이닝에서 seq 뒤로 처음 리드가 0 이하 → 양수로 넘어가는 플레이. 점수 차는 플레이마다 득점 수로 직접 세고(1회초 선두타자 홈런은
    머리 줄에 이미 1 : 0 이 적혀 있어 줄의 점수만 믿으면 못 찾음), 그 플레이 마지막 줄의 점수와 다르면 고르지 않음.
    한 플레이에 여럿이 득점하면 리드를 넘긴 득점 = (1 − 그 전 점수 차)번째 득점. 줄 모양이 예상과 다르면 None — 틀리게 고르지 않게."""
    L = []
    for ik, inn in (obj.get("innings") or {}).items():
        for tr in (inn or {}).get("textRelays") or []:
            for o in tr.get("textOptions") or []:
                if o.get("seqno") is None:
                    continue
                g = o.get("currentGameState") or {}
                try:
                    dif = int(g["homeScore"]) - int(g["awayScore"])
                    dif = dif if win_side == "home" else -dif
                except (KeyError, TypeError, ValueError):
                    dif = None
                L.append((float(o["seqno"]), (str(ik), str(tr.get("homeOrAway"))), str(o.get("type")), str(g.get("pitcher") or ""),
                          str(o.get("text") or "").strip(), g.get("ball"), g.get("strike"), dif))
    L.sort(key=lambda e: e[0])
    k = next((i for i, e in enumerate(L) if e[0] == seq), None)
    if k is None:
        return None, "결승 득점 줄을 찾지 못함"
    H = [e for e in L if e[1] == L[k][1]]                       # 그 반이닝 전체(줄 순서)
    prev = [e for e in L if e[0] < H[0][0] and e[2] in _PA_T + _RUN_T and e[7] is not None]
    lead = prev[-1][7] if prev else 0                           # 반이닝을 시작할 때 점수 차(이긴 팀 기준) = 앞 반이닝 마지막 플레이 줄
    plays, err = _trace_916(H)
    for p in plays:
        after = lead + len(p["runs"])
        if p["last"] >= seq and lead <= 0 < after:
            if p["dif"] != after:
                return None, f"결승 플레이의 득점 수({len(p['runs'])})와 줄의 점수가 다름"
            who, pc = p["runs"][-lead]
            return (pc or None), f"결승점 주자 {who}"
        lead = after
    return None, (err or "결승 플레이를 그 반이닝에서 찾지 못함")


def decide_917(obj, col, win_side, cands, starter_outs):
    """같은 팀 동명이인 가운데 승(col='W') · 패(col='L') 투수를 규칙 9.17 로 가림(11-22). 원본에 승 · 패 투수는 이름뿐이라 코드가 없음.
    승: 이긴 팀이 마지막으로 리드를 잡은(그 뒤 동점 · 역전 없음) 순간의 그 팀 기록투수(가장 최근에 수비하며 던진 투수, 9.17⒜).
        그 투수가 후보이고, 선발이면 5이닝(15아웃) 이상일 때만(9.17⒝). 아니면 기록원 판단(9.17⒞)이라 못 가림.
    패: 결승점(리드를 넘겨주고 다시 못 찾은 그 득점)을 책임지는 투수(9.17⒠ '자기 실점 때문에' — 책임 주자 9.16⒢ · 볼카운트 9.16⒣ 로 `_charged_917` 이 가림, 12-02).
        그 투수가 후보가 아니거나 반이닝 줄을 끝까지 못 따라가면 못 가림(사유가 '확인 필요' 에 남음).
    cands = 후보 pcode(문자열) 목록, starter_outs = {pcode: 아웃 수}(선발만). 반환 (pcode 또는 None, 사유)."""
    ev = _score_track(obj)
    if not ev:
        return None, "중계 글 없음"
    lead = lambda e: (e[3] - e[4]) if win_side == "home" else (e[4] - e[3])
    j = max((i for i, e in enumerate(ev) if lead(e) <= 0), default=-1)
    if j + 1 >= len(ev):
        return None, "결승 리드를 찾지 못함"
    k = j + 1                                                   # 마지막으로 리드를 잡은 줄
    if col == "W":
        rec = next((e[2] for e in reversed(ev[:k + 1]) if e[1] != win_side and e[2] and _threw(e)), None)
        if rec is None:                                         # 그 팀이 아직 수비하기 전(1회초)에 리드 — 기록투수는 그 팀 선발(다음에 처음 던지는 투수)
            rec = next((e[2] for e in ev[k:] if e[1] != win_side and e[2] and _threw(e)), None)      # 12-02 — 머리 줄의 코드(그 팀의 경기 마지막 투수일 때가 많음)를 집지 않게
        if rec not in cands:
            return None, f"리드 시점 기록투수 {rec} 가 후보가 아님(9.17⒞ 기록원 판단)"
        if rec in starter_outs and starter_outs[rec] < 15:
            return None, f"리드 시점 기록투수 {rec} 가 5이닝 미만 선발(9.17⒝ — 기록원 판단)"
        return rec, "9.17 리드 시점 기록투수"
    p, why = _charged_917(obj, ev[k][0], win_side)                        # 12-02 사용자 — 결승점 주자를 내보낸 투수(책임 주자 9.16⒢ · 볼카운트 9.16⒣)
    if p is None:
        return None, why
    if p not in cands:
        return None, f"결승점 주자를 내보낸 투수 {p} 가 후보가 아님({why})"
    return p, f"9.17 결승점 주자를 내보낸 투수({why})"


def _first_inning(obj):
    """기록판은 모든 이닝에 같은 최종값이 실려 있으므로 아무 이닝이나 됩니다."""
    keys = sorted(obj.get("innings", {}), key=lambda x: int(x))
    return obj["innings"][keys[0]] if keys else None



def _pick_files(raw_dir, season=None, regular_only=True):
    """열기 전에 파일명으로 거릅니다.

    build_* 는 원래 raw/ 의 모든 파일(2,091개)을 열어 압축 해제하고 JSON
    파싱까지 한 뒤에야 roundCode·seasonYear 로 걸렀습니다. 한 시즌만
    필요해도 3년치 + 포스트시즌을 전부 읽는 구조였습니다.

    파일명이 '20260328HTSK02026.json.gz' 라 앞 4자리로 연도를 알 수 있어,
    열기 전에 거를 수 있습니다. 2026 한 시즌이면 2,091 -> 약 610개입니다.

    포스트시즌은 gameId 가 '7777...' 로 시작합니다(네이버가 대진 확정 전에
    쓰는 자리표시자). 파일명으로는 연도를 알 수 없지만 정규시즌이 아닌 것은
    확실하므로, regular_only 면 열지 않고 건너뜁니다.
    """
    files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".json.gz"))
    if regular_only:
        files = [f for f in files if not f.startswith("7777")]
    if season is not None:
        want = {str(x) for x in ([season] if isinstance(season, (str, int))
                                 else season)}
        files = [f for f in files if f[:4] in want]
    return files


# 동명이인 승패 수동 확정표 — {game_id: {"W"|"L": pcode}}
#
# 원본 meta 에는 winPitcherName / losePitcherName 만 있고 코드가 없어서,
# 같은 팀에 동명이인이 있으면 이름만으로는 누구인지 못 정합니다.
# 아래는 투구 데이터로 '결승점(승자가 잡고 끝까지 내주지 않은 리드)' 이 난
# 타석을 찾아 그때 마운드에 있었고 실점도 기록된 후보를 고른 결과입니다.
# 근거를 주석에 남겨 뒀으니 다르면 여기만 고치세요.
#
# ⚠️ 원본에서 온 값이 아니라 도출한 값입니다. 결승점 타석과 마운드가
#    일치하고 실점도 있는 경우만 넣었고, 승계주자 때문에 갈리는 3건은
#    비워 뒀습니다(아래 ambiguous_decisions 경고에 남습니다).
DECISION_FIX = {
    # 2025 삼성 이승현 51454(선발) / 60146(불펜)
    "20250326NCSS02025": {"L": "51454"},  # 1회말 데이비슨 2루타 0:0→1:0, 마운드 51454
    "20250501SSSK02025": {"L": "51454"},  # 3회초 최지훈 홈런 1:0→1:2, 마운드 51454
    "20250806SSSK02025": {"L": "60146"},  # 6회초 오태곤 3점홈런 2:1→2:4, 마운드 60146
    "20250906HHSS02025": {"L": "51454"},  # 2회말 이원석 1루타 0:0→1:0, 마운드 51454
    # 2026 한화 박준영 56709 / 52731
    "20260602HHOB02026": {"L": "56709"},  # 3회초 강승호 홈런 0:0→0:1, 마운드 56709
    "20260707NCHH02026": {"L": "56709"},  # 4회말 고준휘 3점홈런 0:0→3:0, 마운드 56709
    # 아래 3건은 승계주자·물려받은 볼카운트가 걸려 자동 판별이 안 되던 것들입니다.
    # 투구 단위로 확인한 뒤 사용자(임정우)가 생년으로 확인해 주셨고, 둘이 일치했습니다.
    #   박준영 56709 = 2002-06-03 생 / 52731 = 2003-03-02 생
    "20260607HHLT02026": {"W": "56709"},  # 9회말 무실점 → 10회초 팀이 7:7→9:7 리드 →
                                          # 10회말까지 마무리. 리드 시점의 기록투수.
    "20260625OBHH02026": {"L": "56709"},  # 4회초 박준순 볼넷·양의지 사구로 1·2루를 만들고
                                          # 교체, 김민석 3루타로 둘 다 홈인(승계주자 실점).
    "20260918SSHH02026": {"L": "52731"},  # 3회초 박승규에게 3볼-0스트라이크를 물려주고 교체,
                                          # 주현상이 볼넷 완성 → 규칙 9.16상 앞 투수 책임.
                                          # 그 주자가 구자욱 2루타 때 홈인(결승점).
    # 2026 삼성 이승현 51454(좌완 · 선발) / 60146(우완 · 불펜)
    "20261004OBSS02026": {"L": "51454"},  # 삼성 0:12 패 — 첫 실점이 결승점. 2회초 세베리노 홈런
                                          # 0:0→1:0, 마운드 51454(선발 4이닝). 사용자(임정우) 확인:
                                          # 패전은 좌완 · 2002년생 이승현 = 51454(투구 기록 throws L).
}


def build_boxscores(raw_dir="raw", season=None, verbose=True):
    """경기별 투수 기록판.

    season 을 주면 파일명으로 먼저 걸러 그 시즌만 읽습니다(권장).
    생략하면 정규시즌 전체를 읽습니다 — 2,000경기 이상이라 느립니다.
    """
    files = _pick_files(raw_dir, season)
    rows, skipped = [], 0

    for i, fn in enumerate(files, 1):
        gid = fn[:-8]
        try:
            obj = _load(os.path.join(raw_dir, fn))
        except Exception:
            skipped += 1
            continue
        g = obj.get("meta") or {}
        if (g.get("roundCode") or "") != "kbo_r":     # 정규시즌만
            continue
        inn = _first_inning(obj)
        if not inn:
            skipped += 1
            continue

        base = {
            "game_id": gid,
            "game_date": g.get("gameDate"),
            "season": str(g.get("seasonYear")),
            "home_team": g.get("homeTeamCode"),
            "away_team": g.get("awayTeamCode"),
            "home_score": g.get("homeTeamScore"),
            "away_score": g.get("awayTeamScore"),
            "win_pitcher": g.get("winPitcherName") or "",
            "lose_pitcher": g.get("losePitcherName") or "",
        }
        for side in ("home", "away"):
            team = base[f"{side}_team"]
            opp = base["away_team" if side == "home" else "home_team"]
            for p in (inn.get(f"{side}Lineup") or {}).get("pitcher") or []:
                r = dict(base)
                r.update({"team": team, "opp": opp, "side": side})
                for k in PITCH_KEYS:
                    r[k] = p.get(k)
                rows.append(r)

        if verbose and i % 300 == 0:
            print(f"  [{i}/{len(files)}]")

    d = pd.DataFrame(rows)
    if not len(d):
        return d

    # 선수 코드는 문자열로 고정합니다. 박스스코어를 CSV 로 저장했다 다시 읽으면
    # 52731 이 '52731.0' 이 되어, 표시이름 매칭도 DECISION_FIX 대조도 조용히
    # 어긋납니다(둘 다 문자열 비교라 예외가 안 납니다).
    d["pcode"] = _nc.code_str(d["pcode"]).values

    d["outs"] = d["inn"].map(inn_to_outs)
    d["ip"] = d["outs"] / 3.0
    for c in ("er", "run", "hit", "hr", "bb", "hbp", "kk", "wp",
              "ballCount", "seqno", "home_score", "away_score"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(int)

    d["team_score"] = np.where(d.side == "home", d.home_score, d.away_score)
    d["opp_score"] = np.where(d.side == "home", d.away_score, d.home_score)
    d["role"] = np.where(d.seqno == 1, "선발", "구원")

    # 승리투수는 이긴 팀에서만, 패전투수는 진 팀에서만 찾습니다.
    # 이름만으로 매칭하면 양 팀에 동명이인이 있을 때 둘 다 잡혀
    # 팀 승수가 실제 승수보다 많아집니다.
    won = d.team_score > d.opp_score
    lost = d.team_score < d.opp_score
    d["W"] = ((d["name"] == d["win_pitcher"]) & won).astype(int)
    d["L"] = ((d["name"] == d["lose_pitcher"]) & lost).astype(int)

    # ⚠️ 같은 팀 안에 동명이인이 있으면 위 이름 매칭으로 둘 다 잡힙니다.
    #    원본 meta 에는 winPitcherName 만 있고 코드(pcode)가 없습니다.
    #    2024~2026 실측: 승 8건 · 패 7건이 두 명에게 동시에 붙어
    #    리그 승 합 2039 / 패 합 2038 (실제 경기 2,078, 결정 2,031),
    #    2024 삼성 이승현이 19승으로 집계됐습니다(실제 12승).
    #    순서(11-22): ① DECISION_FIX(사용자가 확인한 건) ② 규칙 9.17(`decide_917` — 중계 글의 점수 · 마운드 투수 코드로
    #    리드 시점 기록투수 · 결승 득점 때 투수) ③ 그래도 못 가리면 **아무에게도 주지 않고 '확인 필요'**
    #    (ambiguous_decisions 에 사유와 함께). 11-22 전에는 ② 대신 '선발이 5이닝 이상이면 선발승' 이었는데, 선발이 5이닝을
    #    던지고도 리드를 못 잡은 경기(예: 2024-05-09 KIA@삼성 — 51454 6이닝, 승은 60146)에서 틀린 쪽에 승을 붙였음.
    #    원본에 승 · 패 투수 코드가 있는지 확인함(11-22): meta 의 winPitcherName · losePitcherName 뿐이고, 기록판 투수 줄에도 승 · 패 칸이 없음.
    d.attrs["ambiguous_decisions"] = []
    for col in ("W", "L"):
        n = d.groupby("game_id")[col].transform("sum")
        amb = (d[col] == 1) & (n > 1)
        if not amb.any():
            continue
        keep = pd.Series(False, index=d.index)
        for gid, g in d[amb].groupby("game_id"):
            fix = DECISION_FIX.get(gid, {}).get(col)
            _hit = g.pcode == _nc.code_str(pd.Series([fix])).iloc[0] if fix else None
            if fix is not None and _hit.any():
                keep.loc[g.index[_hit][0]] = True
                continue
            win_side = g.side.iloc[0] if col == "W" else ("away" if g.side.iloc[0] == "home" else "home")
            starter_outs = {p: o for p, o, s in zip(g.pcode, g.outs, g.seqno) if s == 1}
            try:
                _obj = _load(os.path.join(raw_dir, gid + ".json.gz"))
            except Exception as e:                     # 원본을 못 읽으면 확인 필요로
                _obj, pick, why = None, None, f"원본을 읽지 못함 — {type(e).__name__}"
            else:
                if not isinstance(_obj, dict):         # 내용이 비어 있는 원본(null 등) — 앞 경기 값이 남지 않게
                    _obj, pick, why = None, None, "원본 내용이 비어 있음"
            if _obj is not None:
                try:
                    pick, why = decide_917(_obj, col, win_side, list(g.pcode), starter_outs)
                except Exception as e:                 # 12-02 사용자 — 승 · 패 판정 함수의 뜻밖의 오류도 그 경기만 '못 가림'(1번 코드 셀 26 경고 줄 + CSV), 1번은 끝까지 돎
                    pick, why = None, f"승 · 패 판정 함수의 뜻밖의 오류 — {type(e).__name__}: {e}"
            if pick is not None:
                keep.loc[g.index[g.pcode == pick][0]] = True
            else:
                d.attrs["ambiguous_decisions"].append(
                    {"game_id": gid, "구분": col, "이름": g["name"].iloc[0], "확인 필요": why,
                     "후보": list(zip(g.pcode, g.outs, g.seqno))})
        d.loc[amb & ~keep, col] = 0
    # ⚠️ 집계 키가 이름이면 같은 팀 동명이인 두 명이 한 행으로 합쳐집니다.
    #    2024 삼성 이승현: 51454 선발 87.1이닝 9승 · 60146 불펜 60.1이닝 3승 이
    #    '68경기 147.2이닝 12승' 한 줄이 되어 두 사람이 한 사람이 됐습니다.
    #    타자 쪽(_1_naver_batters)은 이미 코드 뒷자리를 붙여 나눕니다
    #    (박준영(2731) / 박준영(6709)). 여기도 같은 규칙을 씁니다.
    #    승패 판정은 원본의 winPitcherName 과 맞춰야 하므로 **위에서 끝낸 뒤**
    #    표시 이름을 바꿉니다 — 순서를 바꾸면 이름이 안 맞아 승패가 0 이 됩니다.
    # 11-12 — KBO 리뷰 페이지가 있는 경기는 승 · 패를 KBO 공식 결과(선수 코드)로 덮어씀. 이름 매칭 · 동명이인 문제 없음.
    _kd = d.game_id.map(KBO_DEC)
    _has = _kd.notna()
    d["kbo_dec"] = [(k or {}).get(c, "") if isinstance(k, dict) else "" for k, c in zip(_kd, d.pcode)]
    d["dec_src"] = np.where(_has, "KBO", "이름")
    d.loc[_has, "W"] = (d.kbo_dec == "승")[_has].astype(int)
    d.loc[_has, "L"] = (d.kbo_dec == "패")[_has].astype(int)
    d.attrs["ambiguous_decisions"] = [a for a in d.attrs["ambiguous_decisions"] if a["game_id"] not in KBO_DEC]

    _lab = _nc.labels(d, cols=("pcode", "name"))
    d["name_raw"] = d["name"]
    d["name"] = d["pcode"].map(_lab).fillna(d["name"])

    if verbose and d.attrs["ambiguous_decisions"]:
        print(f"⚠ 확인 필요 — 동명이인으로 승패를 가릴 수 없는 경기 "
              f"{len(d.attrs['ambiguous_decisions'])}건 — 해당 승/패는 비워 뒀습니다(DECISION_FIX 에 지정)")
        for a in d.attrs["ambiguous_decisions"][:5]:
            print(f"    {a['game_id']} {a['구분']} {a['이름']} {a['후보']} — {a.get('확인 필요', '')}")
    # 퀄리티스타트: 선발 6이닝 이상 3자책 이하
    d["QS"] = ((d.role == "선발") & (d.outs >= 18) & (d.er <= 3)).astype(int)

    if verbose:
        print(f"경기 {d.game_id.nunique():,}  등판 {len(d):,}  "
              f"건너뜀 {skipped}")
    return d


# ------------------------------------------------------------ 세이브 · 홀드
def appearance_states(pitch_df):
    """투구 단위 CSV 에서 각 투수의 등판·강판 시점 상태를 뽑습니다.

    박스스코어만으로는 '등판했을 때 몇 점 차였나' 를 알 수 없어
    세이브·홀드를 제대로 판정할 수 없습니다. 투구 데이터에는
    매 투구의 점수가 있으므로 등판 시점 리드를 정확히 알 수 있습니다.

    반환 컬럼: game_id, pitcher_name, field_team, entry_inning,
              entry_lead, entry_runners, exit_lead, min_lead, runs_while, left_runners, left_charged, finished

    exit_lead · runs_while (11-14) — 투구 줄의 점수는 **그 공을 던지기 전** 점수라, 물러난 때의 점수는
    그 투수의 마지막 줄이 아니라 **다음 투수의 첫 줄**(마지막 투수는 경기 최종 점수)에서 읽습니다.
    exit_lead = 물러난 때의 리드, runs_while = 그 투수가 던지는 동안 들어온 점수.
    min_lead = 던지는 동안 가장 작았던 리드(0 이하면 리드를 지키지 못함).
    left_runners = 이닝 도중에 물러나며 남긴 주자 수(같은 이닝에 올라온 다음 투수의 첫 줄 주자 수).
    left_charged = 물러난 뒤 그 이닝에 들어온 그 투수 책임 주자의 수, left_tied = 물러날 때 루에 남긴 자기 책임 주자가
    동점 · 역전 득점을 했나(`_left_charged`). 표창규정 12조 3항 단서용.
    """
    d = pitch_df
    need = ["game_id", "pitcher_name", "field_team", "away_score", "home_score",
            "bat_team", "home_team", "inning"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise KeyError(f"컬럼 없음: {miss}")

    d = d.copy()
    order = "pa_no" if "pa_no" in d.columns else "inning"
    d = d.sort_values(["game_id", order])
    # 수비팀(=투수팀) 기준 점수차
    d["_pit_score"] = np.where(d.field_team == d.home_team, d.home_score, d.away_score)
    d["_opp_score"] = np.where(d.field_team == d.home_team, d.away_score, d.home_score)
    d["_lead"] = pd.to_numeric(d._pit_score, errors="coerce") - \
                 pd.to_numeric(d._opp_score, errors="coerce")

    # 등판 시점 루상 주자 수. on_1b/2b/3b 는 0/1 이 아니라 그 루에 있는
    # 주자의 타순 번호이므로 >0 으로 점유를 판정합니다.
    base_cols = [c for c in ("on_1b", "on_2b", "on_3b") if c in d.columns]
    if base_cols:
        d["_runners"] = sum(
            (pd.to_numeric(d[c], errors="coerce").fillna(0) > 0).astype(int)
            for c in base_cols)
    else:
        d["_runners"] = 0                 # 컬럼이 없으면 9.19(c)(2) 판정 불가

    # 투수 신원은 코드(pcode)로 — 이름으로 묶으면 같은 팀 동명이인(삼성 이승현
    # 좌완·우완)이 합쳐지고, 박스스코어의 표시이름('이승현(0146)')과도 안 맞아
    # 세이브·홀드 판정에서 빠집니다. 코드 열이 없는 CSV 는 이름을 그대로 씁니다.
    if "pitcher_code" in d.columns:
        d["pcode"] = _nc.code_str(d["pitcher_code"]).values
    else:
        d["pcode"] = d["pitcher_name"]
    if "pitch_no_in_pa" in d.columns and order == "pa_no":
        d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = d.groupby(["game_id", "pcode", "field_team"], sort=False)
    d["_inn"] = pd.to_numeric(d.inning, errors="coerce")
    d["_ps"] = pd.to_numeric(d._pit_score, errors="coerce")
    d["_os"] = pd.to_numeric(d._opp_score, errors="coerce")
    st = g.agg(pitcher_name=("pitcher_name", "first"),
               entry_lead=("_lead", "first"),
               entry_runners=("_runners", "first"),
               entry_inning=("_inn", "first"),
               _last_lead=("_lead", "last"), _exit_inn=("_inn", "last"), min_lead=("_lead", "min"),
               _ps_last=("_ps", "last"), _os_first=("_os", "first"),
               _first_idx=(order, "min"),
               _last_idx=(order, "max")).reset_index()
    # 물러난 때의 상대 점수 = 같은 팀 다음 투수가 올라온 때의 상대 점수(마지막 투수 = 최종 점수)
    st = st.sort_values(["game_id", "field_team", "_first_idx"]).reset_index(drop=True)
    if {"final_away_score", "final_home_score"} <= set(d.columns):
        _f = d.groupby(["game_id", "field_team"]).agg(_fa=("final_away_score", "first"), _fh=("final_home_score", "first"),
                                                      _ht=("home_team", "first")).reset_index()
        _f["_os_final"] = pd.to_numeric(np.where(_f.field_team == _f._ht, _f._fa, _f._fh), errors="coerce")
        st = st.merge(_f[["game_id", "field_team", "_os_final"]], on=["game_id", "field_team"], how="left")
    else:
        st["_os_final"] = np.nan
    _nxt = st.groupby(["game_id", "field_team"])._os_first.shift(-1)
    _os_exit = _nxt.where(_nxt.notna(), st._os_final)
    st["exit_lead"] = (st._ps_last - _os_exit).where(_os_exit.notna(), st._last_lead)
    st["runs_while"] = (_os_exit - st._os_first).where(_os_exit.notna(), np.nan)
    # 남긴 주자 · 그 주자의 득점
    _gk = st.groupby(["game_id", "field_team"])
    _same = _gk.entry_inning.shift(-1) == st._exit_inn
    st["left_runners"] = _gk.entry_runners.shift(-1).where(_same, 0).fillna(0).astype(int)
    st["left_charged"] = 0
    st["left_tied"] = False
    _cand = st[(st.left_runners > 0) & (st.exit_lead > 0)]
    if len(_cand) and {"bat_order", "runner_moves"} <= set(d.columns) and len(base_cols) == 3:
        _byg = dict(tuple(d[d.game_id.isin(_cand.game_id.unique())].groupby("game_id", sort=False)))
        for i, r in _cand.iterrows():
            st.at[i, "left_charged"], st.at[i, "left_tied"] = _left_charged(_byg[r.game_id], r.pcode, r.field_team, r._exit_inn)

    # 경기를 끝낸 투수 = 그 경기 마지막 투구의 투수
    last = d.groupby("game_id").tail(1)[["game_id", "pcode"]]
    last = last.rename(columns={"pcode": "_finisher"})
    st = st.merge(last, on="game_id", how="left")
    st["finished"] = (st.pcode == st._finisher).astype(int)
    return st.drop(columns=["_last_idx", "_first_idx", "_finisher", "_last_lead", "_ps_last", "_os_first", "_exit_inn"]
                   + ["_os_final"])


_RX_PUSH = re.compile(r"볼넷|4구|몸에 맞는|타격방해")
_RX_HOME = re.compile(r"([123])루주자\s*([^:|]*?)\s*:[^|]*홈인")


def _left_charged(g, pcode, field_team, inn):
    """표창규정 12조 3항 단서용 — (물러난 뒤 그 이닝에 들어온 그 투수 책임 주자의 수, 물러날 때 루에 남긴 자기 책임 주자가
    동점 · 역전 득점을 했나).

    g = 그 경기 투구 줄(순서대로). 그 반이닝을 처음부터 타석 단위로 따라가며 루 위 주자(루 칸 on_1b · 2b · 3b 의 타순 번호)마다
    책임 투수를 붙입니다 — 타자가 살아 나가면 그 타석의 투수 책임, 단 땅볼 선택수비로 앞 주자가 아웃되고 타자가 살면
    그 타자는 아웃된 주자의 책임 투수에게 넘어갑니다(규칙 9.16(g) — 물려받은 주자가 아웃되면 앞 투수 책임, 자기 주자가
    아웃되면 뒤 투수가 내보낸 타자라도 자기 책임). 득점 = 타석 첫 줄의 루 상황에서 그 타석의 '○루주자 … 홈인'.
    (주자 글은 타석 끝 줄에 모여 적히므로 타석 단위로 봄. 대주자는 타순 번호가 같아 그대로 따라감)"""
    h = g[(g.field_team == field_team) & (g["_inn"] == inn)]
    if not len(h) or pcode not in set(h.pcode):
        return 0, False
    slot = lambda v: int(v) if pd.notna(v) and float(v) > 0 else 0
    cols = [c for c in ("runner_moves_pre", "runner_moves") if c in h.columns]
    pas = [x for _, x in h.groupby("pa_no", sort=False)] if "pa_no" in h.columns else [h]
    resp, n, tied, own_exit, seen, nm_of = {}, 0, False, None, False, {}
    for k, pa in enumerate(pas):
        r0 = pa.iloc[0]
        cur = pa.pcode.iloc[-1]                                  # 그 타석을 끝낸 투수
        bases = {1: slot(r0.on_1b), 2: slot(r0.on_2b), 3: slot(r0.on_3b)}
        seen = seen or bool((pa.pcode == pcode).any())
        if own_exit is None and seen and not (pa.pcode == pcode).any():
            own_exit = {sl for sl in bases.values() if sl and resp.get(sl) == pcode}   # 물러날 때 루에 있던 자기 책임 주자
        lead = r0["_lead"]
        res_pa = str(pa.pa_result.dropna().iloc[-1]) if "pa_result" in pa.columns and pa.pa_result.notna().any() else ""
        for sl in bases.values():
            if sl and sl not in resp:
                resp[sl] = pa.pcode.iloc[0]                      # 승부치기 주자 등 — 처음 보는 주자
        scored = set()
        for _, r in pa.iterrows():
            for c in cols:
                t = r[c]
                if not isinstance(t, str):
                    continue
                rb = {1: slot(r.on_1b), 2: slot(r.on_2b), 3: slot(r.on_3b)}       # 그 줄의 루 상황(타석 도중 도루 뒤)
                for b, _nm in sorted(set(_RX_HOME.findall(t)), reverse=True):
                    a, z = bases[int(b)], rb[int(b)]                             # 타석 첫 줄 · 그 줄 — 이름이 맞는 쪽, 없으면 타석 첫 줄
                    sl = z if (z and (not a or (nm_of.get(z) == _nm and nm_of.get(a) != _nm))) else a
                    if not sl or (nm_of.get(sl) != _nm and _nm in nm_of.values()):      # 한 타석에 두 번 움직인 주자(진루 뒤 실책으로 홈인 등) — 이름으로
                        sl = next((k_ for k_, v_ in nm_of.items() if v_ == _nm and k_ in resp), sl)
                    scored.add(sl)
                    lead -= 1
                    if resp.get(sl) == pcode and r.pcode != pcode:
                        n += 1
                    if own_exit and sl in own_exit and lead in (0, -1):
                        tied = True
                    # 밀어내기(만루에서 볼넷 · 사구 등)로 들어온 동점 · 역전 주자 — 1 · 2루를 채운 두 주자가 모두 남긴 자기 책임 주자면
                    # 3루 주자가 물려받은 주자여도 자기 주자들 때문에 밀려 들어온 것으로 봄(2025-04-20 롯데 정현수)
                    if own_exit and lead in (0, -1) and int(b) == 3 and all(bases.values()) and _RX_PUSH.search(res_pa) \
                            and bases[1] in own_exit and bases[2] in own_exit:
                        tied = True
        if k + 1 < len(pas):
            n0 = pas[k + 1].iloc[0]
            nxt = {slot(n0.on_1b), slot(n0.on_2b), slot(n0.on_3b)} - {0}
            res = str(pa.pa_result.dropna().iloc[-1]) if "pa_result" in pa.columns and pa.pa_result.notna().any() else ""
            gone = (set(bases.values()) - {0}) - nxt - scored
            bs = slot(r0.bat_order)
            if bs in nxt and "batter_name" in pa.columns:
                nm_of[bs] = str(r0.batter_name).strip()
            if bs in nxt and bs not in set(bases.values()):
                if gone and ("땅볼로 출루" in res or "야수선택" in res or "포스아웃" in res):
                    resp[bs] = resp.get(max(gone, key=lambda x: [v for v in (3, 2, 1) if bases[v] == x][0]), cur)   # 앞선 주자가 아웃된 것으로
                else:
                    resp[bs] = cur
            for sl in gone | scored:
                if sl != bs:
                    resp.pop(sl, None)
    return n, tied


def _save_qualified(entry_lead, entry_runners, outs):
    """규칙 9.19(c) — 아래 셋 중 하나면 세이브 요건 충족.

      (1) 3점 이하 리드로 등판해 최소 1이닝 투구
      (2) 루상 주자·상대 타자·그 다음 타자가 득점하면 동점이 되는 상황에서 등판
      (3) 최소 3이닝 투구

    (2) 는 '동점주자가 루상·타석·대기타석에 있음' 을 뜻합니다.
    리드를 L, 루상 주자를 R 이라 하면 동점까지 L 점이 필요하고
    루상 R명 + 타자(R+1번째) + 대기타자(R+2번째) 가 잠재 득점이므로
    조건은 L <= R + 2 입니다.
    """
    if entry_lead is None or pd.isna(entry_lead) or entry_lead <= 0:
        return False
    if entry_lead <= 3 and outs >= 3:                 # (1)
        return True
    if entry_lead <= entry_runners + 2:               # (2)
        return True
    if outs >= 9:                                     # (3)
        return True
    return False


def add_save_hold(box, pitch_df=None, hold_min_outs=1, verbose=True):
    """야구규칙 9.19(세이브) · KBO 표창규정 제12조(홀드) 에 따라 계산.

    pitch_df 를 넘기면 등판 시점 점수차·주자 상태로 정확히 판정합니다(권장).
    넘기지 않으면 최종 점수차로 근사하며 주자 상태를 알 수 없어
    9.19(c)(2) 가 적용되지 않습니다.

    세이브: 승리팀 구원투수가 경기를 끝냈고(그 팀의 마지막 투수) 승리투수가 아니며 ⅓이닝 이상 던졌고
            _save_qualified() 의 세 조건 중 하나를 충족.
    홀드:   구원투수가 세이브 요건을 갖춘 채 등판해 경기를 끝내지
            않고 리드를 지킨 채 물러난 경우 (표창규정 12조 1항
            "세이브규정에 준해 해당 조건을 갖추면서 도중에 물러난 투수").
            뒤 투수가 동점 · 역전을 허용해도(팀이 져도) 홀드는 남습니다(11-14 — 예전에는 진 팀을 통째로 건너뜀).

    hold_min_outs
        홀드에 요구할 최소 아웃카운트. 표창규정에는 아웃카운트 하한이
        없고 "세이브규정에 준해" 라고만 되어 있어 해석이 갈립니다.
        1 = 기존 동작(최소 1아웃), 0 = 아웃 없이 강판해도 인정.
        공표 홀드 수와 맞춰 보고 고르세요.

    표창규정 12조 3항 단서(11-14) — '이닝 도중에 주자를 남겨 놓고 물러난 때에는 그 주자가 후속투수에 의해
    동점 및 역전이 되었다면 제외'. KBO 기록(2022 ~ 2026 홀드 3,691개)과 맞춰 본 결과 아래 둘 중 하나면 홀드 없음:
      ㉠ 물러날 때 루에 남긴 **자기 책임 주자**가 동점 또는 역전 득점을 함(`left_tied` — 물려받은 주자는 앞 투수 책임이라 아님).
         단 밀어내기로 들어온 동점 · 역전 주자는 물려받은 주자여도, 1 · 2루를 채운 두 주자가 모두 남긴 자기 책임 주자면 해당
         (11-14 — 2025-04-20 롯데 정현수: KBO 홀드 없음. 자기 주자가 1명뿐이던 2024-07-03 두산 이병헌은 KBO 홀드)
      ㉡ 물러난 뒤 그 이닝에 들어온 자기 책임 주자의 수(`left_charged` — 선택수비로 넘겨받은 타자 포함)가 물러난 때의 리드 이상
    (pitch_df 가 있을 때만)
    리드를 지킨 채 물러남 = 던지는 동안 리드가 한 번도 0 이하가 되지 않음(min_lead > 0) + 물러난 때 리드(exit_lead > 0).

    세이브 요건은 세이브와 똑같이 봅니다(11-14 — `_save_qualified`: 3점 이하 리드는 1이닝 이상, 동점 주자가 루 · 타석 · 대기 타석,
    3이닝 이상). 예전에는 3점 이하 리드면 아웃 하나로도 홀드를 줘서 KBO 보다 많았습니다.
    """
    box = box.sort_values(["game_id", "side", "seqno"]).copy()
    box["SV"] = 0
    box["HLD"] = 0

    st = None
    if pitch_df is not None:
        st = (appearance_states(pitch_df)
              .set_index(["game_id", "pcode"]).sort_index())
        box["pcode"] = _nc.code_str(box["pcode"]).values

    for (gid, side), g in box.groupby(["game_id", "side"], sort=False):
        won = bool(g.team_score.iloc[0] > g.opp_score.iloc[0])   # 세이브는 이긴 팀만, 홀드는 팀이 져도 남음
        final_lead = int(g.team_score.iloc[0] - g.opp_score.iloc[0])
        idx = g.index.tolist()

        for pos, j in enumerate(idx):
            r = box.loc[j]
            if r.role != "구원" or r.W == 1 or ("L" in box.columns and r.L == 1):
                continue
            is_last = (pos == len(idx) - 1)

            if st is not None:
                key = (gid, r["pcode"])
                if key not in st.index:
                    continue
                s_ = st.loc[key]
                if isinstance(s_, pd.DataFrame):
                    s_ = s_.iloc[0]
                entry, exit_ = s_.entry_lead, s_.exit_lead
                runners = int(s_.entry_runners) if "entry_runners" in s_ else 0
                finished = is_last                     # 11-14 — 그 팀의 마지막 투수(강우 콜드 · 자료 끝의 빈 줄 때문에 '경기 마지막 공' 으로는 놓침)
                left = int(s_.left_charged) if "left_charged" in s_ and pd.notna(s_.left_charged) else 0   # 물러난 뒤 들어온 자기 책임 주자
                if "left_tied" in s_ and bool(s_.left_tied):
                    left = 10 ** 6                     # 남긴 자기 책임 주자가 동점 · 역전 득점
                if "min_lead" in s_ and pd.notna(s_.min_lead) and s_.min_lead <= 0:
                    exit_ = 0                          # 던지는 동안 리드를 잃음
            else:
                if not won:
                    continue                           # 등판 · 강판 시점을 모르면 진 팀은 판정 못 함
                entry = exit_ = final_lead
                runners = 0                            # 주자 상태를 알 수 없음
                finished = is_last
                left = 0

            if entry is None or pd.isna(entry) or entry <= 0:
                continue                               # 리드 상황에 등판한 게 아님

            if finished:
                if won and r.outs >= 1 and _save_qualified(entry, runners, r.outs):   # 규칙 9.19(b) — ⅓이닝 이상
                    box.loc[j, "SV"] = 1
            else:
                qualified = _save_qualified(entry, runners, r.outs)
                if qualified and not is_last and r.outs >= hold_min_outs and pd.notna(exit_) and exit_ > 0 and exit_ - left > 0:
                    box.loc[j, "HLD"] = 1

    # 11-12 — KBO 리뷰 페이지가 있는 경기는 세이브 · 홀드도 KBO 공식 결과로(위 계산은 페이지 없는 경기용)
    if "dec_src" in box:
        _k = box.dec_src.eq("KBO")
        box.loc[_k, "SV"] = (box.kbo_dec == "세")[_k].astype(int)
        box.loc[_k, "HLD"] = (box.kbo_dec == "홀드")[_k].astype(int)
    if verbose:
        mode = "등판 시점 기준" if st is not None else "최종 점수 근사"
        _nk = int(box.dec_src.eq("KBO").sum()) if "dec_src" in box else 0
        print(f"세이브 {int(box.SV.sum()):,}  홀드 {int(box.HLD.sum()):,}  ({mode} · KBO 공식 결과 {_nk:,}행)")
    return box


# -------------------------------------------------------------- 시즌 집계
def _col(g, name, default=0):
    """groupby 키로 쓰인 컬럼은 그룹 프레임에서 빠지므로 안전하게 접근."""
    return g[name] if name in g.columns else pd.Series(default, index=g.index)


def _agg(g):
    outs = int(g.outs.sum())
    ip = outs / 3.0
    er, run = int(g.er.sum()), int(g.run.sum())
    h, hr = int(g.hit.sum()), int(g.hr.sum())
    bb, hbp, kk = int(g.bb.sum()), int(g.hbp.sum()), int(g.kk.sum())

    return pd.Series({
        "경기": g.game_id.nunique(),
        "선발": int((_col(g, "role", "") == "선발").sum()),
        "구원": int((_col(g, "role", "") == "구원").sum()),
        "이닝": outs_to_inn(outs),                              # 11-25 사용자 — `IP` 열(round(아웃 / 3, 1) — 6⅓ 이 6.3)은 없애고 이닝 표기(N이닝 1아웃 = N.1 · 2아웃 = N.2)만
        "_outs": outs,                                          # 문턱 · 규정이닝 비교용(아웃 수) — `pitching` · `by_role` 이 쓰고 지움
        "승": int(_col(g, "W").sum()), "패": int(_col(g, "L").sum()),
        "세이브": int(_col(g, "SV").sum()),
        "홀드": int(_col(g, "HLD").sum()),
        "QS": int(_col(g, "QS").sum()),
        "피안타": h, "피홈런": hr, "볼넷": bb, "사구": hbp, "삼진": kk,
        "실점": run, "자책": er, "폭투": int(g.wp.sum()),
        "투구수": int(g.ballCount.sum()),
        "ERA": _adj.kbo_rate(_adj.Fraction(27 * er, int(outs)), 2) if ip else np.nan,      # 11-22 — 자책 × 27 ÷ 아웃(분수 그대로) → 9.21[주] 반올림
        "RA9": _adj.kbo_rate(_adj.Fraction(27 * run, int(outs)), 3) if ip else np.nan,      # 11-25 사용자 — 9이닝당 값도 개수 분수 그대로 → `kbo_rate`(round() 금지, CLAUDE.md 6절 11-22)
        "WHIP": _adj.kbo_rate(_adj.Fraction(3 * (h + bb), int(outs)), 2) if ip else np.nan,
        "K9": _adj.kbo_rate(_adj.Fraction(27 * kk, int(outs)), 3) if ip else np.nan,
        "BB9": _adj.kbo_rate(_adj.Fraction(27 * bb, int(outs)), 3) if ip else np.nan,
        "HR9": _adj.kbo_rate(_adj.Fraction(27 * hr, int(outs)), 3) if ip else np.nan,
        "K/BB": _adj.kbo_rate(_adj.Fraction(kk, bb), 3) if bb else np.nan,
    })


def _qual_ip(box, t):
    """11-25 사용자 — '규정이닝'(규칙 9.22(b): 팀 경기 수 × 1 이닝) · '규정'(아웃 수 ≥ 3 × 규정이닝) 열.
    시즌 중 이적 선수는 모든 팀 합계 아웃을 마지막 소속 팀의 경기 수와 견줌(`_1_qualify` 와 같은 방식) — 그 선수 모든 줄에 같은 값.
    표시만 — 분석 문턱(min_ip)과는 따로. box 에 든 경기만 셈(정규시즌만 넘길 것)."""
    games = box[["season", "game_id", "team"]].drop_duplicates().groupby(["season", "team"]).size()
    b = box.sort_values("game_id", kind="stable")
    last = b.groupby(["season", "name"]).team.last()
    tot = b.groupby(["season", "name"]).outs.sum()
    key = list(zip(t["season"], t["name"]))
    need = [int(games.get((s, last.get((s, n))), 0)) for s, n in key]
    t = t.copy()
    t["규정이닝"] = need
    t["규정"] = [g > 0 and int(tot.get(k, 0)) >= 3 * g for k, g in zip(key, need)]
    return t


def pitching(box, by=("season", "name", "team"), min_ip=30):
    t = box.groupby(list(by)).apply(_agg, include_groups=False).reset_index()
    if tuple(by) == ("season", "name", "team"):
        t = _qual_ip(box, t)
    t = t[t._outs >= min_ip * 3].drop(columns="_outs")      # 11-25 — 문턱은 아웃 수로(예전 round(IP, 1) 은 29⅔ 이 30.0 으로 넘어감)
    t = t.rename(columns={"season": "시즌", "name": "투수", "team": "팀"})
    return t.sort_values("ERA").reset_index(drop=True)


def team_pitching(box):
    return pitching(box, by=("season", "team"), min_ip=0)


def league_pitching(box):
    return pitching(box, by=("season",), min_ip=0)


def by_role(box, min_ip=30):
    """선발/구원 나눠서."""
    t = box.groupby(["season", "name", "team", "role"]).apply(
        _agg, include_groups=False).reset_index()
    t = t[t._outs >= min_ip * 3].drop(columns=["선발", "구원", "_outs"])   # role 이 키라 항상 0 · 11-25 문턱은 아웃 수로
    return t.rename(columns={"season": "시즌", "name": "투수",
                             "team": "팀", "role": "구분"}) \
            .sort_values(["시즌", "구분", "ERA"]).reset_index(drop=True)


# ------------------------------------------------------------------ 일괄 실행
def run_all(box, base_dir=".", pitch_df=None, min_ip=30,
            season_files=True, verbose=True):
    os.makedirs(base_dir, exist_ok=True)
    if "SV" not in box.columns:
        box = add_save_hold(box, pitch_df=pitch_df, verbose=verbose)
    out = {"box": box}

    def _save(tab, fname):
        tab.to_csv(os.path.join(base_dir, fname), index=False, encoding="utf-8-sig")
        if season_files and "시즌" in tab.columns:
            for s_, g_ in tab.groupby("시즌"):
                g_.to_csv(os.path.join(base_dir, f"{fname[:-4]}_{s_}.csv"),
                          index=False, encoding="utf-8-sig")

    jobs = [("선수 투구", pitching(box, min_ip=min_ip), "투구_선수.csv"),
            ("팀 투구", team_pitching(box), "투구_팀.csv"),
            ("리그 투구", league_pitching(box), "투구_리그.csv"),
            ("선발구원", by_role(box, min_ip=min_ip), "투구_선발구원.csv")]

    for label, tab, fname in jobs:
        if not len(tab):
            continue
        _save(tab, fname)
        out[label] = tab
        if verbose:
            print(f"\n{'=' * 60}\n{label}  →  {fname}  ({len(tab):,}행)\n{'=' * 60}")
            for s_, g_ in (tab.groupby("시즌") if "시즌" in tab.columns
                           else [("", tab)]):
                print(g_.head(10).to_string(index=False))

    box.to_csv(os.path.join(base_dir, "박스스코어_투수.csv"),
               index=False, encoding="utf-8-sig")
    return out


# ------------------------------------------------- 타자 기록판 (파싱 검증용)
def build_batter_box(raw_dir="raw", season=None, verbose=True):
    """네이버 공식 타자 기록판. 우리 파싱 결과와 대조하는 데 씁니다.

    season 을 주면 파일명으로 먼저 걸러 그 시즌만 읽습니다(권장).
    """
    files = _pick_files(raw_dir, season)
    rows = []
    for i, fn in enumerate(files, 1):
        gid = fn[:-8]
        try:
            obj = _load(os.path.join(raw_dir, fn))
        except Exception:
            continue
        g = obj.get("meta") or {}
        if (g.get("roundCode") or "") != "kbo_r":
            continue
        inn = _first_inning(obj)
        if not inn:
            continue
        for side in ("home", "away"):
            team = g.get(f"{side}TeamCode")
            for b in (inn.get(f"{side}Lineup") or {}).get("batter") or []:
                r = {"game_id": gid, "season": str(g.get("seasonYear")),
                     "team": team}
                for k in BAT_KEYS:
                    r[k] = b.get(k)
                rows.append(r)
        if verbose and i % 300 == 0:
            print(f"  [{i}/{len(files)}]")

    d = pd.DataFrame(rows)
    for c in BAT_KEYS:
        if c in d.columns and c not in ("name",):
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(int)
    if verbose:
        print(f"타자 기록판 {len(d):,}행")
    return d


def compare_batting(official, ours, season=None, min_ab=100):
    """네이버 공식 타자 기록 vs 우리 파싱 결과 대조.

    official: build_batter_box() 결과
    ours    : kbo_offense.batting(pa, min_pa=0) 결과
    """
    # official 의 team 은 네이버 팀 코드(HH·OB·SS...), ours 의 팀은 한글 이름입니다.
    # 통일하지 않으면 코드와 이름이 같은 KT·LG·NC 세 팀만 병합돼
    # 나머지 일곱 팀이 경고 없이 통째로 빠집니다.
    TEAM_NAME = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데",
                 "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "히어로즈"}
    official = official.copy()
    official["team"] = official["team"].map(lambda x: TEAM_NAME.get(x, x))

    agg = {"공식_안타": ("hit", "sum"), "공식_볼넷": ("bb", "sum"),
           "공식_삼진": ("so", "sum"), "공식_홈런": ("hr", "sum"),
           "공식_타수": ("ab", "sum")}
    if "pa" in official.columns:
        agg["공식_타석"] = ("pa", "sum")
    # 11-25 사용자 — 우리 타자 표가 선수 코드로 묶이므로(동명이인) 양쪽에 코드가 있으면 코드로 맞춤. 없으면 예전처럼 이름으로
    by_code = "pcode" in official.columns and "batter_code" in ours.columns
    if by_code:
        official["batter_code"] = _nc.code_str(official["pcode"]).fillna("").astype(str).values
        o = official.groupby(["season", "batter_code", "team"]).agg(**agg).reset_index()
        o = o.rename(columns={"season": "시즌", "team": "팀"})
    else:
        o = official.groupby(["season", "name", "team"]).agg(**agg).reset_index()
        o = o.rename(columns={"season": "시즌", "name": "타자", "team": "팀"})
    # 공식 기록판에는 대주자·대수비처럼 타석이 0 인 선수가 그대로 행으로
    # 들어갑니다. 우리 쪽에는 아예 없는 사람이라 '병합 실패' 로 세면
    # 경고 숫자가 수백 명으로 부풀어 진짜 문제를 덮습니다.
    o = o[o.get("공식_타석", o["공식_타수"]) > 0]

    cols = ["시즌", "타자", "팀", "타수", "안타", "볼넷", "삼진", "홈런"]
    if "PA" in ours.columns:
        cols.append("PA")
    if by_code:
        m = o.merge(ours[cols + ["batter_code"]].assign(batter_code=lambda x: x.batter_code.astype(str)), on=["시즌", "batter_code", "팀"], how="inner")
    else:
        m = o.merge(ours[cols], on=["시즌", "타자", "팀"], how="inner")
    lost = len(o) - len(m)
    if lost:
        print(f"  ⚠ 병합에서 빠진 공식 기록 {lost}명 — 팀명·선수명 표기를 확인하세요")
    if season:
        m = m[m.시즌 == str(season)]
    m = m[m.공식_타수 >= min_ab]

    pairs = [("타수", "공식_타수"), ("안타", "공식_안타"),
             ("볼넷", "공식_볼넷"), ("삼진", "공식_삼진"),
             ("홈런", "공식_홈런")]
    # 타석 대조가 제일 정확합니다 — 타수는 희생번트·희생플라이만큼 빠지므로
    # 분류가 맞아도 어긋날 수 있지만, 타석은 그대로 맞아야 합니다.
    if "공식_타석" in m.columns and "PA" in m.columns:
        pairs.insert(0, ("PA", "공식_타석"))
    for a, b in pairs:
        m[f"{a}차"] = m[a] - m[b]

    diff_cols = [c for c in m.columns if c.endswith("차")]
    m["불일치"] = (m[diff_cols] != 0).sum(axis=1)
    return m.sort_values("불일치", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ 검증
def check(box, verbose=True):
    """승/패 합계와 실점이 경기 결과와 맞는지 확인."""
    rows = []
    for s_, sub in box.groupby("season"):
        n = sub.game_id.nunique()
        # 무승부가 아닌 경기 수 = 승 합계 = 패 합계 여야 함
        decided = sub.groupby("game_id").apply(
            lambda x: x.team_score.iloc[0] != x.opp_score.iloc[0],
            include_groups=False).sum()
        rows.append({"시즌": s_, "경기": n, "무승부아닌경기": int(decided),
                     "승합": int(sub.W.sum()), "패합": int(sub.L.sum()),
                     "승패일치": int(sub.W.sum()) == int(sub.L.sum()) == int(decided)})
    t = pd.DataFrame(rows)

    # 팀 실점 합 = 상대 득점
    gg = box.groupby(["game_id", "side"]).agg(run=("run", "sum"),
                                              opp=("opp_score", "first"))
    bad = int((gg.run != gg.opp).sum())

    if verbose:
        print(t.to_string(index=False))
        print(f"\n실점≠상대득점 경기: {bad}건 (0 이어야 정상)")
    return t, bad


def tough_saves(box, pitch_df, mode="tying_on_base", lead=1, inning=9, outs=3,
                verbose=True):
    """터프세이브.

    ⚠️ 규칙에 정의가 없습니다. 야구규칙 9.19 는 세이브만 정의하고,
       KBO 표창규정에도 터프세이브 항목은 없습니다. 통상 '동점 주자가
       누상에 있는 상황에서 등판해 올린 세이브' 를 가리키므로 그것을
       기본으로 하고(mode="tying_on_base"), 다른 정의는 mode="clean9" 로 볼 수 있습니다.

    mode="tying_on_base" (기본)
        세이브(SV == 1) 중 등판 시점에 **동점 주자가 누상에 있던** 것.
        리드 L, 루상 주자 R 이면 L <= R — 9.19(c)(2) 의 '동점 주자가 루상' 부분
        (타석·대기타석에 있는 경우는 제외: 그건 주자 없이 1점차로 등판한 보통 세이브).
        이닝은 묻지 않습니다(8회 2사 1·2루 등판 → 끝까지 던진 세이브도 터프).
    mode="clean9"
        9회 등판 · lead 점차 · outs 아웃 처리 · 경기 마무리 · 승리투수 아님
        (무사 9회 1점차 세이브 — '1점차 세이브' 라고 부르는 게 정확합니다).

    반환: box 에 TOUGH_SV 컬럼을 추가한 것과, 상세 표
    """
    # 투수는 코드(pcode)로 맞춥니다 — 박스스코어 name 은 동명이인에 코드 뒷자리가
    # 붙은 표시이름이라 투구 데이터의 pitcher_name 과 다를 수 있습니다.
    st = appearance_states(pitch_df).drop(columns=["field_team", "pitcher_name"])
    b = box.copy()
    b["pcode"] = _nc.code_str(b["pcode"]).values
    b = b.merge(st, on=["game_id", "pcode"], how="left")

    if mode == "tying_on_base":
        if "SV" not in b.columns:
            raise ValueError("box 에 SV 열이 없습니다 — add_save_hold 를 먼저 적용하세요")
        cond = ((b.SV == 1)
                & (b.entry_lead >= 1)
                & (b.entry_lead <= b.entry_runners))
        label = "세이브 중 등판 시점 동점 주자 누상 (리드 ≤ 루상 주자 수)"
    elif mode == "clean9":
        cond = ((b.entry_lead == lead)
                & (b.entry_inning == inning)
                & (b.outs == outs)
                & (b.finished == 1)
                & (b["W"] != 1 if "W" in b.columns else True))
        label = f"{inning}회 등판 · {lead}점차 · {outs}아웃 처리 · 경기 마무리 · 승리투수 아님"
    else:
        raise ValueError(f"mode: {mode}")
    b["TOUGH_SV"] = cond.fillna(False).astype(int)

    cols = [c for c in ["game_id", "game_date", "name", "team",
                        "entry_inning", "entry_lead", "entry_runners",
                        "outs", "ip", "hit", "run", "er", "bb", "kk", "SV"]
            if c in b.columns]
    detail = b[b.TOUGH_SV == 1][cols].copy()

    if verbose:
        print(f"터프세이브 정의: {label}")
        print(f"  해당 {len(detail):,}건 / 전체 세이브 "
              f"{int(b.SV.sum()) if 'SV' in b.columns else 0:,}건")
    return b, detail


def tough_save_leaders(detail, box=None):
    """투수별 터프세이브 집계."""
    keys = [k for k in ("name", "team") if k in detail.columns]
    agg = {"터프세이브": ("game_id", "size")}
    for kr, c in (("실점", "run"), ("자책", "er"), ("피안타", "hit"),
                  ("볼넷", "bb"), ("삼진", "kk")):
        if c in detail.columns:
            agg[kr] = (c, "sum")
    g = detail.groupby(keys).agg(**agg).reset_index()
    return (g.rename(columns={"name": "투수", "team": "팀"})
             .sort_values("터프세이브", ascending=False).reset_index(drop=True))


# ------------------------------------------------- KBO 공식 투수 결과 만들기 (11-12)
def kbo_decisions_from_pages(page_dir, raw_dir="raw", pattern="*.txt"):
    """KBO 리뷰 페이지(.txt) → {game_id: {pcode: 결과}}. 페이지 투수 줄과 기록판 투수를 등판 순서로 맞추고,
    이닝 · 투구 수가 줄마다 같을 때만 씁니다(다르면 그 팀은 건너뛰고 목록으로 냄). 반환 (dec, 못 맞춘 목록)."""
    import glob
    import re
    import _1_official as OF
    dec, bad = {}, []
    for f in sorted(glob.glob(os.path.join(page_dir, pattern))):
        try:
            page = OF.read_page(f)
        except Exception as e:
            bad.append((os.path.basename(f), f"읽지 못함 {e}"))
            continue
        gid, _ = OF.find_game(page, raw_dir)
        if gid is None:                                    # 포스트시즌 — 네이버 ID 앞 4자리가 연도가 아님
            a, h = page["teams"]
            dt = page["date"]
            c = [os.path.basename(x)[:-8] for x in glob.glob(os.path.join(raw_dir, f"????{dt[4:]}{a}{h}?{dt[:4]}.json.gz"))
                 if not os.path.basename(x).startswith(dt[:4])]
            gid = c[0] if len(c) == 1 else None
        if gid is None:
            bad.append((os.path.basename(f), "경기 못 찾음"))
            continue
        t = open(f, encoding="utf-8").read()
        tabs = re.findall(r"투수 기록\n선수명\t등판\t결과[^\n]*\n(.*?)\nTOTAL", t, re.S)
        inn = _first_inning(_load(os.path.join(raw_dir, gid + ".json.gz")))
        if len(tabs) != 2 or not inn:
            bad.append((gid, "투수 표 없음"))
            continue
        for side, tab in zip(("away", "home"), tabs):
            pg = [ln.split("\t") for ln in tab.split("\n") if ln.strip()]
            bx = sorted(((p.get("seqno") or 0), str(p.get("pcode")), inn_to_outs(p.get("inn")), int(p.get("ballCount") or 0))
                        for p in (inn.get(f"{side}Lineup") or {}).get("pitcher") or [])
            def _o(x):
                x = x.strip()
                m = re.match(r"^(\d+)?\s*(?:(\d)/3)?$", x)
                return (int(m.group(1) or 0) * 3 + int(m.group(2) or 0)) if m else None
            if len(pg) != len(bx) or any(_o(a[6]) != b[2] or int(a[8]) != b[3] for a, b in zip(pg, bx)):
                bad.append((gid, side, "페이지 · 기록판 투수 줄이 안 맞음"))
                continue
            for a, b in zip(pg, bx):
                if a[2].strip():
                    dec.setdefault(gid, {})[b[1]] = a[2].strip()
            dec.setdefault(gid, {})
    return dec, bad


def write_kbo_decisions(page_dir, raw_dir="raw", out=None):
    """kbo_decisions_from_pages 결과를 `_2_kbo_decisions.py` 의 KBO_DEC 로 씁니다(덮어씀). 반환 (경기 수, 못 맞춘 목록)."""
    dec, bad = kbo_decisions_from_pages(page_dir, raw_dir)
    out = out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "_2_kbo_decisions.py")
    head = open(out, encoding="utf-8").read().rsplit("\nKBO_DEC = ", 1)[0] + "\n"
    body = "KBO_DEC = {\n" + "".join(f"    {g!r}: {dict(sorted(v.items()))!r},\n" for g, v in sorted(dec.items())) + "}\n"
    open(out, "w", encoding="utf-8").write(head + body)
    return len(dec), bad

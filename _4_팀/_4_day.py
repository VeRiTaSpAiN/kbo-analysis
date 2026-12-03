"""
7번 날짜별 — 경기일마다 셀 하나(`하루_굴리기(n)`) (11-30 사용자 결정 · 12-01 엔진 연결)
=====================================================================
노트북 `_7_season_2027_날짜별.ipynb` 의 셀은 `하루_굴리기(1)` ~ `하루_굴리기(180)` 한 줄씩(원래 일정 날짜는 1번부터 · 재편성(잔여 일정) 경기일은 145번부터 —
일정 표에 없는 번호의 셀은 '그날 경기 없음' 한 줄만 찍고 넘어감, 12-02 사용자). 날짜 · 명단 · 예고 선발 · 발표 라인업은
모두 **파일**(일정 표 · 날짜 표 둘 · 1군 등록 말소 기록)이 정하고, 셀에는 아무 값도 적지 않습니다.

한 셀이 하루 세 번을 맡습니다(자료가 있는 단계까지만):
  ① 경기 전날 — 예고 선발이 날짜 표에 있으면   → `7_①표_…csv`   명단 = 전날까지 알려진 명단(직전 경기 명단 + 전날까지의 등록 · 말소, 개막전은 개막 줄 · 시즌 시작 명단)
                                                              라인업 = 그 날짜 전 기록으로 예상(`_4_live.predict_lineup(before=날짜)`)
  ② 경기 당일 — 발표 라인업이 날짜 표에 있으면 → `7_②표_…csv`   명단 = 당일 엔트리(당일 등록 · 말소 · 결장까지) + 발표 라인업 + 선발
  ③ 경기 뒤   — 그 경기가 수집돼 타석표에 있으면 → `7_③표_…csv`   실제 라인업 · 실제 투수 운용(복기 — `_4_pen_pick.review_game` 의 실제 운용 방식.
                                                              경기 전 두 방식은 지금처럼 경기마다 저장 파일에 같이 남음)
세 표(장부)는 따로 저장하고 **추가만** 합니다(지우거나 덮어쓰지 않음). 줄마다 '당시 / 재계산' 과 엔진 판 · 열쇠 · seed · 득점 분포 두 칸을 적습니다.
채점은 ① · ② 의 '당시' 줄로만 합니다. ③(복기)은 결과를 알고 굴린 값이라 예측 채점에 섞지 않습니다.

지키는 것(옛 7번의 문제를 고침)
  1. 예측을 덮어쓰지 않음 — 같은 경기 · 같은 단계의 '당시' 줄은 한 번만 남고, 그 뒤에 다시 굴린 것은 '재계산' 줄로 덧붙음.
  2. seed = 경기 고유 번호(`game_seed` — 날짜 · 원정 · 홈 · 더블헤더) — 그날 몇 번째로 굴렸는지와 무관. 같은 경기의 다른 라인업 후보(부가 산출)도 같은 seed.
  3. 날짜 셀은 언제 돌려도 그 날짜 **전까지** 자료만 씀 — 시즌 재료는 하나(타석표 전체로 한 번 만듦)이고 날짜마다 그 얕은 사본에 그날 명단만 새로 달아 넘김
     (`Engine.sea_of`). 날짜 재료(`state(날짜)`) · 손 표 · 예상 라인업 · 불펜 최근 등판은 모두 그 날짜 전 줄만 읽음(12-01 고침).
     리허설(지난 시즌을 다시 굴림)과 실전(2027)이 같은 길: 명단표는 그 날짜 전 줄만 잘라 붙이고(그 날짜 경기 줄을 안 봄), 그날 명단 · 선발 · 라인업은 파일에서 읽은 것만 넣음.
  4. 셀끼리 공용 값을 바꾸지 않음 — 하루 재료는 그 셀 안에서 새로 만듦(시즌 재료의 손 표 사전도 사본).
  5. 열쇠 = 그 날짜 전 자료 지문 + 설정(단계 포함) + 그 경기 두 팀 명단 · 선발 · 라인업 + 그 경기 몫(선 쪽 고정 · 묶음 값 · 손 · 그날 구장 상황 배율 값) — 같은 열쇠 · 같은 엔진 판이면 건너뜀.
  6. 앞 경기가 빠졌으면 멈춤(12-01 사용자) — 일정 표에서 그 날짜 전 경기(취소 아님) 가운데 수집 안 된 것이 있으면 그 셀은 굴리지 않고 "○/○ ○○ 경기 미수집 — 1번 확인" 으로 멈춤.
     서스펜디드는 중단 시점까지 수집돼 있으면 끝난 경기로 봄(타석표에 있으면 수집된 것). 우천 취소는 일정 표의 그 줄 상태를 '취소'로 고친 뒤 굴림.
  7. ① ② 는 날짜 표의 예고 선발 · 발표 라인업만 읽음 — 경기 뒤에 다시 굴려도 타석표의 그날 실제 선발 · 라인업을 안 읽음(날짜 사본의 `day_known` → `_4_season_pit.Season.start_codes`).
  8. 장부 `늦게굴림` 칸 — 그 경기 시작 시각 뒤에 굴린 ① ② 줄에 '늦음'(채점에서 제때 굴린 것과 나눠 봄 — `late_mark`).

이 파일에는 엔진 규칙이 없습니다 — 굴리는 것은 옛 7번과 같은 함수(`_4_lineup_tier.play_jobs` → `_4_live_ind.play`, `_4_pen_pick.review_game`)입니다.
"""

import copy
import csv
import datetime
import hashlib
import os

import numpy as np
import pandas as pd

import _paths
import _1_team as TM            # 12-02 — 일정 표 · 날짜 표의 옛 구단 이름(키움)을 지금 이름(히어로즈)으로 바꿔 받음
import _4_season_sim as SS
import _4_season_pit as SP
import _4_season_ind as IND
import _4_live as LV
import _4_live_ind as LVX
import _4_lineup_tier as TIER
import _4_pen_pick as PP
import _4_roster as RO
import _4_roster27 as R27       # 12-03 사용자 — 날짜별 7번 그날 1군 검사(선수명단 CSV · 기록 사슬 — `day_check`)
import _4_daylist as DL         # 12-03 열셋째 사용자 — 경기 전 1군 명단 받기 · 명단 CSV · 월별 엑셀
import _4_league as LG
import _4_par_games as PAR
import _4_ver as VER

SCHED_COLS = ("경기일", "날짜", "원정", "홈", "구장", "더블헤더", "시작시각", "상태", "비고")      # 일정 표 — 경기일 번호가 무슨 날짜 · 어느 경기인지(시작시각 = HH:MM, 모르면 빈칸)
SCHED_STATES = ("예정", "취소", "재편성")                                          # 취소 = 그 줄은 굴리지 않음 · 재편성 = 145번부터 덧붙인 경기일
STAGES = ("①", "②", "③")
STAGE_NO = {"①": 1, "②": 2, "③": None}                                           # 엔진 설정 STAGE(`_4_season_sim.stage_of`)
LEDGER_COLS = ("기록시각(KST)", "굴린시각(KST)", "경기일", "날짜", "원정", "홈", "더블헤더", "단계", "종류", "엔진판", "열쇠", "seed", "굴린수",
               "원정_예상득점", "홈_예상득점", "원정_승", "무", "홈_승", "원정_분포", "홈_분포",
               "원정선발", "홈선발", "원정라인업", "홈라인업", "늦게굴림", "견준시각", "구장", "구장대조", "첫공시각", "비고")
#   12-02 사용자 — 견준시각 = `늦게굴림` 을 판단할 때 견준 것(일정 표 시작시각 'HH:MM' = 예정 시각 · '수집됨' · '날짜만'), 구장 = ① ② 는 굴린 구장 · ③ 은 실제 구장(타석표),
#   구장대조(③ 줄만) = 그 경기 ① ② '당시' 줄의 굴린 구장이 실제와 같은가('같음' · '① 대구 ≠ 실제 포항'), 첫공시각(③ 줄만) = 타석표 공 시각의 첫 공(실제 시작 — 우천 지연 반영).
KINDS = ("당시", "재계산", "구장고침")      # 구장고침 = 같은 경기 · 단계를 다른 구장으로 다시 굴린 줄(처음 줄은 그대로 둠 — 채점은 '당시' 줄만)
LATE = ("제때", "늦음", "모름")     # 장부 `늦게굴림` 칸(① ② 줄 — ③ 은 빈칸): 그 경기 시작 시각 뒤에 굴렸나(`late_mark`)
KST = datetime.timezone(datetime.timedelta(hours=9))
PARK_SIZE = {"청주": "좌우 100m · 중앙 115m(리그에서 중앙이 가장 짧음)"}     # 12-02 사용자 — 배율 표에 없는 구장에서 멈출 때 같이 보여 줌(크기를 아는 구장만)
N_DAYS = 144                      # 정규 일정의 경기일 수(720경기 ÷ 하루 5경기)
SP_COLS = ("날짜", "원정", "홈", "더블헤더", "구장", "원정선발", "원정선발코드", "홈선발", "홈선발코드", "출처")      # 날짜 표 ① — 예고 선발(구장은 비워도 됨 — 일정 표 · 홈 구장으로)
LU_COLS = ("날짜", "원정", "홈", "더블헤더", "팀", "타순", "선수", "코드", "출처")                                    # 날짜 표 ② — 발표 라인업(한 줄 = 타자 하나)
REVIEW_NAME = "날짜복기_"          # ③ 경기마다 저장 이름(앞에 불펜 모형 이름표가 붙음)


# ---------------------------------------------------------------- 일정 표
def _is_date(s):
    try:
        return datetime.date.fromisoformat(s).isoformat() == s
    except ValueError:
        return False


def _is_time(s):
    try:
        return datetime.datetime.strptime(s, "%H:%M").strftime("%H:%M") == s
    except ValueError:
        return False


def read_schedule(path):
    """일정 표 → 줄 목록. 형식이 틀리면 어느 줄이 왜 틀렸는지 모두 찍고 멈춤."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"일정 표가 없습니다: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or tuple(c.strip() for c in rows[0]) != SCHED_COLS:
        raise ValueError(f"일정 표 머리줄은 {','.join(SCHED_COLS)}(12-01 에 `시작시각` 칸이 생김 — 옛 파일이면 그 칸을 더할 것): {rows[0] if rows else '(빈 파일)'}")
    out, bad, seen = [], [], set()
    for n, r in enumerate(rows[1:], 2):
        if not any(c.strip() for c in r):
            continue
        if len(r) != len(SCHED_COLS):
            bad.append(f"{n}줄 — 칸 수 {len(r)}"); continue
        d = dict(zip(SCHED_COLS, (c.strip() for c in r)))
        d["원정"], d["홈"] = TM.canon(d["원정"]), TM.canon(d["홈"])      # 12-02 — 옛 구단 이름이 적혀 있으면 지금 이름으로 바꿔 받음
        why = []
        if not d["경기일"].isdigit() or int(d["경기일"]) < 1:
            why.append(f"경기일은 1 이상의 숫자: {d['경기일']!r}")
        if not _is_date(d["날짜"]):
            why.append(f"날짜는 YYYY-MM-DD: {d['날짜']!r}")
        if not d["원정"] or not d["홈"] or d["원정"] == d["홈"]:
            why.append("원정 · 홈은 서로 다른 팀")
        if d["더블헤더"] not in ("", "0", "1", "2"):
            why.append(f"더블헤더는 빈칸 · 1 · 2: {d['더블헤더']!r}")
        if d["시작시각"] and not _is_time(d["시작시각"]):
            why.append(f"시작시각은 HH:MM 또는 빈칸: {d['시작시각']!r}")
        if d["상태"] not in SCHED_STATES:
            why.append(f"상태는 {' · '.join(SCHED_STATES)}: {d['상태']!r}")
        k = (d["날짜"], d["원정"], d["홈"], d["더블헤더"] or "0")
        if k in seen:
            why.append("같은 날짜 · 같은 경기가 두 번")
        seen.add(k)
        if why:
            bad.append(f"{n}줄 — " + " / ".join(why)); continue
        d["경기일"] = int(d["경기일"]); d["더블헤더"] = d["더블헤더"] or "0"
        out.append(d)
    by_day = {}
    for d in out:
        by_day.setdefault(d["경기일"], set()).add(d["날짜"])
    bad += [f"경기일 {k} 에 날짜가 둘 이상: {sorted(v)}" for k, v in sorted(by_day.items()) if len(v) > 1]
    if bad:
        raise ValueError("일정 표 형식이 틀렸습니다:\n  " + "\n  ".join(bad))
    return out


def day_games(sched, n):
    """경기일 n → (날짜, 그날 굴릴 경기 줄 목록 — '취소' 줄은 뺌). 일정 표에 그 경기일이 없으면 (None, [])."""
    rows = [d for d in sched if d["경기일"] == int(n)]
    if not rows:
        return None, []
    return rows[0]["날짜"], [d for d in rows if d["상태"] != "취소"]


def game_seed(date, away, home, dh="0", base=777):
    """경기 고유 seed — 날짜 · 원정 · 홈 · 더블헤더로만 정함(그날 몇 번째로 굴리는지 · 다른 경기를 같이 굴리는지와 무관)."""
    h = hashlib.md5(f"{date}|{away}|{home}|{dh}".encode()).hexdigest()
    return base + int(h[:8], 16) % 1_000_000_007


def gkey(r):
    """경기 줄(일정 표 · 날짜 표 · 장부) → (날짜, 원정, 홈, 더블헤더 글자)."""
    return (str(r["날짜"])[:10], r["원정"], r["홈"], str(r.get("더블헤더") or "0"))


def dh_of(gid):
    """경기 번호 → 더블헤더 글자('0' · '1' · '2') — 번호의 13번째 글자."""
    return str(gid)[12:13] or "0"


# ---------------------------------------------------------------- 날짜 표(예고 선발 · 발표 라인업)
def read_table(path, cols):
    """날짜 표 → 줄 목록(dict, 글자 그대로). 파일이 없으면 빈 목록. 머리줄이 다르면 멈춤."""
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or tuple(c.strip() for c in rows[0]) != tuple(cols):
        raise ValueError(f"{os.path.basename(path)} 머리줄은 {','.join(cols)}: {rows[0] if rows else '(빈 파일)'}")
    out = []
    for n, r in enumerate(rows[1:], 2):
        if not any(c.strip() for c in r):
            continue
        if len(r) != len(cols):
            raise ValueError(f"{os.path.basename(path)} {n}줄 — 칸 수 {len(r)}({len(cols)} 이어야 함)")
        out.append({k: (TM.canon(v) if k in ("원정", "홈", "팀") else v) for k, v in zip(cols, (c.strip() for c in r))})      # 12-02 — 팀 이름 칸의 옛 구단 이름은 바꿔 받음
    return out


def write_table(path, cols, rows):
    """날짜 표를 통째로 씀(리허설 입력 — 타석표에서 다시 뽑은 것). 내용이 같으면 안 씀. 반환 썼나."""
    lines = [list(cols)] + [[str(r.get(c, "")) for c in cols] for r in rows]
    old = None
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            old = list(csv.reader(f))
    if old == lines:
        return False
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(lines)
    os.replace(tmp, path)
    return True


def _code(txt, name, team, kind, find, where, bad):
    t = str(txt or "").strip()
    if t:
        if not t.isdigit():
            bad.append(f"{where} — 코드는 숫자 또는 빈칸: {t!r}")
            return None
        return int(t)
    if not str(name or "").strip():
        return None                                           # 이름 · 코드가 모두 빈칸 = 아직 모름(그 경기는 그 단계 자료가 없는 것으로)
    c = find(name, team, kind) if find else None
    if c is None:
        bad.append(f"{where} — {team} {name} 을(를) 기록에서 못 찾음(코드 칸을 채우거나 임시 선수로 등록)")
    return c


def starters_of(rows, find=None):
    """예고 선발 표 줄 → {(날짜, 원정, 홈, 더블헤더): {"선발": (원정 선발 코드, 홈 선발 코드), "구장": 글자}}. 이름 · 코드가 모두 빈칸인 선발은 None(아직 모름).
    틀린 줄(날짜 · 같은 경기 두 번 · 이름을 못 찾음)은 모두 찍고 멈춤(조용히 넘어가지 않음)."""
    out, bad = {}, []
    for n, r in enumerate(rows, 2):
        k = gkey(r)
        if not _is_date(k[0]):
            bad.append(f"{n}줄 — 날짜는 YYYY-MM-DD: {r['날짜']!r}"); continue
        if k in out:
            bad.append(f"{n}줄 — 같은 경기가 두 번: {k}"); continue
        a = _code(r["원정선발코드"], r["원정선발"], r["원정"], "투수", find, f"{n}줄 원정 선발", bad)
        h = _code(r["홈선발코드"], r["홈선발"], r["홈"], "투수", find, f"{n}줄 홈 선발", bad)
        out[k] = {"선발": (a, h), "구장": r.get("구장", "")}
    if bad:
        raise ValueError("예고 선발 표에 틀린 줄이 있습니다:\n  " + "\n  ".join(bad))
    return out


def lineups_of(rows, find=None):
    """발표 라인업 표 줄 → ({(날짜, 원정, 홈, 더블헤더): {팀: [타순 1 ~ 9 코드]}}, 아직 덜 찬 경기 목록) — 두 팀 모두 아홉 자리가 찬 경기만 앞쪽에.
    틀린 줄(타순 겹침 · 모르는 선수 · 그 경기 팀이 아님 · 이름과 코드가 모두 빈칸)은 모두 찍고 멈춤."""
    by, bad = {}, []
    for n, r in enumerate(rows, 2):
        k = gkey(r)
        if not _is_date(k[0]):
            bad.append(f"{n}줄 — 날짜는 YYYY-MM-DD: {r['날짜']!r}"); continue
        if r["팀"] not in (k[1], k[2]):
            bad.append(f"{n}줄 — 팀 {r['팀']!r} 이 그 경기({k[1]} @ {k[2]})의 팀이 아님"); continue
        if not r["타순"].isdigit() or not 1 <= int(r["타순"]) <= 9:
            bad.append(f"{n}줄 — 타순은 1 ~ 9: {r['타순']!r}"); continue
        slot = by.setdefault(k, {}).setdefault(r["팀"], {})
        if int(r["타순"]) in slot:
            bad.append(f"{n}줄 — {r['팀']} 타순 {r['타순']} 이 두 번"); continue
        n0 = len(bad)
        c = _code(r["코드"], r["선수"], r["팀"], "타자", find, f"{n}줄", bad)
        if c is None and len(bad) == n0:
            bad.append(f"{n}줄 — 이름 · 코드가 모두 빈칸"); continue
        if c is not None and c in slot.values():
            bad.append(f"{n}줄 — {r['팀']} {r['선수']}({c}) 가 라인업에 두 번")
        slot[int(r["타순"])] = c
    if bad:
        raise ValueError("발표 라인업 표에 틀린 줄이 있습니다:\n  " + "\n  ".join(bad))
    out, part = {}, []
    for k, v in by.items():
        if set(v) == {k[1], k[2]} and all(len(s) == 9 for s in v.values()):
            out[k] = {t: [s[i] for i in range(1, 10)] for t, s in v.items()}
        else:
            part.append(k)
    return out, part


def rehearsal_rows(pa, season, names):
    """리허설 입력(12-01 사용자) — 타석표에서 그 시즌 경기마다 실제 선발 · 실제 선발 라인업을 뽑아 날짜 표 줄로. 반환 (예고 선발 줄, 발표 라인업 줄).
    ① 은 선발 줄만, ② 는 라인업 줄까지 읽음. 출처 칸 = '타석표(리허설)'."""
    g = LG.game_list(pa, str(season), None)
    by = dict(tuple(pa[pa.season == str(season)].groupby("game_id", sort=False)))      # 경기마다 한 번만 자름(표 전체를 경기 수만큼 훑지 않게 — 값은 같음)
    sp, lu = [], []
    for r in g.itertuples(index=False):
        d, dh = str(r.game_date)[:10], dh_of(r.game_id)
        side = {t: SS.actual_side(by[r.game_id], r.game_id, t) for t in (r.away_team, r.home_team)}
        a, h = side[r.away_team][1], side[r.home_team][1]
        sp.append({"날짜": d, "원정": r.away_team, "홈": r.home_team, "더블헤더": dh, "구장": "" if pd.isna(r.stadium) else r.stadium,
                   "원정선발": names.get(a, ""), "원정선발코드": "" if a is None else int(a), "홈선발": names.get(h, ""), "홈선발코드": "" if h is None else int(h),
                   "출처": "타석표(리허설)"})
        for t in (r.away_team, r.home_team):
            for i, c in enumerate(side[t][0], 1):
                lu.append({"날짜": d, "원정": r.away_team, "홈": r.home_team, "더블헤더": dh, "팀": t, "타순": i, "선수": names.get(c, ""), "코드": int(c), "출처": "타석표(리허설)"})
    return sp, lu


def fp_start(parts, season):
    """그 시즌 첫 경기 전의 자료 지문 — 앞 시즌 경기 전부의 줄 지문(`_4_ver.game_parts(PA, 공 한 줄 표)`)을 이은 것. 개막일 ① ② 열쇠에 씀(그 뒤 날짜는 직전 경기까지의 사슬 지문)."""
    rows, pm = parts
    return SS.key("시즌 전", sorted((str(g), v, None if pm is None else pm.get(g)) for g, v in rows.items() if str(g)[-4:] < str(season)))


# ---------------------------------------------------------------- 장부(추가만)
def ledger_path(folder, season, stage, tag=""):
    return os.path.join(folder, f"7_{stage}표_{season}{tag}.csv")


def read_ledger(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        head = tuple(rd.fieldnames or ())
        rows = list(rd)
    if head != LEDGER_COLS:
        raise ValueError(f"장부 칸이 어긋남(12-01 에 `늦게굴림` · `굴린시각(KST)`, 12-02 에 `견준시각` · `구장` · `구장대조` · `첫공시각` 칸이 생김 — 그 전에 만든 장부면 알려 주세요): {path} — {list(head)}")
    return rows


def append_ledger(path, rows, engine_ver):
    """장부에 줄을 덧붙임(지우거나 고치지 않음). 같은 경기 · 같은 단계의 줄이 이미 있으면 새 줄은 '재계산', 처음이면 '당시'.
    같은 열쇠 · 같은 엔진 판의 줄이 이미 있으면 덧붙이지 않음(같은 계산을 두 번 적지 않음). 반환 (덧붙인 줄 수, 넘긴 줄 수)."""
    old = read_ledger(path)
    have = {(gkey(r), r["단계"]) for r in old}
    same = {(gkey(r), r["단계"], r["열쇠"], r["엔진판"]) for r in old}
    parks = {}                                                    # 12-02 — 그 경기 · 단계가 지금까지 굴려진 구장들(다른 구장으로 다시 굴리면 '구장고침')
    for r in old:
        parks.setdefault((gkey(r), r["단계"]), set()).add(r["구장"])
    now = datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")
    add, skip = [], 0
    for r in rows:
        r = dict(r); r["엔진판"] = engine_ver
        if (gkey(r), r["단계"], r["열쇠"], r["엔진판"]) in same:
            skip += 1; continue
        _gk = (gkey(r), r["단계"])
        r["종류"] = "당시" if _gk not in have else ("구장고침" if r["단계"] != "③" and r.get("구장") not in parks.get(_gk, {r.get("구장")}) else "재계산")
        parks.setdefault(_gk, set()).add(r.get("구장"))
        r["기록시각(KST)"] = now
        miss = [c for c in LEDGER_COLS if c not in r]
        if miss:
            raise KeyError(f"장부 줄에 칸이 없음: {miss}")
        add.append([r[c] for c in LEDGER_COLS])
        have.add((gkey(r), r["단계"])); same.add((gkey(r), r["단계"], r["열쇠"], r["엔진판"]))
    if add:
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(LEDGER_COLS)
            w.writerows(add)
    return len(add), skip


# ---------------------------------------------------------------- 명단 알림(추가만 — 12-03 사용자)
# 날짜 셀을 돌릴 때마다 그날 1군 검사 알림(`_4_roster27.day_check`)을 `결과/7_명단알림_{시즌}{_리허설}.csv` 에 한 줄씩 덧붙임.
# 사용자는 이 파일을 직접 보지 않음 — Claude Code · claude.ai 가 세션 시작 때 '확인 여부' 빈 줄을 보고함(`결과/_실행알림.csv` 와 함께).
NOTE_COLS = ("시각(KST)", "날짜", "단계", "팀", "선수", "코드", "알림 종류", "내용", "확인 여부")
NOTE_STAGE = {1: "예상1", 2: "예상2", None: "경기 후"}                     # `day_check` 의 단계 번호 → 파일의 단계 글자(지금 검사는 예상1 · 예상2 만 함)
NOTE_SKIP = ("인원 ", "기록 사슬 없음")                                   # 날마다 모든 팀에 붙는 줄(팀 인원 · '개막' 줄 없는 팀)은 쌓지 않음 — 셀 출력에만
NOTE_KINDS = (("선수명단에 없음", "명단에 없음"), ("선수명단에 다른 팀", "다른 팀으로 있음"), ("같은 이름 다른 코드", "동명이인"),
              ("선수명단 구분", "구분 다름"), ("기록 사슬과 다름", "기록 사슬과 다름"), ("기록 사슬 — 코드를 못 찾아", "기록 줄 코드 못 찾음"),
              ("같은 팀 투수 · 타자", "투수 타자 겹침"), ("등록말소와 다름", "등록말소와 다름"))      # `day_check` · `Engine._day_check` · `_4_daylist.compare` 의 '왜' 글 머리 → 알림 종류(모르는 글은 '기타')


def note_path(folder, season, tag=""):
    return os.path.join(folder, f"7_명단알림_{season}{tag}.csv")


def note_kind(why):
    for head, kind in NOTE_KINDS:
        if why.startswith(head):
            return kind
    return "기타"


def read_notes(path):
    """명단 알림 파일 줄(없으면 빈 목록). 칸이 `NOTE_COLS` 와 다르면 멈춤(손으로 칸을 바꿨거나 다른 파일)."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        head = tuple(rd.fieldnames or ())
        rows = list(rd)
    if head != NOTE_COLS:
        raise ValueError(f"명단 알림 파일 칸이 어긋남 — 있어야 할 칸 {list(NOTE_COLS)} · 파일 칸 {list(head)}: {path}")
    return rows


def unchecked_notes(path):
    """'확인 여부' 칸이 빈 줄 수."""
    return sum(1 for r in read_notes(path) if not str(r.get("확인 여부") or "").strip())


STOP_KIND = "멈춤"                                                         # 12-03 사용자 — 날짜 셀이 멈춘 까닭도 같은 파일에(그날마다)
FETCH_FAIL = "받기 실패"                                                   # 12-03 열셋째 — 경기 전 명단을 못 받음(그날마다 · 그날은 지금 길로 굴림)
XLSX_KIND = "엑셀"                                                         # 12-03 열셋째 — 월별 엑셀을 못 씀(열려 있음) · 자리 모자람 · 엑셀 고침 · 이름 못 찾음(그날마다)
DAILY_KINDS = (STOP_KIND, FETCH_FAIL, XLSX_KIND)                          # 같은 알림이라도 날짜마다 한 줄씩 쌓는 종류


def note_key(r):
    """같은 알림인지 가르는 열쇠(파일 줄 dict). 12-03 열째 사용자 — (팀 · 선수 · 코드 · 알림 종류)가 처음 나온 날에만 쌓음(이름이 빈칸인 임시 코드 선수는 코드로 갈림).
    '멈춤'은 멈춘 날짜 · 단계마다 한 줄(같은 날 같은 단계를 다시 돌려 또 멈추면 안 쌓음)."""
    if r["알림 종류"] in DAILY_KINDS:
        return (r["알림 종류"], r["날짜"], r["단계"], r["팀"], r["선수"], r["코드"], r["내용"])
    if r["알림 종류"] == "등록말소와 다름":                                   # 12-03 열셋째 — 방향(받은 명단에만 / 등록 · 말소 쪽에만)마다 따로 처음 한 번
        return (r["팀"], r["선수"], r["코드"], r["알림 종류"], r["내용"])
    return (r["팀"], r["선수"], r["코드"], r["알림 종류"])


def append_notes(path, notes, now=None, kind=None):
    """알림(`day_check` 꼴 dict — 날짜 · 단계 · 팀 · 선수 · 코드 · 왜)을 파일에 덧붙임(지우거나 고치지 않음). `NOTE_SKIP` 줄은 뺌.
    kind = '멈춤' 이면 그 줄들을 멈춤으로 적음. 같은 열쇠(`note_key`)가 이미 있으면 다시 쌓지 않음. '확인 여부'는 빈칸으로 둠.
    반환 새로 쌓은 줄(dict) 목록."""
    have = {note_key(r) for r in read_notes(path)}
    now = (now or datetime.datetime.now(KST)).strftime("%Y-%m-%d %H:%M:%S")
    add = []
    for x in notes:
        why = str(x["왜"])
        if kind is None and why.startswith(NOTE_SKIP):
            continue
        if x["단계"] not in NOTE_STAGE:
            raise ValueError(f"명단 알림 — 모르는 단계 {x['단계']!r}(1 · 2 · None): {x}")
        r = {"시각(KST)": now, "날짜": str(x["날짜"]), "단계": NOTE_STAGE[x["단계"]], "팀": str(x["팀"] or ""), "선수": str(x["선수"] or ""),
             "코드": "" if x["코드"] is None else str(x["코드"]), "알림 종류": kind or note_kind(why), "내용": why, "확인 여부": ""}
        k = note_key(r)
        if k in have:
            continue
        have.add(k)
        add.append(r)
    if add:
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not new:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                cut = f.read(1) != b"\n"                          # 손으로 저장해 마지막 줄바꿈이 없으면 새 줄이 그 줄에 붙지 않게
        with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
            if not new and cut:
                f.write("\r\n")
            w = csv.writer(f)
            if new:
                w.writerow(NOTE_COLS)
            w.writerows([r[c] for c in NOTE_COLS] for r in add)
    return add


def scored_rows(path):
    """채점에 쓰는 줄 — 경기 · 단계마다 '당시' 줄 하나(한 경기는 한 번만 셈 — 두 팀으로 두 번 세지 않음). ③표는 채점에 쓰지 않음."""
    return [r for r in read_ledger(path) if r["종류"] == "당시" and r["단계"] in ("①", "②")]


def ledger_gaps(sched, have, ledgers):
    """채점 대조(12-02 사용자) — 일정 표의 치른 경기(취소 아님 · 수집됨)가 장부에 다 있는지. sched = 일정 표 줄, have = 수집된 경기 열쇠(`gkey` 꼴) 모음,
    ledgers = {단계: 장부 줄} — ① ② 는 '당시' 줄만 셈(채점이 쓰는 줄), ③ 은 줄이 있으면 됨. 반환 (치른 경기 줄 목록, {단계: 장부에 없는 치른 경기 줄}, 수집됐는데 일정 표의 취소 아닌 줄에 없는 경기 열쇠 목록)."""
    played = [g for g in sched if g["상태"] != "취소" and gkey(g) in have]
    miss = {}
    for st, rows in ledgers.items():
        done = {gkey(r) for r in rows if st == "③" or r["종류"] == "당시"}      # ① ② 는 채점이 쓰는 '당시' 줄이 있어야 있는 것으로 봄(`scored_rows`)
        miss[st] = [g for g in played if gkey(g) not in done]
    on = {gkey(g) for g in sched if g["상태"] != "취소"}
    return played, miss, sorted(k for k in have if k not in on)


def to_log(rows):
    """장부 줄 → 옛 예측 기록 형식(`_4_league.log_rows` 의 칸)의 표 — 지금 채점(`_4_score.score_log` · 로그점수 · CRPS · 구간 보정)이 그대로 읽게.
    순번 = 같은 날 같은 짝의 몇 번째(더블헤더 2차전 → 2, 그 밖 1). 홈승률 = 홈 승 ÷ (홈 승 + 원정 승)(무승부 뺌 — 옛 기록과 같은 뜻)."""
    out = []
    for r in rows:
        hw, aw = float(r["홈_승"]), float(r["원정_승"])
        out.append({"저장시각": r["기록시각(KST)"], "노트북": "7_season_2027_날짜별", "기준": r["열쇠"], "단계": r["단계"], "날짜": r["날짜"],
                    "순번": 2 if str(r["더블헤더"]) == "2" else 1, "원정": r["원정"], "홈": r["홈"], "원정선발": r["원정선발"], "홈선발": r["홈선발"],
                    "원정라인업": r["원정라인업"], "홈라인업": r["홈라인업"], "원정예상": float(r["원정_예상득점"]), "홈예상": float(r["홈_예상득점"]),
                    "홈승률": round(hw / max(hw + aw, 1e-9), 4), "무승부": float(r["무"]), "원정분포": r["원정_분포"], "홈분포": r["홈_분포"],
                    "방법": r["비고"], "n": int(r["굴린수"])})
    return pd.DataFrame(out)


def late_mark(g, collected, now=None):
    """① ② 를 굴린 시각(now — 굴리기 시작한 때, KST. 장부 `굴린시각(KST)` 칸에 적는 값)이 그 경기 시작 뒤인가(12-01 사용자) — '제때' · '늦음' · '모름'. g = 일정 표 줄, collected = 그 경기가 이미 수집됐나.
    수집된 경기 = 늦음. 일정 표에 시작시각이 있으면 그 시각과 견줌. 없으면 날짜로만: 경기 날짜가 지났으면 늦음 · 경기 당일이면 모름(시작 전인지 알 수 없음) · 그 전이면 제때."""
    return late_basis(g, collected, now)[0]


def late_basis(g, collected, now=None):
    """`late_mark` 와 같은 판단 + 무엇과 견줬는지(12-02 사용자 — 장부 `견준시각` 칸) → (표시, 견준 것).
    견준 것 = '수집됨'(이미 수집된 경기) · 'HH:MM'(일정 표 시작시각 — **예정 시각**: 우천 지연은 반영 안 됨, 더블헤더 2차전만 정해진 개시 시각) · '날짜만'(시작시각 빈칸).
    실제 시작(첫 공 시각)으로 다시 본 판정은 경기 뒤 채점 때 붙임(`with_late(rows3=…)` — ③ 줄의 `첫공시각`)."""
    now = now or datetime.datetime.now(KST)
    if collected:
        return "늦음", "수집됨"
    d = datetime.date.fromisoformat(g["날짜"])
    t = g.get("시작시각") or ""
    if t:
        hh, mm = t.split(":")
        return ("늦음" if now >= datetime.datetime(d.year, d.month, d.day, int(hh), int(mm), tzinfo=KST) else "제때"), t
    return ("늦음" if now.date() > d else ("모름" if now.date() == d else "제때")), "날짜만"


def first_pitch_times(season, root=None):
    """{game_id: 'YYYY-MM-DD HH:MM'} — 그 시즌 정규시즌 타석표의 공 시각(`pitch_id` = 'YYMMDD_HHMMSS') 가운데 경기별 가장 이른 값 = 실제 시작(우천 지연 반영).
    공 시각이 없는 경기(2022 ~ 24 에 20경기)는 빠짐. 파일이 없으면 빈 dict."""
    path = os.path.join(root or _paths.ROOT, f"kbo_{season}_regular.csv")
    if not os.path.exists(path):
        return {}
    d = pd.read_csv(path, usecols=["game_id", "pitch_id"], dtype=str, encoding="utf-8-sig").dropna()
    d = d[d.pitch_id.str.fullmatch(r"\d{6}_\d{6}")]
    return {g: f"20{v[:2]}-{v[2:4]}-{v[4:6]} {v[7:9]}:{v[9:11]}" for g, v in d.groupby("game_id").pitch_id.min().items()}


def with_late(SCL, rows, rows3=None):
    """채점 표(`_4_score.score_log` — 한 줄 = 예측 · 팀)에 `굴린때` 칸을 붙임 — 장부 줄(rows)의 `늦게굴림`(제때 · 늦음 · 모름). 채점에서 제때 굴린 예측과 늦게 굴린 예측을 나눠 보게."""
    late = {(r["단계"], gkey(r)): (r["늦게굴림"] or "모름") for r in rows}
    ks = [(st, (str(d)[:10], o if side == "홈" else t, t if side == "홈" else o, dh_of(g)))
          for st, d, t, o, side, g in zip(SCL["단계"], SCL["날짜"], SCL["팀"], SCL["상대"], SCL["홈"], SCL["game_id"])]
    lost = sorted({k for k in ks if k not in late})
    if lost:      # 장부의 더블헤더 글자와 수집된 경기 번호가 어긋난 경기 등 — 조용히 넘기지 않음
        raise ValueError(f"with_late — 채점 줄과 장부 줄이 안 맞는 경기 {len(lost)}개(더블헤더 글자를 확인): {lost[:5]}")
    out = SCL.copy()
    out["굴린때"] = [late[k] for k in ks]
    if rows3 is not None:      # 12-02 사용자 — 경기 뒤 첫 공 시각(③ 줄 `첫공시각`)으로 다시 판정: 굴린 시각이 실제 시작 전이면 제때. 첫 공 시각이 없으면 모름
        fp = {gkey(r): r.get("첫공시각") or "" for r in rows3}
        roll = {(r["단계"], gkey(r)): r.get("굴린시각(KST)") or "" for r in rows}
        out["굴린때(첫 공)"] = ["모름" if not roll.get(k) or not fp.get(k[1]) else ("늦음" if roll[k] >= fp[k[1]] else "제때") for k in ks]
    return out


def _dist(x):
    return "|".join(str(int(v)) for v in np.bincount(np.asarray(x, int)))


def _row(day, g, stage, k, seed, n, A, H, asp, hsp, alu, hlu, note, stadium=""):
    A, H = np.asarray(A), np.asarray(H)
    return {"경기일": day.n, "날짜": g["날짜"], "원정": g["원정"], "홈": g["홈"], "더블헤더": g["더블헤더"], "단계": stage, "열쇠": k, "seed": seed, "굴린수": int(n),
            "원정_예상득점": round(float(A.mean()), 4), "홈_예상득점": round(float(H.mean()), 4),
            "원정_승": round(float((A > H).mean()), 5), "무": round(float((A == H).mean()), 5), "홈_승": round(float((H > A).mean()), 5),
            "원정_분포": _dist(A), "홈_분포": _dist(H), "원정선발": asp, "홈선발": hsp,
            "원정라인업": " ".join(str(c) for c in alu), "홈라인업": " ".join(str(c) for c in hlu), "늦게굴림": "", "굴린시각(KST)": "", "견준시각": "", "구장": stadium, "구장대조": "", "첫공시각": "", "비고": note}


# ---------------------------------------------------------------- ③ 경기 뒤(복기) — 경기마다 저장
def review_games(SEA, E, B, M, n, folder, RR_of, tag, log=print, X_of=None, fp=None):
    """`_4_pen_pick.review_season` 과 같은 계산 · 같은 열쇠 재료이고 둘만 다름: ① seed = 경기 고유 번호(`game_seed` — 목록의 몇 번째인지와 무관) ② 저장 이름 '…날짜복기_경기'.
    SEA.games 의 경기마다 `SS.cached` 로 저장(동시 계산은 `_4_par_games.cached_parallel` 이 이 함수를 그대로 나눠 돌림). fp = {game_id: 경기 자료 지문 + 그 경기 몫}.
    반환 [(결과, 열쇠, seed)] — 경기 순서대로."""
    PP._need_fp(fp, "review_games")
    if SS.stage_of(SEA.cfg) is not None:
        raise ValueError("review_games — ③ 경기 뒤는 단계 설정이 없는 시즌 재료로 굴립니다")
    ch = SS.key("판", VER.code(SS, PP.RS, LV, "_4_pen_pick", IND if X_of else None, "_4_pitchseq", "_4_day"), PP._mkey(M))
    cfg = tuple(sorted(SEA.cfg.items()))
    res, new = [], 0
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        ent = E(row)
        seed = game_seed(str(row.game_date)[:10], row.away_team, row.home_team, dh_of(row.game_id))
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp_ = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
        k = SS.key(ch, cfg, RO.ekey(ent), tag, row.game_id, n, fp_, seed, None if fp is None else fp.get(row.game_id))
        name = f"{PP.tag_of(M)}{REVIEW_NAME}{row.game_id}"
        out, hit = SS.cached(folder, name, k, lambda: PP.review_game(SEA, row, ent, n, RR_of, B, M, seed, X_of))
        new += (not hit)
        res.append((out, k, seed))
        VER.progress(i + 1, len(SEA.games), "③ 복기")
    if log:
        log(f"  ③ {len(SEA.games)}경기 — 새로 계산 {new}")
    return res


# ---------------------------------------------------------------- 엔진 연결
class Day:
    """하루 재료 — 그 셀 안에서만 쓰는 값(공용 값을 바꾸지 않음). n = 경기일 번호, date = 날짜, games = 그날 굴릴 경기 줄."""
    def __init__(self, n, date, games):
        self.n, self.date, self.games = int(n), date, games


class Engine:
    """노트북 준비 셀이 한 번 만듦 — 시즌 재료와 파일 자리를 받아 ① ② ③ 를 굴림. 필요한 값(이름 그대로 넘김):
      SEA        시즌 재료(`_4_season_pit.Season` — 타석표 전체로 만든 것, 묶음 · 임시 선수 · 공 성향 표까지 붙인 뒤). 이 객체는 고치지 않음(날짜마다 사본)
      SEA3       ③ 용 시즌 재료(SEA 의 사본 + 그 시즌 명단표 전체를 단 `extra` + 경기별 명단의 대주자 벤치 `day_bat`) — 3번 7부와 같은 재료
      PA · ROS   타석표(전체) · 경기별 명단표(전체)            PAX   구장 · 상황 배율이 쓰는 타석표(야수 등판 · 투수 타격 타석을 뺀 표 — `X_of` 가 쓰는 것)
      MOVES_CSV · OUT_C · ENT0 · find   1군 등록 말소 기록 파일(날짜 표처럼 셀을 돌릴 때마다 다시 읽음) · 날짜별 결장 · 그 시즌 경기가 없을 때의 명단(개막 전) · 이름 → 코드 함수(이름, 팀, 투타)
      TEMP · PICK   임시 선수(`_4_live_ind.Temp`) · 불펜 모형 (B, M)
      RR_of(날짜) · X_of(날짜, S, 시즌 재료)   주루 확률 · 개인 팀 구장 값(시즌 재료를 인수로 — 날짜 사본을 넘김)
      X_of3(날짜, S) · swaps3(시즌 재료)   ③ 용(SEA3 를 쓰는 두 인수 함수 · 동시 계산에 넘길 객체 — `_4_alt_park.swaps_for`)
      FP · FP0 · FP3   경기 자료 지문(몫 없이) · 시즌 전 지문(`fp_start`) · ③ 용 지문(그 경기 몫을 붙인 것 — `_4_season_ind.game_marks`)
      ENT_OF   ③ 용 경기별 명단(`_4_roster.Entries`)        RUN_W · tag   주루 무게 · 열쇠에 넣는 꼬리표(주루 무게 · 주루 k · 대체구장 판)
      SCHED · SP_CSV · LU_CSV · LEDGER_DIR · DAY_REC · FOLDER   일정 표 · 날짜 표 둘 · 장부 폴더 · 날짜 배율 기록 · 경기마다 저장 폴더
      SEASON · PRIOR · TEAMS · MY_TEAM · N_SIM_1(① 굴리는 수) · N_SIM_2(② 굴리는 수) · N_REVIEW(③) · N_WORKERS · W_GB · RH(파일 이름 꼬리) · stadium(홈 팀, 날짜, 표에 적힌 구장) → 구장 이름
      AUTO_GROUP   기록이 한 줄도 없는 선수의 묶음을 이름 · 생년으로 자동 판정해도 되나(리허설 = True — 타석표 전체가 이름을 앎). False(실전)면 묶음을 모르는 선수가 있을 때 멈추고 물음
      LIST_CSV     선수명단 CSV(12-03 사용자 — `결과/선수명단_2026기준.csv` 꼴). ① ② 그날 1군을 이 파일로 검사(`_4_roster27.day_check` — 멈춤 · 알림, 명단은 안 바꿈)
      DAY_LIST_CSV · XLSX_DIR · FETCH   12-03 열셋째 사용자 — 경기 전 1군 명단 CSV(`_4_daylist`) · 월별 명단 엑셀 폴더 · 사이트에서 받나(실전 True · 리허설 False = 2026 원본으로 대신).
                   ② = 그날 받은 명단이 정본(없으면 지금 길) · ① = 그 팀 마지막 경기 날 받은 명단 + 그 뒤 등록 · 말소(없으면 지금 길)"""
    NEED = ("SEA", "SEA3", "PA", "ROS", "PAX", "MOVES_CSV", "OUT_C", "ENT0", "find", "TEMP", "PICK", "RR_of", "X_of", "X_of3", "swaps3", "FP", "FP0", "FP3", "ENT_OF",
            "RUN_W", "tag", "SCHED", "SP_CSV", "LU_CSV", "LEDGER_DIR", "DAY_REC", "FOLDER", "SEASON", "PRIOR", "TEAMS", "MY_TEAM", "N_SIM_1", "N_SIM_2", "N_REVIEW", "N_WORKERS",
            "W_GB", "RH", "stadium", "AUTO_GROUP", "LIST_CSV", "DAY_LIST_CSV", "XLSX_DIR", "FETCH")
    N_OF = {"①": "N_SIM_1", "②": "N_SIM_2"}

    def __init__(self, log=print, **kw):
        miss = [k for k in self.NEED if k not in kw]
        more = [k for k in kw if k not in self.NEED]
        if miss or more:
            raise KeyError(f"Engine — 빠진 값 {miss} · 모르는 값 {more}")
        self.__dict__.update(kw)
        self.log = log
        self.SEASON, self.PRIOR = str(self.SEASON), str(self.PRIOR)
        if SS.stage_of(self.SEA.cfg) is not None or SS.stage_of(self.SEA3.cfg) is not None:
            raise ValueError("Engine — 시즌 재료(SEA · SEA3)에는 단계 설정(STAGE)을 넣지 않습니다(날짜 사본이 단계를 답니다)")
        g = LG.game_list(self.PA, self.SEASON, None)
        self.GAMES = g.assign(_k=[(str(d)[:10], a, h, dh_of(i)) for i, d, a, h in zip(g.game_id, g.game_date, g.away_team, g.home_team)])
        if self.GAMES._k.duplicated().any():
            raise ValueError(f"수집된 경기에 같은 (날짜 · 원정 · 홈 · 더블헤더)가 둘 이상: {list(self.GAMES[self.GAMES._k.duplicated(keep=False)].game_id)}")
        self._gdate = sorted((str(d)[:10], str(i)) for i, d in zip(g.game_id, g.game_date))
        self._fpbase = {str(k): str(v).split("+")[0] for k, v in self.FP.items()}
        lost = [i for _, i in self._gdate if i not in self._fpbase]
        if lost:
            raise KeyError(f"Engine — 경기 자료 지문(FP)에 없는 수집 경기 {len(lost)}개: {lost[:5]}")
        self._memo, self._memo_at, self._keep = {}, None, []
        self.DAY_NOTES = []      # 12-03 — 그날 1군 검사 알림(`day_check` — 날짜 · 단계 · 팀 · 선수 · 코드 · 왜) 쌓음(노트북이 표로 볼 수 있게)
        self._note_wait = []     # 12-03 열째 — 명단 알림 파일에 쓰지 못한 것(날짜 셀 끝에 다시 씀)
        self._xlsx_said = None   # 12-03 열셋째 — '엑셀 파일 없음' 을 파일마다 한 번만 찍음
        # {투타: {선수 코드: 타석표에 그 구실로 처음 나온 날짜}} — '그 날짜 전 기록이 한 줄도 없는 선수'를 가리는 데 씀(타자 기록만 있는 선수가 투수로 올라오면 투수로는 기록 없음)
        self.FIRST = {kd: {int(c): str(d)[:10] for c, d in self.PA.groupby(col).game_date.min().items()} for kd, col in (("타자", "batter_code"), ("투수", "pitcher_code"))}

    def n_of(self, stage):
        """그 단계에 굴리는 수 — ① N_SIM_1 · ② N_SIM_2(12-01 사용자 — 단계마다 따로)."""
        return int(getattr(self, self.N_OF[stage]))

    # ---- 기록 없는 선수의 묶음(12-01 사용자)
    def groups(self, date):
        """1군 등록 말소 기록의 '묶음' 칸 — 그 시즌 · 그 날짜까지의 줄 → {코드: 묶음}. 같은 선수는 나중 줄이 이김.
        ① 도 그 날짜 줄까지 읽음: 묶음은 그 선수가 누구인지(알려진 사실)이고 명단 이동이 아님 — 당일 등록 줄의 선수는 ① 명단에 안 들어가므로(예고 선발만 예외) 값에 안 닿음."""
        def make():
            mv = self._m(date, "moves", lambda: RO.read_moves(self.MOVES_CSV))
            if not len(mv):
                return {}
            x = mv[(mv.날짜 <= date) & (mv[RO.MOVE_GROUP] != "") & (mv.날짜.str[:4] == self.SEASON)].sort_values(["날짜", "순서"])
            out, bad = {}, []
            for r in x.itertuples(index=False):
                if not str(r.코드).strip() and r.투타 not in RO.MOVE_ROLES:
                    bad.append(f"{r.날짜} {r.팀} {r.선수} — 묶음을 적은 줄은 코드나 투타(투수 · 타자)가 있어야 함"); continue
                c = int(r.코드) if str(r.코드).strip() else self.find(r.선수, r.팀, r.투타)
                if c is None:
                    bad.append(f"{r.날짜} {r.팀} {r.선수} — 묶음을 적은 선수를 못 찾음(코드 칸을 채우거나 임시 선수로 등록)"); continue
                out[int(c)] = getattr(r, RO.MOVE_GROUP)
            if bad:
                raise ValueError("1군 등록 말소 기록의 '묶음' 줄이 틀렸습니다:\n  " + "\n  ".join(bad))
            return out
        return self._m(date, "groups", make)

    def no_record(self, ent, date, known=(), more=()):
        """명단(ent {팀: {"투수": [코드], "타자": [코드]}}) + more [(팀, 투타, 코드)] 가운데 그 날짜 전 기록이 한 줄도 없고 묶음도 모르는(known 에 없는) 선수 → [(팀, 투타, 코드, 이름)]."""
        rows = [(t, kd, int(c)) for t in ent for kd in ("투수", "타자") for c in ent[t][kd] if c is not None] + [(t, kd, int(c)) for t, kd, c in more]
        out, seen = [], set()
        for t, kd, c in rows:
            if (c, kd) in seen or c in known or self.FIRST[kd].get(c, "9999") < date:
                continue
            seen.add((c, kd))
            out.append((t, kd, c, self.SEA.names.get(c) or ""))
        return out

    def base_groups(self):
        """날짜와 무관하게 아는 묶음 {코드: 묶음} — 시즌 재료의 고정 표(명단변동 CSV) + 임시 선수 파일에 적힌 묶음."""
        fix = dict(self.SEA.gb.fix) if self.SEA.gb is not None else {}
        for c, w in self.TEMP.who.items():
            g = (self.TEMP.info.get(w["이름"]) or {}).get("묶음")
            if g and int(c) not in fix:
                fix[int(c)] = g
        for c, g in getattr(self.TEMP, "real_group", {}).items():      # 임시 코드 → 실제 코드가 된 선수: 파일에 적힌 묶음이 이어짐
            fix.setdefault(int(c), g)
        return fix

    def _gb_with(self, gb, fix):
        """묶음 고정 표 fix 를 단 `GroupBase` 사본(같으면 그대로) — 달라진 선수만 다시 판정하고 공용 표는 고치지 않음."""
        if gb is None or fix == gb.fix:
            return gb
        g = copy.copy(gb)
        ch = {c for c in set(fix) | set(g.fix) if fix.get(c) != g.fix.get(c)}
        g.fix, g._lab = fix, {k: v for k, v in g._lab.items() if k[1] not in ch}
        self._keep.append(g)
        return g

    def _group_fix(self, date, ent, more):
        """그 날짜 · 그 단계의 묶음 고정 표({코드: 묶음}) = 시즌 재료의 고정 표(명단변동 CSV) + 임시 선수 파일의 묶음 + 등록 말소 기록의 '묶음' 칸.
        그 날짜 전 기록이 한 줄도 없는데 묶음도 없는 선수가 있으면: AUTO_GROUP(리허설)이면 예전처럼 이름 · 생년 자동 판정, 아니면 멈추고 물음(이름 규칙으로 조용히 정하지 않음)."""
        fix = self.base_groups()
        fix.update(self.groups(date))
        lost = self.no_record(ent, date, fix, more)
        if lost and not self.AUTO_GROUP:
            mv = self._m(date, "moves", lambda: RO.read_moves(self.MOVES_CSV))      # 이름이 시즌 재료에 없는 선수(기록 없음)는 등록 말소 기록의 이름으로 보여 줌
            nm_of = {int(c): n for c, n in zip(mv.코드, mv.선수) if str(c).strip()}
            lost = [(t, kd, c, nm or nm_of.get(c, "")) for t, kd, c, nm in lost]
            raise RuntimeError(f"{date} 멈춤 — 기록이 한 줄도 없는데 묶음을 모르는 선수 {len(lost)}명: "
                               + " · ".join(f"{t} {nm or '(이름 없음)'}({c} · {kd})" for t, kd, c, nm in lost[:20]) + (" …" if len(lost) > 20 else "")
                               + f" — 묶음({' · '.join(RO.MOVE_GROUPS[1:])})을 알려 주세요(1군 등록 말소 기록의 '묶음' 칸에 적습니다 — 그 날짜까지의 줄)")
        return fix

    # ---- 그날 재료(날짜가 바뀌거나 날짜 표 파일이 바뀌면 버림)
    def _stamp(self):
        """날짜 표 두 파일 · 1군 등록 말소 기록 · 선수명단 · 경기 전 명단 CSV 의 (크기, 고친 시각) — 같은 커널에서 파일에 줄을 더한 뒤 같은 셀을 다시 돌리면 그날 재료(명단 · 선발 · 라인업 타자)를 새로 만들게."""
        out = []
        for p in (self.SP_CSV, self.LU_CSV, self.MOVES_CSV, self.LIST_CSV, self.DAY_LIST_CSV):
            try:
                st = os.stat(p)
                out.append((st.st_size, st.st_mtime_ns))
            except FileNotFoundError:
                out.append(None)
        return tuple(out)

    def _m(self, date, name, fn):
        at = (date, self._stamp())
        if self._memo_at != at:
            self._memo, self._memo_at = {}, at
        if name not in self._memo:
            self._memo[name] = fn()
        return self._memo[name]

    def tables(self):
        """날짜 표 둘을 읽음(부를 때마다 — 파일이 바뀌면 바로 따라감). 반환 (예고 선발 사전, 발표 라인업 사전, 아홉 자리가 안 찬 경기 목록)."""
        sp = starters_of(read_table(self.SP_CSV, SP_COLS), self.find)
        lu, part = lineups_of(read_table(self.LU_CSV, LU_COLS), self.find)
        if len(self.TEMP.who) > len(getattr(self.TEMP, "_done", ())):      # 날짜 표의 이름을 찾다가 새로 생긴 임시 선수(기록에 없는 이름) — 이름 · 손을 시즌 재료에 넣음(그 선수만 더함)
            self.TEMP.register(self.SEA)
            self._memo, self._memo_at = {}, None                          # 그날 재료의 손 표 사본을 다시 만들게
        return sp, lu, part

    def fp_before(self, date):
        """그 날짜 전 마지막 수집 경기까지의 자료 지문(그 시즌 수집 경기가 그 날짜 전에 없으면 시즌 전 지문)."""
        last = None
        for d, i in self._gdate:
            if d >= date:
                break
            last = i
        return ("시즌 전", self.FP0) if last is None else ("직전", self._fpbase[last])

    def ent(self, date, st):
        """그 날짜 · 그 단계의 10개 구단 (명단 {팀: {"투수": [코드], "타자": [코드]}}, {팀: 어디서 온 명단인지 글자}) — 직전 경기 명단(그 시즌 경기가 없으면 ENT0) + 1군 등록 말소 기록.
        ① = 전날까지 줄 + 그 날짜 '개막' 줄 · 당일 결장 안 뺌 / ② = 그 날짜 줄까지 · 당일 결장 뺌(`_4_roster.today` · `apply_moves` 의 stage)."""
        def make():
            e, src = RO.today(self.ROS, self.OUT_C, date, self.TEAMS, self.SEASON, fallback=self.ENT0, log=None, stage=st)
            L = self._m(date, "daylist", lambda: DL.read_list(self.DAY_LIST_CSV))
            if st == 1:                                           # 12-03 열셋째 사용자 — ① 출발점 = 그 팀 마지막 경기 날 받은 명단(없으면 직전 경기 명단) — 그 뒤 등록 · 말소는 아래 `apply_moves` 가 더함
                for t in self.TEAMS:
                    g = RO.last_game_date(self.ROS, t, date, self.SEASON)
                    x = DL.team_ent(L, g, t) if g else None
                    if x is not None:
                        e[t], src[t] = x, f"받은 명단({g})"
            moves = self._m(date, "moves", lambda: RO.read_moves(self.MOVES_CSV))      # 파일이 바뀌면 `_m` 이 버리고 다시 읽음
            e, note = RO.apply_moves(e, moves, self.ROS, date, self.SEASON, self.find, self.OUT_C, log=None, stage=st)
            src = {t: src[t] + (f" + {note[t]}" if t in note else "") for t in self.TEAMS}
            if st == 2:                                           # 12-03 열셋째 사용자 — ② = 그날 받은 명단이 정본(없는 팀은 지금 길). 지금 길과 다르면 '등록말소와 다름' 알림
                got = {t: x for t in self.TEAMS if (x := DL.team_ent(L, date, t)) is not None}
                self._put_notes(DL.compare(got, e, date), "경기 전 예상2 · 받은 명단")
                for t, x in got.items():
                    e[t], src[t] = x, "그날 받은 명단(" + " · ".join(sorted(set(L[(L.날짜 == date) & (L.팀 == t)].출처))) + ")"
            self._day_check(e, date, st, moves)
            return e, src
        return self._m(date, ("ent", st), make)

    def _day_check(self, e, date, st, moves):
        """12-03 사용자 — ① ② 그날 1군 검사(`_4_roster27.day_check`): 멈출 것이 있으면 모두 찍고 멈춤, 알림은 그날 그 단계에 한 번 찍고 `DAY_NOTES` 에 쌓음.
        기록 사슬(등록 말소 기록만으로 만든 그날 1군)과 다르면 알림만(사용자 — 명단 출처는 지금 길)."""
        L = self._m(date, "list", lambda: R27.read_list(self.LIST_CSV))
        chain, lost = R27.day_chain(moves, date, st, self.SEASON, self.find)
        stops, notes = R27.day_check(e, date, st, L, names=self.SEA.names, chain=chain,
                                     group_of=self._m(date, "group_of", lambda: self._group_of(date)), out_c=self.OUT_C)
        notes += [{"날짜": date, "단계": st, "팀": "", "선수": x, "코드": None, "왜": "기록 사슬 — 코드를 못 찾아 넘긴 기록 줄"} for x in lost]
        lab = f"경기 전 예상{st}"
        self._put_notes(notes, lab)                               # 12-03 열째 사용자 — 처음 나온 알림을 그날 바로 파일에(멈춰도 먼저 쌓음)
        if stops:
            self._put_notes(stops, lab, kind=STOP_KIND)
            raise RuntimeError(f"⏹ {date} {lab} 그날 1군 검사 멈춤 {len(stops)}건:\n  "
                               + "\n  ".join(f"{x['팀']} {x['선수']}" + (f"({x['코드']})" if x["코드"] is not None else "") + f" — {x['왜']}" for x in stops))
        self.DAY_NOTES = [x for x in self.DAY_NOTES if (x["날짜"], x["단계"]) != (date, st)] + notes      # 같은 날짜 · 단계를 다시 만들면 바꿔 넣음(겹쳐 쌓지 않음)
        if self.log:
            k = [x for x in notes if not x["왜"].startswith(("인원 ", "기록 사슬 없음"))]
            nochain = sorted({x["팀"] for x in notes if x["왜"].startswith("기록 사슬 없음")})
            if nochain and (self.SEASON, tuple(nochain)) != getattr(self, "_nochain_said", None):      # 개막 줄 없는 팀은 시즌에 한 번(바뀔 때)만 찍음
                self._nochain_said = (self.SEASON, tuple(nochain))
                self.log(f"   {date} {lab} 기록 사슬 없음(그 시즌 '개막' 줄이 없는 팀 — 견주지 않음): " + " · ".join(nochain))
            if k:
                by = {}
                for x in k:
                    by.setdefault(x["왜"], []).append(f"{x['팀']} {x['선수']}({x['코드']})")
                self.log(f"   {date} {lab} 그날 1군 검사 알림 {len(k)}건 — " + " / ".join(f"{w}: " + " · ".join(v[:8]) + (f" 외 {len(v) - 8}" if len(v) > 8 else "") for w, v in by.items()))

    def _put_notes(self, rows, lab, kind=None):
        """알림 · 멈춤을 명단 알림 파일에 바로 덧붙이고 새로 쌓은 것을 '오늘 새 명단 알림 N건'과 목록으로 찍음.
        파일을 못 열면(엑셀로 열어 둠 등 — `OSError`) 경고 줄을 찍고 `_note_wait` 에 두었다가 날짜 셀 끝에 다시 씀(`하루_굴리기`).
        칸 어긋남 · 인코딩 오류 등 다시 해도 안 풀리는 오류는 그대로 멈춤(원인이 경고 줄에 묻히지 않게)."""
        path = note_path(self.LEDGER_DIR, self.SEASON, self.RH)
        try:
            add = append_notes(path, rows, kind=kind)
        except OSError as e:
            self._note_wait.append((rows, lab, kind))
            if self.log:
                self.log(f"   ⚠ 명단 알림을 쌓지 못함({type(e).__name__}: {e}) — 날짜 셀 끝에 다시 씁니다")
            return []
        if add and self.log:
            self.log(f"   오늘 새 명단 알림 {len(add)}건({lab}" + (f" · {kind}" if kind else "") + "):\n"
                     + "\n".join(f"     {r['알림 종류']} — {r['팀']} {r['선수']}" + (f"({r['코드']})" if r["코드"] else "") + f" — {r['내용']}" for r in add))
        return add

    # ---- 경기 전 1군 명단(12-03 열셋째 사용자 — `_4_daylist`)
    def fetch_day(self, day):
        """그날 경기 가운데 명단 CSV 에 아직 없는 경기의 경기 전 1군 명단을 받아 덧붙이고(실전 = 사이트 · 리허설 = 2026 원본), 월별 엑셀 그날 시트에 적거나 되읽음.
        못 받은 경기는 명단 알림 '받기 실패'(그날은 지금 길로 굴림). 실전에서 그 날짜가 아직 오지 않았으면 받지 않음(① 은 전날 굴리므로)."""
        date = day.date
        L = DL.read_list(self.DAY_LIST_CSV)
        todo = [g for g in day.games if gkey(g) not in DL.games_of(L, date)]
        rows, fails, src = [], [], DL.SRC_FETCH if self.FETCH else DL.SRC_RAW
        if todo and self.FETCH:
            today = datetime.datetime.now(KST).date().isoformat()
            if date > today:
                self.log(f"  명단 받기 — {date} 는 아직 경기 날이 아님(오늘 {today}) — 받지 않음")
            else:
                if date < today:                                  # 지난 날을 뒤늦게 받으면 경기 뒤 응답(교체로 나온 선수가 Lineup 에 섞임) — 출처에 표시
                    src = DL.SRC_FETCH + "(경기 뒤)"
                    self.log(f"  ⚠ 명단 받기 — {date} 는 지난 날(오늘 {today}) — 경기 뒤 화면이라 출처를 '{src}'로 적음")
                rows, fails = DL.fetch_games(todo, self.SEASON, log=self.log)
        elif todo:
            miss = []
            for g in todo:
                try:
                    r = DL.from_raw(_paths.RAW, g, self.SEASON)
                except DL.FetchFail as e:                         # 원본에 두 팀 명단이 다 없음(반쪽) — 알림 · 그 경기는 지금 길
                    fails.append((g, f"리허설 원본 — {e}"))
                    continue
                if r is None:
                    miss.append(f"{g['원정']} @ {g['홈']}")
                rows += r or []
            if miss:
                self.log(f"  명단 받기(리허설) — 원본 없는 경기 {len(miss)}개(아직 안 치렀거나 수집 전 — 지금 길로 굴림): " + " · ".join(miss))
        new = DL.append_list(self.DAY_LIST_CSV, rows, src) if rows else 0
        if rows:
            self.log(f"  명단 받기({src}) — {len({DL._gk(r) for r in rows})}경기 · {new}줄 → {os.path.basename(self.DAY_LIST_CSV)}")
        if fails:
            self._put_notes([{"날짜": date, "단계": 2, "팀": f"{g['원정']} @ {g['홈']}", "선수": "", "코드": None, "왜": f"받기 실패 — {why}"} for g, why in fails],
                            "명단 받기", kind=FETCH_FAIL)
        self.xlsx_day(day)

    def xlsx_day(self, day):
        """월별 엑셀 그날 시트 — 팀 단위로: 명단 CSV 에 있는데 시트에 한 명도 없는 팀은 적고(처음 · 늦게 받은 경기 · 지난번 파일이 열려 있던 날),
        시트에 이름이 있는 팀은 되읽어 CSV 와 다르면 그 팀 줄만 '엑셀 고침'으로 바꿈(다른 팀 줄은 그대로). 더블헤더 팀 · 구분을 모르는 새 선수는 안 바꾸고 알림.
        파일이 열려 있거나 꼴이 다르면 알림을 남기고 CSV 로 굴림. 폴더를 안 주면(리허설) 아무것도 안 함 · 파일이 없으면 한 번 알림."""
        if not self.XLSX_DIR:
            return
        date = day.date
        p = DL.xlsx_path(self.XLSX_DIR, self.SEASON, date)
        if not os.path.exists(p):
            if self._xlsx_said != p:
                self._xlsx_said = p
                self.log(f"  엑셀 없음({os.path.basename(p)}) — 명단은 CSV 로만")
            return
        L = DL.read_list(self.DAY_LIST_CSV)
        mine = L[L.날짜 == date].to_dict("records")
        if not mine:
            return
        note = lambda why: self._put_notes([{"날짜": date, "단계": 2, "팀": "", "선수": "", "코드": None, "왜": why}], "엑셀", kind=XLSX_KIND)
        known = {(r["선수"], DL.XLSX_TEAM.get(r["팀"], r["팀"])): int(r["코드"]) for r in mine}
        try:
            got, lost, pos = DL.read_xlsx(p, date, known=known)
            if got is None:
                note(f"엑셀에 {date} 시트가 없음({os.path.basename(p)})")
                return
            csv_set = {}
            for r in mine:
                csv_set.setdefault(r["팀"], set()).add(int(r["코드"]))
            new_teams = sorted(t for t in csv_set if t not in got)
            if new_teams:                                                 # 시트에 한 명도 없는 팀 → 적음
                prev = {int(r["코드"]): r["팀"] for r in L[L.날짜 < date].sort_values("날짜").to_dict("records")}      # 그 선수의 가장 최근 명단 CSV 팀(이적 판단)
                st, k = DL.write_xlsx(p, date, [r for r in mine if r["팀"] in new_teams], prev_team=prev)
                self.log(f"  엑셀 {os.path.basename(p)} {date} — {st}" + (f" {k}명" if k else "") + f"({' · '.join(new_teams)})")
                if st.startswith("자리 모자람"):
                    note(f"엑셀 {st}(이 팀들 {' · '.join(new_teams)} 은 한 줄도 안 적음 — 명단은 CSV 로)")
        except DL.XLSX_ERRORS as e:
            note(f"엑셀을 열거나 쓰지 못함({type(e).__name__}) — 파일이 열려 있으면 닫고 이 셀을 다시 돌리면 적힘 · 이번에는 CSV 로 굴림")
            self.log(f"  ⚠ 엑셀 {os.path.basename(p)} 을 쓰지 못함({type(e).__name__}: {e}) — CSV 로 굴림")
            return
        if lost:                                                          # 되읽기 — 코드를 못 찾은 이름이 있으면 CSV 를 안 바꿈(조용히 빼지 않게)
            note(f"엑셀 이름 못 찾음 {len(lost)}명: " + " · ".join(lost[:10]) + " — 선수명단 시트에 없거나 동명이인(팀 · 생년 칸을 채우면 찾음)")
            return
        games_of = {}
        for g in day.games:
            for t in (g["원정"], g["홈"]):
                games_of.setdefault(t, []).append(g)
        old = {(r["팀"], int(r["코드"])): r for r in mine}
        out, fix, skip = [], [], []
        for t in sorted(set(got) & set(csv_set)):
            if got[t] == csv_set[t]:
                continue
            gs = games_of.get(t) or []
            unknown = [c for c in got[t] if (t, c) not in old and pos.get(c) in ("", None)]
            if len(gs) != 1 or unknown:
                skip.append(f"{t}(" + ("더블헤더" if len(gs) > 1 else "그날 경기 없음" if not gs else f"구분 모르는 선수 {sorted(unknown)}") + ")")
                continue
            g = gs[0]
            for c in sorted(got[t]):
                o = old.get((t, c)) or {}
                kd = o.get("구분") or ("투수" if pos.get(c) == "투수" else "타자")
                out.append({"날짜": date, "원정": g["원정"], "홈": g["홈"], "더블헤더": str(g.get("더블헤더") or "0"), "팀": t, "구분": kd,
                            "출전": o.get("출전", ""), "타순": o.get("타순", ""), "선수": o.get("선수", ""), "코드": str(c)})
            fix.append((t, len(got[t] - csv_set[t]), len(csv_set[t] - got[t])))
        if skip:
            note("엑셀과 CSV 가 다르지만 안 바꿈: " + " · ".join(skip))
        if fix:
            DL.replace_teams(self.DAY_LIST_CSV, date, {t for t, _, _ in fix}, out)
            note("엑셀 고침 — " + " · ".join(f"{t} 엑셀에만 {a}명 · CSV 에만 {b}명" for t, a, b in fix) + " → 그 팀 명단 CSV 를 엑셀대로 바꿈")
            self.log("  엑셀 고침 — " + " · ".join(f"{t}(+{a} −{b})" for t, a, b in fix))

    def _group_of(self, date):
        """그 날짜 엔진 묶음 판정 함수(코드, 투타) → 묶음 — 시즌 재료 `GroupBase` + 고정 표(명단변동 CSV · 임시 선수 파일 · 등록 말소 기록 '묶음' 칸). 묶음 기준점을 안 쓰면 None."""
        if self.SEA.gb is None:
            return None
        fix = self.base_groups()
        fix.update(self.groups(date))
        g = copy.copy(self._gb_with(self.SEA.gb, fix))
        g._lab = dict(g._lab)                              # 검사용 사본 — 공용 판정 기억(`_lab`)에 값을 더하지 않음
        return lambda c, kd: g.label("p" if kd == "투수" else "b", int(c), None, self.SEASON)

    def _ext0(self, date):
        """그 날짜 **전** 줄만으로 만든 그날 명단 틀(`_4_season_pit.RosterExtra`) — 그 날짜 경기 줄을 안 보므로 리허설과 실전이 같은 길(그날 명단 = 아래에서 넣는 now 값)."""
        return self._m(date, "ext0", lambda: SP.RosterExtra(self.ROS[self.ROS["날짜"].astype(str).str[:10] < date]))

    def sea_of(self, date, st):
        """그 날짜 · 그 단계(1 · 2)의 시즌 재료 사본 — 설정 STAGE · 그날 명단(`extra`) · 대주자 벤치(`day_bat`)만 새로 달고 나머지는 같은 재료를 가리킴.
        그날 명단 = `ent(날짜, 단계)` 의 10개 구단 + 날짜 표의 그날 예고 선발(역할 '선발') + (② 만) 그날 발표 라인업 타자 + 임시 선수.
        `day_known` = 그날 예고 선발 · (② 만) 발표 라인업 — 타석표의 그날 실제 선발 · 라인업 대신 이 값만 읽게(12-01 사용자)."""
        if st not in (1, 2):
            raise ValueError(f"sea_of — 단계는 1 또는 2: {st!r}")

        def make():
            ent, _ = self.ent(date, st)
            sp, lu, _ = self.tables()
            starters = [c for k, v in sp.items() if k[0] == date for c in v["선발"] if c is not None]
            o = copy.copy(self.SEA)
            o.cfg = {**self.SEA.cfg, "STAGE": st}
            o.hb, o.hp, o._sw_from = dict(self.SEA.hb), dict(self.SEA.hp), None      # 손 표 사전은 사본(명단 양타를 넣는 `set_switch` 가 시즌 재료를 안 고치게)
            bats, pits = LVX.now_extra(o, ent, starters, self.TEMP)
            if st == 2:
                bats = set(bats) | {int(c) for k, v in lu.items() if k[0] == date for l in v.values() for c in l if c is not None}
            ext = copy.copy(self._ext0(date))
            ext.now_bats, ext.now_pits = set(int(c) for c in bats), dict(pits)
            o.extra = ext
            # 12-01 사용자 — ① ② 가 아는 '그날 선수' = 날짜 표의 예고 선발(① ②) · 발표 라인업(② 만). 이 값이 있으면 `start_codes` 가 타석표의 그날 줄을 안 읽음(경기 뒤에 다시 굴려도 같은 값)
            o.day_known = {date: (st, frozenset(int(c) for k, v in lu.items() if k[0] == date for l in v.values() for c in l if c is not None) if st == 2 else frozenset(),
                                  {int(c): pits[int(c)] for c in starters})}
            self._keep.append(o.day_known)                      # 아래 day_bat 과 같은 이유(동시 계산 쪽이 칸의 id 로 같은 재료인지 봄 — 놓으면 id 가 다시 쓰임)
            if self.SEA.gb is not None:                         # 12-01 사용자 — 기록 없는 선수의 묶음: 사용자가 알려 준 값(등록 말소 기록 '묶음' 칸)으로. 모르면 멈춤(`_group_fix`)
                more = [(k[1 + i], "투수", c) for k, v in sp.items() if k[0] == date for i, c in enumerate(v["선발"]) if c is not None] + [(t, "타자", c) for k, v in lu.items() if k[0] == date and st == 2 for t, l in v.items() for c in l if c is not None]
                o.gb = self._gb_with(self.SEA.gb, self._group_fix(date, ent, more))
            o.day_bat = None
            if o.cfg.get("PINCH_RUN"):
                o.day_bat = {date: {t: list(ent[t]["타자"]) for t in ent}}
                self._keep.append(o.day_bat)                    # 날짜 재료 기억(`_4_season_ind._RUN2_MEMO`)이 이 사전의 id 를 열쇠로 씀 — 놓으면 id 가 다시 쓰여 다른 단계 벤치가 섞일 수 있음
            return o
        return self._m(date, ("sea", st), make)

    def mats(self, date, st):
        """그 날짜 · 그 단계의 굴림 재료 (시즌 재료 사본, 날짜 재료 S, 주루 확률, 개인 팀 구장 값, 명단)."""
        def make():
            sea = self.sea_of(date, st)
            S = sea.state(date)
            return sea, S, self.RR_of(date), self.X_of(date, S, sea), self.ent(date, st)[0]
        return self._m(date, ("mats", st), make)

    def lineups(self, date, st, g, lu):
        """그 경기 두 팀 라인업 (원정 9명, 홈 9명, 방법 글자) — ① 은 그 날짜 전 기록으로 예상(그 단계 명단 안에서), ② 는 날짜 표의 발표 라인업."""
        if st == 2:
            v = lu[gkey(g)]
            return list(v[g["원정"]]), list(v[g["홈"]]), "발표 라인업"
        ent = self.ent(date, st)[0]
        a, ha = LV.predict_lineup(self.PA, g["원정"], self.SEASON, self.PRIOR, ent[g["원정"]]["타자"] or None, before=date)
        h, hh = LV.predict_lineup(self.PA, g["홈"], self.SEASON, self.PRIOR, ent[g["홈"]]["타자"] or None, before=date)
        return a, h, f"예상 라인업({ha}|{hh})"

    def stadium_of(self, g, sp):
        given = g.get("구장") or (sp.get(gkey(g)) or {}).get("구장") or ""
        return self.stadium(g["홈"], g["날짜"], VER.park_name(given, g["날짜"]))     # 12-02 사용자 — 일정 표 · 날짜 표의 '대전' 도 날짜로(새 구장 = '대전 볼파크', `_4_ver.park_name`)

    def park_note(self, park):
        """배율 표에 없는 구장에서 멈출 때 같이 보여 줄 줄(12-02 사용자) — 그 구장의 지난 경기 실측(시즌마다 경기 수 · 경기당 득점(두 팀 합) ·
        경기당 홈런 · 타석당 득점)과 같은 시즌 리그 평균을 나란히, 구장 크기(`PARK_SIZE`). 실제 점수(공식)이고 엔진 기준 득점이 아님."""
        P = self.PA
        out = [f"      구장 크기: {PARK_SIZE[park]}"] if park in PARK_SIZE else []
        x = P[P.stadium == park]
        if not len(x):
            return out + ["      지난 경기 실측: 타석표에 이 구장 경기가 없음"]

        def line(t):
            n = t.game_id.nunique()
            return n, t.runs.sum() / n, t.oc.isin(["HR", "4B"]).sum() / n, t.runs.sum() / len(t)
        for sn, g in x.groupby("season"):
            n, r, h, rp = line(g)
            ln, lr, lh, lrp = line(P[P.season == sn])
            out.append(f"      {sn} {park} 실측 {n}경기: 경기당 득점 {r:.2f} · 경기당 홈런 {h:.2f} · 타석당 득점 {rp:.3f}"
                       f"  |  {sn} 리그 평균 {ln}경기: {lr:.2f} · {lh:.2f} · {lrp:.3f}  (타석당 득점 비 {rp / lrp:.2f})")
        return out

    # ---- 단계마다 자료가 있는 경기
    def ready(self, stage, day):
        if stage == "③":
            have = set(self.GAMES._k)
            return [g for g in day.games if gkey(g) in have]
        sp, lu, _ = self.tables()
        ok = [g for g in day.games if gkey(g) in sp and None not in sp[gkey(g)]["선발"]]
        return ok if stage == "①" else [g for g in ok if gkey(g) in lu]

    # ---- 열쇠
    def version(self):
        return repr(VER.code(SS, PP.RS, LV, "_4_live_ind", "_4_pen_pick", IND, "_4_pitchseq", "_4_lineup_tier", "_4_roster", "_4_alt_park", "_4_day", "_4_daylist"))

    def _marks(self, date, st):
        """그 날짜 · 그 단계의 (손 표, 그날 구장 상황 배율 값 지문) — `_4_season_ind.game_marks` 가 수집된 경기에 붙이는 몫과 같은 재료(두 겹: 입력이 같으면 기록에서 읽음)."""
        def make():
            sea = self.sea_of(date, st)
            hands = sea._side_keys({}, date).get("hands") or ({}, {})
            mark = IND.day_marks(sea, self.PAX, self.RUN_W, [date], lambda d: self.fp_before(date), self.DAY_REC, log=None)[date]
            return hands, mark
        return self._m(date, ("marks", st), make)

    def key(self, day, stage, g):
        """① ② 열쇠 — 그 날짜 전 자료 지문 · 설정(단계 포함) · 굴린 수 · seed · 구장 · 선발 · (②) 라인업 · 두 팀 명단 + 그 경기 몫(선 쪽 고정 · 선수마다 묶음 · 손 · 그날 배율 값) · 불펜 모형.
        ① 의 예상 라인업은 그 날짜 전 자료와 명단으로 정해져 따로 안 넣음. ③ 은 `review_games` 가 경기마다 저장할 때의 열쇠를 그대로 씀(`review`)."""
        if stage == "③":
            raise ValueError("key — ③ 의 열쇠는 굴린 뒤 `review` 가 줄에 적음")
        st, date = STAGE_NO[stage], day.date
        sp, lu, _ = self.tables()
        k = gkey(g)
        ent = self.ent(date, st)[0]
        sea = self.sea_of(date, st)
        asp, hsp = sp[k]["선발"]
        lus = lu.get(k) if st == 2 else None
        e2 = {t: ent.get(t, {"투수": [], "타자": []}) for t in (g["원정"], g["홈"])}
        codes = {int(c) for v in e2.values() for kd in ("투수", "타자") for c in v[kd]} | {int(asp), int(hsp)} | {int(c) for l in (lus or {}).values() for c in l}
        pit = {int(c) for v in e2.values() for c in v["투수"]} | {int(asp), int(hsp)}
        (hb, hp), mark = self._marks(date, st)
        gb = getattr(sea, "gb", None)
        more = sorted((c, None if gb is None else gb.label("p" if c in pit else "b", c, None, self.SEASON), hb.get(c), hp.get(c)) for c in codes)
        side = sorted((c, s) for c, a, b, s in VER.side_fix() if a <= date <= b and c in codes)
        now_p = sea.extra.now_pits                                # 12-01 사용자 — 그 경기 투수의 (역할, 이름): 기록 없는 투수(임시 선수)는 역할이 출발점을 정함 → 역할 · 이름을 바꾸면 그 선수가 나오는 경기만 다시
        roles = sorted((c, tuple(now_p[c]) if c in now_p else None) for c in pit)
        return SS.key("7 날짜별", stage, k, self.fp_before(date), tuple(sorted(sea.cfg.items())), self.tag, self.n_of(stage),
                      game_seed(*k), self.stadium_of(g, sp), (asp, hsp), None if lus is None else sorted(lus.items()), RO.ekey(e2), side, more, roles, mark, PP._mkey(self.PICK[1]))

    # ---- ① · ②
    def jobs(self, day, stage):
        """그 단계에 굴릴 일감 [(경기 줄, 일감 dict(`_4_lineup_tier.play_jobs` 형식), 방법 글자)] 과 굴림 재료 — 부가 산출 셀도 같은 재료 · 같은 seed 를 쓰게 따로 뺌.
        계산 못 하는 경기(선발 · 타자 확률 없음 · 라인업 빈 자리)는 알리고 뺌."""
        st, date = STAGE_NO[stage], day.date
        sp, lu, _ = self.tables()
        sea, S, RR, X, ent = self.mats(date, st)
        out = []
        for g in day.games:
            k = gkey(g)
            asp, hsp = sp[k]["선발"]
            alu, hlu, how = self.lineups(date, st, g, lu)
            bad = [f"선발 {sea.names.get(c, c)} 확률 없음" for c in (asp, hsp) if c not in S["V"]["pit"]]
            bad += [f"{t} 라인업에 빈 자리" for t, l in ((g["원정"], alu), (g["홈"], hlu)) if any(c is None for c in l)]
            bad += [f"타자 {sea.names.get(c, c)} 확률 없음" for l in (alu, hlu) for c in l if c is not None and c not in S["V"]["bat"]]
            if bad:
                self.log(f"    {stage} {g['원정']} @ {g['홈']} — 계산 못 함(장부에 안 적음): " + " · ".join(bad))
                continue
            park = self.stadium_of(g, sp)
            if park not in X["park"]:                             # 12-02 사용자 — 그 날짜 배율 표(그 시즌 그 날짜 전 + 앞 두 시즌)에 없는 구장: 엔진이 조용히 리그 평균(배율 1)으로 굴림
                msg = f"구장 {park!r}({date} {g['원정']} @ {g['홈']})이 그 날짜 구장 배율 표에 없음(표에 있는 구장: {' · '.join(sorted(map(str, X['park'])))})"
                if not self.RH:
                    raise ValueError("⏹ " + msg + " — 실전은 멈춥니다. 어느 구장 값으로 굴릴지 알려 주세요(일정 표 구장 칸을 고치거나 배율을 정함)\n"
                                     + "\n".join(self.park_note(park)))
                self.log("    ⚠ " + msg + " — 리허설이라 구장 배율 없이(리그 평균) 굴림")
            out.append((g, dict(home=g["홈"], away=g["원정"], hlu=hlu, alu=alu, hsp=hsp, asp=asp, n=self.n_of(stage), stadium=self.stadium_of(g, sp), seed=game_seed(*k),
                                tag=f"{stage} {g['원정']} @ {g['홈']}"), how))
        return out, (sea, S, RR, X, ent)

    def roll(self, day, stage):
        todo, (sea, S, RR, X, ent) = self.jobs(day, stage)
        res = TIER.play_jobs(sea, S, RR, ent, X, self.PICK, day.date, [j for _, j, _ in todo], n_workers=self.N_WORKERS, per_worker_gb=self.W_GB, log=self.log) if todo else []
        if todo:                                                  # 12-02 사용자 — 그날 출력에 '굴린 구장' 한 줄(제2구장 경기를 일정 표에 안 적어 본구장으로 굴렸는지 바로 보이게)
            self.log(f"    {stage} 굴린 구장: " + " · ".join(f"{g['홈']} @ {j['stadium']}" for g, j, _ in todo))
        return [_row(day, g, stage, self.key(day, stage, g), j["seed"], j["n"], A, H, j["asp"], j["hsp"], j["alu"], j["hlu"], how, stadium=j["stadium"]) for (g, j, how), (H, A) in zip(todo, res)]

    # ---- ③
    def review(self, day):
        ks = {gkey(g) for g in day.games}
        G = self.GAMES[self.GAMES._k.isin(ks)].drop(columns="_k")
        sea3, tag = self.SEA3, self.tag
        if self.SEA3.gb is not None:                          # 12-01 — ③ 도 사용자가 알려 준 묶음으로(① ② 와 같은 묶음). 그 경기 명단(수집 원본)에 기록 없는 선수가 묶음 없이 있으면 멈춤
            ros = self.ROS[self.ROS["날짜"].astype(str).str[:10] == day.date]
            ent3 = {t: {kd: [int(c) for c in g[g.구분 == kd].code] for kd in ("투수", "타자")} for t, g in ros.groupby("팀")}
            fix = self._group_fix(day.date, ent3, [])
            gb3 = self._gb_with(self.SEA3.gb, fix)
            if gb3 is not self.SEA3.gb:
                sea3 = copy.copy(self.SEA3)
                sea3.gb = gb3
                codes = {c for v in ent3.values() for l in v.values() for c in l}
                dif = sorted((c, v) for c, v in fix.items() if c in codes and self.SEA3.gb.fix.get(c) != v)
                if dif:                                        # 그날 명단 선수의 묶음이 시즌 재료와 다르면 ③ 저장 열쇠에도(경기 지문의 묶음 몫은 시즌 재료 기준이라)
                    tag = SS.key(self.tag, "묶음", dif)
        sea = LG.with_games(sea3, G)
        B, M = self.PICK
        res = PAR.cached_parallel([(review_games, dict(SEA=sea, E=self.ENT_OF, B=B, M=M, n=int(self.N_REVIEW), folder=self.FOLDER, RR_of=self.RR_of, tag=tag,
                                                       X_of=self.X_of3, fp=self.FP3))],
                                  f"{PP.tag_of(M)}{REVIEW_NAME}", swaps=self.swaps3(sea), n_workers=self.N_WORKERS, log=self.log)[0]
        by = {(str(r["날짜"])[:10], r["원정"], r["홈"], dh_of(r["game_id"])): (r, k, seed) for r, k, seed in res if isinstance(r, dict)}
        rows = []
        for g in day.games:
            hit = by.get(gkey(g))
            if hit is None or "actual" not in hit[0]:
                self.log(f"    ③ {g['원정']} @ {g['홈']} — 복기 결과가 없음(장부에 안 적음)")
                continue
            r, k, seed = hit
            n = int(self.N_REVIEW)
            cnt = {t: np.rint(np.asarray(r["actual"]["분포"][t], float) * n).astype(int) for t in ("원정", "홈")}
            s = LG.team_summary(r, "actual", g["홈"], self.MY_TEAM)
            alu, asp, _ = SS.actual_side(self.PA, r["game_id"], g["원정"])
            hlu, hsp, _ = SS.actual_side(self.PA, r["game_id"], g["홈"])
            rows.append({"경기일": day.n, "날짜": g["날짜"], "원정": g["원정"], "홈": g["홈"], "더블헤더": g["더블헤더"], "단계": "③", "열쇠": k, "seed": seed, "굴린수": n,
                         "원정_예상득점": round(float(s["예상실점"]), 4), "홈_예상득점": round(float(s["예상득점"]), 4),
                         "원정_승": round(float(s["패"]), 5), "무": round(float(s["무"]), 5), "홈_승": round(float(s["승"]), 5),
                         "원정_분포": "|".join(str(int(v)) for v in cnt["원정"]), "홈_분포": "|".join(str(int(v)) for v in cnt["홈"]),
                         "원정선발": asp, "홈선발": hsp, "원정라인업": " ".join(str(c) for c in alu), "홈라인업": " ".join(str(c) for c in hlu), "늦게굴림": "", "굴린시각(KST)": "",
                         "견준시각": "", "구장": str(r.get("구장") or ""), "구장대조": "", "첫공시각": self.first_pitch().get(r["game_id"], ""),
                         "비고": f"실제 운용 · 공식 실제 {r['실제_원정']}:{r['실제_홈']}(분포 마지막 칸 = 20점 이상)"})
        return rows

    def first_pitch(self):
        """{game_id: 첫 공 시각} — 그 시즌 타석표에서 한 번만 읽음(③ 줄 `첫공시각` 칸)."""
        have = set(self.GAMES._k)                                  # 수집된 경기가 늘었으면(1번을 다시 돌린 뒤) 다시 읽음 — 한 번 빈칸으로 적히면 장부에 그대로 남으므로
        if getattr(self, "_first_pitch", None) is None or getattr(self, "_first_pitch_n", None) != len(have):
            self._first_pitch, self._first_pitch_n = first_pitch_times(self.SEASON), len(have)
        return self._first_pitch

    def park_check(self, rows3, date):
        """③ 줄(실제 구장)과 그 경기 ① ② '당시' 줄의 굴린 구장을 견줌(12-02 사용자) → ③ 줄에 `구장대조` 를 채워 돌려주고, 다른 경기는 경고 줄을 찍음(멈추지 않음).
        다시 굴리려면 일정 표 구장 칸을 실제 구장으로 고친 뒤 그 날짜 셀을 다시 돌림 — 처음 줄은 그대로 두고 '구장고침' 줄로 따로 남음(다시 굴릴지는 사용자가 정함)."""
        rolled = {}
        for st in ("①", "②"):
            for r in read_ledger(ledger_path(self.LEDGER_DIR, self.SEASON, st, self.RH)):
                if r["날짜"] == date and r["종류"] == "당시":
                    rolled.setdefault(gkey(r), []).append((st, r["구장"]))
        out = []
        for r in rows3:
            got = rolled.get(gkey(r)) or []
            diff = [(st, p) for st, p in got if p != r["구장"]]
            mark = "" if not got else ("모름" if not r["구장"] else "같음" if not diff else " · ".join(f"{st} {p or '(빈칸)'}" for st, p in diff) + f" ≠ 실제 {r['구장']}")
            if diff and r["구장"]:
                self.log(f"    ⚠⚠ 구장 다름 — {r['원정']} @ {r['홈']}: 굴린 구장 {mark}. 다시 굴릴지 알려 주세요"
                         "(일정 표 구장 칸을 고치고 이 날짜 셀을 다시 돌리면 '구장고침' 줄로 따로 남고 처음 줄은 그대로)")
            out.append(dict(r, 구장대조=mark))
        return out

    # ---- 하루
    def day_of(self, n):
        """경기일 n → `Day`(일정 표에서). 일정 표가 없거나 그 경기일이 없으면 None(이유를 알림)."""
        if not os.path.exists(self.SCHED):
            self.log(f"경기일 {n} — 일정 표가 아직 없습니다({os.path.basename(self.SCHED)}) — 1번을 돌려 일정 파일이 생긴 뒤 채웁니다")
            return None
        date, games = day_games(read_schedule(self.SCHED), n)
        if date is None:
            self.log(f"경기일 {n} — 그날 경기 없음(일정 표에 없는 번호)")
            return None
        return Day(n, date, games)

    def ledger_check(self, top=10):
        """채점 대조(12-02 사용자) — 경고 줄 목록(어긋난 곳이 없으면 빈 목록). 멈추지 않음 — 채점 셀이 찍기만 함.
        ⓐ 일정 표의 치른 경기(취소 아님 · 수집됨) 가운데 ① · ② · ③ 장부에 없는 경기(셀이 빠졌거나 아직 안 굴린 날 — 그 경기는 채점에 안 들어감)
        ⓑ 수집됐는데 일정 표의 취소 아닌 줄에 없는 경기(일정 표에 빠졌거나 '취소' 로 적힌 채 치른 경기 — 날짜 셀이 그 경기를 안 굴림)."""
        if not os.path.exists(self.SCHED):
            return [f"⚠ 일정 표가 없어 장부와 견주지 못함({os.path.basename(self.SCHED)})"]
        sched = read_schedule(self.SCHED)
        played, miss, extra = ledger_gaps(sched, set(self.GAMES._k), {st: read_ledger(ledger_path(self.LEDGER_DIR, self.SEASON, st, self.RH)) for st in STAGES})
        day = {gkey(g): g["경기일"] for g in sched}
        one = lambda k: f"{k[0][5:]} {k[1]} @ {k[2]}" + (f"({k[3]}차전)" if k[3] != "0" else "") + (f"[경기일 {day[k]}]" if k in day else "")
        out = []
        for st in STAGES:
            m = miss[st]
            if m:
                out.append(f"⚠ 장부 {st} — 일정 표의 치른 경기 {len(played)}개 가운데 {len(m)}개가 장부에 없음(아직 안 굴린 날 포함 — {'채점에서 빠짐' if st != '③' else '복기 없음 · 채점과는 무관'}): "
                           + " · ".join(one(gkey(g)) for g in m[:top]) + (f" … 모두 {len(m)}경기" if len(m) > top else ""))
        if extra:
            out.append(f"⚠ 수집됐는데 일정 표(취소 아닌 줄)에 없는 경기 {len(extra)}개 — 날짜 셀이 안 굴림(일정 표를 고칠 것): "
                       + " · ".join(one(k) for k in extra[:top]) + (f" … 모두 {len(extra)}경기" if len(extra) > top else ""))
        return out

    def missing_before(self, date):
        """일정 표에서 그 날짜 **전** 경기(취소 아님) 가운데 아직 수집되지 않은 경기 줄 — 있으면 그 날짜 셀은 굴리지 않고 멈춤(`하루_굴리기`).
        수집됐나 = 타석표에 그 경기가 있나(서스펜디드로 중단된 경기도 중단 시점까지 수집돼 있으면 있는 것으로 봄 — 12-01 사용자)."""
        have = set(self.GAMES._k)
        return [g for g in read_schedule(self.SCHED) if g["상태"] != "취소" and g["날짜"] < date and gkey(g) not in have]

    def 하루_굴리기(self, n):
        """경기일 n 의 셀 — ① · ② · ③ 가운데 자료가 있는 단계까지만 굴려 장부에 덧붙이고, 그날 장부 줄을 돌려줌({단계: 줄 목록}).
        이미 같은 열쇠 · 같은 엔진 판으로 적힌 경기 · 단계는 건너뜀(다시 계산하지 않음).
        12-03 사용자 — 출력 맨 위에 '확인 안 한 명단 알림 N건' 한 줄. 그날 1군 검사 알림 · 멈춤은 검사할 때 바로 명단 알림 파일(`note_path`)에 쌓고
        '오늘 새 명단 알림 N건'과 목록을 찍음(`_put_notes` — (팀 · 선수 · 코드 · 종류)가 처음 나온 날에만, 멈춤은 그날마다).
        쌓기가 실패한 것(파일을 엑셀로 열어 둠 등)은 셀 끝에 한 번 더 씀 — 또 실패하면 경고 줄(파일을 닫고 커널을 다시 시작하지 말고 셀을 다시 돌리면 쌓임)."""
        path = note_path(self.LEDGER_DIR, self.SEASON, self.RH)
        self.log(f"확인 안 한 명단 알림 {unchecked_notes(path)}건 — {os.path.basename(path)}")
        day = self.day_of(n)
        if day is None:
            return None
        done = False
        try:
            self.fetch_day(day)                                   # 12-03 열셋째 사용자 — 받기 → 적기(CSV · 엑셀) → 검사(아래 ent) → 예상2 순서
            out = self._하루_굴리기(n, day)
            done = True
            return out
        finally:
            wait, self._note_wait = self._note_wait, []
            try:
                for rows, lab, kind in wait:                      # 또 못 열면 `_put_notes` 가 다시 `_note_wait` 에 넣고 경고 줄을 찍음
                    self._put_notes(rows, lab, kind=kind)
            except Exception as e:
                if done:
                    raise
                self.log(f"  ⚠ 명단 알림을 다시 쓰다 오류({type(e).__name__}: {e}) — 위 멈춤을 먼저 보세요")
            if self._note_wait:
                self.log(f"  ⚠ 명단 알림 {sum(len(r) for r, _, _ in self._note_wait)}건을 아직 못 쌓음 — 파일을 닫고 커널을 다시 시작하지 말고 이 셀을 다시 돌리면 쌓입니다")

    def _하루_굴리기(self, n, day):
        log = self.log
        date = day.date
        if not day.games:
            log(f"경기일 {n}({date}) — 굴릴 경기가 없음(모두 취소)")
            return {}
        ver = self.version()
        shown = {}
        readys = {st: self.ready(st, day) for st in STAGES}
        have = set(self.GAMES._k)
        todos = {}                                                # ① ② 에서 아직 안 굴린 경기(같은 열쇠 · 같은 엔진 판의 줄이 장부에 없는 것)
        for st in ("①", "②"):
            done = {(gkey(r), r["열쇠"], r["엔진판"]) for r in read_ledger(ledger_path(self.LEDGER_DIR, self.SEASON, st, self.RH))}
            todos[st] = [g for g in readys[st] if (gkey(g), self.key(day, st, g), ver) not in done]
        had3 = {gkey(r) for r in read_ledger(ledger_path(self.LEDGER_DIR, self.SEASON, "③", self.RH))}
        lost = self.missing_before(date)
        if lost:                                                  # 12-01 사용자 — 앞 경기가 빠졌으면 멈춤(1번 수집 뒤에 굴리므로 빠졌으면 대개 수집 문제). 굴릴 것이 남지 않은 날은 알리기만
            msg = " · ".join(f"{int(g['날짜'][5:7])}/{int(g['날짜'][8:10])} {g['원정']} @ {g['홈']} 경기 미수집" for g in lost[:8]) + (f" … 모두 {len(lost)}경기" if len(lost) > 8 else "")
            if todos["①"] or todos["②"] or any(gkey(g) not in had3 for g in readys["③"]):
                raise RuntimeError(f"경기일 {n}({date}) 멈춤 — {msg} — 1번 확인(수집한 뒤에는 준비 셀(코드 셀 1 ~ 4)을 다시 돌림 · 아직 안 끝난 경기면 수집 뒤에 굴림 · "
                                   "우천 취소 · 서스펜디드 · 더블헤더 차전이 바뀐 경기면 알려 주세요 — 일정 표를 고칩니다)")
            log(f"  ⚠ 경기일 {n}({date}) — 앞 경기 {len(lost)}개 미수집(첫 경기 {lost[0]['날짜']} {lost[0]['원정']} @ {lost[0]['홈']}) — 이 날짜는 지금 굴릴 것이 없어 건너뜀")
        for st in STAGES:
            path = ledger_path(self.LEDGER_DIR, self.SEASON, st, self.RH)
            ready = readys[st]
            if st == "②":                                         # 라인업 줄이 있는데 두 팀 아홉 자리가 안 찬 경기는 '아직'으로 보고 안 굴림 — 조용히 넘기지 않고 알림
                part = [k for k in self.tables()[2] if k[0] == date]
                if part:
                    log(f"경기일 {n}({date}) ② — 발표 라인업이 덜 찬 경기(안 굴림): " + " · ".join(f"{k[1]} @ {k[2]}" for k in part))
            if not ready:
                log(f"경기일 {n}({date}) {st} — 자료가 아직 없음(건너뜀)")
                shown[st] = [r for r in read_ledger(path) if r["날짜"] == date]
                continue
            t_roll = datetime.datetime.now(KST)                    # 굴린 시각 = 그 단계를 굴리기 시작한 때(굴리는 데 걸린 시간은 안 셈)
            if st == "③":
                rows = self.park_check(self.review(Day(n, date, ready)), date)      # 경기마다 저장돼 있으면 읽기만(열쇠는 그 저장의 열쇠) · 12-02 굴린 구장 대 실제 구장
            else:
                todo = todos[st]
                mark = {gkey(g): late_basis(g, gkey(g) in have, t_roll) for g in todo}      # 굴린 시각이 그 경기 시작 뒤인가 + 무엇과 견줬는지(12-02)
                rows = self.roll(Day(n, date, todo), st) if todo else []
                rows = [dict(r, 늦게굴림=mark[gkey(r)][0], 견준시각=mark[gkey(r)][1]) for r in rows]
            rows = [{**r, "굴린시각(KST)": t_roll.strftime("%Y-%m-%d %H:%M")} for r in rows]
            tried = len(ready) if st == "③" else len(todo)
            a, s = append_ledger(path, rows, ver)
            fail = tried - len(rows)
            log(f"경기일 {n}({date}) {st} — 자료 있는 경기 {len(ready)} · 장부에 새로 적음 {a} · 이미 있음 {len(ready) - a - fail}"
                + (f" · ⚠ 굴리지 못함 {fail}(위 줄에 이유)" if fail else ""))
            shown[st] = [r for r in read_ledger(path) if r["날짜"] == date]
        return shown


def show(shown, names=None):
    """`하루_굴리기` 가 돌려준 그날 장부 줄을 표로(다시 계산 아님) — 경기 · 단계마다 가장 최근 줄. 한 줄 = 경기 · 단계."""
    if not shown:
        return pd.DataFrame()
    nm = lambda c: (names or {}).get(int(c), c) if str(c).isdigit() else c
    out = []
    for st in STAGES:
        last = {}
        for r in shown.get(st) or []:
            last[gkey(r)] = r
        for r in last.values():
            hw, aw = float(r["홈_승"]), float(r["원정_승"])
            out.append({"단계": st, "종류": r["종류"], "원정": r["원정"], "홈": r["홈"], "더블헤더": r["더블헤더"], "구장": r.get("구장", ""), "원정 선발": nm(r["원정선발"]), "홈 선발": nm(r["홈선발"]),
                        "원정 예상 득점": float(r["원정_예상득점"]), "홈 예상 득점": float(r["홈_예상득점"]),
                        "홈 승 %(무 제외)": round(hw / max(hw + aw, 1e-9) * 100, 2), "무 %": round(float(r["무"]) * 100, 2), "굴린 수": int(r["굴린수"]), "굴린 시각": r["굴린시각(KST)"], "굴린 때": r["늦게굴림"], "비고": r["비고"]})
    return pd.DataFrame(out)

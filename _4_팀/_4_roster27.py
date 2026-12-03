"""
2027 명단 파일 — 10개 구단 소속 전원(약 70명) · 돌릴 때마다 상태(1군 · 2군 · 부상 · 출전불가) (7번, 11-16 · 11-17 사용자)
=====================================================================================================
사용자 11-17 「1. 팀 전체 명단 약 70명 전부 넣기 2. 돌릴 때마다 1군과 2군 나누기 — 부상자도 1군에서 제외, 그 경기에 뛸 수 있는 선수만 남기기」.
파일 = `결과/후보명단_2027.xlsx`(10-29 후보명단과 같은 꼴을 넓힘 — 개막 전 Claude 가 기사로 초안을 만들고 사용자가 고침):
  · 팀 시트(시트 이름 = 팀) — 타자: 선수 · 코드 · 구분 · 주포지션 · 부포지션 · 비상 포지션 · 지명 가능 · **상태** · **묶음**(`_4_lineup_tier.read_roster` 가 그대로 읽음)
  · `투수_팀` 시트 — 투수: 투수 · 코드 · 역할(선발 / 구원) · **상태** · **묶음**
  · 상태 = 1군 · 2군 · 부상 · 출전불가(그날만 — 휴식 · 징계 · 경조사 등). **그 경기에 뛸 수 있는 선수 = 상태 '1군' 만**(돌리는 날 기준으로 맞춤).
    옛 꼴(`1군` 칸 O)도 읽음 — O 면 1군.
  · 묶음 = 신인 · 외국인 · 아시아쿼터(빈칸 = 국내 기존) — 엔진 묶음 기준점(`GROUP_BASE`)이 이 칸을 그대로 씀(기록에 없는 새 선수도).
  · 코드를 모르는 새 선수(신인 · 새 외국인)는 코드를 비우고 이름만 — 7번 2부 `NEW_PLAYERS` 에 손 · 역할 · 자리를 적으면 임시 선수로 들어감.
"""
import os

import _1_team as TM          # 12-02 — 옛 구단 이름(키움)을 지금 이름(히어로즈)으로 바꿔 받음

STATES = ("1군", "2군", "부상", "출전불가")
GROUPS = ("신인", "외국인", "아시아쿼터")


def _rows(ws, first):
    rows = list(ws.iter_rows(values_only=True))
    hi = next((i for i, r in enumerate(rows) if r and r[0] == first), None)
    if hi is None:
        return None, []
    H = {v: j for j, v in enumerate(rows[hi]) if v}
    return H, [r for r in rows[hi + 1:] if r and r[0] not in (None, "")]


def _name(r, H):
    nm = str(r[0]).strip()
    c = r[H["코드"]] if "코드" in H else None
    return nm if c in (None, "") else f"{nm}({int(c)})"         # 코드가 있으면 '이름(코드)' — 동명이인도 정확히


def _state(r, H):
    if "상태" in H:
        v = str(r[H["상태"]] or "").strip()
        return v if v in STATES else ("1군" if v.upper() == "O" else "2군" if v == "" else v)
    if "1군" in H:
        return "1군" if str(r[H["1군"]] or "").strip().upper() == "O" else "2군"
    return None


def read(path):
    """[{팀, 구분('투수' · '타자'), 이름, 코드, 이름(코드), 상태, 묶음}] — 파일이 없으면 []."""
    if not path or not os.path.exists(path):
        return []
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        if ws.title == "설명":
            continue
        pit = ws.title.startswith("투수_")
        team = TM.canon(ws.title[3:] if pit else ws.title)      # 12-02 — 시트 이름의 옛 구단 이름도 바꿔 받음
        H, rows = _rows(ws, "투수" if pit else "선수")
        if H is None:
            continue
        for r in rows:
            c = r[H["코드"]] if "코드" in H else None
            g = str(r[H["묶음"]] or "").strip() if "묶음" in H else ""
            out.append({"팀": team, "구분": "투수" if pit else "타자", "이름": str(r[0]).strip(), "코드": None if c in (None, "") else int(c),
                        "이름(코드)": _name(r, H), "상태": _state(r, H), "묶음": g if g in GROUPS else ""})
    wb.close()
    return out


def check(path):
    """명단 파일에서 말없이 빠지거나 바뀌는 것 — 알림 줄 목록(11-28 7번 점검). 읽을 수 없는 시트(머리글 첫 칸이 '선수' · '투수' 가 아님) ·
    상태 칸 글자가 1군 · 2군 · 부상 · 출전불가 · O · 빈 칸이 아님(그 선수는 1군에서 빠짐) · 묶음 칸 글자가 모르는 것(국내로 읽음) · 코드 빈 선수(이름으로 찾음)."""
    if not path or not os.path.exists(path):
        return [f"명단 파일 없음: {path}"]
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    out, nocode = [], []
    for ws in wb.worksheets:
        if ws.title == "설명":
            continue
        pit = ws.title.startswith("투수_")
        H, rows = _rows(ws, "투수" if pit else "선수")
        if H is None:
            out.append(f"시트 '{ws.title}' — 머리글 첫 칸이 '{'투수' if pit else '선수'}' 인 줄이 없어 통째로 안 읽음")
            continue
        for r in rows:
            if "상태" in H:
                v = str(r[H["상태"]] or "").strip()
                if v and v not in STATES and v.upper() != "O":
                    out.append(f"시트 '{ws.title}' {r[0]} — 상태 '{v}' 를 모름(1군 · 2군 · 부상 · 출전불가 · O) → 1군에서 빠짐")
            if "묶음" in H:
                g = str(r[H["묶음"]] or "").strip()
                if g and g not in GROUPS:
                    out.append(f"시트 '{ws.title}' {r[0]} — 묶음 '{g}' 를 모름({' · '.join(GROUPS)}) → 국내로 읽음")
            if "코드" in H and r[H["코드"]] in (None, ""):
                nocode.append(f"{ws.title} {r[0]}")
    wb.close()
    if nocode:
        out.append(f"코드 빈 선수 {len(nocode)}명(이름으로 찾음 · 6부 라인업 후보에서는 빠짐): " + ", ".join(nocode[:15]) + (" …" if len(nocode) > 15 else ""))
    return out


def entry(path):
    """7번 2부 `ENTRY` 꼴 {팀: {"투수": [이름], "타자": [이름]}} — 상태 '1군' 만. 파일이 없거나 상태 칸이 비면 None(2부 ENTRY 칸을 씀)."""
    rows = read(path)
    if not rows or all(r["상태"] is None for r in rows):
        return None
    out = {}
    for r in rows:
        d = out.setdefault(r["팀"], {"투수": [], "타자": []})
        if r["상태"] == "1군":
            d[r["구분"]].append(r["이름(코드)"])
    return out if any(v["투수"] or v["타자"] for v in out.values()) else None


def status_table(path):
    """팀 × (구분 · 상태) 인원 표 — 돌리기 전 확인용."""
    import pandas as pd
    rows = read(path)
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    d["상태"] = d.상태.fillna("(없음)")
    t = d.pivot_table(index="팀", columns=["구분", "상태"], values="이름", aggfunc="count", fill_value=0)
    t[("전체", "")] = d.groupby("팀").size()
    return t


def group_codes(path, find):
    """'묶음' 칸 → {코드: 묶음}. find(이름, 팀, 구분) → 코드(없으면 None — 임시 선수 코드도 이 함수가 찾음)."""
    out, miss = {}, []
    for r in read(path):
        if not r["묶음"]:
            continue
        c = r["코드"] if r["코드"] is not None else find(r["이름"], r["팀"], r["구분"])
        if c is None:
            miss.append(f"{r['팀']} {r['이름']}")
        else:
            out[int(c)] = r["묶음"]
    return out, miss


# ============================================================ 2027 명단 = 2026 기본 명단 + 판정표/명단변동_2027.csv (11-28 사용자)
# 팀 소속 변동은 명단변동_2027.csv 하나만 출처. 명단 엑셀(후보명단_2027.xlsx)은 LG 라인업 후보(타자)로만 씀(이 함수들은 엑셀을 안 읽음).
# 기본 명단 = 그 팀 2026 정규시즌에서 확대 엔트리 전 마지막 경기의 1군 명단(경기별 명단표 — 투수 · 타자 모두).
# 묶음(외국인 · 아시아쿼터 · 신인) · 역할(선발 · 구원)은 CSV 에 적힌 대로 — 이름 규칙으로 추측하지 않음.
_KBO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHANGES_CSV = os.path.join(_KBO, "판정표", "명단변동_2027.csv")
TEMP_CSV = os.path.join(_KBO, "판정표", "임시선수코드_2027.csv")
CHANGE_COLS = ("날짜", "효력일", "팀", "선수", "코드", "변동 종류", "전 팀", "묶음", "출처")      # 11-30 사용자 — '효력일' 칸(그 날짜 경기부터 반영 · 개막 전 변동은 '개막')
OPENING = "개막"                  # 효력일 값 — 그 시즌 첫 경기부터(날짜가 아직 없는 개막 전 변동)
TEMP_COLS = ("임시 코드", "이름", "팀", "구분", "투타", "타자 투타", "포지션", "역할", "실제 코드", "메모")
KINDS = ("재계약", "새 선수", "이적", "재계약 불가", "재계약 불가(퇴단)", "교체(빠짐)", "FA 미계약", "발표 없음(사용자 남김)", "개막",
         "방출", "은퇴", "입대", "전역")      # 11-30 사용자 — 방출 · 은퇴 · 입대 = 효력일부터 명단에서 뺌, 전역 = 입대했던 선수를 효력일부터 그 팀 명단에 다시 넣음
ADD_KINDS, DROP_KINDS = ("재계약", "새 선수", "FA 미계약", "발표 없음(사용자 남김)", "전역"),("재계약 불가", "재계약 불가(퇴단)", "교체(빠짐)", "방출", "은퇴", "입대")   # 11-29 사용자 — '재계약 불가(퇴단)'(히어로즈 유토) = 재계약 불가와 같게 뺌
THROW = {"좌투": "L", "우투": "R"}
BAT = {"좌타": "L", "우타": "R", "양타": "S"}
POS = {"포수": 2, "1루": 3, "2루": 4, "3루": 5, "유격": 6, "좌익": 7, "중견": 8, "우익": 9, "지명": 0}
ROLES = ("선발", "구원")
TEMP_GROUPS = GROUPS + ("국내",)   # 12-01 사용자 — 임시선수코드 파일의 '구분' 칸: 빈칸이면 멈추고 물음(국내 선수도 '국내' 라고 적음. 예전(11-29): 빈칸 = 국내)
TEMP_MIN = 990001                 # 임시 코드 = 990001 ~ (`_4_live_ind.TEMP0` 와 같음) — 실제 선수 코드(5자리)와 겹치지 않음
EXPAND_JUMP = 3                   # 확대 엔트리 시작일 = 8월부터 처음으로 그날 명단 인원 중앙값이 4 ~ 7월 중앙값보다 이만큼 이상 많은 날


def _read_csv(path, cols, what):
    """CSV → [{칸: 값, '_줄': 줄 번호}] — 파일이 없거나 칸 이름 · 칸 수가 어긋나면 멈춤."""
    import csv
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what} 없음: {path} — 2027 명단을 만들 수 없어 멈춤")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    head = tuple(c.strip() for c in rows[0]) if rows else ()
    if head != cols:
        raise ValueError(f"{what} 칸이 어긋남 — 있어야 할 칸 {list(cols)} · 파일 {list(head)}")
    out = []
    for i, r in enumerate(rows[1:], 2):
        if not any(str(x).strip() for x in r):
            continue
        if len(r) != len(cols):
            raise ValueError(f"{what} {i}줄 — 칸 수 {len(r)} ≠ {len(cols)}: {r}")
        out.append({**{c: str(v).strip() for c, v in zip(cols, r)}, "_줄": i})
    return out


def _int(v, what, i):
    try:
        return int(str(v).strip())
    except ValueError:
        raise ValueError(f"{what} {i}줄 — 코드가 숫자가 아님: {v!r}") from None


def read_temp(path=TEMP_CSV):
    """임시선수코드_2027.csv → {임시 코드: {이름, 팀, 묶음, 구분('투수' · '타자'), 손('L' · 'R' · 'S'), 역할, 자리[번호], 실제 코드}}.
    투타 = 좌투 · 우투(투수), 타자 투타 = 좌타 · 우타 · 양타(타자 — 비어 있으면 멈춤), 포지션 '투수' 면 투수.
    구분 = 외국인 · 아시아쿼터 · 신인 · 국내 — **빈칸이면 멈춤**(12-01 사용자 「명단 나오면 내가 다 알려준다」 — 국내 선수도 '국내' 라고 적음).
    투수 역할 = 선발 · 구원 · 빈칸(모름 — 자동 선발 순서에 안 넣고, 외국인이 아니면 출발점이 선발 · 구원을 합친 값 — `_4_live_ind.Temp.role`)."""
    out = {}
    for r in _read_csv(path, TEMP_COLS, "임시선수코드_2027.csv"):
        r["팀"] = TM.canon(r["팀"])
        i, c = r["_줄"], _int(r["임시 코드"], "임시선수코드_2027.csv", r["_줄"])
        if c < TEMP_MIN or c in out:
            raise ValueError(f"임시선수코드_2027.csv {i}줄 — 임시 코드는 {TEMP_MIN} 이상 · 겹치지 않게: {c}")
        if not r["구분"]:
            raise ValueError(f"임시선수코드_2027.csv {i}줄 — {r['팀']} {r['이름']}({c})의 구분이 빈칸 — 멈춤. {' · '.join(TEMP_GROUPS)} 중 무엇인지 알려 주세요(국내 선수도 '국내' 라고 적습니다)")
        if r["구분"] not in TEMP_GROUPS:
            raise ValueError(f"임시선수코드_2027.csv {i}줄 — 구분 '{r['구분']}' 를 모름({' · '.join(TEMP_GROUPS)} — 빈칸은 안 됨)")
        pit = r["포지션"] == "투수"
        if pit:
            if r["투타"] not in THROW:
                raise ValueError(f"임시선수코드_2027.csv {i}줄 — 투수 투타는 {' · '.join(THROW)}: {r['투타']!r}")
            if r["역할"] and r["역할"] not in ROLES:      # 11-29 사용자 — 빈칸 = 모름(자동 선발 순서에 안 넣고 기록 없는 투수 규칙 — `Temp.role`)
                raise ValueError(f"임시선수코드_2027.csv {i}줄 — 투수 역할은 {' · '.join(ROLES)} 또는 빈칸(모름): {r['역할']!r}")
            hand, pos = THROW[r["투타"]], []
        else:
            if r["타자 투타"] not in BAT:
                raise ValueError(f"임시선수코드_2027.csv {i}줄 — 타자 투타는 {' · '.join(BAT)}: {r['타자 투타']!r}(양타는 사용자가 확인)")
            ps = [p.strip() for p in r["포지션"].replace("·", ",").split(",") if p.strip()]
            bad = [p for p in ps if p not in POS]
            if bad:
                raise ValueError(f"임시선수코드_2027.csv {i}줄 — 포지션 {bad} 를 모름({' · '.join(POS)})")
            hand, pos = BAT[r["타자 투타"]], [POS[p] for p in ps]
        real = _int(r["실제 코드"], "임시선수코드_2027.csv", i) if r["실제 코드"] else None
        out[c] = {"이름": r["이름"], "팀": r["팀"], "묶음": r["구분"], "구분": "투수" if pit else "타자", "손": hand,
                  "역할": (r["역할"] or None) if pit else None, "자리": pos, "실제 코드": real}
    return out


def read_changes(teams, path=CHANGES_CSV, upto=None):
    """명단변동_2027.csv → 줄 목록(효력일 순 — '개막' 먼저, 같은 효력일은 날짜 · 파일 순). 날짜 YYYY-MM-DD · 효력일('개막' 또는 YYYY-MM-DD) · 팀 · 변동 종류 · 코드 ·
    이적이면 전 팀 · 묶음을 확인, 어긋나면 멈춤.
    11-30 사용자 — 효력일 = 그 변동이 명단에 반영되기 시작하는 경기 날짜. **효력일 전 경기의 명단 · 결과는 절대 바뀌지 않음.**
      upto = 그 날짜(YYYY-MM-DD)의 명단을 만들 때: 효력일이 '개막' 이거나 upto 이하인 줄만 돌려줌. None = 개막 시점 명단('개막' 줄만).
      날짜 칸 = 알림을 받은 날(기록용 — 반영 여부는 효력일만 봄)."""
    import datetime
    rows = _read_csv(path, CHANGE_COLS, "명단변동_2027.csv")
    if upto is not None:
        try:
            upto = datetime.date.fromisoformat(str(upto)[:10]).isoformat()
        except ValueError:
            raise ValueError(f"read_changes — upto 는 YYYY-MM-DD: {upto!r}") from None
    for r in rows:
        i = r["_줄"]
        r["팀"], r["전 팀"] = TM.canon(r["팀"]), TM.canon(r["전 팀"])
        if r["효력일"] != OPENING:
            try:
                r["효력일"] = datetime.date.fromisoformat(r["효력일"]).isoformat()
            except ValueError:
                raise ValueError(f"명단변동_2027.csv {i}줄 — 효력일은 '{OPENING}' 또는 YYYY-MM-DD: {r['효력일']!r}") from None
        try:
            r["날짜"] = datetime.date.fromisoformat(r["날짜"]).isoformat()
        except ValueError:
            raise ValueError(f"명단변동_2027.csv {i}줄 — 날짜는 YYYY-MM-DD: {r['날짜']!r}") from None
        if r["팀"] not in teams:
            raise ValueError(f"명단변동_2027.csv {i}줄 — 팀 '{r['팀']}' 를 모름({' · '.join(teams)})")
        if r["변동 종류"] not in KINDS:
            raise ValueError(f"명단변동_2027.csv {i}줄 — 변동 종류 '{r['변동 종류']}' 를 모름({' · '.join(KINDS)})")
        if r["변동 종류"] == "이적" and (r["전 팀"] not in teams or r["전 팀"] == r["팀"]):
            raise ValueError(f"명단변동_2027.csv {i}줄 — 이적은 전 팀(다른 팀)이 있어야 함: {r['전 팀']!r}")
        if r["변동 종류"] != "이적" and r["전 팀"]:
            raise ValueError(f"명단변동_2027.csv {i}줄 — 전 팀은 이적 줄에만: {r['전 팀']!r}")
        if r["묶음"] and r["묶음"] not in GROUPS:
            raise ValueError(f"명단변동_2027.csv {i}줄 — 묶음 '{r['묶음']}' 를 모름({' · '.join(GROUPS)} · 빈칸 = 국내 · 기록대로)")
        r["코드"] = _int(r["코드"], "명단변동_2027.csv", i)
    rows = [r for r in rows if r["효력일"] == OPENING or (upto is not None and r["효력일"] <= upto)]
    return sorted(rows, key=lambda r: ("" if r["효력일"] == OPENING else r["효력일"], r["날짜"], r["_줄"]))


def expand_from(ROS, season):
    """그 시즌 확대 엔트리 시작일(못 찾으면 None)과 평소 명단 인원(4 ~ 7월 중앙값). 정규시즌 경기만(경기 번호가 시즌 숫자로 시작)."""
    s = str(season)
    x = ROS[(ROS.season.astype(str) == s) & ROS.game_id.astype(str).str.startswith(s)].drop_duplicates(["game_id", "팀"])
    usual = x[x.날짜.astype(str).str[5:7].between("04", "07")].명단수.median()
    d = x[x.날짜.astype(str) >= f"{s}-08-01"].groupby("날짜").명단수.median()
    hit = d[d >= usual + EXPAND_JUMP]
    return (str(hit.index[0]) if len(hit) else None), usual


def base_roster(ROS, teams, season, min_roster=25):
    """팀마다 그 시즌 정규시즌 확대 엔트리 전 마지막 경기 명단 → ({팀: {"투수": [(코드, 이름)], "타자": [...], "경기", "날짜", "인원"}}, 확대 시작일, 평소 인원).
    확대 시작일을 못 찾으면 멈춤(그 시즌 마지막 경기가 확대 엔트리인지 가릴 수 없음)."""
    s = str(season)
    ef, usual = expand_from(ROS, s)
    if ef is None:
        raise ValueError(f"{s} 확대 엔트리 시작일을 못 찾음(8월부터 명단 인원이 평소 {usual} + {EXPAND_JUMP} 이상인 날 없음) — 기본 명단을 못 정해 멈춤")
    x = ROS[(ROS.season.astype(str) == s) & ROS.game_id.astype(str).str.startswith(s) & (ROS.날짜.astype(str) < ef) & (ROS.명단수 >= min_roster)]
    out = {}
    for t in teams:
        y = x[x.팀 == t]
        if not len(y):
            raise ValueError(f"{t} — {s} 확대 엔트리({ef}) 전 정규시즌 명단이 없음 — 멈춤")
        g = y.sort_values(["날짜", "game_id"]).game_id.iloc[-1]
        z = y[y.game_id == g]
        out[t] = {k: [(int(c), str(n)) for c, n in zip(z[z.구분 == k].code, z[z.구분 == k].이름)] for k in ("투수", "타자")}
        out[t].update(경기=str(g), 날짜=str(z.날짜.iloc[0]), 인원=len(z))
    return out, ef, usual


def overlay(base, changes, temp, ROS):
    """기본 명단에 명단변동을 덧씌움 → (ENTRY_T, ENTRY, 줄 목록, 묶음 {코드: 묶음}, 역할 {이름: 역할}, 묶음 {이름: 묶음}, 손댄 코드 set).
    ENTRY_T = {팀: {"투수": ['이름(코드)'], "타자": [...]}} — 임시 선수도 '이름(임시 코드)'(7번 `TEMP.preload` 와 짝).
    ENTRY   = 같은 명단, 임시 선수만 이름 그대로(4부 시즌 전 예상이 '기록 없는 새 선수'로 받음).
    규칙: 재계약 · FA 미계약 = 그 팀 명단에 둠(없으면 더함) · 새 선수 = 임시 코드로 더함 · 이적 = 전 팀에서 빼고 팀에 더함 ·
          재계약 불가 · 교체(빠짐) = 그 팀에서 뺌 · 어떤 팀에 '개막' 줄이 있으면 그 팀 명단 = 그 줄들만(그 팀으로 오는 다른 변동은 무시 —
          단 이적이면 전 팀에서는 뺌). 뺄 때는 투수 · 타자 두 쪽 모두에서 찾음.
    선수의 투수 · 타자 구분 = 기본 명단에 있으면 그 구분, 임시 코드면 임시선수코드 파일, 아니면 경기별 명단표 정규시즌의 가장 최근 기록 — 없으면 멈춤.
    임시 코드 줄은 두 파일의 이름 · 팀이 같아야 하고, 임시선수코드 '실제 코드' 칸이 찼으면 멈춤(명단변동 코드를 실제 코드로 바꿀 것). (11-29 검토 반영)"""
    reg = ROS[ROS.game_id.astype(str).str[:4] == ROS.season.astype(str)]          # 정규시즌만(포스트시즌 경기 번호는 3333 · 4444 · 5555 · 7777 …)
    last = reg.sort_values(["season", "날짜", "game_id"]).drop_duplicates("code", keep="last").set_index("code")
    ent = {t: {k: dict(v[k]) for k in ("투수", "타자")} for t, v in base.items()}
    def where(c):
        return [(t, k) for t, v in ent.items() for k in ("투수", "타자") if c in v[k]]
    def kind_of(c, nm, i):
        w = where(c)
        if w:
            return w[0][1]
        if c >= TEMP_MIN:
            return temp[c]["구분"]
        if c not in last.index:
            raise ValueError(f"명단변동_2027.csv {i}줄 — 코드 {c}({nm})가 경기별 명단표(정규시즌)에 없어 투수 · 타자를 모름 — 멈춤")
        return str(last.loc[c, "구분"])
    def drop(t, c):
        return any([ent[t][k].pop(c, None) is not None for k in ("투수", "타자")])
    lines, gfix, role_n, group_n, touched = [], {}, {}, {}, set()
    opening = {r["팀"] for r in changes if r["변동 종류"] == "개막"}
    for t in sorted(opening):
        ent[t] = {"투수": {}, "타자": {}}
        lines.append(f"{t} — '개막' 줄이 있어 명단을 그 줄들로 통째로 바꿈(그 팀으로 오는 다른 변동은 무시)")
    def put(t, c, nm, i):
        k = kind_of(c, nm, i)
        other = [u for u, _ in where(c) if u != t]
        if other:
            raise ValueError(f"명단변동_2027.csv {i}줄 — {nm}({c})가 이미 {other[0]} 명단에 있음(이적이면 '이적' · 전 팀으로"
                             + (f" — {t} 는 '개막' 줄 팀이라 이적 줄도 전 팀에서 빼기만 함" if t in opening else "") + ") — 멈춤")
        had = c in ent[t][k]
        ent[t][k][c] = nm if c >= TEMP_MIN else ent[t][k].get(c, nm)
        return k, had
    for r in changes:
        t, c, nm, kd, i = r["팀"], r["코드"], r["선수"], r["변동 종류"], r["_줄"]
        if c >= TEMP_MIN:
            if c not in temp:
                raise ValueError(f"명단변동_2027.csv {i}줄 — 임시 코드 {c}({nm})가 임시선수코드_2027.csv 에 없음 — 멈춤")
            if temp[c]["실제 코드"]:
                raise ValueError(f"명단변동_2027.csv {i}줄 — {nm}({c})는 임시선수코드_2027.csv 에 실제 코드 {temp[c]['실제 코드']} 가 있음 → 명단변동 코드를 실제 코드로 바꿀 것 — 멈춤")
            if nm != temp[c]["이름"] or (kd not in DROP_KINDS and t != temp[c]["팀"]):
                raise ValueError(f"명단변동_2027.csv {i}줄 — {t} {nm}({c}) 가 임시선수코드_2027.csv({temp[c]['팀']} {temp[c]['이름']})와 이름 · 팀이 다름 — 멈춤")
        if t in opening and kd != "개막":
            gone = drop(r["전 팀"], c) if kd == "이적" else False
            lines.append(f"  (무시 — {t} 는 '개막' 줄로) {r['날짜']} {nm}({c}) {kd}" + (f" · 전 팀 {r['전 팀']} 명단에서는 뺌" if gone else ""))
            continue
        touched.add(c)
        if kd in ADD_KINDS or kd == "개막":
            k, had = put(t, c, nm, i)
            lines.append(f"{r['날짜']} {t} {k} {nm}({c}) {kd} — " + ("이미 2026 기본 명단에 있음 → 그대로" if had else "더함"))
        elif kd == "이적":
            gone = drop(r["전 팀"], c)
            k, had = put(t, c, nm, i)
            lines.append(f"{r['날짜']} {t} {k} {nm}({c}) 이적 ← {r['전 팀']}(" + ("전 팀 명단에서 뺌" if gone else "전 팀 기본 명단에 없었음") + ") → " + ("이미 있음" if had else "더함"))
        else:
            gone = drop(t, c)
            lines.append(f"{r['날짜']} {t} {nm}({c}) {kd} — " + ("뺌" if gone else "기본 명단에 없었음(뺄 것 없음)"))
        g = r["묶음"] or (temp[c]["묶음"] if c in temp else "")
        if g and kd not in DROP_KINDS:
            gfix[c] = g
            if c in temp:
                group_n[temp[c]["이름"]] = g
        if c in temp and temp[c]["구분"] == "투수" and temp[c]["역할"]:     # 11-29 — 역할 빈칸이면 4부도 기록 없는 투수 규칙
            role_n[temp[c]["이름"]] = temp[c]["역할"]
    for c, w in temp.items():
        if c not in touched:
            lines.append(f"알림 — 임시선수코드_2027.csv 의 {w['팀']} {w['이름']}({c})는 명단변동_2027.csv 에 없어 명단에 안 넣음")
    ENTRY_T = {t: {k: [f"{n}({c})" for c, n in v[k].items()] for k in ("투수", "타자")} for t, v in ent.items()}
    ENTRY = {t: {k: [(n if c >= TEMP_MIN else f"{n}({c})") for c, n in v[k].items()] for k in ("투수", "타자")} for t, v in ent.items()}
    return ENTRY_T, ENTRY, lines, gfix, role_n, group_n, touched


# ============================================================ 소속 명단(11-29 사용자) — '2026 명단' = 팀 소속 전체, 1군은 그중에서 뽑아 운용
# 원본에 소속 전체 명단이 없어(네이버 = 경기별 1군 엔트리뿐) 그 시즌 1군에 한 번이라도 오른 선수(마지막 1군 팀)로 만들고 명단변동을 덧씌움(`overlay`).
# 외국인 · 아시아쿼터 = 팀마다 FOREIGN_MAX — 근거 2026 KBO 규약 외국인선수 고용규정 제3조(외국인 3명 계약 · 3명 전원 같은 포지션 불가 · 아시아쿼터 1명 별도).
FOREIGN_MAX = {"외국인": 3, "아시아쿼터": 1}
KEEP_KINDS = ("재계약", "새 선수", "발표 없음(사용자 남김)")     # 11-29 사용자 ① — 이 변동이 있는 선수로 외국인 · 아쿼 자리를 먼저 채움
POS_NAME = {v: k for k, v in POS.items()}
POOL_COLS = ("팀", "선수", "코드", "투타", "주 포지션", "마지막 1군 날짜", "출처")


def _real_date(gid, season):
    """경기 번호 → 그 경기 날짜(포스트시즌 경기 번호는 3333 · 4444 … 로 시작해 명단표 '날짜' 칸이 '4444-10-14' 처럼 됨 — 시즌 + 월일로)."""
    g = str(gid)
    return f"{season}-{g[4:6]}-{g[6:8]}"


def _code_of(s):
    n, c = str(s).rsplit("(", 1)
    return n, int(c.rstrip(")"))


def pool_roster(ROS, teams, season):
    """그 시즌 1군에 한 번이라도 오른 선수(정규 · 포스트시즌) → 마지막 1군 팀(시즌 → 날짜 → 경기 번호 순).
    반환 ({팀: {"투수": [(코드, 이름)], "타자": [...]}}, {코드: {"마지막 1군", "팀", "1군 경기", "투타"}}). 그 시즌 줄이 없거나 모르는 팀이면 멈춤."""
    s = str(season)
    x = ROS[ROS.season.astype(str) == s].copy()
    if not len(x):
        raise ValueError(f"경기별 명단표에 {s} 시즌이 없음 — 소속 명단을 못 만들어 멈춤")
    x["_d"] = [_real_date(g, s) for g in x.game_id]
    x = x.sort_values(["_d", "game_id"])
    bad = sorted(set(x.팀) - set(teams))
    if bad:
        raise ValueError(f"{s} 경기별 명단표에 모르는 팀 {bad} — 멈춤")
    last = x.drop_duplicates("code", keep="last")
    ng = x.drop_duplicates(["game_id", "code"]).groupby("code").size()
    hand = {}
    if "투타" in x.columns:                                    # 명단표 '투타' 칸(11-26 — 예전 저장본에는 없음)
        h = x[x.투타.notna() & (x.투타.astype(str).str.strip() != "")]
        hand = h.drop_duplicates("code", keep="last").set_index("code").투타.astype(str).to_dict()
    out = {t: {"투수": [], "타자": []} for t in teams}
    meta = {}
    for c, n, t, k, d in zip(last.code, last.이름, last.팀, last.구분, last._d):
        out[t][k].append((int(c), str(n)))
        meta[int(c)] = {"마지막 1군": d, "팀": t, "1군 경기": int(ng.get(c, 0)), "투타": hand.get(c, "")}
    return out, meta


def foreign_limit(ENTRY_T, changes, meta, group_of):
    """팀마다 외국인 · 아시아쿼터를 FOREIGN_MAX 까지만(사용자 11-29): ① 그 팀 명단변동 KEEP_KINDS 선수 먼저 ② 남은 자리 = 발표 없는 선수 중
    마지막 1군 날짜가 늦은 순(같으면 1군 경기 많은 순) — 남지 못한 선수는 뺌 ③ 남은 외국인이 FOREIGN_MAX 명이고 모두 투수 또는 모두 타자면 알림만(규약 제3조).
    ①만으로 넘치면 멈춤. group_of(코드, 이름) → '외국인' · '아시아쿼터' · 그 밖. 반환 (새 ENTRY_T, 표 줄 [dict], 알림 [str])."""
    keep = {(r["팀"], r["코드"]): r["변동 종류"] for r in changes if r["변동 종류"] in KEEP_KINDS}
    new, rows, notes = {}, [], []
    for t, v in ENTRY_T.items():
        ps = [(k, s) + _code_of(s) for k in ("투수", "타자") for s in v[k]]        # (구분, 글, 이름, 코드)
        drop = set()
        for g, mx in FOREIGN_MAX.items():
            fs = [p for p in ps if group_of(p[3], p[2]) == g]
            first = [p for p in fs if (t, p[3]) in keep]
            if len(first) > mx:
                raise ValueError(f"{t} {g} — 재계약 · 새 선수 · 사용자 남김만 {len(first)}명(최대 {mx}) — 명단변동_2027.csv 확인, 멈춤")
            key = lambda p: (meta.get(p[3], {}).get("마지막 1군", ""), meta.get(p[3], {}).get("1군 경기", 0))
            rest = sorted([p for p in fs if (t, p[3]) not in keep], key=lambda p: key(p) + (p[3],), reverse=True)
            kept = first + rest[:mx - len(first)]
            cut = mx - len(first)
            if 0 < cut < len(rest) and key(rest[cut - 1]) == key(rest[cut]):     # 11-29 검토 — 자리 경계에서 날짜 · 경기 수가 같음
                notes.append(f"알림 — {t} {g} 마지막 자리 {rest[cut - 1][2]} · {rest[cut][2]} 가 마지막 1군 날짜 · 1군 경기 수가 같음 → 코드 순으로 정함(사용자 확인)")
            for p in fs:
                m = meta.get(p[3], {})
                if (t, p[3]) in keep:
                    why = keep[(t, p[3])]
                else:
                    why = f"발표 없음 · 마지막 1군 {m.get('마지막 1군', '?')} · 1군 {m.get('1군 경기', 0)}경기 — " + ("남은 자리" if p in kept else f"자리 없음(늦은 순 {mx}명 밖)")
                rows.append({"팀": t, "묶음": g, "선수": p[2], "코드": p[3], "구분": p[0], "결과": "남음" if p in kept else "빠짐", "이유": why})
                if p not in kept:
                    drop.add(p[1])
            if g == "외국인" and len(kept) == mx and len({p[0] for p in kept}) == 1:
                notes.append(f"알림 — {t} 외국인 {mx}명이 모두 {kept[0][0]}({' · '.join(p[2] for p in kept)}) — 규약 외국인선수 고용규정 제3조(3명 전원 같은 포지션 불가)")
        new[t] = {k: [s for s in v[k] if s not in drop] for k in ("투수", "타자")}
    return new, rows, notes


def main_pos(LU, season):
    """그 시즌 선발 라인업(LU — `SL.start_positions` 꼴: code · pos · season)에서 선수마다 가장 많이 선 자리 이름({코드: '1루' …}, 0 = 지명)."""
    x = LU[LU.season.astype(str) == str(season)]
    if not len(x):
        return {}
    n = x.groupby(["code", "pos"]).size().reset_index(name="n").sort_values(["code", "n", "pos"], ascending=[True, False, True])
    return {int(c): POS_NAME.get(int(p), str(p)) for c, p in zip(*n.drop_duplicates("code")[["code", "pos"]].to_numpy().T)}


def write_pool(path, POOL_T, meta, temp, changes, LU, season):
    """소속 명단 → CSV(POOL_COLS, utf-8-sig). 출처 = 명단변동이 있으면 그 변동(마지막 줄), 아니면 '<시즌> 1군(마지막 <팀>)'. 반환 줄 수."""
    import csv
    kind = {(r["팀"], r["코드"]): r["변동 종류"] for r in changes}
    mp = main_pos(LU, season)
    th = {"L": "좌투", "R": "우투"}; bh = {"L": "좌타", "R": "우타", "S": "양타"}
    rows = []
    for t, v in POOL_T.items():
        for k in ("투수", "타자"):
            for s in v[k]:
                n, c = _code_of(s)
                m = meta.get(c, {})
                if c in temp:
                    hand = (th if k == "투수" else bh).get(temp[c]["손"], "")
                    pos = "투수" if k == "투수" else (POS_NAME.get(temp[c]["자리"][0], "") if temp[c]["자리"] else "")
                else:
                    hand, pos = m.get("투타", ""), ("투수" if k == "투수" else mp.get(c, ""))
                src = f"명단변동_2027.csv {kind[(t, c)]}" if (t, c) in kind else f"{season} 1군(마지막 {m.get('팀', '?')})"
                rows.append((t, n, c, hand, pos, m.get("마지막 1군", ""), src))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(POOL_COLS)
        w.writerows(rows)
    return len(rows)


# ============================================================ 6부 · 7부 라인업 후보에 명단변동의 이적 · 새 타자 더하기(11-29 사용자)
CSV_BAT_KINDS = ("이적", "새 선수")
BAT_TIER_KINDS = ("선발 가능", "주전", "백업")
ELIG_MIN_G, ELIG_MIN_SHARE = 5, 0.10        # 자리 자격 = `_4_live.eligibility` 와 같은 기준(그 자리 선발 5경기 이상 · 그 선수 선발의 10 % 이상)


def with_csv_batters(R, changes, ENTRY_T, temp, LU, season, tiers):
    """후보명단 엑셀(`_4_lineup_tier.read_roster` 꼴 R)에 명단변동의 이적 · 새 선수 타자(그 팀 ENTRY_T 타자)를 더한 새 R 과 더한 목록.
    엑셀에 이미 있으면 엑셀 그대로. 구분 = tiers {팀: {이름: '선발 가능' · '주전' · '백업'}}(안 적으면 '백업' + 알림).
    자리 = 기록 선수는 선발 라인업 LU(그 시즌까지 — 7번은 전전년도 ~ 그 시즌)에서 자리 자격(ELIG_MIN_G · ELIG_MIN_SHARE), 주 = 가장 많이 선 자리(지명이면 주 없음 · 지명 가능),
    임시 선수는 임시선수코드 파일 포지션(첫째 = 주). 표시 칸 '출처' = 'CSV에서 더함'(다른 함수는 이 칸을 안 읽음)."""
    out = {t: dict(v) for t, v in (R or {}).items()}
    x = LU[(LU.season.astype(str) <= str(season)) & LU.pos.isin(list(POS_NAME))]     # 자리 0 · 2 ~ 9 만(`_4_live.eligibility` 와 같게 — 11-29 검토)
    span = f"{x.season.astype(str).min()} ~ {x.season.astype(str).max()}" if len(x) else "없음"
    cnt = x.groupby(["code", "pos"]).size()
    have = set(cnt.index.get_level_values(0))
    rows = []
    for r in changes:
        if r["변동 종류"] not in CSV_BAT_KINDS:
            continue
        t, c, nm = r["팀"], r["코드"], r["선수"]
        if c not in {_code_of(s)[1] for s in (ENTRY_T.get(t) or {}).get("타자", [])}:     # 투수 · 그 팀 1군 타자 명단에 없는 선수(11-29 검토 — 말없이 넘기지 않게 줄을 남김)
            rows.append({"팀": t, "선수": nm, "코드": c, "결과": "건너뜀 — 그 팀 1군 타자 명단에 없음(투수이거나 1군에 없음)"})
            continue
        if R and t not in out:                               # 11-29 검토 — 엑셀에 그 팀 시트가 없으면 CSV 타자만으로 후보를 만들지 않음
            rows.append({"팀": t, "선수": nm, "코드": c, "결과": "건너뜀 — 후보명단 엑셀에 그 팀 시트가 없음"})
            continue
        team = out.setdefault(t, {})
        if c in team:
            rows.append({"팀": t, "선수": nm, "코드": c, "결과": "엑셀에 있음 — 엑셀 그대로"})
            continue
        g = ((tiers or {}).get(t) or {}).get(nm)
        note = ""
        if g is None:
            g, note = "백업", "구분을 안 적어 '백업'(7번 코드 셀 2 CSV_BAT_TIER)"
        if g not in BAT_TIER_KINDS:
            raise ValueError(f"CSV_BAT_TIER {t} {nm} — 구분은 {' · '.join(BAT_TIER_KINDS)}: {g!r} — 멈춤")
        if c in temp:
            ps = [int(p) for p in temp[c]["자리"]]
            main, sub, dh, how = [p for p in ps[:1] if p != 0], [p for p in ps[1:] if p != 0], 0 in ps, "임시선수코드 포지션"
        elif c in have:
            s = cnt.loc[c]; tot = s.sum()
            ok = [int(p) for p, n in s.items() if n >= ELIG_MIN_G and n / tot >= ELIG_MIN_SHARE]
            top = int(s.idxmax())
            main = [top] if top in ok and top != 0 else []
            sub, dh = [p for p in ok if p not in (0, top)], 0 in ok
            how = " · ".join(f"{POS_NAME.get(int(p), p)} {int(n)}" for p, n in s.sort_values(ascending=False).items())
        else:
            main, sub, dh, how = [], [], False, "선발 기록 없음"
        if not main and not sub and not dh:
            note = (note + " · " if note else "") + "자리 자격 없음(선발 5경기 · 10 % 미만) — 후보에 들어가도 설 자리가 없음"
        team[c] = {"이름": nm, "구분": g, "주": frozenset(main), "부": frozenset(sub), "비상": frozenset(), "지명": dh, "출처": "CSV에서 더함"}
        rows.append({"팀": t, "선수": nm, "코드": c, "결과": "CSV에서 더함", "구분": g, "주": " · ".join(POS_NAME[p] for p in main),
                     "부": " · ".join(POS_NAME[p] for p in sub), "지명 가능": "O" if dh else "", f"선발 자리({span})": how, "알림": note})
    return out, rows


# ============================================================ 12-03 사용자 — 날짜별 7번 그날 1군 검사(선수명단 CSV · 기록 사슬)
# 그날 1군 = `_4_day.Engine.ent`(직전 경기 수집 1군 명단 + 그 뒤 1군 등록 · 말소) 그대로. 여기서는 검사만 함(명단을 바꾸지 않음).
LIST_NEED = ("선수코드", "팀명", "선수명", "포지션")
LIST_GROUPS = ("외국인", "아시아쿼터", "신인", "기존")       # 선수명단 '구분' 칸(빈칸도 됨 — 모름)
DAY_MIN = (("포수", 1), ("투수", 10), ("타자", 9))            # 12-03 사용자 ⑥ — 그날 1군에 이보다 적으면 멈춤(인원 수 자체는 알림만)


def read_list(path):
    """선수명단 CSV(`결과/선수명단_2026기준.csv` 꼴 — 선수코드 · 팀명 · 선수명 · 포지션, 있으면 구분) → 찾기 표
    {"코드": {코드: [(팀, 이름, 포지션, 구분)]}, "이름": {(팀, 이름): [코드 또는 None(빈칸)]}}.
    팀 이름은 `_1_team.canon`(키움 → 히어로즈). 파일 · 칸이 없거나, 코드가 숫자가 아니거나, 구분 값이 틀리면 모두 찍고 멈춤."""
    import csv
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"선수명단 CSV 없음: {path!r} — 날짜별 7번 코드 셀 4 의 LIST_CSV 를 확인하세요")
    by_code, by_name, bad = {}, {}, []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        head = [str(c).strip() for c in (rd.fieldnames or [])]
        miss = [c for c in LIST_NEED if c not in head]
        if miss:
            raise ValueError(f"선수명단 CSV 칸이 없음 {miss} — 파일 칸 {head}")
        for i, r in enumerate(rd, 2):
            r = {str(k).strip(): str(v or "").strip() for k, v in r.items() if k is not None}
            if not any(r.values()):
                continue
            t, n, c, p, g = TM.canon(r["팀명"]), r["선수명"], r["선수코드"], r["포지션"], r.get("구분", "")
            if c and not (c.isascii() and c.isdigit()):
                bad.append(f"{i}줄 {t} {n} — 코드가 숫자가 아님: {c!r}(소수점 없이 숫자만)")
                continue
            if g and g not in LIST_GROUPS:
                bad.append(f"{i}줄 {t} {n} — 구분 '{g}' 를 모름({' · '.join(LIST_GROUPS)} · 빈칸)")
                continue
            if c:
                by_code.setdefault(int(c), []).append((t, n, p, g))
            by_name.setdefault((t, n), []).append(int(c) if c else None)
    if bad:
        raise ValueError("선수명단 CSV 에 틀린 줄이 있습니다:\n  " + "\n  ".join(bad))
    if not by_name:
        raise ValueError(f"선수명단 CSV 에 선수 줄이 없음(머리줄만): {path}")
    return {"코드": by_code, "이름": by_name}


def day_chain(moves, date, stage, season, find=None):
    """1군 등록 말소 기록만으로 만든 그날 1군 — 반환 ({팀: {코드}}, 코드를 못 찾은 줄 ['날짜 팀 선수(구분)']).
    그 시즌(날짜 앞 네 자리) 줄만, 그 팀 '개막' 줄부터 등록 · 말소 · 이적을 날짜 · 순서대로. '개막' 줄이 없는 팀은 결과에 없음(이적으로 빠지는 것만 반영).
    stage 1 = 전날까지 줄 + 그 날짜 '개막' 줄 / 그 밖 = 그 날짜 줄까지(발표 당일부터 — `_4_roster.apply_moves` 와 같은 기준).
    코드 칸이 빈 줄은 find(이름, 팀, 투타) 로 찾음 — 못 찾은 줄은 넘기고 목록으로 돌려줌(알림. 직전 경기 뒤 줄이면 `apply_moves` 가 먼저 멈춤).
    규칙을 고칠 때는 `_4_roster.apply_moves` 와 같이 볼 것(같은 기록을 두 곳에서 읽음)."""
    if moves is None or not len(moves):
        return {}, []
    x = moves[moves.날짜.astype(str).str[:4] == str(season)]
    up = (x.날짜 < date) | ((x.날짜 == date) & (x.구분 == "개막")) if stage == 1 else (x.날짜 <= date)
    x = x[up].sort_values(["날짜", "순서"])
    ros, lost = {}, []
    for _, y in x.groupby("날짜", sort=True):
        op = y[y.구분 == "개막"]
        for t in dict.fromkeys(op.팀):
            ros[t] = set()
        for r in y.itertuples(index=False):
            c = str(r.코드).strip()
            c = int(float(c)) if c not in ("", "nan") else (find(r.선수, r.팀, r.투타) if find else None)
            if c is None:
                lost.append(f"{r.날짜} {r.팀} {r.선수}({r.구분})")
                continue
            if r.구분 == "이적":
                for u in ros:
                    ros[u].discard(int(c))
            if r.팀 not in ros:
                continue
            if r.구분 in ("개막", "등록", "이적"):
                ros[r.팀].add(int(c))
            elif r.구분 == "말소":
                ros[r.팀].discard(int(c))
    return ros, lost


def day_check(ent, date, stage, L, names=None, chain=None, group_of=None, out_c=None):
    """날짜별 7번 그날 1군 검사(12-03 사용자) — 그날 1군(ent {팀: {"투수": [코드], "타자": [코드]}}) 선수만 봄. L = `read_list` 결과.
    멈춤: 코드 없음 · 같은 코드가 선수명단 CSV 에 둘 이상 · 같은 코드가 그날 두 팀 1군에 · 선수명단 같은 팀 같은 이름 줄의 코드가 빈칸(같은 선수인지 모름) ·
          포수 1 · 투수 10 · 타자 9 미만(포수는 선수명단 포지션으로 셈 — 명단 밖 선수는 포수로 안 셈).
    알림: 선수명단에 없음 · 다른 팀으로 있음 · 같은 이름 다른 코드(동명이인 — 통과) / 선수명단 '구분' ≠ 엔진 묶음 판정(group_of(코드, 투타) — 국내는 '기존') /
          기록 사슬(chain = `day_chain` 결과 — 같은 날 결장 out_c 는 빼고 견줌)과 다름 / 팀 인원.
    names = {코드: 이름}. 반환 (멈춤 [dict], 알림 [dict]) — dict 칸: 날짜 · 단계 · 팀 · 선수 · 코드 · 왜."""
    stops, notes = [], []
    by_code, by_name, names = L["코드"], L["이름"], names or {}

    def row(t, c, why, n=None):
        return {"날짜": date, "단계": stage, "팀": t, "선수": n if n is not None else (names.get(c, "") if c is not None else ""), "코드": c, "왜": why}

    where = {}
    for t in ent:
        for kd in ("투수", "타자"):
            for c in ent[t].get(kd, []):
                where.setdefault(c, []).append(t)
    for c, ts in where.items():
        if c is None:
            continue
        if len(set(ts)) > 1:
            stops.append(row(" · ".join(sorted(set(ts))), c, "같은 코드가 그날 두 팀 이상 1군에"))
        elif len(ts) > 1:
            notes.append(row(ts[0], c, "같은 팀 투수 · 타자 명단에 모두 있음(인원에 두 번 셈)"))
    for t in sorted(ent):
        ncat = 0
        for kd in ("투수", "타자"):
            for c in ent[t].get(kd, []):
                if c is None:
                    stops.append(row(t, None, f"코드 없음({kd})"))
                    continue
                n = names.get(c, "")
                allc = by_code.get(c, [])
                if len(allc) > 1:
                    stops.append(row(t, c, f"선수명단 CSV 에 같은 코드가 {len(allc)}줄"))
                hit = [x for x in allc if x[0] == t]
                same = by_name.get((t, n), []) if n else []
                if hit:
                    pos, grp = hit[0][2], hit[0][3]
                elif None in same:
                    stops.append(row(t, c, "선수명단 CSV 에 같은 팀 · 같은 이름 줄이 있는데 코드가 빈칸 — 같은 선수인지 모름(코드 칸을 채워 주세요)"))
                    continue
                else:
                    why = (f"선수명단에 다른 팀({' · '.join(x[0] for x in allc)})으로 있음" if allc else
                           "같은 이름 다른 코드(동명이인 — 통과)" if same else
                           "선수명단에 없음" + (" — 임시 코드" if c >= TEMP_MIN else ""))
                    notes.append(row(t, c, why))
                    pos, grp = (allc[0][2], allc[0][3]) if allc else ("", "")
                ncat += pos == "포수"
                if grp and group_of is not None:
                    eg = group_of(c, kd)
                    eg = "기존" if eg == "국내" else eg
                    if eg and eg != grp:
                        notes.append(row(t, c, f"선수명단 구분 '{grp}' ≠ 엔진 묶음 판정 '{eg}'"))
        cnt = {"포수": ncat, "투수": len(ent[t].get("투수", [])), "타자": len(ent[t].get("타자", []))}
        low = [f"{k} {cnt[k]}(최소 {m})" for k, m in DAY_MIN if cnt[k] < m]
        if low:
            stops.append(row(t, None, "인원 모자람 — " + " · ".join(low) + "(포수는 선수명단 CSV 의 그 팀 줄 포지션으로만 셈)", n=""))
        notes.append(row(t, None, f"인원 투수 {cnt['투수']} · 타자 {cnt['타자']} · 포수 {cnt['포수']}", n=""))
        if chain is not None:
            if t not in chain:
                notes.append(row(t, None, "기록 사슬 없음(그 시즌 '개막' 줄이 없음) — 견주지 않음", n=""))
            else:
                o = (out_c or {}).get(date, {}).get(t) if stage != 1 else None
                ch = chain[t] - (set(o["투수"]) | set(o["타자"]) if o else set())
                now = set(ent[t].get("투수", [])) | set(ent[t].get("타자", []))
                for c in sorted(now - ch):
                    notes.append(row(t, c, "기록 사슬과 다름 — 지금 명단에만 있음"))
                for c in sorted(ch - now):
                    notes.append(row(t, c, "기록 사슬과 다름 — 기록 사슬에만 있음"))
    return stops, notes

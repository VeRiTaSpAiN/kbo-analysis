"""
날짜별 7번 — 경기 전 1군 명단 받기 (12-03 사용자)
=====================================================================
날짜 셀(`_4_day.Engine.하루_굴리기`)이 맨 앞에서 그날 경기 전 1군 명단을 받아 CSV(`결과/7_일군명단_{시즌}{_리허설}.csv`)에 덧붙이고
월별 명단 엑셀(`결과/선수명단_{시즌}/선수명단_{시즌}_MM.xlsx`)의 그날 시트에 선수명을 적습니다. 예상2 는 이 CSV 의 그날 명단이 정본,
예상1 은 그 팀 마지막 경기 날 받은 명단 + 그 뒤 등록 · 말소(`_4_day.Engine.ent`).

  받기   실전(FETCH) = `_1_browser.BrowserSession` 으로 네이버 경기 화면의 Entry · Lineup(1번과 같은 주소 · 같은 해석 — `_4_roster.game_roster`).
         경기마다 10초 이상 쉼(`WAIT`). 막히거나(BrowserStop) 비어 있으면 그 경기는 '받기 실패'(호출한 쪽이 알림에 남기고 그날은 지금 길로 굴림).
         리허설 = 사이트에 접속하지 않고 2026 원본(`raw/{경기 번호}.json.gz`)을 같은 해석으로 읽음.
  출전   선발 = Lineup 투수 가운데 seqno 가장 작은 선수 · 라인업 = Lineup 타자 가운데 타순마다 seqno 가장 작은 선수 · 후보 = 그 밖 타자 · 불펜 = 그 밖 투수.
         (경기 뒤 원본에는 교체로 나온 선수도 Lineup 에 있어 후보 · 불펜에 들어감 — 명단 전체(Entry ∪ Lineup)는 경기 전과 같음)
  엑셀   E(선수명)만 적음. 그 선수가 엑셀 선수명단 시트와 다른 팀(이적 · 명단에 없음)이거나 동명이인이면 D(팀명)도, 동명이인이면 L(생년)도.
         G · H(1군 · 2군)는 비우고 I(부상)는 받은 곳에 부상 표시가 있을 때만(지금은 없음 — 2027 시범경기 때 정함). 이미 적힌 선수는 다시 안 적음.
         자리(시트 줄 수를 읽음 — 9 · 10월 350줄 · 나머지 300줄, 12-03 열넷째 사용자)가 모자라면 한 줄도 안 적고 알림. 파일이 열려 있으면(OSError) 호출한 쪽이 알림을 남기고 CSV 로 굴림.
  되읽기 그날 시트의 E · D · L(글자로 적힌 칸)과 선수명단 시트(선수명 · 팀명 · 선수코드 · 생년)로 코드를 찾음 — 수식 칸은 저장값이 비어 있어 안 읽음.
         CSV 와 다르면 그날 줄을 출처 '엑셀 고침'으로 바꿔 씀(CSV 에 그날 줄이 있을 때만 — 엑셀에만 손으로 적은 날은 건드리지 않음).
"""

import csv
import datetime
import gzip
import json
import os
import time
import zipfile

import openpyxl
from openpyxl.utils.exceptions import InvalidFileException
import pandas as pd

import _1_browser as BW
import _4_roster as RO

COLS = ("날짜", "원정", "홈", "더블헤더", "팀", "구분", "출전", "타순", "선수", "코드", "출처", "받은시각(KST)")
SRC_FETCH, SRC_RAW, SRC_XLSX = "받음", "리허설 원본", "엑셀 고침"
URL = "https://api-gw.sports.naver.com/schedule/games/{gid}/relay?inning=1"      # 1번 `relay_reply`('inning' 방식)와 같은 주소 — `textRelayData` = 원본의 이닝 블록
WAIT = 10.0                                   # 사용자 규칙 — 연달아 열 때 10초 이상 쉼
KST = datetime.timezone(datetime.timedelta(hours=9))
CODE_OF = {v: k for k, v in RO.TEAMS.items()}  # 팀 이름 → 경기 번호의 팀 글자(히어로즈 → WO)
XLSX_TEAM = {"히어로즈": "키움"}                # 엑셀(선수명단 시트 · 팀 목록)은 '키움'
E_COL, D_COL, L_COL, C_COL, I_COL = 5, 4, 12, 3, 9
XLSX_ERRORS = (OSError, zipfile.BadZipFile, InvalidFileException, KeyError, ValueError, IndexError)   # 엑셀을 못 열거나 꼴이 다름 → 알림 + CSV 로 굴림
_STATE = {"last": 0.0, "blocked": None}       # 이 커널에서 마지막 접속 시각 · 막힘(한 번 막히면 커널을 다시 시작하기 전까지 접속하지 않음 — 피해 가지 않음)


class FetchFail(Exception):
    """그 경기 명단을 못 받음(응답 없음 · 빈 응답 · 명단 비어 있음 · 브라우저 멈춤)."""


def game_id(g, season):
    """일정 표 줄 → 경기 번호(날짜 + 원정 + 홈 + 더블헤더 + 시즌 — 원본 파일 이름과 같음). 모르는 팀이면 멈춤."""
    miss = [t for t in (g["원정"], g["홈"]) if t not in CODE_OF]
    if miss:
        raise KeyError(f"경기 번호를 만들 수 없는 팀 이름 {miss}(알려진 팀 {sorted(CODE_OF)})")
    return f"{g['날짜'].replace('-', '')}{CODE_OF[g['원정']]}{CODE_OF[g['홈']]}{str(g.get('더블헤더') or '0')}{season}"


def classify(d, g):
    """원본 한 경기(dict) → CSV 줄 목록. 명단 = `_4_roster.game_roster`(Entry ∪ Lineup — 경기별 명단표와 같은 해석), 출전은 첫 Lineup 블록으로 가름."""
    rows = RO.game_roster(d)
    inns = d.get("innings") or {}
    first = None
    for k in sorted(inns, key=lambda x: int(x) if str(x).isdigit() else 99):
        if isinstance(inns[k], dict) and (inns[k].get("homeLineup") or inns[k].get("awayLineup")):
            first = inns[k]
            break
    start, order = set(), {}
    for side in ("home", "away"):
        lu = (first or {}).get(f"{side}Lineup") or {}
        ps = [x for x in lu.get("pitcher") or [] if x.get("pcode")]
        if ps:
            start.add(int(min(ps, key=lambda x: x.get("seqno") or 99)["pcode"]))
        best = {}
        for x in lu.get("batter") or []:
            o = x.get("batOrder")
            if o is None or not x.get("pcode"):
                continue
            if o not in best or (x.get("seqno") or 99) < (best[o].get("seqno") or 99):
                best[o] = x
        order.update({int(x["pcode"]): int(o) for o, x in best.items()})
    out = []
    for r in rows:
        c = int(r["code"])
        if r["구분"] == "투수":
            how = "선발" if c in start else "불펜"
        else:
            how = "라인업" if c in order else "후보"
        out.append({"날짜": g["날짜"], "원정": g["원정"], "홈": g["홈"], "더블헤더": str(g.get("더블헤더") or "0"), "팀": r["팀"], "구분": r["구분"],
                    "출전": how, "타순": str(order[c]) if how == "라인업" else "", "선수": r["이름"] or "", "코드": str(c)})
    return out


def check_rows(rows, g, need_lineup):
    """두 팀이 다 있고(need_lineup 이면 팀마다 선발 1 · 타순 9 까지) 아니면 FetchFail — 반쪽 명단이 CSV 에 들어가 다시 안 받히는 일을 막음."""
    teams = {r["팀"] for r in rows}
    if teams != {g["원정"], g["홈"]}:
        raise FetchFail("엔트리 · 라인업이 비어 있음(아직 발표 전일 수 있음)" + (f" — 받은 팀 {sorted(teams)}" if teams else ""))
    if need_lineup:
        short = [t for t in sorted(teams) if sum(r["팀"] == t and r["출전"] == "선발" for r in rows) != 1 or sum(r["팀"] == t and r["출전"] == "라인업" for r in rows) != 9]
        if short:
            raise FetchFail(f"선발 · 타순 9명이 아직 없음({' · '.join(short)} — 라인업 발표 전)")
    return rows


def from_raw(raw_dir, g, season):
    """리허설 — 원본 파일로 그 경기 명단(파일이 없으면 None — 아직 안 치른 · 수집 안 된 경기). 두 팀이 다 없으면 FetchFail."""
    gid = game_id(g, season)
    p = os.path.join(raw_dir, f"{gid}.json.gz")
    if not os.path.exists(p):
        return None
    with gzip.open(p, "rt", encoding="utf-8") as f:
        d = json.load(f)
    d.setdefault("gameId", gid)
    return check_rows(classify(d, g), g, need_lineup=False)


def from_reply(data, g, season):
    """실전 — 네이버 응답(`get_json` 결과) → CSV 줄. 응답이 없거나 두 팀 명단이 다 오지 않으면 FetchFail."""
    gid = game_id(g, season)
    if data is None:
        raise FetchFail("응답 없음(404)")
    rd = (data.get("result") or {}).get("textRelayData") if isinstance(data, dict) else None
    if not isinstance(rd, dict):
        raise FetchFail("빈 응답(textRelayData 없음)")
    d = {"gameId": gid, "meta": {"awayTeamCode": gid[8:10], "homeTeamCode": gid[10:12]}, "innings": {"1": rd}}
    return check_rows(classify(d, g), g, need_lineup=True)


def fetch_games(games, season, log=print, wait=WAIT, session_cls=None):
    """실전 받기 — 경기마다 한 번(페이지를 연 뒤 · 경기 사이 `wait` 초 쉼). 반환 (줄 목록, [(경기 줄, 이유)]).
    브라우저가 막히면(BrowserStop) 남은 경기를 모두 실패로 두고 멈춤(다시 시도하지 않음 — 피해 가지 않음)."""
    rows, fails = [], []
    if not games:
        return rows, fails
    if _STATE["blocked"]:
        return rows, [(g, f"앞서 막힘({_STATE['blocked']}) — 커널을 다시 시작하기 전에는 접속하지 않음") for g in games]

    def pause():                                 # 마지막 접속(페이지 열기 포함)에서 wait 초가 지날 때까지 쉼 — 날짜를 이어 돌려도 10초 규칙
        left = _STATE["last"] + wait - time.monotonic()
        if left > 0:
            time.sleep(left)
        _STATE["last"] = time.monotonic()
    S = session_cls or BW.BrowserSession
    pause()
    try:
        sess = S(game_id(games[0], season), log=log)
    except BW.BrowserStop as e:
        _STATE["blocked"] = str(e)
        return rows, [(g, f"브라우저를 못 엶 — {e}") for g in games]
    try:
        for i, g in enumerate(games):
            pause()
            try:
                rows += from_reply(sess.get_json(URL.format(gid=game_id(g, season)), tries=1), g, season)      # 다시 시도하지 않음(10초 안에 같은 주소를 또 부르지 않게)
            except FetchFail as e:
                fails.append((g, str(e)))
            except BW.BrowserStop as e:
                _STATE["blocked"] = str(e)
                fails += [(x, f"브라우저 멈춤 — {e}") for x in games[i:]]
                break
            except Exception as e:                # 응답 꼴이 다름 등 — 그 경기만 실패로(받은 경기는 남김)
                fails.append((g, f"응답을 읽지 못함({type(e).__name__}: {e})"))
    finally:
        sess.close()
    return rows, fails


# ---------------------------------------------------------------- CSV
def read_list(path):
    """명단 CSV(없으면 빈 표). 칸이 `COLS` 와 다르면 멈춤."""
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=list(COLS))
    x = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    if tuple(x.columns) != COLS:
        raise ValueError(f"명단 CSV 칸이 어긋남 — 있어야 할 칸 {list(COLS)} · 파일 칸 {list(x.columns)}: {path}")
    return x


def _write(path, rows, mode):
    if mode == "w":                                   # 다시 쓰기는 임시 파일에 쓴 뒤 바꿔 넣음(도중에 끊겨도 원래 파일이 남게)
        tmp = path + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)
        _write(tmp, rows, "a")
        os.replace(tmp, path)
        return
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cut = False
    if not new:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            cut = f.read(1) != b"\n"                 # 손으로 저장해 마지막 줄바꿈이 없으면 새 줄이 그 줄에 붙지 않게
    with open(path, "w" if new else "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        if cut:
            f.write("\r\n")
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        w.writerows([r.get(c, "") for c in COLS] for r in rows)


def _gk(r):
    return (str(r["날짜"])[:10], r["원정"], r["홈"], str(r.get("더블헤더") or "0"))


def games_of(x, date=None):
    """명단 CSV 에 있는 경기 열쇠 집합(date 를 주면 그 날짜만)."""
    if date is not None:
        x = x[x.날짜 == date]
    return {_gk(r) for r in x.to_dict("records")}


def append_list(path, rows, src, now=None):
    """줄을 덧붙임(지우지 않음). 같은 경기가 이미 있으면 그 경기 줄은 안 더함. 반환 더한 줄 수."""
    have = games_of(read_list(path))
    t = (now or datetime.datetime.now(KST)).strftime("%Y-%m-%d %H:%M:%S")
    add = [{**r, "출처": src, "받은시각(KST)": t} for r in rows if _gk(r) not in have]
    if add:
        _write(path, add, "a")
    return len(add)


def replace_teams(path, date, teams, rows, now=None):
    """그 날짜 그 팀들 줄을 rows 로 바꿔 씀(엑셀 고침 — 다른 팀 · 다른 날짜 줄은 그대로)."""
    keep = [r for r in read_list(path).to_dict("records") if not (r["날짜"] == date and r["팀"] in teams)]
    t = (now or datetime.datetime.now(KST)).strftime("%Y-%m-%d %H:%M:%S")
    _write(path, keep + [{**r, "출처": SRC_XLSX, "받은시각(KST)": t} for r in rows], "w")


def team_ent(x, date, team):
    """그 날짜 그 팀 명단 {"투수": [코드], "타자": [코드]}(코드 정렬 — 같은 명단이면 열쇠가 같게). 더블헤더면 뒤 경기. 없으면 None."""
    y = x[(x.날짜 == date) & (x.팀 == team)]
    if not len(y):
        return None
    y = y[y.더블헤더 == max(y.더블헤더)]
    return {k: sorted(int(c) for c in y[y.구분 == k].코드) for k in ("투수", "타자")}


def compare(got, cur, date):
    """받은 명단(got {팀: 명단}) 대 지금 길(cur — 직전 경기 + 등록 · 말소) → 알림 줄(`_4_day` 명단 알림 꼴). 같으면 빈 목록."""
    out = []
    for t, v in sorted(got.items()):
        a = {c for k in ("투수", "타자") for c in v[k]}
        b = {int(c) for k in ("투수", "타자") for c in (cur.get(t) or {}).get(k, [])}
        out += [{"날짜": date, "단계": 2, "팀": t, "선수": "", "코드": c, "왜": "등록말소와 다름 — 받은 명단에만 있음"} for c in sorted(a - b)]
        out += [{"날짜": date, "단계": 2, "팀": t, "선수": "", "코드": c, "왜": "등록말소와 다름 — 등록 · 말소 쪽에만 있음"} for c in sorted(b - a)]
    return out


# ---------------------------------------------------------------- 엑셀
def xlsx_path(folder, season, date):
    return os.path.join(folder, f"선수명단_{season}_{date[5:7]}.xlsx")


def _sheet(wb, date):
    head = date[5:7] + date[8:10]                     # 시트 이름 'MMDD(요일)' — 요일은 안 봄
    hit = [n for n in wb.sheetnames if n.startswith(head)]
    return wb[hit[0]] if len(hit) == 1 else None


def _seats(ws):
    """날짜 시트의 자리 줄 번호 — A열(NO)이 1, 2, 3 … 으로 이어지는 줄만(9 · 10월 350 · 나머지 300). 서식만 있는 아래쪽 빈 줄 · 메모는 자리로 안 봄."""
    out = []
    for i, r in enumerate(ws.iter_rows(min_row=2, max_col=1, values_only=True), 2):
        if r and r[0] == i - 1:
            out.append(i)
        else:
            break
    return out


def _base_book(path):
    """선수명단 시트가 앞 달 링크 수식(5 ~ 11월)이면 같은 폴더 그 시즌 첫 달 파일(글자 값 — 4월)의 선수명단을 씀. 반환 열린 책(read_only) 또는 None."""
    folder, name = os.path.split(os.path.abspath(path))
    head = name.rsplit("_", 1)[0]
    for f in sorted(x for x in os.listdir(folder) if x.startswith(head + "_") and x.endswith(".xlsx") and not x.startswith("~")):
        wb = openpyxl.load_workbook(os.path.join(folder, f), read_only=True)
        a2 = next(wb["선수명단"].iter_rows(min_row=2, max_row=2, values_only=True), (None,))
        if a2 and a2[0] and not str(a2[0]).startswith("="):
            return wb
        wb.close()
    return None


def _book_list(wb, path=None):
    """선수명단 시트 → (코드 → (이름, 팀, 생년, 포지션), 이름 → 줄 수, 줄 목록 [(이름, 팀, 코드, 생년, 포지션)]). 글자 칸만 읽음.
    그 책의 선수명단이 링크 수식뿐이면(5 ~ 11월) path 와 같은 폴더의 첫 달 파일에서 읽음(팀은 그 달 기준 — 이적은 호출한 쪽이 명단 CSV 로 봄)."""
    by, cnt, rows = {}, {}, []
    a2 = next(wb["선수명단"].iter_rows(min_row=2, max_row=2, values_only=True), (None,))
    if path and a2 and str(a2[0] or "").startswith("="):
        base = _base_book(path)
        if base is not None:
            try:
                return _book_list(base)
            finally:
                base.close()
    for r in wb["선수명단"].iter_rows(min_row=2, values_only=True):
        r = tuple(r) + (None,) * (7 - len(r))
        nm, tm, cd, pos, bi = (_txt(r[i]) for i in (0, 1, 2, 5, 6))
        if not nm:
            continue
        cnt[nm] = cnt.get(nm, 0) + 1
        rows.append((nm, tm, cd, bi, pos))
        if cd.isdigit():
            by[int(cd)] = (nm, tm, bi, pos)
    return by, cnt, rows


def _txt(v):
    return "" if v is None or (isinstance(v, str) and v.startswith("=")) else str(v).strip()


def write_xlsx(path, date, rows, injury=None, prev_team=None):
    """그날 시트에 선수명을 적음(위 머리말). 반환 (상태 글자, 적은 수) — 상태 = '씀' · '이미 있음' · '시트 없음' · '자리 모자람 N > M'.
    파일을 못 열거나 못 쓰면 OSError 를 그대로 올림(호출한 쪽이 알림 · CSV 로 굴림)."""
    wb = openpyxl.load_workbook(path)
    ws = _sheet(wb, date)
    if ws is None:
        return "시트 없음", 0
    by, cnt, _ = _book_list(wb, path)
    have, empty = set(), []
    for i in _seats(ws):                               # 자리 = A열 번호가 이어지는 줄(9 · 10월 350 · 나머지 300)
        v = ws.cell(i, E_COL).value
        e = _txt(v)
        if e:
            have.add((e, _txt(ws.cell(i, D_COL).value)))
        elif v in (None, ""):                          # 수식이 든 칸은 빈 자리로 보지 않음(덮어쓰지 않게)
            empty.append(i)
    names = {h[0] for h in have}
    todo, seen = [], set()
    for r in rows:
        if int(r["코드"]) in seen:                     # 더블헤더 — 같은 선수는 한 번만
            continue
        seen.add(int(r["코드"]))
        tx = XLSX_TEAM.get(r["팀"], r["팀"])
        b = by.get(int(r["코드"]))
        nm = b[0] if b else r["선수"]
        twin = cnt.get(nm, 0) > 1
        was = XLSX_TEAM.get((prev_team or {}).get(int(r["코드"]), ""), (prev_team or {}).get(int(r["코드"]), "")) or (b[1] if b else "")
        put_d = twin or b is None or was != tx            # 이적(그 선수의 가장 최근 명단 CSV 팀 · 없으면 선수명단 팀과 다름) · 명단에 없음 · 동명이인만 팀명을 적음
        if ((nm, tx) in have) if put_d else (nm in names):
            continue
        todo.append((nm, tx if put_d else None, b[2] if (twin and b) else None, (injury or {}).get(int(r["코드"]))))
        have.add((nm, tx if put_d else "")); names.add(nm)
    if not todo:
        return "이미 있음", 0
    if len(todo) > len(empty):
        return f"자리 모자람 {len(todo)} > {len(empty)}", 0
    for i, (nm, d, birth, inj) in zip(empty, todo):
        ws.cell(i, E_COL).value = nm
        if d is not None:
            ws.cell(i, D_COL).value = d
        if birth:
            ws.cell(i, L_COL).value = birth
        if inj:
            ws.cell(i, I_COL).value = inj
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), "~tmp_" + os.path.basename(path))
    wb.save(tmp)                                       # 임시 파일에 쓴 뒤 바꿔 넣음 — 엑셀이 열어 둔 파일이면 바꿔 넣기에서 OSError(원본 그대로)
    try:
        os.replace(tmp, path)
    except OSError:
        os.remove(tmp)
        raise
    return "씀", len(todo)


def read_xlsx(path, date, known=None):
    """그날 시트 → ({팀: {코드}}, 못 찾은 이름 목록, 코드 → 포지션). 팀은 CSV 이름(키움 → 히어로즈). 시트가 없으면 (None, [], {}).
    known = 그날 명단 CSV 의 {(이름, 엑셀 팀 이름): 코드} — 선수명단 시트에 없는 선수(새 선수 · 떠난 선수)를 우리가 적은 이름으로 되찾음."""
    wb = openpyxl.load_workbook(path, read_only=True)
    try:
        ws = _sheet(wb, date)
        if ws is None:
            return None, [], {}
        by, _, rows = _book_list(wb, path)
        back = {v: k for k, v in XLSX_TEAM.items()}
        team_of = {c: t for (n, t), c in (known or {}).items()}      # 그날 명단 CSV 의 팀(엑셀 이름) — 팀 칸이 빈 이적 선수를 첫 달 팀으로 돌리지 않게
        out, lost, pos = {}, [], {}
        last = (_seats(ws) or [1])[-1]
        for r in ws.iter_rows(min_row=2, max_row=last, values_only=True):
            r = tuple(r) + (None,) * (L_COL - len(r))
            nm = _txt(r[E_COL - 1])
            if not nm:
                continue
            cd, tm, bi = _txt(r[C_COL - 1]), _txt(r[D_COL - 1]), _txt(r[L_COL - 1])
            tm = XLSX_TEAM.get(tm, tm)                    # 사용자가 '히어로즈' 로 적어도 시트 이름(키움)으로 찾음
            hit = [x for x in rows if x[0] == nm and (not tm or x[1] == tm) and (not bi or x[3] == bi)]
            code = int(cd) if cd.isdigit() else (int(hit[0][2]) if len(hit) == 1 and hit[0][2].isdigit() else None)
            if code is None and known:
                cand = {c for (n, t), c in known.items() if n == nm and (not tm or t == tm)}
                code = cand.pop() if len(cand) == 1 else None
            if code is None:
                lost.append(nm + (f"({tm})" if tm else ""))
                continue
            team = tm or team_of.get(code) or (by.get(code) or ("", ""))[1]
            out.setdefault(back.get(team, team), set()).add(code)
            pos[code] = (by.get(code) or ("", "", "", ""))[3]
        return out, lost, pos
    finally:
        wb.close()

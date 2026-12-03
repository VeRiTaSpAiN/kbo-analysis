"""
그날 1군 명단 · 날짜별 결장 (2026-10-17 사용자 확정 — 프로젝트 문서 `1군명단_반영계획_20261017.md`)
==========================================================================================
3번(2026 복기 · 경기 전 예측) · 7번(2027) 에서 시즌 내내 같은 엔트리(2부 `ENTRY`) 대신 **그 경기 그 팀 1군 명단**을 씁니다.
2부 `ENTRY` 는 4부(시즌 전 맞대결 · 시즌 전 예상)에만 남깁니다(사용자 10-17).

  build(raw_dir, seasons)      — 원본 `innings[*][home|away]Entry`(등록됐지만 안 나온 선수) + `…Lineup`(나온 선수) = 그 경기 1군 명단.
                                 투수 = 투수 목록에 있고 야수로 나오지 않은 선수(야수 등판은 타자), 타자 = 타자 목록에서 투수 타격이 아닌 선수.
  out_codes(OUT, pa, seasons)  — `OUT_BY_DATE`(날짜 → 팀 → 투수 · 타자 이름, 등록됐지만 못 나오는 선수) → 코드. 그 날짜 경기에만(더블헤더면 두 경기 모두).
  Entries(ROS, OUT_C)          — 경기(row 또는 game_id)마다 {팀: {"투수": [...], "타자": [...]}}. 명단이 `MIN_ROSTER` 명보다 적으면(원본이 덜 받힌 경기)
                                 그 팀 직전 경기 명단으로 대신하고 메모를 남김.
  today(ROS, OUT_C, date, …)   — 7번 다음 경기용: ① 네이버 경기 전 명단(PC 주피터, 인터넷) → ② 실패하면 그 팀 직전 경기 명단, 그리고 그 날짜 결장을 뺌.
  review_season / season_lineups / windows / regular — `_4_live` · `_4_season_lineup` · `_4_season_checks` · `_4_starter_check` 의 같은 이름 함수와
                                 계산은 같고 엔트리만 경기마다(저장 이름 앞에 '명단' — 예전 저장 결과는 그대로 남아 반영 전 · 후 비교에 씀).
                                 원래 모듈은 고치지 않음(6번 포스트시즌 저장 결과의 열쇠가 그 파일 내용이라).

통계적으로 짚을 점
  - 명단은 경기 전에 발표되는 정보라 미리보기(look-ahead) 문제가 없음 — 원본은 경기 뒤 받은 것이지만 Entry · Lineup 의 '누가 등록됐나'는 경기 전 정보.
    단 '누가 나왔나'(Lineup)는 결과이므로 명단 = Entry ∪ Lineup 으로만 쓰고 출전 여부는 예측에 쓰지 않음.
  - 2026 정규시즌 결장(`OUT_BY_DATE`)은 비워 둠(사용자 10-17) — 등록됐지만 못 나온 선수는 여전히 후보에 남아 불펜 · 최적 라인업 후보가 조금 넓음.
"""

import copy
import gzip
import json
import os

import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_season_run as RS
import _4_live as LV
import _1_team as TM          # 12-02 — 옛 구단 이름(키움)을 지금 이름(히어로즈)으로 바꿔 받음
import _4_ver as VER          # 10-24 — 저장 키 판 번호(모듈 파일 전체 대신)

TEAMS = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "히어로즈"}
MIN_ROSTER = 25        # 이보다 적으면 원본이 덜 받힌 경기로 보고 직전 경기 명단(2026 LG: 보통 29 · 30명, 9월 확대 33 · 34명)


# ============================================================ 1. 경기별 명단표
def _date(gid):
    return f"{gid[:4]}-{gid[4:6]}-{gid[6:8]}"


def game_roster(d):
    """원본 한 경기 → 줄 목록(팀 · 코드 · 이름 · 구분 · 출전)."""
    meta, inns = d.get("meta") or {}, d.get("innings") or {}
    gid = d.get("gameId") or meta.get("gameId")
    rows = []
    for side in ("home", "away"):
        tc = meta.get(f"{side}TeamCode")
        team = TEAMS.get(tc, tc)
        pit, bat, played, name, ht = set(), set(), set(), {}, {}          # ht(11-26) = 명단의 투타 글자('우투양타' 등)
        for blk in inns.values():
            if not isinstance(blk, dict):
                continue
            for kind in ("Entry", "Lineup"):
                v = blk.get(f"{side}{kind}") or {}
                for x in v.get("pitcher") or []:
                    c = x.get("pcode")
                    if not c:
                        continue
                    pit.add(c); name[c] = x.get("name")
                    if not ht.get(c):                        # 빈 값이 아닌 첫 값(Entry 가 비어 있고 Lineup 에만 적힌 경우)
                        ht[c] = x.get("hitType") or x.get("hittype")
                    if kind == "Lineup":
                        played.add(c)
                for x in v.get("batter") or []:
                    c = x.get("pcode")
                    if not c:
                        continue
                    name.setdefault(c, x.get("name"))
                    if not ht.get(c):
                        ht[c] = x.get("hitType") or x.get("hittype")
                    if kind == "Lineup":
                        played.add(c)
                    is_p = (x.get("pos") in ("투수", 1, "1")) or x.get("posName") == "투수"
                    if not is_p:
                        bat.add(c)
        pit -= bat                                   # 야수 등판은 타자로만
        for c in sorted(pit | bat):
            rows.append({"game_id": gid, "날짜": _date(gid), "season": gid[-4:], "팀": team, "code": int(c), "이름": name.get(c),
                         "구분": "투수" if c in pit else "타자", "출전": c in played, "투타": ht.get(c)})
    return rows


def raw_stamp(raw_dir, seasons):
    fs = [f for f in os.listdir(raw_dir) if f.endswith(".json.gz") and f[-12:-8] in seasons]
    return (len(fs), sum(os.path.getsize(os.path.join(raw_dir, f)) for f in fs))


SKIPPED = []           # 마지막 `build` 가 못 읽어 건너뛴 원본 [(시즌, 파일 이름, 이유)] — 화면에 찍는 것과 같은 목록


def build(raw_dir, seasons):
    """그 시즌들 모든 경기(정규 · 포스트시즌)의 1군 명단표.
    11-27 사용자 — 못 읽는 원본 파일은 예전처럼 건너뛰되(명단표는 그대로) 말없이 넘어가지 않게 읽은 수 · 건너뛴 수와 목록(시즌 · 파일 · 이유)을 찍음."""
    rows, skipped, empty, n_read = [], [], [], 0
    for f in sorted(os.listdir(raw_dir)):
        if not f.endswith(".json.gz") or f[-12:-8] not in seasons:
            continue
        try:
            d = json.load(gzip.open(os.path.join(raw_dir, f), "rt", encoding="utf-8"))
        except Exception as e:
            skipped.append((f[-12:-8], f, f"{type(e).__name__}: {e}"))
            continue
        n_read += 1
        d.setdefault("gameId", f[:-8])
        r = game_roster(d)
        if not r:
            empty.append((f[-12:-8], f))
        rows += r
    SKIPPED[:] = skipped
    print(f"경기별 명단표 — 원본 {n_read:,}개 읽음 · 못 읽어 건너뜀 {len(skipped):,}개(시즌 {sorted(map(str, seasons))})")
    for sn, f, why in skipped:
        print(f"  [건너뜀] {sn} · {f} · {why}")
    if empty:                                           # 읽히기는 했지만 명단이 한 줄도 없는 파일(11-27 검토) — 명단표에는 예전처럼 안 들어감
        print(f"  [명단 0줄] {len(empty):,}개 — " + " · ".join(f"{sn} {f}" for sn, f in empty[:20]) + (f" 외 {len(empty) - 20}" if len(empty) > 20 else ""))
    R = pd.DataFrame(rows, columns=["game_id", "날짜", "season", "팀", "code", "이름", "구분", "출전", "투타"])
    R["명단수"] = R.groupby(["game_id", "팀"]).code.transform("size")
    return R


def switch_codes(ROS, season=None):
    """명단 '양타' 선수(11-26 사용자 — 스위치히터는 타석 기록 최빈값이 아니라 명단 투타로). 11-27 사용자 — '그 시즌 명단'만 따름.
    season 을 주면 그 시즌의 {선수 코드: 손 'S'/'L'/'R'}(`Season.set_switch` 에 넘김 — 다른 시즌에만 양타였던 선수는 그 시즌 명단의 좌타 / 우타),
    안 주면 시즌별 표 {선수 코드: ((시즌, 손), …)}(`_4_ps_new.prepare(switch=…)` · `_4_pen_pick.Base` 에 넘김 — 여러 시즌 타석이 섞인 재료가 타석의 시즌마다 그 시즌 손을 씀).
    명단표에 투타 칸이 없으면(11-26 전에 만든 표) 멈춤(`SS.switch_table`)."""
    tbl = SS.switch_table(ROS)
    return tbl if season is None else SS.switch_at(tbl, season)


def summary(ROS, team):
    """팀 · 시즌마다 명단 크기 분포(경기 수) — 덜 받힌 경기 확인용."""
    x = ROS[ROS.팀 == team].drop_duplicates(["game_id", "팀"])
    return x.groupby(["season", "명단수"]).size().unstack(fill_value=0)


# ============================================================ 2. 결장(직접 입력)
def out_codes(OUT, pa, seasons):
    """OUT_BY_DATE(이름) → {날짜: {팀: {"투수": set, "타자": set}}}, 메모."""
    res, notes = {}, []
    for d, teams in (OUT or {}).items():
        d = str(d)[:10]
        for t, kinds in (teams or {}).items():
            for kind in ("투수", "타자"):
                for nm in (kinds or {}).get(kind, []) or []:
                    c, why = LV.find_code(nm, pa, seasons, t, kind)
                    if c is None:
                        notes.append(f"{d} {t} {kind} {why}"); continue
                    if why:
                        notes.append(f"{d} {t} {kind} {why}")
                    res.setdefault(d, {}).setdefault(t, {"투수": set(), "타자": set()})[kind].add(int(c))
    return res, notes


# ============================================================ 3. 경기마다 엔트리
class Entries:
    """경기마다 {팀: {"투수": [코드], "타자": [코드]}} — 그 경기 1군 명단 − 그 날짜 결장. `E(row)` 또는 `E(game_id)`.
    12-01 사용자 — 단계(`stage`): 없음 · 2 = 그 경기 명단(당일 엔트리 전체) − 그 날짜 결장(지금까지와 같음),
      1 = ① 경기 전날: **그 팀 직전 경기 명단**(같은 해 · 명단이 min 명 이상인 경기), 당일 결장 입력은 안 씀(당일 등록 · 말소 · 결장은 전날에 모르는 정보).
          그 해 직전 경기가 없으면(개막전) 그 경기 명단. `staged(1)` 로 그 단계의 사본을 만들어 넘김(같은 명단표를 가리킴)."""

    def __init__(self, ROS, OUT_C=None, min_roster=MIN_ROSTER, stage=None):
        if stage not in SS.STAGES:
            raise ValueError(f"Entries — stage 는 1 · 2 또는 없음: {stage!r}")
        self.stage = stage
        self.OUT = OUT_C or {}
        self.min = min_roster
        self.notes = {}
        g = ROS.sort_values(["날짜", "game_id"])
        self._by = {(gid, t): x for (gid, t), x in g.groupby(["game_id", "팀"], sort=False)}
        self._order = {t: list(dict.fromkeys(x.game_id)) for t, x in g.groupby("팀")}
        self._date = dict(zip(g.game_id, g.날짜))

    def short(self, season=None):
        """경기별 명단표(ROS)에 있는 (경기, 팀) 중 명단이 `min`(25)명 미만(1명 이상)인 목록 — `team` 이 직전 경기 명단으로 대신하는 경우를 미리 셈(11-28 7번 점검 — 알림용,
        `team` 의 notes 는 동시 계산 자식 프로세스에서 쌓여 화면에 안 나오므로). season 을 주면 그 시즌(game_id 끝 4자리)만. 반환 [(game_id, 팀, 명단 수)]."""
        out = []
        for t, order in self._order.items():
            for g in order:
                if season is not None and str(g)[-4:] != str(season):
                    continue
                n = len(self._by.get((g, t), ()))
                if n < self.min:
                    out.append((g, t, n))
        return out

    def staged(self, stage):
        """그 단계의 사본(명단표 · 결장 입력은 같은 것을 가리킴, 메모만 따로)."""
        if stage not in SS.STAGES:
            raise ValueError(f"Entries.staged — stage 는 1 · 2 또는 없음: {stage!r}")
        o = copy.copy(self)
        o.stage, o.notes = stage, {}
        return o

    def _prev_same_year(self, gid, team):
        """그 팀의 같은 해 직전 경기(명단이 min 명 이상) — 없으면 None."""
        order = self._order.get(team, [])
        d = self._date.get(gid) or _date(gid)
        before = [g for g in order if self._date[g] < d]      # 날짜 전 경기만(더블헤더 2차전의 '직전 경기'도 전날까지 — `_4_season_pit.RosterExtra.get(날짜, 1)` 과 같은 기준)
        for g in reversed(before):
            if self._date[g][:4] == d[:4] and len(self._by[(g, team)]) >= self.min:
                return g
        return None

    def team(self, gid, team):
        """그 경기 그 팀 — (투수, 타자, 메모)."""
        note = []
        if self.__dict__.get("stage") == 1:                    # 12-01 — ① 경기 전날: 직전 경기 명단, 당일 결장 안 씀
            prev = self._prev_same_year(gid, team)
            x = self._by.get((prev, team)) if prev else self._by.get((gid, team))
            if prev is None:
                note.append(f"{team} 그 해 직전 경기 없음(개막전) → 그 경기 명단")
            if x is None:
                return [], [], note + [f"{team} 명단 없음 → 그 팀이 지금까지 쓴 선수"]
            return [int(c) for c in x[x.구분 == "투수"].code], [int(c) for c in x[x.구분 == "타자"].code], note
        x = self._by.get((gid, team))
        if x is None or len(x) < self.min:
            order = self._order.get(team, [])
            prev = None
            if gid in order:
                for g in reversed(order[:order.index(gid)]):
                    if len(self._by[(g, team)]) >= self.min:
                        prev = g; break
            else:
                d = self._date.get(gid) or _date(gid)
                for g in reversed(order):
                    if self._date[g] < d and len(self._by[(g, team)]) >= self.min:
                        prev = g; break
            note.append(f"{team} 명단 {0 if x is None else len(x)}명 → 직전 경기({prev}) 명단")
            x = self._by.get((prev, team)) if prev else None
        if x is None:
            return [], [], note + [f"{team} 명단 없음 → 그 팀이 지금까지 쓴 선수"]
        p = [int(c) for c in x[x.구분 == "투수"].code]
        b = [int(c) for c in x[x.구분 == "타자"].code]
        d = self._date.get(gid) or _date(gid)
        o = self.OUT.get(d, {}).get(team)
        if o:
            p = [c for c in p if c not in o["투수"]]
            b = [c for c in b if c not in o["타자"]]
            note.append(f"{team} {d} 결장 투수 {len(o['투수'])} · 타자 {len(o['타자'])}")
        return p, b, note

    def __call__(self, row):
        gid = row if isinstance(row, str) else row.game_id
        teams = [gid[8:10], gid[10:12]]
        teams = [TEAMS.get(t, t) for t in teams]
        if not isinstance(row, str):
            teams = [row.away_team, row.home_team]
        out, notes = {}, []
        for t in teams:
            p, b, n = self.team(gid, t)
            out[t] = {"투수": p, "타자": b}
            notes += n
        self.notes[gid] = notes
        return out


def ekey(E):
    return SS.key(sorted((t, tuple(v["투수"]), tuple(v["타자"])) for t, v in E.items()))


# ============================================================ 4. 7번 — 다음 경기 명단
def last_roster(ROS, team, before="9999-12-31", season=None, min_roster=MIN_ROSTER):
    """그 팀 직전 경기(before 날짜 전, season 을 주면 그 시즌 안) 명단 — (투수, 타자, game_id)."""
    x = ROS[(ROS.팀 == team) & (ROS.날짜 < str(before)[:10]) & (ROS.명단수 >= min_roster)]
    if season is not None:
        x = x[x.season == str(season)]
    if not len(x):
        return [], [], None
    g = x.sort_values(["날짜", "game_id"]).game_id.iloc[-1]
    y = x[x.game_id == g]
    return [int(c) for c in y[y.구분 == "투수"].code], [int(c) for c in y[y.구분 == "타자"].code], g


def today(ROS, OUT_C, date, teams, season, fallback=None, log=print, stage=None):
    """7번 5 · 6부 — 팀마다 그날 명단: ① 그 팀 그 시즌 직전 경기 명단
    → ② 그 시즌 경기가 아직 없으면(개막) fallback(2부 ENTRY, 비우면 최근 30경기 선수). 그 날짜 결장을 뺌.
    11-28 7번 점검(사용자) — 경기 전 명단 부르기를 지움 — 명단은 사용자가 정한 표로만 받음.
    옛 판 `_bak/1128_7번점검_고칠것/_4_roster.py`.
    12-01 사용자 — stage 1(① 경기 전날)이면 그 날짜 결장을 빼지 않음(당일 결장은 전날에 모르는 정보)."""
    date = str(date)[:10]
    ent, src = {}, {}
    for t in teams:
        p, b, g = last_roster(ROS, t, date, season)
        src[t] = f"직전 경기 명단({g})"
        if not g:
            fb = (fallback or {}).get(t, {"투수": [], "타자": []})
            p, b = list(fb["투수"]), list(fb["타자"])
            src[t] = "그 시즌 경기 없음 → 2부 엔트리(비우면 최근 30경기 선수)"
        o = (OUT_C or {}).get(date, {}).get(t) if stage != 1 else None
        if o:
            p = [c for c in p if c not in o["투수"]]; b = [c for c in b if c not in o["타자"]]
            src[t] += f" − 결장 투수 {len(o['투수'])} · 타자 {len(o['타자'])}"
        ent[t] = {"투수": p, "타자": b}
    if log:
        log(f"그날 명단({date})")
        for t in teams:
            log(f"   {t}: {src[t]} · 투수 {len(ent[t]['투수'])} · 타자 {len(ent[t]['타자'])}")
    return ent, src


# ============================================================ 4-2. 1군 등록 · 말소 기록(11-18 사용자 — 날짜별로 매일)
MOVE_COLS = ["날짜", "팀", "구분", "투타", "선수", "코드", "사유", "출처"]
MOVE_KINDS = ("개막", "등록", "말소", "이적")      # 11-30 사용자 — '이적' = 그 날짜부터 그 팀 1군에 넣고 다른 팀 1군에서 뺌(시즌 중 트레이드 — 팀 칸 = 새 팀)
MOVE_ROLES = ("투수", "타자")
MOVE_GROUP = "묶음"                               # 12-01 사용자 — 있어도 되고 없어도 되는 칸: 기록이 한 줄도 없는 선수가 처음 올라올 때 사용자가 알려 준 묶음(7번 날짜별이 읽음). 없는 파일은 빈칸으로 읽음
MOVE_GROUPS = ("", "외국인", "아시아쿼터", "신인", "국내")
REREG_DAYS = 10        # 리그규정 제14조 2 — 말소 공시일로부터 만 10일이 지나야 다시 등록(경조 휴가 · 양도는 예외 — 경고만)


def read_moves(path):
    """1군 등록 · 말소 기록 CSV(한 줄 = 한 선수 · 한 날짜). 없으면 빈 표.
    날짜 = 그 명단으로 뛰는 경기 날짜(KBO 공시일 — 경기 2시간 전까지 신청), 구분 = 개막 · 등록 · 말소, 투타 = 투수 · 타자,
    코드 = 비우면 이름으로 찾음, 사유 · 출처(기사 링크) = 메모. '개막' = 그날 1군 전원(그 팀 그 날짜 '개막' 줄이 곧 명단).
    11-30 사용자 — 형식이 틀리면 어느 줄이 왜 틀렸는지 모두 찍고 멈춤(예전엔 조용히 넘어갔음): 칸 이름 · 날짜(YYYY-MM-DD) · 구분(개막 · 등록 · 말소 · 이적) ·
      투타(투수 · 타자 — 개막 줄은 꼭, 그 밖은 비워도 됨) · 팀 · 선수 빈칸 · 코드(숫자 또는 빈칸)."""
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=MOVE_COLS + [MOVE_GROUP, "순서"])
    import datetime
    x = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    miss = [c for c in MOVE_COLS if c not in x.columns]
    if miss:
        raise ValueError(f"{os.path.basename(path)} — 칸이 없습니다: {miss}(있어야 할 칸 {MOVE_COLS})")
    if MOVE_GROUP not in x.columns:
        x[MOVE_GROUP] = ""
    for c in MOVE_COLS + [MOVE_GROUP]:
        x[c] = x[c].astype(str).str.strip()
    x["팀"] = x["팀"].map(TM.canon)                              # 12-02 — 옛 구단 이름이 적혀 있으면 지금 이름으로 바꿔 받음
    bad = []
    for n, r in enumerate(x.itertuples(index=False), 2):
        why = []
        try:
            if datetime.date.fromisoformat(r.날짜).isoformat() != r.날짜:
                why.append(f"날짜는 YYYY-MM-DD: {r.날짜!r}")
        except ValueError:
            why.append(f"날짜는 YYYY-MM-DD: {r.날짜!r}")
        if r.구분 not in MOVE_KINDS:
            why.append(f"구분은 {' · '.join(MOVE_KINDS)}: {r.구분!r}")
        if r.투타 not in MOVE_ROLES and (r.투타 or r.구분 == "개막"):
            why.append(f"투타는 {' · '.join(MOVE_ROLES)}(개막 줄은 꼭 적음): {r.투타!r}")
        if not r.팀 or not r.선수:
            why.append("팀 · 선수는 비울 수 없음")
        if r.코드 and not r.코드.isdigit():
            why.append(f"코드는 숫자 또는 빈칸: {r.코드!r}")
        if r.묶음 not in MOVE_GROUPS:
            why.append(f"묶음은 빈칸 · {' · '.join(MOVE_GROUPS[1:])}: {r.묶음!r}")
        if why:
            bad.append(f"{n}줄 — " + " / ".join(why))
    if bad:
        raise ValueError(f"{os.path.basename(path)} 형식이 틀렸습니다({len(bad)}줄):\n  " + "\n  ".join(bad[:50]) + ("\n  …" if len(bad) > 50 else ""))
    x["순서"] = range(len(x))
    return x[MOVE_COLS + [MOVE_GROUP, "순서"]]


def write_moves(path, rows):
    """기록에 줄을 덧붙임(같은 날짜 · 팀 · 구분 · 투타 · 선수 줄이 이미 있으면 그 줄은 넘김). rows = dict 목록(MOVE_COLS + 묶음(없어도 됨)). 반환 새로 붙인 줄 수.
    12-01 — '묶음' 칸: 이미 있는 줄인데 새 줄에 묶음이 적혀 있으면 그 줄의 묶음을 채움(값이 서로 다르면 멈춤). 파일에 그 칸이 없었고 묶음을 한 줄도 안 쓰면 칸을 만들지 않음(옛 형식 그대로)."""
    had = os.path.exists(path) and MOVE_GROUP in pd.read_csv(path, dtype=str, encoding="utf-8-sig", nrows=0).columns
    old = read_moves(path).drop(columns="순서")
    new = pd.DataFrame(rows, columns=MOVE_COLS + [MOVE_GROUP]).fillna("").astype(str)
    key = ["날짜", "팀", "구분", "투타", "선수"]
    at = {tuple(r): i for i, r in zip(old.index, old[key].values)}
    keep, bad = [], []
    for r, g in zip(new[key].values, new[MOVE_GROUP]):
        i = at.get(tuple(r))
        keep.append(i is None)
        if i is not None and g:
            if old.at[i, MOVE_GROUP] not in ("", g):
                bad.append(f"{' '.join(r)} — 있던 묶음 {old.at[i, MOVE_GROUP]!r} · 새 묶음 {g!r}")
            old.at[i, MOVE_GROUP] = g
    if bad:
        raise ValueError("write_moves — 이미 있는 줄의 묶음과 다릅니다(파일을 직접 고칠 것):\n  " + "\n  ".join(bad))
    new = new[keep]
    out = pd.concat([old, new], ignore_index=True).sort_values(["날짜", "팀", "구분"], kind="stable")
    if not had and not (out[MOVE_GROUP] != "").any():
        out = out.drop(columns=MOVE_GROUP)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return len(new)


def last_game_date(ROS, team, before, season, min_roster=MIN_ROSTER):
    x = ROS[(ROS.팀 == team) & (ROS.날짜 < str(before)[:10]) & (ROS.season == str(season)) & (ROS.명단수 >= min_roster)]
    return str(x.날짜.max()) if len(x) else None


def apply_moves(ent, moves, ROS, date, season, find, OUT_C=None, log=print, stage=None):
    """오늘 명단(ent — `today` 결과: 직전 경기 명단, 개막 전이면 2부 ENTRY) + 기록 중 그 팀 직전 경기 다음 날 ~ 오늘(date) 줄을 날짜 순서로.
    개막 = 그 팀 명단을 그 날짜 '개막' 줄 전원으로 바꿈 · 등록 = 넣음 · 말소 = 뺌 · 이적 = 넣고 다른 팀 명단에서 뺌(11-30). find(이름, 팀, 투타) → 코드 또는 None.
    반환 (ent, 메모 dict) — 메모 = {팀: '…'}, 10일 재등록 경고는 log 로.
    11-30 사용자 — 반영할 줄에 틀린 것이 있으면 모두 찍고 멈춤(예전엔 넘어갔음): 이름을 기록에서 못 찾음 · 말소할 선수가 그 팀 명단에 없음 ·
      등록하는 선수가 다른 팀 명단에 있음(시즌 중 팀을 옮겼으면 구분 '이적').
    12-01 사용자 — stage 1(① 경기 전날): 기록 가운데 **전날까지** 줄만(날짜 < date) 반영하고 그 날짜 결장도 안 뺌 — 당일 등록 · 말소 · 결장은 전날에 모르는 정보.
      단 '개막' 줄은 그 날짜 것도 반영(개막 엔트리는 개막 전날 발표). 없음 · 2 = 그 날짜 줄까지(지금까지와 같음)."""
    if stage not in SS.STAGES:
        raise ValueError(f"apply_moves — stage 는 1 · 2 또는 없음: {stage!r}")
    date = str(date)[:10]
    notes, miss, warn, bad = {}, [], [], []
    if moves is None or not len(moves):
        return ent, notes
    code_of = {}
    for r in moves.itertuples(index=False):
        c = str(r.코드).strip()
        code_of[r.순서] = int(float(c)) if c not in ("", "nan") else find(r.선수, r.팀, r.투타)
    mv = moves.assign(cv=pd.Series([code_of[i] for i in moves.순서], index=moves.index, dtype=object))     # 못 찾으면 None(그대로)
    for t in sorted(set(mv.팀)):
        if t not in ent:
            ent[t] = {"투수": [], "타자": []}
        g = last_game_date(ROS, t, date, season)
        upto = (mv.날짜 < date) | ((mv.날짜 == date) & (mv.구분 == "개막")) if stage == 1 else (mv.날짜 <= date)
        x = mv[(mv.팀 == t) & upto & ((mv.날짜 > g) if g else True)].sort_values(["날짜", "순서"])
        if not len(x):
            continue
        cnt = {"개막": 0, "등록": 0, "말소": 0, "이적": 0}
        for d, y in x.groupby("날짜", sort=True):
            op = y[y.구분 == "개막"]
            miss += [f"{d} {t} {n}(개막)" for n, c in zip(op.선수, op.cv) if c is None]
            if len(op):
                ent[t] = {k: [int(c) for c in op[op.투타 == k].cv if c is not None] for k in ("투수", "타자")}
                cnt["개막"] += len(op)
            for r in y[y.구분.isin(["등록", "말소", "이적"])].itertuples(index=False):
                if r.cv is None:
                    miss.append(f"{d} {t} {r.선수}({r.구분})"); continue
                others = [(u, k) for u, v in ent.items() if u != t for k in ("투수", "타자") if r.cv in v.get(k, [])]
                role = r.투타 if r.투타 in ("투수", "타자") else ("투수" if r.cv in ent[t]["투수"] else (others[0][1] if others else "타자"))
                lst = ent[t].setdefault(role, [])
                if r.구분 in ("등록", "이적"):
                    if r.구분 == "이적":                                  # 11-30 — 다른 팀 1군 명단에서 빼고 이 팀에 넣음(전 팀 1군에 없었어도 됨 — 2군에 있던 선수)
                        for u, k in others:
                            ent[u][k].remove(r.cv)
                    elif others:
                        bad.append(f"{d} {t} {r.선수}({r.cv}) 등록 — 이미 {others[0][0]} 1군 명단에 있음(팀을 옮겼으면 구분 '이적')")
                        continue
                    if r.cv not in lst:
                        lst.append(int(r.cv))
                    if r.구분 == "이적":
                        cnt[r.구분] += 1
                        continue
                    dd = mv[(mv.cv == r.cv) & (mv.구분 == "말소") & (mv.날짜 < d)].날짜
                    if len(dd):
                        gap = (pd.Timestamp(d) - pd.Timestamp(dd.max())).days
                        if gap < REREG_DAYS:
                            warn.append(f"{d} {t} {r.선수} — {dd.max()} 말소 뒤 {gap}일 만에 등록(규정 만 {REREG_DAYS}일 — 경조 휴가 · 양도면 예외)")
                else:
                    if not any(r.cv in ent[t].get(k, []) for k in ("투수", "타자")):
                        bad.append(f"{d} {t} {r.선수}({r.cv}) 말소 — 그 팀 1군 명단에 없음")
                        continue
                    for k in ("투수", "타자"):
                        if r.cv in ent[t].get(k, []):
                            ent[t][k].remove(r.cv)
                cnt[r.구분] += 1
        o = (OUT_C or {}).get(date, {}).get(t) if stage != 1 else None
        if o:
            ent[t] = {"투수": [c for c in ent[t]["투수"] if c not in o["투수"]], "타자": [c for c in ent[t]["타자"] if c not in o["타자"]]}
        notes[t] = f"기록 {x.날짜.min()} ~ {x.날짜.max()}(" + " · ".join(f"{k} {v}" for k, v in cnt.items() if v) + f") → 투수 {len(ent[t]['투수'])} · 타자 {len(ent[t]['타자'])}"
    if log:
        for t, v in notes.items():
            log(f"   {t}: 1군 등록 · 말소 {v}")
        for w in warn:
            log(f"   ⚠ {w}")
    if miss or bad:                                          # 11-30 사용자 — 틀린 줄은 모두 찍고 멈춤
        raise ValueError("1군 등록 · 말소 기록에 반영할 수 없는 줄이 있습니다:\n  "
                         + "\n  ".join([f"이름을 기록에서 못 찾음: {m} — 코드 칸을 채우거나 임시 선수로 등록" for m in miss] + bad))
    return ent, notes


def moves_from_roster(ROS, season, teams=None):
    """리허설용 — 원본 경기별 명단(그 시즌)에서 기록을 만듦: 팀 첫 경기 = '개막'(그날 전원), 그 뒤 경기마다 직전 경기와 달라진 선수 = 등록 · 말소.
    출처 = '원본 경기별 명단(리허설)'. 실제 운영(2027)은 Claude 가 기사로 찾아 넣음."""
    x = ROS[(ROS.season == str(season)) & (ROS.명단수 >= MIN_ROSTER)]
    rows = []
    for t, y in x.groupby("팀"):
        if teams and t not in teams:
            continue
        prev = None
        for d, z in y.sort_values(["날짜", "game_id"]).groupby("날짜", sort=True):
            g = z.game_id.iloc[-1] if prev is None else z.game_id.iloc[0]
            z = z[z.game_id == g]
            cur = {int(c): (n, k) for c, n, k in zip(z.code, z.이름, z.구분)}
            if prev is None:
                rows += [dict(날짜=d, 팀=t, 구분="개막", 투타=k, 선수=n, 코드=c, 사유="", 출처="원본 경기별 명단(리허설)") for c, (n, k) in cur.items()]
            else:
                rows += [dict(날짜=d, 팀=t, 구분="등록", 투타=k, 선수=n, 코드=c, 사유="", 출처="원본 경기별 명단(리허설)") for c, (n, k) in cur.items() if c not in prev]
                rows += [dict(날짜=d, 팀=t, 구분="말소", 투타=k, 선수=n, 코드=c, 사유="", 출처="원본 경기별 명단(리허설)") for c, (n, k) in prev.items() if c not in cur]
            prev = cur
    return pd.DataFrame(rows, columns=MOVE_COLS)


# ============================================================ 5. 경기마다 엔트리로 굴리기(원래 함수와 계산 같음, 저장 이름 앞에 '명단')
def review_season(SEA, E, n, folder, RR_of, tag, upto=None, log=print, X_of=None):
    """`_4_live.review_season` 과 같고 엔트리만 경기마다(E = `Entries`)."""
    G = SEA.games if upto is None else SEA.games.head(upto)
    import _4_season_ind as IND
    ch = SS.key("판", VER.code(SS, RS, LV, IND if X_of else None))      # 10-24 — 파일 전체 대신 판 번호(`_4_ver`)
    cfg = tuple(sorted(SEA.cfg.items()))
    res, new = [], 0
    for i, row in enumerate(G.itertuples(index=False)):
        ent = E(row)
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
        k = SS.key(ch, cfg, ekey(ent), tag, row.game_id, n, fp)
        k = VER.carry(folder, f"명단복기_{row.game_id}", k, row.game_id)     # 10-24 — 규칙에 안 걸리는 경기는 지난 결과를 새 열쇠로
        out, hit = SS.cached(folder, f"명단복기_{row.game_id}", k,
                             lambda: LV.review_game(SEA, row, ent, n, RR_of, i * 7, X_of))
        new += (not hit)
        res.append(out)
        if log and (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(G)}경기 (새로 계산 {new})")
    if log:
        log(f"{len(G)}경기 끝 — 새로 계산 {new}")
    return res


def season_lineups(SEA, E, LU, folder, upto=None, top_k=3, min_pos=5, min_share=0.10, log=print, RR_of=None, X_of=None):
    """`_4_season_lineup.season_lineups` 와 같고 엔트리(최적 라인업 후보 · 상대 불펜)만 경기마다."""
    import _4_season_lineup as SL
    M = SL.markov_tables(SEA)
    G = SEA.games if upto is None else SEA.games.head(upto)
    ch, cfg = SL.code_hash(), tuple(sorted(SEA.cfg.items()))
    if X_of is not None:
        import _4_lineup_exact as LX
        import _4_season_ind as IND
        ch = SS.key(ch, open(LX.__file__, "rb").read(), open(IND.__file__, "rb").read(), "개인화", SL.N_EXACT)
    lk = SS.key(len(LU), int(LU.code.sum()), int(LU.pos.sum()))
    res, new = [], 0
    for i, row in enumerate(G.itertuples(index=False)):
        ent = E(row)
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
        k = SS.key(ch, cfg, ekey(ent), lk, row.game_id, top_k, min_pos, min_share, fp)
        if X_of is None:
            fn = lambda: SL.one_game(SEA, row, ent, LU, M, top_k, min_pos, min_share)
        else:
            fn = lambda: SL.one_game_x(SEA, row, ent, LU, M, top_k, min_pos, min_share, RR_of(row.game_date),
                                       X_of(row.game_date, SEA.state(row.game_date)))
        out, hit = SS.cached(folder, f"명단라인업_{row.game_id}", k, fn)
        new += (not hit)
        res.append(out)
        if log and (i + 1) % 5 == 0:
            log(f"  {i + 1}/{len(G)}경기 (새로 계산 {new})")
    if log:
        log(f"{len(G)}경기 끝 — 새로 계산 {new} · 저장한 결과 {len(G) - new}")
    return res


def windows(SEA, E, RR_of, X_of, raw, n, folder, key, log=print):
    """`_4_season_checks.windows` 와 같고 엔트리(예측 불펜)만 경기마다."""
    import _4_base_runs as BRB
    import _4_starter_window as SW
    info = BRB.pa_info(raw)
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        ent = E(row)
        def calc(row=row, i=i, ent=ent):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            A, _ = SS.pregame_side(SEA, S, row.game_id, row.away_team, ent)
            H, _ = SS.pregame_side(SEA, S, row.game_id, row.home_team, ent)
            w = SW.sim_windows(RS.make_sim(SEA, S, i * 7, RR, X, row.stadium), A, H, "bullpen", n)
            vec = {c: v[0] for c, v in S["V"]["bat"].items()}
            act = SW.base_parts(SEA, SEA.pa[SEA.pa.game_id == row.game_id], info[info.game_id == row.game_id], RR, X, vec)
            out = []
            for k, tm in (("away", row.away_team), ("home", row.home_team)):
                a = act.get(tm, {})
                out.append({"game_id": row.game_id, "팀": tm, **{f"예상_{c}": float(w[k][c].mean()) for c in w[k]},
                            **{f"CRPS_{c}": SW.crps_real(w[k][c], a.get(c, np.nan)) for c in ("이닝", "선발") if c in a},
                            **{f"실제_{c}": a.get(c, np.nan) for c in ("이닝", "선발", "선발아웃")}})
            return out
        o, _ = SS.cached(folder, f"명단선발구간_{row.game_id}", SS.key(key, row.game_id, n, ekey(ent)), calc)
        rows += o
        if log and (i + 1) % 20 == 0:
            log(f"  선발 구간 {i + 1}/{len(SEA.games)}경기")
    return pd.DataFrame(rows)


def regular(SEA, E, RR_of, X_of, raw, n, folder, key, log=print):
    """`_4_starter_check.regular` 와 같고 엔트리(예측 불펜)만 경기마다."""
    import _4_base_runs as BRB
    import _4_starter_check as SPC
    import _4_starter_window as SW
    info = BRB.pa_info(raw)
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        ent = E(row)
        def calc(row=row, i=i, ent=ent):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            A, _ = SS.pregame_side(SEA, S, row.game_id, row.away_team, ent)
            H, _ = SS.pregame_side(SEA, S, row.game_id, row.home_team, ent)
            sims = SPC.sim_starters(RS.make_sim(SEA, S, i * 7, RR, X, row.stadium), A, H, "bullpen", n)
            pg = SEA.pa[SEA.pa.game_id == row.game_id]
            vec = {c: v[0] for c, v in S["V"]["bat"].items()}
            bp = SW.base_parts(SEA, pg, info[info.game_id == row.game_id], RR, X, vec)
            return SPC.rows_for(row, A, H, sims, pg, bp, SEA.names)
        o, _ = SS.cached(folder, f"명단선발예상_{row.game_id}", SS.key(key, row.game_id, n, ekey(ent)), calc)
        rows += o
        if log and (i + 1) % 20 == 0:
            log(f"  선발 예상 vs 실제 {i + 1}/{len(SEA.games)}경기")
    return pd.DataFrame(rows)


# ============================================================ 6. 반영 전 · 후 비교(3번 8부 (3))
def pitcher_compare(RES0, RES1, my, names):
    """우리 팀 투수마다 시즌 합 — 경기 전(불펜 반영) 예상 등판 · 상대 타자 · 이닝 · 실점, 반영 전(RES0) · 후(RES1) vs 실제."""
    def acc(res, lab):
        rows = []
        for g in res:
            p = g["bullpen"]["투수"]
            p = p[p.팀 == my]
            for r in p.itertuples(index=False):
                rows.append({"code": int(r.code), f"등판 {lab}": float(r.등판확률), f"상대타자 {lab}": float(r.상대타자),
                             f"이닝 {lab}": float(r.이닝), f"실점 {lab}": float(r.실점)})
        return pd.DataFrame(rows).groupby("code").sum() if rows else pd.DataFrame()
    a, b = acc(RES0, "전"), acc(RES1, "후")
    act = []
    for g in RES1:
        p = g["실제_투수"]
        p = p[p.field_team == my]
        for r in p.itertuples(index=False):
            act.append({"code": int(r.pitcher_code), "등판 실제": 1.0, "상대타자 실제": float(r.상대타자), "이닝 실제": float(r.이닝),
                        "실점 실제": float(r.실점)})
    c = pd.DataFrame(act).groupby("code").sum() if act else pd.DataFrame()
    T = a.join(b, how="outer").join(c, how="outer").fillna(0.0)
    T.insert(0, "투수", [names.get(i, i) for i in T.index])
    cols = ["투수"] + [f"{m} {s}" for m in ("등판", "상대타자", "이닝", "실점") for s in ("전", "후", "실제")]
    T = T[[x for x in cols if x in T.columns]]
    return T.sort_values("등판 실제", ascending=False)


def off_roster(RES0, E, my, names):
    """반영 전(시즌 내내 같은 엔트리) 경기 전 예상에서 **그날 명단에 없던** 우리 팀 투수에게 간 예상 등판 · 이닝 — 투수별 시즌 합."""
    rows = []
    for g in RES0:
        ok = set(E(g["game_id"]).get(my, {}).get("투수", []))
        p = g["bullpen"]["투수"]
        p = p[(p.팀 == my) & ~p.code.astype(int).isin(ok) & (p.등판확률 > 0)]
        for r in p.itertuples(index=False):
            rows.append({"투수": names.get(int(r.code), r.code), "경기": 1, "예상 등판": float(r.등판확률), "예상 이닝": float(r.이닝)})
    if not rows:
        return pd.DataFrame(columns=["투수", "경기", "예상 등판", "예상 이닝"])
    return pd.DataFrame(rows).groupby("투수").sum().sort_values("예상 등판", ascending=False)

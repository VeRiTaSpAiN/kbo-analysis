"""
7번(2027) 예측 — `_4_live` 의 경기 굴리기에 개인 · 팀 · 구장 값(`_4_season_ind.extras`)을 넣은 판 (2026-10-16)
================================================================================================
3번 정규시즌 엔진(10-16 확정: 병살 · 땅볼 진루 · 태그업 · 고의4구 · 개인 좌우 · 구장 · 팀 교체 · 투구 수 — 리그 평균 대신 개인 값)과
같은 엔진으로 4 · 5부를 굴립니다. `_4_live.py` 자체는 고치지 않음(3번 7부의 경기마다 저장한 복기가 그 파일 내용을 열쇠로 써서,
고치면 3번 144경기를 다시 계산하게 됨).
  play / next10 — `_4_live` 와 같고 X · 구장만 더 받음(X 를 안 주면 예전과 똑같음). pick = (B, M) 이면 불펜 확률 고르기(`_4_pen_pick`, 10-18)
  home_stadium  — 그 팀 홈 구장(가장 최근 시즌 홈 경기 최다 구장)
  Temp          — 기록에 없어 코드가 없는 새 선수(개막 새 외국인 · 신인)를 이름으로 임시 선수로(10-24 사용자)
  now_extra     — 아직 안 한 경기(5 · 6부)에 나올 선수 = 오늘 명단 · 정해진 선발 · 임시 선수 → `_4_season_pit.RosterExtra` 의 now 값(10-24)
통계적으로 짚을 점
  - 구장 배율은 3시즌 잔차를 k 16000 으로 크게 수축한 값이라 구장 효과는 작게 들어감(2026 검증 로그우도 +12).
  - ① 의 LG 최적 라인업 고르기(마르코프)는 여전히 리그 진루 · 리그 홈 배율 — 고른 뒤 득점 분포만 이 엔진으로 굴림.
"""

import numpy as np
import pandas as pd

import _4_live as LV
import _4_season_pit as SP      # 12-01 — 맨 위에서(역할 `ROLE_ANY` · `pitcher_group` — 함수 안 import 는 `calc_hash` 가 못 따라감)
import _4_season_run as RS
import _4_season_sim as SS


def home_stadium(pa, team, seasons):
    """그 팀 홈 구장 — 가장 최근 시즌 홈 경기에서 가장 많이 쓴 구장(제2구장 경기는 적어서 안 뽑힘)."""
    for s in sorted(seasons, reverse=True):
        x = pa[(pa.home_team == team) & (pa.season == s)].drop_duplicates("game_id")
        if len(x):
            return x.stadium.mode().iloc[0]
    return None


def play(SEA, S, RR, my, opp, home, my_lu, opp_lu, my_sp, opp_sp, ent, n, seed=0, mode="bullpen", X=None, stadium=None,
         pick=None, date=None, fatigue=True):
    """`_4_live.play` + X · 구장. 반환 (결과 r, 원정 Side, 홈 Side).
    pick = (B, M)(`_4_pen_pick`, 10-18)이면 불펜 = 그날 명단 전원 + 확률 고르기(date 기준 최근 20경기 · 피로, fatigue=False 면 피로 모름)."""
    ms = SS.Side(my, my_lu, my_sp, LV.pen_of(S, my, my_sp, ent.get(my, {}).get("투수") or None))
    os_ = SS.Side(opp, opp_lu, opp_sp, LV.pen_of(S, opp, opp_sp, ent.get(opp, {}).get("투수") or None))
    a, h = (os_, ms) if home else (ms, os_)
    st = stadium if X is not None else None
    if pick:
        import _4_pen_pick as PP
        B, M = pick
        pinfo = {sd.team: PP.pen_side(sd, S, ent.get(sd.team, {}).get("투수", []), B, SEA.season, date=date, fatigue=fatigue) for sd in (a, h)}
        sim = PP.make_sim(SEA, S, seed, RR, X, st, M, pinfo)
    else:
        sim = RS.make_sim(SEA, S, seed, RR, X, st)
    r = RS.run_game(sim, a, h, mode, n)
    return r, a, h


def next10(SEA, S, RR, ent, schedule, first=None, n=10000, my="LG", log=print, given_rot=None, X=None, pick=None, date=None, temp=None):
    """다음 경기들 — schedule = [(상대, 홈 여부), …], first = dict(우리선발, 상대선발)(이름 · 발표된 첫 경기만).
    양 팀 선발은 로테이션을 이어서(첫 경기는 first 가 있으면 그것), 라인업은 직전 경기(없으면 전년도 자리별 최다).
    반환 (경기 표, 타자 합, 주루 합, 투수 합, 원자료)."""
    pa, ss = SEA.pa, [SEA.season, SEA.prior_season]
    given_rot = given_rot or {}
    rot = {t: LV.rotation(pa, t, ss, allowed=ent.get(t, {}).get("투수") or None, given=given_rot.get(t), ent=ent, temp=temp)   # 10-24 — 늘 5명(temp = 임시 선수 새 선발)
           for t in {my} | {o for o, _ in schedule}}
    used = {t: 0 for t in rot}
    rows, bat, run, pit, raw = [], {}, {}, {}, []
    for i, (opp, home) in enumerate(schedule):
        def nxt(t):
            r_ = rot.get(t) or [None]
            c = r_[used[t] % len(r_)]; used[t] += 1
            return c
        msp, osp = nxt(my), nxt(opp)
        if i == 0 and first:
            if first.get("우리선발"):
                msp = LV.find_code(first["우리선발"], pa, ss, my, "투수")[0] or msp
            if first.get("상대선발"):
                osp = LV.find_code(first["상대선발"], pa, ss, opp, "투수")[0] or osp
        nm = SEA.names
        no_rec = [nm.get(c, c) for c in (msp, osp) if c is None or c not in S["V"]["pit"]]
        if no_rec:                                       # 사용자 10-15: 기록 없는 선발이 나오는 경기는 예상에서 뺌
            rows.append({"경기": i + 1, "상대": opp, "홈": "홈" if home else "원정", "LG 선발": nm.get(msp, msp),
                         "상대 선발": nm.get(osp, osp), "LG 득점": "— 제외(기록 없는 선발: " + ", ".join(map(str, no_rec)) + ")",
                         "LG 실점": "", "승 %": np.nan, "라인업": ""})
            if log:
                log(f"  {i + 1}/{len(schedule)} {opp} — 기록 없는 선발이라 뺌")
            continue
        mlu, how_m = LV.predict_lineup(pa, my, SEA.season, SEA.prior_season, ent.get(my, {}).get("타자") or None)
        olu, how_o = LV.predict_lineup(pa, opp, SEA.season, SEA.prior_season, ent.get(opp, {}).get("타자") or None)
        st = home_stadium(pa, my if home else opp, ss) if X is not None else None
        r, a, h = play(SEA, S, RR, my, opp, home, mlu, olu, msp, osp, ent, n, seed=i, X=X, stadium=st,
                       pick=pick, date=date, fatigue=(i == 0))     # 둘째 경기부터는 그날 피로를 모름
        mk, ok = ("home", "away") if home else ("away", "home")
        w, l = (r[mk] > r[ok]).mean(), (r[mk] < r[ok]).mean()
        rows.append({"경기": i + 1, "상대": opp, "홈": "홈" if home else "원정",
                     "LG 선발": nm.get(msp, msp), "상대 선발": nm.get(osp, osp),
                     "LG 득점": LV.dist_txt(r[mk]), "LG 실점": LV.dist_txt(r[ok]), "승 %": round(w / max(w + l, 1e-9) * 100, 2),
                     "라인업": f"LG {how_m} · 상대 {how_o}"})
        raw.append({"경기": i + 1, "상대": opp, "홈": home, "우리선발": msp, "상대선발": osp, "LG라인업": mlu, "상대라인업": olu,
                    "득점": r[mk], "실점": r[ok]})
        side = h if home else a
        for x in SS.bat_lines(r["bat"][mk], side.lineup, nm).to_dict("records"):
            b = bat.setdefault(x["code"], {"선수": x["선수"], "경기": 0, "타석": 0.0, "안타": 0.0, "홈런": 0.0, "볼넷·사구": 0.0, "삼진": 0.0})
            b["경기"] += 1
            for k in ("타석", "안타", "홈런", "볼넷·사구", "삼진"):
                b[k] += x[k]
        for c, d in r["run"].items():
            if c in side.lineup:
                z = run.setdefault(c, {"선수": nm.get(c, c), "도루 시도": 0.0, "도루 성공": 0.0, "득점": 0.0})
                z["도루 시도"] += d.get("sb_try", (0, 0))[1]; z["도루 성공"] += d.get("sb_safe", (0, 0))[1]; z["득점"] += d.get("득점", (0, 0))[1]
        team_of = {p: my for p in [side.starter] + list(side.pen)}
        for x in SS.pit_lines(r, nm, team_of).to_dict("records"):
            if x["팀"] != my:
                continue
            z = pit.setdefault(x["code"], {"투수": x["투수"], "등판": 0.0, "이닝": 0.0, "실점": 0.0, "피안타": 0.0, "삼진": 0.0})
            z["등판"] += x["등판확률"]
            for k in ("이닝", "실점", "피안타", "삼진"):
                z[k] += x[k]
        if log:
            log(f"  {i + 1}/{len(schedule)} {opp} ({'홈' if home else '원정'})")
    f = lambda d, by: pd.DataFrame(d.values()).sort_values(by, ascending=False) if d else pd.DataFrame()
    return pd.DataFrame(rows), f(bat, "타석"), f(run, "도루 시도"), f(pit, "이닝"), raw


# ============================================================ 기록 없는 새 선수 · 앞으로의 경기 명단 (10-24 사용자)
TEMP0 = 990001          # 임시 코드 시작 — 실제 선수 코드(5자리)와 겹치지 않음. 11-28 사용자 — 판정표/임시선수코드_2027.csv 의 990001 ~ 와 맞춤(예전 9000001)


class Temp:
    """코드가 없는 새 선수(개막 새 외국인 · 신인 — 기록에 아직 없어 이름으로 코드를 못 찾음)를 이름으로 임시 선수로(10-24 사용자).
    ENTRY · ROTATION · FIRST · LINEUP 의 이름을 '이름(임시 코드)' 로 바꿔 두면 아래 함수들(`_4_live.find_code` 등)이 그 코드를 씀.
    info = 설정 NEW_PLAYERS {이름: dict(손='R' | 'L' | 'S', 역할='선발' | '구원', 자리=[수비 위치 번호])} — 손을 안 적으면 우투 · 우타,
    역할을 안 적으면 외국인 = 선발, 그 밖(아시아쿼터 · 국내 · 신인) = 역할 모름(`SP.ROLE_ANY` — 출발점이 선발 · 구원을 합친 값: 묶음 기준점이 있는 아시아쿼터 · 신인은 같은 묶음의 선발 + 구원 타석, 묶음 '국내' 인 한국 이름 투수는
    예전과 같은 첫 등판 소표본 집단(역할 구분 없음 — 10-23 규칙) · 자동 선발 순서에 안 넣음 ·
    1군 명단에 있으면 불펜 후보 · 예고 선발로 알려 주면 그날은 선발 — 12-01 사용자 「아시아쿼터도 선발일 수 있음 · 그냥 선발 구원 합친 값으로」), 자리를 안 적으면 최적 라인업 후보에서 자리 자격이 없음.
    확률은 다른 기록 없는 선수와 같음: 타자 = BAT_NEW_START 집단, 투수 = PIT_FIRST_START(국내 소표본 집단 · 외국인 · 아시아쿼터 묶음).
    그 선수의 첫 경기가 수집되면 기록에서 이름으로 진짜 코드를 찾으므로 임시 코드는 더 안 쓰임."""

    def __init__(self, pa, seasons, season, info=None):
        self.pa, self.ss, self.season, self.info = pa, list(seasons), str(season), dict(info or {})
        self.code, self.who = {}, {}
        self.real_group = {}                       # 12-01 — 임시선수코드 파일에서 실제 코드가 생긴 선수의 {실제 코드: 묶음}(첫 경기가 수집된 뒤에도 파일에 적힌 묶음이 이어지게 — 7번 날짜별)
        self._next, self._csv = TEMP0, set()      # 11-28 — 다음 임시 코드 · 임시선수코드_2027.csv 에서 미리 넣은 코드(역할 · 손 · 자리는 그 파일 그대로)

    def fix(self, name, team, kind):
        """이름 → 기록에서 찾으면 그대로, 못 찾으면 '이름(임시 코드)'."""
        if not name or LV.find_code(name, self.pa, self.ss, team, kind)[0] is not None:
            return name
        k = (str(name).strip(), kind)
        if k not in self.code:
            self.code[k] = self._next
            self._next += 1
            self.who[self.code[k]] = {"이름": k[0], "팀": team, "구분": kind}
        return f"{k[0]}({self.code[k]})"

    def preload(self, rows):
        """11-28 사용자 — 판정표/임시선수코드_2027.csv(`_4_roster27.read_temp`)의 임시 선수를 그 번호 그대로 넣음. 손 · 역할 · 자리는 파일에 적힌 대로
        (이름 규칙으로 역할을 추측하지 않음). 그 뒤 `fix` 가 새로 매기는 번호는 파일의 가장 큰 번호 다음부터."""
        for c, w in (rows or {}).items():
            c = int(c)
            if c < TEMP0:
                raise ValueError(f"임시 선수 {w.get('이름')} — 임시 코드 {c} 가 TEMP0({TEMP0}) 보다 작음 — 멈춤")
            self._next = max(self._next, c + 1)           # 11-29 검토 — 실제 코드가 생긴 줄도 그 번호는 다시 안 씀
            if w.get("실제 코드"):
                self.real_group[int(w["실제 코드"])] = w.get("묶음") or "국내"
                continue                                  # 실제 코드가 생긴 선수는 기록 코드로(임시 선수 아님)
            k = (str(w["이름"]).strip(), w["구분"])
            if k in self.code and self.code[k] != c:
                raise ValueError(f"임시 선수 {k[0]} — 이미 다른 임시 코드 {self.code[k]} 를 받음(파일 {c}) — 멈춤")
            self.code[k] = c
            self.who[c] = {"이름": k[0], "팀": w["팀"], "구분": w["구분"]}
            self.info[k[0]] = {**(self.info.get(k[0]) or {}), "손": w["손"], "자리": list(w.get("자리") or [])}
            if w["구분"] == "투수":
                self.info[k[0]]["역할"] = w["역할"]           # None = 빈칸(모름 — 11-29)
            self.info[k[0]]["묶음"] = w.get("묶음") or "국내"  # 11-29 — 역할 빈칸일 때 기록 없는 투수 규칙이 이름 규칙 대신 파일 '구분'을 씀(12-01 사용자 — 파일 구분 빈칸은 `read_temp` 가 멈춤, 국내 선수도 '국내' 라고 적음)
            self._csv.add(c)
            self._next = max(self._next, c + 1)

    def entry(self, ENTRY):
        return {t: {kd: [self.fix(n, t, kd) for n in (e.get(kd) or [])] for kd in ("투수", "타자")} for t, e in (ENTRY or {}).items()}

    def rotation(self, ROT):
        return {t: [self.fix(n, t, "투수") for n in v] for t, v in (ROT or {}).items()}

    def role(self, code):
        w = self.who.get(int(code))
        if not w:
            return None
        inf = self.info.get(w["이름"]) or {}
        r = inf.get("역할")
        if int(code) in self._csv:                       # 11-28 — 임시선수코드_2027.csv 선수는 파일 역할 그대로
            if r is not None and r not in ("선발", "구원"):
                raise ValueError(f"임시 선수 {w['이름']}({code}) — 역할 {r!r} 를 모름(임시선수코드_2027.csv) — 멈춤")
            if r:
                return r                                 # 11-29 사용자 — 빈칸(모름)이면 아래 기록 없는 투수 규칙(묶음 = 파일 '구분')
        g = inf.get("묶음") or SP.pitcher_group(w["이름"], self.season)
        if r is not None and r not in ("선발", "구원", ""):   # 12-01 — 설정 NEW_PLAYERS 에 적은 역할도 확인(모르는 글자를 조용히 넘기지 않음)
            raise ValueError(f"임시 선수 {w['이름']}({code}) — 역할 {r!r} 를 모름(선발 · 구원 · 안 적으면 모름) — 멈춤")
        return r or ("선발" if g == "외국인" else SP.ROLE_ANY)      # 12-01 사용자 — 역할 빈칸: 외국인 투수 = 선발(11-25 규칙 그대로), 그 밖 = 모름(선발 · 구원 합친 값. 예전: 아시아쿼터 구원 — 「아시아쿼터도 선발일 수 있음」)

    def can_start(self, code):
        """자동 선발 순서에 넣어도 되는 임시 선수인가 — 역할이 '선발'. 11-29 사용자: 임시선수코드_2027.csv 에서 역할이 빈칸(모름)인 투수는 안 넣음."""
        c = int(code)
        if c not in self.who:
            return False
        if c in self._csv and not (self.info.get(self.who[c]["이름"]) or {}).get("역할"):
            return False
        return self.role(c) == "선발"

    def register(self, SEA, LU=None):
        """이름 · 손을 SEA 에, 자리를 LU(선발 라인업)에 — 자리마다 그 시즌 전 날짜로 MIN_POS(5)경기 넣어 자리 자격만 줌. 반환 새 LU.
        여러 번 불러도 됨(새로 생긴 임시 선수만 더함)."""
        rows = []
        done = getattr(self, "_done", set())
        for c, w in self.who.items():
            if c in done:
                continue
            done.add(c)
            SEA.names[c] = w["이름"]
            h = (self.info.get(w["이름"]) or {}).get("손", "R")
            (SEA.hp if w["구분"] == "투수" else SEA.hb)[c] = h
            for p in (self.info.get(w["이름"]) or {}).get("자리", []):
                rows += [{"game_id": f"임시{c}_{p}_{i}", "날짜": f"{int(self.season) - 1}0101", "season": self.season, "side": "home",
                          "팀코드": w["팀"], "code": c, "이름": w["이름"], "타순": 0, "pos": int(p)} for i in range(5)]
        self._done = done
        if LU is None or not rows:
            return LU
        return pd.concat([LU, pd.DataFrame(rows)], ignore_index=True)

    def notes(self):
        say = lambda r: "역할 모름 — 선발 · 구원 합친 값" if r == SP.ROLE_ANY else r
        return [f"{w['팀']} {w['구분']} {w['이름']} — 기록 없음 → 임시 선수({c}" + (f", {say(self.role(c))}" if w["구분"] == "투수" else "") + ")"
                for c, w in self.who.items()]


def now_extra(SEA, ent, starters=(), temp=None):
    """아직 안 한 경기에 나올 선수 — (타자 코드 set, {투수 코드: (역할, 이름)}). ent = 오늘 명단(ENT_NOW), starters = 정해진 선발(역할 '선발'),
    temp = `Temp`(임시 선수 — 투수 역할은 NEW_PLAYERS 의 역할, 없으면 외국인 선발 · 그 밖은 역할 모름(`SP.ROLE_ANY` 선발 · 구원 합친 값) — 12-01)."""
    nm = lambda c: SEA.names.get(int(c)) or ""         # 11-28 — 네이버 경기 전 명단 이름(`RO.PREGAME_NAMES`)은 지움(7번 점검)
    bats, pits = set(), {}
    for t, e in (ent or {}).items():
        bats |= {int(c) for c in (e.get("타자") or []) if c is not None}
        for c in (e.get("투수") or []):
            if c is not None:
                r = temp.role(c) if temp is not None and int(c) in temp.who else "구원"
                pits[int(c)] = (r, nm(c))
    for c in starters or ():
        if c is not None:
            pits[int(c)] = ("선발", nm(c))
    if temp is not None:
        for c, w in temp.who.items():
            if w["구분"] == "타자":
                bats.add(c)
            elif c not in pits:
                pits[c] = (temp.role(c), w["이름"])
    return bats, pits

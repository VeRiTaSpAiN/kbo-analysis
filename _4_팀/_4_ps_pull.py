"""포스트시즌 선발 교체 3칸 · 불펜(마무리 · 무작위 순서 · 피로 없음) 시험(2026-11-04 사용자, 5번 23부).

사용자: "정규시즌에는 선발이 2실점을 해도 교체 생각이 없는데, 포스트시즌은 2실점부터 움직이고 새 이닝 첫 타자에게 출루를 허용하면
강판 확률이 급격히 오른다." → 정규시즌 교체표(투구 수 × 경기 실점 × 이닝 실점 × 이닝 끝)는 그대로 두고, 포스트시즌 선발에만
지금의 '위기 ×1.89 · 그 외 ×0.94'(정규시즌 실측) 대신 세 칸의 승산 배율을 곱함:
  (가) 2실점 이상 · 이닝 중   (나) 2회 이후 새 이닝 첫 타자 출루(무사 · 주자 있음, 또는 홈런)   (다) 그 외
배율 = 다른 시즌 포스트시즌 선발 타석에서 칸마다 '예측 교체 수 = 실제'(`_4_ps_sched.pull_odds` 와 같은 방식).
`use(배율)` 안에서만 `_4_ps_sched.PSSim` 의 교체 판단을 바꿈 — 밖에서는 예전 그대로(이 모듈은 다른 노트북 계산에 안 들어감).
11-04 클라우드 타석 시험(지금 규칙 대비 로그우도, 다른 두 해로 잰 배율): 2024 +5.2 · 2025 −12.5 · 2026 +0.6 — 2025 는 패턴 없음.
"""
import contextlib

import numpy as np
import pandas as pd

import _4_ps_sched as SC
import _4_season_sim as SS

CELLS = ("가", "나", "다")
CELL_NAMES = {"가": "2실점 이상 · 이닝 중", "나": "새 이닝 첫 타자 출루", "다": "그 외"}


def cell_of(inn, s0, s1, runs, gr, ie):
    """교체 판단 칸 — inn 이닝, s0 · s1 타석 앞뒤 상태(주자 비트 + 8 × 아웃, 24 = 3아웃), runs 이 타석 득점, gr 그 투수 경기 실점(타석 뒤), ie 이닝 끝."""
    lead = inn > 1 and s0 == 0
    reach = lead and ((s1 != SS.OVER and s1 % 8 > 0 and s1 // 8 == 0) or runs > 0)
    if reach:
        return "나"
    return "가" if (gr >= 2 and not ie) else "다"


def fit(SEA_list, pa_post_list):
    """다른 시즌 포스트시즌 선발 타석 → {칸: 배율}, 칸별 표(타석 · 실제 교체 · 정규시즌 표 예측)."""
    from scipy.optimize import brentq
    lo, y, cell = [], [], []
    for SEA, pp in zip(SEA_list, pa_post_list):
        pp = SS.mat_pitch(pp[pp.game_id.map(SC.is_ps)])      # 11-30 — 제외 줄(경기째 · 등판전부 · 투구수만)은 강판 재료에서 뺌
        x = pp[pp.교체.notna() & pp.pitcher_role.eq("선발")]
        for r in x.itertuples():
            rr = r.runs if r.runs == r.runs else 0
            gr = int(r.경기실점 + rr); ir = int(min(r.이닝실점 + rr, 4))
            v = SS.pull_v(SEA.pull, "선발", r.시작투구 + r.끝투수투구 + r.도중투구, gr, ir, int(r.이닝끝))[0]      # 11-26 — 엔진과 같은 표 읽기
            v = min(max(v, 1e-4), 1 - 1e-4)
            lo.append(np.log(v / (1 - v))); y.append(int(r.교체))
            s1 = int(r.s1) if r.s1 == r.s1 else SS.OVER
            cell.append(cell_of(int(r.inning), int(r.s0), s1, rr, gr, bool(r.이닝끝)))
    lo, y, cell = np.array(lo), np.array(y), np.array(cell)
    out, tab = {}, []
    for c in CELLS:
        m = cell == c
        f = lambda lc: (1 / (1 + np.exp(-(lo[m] + lc)))).sum() - y[m].sum()
        out[c] = float(np.exp(brentq(f, -8, 8))) if m.any() and 0 < y[m].sum() < m.sum() else 1.0
        tab.append({"칸": f"({c}) {CELL_NAMES[c]}", "타석": int(m.sum()), "실제 교체": int(y[m].sum()),
                    "정규시즌 표 예측": round(float((1 / (1 + np.exp(-lo[m]))).sum()), 1), "배율": round(out[c], 2)})
    return out, pd.DataFrame(tab)


# ============================================================ 불펜 규칙(11-04 사용자) — 마무리 · 무작위 순서 · 피로 없음
# 사용자: 불펜 순서는 모름 → 경기마다 무작위(손만 다음 타자 기준 실측 확률 — `_next_pitcher` 그대로). 구원 피로 없음(못 나올 투수는 사용자가 말함).
#   마무리(팀마다): 7회까지 안 나옴 · 8회 위기(동점 ~ 3점 앞섬 + 득점권 주자)면 바로 · 9회 이후 이닝 시작 때 동점 ~ 3점 앞섬이면 무조건,
#   4점 앞섬 · 1점 뒤짐은 팀별 정규시즌 실측 비율. 9회 이후 이닝 중 교체가 나올 때 동점 ~ 3점 앞섬이면 마무리.
def _score_diff(pa):
    """타석 전 수비 팀 기준 점수 차(수비 − 공격)."""
    x = pa.sort_values(["game_id", "pa_no"])
    r = x.runs.fillna(0)
    br = r.groupby([x.game_id, x.bat_team]).cumsum() - r
    hb = x.is_home_bat.astype(bool)
    h = br.where(hb).groupby(x.game_id).ffill().fillna(0)
    a = br.where(~hb).groupby(x.game_id).ffill().fillna(0)
    return x.assign(_diff=np.where(x.field_team == x.home_team, h - a, a - h))


def closers(pa_reg, season, fix=None):
    """그 시즌 정규시즌 8월 이후 9회 이후 세이브 상황(1 ~ 3점 앞섬) 등판 최다 = 팀 마무리 {팀: 코드}. fix = {팀: 이름 또는 None}(사용자가 고침)."""
    x = _score_diff(pa_reg[(pa_reg.season.astype(str) == str(season))])
    e = x.drop_duplicates(["game_id", "field_team", "pitcher_code"])
    e = e[(e.pitcher_role != "선발") & (e.inning >= 9) & e._diff.between(1, 3) & (e.game_date.astype(str).str[5:] >= "08-01")]
    c = e.groupby(["field_team", "pitcher_code"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    out = {t: int(g.pitcher_code.iloc[0]) for t, g in c.groupby("field_team")}
    for t, nm in (fix or {}).items():
        if nm is None:
            out.pop(t, None); continue
        y = pa_reg[(pa_reg.season.astype(str) == str(season)) & (pa_reg.field_team == t) & (pa_reg.pitcher_name == nm)]
        if len(y):
            out[t] = int(y.pitcher_code.mode().iloc[0])
    return out


def closer_rates(pa_reg, seasons):
    """팀별 — 9회 시작 때 4점 앞섬 · 1점 뒤짐이면 마무리가 9회에 던진 비율(시즌마다 그 시즌 9회 세이브 상황 등판 최다 = 마무리), 시즌 합."""
    rows = []
    for sn in seasons:
        x = _score_diff(pa_reg[pa_reg.season.astype(str) == str(sn)])
        e = x.drop_duplicates(["game_id", "field_team", "pitcher_code"])
        e = e[(e.pitcher_role != "선발") & (e.inning >= 9) & e._diff.between(1, 3)]
        top = e.groupby(["field_team", "pitcher_code"]).size().rename("n").reset_index().sort_values("n", ascending=False)
        cl = {t: g.pitcher_code.iloc[0] for t, g in top.groupby("field_team")}
        f = x[x.inning == 9].groupby(["game_id", "field_team"]).head(1)[["game_id", "field_team", "_diff"]]
        u = x[(x.inning == 9) & (x.pitcher_code == x.field_team.map(cl))].groupby(["game_id", "field_team"]).size()
        f["used"] = [((g, t) in u.index) for g, t in zip(f.game_id, f.field_team)]
        rows.append(f)
    f = pd.concat(rows)
    out = {}
    for t, g in f.groupby("field_team"):
        out[t] = {d: float(g[g._diff == d].used.mean()) if (g._diff == d).any() else 0.0 for d in (4, -1)}
    return out


# ============================================================ 불펜 묶음(11-04 사용자) — 순서 없이 '나올 확률' 비율로 나눠 맡음
# 사용자: "마무리 제외 불펜 a · b · c 가 나올 확률이 60 · 40 · 10 % 면 불펜 몫을 6 : 4 : 1 로" — 등판 순서와는 관계없음.
# 나올 확률 = 정규시즌 9월 이후 구원 등판 수의 팀(후보) 안 비율 → logit p = A + B · log(비율) + C · 선발 자원(2024 ~ 26 포스트시즌 84팀-경기로 맞춤,
#   한 시즌 빼고 맞춘 로그우도: 균등 대비 +27.4 ± 14.2 — 접전 등판 +14.5 · 시즌 구원 등판 +9.1 · 이번 포스트시즌 이전 등판을 섞어도 +0.3).
# 다음 타자 손: 포스트시즌 구원 타석 좌투 비율 = 좌타 상대 31.1 % · 우타 상대 19.6 %(정규시즌 22.2 · 17.1) → 좌투 가중치 승산비 OR 을 반씩 나눠 곱함.
P_A, P_B, P_C = "공개본에서 뺌", "공개본에서 뺌", "공개본에서 뺌"
HAND_OR = (0.311 / 0.689) / (0.196 / 0.804)


def sept_relief(pa_reg, season):
    """{(팀, 코드): 그 시즌 정규시즌 9월 이후 구원 등판 수}."""
    x = pa_reg[(pa_reg.season.astype(str) == str(season)) & (pa_reg.game_date.astype(str).str[5:] >= "09-01")]
    x = x.drop_duplicates(["game_id", "field_team", "pitcher_code"])
    x = x[x.pitcher_role != "선발"]
    return {(t, int(c)): int(n) for (t, c), n in x.groupby(["field_team", "pitcher_code"]).size().items()}


def lefties(pa_reg):
    t = pa_reg.dropna(subset=["throws"]).groupby("pitcher_code").throws.agg(lambda s: s.mode().iloc[0])
    return {int(c): str(v).startswith("L") or str(v).startswith("좌") for c, v in t.items()}


def bullpen_weights(team, cands, sept, pool, avail, lefty):
    """후보(마무리 · 선발 뺀 엔트리 투수) → (코드 목록, 나올 확률 p, 좌투 여부). 선발 자원은 p × 그날 나올 수 있는 확률(선발 피로), 구원은 피로 없음."""
    c = [int(x) for x in cands]
    v = np.array([sept.get((team, x), 0) + 0.5 for x in c], float)
    sh = v / v.sum()
    sp = np.array([x in pool for x in c], float)
    p = 1 / (1 + np.exp(-(P_A + P_B * np.log(sh) + P_C * sp)))
    p = p * np.array([avail.get(x, 1.0) if x in pool else 1.0 for x in c])
    return c, p, np.array([lefty.get(x, False) for x in c])


@contextlib.contextmanager
def use(mult=None, pen=None):
    """with use(선발배율, 불펜규칙): — 그 안에서 굴린 포스트시즌 시뮬레이션만 바꿈(밖은 예전 그대로).
    mult = {'가','나','다': 배율} 또는 None(선발 교체 = 지금 위기 배율).
    pen = {'closer': {팀: 코드}, 'rate': {팀: {4: p, -1: p}}, 'bull': {팀: (코드 목록, p, 좌투)}} 또는 None(불펜 = 지금 규칙).
    'bull' 이 있으면 선발 · 마무리가 아닌 불펜은 '불펜 묶음' 한 명(가짜 코드 −1 · −2 …)이 맡음 — 타석 결과 확률 = 후보들 확률을
    p × (다음 타자 손 보정) 비율로 섞은 것, 투구 수 = 그 비율로 뽑은 후보 것. 묶음은 교체되지 않고 마무리 규칙으로만 바뀜.
    부르는 쪽은 `SC.play(..., avail=모두 1.0)`(구원 피로 없음 — 선발 자원 피로는 p 에 들어 있음)."""
    if mult is None and pen is None:
        yield
        return
    P = SC.PSSim
    old_t, old_p, old_h, old_n = P._trans, P._pull_t, P._half, P._next_pitcher
    cl = (pen or {}).get("closer", {})
    rate = (pen or {}).get("rate", {})
    bull = (pen or {}).get("bull") or {}
    COMP = {}                                      # 가짜 코드 → (팀, 코드 목록, p, 좌투)
    for j, (t, v) in enumerate(sorted(bull.items())):
        COMP[-(j + 1)] = (t, list(v[0]), np.asarray(v[1], float), np.asarray(v[2], bool))
    comp_of = {v[0]: k for k, v in COMP.items()}
    old_c, old_pc = P._cum, P._pitches
    kL, kR = np.sqrt(HAND_OR), 1 / np.sqrt(HAND_OR)

    def _cum(self, b, p, home_bat):
        if p not in COMP:
            return old_c(self, b, p, home_bat)
        key = (b, p, home_bat)
        c = self.cache.get(key)
        if c is None:
            t, mem, w, left = COMP[p]
            bh = self.hb.get(b, "R")
            if bh == "S":
                bh = SS.side_fixed(getattr(self, "V", None), b) or "S"      # 11-27 사용자 — 선 쪽 고정 기간이면 고정된 쪽
            m = np.where(left, kL if bh == "L" else (kR if bh == "R" else (SS.SWITCH_L * kL + (1 - SS.SWITCH_L) * kR if bh == "S" else 1.0)), 1.0)   # 11-26 사용자 — 스위치히터: 좌타용 · 우타용 무게를 0.72 : 0.28 로
            ww = w * m; ww = ww / ww.sum()
            pmf = 0
            for q, wq in zip(mem, ww):
                cq = np.asarray(old_c(self, b, q, home_bat), float)
                pmf = pmf + wq * np.diff(np.r_[0.0, cq])
            c = np.cumsum(pmf); c[-1] = 1.0
            c = c.tolist(); self.cache[key] = c
        return c

    def _pitches(self, p):
        if p not in COMP:
            return old_pc(self, p)
        t, mem, w, left = COMP[p]
        q = mem[int(np.searchsorted(np.cumsum(w / w.sum()), self.rng.random()))] if len(mem) else p
        return old_pc(self, q)

    def _diff(self):                       # 수비 팀 기준(수비 − 공격), 이 반 이닝 득점까지
        o = "home" if self._k == "away" else "away"
        return self._sc[o] - (self._sc[self._k] + self._hr)

    def _trans(self, *a, **kw):
        self._s0 = a[1]
        out = old_t(self, *a, **kw)
        self._r1 = out[0][1]
        self._hr = getattr(self, "_hr", 0) + out[0][1]
        return out

    def _half(self, k, sb, sd, ds, sp, bmat, pit, mode, need):
        if self._hc == 0:
            self._sc = {"away": 0, "home": 0}
        self._k, self._hr, self._sd, self._ds = k, 0, sd, ds
        if pen is not None and mode == "bullpen":
            c = cl.get(sd.team); inn = self._hc // 2 + 1
            if c is not None and inn >= 9 and ds["p"] != c and c not in ds["used"] and c in sd.pen:
                d = _diff(self); rt = rate.get(sd.team, {})
                if 0 <= d <= 3 or (d in (4, -1) and self.rng.random() < rt.get(d, 0.0)):
                    ds.update(p=c, role="구원", pc=0, gr=0, bf=0); ds["used"].add(c)
        r = old_h(self, k, sb, sd, ds, sp, bmat, pit, mode, need)
        self._sc[k] += r
        return r

    def _pull_t(self, team, role, pc, gr, ir, ie, p=None):      # 11-17 — 엔진이 투수 코드를 넘김(PULL_P). 포스트시즌 옛 엔진은 투수별 강판을 안 씀(받기만)
        if self._ds["p"] in COMP:
            out = False
        elif mult is not None and role == "선발":
            c_ = mult[cell_of(self._inn, getattr(self, "_s0", -1), self._ns, getattr(self, "_r1", 0), gr, ie)]
            saved = self.crisis, self.pull_c
            self.crisis, self.pull_c = None, {**(saved[1] or {}), "선발": c_}
            try:
                out = old_p(self, team, role, pc, gr, ir, ie)
            finally:
                self.crisis, self.pull_c = saved
        else:
            out = old_p(self, team, role, pc, gr, ir, ie)
        if pen is not None and not ie:
            c = cl.get(team); ds = self._ds
            if c is not None and ds["p"] != c and c not in ds["used"] and c in self._sd.pen:
                d = _diff(self); ns = self._ns
                risp = ns != SS.OVER and bool((ns % 8) & 6)
                if (self._inn == 8 and 0 <= d <= 3 and risp) or ((out or ds["p"] in COMP) and self._inn >= 9 and 0 <= d <= 3):
                    self._force = c
                    return True
        return out

    def _next_pitcher(self, side, used, nb):
        f = getattr(self, "_force", None)
        if f is not None:
            self._force = None
            if f not in used:
                return f
        if side.team in comp_of:                               # 불펜 묶음(순서 없음)
            return comp_of[side.team]
        c = cl.get(side.team) if pen is not None else None
        if c is None:
            return old_n(self, side, used, nb)
        keep = side.pen
        side.pen = [p for p in keep if p != c]                  # 마무리는 규칙으로만 — 무작위로는 안 뽑음
        try:
            r = old_n(self, side, used, nb)
        finally:
            side.pen = keep
        return r if r is not None else (c if c not in used else None)

    P._trans, P._pull_t, P._half, P._next_pitcher = _trans, _pull_t, _half, _next_pitcher
    if COMP:
        P._cum, P._pitches = _cum, _pitches
    try:
        yield
    finally:
        P._trans, P._pull_t, P._half, P._next_pitcher = old_t, old_p, old_h, old_n
        P._cum, P._pitches = old_c, old_pc


# ============================================================ 엔진 반영(11-04 사용자 — 23부 결과로 6번 · 5번 12부에 같이)
# 사용자 11-04: 포스트시즌 마무리는 늘 나올 수 있다고 봄(2연투 뒤 하루 쉬는 게 당연, 단기전). 점수 차가 커서 안 나오는 경우만 비율로 →
#   4점 앞섬 · 1점 뒤짐 = 정규시즌에서 마무리가 쉰 날(전날 등판 없음)의 팀별 비율(그 시즌까지 합).
def closer_rates_rested(pa_reg, seasons):
    """팀별 — 마무리가 전날 안 던진 날, 9회 시작 4점 앞섬 · 1점 뒤짐이면 마무리가 9회에 던진 비율 {팀: {4: p, -1: p}}."""
    rows = []
    for sn in seasons:
        x = _score_diff(pa_reg[pa_reg.season.astype(str) == str(sn)])
        e = x.drop_duplicates(["game_id", "field_team", "pitcher_code"])
        e = e[(e.pitcher_role != "선발") & (e.inning >= 9) & e._diff.between(1, 3)]
        top = e.groupby(["field_team", "pitcher_code"]).size().rename("n").reset_index().sort_values("n", ascending=False)
        cl = {t: g.pitcher_code.iloc[0] for t, g in top.groupby("field_team")}
        days = {}
        for t, c in cl.items():
            days[t] = set(pd.to_datetime(x[(x.field_team == t) & (x.pitcher_code == c)].game_date.unique()))
        f = x[x.inning == 9].groupby(["game_id", "field_team"]).head(1)[["game_id", "field_team", "game_date", "_diff"]].copy()
        u = x[(x.inning == 9) & (x.pitcher_code == x.field_team.map(cl))].groupby(["game_id", "field_team"]).size()
        f["used"] = [((g, t) in u.index) for g, t in zip(f.game_id, f.field_team)]
        d0 = pd.to_datetime(f.game_date)
        f["rest"] = [(d - pd.Timedelta(days=1)) not in days.get(t, set()) for d, t in zip(d0, f.field_team)]
        rows.append(f[f.rest])
    f = pd.concat(rows)
    return {t: {d: (float(g[g._diff == d].used.mean()) if (g._diff == d).any() else 0.0) for d in (4, -1)} for t, g in f.groupby("field_team")}


class Rules:
    """포스트시즌 운용 규칙 한 시즌(11-04) — 5번 12부 · 6번 0부 · 복기가 같은 객체를 씀(규칙이 같아야 함).
    mult = 선발 교체 3칸 배율(`fit` — 그 시즌 전 다른 포스트시즌), 마무리 = `closers`(closer_fix = {팀: 이름 또는 None} 사용자 고침),
    rate = 마무리 4점 앞섬 · 1점 뒤짐 비율(`closer_rates_rested`), 불펜 묶음 = 9월 이후 구원 등판 비율(`bullpen_weights`)."""
    VER = "11-04 v2"                                   # v2(22시) — 불펜 이닝 단위(타석 단위 묶음 → 한 명씩 비율로 뽑아 이닝을 맡김)

    def __init__(self, pa_reg, season, mult=None, closer_fix=None, pen=True):
        self.season = str(season)
        self.pen = bool(pen)                       # False = 불펜 · 마무리는 지금 규칙(선발 교체 3칸만 — 5번 23부 시험용)
        self.mult = dict(mult) if mult else None
        self.closer = closers(pa_reg, season, closer_fix)
        prior = sorted(s for s in pa_reg.season.astype(str).unique() if s <= self.season)
        self.rate = closer_rates_rested(pa_reg, prior)
        self.sept = sept_relief(pa_reg, season)
        self.left = lefties(pa_reg)
        x = pa_reg[(pa_reg.season.astype(str) == self.season) & pa_reg.pitcher_role.eq("선발")].drop_duplicates(["game_id", "pitcher_code"])
        self.pool = set(int(c) for c, n in x.groupby("pitcher_code").size().items() if n >= 5)

    def key(self):
        return (self.VER, self.season, self.pen, sorted((self.mult or {}).items()), sorted(self.closer.items()),
                sorted((t, sorted(v.items())) for t, v in self.rate.items()), sorted(self.sept.items()), P_A, P_B, P_C, HAND_OR)

    def game(self, pens, avail):
        """pens = {팀: 불펜 후보(선발 뺀 엔트리, 마무리 · 선발 자원 포함)} → 시뮬레이터에 줄 dict."""
        if not self.pen:
            return {"mult": self.mult, "closer": {}, "rate": {}, "bull": {}}
        bull = {t: bullpen_weights(t, [q for q in pens[t] if q != self.closer.get(t)], self.sept, self.pool, avail, self.left)
                for t in pens}
        return {"mult": self.mult, "closer": self.closer, "rate": self.rate, "bull": bull}


class RuleSim(SC.PSSim):
    """`SC.PSSim` + `Rules.game` 규칙(11-04).
    불펜(11-04 22시 사용자 — 이닝 단위): 순서 없음. 불펜이 마운드에 오를 때(선발 · 마무리 강판 뒤, 그리고 불펜이 던지던 다음 이닝 시작)마다
    후보 중 한 명을 '나올 확률' 비율(× 그때 타자 손에 따른 좌투 보정)로 뽑아 맡김(같은 투수가 또 뽑힐 수 있음 — 비율 그대로).
    사용자 예: 이승현 · 원태인 · 이승민 1이닝을 100번씩 굴린 결과를 10 · 110 · 80 번으로 다시 세는 것과 같음. 이닝 중 교체는 엔진 구원 교체표
    (실점하면 교체 확률이 오름 — 포스트시즌 실측 약 2배) → 다시 비율로 뽑음."""
    def set_rules(self, rg):
        self.rg = rg
        self._mult, self._cl, self._rate = rg.get("mult"), rg.get("closer") or {}, rg.get("rate") or {}
        self._bull = {t: (list(v[0]), np.asarray(v[1], float), np.asarray(v[2], bool)) for t, v in (rg.get("bull") or {}).items()
                      if len(v[0]) and float(np.sum(v[1])) > 0}
        self._bset = {t: set(v[0]) for t, v in self._bull.items()}
        self._kL, self._kR = np.sqrt(HAND_OR), 1 / np.sqrt(HAND_OR)
        return self

    def _draw(self, team, batter):
        codes, w, left = self._bull[team]
        bh = self.hb.get(batter, "R")
        if bh == "S":
            bh = SS.side_fixed(getattr(self, "V", None), batter) or "S"      # 11-27 사용자 — 선 쪽 고정 기간이면 고정된 쪽
        m = np.where(left, self._kL if bh == "L" else (self._kR if bh == "R" else (SS.SWITCH_L * self._kL + (1 - SS.SWITCH_L) * self._kR if bh == "S" else 1.0)), 1.0)   # 11-26 — 스위치히터 0.72 : 0.28
        cw = np.cumsum(w * m)
        return codes[min(int(np.searchsorted(cw / cw[-1], self.rng.random())), len(codes) - 1)]

    def _diff(self):
        o = "home" if self._k == "away" else "away"
        return self._sc[o] - (self._sc[self._k] + self._hr)

    def _trans(self, *a, **kw):
        self._s0 = a[1]
        out = super()._trans(*a, **kw)
        self._r1 = out[0][1]
        self._hr = getattr(self, "_hr", 0) + out[0][1]
        return out

    def _half(self, k, sb, sd, ds, sp, bmat, pit, mode, need):
        if self._hc == 0:
            self._sc = {"away": 0, "home": 0}
        self._k, self._hr, self._sd, self._ds = k, 0, sd, ds
        if mode == "bullpen":
            t = sd.team
            if t in self._bull and ds["p"] in self._bset[t]:             # 불펜이 던지던 다음 이닝 — 다시 비율로 뽑음(1이닝 단위)
                q = self._draw(t, sb.lineup[sp["pos"]])
                if q != ds["p"]:
                    ds.update(p=q, role="구원", pc=0, gr=0, bf=0); ds["used"].add(q)
            c = self._cl.get(t); inn = self._hc // 2 + 1
            if c is not None and inn >= 9 and ds["p"] != c and c not in ds["used"] and c in sd.pen:
                d = self._diff(); rt = self._rate.get(t, {})
                if 0 <= d <= 3 or (d in (4, -1) and self.rng.random() < rt.get(d, 0.0)):
                    ds.update(p=c, role="구원", pc=0, gr=0, bf=0); ds["used"].add(c)
        r = super()._half(k, sb, sd, ds, sp, bmat, pit, mode, need)
        self._sc[k] += r
        return r

    def _pull_t(self, team, role, pc, gr, ir, ie, p=None):      # 11-17 — 엔진이 투수 코드를 넘김(PULL_P). 포스트시즌 옛 엔진은 투수별 강판을 안 씀(받기만)
        ds = self._ds
        if self._mult is not None and role == "선발":
            c_ = self._mult[cell_of(self._inn, getattr(self, "_s0", -1), self._ns, getattr(self, "_r1", 0), gr, ie)]
            saved = self.crisis, self.pull_c
            self.crisis, self.pull_c = None, {**(saved[1] or {}), "선발": c_}
            try:
                out = super()._pull_t(team, role, pc, gr, ir, ie)
            finally:
                self.crisis, self.pull_c = saved
        else:
            out = super()._pull_t(team, role, pc, gr, ir, ie)
        if not ie:
            c = self._cl.get(team)
            if c is not None and ds["p"] != c and c not in ds["used"] and c in self._sd.pen:
                d = self._diff(); ns = self._ns
                risp = ns != SS.OVER and bool((ns % 8) & 6)
                inbp = ds["p"] in self._bset.get(team, ())
                if (self._inn == 8 and 0 <= d <= 3 and risp) or ((out or inbp) and self._inn >= 9 and 0 <= d <= 3):
                    self._force = c
                    return True
        return out

    def _next_pitcher(self, side, used, nb):
        f = getattr(self, "_force", None)
        if f is not None:
            self._force = None
            if f not in used:
                return f
        if side.team in self._bull:
            return self._draw(side.team, nb)
        c = self._cl.get(side.team)
        if c is None:
            return super()._next_pitcher(side, used, nb)
        keep = side.pen
        side.pen = [p for p in keep if p != c]
        try:
            r = super()._next_pitcher(side, used, nb)
        finally:
            side.pen = keep
        return r if r is not None else (c if c not in used else None)

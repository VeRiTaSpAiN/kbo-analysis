"""
정규시즌 불펜 고르기 — 확률 방식 (2026-10-18 사용자: "확률 방식으로 고쳐야지", 좌타 → 좌투 · 우타 → 우투 경향)
=====================================================================================================
예전(`_4_season_sim.Sim._next_pitcher`): 남은 불펜 중 '전년도 + 올해 구원 등판 수' 1위를 항상(같은 손 우선) — 상위 4명이 모델 구원 등판의
54.6 %(실제 27.3 %), 그 팀 구원 기록 0 인 투수(새로 온 · 복귀)는 후보에서 빠짐(3번 10-18 결과).

여기서는 구원 교체 순간마다 **그 경기 1군 명단 중 아직 안 던진 투수**에서 확률로 뽑습니다. 확률은 조건부 로짓(McFadden):
    P(p) ∝ exp(β · x_p)
  x_p = ① log(최근 20경기 그 팀 구원 등판 수 + 0.5)  ② 최근 20경기 선발 등판 있음(선발 투수)
        ②' 선발 등판 뒤 4일 이내(로테이션 선발이 그 사이 구원으로 나오는 일은 드묾)
        ③ 좌투 × (이닝 시작 / 중간) × 다음 3타자 중 좌타 수(0 ~ 3)  — 8칸, 우투가 기준(사용자 10-18: 다음 3타자)
        ④ 연투 피로 — 그저께만 · 어제 25구 미만 · 어제 25구 이상 · 이틀 연속(기준 = 이틀 쉼)
        ⑤ (접전 판만) 7회 이후 수비 팀 0 ~ 3점 리드(동점 포함)일 때 log g_p, 아닐 때 log(1 − g_p)
           g_p = 그 투수 구원 등판 중 그런 상황 몫(올해 전날까지 + 전년도, 리그 몫 쪽으로 k 수축(공개본에서 뺌))
  계수는 그 시즌 기록을 쓰지 않고 앞 두 시즌으로 맞춤(3번 2026 → 2024 · 25, 7번 2027 → 2025 · 26). 2026 은 채점용.
교체 시점(언제 내리나)은 예전 그대로(`_pull` · `_pull_t`). 포스트시즌(5 · 6번)은 안 씀 — 정규시즌 코드와 분리(사용자 원칙).

통계적으로 짚을 점
  - 좌우 · 피로 · 사용 비율을 따로 잰 비율을 곱하면 겹치는 몫(필승조는 연투도 잦음 등)이 두 번 들어감 → 한 모형에서 함께 맞춤.
  - 실제 기록의 다음 타자는 투수 교체 뒤 대타로 바뀐 것일 수 있음(상대가 투수 손을 보고 고름) → 다음 3타자는 **교체 전 그 타순 자리에 있던 타자**로.
  - 스위치 타자는 `SS.hands` 와 같이 더 자주 선 쪽으로 봄(시뮬과 같은 기준).
"""

import os
import math
import collections
import pickle
import hashlib

import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_season_run as RS
import _4_live as LV          # 12-01 — ① 경기 전날 굴림의 예상 라인업(`LV.predict_lineup`) — 맨 위에서 import(C:\\KBO\\CLAUDE.md 규칙 10)
import _4_ver as VER          # 10-24 — 저장 키 판 번호(모듈 파일 전체 대신)

ALPHA = "공개본에서 뺌"
N_RECENT = 20
K_CL = "공개본에서 뺌"
FAT = ["이틀 쉼", "그저께만", "어제 25구 미만", "어제 25구 이상", "이틀 연속"]
NAMES_A = (["log(최근20 구원+0.5)", "최근20 선발 있음", "선발 후 4일 이내"] +
           [f"좌투 × {w} × 다음3 좌타 {n}" for w in ("이닝 시작", "이닝 중간") for n in range(4)] +
           [f"피로 {f}" for f in FAT[1:]])
NAMES_B = NAMES_A + ["접전 × log g", "접전 아님 × log(1−g)"]
# 11-17 사용자 — 불펜 역할 묶음(추격조 · 패전조 · 필승조 · 마무리). 설정 PEN_SITU = "역할7" 이면 ⑤ 접전 한 칸 대신 등판 상황 일곱 칸 —
#   그 상황이면 log(그 투수 구원 등판 중 그 상황 몫) · log(그 상황 등판 수 + 0.5), 칸마다 계수 따로. 몫 · 수 = 올해 전날까지 + 전년도, 몫은 리그 쪽으로 K_C7 수축.
#   엔진 모형(조건부 로짓, 그 경기 1군 명단 후보 · 2024 · 25 로 맞추고 2026 채점): 접전(B) 대비 몫만 +365 ± 68(K_C7 후보별 시험 — 값은 공개본에서 뺌) →
#   몫 + 등판 수 +414 ± 74(세이브 상황 등판 수 계수 1.70 — 마무리가 뚜렷). 몫만 판의 1순위 적중 27.8 → 31.6 %, 팀마다 SSG +82 … 두산 −3 ± 19.
#   시뮬(2026 60경기 × 400): 9회 세이브 상황 교체에서 '그날까지 세이브 상황 등판 최다 투수'가 나온 몫 지금 20 % → 50 %(실제 44 %),
#   크게 질 때 그 투수 몫 8.8 → 6.1 %(실제 2.9 %), 홀드 23.6 → 14.7 %(실제 15.0 %).
#   11-17 클라우드 시험(2022 ~ 26 구원 등판, 그날 전 기록으로 누가 나올지 맞힌 로그우도, 2023 ~ 26 등판 22,282번): 지금(접전 하나) 대비
#   일곱 칸 +836 ± 95(시즌마다 +172 ~ +242, 10개 팀 모두 + — SSG +140 · NC +120 … 두산 +44 · 한화 +41) · 넷(세이브 · 홀드 · 동점·근소 열세 · 크게 짐) +575 ± 96.
#   세이브 상황은 그 팀 1위 투수가 69 %, 필승조(세이브 · 홀드 상위 4명) 몫 세이브 90 % · 홀드 70 % · 동점 59 % · 근소 열세 43 % · 크게 이김 41 % · 크게 짐 11 %.
C7 = ("세이브(9회~ 1~3점 리드)", "홀드(7·8회 1~3점 리드)", "동점(7회~)", "근소 열세(7회~ 1~2점)", "크게 짐(4점~)", "크게 이김(4점~)", "그 밖")
K_C7 = "공개본에서 뺌"
NAMES_C = NAMES_A + [f"{c} × log 몫" for c in C7] + [f"{c} × log(등판 수 + 0.5)" for c in C7]
# 11-17 사용자 — 3연투(설정 PEN_3DAY = "팀"): 그 팀 전 시즌 3연투(3일 연속 등판)가 144경기 기준 PEN3_MAX 번 이하면 3연투 후보를 빼고,
#   그보다 많으면 '이틀 연속' 후보의 무게에 그 팀 3연투 승산 ÷ 리그 승산(전 시즌, 기회 K3 만큼 리그 쪽으로)을 곱함.
#   11-17 2022 ~ 26: 이틀 연속 던진 투수가 사흘째(팀 경기 있음) 또 던진 비율 리그 11.5 %(LG 5.8 % ~ 롯데 20.3 %), 팀 · 시즌 3연투 0 ~ 25번 —
#   2번 이하 = 2025 LG 0 · 삼성 2, 2026 LG 2 · 삼성 1 · 한화 1.
PEN3_MAX, K3 = 2, "공개본에서 뺌"


def cls7(inn, lead):
    """구원 등판 상황 칸(C7 번호) — inn = 등판 이닝, lead = 등판 때 수비 팀 리드."""
    if inn >= 9 and 1 <= lead <= 3:
        return 0
    if inn >= 7 and 1 <= lead <= 3:
        return 1
    if inn >= 7 and lead == 0:
        return 2
    if inn >= 7 and -2 <= lead <= -1:
        return 3
    if lead <= -4:
        return 4
    if lead >= 4:
        return 5
    return 6


# ============================================================ 1. 재료 — 등판표 · 팀 경기 순서 · 피로 · 접전 몫
class Base:
    """PA(타석표, 여러 시즌) → 투수 등판 · 팀 경기 순서 · 날짜별 투구 · 접전 등판 기록."""

    def __init__(self, pa, switch=None):
        SS.need_cols(pa, "불펜 고르기 재료(Base)")           # 11-30 — 새 칸이 없는 옛 타석표면 멈춤
        x = pa.sort_values(["game_id", "pa_no"])
        # 11-30 사용자 — 손 표는 '그 시즌 이하' 타석으로(`hands_upto` — 예전엔 타석표 전체라 지난 시즌 계산에 뒤 시즌 타석이 들어갔음). 시즌별로 처음 쓸 때 만듦
        self._hx = x[["season", "batter_code", "stance", "pitcher_code", "throws"]].assign(_y=x.season.astype(str).str[:4].astype(int), _d=x.game_date.astype(str).str[:10])      # 12-01 — _d = 날짜(`hp_of(시즌, 날짜)`)
        self._hup = {}
        # 11-26 — switch = 명단 '양타' 선수. 11-27 사용자 — 시즌별 표 {선수: ((시즌, 손), …)}(`SS.switch_table`)를 받으면 타석의 시즌마다 그 시즌 명단의 손(`hb_of`).
        #   `hb` 는 예전 모양 그대로 둠(타석 기록 최빈값 + 어느 시즌이든 양타였던 선수 "S") — 시즌을 모르는 곳용. 코드 묶음을 받으면 예전처럼 전 시즌 "S".
        self.sw = dict(switch) if isinstance(switch, dict) else None
        self.hb0, self.hp = SS.hands(x)
        self.hb = dict(self.hb0)
        self.hb.update({int(c): "S" for c in ([c for c, v in switch.items() if any(h == "S" for _, h in v)] if isinstance(switch, dict) else (switch or ()))})
        self._hbs = {}
        _lr = x[x.stance.isin(["L", "R"]) & x.batter_code.notna()]
        self.side_g = {(g, int(b)): s for (g, b), s in _lr.groupby(["game_id", "batter_code"]).stance.agg(lambda v: v.mode().iloc[0]).items()}   # 그 경기에서 실제로 선 쪽(지난 자료로 만드는 표용)
        # 11-30 사용자 — 등판 투구 수 = 그 투수가 실제로 던진 공(등판 마지막 줄의 시작투구 + 끝투수투구 + 도중투구 = 기록판). 예전 `투구` 합은 타석 도중에 바뀐 타석의 앞 투수 공이 끝낸 투수에게 붙었음
        a = x.assign(_pc=SS.pc_after(x)).groupby(["game_id", "field_team", "pitcher_code"], sort=False).agg(
            season=("season", "first"), date=("game_date", "first"), role=("pitcher_role", "first"),
            pc=("_pc", "max"), first=("pa_no", "min")).reset_index()
        a["pitcher_code"] = a.pitcher_code.astype(int)
        a["d"] = pd.to_datetime(a.date)
        self.app = a
        g = x.drop_duplicates(["game_id", "field_team"])[["season", "game_id", "game_date", "field_team"]]
        self.order = {(s, t): list(gg.sort_values(["game_date", "game_id"]).game_id) for (s, t), gg in g.groupby(["season", "field_team"])}
        self.gdate = dict(zip(g.game_id, pd.to_datetime(g.game_date)))
        self.byg = {k: v for k, v in a.groupby(["game_id", "field_team"])}
        # 날짜별 투구(투수, 날짜 → 투구 합)
        self.pcd = a.groupby(["pitcher_code", "d"]).pc.sum().to_dict()
        self.starts = {int(p): np.sort(g.d.values) for p, g in a[a.role == "선발"].groupby("pitcher_code")}
        # 구원 등판의 접전 여부(7회 이후 수비 팀 0 ~ 3점 리드)
        # 11-30 사용자 — 배우는 쪽(모형 맞춤 · 상황별 등판 몫 · 리그 평균)은 `엔진제외_범위` 경기째 · 등판전부 등판을 뺌. 흐름(등판표 `app` · 날짜별 투구 · 선발 날짜 · 경기 순서)은 전부 남김
        ev = entries(x)
        _ex = set(zip(*[x.loc[x[SS.EXC_COL].isin(SS._EXC_ROWS), c] for c in ("game_id", "pitcher_code")]))
        _ex = {(g, int(p)) for g, p in _ex}
        self.ev_all = ev
        ev = ev[[(g, int(p)) not in _ex for g, p in zip(ev.game_id, ev.pitcher_code)]] if len(ev) else ev
        self.ev = ev
        r = ev[["pitcher_code", "season", "d", "cl"]].sort_values("d")
        self.cl = {}
        for (p, s), gg in r.groupby(["pitcher_code", "season"]):
            self.cl[(int(p), s)] = (gg.d.values, np.cumsum(gg.cl.values), np.arange(1, len(gg) + 1))
        # 11-26 사용자(미래 자료 ①) — 리그 평균(당김 목표)은 그 날짜 전 구원 등판만으로(`cl_mean` · `c7_mean`). 예전: 타석표 전 시즌 · 전 날짜 평균(`cl_m` · `c7_m`)이라
        #   지난 시즌 · 지난 날짜 계산에 그 뒤 등판이 들어갔음
        _e = ev.sort_values("d", kind="mergesort")
        self._ev_d = _e.d.values
        self._ev_cl = np.cumsum(_e.cl.values.astype(float))
        self._ev_c7 = np.cumsum(np.eye(7)[_e.c7.values.astype(int)], 0) if len(_e) else np.zeros((0, 7))
        # 11-17 역할 일곱 칸(PEN_SITU "역할7") — 투수 · 시즌마다 칸별 누적 등판
        self.c7 = {}
        r7 = ev[["pitcher_code", "season", "d", "c7"]].sort_values("d")
        for (p, s), gg in r7.groupby(["pitcher_code", "season"]):
            self.c7[(int(p), s)] = (gg.d.values, np.cumsum(np.eye(7)[gg.c7.values.astype(int)], 0))
        self._3 = {}

    def hands_upto(self, season):
        """그 시즌 이하 타석 기록으로 만든 손 표 (타자 손, 투수 손) — 11-30 사용자(뒤 시즌 타석을 안 봄). 시즌 = '2026' · '2026P' 모두 앞 네 글자."""
        s = int(str(season)[:4])
        memo = self.__dict__.setdefault("_hup", {})
        if s not in memo:
            memo[s] = SS.hands(self._hx[self._hx["_y"] <= s])
        return memo[s]

    def hp_of(self, season, date=None):
        """그 시즌 이하 타석 기록의 투수 손 표(11-30). 12-01 사용자 — date 를 주면 **그 날짜 전** 타석만의 최빈값(그 시즌의 뒤 날짜 타석을 안 봄).
        그 날짜 전 타석이 없는 투수는 그 시즌 이하 표의 값 그대로(던지는 손은 명단 발표로 그때도 아는 정보 — 이 재료에는 명단 글자가 없어 표의 값으로 대신)."""
        if date is None:
            return self.hands_upto(season)[1]
        s, d = int(str(season)[:4]), str(date)[:10]
        memo = self.__dict__.setdefault("_hpd", {})
        if (s, d) not in memo:
            src = self.__dict__.setdefault("_hsrc", {})
            if s not in src:
                x = self._hx[self._hx["_y"] <= s]
                t = pd.DataFrame({"code": x.pitcher_code.to_numpy(), "d": np.where(x["_y"].to_numpy() == s, x["_d"].to_numpy(), ""), "h": x.throws.to_numpy()}).dropna(subset=["code", "h"])
                t["code"] = t.code.astype(int)
                src[s] = {"b": t.iloc[:0].assign(n=0), "p": t.groupby(["code", "d", "h"], sort=True).size().rename("n").reset_index()}
            hp = SS.hands_before(src[s], d)[1]
            for c, h in self.hands_upto(s)[1].items():
                hp.setdefault(c, h)
            if len(memo) >= 400:
                memo.pop(next(iter(memo)))
            memo[(s, d)] = hp
        return memo[(s, d)]

    def hb_of(self, season):
        """그 시즌의 손 표 — 그 시즌 이하 타석 기록 최빈값(11-30)에 그 시즌 명단의 양타 표기를 얹음(11-27 사용자). 시즌별 표가 없으면(예전 방식) `hb` 그대로."""
        sw = self.__dict__.get("sw")
        if sw is None:
            return self.hb
        s = int(str(season)[:4])
        memo = self.__dict__.setdefault("_hbs", {})
        if s not in memo:
            h = dict(self.hands_upto(s)[0])
            h.update(SS.switch_at(sw, s))
            memo[s] = h
        return memo[s]

    def cl_mean(self, d):
        """그 날짜 전(d 미만) 모든 구원 등판의 접전 몫 — 등판이 없으면 0.3(예전 기본값)."""
        i = int(np.searchsorted(self._ev_d, np.datetime64(d), side="left"))
        return float(self._ev_cl[i - 1] / i) if i else 0.3

    def c7_mean(self, d):
        """그 날짜 전(d 미만) 모든 구원 등판의 상황 일곱 칸 몫 — 등판이 없으면 고르게."""
        i = int(np.searchsorted(self._ev_d, np.datetime64(d), side="left"))
        if not i:
            return np.ones(7) / 7
        m = self._ev_c7[i - 1]
        return m / m.sum()

    def g7(self, p, season, d):
        """그 투수 구원 등판의 상황 일곱 칸 (몫, 등판 수) — 올해 d 전날까지 + 전년도, 몫은 리그 몫(d 전 등판 전부 — `c7_mean`) 쪽으로 K_C7 수축."""
        c = np.zeros(7)
        for s, full in ((season, False), (str(int(season) - 1), True)):
            v = self.c7.get((p, s))
            if v is None:
                continue
            if full:
                c = c + v[1][-1]
            else:
                i = int(np.searchsorted(v[0], np.datetime64(d), side="left"))
                if i:
                    c = c + v[1][i - 1]
        return (c + K_C7 * self.c7_mean(d)) / (c.sum() + K_C7), c

    def three_day(self, season):
        """3연투 팀 규칙(PEN_3DAY) — 전 시즌 {팀: (뺌 여부, 이틀 연속 후보 무게 배율)}. 전 시즌 기록이 없으면 빈 dict."""
        season = str(season)
        if season in self._3:
            return self._3[season]
        ps = str(int(season) - 1)
        a = self.app[self.app.season.astype(str) == ps]
        out = {}
        if len(a):
            n3, op, ng = {}, {}, {}
            for t, g in a.groupby("field_team"):
                days = set(g.d.dt.normalize())
                ng[t] = g.game_id.nunique()
                for p, gp in g.groupby("pitcher_code"):
                    S = set(gp.d.dt.normalize()); rel = set(gp[gp.role != "선발"].d.dt.normalize())
                    for x in S:
                        y, z = x + pd.Timedelta(days=1), x + pd.Timedelta(days=2)
                        if y in S and z in days:
                            op[t] = op.get(t, 0) + 1
                            if z in rel:
                                n3[t] = n3.get(t, 0) + 1
            rL = sum(n3.values()) / max(sum(op.values()), 1)
            for t in ng:
                n = n3.get(t, 0); o = op.get(t, 0)
                rt = (n + K3 * rL) / (o + K3)
                mult = (rt / (1 - rt)) / (rL / (1 - rL)) if 0 < rL < 1 else 1.0
                out[t] = (n * 144 / max(ng[t], 1) <= PEN3_MAX, float(mult), n, o)
        self._3[season] = out
        return out

    def g_share(self, p, season, d):
        """그 투수 구원 등판 중 접전 몫 — 올해 d 전날까지 + 전년도, 리그 몫 쪽으로 K_CL 수축."""
        n = c = 0
        for s, full in ((season, False), (str(int(season) - 1), True)):
            v = self.cl.get((p, s))
            if v is None:
                continue
            if full:
                n += v[2][-1]; c += v[1][-1]
            else:
                i = int(np.searchsorted(v[0], np.datetime64(d), side="left"))
                if i:
                    n += v[2][i - 1]; c += v[1][i - 1]
        return (c + K_CL * self.cl_mean(d)) / (n + K_CL)

    def fatigue(self, p, d, same_day_before=0):
        y1 = self.pcd.get((p, d - pd.Timedelta(days=1)), 0) + same_day_before
        y2 = self.pcd.get((p, d - pd.Timedelta(days=2)), 0)
        if y1 and y2:
            return 4
        if y1:
            return 3 if y1 >= 25 else 2
        return 1 if y2 else 0

    def recent(self, season, team, gid=None, date=None):
        """그 팀 그 경기 전 최근 N_RECENT 경기 — {투수: (구원 등판 수, 선발 등판 있음)}. 시즌 초 20경기가 안 되면 전년도 끝 경기로 채움."""
        o = self.order.get((season, team), [])
        if gid is not None and gid in o:
            prev = o[:o.index(gid)]
        else:
            d = pd.Timestamp(date) if date is not None else pd.Timestamp("2100-01-01")
            prev = [g for g in o if self.gdate[g] < d]
        prev = prev[-N_RECENT:]
        if len(prev) < N_RECENT:
            prev = self.order.get((str(int(season) - 1), team), [])[-(N_RECENT - len(prev)):] + prev
        rel, st = {}, set()
        for g in prev:
            y = self.byg.get((g, team))
            if y is None:
                continue
            for p, role in zip(y.pitcher_code, y.role):
                if role == "선발":
                    st.add(int(p))
                else:
                    rel[int(p)] = rel.get(int(p), 0) + 1
        return rel, st

    def info(self, season, team, cands, gid=None, date=None, same_day=None, fatigue=True):
        """경기 하나 — 후보 투수마다 (log 사용, 선발, 피로 칸, g). same_day = {투수: 같은 날 앞 경기 투구}(더블헤더).
        fatigue=False 면 피로를 '이틀 쉼'으로(7번 주간 예상의 둘째 경기부터 — 그날 피로를 모름)."""
        rel, st = self.recent(season, team, gid, date)
        d = pd.Timestamp(self.gdate.get(gid) if gid in self.gdate else date).normalize()
        out = {}
        for p in cands:
            p = int(p)
            sd = self.starts.get(p)
            k = int(np.searchsorted(sd, np.datetime64(d), side="left")) if sd is not None else 0
            rs = float(k > 0 and (d - pd.Timestamp(sd[k - 1])).days <= 4)          # 선발 등판 뒤 4일 안
            out[p] = (np.log(rel.get(p, 0) + ALPHA), float(p in st), self.fatigue(p, d, (same_day or {}).get(p, 0)) if fatigue else 0,
                      self.g_share(p, season, d), rs, self.g7(p, season, d))
        t3 = self.three_day(season).get(team)
        if t3 is not None:
            out["_3"] = t3                                 # 11-17 3연투 팀 규칙(PEN_3DAY — 엔진이 X['pen3'] 일 때만 씀)
        return out


def entries(x):
    """실제 구원 등판(교체 순간)마다 — 이닝 · 이닝 시작 여부 · 수비 팀 리드 · 다음 3타자(교체 전 그 자리 타자) · 접전."""
    x = x.sort_values(["game_id", "pa_no"]).copy()
    x["pitcher_code"] = x.pitcher_code.astype(int); x["batter_code"] = x.batter_code.astype(int)
    rows = []
    for gid, g in x.groupby("game_id", sort=False):
        score = {}
        slot = {}                      # (팀, 타순) → 마지막 타자
        last_p = {}
        prev_half = None
        for r in g.itertuples(index=False):
            hk = (r.inning, r.half)
            start = hk != prev_half
            prev_half = hk
            ft, bt = r.field_team, r.bat_team
            if last_p.get(ft) is not None and r.pitcher_code != last_p[ft] and r.pitcher_role == "구원":
                o = int(r.bat_order) if r.bat_order == r.bat_order else 1
                nxt = []
                for i in range(3):
                    oo = (o - 1 + i) % 9 + 1
                    nxt.append(slot.get((bt, oo), r.batter_code if i == 0 else None))
                lead = score.get(ft, 0) - score.get(bt, 0)
                rows.append({"game_id": gid, "season": r.season, "date": r.game_date, "team": ft, "pitcher_code": r.pitcher_code,
                             "inning": int(r.inning), "start": bool(start), "lead": lead, "next3": tuple(nxt),
                             "cl": int(r.inning >= 7 and 0 <= lead <= 3), "c7": cls7(int(r.inning), lead), "pa_no": r.pa_no})
            last_p[ft] = r.pitcher_code
            if r.bat_order == r.bat_order:
                slot[(bt, int(r.bat_order))] = r.batter_code
            score[bt] = score.get(bt, 0) + (r.runs if r.runs == r.runs else 0)
    ev = pd.DataFrame(rows)
    ev["d"] = pd.to_datetime(ev.date)
    return ev


# ============================================================ 2. 특성 · 맞추기
def ev_nl(B, r, fx):
    """실제 구원 등판 한 줄(`Base.ev`)의 다음 세 타자 좌타 수 — 그 시즌 명단의 손 표(`Base.hb_of`) · 그 날짜의 선 쪽 고정 표(11-27 사용자).
    fx = 부르는 쪽이 한 번 만든 빈 dict(날짜 → 고정 표, 같은 날짜를 다시 읽지 않게)."""
    d = str(r.date)[:10]
    if d not in fx:
        fx[d] = VER.side_on(d)
    return nL3(r.next3, B.hb_of(r.season), fx[d])


def nL3(next3, hb, fix=None):
    """다음 세 타자 중 좌타 수. 스위치히터("S")가 없으면 정수 0 ~ 3(예전과 같음).
    fix = 그 날짜의 선 쪽 고정 표 {선수: 'L'/'R'}(11-27 사용자 — 고정된 스위치히터는 그쪽 타자로 셈: L 이면 좌타 1명, R 이면 0명. 모형을 맞출 때 · 시뮬에서 쓸 때 같은 규칙).
    있으면(11-26 사용자) 한 명마다 `SS.SWITCH_L`(0.72) 확률로 좌타 · 나머지는 좌타 아님으로 보고 '좌타 0 · 1 · 2 · 3명' 칸의 확률 넷을 튜플로
    (좌타 1 + 양타 1 → (0, 0.28, 0.72, 0), 양타 2 → (0.28², 2 × 0.72 × 0.28, 0.72², 0)). `feats` 가 그 확률을 칸에 그대로 넣음 —
    모형을 맞출 때 · 시뮬에서 쓸 때 모두 같은 방식(칸 표시를 소수로 = 모형 안 점수를 섞음)."""
    hs = [hb.get(int(b), "R") for b in next3 if b is not None]
    if fix and "S" in hs:
        hs = [(fix.get(int(b)) or "S") if hb.get(int(b), "R") == "S" else hb.get(int(b), "R") for b in next3 if b is not None]
    nl, ns = sum(1 for h in hs if h == "L"), sum(1 for h in hs if h == "S")
    if not ns:
        return int(nl)
    w = SS.SWITCH_L
    return tuple(float(math.comb(ns, k - nl) * w ** (k - nl) * (1 - w) ** (ns - (k - nl))) if 0 <= k - nl <= ns else 0.0 for k in range(4))


def feats(inf, hp_p, start, nl, cl, situ):
    """후보 한 명 특성 벡터. situ = False(A) · True(B 접전) · "역할7"(C — cl 자리에 상황 칸 번호 0 ~ 6)."""
    lu, st, fat, g, rs = inf[:5]
    h = np.zeros(8)
    if hp_p == "L":
        if isinstance(nl, tuple):                            # 11-26 — 스위치히터가 낀 경우: 좌타 수 칸 넷에 확률(`nL3`)
            h[(0 if start else 4):(0 if start else 4) + 4] = nl
        else:
            h[(0 if start else 4) + nl] = 1.0
    f = np.zeros(4)
    if fat:
        f[fat - 1] = 1.0
    v = [lu, st, rs, *h, *f]
    if situ == "역할7":
        e = np.zeros(14)
        sh, cn = inf[5]
        e[int(cl)] = np.log(min(max(sh[int(cl)], 1e-3), 1.0))
        e[7 + int(cl)] = np.log(cn[int(cl)] + 0.5)
        return np.array(v + list(e))
    if situ:
        g = min(max(g, 1e-3), 1 - 1e-3)
        v += [cl * np.log(g), (1 - cl) * np.log(1 - g)]
    return np.array(v)


_DESIGN = {}


def design(B, E, seasons, situ):
    """실제 구원 등판마다 (후보 특성, 고른 투수) — E = `_4_roster.Entries`(그 경기 1군 명단). 같은 재료면 한 번만 계산(메모리)."""
    mode = "역할7" if situ == "역할7" else True
    mk = (id(B), id(E), tuple(sorted(seasons)), mode)
    if mk not in _DESIGN:
        _DESIGN.clear()
        _DESIGN[mk] = _design(B, E, seasons, mode)
    X, y, grp, meta = _DESIGN[mk]
    return (X if situ else X[:, :len(NAMES_A)]), y, grp, meta


def _design(B, E, seasons, situ=True):
    ev = B.ev[B.ev.season.isin(seasons)]
    used = B.app.groupby(["game_id", "field_team"])
    X, y, grp, meta = [], [], [], []
    k = 0
    fx = {}
    for r in ev.itertuples(index=False):
        roster = E.team(r.game_id, r.team)[0]
        a = used.get_group((r.game_id, r.team))
        before = set(a[a["first"] < r.pa_no].pitcher_code)
        cands = [p for p in roster if p not in before]
        if r.pitcher_code not in cands:
            continue
        inf = B.info(r.season, r.team, cands, gid=r.game_id)
        nl = ev_nl(B, r, fx)                                 # 11-27 — 그 시즌 명단의 손 · 그 날짜의 선 쪽 고정
        for p in cands:
            X.append(feats(inf[p], B.hp_of(r.season, r.date).get(p, "R"), r.start, nl, r.c7 if situ == "역할7" else r.cl, situ)); y.append(int(p == r.pitcher_code)); grp.append(k)
            meta.append((r.game_id, r.team, p, r.season))
        k += 1
    return np.array(X), np.array(y), np.array(grp), pd.DataFrame(meta, columns=["game_id", "team", "pitcher_code", "season"])


def _ll(beta, X, y, grp, ng):
    u = X @ beta
    m = np.zeros(ng); np.maximum.at(m, grp, u)
    e = np.exp(u - m[grp])
    s = np.bincount(grp, e, ng)
    p = e / s[grp]
    ll = float((u[y == 1] - m - np.log(s)).sum())
    return ll, p


def fit(X, y, grp, ridge=1e-2, it=50):
    """조건부 로짓 — 뉴턴법(오목). 반환 (β, 표준오차)."""
    ng = grp.max() + 1
    K = X.shape[1]
    b = np.zeros(K)
    for _ in range(it):
        ll, p = _ll(b, X, y, grp, ng)
        xb = np.zeros((ng, K)); np.add.at(xb, grp, p[:, None] * X)
        g = (X[y == 1].sum(0) - xb.sum(0)) - ridge * b
        Xc = X - xb[grp]
        H = -(Xc * p[:, None]).T @ Xc - ridge * np.eye(K)
        step = np.linalg.solve(H, g)
        # 11-17 — 걸음 줄이기: 목적함수(로그우도 − 능형)가 나빠지면 걸음을 반씩(예전 그대로 수렴하던 맞춤은 첫 걸음이 받아들여져 값이 같음).
        #   5번 포스트시즌 시험의 명단 대용(앞뒤 10일 등판 투수)에서 세이브 상황 등판 수 계수가 발산해 넣음
        f0 = ll - 0.5 * ridge * float(b @ b)
        t = 1.0
        for _h in range(30):
            bn = b - t * step
            ln, _ = _ll(bn, X, y, grp, ng)
            if np.isfinite(ln) and ln - 0.5 * ridge * float(bn @ bn) >= f0 - 1e-9:
                break
            t *= 0.5
        b = bn
        if np.abs(t * step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    return b, se


class Model:
    """맞춘 계수 — situ = 접전 판."""

    def __init__(self, beta, situ, se=None, n=0):
        self.beta, self.situ, self.se, self.n = np.asarray(beta), situ, se, n

    def table(self):
        nm = NAMES_C if self.situ == "역할7" else NAMES_B if self.situ else NAMES_A
        return pd.DataFrame({"특성": nm, "계수": self.beta, "SE": self.se, "배율 exp(계수)": np.exp(self.beta)}).round(3)


def fit_model(B, E, seasons, situ):
    X, y, grp, _ = design(B, E, seasons, situ)
    b, se = fit(X, y, grp)
    return Model(b, situ, se, int(grp.max() + 1))


def score(M, B, E, seasons, names=None, team=None):
    """채점 — 실제 구원 등판마다 모델 확률. 반환 (요약, 투수별 기대 선택 수 vs 실제)."""
    X, y, grp, meta = design(B, E, seasons, M.situ)
    ng = grp.max() + 1
    ll, p = _ll(M.beta, X, y, grp, ng)
    top = np.zeros(ng); best = np.full(ng, -1.0)
    for i in range(len(p)):
        if p[i] > best[grp[i]]:
            best[grp[i]] = p[i]; top[grp[i]] = y[i]
    meta = meta.assign(확률=p, 실제=y)
    if team:
        meta = meta[meta.team == team]
    T = meta.groupby("pitcher_code")[["확률", "실제"]].sum()
    if names:
        T.index = [names.get(i, i) for i in T.index]
    return {"교체": int(ng), "로그우도(교체당)": ll / ng, "1순위 적중": float(top.mean())}, T


def _src(*objs):
    """저장 열쇠 — 파일 전체 대신 관련 함수 · 클래스 코드만(다른 부분을 고쳐도 저장 결과가 살아 있게)."""
    import inspect
    h = hashlib.md5()
    for o in objs:
        h.update(inspect.getsource(o).encode() if callable(o) or inspect.isclass(o) else repr(o).encode())
    return h.hexdigest()[:16]


def _fit_src():
    return _src(Base, entries, ev_nl, nL3, feats, _design, _ll, fit, fit_model, Model, cls7, (ALPHA, N_RECENT, K_CL, FAT, SS.SWITCH_L, K_C7, C7, NAMES_A, NAMES_B, NAMES_C))      # 12-05 사용자 답 4 · 12-04 14번 — 상황 일곱 칸 나누기(`cls7`) · 세기 K_C7 · 칸 이름(계수 개수)도   # 11-26 — 스위치히터 몫(값만 바꿔도 모형을 다시 맞추게)


def _sim_src():
    return _src(PickSim, make_sim, pen_side, feats, nL3, Base.info, Base.recent, Base.fatigue, Base.g_share, Base.g7, Base.three_day, cls7, review_game, (SS.SWITCH_L, K_C7, C7, K_CL, PEN3_MAX, K3))      # 12-05 사용자 답 4 · 12-04 14번 — 일곱 칸 · 3연투 규칙 상수도      # 선 쪽 고정 표는 경기 자료 지문의 그 경기 몫으로 들어감(12-01 `_4_ver.game_extra` — 예전엔 `VER.code` 가 표 전체 지문을 붙였음)


def table_fp(pa, ros):
    """타석표 · 명단표 내용 지문 글자(`VER.df_fp` 둘) — `key_of` 를 같은 표로 여러 번 부를 때 한 번만 계산해 fp 로 넘김(커널에 기억하지 않음)."""
    return f"{VER.df_fp(pa)}|{VER.df_fp(ros)}"


def key_of(pa, ros, seasons, situ, fp=None):
    h = hashlib.md5(_fit_src().encode())
    h.update(str((len(pa), int(pa.runs.fillna(0).sum()), len(ros), sorted(seasons), situ)).encode())
    h.update(("선쪽고정" + VER.side_fix_span(seasons)).encode())      # 11-27 — 모형을 맞출 때 선 쪽 고정 표를 봄(`ev_nl`). 12-01 사용자 — 표 전체가 아니라 맞추는 시즌 범위와 겹치는 줄만(다른 해 줄을 고쳐도 다시 안 맞춤)
    h.update((table_fp(pa, ros) if fp is None else fp).encode())    # 11-26 K6 — 타석표 · 명단표 내용 지문(줄 수 · 득점 합이 같은 정정도 잡음). fp = 방금 `table_fp` 로 낸 값
    return h.hexdigest()[:16]


# ============================================================ 3. 시뮬레이터 — 교체 순간 확률로
class PickSim(RS.RunSim):
    """`RS.RunSim` 과 같고 `_next_pitcher` 만 확률로. 이닝 · 점수 · 이닝 시작 여부를 따라감."""

    def __init__(self, *a, model=None, pinfo=None, **kw):
        super().__init__(*a, **kw)
        self.M, self.pinfo = model, pinfo or {}
        self._ie = 0
        self._fc = {}                                              # 11-26 — 불펜 후보 특성 저장(`_next_pitcher`)

    def game(self, away, home, mode="bullpen"):
        self._n_half, self._sc = 0, {"away": 0, "home": 0}
        return super().game(away, home, mode)

    def _half(self, k, sb, sd, ds, sp, bmat, pit, mode, need):
        self._k, self._sb, self._hr, self._sp = k, sb, 0, sp
        self._inn = self._n_half // 2 + 1
        self._n_half += 1
        r = super()._half(k, sb, sd, ds, sp, bmat, pit, mode, need)
        self._sc[k] += r
        return r

    def _cnt(self, code, item, ok):
        if item == "득점":
            self._hr += 1
        return super()._cnt(code, item, ok)

    def _pull(self, role, pc, gr, ir, ie):
        self._ie = ie
        return super()._pull(role, pc, gr, ir, ie)

    def _pull_t(self, team, role, pc, gr, ir, ie, p=None):
        self._ie = ie
        return super()._pull_t(team, role, pc, gr, ir, ie, p)

    def _next_pitcher(self, side, used, next_batter):
        inf = self.pinfo.get(side.team)
        if self.M is None or not inf:
            return super()._next_pitcher(side, used, next_batter)
        cand = [p for p in side.pen if p not in used and p in inf]
        if not cand:
            return super()._next_pitcher(side, used, next_batter)
        lu = list(self._sb.lineup)
        i = self._sp["pos"]                              # 타순 자리(같은 선수가 두 자리여도 맞게 — 10-18 가정 시험)
        nl = nL3([lu[(i + j) % 9] for j in range(3)], self.hb, SS.fix_map(self.V))      # 11-27 — 선 쪽 고정 기간이면 고정된 쪽
        fld = "home" if self._k == "away" else "away"
        inn = self._inn + (1 if self._ie else 0)        # 이닝 끝에 바꾸면 다음 이닝부터
        lead = self._sc[fld] - (self._sc[self._k] + self._hr)   # 이번 반이닝 득점까지 반영한 수비 팀 리드
        cl = cls7(inn, lead) if self.M.situ == "역할7" else int(inn >= 7 and 0 <= lead <= 3)
        t3 = inf.get("_3") if (self.X is not None and self.X.get("pen3")) else None    # 11-17 3연투 팀 규칙(PEN_3DAY)
        if t3 is not None and t3[0]:
            c2 = [p for p in cand if inf[p][2] != 4]           # 3연투 안 하는 팀 — 이틀 연속 던진 투수 뺌(다 빠지면 그대로)
            cand = c2 or cand
        M, ie, fc, rows, us = self.M, bool(self._ie), self._fc, [], []
        for p in cand:                                             # 11-26 시간 줄이기 — 후보 한 명의 (특성, 특성 @ 계수)를 (투수, 이닝 끝, 왼손 수, 상황 칸)별로 저장. 후보 정보 · 모델이 바뀌면 다시 계산
            e = fc.get((p, ie, nl, cl))
            if e is None or e[0] is not inf[p] or e[1] is not M:
                x = feats(inf[p], self.hp.get(p, "R"), ie, nl, cl, M.situ)
                e = fc[(p, ie, nl, cl)] = (inf[p], M, x, x @ M.beta)
            rows.append(e[2]); us.append(e[3])
        F = np.array(rows)
        u = np.array(us)                                           # 예전과 같은 계산(한 줄씩 — 결과 비트까지 같게)
        th = (self.X or {}).get("ps_pen") if self.X is not None else None
        if th is not None and self.M.situ == "역할7":                 # 11-17 포스트시즌 불펜 보정(5번 시험) — 상황 칸 세기 · 선발 자원 구원
            u = u + th[0] * (F[:, 15:29] @ self.M.beta[15:29]) + th[1] * F[:, 1] + th[2] * F[:, 2]
        w = np.exp(u - u.max())
        if t3 is not None and not t3[0]:
            w = w * np.array([t3[1] if inf[p][2] == 4 else 1.0 for p in cand])
        w /= w.sum()
        return cand[int(np.searchsorted(np.cumsum(w), self.rng.random(), side="right").clip(0, len(cand) - 1))]


def make_sim(SEA, S, seed, RR, X=None, stadium=None, model=None, pinfo=None):
    c = SEA.cfg
    return PickSim(S["V"], S["H"], SEA.E, SEA.T, SEA.q, SEA.pull, S["pl"], SEA.hb, SEA.hp, c["K_H2H"],
                   max_inn=c["MAX_INN"], seed=seed, RR=RR, X=X, stadium=stadium, model=model, pinfo=pinfo, old_pitch=c.get("OLD_PITCH"))


def pen_side(side, S, roster_p, B, season, gid=None, date=None, fatigue=True):
    """경기 전 쪽 불펜 후보를 그 경기 1군 명단 전원(기록 있는 투수, 선발 빼고)으로 바꾸고 후보 정보를 돌려줌.
    명단이 비었으면(예: 7번 개막 전 ENTRY 비움) 예전 후보(`side.pen`) 그대로."""
    roster_p = [int(p) for p in roster_p] or list(side.pen)
    side.pen = [p for p in roster_p if p != side.starter and SS.has_rec(S, p, "p")]
    return B.info(season, side.team, side.pen, gid=gid, date=date, fatigue=fatigue)


# ============================================================ 4. 경기마다 굴리기 — `_4_roster` 의 같은 이름 함수와 같고 불펜 고르기만 확률로
def tag_of(M):
    return "확률C" if M.situ == "역할7" else "확률B" if M.situ else "확률A"


def pre_lineups(SEA, row, ent):
    """① 경기 전날 — 두 팀 예상 라인업 {팀: 코드 9개}(12-01 사용자). 그 날짜 **전** 기록만: 그 시즌 직전 경기 라인업(그 명단에 없는 선수는 그 자리 시즌 최다로 바꿈),
    그 시즌 경기가 아직 없으면 전년도 자리별 최다(`_4_live.predict_lineup(before=날짜)` — 7번이 다음 경기 라인업을 예상하는 규칙과 같음). 명단 = ent(① 은 그 팀 직전 경기 명단)."""
    return {t: LV.predict_lineup(SEA.pa, t, SEA.season, SEA.prior_season, ent.get(t, {}).get("타자") or None, before=row.game_date)[0]
            for t in (row.away_team, row.home_team)}


def review_game(SEA, row, ent, n, RR_of, B, M, seed=0, X_of=None):
    """`_4_live.review_game` 과 같고 경기 전 두 방식(불펜 반영 · 선발만)의 불펜이 그날 1군 명단 전원 + 확률 고르기.
    12-01 사용자 — 명단 단계:
      설정 STAGE 없음(3번 5 · 7부): 경기 전 두 방식은 ② 당일 재료(`SS.pre_state` — 그날 교체로 실제로 나온 선수를 미리 알지 않음), 실제 운용(진단)은 ③ 재료 그대로.
      설정 STAGE 1(① 경기 전날 — `SEA` 는 `_4_season_pit.staged(SEA, 1)`, ent 는 `Entries.staged(1)`): 예고 선발 + 예상 라인업(`pre_lineups`)으로 경기 전 두 방식만 굴림
        (실제 운용 굴림은 ③ 재료가 필요해 여기에 없음 — 결과에 'actual' 칸이 없음)."""
    my = SEA.cfg["MY_TEAM"]
    stg = SS.stage_of(SEA.cfg)
    S3 = SEA.state(row.game_date)
    S = SS.pre_state(SEA, S3, row.game_date)                 # 경기 전 굴림용(②) — 대부분 날짜는 S3 그대로
    RR = RR_of(row.game_date)
    X3 = X_of(row.game_date, S3) if X_of else None
    X = X3 if S is S3 else (X_of(row.game_date, S) if X_of else None)
    st = row.stadium if X_of else None
    out = {"game_id": row.game_id, "날짜": row.game_date, "원정": row.away_team, "홈": row.home_team, "구장": row.stadium,
           "실제_원정": int(row.final_away_score), "실제_홈": int(row.final_home_score), "메모": []}
    lus = pre_lineups(SEA, row, ent) if stg == 1 else {}
    a, na = SS.pregame_side(SEA, S, row.game_id, row.away_team, ent, lineup=lus.get(row.away_team))
    h, nh = SS.pregame_side(SEA, S, row.game_id, row.home_team, ent, lineup=lus.get(row.home_team))
    out["메모"] += na + nh
    pinfo = {sd.team: pen_side(sd, S, ent.get(sd.team, {}).get("투수", []), B, SEA.season, gid=row.game_id) for sd in (a, h)}
    for mode in ("bullpen", "starter"):
        r = RS.run_game(make_sim(SEA, S, seed, RR, X, st, M, pinfo), a, h, mode, n)
        out[mode] = SS._pack(SEA, r, a, h, row, my)
        out[mode]["주루"] = r["run"]
        out[mode]["중앙값"] = LV._med_pack(r, a, h)
    if stg == 1:                                             # ① — 경기 전 두 방식만. 실제 성적은 채점용으로 같이 둠
        out["단계"] = 1
        out["예상라인업"] = {t: list(sd.lineup) for t, sd in ((row.away_team, a), (row.home_team, h))}
        B_, P_, inn = SS.actual_lines(SEA.pa, row.game_id)
        out["실제_타자"], out["실제_투수"], out["실제_이닝"] = B_, P_, inn
        return out
    S, X = S3, X3                                            # 아래 실제 운용(진단)은 ③ 재료
    if stg is not None:
        S = SS.post_state(SEA, S3, row.game_date)
        X = X3 if S is S3 else (X_of(row.game_date, S) if X_of else None)
    a2, na2 = SS.postgame_side(SEA, S, row.game_id, row.away_team)
    h2, nh2 = SS.postgame_side(SEA, S, row.game_id, row.home_team)
    out["메모"] += na2 + nh2
    r = RS.run_game(RS.make_sim(SEA, S, seed + 1, RR, X, st), a2, h2, "actual", n)
    out["actual"] = SS._pack(SEA, r, a2, h2, row, my)
    out["actual"]["주루"] = r["run"]
    out["actual"]["중앙값"] = LV._med_pack(r, a2, h2)
    B_, P_, inn = SS.actual_lines(SEA.pa, row.game_id)
    out["실제_타자"], out["실제_투수"], out["실제_이닝"] = B_, P_, inn
    return out


def _need_fp(fp, where):
    """경기 자료 지문 없이(fp=None) 부르면 선 쪽 고정 표가 열쇠에 안 잡힘(12-01 — 예전엔 `VER.code` 가 표 전체 지문을 붙였음) → 고정 줄이 하나라도 있으면 멈춤."""
    if fp is None and VER.side_fix():
        raise ValueError(f"{where} — fp(경기 자료 지문 `VER.game_fp` + `IND.game_marks`)를 넘겨야 합니다(선쪽고정.csv 에 줄이 있는데 열쇠에 안 잡힘)")


def _mkey(M):
    return SS.key(tuple(np.round(M.beta, 6)), M.situ, N_RECENT, ALPHA, K_CL)


def review_season(SEA, E, B, M, n, folder, RR_of, tag, upto=None, log=print, X_of=None, fp=None):
    """`_4_roster.review_season` 과 같고 불펜 고르기만 확률로(저장 이름 '확률A복기_…' · '확률B복기_…').
    fp = {game_id: 경기 자료 지문}(10-28 사전점검 B-1 — 3번이 `_4_ver.game_fp` 로 넘김, 앞 경기 기록이 정정되면 그 경기와 뒤 경기 다시 계산).
    None 이면 열쇠가 예전과 같음."""
    _need_fp(fp, "review_season")
    import _4_roster as RO
    import _4_season_ind as IND
    G = SEA.games if upto is None else SEA.games.head(upto)
    ch = SS.key("판", VER.code(SS, RS, LV, "_4_pen_pick", IND if X_of else None), _mkey(M))   # 10-24 — 파일 전체 대신 판 번호(`_4_ver`)
    cfg = VER.cfg_key(SEA.cfg)                     # 12-01 — 단계(설정 STAGE)가 여기 들어 있어 ① 굴림은 열쇠가 따로 잡힘
    stg = SS.stage_of(SEA.cfg)
    if getattr(E, "stage", None) != stg and stg == 1:        # ① 재료에 당일 명단을 넘기면 당일 등록 선수가 샘 — 멈춤
        raise ValueError("review_season — 설정 STAGE 1 인데 명단(E)이 ① 단계가 아닙니다(`ENT_OF.staged(1)` 을 넘길 것)")
    name_of = (lambda g: f"{tag_of(M)}전날_{g}") if stg == 1 else (lambda g: f"{tag_of(M)}복기_{g}")      # ① 은 저장 이름도 따로('…전날_경기')
    res, new = [], 0
    for i, row in enumerate(G.itertuples(index=False)):
        ent = E(row)
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp_ = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
        k = SS.key(ch, cfg, RO.ekey(ent), tag, row.game_id, n, fp_)
        if fp is not None:
            k = SS.key(k, fp.get(row.game_id))
        k = VER.carry(folder, name_of(row.game_id), k, row.game_id)     # 10-24 — 규칙에 안 걸리는 경기는 지난 결과를 새 열쇠로
        out, hit = SS.cached(folder, name_of(row.game_id), k,
                             lambda: review_game(SEA, row, ent, n, RR_of, B, M, i * 7, X_of))
        new += (not hit)
        res.append(out)
        if log and (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(G)}경기 (새로 계산 {new})")
        VER.progress(i + 1, len(G), "복기")                  # 11-30 — 실행 시간 규칙(끝날 예상을 멈추는 선과 견줌 · 알림만)
    if log:
        log(f"{len(G)}경기 끝 — 새로 계산 {new}")
    return res


def _lazy_info(raw):
    """`BRB.pa_info(raw)` 를 처음 쓸 때 한 번만 만들어 경기마다 잘라 줌(10-28 사전점검 C — 값은 예전과 같음).
    3번 8부 (2) ② 는 `cached_parallel` 이 이 함수를 두 번(미리 보기 · 마지막 읽기) 부르는데, 다 저장돼 있으면 한 번도 안 만듦."""
    import _4_base_runs as BRB
    box = {}

    def of(gid):
        if "d" not in box:
            box["d"] = BRB.pa_info(raw)
        d = box["d"]
        return d[d.game_id == gid]
    return of


def _sides(SEA, S, row, ent, B):
    lus = pre_lineups(SEA, row, ent) if SS.stage_of(SEA.cfg) == 1 else {}      # 12-01 — ① 경기 전날은 예상 라인업
    A, _ = SS.pregame_side(SEA, S, row.game_id, row.away_team, ent, lineup=lus.get(row.away_team))
    H, _ = SS.pregame_side(SEA, S, row.game_id, row.home_team, ent, lineup=lus.get(row.home_team))
    pinfo = {sd.team: pen_side(sd, S, ent.get(sd.team, {}).get("투수", []), B, SEA.season, gid=row.game_id) for sd in (A, H)}
    return A, H, pinfo


def windows(SEA, E, B, M, RR_of, X_of, raw, n, folder, key, log=print, fp=None):
    """`_4_roster.windows` 와 같고 불펜 고르기만 확률로.
    fp = {game_id: 경기 자료 지문}(10-27 사전점검 B-1 — 7번이 넘김, 그 경기까지의 기록이 정정되면 다시 계산). None 이면 열쇠가 예전과 같음."""
    _need_fp(fp, "windows")
    import _4_roster as RO
    import _4_base_runs as BRB
    import _4_starter_window as SW
    info_of = _lazy_info(raw)          # 10-28 사전점검 C — 저장 안 된 경기를 계산할 때만 `BRB.pa_info(raw)`(예전엔 다 저장돼 있어도 부를 때마다)
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        ent = E(row)
        def calc(row=row, i=i, ent=ent):
            S3 = SEA.state(row.game_date)
            S = SS.pre_state(SEA, S3, row.game_date)           # 12-01 — 경기 전 굴림은 ② 당일 재료(대부분 날짜는 S3 그대로)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            A, H, pinfo = _sides(SEA, S, row, ent, B)
            w = SW.sim_windows(make_sim(SEA, S, i * 7, RR, X, row.stadium, M, pinfo), A, H, "bullpen", n)
            vec = {c: v[0] for c, v in S["V"]["bat"].items()}
            act = SW.base_parts(SEA, SEA.pa[SEA.pa.game_id == row.game_id], info_of(row.game_id), RR, X, vec)
            out = []
            for k, tm in (("away", row.away_team), ("home", row.home_team)):
                a = act.get(tm, {})
                out.append({"game_id": row.game_id, "팀": tm, **{f"예상_{c}": float(w[k][c].mean()) for c in w[k]},
                            **{f"CRPS_{c}": SW.crps_real(w[k][c], a.get(c, np.nan)) for c in ("이닝", "선발") if c in a},
                            **{f"실제_{c}": a.get(c, np.nan) for c in ("이닝", "선발", "선발아웃")}})
            return out
        k = SS.key(key, row.game_id, n, RO.ekey(ent), "판", VER.code("_4_pen_pick"), _mkey(M))     # 10-24 — 판 번호
        if fp is not None:
            k = SS.key(k, fp.get(row.game_id))
        k = VER.carry(folder, f"{tag_of(M)}선발구간_{row.game_id}", k, row.game_id)
        o, _ = SS.cached(folder, f"{tag_of(M)}선발구간_{row.game_id}", k, calc)
        rows += o
        if log and (i + 1) % 20 == 0:
            log(f"  선발 구간 {i + 1}/{len(SEA.games)}경기")
        VER.progress(i + 1, len(SEA.games), "선발 구간")
    return pd.DataFrame(rows)


def regular(SEA, E, B, M, RR_of, X_of, raw, n, folder, key, log=print, fp=None):
    """`_4_roster.regular` 와 같고 불펜 고르기만 확률로(7번 9부 ②). fp = `windows` 와 같음(10-27 B-1)."""
    _need_fp(fp, "regular")
    import _4_roster as RO
    import _4_base_runs as BRB
    import _4_starter_check as SPC
    import _4_starter_window as SW
    info_of = _lazy_info(raw)          # 10-28 사전점검 C — 저장 안 된 경기를 계산할 때만 `BRB.pa_info(raw)`(예전엔 다 저장돼 있어도 부를 때마다)
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        ent = E(row)
        def calc(row=row, i=i, ent=ent):
            S3 = SEA.state(row.game_date)
            S = SS.pre_state(SEA, S3, row.game_date)           # 12-01 — 경기 전 굴림은 ② 당일 재료(대부분 날짜는 S3 그대로)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            A, H, pinfo = _sides(SEA, S, row, ent, B)
            sims = SPC.sim_starters(make_sim(SEA, S, i * 7, RR, X, row.stadium, M, pinfo), A, H, "bullpen", n)
            pg = SEA.pa[SEA.pa.game_id == row.game_id]
            vec = {c: v[0] for c, v in S["V"]["bat"].items()}
            bp = SW.base_parts(SEA, pg, info_of(row.game_id), RR, X, vec)
            return SPC.rows_for(row, A, H, sims, pg, bp, SEA.names)
        k = SS.key(key, row.game_id, n, RO.ekey(ent), "판", VER.code("_4_pen_pick"), _mkey(M))     # 10-24 — 판 번호
        if fp is not None:
            k = SS.key(k, fp.get(row.game_id))
        o, _ = SS.cached(folder, f"{tag_of(M)}선발예상_{row.game_id}", k, calc)
        rows += o
        if log and (i + 1) % 20 == 0:
            log(f"  선발 예상 vs 실제 {i + 1}/{len(SEA.games)}경기")
        VER.progress(i + 1, len(SEA.games), "선발 예상")
    return pd.DataFrame(rows)


def fit_cached(folder, PA, ROS, E, seasons, situ):
    """계수 맞추기(저장 — 타석표 · 명단 · 이 파일이 같으면 읽기만). 반환 (모형, 재료 B)."""
    fp = table_fp(PA, ROS)                                           # 11-26 — 이 호출 안에서만 다시 씀(열쇠 둘이 같은 표)
    k = key_of(PA, ROS, seasons, situ, fp)
    if "투타" not in ROS.columns:
        raise KeyError("경기별명단에 '투타' 칸이 없습니다 — 11-26 뒤의 `_4_roster.build` 로 다시 만든 명단표가 필요합니다(스위치히터)")
    sw = SS.switch_table(ROS)                                        # 11-26 — 명단 '양타'(명단표 내용 지문이 열쇠에 이미 들어 있음). 11-27 — 시즌별 표(그 시즌 명단만)
    B, _ = SS.cached(folder, "불펜고르기_재료", SS.key(key_of(PA, ROS, seasons, None, fp), "B"), lambda: Base(PA, sw))   # A · B 같은 재료
    M, _ = SS.cached(folder, f"불펜고르기_{'C' if situ == '역할7' else 'B' if situ else 'A'}", k, lambda: fit_model(B, E, seasons, situ))
    return M, B


def compare(MA, MB, B, E, seasons):
    """같은 교체끼리 — 교체당 로그우도 B − A 평균 ± 2 SE(교체마다 짝)."""
    out = []
    for M in (MA, MB):
        X, y, grp, _ = design(B, E, seasons, M.situ)
        ng = grp.max() + 1
        u = X @ M.beta
        m = np.zeros(ng); np.maximum.at(m, grp, u)
        s = np.bincount(grp, np.exp(u - m[grp]), ng)
        out.append(u[y == 1] - m - np.log(s))
    d = out[1] - out[0]
    return float(d.mean()), float(2 * d.std(ddof=1) / np.sqrt(len(d))), len(d)


def choice_table(models, B, E, seasons, team, names):
    """실제 구원 교체마다 모델이 준 확률의 합(= 그 순간들에서 기대 선택 수) vs 실제 — 투수별."""
    T = None
    for lab, M in models.items():
        _, t = score(M, B, E, seasons, names, team)
        t = t.rename(columns={"확률": lab})
        T = t if T is None else T.join(t[[lab]], how="outer")
    cols = [c for c in T.columns if c != "실제"] + ["실제"]
    return T[cols].fillna(0).sort_values("실제", ascending=False)


def pitcher_season(RESs, my, names):
    """우리 팀 투수마다 시즌 합 — 방식마다 경기 전(불펜 반영) 예상 등판 · 이닝 · 실점, 그리고 실제. RESs = {이름: RES}."""
    T = None
    for lab, res in RESs.items():
        rows = []
        for g in res:
            p = g["bullpen"]["투수"]
            p = p[p.팀 == my]
            for r in p.itertuples(index=False):
                rows.append({"code": int(r.code), f"등판 {lab}": float(r.등판확률), f"이닝 {lab}": float(r.이닝), f"실점 {lab}": float(r.실점)})
        t = pd.DataFrame(rows).groupby("code").sum()
        T = t if T is None else T.join(t, how="outer")
    act = []
    for g in list(RESs.values())[0]:
        p = g["실제_투수"]
        p = p[p.field_team == my]
        for r in p.itertuples(index=False):
            act.append({"code": int(r.pitcher_code), "등판 실제": 1.0, "이닝 실제": float(r.이닝), "실점 실제": float(r.실점)})
    T = T.join(pd.DataFrame(act).groupby("code").sum(), how="outer").fillna(0.0)
    labs = list(RESs) + ["실제"]
    T = T[[f"{m} {l}" for m in ("등판", "이닝", "실점") for l in labs]]
    T.insert(0, "투수", [names.get(i, i) for i in T.index])
    return T.sort_values("등판 실제", ascending=False)


# ============================================================ 5. 최적 라인업(9 · 10부, 7번 6부 ①) — 상대 불펜 섞기 무게를 타자 손별로 (10-18 사용자: 1번 방식)
def ctx_table(B, seasons, situ=None):
    """구원 교체 상황 분포 — 교체 뒤 맞을 다음 3타자 각각의 손별로 (이닝 시작, 다음 3타자 좌타 수, 접전) 몫.
    최적 라인업 계산은 타자마다 상대 불펜을 한 벡터로 미리 섞어 9! 를 훑으므로 타순에 따라 바뀌는 '다음 3타자'를 못 넣음 →
    그 손 타자가 실제로 맞닥뜨린 교체 상황들의 평균으로 대신(좌타자는 좌타가 몰린 상황에서 더 자주 등장)."""
    ev = B.ev[B.ev.season.isin(seasons)]
    rows = []
    fx = {}
    for r in ev.itertuples(index=False):
        nl = ev_nl(B, r, fx)                                 # 11-27 — 그 시즌 명단의 손 · 그 날짜의 선 쪽 고정
        hbs = B.hb_of(r.season)
        for b in r.next3:
            if b is None:
                continue
            bh = B.side_g.get((r.game_id, int(b)))           # 11-26 A2 — 지난 자료로 만드는 표는 그 경기에서 실제로 선 쪽(원칙: 과거 자료로 맞출 때는 실제, 예측할 때는 규칙)
            if bh is None:                                   # 그 경기에 타석이 없거나 추적 기록이 없음 → 손 표, 스위치히터는 새 투수 반대쪽
                bh = hbs.get(int(b), "R")
                if bh == "S":
                    bh = fx[str(r.date)[:10]].get(int(b)) or ("L" if B.hp_of(r.season, r.date).get(int(r.pitcher_code), "R") == "R" else "R")
            rows.append((bh, bool(r.start), nl, int(r.c7) if situ == "역할7" else int(r.cl)))     # 11-17 역할7 — 상황 칸 번호
    t = pd.DataFrame(rows, columns=["bh", "start", "nl", "cl"])
    out = {}
    for bh in ("L", "R"):
        x = t[t.bh == bh]
        # 11-26 — 좌타 수가 정수(스위치히터 없음)와 확률 넷(있음 — `nL3`)으로 섞여 groupby 가 정렬을 못 함 → 직접 세고, 순서는 예전처럼(이닝 시작, 좌타 수, 상황 칸) — 정수 칸 먼저
        cnt = collections.Counter(zip(x.start.tolist(), x.nl.tolist(), x.cl.tolist()))
        ks = sorted(cnt, key=lambda k: (k[0], (1,) + k[1] if isinstance(k[1], tuple) else (0, k[1]), k[2]))
        out[bh] = {k: cnt[k] / len(x) for k in ks}
    return out


def pen_weights(M, inf, pen, hp, ctx):
    """상대 불펜 섞기 무게 {타자 손: 무게(pen 순서)} — 상황 분포(ctx_table)로 평균한 확률 모형 몫."""
    out = {}
    for bh, dist in ctx.items():
        w = np.zeros(len(pen))
        for (start, nl, cl), q in dist.items():
            u = np.array([feats(inf[p], hp.get(p, "R"), start, nl, cl, M.situ) @ M.beta for p in pen])
            e = np.exp(u - u.max())
            w += q * e / e.sum()
        out[bh] = w / w.sum() if w.sum() > 0 else w
    return out


def hp_at(B, season, S):
    """경기를 예측할 때의 투수 손 표 — 날짜 재료에 그 날짜 전 손 표(`S['V']['hands']`, 12-01)가 있으면 그것, 없으면 그 시즌 이하 표(`Base.hp_of`)."""
    V = S.get("V") if isinstance(S, dict) else None
    h = V.get("hands") if isinstance(V, dict) else None
    return h[1] if h else B.hp_of(season)


def pen_w_of(B, M, ctx, season, gid=None, date=None, ent=None, fatigue=True):
    """`_4_season_lineup.one_game_x(pen_w_of=…)` 에 넘길 함수 — 상대 불펜을 그날 명단 전원으로 바꾸고 타자 손별 무게."""
    def f(side, S):
        roster = (ent or {}).get(side.team, {}).get("투수", [])
        inf = pen_side(side, S, roster, B, season, gid=gid, date=date, fatigue=fatigue)
        return pen_weights(M, inf, side.pen, hp_at(B, season, S), ctx) if side.pen else None
    return f


def lineup_ch(M, ctx):
    """3번 10부 라인업 저장 열쇠의 코드 · 모형 부분(10-24 — 파일 전체 대신 판 번호). `_4_par_games._lineup_jobs` 도 이것을 씀."""
    import _4_season_lineup as SL
    return SS.key("판", VER.code(SL, SS, RS, "_4_lineup_exact", "_4_season_ind", "_4_pen_pick"), "개인화", SL.N_EXACT, _mkey(M),
                  SS.key(sorted((k, tuple(v.items())) for k, v in ctx.items())))      # 11-26 — 안쪽은 `ctx_table` 이 정한 순서 그대로(좌타 수가 정수 · 확률 넷으로 섞여 다시 정렬하면 비교 오류)


def lineup_key(SEA, row, ent, ch, cfg, luf, top_k, min_pos, min_share, fp=None, extra=None):
    """3번 10부 경기 하나의 라인업 저장 열쇠(10-28 사전점검 B-1 · B-2) — 이 함수와 `_4_par_games._lineup_jobs` 가 같이 씀.
    코드 판 · 설정 · 그날 명단 · 원본 라인업(그 경기 날짜 전까지 + 그 경기, `luf = _4_ver.lu_fp(LU)`) · 경기 · 자리 기준 ·
    올해 그 경기 전 타석 수 · 득점 · 그 경기 타석 수 · 경기 자료 지문(fp) · extra(주루 k 등)."""
    import _4_roster as RO
    cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
    fp_ = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
    return SS.key(ch, cfg, RO.ekey(ent), luf(row.game_id, row.game_date), row.game_id, top_k, min_pos, min_share, fp_,
                  None if fp is None else fp.get(row.game_id), extra)


def season_lineups(SEA, E, B, M, ctx, LU, folder, upto=None, top_k=3, min_pos=5, min_share=0.10, log=print, RR_of=None, X_of=None,
                   fp=None, extra=None):
    """`_4_roster.season_lineups` 와 같고 상대 불펜 = 그날 명단 전원 · 타자 손별 확률 모형 무게(저장 이름 '확률A라인업_…' · '확률B라인업_…').
    열쇠는 `_4_par_games._lineup_jobs` 와 같음(`lineup_key`) — 10-28: LU 는 그 경기 날짜 전까지 + 그 경기 줄만(`_4_ver.lu_fp`),
    fp = {game_id: 경기 자료 지문}, extra = 주루 k 등 노트북이 더 넣는 것."""
    import _4_roster as RO
    import _4_season_lineup as SL
    import _4_lineup_exact as LX
    import _4_season_ind as IND
    M_ = SL.markov_tables(SEA)
    G = SEA.games if upto is None else SEA.games.head(upto)
    ch = lineup_ch(M, ctx)      # 10-24 — 판 번호(`_4_par_games._lineup_jobs` 와 같은 열쇠)
    cfg = VER.cfg_key(SEA.cfg)
    luf = VER.lu_fp(LU)
    res, new = [], 0
    for i, row in enumerate(G.itertuples(index=False)):
        ent = E(row)
        k = lineup_key(SEA, row, ent, ch, cfg, luf, top_k, min_pos, min_share, fp, extra)
        fn = lambda: SL.one_game_x(SEA, row, ent, LU, M_, top_k, min_pos, min_share, RR_of(row.game_date),
                                   X_of(row.game_date, SEA.state(row.game_date)),
                                   pen_w_of=pen_w_of(B, M, ctx, SEA.season, gid=row.game_id, ent=ent))
        out, hit = SS.cached(folder, f"{tag_of(M)}라인업_{row.game_id}", k, fn)
        new += (not hit)
        res.append(out)
        if log and (i + 1) % 5 == 0:
            log(f"  {i + 1}/{len(G)}경기 (새로 계산 {new})")
        VER.progress(i + 1, len(G), "라인업")
    if log:
        log(f"{len(G)}경기 끝 — 새로 계산 {new} · 저장한 결과 {len(G) - new}")
    return res


def mc_compare(SEA, row, ent, g, n, B, M, seed=0, RR=None, X=None):
    """`_4_season_lineup.mc_compare` 와 같고 불펜 = 그날 명단 전원 + 확률 고르기."""
    my = SEA.cfg["MY_TEAM"]
    S = SEA.state(row.game_date)
    a, h, pinfo = _sides(SEA, S, row, ent, B)
    rows = []
    for lab in ("최적", "예상", "실제", "실제9최적"):
        x = g.get(lab)
        if not x:
            continue
        side = h if row.home_team == my else a
        keep = side.lineup
        side.lineup = list(x["타순"])
        r = RS.run_game(make_sim(SEA, S, seed, RR, X, row.stadium if X is not None else None, M, pinfo), a, h, "bullpen", n)
        side.lineup = keep
        s = SS.summary(r, row.home_team == my)
        rows.append({"라인업": lab, "마르코프 기대득점": round(x["기대득점"], 3), "시뮬 득점": round(s["예상득점"], 3),
                     "시뮬 득점 SE": round(float(np.std(r['home'] if row.home_team == my else r['away']) / np.sqrt(n)), 3),
                     "승%": round(s["승"] * 100, 2), "승 SE %p": round(s["승_SE"] * 100, 2)})
    return pd.DataFrame(rows)


def optimal_lineup(SEA, S, LU, cands, opp, opp_sp, opp_roster_p, home, B, M, ctx, date, top_k=3, min_pos=5, min_share=0.10, fatigue=True):
    """`_4_live.optimal_lineup`(7번 6부 ①)과 같고 상대 불펜 = 그날 명단 전원 · 타자 손별 확률 모형 무게."""
    import _4_live as LV
    import _4_season_lineup as SL
    Mk = SL.markov_tables(SEA)
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean()) if len(SEA.prior) else 0.57
    cands = [c for c in cands if SS.has_rec(S, c, "b")]
    side = SS.Side(opp, [], opp_sp, [])
    inf = pen_side(side, S, opp_roster_p, B, SEA.season, date=date, fatigue=fatigue)
    pw = pen_weights(M, inf, side.pen, hp_at(B, SEA.season, S), ctx) if side.pen else None
    vec = SL.batter_vectors(SEA, S, cands, opp_sp, side.pen, home, s_share, opp, pen_w=pw)
    mats = {c: SL.player_matrix(v, Mk) for c, v in vec.items()}
    el = LV.eligibility(LU, date, cands, min_pos, min_share)
    C = LV._combos(cands, el)
    if not C:
        return None
    quick = sorted(((SL.runs_of([mats[c] for c in sorted(k, key=lambda c: -vec[c][SL.OB].sum())]), k) for k in C), key=lambda t: -t[0])
    best = None
    for _, k in quick[:top_k]:
        nine = list(k)
        o, r = SL.best_order([mats[c] for c in nine])
        if best is None or r > best[1]:
            best = ([nine[i] for i in o], r, C[k])
    d = SL.run_dist([mats[c] for c in best[0]])
    return {"타순": best[0], "위치": {v: k for k, v in best[2].items()}, "기대득점": best[1], "분포": d, "조합수": len(C)}

"""
포스트시즌을 실제 일정대로 — 경기마다 그 시점까지의 상태로 예측 · 시리즈 승리 확률 (5번 12부, 2026-10-16 사용자)
==============================================================================================================
엔진 = 3번(`_4_season_sim` + `_4_season_run.RunSim` + `_4_season_ind` 개인화 — 리그 평균값 없음) + 포스트시즌 운용.

경기마다(일정 순서대로) 그 경기 직전 상태:
  선수 실력      그 시즌 정규시즌까지(전년도 · 전전년도는 확정 규칙대로). 앞선 포스트시즌 경기 기록은 실력에 넣지 않음(사용자 10-16 —
                 선수당 많아야 20타석이라 정보가 거의 없음). 주루 · 개인화 값도 정규시즌.
  선발          발표된 실제 선발(경기 전에 알 수 있음).
  라인업        ① 상대 · 우리 모두 예상 — 그 팀 포스트시즌 첫 경기는 정규시즌 마지막 20경기 자리별 최다(5번 10부 w = 0),
                 둘째 경기부터는 **직전 포스트시즌 경기의 실제 라인업**(사용자 10-16). ② 실제 발표 라인업. ③ 복기(실제 운용).
  불펜 피로     투수마다 그 경기 전 등판 이력(정규시즌 막판 + 앞선 포스트시즌 경기) — 마지막 등판 뒤 날수 · 그때 투구 수 · 연투 일수.
                 **실측 비율**(사용자 10-16): 정규시즌에서 그 상태의 구원 투수가 그 팀 경기에 나온 비율 ÷ 푹 쉰(3일+) 상태의 비율 = 나올 수
                 있는 확률(1 이 상한). 시뮬레이션 경기마다 이 확률로 그날 쓸 수 있는 불펜을 뽑음.
  선발 자원 구원 그 팀 선발 자원(오늘 선발 제외)도 불펜 뒤쪽 후보 — 선발 등판 뒤 날수별 포스트시즌 구원 등판 실측 비율(2일 이하 0).
  교체 시점     정규시즌 교체 비율표(팀별 개인화 포함) × 승산 배율.
                 선발(10-16 사용자 위기 정의): 1회 3실점+ · 2 ~ 3회 2실점+ · 4회부터 실점 무관 — 그리고 타석 뒤 득점권이면 '위기' 칸.
                   배율은 정규시즌 실측(위기 약 × 1.7 ~ 2.1, 그 외 약 × 0.95). 포스트시즌만으로 잰 배율 · '무조건 교체' 는 검증에서 나빠짐
                   (2024 ↔ 2025 교차 로그우도: 무조건 교체 −306, 포스트시즌 칸 배율 −6 ~ +6, 정규시즌 칸 배율 +9 — 지금 균일 배율 대비).
                 구원: 다른 시즌 포스트시즌에서 '예측 교체 수 = 실제' 로 맞춘 균일 배율.
시리즈 승리 확률  경기마다 그 경기 전 시점에서, 남은 경기를 일정 · 홈(와일드카드 4위 홈 · 1승 안고 시작, 준플레이오프 · 플레이오프
                 2-2-1, 한국시리즈 2-3-2) · 선발 순서(지금까지 나온 포스트시즌 선발 → 정규시즌 막판 선발 순)대로 경기마다 승률을
                 시뮬레이션으로 구해, 경기끼리 독립으로 보고 정확히 합침. 무승부는 다시 하는 것으로(와일드카드는 4위가 올라감).

통계적으로 짚을 점
  - 미래 경기 승률은 '지금 상태 그대로' — 그 경기까지의 불펜 피로 변화 · 라인업 변화는 넣지 않음(근사).
  - 피로 비율은 정규시즌 실측이라 포스트시즌의 총력 운용(휴식일이 많고 필승조를 더 자주 씀)과 다를 수 있음 — 교체 시점 배율로 일부 보정.
  - 선발 자원의 구원 등판 비율은 2024 · 25 포스트시즌 몇십 번에서 잰 값이라 거칠음.
"""

import numpy as np
import pandas as pd

import _4_season_ind as IND
import _4_season_run as RS
import _4_season_sim as SS

ROUND_OF = {"4444": "와일드카드", "3333": "준플레이오프", "5555": "플레이오프", "7777": "한국시리즈", "6666": "5위 결정전"}
NOT_PS = ("6666",)            # 5위 결정전(2024-10-01 KT · SSG) — 포스트시즌이 아님(사용자 10-16). 예측 · 채점 · 포스트시즌 비율에서 뺌


def is_ps(gid):
    return str(gid)[:4] not in NOT_PS
ROUND_RANK = {"5위 결정전": 0, "와일드카드": 1, "준플레이오프": 2, "플레이오프": 3, "한국시리즈": 4}
WINS = {"5위 결정전": (1, 1), "와일드카드": (1, 2), "준플레이오프": (3, 3), "플레이오프": (3, 3), "한국시리즈": (4, 4)}
HOME = {"5위 결정전": "H", "와일드카드": "HH", "준플레이오프": "HHAAH", "플레이오프": "HHAAH", "한국시리즈": "HHAAAHH"}   # 한국시리즈 = 2025년부터 2-3-2
HOME_KS_OLD = "HHAAHHH"      # 10-27 사용자 — 한국시리즈는 2024년까지 2-2-3(1 · 2 · 5 · 6 · 7차전 상위 홈), 2025년부터 2-3-2(1 · 2 · 6 · 7차전 상위 홈)


def home_pattern(rd, season):
    """라운드 · 시즌 → 차전마다 상위 팀 홈(H) · 원정(A) 문자열(10-27 사전점검 A-1 — 한국시리즈만 시즌에 따라 다름)."""
    if rd == "한국시리즈" and int(str(season)[:4]) <= 2024:
        return HOME_KS_OLD
    return HOME.get(rd, "H")
LAST_N = 20


# ============================================================ 1. 불펜 피로 · 선발 자원 구원 — 실측
def appearances(pa):
    """타석표 → 등판 표: (season, game_id, game_date, team, pitcher, role, 투구, 뺌, 경기뺌).
    11-30 사용자 — 투구 = 그 투수가 실제로 던진 공(등판 마지막 줄의 시작투구 + 끝투수투구 + 도중투구 = 기록판, 예전 `투구` 합은 타석 도중에 바뀐 타석이 끝낸 투수에게 붙었음).
    뺌 = 배우는 재료에서 뺀 등판(`엔진제외_범위` 경기째 · 등판전부) · 경기뺌 = 경기째 — 흐름(피로 · 연투 · 날수)에는 그대로 쓰고, '나올 확률' 표(`fatigue_table`)의 관측에서만 뺌."""
    SS.need_cols(pa, "포스트시즌 등판 표")
    x = pa.assign(_pc=SS.pc_after(pa), _ex=pa[SS.EXC_COL].isin(SS._EXC_ROWS), _eg=pa[SS.EXC_COL].eq(SS.VER.EXC_GAME)).groupby(
        ["season", "game_id", "game_date", "field_team", "pitcher_code"]).agg(
        role=("pitcher_role", "first"), 투구=("_pc", "max"), 뺌=("_ex", "any"), 경기뺌=("_eg", "any")).reset_index()
    return x.rename(columns={"field_team": "team", "pitcher_code": "p"})


def _state(days, last_pc, streak):
    d = "1일" if days <= 1 else ("2일" if days == 2 else "3일+")
    pcb = "15구 미만" if last_pc < 15 else ("15~29구" if last_pc < 30 else "30구+")
    st = "연투 0" if streak == 0 else ("연투 1" if streak == 1 else "연투 2+")
    return d, (pcb if d != "3일+" else "-"), (st if d == "1일" else "-")


def history_state(app, p, date):
    """date 전 등판 이력 → 피로 상태(날수, 마지막 투구 수, 그 전날까지 연속 등판 일수). 등판 없으면 ('3일+', '-', '-')."""
    h = app[(app.p == p) & (app.game_date < date)].sort_values("game_date")
    if not len(h):
        return ("3일+", "-", "-")
    last = pd.Timestamp(h.game_date.iloc[-1]); days = (pd.Timestamp(date) - last).days
    ds = sorted(set(pd.to_datetime(h.game_date)), reverse=True)
    streak = 0
    for a, b in zip(ds, ds[1:]):
        if (a - b).days == 1:
            streak += 1
        else:
            break
    return _state(days, int(h.투구.iloc[-1]), streak)


def fatigue_table(app, seasons, min_relief=10):
    """정규시즌 실측 — 팀 경기마다 그 팀 구원 투수(그 시즌 구원 min_relief 번 이상)가 피로 상태별로 나온 수 ÷ 그 투수들의 평소 등판
    비율로 기대한 수(실제 ÷ 기대), 이것을 푹 쉰(3일+) 상태의 값으로 나눈 것 = 나올 수 있는 확률(≤ 1).
    반환 {상태: 나올 수 있는 확률(≤ 1)}, 표.
    11-30 사용자 — 배우는 표라서 재료에서 뺀 것은 관측에서 뺌: 경기째 경기는 그 경기 관측 전부, 등판전부 등판은 그 투수의 그 경기 관측. 피로 상태(날수 · 마지막 투구 · 연투)는 실제 등판 전부로 셈."""
    rows = []
    for s in seasons:
        a = app[app.season == s]
        drop_g = set(a.loc[a["경기뺌"], "game_id"])
        rel = a[a.role == "구원"].groupby(["team", "p"]).size()
        rel = rel[rel >= min_relief]
        games = a.drop_duplicates(["team", "game_id"])[["team", "game_id", "game_date"]].sort_values("game_date")
        ng = a.drop_duplicates(["team", "game_id"]).groupby("team").size()
        for (tm, p), _ in rel.items():
            mine = a[(a.p == p) & (a.team == tm)].sort_values("game_date")
            rp = len(mine) / ng[tm]                              # 그 투수의 시즌 등판 비율(기대값 기준)
            dates = pd.to_datetime(mine.game_date).tolist(); pcs = mine.투구.tolist(); exs = mine["뺌"].tolist()
            k = 0
            for g in games[games.team == tm].itertuples():
                d = pd.Timestamp(g.game_date)
                while k < len(dates) and dates[k] < d:
                    k += 1
                if k == 0:
                    continue
                days = (d - dates[k - 1]).days
                streak = 0
                j = k - 1
                while j > 0 and (dates[j] - dates[j - 1]).days == 1:
                    streak += 1; j -= 1
                appeared = k < len(dates) and dates[k] == d
                if g.game_id in drop_g or (appeared and exs[k]):      # 11-30 — 재료에서 뺀 경기 · 등판은 관측에서 뺌
                    continue
                rows.append((*_state(days, int(pcs[k - 1]), streak), int(appeared), rp))
    t = pd.DataFrame(rows, columns=["날수", "마지막 투구", "연투", "등판", "기대"])
    g = t.groupby(["날수", "마지막 투구", "연투"]).agg(등판=("등판", "sum"), 기대=("기대", "sum"), size=("등판", "size")).reset_index()
    g["mean"] = g["등판"] / g["size"]
    g["실제÷기대"] = g["등판"] / g["기대"]                  # 투수마다 평소 등판 비율로 나눔(자주 나오는 투수가 피로 칸에 많은 것을 걷어 냄)
    rest = g[g.날수 == "3일+"]
    base_ratio = float(rest["등판"].sum() / rest["기대"].sum())
    g["나올 수 있는 확률"] = (g["실제÷기대"] / base_ratio).clip(upper=1.0)
    base = float(t[t.날수 == "3일+"].등판.mean())
    return {(r.날수, r["마지막 투구"], r.연투): float(r["나올 수 있는 확률"]) for _, r in g.iterrows()}, g.round(3), float(base)


def sp_relief_rates(app_post, base):
    """포스트시즌 선발 자원(그 포스트시즌 선발 1번 이상)의 구원 등판 — 마지막 선발 뒤 날수별 비율 ÷ 불펜 기준 비율(≤ 1). 2일 이하 0."""
    rows = []
    app_post = app_post[app_post.game_id.map(is_ps)]
    for (s, tm), a in app_post.groupby(["season", "team"]):
        sps = set(a[a.role == "선발"].p)
        for g in a.drop_duplicates("game_id").sort_values("game_date").itertuples():
            for p in sps:
                h = a[(a.p == p) & (a.role == "선발") & (a.game_date < g.game_date)]
                if not len(h):
                    continue
                if ((a.game_id == g.game_id) & (a.p == p) & (a.role == "선발")).any():
                    continue
                days = (pd.Timestamp(g.game_date) - pd.Timestamp(h.game_date.max())).days
                rel = ((a.game_id == g.game_id) & (a.p == p) & (a.role == "구원")).any()
                rows.append((min(days, 6), int(rel)))
    t = pd.DataFrame(rows, columns=["날수", "구원"])
    g = t.groupby("날수").구원.agg(["mean", "size"])
    out = {int(d): (0.0 if d <= 2 else float(min(1.0, r["mean"] / base))) for d, r in g.iterrows()}
    return out, g.round(3)


# ============================================================ 2. 포스트시즌 교체 배율
def pull_odds(SEA_list, pa_post_list):
    """다른 시즌들의 포스트시즌 타석 — 정규시즌 교체표로 예측한 교체 확률의 승산에 c 를 곱해 '예측 교체 수 = 실제' 가 되는 c(선발 · 구원)."""
    from scipy.optimize import brentq
    out = {}
    for role in ("선발", "구원"):
        ps, ys = [], []
        for SEA, pp in zip(SEA_list, pa_post_list):
            pp = SS.mat_pitch(pp[pp.game_id.map(is_ps)])      # 11-30 — 제외 줄(경기째 · 등판전부 · 투구수만)은 강판 재료에서 뺌
            x = pp[pp.교체.notna() & (np.where(pp.pitcher_role.eq("선발"), "선발", "구원") == role)]
            for r in x.itertuples():
                gr = int(min(r.경기실점 + (r.runs or 0), 6)); ir = int(min(r.이닝실점 + (r.runs or 0), 4))
                v = SS.pull_v(SEA.pull, role, r.시작투구 + r.끝투수투구 + r.도중투구, gr, ir, int(r.이닝끝))[0]      # 11-26 — 엔진과 같은 표 읽기
                ps.append(min(max(v, 1e-4), 1 - 1e-4)); ys.append(r.교체)
        ps, ys = np.array(ps), np.array(ys)
        if not len(ps):
            out[role] = 1.0; continue
        lo = np.log(ps / (1 - ps))
        f = lambda lc: (1 / (1 + np.exp(-(lo + lc)))).sum() - ys.sum()
        out[role] = float(np.exp(brentq(f, -5, 5)))
    return out


ONBASE = {SS.IDX[o] for o in ("BB", "HBP", "1Bi", "1B", "2B", "3B", "HR", "4B")} | {SS.IBB}


def pull_cells(SEA_list, pa_post_list):
    """구원 교체 — 칸별 승산 배율(2026-10-16 사용자: 횟수만 맞추지 말고 어떤 상황에서 빨리 바꾸는지). 칸 = 이닝 끝 · (이닝 중) 직전 타석
    출루 · (이닝 중) 직전 타석 아웃. 다른 시즌 포스트시즌 구원 타석에서 칸마다 '예측 교체 수 = 실제' 로 맞춤.
    2024 ↔ 2025 교차 로그우도(10-16): 균일 배율 대비 +22.5 ± 7.4(경기 묶음 SE) — 후보 6개 중 1위(이닝 끝만 +14 · 주자 유무 +17 · 출루×득점권 +20)."""
    from scipy.optimize import brentq
    lo, y, cell = [], [], []
    for SEA, pp in zip(SEA_list, pa_post_list):
        pp = SS.mat_pitch(pp[pp.game_id.map(is_ps)])
        x = pp[pp.교체.notna() & ~pp.pitcher_role.eq("선발")]
        for r in x.itertuples():
            gr = int(min(r.경기실점 + (r.runs or 0), 6)); ir = int(min(r.이닝실점 + (r.runs or 0), 4))
            v = SS.pull_v(SEA.pull, "구원", r.시작투구 + r.끝투수투구 + r.도중투구, gr, ir, int(r.이닝끝))[0]
            v = min(max(v, 1e-4), 1 - 1e-4)
            lo.append(np.log(v / (1 - v))); y.append(r.교체)
            cell.append("끝" if int(r.이닝끝) else ("출루" if SS.IDX.get(r.oc, SS.IBB if r.oc == "IBB" else -1) in ONBASE else "아웃"))
    lo, y, cell = np.array(lo), np.array(y), np.array(cell)
    out = {}
    for c in ("끝", "출루", "아웃"):
        m = cell == c
        f = lambda lc: (1 / (1 + np.exp(-(lo[m] + lc)))).sum() - y[m].sum()
        out[c] = float(np.exp(brentq(f, -8, 8))) if m.any() and 0 < y[m].sum() < m.sum() else 1.0
    return out


def crisis_mask(inning, game_runs, s_after):
    """사용자 위기(10-16, 포스트시즌 선발): 1회 3실점 이상 · 2 ~ 3회 2실점 이상 · 4회부터 실점 무관 — 그리고 타석 뒤 득점권 주자."""
    th = np.where(inning <= 1, 3, np.where(inning <= 3, 2, 0))
    s = np.asarray(s_after)
    ok = (s != SS.OVER) & ~np.isnan(s.astype(float))
    risp = ok & ((np.nan_to_num(s.astype(float)).astype(int) % 8) & 6).astype(bool)
    return risp & (np.asarray(game_runs) >= th)


def crisis_odds(pa_reg, seasons):
    """선발 교체 — 정규시즌 교체표 예측 위에, 사용자 위기 칸 · 그 외 칸의 승산 배율(정규시즌 실측, '예측 교체 수 = 실제').
    포스트시즌만으로 잰 배율은 2024(빨리 바꿈) · 2025(정규시즌과 비슷)가 반대라 다른 시즌을 못 맞힘 → 표본 큰 정규시즌으로(10-16 검증)."""
    from scipy.optimize import brentq
    lo, y, cr = [], [], []
    for sn in seasons:
        x = SS.mat_pitch(pa_reg[(pa_reg.season == sn) & pa_reg.교체.notna() & pa_reg.pitcher_role.eq("선발")])      # 11-30 — 제외 줄 뺌
        if not len(x):
            continue
        tab = SS.pull_table(pa_reg[pa_reg.season == sn])
        r_ = x.runs.fillna(0)
        for row, rr in zip(x.itertuples(), r_):
            gr = int(min(row.경기실점 + rr, 6)); ir = int(min(row.이닝실점 + rr, 4))
            v = SS.pull_v(tab, "선발", row.시작투구 + row.끝투수투구 + row.도중투구, gr, ir, int(row.이닝끝))[0]
            v = min(max(v, 1e-4), 1 - 1e-4)
            lo.append(np.log(v / (1 - v)))
        y += list(x.교체)
        cr += list(crisis_mask(x.inning.to_numpy(), (x.경기실점 + r_).to_numpy(), x.s1.to_numpy()))
    lo, y, cr = np.array(lo), np.array(y), np.array(cr)
    out = {}
    for lab, m in (("위기", cr), ("그 외", ~cr)):
        f = lambda lc: (1 / (1 + np.exp(-(lo[m] + lc)))).sum() - y[m].sum()
        out[lab] = float(np.exp(brentq(f, -6, 6))) if m.any() else 1.0
    return out


# ============================================================ 3. 시뮬레이터 — 피로 · 포스트시즌 교체
class PSSim(RS.RunSim):
    """RunSim + 경기마다 쓸 수 있는 불펜 뽑기(피로) + 포스트시즌 교체 승산 배율."""
    def __init__(self, *a, avail=None, pull_c=None, crisis=None, shuffle=None, **kw):
        super().__init__(*a, **kw)
        self.avail = avail or {}            # {코드: 나올 수 있는 확률}
        self.shuffle = set(shuffle or ())   # 11-01 — 불펜 순서를 경기마다 무작위로 섞을 팀(마지막 경기 '선발 자원까지 전원 대기' 용). 비면 예전 그대로
        self.pull_c = pull_c or {}
        self.crisis = crisis                # {'위기': 배율, '그 외': 배율} — 선발 교체(사용자 위기 정의, 정규시즌 실측)
        self._hc, self._inn, self._ns = 0, 1, 0
        self._plog = None                   # 11-04 — 경기마다 투수 기록(최빈값 · 중앙값용). None = 안 모음(예전 그대로)

    def _half(self, *a, **kw):
        self._inn = self._hc // 2 + 1       # 반 이닝 순서 → 이닝
        self._hc += 1
        return super()._half(*a, **kw)

    def _trans(self, *a, **kw):
        out = super()._trans(*a, **kw)
        self._ns = out[0][0]                # 타석 뒤 상태(교체 판단에 씀)
        self._oc = a[0]                     # 타석 결과(구원 교체 칸 — 직전 타석 출루인가)
        return out

    def game(self, away, home, mode="bullpen"):
        out = self._game(away, home, mode)
        if self._plog is not None:          # 11-04 사용자 — 투수 표 최빈값 · 중앙값 · 평균: 이 경기 투수마다 한 줄(안 나오면 -1 그대로)
            g = self._gi; self._gi += 1
            for p, v in out[3].items():
                a = self._plog.get(p)
                if a is None:
                    a = self._plog[p] = np.full((self._plog_n, len(PLOG_COLS)), -1, np.int16)
                a[g] = plog_row(v)
        return out

    def _game(self, away, home, mode="bullpen"):
        self._hc = 0
        if mode != "bullpen" or not (self.avail or self.shuffle):
            return super().game(away, home, mode)
        keep = (away.pen, home.pen)
        rng = self.rng
        away.pen = [p for p in keep[0] if rng.random() < self.avail.get(p, 1.0)]
        home.pen = [p for p in keep[1] if rng.random() < self.avail.get(p, 1.0)]
        for side in (away, home):                                   # 11-01 — 지정한 팀만 경기마다 불펜 순서를 섞음(같은 seed 면 같은 순서)
            if side.team in self.shuffle:
                rng.shuffle(side.pen)
        try:
            return super().game(away, home, mode)
        finally:
            away.pen, home.pen = keep

    def _next_pitcher(self, side, used, next_batter):
        """다음 투수 — 불펜 순서대로, 다음 타자와 같은 손을 실측 확률(HAND_SAME)로 고름(10-16 사용자: 좌우 확실히, 실측 비율로).
        LG 2024 · 25 포스트시즌 14경기 시험: '무조건 같은 손' 대비 CRPS −0.017 ± 0.017(구분 안 됨, 실제에 더 가까운 규칙이라 채택)."""
        cand = [p for p in side.pen if p not in used]
        if not cand:
            return None
        bh = self.hb.get(next_batter, "R")
        if bh == "S":
            bh = SS.side_fixed(getattr(self, "V", None), next_batter) or "S"      # 11-27 사용자 — 선 쪽 고정 기간이면 고정된 쪽 타자로(아래 좌 / 우타 갈래, 난수는 똑같이 하나)
        if bh == "S":                                        # 11-26 사용자 — 스위치히터 앞: 좌타용 · 우타용 확률을 SWITCH_L : 1 − SWITCH_L 로 섞어 좌투가 나올 확률을 내고 난수 하나로(난수 횟수는 예전과 같음)
            pL = SS.SWITCH_L * HAND_SAME["L"] + (1 - SS.SWITCH_L) * (1 - HAND_SAME["R"])
            want = "L" if self.rng.random() < pL else "R"
            m = [p for p in cand if self.hp.get(p, "R") == want]
            return m[0] if m else cand[0]
        if bh not in ("L", "R"):
            return cand[0]
        want = bh if self.rng.random() < HAND_SAME[bh] else ("R" if bh == "L" else "L")
        m = [p for p in cand if self.hp.get(p, "R") == want]
        return m[0] if m else cand[0]

    def _pull_t(self, team, role, pc, gr, ir, ie, p=None):      # 11-17 — 엔진이 투수 코드를 넘김(PULL_P). 포스트시즌 옛 엔진은 투수별 강판을 안 씀(받기만)
        c = self.pull_c.get(role, 1.0)
        cells = self.pull_c.get("구원칸")
        if role == "구원" and cells:          # 칸별 배율(10-16) — 이닝 끝 · 직전 출루 · 직전 아웃
            c = cells["끝"] if ie else (cells["출루"] if getattr(self, "_oc", -1) in ONBASE else cells["아웃"])
        if role == "선발" and self.crisis:
            hit = bool(crisis_mask(np.array([self._inn]), np.array([gr]), np.array([self._ns]))[0])
            c = self.crisis["위기" if hit else "그 외"]
        if c == 1.0:
            return super()._pull_t(team, role, pc, gr, ir, ie)
        v, lt, b = SS.pull_v(self.pull, role, pc, gr, ir, ie)       # 11-26 — 정규시즌 엔진과 같은 표 읽기
        X = self.X
        if X is not None and 0 < v < 1 and 0 < lt < 1:
            sn = X["pull"].get((team, role, b, ie))
            if sn:
                tr = (sn[0] + X["pull_k"] * lt) / (sn[1] + X["pull_k"])
                o = RS._odds(v) * RS._odds(tr) / RS._odds(lt); v = o / (1 + o)
        if 0 < v < 1:
            o = RS._odds(v) * c; v = o / (1 + o)
        return self.rng.random() < v


HAND_SAME = {"L": 0.291, "R": 0.851}     # 구원 등판 때 다음 타자와 같은 손 투수 비율 — 정규시즌 2024 ~ 26 실측(1.7만 등판, 10-16).
                                          # 포스트시즌 2024 · 25 는 좌타 0.324 · 우타 0.831(275번) — 비슷. '무조건 같은 손' 대신 이 확률로.


def make_sim(SEA, S, seed, RR, X, stadium, avail, pull_c, crisis=None, shuffle=None, rules=None):
    """rules = `_4_ps_pull.Rules.game(...)` 결과(11-04 — 선발 교체 3칸 · 마무리 · 불펜 묶음). None 이면 예전 그대로."""
    c = SEA.cfg
    if isinstance(rules, dict) and rules.get("NEW") is not None:     # 11-17 — 포스트시즌 새 엔진(`_4_ps_new.NewRules` — 3번 엔진 + 포스트시즌 보정)
        return rules["NEW"].sim(SEA, S, seed, RR, X, stadium, rules)
    cls = PSSim
    if rules is not None:
        import _4_ps_pull as PP
        cls = PP.RuleSim
    sim = cls(S["V"], S["H"], SEA.E, SEA.T, SEA.q, SEA.pull, S["pl"], SEA.hb, SEA.hp, c["K_H2H"], max_inn=15, seed=seed,
              RR=RR, X=X, stadium=stadium, avail=avail, pull_c=pull_c, crisis=crisis, shuffle=shuffle, old_pitch=c.get("OLD_PITCH"))      # 11-30 — OLD_PITCH = 옛 표본 길 허용(5번 옛 운용 규칙 비교)
    return sim.set_rules(rules) if rules is not None else sim


# ============================================================ 4. 경기 · 시리즈
def round_of(gid):
    return ROUND_OF.get(str(gid)[:4], "기타")


def _fill(S, lineup, ent_bat):
    bench = [c for c in SS._rank_bat(S, ent_bat) if SS.has_rec(S, c, "b") and c not in lineup]
    out = []
    for c in lineup:
        if c is None or not SS.has_rec(S, c, "b"):
            c = bench.pop(0) if bench else c
        out.append(c)
    return out


def predicted_lineup(SEA, S, team, gid, ent, rule=None, LU=None):
    """① 예상 라인업 — 그 팀 포스트시즌 직전 경기의 실제 라인업, 없으면(첫 경기) rule 이 있으면 6번 0부 예측과 같은 첫 경기 규칙
    (`_4_ps_forecast.first_lineup(rule, LU)`, 10-27 사전점검 A-4 — 예측과 채점을 같은 규칙으로), 없으면 예전대로 정규시즌 마지막 20경기 자리별 최다.
    직전 경기는 포스트시즌 경기만(5위 결정전 제외, 10-27). 기록 없는 선수는 엔트리로."""
    g = SEA.games
    i = g.index[g.game_id == gid][0]
    prev = g.iloc[:i]
    prev = prev[((prev.home_team == team) | (prev.away_team == team)) & prev.game_id.map(is_ps)]
    if len(prev):
        lu, _, _ = SS.actual_side(SEA.pa, prev.game_id.iloc[-1], team)
        src = "직전 포스트시즌 경기"
    elif rule is not None:
        import _4_ps_forecast as FC
        bat = [c for c in ent.get("타자", []) if c not in ent.get("벤치", [])]
        lu, src = FC.first_lineup(SEA.pa, SEA.season, team, LU, bat, rule)
    else:
        lu = RS.last_lineup(SEA.pa, SEA.season, team, LAST_N)
        src = f"정규시즌 마지막 {LAST_N}경기 자리별 최다"
    lu = [c if c is None or c in ent.get("타자", []) or not ent.get("타자") else None for c in lu]
    return _fill(S, lu, ent.get("타자", [])), src


_CLOSE = {}


def close_freq(SEA, date):
    """그 시즌 정규시즌 date 전까지 — 팀 · 투수별 접전 구원 등판 수(7회 이후 · 등판 때 3점 차 이내). 10-16 불펜 순서."""
    k = (SEA.season, str(date))
    if k in _CLOSE:
        return _CLOSE[k]
    x = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < str(date))].sort_values(["game_id", "pa_no"])
    r = x.runs.fillna(0)
    br = r.groupby([x.game_id, x.bat_team]).cumsum() - r
    hb = x.is_home_bat.astype(bool)
    h = pd.Series(np.where(hb, br, np.nan), index=x.index).groupby(x.game_id).ffill().fillna(0)
    a = pd.Series(np.where(~hb, br, np.nan), index=x.index).groupby(x.game_id).ffill().fillna(0)
    st = x.assign(_d=(h - a).abs()).drop_duplicates(["game_id", "field_team", "pitcher_code"])
    st = st[(st.pitcher_role != "선발") & (st.inning >= 7) & (st._d <= 3)]
    out = st.groupby(["field_team", "pitcher_code"]).size().to_dict()
    _CLOSE[k] = out
    return out


def pen_for(SEA, S, team, starter, ent, sp_pool, app, date, fat, sp_rates, order="접전"):
    """불펜 후보 + 선발 자원(오늘 선발 제외) 뒤쪽 — 각자 그날 나올 수 있는 확률.
    order = '접전'(10-16 기본: 정규시즌 접전 구원 등판 순, 같으면 구원 빈도 순) · '빈도'(예전: 구원 빈도 순).
    LG 2024 · 25 포스트시즌 14경기 시험(실측 좌우와 함께): 빈도 순 대비 CRPS −0.003 ± 0.014(구분 안 됨), 지정 필승조 우선은 +0.037 ± 0.015(나쁨)."""
    fr = S["freq"]
    cf = close_freq(SEA, date) if order == "접전" else {}
    pit = [p for p in (ent.get("투수") or []) if p != starter and SS.has_rec(S, p, "p")]
    rel = sorted([p for p in pit if p not in sp_pool], key=lambda p: (-int(cf.get((team, p), 0)), -int(fr.get((team, p), 0))))
    sps = [p for p in pit if p in sp_pool]
    avail = {}
    for p in rel:
        avail[p] = fat.get(history_state(app, p, date), 1.0)
    for p in sps:
        h = app[(app.p == p) & (app.role == "선발") & (app.game_date < date)]
        d = (pd.Timestamp(date) - pd.Timestamp(h.game_date.max())).days if len(h) else 9
        avail[p] = sp_rates.get(min(d, 6), 0.0) if d > 2 else 0.0
    return rel + sps, avail


def rotation(SEA, team, date, app):
    """선발 순서 — 그 포스트시즌에 이미 나온 선발(순서대로) 뒤에 정규시즌 마지막 20경기 선발(많이 나온 순)."""
    ps = app[(app.team == team) & (app.role == "선발") & (app.game_date < date) & app.season.str.endswith("P")
             & app.game_id.map(is_ps)].sort_values("game_date")
    used = list(dict.fromkeys(ps.p))
    reg = app[(app.team == team) & (app.role == "선발") & (app.season == SEA.season)].sort_values("game_date")
    last = reg[reg.game_id.isin(list(dict.fromkeys(reg.game_id))[-LAST_N:])]
    rot = list(last.p.value_counts().index[:5])
    return used, rot


def series_prob(win_probs, need_a, need_b, tie_to_a=False):
    """남은 경기 승률(팀 A 기준, 무승부 확률 따로) 리스트 → A 시리즈 승리 확률. win_probs = [(pA, pTie)]."""
    from functools import lru_cache

    @lru_cache(None)
    def f(k, a, b):
        if a <= 0:
            return 1.0
        if b <= 0:
            return 0.0
        if k >= len(win_probs):
            return 0.5
        pa, pt = win_probs[k]
        pb = 1 - pa - pt
        if tie_to_a and pt > 0:                         # 와일드카드 — 무승부면 4위(A) 진출
            return pa * f(k + 1, a - 1, b) + pb * f(k + 1, a, b - 1) + pt * 1.0
        s = pa + pb
        return (pa * f(k + 1, a - 1, b) + pb * f(k + 1, a, b - 1)) / s if s > 0 else 0.5
    return f(0, need_a, need_b)


def play(SEA, S, RR, X, row_home, row_away, lh, la, sp_h, sp_a, pen_h, pen_a, avail, pull_c, stadium, n, seed, crisis=None, shuffle=None,
         plog=False, rules=None):
    """plog = True(11-04) — 경기마다 투수 기록을 모아 r['pit_games'] = {코드: (n, PLOG_STATS) int16, 안 나온 경기 -1}. 기본 False 는 예전 그대로.
    rules = `_4_ps_pull.Rules`(11-04) — 주면 선발 교체 3칸 · 마무리 규칙 · 불펜(이닝마다 나올 확률 비율로 한 명씩, 구원 피로 없음 —
    선발 자원 피로는 비율에). r['rules'] = 그 경기 불펜 후보 · 나올 확률 · 마무리. 기본 None 은 예전 그대로."""
    a = SS.Side(row_away, la, sp_a, pen_a)
    h = SS.Side(row_home, lh, sp_h, pen_h)
    rg = None
    if rules is not None:
        rg = rules.game({row_home: list(pen_h), row_away: list(pen_a)}, avail)
        if rg.get("bull"):                                  # 불펜 규칙이 있을 때만 구원 피로 없음(선발 자원 피로는 비율에)
            avail = {p: 1.0 for p in avail}
    sim = make_sim(SEA, S, seed, RR, X, stadium, avail, pull_c, crisis, shuffle, rules=rg)
    if plog:
        sim._plog, sim._plog_n, sim._gi = {}, n, 0
    r = RS.run_game(sim, a, h, "bullpen", n)
    if plog:
        r["pit_games"] = sim._plog
    if rg is not None:
        r["rules"] = {"bull": rg["bull"], "closer": rg["closer"]}
    return r


# 11-04 — 경기마다 투수 기록(아웃 · 실점 · 피안타 · 피홈런 · 볼넷·사구 · 삼진 · 투구)
PLOG_STATS = ("아웃", "실점", "피안타", "피홈런", "볼넷·사구", "삼진", "투구")
PLOG_COLS = PLOG_STATS + ("책임실점",)      # 11-25 — 경기마다 모으는 칸(끝 칸 = 책임 주자 기준 실점, 설정 RESP_RUNNER). 6번 투수 표는 PLOG_STATS 만 보여 줌
_PL_HIT = [SS.IDX[o] for o in ("1Bi", "1B", "2B", "3B", "HR", "4B")]


def plog_row(v):
    NO, IDX = SS.NO, SS.IDX
    return (v[NO + 1], v[NO + 2], v[_PL_HIT].sum(), v[IDX["HR"]] + v[IDX["4B"]], v[IDX["BB"]] + v[IDX["HBP"]] + v[NO],
            v[IDX["K"]] + v[IDX["K1B"]], v[NO + 3], v[NO + 4] if len(v) > NO + 4 else v[NO + 2])


def schedule_run(SEA, PA_reg, OPS, E_of, weights, fat, sp_rates, pull_c, n=5000, n_future=1000, log=print, seed=0, crisis=None):
    """그 시즌 포스트시즌을 일정대로 — 경기마다 ① 예상 라인업 · ② 실제 라인업(둘 다 예측 운용 + 피로) · ③ 복기(실제 운용) +
    그 경기 전 시리즈 승리 확률. 반환 팀-경기 · 단계 행 표."""
    app = pd.concat([appearances(SEA.pa)])
    rows = []
    G = SEA.games[SEA.games.game_id.map(is_ps)].copy()          # 5위 결정전은 포스트시즌이 아님 — 예측 · 채점 안 함
    G["라운드"] = G.game_id.map(round_of)
    for i, row in enumerate(G.itertuples(index=False)):
        gid, date, rd = row.game_id, row.game_date, row.라운드
        S = SEA.state(date)
        RR = RS.runner_rates(OPS, weights, upto=str(date).replace("-", ""), cur_season=SEA.season,
                             k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
        X = IND.extras(PA_reg, OPS, SEA, S, weights, date)
        ent = E_of(gid)
        sp_pool = set(app[(app.role == "선발") & (app.season == SEA.season)].groupby("p").size().loc[lambda s: s >= 5].index)
        lu_act = {t: SS.actual_side(SEA.pa, gid, t) for t in (row.home_team, row.away_team)}
        sp = {t: lu_act[t][1] for t in lu_act}
        pens, av = {}, {}
        for t in lu_act:
            pens[t], a_ = pen_for(SEA, S, t, sp[t], ent.get(t, {}), sp_pool, app, date, fat, sp_rates)
            av.update(a_)
        pred = {t: predicted_lineup(SEA, S, t, gid, ent.get(t, {})) for t in lu_act}
        act = {t: _fill(S, list(lu_act[t][0]), ent.get(t, {}).get("타자", [])) for t in lu_act}
        H, A = row.home_team, row.away_team
        res = {}
        res["① 예상 라인업"] = play(SEA, S, RR, X, H, A, pred[H][0], pred[A][0], sp[H], sp[A], pens[H], pens[A], av, pull_c,
                                 row.stadium, n, seed + i, crisis)
        res["② 실제 라인업"] = play(SEA, S, RR, X, H, A, act[H], act[A], sp[H], sp[A], pens[H], pens[A], av, pull_c,
                                 row.stadium, n, seed + i, crisis)
        a2, _ = SS.postgame_side(SEA, S, gid, A); h2, _ = SS.postgame_side(SEA, S, gid, H)
        res["③ 복기"] = RS.run_game(make_sim(SEA, S, seed + i, RR, X, row.stadium, {}, pull_c, crisis), a2, h2, "actual", n)
        # 시리즈 — 그 경기 전 상태
        ser = G[G.라운드 == rd]
        k = list(ser.game_id).index(gid)
        hi = ser.home_team.iloc[0]; lo_ = ser.away_team.iloc[0]
        done = ser.iloc[:k]
        wins = {hi: 0, lo_: 0}
        for d in done.itertuples(index=False):
            if d.final_home_score != d.final_away_score:
                w = d.home_team if d.final_home_score > d.final_away_score else d.away_team
                wins[w] = wins.get(w, 0) + 1
        need_hi, need_lo = WINS.get(rd, (1, 1))
        need_hi -= wins[hi]; need_lo -= wins[lo_]
        pat = home_pattern(rd, SEA.season)           # 10-27 — 한국시리즈 2024년까지 2-2-3
        used = {t: rotation(SEA, t, date, app) for t in (hi, lo_)}
        probs = []
        for j in range(need_hi + need_lo - 1):
            gno = k + j
            home_t = hi if (pat[gno] if gno < len(pat) else "H") == "H" else lo_
            away_t = lo_ if home_t == hi else hi
            if j == 0:
                r = res["① 예상 라인업"]
            else:
                def nxt(t):
                    u, rot = used[t]
                    seq = [p for p in rot if p in S["V"]["pit"]] or [sp[t]]
                    last = sp[t]
                    pos = seq.index(last) + 1 if last in seq else 0
                    return seq[(pos + j - 1) % len(seq)]
                sph, spa = nxt(home_t), nxt(away_t)
                r = play(SEA, S, RR, X, home_t, away_t, pred[home_t][0], pred[away_t][0], sph, spa,
                         [p for p in pens[home_t] if p != sph], [p for p in pens[away_t] if p != spa], av, pull_c,
                         row.stadium if home_t == H else None, n_future, seed + 1000 + i * 10 + j, crisis)
            hw = float((r["home"] > r["away"]).mean()); tie = float((r["home"] == r["away"]).mean())
            p_hi = hw if home_t == hi else 1 - hw - tie
            probs.append((p_hi, tie))
        p_series = series_prob(probs, need_hi, need_lo, tie_to_a=(rd == "와일드카드")) if need_hi > 0 and need_lo > 0 else np.nan
        # 실제 시리즈 승자 — 먼저 필요한 승수에 닿은 팀(와일드카드는 무승부면 4위)
        need0 = dict(zip((hi, lo_), WINS.get(rd, (1, 1))))
        cnt = {hi: 0, lo_: 0}; winner = None
        for d in ser.itertuples(index=False):
            if d.final_home_score == d.final_away_score:
                if rd == "와일드카드":
                    winner = hi; break
                continue
            w = d.home_team if d.final_home_score > d.final_away_score else d.away_team
            cnt[w] += 1
            if cnt[w] >= need0[w]:
                winner = w; break
        for stage, r in res.items():
            for tm, opp, side, mine, theirs, a_my, a_op in ((H, A, "홈", r["home"], r["away"], row.final_home_score, row.final_away_score),
                                                           (A, H, "원정", r["away"], r["home"], row.final_away_score, row.final_home_score)):
                w_, l_ = int((mine > theirs).sum()), int((mine < theirs).sum())
                d = np.bincount(mine.astype(int))
                y = int(a_my)
                pr = (d[y] if y < len(d) else 0) / max(d.sum(), 1)
                rows.append({"시즌": SEA.season, "game_id": gid, "날짜": date, "라운드": rd, "차전": k + 1, "팀": tm, "상대": opp,
                             "홈원정": side, "단계": stage, "투수운용": "실제 운용" if stage == "③ 복기" else "예측 운용",
                             "예상득점": round(float(mine.mean()), 3), "예상실점": round(float(theirs.mean()), 3),
                             "중앙값득점": float(np.median(mine)), "승률": round(w_ / max(w_ + l_, 1), 4),
                             "실제득점": y, "실제실점": int(a_op), "로그점수": float(np.log(max(pr, 1e-3))),
                             "CRPS": crps(mine, y),
                             "라인업 출처": pred[tm][1] if stage == "① 예상 라인업" else "",
                             "시리즈 승리확률(경기 전)": (p_series if tm == hi else 1 - p_series) if stage == "① 예상 라인업" else np.nan,
                             "시리즈 실제 승자": winner, "분포": "|".join(str(int(v)) for v in d), "n_sims": int(n)})
        if log:
            log(f"  {SEA.season} {rd} {k + 1}차전 {A}@{H} · 시리즈 {hi} 승리확률 {p_series:.3f}")
    return pd.DataFrame(rows)


def crps(sims, y):
    """CRPS = E|X − y| − ½ E|X − X'| (시뮬레이션 득점 표본, 정렬해 정확히)."""
    s = np.sort(np.asarray(sims, float))
    n = len(s)
    i = np.arange(1, n + 1)
    return float(np.abs(s - y).mean() - (2 * i - n - 1).dot(s) / n ** 2)

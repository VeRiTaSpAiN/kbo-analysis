"""
공 하나씩 — 타석을 카운트(볼 0~3 · 스트라이크 0~2)로 굴려 투구 하나하나의 결과와 투구 수를 만듦 (11-17 사용자)
=====================================================================================================
사용자 11-17 「그 던진 공 하나하나에 결과도 있으면 좋겠다」 → 설정 PITCH_SEQ.
  · 공 하나의 결과 = 볼(B) · 루킹 스트라이크(C) · 헛스윙(W) · 파울(F) · 몸에 맞는 공(H) · 타격(X) 여섯 칸.
    볼 넷 → 볼넷, 스트라이크 셋 → 삼진(2스트라이크 파울은 카운트 그대로), H → 몸에 맞는 공, X → 인플레이(안타 · 아웃 · 홈런).
  · 카운트마다 리그 확률(L) × 투수 성향 × 타자 성향(그 칸을 리그 기대보다 얼마나 많이 · 적게 — 공 K_TEND 개만큼 리그 쪽으로 수축).
  · **(가) 보정 — 엔진 타석 결과는 그대로**(사용자 11-17 선택): 맞대결마다 볼 · 스트라이크(C+W) · 몸에 맞는 공 세 배율을 맞춰
    카운트를 굴려 나오는 삼진 · 볼넷 · 사구 · 인플레이 확률이 엔진 맞대결 확률(`_cum`)과 정확히 같게 함(12칸 흡수 확률을 정확히 계산).
    그다음 엔진이 타석 결과를 뽑은 뒤, 그 결과로 끝나는 공 순서를 그 맞대결 카운트 확률로 뽑음(조건부 경로 — h 변환).
    → 8번 거울 시험 · 수축 시험으로 맞춘 타석 결과는 바뀌지 않고, 투구 수가 결과와 이어짐(볼넷은 길고 초구 타격은 짧음).
  · (나) 보정 없음 — 카운트 모델이 결과까지 정함(`forward`) — 시험용(`_k27` 시험, 엔진에는 안 씀).
고의4구(IBB)는 예전 그대로(투구 수 표본) — 자동 고의4구는 공을 안 던짐.
재료 = 원본 투구 기록(`raw`, kbo_all_regular — 공 한 줄) + 엔진 타석표(oc) — `rows(raw, pa)`.
"""
import bisect
import math

import numpy as np
import pandas as pd

CATS = ("B", "C", "W", "F", "H", "X")
CI = {c: i for i, c in enumerate(CATS)}
CLASSES = ("K", "BB", "HBP", "BIP")
NS = 12                                   # 카운트 칸 = 볼 × 3 + 스트라이크
K_TEND = 200                              # 성향 수축(공 수) — `_k27/pseq_k.py` 2026 채점으로 고름
SEASON_W = (1.0, 0.7, 0.49)               # 올해(그 날짜 전) · 전년도 · 전전년도 무게
ROWS = None                               # 엔진이 쓰는 공 한 줄 표 — 노트북 3부가 `PSQ.ROWS = PSQ.rows(원본, PA)` 로 넣음(설정 PITCH_SEQ)
_RES = {"볼": "B", "스트라이크": "C", "헛스윙": "W", "번트헛스윙": "W", "파울": "F", "번트파울": "F", "타격": "X"}
_CLS = {"K": "K", "K1B": "K", "BB": "BB", "HBP": "HBP"}


def rows(raw, pa):
    """공 한 줄 표 — (game_id, pa_no, season, game_date, batter_code, pitcher_code, b, s, cat). 타석 결과(oc)가 없는 타석 · 고의4구는 뺌.
    마지막 공의 칸은 타석 결과로 정함(삼진인데 파울로 적힌 공 = 파울팁 · 번트 파울 → 헛스윙, 볼넷 → 볼, 사구 → H, 인플레이 → X).
    11-30 사용자 — 타석표의 `엔진제외_범위` 가 경기째 · 등판전부인 타석의 공은 뺌(배우는 재료 `_4_season_sim.mat` 과 같은 기준 — 칸이 없는 옛 타석표면 멈춤).
    12-01 사용자 — '투구수만' 타석의 공은 넣음(헤드샷 퇴장 전까지 실제로 던진 공 · 헤드샷 타석의 공 포함 — 이 표는 공 하나의 결과 성향을 배우는 재료).
      '투구수만' 줄을 빼는 곳은 강판 시점을 배우는 쪽(`_4_season_sim.mat_pitch` — 강판 표 · 팀 강판 · 투수별 강판 · 강판 이닝)뿐. 저장 열쇠에 `_4_ver.exc_stamp()` 를 넣을 것."""
    if "엔진제외_범위" not in pa.columns:
        raise KeyError("타석표에 '엔진제외_범위' 칸이 없습니다 — 11-30 뒤의 `_4_season_sim.pa_table` 로 다시 만든 타석표가 필요합니다")
    pa = pa[~pa["엔진제외_범위"].isin(("경기째", "등판전부"))]
    p = pa[["game_id", "pa_no", "oc", "season", "game_date", "batter_code", "pitcher_code", "IBB볼넷"]]
    d = raw[["game_id", "pa_no", "pitch_seq", "balls", "strikes", "pitch_result"]].merge(p, on=["game_id", "pa_no"], how="inner")
    d = d[d.oc.notna() & (d.oc != "IBB") & ~d["IBB볼넷"].astype(bool)]      # 12-02 검토 — 볼넷으로 센 2-0 · 3-0 · 3-1 고의4구도 뺌(마지막 공이 실제 볼이 아님)
    d = d.sort_values(["game_id", "pa_no", "pitch_seq"])
    cls = d.oc.map(_CLS).fillna("BIP")
    last = ~d.duplicated(["game_id", "pa_no"], keep="last")
    cat = d.pitch_result.map(_RES)
    lc = np.select([cls.eq("BB"), cls.eq("HBP"), cls.eq("BIP"), cls.eq("K") & cat.eq("C")], ["B", "H", "X", "C"], "W")
    cat = cat.where(~last, pd.Series(lc, index=d.index))
    # 원본의 볼 · 스트라이크 칸은 그 공을 던진 **뒤** 카운트 → 던지기 전 카운트 = 같은 타석 앞 공의 값(첫 공 0-0)
    g = d.groupby(["game_id", "pa_no"], sort=False)
    b = pd.to_numeric(g.balls.shift(1), errors="coerce").fillna(0).astype(int).clip(0, 3)
    s = pd.to_numeric(g.strikes.shift(1), errors="coerce").fillna(0).astype(int).clip(0, 2)
    bad = ((~last) & cat.isin(["X", "H"])) | (last & cat.eq("B") & (b < 3)) | (last & cat.isin(["C", "W"]) & (s < 2)) | cat.isna()
    key = d.game_id.astype(str) + "_" + d.pa_no.astype(str)
    ok = ~key.isin(set(key[bad]))
    out = pd.DataFrame({"game_id": d.game_id, "pa_no": d.pa_no, "season": d.season.astype(str), "game_date": d.game_date.astype(str),
                        "batter_code": d.batter_code.astype(int), "pitcher_code": d.pitcher_code.astype(int),
                        "st": (b * 3 + s).astype(int), "cat": cat.map(CI)})[ok]
    return out.reset_index(drop=True)


def league(R):
    """카운트 × 칸 리그 확률 (12, 6)."""
    M = np.zeros((NS, 6))
    np.add.at(M, (R.st.values, R.cat.values.astype(int)), 1.0)
    M += 0.5
    return M / M.sum(1, keepdims=True)


class Tables:
    """투수 · 타자 성향 표. R = `rows`, season = 그 시즌, seasons = [올해, 전년도, 전전년도].
    리그 확률은 전년도 · 전전년도(올해 안 씀 — 시즌 중에 흔들리지 않게). 성향은 올해 그 날짜 전까지 + 앞 시즌(무게 SEASON_W)."""

    def __init__(self, R, season, k=K_TEND):
        self.season, self.k = str(season), k
        s = [self.season, str(int(season) - 1), str(int(season) - 2)]
        R = R[R.season.isin(s)]
        prev = R[R.season != self.season]
        self.L = league(prev if len(prev) else R)
        self.Lbar = np.bincount(prev.cat.values.astype(int) if len(prev) else R.cat.values.astype(int), minlength=6).astype(float)
        self.Lbar /= self.Lbar.sum()
        E = self.L[R.st.values]                                       # 공마다 리그 기대 (n, 6)
        O = np.eye(6)[R.cat.values.astype(int)]
        w = R.season.map({s[0]: SEASON_W[0], s[1]: SEASON_W[1], s[2]: SEASON_W[2]}).values.astype(float)[:, None]
        self._t = {}
        for who, col in (("p", "pitcher_code"), ("b", "batter_code")):
            g = pd.DataFrame(np.hstack([O * w, E * w]), columns=[f"o{i}" for i in range(6)] + [f"e{i}" for i in range(6)])
            g["code"] = R[col].values; g["cur"] = (R.season == self.season).values; g["d"] = R.game_date.values
            base = g[~g.cur].groupby("code")[g.columns[:12]].sum()
            cur = g[g.cur].groupby(["code", "d"])[g.columns[:12]].sum().sort_index()
            tab = {}
            for c, x in base.iterrows():
                tab[int(c)] = (np.array([], dtype=object), np.zeros((0, 12)), x.values)
            for c, x in cur.groupby(level=0):
                ds = x.index.get_level_values(1).values.astype(str)
                tab[int(c)] = (ds, np.cumsum(x.values, 0), tab.get(int(c), (None, None, np.zeros(12)))[2])
            self._t[who] = tab

    def ratio(self, who, code, date):
        """그 선수 칸별 성향(리그 기대 대비 배율) — date 전날까지."""
        v = self._t[who].get(int(code))
        if v is None:
            return np.ones(6)
        ds, cum, base = v
        tot = base.copy()
        if len(ds):
            i = int(np.searchsorted(ds, str(date)[:10], side="left"))
            if i:
                tot = tot + cum[i - 1]
        o, e = tot[:6], tot[6:]
        kk = self.k * self.Lbar
        return (o + kk) / (e + kk)

    def view(self, date):
        return View(self, date)


def _next(st, c):
    """카운트 칸 st 에서 칸 c 다음 — (다음 칸, 흡수 결과 번호 또는 −1)."""
    b, s = divmod(st, 3)
    if c == 0:
        return (-1, 1) if b == 3 else (st + 3, -1)
    if c in (1, 2):
        return (-1, 0) if s == 2 else (st + 1, -1)
    if c == 3:
        return (st, -1) if s == 2 else (st + 1, -1)
    if c == 4:
        return (-1, 2)
    return (-1, 3)


_NX = [[_next(st, c) for c in range(6)] for st in range(NS)]
_ORDER = sorted(range(NS), key=lambda st: (-(st // 3), -(st % 3)))     # 볼 · 스트라이크 많은 칸부터(뒤 칸이 먼저 풀림)


def absorb(q):
    """q = (12, 6) 칸별 확률 → h (12, 4) — 그 카운트에서 각 결과(삼진 · 볼넷 · 사구 · 인플레이)로 끝날 확률."""
    h = np.zeros((NS, 4))
    for st in _ORDER:
        acc = np.zeros(4); loop = 0.0
        for c in range(6):
            nx, ab = _NX[st][c]
            if ab >= 0:
                acc[ab] += q[st, c]
            elif nx == st:
                loop += q[st, c]
            else:
                acc += q[st, c] * h[nx]
        h[st] = acc / (1.0 - loop)
    return h


def _q(base, a):
    q = base.copy()
    q[:, 0] *= math.exp(a[0]); q[:, 1:3] *= math.exp(a[1]); q[:, 4] *= math.exp(a[2])
    return q / q.sum(1, keepdims=True)


def calibrate(base, target, it=12):
    """볼 · 스트라이크 · 사구 배율(로그) 셋을 맞춰 0-0 흡수 확률(삼진 · 볼넷 · 사구)이 target 과 같게. 반환 (q, h)."""
    a = np.zeros(3)
    tg = np.log(np.maximum(np.asarray(target[:3], float), 1e-6))
    for _ in range(it):
        q = _q(base, a); h = absorb(q)
        f = np.log(np.maximum(h[0, :3], 1e-9)) - tg
        if np.abs(f).max() < 1e-6:
            return q, h
        J = np.zeros((3, 3))
        for j in range(3):
            a2 = a.copy(); a2[j] += 1e-4
            J[:, j] = (np.log(np.maximum(absorb(_q(base, a2))[0, :3], 1e-9)) - tg - f) / 1e-4
        try:
            a = a - np.linalg.solve(J, f)
        except np.linalg.LinAlgError:
            break
        a = np.clip(a, -4, 4)
    q = _q(base, a)
    return q, absorb(q)


def walk(cum, rng):
    """결과 하나의 조건부 경로 누적표(`View.matchup(…)[2][k]`)를 따라 공 순서를 뽑음 — `View.path` 의 뽑는 부분(11-26 떼어 냄, 난수 쓰는 순서 그대로)."""
    st, out = 0, []
    for _ in range(60):
        t = cum[st]
        if t is None:
            break
        c = min(bisect.bisect_right(t, rng.random()), 5)
        out.append(c)
        nx, ab = _NX[st][c]
        if ab >= 0:
            return out
        st = nx
    return out or [5]


class View:
    """한 날짜의 성향 · 맞대결 캐시 — 엔진(X['pseq'])이 씀."""

    def __init__(self, T, date):
        self.T, self.date = T, date
        self._r = {}
        self._m = {}

    def _ratio(self, who, code):
        key = (who, code)
        v = self._r.get(key)
        if v is None:
            v = self.T.ratio(who, code, self.date); self._r[key] = v
        return v

    def base(self, b, p):
        q = self.T.L * self._ratio("p", p) * self._ratio("b", b)
        return q / q.sum(1, keepdims=True)

    def matchup(self, b, p, target):
        """(가) — target = (삼진, 볼넷, 사구, 인플레이) 확률. 결과별 조건부 경로 누적표를 캐시."""
        key = (b, p, tuple(np.round(target, 6)))
        m = self._m.get(key)
        if m is None:
            q, h = calibrate(self.base(b, p), target)
            cum = []
            for k in range(4):
                tab = []
                for st in range(NS):
                    w = np.zeros(6)
                    for c in range(6):
                        nx, ab = _NX[st][c]
                        w[c] = q[st, c] * ((1.0 if ab == k else 0.0) if ab >= 0 else h[nx, k])
                    s = w.sum()
                    tab.append(np.cumsum(w / s).tolist() if s > 0 else None)
                cum.append(tab)
            m = (q, h, cum); self._m[key] = m
        return m

    def path(self, b, p, target, k, rng):
        """결과 k(0 삼진 · 1 볼넷 · 2 사구 · 3 인플레이)로 끝나는 공 순서(칸 번호 목록)."""
        return walk(self.matchup(b, p, target)[2][k], rng)

    def forward(self, b, p):
        """(나) — 보정 없이 카운트 모델만으로 0-0 흡수 확률(삼진 · 볼넷 · 사구 · 인플레이)."""
        return absorb(self.base(b, p))[0]


def target_of(v, IDX):
    """엔진 결과 벡터(13칸, 고의4구 없음) → (삼진, 볼넷, 사구, 인플레이)."""
    k = v[IDX["K"]] + v[IDX["K1B"]]; bb = v[IDX["BB"]]; hb = v[IDX["HBP"]]
    t = np.array([k, bb, hb, max(1.0 - k - bb - hb, 1e-6)])
    return t / t.sum()


def cls_of(oc_name):
    return {"K": 0, "K1B": 0, "BB": 1, "HBP": 2}.get(oc_name, 3)

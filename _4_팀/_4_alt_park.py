"""
2027 잠실 대체구장(잠실 주경기장 개조) 구장 배율 — 7번 (11-16)
==========================================================
사용자 11-16 「잠실구장 값에서 좌우 크기만 다르게」.
- 규격(서울신문 2026-07-15): 좌우 95m · 중앙 124m(옛 잠실 약 100 · 125m), 좌우가 짧아진 만큼 펜스를 높일 예정(높이 미공개), 외야석 없음.
- 출발값 = 옛 잠실 구장 배율 그대로, **홈런 칸만** 좌 · 우 방향 몫을 바꿈:
    홈런 배율 × (1 + 좌우 몫 × (좌우 홈런 비 − 1))
    좌우 몫 = 옛 잠실 홈런 중 '좌익수 · 우익수 뒤' 방향 비율 0.746(2024 ~ 26 잠실 홈런 590개)
    좌우 홈런 비 = 좌우 95m 구장(문학 · 사직)의 좌 · 우익수 방향 외야 뜬공 · 직선 · 장타 중 홈런 비율 ÷ 잠실 같은 비율
                = 0.1204(4,702개) ÷ 0.0935(4,708개) = 1.29(2024 ~ 26). 사직(담장 높음) 1.08 · 문학(담장 낮음) 1.51 의 가운데.
  → 홈런 배율 × 1.216. 나머지 칸(안타 · 2루타 · 삼진 …)은 옛 잠실 그대로. 펜스 높이가 공개되면 CORNER_HR 을 다시 정함.
- 2027 경기가 쌓이면: 대체구장 실제 ÷ 예측을 출발값 쪽으로 K_PARK(`_4_season_ind`, 16,000타석) 분량 수축해 섞음(다른 구장과 같은 세기).
- 원본 구장 이름이 2027 에도 '잠실' 이면 SINCE 시즌부터 '잠실(대체)' 로 바꿔 셈(옛 잠실과 섞이지 않게).
"""
import numpy as np

import _4_season_sim as SS
import _4_season_ind as IND
import _4_par_games as PAR      # 11-28 — 동시 계산 자식용 X(아래 XofAlt)

ALT, FROM, SINCE = "잠실(대체)", "잠실", "2027"
CORNER_SHARE = 0.746         # 옛 잠실 홈런 중 좌 · 우익수 방향
CORNER_HR = 1.29             # 좌우 95m 구장 ÷ 잠실 — 좌 · 우익수 방향 외야 타구 중 홈런 비율(2024 ~ 26)
HR_MULT = 1 + CORNER_SHARE * (CORNER_HR - 1)


def name(stadium, season):
    """그 시즌 경기의 구장 이름 — SINCE 시즌부터 '잠실' → '잠실(대체)'."""
    return ALT if (stadium == FROM and str(season) >= SINCE) else stadium


def rename(pa):
    """타석표 사본 — SINCE 시즌부터 '잠실' 구장을 '잠실(대체)' 로."""
    m = (pa.stadium == FROM) & (pa.season.astype(str) >= SINCE)
    if not m.any():
        return pa
    pa = pa.copy()
    pa.loc[m, "stadium"] = ALT
    return pa


def prior(park_old):
    """출발값 — 옛 잠실 배율에서 홈런 칸만 바꿈."""
    v = np.array(park_old, dtype=float).copy()
    v[SS.IDX["HR"]] *= HR_MULT
    return v


def add(X, PA, SEA, S, weights, date):
    """X['park'] 에 '잠실(대체)' 를 넣음(그 날짜 전까지 대체구장 타석을 출발값 쪽으로 수축). X 를 그 자리에서 고쳐 돌려줌."""
    pk = X.get("park") or {}
    if FROM not in pk:
        return X
    P = prior(pk[FROM])
    season = SEA.season
    keep = (PA.stadium == ALT) & PA.season.isin(list(weights)) & ((PA.season != season) | (PA.game_date < str(date)))
    h = PA[keep]
    pred = IND._hist_pred(h, S["V"], SEA.E["plat"]) if len(h) else None
    if pred is None:
        pk[ALT] = P
    else:
        _, v, y = pred
        o, e = y.sum(0), v.sum(0); n = e.sum()
        den = e + IND.K_PARK * e / n
        pk[ALT] = np.where(den > 0, (o + IND.K_PARK * e / n * P) / np.where(den > 0, den, 1.0), P)
    X["park"] = pk
    return X


# ============================================================ 동시 계산 자식에도 대체구장 배율 (11-28 사용자 — 7번 8부 복기 · 9부 ③ ④)
class XofAlt(PAR.Xof):
    """`_4_par_games.Xof`(자식 프로세스용 X 계산) + `add`(잠실 대체구장 배율) — 7번 노트북 `X_OF = lambda d, S: ALTP.add(IND.extras(...), ...)` 와 같은 값.
    spawn 자식에는 노트북의 람다 · 바꿔치기가 안 가므로 이 클래스를 넘김(자식이 이 모듈을 불러 씀). 노트북 X_OF 와 첫 경기에서 글자까지 같은지
    `cached_parallel` 이 확인(다르면 예전처럼 하나씩). 2026 이하는 `add` 가 안 쓰이는 칸만 더함."""
    def __call__(self, d, S):
        return add(super().__call__(d, S), self.PAX, self.SEA, S, self.RUN_W, d)


def swaps_for(OPS, RUN_W, season, run_k, PA, SEA):
    """`_4_par_games.swaps_for` 와 같고 X_of 만 `XofAlt` — 7번 코드 셀 9 · 14 · 15 가 씀(3 · 8번은 `PAR.swaps_for` 그대로)."""
    sw = PAR.swaps_for(OPS, RUN_W, season, run_k, PA, SEA)
    x = sw["X_of"]
    return {**sw, "X_of": XofAlt(x.PAX, x.OPS, x.SEA, x.RUN_W)}

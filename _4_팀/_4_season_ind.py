"""
3번 엔진 — 리그 평균으로 남아 있던 부분을 선수 · 팀 · 구장 개인 값으로 (2026-10-16 사용자: '엔진에서 리그 평균값은 쓰지 말 것')
=========================================================================================================================
`_4_season_run.RunSim` 에 `X`(이 모듈의 `extras`)를 주면 아래가 켜집니다. X 를 안 주면(7번 등) 예전과 같음.

| 항목 | 예전 | 지금 | 수축 k (2026 검증 — 2024 · 25 + 2026 그달 전까지로 추정, 그달 사건을 로그우도로 채점) |
|---|---|---|---|
| 병살 | 리그 전이 | **타자** 땅볼 병살률(1루 주자 · 2아웃 전 땅볼 중 병살) | 공개본에서 뺌 (리그 대비 +35) |
| 땅볼 진루 | 리그 전이 | **주자** 2루→3루(`g23_free`) · 3루→홈(`g34_free`) | 공개본에서 뺌 (+0 · +2) |
| 외야 뜬공 1루 주자 태그업 | 리그 | **주자** `t12` | 공개본에서 뺌 (+0) |
| 내야 뜬공 태그업 · 희생플라이 | 리그 | **주자** `tag23_i` · `sac_fly_i` | 공개본에서 뺌 (+0) |
| 고의4구 | 상태별 리그 비율 | 상태별 비율 × **타자** 고의4구 승산비 | 공개본에서 뺌 (+22) |
| 좌우 | 손 조합 리그 배율 | 리그 배율 × **투수** 개인 좌우 × **타자** 개인 좌우 | 투수 공개본에서 뺌 (+17) · 타자 공개본에서 뺌 (−1, 사실상 0) |
| 홈 | 리그 홈 · 원정 배율 | **구장** 배율(양 팀 — 실제 − 예측 잔차, 3시즌) | 공개본에서 뺌 (+12) |
| 투수 교체 | 10개 팀 합친 표 | 리그 칸 확률 × **팀**(그 시즌 그 경기 전까지) 큰 칸 승산비 | 공개본에서 뺌 (+54) |
| 투수 교체(11-17, 설정 PULL_P) | 위 그대로 | 위 × **투수 본인** 승산비 — 배율 + 기울기(선발: 투구 수 · 경기 실점, 구원: 이닝 끝 · 투구 수) | 아래 `pull_pitcher` |
| 투구 수 | PITCH_K 타석 미만이면 리그 | 본인 + 리그를 n : PITCH_K 로 섞음(값은 공개본에서 뺌) | — |

가능 타구(11-10 사용자 — 설정 BALL_DIR, 3번): 병살 · 진루를 '결과' 가 아니라 '타구 성질' 로
  사용자 가치관: 실책만이 아니라 병살타 · 희생플라이 · 진루타도 상황이 만든 변수 → 땅볼 · 뜬공이 병살 / 진루가 가능한 타구였는지로 확률을 매김.
  2026 까지는 타구 추적이 없어 **잡은 야수**(문자중계 글)로 정의: 타자의 가능 확률 = Σ_야수 (타자의 그 야수 쪽 타구 비율) × (그 야수 타구의 리그 결과 비율).
    타자 야수 분포는 **모든** 땅볼 / 외야 뜬공(주자 없을 때 포함)에서 — 리그 분포로 BALL_K_DIST 타구만큼 수축, 그 상황의 리그 분포로 기울기만 옮김.
    지난 시즌은 BALL_LAMⁿ 무게(있는 만큼), 올해는 전날까지. 2027 부터는 사용자가 직접 본 판정이 야수 위치를 대신함(직접수정 체계).
  엔진에 넣는 곳(시험에서 이득이 있던 세 항목만)
    병살(1루 주자 · 2아웃 전 땅볼)     타자 값 = (실제 병살 + BALL_K_ACT × 가능 병살률) ÷ (기회 + BALL_K_ACT) — 기준점이 리그 → 가능(예전 · 리그)
    땅볼 2루→3루(주자 2루만)          주자 승산비(예전 그대로, k 가 커서 거의 리그) × **타자** 가능 진루 승산비
    외야 뜬공 2루→3루(3루 빔)         주자 승산비(예전 그대로) × **타자** 가능 진루 승산비
    단타 1루→3루(2루 빔)              주자 승산비(예전 그대로) × **타자** 가능 진루 승산비 — 타자의 모든 단타 방향(11칸) 분포 × 방향별 리그 진루 비율
                                      (우익수 오른쪽 0.79 · 우중간 0.70 · 중견수 오른쪽 0.62 · 우익수 0.33 · 중견수 0.24 · 좌익수 0.12). 시험 +25 ± 5(상한 +650).
    땅볼 3루→홈 · 희생플라이는 야수 방향으로 안 갈려(+2 · 0) 넣지 않음 — 얕은 / 깊은 타구는 2027 직접 판정 몫.
  11-10 사용자 방침 — 2027 부터는 **이중평가**: 여기 넣은 항목(병살 · 땅볼 2→3루 · 뜬공 2→3루 · 단타 1→3루)과 방향만으로 안 갈리는 항목(단타 2→홈 · 2루타 1→홈 ·
    땅볼 3→홈 · 선행주자 아웃)은 야수 위치 / 방향 값 + 사용자가 직접 본 판정을 같이 씀. 갈림이 없던 항목(희생플라이 · 뜬공 1→2루 등)은 사용자 직접 판단만.
    시뮬레이션은 실책이 없다고 봄(ERRORS_AS_OUTS — 실책 출루 = 타자 아웃, 예전 그대로).
  11-10 클라우드 시험(2022 ~ 2026, 2024 · 25 · 26 주 단위 전날까지, 2아웃 전 땅볼 · 외야 뜬공 13,923개, 상황별 리그 비율 대비 로그우도 ± 경기 묶음 SE):
    항목                가능만        실제 개인만    가능 + 실제    (타구를 본 뒤 = 상한)
    땅볼 병살 6,681     +39 ± 4      +80 ± 9       +92 ± 10      +171
    땅볼 2루→3루 1,378  +70 ± 7      +19 ± 2       +74 ± 7       +301
    뜬공 2루→3루 2,239  +8 ± 2       +5 ± 3        +10 ± 4       +127
    전체 13,923         +119 ± 8     +104 ± 10     +178 ± 14     +694
    야수별 리그 비율(5시즌): 병살 유격 0.53 · 2루 0.42 · 3루 0.43 · 1루 0.23 · 투수 0.26 / 땅볼 2→3루 1루 0.97 · 2루 0.95 · 유격 0.50 · 투수 0.49 · 3루 0.20
                            / 뜬공 2→3루 우익 0.44 · 중견 0.37 · 좌익 0.09.  반쪽(홀 · 짝 경기) 상관: 실제 병살률 0.30 · 가능 병살률 0.84.
  짚을 점: 이 두 수축 세기는 격자로 고른 값이 아님(부풀려지지 않았지만 최적도 아님). 타자 타구 승산비와 주자 승산비를 곱하는 것은 따로 시험하지 않음
    (두 승산비가 서로 독립이라 가정 — 땅볼 2→3루는 주자 k 가 커서 사실상 타자 쪽만).

복기(그 경기 성적 replay)의 타구 성질(11-10 사용자) — "복기도 변수 제거. 병살타는 병살 가능타로, 희생플라이는 희생 가능타로"
  타구마다 성질(병살 / 진루 / 득점이 가능한 타구였나)을 붙이고, 시뮬이 만난 상황에 그 성질을 적용 — 실제로 병살타였어도 시뮬에서 주자가 없으면 그냥 땅볼,
  주자 없던 땅볼이 병살 가능 타구였으면 시뮬에서 1루 주자가 있을 때 병살.
    ① 실제 경기에서 그 항목 상황이었으면 실제 결과가 곧 판정(타석표 `성질항목` · `성질값`)  ② 아니면 잡은 야수 · 안타 방향별 리그 비율(`ball_rates`)
    ③ 2027 부터 ② 자리에 사용자 직접 판정. 항목 = 병살 · 땅볼 3→홈 · 땅볼 2→3루 · 희생플라이 · 뜬공 2→3루 · 단타 1→3루 · 단타 2→홈 · 2루타 1→홈.
  11-10 클라우드 시험(2022 ~ 2026 전 팀-경기 7,198, 실제 결과 차례 그대로 60번씩, 실제 득점과 비교): 리그 전이 상관 0.887 · RMSE 1.62 →
    ① + ② 상관 0.905 · RMSE 1.51(다섯 시즌 모두). ② 만(실제 판정을 안 쓰고 전부 비율로) 0.887 · 1.63 — 이득은 ① 에서 옴.
    복기 − 실제 평균 −0.36(실책 · 폭투 등으로 난 점수가 복기엔 없음 — '시뮬에서는 실책 없음').

통계적으로 짚을 점
  - 수축의 시작점(k 타석 분량)은 리그 값입니다 — 빼면(k = 0, 본인 기록 그대로) 모든 항목이 크게 나빠짐
    (병살 −323 · 땅볼 진루 −386 · 도루 성공 −131 …, 위 검증). 기록이 쌓일수록 시작점 몫은 k ÷ (기회 + k) 로 줄어듦.
  - k 가 큰 항목(땅볼 2루→3루 · 타자 좌우)은 '개인 차이가 데이터로 구별되지 않는다' 는 뜻 — 개인 값을 쓰되 거의 리그와 같게 나옴.
  - 검증은 2026 한 시즌(사건 수백 ~ 수만)이라 k 는 대략값. 2027 에 다시 확인.
  - 리그 진루 전이표 자체(위 항목이 아닌 갈래 — 실책 · 주루사 구성 등)는 여전히 전년도 리그 실측이 바탕(개인 승산비로 보정).
"""

import hashlib
import json
import os

import numpy as np
import pandas as pd

import _3_pinch_run as PRN          # 11-27 — 함수 안 import 를 맨 위로(저장 열쇠의 코드 지문이 따라가게 — C:\\KBO\\CLAUDE.md 규칙 10)
import _3_speed_group as SG
import _4_season_sim as SS
import _4_season_pit as SP_                # 12-05 사용자 1-1 — 번트 규칙 외국인 판정(`pitcher_group`), 맨 위에서(규칙 10)
import _4_ver as VER                 # 12-01 — 경기 몫 지문(`game_marks`)

NO = SS.NO
K_ITEM = "공개본에서 뺌"
K_PLAT_PIT, K_PLAT_BAT = "공개본에서 뺌", "공개본에서 뺌"
K_PARK = "공개본에서 뺌"
# 11-17 사용자 — 투수별 강판(설정 PULL_P): 역할마다 (배율 σ, 지난 시즌 무게 λ, 기울기 σ). 2024 · 25 · 26 주 단위 시험 — `pull_pitcher` 머리글
PULL_P = "공개본에서 뺌"
K_PULL = "공개본에서 뺌"
PULL_CTX_SD = "공개본에서 뺌"      # 11-17 선발 강판 이닝 · 점수 차(설정 PULL_CTX) — 계수 정규 사전 σ(`_k27` 시험의 판 B 와 같은 세기)
PITCH_K = "공개본에서 뺌"
RUN_ITEMS = ("g23_free", "g34_free", "t12", "tag23_i", "sac_fly_i")
BALL_LAM, BALL_K_DIST, BALL_K_ACT = "공개본에서 뺌", "공개본에서 뺌", "공개본에서 뺌"          # 11-10 가능 타구 — 지난 시즌 무게 · 타자 야수 분포 수축(타구) · 병살 실제 기록 섞기(기회)
BALL_INF = ("투수", "포수", "1루수", "2루수", "3루수", "유격수")
BALL_OF = ("좌익수", "중견수", "우익수")


def _w(x, weights):
    return x["season"].map(weights).astype(float)


def gidp_events(pa):
    """타석표 → 병살 기회(1루 주자 · 2아웃 전 땅볼) 행: code(타자) · ok(병살) · season · d."""
    g = pa[(pa.oc == "GO") & ((pa.s0 % 8) & 1).astype(bool) & (pa.outs < 2) & pa.score_ok & ~pa["타석중상태변화"]]
    ok = g["병살값"].astype(float) if "병살값" in g.columns else (g.outs_made >= 2).astype(int)      # 11-14 — 실책이 낀 땅볼은 분석 타석표의 병살 확률
    return pd.DataFrame({"item": "gidp", "code": g.batter_code.astype(float), "ok": ok,
                         "season": g.season.astype(str), "d": g.game_date.str.replace("-", "")})


def item_rates(ev, weights, k):
    """기회 표(item · code · ok · season) → ({코드: 확률}, 리그 확률). 시즌 무게 가중 합, (Σw·성공 + k·리그) ÷ (Σw·기회 + k)."""
    if not len(ev):
        return {}, 0.0
    w = _w(ev, weights)
    L = float((w * ev.ok).sum() / w.sum())
    a = pd.DataFrame({"s": w * ev.ok, "n": w, "code": ev.code}).dropna().groupby("code").sum()
    return {int(c): (r.s + k * L) / (r.n + k) for c, r in a.iterrows()}, L


def _counts(x, keys):
    oi = x.oc.map(SS.IDX).to_numpy()
    return {k: np.bincount(oi[idx], minlength=NO).astype(float) for k, idx in x.groupby(keys).indices.items()}


def platoon(hist, plat):
    """개인 좌우 — 타자: 상대 투수 손별, 투수: 상대 타자 손별. 그 선수 전체 비율 × 리그 좌우 배율을 기대값으로,
    (관측 + k × 기대) ÷ (n + k) ÷ 기대 = 배율(결과 13개). 반환 {('b', 코드, 상대손): 배율, ('p', 코드, 상대손): 배율}."""
    x = hist[hist.oc.isin(SS.OUTS)].copy()
    x["bh"] = np.where(x.bhand.isin(["L", "R"]), x.bhand, "R")
    x["th"] = np.where(x.throws.isin(["L", "R"]), x.throws, "R")
    out = {}
    for who, key, opp, k in (("b", "batter_code", "th", K_PLAT_BAT), ("p", SS.PIT_KEY, "bh", K_PLAT_PIT)):      # 12-02 검토 — 투수 개인 좌우도 기록 투수
        xw = SS.pit_view(x, key)                                   # 12-04 사용자 8 — 투수 쪽은 타석 도중 투수 교체 타석 뺌(타자 쪽은 그대로)
        tot = _counts(xw, key)
        own = xw.groupby(key)["bh" if who == "b" else "th"].agg(lambda s: s.mode().iloc[0])
        for (c, h), cnt in _counts(xw, [key, opp]).items():
            a = tot[c]
            ra = (a + 1) / (a.sum() + NO)
            mh = own[c]
            pl = plat.get((mh, h) if who == "b" else (h, mh), np.ones(NO))
            e = ra * pl; e = e / e.sum()
            o = (cnt + k * e) / (cnt.sum() + k)
            out[(who, int(c), h)] = np.where(e > 0, o / e, 1.0)
    return out


CTX_K = "공개본에서 뺌"               # 11-11 상황 배율 — 칸마다 이 건수만큼 1 쪽으로(작은 칸 · 드문 결과가 튀지 않게)


def _hist_pred(hist, V, plat):
    """지난 타석마다 예측(선수 벡터 · log5 · 리그 좌우, 구장 · 홈 없이)과 실제 — 구장 배율 · 상황 배율이 같이 씀. 반환 (타석 표, 예측 (n, 13), 실제 (n, 13)) 또는 None."""
    m = (hist.oc.isin(SS.OUTS) & hist.batter_code.isin(list(V["bat"])) & hist[SS.PIT_KEY].isin(list(V["pit"]))).to_numpy()      # 12-02 검토 — 투수 벡터 열쇠 = 기록 투수
    if not m.any():
        return None
    bf = hist.groupby(["game_id", "pitcher_code"]).cumcount().to_numpy()      # 그 경기 그 투수의 몇 번째 상대 타자(0부터 — 타석표가 경기 · 타석 순서라 그대로 셈)
    x = hist[m]
    L = V["league"]
    bh = np.where(x.bhand.isin(["L", "R"]), x.bhand, "R"); th = np.where(x.throws.isin(["L", "R"]), x.throws, "R")
    bv = np.stack([V["bat"][b][0] for b in x.batter_code]); pv = np.stack([V["pit"][p][0] for p in x[SS.PIT_KEY]])
    pl = np.stack([plat.get((a, c), np.ones(NO)) for a, c in zip(bh, th)])
    v = bv * pv / np.where(L > 0, L, 1) * pl; v = v / v.sum(1, keepdims=True)
    oi_ = x.oc.map(SS.IDX).to_numpy()
    if L[SS.IDX["K1B"]] == 0:                                # 11-11 — NO_K1B: 예측에 낫아웃 출루가 없으므로 실제 쪽 낫아웃 출루도 삼진으로 셈(삼진 배율이 조금 낮게 나오던 것)
        oi_ = np.where(oi_ == SS.IDX["K1B"], SS.IDX["K"], oi_)
    return x.assign(_bf=bf[m]), v, np.eye(NO)[oi_]


def run_class(s):
    """주자 × 아웃 칸(0 ~ 8) — (주자 없음 0 · 1루만 1 · 득점권 2) × 3 + 아웃. 엔진 상태 번호 s(아웃 × 8 + 주자 3비트)에서."""
    b = s % 8
    return (0 if b == 0 else (2 if b >= 2 else 1)) * 3 + s // 8


def tto_class(starter, bf):
    """투수 칸(0 ~ 3) — 선발 타순 1바퀴(상대 타자 1 ~ 9번째) 0 · 2바퀴 1 · 3바퀴 이상 2 · 구원 3. bf = 그 타석 전까지 상대한 타자 수."""
    return min(int(bf) // 9, 2) if starter else 3


def ctx_mult(hist, V, plat, pred=None, k=CTX_K):
    """상황 배율(11-11 사용자, 설정 CTX_MULT — 3번) — 리그 공통, 결과 13칸마다. {"run": (9, 13) 주자 × 아웃(`run_class`), "tto": (4, 13) 선발 바퀴 · 구원(`tto_class`)}.
    배율 = 그 상황 타석의 (실제 ÷ 예측) ÷ 전체 타석의 (실제 ÷ 예측) — 누가 치고 던졌는지는 예측이 이미 담고 있어 '상황' 만 남음. 칸마다 k 건만큼 1 쪽으로:
      (실제 + k) ÷ (예측 × 전체 비 + k). 재료 = 구장 배율과 같은 지난 타석(주루 무게에 든 시즌, 그 시즌은 전날까지). 엔진은 타석 확률에 두 배율을 곱한 뒤 합 1 로(`_4_season_run.RunSim._cum_ctx`).
    11-11 클라우드 시험(2024 · 25 · 26 167,420타석, 바탕 = 타자 · 투수 항목별 세기, 두 해로 배율을 재고 뺀 해에 채점, 로그우도 ± 경기 묶음 SE):
      주자 3칸 +155 ± 18 · **주자 3칸 × 아웃 3칸 +216 ± 24**(해마다 +60 · +67 · +89) · 주자 8칸 × 아웃 +211 ± 26(더 나눠도 같음) / 선발 바퀴 +30 ± 14(+4 · +8 · +17) · 투구 수 4칸 +6 ± 13 /
      홈 공격 +2 ± 5(없음) / 바퀴 × 주자 · 아웃(곱함) +236 ± 28.
      배율 예(세 해): 1루만 단타 1.10 ~ 1.12 · 득점권 2아웃 볼넷 1.24 · 단타 0.92 · 홈런 0.91 · 득점권 0아웃 삼진 0.87 · 땅볼 1.10 / 선발 삼진 1바퀴 1.08 → 2바퀴 0.96 → 3바퀴 0.91, 홈런 0.90 → 1.06 → 1.01.
    짚을 점: 희생번트 시도 타석은 타석표에서 빠져 있어 득점권 0아웃 칸에 그 선별이 섞임. 배율은 리그 공통(선수마다의 차이는 안 봄). 3바퀴는 그날 잘 던진 선발만 남은 것.
      마르코프 정확 계산(9 · 10부 최적 라인업 순위)에는 안 들어감 — 시뮬(7 · 8부 · 10부 (2) · (3))만."""
    pred = _hist_pred(hist, V, plat) if pred is None else pred
    if pred is None:
        return None
    x, v, y = pred
    O, E = y.sum(0), v.sum(0)
    ra = np.where(E > 0, O / np.where(E > 0, E, 1.0), 1.0)
    s0 = x.s0.to_numpy().astype(int)
    b = s0 % 8
    rc = np.where(b == 0, 0, np.where(b >= 2, 2, 1)) * 3 + s0 // 8
    tc = np.where(x.pitcher_role.eq("선발").to_numpy(), np.minimum(x["_bf"].to_numpy() // 9, 2), 3)

    def tab(cls, n):
        M = np.ones((n, NO))
        for c in range(n):
            m = cls == c
            if m.any():
                o, e = y[m].sum(0), v[m].sum(0)
                M[c] = np.where(e > 0, (o + k) / (e * ra + k), 1.0)
        return M
    return {"run": tab(rc, 9), "tto": tab(tc, 4)}


def park(hist, V, plat, pred=None):
    """구장 배율 — 그 구장 타석의 실제 결과 수 ÷ 예측(선수 벡터 · log5 · 리그 좌우, 구장 · 홈 없이) 결과 수, k 타석 분량 수축."""
    pred = _hist_pred(hist, V, plat) if pred is None else pred
    if pred is None:
        return {}
    x, v, y = pred
    out = {}
    for st, idx in x.groupby("stadium").indices.items():
        o, e = y[idx].sum(0), v[idx].sum(0)
        n = e.sum()
        den = e + K_PARK * e / n
        out[st] = np.where(den > 0, (o + K_PARK * e / n) / np.where(den > 0, den, 1.0), 1.0)      # 11-10 — 예측이 0 인 칸(NO_K1B 의 낫아웃 출루)은 배율 1
    return out


def pull_team(cur):
    """팀별 교체 — 그 시즌 그 경기 전까지, (팀, 역할, 투구 수 칸, 이닝 끝) 칸 {키: (교체 수, 타석 수)}.
    11-30 — 제외 줄(경기째 · 등판전부 · 투구수만)은 안에서 뺌 · 투구 수 = 시작투구 + 끝투수투구 + 도중투구(`SS.pc_after`)."""
    x = SS.mat_pitch(cur)
    x = x[x.교체.notna()]
    if not len(x):
        return {}
    role = np.where(x.pitcher_role.eq("선발"), "선발", "구원")
    pc = SS.pb_arr(role, SS.pc_after(x), top=True)      # 11-26 — 넓은 칸(역할마다 따로 · 촘촘)
    g = pd.DataFrame({"t": x.field_team.to_numpy(), "r": role, "pc": pc, "ie": x.이닝끝.astype(int).to_numpy(), "y": x.교체.to_numpy()}).groupby(["t", "r", "pc", "ie"]).y
    a = g.agg(["sum", "size"])
    return {k: (float(s), float(n)) for k, (s, n) in zip(a.index, a.to_numpy())}


def ball_possible(PA, season, date, lam=BALL_LAM, k_dist=BALL_K_DIST, k_act=BALL_K_ACT):
    """가능 타구(11-10) — 그 경기 전날까지(지난 시즌은 lam ⁿ 무게, 있는 만큼).
    반환 {"gidp": ({타자: 값}, 리그), "g23_free": ({타자: 가능 진루}, 리그), "tag23": (…), "s1_to3": (…, 단타 방향)}.
      gidp 값 = (실제 병살 + k_act × 가능 병살률) ÷ (기회 + k_act) · 나머지 둘 = 가능 진루 확률(타구 분포 × 야수별 리그 비율).
    '야수' 열이 없는 타석표(옛 저장본)면 None."""
    if "야수" not in PA.columns:
        return None
    PA = SS.aview(PA)                                         # 11-14 — 끝 상황은 분석 칸으로(실책 진루 · 안타 때 주루사 뺌)
    has_dir = "방향" in PA.columns
    x = PA[PA.oc.isin(["GO", "FO", "1B"]) & ((PA.season != season) | (PA.game_date < str(date))) & (PA.season.astype(int) <= int(season))]
    m_ = ((x.oc == "GO") & x["야수"].isin(BALL_INF)) | ((x.oc == "FO") & x["야수"].isin(BALL_OF))
    if has_dir:
        m_ = m_ | ((x.oc == "1B") & x["방향"].notna())
    x = x[m_]
    if not len(x):
        return None
    w = np.power(lam, int(season) - x.season.astype(int).to_numpy()).astype(float)
    b = (x.s0 % 8).to_numpy().astype(int)
    r1, r2, r3 = (b & 1) > 0, (b & 2) > 0, (b & 4) > 0
    ok_tr = (x.s1.notna() & x.score_ok & ~x["타석중상태변화"].astype(bool)).to_numpy() & (x.outs.to_numpy() < 2)
    s1 = x.s1.fillna(SS.OVER).to_numpy()
    n3 = (np.where(s1 == SS.OVER, 0, s1 % 8).astype(int) & 4) > 0
    runs = x.runs.fillna(0).to_numpy()
    go, fo, sg = (x.oc == "GO").to_numpy(), (x.oc == "FO").to_numpy(), (x.oc == "1B").to_numpy()
    ok_any = (x.s1.notna() & x.score_ok).to_numpy()                       # 단타는 아웃 수 · 타석 중 변화 조건 없음(시험과 같음)
    sits = {"gidp": (go & r1 & ok_tr, x["병살값"].to_numpy(float) if "병살값" in x.columns else x.outs_made.to_numpy() >= 2),
            "g23_free": (go & r2 & ~r1 & ~r3 & ok_tr, n3 | (runs >= 1)),
            "tag23": (fo & r2 & ~r3 & ok_tr, n3 | (runs >= 1)),
            "s1_to3": (sg & r1 & ~r2 & ok_any, n3 | (runs >= r3.astype(int) + 1))}
    f = np.where(sg, x["방향"].to_numpy() if has_dir else None, x["야수"].to_numpy()); oc = x.oc.to_numpy(); code = x.batter_code.to_numpy()
    base = pd.DataFrame({"code": code, "oc": oc, "f": f, "w": w})
    Dall = base.groupby(["oc", "f"]).w.sum(); Dall = Dall / Dall.groupby(level=0).transform("sum")       # 리그 전체 타구의 야수 분포
    Bd = base.groupby(["code", "oc", "f"]).w.sum().unstack("f", fill_value=0.0)                           # 타자 × 타구 종류 → 야수별 무게
    out = {}
    for item, (m, y) in sits.items():
        o_ = {"tag23": "FO", "s1_to3": "1B"}.get(item, "GO")
        fs = [q for q in (BALL_OF if o_ == "FO" else BALL_INF if o_ == "GO" else sorted(set(f[sg]))) if q in Bd.columns]
        if not m.any() or not fs:
            continue
        t = pd.DataFrame({"f": f[m], "w": w[m], "wy": w[m] * y[m], "code": code[m]})
        if not len(t) or t.w.sum() <= 0:
            continue
        L = float(t.wy.sum() / t.w.sum())
        g = t.groupby("f")[["wy", "w"]].sum()
        Lf = (g.wy / g.w).reindex(fs).fillna(L).to_numpy()                                              # 야수별 리그 결과 비율
        Ds = (g.w / g.w.sum()).reindex(fs).fillna(0.0).to_numpy()                                       # 그 상황의 리그 야수 분포
        Da = Dall.loc[o_].reindex(fs).fillna(0.0).to_numpy()
        if o_ not in Bd.index.get_level_values("oc"):
            continue
        B = Bd.xs(o_, level="oc").reindex(columns=fs, fill_value=0.0)
        nt = B.sum(axis=1).to_numpy()[:, None]
        pb = (B.to_numpy() + k_dist * Da) / (nt + k_dist)                                               # 타자 야수 분포(리그로 수축)
        pf = pb / np.where(Da > 0, Da, 1.0) * Ds                                                        # 상황의 리그 분포로 기울기 옮김
        z = pf.sum(axis=1, keepdims=True)
        p2 = (pf / np.where(z > 0, z, 1.0)) @ Lf
        p2 = np.where(z[:, 0] > 0, p2, L)
        poss = {int(c): float(v) for c, v in zip(B.index, p2)}
        if item == "gidp":                                                                              # 실제 병살 기록을 가능 병살률 위에
            a = t.groupby("code")[["wy", "w"]].sum()
            val = dict(poss)
            for c, r in a.iterrows():
                val[int(c)] = float((r.wy + k_act * poss.get(int(c), L)) / (r.w + k_act))
            out[item] = (val, L)
        else:
            out[item] = (poss, L)
    return out


def ball_rates(PA, season, date, lam=BALL_LAM, min_n=50):
    """복기용 — 항목 × 타구(잡은 야수 · 안타 방향)별 리그 결과 비율 ({(항목, 타구): 비율}, {항목: 리그 비율}). 그 경기 전날까지, 지난 시즌 lam ⁿ.
    표본 min_n 미만 칸은 빼서 항목 리그 비율을 쓰게 함. 타석표에 성질 열이 없으면 None."""
    if "성질항목" not in PA.columns:
        return None
    x = PA[PA["성질항목"].notna() & PA["성질값"].notna() & ((PA.season != season) | (PA.game_date < str(date))) & (PA.season.astype(int) <= int(season))]
    if not len(x):
        return None
    w = np.power(lam, int(season) - x.season.astype(int).to_numpy()).astype(float)
    t = pd.DataFrame({"item": x["성질항목"].to_numpy(), "ball": x["타구"].to_numpy(), "w": w, "wy": w * x["성질값"].to_numpy(), "n": 1})
    L = t.groupby("item")[["wy", "w"]].sum(); L = (L.wy / L.w).to_dict()
    g = t.groupby(["item", "ball"])[["wy", "w", "n"]].sum(); g = g[g.n >= min_n]
    return {k: float(v) for k, v in (g.wy / g.w).items()}, {k: float(v) for k, v in L.items()}


BALL24_MIN = 20          # 타구 × 24상황 표 — 칸 표본이 이 수 미만이면 그 칸은 안 만듦(엔진이 예전 방식 · 리그 전이로)


def ball_trans(PA, season, date, min_n=BALL24_MIN):
    """타구 × 24상황 전이표(11-12 사용자, 설정 BALL24 — 복기) — {(결과 번호, 타구, 시작 상황): (누적 확률, [(끝 상황, 득점), …])}.
    "이 타구가 이 상황에서 나오면 주자가 어떻게 움직이는가" 의 리그 분포. 타구 = 타석표 '타구' 열(땅볼 · 외야 뜬공은 잡은 야수, 1 · 2루타는 방향).
    병살타 · 희생플라이는 결과가 아니라 땅볼 · 뜬공이고, 병살 · 희생이 되는지는 타구와 상황이 정함(사용자 "모든 병살타를 땅볼로, 땅볼마다 주자의 움직임").
    재료 = 그 경기 전날까지 모든 시즌의 깨끗한 타석(실책이 낀 아웃 결과 · 타석 중 상황이 바뀐 타석 · 점수가 안 맞는 타석 뺌). 2027 부터 사용자 직접 판정이 있으면 그 값이 우선(아직 자리만).
    11-12 클라우드 시험(5시즌 7,198 팀-경기를 그 경기 실제 타석 결과로 다시 굴려 실제 득점과 비교 — RMSE · 상관):
      리그 전이만 1.624 · 0.887 / 타구 × 24상황 표만 1.621 · 0.888 / 예전(8가지 성질) 1.509 · 0.905 / 리그 전이 + 똑같은 상황이면 실제 1.439 · 0.914 /
      **타구 × 24상황 표 + 똑같은 상황이면 실제(사용자 방식) 1.445 · 0.913**. 이득은 '똑같은 상황이면 실제 결과' 에서 나오고, 표는 리그 값으로는 리그 전이와 거의 같음
      (평균으로는 야수 · 방향 차이가 작음) — 직접 판정이 들어가야 표가 값을 함."""
    if "타구" not in PA.columns:
        return None
    PA = SS.aview(PA)                                         # 11-14 — 끝 상황은 분석 칸으로
    x = PA[PA["타구"].notna() & PA.oc.isin(SS.OUTS) & PA.s1.notna() & PA.score_ok & ~PA["타석중상태변화"]
           & (~(PA.oc.isin(["GO", "FO", "FOi"]) & (PA.outs_made == 0)) | (PA["야선"].astype(bool) if ("야선" in PA.columns and SS.ANALYSIS_FC) else False))   # 11-14 — 야수선택(모두 삶)은 남김
           & ((PA.season != season) | (PA.game_date < str(date))) & (PA.season.astype(int) <= int(season))]
    if getattr(SS, "IPHR_AS_3B", False) and "그홈" in x.columns:      # 11-19 — 그라운드홈런(결과 칸 '3B')은 타구 표 재료에서 뺌(끝 상황이 '타자 득점' 이라)
        x = x[~x["그홈"].astype(bool)]
    if not len(x):
        return None
    c = x.groupby(["oc", "타구", "s0", "s1", "runs"]).size()
    out = {}
    for (oc, ball, s0), g in c.groupby(level=[0, 1, 2]):
        n = int(g.sum())
        if n < min_n:
            continue
        p = g.to_numpy(float) / n
        cum = np.cumsum(p); cum[-1] = 1.0
        out[(SS.IDX[oc], ball, int(s0))] = (cum.tolist(), [(int(a), int(r)) for a, r in zip(g.index.get_level_values(3), g.index.get_level_values(4))])
    return out


def extras(PA, OPS, SEA, S, weights, date):
    """그 경기 날짜 기준(그 시즌은 전날까지) 개인 값 묶음 X — `RunSim(X=…)`."""
    season = SEA.season
    d = str(date).replace("-", "")
    PAF = PA                                                  # 11-30 사용자 — 받은 표 그대로(강판 재료 · 투구 수 표본은 함수 안에서 따로 거름: 리드 계산에 경기 전체 줄이 필요 · '투구수만' 까지 뺌)
    PA = SS.mat(PA)                                           # 배우는 재료 — `엔진제외_범위` 경기째 · 등판전부 줄을 뺌(칸이 없으면 멈춤)
    keep = PA.season.isin(list(weights)) & ((PA.season != season) | (PA.game_date < str(date)))
    hist = PA[keep]
    ev = gidp_events(hist)
    gidp, gL = item_rates(ev, weights, K_ITEM["gidp"])
    bat_adv = {}
    if SEA.cfg.get("BALL_DIR"):                              # 11-10 — 가능 타구(설정 BALL_DIR, 3번). 병살 기준점을 가능 병살률로 · 2루 주자 진루에 타자 타구 승산비
        bp = ball_possible(PA, season, date)
        if bp:
            if "gidp" in bp:
                gidp, gL = bp["gidp"]
            bat_adv = {k: v for k, v in bp.items() if k != "gidp"}
    ball_rate = ball_rates(PA, season, date) if SEA.cfg.get("BALL_DIR") else None       # 11-10 — 복기: 그 타석 타구의 성질(실제 판정이 없을 때 쓰는 비율)
    o = OPS[OPS.season.isin(list(weights)) & ((OPS.season != season) | (OPS.d < d))]
    ibb, iL = item_rates(o[o.item == "ibb"], weights, K_ITEM["ibb"])
    cur = PAF[(PAF.season == season) & (PAF.game_date < str(date))]              # 팀 강판 재료(안에서 거름)
    pc_ = pull_ctx(PAF, season) if SEA.cfg.get("PULL_CTX") else None             # 11-17 — 선발 강판 이닝 · 점수 차(리그 공통)
    pred = _hist_pred(hist, S["V"], SEA.E["plat"])            # 11-11 — 구장 배율 · 상황 배율이 같이 쓰는 지난 타석 예측(한 번만)
    return {**run2(PA, OPS, SEA, S, date, gidp=(gidp, gL)),                                                          # 11-14 — 주루 · 작전 새 규칙(설정으로 켠 것만, 안 켜면 빈 dict)
            "gidp": gidp, "gidp_L": gL, "ibb": ibb, "ibb_L": iL, "bat_adv": bat_adv, "ball_rate": ball_rate,
            "ball_trans": ball_trans(PA, season, date) if (SEA.cfg.get("BALL_DIR") and SEA.cfg.get("BALL24")) else None,   # 11-12 — 타구 × 24상황 표(복기)
            "ctx": ctx_mult(hist, S["V"], SEA.E["plat"], pred=pred) if SEA.cfg.get("CTX_MULT") else None,       # 11-11 — 상황 배율(주자 × 아웃 · 선발 바퀴), 설정 CTX_MULT
            "plat": platoon(hist, SEA.E["plat"]), "park": park(hist, S["V"], SEA.E["plat"], pred=pred),
            "pull": pull_team(cur), "pull_k": K_PULL, "pitch_k": PITCH_K,
            "pull_p": pull_pitcher(PAF, SEA, date, ctx=pc_) if SEA.cfg.get("PULL_P") else None,          # 11-17 — 투수별 강판(설정 PULL_P)
            "pull_ctx": pc_,                                                                   # 11-17 — 선발 강판 이닝 · 점수 차(설정 PULL_CTX)
            "pseq": pitch_seq(SEA, date),                                                     # 11-17 — 공 하나씩(설정 PITCH_SEQ)
            "pen3": SEA.cfg.get("PEN_3DAY"),                                                  # 11-17 — 3연투 팀 규칙(설정 PEN_3DAY, `_4_pen_pick`)
            "date": str(date)[:10],                                                           # 11-17 — 경기 날짜(포스트시즌 새 엔진 불펜 후보 피로 · 최근 등판)
            "pitch_own": pitch_own(PAF, season, date)}


# ============================================================ 12-01 명단 열쇠 — 경기 자료 지문에 붙이는 '그 경기 몫'(사용자 12-01)
# 경기마다 저장하는 결과의 열쇠에는 경기 자료 지문(`_4_ver.game_fp` — 타석 · 공 기록)이 들어가는데, 아래 셋은 거기에 안 잡혔음:
#   ① 선 쪽 고정 표(그 날짜에 걸린 줄 가운데 그 경기 명단 선수) ② 묶음 값(외국인 · 아시아쿼터 · 신인 — 7번 명단 파일의 '묶음' 칸을 고쳐도 옛 저장을 읽었음)
#   ③ 그날 구장 · 상황 배율(벡터를 가진 선수의 지난 타석으로 재는 값이라 **다른 팀** 그날 명단이 바뀌어도 값이 바뀜).
# ③ 은 값을 알려면 날짜마다 날짜 재료 · 배율을 계산해야 해서(하루 약 1.3초) 두 겹으로 둠: 날짜마다 (입력 지문, 값 지문)을 `결과/_자동기록_날짜배율.json` 에 적어 두고,
#   입력 지문이 같으면 값 계산을 건너뜀. 입력 = 그 날짜 직전 경기까지의 경기 자료 지문 · 설정(단계 포함) · 주루 무게 · 모듈 판 · 그날 출발 벡터를 받을 수 있는 선수 묶음(`Season.start_codes`
#   — 누가 벡터를 갖는지는 그 날짜 전 타석(= 경기 자료 지문)과 이 묶음으로 정해짐) · 그 선수들의 묶음 값. 열쇠에 들어가는 것은 값 지문 — 입력이 바뀌어도 배율 값이 같으면 다시 안 돎.
DAY_REC = "_자동기록_날짜배율.json"


def day_value(PAm, SEA, S, weights, date):
    """그 날짜의 구장 배율 · 상황 배율 값 지문(12글자) — `extras` 의 "park" · "ctx" 와 같은 식. PAm = `SS.mat(X_OF 가 쓰는 타석표)`. 값은 소수 10자리로 맞춰 해시(기계마다 끝자리가 달라도 같게)."""
    season = SEA.season
    hist = PAm[PAm.season.isin(list(weights)) & ((PAm.season != season) | (PAm.game_date < str(date)))]
    pred = _hist_pred(hist, S["V"], SEA.E["plat"])
    parts = [("park", park(hist, S["V"], SEA.E["plat"], pred=pred))]
    if SEA.cfg.get("CTX_MULT"):
        parts.append(("ctx", ctx_mult(hist, S["V"], SEA.E["plat"], pred=pred)))
    h = hashlib.md5()
    for name, d in parts:
        h.update(name.encode())
        for k in sorted(d or {}, key=str):
            h.update(str(k).encode()); h.update((np.round(np.asarray(d[k], float), 10) + 0.0).tobytes())
    return h.hexdigest()[:12]


def _rec_read(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError) as e:                      # 기록은 속도용 — 못 읽으면 알리고 전부 다시 계산(값은 같음)
        print(f"[날짜 배율 기록을 못 읽었습니다 — 전부 다시 계산] {type(e).__name__}: {e}")
        return {}


def day_marks(SEA, PA, weights, dates, prev_of, rec_path=None, log=print):
    """{날짜: 그날 구장 · 상황 배율 값 지문} — 두 겹(위 설명). prev_of(날짜) = 그 날짜 직전 경기까지의 경기 자료 지문. 새로 계산한 날짜가 있으면 기록 파일을 고쳐 씀."""
    season = str(SEA.season)
    gb = getattr(SEA, "gb", None)
    st = SS.stage_of(SEA.cfg)
    # 12-05 묶음 3 리뷰 — 감쇠에서 안 쓰는 값도 뺌(`VER.cfg_key`, 예전 MY_TEAM 만)
    sig = SS.key(sorted((str(k), repr(v)) for k, v in VER.cfg_key(SEA.cfg, keep_my_team=False)), sorted(weights.items()),
                 VER.code("_4_season_sim", "_4_season_pit", "_4_season_ind"), sorted(gb.fix.items()) if gb is not None else None,
                 VER.exc_stamp())                              # 엔진 제외 판정표 지문(배율 재료 `SS.mat` 가 이 표로 줄을 뺌 — '투구수만' 처럼 타석 줄 지문에 안 잡히는 변경까지)
    rec = _rec_read(rec_path)
    out, new, PAm = {}, 0, None
    for d in sorted({str(x)[:10] for x in dates}):
        xb, xp = SEA.start_codes(d, st)
        grp = None if gb is None else (sorted((int(c), gb.label("b", c, None, season)) for c in xb),
                                       sorted((int(c), gb.label("p", c, v[1], season)) for c, v in xp.items()))
        inp = SS.key(prev_of(d), sig, sorted(int(c) for c in xb), sorted((int(c), v[0]) for c, v in xp.items()), grp)
        k = f"{season}|{sig}|{d}"
        e = rec.get(k)
        if isinstance(e, dict) and e.get("in") == inp and isinstance(e.get("v"), str):
            out[d] = e["v"]
            continue
        if PAm is None:
            PAm = SS.mat(PA)
        v = day_value(PAm, SEA, SEA.state(d), weights, d)
        rec[k] = {"in": inp, "v": v}
        out[d] = v
        new += 1
    if new and rec_path:
        tmp = f"{rec_path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False)
            os.replace(tmp, rec_path)
        except OSError as e:                                 # 기록을 못 남겨도 값은 맞음 — 다음에 다시 계산할 뿐이라 알리기만
            print(f"[날짜 배율 기록을 못 썼습니다 — 다음 실행 때 다시 계산] {type(e).__name__}: {e}")
    if log:
        log(f"날짜 배율 지문 {len(out)}일 — 새로 계산 {new} · 기록에서 읽음 {len(out) - new}")
    return out


def game_marks(FP, SEA, ROS, PA, weights, rec_path=None, log=print, E=None):
    """경기 자료 지문 FP({game_id: 지문} — 그 시즌 경기)에 그 경기 몫 셋(선 쪽 고정 · 묶음 값 · 그날 배율 값)을 붙인 새 사전(`_4_ver.game_extra`). 다시 불러도 두 번 안 붙음.
    SEA = 명단(`extra`)까지 붙인 시즌 재료, ROS = 경기별 명단표, PA = X_OF 가 `extras` 에 넘기는 타석표(야수 등판 · 투수 타격 타석을 뺀 표), weights = 주루 무게(RUN_W).
    E = 엔진이 그 경기에 쓰는 명단(`_4_roster.Entries` — ① 단계면 `staged(1)`). 주면 그 경기 선수 = 명단표의 그 경기 줄 + E 가 돌려주는 선수(명단이 모자라 직전 경기 명단으로 대신한 경기 · ① 의 직전 경기 명단까지).
    선수마다 넣는 값 = 묶음 + 그 날짜 손 표의 타석 손 · 던지는 손(날짜 재료 `V['hands']` — 앞 경기 명단의 투타 글자를 고치면 그 선수가 있는 뒤 경기가 다시 돌게)."""
    season = str(SEA.season)
    g = SEA.pa[SEA.pa.season == season].drop_duplicates("game_id")[["game_id", "game_date"]]
    g = g[g.game_id.isin(set(FP))].sort_values(["game_date", "game_id"], kind="mergesort")
    date_of = {a: str(b)[:10] for a, b in zip(g.game_id, g.game_date)}
    base = {a: str(FP[a]).split("+")[0] for a in g.game_id}
    gids, days = list(g.game_id), [date_of[a] for a in g.game_id]
    first = {}
    for i, d in enumerate(days):
        first.setdefault(d, i)

    def prev_of(d):
        i = first[d]
        return ("첫날", base[gids[0]]) if i == 0 else ("직전", base[gids[i - 1]])
    marks = day_marks(SEA, PA, weights, sorted(first), prev_of, rec_path, log)
    R = ROS[ROS.season.astype(str) == season]
    codes = {a: set(int(c) for c in x) for a, x in R.groupby("game_id").code}
    kind = {int(c): k for c, k in zip(R.code, R["구분"])}
    gb = getattr(SEA, "gb", None)
    hands = {}

    def codes_of(a):
        cs = codes.get(a)
        if E is None:
            return cs
        more = {int(c) for v in E(a).values() for k in ("투수", "타자") for c in v[k]}
        return more if cs is None else cs | more

    def more_of(a):
        d = date_of[a]
        if d not in hands:
            hands[d] = SEA._side_keys({}, d).get("hands") or ({}, {})
        hb, hp = hands[d]
        return sorted((int(c), None if gb is None else gb.label("p" if kind.get(int(c)) == "투수" else "b", c, None, season), hb.get(int(c)), hp.get(int(c)))
                      for c in (codes_of(a) or ()))
    return VER.game_extra(FP, date_of, codes_of=codes_of, more_of=more_of, day_of=marks.__getitem__)


def pitch_seq(SEA, date):
    """공 하나씩(설정 PITCH_SEQ) — 그 날짜 성향 표(`_4_pitchseq.View`). 성향 표는 Season 마다 처음 한 번 만듦(재료 = `_4_pitchseq.ROWS`, 노트북이 넣음)."""
    if not SEA.cfg.get("PITCH_SEQ"):
        return None
    T = getattr(SEA, "pseq", None)
    if T is None or T.season != str(SEA.season):
        import _4_pitchseq as PSQ
        if PSQ.ROWS is None:
            raise RuntimeError("PITCH_SEQ 를 켰는데 공 한 줄 표가 없습니다 — 노트북 3부에서 `PSQ.ROWS = PSQ.rows(원본, PA)`")
        T = PSQ.Tables(PSQ.ROWS, SEA.season)
        SEA.pseq = T
    return T.view(date)


# ============================================================ 11-17 — 투수별 강판(설정 PULL_P)
def pull_feats(role, pc, gr, ie):
    """투수 본인 강판 승산비의 설명 변수 — 선발: (1, (투구 수 − 85) ÷ 15, 경기 실점 ÷ 3), 구원: (1, 이닝 끝, (투구 수 − 15) ÷ 10). 배열(타석마다) · 숫자 모두."""
    pc = np.asarray(pc, float); one = np.ones_like(pc)
    if role == "선발":
        return np.stack([one, np.clip((pc - 85) / 15, -4, 3), np.clip(np.asarray(gr, float), 0, 6) / 3], -1)
    return np.stack([one, np.asarray(ie, float) * one, np.clip((pc - 15) / 10, -2, 4)], -1)


def _lead_after(x):
    """타석 뒤 수비 팀 리드(수비 팀 점수 − 공격 팀 점수, 그 타석 득점 포함) — 경기마다 pa_no 순서로 누적."""
    y = x[["game_id", "pa_no", "is_home_bat"]].copy()
    r = x.runs.fillna(0).astype(float).to_numpy()
    hb = y.is_home_bat.astype(bool).to_numpy()
    y["h"] = np.where(hb, r, 0.0); y["a"] = np.where(hb, 0.0, r)
    y = y.sort_values(["game_id", "pa_no"])
    g = y.groupby("game_id", sort=False)
    y["H"] = g.h.cumsum(); y["A"] = g.a.cumsum()
    y = y.reindex(x.index)
    return np.where(hb, y.A - y.H, y.H - y.A).astype(int)


def _pull_rows(x):
    lead = pd.Series(_lead_after(x), index=x.index) if ("is_home_bat" in x.columns and len(x)) else pd.Series(0, index=x.index)
    x = SS.mat_pitch(x)                                       # 11-30 — 제외 줄(경기째 · 등판전부 · 투구수만)은 리드를 경기 전체 줄로 센 **뒤에** 뺌
    x = x[x.교체.notna()]
    lead = lead.reindex(x.index)
    role = np.where(x.pitcher_role.eq("선발"), "선발", "구원")
    pcv = SS.pc_after(x).astype(float)                        # 11-30 — 시작투구 + 끝투수투구 + 도중투구
    return pd.DataFrame({"pit": x.pitcher_code.astype(int).to_numpy(), "role": role, "team": x.field_team.to_numpy(),
                         "pc": pcv, "pcb": SS.pb_arr(role, pcv, top=True),      # pcb = 넓은 칸(11-26)
                         "gr": (x.경기실점 + x.runs.fillna(0)).clip(upper=6).astype(int).to_numpy(),
                         "ir": (x.이닝실점 + x.runs.fillna(0)).clip(upper=4).astype(int).to_numpy(),
                         "ie": x.이닝끝.astype(int).to_numpy(), "y": x.교체.astype(int).to_numpy(), "season": x.season.astype(str).to_numpy(),
                         "inn": x.inning.astype(int).to_numpy(), "lead": lead.fillna(0).astype(int).to_numpy()})


# ============================================================ 11-17 — 선발 강판에 이닝 · 점수 차(설정 PULL_CTX)
def _lb(lead):
    """수비 팀 리드 칸 — 0 5점+ 짐 · 1 3~4점 짐 · 2 1~2점 짐 · 3 동점 · 4 1~2점 리드 · 5 3~4점 리드 · 6 5점+ 리드."""
    lead = np.asarray(lead)
    return np.select([lead <= -5, lead <= -3, lead <= -1, lead == 0, lead <= 2, lead <= 4], [0, 1, 2, 3, 4, 5], 6)


def _c7(inn, lead):
    """구원 상황 칸 — `_4_pen_pick.cls7` 과 같은 일곱 칸(0 세이브 · 1 홀드 · 2 동점 · 3 근소 열세 · 4 크게 짐 · 5 크게 이김 · 6 그 밖)."""
    inn = np.asarray(inn); lead = np.asarray(lead)
    return np.select([(inn >= 9) & (lead >= 1) & (lead <= 3), (inn >= 7) & (lead >= 1) & (lead <= 3), (inn >= 7) & (lead == 0),
                      (inn >= 7) & (lead >= -2) & (lead <= -1), lead <= -4, lead >= 4], [0, 1, 2, 3, 4, 5], 6)


def ctx_feats(inn, lead, ie, role="선발"):
    """선발 (n, 30) — 이닝 2 ~ 10(10 = 연장, 기준 1회) · 이닝 × 이닝 끝 · 리드 칸 6개(기준 동점) · 리드 칸 × 이닝 끝.
    구원 (n, 42) — 위 30 + 지금 상황 일곱 칸 중 6개(기준 '그 밖') · × 이닝 끝."""
    inn = np.minimum(np.asarray(inn, int), 10); ie = np.asarray(ie, float); lb = _lb(lead)
    I = (inn[:, None] == np.arange(2, 11)[None]).astype(float)
    Lm = (lb[:, None] == np.array([0, 1, 2, 4, 5, 6])[None]).astype(float)
    out = [I, I * ie[:, None], Lm, Lm * ie[:, None]]
    if role != "선발":
        C = (_c7(np.asarray(inn), np.asarray(lead))[:, None] == np.arange(6)[None]).astype(float)
        out += [C, C * ie[:, None]]
    return np.hstack(out)


def ctx_z(b, inn, lead, ie):
    """엔진 한 타석 — 이닝 · 수비 팀 리드 · 이닝 끝의 로그 오즈(`ctx_feats` 와 같은 식, 빠르게). b 길이 42 면 구원(상황 일곱 칸까지)."""
    i = min(int(inn), 10)
    lb = 0 if lead <= -5 else 1 if lead <= -3 else 2 if lead <= -1 else 3 if lead == 0 else 4 if lead <= 2 else 5 if lead <= 4 else 6
    z = 0.0
    if i >= 2:
        z += b[i - 2] + (b[9 + i - 2] if ie else 0.0)
    if lb != 3:
        j = lb if lb < 3 else lb - 1
        z += b[18 + j] + (b[24 + j] if ie else 0.0)
    if len(b) > 30:
        c = 0 if (inn >= 9 and 1 <= lead <= 3) else 1 if (inn >= 7 and 1 <= lead <= 3) else 2 if (inn >= 7 and lead == 0) else \
            3 if (inn >= 7 and -2 <= lead <= -1) else 4 if lead <= -4 else 5 if lead >= 4 else 6
        if c < 6:
            z += b[30 + c] + (b[36 + c] if ie else 0.0)
    return z


_CTX_MEMO = {}


def pull_ctx(PA, season, outer=6):
    """강판 이닝 · 점수 차 계수 {'선발': (30), '구원': (42)} — 리그 공통(11-17 사용자: 이닝 · 점수 차는 팀 · 개인마다 다르다는 증거가 없음 → 리그 하나).
    구원은 지금 상황 일곱 칸(세이브 · 홀드 …)도 — 마무리는 세이브 상황 이닝 중간에 거의 안 내림(2022 ~ 26 실제 구원 강판율 이닝 중간: 세이브 상황 3.8 % · 그 밖 8.4 %).
    구원 시험(2022 ~ 26 구원 타석 125,824, 같은 방식 채점): 지금 대비 이닝 · 점수 차 +1,554 ± 134 · + 상황 일곱 칸 +1,613 ± 136(10개 팀 모두 +).
    재료 = 그 시즌 전 시즌들(`_pull_history` — 그 시즌 전년도 교체표 × 팀 승산비가 기준 로그 오즈) 선발 타석.
    투수 배율(정규 사전 σ — 공개본에서 뺌)과 번갈아 맞춤 — 에이스가 늦은 이닝까지 던지는 몫이 이닝 계수로 새지 않게. 계수 사전 σ = PULL_CTX_SD.
    11-17 클라우드 시험(2022 ~ 26 선발 2,880경기, 앞 시즌 + 같은 해 앞 절반으로 맞추고 뒤를 채점): 지금(투구 수 · 실점 · 이닝 끝 + 팀 + 개인) 대비
      + 이닝 · 점수 차(리그) +334 ± 66 (10개 팀 모두 +, 선발 60경기 이상 24명 중 22명 +) · 팀마다 다른 반응 −2 ~ −41 · 개인마다 −7 ~ +2(차이 없음).
    엔진에 넣어 2026 실제 선발 타석 32,059개의 강판 여부(주 단위, 그 주 전날까지 기록) — 켬 − 끔 +93.6 ± 27.3, 10개 팀 모두 +."""
    key = _pa_key(PA, season)
    if key in _CTX_MEMO:
        return _CTX_MEMO[key]
    H = _pull_history(PA, season)
    if H is None or not len(H):
        return None
    out = {}
    for role in ("선발", "구원"):
        r = H[H.role == role]
        if not len(r):
            continue
        F = ctx_feats(r.inn.to_numpy(), r.lead.to_numpy(), r.ie.to_numpy(), role)
        y, e = r.y.to_numpy().astype(float), r.eta.to_numpy()
        codes, k = np.unique(r.pit.to_numpy(), return_inverse=True); nk = len(codes)
        u = np.zeros(nk); b = np.zeros(F.shape[1]); P = 1.0 / PULL_CTX_SD ** 2
        for _ in range(outer):
            for _ in range(3):                                     # 투수 배율(σ — 공개본에서 뺌)
                p = 1 / (1 + np.exp(-(e + F @ b + u[k])))
                g = np.bincount(k, y - p, nk) - u
                h = np.bincount(k, p * (1 - p), nk) + "공개본에서 뺌"
                u = u + g / h
            for _ in range(3):                                     # 이닝 · 점수 차(· 상황) 계수
                p = 1 / (1 + np.exp(-(e + F @ b + u[k])))
                g = F.T @ (y - p) - P * b
                Hm = (F * (p * (1 - p))[:, None]).T @ F + P * np.eye(F.shape[1])
                b = b + np.linalg.solve(Hm, g)
        out[role] = b
    _CTX_MEMO.clear(); _CTX_MEMO[key] = out
    return out


def _pull_eta(r, tab, counts):
    """엔진 `_pull_t` 와 같은 확률(리그 칸 × 팀 승산비)의 로그 오즈 — 타석마다."""
    vl = np.array([SS.pull_v(tab, a, p, g, i, e)[:2] for a, p, g, i, e in zip(r.role, r.pc, r.gr, r.ir, r.ie)], float).reshape(-1, 2)      # 11-26 — 엔진과 같은 `SS.pull_v`
    v, lt = vl[:, 0].copy(), vl[:, 1]
    sn = np.array([counts.get(k, (np.nan, np.nan)) for k in zip(r.team, r.role, r.pcb, r.ie)], float).reshape(-1, 2)
    ok = (v > 0) & (v < 1) & (lt > 0) & (lt < 1) & ~np.isnan(sn[:, 0])
    with np.errstate(all="ignore"):
        tr = (sn[:, 0] + K_PULL * lt) / (sn[:, 1] + K_PULL)
        o = v / (1 - v) * (tr / (1 - tr)) / (lt / (1 - lt))
        v = np.where(ok, o / (1 + o), v)
    v = np.clip(v, 1e-6, 1 - 1e-6)
    return np.log(v / (1 - v))


_PULL_MEMO = {}


def _pa_key(PA, season):
    """메모 열쇠 — 타석표 내용으로(11-17: 노트북이 `SP.drop_pos(PA)` 를 부를 때마다 새 표라 id 로는 매번 다시 계산했음. 값은 같음)."""
    return (season, len(PA), float(PA.runs.fillna(0).sum()), str(PA.game_id.iloc[0]) if len(PA) else "", str(PA.game_id.iloc[-1]) if len(PA) else "",
            SS.VER.exc_stamp())                               # 11-30 — 엔진 제외 판정표가 바뀌면 다시


def _pull_history(PA, season):
    """지난 시즌들(그 전년도 교체표가 있는 시즌만)의 강판 줄 — 기준 로그 오즈 = 그 시즌 전년도 표 × 그 시즌 전체 팀 승산비."""
    key = _pa_key(PA, season)
    if key not in _PULL_MEMO:
        _PULL_MEMO.clear()
        seas = sorted(s for s in PA.season.astype(str).unique() if s < season and str(int(s) - 1) in set(PA.season.astype(str)))
        parts = []
        for s in seas:
            r = _pull_rows(PA[PA.season.astype(str) == s])
            if len(r):
                r["eta"] = _pull_eta(r, SS.pull_table(PA[PA.season.astype(str) == str(int(s) - 1)]), pull_team(PA[PA.season.astype(str) == s]))
                parts.append(r)
        _PULL_MEMO[key] = pd.concat(parts, ignore_index=True) if parts else None
    return _PULL_MEMO[key]


def pull_pitcher(PA, SEA, date, iters=6, ctx=None):
    """투수별 강판 계수 {(투수, 역할): (b0, b1, b2)} — 엔진 확률(리그 칸 × 팀) 로그 오즈에 더할 b · pull_feats (11-17 사용자 「각 투수별로 따로」).
    계수 = 그 투수의 지난 시즌(λⁿ) + 올해 전날까지 강판 줄로 맞춘 로지스틱(0 쪽 정규 사전 — 배율 σ · 기울기 σ, `PULL_P`).
    11-17 클라우드 시험(2024 · 25 · 26 주 단위 그 주 전날까지, 타석 끝마다 강판 여부 로그우도, 두 해로 고르고 남은 해 채점, 지금 엔진(리그 칸 + 팀) 대비 ± 경기 묶음 SE):
      선발  배율만 +134 · +160 · +98(합 +392) → 배율 + 기울기(투구 수 · 실점) +186 ± 19 · +195 ± 19 · +142 ± 18(합 +523)
      구원  배율만 +259 · +295 · +217(합 +772) → 배율 + 기울기(이닝 끝 · 투구 수) +421 ± 28 · +403 ± 37 · +347 ± 25(합 +1,171)
      고른 값은 공개본에서 뺌(구원은 해마다 역할이 바뀌어 올해 위주)."""
    season = SEA.season
    H = _pull_history(PA, season)
    cur = PA[(PA.season.astype(str) == season) & (PA.game_date < str(date))]
    rc = _pull_rows(cur)
    if len(rc):
        rc["eta"] = _pull_eta(rc, SEA.pull, pull_team(cur))
    rows = [r for r in (H, rc) if r is not None and len(r)]
    if not rows:
        return {}
    R = pd.concat(rows, ignore_index=True)
    if ctx is not None:                                       # 11-17 PULL_CTX — 기준 로그 오즈에 이닝 · 점수 차(· 구원 상황)를 넣고 투수 계수를 맞춤(엔진과 같은 식)
        eta = R.eta.to_numpy().copy()
        for role, b_ in ctx.items():
            m0 = (R.role == role).to_numpy()
            if m0.any():
                eta[m0] = eta[m0] + ctx_feats(R.inn.to_numpy()[m0], R.lead.to_numpy()[m0], R.ie.to_numpy()[m0], role) @ b_
        R["eta"] = eta
    w_age = int(season) - R.season.astype(int).to_numpy()
    out = {}
    for role, (s0, lam, s1) in PULL_P.items():
        m = (R.role == role).to_numpy()
        if not m.any():
            continue
        r = R[m]; w = lam ** w_age[m]
        codes, k = np.unique(r.pit.to_numpy(), return_inverse=True); nk = len(codes)
        F = pull_feats(role, r.pc.to_numpy(), r.gr.to_numpy(), r.ie.to_numpy())
        y, e = r.y.to_numpy(), r.eta.to_numpy()
        P = np.array([1 / s0 ** 2, 1 / s1 ** 2, 1 / s1 ** 2])
        B = np.zeros((nk, 3))
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(e + (F * B[k]).sum(1))))
            g = np.stack([np.bincount(k, w * (y - p) * F[:, j], nk) for j in range(3)], 1) - B * P
            Hm = np.zeros((nk, 3, 3))
            for a in range(3):
                for b in range(a, 3):
                    Hm[:, a, b] = Hm[:, b, a] = np.bincount(k, w * p * (1 - p) * F[:, a] * F[:, b], nk)
            Hm += np.diag(P)[None]
            B = B + np.linalg.solve(Hm, g[..., None])[..., 0]
        for c, b in zip(codes, B):
            out[(int(c), role)] = b
    return out


# ============================================================ 11-14 — 주루 · 작전 새 규칙(설정으로 켬, 3번)
RUN5_TRY_W = "공개본에서 뺌"      # 도루 시도 — 5시즌, 시즌마다 무게 — 값은 공개본에서 뺌 (11-14 시험: 시도는 최근이 중요 — 같은 무게면 나빠짐)
G34_K, G34_TEAM_K = "공개본에서 뺌", "공개본에서 뺌"                  # 땅볼 때 3루 주자 득점 — (개인 성공 + G34_K × 팀 확률) ÷ (기회 + G34_K), 팀 확률은 리그 쪽 가상 G34_TEAM_K 기회
IBB_K, IBB_PASS = "공개본에서 뺌", 3                       # 고의4구 규칙 — 칸마다 이 건수만큼 배율 1 쪽으로 · 요인을 돌아가며 맞추는 횟수
                                             #   (11-14 해마다 맞히기 로그손실, 늘 같은 확률 대비: 후보 두 판 −18.3 % · −27.5 %(고른 쪽) / 주자 · 아웃만 −1.2 %)
IBB_GAP = (-0.1, 0.05, 0.15, 0.3)            # 타자 세기 − 다음 타자 세기(리그 대비 OPS 비)의 칸 경계
IBB_CAP = "공개본에서 뺌"       # 12-05 사용자 15 — 곱 방식 상한(값은 공개본에서 뺌)
BUNT_VALUES, IBB_VALUES = ("끔", "그대로", "엇갈림"), ("지금", "승산", "곱상한")      # 12-05 사용자 — 설정 BUNT_RULE · IBB_MODE 에 쓸 수 있는 값(밖이면 멈춤)
# 12-05 사용자 1-1 · 가 단계 답 ① ③ ④ — 희생 번트 규칙. 배율표 `_4_bunt_rule.csv` = 2022 ~ 26 규칙 범위 17,090기회(0 칸 뺌) 다섯 시즌 맞춤(판 '기본' · '엇갈림 칸 넣음' — '그 밖' 1).
#   성향 창 = 다섯 시즌(그해 그날 전 + 앞 네 시즌, 무게 1) · 기회 10번 = 실제 건수 · 10번 미만 국내 = 한 칸(신인 · 기록 적은 백업 합침 — 12-05 시험 배율 0.999 대 1.146 · 1.85SE, 2024 ~ 26 맞히기 −0.4 ± 0.9)
BUNT_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_4_bunt_rule.csv")
BUNT_YEARS, BUNT_MIN_N = 5, 10
_BUNT_TAB = {}
BUNT_PB = ((0.05, "5% 미만"), (0.15, "5~15%"), (0.30, "15~30%"), (0.50, "30~50%"), (9.0, "50%+"))


def bunt_stamp():
    """배율표 내용 지문(run2 메모 열쇠 · 저장 열쇠에)."""
    with open(BUNT_TABLE, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


def _bunt_table(mode):
    st = os.stat(BUNT_TABLE)
    k = (mode, st.st_size, st.st_mtime_ns)
    if k in _BUNT_TAB:                                         # 12-05 리뷰 — 날짜마다 CSV 를 다시 읽지 않게(파일이 바뀌면 다시)
        return {**_BUNT_TAB[k], "sit": dict(_BUNT_TAB[k]["sit"]), "pb": dict(_BUNT_TAB[k]["pb"])}
    t = pd.read_csv(BUNT_TABLE)
    t = t[t["판"] == ("엇갈림 칸 넣음" if mode == "엇갈림" else "기본")]
    if not len(t) or t.duplicated(["요인", "칸"]).any():
        raise ValueError(f"번트 배율표 {BUNT_TABLE}: 판 '{mode}' 줄이 없거나 (요인, 칸)이 겹침")
    g = {f: dict(zip(x["칸"].astype(str), x["배율"].astype(float))) for f, x in t.groupby("요인")}
    b = float(t.loc[t["요인"] == "기준 승산", "배율"].iloc[0])
    ic = [g["회접전"][f"{i}회 {c}"] for i in range(1, 10) for c in ("접전 아님", "접전")] + [g["회접전"]["연장 접전 아님"], g["회접전"]["연장 접전"]]
    sc = [g["점수"][k] for k in ("-2", "-1", "0", "+1", "+2", "+3", "+4", "+5", "+6 이상")]
    out = {"b": b, "sit": {1: g["상황"]["무사 1루"], 2: g["상황"]["무사 2루"], 3: g["상황"]["무사 1·2루"]}, "ic": ic, "sc": sc,
           "bo": [g["타순"][f"{i}번"] for i in range(1, 10)], "pb": g["성향"], "late": None}
    if mode == "엇갈림":
        if abs(g["늦은접전"]["그 밖"] - 1.0) > 1e-9:
            raise ValueError("번트 배율표 — 엇갈림 판의 '그 밖' 칸은 1 이어야 함(기준 승산에 옮겨 둠)")
        out["late"] = {1: g["늦은접전"]["무사 1루 · 7회 이후 접전"], 2: g["늦은접전"]["무사 2루 · 7회 이후 접전"], 3: g["늦은접전"]["무사 1·2루 · 7회 이후 접전"]}
    if len(out["ic"]) != 20 or len(out["sc"]) != 9 or len(out["bo"]) != 9:
        raise ValueError("번트 배율표 칸 수가 맞지 않음(회 · 접전 20 · 점수 9 · 타순 9)")
    _BUNT_TAB[k] = out
    return {**out, "sit": dict(out["sit"]), "pb": dict(out["pb"])}


def bunt_rule(hist, season, date, mode, gb=None):
    """12-05 사용자 1-1 — 희생 번트 규칙 재료(그 경기 전날까지). 확률 = 승산 ÷ (1 + 승산), 승산 = 기준 × 상황 × 회·접전 × 점수 차 × 타순 × 성향(× 엇갈림 칸).
    성향 = 규칙 범위(무사 1 · 2 · 1·2루, 3점 이상 뒤지지 않음, 측정뺌 아님) 기회 중 번트 — 다섯 시즌(무게 1). 기회 10번(실제 건수) 이상 · 번트 0 → 0,
    외국인 · 아시아쿼터 → 0(가 단계 답 ⑯ — 명단 묶음 `GroupBase.label`(7번 명단 '묶음' 칸 포함), 기록 없는 선수도 · gb 가 없으면 이름 규칙).
    결과 = 상황별 리그 끝 상태(끝 상태 · 득점 · 9.08 갈래) 분포, 투구 수 = 상황별 번트 타석 평균."""
    B = _bunt_table(mode)
    h_ = hist.sort_values(["game_id", "pa_no"])
    r = h_.runs.fillna(0)                                     # 12-05 리뷰 — 점수 차는 거르기 전 모든 타석으로 누적
    own = r.groupby([h_.game_id, h_.bat_team]).cumsum() - r
    allr = r.groupby(h_.game_id).cumsum() - r
    keep = ((h_.oc.notna() | h_["번트시도"].astype(bool)) & h_.s0.notna()).to_numpy()      # 리뷰 — 시작 상태가 빈 줄은 뺌
    x = h_[keep]
    lead = (2 * own - allr).to_numpy()[keep]
    s0 = x.s0.to_numpy().astype(int)
    rule = np.isin(s0, (1, 2, 3)) & (lead >= -2) & ~x["번트측정뺌"].astype(bool).to_numpy()
    yb = x["번트시도"].astype(bool).to_numpy()
    k = int(season) - x.season.astype(int).to_numpy()
    w = (k < BUNT_YEARS).astype(float)                     # 다섯 시즌(무게 1) — 합 = 실제 건수
    t = pd.DataFrame({"c": x.batter_code.to_numpy()[rule], "w": w[rule], "y": yb[rule]})
    t["wy"] = t.w * t.y
    a = t.groupby("c")[["w", "wy"]].sum()
    nm = x[x.batter_code.notna() & x.batter_name.notna()].drop_duplicates("batter_code", keep="last").set_index("batter_code").batter_name
    _gc = {}

    def foreign(c, name=None):
        c = int(c)
        if c not in _gc:
            if gb is not None:                               # 리뷰 — 이름은 넘기지 않음(gb 가 자기 이름표로 정함 · `_lab` 이 이름 없이 저장되므로)
                _gc[c] = gb.label("b", c, None, str(season)) in ("외국인", "아시아쿼터")
            else:
                n_ = name if name is not None else nm.get(c)
                _gc[c] = n_ is not None and SP_.pitcher_group(n_, season) != "국내"
        return _gc[c]
    prop = {}
    for c, nn, yy in zip(a.index, a.w, a.wy):
        if foreign(c, nm.get(c)):
            prop[int(c)] = 0.0; continue
        if nn < BUNT_MIN_N:
            continue
        if yy <= 0:
            prop[int(c)] = 0.0; continue
        rt = yy / nn
        prop[int(c)] = B["pb"][next(lab for hi, lab in BUNT_PB if rt < hi)]
    for c, name in nm.items():                              # 기록은 있으나 규칙 기회가 없는 외국인도 0
        if int(c) not in prop and foreign(c, name):
            prop[int(c)] = 0.0
    if gb is not None:                                       # 기록 없는 선수(그 시즌 명단 '묶음' 칸 · 임시 코드 포함)도 미리 판정 — 재료에 함수를 넣지 않음(동시 계산이 재료를 pickle 함)
        for c in set(getattr(gb, "bnames", {}) or {}) | set(getattr(gb, "fix", {}) or {}):
            foreign(c)
    B["foreign_set"] = frozenset(c for c, v in _gc.items() if v)
    B["prop"], B["def"] = prop, B["pb"]["기회 10번 미만"]
    bt = x[yb & rule & x.s1.notna().to_numpy() & x.score_ok.astype(bool).to_numpy() & ~x["타석중상태변화"].astype(bool).to_numpy()]      # 12-05 리뷰 — 결과 분포도 규칙 범위(3점+ 뒤짐 · 측정뺌 뺌, 2-1 측정과 같음)
    res, pc = {}, {}
    for s_, g_ in bt.groupby(bt.s0.astype(int)):
        vc = pd.Series(list(zip(g_.s1.astype(int), g_.runs.fillna(0).astype(int), g_["번트갈래"].astype(str)))).value_counts().sort_index()      # 순서 고정(판다스 버전마다 같은 뽑기)
        cu = np.cumsum(vc.to_numpy() / vc.sum()); cu[-1] = 1.0
        res[int(s_)] = (cu.tolist(), list(vc.index))
        pc[int(s_)] = float(pd.to_numeric(g_["투구"], errors="coerce").mean())
    miss = [s_ for s_ in (1, 2, 3) if s_ not in res or not (pc.get(s_) == pc.get(s_))]
    if miss:
        raise ValueError(f"번트 규칙: 상황 {miss} 의 번트 결과 · 투구 수 재료가 없음(날짜 {date}) — 번트가 조용히 사라지지 않게 멈춤")
    B["res"], B["pc"], B["stamp"] = res, pc, bunt_stamp()
    B["n_foreign"] = len(B["foreign_set"])                  # 외국인 · 아시아쿼터로 판정한 타자 수(그 날짜 재료 — 보고용)
    return B


def bunt_prob(B, s, inn, lead, pos, b):
    """12-05 사용자 1-1 — 그 타석의 희생 번트 확률(무사 1 · 2 · 1·2루만, 3점 이상 뒤지면 0)."""
    if s not in (1, 2, 3) or lead < -2 or s not in B["res"]:
        return 0.0
    m = B["prop"].get(b)
    if m is None:                                           # 기록 · 규칙 기회가 없는 선수 — 외국인(미리 판정한 집합)이면 0, 아니면 10번 미만 칸. 재료는 바꾸지 않음
        m = 0.0 if b in B["foreign_set"] else B["def"]
    if m <= 0:
        return 0.0
    close = abs(lead) <= 1
    od = B["b"] * B["sit"][s] * B["ic"][(min(inn, 10) - 1) * 2 + int(close)] * B["sc"][min(lead + 2, 8)] * B["bo"][pos] * m
    if B["late"] is not None and inn >= 7 and close:
        od *= B["late"][s]
    return od / (1 + od)
IBB_STR_K, IBB_STR_DEF = "공개본에서 뺌", "공개본에서 뺌"            # 타자 세기 수축(타석) · 기록 없는 타자의 세기
_OB = [SS.IDX[o] for o in ("BB", "HBP", "1Bi", "1B", "2B", "3B", "HR", "4B", "K1B")]
_NAB = [SS.IDX[o] for o in ("BB", "HBP")]
_TB = np.zeros(NO); _TB[[SS.IDX["1Bi"], SS.IDX["1B"]]] = 1; _TB[SS.IDX["2B"]] = 2; _TB[SS.IDX["3B"]] = 3; _TB[[SS.IDX["HR"], SS.IDX["4B"]]] = 4


def _five(season):
    return [str(int(season) - i) for i in range(5)]


def inn_class(inn):
    """고의4구 규칙의 이닝 칸 — 1~3회 0 · 4~6회 1 · 7회 2 · 8회 3 · 9회 4 · 연장 5."""
    return 0 if inn <= 3 else 1 if inn <= 6 else min(inn - 5, 5)


def diff_class(d):
    """공격 팀 기준 점수 차 칸 — 4점+ 뒤 0 · 2~3 뒤 1 · 1 뒤 2 · 동점 3 · 1 앞 4 · 2~3 앞 5 · 4점+ 앞 6."""
    return 0 if d <= -4 else 1 if d <= -2 else 2 if d == -1 else 3 if d == 0 else 4 if d == 1 else 5 if d <= 3 else 6


def gap_class(g):
    return int(np.searchsorted(IBB_GAP, g, side="right"))


def vec_strength(v, L):
    """결과 13칸 확률 → 리그 대비 OPS 비(출루율 + 장타율, 리그 = 1)."""
    def ops(x):
        ab = 1 - x[_NAB].sum()
        return x[_OB].sum() + (float(x @ _TB) / ab if ab > 0 else 0.0)
    lo = ops(np.asarray(L, float))
    return float(ops(np.asarray(v, float)) / lo) if lo > 0 else 1.0


def ibb_feats(hist):
    """고의4구 후보 타석(1루가 비고 2루나 3루에 주자, 다음 타자를 아는 타석)의 재료 — 규칙을 재는 `ibb_rule` 과 시험이 같이 씀.
    반환 dict(ibb 실제 · s0 상태 · tc 이닝·점수 칸 · gc 세기 차 칸 · pc 좌우 칸 · wo 끝내기 칸 · season) 또는 None."""
    x = hist[["game_id", "pa_no", "season", "bat_team", "batter_code", "oc", "s0", "runs", "inning", "is_home_bat", "bhand", "throws"]]   # 쓰는 열만(넓은 표를 통째로 옮기면 느림)
    x = x[x.oc.notna()]
    if not len(x) or not (x.oc == "IBB").any():
        return None
    x = x.sort_values(["game_id", "pa_no"])
    r = x.runs.fillna(0)
    own = r.groupby([x.game_id, x.bat_team]).cumsum() - r
    allr = r.groupby(x.game_id).cumsum() - r
    diff = (2 * own - allr).to_numpy()
    # 그 시즌 타자 세기(고의4구 뺀 타석, 리그 = 1)
    y = x[x.oc.isin(SS.OUTS)]
    oi = y.oc.map(SS.IDX).to_numpy()
    ob = np.isin(oi, _OB).astype(float); ab = (~np.isin(oi, _NAB)).astype(float); tb = _TB[oi]
    t = pd.DataFrame({"s": y.season.to_numpy(), "c": y.batter_code.to_numpy(), "ob": ob, "ab": ab, "tb": tb, "n": 1.0})
    Ls = t.groupby("s")[["ob", "ab", "tb", "n"]].sum()
    a = t.groupby(["s", "c"])[["ob", "ab", "tb", "n"]].sum().join(Ls, on="s", rsuffix="_L")
    lob, lab, ltb = a.ob_L / a.n_L, a.ab_L / a.n_L, a.tb_L / a.n_L
    rel = (((a.ob + IBB_STR_K * lob) / (a.n + IBB_STR_K) + (a.tb + IBB_STR_K * ltb) / (a.ab + IBB_STR_K * lab)) / (lob + ltb / lab)).to_dict()
    st = pd.Series([rel.get(kk, IBB_STR_DEF) for kk in zip(x.season, x.batter_code)], index=x.index)
    nst = st.groupby([x.game_id, x.bat_team]).shift(-1)
    nbh = x.groupby(["game_id", "bat_team"]).bhand.shift(-1)
    s0 = x.s0.to_numpy().astype(int); b = s0 % 8
    m = ((b & 1) == 0) & (b >= 2) & nst.notna().to_numpy()
    if not m.any():
        return None
    # 12-02 사용자 — 1루가 찬 상태는 '말 9회 이후 동점 1·3루' 칸만 후보(끝내기 주자가 3루일 때 만루를 만드는 작전 — 다섯 시즌 81타석 중 17번).
    #   이 칸은 위 배율 모형과 따로 실측 비율 하나(`ibb_rule` 의 "q13"). 2-0 · 3-0 · 3-1 고의4구는 이미 볼넷(`SS.IBB_AS_BB`)이라 안 셈
    c13 = (b == 5)      # 무사 · 1사 · 2사 모두(한 칸 — 사용자 답 '이 칸만')
    c13 = c13 & (x.inning.to_numpy() >= 9) & x.is_home_bat.to_numpy().astype(bool) & (diff == 0) & nst.notna().to_numpy()
    n13 = (float((x.oc == "IBB").to_numpy()[c13].sum()), int(c13.sum()))
    s0 = s0[m]; b = b[m]
    inn = x.inning.to_numpy()[m]; df = diff[m]
    th = x.throws.to_numpy()[m]

    def adv(h):                                             # 타자가 투수 손에 유리한가(같은 손 = 불리)
        return (h != th).astype(int)
    return {"ibb": (x.oc == "IBB").to_numpy()[m].astype(float), "s0": s0, "season": x.season.to_numpy()[m],
            "tc": np.array([inn_class(int(i)) * 7 + diff_class(int(d)) for i, d in zip(inn, df)]),
            "gc": np.array([gap_class(v) for v in (st.to_numpy()[m] - nst.to_numpy()[m])]),
            "pc": adv(x.bhand.to_numpy()[m]) * 2 + adv(nbh.to_numpy()[m]),
            "wo": np.where((inn >= 9) & x.is_home_bat.to_numpy()[m].astype(bool) & (df == 0), np.where((b & 4) > 0, 2, 1), 0),
            "c13": n13}


def ibb_rule(hist, V=None, k=IBB_K, feats=None, mode="지금"):
    """고의4구 규칙(11-14 사용자 — "아무나가 아니라 강한 타자 상대, 1루가 비고 다른 루에 주자") — 지난 타석(5시즌)에서 잰 배율표.
    확률 = 주자 · 아웃 칸 비율(무사는 0) × 이닝 · 점수 차 × 다음 타자와의 세기 차 × 좌우 유불리(타자 → 다음 타자) × 끝내기 상황. 칸마다 (실제 + k) ÷ (기대 + k),
    다른 요인을 곱한 기대 위에 돌아가며 맞춤(겹치는 몫을 두 번 세지 않게). 11-14 클라우드 시험(해마다 맞히기, 로그손실)은 `IBB_K` 옆 주석.
    반환 {"q": {상태: 비율}, "time": (6, 7), "gap": (5,), "plat": (2, 2), "wo": (3,), "str": {타자: 세기}} 또는 None(재료 없음).
    타자 세기 = 잴 때는 그 시즌 OPS(고의4구 뺀 타석, IBB_STR_K 타석 수축, 리그 = 1) · 쓸 때는 그날 타자 벡터의 OPS(V 를 주면 "str" 에 담음)."""
    f = ibb_feats(hist) if feats is None else feats
    if f is None:
        return None
    ibb, s0 = f["ibb"], f["s0"]
    q = pd.Series(ibb).groupby(s0).mean().to_dict()
    q = {int(s): (0.0 if s // 8 == 0 else float(v)) for s, v in q.items()}          # 무사는 0(5시즌 4,573타석 중 13번)
    base = np.array([q[int(s)] for s in s0])
    out = {"q": q}
    n13 = f.get("c13", (0.0, 0))
    out["q13"] = n13[0] / n13[1] if n13[1] else 0.0          # 12-02 사용자 — 말 9회 이후 동점 1·3루 칸의 실측 비율(`ibb_feats`)
    facs = (("time", f["tc"], 42), ("gap", f["gc"], len(IBB_GAP) + 1), ("plat", f["pc"], 4), ("wo", f["wo"], 3))
    M = {name: np.ones(n) for name, _, n in facs}
    for _ in range(IBB_PASS):                               # 요인을 돌아가며 다시 맞춤(겹치는 몫이 한 요인에 몰리지 않게)
        for name, cls, n in facs:
            if mode == "승산":                               # 12-05 사용자 15 — 승산 방식: 기준 승산 × 배율들(확률 = 승산 ÷ (1 + 승산))
                E = base / np.maximum(1 - base, 1e-9)
                for nm2, cl2, _n in facs:
                    E = E * M[nm2][cl2]
                E = E / (1 + E)
            else:
                E = base.copy()
                for nm2, cl2, _n in facs:
                    E = E * M[nm2][cl2]
            for c in range(n):
                mm = cls == c
                if mm.any():
                    M[name][c] *= (ibb[mm].sum() + k) / (E[mm].sum() + k)
    out.update(M)
    out["mode"] = mode
    out["time"] = out["time"].reshape(6, 7); out["plat"] = out["plat"].reshape(2, 2)
    if V is not None:
        L = V["league"]
        out["str"] = {int(c): vec_strength(v[0], L) for c, v in V["bat"].items()}
    return out


def ibb_prob(R, s, inn, lead, sb_, snb, adv_b, adv_nb, wo):
    """고의4구 규칙 확률 — R = `ibb_rule`, s 상태 · inn 이닝 · lead 공격 팀 점수 차 · sb_/snb 타자 · 다음 타자 세기 · adv_* 투수 손에 유리한가(0/1) · wo 끝내기 칸(0 · 1 주자 2루 · 2 주자 3루)."""
    if s % 8 == 5:                                          # 12-02 사용자 — 1루가 찬 상태는 '말 9회 이후 동점 1·3루'(wo > 0 = 끝내기 주자가 나가 있는 동점) 칸만, 그 칸 실측 비율 그대로
        return float(R.get("q13", 0.0)) if wo > 0 else 0.0
    q = R["q"].get(s, 0.0)
    if q <= 0:
        return 0.0
    f = R["time"][inn_class(inn), diff_class(lead)] * R["gap"][gap_class(sb_ - snb)] * R["plat"][adv_b, adv_nb] * R["wo"][wo]
    md = R.get("mode", "지금")
    if md == "승산":                                          # 12-05 사용자 15
        if q >= 1:
            return "공개본에서 뺌"
        od = q / (1 - q) * f
        return float(min(od / (1 + od), "공개본에서 뺌"))
    return float(min(q * f, IBB_CAP[md]))


def run2(PA, OPS, SEA, S, date, gidp=None):
    """11-14 사용자 — 주루 · 작전 새 규칙의 재료(그 경기 전날까지, 5시즌). 설정(SEA.cfg)에서 켠 것만 담고, 아무것도 안 켰으면 {} (엔진이 예전과 똑같이 돎).
      SPEED_GROUP  "grp"  {항목: {주자(병살은 타자) 코드: 승산비}} — 발 묶음 배율(`_3_speed_group`). 진루 6항목은 리그 전이 × 묶음(개인 기록 대신),
                          병살은 지금 값(타구 성향 + 개인 기록) 위에 묶음이 더 설명하는 몫(11-14 시험: 묶음만 쓰면 지금보다 나쁘고, 얹으면 나음).
      G34_TEAM     "g34"  ({주자: 확률}, {팀: 확률}, 리그) — 땅볼 아웃 때 3루 주자 득점: 팀 + 개인(팀 확률 = 올해 + 작년, 리그 쪽 가상 100기회).
      STEAL5       "sb"   {항목: ({주자: 확률}, 리그)} — 도루 시도 · 성공을 선수 개인 5시즌으로(시도 = 최근에 무게, 성공 = 같은 무게). 2루 · 3루 도루 모두.
      STEAL_13     "sb13" 1·3루 도루를 따로 — {"try": ({주자: 시도율}, 리그), "outs": {아웃: 승산비}, "res": {아웃: 누적 확률 5칸}}. 결과 5칸은 주자와 무관(리그).
                          이때 "sb" 의 2루 도루는 1루만 있을 때 기록(sb1_*)으로.
      STEAL_12     "sb12" 1·2루에서 2루 주자가 3루 도루를 할 때 1루 주자(이중도루) — {"safe": 누적 확률 3칸(2루로 · 그대로 · 아웃), "out": 누적 확률 2칸(2루로 · 그대로)}.
                          2루 주자의 성공은 그 주자 확률 그대로, 1루 주자의 움직임만 리그 비율로(5시즌: 2루주자가 살면 54 % 는 1루주자도 2루로 · 5 % 는 1루주자가 잡힘, 2루주자가 잡히면 59 % 는 2루로).
      STEAL3_OUTS  "sb2o" {"try": {아웃: 승산비}, "safe": {아웃: 승산비}} — 3루 도루를 아웃 수별로.
      STEAL_BAN    "sb_ban" 점수 차가 이 값 이상이면(앞서든 뒤지든) 도루 안 함.
      STEAL_DIFF   "sb_diff" {(7회 이후인가, 점수 차 칸 `sb_dcls`): 승산비} — 1루만 있을 때의 2루 도루 시도율에 곱함(11-14 사용자). 뒤지면 덜 뛰고 앞서면 더 뜀
                          (5시즌 61,161기회 실제 ÷ 기대: 4 ~ 5점 뒤짐 0.4 · 2 ~ 3점 뒤짐 0.7 · 동점 1.1 · 1점 앞섬 1.4 · 2 ~ 5점 앞섬 1.5, 7회 이후에는 더 벌어짐).
                          배율 = 그 칸의 실제 시도 ÷ 그 칸 주자들의 평소 시도율로 기대한 시도(승산비, 칸마다 가상 기회 200)를 전체의 실제 ÷ 기대로 나눈 값 —
                          전체 도루 수는 그대로 두고 칸 사이의 차이만 넣음. 성공률은 점수 차와 무관해 안 건드림.
      RESP_RUNNER  "resp" 책임 주자(야구규칙 9.16(g)) — 주자가 득점하면 그 주자를 내보낸 투수의 실점으로. 팀 점수 · 경기 결과는 안 바뀌고 투수별 실점만 옮겨짐.
      IBB_RULE     "ibbr" `ibb_rule`.
      PINCH_RUN    "pr"   대주자(`_3_pinch_run`) — {"tab" 교체 확률 · "outs" 아웃 배율 · "who" {선수: 대주자 횟수} · "G" 발 묶음 · "roster" {팀: 그 날짜 1군 타자}}.
                          명단은 `SEA.day_bat`(노트북이 `_3_pinch_run.day_bat` 으로 넣음) — 없으면 이 규칙은 빠짐. 대주자로 5번 이상 나왔는데 묶음 표에 없는 선수는 묶음 8 로.
                          "bunt" (누적 확률, [(끝 상태, 득점)]) — 타격 기록 없는 대주자가 무사 1루에 치게 되면 희생번트 시도(실측 분포), 그 밖에는 삼진."""
    c = SEA.cfg
    V_ = S.get("V") or {}
    vb = V_.get("bat") or {}
    mk = (str(date), SEA.season, len(PA), len(OPS), len(vb), round(float(sum(v[0][0] for v in list(vb.values())[:40])), 9), tuple(sorted((f, str(v)) for f, v in c.items() if f in _RUN2_FLAGS)), id(getattr(SEA, "day_bat", None)),
          bunt_stamp() if c.get("BUNT_RULE") in ("그대로", "엇갈림") else None)      # 12-05 리뷰 — 배율표 내용
    hit = _RUN2_MEMO.get(mk)
    if hit is not None:
        return hit
    out = _run2(PA, OPS, SEA, S, date, gidp)
    if len(_RUN2_MEMO) >= 4:
        _RUN2_MEMO.pop(next(iter(_RUN2_MEMO)))
    _RUN2_MEMO[mk] = out
    return out


_RUN2_FLAGS = ("SPEED_GROUP", "G34_TEAM", "STEAL5", "STEAL_13", "STEAL_12", "STEAL3_OUTS", "STEAL_BAN", "STEAL_DIFF", "IBB_RULE", "PINCH_RUN", "RESP_RUNNER", "BUNT_RULE", "IBB_MODE")
SB_DIFF_K = "공개본에서 뺌"          # 점수 차 칸의 시도율을 '그 칸 주자들의 평소 시도율' 쪽으로 당기는 가상 기회 수
SB_DIFF_MIN = 300        # 칸의 기회가 이보다 적으면 배율 1


def sb_dcls(lead):
    """공격 팀 점수 차 → 도루 시도 칸 0 ~ 6: −5 ~ −4 · −3 ~ −2 · −1 · 0 · +1 · +2 ~ +3 · +4 ~ +5 (6점 차 이상은 STEAL_BAN 이 막음 — 양 끝 칸으로)."""
    if lead <= -4:
        return 0
    if lead <= -2:
        return 1
    if lead >= 4:
        return 6
    if lead >= 2:
        return 5
    return int(lead) + 3
_RUN2_COLS = ["game_id", "pa_no", "season", "game_date", "bat_team", "batter_code", "oc", "s0", "s1", "runs", "outs", "outs_made", "score_ok", "타석중상태변화",
              "inning", "is_home_bat", "bhand", "throws", "병살값"]      # 11-27 사용자 — '병살값'(실책이 낀 땅볼의 병살 확률): 묶음의 병살 배율(`gidp_events`)이 타석표의 병살값을 쓰게
_RUN2_BUNT = ["bat_order", "batter_name", "투구", "번트시도", "번트측정뺌", "번트갈래"]      # 12-05 사용자 1-1 — 번트 규칙이 켜졌을 때만 더 읽는 칸(타순 · 이름 · 투구 수 · 번트 칸)
FLAG_OFF = (None, False, "끔", "지금")      # 12-05 사용자 — 이름으로 끄는 스위치(BUNT_RULE '끔' · IBB_MODE '지금')는 꺼진 것으로 셈(예전 설정과 같게 돎)


def _flag_on(c, f):
    v = c.get(f)
    return bool(v) and not (isinstance(v, str) and v in FLAG_OFF)


_RUN2_MEMO = {}          # 같은 날짜 · 같은 재료로 다시 부르면(하루 5경기) 한 번만 계산


def _run2(PA, OPS, SEA, S, date, gidp=None):
    c = SEA.cfg
    flags = _RUN2_FLAGS
    if not any(_flag_on(c, f) for f in flags):
        return {}
    if not any(_flag_on(c, f) for f in flags if f != "RESP_RUNNER"):      # 11-26 시간 — 책임 주자만 켜졌으면(포스트시즌 설정) 아래 5시즌 표를 자를 일이 없음. 결과는 같음
        return {"resp": True}
    season = SEA.season
    d = str(date).replace("-", "")
    ss = _five(season)
    o = OPS.loc[OPS.season.isin(ss) & ((OPS.season != season) | (OPS.d < d)), ["item", "code", "team", "outs", "ok", "d", "season"] + [x_ for x_ in ("lead", "inn") if x_ in OPS.columns]]
    for _f, _ok in (("BUNT_RULE", BUNT_VALUES), ("IBB_MODE", IBB_VALUES)):      # 12-05 리뷰 — 값 오타가 조용히 '끔'이 되지 않게
        if c.get(_f) is not None and c.get(_f) not in _ok:
            raise ValueError(f"설정 {_f} = {c.get(_f)!r} — 쓸 수 있는 값 {_ok}")
    if _flag_on(c, "IBB_MODE") and not c.get("IBB_RULE"):     # 리뷰 — 고의4구 방식만 켜고 규칙을 끄면 값이 조용히 무시됨
        raise ValueError(f"설정 IBB_MODE = {c.get('IBB_MODE')!r} 인데 IBB_RULE 이 꺼져 있음 — 둘을 같이 켜거나 IBB_MODE 를 '지금'으로")
    _bon = c.get("BUNT_RULE") in ("그대로", "엇갈림")
    hist = PA.loc[PA.season.isin(ss) & ((PA.season != season) | (PA.game_date < str(date))), _RUN2_COLS + (_RUN2_BUNT if _bon else [])]      # 쓰는 열만(넓은 표를 통째로 옮기면 느림)
    out = {}
    odds = lambda p: p / (1 - p)
    pr = None
    if c.get("PINCH_RUN"):
        db = (getattr(SEA, "day_bat", None) or {}).get(str(date))
        if db:
            pr = dict(PRN.load(season), roster=db)          # 12-01 사용자 — 그 시즌 전까지의 기록으로 만든 표(시즌 줄이 없으면 멈춤)
            G = SG.by_date(PA, OPS, date)                    # 11-27 사용자 — 발 묶음은 그 주 전날까지의 기록으로(묶음 표 CSV 에는 뒤 날짜가 들어 있음). 대주자 확률표 · 횟수표는 그 시즌 전까지의 표(12-01)
            for cc, n_ in pr["who"].items():                 # 대주자 전문 선수(기회가 적어 묶음이 없음, 대주자 5번 이상)는 묶음 8
                if n_ >= 5 and cc not in G:
                    G[cc] = 8
            pr["G"] = G
            # 타격 기록이 없는 대주자의 타석(사용자 11-14): 무사 1루면 희생번트 시도 — 그 결과는 지난 무사 1루 희생번트 시도의 실측 분포(끝 상태 · 득점), 나머지는 삼진
            bn = hist[hist.oc.isna() & (hist.s0 == 1) & hist.s1.notna() & hist.score_ok.astype(bool) & ~hist["타석중상태변화"].astype(bool)]   # 타석표에서 결과 칸이 빈 타석 = 희생 시도
            if len(bn) >= 100:
                vc = pd.Series(list(zip(bn.s1.astype(int), bn.runs.fillna(0).astype(int)))).value_counts()
                cu = np.cumsum(vc.to_numpy() / vc.sum()); cu[-1] = 1.0
                pr["bunt"] = (cu.tolist(), [(int(a), int(b_)) for a, b_ in vc.index])
            out["pr"] = pr
    if c.get("SPEED_GROUP"):
        G = pr["G"] if pr is not None else SG.by_date(PA, OPS, date)      # 11-27 사용자 — 날짜별 묶음(4번처럼 명단이 없는 갈래도 같은 묶음)
        grp = SG.runner_ratios(o, G)
        if gidp is not None and gidp[1] and 0 < gidp[1] < 1:
            ev = gidp_events(hist)
            if len(ev):
                e = np.clip(ev.code.map(gidp[0]).fillna(gidp[1]).to_numpy(float), 1e-4, 1 - 1e-4)
                r = SG.ratios(ev, G, cell=None, exp=e)
                grp["gidp"] = {cc: r[g] for cc, g in G.items()}
        out["grp"] = grp
    if c.get("G34_TEAM"):
        x = o[o.item == "g34_free"]
        if len(x):
            L = float(x.ok.mean())
            xt = x[x.season.astype(int) >= int(season) - 1]
            tg = xt.groupby("team").ok.agg(["sum", "size"])
            tp = ((tg["sum"] + G34_TEAM_K * L) / (tg["size"] + G34_TEAM_K)).to_dict()
            xc = x.dropna(subset=["code"]).sort_values("d")
            a = xc.groupby("code").agg(s=("ok", "sum"), n=("ok", "size"), t=("team", "last"))
            out["g34"] = ({int(k): float((r.s + G34_K * tp.get(r.t, L)) / (r.n + G34_K)) for k, r in a.iterrows()}, {k: float(v) for k, v in tp.items()}, L)
    s13 = bool(c.get("STEAL_13")) and (o.item == "sb13_try").any()
    if c.get("STEAL5") or s13:
        wt = {s_: w for s_, w in zip(ss, RUN5_TRY_W)}
        we = {s_: 1.0 for s_ in ss}
        sb = {}
        for name, item, w, k in (("sb_try", "sb1_try" if s13 else "sb_try", wt, 9), ("sb_safe", "sb1_safe" if s13 else "sb_safe", we, 50),
                                 ("sb2_try", "sb2_try", wt, 9), ("sb2_safe", "sb2_safe", we, 50)):
            sb[name] = item_rates(o[o.item == item], w, k)
        out["sb"] = sb
        if s13:
            x = o[o.item == "sb13_try"]
            tr = item_rates(x, wt, 9)
            La = float(x.ok.mean())
            oo = {}
            for k_, g_ in x.groupby("outs"):
                pr = float(g_.ok.mean())
                oo[int(k_)] = odds(pr) / odds(La) if (len(g_) >= 100 and 0 < pr < 1 and 0 < La < 1) else 1.0
            rs = o[o.item == "sb13_res"]
            allc = np.bincount(rs.ok.to_numpy().astype(int), minlength=5)[:5].astype(float)
            pa_ = allc / max(allc.sum(), 1.0)
            res = {}
            for k_ in (0, 1, 2):
                cnt = np.bincount(rs.ok[rs.outs == k_].to_numpy().astype(int), minlength=5)[:5].astype(float)
                pr = (cnt + 50 * pa_) / (cnt.sum() + 50)
                cu = np.cumsum(pr); cu[-1] = 1.0
                res[k_] = cu.tolist()
            out["sb13"] = {"try": tr, "outs": oo, "res": res}
    if c.get("STEAL_DIFF") and "lead" in o.columns:
        x = o[(o.item == "sb1_try") & o.lead.notna() & o.inn.notna()]
        ban = c.get("STEAL_BAN") or 99
        x = x[x.lead.abs() < ban]
        if len(x) >= 2000:
            dd, L0 = (out["sb"]["sb_try"] if (out.get("sb") and s13) else item_rates(x, {s_: w for s_, w in zip(ss, RUN5_TRY_W)}, 9))
            e = np.clip(x.code.map(dd).fillna(L0).to_numpy(float), 1e-4, 1 - 1e-4)
            cl = np.array([sb_dcls(v) for v in x.lead.to_numpy(float)])
            late = x.inn.to_numpy(float) >= 7
            y = x.ok.to_numpy(float)
            sd = {}
            r0 = odds(float(y.mean())) / odds(float(e.mean())) if 0 < y.mean() < 1 else 1.0      # 전체 수준은 안 바꿈(칸 사이의 차이만) — 배율을 전체 실제 ÷ 기대로 나눔
            for lt in (False, True):
                for k_ in range(7):
                    m = (cl == k_) & (late == lt)
                    n = int(m.sum())
                    if n < SB_DIFF_MIN:
                        continue
                    pe = float(e[m].mean())
                    po = (y[m].sum() + SB_DIFF_K * pe) / (n + SB_DIFF_K)
                    if 0 < po < 1 and 0 < pe < 1:
                        sd[(lt, k_)] = float(odds(po) / odds(pe) / r0)
            if sd:
                out["sb_diff"] = sd
    if c.get("STEAL_12"):
        rs = o[o.item == "sb12_res"].ok.to_numpy().astype(int)
        if len(rs) >= 100:
            cnt = np.bincount(rs, minlength=5)[:5].astype(float)
            a, b_ = cnt[:3], cnt[3:5]
            if a.sum() > 0 and b_.sum() > 0:
                ca, cb = np.cumsum(a / a.sum()), np.cumsum(b_ / b_.sum())
                ca[-1] = 1.0; cb[-1] = 1.0
                out["sb12"] = {"safe": ca.tolist(), "out": cb.tolist()}
    if c.get("STEAL3_OUTS"):
        d2 = {}
        for name, item in (("try", "sb2_try"), ("safe", "sb2_safe")):
            x = o[o.item == item]
            La = float(x.ok.mean()) if len(x) else 0.0
            d2[name] = {}
            for k_, g_ in x.groupby("outs"):
                pr = float(g_.ok.mean())
                d2[name][int(k_)] = odds(pr) / odds(La) if (len(g_) >= 30 and 0 < pr < 1 and 0 < La < 1) else 1.0
        out["sb2o"] = d2
    if c.get("STEAL_BAN"):
        out["sb_ban"] = int(c["STEAL_BAN"])
    if c.get("RESP_RUNNER"):
        out["resp"] = True                                   # 11-14 책임 주자 — 주자 득점은 내보낸 투수의 실점(`_4_season_run._half_run`)
    if c.get("IBB_RULE"):
        out["ibbr"] = ibb_rule(hist, S["V"], mode=c.get("IBB_MODE") or "지금")      # 12-05 사용자 15 — 지금(곱 · 상한) · 승산 · 곱상한
    if _bon:                                                  # 12-05 사용자 1-1 — 희생 번트 규칙(무사 1 · 2 · 1·2루)
        out["bunt"] = bunt_rule(hist, season, str(date), c["BUNT_RULE"], gb=getattr(SEA, "gb", None))
    return out


def pitch_own(PA, season, date):
    """투수 본인의 타석당 투구 수(전년도 + 그 시즌 전날까지, 표본 수 제한 없음) — **옛 표본 길**(5번 옛 운용 규칙 비교 전용, `SS.pitch_lists` 설명).
    11-30 — 표본 = 끝낸 투수가 그 타석에서 던진 공(끝투수투구), 제외 줄(경기째 · 등판전부 · 투구수만)은 뺌."""
    PA = SS.mat_pitch(PA)
    sn = PA.season.astype(int)
    x = PA[(sn >= int(season) - 1) & (sn <= int(season)) & ((PA.season != season) | (PA.game_date < str(date)))]   # 11-26 — 위쪽 끝(그 시즌까지): 예전엔 뒤 시즌이 전부 들어갔음
    t = x["끝투수투구"].to_numpy()
    return {int(k): t[v] for k, v in x.groupby("pitcher_code").indices.items()}


def runner_k(base_k):
    """주루 항목 k — `_3_baserun_actual.RUN_K` 위에 이 모듈의 새 항목 k 를 얹음."""
    k = dict(base_k)
    k.update({it: K_ITEM[it] for it in RUN_ITEMS})
    return k

"""
2번 노트북 A 묶음(1 ~ 6부) · 12부 — 타순 · 타석 상황 분석을 **3번 10부 엔진**으로 (2026-10-27 사용자 "최신 엔진으로 싹 바꿔야지")
=========================================================================================================================
예전 2번은 타순 전용 계산기(`_3_engine` — AdvParams · IdEvaluator · LineupEvaluator · `_3_state_value`)를 썼음. 지금은 3번 · 6 · 7번과 같은 엔진:
  선수 확률   = 3번 확정 규칙(`_4_season_pit.Season`, 전년도 수축 + 그 시즌 섞기) · **시즌 끝 기준**(수집된 그 시즌 기록 전부 — 정규시즌 마지막 경기
               다음 날 엔진이 쓸 값, 사용자 10-27)
  상대 투수   = **리그 평균 투수**(사용자 10-27) — 좌투 · 우투 비율은 그 시즌 실제 비율(그 타자 손이 만난 투수 손 비율)로 섞음.
               리그 평균 투수와의 log5 는 타자 확률 그대로이므로, 남는 것은 좌우 배율(리그 좌우 × 그 타자 개인 좌우)뿐.
  병살 · 고의4구 = 선수별(`_4_season_ind.extras` — 개인 승산비), 주루 · 도루 = 선수별(`_4_season_run.runner_rates`, 3시즌 무게 — 값은 공개본에서 뺌)
  타순 계산   = 9! 은 개인화 마르코프(24상태 — 병살 · 고의4구 개인 값은 들어가고, 루상 주자가 누구인지는 모름)로 줄 세우고,
               상위 `N_TOP` 개를 주자 신원 정확 계산(`_4_lineup_exact.Exact` — 주자마다 주루 · 도루 능력)으로 다시 봄(3번 10부 · 6 · 7번과 같은 방식).
  구장       = 기본 중립(구장 배율 1). `stadium` 을 주면 그 구장 배율.
다른 노트북의 저장 열쇠에는 안 들어감(2번 노트북 전용 — 2번의 저장 열쇠에는 이 모듈과 그것이 부르는 모듈의 지문이 들어감).
아래 `build` · `markov9` · `stage` 는 2번 노트북이 쓰는 저장 계산, `state_freq` · `state_tables` 는 12부 표.
"""
import itertools

import numpy as np
import pandas as pd

import _3_engine as EN
import _4_lineup_exact as LX
import _4_season_ind as IND
import _4_season_lineup as SL
import _4_season_pit as SP
import _4_season_run as RS
import _4_season_sim as SS

NO = SS.NO
N_TOP = 20          # 9! 마르코프 상위 몇 개를 주자 신원 정확 계산으로 다시 볼지(3번 10부는 5 — 분석이라 넉넉히)


def cfg3(my="LG"):
    """3번 노트북 설정 셀과 같은 확정 규칙(10-28 재시험 반영 — 값은 공개본에서 뺌). 바뀌면 여기도 맞출 것."""
    return dict(MY_TEAM=my, K_BAT="공개본에서 뺌", K_PIT="공개본에서 뺌", K_BLEND="공개본에서 뺌", K_BLEND_PIT="공개본에서 뺌", PIT_LEAGUE="역할",
                PIT_K="공개본에서 뺌", PIT_NEW_START=True, PIT_W2="공개본에서 뺌", PIT_K_COMP="공개본에서 뺌",
                MIN_PRIOR_PA="공개본에서 뺌", K_NEW="공개본에서 뺌", MIN_CUR_PA="공개본에서 뺌", BAT_NEW_START="집단", PIT_FIRST_START="집단", ROSTER_START=True,
                K_H2H="공개본에서 뺌", ERRORS_AS_OUTS=True, ENV_YEARS="공개본에서 뺌", MAX_INN="공개본에서 뺌")


def run_weights(season):
    """주루 시즌 무게 — 3번 노트북 RUN_W 와 같음(값은 공개본에서 뺌)."""
    s = int(season)
    return {str(s): "공개본에서 뺌", str(s - 1): "공개본에서 뺌", str(s - 2): "공개본에서 뺌"}


class Study:
    """시즌 끝 기준 엔진 재료 한 벌 — SEA · S(선수 확률) · X(개인 병살 · 고의4구 · 좌우 · 구장) · RR(주루) · 마르코프 표."""

    def __init__(self, PA, raw=None, season="2026", prior="2025", my="LG", run_w=None, cfg=None, ops=None):
        """PA = `_4_season_sim.pa_table` 타석표(여러 시즌). 주루 기회는 ops(시즌별 `RS.opps_by_date` 를 이어 붙인 표)를 주거나,
        안 주면 raw(통합 CSV 표)에서 만듦."""
        self.season, self.prior, self.my = str(season), str(prior), my
        self.cfg = cfg or cfg3(my)
        self.run_w = run_w or run_weights(season)
        self.SEA = SP.Season(PA, self.season, self.prior, self.cfg)
        self.date = "9999-12-31"                                   # 시즌 끝 = 수집된 그 시즌 기록 전부
        self.S = self.SEA.state(self.date)
        if ops is None:
            ops = pd.concat([RS.opps_by_date(raw, s) for s in self.run_w if (PA.season == s).any()], ignore_index=True)
        self.OPS = ops
        self.RR = RS.runner_rates(self.OPS, self.run_w, upto="99991231", cur_season=self.season,
                                  k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
        self.X = IND.extras(SP.drop_pos(PA), self.OPS, self.SEA, self.S, self.run_w, self.date)
        self.Mk = SL.markov_tables(self.SEA)
        self.L = self.S["V"]["league"] / self.S["V"]["league"].sum()
        self.share = self._hand_share(PA)
        self.names = self.SEA.names

    # ---- 리그 평균 투수의 좌 · 우 비율
    def _hand_share(self, PA):
        PA = SS.mat(PA)                                              # 11-30 — 배우는 재료(엔진 제외 줄 뺌)
        x = PA[PA.season == self.season]
        hb = x.batter_code.map(self.SEA.hb).fillna("R").to_numpy()
        hp = x.pitcher_code.map(self.SEA.hp).fillna("R").to_numpy()
        out = {}
        for bh in ("L", "R"):
            m = hb == bh
            out[bh] = float((hp[m] == "L").mean()) if m.any() else float((hp == "L").mean())
        out["S"] = float((hp == "L").mean())
        return out                                                  # 그 손 타자가 만난 좌투 비율

    # ---- 타자 확률 — 리그 평균 투수 상대
    def vector(self, c, personal_plat=True, stadium=None):
        V, L = self.S["V"], self.S["V"]["league"]
        bv = V["bat"].get(int(c), (L,))[0]
        bh = self.SEA.hb.get(int(c), "R")
        pk = self.X["park"].get(stadium, np.ones(NO)) if stadium else np.ones(NO)
        sL = self.share.get(bh, self.share["S"])
        out = np.zeros(NO)
        for ph, w in (("L", sL), ("R", 1.0 - sL)):
            if w <= 0:
                continue
            eb = ("L" if ph == "R" else "R") if bh == "S" else bh
            pl = self.SEA.E["plat"].get((eb, ph), np.ones(NO))
            if personal_plat:
                pl = pl * self.X["plat"].get(("b", int(c), ph), 1.0)
            out += w * SS.matchup(bv, L, L, pl, pk, None, None)      # 리그 평균 투수 — log5(b, L, L) = b
        return out / out.sum()

    def vectors(self, codes, personal_plat=True, stadium=None):
        return {int(c): self.vector(c, personal_plat, stadium) for c in codes}

    # ---- 바꿔 끼우기(3 · 4부) — 병살 · 주루를 리그 값으로
    def X_with(self, personal_gidp=True):
        if personal_gidp:
            return self.X
        x = dict(self.X); x["gidp"] = {}                            # 모든 타자 = 리그 병살 승산
        return x

    def RR_with(self, personal_run=True):
        return self.RR if personal_run else ({}, self.RR[1])         # 모든 주자 = 리그 주루 · 도루

    # ---- 계산기
    def mats(self, vec, X=None):
        X = self.X if X is None else X
        return {c: SL.player_matrix_x(v, self.Mk, self.SEA, c, X) for c, v in vec.items()}

    def exact(self, vec, RR=None, X=None):
        return LX.Exact(self.SEA, vec, self.RR if RR is None else RR, self.X if X is None else X)

    @staticmethod
    def markov_all(mats, codes9):
        """9! 전수(개인화 마르코프) — (타순 인덱스 배열 (362880, 9), 경기당 기대득점 배열)."""
        lus, vals = EN.evaluate_all(SL.Evaluator([mats[c] for c in codes9]))
        return np.asarray(lus), np.asarray(vals, float)

    @staticmethod
    def markov(mats, order):
        return SL.runs_of([mats[c] for c in order])

    def best(self, codes9, vec, X=None, RR=None, exact=True, n_top=N_TOP, all9=None):
        """9명의 최적 타순 — 9! 마르코프 → (exact 면) 상위 n_top 을 정확 계산. 반환 dict(타순 코드 · 기대득점 · 마르코프 9! · 상위 표)."""
        X = self.X if X is None else X
        m = self.mats(vec, X)
        lus, vals = all9 if all9 is not None else self.markov_all(m, codes9)
        top = np.argsort(-vals)[:n_top]
        if not exact:
            o = [codes9[i] for i in lus[top[0]]]
            return {"타순": o, "기대득점": float(vals[top[0]]), "lus": lus, "vals": vals, "방식": "마르코프"}
        EX = self.exact(vec, RR, X)
        rows = []
        for r, i in enumerate(top):
            o = [codes9[j] for j in lus[i]]
            e, _ = EX.expected(o)
            rows.append({"마르코프 순위": r + 1, "타순": o, "마르코프": float(vals[i]), "정확": e})
        t = pd.DataFrame(rows).sort_values("정확", ascending=False).reset_index(drop=True)
        return {"타순": t.타순.iloc[0], "기대득점": float(t.정확.iloc[0]), "lus": lus, "vals": vals, "상위": t, "방식": "정확", "EX": EX}

    @staticmethod
    def rank_of(lus, vals, codes9, order):
        """9! 마르코프 줄에서 그 타순의 순위(1 = 최고)."""
        idx = tuple(codes9.index(c) for c in order)
        pos = np.where((lus == np.array(idx)).all(1))[0]
        if not len(pos):
            return None
        return int((vals > vals[pos[0]]).sum()) + 1

    # ---- 이닝별 · 상태 분포
    @staticmethod
    def by_inning(EX, order, innings=9):
        """정확 계산 — 이닝별 기대득점(길이 innings). 1회는 1번부터, 그 뒤는 앞 이닝이 끝난 곳에 따라."""
        er, nxt = np.zeros(9), np.zeros((9, 9))
        for lead in range(9):
            res = EX.inning(order, lead)                                # (다음 선두 9, 득점)
            nxt[lead] = res.sum(1)
            er[lead] = float((res * np.arange(res.shape[1])).sum())
        nxt = nxt / np.maximum(nxt.sum(1, keepdims=True), 1e-12)
        p = np.zeros(9); p[0] = 1.0
        out = np.zeros(innings)
        for i in range(innings):
            out[i] = p @ er
            p = p @ nxt
        return out

    @staticmethod
    def visits(mats, order):
        """타순 자리별 타석-가중 24상태 분포(개인화 마르코프 — 주자가 누구인지는 안 봄). (9, 24)."""
        return SL.Evaluator([mats[c] for c in order]).visit_distribution(tuple(range(9)))

    # ---- 12부 상태가치
    def state_value(self, codes, X=None):
        """리그 평균 타자만 계속 나온다고 본 24상태 기대득점 V(s)와, 선수마다 '첫 타석에만 그 선수, 뒤는 리그 평균' 이득 V_p(s) − V(s).
        선수 확률 = 리그 평균 투수 상대(좌우 배율 포함) · 병살 · 고의4구 개인 값. 24상태(주자가 누구인지는 안 봄 — 주루 개인 값 없음)."""
        X = self.X if X is None else X
        TT, RR_, q, TR = self.Mk
        lm = SL.player_matrix(self.L, self.Mk)                      # 리그 평균 타자(리그 병살 · 고의4구)
        T, R = lm[0][:, :24], lm[1]
        V = np.linalg.solve(np.eye(24) - T, R)
        rows = {}
        for c in codes:
            Tp, Rp, _ = SL.player_matrix_x(self.vector(c), self.Mk, self.SEA, int(c), X)
            rows[int(c)] = Rp + Tp[:, :24] @ V - V
        return V, rows


# ---- 저장해 쓰는 계산(2번 노트북) — 열쇠 key0 = 자료 · 코드 · 설정 지문(노트북이 만듦) + 아래 인자 ----
def build(PA, raw, season, my, folder, data_key):
    """시즌 끝 기준 `Study` — 주루 기회(시즌마다 약 7초)는 저장(열쇠 = `_4_season_run` 과 그것이 부르는 모듈의 지문 · 자료 · 시즌)."""
    import _1_auto as AUTO
    ops = []
    for s in run_weights(season):
        if not (PA.season == s).any():
            continue
        o, _ = SS.cached(folder, f"주루기회_{s}", SS.key(AUTO.code_hash(RS), data_key, s), lambda s=s: RS.opps_by_date(raw, s))
        ops.append(o)
    return Study(PA, season=season, prior=str(int(season) - 1), my=my, ops=pd.concat(ops, ignore_index=True))


def markov9(ST, codes9, folder, key0, plat=True, stadium=None, gidp=True):
    """9! 전수(개인화 마르코프) — (타순 인덱스 (362880, 9) uint8, 경기당 기대득점). 0번 줄 = 적은 순서 그대로(현재 타순)."""
    codes9 = [int(c) for c in codes9]
    tag = SS.key(plat, stadium, gidp)[:8]

    def calc():
        lus, vals = ST.markov_all(ST.mats(ST.vectors(codes9, plat, stadium), ST.X_with(gidp)), codes9)
        return lus.astype(np.uint8), vals

    (lus, vals), hit = SS.cached(folder, f"9!_{tag}", SS.key(key0, "9!", codes9, plat, stadium, gidp), calc)
    return lus, vals, hit


def stage(ST, codes9, folder, key0, plat=True, stadium=None, gidp=True, run=True, exact=True, n_top=N_TOP, markov=None):
    """한 단계의 최적 타순 — 9! 마르코프(markov=(plat, stadium, gidp) 를 주면 그 9! 을 빌려 줄 세움)로 줄 세우고,
    exact 면 상위 n_top 개를 주자 신원 정확 계산(그 단계의 좌우 · 구장 · 병살 · 주루)으로 다시 봄.
    반환 dict — 타순(코드) · 기대득점 · 현재(적은 순서 그대로의 값) · 상위(표, exact 일 때) · 9!(lus, vals) · 저장(읽었나)."""
    codes9 = [int(c) for c in codes9]
    mk = tuple(markov) if markov else (plat, stadium, gidp)
    lus, vals, hit9 = markov9(ST, codes9, folder, key0, *mk)
    if not exact:
        i = int(np.argmax(vals))
        return {"타순": [codes9[j] for j in lus[i]], "기대득점": float(vals[i]), "현재": float(vals[0]),
                "lus": lus, "vals": vals, "방식": "마르코프", "저장": hit9}

    def calc():
        EX = ST.exact(ST.vectors(codes9, plat, stadium), ST.RR_with(run), ST.X_with(gidp))
        rows = []
        for r, i in enumerate(np.argsort(-vals)[:n_top]):
            o = [codes9[j] for j in lus[i]]
            rows.append({"마르코프 순위": r + 1, "타순": o, "마르코프": float(vals[i]), "정확": float(EX.expected(o)[0])})
        t = pd.DataFrame(rows).sort_values("정확", ascending=False).reset_index(drop=True)
        return {"상위": t, "현재": float(EX.expected(codes9)[0])}

    tag = SS.key(plat, stadium, gidp, run, mk)[:8]
    r, hit = SS.cached(folder, f"단계_{tag}", SS.key(key0, "단계", codes9, plat, stadium, gidp, run, n_top, mk), calc)
    t = r["상위"]
    return {"타순": list(t.타순.iloc[0]), "기대득점": float(t.정확.iloc[0]), "현재": r["현재"], "상위": t,
            "lus": lus, "vals": vals, "방식": "정확", "저장": hit and hit9}


def state_freq(PA, season):
    """그 시즌 리그 전체 타석의 시작 상태(24) 빈도 — 12부 아웃카운트 요약의 가중치.
    11-30 사용자 — 엔진 제외 판정표의 '경기째' 경기만 통째로 뺌(4번 득점 가치와 같은 기준 — 등판 단위는 둠). 칸이 없는 옛 타석표면 멈춤."""
    SS.need_cols(PA, "state_freq")
    PA = PA[PA[SS.EXC_COL] != SS.VER.EXC_GAME]
    s0 = PA.loc[PA.season == str(season), "s0"].astype(int)
    return np.bincount(s0[s0 < 24], minlength=24).astype(float)


def state_tables(ST, codes, freq, info):
    """12부 표 — 리그 상태가치(24) · 선수 × 24상태 이득 · 아웃카운트 요약(예전 `_3_state_value.run_all` 과 같은 모양).
    codes = 볼 선수 코드, freq = `state_freq`, info = 선수 코드 → {타자, PA, OPS, HR} (표에 붙일 기록)."""
    V, rows = ST.state_value(codes)
    lab = labels()
    names = [info[int(c)]["타자"] for c in codes]
    gain = pd.DataFrame([rows[int(c)] for c in codes], index=names, columns=lab)
    re_tab = pd.DataFrame({"상태": lab, "리그기대득점": V.round(3), "발생타석": freq.astype(int)})
    g = gain.values
    cols = {}
    for o in range(3):
        sl = slice(o * 8, (o + 1) * 8)
        cols[f"{o}사"] = g[:, sl] @ (freq[sl] / freq[sl].sum())
    cols["전체"] = g @ (freq / freq.sum())
    t = pd.DataFrame(cols, index=gain.index).round(4)
    t.insert(0, "PA", [int(info[int(c)]["PA"]) for c in codes])
    t.insert(1, "OPS", [info[int(c)]["OPS"] for c in codes])
    t.insert(2, "HR", [int(info[int(c)]["HR"]) for c in codes])
    t.insert(3, "gidp", [round(float(ST.X["gidp"].get(int(c), ST.X["gidp_L"])), 3) for c in codes])
    t.insert(4, "ibb", [round(float(ST.X["ibb"].get(int(c), ST.X["ibb_L"])), 3) for c in codes])
    t["2사−0사"] = (t["2사"] - t["0사"]).round(4)
    t["0사순위"] = t["0사"].rank(ascending=False).astype(int)
    t["2사순위"] = t["2사"].rank(ascending=False).astype(int)
    t["순위변동"] = t["0사순위"] - t["2사순위"]                    # +면 2사에 상대적으로 유리
    t["시즌환산"] = (t["전체"] * t.PA).round(3)
    outs = t.reset_index(names="타자").sort_values("전체", ascending=False)
    return {"리그RE": re_tab, "아웃카운트": outs, "24상태": gain, "V": V, "빈도": freq,
            "gidp_리그": float(ST.X["gidp_L"]), "ibb_리그": float(ST.X["ibb_L"])}


def labels():
    out = []
    for s in range(24):
        o, b = divmod(s, 8)
        nm = "".join(x for x, f in (("1", b & 1), ("2", b & 2), ("3", b & 4)) if f) or "무주자"
        out.append(f"{o}사 {nm}")
    return out

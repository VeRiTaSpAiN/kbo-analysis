"""
포스트시즌 시험 — 새 타자 수축 규칙 · 3번 시즌 엔진 (5번 노트북 `_5_postseason_check` 8 · 9부, 2026-10-15 사용자)
==========================================================================================================
8부  포스트시즌 엔진(`_4_postseason`) 그대로, **타자만** 3번 노트북의 확정 규칙으로 바꾼 변형(사용자 10-15: 투수는 지금처럼):
       전년도 MIN_PRIOR(150)타석 이상 → 전년도 벡터(리그 쪽 K_BAT 147 수축) 위에 그 시즌을 K_BLEND(75)로
       미만(신인 · 새 외국인 · 복귀) → 그 시즌만, (그 시즌 + K_NEW(50) × 리그) ÷ (그 시즌 타석 + 50)
     구현: `bat_rule` 안에서만 `_4_postseason.batter_counts` 가 위 '가짜 타석'(K × 목표 벡터)을 더해 돌려줌 — 기준 설정이 K_BAT = 0
     (개인 실측 그대로)이라 (그 시즌 + K × 목표) ÷ (n + K) 가 정확히 위 식. `_4_postseason.py` 는 고치지 않음(5 · 6번 · 보관 4번이
     그 파일 전체를 지문으로 써서, 고치면 몇 시간씩 다시 계산됨). with 블록이 끝나면 원래 함수로 돌아감.
9부  3번 노트북의 시즌 엔진(`_4_season_sim` — 확정 타자 규칙 · 손별 좌우 · 홈 · 맞대결 · 리그 진루 전이 · 실측 교체 비율)으로
     같은 포스트시즌 경기를 굴림. 그 시즌 정규시즌 기록만(포스트시즌 기록은 쓰지 않음), 전년도는 타자 규칙의 '전년도'로만.
     리그 재료(진루 전이 · 고의4구 · 교체 비율 · 좌우 · 홈)는 그 시즌 정규시즌(포스트시즌 전에 다 알 수 있음).

통계적으로 짚을 점
  - 데이터가 2024 부터라 2024 포스트시즌은 '전년도'가 없음 → 모든 타자가 '그 시즌만 k50' 쪽.
  - 포스트시즌 선수 대부분은 그 시즌 400 ~ 600타석이라 K75 의 전년도 몫이 11 ~ 16 % — 기준과의 차이가 작을 것으로 예상.
  - 9부는 엔진 자체가 다름(불펜 운용 · 구장 · 실책 처리 · 좌우 방식) — 8부 기준과의 차이는 '규칙 하나'의 효과가 아니라 엔진 전체의 차이.
"""

import contextlib

import numpy as np
import pandas as pd

import _4_postseason as PS
import _4_ps_vectors as PSV          # 10-16 — 포스트시즌 전용 선수 벡터(정규시즌 코드와 분리)
import _4_season_sim as SS
import _4_season_pit as SP           # 11-16 — 선수 벡터를 3번 정규시즌 규칙으로(설정 VEC_RULE = '3번')

RULE = dict(k_bat=147, k_blend=75, min_prior=150, k_new=50)


# ============================================================ 8부 — 포스트시즌 엔진의 타자 규칙
def prior_inputs(p_all, season):
    """그 시즌 바로 전 정규시즌의 타자 카운트(포스트시즌 엔진과 같은 판정 · 같은 결과 순서). 없으면 빈 dict."""
    prior = str(int(season) - 1)
    p0 = p_all[p_all["season"].astype(str) == prior]
    if not len(p0):
        return {"CB0": {}, "lg0": None, "prior": prior}
    pa = PS.M.pa_frame(p0, report=False)                      # `PS.season_inputs` 의 S['CB'] 와 같은 표 · 같은 리그 정의
    pa["_bc"] = PS._nc.code_str(pa["batter_code"]).fillna("").values
    lg, _ = PS.M.league_vector(pa)
    return {"CB0": PS._counts(pa, ["_bc"]), "lg0": np.array([lg.get(o, 0.0) for o in PS.OUTCOMES]), "prior": prior}


@contextlib.contextmanager
def bat_rule(S, P0, rule=RULE):
    """with 블록 안에서만 — 재료 S(와 그것을 복사한 라운드별 재료)의 타자 벡터를 새 규칙으로. 기준 K_BAT 가 0 이어야 함."""
    if S.get("k_bat", 0) != 0:
        raise ValueError("새 타자 규칙은 기준 K_BAT = 0(개인 실측 그대로) 위에서만 정확합니다")
    orig = PS.batter_counts
    S["_bat_rule"] = (P0, dict(rule))

    def counts(S_, b, opp, starter=None, w_team=1.0, w_h2h=1.0):
        c = orig(S_, b, opp, starter, w_team, w_h2h)
        R = S_.get("_bat_rule")
        if not R:
            return c
        P, r = R
        c0 = P["CB0"].get((b,))
        n0 = float(c0.sum()) if c0 is not None else 0.0
        if n0 >= r["min_prior"] and P["lg0"] is not None:
            return c + r["k_blend"] * PS._shrink(c0, P["lg0"], r["k_bat"])      # 전년도(수축) 위에 그 시즌
        lg = S_["lg_arr"]
        return c + r["k_new"] * lg / lg.sum()                                   # 전년도 표본 적음 — 그 시즌만(약한 수축)
    PS.batter_counts = counts
    try:
        yield
    finally:
        PS.batter_counts = orig
        S.pop("_bat_rule", None)


def rule_summary(S, P0, rule=RULE):
    """그 시즌 타자들이 어느 쪽 규칙을 탔나 — 전년도 150타석 이상 / 미만 사람 수."""
    codes = [k[0] for k in S["CB"]]
    n0 = np.array([float(P0["CB0"].get((c,), np.zeros(1)).sum()) for c in codes])
    return {"타자": len(codes), "전년도 시작": int((n0 >= rule["min_prior"]).sum()), "그 시즌만": int((n0 < rule["min_prior"]).sum())}


# ============================================================ 9부 — 3번 시즌 엔진으로 포스트시즌
class PostSeason(SS.Season):
    """포스트시즌 한 시즌 — 경기 = 그 시즌 포스트시즌, 선수 확률 = 그 시즌 정규시즌(전년도는 타자 규칙의 '전년도'로만),
    리그 재료 = 그 시즌 정규시즌(포스트시즌 전에 다 알 수 있음). pa 의 포스트시즌 줄은 season 이 '2025P' 처럼 표시돼 있어야 함."""
    def __init__(self, pa, season, cfg, pa_reg=None):
        prior = str(int(season) - 1)
        self.pa, self.season, self.prior_season, self.cfg = pa, season, prior, cfg
        # 11-30 사용자 — 배우는 재료(`SS.mat` — `엔진제외_범위` 경기째 · 등판전부 줄 뺌)와 흐름용(실제 있었던 일 — 구원 등판 횟수 · 그날 나온 선수 · 주 역할 · 손 표)을 나눔.
        #   self.pa 는 흐름용 그대로(경기 목록 · 출전 · 라인업). 새 칸이 없는 옛 타석표면 멈춤(`SS.mat`).
        pm = SS.mat(pa)
        reg_m = SS.mat(pa_reg) if pa_reg is not None else None
        self.prior = pm[pm.season == prior]
        self.prior_f = pa[pa.season == prior]
        # 전전년도 정규시즌(10-17 — 구원 규칙 PIT_RELIEF 의 W2 에만). pa(post_pa)에는 넣지 않음(출전 · 라인업 계산에 섞이지 않게)
        self.prior2 = reg_m[reg_m.season == str(int(season) - 2)] if pa_reg is not None else pa.iloc[:0]
        self.prior2_f = pa_reg[pa_reg.season == str(int(season) - 2)] if pa_reg is not None else pa.iloc[:0]
        # 2 · 3 · 4년 전 정규시즌(11-16 — VEC_RULE '3번' 의 감쇠 규칙용, 있는 만큼). pa(post_pa)에는 넣지 않음
        self.prior_more = ([x for x in (reg_m[reg_m.season == str(int(season) - k)] for k in (2, 3, 4)) if len(x)]
                           if pa_reg is not None else [])
        base = pm[pm.season == season]
        self.T = SS.transitions(base, cfg["ERRORS_AS_OUTS"])
        self.q = SS.ibb_rates(base)
        self.pull = SS.pull_table(pa[pa.season == season])   # 강판 표는 안에서 거름(투구수만까지)
        self.E = SS.env(pm[pm.season.isin([str(int(season) - i) for i in range(cfg["ENV_YEARS"])])])
        self.hb, self.hp = SS.hands(pa[pa.season.isin([prior, season, season + "P"])])
        self.hb0 = dict(self.hb)                             # 11-26 — "S" 로 바꾸기 전 손 표(A1 임시 처리가 씀)
        self.names = SS.names(pa)
        g = pa[(pa.season == season + "P") & ~pa.game_id.astype(str).str[:4].isin(["6666"])]   # 5위 결정전 제외(포스트시즌 아님, 10-16)
        self.games = (g.drop_duplicates("game_id")[["game_id", "game_date", "away_team", "home_team", "stadium",
                                                     "final_away_score", "final_home_score"]]
                      .sort_values(["game_date", "game_id"]).reset_index(drop=True))

    def set_switch(self, codes):
        """명단 '양타' 선수를 손 표에 "S" 로(11-26 사용자 — `SS.Season.set_switch` 와 같음). 노트북이 명단표(`RO.switch_codes`)로 부름."""
        SS.apply_switch(self.hb, codes)                      # 11-27 — {코드: 손}이면 그 시즌 명단의 손대로

    def _side_keys(self, V, date):
        V["side"] = SS.VER.side_on(date)
        V["hb0"] = self.__dict__.get("hb0") or {}
        return V

    def state(self, date):
        """date 전날까지 — `SS.Season.state` 와 같고 선수 벡터만 포스트시즌 전용(`_4_ps_vectors`, 10-16 분리)."""
        c = self.cfg
        cur_f = self.pa[(self.pa.season == self.season) & (self.pa.game_date < date)]      # 흐름용
        cur = SS.mat(cur_f)                                  # 11-30 — 배우는 재료
        if c.get("VEC_RULE") == "3번":
            return self._state3(date, cur, cur_f)
        V = PSV.vectors(self.prior, cur, c["K_BAT"], c["K_PIT"], c["K_BLEND"], c.get("K_BLEND_PIT"),
                        c.get("MIN_PRIOR_PA", 0), c.get("K_NEW"), c.get("MIN_CUR_PA", 0),
                        c.get("BAT_NEW_START"), SS.day_batters(self.pa, date) if c.get("BAT_NEW_START") else ())
        if c.get("PIT_RELIEF"):                      # 10-17 — 구원만 포스트시즌 구원 규칙(`_4_ps_vectors.relief_vectors`)
            V["pit"] = PSV.relief_vectors(self.prior, cur, self.prior2, V["pit"], c["PIT_RELIEF"])
        return {"cur": cur, "V": self._side_keys(V, date), "H": SS.h2h(self.prior, cur), "pl": SS.pitch_lists(self.prior_f, cur_f),
                "freq": SS.relief_freq(self.prior_f, cur_f)}

    def _state3(self, date, cur, cur_f):
        """11-16 사용자 — 선수 벡터를 3번 정규시즌 엔진과 같은 규칙으로(타자 · 투수 감쇠 + 항목별 세기, `_4_season_sim.vectors` ·
        `_4_season_pit.pit_vectors`). 시험(5번 2부 — 2022 ~ 26 포스트시즌 5,661타석, 그해 정규시즌만으로 예측한 로그 손실):
        지금 포스트시즌 규칙보다 −31.9 ± 6.8(5시즌 모두 같은 쪽 · 선발 상대 −21.2 · 구원 상대 −10.7). 세기는 3번 값 그대로(±1 SE 안).
        낫아웃 출루는 접지 않음(포스트시즌 시뮬은 예전처럼 K1B 를 따로 둠). 야수 등판 · 투수 타격 타석도 예전처럼 그대로."""
        c = self.cfg
        V = SS.vectors(self.prior, cur, c["K_BAT"], c["K_PIT"], c["K_BLEND"], c.get("K_BLEND_PIT"),
                       c.get("MIN_PRIOR_PA", 0), c.get("K_NEW"), c.get("MIN_CUR_PA", 0), c.get("BAT_NEW_START"),
                       SS.day_batters(self.pa, date) if c.get("BAT_NEW_START") else (),
                       new_base=c.get("BAT_NEW_BASE"), prior_more=self.prior_more, bat_rule=c.get("BAT_RULE"),
                       bat_lam=c.get("BAT_LAM", 0.7), bat_k=c.get("BAT_K_DECAY", 150), bat_k_item=c.get("BAT_K_ITEM"))
        if c.get("PIT_RULE"):
            V["pit"] = SP.pit_vectors(self.prior, cur, c["K_PIT"], c.get("K_BLEND_PIT") or c["K_BLEND"], c.get("PIT_K"),
                                      season=self.season, new_start=c.get("PIT_NEW_START", True), prior2=self.prior2,
                                      w2=c.get("PIT_W2", 0.0), first_start=c.get("PIT_FIRST_START"),
                                      extra=SP.day_pitchers(self.pa, date) if c.get("PIT_FIRST_START") else None,
                                      rule=c.get("PIT_RULE"), lam=c.get("PIT_LAM", 0.65), k_item=c.get("PIT_K_ITEM"),
                                      k_base=c.get("PIT_K_DECAY", 300), prior_more=self.prior_more,
                                      role_src=(self.prior_f, cur_f, self.prior2_f))      # 11-30 — 주 역할은 흐름
        return {"cur": cur, "V": self._side_keys(V, date), "H": SS.h2h(self.prior, cur), "pl": SS.pitch_lists(self.prior_f, cur_f),
                "freq": SS.relief_freq(self.prior_f, cur_f)}


def post_pa(pa_reg, pa_post, season):
    """정규시즌(전년도 · 그 시즌) + 그 시즌 포스트시즌(season = '그 시즌P') 타석표."""
    prior = str(int(season) - 1)
    a = pa_reg[pa_reg.season.isin([prior, season])]
    b = pa_post[pa_post.season == season].copy()
    b["season"] = season + "P"
    return pd.concat([a, b], ignore_index=True)


def entries(E, gid):
    """그 경기 양 팀 엔트리(`PS.ps_entries`) → {팀: {'투수': [코드], '타자': [코드]}}."""
    x = E[E.game_id == gid]
    out = {}
    for tm, g in x.groupby("팀"):
        out[tm] = {"투수": [int(c) for c in g.loc[g.투수, "code"]], "타자": [int(c) for c in g.loc[~g.투수, "code"]]}
    return out


def run_season(SEA, E, n, seed=0, log=print):
    """경기마다 3번 `one_game`(경기 전 예상 = 불펜 반영 · 복기 = 실제 운용) → 팀-경기 표(8부와 같은 열: 분포 = 득점 횟수)."""
    rows = []
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        out = SS.one_game(SEA, row, entries(E, row.game_id), n, seed + i * 7)
        for mode, how in (("bullpen", "예측 운용"), ("actual", "실제 운용")):
            m = out[mode]
            for side, tm, opp, my, op in (("홈", row.home_team, row.away_team, row.final_home_score, row.final_away_score),
                                          ("원정", row.away_team, row.home_team, row.final_away_score, row.final_home_score)):
                d = np.asarray(m["분포"][side]); d2 = np.asarray(m["분포"]["원정" if side == "홈" else "홈"])
                cnt = np.round(d * n).astype(int)
                rows.append({"시즌": SEA.season, "game_id": row.game_id, "날짜": row.game_date, "팀": tm, "상대": opp, "홈원정": side,
                             "투수운용": how, "예상득점": round(float((np.arange(len(d)) * d).sum()), 3),
                             "예상실점": round(float((np.arange(len(d2)) * d2).sum()), 3),
                             "실제득점": int(my), "실제실점": int(op), "분포": "|".join(str(int(v)) for v in cnt), "n_sims": int(n),
                             "메모": " · ".join(out["메모"])[:120]})
        if log:
            log(f"  {SEA.season} {row.game_date} {row.away_team}@{row.home_team}")
    return pd.DataFrame(rows)


# ============================================================ 10부 — 포스트시즌 예측 3단계(사용자 10-15)
#   ① 엔트리 · 선발 발표 뒤   상대(와 LG 아닌 팀) 라인업 = 시즌 최다 · 최근 20경기 최다를 w 로 섞은 예상, 불펜 = 예측
#                               LG 라인업 = 포스트시즌 엔진의 최적 9(그날 상대 선발에 맞춤) — 처방이라 실제 득점과 채점하지 않음
#   ② 라인업 발표 뒤(경기 1시간 전)  실제 라인업, 불펜 = 예측
#   ③ 경기 뒤 복기                  실제 라인업 · 실제 투수 운용(진단)
def slot_starts(p, team):
    """정규시즌 그 팀 경기마다 타순 자리 → 선발 타자(코드) — game_id · bat_order · _bc."""
    x = p[(p["bat_team"] == team) & (p["pa_result"].fillna("") != "")].sort_values(["game_id", "pa_no"])
    x = x.assign(_bc=PS._nc.code_str(x["batter_code"]).fillna("").values)
    return x.groupby(["game_id", "bat_order"])["_bc"].first().reset_index()


def blend_lineup(p, team, allowed, w, recent_n=20):
    """자리마다 점수 = w × (시즌 그 자리 선발 비율) + (1 − w) × (최근 recent_n경기 그 자리 선발 비율), 엔트리(allowed) 안에서
    점수 큰 (자리, 선수)부터 겹치지 않게. w = 1 이면 '시즌 최다', 0 이면 '최근 최다'. 빈 자리는 선발 많은 남은 선수로."""
    st = slot_starts(p, team)
    ids = set(PS.recent_games(p, team, recent_n))
    a = st.groupby(["bat_order", "_bc"]).size() / max(st.game_id.nunique(), 1)
    r = st[st.game_id.isin(ids)]
    b = r.groupby(["bat_order", "_bc"]).size() / max(r.game_id.nunique(), 1)
    sc = (w * a).add((1 - w) * b, fill_value=0).rename("s").reset_index()
    if allowed is not None:
        sc = sc[sc["_bc"].isin(set(allowed))]
    sc = sc.sort_values("s", ascending=False)
    slot, used = {}, set()
    for o, c in zip(sc.bat_order, sc._bc):
        o = int(o)
        if 1 <= o <= 9 and o not in slot and c not in used:
            slot[o] = c; used.add(c)
    if len(slot) < 9:
        rest = st[st["_bc"].isin(set(allowed) if allowed is not None else set(st._bc)) & ~st["_bc"].isin(used)]._bc.value_counts()
        for o in range(1, 10):
            if o not in slot and len(rest):
                slot[o] = rest.index[0]; used.add(rest.index[0]); rest = rest.iloc[1:]
    return [slot.get(o, "") for o in range(1, 10)]


def lineup_match(pred, act):
    """예상 vs 실제 라인업 — (같은 자리 같은 선수 수, 9명 중 겹친 선수 수)."""
    return sum(int(a == b) for a, b in zip(pred, act)), len(set(pred) & set(act))


def choose_w(seasons, grid=np.round(np.arange(0, 1.01, 0.1), 3), recent_n=20, raw_dir="raw"):
    """seasons = {시즌: (그 시즌 정규시즌 투구 기록 p, 포스트시즌 경기 표 G)}. 팀-경기마다 엔트리 안 섞은 예상 라인업이
    실제와 얼마나 맞나 — w 마다 자리 일치 · 선수 일치 평균(9명 기준)."""
    rows = []
    for sn, (p, G) in seasons.items():
        E = PS.ps_entries(raw_dir, list(G["game_id"]))
        for _, g in G.iterrows():
            for tm, act in ((g.home, list(g.home_lu)), (g.away, list(g.away_lu))):
                ent = set(E.loc[(E.game_id == g.game_id) & (E["팀"] == tm), "code"].astype(str))
                for w in grid:
                    s, n = lineup_match(blend_lineup(p, tm, ent, float(w), recent_n), act)
                    rows.append({"시즌": sn, "game_id": g.game_id, "팀": tm, "w": float(w), "자리 일치": s, "선수 일치": n})
    return pd.DataFrame(rows)


def stage_replay(S, G, p_post, hf, w_blend, my_team, raw_dir="raw", ratio=1.0, w_team=1.0, w_h2h=1.0, n_sims=5000, mix=None,
                 pen=None, games=PS.PS_SP_GAMES, n_sp=4, min_recent=PS.PS_SP_MIN_RECENT, recent_n=20, extra_max=15,
                 b9_top_a=10, b9_top_b=3, log=None):
    """한 시즌 포스트시즌 경기마다 3단계(① 예상 라인업 · ② 실제 라인업 + 예측 불펜 · ③ 복기) + LG 경기면 '① LG 최적'(처방).
    같은 경기의 모든 줄은 같은 seed(경기 표 색인) — 단계끼리 짝 비교. 반환 한 줄 = (경기, 팀, 단계)."""
    import _4_ps_best9 as B9
    import _4_ps_replay as RP
    use = PS.ps_usage(p_post, list(G["game_id"]))
    E = PS.ps_entries(raw_dir, list(G["game_id"]))
    fh, fa = (hf["홈"], hf["원정"]) if hf else (None, None)
    rows = []
    for rd, G_r, S_r, common in PS.ps_rounds(S, G, raw_dir=raw_dir, mode="엔트리", games=games, n_sp=n_sp, min_recent=min_recent):
        teams = sorted(set(G_r["home"]) | set(G_r["away"]))
        x = E[E["game_id"].isin(set(G_r["game_id"]))]
        ent = {tm: set(x.loc[x["팀"] == tm, "code"].astype(str)) for tm in teams}
        blend = {tm: blend_lineup(S["p"], tm, ent[tm], w_blend, recent_n) for tm in teams}
        if my_team in teams:
            pri = B9.positions(raw_dir, my_team, S["season"], recent_n)
            cand = B9.candidates(S, my_team, ent[my_team])
        for i, g in G_r.iterrows():
            eh, ea = PS.exit_outs(S_r, g.home_sp, g.home, ratio)[0], PS.exit_outs(S_r, g.away_sp, g.away, ratio)[0]
            pk = g.get("stadium")
            plans = [("① 예상 라인업", "예측 운용", blend[g.home], blend[g.away]),
                     ("② 실제 라인업", "예측 운용", list(g.home_lu), list(g.away_lu)),
                     ("③ 복기", "실제 운용", list(g.home_lu), list(g.away_lu))]
            if my_team in (g.home, g.away):
                opp, sp, ex = (g.away, g.away_sp, ea) if g.home == my_team else (g.home, g.home_sp, eh)
                b9 = B9.best9(S_r, cand, pri, my_team, opp, sp, ex, w_team, w_h2h, mix=mix, top_a=b9_top_a, top_b=b9_top_b, park=pk)
                lh = b9["lineup"] if g.home == my_team else blend[g.home]
                la = b9["lineup"] if g.away == my_team else blend[g.away]
                plans.append((f"① {my_team} 최적(처방)", "예측 운용", list(lh), list(la)))
            ch, ca = {}, {}
            for stage, how, lh, la in plans:
                ch_, ca_ = ch.setdefault(tuple(lh), {}), ca.setdefault(tuple(la), {})
                if how == "예측 운용":
                    oh = PS.offense(S_r, lh, g.home, g.away, g.away_sp, ea, w_team, w_h2h, cache=ch_, mix=mix,
                                    pen_sp=(pen or {}).get((g.game_id, g.away)), hf=fh, park=pk)
                    oa = PS.offense(S_r, la, g.away, g.home, g.home_sp, eh, w_team, w_h2h, cache=ca_, mix=mix,
                                    pen_sp=(pen or {}).get((g.game_id, g.home)), hf=fa, park=pk)
                else:
                    oh = RP.usage_offense(S_r, lh, g.home, g.away, use[(g.game_id, g.away)], w_team, w_h2h, cache=ch_, hf=fh, park=pk)
                    oa = RP.usage_offense(S_r, la, g.away, g.home, use[(g.game_id, g.home)], w_team, w_h2h, cache=ca_, hf=fa, park=pk)
                r = PS.ps_simulate(oh, oa, n_games=n_sims, seed=i, extra_max=extra_max)
                H, A = r["home"], r["away"]
                for tm, opp_, side, mine, theirs, a_my, a_op, lu, act in (
                        (g.home, g.away, "홈", H, A, g.홈득점, g.원정득점, lh, list(g.home_lu)),
                        (g.away, g.home, "원정", A, H, g.원정득점, g.홈득점, la, list(g.away_lu))):
                    w_, l_ = int((mine > theirs).sum()), int((mine < theirs).sum())
                    s_, n_ = lineup_match(lu, act)
                    rows.append({"시즌": str(S["season"]), "game_id": g.game_id, "날짜": g.날짜, "라운드": g.라운드, "팀": tm, "상대": opp_,
                                 "홈원정": side, "단계": stage, "투수운용": how, "예상득점": round(float(mine.mean()), 3),
                                 "예상실점": round(float(theirs.mean()), 3), "승률": round(w_ / max(w_ + l_, 1), 4),
                                 "실제득점": int(a_my), "실제실점": int(a_op), "라인업 자리 일치": s_, "라인업 선수 일치": n_,
                                 "타순": " ".join(S["blab"].get(c, c) for c in lu),
                                 "분포": "|".join(str(int(v)) for v in np.bincount(mine.astype(int))), "n_sims": int(n_sims)})
            if log:
                log(f"  {S['season']} {rd} {g.away}@{g.home}")
    return pd.DataFrame(rows)

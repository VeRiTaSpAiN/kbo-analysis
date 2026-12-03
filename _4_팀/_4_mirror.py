"""
거울 시험 · 선수 바꾸기 가정 (2026-10-18 사용자)
==============================================
  거울 — 경기마다 그 경기 실제 라인업 · 실제 선발 · 그날 불펜으로 **팀마다 자기끼리** 붙임(한 경기 = 거울 2개).
         같은 팀끼리라 홈 이점이 없으면 홈 승률이 50 % 여야 함(엔진 대칭 검사), 홈 이점을 넣으면 그만큼 홈 쪽으로.
         정규시즌 = 3번 엔진(개인 · 팀 · 구장 값 + 확률 불펜 `_4_pen_pick`), 포스트시즌 = 6번 0부 엔진(`_4_ps_sched.PSSim`).
  홈 이점 — 지금 엔진(개인값 X)은 타석 결과에 구장 배율만 곱하고 홈 · 원정 배율(`SEA.E['home']`, 3시즌 실측)은 안 씀(10-18 거울 시험에서 확인).
         `home_on=True` 면 구장 배율 × 홈 · 원정 배율. 실제 KBO 홈 승률 2024 ~ 26 51.3 % ± 2.2 vs 배율 넣은 거울 51.27 %.
  바꾸기 — 그 팀 실제 선발 라인업에서 선수 A 를 선수 B 로(같은 타순 자리, B 가 이미 라인업에 있으면 두 자리 — 사용자 10-18).
         경기마다 실제 · 바꾼 라인업을 **같은 난수**로 굴려 승률 차이를 줄임(공통 난수 — 짝 비교의 잡음이 작아짐).
  순위 — 실제 결과에 '같은 운이면 결과가 뒤집혔을 확률'만 적용(아래 `flip`), 다른 팀 기록은 실제(우리 경기 상대만 같이 바뀜).

통계적으로 짚을 점
  - 거울 판정은 경기 하나가 아니라 전체 몫과 z 값 분포로: 거울마다 z = (홈 승률 − 0.5) ÷ √(0.25 / 경기 수). 엔진이 대칭이면
    z 평균 0 · 표준편차 1 · |z| > 2 인 거울이 약 4.6 %. 홈 이점을 넣은 판은 평균만 옮겨 감.
  - 뒤집힘 확률 = 모델에서 결과가 U < p(승률) 로 정해진다고 보고, 실제 결과를 낸 같은 U 로 바꾼 승률 p' 를 적용(단조 결합):
    실제 승 → 바꾼 뒤에도 승 = min(1, p'/p), 실제 패 → 바꾼 뒤 승 = max(0, (p' − p)/(1 − p)). 기대 승 수 변화는 Σ(p' − p) 와 같음.
    무승부 경기는 그대로 둠. 이 방법은 '모델이 말하는 차이'만 더하는 것이고 선수 능력 추정 오차는 들어 있지 않음.
  - 대타 · 교체 출전 타석(시뮬에 대타 없음)과 수비 차이(엔진에 수비 없음)는 빠짐.
"""

import hashlib

import numpy as np
import pandas as pd
from scipy import stats

import _4_season_sim as SS
import _4_season_run as RS
import _4_pen_pick as PP
import _4_ver as VER                # 10-28 사전점검 B-2 — 거울 열쇠의 코드 부분을 판 번호로


def _home_cum(self, b, p, home_bat):
    key = (b, p, home_bat)
    c = self.cache.get(key)
    if c is None:
        L = self.V["league"]
        bv = self.V["bat"].get(b, (L,))[0]; pv = self.V["pit"].get(p, (L,))[0]
        bh, ph = SS.bat_side(self, b, p)                     # 11-26 — 스위치히터: 고정 표 · 투수 반대쪽(엔진과 같은 함수)
        pl = self.E["plat"].get((bh, ph), np.ones(SS.NO)) * self.X["plat"].get(("b", b, ph), 1.0) * self.X["plat"].get(("p", p, bh), 1.0)
        pk = self.X["park"].get(self.stadium, np.ones(SS.NO)) * self.E["home"][home_bat]
        v = SS.matchup(bv, pv, L, pl, pk, self.H2H.get((b, p)), self.k_h2h)
        c = np.cumsum(v); c[-1] = 1.0; c = c.tolist(); self.cache[key] = c
    return c


class HomePick(PP.PickSim):
    """3번 엔진(확률 불펜) + 홈 · 원정 타석 결과 배율(home_on)."""
    def __init__(self, *a, home_on=False, **kw):
        super().__init__(*a, **kw)
        self.home_on = home_on

    def _cum(self, b, p, home_bat):
        if not self.home_on or self.X is None:
            return super()._cum(b, p, home_bat)
        return _home_cum(self, b, p, home_bat)


def make_sim(SEA, S, seed, RR, X, stadium, M, pinfo, home_on=False):
    c = SEA.cfg
    return HomePick(S["V"], S["H"], SEA.E, SEA.T, SEA.q, SEA.pull, S["pl"], SEA.hb, SEA.hp, c["K_H2H"],
                    max_inn=c["MAX_INN"], seed=seed, RR=RR, X=X, stadium=stadium, model=M, pinfo=pinfo, home_on=home_on, old_pitch=c.get("OLD_PITCH"))


def game_seed(game_id, j, home_on):
    """거울 하나의 seed — game_id 글자의 md5 앞 8자리 × 4 + 팀 순서(원정 0 · 홈 1) × 2 + 홈 이점(11-26 사용자, 8번 ① K4).
    예전 = 경기 목록 안의 순서 번호(i·31 + j·7 + 홈 이점) — 목록 순서가 바뀌면 같은 저장 열쇠에 다른 seed 결과가 섞였음. 열쇠에도 넣음."""
    return int(hashlib.md5(str(game_id).encode()).hexdigest()[:8], 16) * 4 + j * 2 + int(home_on)


def _row(r, **kw):
    h, a = r["home"], r["away"]
    return {**kw, "홈승": int((h > a).sum()), "원정승": int((h < a).sum()), "무": int((h == a).sum()),
            "홈득점": float(h.mean()), "원정득점": float(a.mean()), "n": int(len(h))}


# ============================================================ 1. 거울 — 정규시즌(3번 엔진)
def mirror_regular(SEA, E, B, M, RR_of, X_of, n, folder, key, log=print, fp=None):
    """SEA.games(우리 팀 경기)마다 · 양 팀마다 · 홈 이점 없음/있음 — 자기끼리 n 경기. 경기마다 저장.
    10-28 사전점검 B-1 · B-2 — 열쇠: 함수 글자 그대로(`PP._src` · `PP._sim_src()` — 주석 한 줄에도 4시간) 대신 판 번호
    (`_4_ver.MOD` 의 "_4_mirror" · "_4_pen_pick"), 그 경기 1군 명단(`RO.ekey`), 경기 자료 지문(fp = `_4_ver.game_fp`)을 넣음."""
    import _4_roster as RO
    rows = []
    src = VER.code("_4_mirror", "_4_pen_pick")
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        ent = E(row)
        def calc(row=row, i=i, ent=ent):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            out = []
            for j, team in enumerate((row.away_team, row.home_team)):
                sd, note = SS.pregame_side(SEA, S, row.game_id, team, ent)     # 11-26 F1 — 기록 없는 선수를 벤치 선수로 바꾼 메모를 버리지 않고 줄에 남김('라인업바꿈')
                inf = PP.pen_side(sd, S, ent.get(team, {}).get("투수", []), B, SEA.season, gid=row.game_id)
                for home_on in (False, True):
                    a = SS.Side(team, list(sd.lineup), sd.starter, list(sd.pen))
                    h = SS.Side(team, list(sd.lineup), sd.starter, list(sd.pen))
                    r = RS.run_game(make_sim(SEA, S, game_seed(row.game_id, j, home_on), RR, X, row.stadium, M, {team: inf}, home_on), a, h, "bullpen", n)
                    out.append(_row(r, game_id=row.game_id, 날짜=row.game_date, 구분="정규시즌", 팀=team, 홈이점=home_on, 라인업바꿈=" / ".join(note)))
            return out
        o, _ = SS.cached(folder, f"거울_{row.game_id}", SS.key(key, row.game_id, n, src, RO.ekey(ent), PP._mkey(M),
                                                         None if fp is None else fp.get(row.game_id), ("seed", game_seed(row.game_id, 0, False), game_seed(row.game_id, 1, True))), calc)
        rows += o
        if log and (i + 1) % 10 == 0:
            log(f"  거울 {i + 1}/{len(SEA.games)}경기")
        VER.progress(i + 1, len(SEA.games), "거울")          # 11-30 — 실행 시간 규칙(알림만)
    return pd.DataFrame(rows)


# ============================================================ 2. 거울 — 포스트시즌(6번 0부 엔진)
def _ps_sim(SEA0, S, seed, RR, X, stadium, av, pull_c, crisis, home_on, rg=None):
    """포스트시즌 거울 엔진(11-05) — 6번 0부와 같은 `SC.PSSim`, rg(`_4_ps_pull.Rules.game` 결과)를 주면 `RuleSim`(운용 규칙 — 선발 교체 3칸 ·
    마무리 · 불펜 비율, 불펜 묶음이면 구원 피로 없음 = 6번 `SC.play` 와 같음) + 홈 이점 켜기/끄기.
    11-17 — rg 가 `_4_ps_new.NewRules.game` 결과면 새 엔진(6번 0부와 같음 — 3번 엔진 + 포스트시즌 보정)."""
    import _4_ps_sched as SC
    if rg is not None and rg.get("NEW") is not None:          # 11-17 — 포스트시즌 새 엔진(`_4_ps_new.NewRules` — 6번 0부와 같은 3번 엔진 + 포스트시즌 보정)
        import _4_ps_new as PN

        class HomeNew(PN.NewSim):
            def _cum(self, b, p, home_bat):
                return _home_cum(self, b, p, home_bat) if getattr(self, "home_on", False) else super()._cum(b, p, home_bat)
        sim = rg["NEW"].sim(SEA0, S, seed, RR, X, stadium, rg, cls=HomeNew)
        sim.home_on = home_on
        return sim
    base = SC.PSSim
    if rg is not None:
        import _4_ps_pull as PSP
        base = PSP.RuleSim

    class HomePS(base):
        def _cum(self, b, p, home_bat):
            return _home_cum(self, b, p, home_bat) if getattr(self, "home_on", False) else super()._cum(b, p, home_bat)
    c = SEA0.cfg
    av_ = {q: 1.0 for q in av} if (rg is not None and rg.get("bull")) else av
    sim = HomePS(S["V"], S["H"], SEA0.E, SEA0.T, SEA0.q, SEA0.pull, S["pl"], SEA0.hb, SEA0.hp, c["K_H2H"], max_inn=15,
                 seed=seed, RR=RR, X=X, stadium=stadium, avail=av_, pull_c=pull_c, crisis=crisis, old_pitch=c.get("OLD_PITCH"))
    sim.home_on = home_on
    return sim.set_rules(rg) if rg is not None else sim


def mirror_post(SEA0, PA_reg, OPS, weights, fat, sp_rates, pull_c, crisis, ent_names, n, folder, key, log=print, fp=None, rules=None):
    """그 시즌 치른 포스트시즌 경기마다 · 양 팀마다 · 홈 이점 없음/있음. 라인업 · 선발 = 실제, 불펜 = 0부와 같은 후보 · 피로(엔트리 없는 팀은 최근 30경기 투수).
    ent_names = {팀: {'투수': [코드], …}} 또는 경기마다 그 경기 엔트리를 주는 함수 game_id → {팀: …}(10-28 — 8번 4부가 원본 출장자 명단을 경기마다).
    그 경기 두 팀 엔트리(투수 코드)를 저장 열쇠에 넣음(★ 저장 원칙 — 예전엔 엔트리가 바뀌어도 옛 결과).
    fp = {game_id: 경기 자료 지문}(`VER.ps_fp`) — 주면 경기마다 열쇠에 넣음(그 경기까지의 포스트시즌 자료가 정정되면 다시).
    rules = `_4_ps_pull.Rules`(11-05 — 6번 0부 · 5번 12부와 같은 포스트시즌 운용 규칙) 또는 `_4_ps_new.NewRules`(11-17 새 엔진). None 이면 예전 엔진."""
    import _4_season_ind as IND
    import _4_ps_sched as SC
    import _4_ps_forecast as FC
    import _4_live as LV

    src = PP._src(mirror_post, _ps_sim, _home_cum, _row)
    app = SC.appearances(SEA0.pa)
    sp_pool = set(app[(app.role == "선발") & (app.season == SEA0.season)].groupby("p").size().loc[lambda s: s >= 5].index)
    rows = []
    for i, row in enumerate(SEA0.games.itertuples(index=False)):
        ents = ent_names(row.game_id) if callable(ent_names) else ent_names
        ekey = [(t, sorted((ents.get(t) or {}).get("투수") or [])) if ents.get(t) is not None else (t, None) for t in (row.away_team, row.home_team)]

        def calc(row=row, i=i, ents=ents):
            date = row.game_date
            S = SEA0.state(date)
            RR = RS.runner_rates(OPS, weights, upto=str(date).replace("-", ""), cur_season=SEA0.season,
                                 k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
            X = IND.extras(PA_reg, OPS, SEA0, S, weights, date)
            out = []
            for j, team in enumerate((row.away_team, row.home_team)):
                lu, sp, _ = SS.actual_side(SEA0.pa, row.game_id, team)
                e = ents.get(team)
                if e is None:
                    p_, b_ = LV.team_recent(SEA0.pa, team, [SEA0.season])
                    e = {"투수": p_, "타자": b_}
                pen, av = SC.pen_for(SEA0, S, team, sp, e, sp_pool, app, date, fat, sp_rates)
                rg = rules.game({team: list(pen)}, av) if rules is not None else None     # 11-05 — 두 쪽 모두 같은 팀(거울)
                for home_on in (False, True):
                    sim = _ps_sim(SEA0, S, game_seed(row.game_id, j, home_on), RR, X, row.stadium, av, pull_c, crisis, home_on, rg)
                    a = SS.Side(team, list(lu), sp, list(pen)); h = SS.Side(team, list(lu), sp, list(pen))
                    r = RS.run_game(sim, a, h, "bullpen", n)
                    out.append(_row(r, game_id=row.game_id, 날짜=date, 구분="포스트시즌", 팀=team, 홈이점=home_on))
            return out
        o, _ = SS.cached(folder, f"거울PS_{row.game_id}", SS.key(key, row.game_id, n, src, ekey, *([fp.get(row.game_id)] if fp is not None else []),
                                                          *([rules.key()] if rules is not None else []), ("seed", game_seed(row.game_id, 0, False), game_seed(row.game_id, 1, True))), calc)
        rows += o
    return pd.DataFrame(rows)


# ============================================================ 3. 튄 거울 다시 굴리기 (10-28 사용자 "하나하나의 이상을 잡기 위한")
RECHECK_SEED = 1000003      # 다시 굴릴 때 seed 를 처음(`game_seed`)과 다르게 — 같은 난수로 다시 굴리면 같은 쏠림이 또 나옴


def _loo(x):
    """경기마다 '그 경기를 뺀 나머지 경기'로 모은 홈 승률 · 경기 묶음 표준오차 · 나머지 경기 수 — 표(game_id → ref, se, G).
    `pool` 과 같은 식을 합계에서 그 경기 몫만 빼서 냄. 나머지가 한 경기면 굴림 단위 오차, 없으면 빈 값."""
    g = x.groupby("game_id")[["홈승", "원정승"]].sum()
    w, n = g.홈승.to_numpy(float), (g.홈승 + g.원정승).to_numpy(float)
    N1, G1 = n.sum() - n, len(g) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = (w.sum() - w) / N1
        S = ((w ** 2).sum() - w ** 2) - 2 * p1 * ((w * n).sum() - w * n) + p1 ** 2 * ((n ** 2).sum() - n ** 2)
        se = np.sqrt(np.maximum(S, 0.0) * (G1 / (G1 - 1))) / N1 if G1 >= 2 else np.sqrt(p1 * (1 - p1) / N1)
    if G1 < 1:
        p1 = np.full(len(g), np.nan); se = np.full(len(g), np.nan)
    return pd.DataFrame({"ref": p1, "se": se, "G": G1}, index=g.index)


def flag(df, z_cut=3.0):
    """거울마다 기준값 대비 z — 홈 이점 없음 = 50 %(같은 팀끼리라 이론값), 있음 = 다른 경기들의 거울을 모은 홈 승률. 무승부는 뺌.
    (전체 표 + z 열, |z| > z_cut 인 줄).
    있음 판 기준(11-26 사용자, 8번 ① S4 · S5 (1)):
      - 그 거울의 경기를 뺀 같은 구장(구분 · 구장) 나머지 경기로 모은 홈 승률 — 구장 · 선수 구성에 따라 거울마다 홈 승률이 다른 것은 정상이므로
        같은 구장 안에서 튀는 거울만 고름. 자기 경기를 빼므로 경기가 적은 구장에서도 자기 자신이 기준을 끌고 가지 않음.
      - 나머지 경기가 `PARK_MIN_G` 보다 적으면 같은 구분(정규시즌 / 포스트시즌) 전체에서 그 경기를 뺀 값으로 대신('기준 방식' = '구분 전체(대신 씀)').
      - df 에 '구장' 칸이 없으면 처음부터 구분 전체(그 경기 제외).
      - z 의 분모 = √(그 거울의 굴림 오차² + 기준값 오차²), 기준값 오차 = 경기 묶음 표준오차(`_loo`)."""
    d = df.copy()
    nn = d.홈승 + d.원정승
    ref = pd.Series(0.5, index=d.index); rse = pd.Series(0.0, index=d.index); rg = pd.Series(0, index=d.index)
    how = pd.Series("이론값 50 %", index=d.index)
    on = d[d.홈이점.astype(bool)]
    for kind, K in on.groupby("구분"):
        allk = _loo(K)
        r = allk.loc[K.game_id]; r.index = K.index
        w = pd.Series("구분 전체", index=K.index)
        if "구장" in K.columns:
            w[:] = "구분 전체(대신 씀)"
            for _, x in K.groupby("구장", dropna=False):
                lo = _loo(x).loc[x.game_id]; lo.index = x.index
                ok = lo.index[(lo.G >= PARK_MIN_G).to_numpy()]
                r.loc[ok] = lo.loc[ok]; w[ok] = "같은 구장"
        ref[K.index], rse[K.index], rg[K.index], how[K.index] = r.ref, r.se, r.G.astype(int), w
    d["기준"] = ref
    d["기준 SE"] = rse
    d["기준 경기"] = rg                                    # 있음 판 기준을 낸 경기 수(그 경기 제외, 없음 판 0)
    d["기준 방식"] = how
    d["z"] = (d.홈승 / nn - ref) / np.sqrt(ref * (1 - ref) / nn + rse ** 2)
    return d, d[d.z.abs() > z_cut]


def _pick_rows(games, picks):
    g = games.reset_index(drop=True)
    for _, pk in picks.iterrows():
        i = int(np.flatnonzero((g.game_id == pk.game_id).to_numpy())[0])
        row = g.iloc[i]
        j = 0 if pk.팀 == row.away_team else 1
        yield i, j, row, pk.팀, bool(pk.홈이점)


def recheck_regular(SEA, E, B, M, RR_of, X_of, picks, n, folder, key, fp=None, log=print):
    """정규시즌 거울 중 picks(game_id · 팀 · 홈이점)만 seed 를 바꿔 n 번 다시 — `mirror_regular` 와 같은 엔진 · 같은 재료.
    거울(경기 · 팀 · 홈 이점)마다 저장, 열쇠 = 3부 열쇠 + 그 경기 명단 · 불펜 계수 · 자료 지문 + n · seed."""
    import _4_roster as RO
    src = VER.code("_4_mirror", "_4_pen_pick")
    rows = []
    for k, (i, j, row, team, home_on) in enumerate(_pick_rows(SEA.games, picks)):
        ent = E(row)
        seed = RECHECK_SEED + game_seed(row.game_id, j, home_on)

        def calc(row=row, team=team, home_on=home_on, ent=ent, seed=seed):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            sd, _ = SS.pregame_side(SEA, S, row.game_id, team, ent)
            inf = PP.pen_side(sd, S, ent.get(team, {}).get("투수", []), B, SEA.season, gid=row.game_id)
            a = SS.Side(team, list(sd.lineup), sd.starter, list(sd.pen))
            h = SS.Side(team, list(sd.lineup), sd.starter, list(sd.pen))
            r = RS.run_game(make_sim(SEA, S, seed, RR, X, row.stadium, M, {team: inf}, home_on), a, h, "bullpen", n)
            return _row(r, game_id=row.game_id, 날짜=row.game_date, 구분="정규시즌", 팀=team, 홈이점=home_on)
        o, hit = SS.cached(folder, f"재확인_{row.game_id}_{team}_{int(home_on)}",
                           SS.key(key, row.game_id, team, home_on, n, seed, src, RO.ekey(ent), PP._mkey(M),
                                  None if fp is None else fp.get(row.game_id)), calc)
        rows.append(o)
        if log:
            log(f"  다시 굴림 {k + 1}/{len(picks)} — {row.game_date} {team} 홈 이점 {'있음' if home_on else '없음'}{' (저장한 결과)' if hit else ''}")
    return pd.DataFrame(rows)


def recheck_post(SEA0, PA_reg, OPS, weights, fat, sp_rates, pull_c, crisis, ent_names, picks, n, folder, key, fp=None, log=print, rules=None):
    """포스트시즌 거울 중 picks 만 seed 를 바꿔 n 번 다시 — `mirror_post` 와 같은 엔진(6번 0부) · 같은 엔트리 · 같은 재료 · 같은 운용 규칙(rules, 11-05)."""
    import _4_season_ind as IND
    import _4_ps_sched as SC
    import _4_live as LV

    src = PP._src(mirror_post, recheck_post, _ps_sim, _home_cum, _row)
    app = SC.appearances(SEA0.pa)
    sp_pool = set(app[(app.role == "선발") & (app.season == SEA0.season)].groupby("p").size().loc[lambda s: s >= 5].index)
    rows = []
    for k, (i, j, row, team, home_on) in enumerate(_pick_rows(SEA0.games, picks)):
        ents = ent_names(row.game_id) if callable(ent_names) else ent_names
        ekey = (team, sorted((ents.get(team) or {}).get("투수") or []) if ents.get(team) is not None else None)
        seed = RECHECK_SEED + game_seed(row.game_id, j, home_on)

        def calc(row=row, team=team, home_on=home_on, ents=ents, seed=seed):
            date = row.game_date
            S = SEA0.state(date)
            RR = RS.runner_rates(OPS, weights, upto=str(date).replace("-", ""), cur_season=SEA0.season,
                                 k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
            X = IND.extras(PA_reg, OPS, SEA0, S, weights, date)
            lu, sp, _ = SS.actual_side(SEA0.pa, row.game_id, team)
            e = ents.get(team)
            if e is None:
                p_, b_ = LV.team_recent(SEA0.pa, team, [SEA0.season])
                e = {"투수": p_, "타자": b_}
            pen, av = SC.pen_for(SEA0, S, team, sp, e, sp_pool, app, date, fat, sp_rates)
            rg = rules.game({team: list(pen)}, av) if rules is not None else None     # 11-05
            sim = _ps_sim(SEA0, S, seed, RR, X, row.stadium, av, pull_c, crisis, home_on, rg)
            a = SS.Side(team, list(lu), sp, list(pen)); h = SS.Side(team, list(lu), sp, list(pen))
            r = RS.run_game(sim, a, h, "bullpen", n)
            return _row(r, game_id=row.game_id, 날짜=date, 구분="포스트시즌", 팀=team, 홈이점=home_on)
        o, hit = SS.cached(folder, f"재확인PS_{row.game_id}_{team}_{int(home_on)}",
                           SS.key(key, row.game_id, team, home_on, n, seed, src, ekey, None if fp is None else fp.get(row.game_id),
                                  *([rules.key()] if rules is not None else [])), calc)
        rows.append(o)
        if log:
            log(f"  다시 굴림(포스트시즌) {k + 1}/{len(picks)} — {row.game_date} {team} 홈 이점 {'있음' if home_on else '없음'}{' (저장한 결과)' if hit else ''}")
    return pd.DataFrame(rows)


def recheck_table(first, again, alpha=0.05):
    """1단계(처음 굴림 · z) vs 2단계(seed 바꿔 다시) — 같은 기준값으로 z · p, 다시 굴린 거울 수로 Holm 보정.
    '다시 ± 2SE' · '다시 z' 의 오차 = √(다시 굴린 굴림 오차² + 기준값 오차²)(11-26 S4).
    여기 p 는 정규분포(거울 하나를 수만 번 굴린 비율이라 정규 근사가 맞음) — 경기를 모은 표(`team_table` · `park_table` · `mirror_summary`)만 t분포.
    판정: Holm p < alpha 이고 처음과 같은 방향이면 '이상 — 다시 해도 쏠림', 아니면 '우연 — 기준값으로 돌아옴'."""
    from math import erfc, sqrt
    k = ["game_id", "구분", "팀", "홈이점"]
    m = first[k + ["날짜", "기준", "기준 SE", "홈승", "원정승", "z"]].merge(again[k + ["홈승", "원정승", "무", "n"]], on=k, suffixes=("_1", "_2"))
    n1 = m.홈승_1 + m.원정승_1; n2 = m.홈승_2 + m.원정승_2
    p2 = m.홈승_2 / n2
    m["처음 홈 승률 %"] = (m.홈승_1 / n1 * 100).round(2)
    m["다시 홈 승률 %"] = (p2 * 100).round(2)
    se2 = np.sqrt(m.기준 * (1 - m.기준) / n2 + m["기준 SE"] ** 2)      # 11-26 S4 — 다시 굴린 오차와 기준값 오차를 합침
    m["다시 ± 2SE"] = (2 * se2 * 100).round(2)
    m["다시 z"] = (p2 - m.기준) / se2
    m["p"] = [erfc(abs(z) / sqrt(2)) for z in m["다시 z"]]
    o = np.argsort(m.p.to_numpy()); adj = np.empty(len(m)); run = 0.0
    for r, ix in enumerate(o):
        run = max(run, min(1.0, (len(m) - r) * m.p.iloc[ix])); adj[ix] = run
    m["p(Holm)"] = adj
    same = np.sign(m["다시 z"]) == np.sign(m.z)
    m["판정"] = np.where((m["p(Holm)"] < alpha) & same, "이상 — 다시 해도 쏠림", "우연 — 기준값으로 돌아옴")
    out = m.rename(columns={"z": "처음 z", "기준": "기준 홈 승률", "n": "다시 굴린 수"})
    out["홈 이점"] = np.where(out.홈이점, "있음", "없음")
    out["기준 홈 승률"] = (out["기준 홈 승률"] * 100).round(2)
    return out[["날짜", "구분", "팀", "홈 이점", "기준 홈 승률", "처음 홈 승률 %", "처음 z", "다시 굴린 수", "다시 홈 승률 %", "다시 ± 2SE",
                "다시 z", "p", "p(Holm)", "판정", "game_id"]].round({"처음 z": 2, "다시 z": 2, "p": 4, "p(Holm)": 4})


def _t95(G):
    """11-29 사용자 — 보여 주는 ± = t분포 95 % 값(자유도 = 경기 묶음 수 − 1) × SE. 경기가 하나뿐이면(`pool` 이 굴림 단위 이항 오차를 냄) 정규 1.96."""
    return float(stats.t.ppf(0.975, G - 1)) if G and G >= 2 else 1.959964


def pool(x):
    """거울 여러 개를 모은 홈 승률(무승부 뺌) — (승률, 경기 묶음 표준오차, 경기 수). 11-26 사용자(8번 ① S6):
    같은 경기의 거울(양 팀)은 날짜 · 구장 · 상대가 같아 서로 독립이 아님 → 경기마다 (홈승 − 승률 × 승부 난 수)를 더해 묶음끼리의 흩어짐으로 오차를 냄
    (비율 추정량의 묶음 표준오차 √(G/(G−1) · Σd²) ÷ 승부 난 수). 경기가 하나뿐이면 굴림 단위 오차."""
    g = x.groupby("game_id")[["홈승", "원정승"]].sum()
    w, nn = g.홈승.to_numpy(float), (g.홈승 + g.원정승).to_numpy(float)
    N, G = nn.sum(), len(g)
    p = w.sum() / N
    if G < 2:
        return p, float(np.sqrt(p * (1 - p) / N)), G
    d = w - p * nn
    return p, float(np.sqrt(G / (G - 1) * (d ** 2).sum()) / N), G


def p_t(diff, se, G):
    """우연일 확률(양쪽) — t분포, 자유도 = 경기 수 − 1(사용자 11-25 '항상 t분포'). 오차 0 이거나 경기가 하나면 빈 값."""
    if G < 2 or not se > 0:
        return np.nan
    return float(2 * stats.t.sf(abs(diff) / se, G - 1))


def bh_pass(p, q=0.05):
    """Benjamini-Hochberg — p 값들 중 거짓 발견 비율 q 로 통과하는 칸(True). 빈 값은 False 로 두고 세지 않음."""
    p = np.asarray(p, float); ok = ~np.isnan(p); out = np.zeros(len(p), bool)
    if not ok.any():
        return out
    idx = np.flatnonzero(ok); o = idx[np.argsort(p[idx])]; m = len(o)
    hit = np.flatnonzero(p[o] <= q * (np.arange(1, m + 1) / m))
    if len(hit):
        out[o[:hit.max() + 1]] = True
    return out


def team_table(df):
    """팀별(그 팀 거울만) · 홈 이점마다 — 홈 승률 ± 95 %(t)(경기 묶음 — 11-29, 예전 2SE) · 기준과 차이 · 우연일 확률(t분포) · BH 통과 (11-26 사용자, 8번 ① S1 · S2 · S3 · S6).
    기준 = 홈 이점 없음 50 %(이론값), 있음 = 그 판(구분 · 홈 이점)을 모은 홈 승률(오차 있음 — 차이의 오차 = √(팀 오차² + 기준 오차²).
    기준에 그 팀 거울도 들어 있어 실제 오차는 이보다 조금 작음 = 조금 보수적). BH 는 표 전체 칸(팀 × 판)으로."""
    z = (df.홈승 / (df.홈승 + df.원정승) - 0.5) / np.sqrt(0.25 / (df.홈승 + df.원정승))
    D = df.assign(z=z); rows = []
    for (kind, h), X in D.groupby(["구분", "홈이점"]):
        ref, rse = (pool(X)[:2] if h else (0.5, 0.0))
        for t, x in X.groupby("팀"):
            p, se, G = pool(x)
            sed = float(np.sqrt(se ** 2 + rse ** 2))
            rows.append({"구분": kind, "홈 이점": "있음" if h else "없음", "팀": t, "거울": len(x), "홈 승률 %": round(p * 100, 2),
                         "± 95 %(t)": round(_t95(G) * se * 100, 2), "기준 %": round(ref * 100, 2), "기준과 차이 %p": round((p - ref) * 100, 2),
                         "차이 ± 95 %(t)": round(_t95(G) * sed * 100, 2), "차이(SE 배)": round((p - ref) / sed, 2) if sed > 0 else np.nan,
                         "우연일 확률": p_t(p - ref, sed, G), "무승부 %": round(x.무.sum() / x.n.sum() * 100, 2),
                         "홈 득점": round(x.홈득점.mean(), 3), "원정 득점": round(x.원정득점.mean(), 3),
                         "z 평균": round(x.z.mean(), 3), "|z|>2 %": round((x.z.abs() > 2).mean() * 100, 2)})
    T = pd.DataFrame(rows)
    T["BH 통과"] = bh_pass(T["우연일 확률"].to_numpy())
    if T.구분.nunique() == 1:
        T = T.drop(columns="구분")
    return T.set_index([c for c in ("구분", "홈 이점", "팀") if c in T.columns])


PARK_MIN_G = 30      # 구장별 표 — 경기가 이보다 적은 구장(제2구장 등)은 값만 보여 주고 우연일 확률 · BH 판정은 안 함(승패가 0/1 이라 몇 경기로는 흩어짐을 못 잼 — 2경기 2승이면 오차가 0 에 가깝게 나옴)


def park_table(mir, games, q=0.10):
    """구장별 — 같은 실제 경기들에서 엔진 홈 이점(있음 판 거울)과 실제 홈 이점 비교 (11-26 사용자, 8번 ① S5 (2)). 정규시즌 거울만.
    경기마다: 엔진 = 그 경기 있음 판 거울 둘(양 팀)의 홈 승률 평균 − 0.5(같은 팀끼리라 팀 전력이 빠짐),
             실제 = 홈 팀이 이겼으면 1 · 졌으면 0 − p, p = Log5 = pH(1 − pA) ÷ [pH(1 − pA) + pA(1 − pH)],
                    pH · pA = 그 경기를 뺀 홈 팀 · 원정 팀의 그 시즌 승률(무승부 경기 뺌) — 두 팀 전력만으로 본 홈 팀이 이길 확률.
    줄 = 구장마다 '모음'(거울이 있는 시즌 전부) + 시즌별(참고). (실제 − 엔진)의 경기 평균 ± 95 %(t)(경기끼리 — 11-29, 예전 2SE).
    판정은 모음 줄에만: 우연일 확률(t분포, 자유도 = 경기 수 − 1) · BH(틀린 비율 q, 판정한 구장 수만큼). 경기가 `PARK_MIN_G` 보다 적은 구장은 판정 안 함.
    games = 경기마다 한 줄(game_id · season · stadium · home_team · away_team · final_home_score · final_away_score) — 그 시즌들 정규시즌 전부(시즌 승률을 여기서 셈)."""
    g = games.drop_duplicates("game_id").dropna(subset=["final_home_score", "final_away_score"])   # 점수가 빈 경기는 승패를 모름 — 뺌
    g = g[g.final_home_score != g.final_away_score].assign(y=lambda d: (d.final_home_score > d.final_away_score).astype(float))
    hw = g.groupby(["season", "home_team"]).y.agg(["sum", "count"]); aw = g.assign(a=1 - g.y).groupby(["season", "away_team"]).a.agg(["sum", "count"])
    hw.index.names = aw.index.names = ["season", "team"]
    tot = hw.add(aw, fill_value=0); W, N = tot["sum"].to_dict(), tot["count"].to_dict()
    m = mir[(mir.구분 == "정규시즌") & mir.홈이점].assign(p=lambda d: d.홈승 / (d.홈승 + d.원정승)).groupby("game_id").p.mean()
    x = g[g.game_id.isin(m.index)].copy()
    kh, ka = list(zip(x.season, x.home_team)), list(zip(x.season, x.away_team))
    with np.errstate(divide="ignore", invalid="ignore"):
        pH = (np.array([W[k] for k in kh]) - x.y.to_numpy()) / (np.array([N[k] for k in kh]) - 1)          # 그 경기를 뺀 홈 팀 시즌 승률
        pA = (np.array([W[k] for k in ka]) - (1 - x.y.to_numpy())) / (np.array([N[k] for k in ka]) - 1)    # 그 경기를 뺀 원정 팀 시즌 승률
        x["log5"] = pH * (1 - pA) / (pH * (1 - pA) + pA * (1 - pH))
    x["엔진"] = x.game_id.map(m) - 0.5
    x["실제"] = x.y - x.log5
    x["d"] = x.실제 - x.엔진
    x = x.dropna(subset=["d"])                      # 거울 둘이 모두 무승부뿐이거나 Log5 를 못 내는 경기는 경기 수에서도 뺌

    def line(st, sn, v, judge):
        G = len(v); se = float(v.d.std(ddof=1) / np.sqrt(G)) if G > 1 else np.nan
        return {"구장": st, "시즌": sn, "경기": G, "홈 팀": " · ".join(sorted(v.home_team.unique())), "실제 홈 승률 %": round(v.y.mean() * 100, 2),
                "전력으로 본 홈 승률 %(Log5)": round(v.log5.mean() * 100, 2), "실제 홈 이점 %p(팀 전력 뺌)": round(v.실제.mean() * 100, 2),
                "엔진 홈 이점 %p": round(v.엔진.mean() * 100, 2), "실제 − 엔진 %p": round(v.d.mean() * 100, 2),
                "± 95 %(t)": round(_t95(G) * se * 100, 2) if G > 1 else np.nan,
                "우연일 확률": p_t(v.d.mean(), se, G) if (judge and G >= PARK_MIN_G) else np.nan}
    rows, order = [], x.groupby("stadium").size().sort_values(ascending=False).index
    for st in order:
        v = x[x.stadium == st]
        rows.append(line(st, "모음", v, True))
        rows += [line(st, str(sn), u, False) for sn, u in v.groupby("season")]
    T = pd.DataFrame(rows)
    T["BH 통과"] = bh_pass(T["우연일 확률"].to_numpy(), q)      # 우연일 확률이 있는 줄(모음 · 경기 충분)만 셈
    return T.set_index(["구장", "시즌"])


def mirror_summary(df):
    """홈 이점마다 — 모은 홈 승률 ± 95 %(t)(경기 묶음 — `pool`, 11-26 S6 · 11-29 예전 2SE), 없음 판은 50 % 와 차이의 우연일 확률(t분포), 무승부, 득점, 거울마다 z 값 분포(z 는 굴림 단위)."""
    out = []
    for (kind, home_on), x in df.groupby(["구분", "홈이점"]):
        p, se, G = pool(x)
        z = (x.홈승 / (x.홈승 + x.원정승) - 0.5) / np.sqrt(0.25 / (x.홈승 + x.원정승))
        out.append({"구분": kind, "홈 이점": "있음" if home_on else "없음", "거울": len(x), "경기": G, "경기(합)": int(x.n.sum()),
                    "홈 승률 %": round(p * 100, 2), "± 95 %(t)": round(_t95(G) * se * 100, 2),
                    "우연일 확률(50 %)": np.nan if home_on else p_t(p - 0.5, se, G), "무승부 %": round(x.무.sum() / x.n.sum() * 100, 2),
                    "홈 득점": round(x.홈득점.mean(), 3), "원정 득점": round(x.원정득점.mean(), 3),
                    "z 평균": round(z.mean(), 3), "z 표준편차": round(z.std(ddof=1), 3), "|z|>2 %": round((z.abs() > 2).mean() * 100, 2)})
    return pd.DataFrame(out)


# ============================================================ 3. 선수 바꾸기 가정 — 경기마다 승률 차이(공통 난수)
def swap_regular(SEA, E, B, M, RR_of, X_of, team, out_code, in_code, n, folder, key, home_on=True, log=print):
    """team 의 경기 중 out_code 가 실제 선발로 나온 경기마다 — 실제 라인업 vs out → in 으로 바꾼 라인업(같은 타순 자리),
    경기 전(실제 선발 · 확률 불펜) 방식으로 같은 난수 n 경기씩. 반환 경기 표 + 선수 표(타석 · 안타 · 홈런 · 볼넷 · 삼진 기대값)."""
    rows, bat = [], []
    src = PP._src(swap_regular, make_sim, HomePick, _home_cum)
    for i, row in enumerate(SEA.games.itertuples(index=False)):
        lu_act, _, _ = SS.actual_side(SEA.pa, row.game_id, team)
        if out_code not in lu_act:
            continue
        ent = E(row)
        def calc(row=row, i=i, ent=ent):
            S = SEA.state(row.game_date)
            RR, X = RR_of(row.game_date), X_of(row.game_date, S)
            a, _ = SS.pregame_side(SEA, S, row.game_id, row.away_team, ent)
            h, _ = SS.pregame_side(SEA, S, row.game_id, row.home_team, ent)
            pinfo = {sd.team: PP.pen_side(sd, S, ent.get(sd.team, {}).get("투수", []), B, SEA.season, gid=row.game_id) for sd in (a, h)}
            mine = h if row.home_team == team else a
            lu0 = list(mine.lineup)
            lu1 = [in_code if c == out_code else c for c in lu0]
            res = {}
            for lab, lu in (("실제", lu0), ("바꿈", lu1)):
                mine.lineup = list(lu)
                r = RS.run_game(make_sim(SEA, S, 1000 + i, RR, X, row.stadium, M, pinfo, home_on), a, h, "bullpen", n)
                side = "home" if row.home_team == team else "away"
                m, o = r[side], r["away" if side == "home" else "home"]
                w, l = int((m > o).sum()), int((m < o).sum())
                bl = SS.bat_lines(r["bat"][side], lu, SEA.names)
                slot = lu0.index(out_code)                                   # 바꾼 자리(실제 = 그 자리 A, 바꿈 = 그 자리 B)
                res[lab] = {"승": w, "패": l, "무": int(len(m) - w - l), "득점": float(m.mean()), "실점": float(o.mean()),
                            "자리": slot + 1, "선수": bl.iloc[slot][["타석", "안타", "2루타", "3루타", "홈런", "볼넷·사구", "삼진"]].astype(float).to_dict()}
            mine.lineup = lu0
            return res
        o, _ = SS.cached(folder, f"바꿈_{out_code}_{in_code}_{row.game_id}", SS.key(key, row.game_id, n, home_on, src, PP._sim_src(), PP._mkey(M)), calc)
        is_home = row.home_team == team
        actual_w = (row.final_home_score > row.final_away_score) if is_home else (row.final_away_score > row.final_home_score)
        actual_t = row.final_home_score == row.final_away_score
        d = {"game_id": row.game_id, "날짜": row.game_date, "상대": row.away_team if is_home else row.home_team, "홈": is_home,
             "실제결과": "무" if actual_t else ("승" if actual_w else "패"), "타순": o["실제"]["자리"],
             "같이선발": in_code in lu_act}
        for lab in ("실제", "바꿈"):
            x = o[lab]
            d[f"승률_{lab}"] = x["승"] / max(x["승"] + x["패"], 1)
            d[f"득점_{lab}"] = x["득점"]
            bat.append({"game_id": row.game_id, "라인업": lab, **x["선수"]})
        rows.append(d)
        if log and len(rows) % 10 == 0:
            log(f"  바꾸기 {len(rows)}경기")
    return pd.DataFrame(rows), pd.DataFrame(bat)


# ============================================================ 4. 순위
def standings(pa, season):
    g = pa[pa.season == season].drop_duplicates("game_id")
    rows = []
    for t in sorted(set(g.home_team) | set(g.away_team)):
        h = g[g.home_team == t]; a = g[g.away_team == t]
        w = int((h.final_home_score > h.final_away_score).sum() + (a.final_away_score > a.final_home_score).sum())
        l = int((h.final_home_score < h.final_away_score).sum() + (a.final_away_score < a.final_home_score).sum())
        rows.append({"팀": t, "경기": len(h) + len(a), "승": w, "패": l, "무": len(h) + len(a) - w - l})
    T = pd.DataFrame(rows)
    T["승률"] = T.승 / (T.승 + T.패)
    return T.sort_values("승률", ascending=False).reset_index(drop=True)


def flip(G, team, base, n_season=100000, seed=0):
    """경기 표(swap_regular) + 실제 순위표 → 바꾼 시즌의 승 수 · 순위 분포. 실제 결과에 같은 운(단조 결합)으로 뒤집힘만 적용."""
    rng = np.random.default_rng(seed)
    teams = list(base.팀); idx = {t: k for k, t in enumerate(teams)}
    W = np.tile(base.승.values, (n_season, 1)).astype(float); L = np.tile(base.패.values, (n_season, 1)).astype(float)
    me = idx[team]
    for r in G.itertuples(index=False):
        if r.실제결과 == "무":
            continue
        p, q = r.승률_실제, r.승률_바꿈
        u = rng.random(n_season)
        if r.실제결과 == "승":
            lose = u >= (min(1.0, q / p) if p > 0 else 1.0)                    # 승 → 패
            op = idx[r.상대]
            W[lose, me] -= 1; L[lose, me] += 1; W[lose, op] += 1; L[lose, op] -= 1
        else:
            win = u < (max(0.0, (q - p) / (1 - p)) if p < 1 else 0.0)            # 패 → 승
            op = idx[r.상대]
            W[win, me] += 1; L[win, me] -= 1; W[win, op] -= 1; L[win, op] += 1
    pct = W / (W + L)
    rank = 1 + (pct > pct[:, [me]]).sum(1)                                       # 승률이 더 높은 팀 수 + 1(같으면 같은 순위)
    tied = ((pct == pct[:, [me]]).sum(1) > 1)
    return W[:, me], rank, tied, pct

"""
포스트시즌 새 엔진 — 3번 정규시즌 엔진 + 포스트시즌 보정 (5 · 6번, 2026-11-17 사용자)
==================================================================================
사용자 11-17 「5번 6번 해보자」 → 「3번 정규시즌 엔진 + 포스트시즌 보정으로 테스트해서 맞는지 보기」 · 마무리는 데이터로만 ·
포스트시즌은 3연투 · 4연투도 가능 · 「예상 라인업 · 경기 전 예상 성적 · 경기 후 복기 이 정도면 돼」.

엔진 = 3번과 같은 운용
  · 선발 · 구원 강판 = 리그 교체표 × 팀 × 투수 본인(PULL_P) × 이닝 · 점수 차(구원은 상황 일곱 칸, PULL_CTX)
  · 불펜 = 그 경기 엔트리 투수(선발 빼고) 중 상황 확률로(`_4_pen_pick` 역할7 — 상황 일곱 칸 몫 · 등판 수, 좌우 다음 3타자, 피로, 선발 자원)
    — 마무리는 따로 정하지 않음(세이브 상황 등판 기록이 큰 투수가 저절로). 3연투 막지 않음(PEN_3DAY 없음 — 피로 확률만)
  · 공 하나씩(PITCH_SEQ)
  · 불펜 고르기 계수 = 그 시즌 · 전년도 정규시즌 구원 교체(포스트시즌 전에 다 알 수 있음), 피로 · 최근 등판 = 정규시즌 + 앞선 포스트시즌 경기
포스트시즌 보정(`fit_adj`, 지난 포스트시즌으로 맞춤 — 5번은 그 시즌을 뺀 나머지, 6번은 지난 시즌 전부)
  · 강판: 정규시즌 엔진 로그 오즈 + 선발 b0 · 구원 b0 + b_이닝끝 × 이닝 끝 (포스트시즌엔 선발을 훨씬 일찍, 구원은 이닝 중간에 더 · 이닝 끝엔 덜 바꿈)
  · 불펜: 상황 칸 효용 × (1 + a) + c1 × 최근20 선발 있음 + c2 × 선발 후 4일 이내 (역할 구분이 약해지고 선발 자원이 구원으로 더 나옴)
  11-17 클라우드 시험(2022 ~ 26 포스트시즌 76경기, 한 시즌 빼고 맞춰 뺀 시즌 채점 — 로그우도 차, ± 2SE 경기 묶음):
    선발 강판 +32.5 ± 25.1 · 구원 강판(이닝 끝 따로) +33.2 ± 20.2 · 불펜(상황 칸 + 선발 자원) +42.6 ± 28.0 · 연투 피로 −0.7 · 사용 비율 +4.6(안 넣음) ·
    타자 · 투수 포스트시즌 결과 배율 −2 ~ −6(안 넣음 — 정규시즌 확률이 포스트시즌에도 맞음)
  경기(실제 라인업 · 선발, 2,000번): 지금 엔진 / 3번 그대로 / 3번 + 보정 — 선발 이닝 실제 − 예상 −0.26 / −0.80 / −0.29 ·
    선발 투구 절대 차 16.3 / 16.4 / 15.3 · 구원 등판 수 628 / 538 / 631(실제 637) · 불펜 등판 브라이어 0.2010 / 0.1985 / 0.1989 · 승패 로그점수 같음
쓰는 법(노트북): 설정 `cfg_new(PSC.cfg(...))` 로 PostSeason 을 만들고 `rules = NewRules(B, M, 시즌, adj)` 를 예전 `rules=` 자리에 넘김
  (`_4_ps_sched.play` · `make_sim` · `_4_ps_forecast.forecast` · `_4_ps_review.season_review` · `_4_ps_bullpen.bullpen_table` 이 그대로 받음).
  재료(B · 모형 · 보정 줄)는 `prepare` — 5 · 6번이 같은 폴더(`결과/_자동_포스트시즌_새엔진`) · 같은 열쇠라 먼저 돌린 쪽이 만든 것을 다른 쪽이 읽음.
"""
import math
import time

import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_season_run as RS
import _4_season_ind as IND
import _4_pen_pick as PP
import _4_ps_rule as PR
import _4_ps_sched as SC

FLAGS = dict(PULL_P=True, PULL_CTX=True, PITCH_SEQ=True)       # 3번 운용 설정(3연투 PEN_3DAY 는 없음 — 포스트시즌은 3 · 4연투 가능)
PEN_COLS = ("a_cls", "b_sp", "c_rest")
PRIOR_SD_PULL, PRIOR_SD_PEN = 2.0, 1.0


def cfg_new(base):
    """포스트시즌 엔진 설정(`_4_ps_cfg.cfg`) + 3번 운용(투수별 강판 · 이닝 · 점수 차 · 공 하나씩)."""
    return dict(base, **FLAGS)


def pa_all(PA_reg, PA_post):
    """정규시즌 + 포스트시즌(season = '2025P') — 불펜 고르기 재료(피로 · 선발 등판 날짜에 포스트시즌 경기도)."""
    p = PA_post.copy()
    p["season"] = p.season.astype(str) + "P"
    return pd.concat([PA_reg, p], ignore_index=True)


def base(PA_reg, PA_post, switch=None):
    return PP.Base(pa_all(PA_reg, PA_post), switch)        # 11-26 — switch = 명단 '양타' 선수 코드(`_4_roster.switch_codes`)


def model_seasons(PA_reg, season):
    have = set(PA_reg.season.astype(str))
    return [s for s in (str(int(season) - 1), str(season)) if s in have]


class EntriesOrProxy:
    """정규시즌 그날 1군 명단(`_4_roster.Entries`) — 명단 원본이 없는 경기(2022 · 23)는 그 팀에서 그 경기 전 10일 안에 던진 투수로 대신(불펜 고르기 계수 맞추기에만)."""

    def __init__(self, E, app):
        self.E = E
        a = app[~app.season.astype(str).str.endswith("P")]
        self.d = {t: (np.array(g.d.values, dtype="datetime64[D]"), g.pitcher_code.values.astype(int)) for t, g in a.groupby("field_team")}
        self.gd = dict(zip(a.game_id, a.d))
        self.have = set(getattr(E, "_by", {}).keys()) if E is not None else set()

    def team(self, gid, team):
        if (gid, team) in self.have:
            return self.E.team(gid, team)
        d = np.datetime64(pd.Timestamp(self.gd[gid]).date(), "D")
        ds, ps = self.d[team]
        m = (ds >= d - np.timedelta64(10, "D")) & (ds < d)          # 11-26 사용자 — 그 경기 전 10일만(예전: 앞뒤 10일 — 그 경기 뒤 등판이 들어갔음). 그날 던진 투수가 여기 없으면 그 교체는 계수 맞추기에서 빠짐
        return sorted(set(int(x) for x in ps[m])), [], []


def model(B, E, PA_reg, season):
    """그 포스트시즌의 불펜 고르기 모형(역할7) — 그 시즌 · 전년도 정규시즌 구원 교체."""
    return PP.fit_model(B, E, model_seasons(PA_reg, season), "역할7")


# ============================================================ 1. 보정 재료 — 지난 포스트시즌 실제 타석 · 구원 교체
def _logit_engine(SEA, X, pctx, team, role, pc, gr, ir, ie, p):
    """엔진 `_4_season_run.RunSim._pull_t` 의 로그 오즈(포스트시즌 보정 빼고) — 실제 타석마다."""
    v, lt, b = SS.pull_v(SEA.pull, role, pc, gr, ir, ie)       # 11-26 — 엔진과 같은 표 읽기
    if 0 < v < 1 and 0 < lt < 1:
        sn = X["pull"].get((team, role, b, ie))
        if sn:
            tr = (sn[0] + X["pull_k"] * lt) / (sn[1] + X["pull_k"])
            o = RS._odds(v) * RS._odds(tr) / RS._odds(lt); v = o / (1 + o)
    dz = 0.0
    bb = X["pull_p"].get((int(p), role)) if X.get("pull_p") else None
    if bb is not None:
        if role == "선발":
            f1, f2 = min(max((pc - 85) / 15, -4.0), 3.0), min(max(gr, 0), 6) / 3
        else:
            f1, f2 = float(ie), min(max((pc - 15) / 10, -2.0), 4.0)
        dz += float(bb[0] + bb[1] * f1 + bb[2] * f2)
    cb = X.get("pull_ctx")
    if cb is not None and pctx is not None and role in cb:
        dz += IND.ctx_z(cb[role], pctx[0], pctx[1], ie)
    vv = min(max(v, 1e-6), 1 - 1e-6)
    return math.log(vv / (1 - vv)) + dz


def pull_rows(SEA, PA_reg, PA_post):
    """그 시즌 포스트시즌 실제 타석(교체 판단 가능한 타석)마다 엔진 강판 로그 오즈 · 실제 강판. SEA = `cfg_new(...)` 설정의 PostSeason.
    강판에 쓰는 엔진 값(교체표 · 팀 · 투수별 · 이닝 · 점수 차)만 그 경기 날짜 기준으로 — `IND.extras` 와 같은 함수."""
    sn = str(SEA.season)
    full = PA_post[PA_post.season.astype(str) == sn]
    x = SS.mat_pitch(full)                                  # 11-30 — 제외 줄(경기째 · 등판전부 · 투구수만)은 강판 재료에서 뺌(리드는 아래에서 경기 전체 줄 `full` 로 셈)
    x = x[x.교체.notna() & x.game_id.map(SC.is_ps)].copy()
    if not len(x):
        return pd.DataFrame(columns=["season", "game_id", "team", "role", "ie", "z", "y"])
    x["lead"] = pd.Series(IND._lead_after(full), index=full.index).reindex(x.index).values
    x["pcv"] = SS.pc_after(x)                               # 11-30 — 시작투구 + 끝투수투구 + 도중투구
    x["grv"] = (x.경기실점 + x.runs.fillna(0)).clip(upper=6).astype(int)
    x["irv"] = (x.이닝실점 + x.runs.fillna(0)).clip(upper=4).astype(int)
    x["role"] = np.where(x.pitcher_role.eq("선발"), "선발", "구원")
    pc_ = IND.pull_ctx(PA_reg, sn) if SEA.cfg.get("PULL_CTX") else None
    rows = []
    for d, y in x.groupby("game_date"):
        cur = PA_reg[(PA_reg.season == sn) & (PA_reg.game_date < str(d))]
        X = {"pull": IND.pull_team(cur), "pull_k": IND.K_PULL, "pull_ctx": pc_,
             "pull_p": IND.pull_pitcher(PA_reg, SEA, d, ctx=pc_) if SEA.cfg.get("PULL_P") else None}
        for r in y.itertuples(index=False):
            z = _logit_engine(SEA, X, (int(r.inning), int(r.lead)), r.field_team, r.role, float(r.pcv), int(r.grv), int(r.irv), int(r.이닝끝),
                              int(r.pitcher_code))
            rows.append((sn, r.game_id, r.field_team, r.role, int(r.이닝끝), z, int(r.교체)))
    return pd.DataFrame(rows, columns=["season", "game_id", "team", "role", "ie", "z", "y"])


def pen_rows(B, M, E_of, season):
    """그 시즌 포스트시즌 실제 구원 교체마다 — 후보(그 경기 엔트리 투수 중 아직 안 던진 투수) · 정규시즌 모형 효용 · 보정 특성.
    E_of(game_id) = {팀: {'투수': [코드], …}}(포스트시즌 엔트리 — `_4_par_games.EntriesOf`)."""
    sn = str(season)
    ev = B.ev[(B.ev.season.astype(str) == sn + "P") & B.ev.game_id.map(SC.is_ps)]
    used = B.app.groupby(["game_id", "field_team"])
    rows = []
    fx = {}
    for r in ev.itertuples(index=False):
        ent = E_of(r.game_id).get(r.team, {})
        a = used.get_group((r.game_id, r.team))
        before = set(a[a["first"] < r.pa_no].pitcher_code)
        cands = [int(p) for p in ent.get("투수", []) if int(p) not in before]
        if int(r.pitcher_code) not in cands:
            continue
        inf = B.info(sn, r.team, cands, date=r.date)
        nl = PP.ev_nl(B, r, fx)                              # 11-27 — 그 시즌 명단의 손 · 그 날짜의 선 쪽 고정
        for p in cands:
            x = PP.feats(inf[p], B.hp_of(sn).get(p, "R"), r.start, nl, r.c7, "역할7")
            rows.append((sn, r.game_id, r.team, r.pa_no, p, int(p == int(r.pitcher_code)), float(x @ M.beta),
                         float(x[15:29] @ M.beta[15:29]), float(x[1]), float(x[2])))
    return pd.DataFrame(rows, columns=["season", "game_id", "team", "pa_no", "p", "y", "u", *PEN_COLS])


# ============================================================ 2. 보정 맞추기
def _ll_bin(z, y):
    return np.where(y == 1, -np.log1p(np.exp(-z)), -np.log1p(np.exp(z)))


def _newton(F, z, y, prior_sd, it=50):
    """로지스틱 — 오프셋 z, 특성 F, 계수 정규 사전 σ."""
    th = np.zeros(F.shape[1]); P = 1.0 / prior_sd ** 2
    for _ in range(it):
        p = 1 / (1 + np.exp(-(z + F @ th)))
        g = F.T @ (y - p) - P * th
        H = (F * (p * (1 - p))[:, None]).T @ F + P * np.eye(F.shape[1])
        st = np.linalg.solve(H, g); th = th + st
        if np.abs(st).max() < 1e-10:
            break
    return th


def fit_pull(D):
    """{'선발': (b0, 0), '구원': (b0, b_이닝끝)} — 엔진 로그 오즈 위 포스트시즌 보정(정규 사전 σ 2)."""
    out = {}
    for role in ("선발", "구원"):
        x = D[D.role == role]
        if not len(x):
            continue
        F = np.c_[np.ones(len(x))] if role == "선발" else np.c_[np.ones(len(x)), x.ie.values]
        th = _newton(F, x.z.values.astype(float), x.y.values.astype(float), PRIOR_SD_PULL)
        out[role] = (float(th[0]), 0.0) if role == "선발" else (float(th[0]), float(th[1]))
    return out


def _groups(D):
    return D.groupby(["game_id", "team", "pa_no"], sort=False).ngroup().values


def _pen_ll(th, D):
    """교체마다 실제 나온 투수의 로그 확률(후보 줄 길이 — 실제 줄 말고는 0)."""
    u = D.u.values + D[list(PEN_COLS)].values @ th
    g = _groups(D); ng = g.max() + 1
    m = np.full(ng, -np.inf); np.maximum.at(m, g, u)
    e = np.exp(u - m[g]); s = np.bincount(g, e, ng)
    return (u - m[g] - np.log(s[g])) * D.y.values


def fit_pen(D, it=50):
    """(a, c1, c2) — 조건부 로짓, 오프셋 = 정규시즌 모형 효용(뉴턴 · 정규 사전 σ 1)."""
    th = np.zeros(len(PEN_COLS)); P = 1.0 / PRIOR_SD_PEN ** 2
    if not len(D):
        return tuple(float(v) for v in th)
    Fm = D[list(PEN_COLS)].values; g = _groups(D); ng = g.max() + 1; y = D.y.values
    for _ in range(it):
        u = D.u.values + Fm @ th
        m = np.full(ng, -np.inf); np.maximum.at(m, g, u)
        e = np.exp(u - m[g]); s = np.bincount(g, e, ng); p = e / s[g]
        xb = np.zeros((ng, Fm.shape[1])); np.add.at(xb, g, p[:, None] * Fm)
        grad = (Fm[y == 1].sum(0) - xb.sum(0)) - P * th
        Xc = Fm - xb[g]
        H = (Xc * p[:, None]).T @ Xc + P * np.eye(Fm.shape[1])
        st = np.linalg.solve(H, grad); th = th + st
        if np.abs(st).max() < 1e-10:
            break
    return tuple(float(v) for v in th)


def fit_adj(pull_df, pen_df):
    return {"ps_pull": fit_pull(pull_df), "ps_pen": fit_pen(pen_df)}


def adj_of(P, seasons):
    """P = `prepare` 결과, seasons = 보정을 맞출 지난 포스트시즌들."""
    pu = [P["pull"][s] for s in seasons if s in P["pull"]]
    pe = [P["pen"][s] for s in seasons if s in P["pen"]]
    return fit_adj(pd.concat(pu, ignore_index=True) if pu else pd.DataFrame(columns=["role"]),
                   pd.concat(pe, ignore_index=True) if pe else pd.DataFrame())


def adj_table(adj):
    pp, pn = adj["ps_pull"], adj["ps_pen"]
    return pd.DataFrame([{"보정": "선발 강판 b0(로그 오즈)", "값": pp.get("선발", (np.nan,))[0]},
                         {"보정": "구원 강판 b0", "값": pp.get("구원", (np.nan,))[0]},
                         {"보정": "구원 강판 이닝 끝 b", "값": pp.get("구원", (np.nan, np.nan))[1]},
                         {"보정": "불펜 상황 칸 세기 a(효용 × (1 + a))", "값": pn[0]},
                         {"보정": "불펜 최근20 선발 있음 c1", "값": pn[1]},
                         {"보정": "불펜 선발 후 4일 이내 c2", "값": pn[2]}])


def adj_tests(P, seasons):
    """한 시즌 빼고 맞춰 뺀 시즌 채점 — 보정마다 로그우도 차(± 2SE 경기 묶음) · 시즌별."""
    rows = []
    for nm, kind, sub in (("선발 강판", "pull", "선발"), ("구원 강판(이닝 끝 따로)", "pull", "구원"), ("불펜(상황 칸 + 선발 자원)", "pen", None)):
        parts = []
        for s in seasons:
            tr_s = [o for o in seasons if o != s]
            if kind == "pull":
                te = P["pull"].get(s)
                te = te[te.role == sub] if te is not None else None
                if te is None or not len(te):
                    continue
                b = adj_of(P, tr_s)["ps_pull"].get(sub, (0.0, 0.0))
                z1 = te.z.values + b[0] + b[1] * te.ie.values
                d = _ll_bin(z1, te.y.values) - _ll_bin(te.z.values, te.y.values)
            else:
                te = P["pen"].get(s)
                if te is None or not len(te):
                    continue
                th = np.asarray(adj_of(P, tr_s)["ps_pen"])
                d = _pen_ll(th, te) - _pen_ll(np.zeros(len(PEN_COLS)), te)
            parts.append(pd.DataFrame({"season": s, "g": te.game_id.values, "d": d}))
        if not parts:
            continue
        P_ = pd.concat(parts)
        gs = P_.groupby("g").d.sum()
        row = {"보정": nm, "뺀 시즌 채점 합(+ = 좋아짐)": round(float(gs.sum()), 1), "± 2SE(경기 묶음)": round(float(2 * gs.std(ddof=1) * np.sqrt(len(gs))), 1),
               "경기": len(gs)}
        row.update({s: round(float(v), 1) for s, v in P_.groupby("season").d.sum().items()})
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================ 3. 재료 한 번에(저장) — 5 · 6번 공통
def _ros_fp(E, seasons):
    """정규시즌 명단 지문 — 그 시즌들 경기의 (경기, 팀) 수 · 명단 줄 수(명단 원본이 늘거나 바뀌면 그 시즌 모형만 다시)."""
    by = getattr(getattr(E, "E", None), "_by", {}) or {}
    ks = [k for k in by if str(k[0])[-4:] in set(seasons)]
    return len(ks), int(sum(len(by[k]) for k in ks))


def prepare(folder, PA_reg, PA_post, E_reg, E_post_of, seasons, base_cfg, key, log=print, switch=None):
    """B(불펜 고르기 재료) · 시즌마다 모형 M · 보정 줄(강판 · 불펜). seasons = 모형 · 보정 줄을 만들 포스트시즌들.
    E_reg = 정규시즌 그날 1군 명단(`_4_roster.Entries`, 없으면 None — 모두 앞뒤 10일 투수로 대신), E_post_of = 포스트시즌 엔트리(game_id → {팀: …}).
    key = 노트북의 저장 열쇠(엔진 판 · 통합 CSV 지문 · 설정 — 5 · 6번이 같게 만들면 서로 저장한 것을 읽음).
    시즌마다 따로 저장 — 새 포스트시즌 경기가 들어오면 그 시즌 줄만, 명단이 바뀌면 그 시즌 모형만 다시."""
    t0 = time.time()
    swk = (sorted(switch.items()) if isinstance(switch, dict) else sorted(switch)) if switch is not None else None      # 11-27 — 양타 표(시즌별 손). 재료 · 모형 · 불펜 줄 열쇠에 모두(명단 줄 수가 같은 채 투타 칸만 바뀌어도 다시)
    B, _ = SS.cached(folder, "새엔진_불펜재료", SS.key(key, "B", swk), lambda: base(PA_reg, PA_post, switch))   # 11-26 — 명단 '양타' 선수를 열쇠에도
    E = EntriesOrProxy(E_reg, B.app)
    out = {"B": B, "E": E, "M": {}, "pull": {}, "pen": {}}
    cfg = cfg_new(base_cfg)
    for s in seasons:
        s = str(s)
        if s not in set(PA_reg.season.astype(str)):
            continue
        ms = model_seasons(PA_reg, s)
        M, h1 = SS.cached(folder, f"새엔진_불펜모형_{s}", SS.key(key, "M", s, ms, _ros_fp(E, ms), swk), lambda s=s: model(B, E, PA_reg, s))
        out["M"][s] = M
        pp = PA_post[PA_post.season.astype(str) == s]
        if not len(pp):
            if log:
                log(f"  새 엔진 재료 {s} — 불펜 모형만(포스트시즌 경기 없음, {'저장한 결과' if h1 else '새로 계산'}, 누적 {time.time() - t0:.0f}초)")
            continue
        fp = (len(pp), int(pp.runs.fillna(0).sum()), tuple(sorted(pp.game_id.unique())), int((PA_reg.season.astype(str) == s).sum()))
        out["pull"][s], h2 = SS.cached(folder, f"새엔진_강판줄_{s}", SS.key(key, "pull", s, fp, sorted(cfg.items())),
                                       lambda s=s: pull_rows(PR.PostSeason(PR.post_pa(PA_reg, PA_post, s), s, cfg, PA_reg), PA_reg, PA_post))
        out["pen"][s], h3 = SS.cached(folder, f"새엔진_불펜줄_{s}", SS.key(key, "pen", s, fp, tuple(np.round(M.beta, 8)), swk),
                                      lambda s=s, M=M: pen_rows(B, M, E_post_of, s))
        if log:
            log(f"  새 엔진 재료 {s} — 불펜 모형 · 강판 줄 {len(out['pull'][s]):,} · 불펜 교체 후보 줄 {len(out['pen'][s]):,}"
                f" ({'저장한 결과' if h1 and h2 and h3 else '새로 계산'}, 누적 {time.time() - t0:.0f}초)")
    return out


# ============================================================ 4. 시뮬레이터 — 예전 `rules=` 자리에
class NewSim(PP.PickSim):
    """3번 불펜 고르기 시뮬 + 경기마다 투수 기록(`_4_ps_sched.PSSim` 의 plog 와 같은 꼴 — 6번 투수 표 최빈값 · 중앙값)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._plog = None

    def game(self, away, home, mode="bullpen"):
        out = super().game(away, home, mode)
        if self._plog is not None:
            g = self._gi; self._gi += 1
            for p, v in out[3].items():
                a = self._plog.get(p)
                if a is None:
                    a = self._plog[p] = np.full((self._plog_n, len(SC.PLOG_COLS)), -1, np.int16)
                a[g] = SC.plog_row(v)
        return out


class NewRules:
    """포스트시즌 새 엔진 — `_4_ps_sched.play(..., rules=)` 자리에 그대로(play 가 `game` → `make_sim` 이 `sim` 을 부름).
    B = `base(...)`, M = `model(...)`(역할7), season = 그 포스트시즌의 해, adj = `fit_adj` 결과(None = 보정 없음, 3번 그대로)."""
    NEW = True

    def __init__(self, B, M, season, adj=None):
        self.B, self.M, self.season, self.adj = B, M, str(season), adj
        self.pool = set()                                            # 예전 `_4_ps_pull.Rules.pool` 자리(6번 투수 표) — 새 엔진은 비율 불펜이 없어 빈 집합

    def key(self):
        a = None
        if self.adj is not None:
            a = (sorted((k, tuple(np.round(v, 8))) for k, v in self.adj["ps_pull"].items()), tuple(np.round(self.adj["ps_pen"], 8)))
        return SS.key("새엔진", tuple(np.round(self.M.beta, 8)), self.M.situ, self.season, PP.K_C7, a)

    def closer_of(self, inf, pens):
        """표시용 마무리 — 후보 중 세이브 상황(9회 이후 1 ~ 3점 리드) 구원 등판이 가장 많은 투수(그 시즌 정규시즌 그날 전까지 + 전년도). 엔진은 따로 정하지 않음."""
        c = [(float(inf[p][5][1][0]), p) for p in pens if p in inf]
        return max(c)[1] if c and max(c)[0] > 0 else None

    def game(self, pens, avail=None):
        return {"NEW": self, "pens": {t: list(v) for t, v in pens.items()}, "bull": {}, "closer": {}}

    def sim(self, SEA, S, seed, RR, X, stadium, rg, cls=None):
        """`_4_ps_sched.make_sim` 이 부름 — rg = `game(...)` 결과. 후보 정보 날짜 = X['date'](`IND.extras`), 표시용 마무리를 rg['closer'] 에.
        cls = NewSim 을 이어받은 클래스(8번 4부 거울 — 홈 이점 켜기/끄기), None 이면 NewSim."""
        if X is None:                                                # 11-30 사용자 — 개인 값 묶음(X) 없이 조용히 굴리지 않음(공 하나씩 재료 `pseq` 가 X 안에 있음)
            raise RuntimeError("포스트시즌 새 엔진에 X(`_4_season_ind.extras`)가 없습니다 — 투구 수를 공 하나씩으로 뽑으려면 X['pseq'] 가 필요합니다")
        X2 = dict(X)
        X2["pen3"] = None                                            # 포스트시즌 — 3연투 · 4연투 막지 않음(사용자 11-17)
        X2["ps_pull"] = self.adj["ps_pull"] if self.adj else None    # 포스트시즌 강판 보정(`_4_season_run._pull_t`)
        X2["ps_pen"] = self.adj["ps_pen"] if self.adj else None      # 포스트시즌 불펜 보정(`_4_pen_pick.PickSim._next_pitcher`)
        date = X2.get("date")
        pinfo = {}
        for t, ps in rg["pens"].items():
            ps = [int(p) for p in ps]
            inf = self.B.info(self.season, t, ps, date=date)
            pinfo[t] = inf
            rg["closer"][t] = self.closer_of(inf, ps)
        c = SEA.cfg
        return (cls or NewSim)(S["V"], S["H"], SEA.E, SEA.T, SEA.q, SEA.pull, S["pl"], SEA.hb, SEA.hp, c["K_H2H"],
                      max_inn=c["MAX_INN"], seed=seed, RR=RR, X=X2, stadium=stadium, model=self.M, pinfo=pinfo, old_pitch=c.get("OLD_PITCH"))


# ============================================================ 5. 5번 5부 — 판 비교(지금 엔진 · 3번 그대로 · 3번 + 보정), 실제 라인업 · 선발
def test_games(SEAS, G, RV, pull_c, crisis, fat, spr, W, E_of, app, pool, OPS, PA_reg, n, seed, sn, folder, key, log=print, spr_by=None):
    """한 시즌 포스트시즌 경기마다 판을 같은 seed 로 굴려 경기마다 저장('n_경기_{game_id}' — `_4_par_games.cached_parallel` 로 동시에).
    SEAS = {이름: PostSeason}(옛 설정 · 새 설정), RV = {판: (SEAS 이름, rules)}. 반환 (선발 · 팀 줄, 불펜 등판 줄).
    spr_by = {SEAS 이름: 선발 자원 구원 비율}(11-26 사용자 — '그 시즌 전만' 판은 구원 비율도 앞 시즌만으로) — 없는 이름은 spr."""
    def calc(i, row):
        gid, date = row.game_id, row.game_date
        RR = RS.runner_rates(OPS, W, upto=str(date).replace("-", ""), cur_season=sn, k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
        ent = E_of(gid)
        H, A = row.home_team, row.away_team
        mem = {}
        rows, use = [], []
        for name, (sk, rules) in RV.items():
            if sk not in mem:
                SEA = SEAS[sk]
                S = SEA.state(date)
                X = IND.extras(PA_reg, OPS, SEA, S, W, date)
                lu = {t: SS.actual_side(SEA.pa, gid, t) for t in (H, A)}
                sp = {t: lu[t][1] for t in lu}
                pens, av = {}, {}
                for t in lu:
                    pens[t], a_ = SC.pen_for(SEA, S, t, sp[t], ent.get(t, {}), pool, app, date, fat, (spr_by or {}).get(sk, spr))
                    av.update(a_)
                act = {t: SC._fill(S, list(lu[t][0]), ent.get(t, {}).get("타자", [])) for t in lu}
                mem[sk] = (SEA, S, X, sp, pens, av, act)
            SEA, S, X, sp, pens, av, act = mem[sk]
            r = SC.play(SEA, S, RR, X, H, A, act[H], act[A], sp[H], sp[A], pens[H], pens[A], av, pull_c,
                        row.stadium, n, seed + i, crisis, plog=True, rules=rules)
            cl = (r.get("rules") or {}).get("closer", {})
            hw = float((r["home"] > r["away"]).mean()); tie = float((r["home"] == r["away"]).mean())
            for t in (H, A):
                a = r["pit_games"][sp[t]]; a = a[a[:, 0] >= 0]; o = a[:, 0].astype(int)
                rows.append(dict(시즌=sn, game_id=gid, 날짜=date, 팀=t, 상대=A if t == H else H, 홈원정="홈" if t == H else "원정", 판=name, 선발=sp[t],
                                 이닝평균=o.mean() / 3, 이닝중앙=float(np.median(o)) / 3, 조기강판확률=float((o <= 6).mean()),
                                 선발실점=float(a[:, 1].mean()), 선발책임실점=float(a[:, 7].mean()), 투구평균=float(a[:, 6].mean()),   # 11-25 선발책임실점 = 책임 주자(9.16) 기준
                                 실점평균=float(r["away" if t == H else "home"].mean()),
                                 승률=(hw if t == H else 1 - hw - tie) / max(1 - tie, 1e-9)))
                for p in dict.fromkeys(pens[t]):
                    use.append(dict(시즌=sn, game_id=gid, 팀=t, 판=name, code=p, 등판확률=float(r["papp"].get(p, 0.0)), 마무리=(p == cl.get(t))))
        return rows, use

    ROWS, USE = [], []
    for i, row in enumerate(G.itertuples(index=False)):
        t0 = time.time()
        (rw, us), hit = SS.cached(folder, f"n_경기_{row.game_id}", SS.key(key, row.game_id, [(k, sk, v.key() if v else None) for k, (sk, v) in RV.items()],
                                         *([("spr_by", sorted((k, sorted(v.items())) for k, v in spr_by.items()))] if spr_by else [])),
                                  lambda i=i, row=row: calc(i, row))
        ROWS += rw; USE += us
        if log:
            log(f"  {row.game_date} {row.away_team}@{row.home_team} — {'저장한 결과' if hit else f'{time.time() - t0:.0f}초'}")
    return ROWS, USE

"""
경기 문자중계 — 15번 노트북 (11-22 사용자)
=========================================
사용자 11-22 「시뮬레이션을 진짜 게임처럼 내가 직접 보게 — 문자중계처럼 글로」. 세 가지:
  ① 보기    — 3번 · 7번 시뮬 그대로(같은 재료 · 같은 seed → 3번 7부 · 7번 6부가 굴린 n판 중 그 판과 똑같은 경기)를 타석마다 1초씩 글로.
  ② 교체    — ① 과 같은 경기에서 사용자가 맡은 팀의 투수 교체 · 대타 · 대주자를 직접(실제 교체 타이밍쯤에만 물음, 엔터 = 엔진대로).
  ③ 실제    — 2026 실제 경기를 실제 문자중계 그대로 따라가다가, 사용자가 다르게 고른 순간부터 엔진 시뮬로 이어감(그 순간의 점수 · 주자 · 투구 수 그대로).
  ② · ③ 은 끝에 교체마다 '그 순간부터 1,000번' — 사용자 선택 vs 엔진(③ 은 실제) 선택의 승률.

엔진과의 관계
  · `WatchSim` = 3 · 7번이 쓰는 시뮬(`_4_pen_pick.PickSim`)을 상속하고 경기 틀(`game`) · 반 이닝(`_half_run`) · 투구(`_npc`)만 이 파일에 옮겨 적음 —
    중계 · 교체를 끼울 자리 + 경기 중간에서 시작(③ · 1,000번)을 위해. 옮겨 적은 부분은 `_4_season_sim.Sim.game` · `_4_season_run.RunSim.game` ·
    `RunSim._half_run` · `RunSim._npc` · `_4_pen_pick.PickSim.game` 과 줄마다 같음(난수를 쓰는 순서도 같음).
  · 사용자가 끼어들지 않으면 엔진과 똑같은 경기 — `same_as_engine()` 이 같은 seed 로 여러 판을 굴려 점수 · 이닝 · 타자 · 투수 · 주루 기록을 견줌
    (15번 노트북이 처음에 늘 확인 — 엔진 파일이 바뀌어 어긋나면 멈추고 알림).
  · 엔진 파일 · 설정 · 저장 결과는 건드리지 않음(새 파일).

엔진에 없는 것: 구종 · 구속 · 공 위치 · 잡은 야수(③ 의 실제 부분에는 실제 문자중계 글 · 구종 · 구속이 있음) · 수비 교체 · 대타의 수비 위치(대타는 그 타순에서 계속 침).
타점은 엔진에 없어 '그 타석에 들어온 점수' 로 셈(병살 · 실책 예외 없음 — 표에 '타점(엔진)').
"""
import copy
import html
import math
import time
import bisect

import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_season_run as RS
import _4_season_ind as IND
import _4_pitchseq as PSQ

NO, IBB, OVER = SS.NO, SS.IBB, SS.OVER
_bits, move = RS._bits, RS.move
PITCH_NAME = ("볼", "스트라이크", "헛스윙", "파울", "몸에 맞는 공", "타격")      # `_4_pitchseq.CATS` 순서(B · C · W · F · H · X)
OC_NAME = {"K": "삼진", "K1B": "낫아웃 출루", "GO": "땅볼 아웃", "FO": "외야 뜬공 아웃", "FOi": "내야 뜬공 아웃", "BB": "볼넷", "HBP": "몸에 맞는 공",
           "1Bi": "내야 안타", "1B": "안타", "2B": "2루타", "3B": "3루타", "HR": "홈런", "4B": "그라운드 홈런", "IBB": "고의4구"}
HIT = ("1Bi", "1B", "2B", "3B", "HR", "4B")
BASE = ("1루", "2루", "3루")


# ============================================================ 1. 글
def outs_txt(o):
    return ("무사", "1사", "2사", "3아웃")[min(int(o), 3)]


def bases_txt(s):
    if s == OVER:
        return ""
    b1, b2, b3 = _bits(s)
    on = [n for n, f in zip(("1", "2", "3"), (b1, b2, b3)) if f]
    return "주자 없음" if not on else ("만루" if len(on) == 3 else "·".join(on) + "루")


def state_txt(s):
    return f"{outs_txt(s // 8)} {bases_txt(s)}" if s != OVER else "3아웃"


def half_txt(inn, k):
    return f"{inn}회{'초' if k == 'away' else '말'}"


def _esc(x):
    return html.escape(str(x))


class Show:
    """출력 — 노트북이면 HTML(타석마다 접는 칸: 누르면 공 하나씩), 아니면 글. speed = 타석마다 쉬는 초."""

    def __init__(self, speed=1.0, html_out=None):
        self.speed = float(speed or 0)
        if html_out is None:
            try:
                from IPython import get_ipython
                html_out = get_ipython() is not None
            except Exception:
                html_out = False
        self.html = html_out
        self.lines = []                                      # 글 기록(시험 · 파일 저장용)

    def _disp(self, h, t):
        self.lines.append(t)
        if self.html:
            from IPython.display import display, HTML
            display(HTML(h))
        else:
            print(t)

    def line(self, t, bold=False, color=None):
        st = (f"font-weight:bold;" if bold else "") + (f"color:{color};" if color else "")
        self._disp(f'<div style="font-family:monospace;white-space:pre-wrap;{st}">{_esc(t)}</div>', t)

    def pa(self, summary, pitches):
        """타석 한 줄 + 공 하나씩(접힘)."""
        body = "<br>".join(_esc(p) for p in pitches) if pitches else "(공 기록 없음)"
        self._disp(f'<details style="font-family:monospace;margin:1px 0"><summary>{_esc(summary)}</summary>'
                   f'<div style="margin-left:2em;color:#555">{body}</div></details>', summary + ("  [" + " · ".join(pitches) + "]" if pitches else ""))
        if self.speed > 0:
            time.sleep(self.speed)

    def table(self, df, title=None):
        if title:
            self.line(title, bold=True)
        self.lines.append(df.to_string())
        if self.html:
            from IPython.display import display
            display(df)
        else:
            print(df.to_string())


# ============================================================ 2. 엔진(중계 · 교체 자리가 있는 사본)
def watch_class(base):
    """3 · 7번 시뮬 클래스(`_4_pen_pick.PickSim` · `_4_season_run.RunSim`) 위에 중계 · 교체 · 중간 시작을 얹은 클래스."""
    import _4_pen_pick as PP
    is_pick = issubclass(base, PP.PickSim)

    class WatchSim(base):
        ctl = None                                            # 중계 · 교체(`Booth`) — None 이면 엔진과 똑같이 조용히

        # ---------------- 경기 틀 = `RunSim.game` + `PickSim.game` + `Sim.game`(start = 경기 중간 상태 `snap`)
        def game(self, away, home, mode="bullpen", start=None):
            st0 = copy.deepcopy(start) if start else None
            self._played, self._half_runs_now = set(), 0          # 중계 — 한 반 이닝들(9회말 X 표시) · 지금 반 이닝 점수
            self.rs = {}
            self._ptal = {}
            n0 = st0["n_half"] if st0 else 0
            sc0 = dict(st0["score"]) if st0 else {"away": 0, "home": 0}
            self._gc = {"n": n0, "sc": dict(sc0)}
            self._alias = {}
            if is_pick:
                self._n_half, self._sc = n0, dict(sc0)
            pr_on = not (self.X is None or not self.X.get("pr") or mode == "actual")
            la, lh = away.lineup, home.lineup
            self._away, self._home = away, home
            if pr_on or st0:
                away.lineup = list(st0["lineup"]["away"]) if st0 else list(la)
                home.lineup = list(st0["lineup"]["home"]) if st0 else list(lh)
            if pr_on:
                self._prout = {k: set(v) for k, v in st0["prout"].items()} if st0 else {"away": set(), "home": set()}
                self._prin = set(st0["prin"]) if st0 else set()
            try:
                out = self._loop(away, home, mode, st0, sc0)
                self.final_lineup = {"away": list(away.lineup), "home": list(home.lineup)}
                return out
            finally:
                if pr_on or st0:
                    away.lineup, home.lineup = la, lh

        def _loop(self, away, home, mode, st0, sc0):
            R = copy.deepcopy(st0["R"]) if st0 else {"away": [0] * self.max_inn, "home": [0] * self.max_inn}
            bat = {"away": np.zeros((9, NO + 1)), "home": np.zeros((9, NO + 1))}
            pit = {}
            if st0:
                st = {k: dict(v) for k, v in st0["pos"].items()}
                D = st0["D"]
            else:
                st = {"away": {"pos": 0}, "home": {"pos": 0}}

                def def_state(side):
                    if mode == "actual" and side.usage:
                        return {"seq": list(side.usage), "i": 0, "p": side.usage[0][0], "bf": 0, "pc": 0, "gr": 0, "used": {side.usage[0][0]}}
                    return {"p": side.starter, "role": "선발", "pc": 0, "gr": 0, "used": {side.starter}, "bf": 0}
                D = {"away": def_state(home), "home": def_state(away)}
            self._rp = {}
            score = dict(sc0)
            self._D, self._ST, self._R, self._score = D, st, R, score
            inn0 = st0["n_half"] // 2 + 1 if st0 else 1
            first_home = bool(st0) and st0["n_half"] % 2 == 1
            inn = 0
            for inn in range(inn0, self.max_inn + 1):
                for k, side_bat, side_def in (("away", away, home), ("home", home, away)):
                    if first_home and inn == inn0 and k == "away":
                        continue
                    if k == "home" and inn >= 9 and score["home"] > score["away"]:
                        break
                    need = (score["away"] - score["home"] + 1) if (k == "home" and inn >= 9) else None
                    self._start_half = st0["half"] if (st0 and inn == inn0 and ((k == "home") == first_home)) else None
                    r = self._half(k, side_bat, side_def, D[k], st[k], bat[k], pit, mode, need)
                    R[k][inn - 1] = r
                    score[k] += r
                if inn >= 9 and score["home"] != score["away"]:
                    break
            if self.ctl is not None:
                self.ctl.on_end(self, score, R, inn)
            return score, R, bat, pit, inn

        # ---------------- 투구 수 = `RunSim._npc`(공 순서를 남김)
        def _npc(self, b, p, home_bat, oc):
            self._last_path = None
            if oc >= NO:
                return 0                                           # 11-30 사용자 — 고의4구 = 늘 0구(`RunSim._npc` 와 같게)
            ps = self.X.get("pseq") if self.X is not None else None
            if ps is None:
                return self._pitches(p)
            key = (b, p, home_bat)
            tg = self._tg.get(key)
            if tg is None:
                c = np.asarray(self._cum(b, p, home_bat), float)
                tg = self._tg[key] = PSQ.target_of(np.diff(np.r_[0.0, c]), SS.IDX)
            path = ps.path(b, p, tg, RS._CLS_OC[oc], self.rng)
            t = self._ptal.get(p)
            if t is None:
                t = self._ptal[p] = [0] * 6
            for c in path:
                t[c] += 1
            self._last_path = path
            return len(path)

        # ---------------- 지금 상태(교체 뒤 1,000번 · ③ 의 갈림) — 경기 중간에서 `game(start=…)` 로 이어 굴릴 수 있게
        def snap(self, k, s, occ, runs, ir, resp):
            n = self._gc["n"] - 1                             # 지금 반 이닝 순번(`RunSim._half` 가 부르기 전에 올림)
            sc = dict(self._gc["sc"])
            R = copy.deepcopy(self._R)
            if s == OVER:                                     # 반 이닝이 끝난 자리 → 다음 반 이닝 처음
                R[k][n // 2] = runs
                sc[k] += runs
                n += 1
                half = None
            else:
                half = {"s": s, "occ": list(occ), "runs": runs, "ir": ir, "resp": (dict(resp) if resp is not None else None)}
            return {"n_half": n, "score": sc, "R": R, "D": copy.deepcopy(self._D), "pos": {kk: dict(v) for kk, v in self._ST.items()},
                    "half": half, "lineup": {"away": list(self._away.lineup), "home": list(self._home.lineup)},
                    "prout": {kk: set(v) for kk, v in getattr(self, "_prout", {"away": set(), "home": set()}).items()},
                    "prin": set(getattr(self, "_prin", set()))}

        # ---------------- 반 이닝 = `RunSim._half_run` + 중계 · 교체 자리(ctl) + 중간 시작(_start_half)
        def _half_run(self, k, sb, sd, ds, sp, bmat, pit, mode, need, gx):
            ctl = self.ctl
            h0 = getattr(self, "_start_half", None)
            self._start_half = None
            s, runs, ir = 0, 0, 0
            occ = [None, None, None]
            home_bat = (k == "home")
            T, q = self.T, self.q
            X2 = self.X if self.X is not None else {}
            self._bt = sb.team
            new_sb = bool(X2.get("sb13") or X2.get("sb2o") or X2.get("sb_ban") or X2.get("sb12") or X2.get("sb_diff"))
            ibbr = X2.get("ibbr") if gx is not None else None
            prn = X2.get("pr") if (gx is not None and mode != "actual" and getattr(self, "_prout", None) is not None) else None
            al = getattr(self, "_alias", None)
            if al:
                al.clear()
            resp = {} if X2.get("resp") else None
            if h0:                                            # 경기 중간에서 시작 — 그 반 이닝의 아웃 · 주자 · 점수
                s, runs, ir, occ = h0["s"], h0["runs"], h0["ir"], list(h0["occ"])
                if resp is not None:
                    resp = dict(h0.get("resp") or {})
                if is_pick:
                    self._hr = runs
            if ctl is not None:
                ctl.on_half(self, k, sb, sd, ds, gx, s, runs)
            while True:
                if ctl is not None:                           # 타석 전 — 대타 · 투수 교체(사용자가 맡은 팀, 교체 타이밍일 때만 물음)
                    ctl.before_pa(self, k, sb, sd, ds, sp, s, occ, runs, ir, resp, gx)
                b = sb.lineup[sp["pos"]]
                p = ds["p"]
                s_pre, occ_pre = s, list(occ)
                if new_sb:
                    s2, occ2, sr = self._steal2(s, occ, None if gx is None else gx[1] + runs, None if gx is None else gx[0])
                    if sr:
                        runs += sr; ir += sr; ds["gr"] += sr
                        pit.setdefault(p, np.zeros(NO + 5))[NO + 2] += sr
                        pit.setdefault(resp.get(occ[2], p) if resp is not None else p, np.zeros(NO + 5))[NO + 4] += sr
                        if need is not None and runs >= need:
                            if ctl is not None:
                                ctl.on_steal(self, k, sb, s_pre, occ_pre, OVER if s2 == OVER else s2, occ2, sr, runs, gx, walk=True)
                            return need
                else:
                    s2, occ2 = self._steal(s, occ)
                    sr = 0
                if s2 != s or occ2 != occ:
                    if ctl is not None:
                        ctl.on_steal(self, k, sb, s, occ, s2, occ2, sr, runs, gx)
                    if s2 == OVER:
                        return runs
                    s, occ = s2, occ2
                u = self.rng.random()
                rp = None
                if mode == "actual":
                    if p in sd.replay:
                        rp = ("p", p, sd.replay[p])
                    elif b in sb.replay:
                        rp = ("b", b, sb.replay[b])
                oc = None
                prop = None
                if rp is not None and rp[2]:
                    i = self._rp.get(rp[:2], 0)
                    if i < len(rp[2]) or getattr(sd if rp[0] == "p" else sb, "replay_cycle", True):
                        oc = rp[2][i % len(rp[2])]
                        self._rp[rp[:2]] = i + 1
                        _pp = getattr(sd if rp[0] == "p" else sb, "replay_prop", None)
                        if _pp:
                            _pl = _pp.get(rp[1])
                            if _pl and len(_pl) == len(rp[2]):
                                prop = _pl[i % len(_pl)]
                forced = None
                if prn is not None and oc is None and b in self._prin and b not in self.V["bat"]:
                    bt_ = prn.get("bunt")
                    if s == 1 and bt_:
                        forced = bt_[1][min(bisect.bisect_right(bt_[0], self.rng.random()), len(bt_[1]) - 1)]
                        oc = SS.IDX["GO"] if (forced[0] == OVER or forced[0] // 8 > 0) else SS.IDX["1Bi"]
                    else:
                        oc = SS.IDX["K"]
                    self._cnt(b, "무기록 대주자 타석", forced is not None)
                if oc is None:
                    if ibbr is not None:
                        pib = self._ibb2(ibbr, s, b, sb.lineup[(sp["pos"] + 1) % 9], p, gx[0], gx[1] + runs, need, runs)
                        isib = pib > 0 and u < pib
                    else:
                        isib = q[s] and u < self._ibb(s, b)
                    if isib:
                        oc = IBB
                    else:
                        oc = bisect.bisect_right(self._cum_ctx(b, p, home_bat, s, ds), self.rng.random())
                        if oc >= NO:
                            oc = NO - 1
                if forced is not None:
                    (ns, r), adv = forced, None
                elif prop is not None and len(prop) > 3 and prop[3] is not None and prop[3] == s:
                    (ns, r), adv = (prop[4], prop[5]), None
                else:
                    (ns, r), adv = self._trans(oc, s, occ, b, prop) if prop is not None else self._trans(oc, s, occ, b)
                if adv:
                    self._cnt(adv[0], adv[1], adv[2])
                occ0 = occ
                occ, scored = move(occ, s, ns, r, SS.ALL[oc] if oc < len(SS.ALL) else "IBB", b)
                moved_runs = None
                if resp is not None:
                    moved_runs = [resp.get(c, p) for c in scored if c != b and resp.get(c, p) != p]
                    on_now = {c for c in occ if c is not None}
                    if b in on_now:
                        who = p
                        if oc < len(SS.ALL) and SS.ALL[oc] == "GO":
                            for c in occ0:
                                if c is not None and c not in on_now and c not in scored and resp.get(c, p) != p:
                                    who = resp[c]; break
                        resp[b] = who
                    for c in [c for c in resp if c not in on_now]:
                        del resp[c]
                scored_who = [al.get(c, c) if al else c for c in scored]
                for c in scored:
                    self._cnt(al.pop(c, c) if al else c, "득점", True)
                bmat[sp["pos"], oc] += 1
                npc = self._npc(b, p, home_bat, oc)
                ds["pc"] += npc; ds["bf"] += 1
                o0 = s // 8
                dout = (3 if ns == OVER else ns // 8) - o0
                runs += r; ir += r; ds["gr"] += r
                P = pit.setdefault(p, np.zeros(NO + 5))
                P[oc] += 1; P[NO + 1] += dout; P[NO + 2] += r; P[NO + 3] += npc; P[NO + 4] += r
                if moved_runs:
                    P[NO + 4] -= len(moved_runs)
                    for q_ in moved_runs:
                        pit.setdefault(q_, np.zeros(NO + 5))[NO + 4] += 1
                walk = need is not None and runs >= need
                end = ns == OVER
                if ctl is not None:
                    ctl.on_pa(self, k, sb, sd, ds, dict(b=b, p=p, oc=oc, s0=s, occ0=list(occ0), s1=ns, occ1=list(occ), scored=scored, scored_who=scored_who,
                                                         r=r, runs=runs, dout=dout, path=getattr(self, "_last_path", None), npc=npc, pos=sp["pos"],
                                                         forced=forced is not None, walk=walk, gx=gx))
                if prn is not None and not walk and not end:
                    if ctl is not None and ctl.controls(sb.team):
                        ch = ctl.pinch_run(self, prn, sb, k, occ, b, sp["pos"], gx[0], gx[1] + runs, ns // 8, lambda: self.snap(k, ns, occ, runs, ir, resp))
                    else:
                        ch = self._pinch(prn, sb, k, occ, b, sp["pos"], gx[0], gx[1] + runs, ns // 8)
                        if ch and ctl is not None:
                            ctl.on_pinch_run(self, sb, b, occ, auto=True)
                    if ch and resp is not None and b in resp:
                        for c in occ:
                            if c is not None and c not in resp and al and al.get(c) == b:
                                resp[c] = resp.pop(b); break
                sp["pos"] = (sp["pos"] + 1) % 9
                if walk and (oc >= NO or SS.OUTS[oc] not in ("HR", "4B")):
                    runs = need
                if mode == "bullpen" and not walk:
                    self._pctx = None if gx is None else (gx[0], -(gx[1] + runs))
                    if (self._pull_t(sd.team, ds.get("role", "구원"), ds["pc"], ds["gr"], ir, int(end), ds.get("p")) if self.X is not None
                            else self._pull(ds.get("role", "구원"), ds["pc"], ds["gr"], ir, int(end))):
                        nxt = self._next_pitcher(sd, ds["used"], sb.lineup[sp["pos"]])
                        if ctl is not None:
                            nxt = ctl.on_pull(self, k, sb, sd, ds, nxt, end, gx, runs, lambda: self.snap(k, ns, occ, runs, ir, resp))
                        if nxt is not None:
                            p_old = ds.get("p")
                            ds.update(p=nxt, role="구원", pc=0, gr=0, bf=0); ds["used"].add(nxt)
                            if ctl is not None:
                                ctl.on_change(self, sd, p_old, nxt, end)
                elif mode == "actual" and not walk:
                    seq = ds["seq"]
                    if ds["i"] < len(seq) - 1 and ds["bf"] >= seq[ds["i"]][1]:
                        ds["i"] += 1
                        ds.update(p=seq[ds["i"]][0], pc=0, gr=0, bf=0)
                if walk or end:
                    return runs
                s = ns

    return WatchSim


def make_sim(cls, SEA, S, seed, RR, X=None, stadium=None, model=None, pinfo=None):
    """`_4_pen_pick.make_sim` · `_4_season_run.make_sim` 과 같은 재료로 `cls`(= `watch_class(…)`)."""
    c = SEA.cfg
    kw = dict(max_inn=c["MAX_INN"], seed=seed, RR=RR, X=X, stadium=stadium, old_pitch=c.get("OLD_PITCH"))      # 11-30 — 옛 표본 길은 설정 OLD_PITCH 를 켠 엔진만(아니면 `_pitches` 가 멈춤)
    import _4_pen_pick as PP
    if issubclass(cls, PP.PickSim):
        kw.update(model=model, pinfo=pinfo)
    return cls(S["V"], S["H"], SEA.E, SEA.T, SEA.q, SEA.pull, S["pl"], SEA.hb, SEA.hp, c["K_H2H"], **kw)


def same_as_engine(engine_sim, watch_sim, away, home, n=30, mode="bullpen"):
    """사용자가 끼어들지 않으면 엔진과 똑같은지 — 같은 seed 로 n판(점수 · 이닝 점수 · 타자 · 투수 · 주루 기록 · 공 결과). 반환 (같은가, 다른 판 번호들)."""
    bad = []
    for g in range(n):
        a = engine_sim.game(away, home, mode)
        rs_a, pt_a = copy.deepcopy(engine_sim.rs), copy.deepcopy(getattr(engine_sim, "_ptal", {}))
        b = watch_sim.game(away, home, mode)
        rs_b, pt_b = watch_sim.rs, getattr(watch_sim, "_ptal", {})
        ok = (a[0] == b[0] and a[1] == b[1] and a[4] == b[4] and all(np.array_equal(a[2][k], b[2][k]) for k in ("away", "home"))
              and set(a[3]) == set(b[3]) and all(np.array_equal(a[3][p], b[3][p]) for p in a[3]) and rs_a == rs_b
              and {p: list(v) for p, v in pt_a.items()} == {p: list(v) for p, v in pt_b.items()})
        if not ok:
            bad.append(g)
    return not bad, bad


# ============================================================ 3. 선수 정보(후보 고를 때)
def season_info(pa, season, date):
    """그 날짜 전 그 시즌 기록 — 타자 {코드: '타율 · 출루 · 장타 · 타석'}, 투수 {코드: '이닝 · 평균실점 · 삼진% · 볼넷%'}."""
    x = pa[(pa.season.astype(str) == str(season)) & (pa.game_date.astype(str) < str(date))]
    oc = x.oc.astype(str)
    hit = oc.isin(HIT); bb = oc.isin(["BB", "HBP", "IBB"]); k = oc.isin(["K", "K1B"])
    tb = oc.map({"1Bi": 1, "1B": 1, "2B": 2, "3B": 3, "HR": 4, "4B": 4}).fillna(0)
    sf = (oc == "FO") & (x.runs.fillna(0) > 0) & (x.outs_made.fillna(0) == 1)
    xb = pd.DataFrame({"c": x.batter_code.astype(int), "pa": 1, "h": hit, "bb": bb, "tb": tb, "sf": sf})
    gb = xb.groupby("c").sum()
    ab = gb.pa - gb.bb - gb.sf
    B = {}
    for c, r in gb.iterrows():
        a = ab[c]
        avg = r.h / a if a else 0.0
        obp = (r.h + r.bb) / r.pa if r.pa else 0.0
        slg = r.tb / a if a else 0.0
        B[int(c)] = f"올해 {int(r.pa)}타석 타율 {avg:.3f} · 출루 {obp:.3f} · 장타 {slg:.3f}"
    xp = pd.DataFrame({"c": x.pitcher_code.astype(int), "pa": 1, "o": x.outs_made.fillna(0), "r": x.runs.fillna(0), "k": k, "bb": bb})
    gp = xp.groupby("c").sum()
    P = {}
    for c, r in gp.iterrows():
        ip = r.o / 3
        P[int(c)] = (f"올해 {int(r.o // 3)}.{int(r.o % 3)}이닝 · 9이닝당 실점 {9 * r.r / ip:.2f} · 삼진 {100 * r.k / r.pa:.1f}% · 볼넷 {100 * r.bb / r.pa:.1f}%"
                     if ip else f"올해 {int(r.pa)}타자")
    return B, P


# ============================================================ 4. 중계 · 교체(Booth)
class Booth:
    """중계 · 교체. teams = 사용자가 맡은 팀 이름들(빈 것 = 보기만). bench = {팀: [1군 타자 코드]}(대타 · 대주자 후보).
    ask = 입력 함수(기본 `input` — 시험 때는 정해 둔 답). 교체는 실제 교체 타이밍쯤에만 물음(아래 `_timing_*`), 엔터 = 엔진대로 · 그대로."""

    def __init__(self, SEA, show, teams=(), bench=None, binfo=None, pinfo=None, ask=None, speed_grp=None, n_after=1000):
        self.SEA, self.show = SEA, show
        self.names = SEA.names
        self.teams = set(teams or ())
        self.bench = bench or {}
        self.binfo, self.pinfo = binfo or {}, pinfo or {}
        self.ask = ask or input
        self.G = speed_grp or {}
        self.n_after = n_after
        self.decisions = []                              # [{순간, 내 선택, 다른 선택(엔진 · 실제), snap_user, snap_alt}]
        self.box_b, self.box_p, self.order = {}, {}, {"away": [], "home": []}
        self._asked = set()
        self.alt_name = "엔진"

    # ---- 이름
    def nm(self, c):
        return "?" if c is None else f"{self.names.get(c, c)}"

    def hand_b(self, sim, c):
        h = sim.hb.get(c, "R")
        return {"L": "좌", "R": "우", "S": "양"}.get(h, h)

    def hand_p(self, sim, c):
        return {"L": "좌", "R": "우"}.get(sim.hp.get(c, "R"), "우")

    def controls(self, team):
        return team in self.teams

    # ---- 경기 시작 · 반 이닝
    def start(self, sim, away, home, date, stadium, title=""):
        self.show.line(f"{'═' * 60}\n{title}{date} {away.team} @ {home.team} · {stadium or ''}", bold=True)
        for k, sd in (("away", away), ("home", home)):
            self.show.line(f"{sd.team} 선발 {self.nm(sd.starter)}({self.hand_p(sim, sd.starter)}) · 라인업 "
                           + " · ".join(f"{i + 1}.{self.nm(c)}({self.hand_b(sim, c)})" for i, c in enumerate(sd.lineup)))
            for i, c in enumerate(sd.lineup):
                self.order[k].append((i, c))
        if self.teams:
            self.show.line(f"맡은 팀: {' · '.join(sorted(self.teams))} — 교체 타이밍에 물어봄(엔터 = 엔진대로 · 그대로)", color="#1a5")

    def on_half(self, sim, k, sb, sd, ds, gx, s, runs):
        inn = gx[0] if gx else sim._gc["n"] // 2 + 1
        if not hasattr(sim, "_played") or sim._played is None:
            sim._played = set()
        sim._played.add((inn, k))
        sim._half_runs_now = runs
        sc = sim._gc["sc"]
        self.show.line(f"\n── {half_txt(inn, k)} {sb.team} 공격 · 투수 {self.nm(ds['p'])}({self.hand_p(sim, ds['p'])}, {ds['pc']}구) · "
                       f"{sim._away.team} {sc['away'] + (runs if k == 'away' else 0)} : {sc['home'] + (runs if k == 'home' else 0)} {sim._home.team}"
                       + (f" · {state_txt(s)}에서 이어서" if s or runs else ""), bold=True)

    def _score(self, sim, k, runs):
        sc = sim._gc["sc"]
        a = sc["away"] + (runs if k == "away" else 0)
        h = sc["home"] + (runs if k == "home" else 0)
        return f"{sim._away.team} {a} : {h} {sim._home.team}"

    # ---- 타석
    def on_pa(self, sim, k, sb, sd, ds, e):
        sim._half_runs_now = e["runs"]
        b, p, ocn = e["b"], e["p"], (SS.ALL[e["oc"]] if e["oc"] < len(SS.ALL) else "IBB")
        inn = e["gx"][0] if e["gx"] else sim._gc["n"] // 2 + 1
        res = OC_NAME.get(ocn, ocn)
        if ocn == "GO":
            if e["dout"] >= 2:
                res = "병살타" if e["dout"] == 2 else "삼중살"
            elif b in e["occ1"]:
                res = "땅볼 — 타자 출루(앞 주자 아웃)" if e["dout"] >= 1 else "땅볼 — 모두 살음"
            elif e["r"]:
                res = "땅볼 아웃(그사이 득점)"
        elif ocn == "FO":
            if e["r"] and e["dout"] == 1:
                res = "희생플라이"
            elif e["dout"] >= 2:
                res = "외야 뜬공 — 주자도 아웃"
        if e["forced"]:
            res = "희생번트 시도 — " + ("성공" if e["dout"] == 1 and b not in e["occ1"] else "결과 " + state_txt(e["s1"]))
        moves = []
        b0 = [(e["occ0"][i], i) for i in (2, 1, 0) if e["occ0"][i] is not None]
        for c, i in b0 + [(b, -1)]:
            if c in e["scored"]:
                moves.append(f"{self.nm(c)} 득점")
            elif c in e["occ1"]:
                j = e["occ1"].index(c)
                if j != i and not (c == b and ocn in ("BB", "HBP", "IBB", "1Bi", "1B") and j == 0) and not (c == b and ocn == "2B" and j == 1) \
                        and not (c == b and ocn == "3B" and j == 2):
                    moves.append(f"{self.nm(c)} {BASE[j]}")
            elif c != b and e["s1"] != OVER:
                moves.append(f"{self.nm(c)} 아웃")
            elif c != b and e["s1"] == OVER and e["dout"] >= 2 and ocn in ("GO", "FO", "FOi"):
                moves.append(f"{self.nm(c)} 아웃")
        slot = e["pos"] + 1
        summ = (f"{half_txt(inn, k)} {state_txt(e['s0'])} | {slot}번 {self.nm(b)}({self.hand_b(sim, b)}) vs {self.nm(p)}({self.hand_p(sim, p)}) → {res}"
                + (" · " + ", ".join(moves) if moves else "") + f" → {state_txt(e['s1'])} [{self._score(sim, k, e['runs'])}]")
        if e["walk"]:
            summ += " — 끝내기!"
        path = e["path"]
        pitches = [f"{i + 1}구 {PITCH_NAME[c]}" for i, c in enumerate(path)] if path else ([] if ocn != "IBB" else ["(자동 고의4구 — 공 없음)"])
        if not path and ocn != "IBB":
            pitches = [f"(공 {e['npc']}개 — 공 하나씩 기록 없음)"]
        self.show.pa(summ, pitches)
        # 기록
        rec = self.box_b.setdefault(b, {"팀": sb.team, "타석": 0, "타수": 0, "안타": 0, "2루타": 0, "3루타": 0, "홈런": 0, "볼넷·사구": 0, "삼진": 0, "득점": 0, "타점(엔진)": 0})
        rec["타석"] += 1
        if ocn not in ("BB", "HBP", "IBB") and not (ocn == "FO" and e["r"] and e["dout"] == 1) and not e["forced"]:
            rec["타수"] += 1
        rec["안타"] += ocn in HIT
        rec["2루타"] += ocn == "2B"; rec["3루타"] += ocn == "3B"; rec["홈런"] += ocn in ("HR", "4B")
        rec["볼넷·사구"] += ocn in ("BB", "HBP", "IBB"); rec["삼진"] += ocn in ("K", "K1B")
        rec["타점(엔진)"] += e["r"]
        for c in e["scored"]:
            self.box_b.setdefault(c, {"팀": sb.team, "타석": 0, "타수": 0, "안타": 0, "2루타": 0, "3루타": 0, "홈런": 0, "볼넷·사구": 0, "삼진": 0, "득점": 0, "타점(엔진)": 0})["득점"] += 1
        pr = self.box_p.setdefault(p, {"팀": sd.team, "아웃": 0, "타자": 0, "투구": 0, "피안타": 0, "피홈런": 0, "볼넷·사구": 0, "삼진": 0, "실점(던지는 동안)": 0})
        pr["아웃"] += e["dout"]; pr["타자"] += 1; pr["투구"] += e["npc"]; pr["피안타"] += ocn in HIT; pr["피홈런"] += ocn in ("HR", "4B")
        pr["볼넷·사구"] += ocn in ("BB", "HBP", "IBB"); pr["삼진"] += ocn in ("K", "K1B"); pr["실점(던지는 동안)"] += e["r"]

    def on_steal(self, sim, k, sb, s0, occ0, s1, occ1, sr, runs, gx, walk=False):
        inn = gx[0] if gx else sim._gc["n"] // 2 + 1
        out = []
        for i in (2, 1, 0):
            c = occ0[i]
            if c is None:
                continue
            if c in occ1:
                j = occ1.index(c)
                if j > i:
                    out.append(f"{self.nm(c)} {BASE[j]} 도루 성공")
            elif s1 == OVER or (s1 // 8) > (s0 // 8):
                out.append(f"{self.nm(c)} 도루 실패(아웃)")
            else:
                out.append(f"{self.nm(c)} 홈 득점")
        if sr:
            out.append(f"{sr}점")
            for i in (2,):
                c = occ0[i]
                if c is not None:
                    self.box_b.setdefault(c, {"팀": sb.team, "타석": 0, "타수": 0, "안타": 0, "2루타": 0, "3루타": 0, "홈런": 0, "볼넷·사구": 0, "삼진": 0, "득점": 0, "타점(엔진)": 0})["득점"] += 1
        self.show.line(f"   {half_txt(inn, k)} 도루 — {', '.join(out) or '주자 움직임'} → {state_txt(s1)}" + (" — 끝내기!" if walk else ""), color="#a50")

    def on_change(self, sim, sd, p_old, p_new, end):
        if end and self._over_now(sim, sd):
            return
        self.show.line(f"   ▶ {sd.team} 투수 교체 {self.nm(p_old)} → {self.nm(p_new)}({self.hand_p(sim, p_new)})" + (" (다음 이닝부터)" if end else ""), color="#06c")

    def on_pinch_run(self, sim, sb, b, occ, auto=False, new=None):
        new = new if new is not None else next((c for c in occ if c is not None and sim._alias.get(c) == b), None)
        self.show.line(f"   ▶ {sb.team} 대주자 {self.nm(b)} → {self.nm(new)}", color="#06c")

    # ---- 교체 — 고르기
    def _choose(self, title, cands, info, engine_pick=None, probs=None, allow_keep=True, keep_label="그대로", pick_label="엔진대로"):
        """번호 고르기. 엔터 = engine_pick(없으면 그대로). 'n' = 그대로. 반환 코드 또는 None(그대로)."""
        lines = [title]
        for i, c in enumerate(cands):
            mark = f" ← {pick_label[:2]}" if c == engine_pick else ""
            pr = f" · 엔진이 고를 확률 {100 * probs[i]:.0f}%" if probs is not None else ""
            lines.append(f"  {i + 1}. {self.nm(c)} — {info.get(c, '기록 없음')}{pr}{mark}")
        lines.append(f"  엔터 = {(pick_label + '(' + self.nm(engine_pick) + ')') if engine_pick is not None else keep_label}"
                     + (f" · n = {keep_label}" if (allow_keep and engine_pick is not None) else ""))
        self.show.line("\n".join(lines), color="#1a5")
        while True:
            a = str(self.ask("번호 입력: ") or "").strip()
            if a == "":
                return engine_pick
            if a.lower() in ("n", "0") and allow_keep:
                return None
            if a.isdigit() and 1 <= int(a) <= len(cands):
                return cands[int(a) - 1]
            self.show.line("  다시 입력해 주세요(번호 · 엔터 · n)")

    @staticmethod
    def _sort(cands, probs):
        if probs is None:
            return cands, probs
        o = np.argsort(-np.asarray(probs), kind="stable")
        return [cands[i] for i in o], np.asarray(probs)[o]

    def _pen_cands(self, sim, sd, used):
        return [p for p in sd.pen if p not in used]

    def _pen_probs(self, sim, sd, used, cands):
        """엔진(`PickSim._next_pitcher`)이 지금 각 후보를 고를 확률 — 같은 식, 난수만 안 씀. 못 구하면 None."""
        try:
            import _4_pen_pick as PP
            inf = sim.pinfo.get(sd.team)
            if sim.M is None or not inf:
                return None
            cand = [p for p in cands if p in inf]
            if len(cand) != len(cands):
                return None
            lu = list(sim._sb.lineup); i = sim._sp["pos"]
            nl = PP.nL3([lu[(i + j) % 9] for j in range(3)], sim.hb)
            fld = "home" if sim._k == "away" else "away"
            inn = sim._inn + (1 if sim._ie else 0)
            lead = sim._sc[fld] - (sim._sc[sim._k] + sim._hr)
            cl = PP.cls7(inn, lead) if sim.M.situ == "역할7" else int(inn >= 7 and 0 <= lead <= 3)
            F = np.array([PP.feats(inf[p], sim.hp.get(p, "R"), bool(sim._ie), nl, cl, sim.M.situ) for p in cand])
            u = np.array([x @ sim.M.beta for x in F])
            w = np.exp(u - u.max())
            t3 = inf.get("_3") if (sim.X is not None and sim.X.get("pen3")) else None
            if t3 is not None and t3[0]:
                w = w * np.array([0.0 if inf[p][2] == 4 else 1.0 for p in cand]) if any(inf[p][2] != 4 for p in cand) else w
            elif t3 is not None:
                w = w * np.array([t3[1] if inf[p][2] == 4 else 1.0 for p in cand])
            return w / w.sum()
        except Exception:
            return None

    def _log(self, sim, what, mine, alt, snap_mine, snap_alt, team, k):
        inn = sim._gc["n"] // 2 + 1 if snap_mine is None else None
        self.decisions.append({"순간": what, "팀": team, "내 선택": mine, f"{self.alt_name} 선택": alt, "snap_mine": snap_mine, "snap_alt": snap_alt})

    def on_pull(self, sim, k, sb, sd, ds, nxt, end, gx, runs, snapf):
        """엔진이 투수를 바꾸려 할 때 — 맡은 팀이면 물음."""
        if not self.controls(sd.team):
            return nxt
        if end and self._game_over_after(sim, k, runs):
            return nxt
        inn = gx[0] if gx else 0
        cands = self._pen_cands(sim, sd, ds["used"])
        if not cands:
            return nxt
        probs = self._pen_probs(sim, sd, ds["used"], cands)
        cands, probs = self._sort(cands, probs)
        old = ds["p"]
        title = (f"[{sd.team} 투수 교체?] {half_txt(inn, k)}{' 이닝 끝' if end else ''} · {sb.team} {(gx[1] if gx else 0) + runs:+d} · {self.nm(old)} {ds['pc']}구 · "
                 f"이 경기 {ds['gr']}실점 — 엔진은 {self.nm(nxt) if nxt else '바꿀 투수 없음'}(으)로 바꾸려 함")
        pick = self._choose(title, cands, self.pinfo, engine_pick=nxt, probs=probs, keep_label=f"{self.nm(old)} 계속")
        if pick != nxt:
            s_alt = snapf()
            s_alt["D"][k].update(p=nxt, role="구원", pc=0, gr=0, bf=0) if nxt is not None else None
            if nxt is not None:
                s_alt["D"][k]["used"].add(nxt)
            s_me = snapf()
            if pick is not None:
                s_me["D"][k].update(p=pick, role="구원", pc=0, gr=0, bf=0); s_me["D"][k]["used"].add(pick)
            self._log(sim, f"{half_txt(inn, k)} {sd.team} 투수 교체 — {self.nm(old)}", self.nm(pick) if pick else f"{self.nm(old)} 계속", self.nm(nxt), s_me, s_alt, sd.team, k)
        return pick

    def _over_now(self, sim, sd):
        """이닝 끝 교체가 경기 끝 뒤인가(반 이닝 하나가 막 끝남 — 수비 팀 sd)."""
        k = "home" if sd is sim._away else "away"
        return self._game_over_after(sim, k, sim._half_runs_now)

    def _game_over_after(self, sim, k, runs):
        """반 이닝이 끝난 뒤 경기가 끝나는가(끝난 경기에서 교체를 묻지 않게)."""
        inn = (sim._gc["n"] - 1) // 2 + 1
        sc = dict(sim._gc["sc"]); sc[k] += runs
        if k == "away":
            return inn >= 9 and sc["home"] > sc["away"]
        return inn >= 9 and sc["home"] != sc["away"] or inn >= sim.max_inn

    def before_pa(self, sim, k, sb, sd, ds, sp, s, occ, runs, ir, resp, gx):
        inn = gx[0] if gx else 0
        lead = (gx[1] if gx else 0) + runs                    # 공격 팀 리드
        if self.controls(sd.team):                             # 수비 — 투수 교체(교체 타이밍: 6회부터 이닝 처음 · 선발 95구 이상 · 이번 이닝 2실점 이상)
            key = None
            if inn >= 6 and s == 0 and runs == 0 and ds["bf"] > 0 and ("이닝", inn, k) not in self._asked:
                key = ("이닝", inn, k)
            elif ds.get("role") == "선발" and ds["pc"] >= 95 and ("구수", ds["p"], inn) not in self._asked:
                key = ("구수", ds["p"], inn)
            elif ir >= 2 and ("실점", ds["p"], inn, ir) not in self._asked:
                key = ("실점", ds["p"], inn, ir)
            if key is not None:
                self._asked.add(key)
                cands = self._pen_cands(sim, sd, ds["used"])
                if cands:
                    sim._ie = 0
                    probs = self._pen_probs(sim, sd, ds["used"], cands)
                    cands, probs = self._sort(cands, probs)
                    old = ds["p"]
                    title = (f"[{sd.team} 투수 교체?] {half_txt(inn, k)} {state_txt(s)} · {sb.team} {lead:+d} · {self.nm(old)} {ds['pc']}구 · "
                             f"이 경기 {ds['gr']}실점 · 이번 이닝 {ir}실점")
                    pick = self._choose(title, cands, self.pinfo, probs=probs, keep_label=f"{self.nm(old)} 계속")
                    if pick is not None:
                        s_alt = sim.snap(k, s, occ, runs, ir, resp)
                        ds.update(p=pick, role="구원", pc=0, gr=0, bf=0); ds["used"].add(pick)
                        s_me = sim.snap(k, s, occ, runs, ir, resp)
                        self.on_change(sim, sd, old, pick, False)
                        self._log(sim, f"{half_txt(inn, k)} {state_txt(s)} {sd.team} 투수 — {self.nm(old)}", self.nm(pick), f"{self.nm(old)} 계속", s_me, s_alt, sd.team, k)
        if self.controls(sb.team):                             # 공격 — 대타(교체 타이밍: 7회부터 3점 차 이내 · 득점권 주자 또는 좌우 불리)
            pos = sp["pos"]; b = sb.lineup[pos]; p = ds["p"]
            bh, ph = sim.hb.get(b, "R"), sim.hp.get(p, "R")
            scoring = bool(s != OVER and (_bits(s)[1] or _bits(s)[2]))
            if inn >= 7 and abs(lead) <= 3 and (scoring or (bh != "S" and bh == ph)) and ("대타", inn, k, pos) not in self._asked:
                self._asked.add(("대타", inn, k, pos))
                gone = getattr(sim, "_prout", {}).get(k, set())
                cands = [c for c in self.bench.get(sb.team, []) if c not in sb.lineup and c not in gone and c in sim.V["bat"]]
                if cands:
                    title = (f"[{sb.team} 대타?] {half_txt(inn, k)} {state_txt(s)} · {sb.team} {lead:+d} · {pos + 1}번 {self.nm(b)}({self.hand_b(sim, b)}) — "
                             f"{self.binfo.get(b, '')} · 투수 {self.nm(p)}({self.hand_p(sim, p)})")
                    info = {c: f"{self.hand_b(sim, c)}타 · {self.binfo.get(c, '기록 없음')}" for c in cands}
                    pick = self._choose(title, cands, info, keep_label=f"{self.nm(b)} 그대로")
                    if pick is not None:
                        s_alt = sim.snap(k, s, occ, runs, ir, resp)
                        sb.lineup[pos] = pick
                        if getattr(sim, "_prout", None) is not None:
                            sim._prout[k].add(b)
                        s_me = sim.snap(k, s, occ, runs, ir, resp)
                        self.show.line(f"   ▶ {sb.team} 대타 {self.nm(b)} → {self.nm(pick)}({self.hand_b(sim, pick)})", color="#06c")
                        self._log(sim, f"{half_txt(inn, k)} {state_txt(s)} {sb.team} {pos + 1}번 대타", self.nm(pick), f"{self.nm(b)} 그대로", s_me, s_alt, sb.team, k)

    def pinch_run(self, sim, pr, sb, k, occ, b, pos, inn, lead, outs, snapf):
        """맡은 팀 — 방금 나간 타자를 대주자로 바꿀지(교체 타이밍: 6회부터 3점 차 이내 · 발 묶음 4 이하 또는 엔진이 바꿀 확률 15 % 이상)."""
        if inn < 6 or abs(lead) > 3 or b not in occ:
            return False
        g = pr["G"].get(b, 0)
        gc = g if g <= 5 else 6 if g <= 7 else 7
        dc = 0 if lead <= -4 else 1 if lead == -3 else 2 if lead == -2 else 3 if lead == -1 else 4 if lead == 0 else 5 if lead <= 2 else 6
        pe = float(pr["tab"][gc, min(inn, 10) - 6, dc] * pr["outs"][min(outs, 2)])
        if not (g <= 4 or pe >= 0.15):
            return False
        lu, gone = sb.lineup, sim._prout[k]
        cands = [c for c in (self.bench.get(sb.team) or pr["roster"].get(sb.team, ())) if c not in lu and c not in gone]
        if not cands:
            return False
        cands = sorted(cands, key=lambda c: -pr["G"].get(c, 0))
        base = BASE[occ.index(b)]
        title = f"[{sb.team} 대주자?] {inn}회 {base} 주자 {self.nm(b)}(발 묶음 {g}) · {sb.team} {lead:+d} · {outs}아웃 — 엔진이 바꿀 확률 {100 * pe:.0f}%"
        info = {c: f"발 묶음 {pr['G'].get(c, '?')} · {self.binfo.get(c, '기록 없음')}" for c in cands}
        pick = self._choose(title, cands, info, keep_label=f"{self.nm(b)} 그대로")
        if pick is None:
            return False
        s_alt = snapf()
        occ[occ.index(b)] = pick
        lu[pos] = pick
        gone.add(b)
        sim._prin.add(pick)
        sim._alias[pick] = b
        sim._cnt(b, "대주자", True)
        s_me = snapf()
        self.on_pinch_run(sim, sb, b, occ, new=pick)
        self._log(sim, f"{inn}회 {sb.team} {base} 대주자", self.nm(pick), f"{self.nm(b)} 그대로", s_me, s_alt, sb.team, k)
        return True

    # ---- 끝
    def on_end(self, sim, score, R, inn):
        a, h = sim._away.team, sim._home.team
        n = max(inn, 9)
        cols = [str(i + 1) for i in range(n)]
        played = getattr(sim, "_played", None) or set()
        line = pd.DataFrame([[(R[k][i] if (i + 1 < inn or (i + 1, k) in played or not played) else ("X" if k == "home" else R[k][i])) for i in range(n)]
                             + [score[k]] for k in ("away", "home")], index=[a, h], columns=cols + ["R"])
        self.show.line(f"\n{'═' * 60}\n경기 끝 — {a} {score['away']} : {score['home']} {h}" + (" (무승부)" if score["away"] == score["home"] else ""), bold=True)
        self.show.table(line)
        B = pd.DataFrame([{"선수": self.nm(c), **v} for c, v in self.box_b.items()])
        Pt = pd.DataFrame([{"선수": self.nm(c), "이닝": f"{v['아웃'] // 3}.{v['아웃'] % 3}", **{kk: vv for kk, vv in v.items() if kk != "아웃"}} for c, v in self.box_p.items()])
        for t in (a, h):
            if len(B):
                self.show.table(B[B.팀 == t].drop(columns="팀").reset_index(drop=True), f"{t} 타자")
            if len(Pt):
                self.show.table(Pt[Pt.팀 == t].drop(columns="팀").reset_index(drop=True), f"{t} 투수")


# ============================================================ 5. 그 순간부터 여러 번(교체 효과)
def from_state(cls_maker, away, home, snap, n, seed, team):
    """snap(그 순간) 부터 엔진만으로 n판 — team 의 승 · 무 · 패 %, 평균 득점 · 실점."""
    sim = cls_maker(seed)
    w = d = 0
    rf = ra = 0.0
    k = "away" if away.team == team else "home"
    o = "home" if k == "away" else "away"
    for _ in range(n):
        sc = sim.game(away, home, "bullpen", start=snap)[0]
        rf += sc[k]; ra += sc[o]
        w += sc[k] > sc[o]; d += sc[k] == sc[o]
    return {"승 %": 100 * w / n, "무 %": 100 * d / n, "패 %": 100 * (n - w - d) / n, "득점": rf / n, "실점": ra / n}


def decision_table(booth, cls_maker, away, home, n, seed=12345):
    """교체마다 그 순간부터 n판 — 내 선택 vs 다른 선택(엔진 · 실제). 같은 seed(난수 흐름을 맞춰 차이만 보이게)."""
    rows = []
    for i, d in enumerate(booth.decisions):
        a = from_state(cls_maker, away, home, d["snap_mine"], n, seed + i, d["팀"])
        b = from_state(cls_maker, away, home, d["snap_alt"], n, seed + i, d["팀"])
        alt = [k for k in d if k.endswith(" 선택") and k != "내 선택"][0]
        rows.append({"순간": d["순간"], "팀": d["팀"], "내 선택": d["내 선택"], alt: d[alt],
                     "내 선택 승 %": round(a["승 %"], 1), f"{alt[:-3]} 승 %": round(b["승 %"], 1), "차이 %p": round(a["승 %"] - b["승 %"], 1),
                     "내 선택 득실": f"{a['득점']:.2f} : {a['실점']:.2f}", f"{alt[:-3]} 득실": f"{b['득점']:.2f} : {b['실점']:.2f}"})
    return pd.DataFrame(rows)


# ============================================================ 6. ③ 실제 경기
def actual_rows(raw_game, pa_game):
    """실제 경기 한 개 — 타석마다 실제 글(타자 소개 · 공 · 결과 · 주자) + 주자 코드(`_3_baserun_actual.attach_runners`) + 엔진 타석표 줄."""
    import _3_baserun_actual as B
    r = raw_game.sort_values(["pa_no", "pitch_no_in_pa"])
    t = B.attach_runners(B.build_pa_table(r))
    t = t[["pa_no", "runner_1b_code", "runner_2b_code", "runner_3b_code", "pinch"]]
    x = pa_game.sort_values("pa_no").merge(t, on="pa_no", how="left")
    g = r.groupby("pa_no", sort=False)
    txt = {}
    for pa_no, gg in g:
        pit = []
        for _, z in gg.iterrows():
            pt = z.get("pitch_text")
            if isinstance(pt, str) and pt:
                ty = z.get("pitch_type"); sp = z.get("speed_kmh")
                extra = " · ".join(v for v in ((ty if isinstance(ty, str) else ""), (f"{int(sp)}km" if pd.notna(sp) else "")) if v)
                pit.append(pt + (f" ({extra})" if extra else ""))
        last = gg.iloc[-1]
        def _j(col):
            v = [str(a) for a in gg[col].dropna().tolist() if str(a) and str(a) != "nan"] if col in gg else []
            return " / ".join(dict.fromkeys(v))
        txt[pa_no] = {"공": pit, "결과": last.get("pa_result") if isinstance(last.get("pa_result"), str) else "", "주자": _j("runner_moves"),
                      "주자2": _j("runner_events"), "교체": _j("subs"), "기타": _j("other_events"),
                      "점수": (int(last.get("away_score") or 0), int(last.get("home_score") or 0)), "첫점수": (int(gg.iloc[0].get("away_score") or 0), int(gg.iloc[0].get("home_score") or 0))}
    return x, txt




class Replay:
    """③ 실제 경기 따라가기 — x · txt = `actual_rows`, away · home = 실제 선발 라인업 · 선발 투수 Side(엔진 불펜 후보 · 재료 포함),
    booth = 중계(맡은 팀), maker(seed) = 엔진 시뮬(`WatchSim`). 사용자가 실제와 다르게 고르면 그 순간 상태로 엔진을 이어 굴림(엔진 쪽 교체도 계속 물음)."""

    def __init__(self, SEA, x, txt, away, home, booth, maker, seed=0, pr=None, row=None):
        self.SEA, self.x, self.txt, self.away, self.home = SEA, x.reset_index(drop=True), txt, away, home
        self.b, self.maker, self.seed, self.pr, self.row = booth, maker, seed, pr, row
        self.nm = booth.nm
        self.code_of = {}
        for c, n in SEA.names.items():
            self.code_of.setdefault(n, []).append(c)

    def _find(self, name, team_codes):
        cs = [c for c in self.code_of.get(name, []) if c in team_codes]
        return cs[0] if len(cs) == 1 else (self.code_of.get(name, [None])[0] if len(self.code_of.get(name, [])) == 1 else None)

    # ---- 그 순간 상태 → 엔진 start
    def _snap(self, i, lu, last_p, pst, occ, prout, prin):
        x, row = self.x, self.x.iloc[i]
        k = "home" if row.half == "B" else "away"
        inn = int(row.inning)
        before = x.iloc[:i]
        mx = self.SEA.cfg["MAX_INN"]
        R = {"away": [0] * mx, "home": [0] * mx}
        for (hh, ii), g in before.groupby(["half", "inning"]):
            if int(ii) <= mx:
                R["home" if hh == "B" else "away"][int(ii) - 1] = int(g.runs.fillna(0).sum())
        cur = before[(before.inning == row.inning) & (before.half == row.half)]
        runs_half = int(cur.runs.fillna(0).sum())
        R[k][inn - 1] = 0
        score = {kk: int(sum(v)) for kk, v in R.items()}
        pos = {}
        for kk in ("away", "home"):
            if kk == k:
                pos[kk] = {"pos": int(row.bat_order) - 1}
            else:
                bb = before[before.half == ("B" if kk == "home" else "T")]
                pos[kk] = {"pos": (int(bb.bat_order.iloc[-1]) % 9) if len(bb) else 0}
        D = {}
        for kk, fld in (("away", self.home), ("home", self.away)):
            p = last_p.get(fld.team, fld.starter)
            st = pst.get(p, {"pc": 0, "gr": 0, "bf": 0})
            used = set(c for c, t in pst.items() if t["team"] == fld.team) | {p, fld.starter}
            D[kk] = {"p": p, "role": "선발" if p == fld.starter else "구원", "pc": st["pc"], "gr": st["gr"], "used": used, "bf": st["bf"]}
        resp = {}
        for c in occ:
            if c is None:
                continue
            rr = cur[cur.batter_code == c]
            resp[c] = int(rr.pitcher_code.iloc[-1]) if len(rr) else D[k]["p"]
        half = {"s": int(row.s0), "occ": list(occ), "runs": runs_half, "ir": runs_half, "resp": resp}
        return {"n_half": (inn - 1) * 2 + (1 if k == "home" else 0), "score": score, "R": R, "D": D, "pos": pos, "half": half,
                "lineup": {"away": list(lu["away"]), "home": list(lu["home"])}, "prout": {kk: set(v) for kk, v in prout.items()}, "prin": set(prin)}

    def _diverge(self, snap_me, snap_alt, what, mine, alt, team, k):
        b = self.b
        b.decisions.append({"순간": what, "팀": team, "내 선택": mine, "실제 선택": alt, "snap_mine": snap_me, "snap_alt": snap_alt})
        b.show.line(f"\n★ 여기서부터 엔진 시뮬 — 실제({alt}) 대신 {mine}. 점수 · 주자 · 투구 수는 실제 그대로 이어감", bold=True, color="#c30")
        b.alt_name = "엔진"
        sim = self.maker(self.seed)
        sim.ctl = b
        self.sim = sim
        return sim.game(self.away, self.home, "bullpen", start=snap_me)

    def run(self):
        b, x, txt = self.b, self.x, self.txt
        away, home = self.away, self.home
        hb, hp = self.SEA.hb, self.SEA.hp
        hand_b = lambda c: {"L": "좌", "R": "우", "S": "양"}.get(hb.get(c, "R"), "우")
        hand_p = lambda c: {"L": "좌", "R": "우"}.get(hp.get(c, "R"), "우")
        lu = {"away": list(away.lineup), "home": list(home.lineup)}
        seen = {"away": set(lu["away"]), "home": set(lu["home"])}
        prout, prin = {"away": set(), "home": set()}, set()
        last_p, pst = {}, {}
        pend = []
        prev = None
        pr = self.pr
        b.alt_name = "실제"
        sc = {"away": 0, "home": 0}                            # 점수(타석표 득점으로 — 원본 점수 칸은 공 던지기 전 값)
        for i, row in enumerate(x.itertuples(index=False)):
            k = "home" if row.half == "B" else "away"
            inn = int(row.inning)
            bt, ft = (home, away) if k == "home" else (away, home)
            t = txt.get(row.pa_no, {})
            a0, h0 = sc["away"], sc["home"]
            lead = (h0 - a0) if k == "home" else (a0 - h0)
            s0 = int(row.s0)
            if (inn, k) != prev:
                prev = (inn, k)
                p_show = last_p.get(ft.team, ft.starter)
                b.show.line(f"\n── {half_txt(inn, k)} {bt.team} 공격 · 실제 · {away.team} {a0} : {h0} {home.team}", bold=True)
            # 대주자(실제) — 그 타석 전
            occ = [None, None, None]
            for j, col in enumerate(("runner_1b_code", "runner_2b_code", "runner_3b_code")):
                if s0 != OVER and _bits(s0)[j]:
                    c = getattr(row, col, None)
                    occ[j] = int(c) if c is not None and pd.notna(c) else None
            pairs = pend + list(row.pinch if isinstance(row.pinch, list) else [])
            pend = []
            team_codes = set(lu[k]) | set(b.bench.get(bt.team, [])) | {c for c in occ if c}
            for an, bn in pairs:
                ac = self._find(an, team_codes)
                if an == row.batter_name:
                    pend.append((an, bn)); continue
                bc = self._find(bn, set(b.bench.get(bt.team, [])) | {c for c in occ if c})
                if ac is None or bc is None or ac not in lu[k]:
                    continue
                if b.controls(bt.team):
                    base = BASE[occ.index(bc)] if bc in occ else "루"
                    cands = [c for c in b.bench.get(bt.team, []) if c not in lu[k] and c not in prout[k] and c != ac]
                    info = {c: f"발 묶음 {(pr or {}).get('G', {}).get(c, '?')} · {b.binfo.get(c, '기록 없음')}" for c in cands}
                    pick = b._choose(f"[{bt.team} 대주자] {half_txt(inn, k)} {base} 주자 {self.nm(ac)} — 실제는 {self.nm(bc)}", cands, info,
                                     engine_pick=bc, keep_label=f"{self.nm(ac)} 그대로", pick_label="실제대로")
                    if pick != bc:
                        occ_me = [c if c != bc else (pick if pick is not None else ac) for c in occ]
                        occ_alt = list(occ)
                        lu_alt = {kk: list(v) for kk, v in lu.items()}; lu_alt[k][lu[k].index(ac)] = bc
                        lu_me = {kk: list(v) for kk, v in lu.items()}
                        po_alt = {kk: set(v) for kk, v in prout.items()}; po_alt[k].add(ac)
                        po_me = {kk: set(v) for kk, v in prout.items()}
                        if pick is not None:
                            lu_me[k][lu[k].index(ac)] = pick; po_me[k].add(ac)
                        s_me = self._snap(i, lu_me, last_p, pst, occ_me, po_me, prin | ({pick} if pick else set()))
                        s_alt = self._snap(i, lu_alt, last_p, pst, occ_alt, po_alt, prin | {bc})
                        return self._diverge(s_me, s_alt, f"{half_txt(inn, k)} {bt.team} 대주자", self.nm(pick) if pick else f"{self.nm(ac)} 그대로", self.nm(bc), bt.team, k)
                lu[k][lu[k].index(ac)] = bc
                prout[k].add(ac); prin.add(bc); seen[k].add(bc)
                b.show.line(f"   ▶ (실제) {bt.team} 대주자 {self.nm(ac)} → {self.nm(bc)}", color="#06c")
            # 투수(실제 교체 · 교체 타이밍)
            p_now, p_prev = int(row.pitcher_code), last_p.get(ft.team, ft.starter)
            st_prev = pst.get(p_prev, {"pc": 0, "gr": 0, "bf": 0, "team": ft.team})
            ir = int(x.iloc[:i][(x.iloc[:i].inning == row.inning) & (x.iloc[:i].half == row.half)].runs.fillna(0).sum())
            if b.controls(ft.team):
                changed = p_now != p_prev
                key = None
                if not changed:
                    if inn >= 6 and s0 == 0 and st_prev["bf"] > 0 and ("이닝", inn, k) not in b._asked:
                        key = ("이닝", inn, k)
                    elif p_prev == ft.starter and st_prev["pc"] >= 95 and ("구수", p_prev, inn) not in b._asked:
                        key = ("구수", p_prev, inn)
                    elif ir >= 2 and ("실점", p_prev, inn, ir) not in b._asked:
                        key = ("실점", p_prev, inn, ir)
                if changed or key:
                    if key:
                        b._asked.add(key)
                    used = set(c for c, v in pst.items() if v["team"] == ft.team) | {ft.starter, p_prev}
                    cands = [p for p in ft.pen if p not in used]
                    if changed and p_now not in cands:
                        cands = [p_now] + cands
                    title = (f"[{ft.team} 투수] {half_txt(inn, k)} {state_txt(s0)} · {bt.team} {lead:+d} · {self.nm(p_prev)} {st_prev['pc']}구 · "
                             f"이 경기 {st_prev['gr']}실점 — 실제는 " + (f"{self.nm(p_now)}(으)로 교체" if changed else f"{self.nm(p_prev)} 계속"))
                    pick = b._choose(title, cands, b.pinfo, engine_pick=(p_now if changed else None), keep_label=f"{self.nm(p_prev)} 계속", pick_label="실제대로")
                    act = p_now if changed else None
                    if pick != act:
                        occ_ = list(occ)
                        lp_me = dict(last_p); lp_alt = dict(last_p)
                        ps_me = {c: dict(v) for c, v in pst.items()}; ps_alt = {c: dict(v) for c, v in pst.items()}
                        if pick is not None:
                            lp_me[ft.team] = pick; ps_me.setdefault(pick, {"pc": 0, "gr": 0, "bf": 0, "team": ft.team})
                        else:
                            lp_me[ft.team] = p_prev
                        if act is not None:
                            lp_alt[ft.team] = act; ps_alt.setdefault(act, {"pc": 0, "gr": 0, "bf": 0, "team": ft.team})
                        s_me = self._snap(i, lu, lp_me, ps_me, occ_, prout, prin)
                        s_alt = self._snap(i, lu, lp_alt, ps_alt, occ_, prout, prin)
                        return self._diverge(s_me, s_alt, f"{half_txt(inn, k)} {state_txt(s0)} {ft.team} 투수 — {self.nm(p_prev)}",
                                             self.nm(pick) if pick else f"{self.nm(p_prev)} 계속", self.nm(act) if act else f"{self.nm(p_prev)} 계속", ft.team, k)
            if p_now != p_prev:
                b.show.line(f"   ▶ (실제) {ft.team} 투수 교체 {self.nm(p_prev)} → {self.nm(p_now)}({hand_p(p_now)})", color="#06c")
            # 대타(실제 · 교체 타이밍)
            slot = int(row.bat_order) - 1
            b_prev, b_now = lu[k][slot], int(row.batter_code)
            if b.controls(bt.team):
                ph = b_now != b_prev
                scoring = bool(s0 != OVER and (_bits(s0)[1] or _bits(s0)[2]))
                bh, ph_ = hb.get(b_prev, "R"), hp.get(p_now, "R")
                timing = inn >= 7 and abs(lead) <= 3 and (scoring or (bh != "S" and bh == ph_)) and ("대타", inn, k, slot) not in b._asked
                if ph or timing:
                    b._asked.add(("대타", inn, k, slot))
                    cands = [c for c in b.bench.get(bt.team, []) if c not in lu[k] and c not in prout[k] and c != b_prev]
                    if ph and b_now not in cands:
                        cands = [b_now] + cands
                    info = {c: f"{hand_b(c)}타 · {b.binfo.get(c, '기록 없음')}" for c in cands}
                    title = (f"[{bt.team} 대타] {half_txt(inn, k)} {state_txt(s0)} · {bt.team} {lead:+d} · {slot + 1}번 {self.nm(b_prev)}({hand_b(b_prev)}) — "
                             f"{b.binfo.get(b_prev, '')} · 투수 {self.nm(p_now)}({hand_p(p_now)}) — 실제는 " + (f"대타 {self.nm(b_now)}" if ph else "그대로"))
                    pick = b._choose(title, cands, info, engine_pick=(b_now if ph else None), keep_label=f"{self.nm(b_prev)} 그대로", pick_label="실제대로")
                    act = b_now if ph else None
                    if pick != act:
                        lp = dict(last_p); lp[ft.team] = p_now
                        ps = {c: dict(v) for c, v in pst.items()}; ps.setdefault(p_now, {"pc": 0, "gr": 0, "bf": 0, "team": ft.team})
                        lu_me = {kk: list(v) for kk, v in lu.items()}; lu_alt = {kk: list(v) for kk, v in lu.items()}
                        po_me = {kk: set(v) for kk, v in prout.items()}; po_alt = {kk: set(v) for kk, v in prout.items()}
                        if pick is not None:
                            lu_me[k][slot] = pick; po_me[k].add(b_prev)
                        if act is not None:
                            lu_alt[k][slot] = act; po_alt[k].add(b_prev)
                        s_me = self._snap(i, lu_me, lp, ps, occ, po_me, prin)
                        s_alt = self._snap(i, lu_alt, lp, ps, occ, po_alt, prin)
                        return self._diverge(s_me, s_alt, f"{half_txt(inn, k)} {state_txt(s0)} {bt.team} {slot + 1}번 대타",
                                             self.nm(pick) if pick else f"{self.nm(b_prev)} 그대로", self.nm(act) if act else f"{self.nm(b_prev)} 그대로", bt.team, k)
            if b_now != b_prev:
                b.show.line(f"   ▶ (실제) {bt.team} {slot + 1}번 {'대타' if b_prev in seen[k] else ''} {self.nm(b_prev)} → {self.nm(b_now)}", color="#06c")
                prout[k].add(b_prev)
            lu[k][slot] = b_now
            seen[k].add(b_now)
            # 실제 타석
            last_p[ft.team] = p_now
            sp_ = pst.setdefault(p_now, {"pc": 0, "gr": 0, "bf": 0, "team": ft.team})
            sp_["pc"] = int(row.시작투구 + row.끝투수투구 + row.도중투구)      # 11-30 — 이 타석 뒤 그 투수의 투구 수(등판 마지막 줄 = 기록판)
            sp_["gr"] += int(row.runs or 0) if pd.notna(row.runs) else 0
            sp_["bf"] += 1
            sc[k] += int(row.runs) if pd.notna(row.runs) else 0
            a1, h1 = sc["away"], sc["home"]
            res = str(t.get("결과") or row.oc)
            mv = t.get("주자") or ""
            s1 = int(row.s1) if pd.notna(row.s1) else OVER
            summ = (f"{half_txt(inn, k)} {state_txt(s0)} | {slot + 1}번 {self.nm(b_now)}({hand_b(b_now)}) vs {self.nm(p_now)}({hand_p(p_now)}) → {res}"
                    + (f" · {mv}" if mv else "") + f" → {state_txt(s1)} [{away.team} {a1} : {h1} {home.team}]")
            pit = list(t.get("공") or [])
            for kk in ("주자2", "기타", "교체"):
                if t.get(kk):
                    pit.append(f"({t[kk]})")
            b.show.pa(summ, pit)
        r = self.row
        a, h = (int(r.final_away_score), int(r.final_home_score)) if r is not None else t.get("점수", (0, 0))
        b.show.line(f"\n{'═' * 60}\n실제 경기 끝 — {away.team} {a} : {h} {home.team} (끝까지 실제대로)", bold=True)
        return None


# ============================================================ 7. 노트북 재료 — 3번 · 7번 셀을 그대로 돌려 같은 재료로
def nb_source(path, codes, until=None, replace=(("ETA.start(", "(lambda *a, **k: None)("),)):
    """노트북의 코드 셀(코드 셀만 센 번호, 1부터) 글을 이어 붙임 — 15번이 3번 · 7번 준비 셀을 그대로 돌릴 때.
    replace = 바꿔 넣을 글(예상 시간 기록이 3 · 7번 이름으로 남지 않게 `ETA.start` 를 아무것도 안 하는 것으로). until = {번호: 이 글 앞까지만}."""
    import json
    nb = json.load(open(path, encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    out = []
    for n in codes:
        s = code[n - 1]
        if until and n in until:
            j = s.find(until[n])
            if j < 0:
                raise RuntimeError(f"{path} 코드 셀 {n} 에 '{until[n][:30]}' 가 없음 — 15번 준비 셀을 고쳐야 함")
            s = s[:j]
        for a, b in replace:
            s = s.replace(a, b)
        out.append(s)
    return "\n\n".join(out)


def game_row(SEA_ALL, date=None, away=None, home=None, game_id=None):
    """3번 경기 목록(SEA_ALL.games)에서 한 경기 — (순번, 줄). 3번 7부 seed = 순번 × 7."""
    g = SEA_ALL.games.reset_index(drop=True)
    if game_id:
        m = g[g.game_id == game_id]
    else:
        m = g[(g.game_date.astype(str) == str(date)) & ((g.away_team == away) if away else True) & ((g.home_team == home) if home else True)]
    if not len(m):
        raise ValueError(f"경기를 못 찾음: {game_id or (date, away, home)}")
    if len(m) > 1:
        raise ValueError("경기가 둘 이상(더블헤더?) — GAME_ID 로: " + ", ".join(m.game_id))
    return int(m.index[0]), m.iloc[0]


def setup_3(G, row, gi, PICK_CLS=None):
    """3번 7부(`_4_pen_pick.review_game` 의 불펜 반영 · 실제 라인업) 와 같은 재료 — G = 3번 준비 셀을 돌린 globals."""
    import _4_pen_pick as PP
    SEA = G["SEA_ALL"]; ent = G["ENT_OF"](row)
    S = SEA.state(row.game_date); RR = G["RR_OF"](row.game_date); X = G["X_OF"](row.game_date, S)
    a, na = SS.pregame_side(SEA, S, row.game_id, row.away_team, ent)
    h, nh = SS.pregame_side(SEA, S, row.game_id, row.home_team, ent)
    pinfo = {sd.team: PP.pen_side(sd, S, ent.get(sd.team, {}).get("투수", []), G["PEN_B"], SEA.season, gid=row.game_id) for sd in (a, h)}
    cls = PICK_CLS or watch_class(PP.PickSim)
    B_, M_ = G["PEN_B"], G["PEN_M"]
    maker = lambda seed: make_sim(cls, SEA, S, seed, RR, X, row.stadium, M_, pinfo)
    eng = lambda seed: PP.make_sim(SEA, S, seed, RR, X, row.stadium, M_, pinfo)
    return dict(SEA=SEA, S=S, RR=RR, X=X, ent=ent, away=a, home=h, pinfo=pinfo, seed=gi * 7, maker=maker, engine=eng, date=str(row.game_date),
                stadium=row.stadium, notes=na + nh, row=row, src="3번 7부", B=B_, M=M_)


def setup_7(G, away, home, stage="①"):
    """7번 6부 ①(예상 라인업) · 7부 ②(발표 라인업) 경기 예측(`_4_live_ind.play` — seed 0)과 같은 재료 — G = 7번 준비 셀을 돌린 globals.
    선발 · 라인업 = 7번이 남긴 예측 기록(`LOG_L` — 결과/7_예측기록_전경기_…csv 의 그 단계 줄, 6 · 7부를 돌린 뒤). 기록이 없으면 6부 가-1 과 같은 식(로테이션 ·
    직전 경기 기준 예상 라인업 — 개막 후보명단 최적 라인업은 계산하지 않음)."""
    import _4_pen_pick as PP
    import _4_live as LV
    import _4_live_ind as LVX
    import os
    SEA, S, RR, X, ENT, PA = G["SEA"], G["S_NOW"], G["RR"], G["X_NOW"], G["ENT_NOW"], G["PA"]
    SEASON, PRIOR, TODAY = G["SEASON"], G["PRIOR"], G["TODAY"]
    d0 = G["DAYS"][0][0] if G.get("DAYS") else TODAY
    notes, lus, sps, ctx_w = [], {}, {}, None
    path = G.get("LOG_L")
    if path and os.path.exists(path):
        L = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        L = L[(L.날짜 == str(d0)) & (L.원정 == away) & (L.홈 == home) & (L.단계 == stage)]
        if len(L):
            r = L.iloc[-1]
            lus = {away: [int(c) for c in r.원정라인업.split()], home: [int(c) for c in r.홈라인업.split()]}
            sps = {away: int(r.원정선발), home: int(r.홈선발)}
            ctx_w = f"7번 {stage} 기록({r.저장시각}) — {home} 승률 {100 * float(r.홈승률):.1f}% · 예상 {r.원정예상} : {r.홈예상} ({int(r.n):,}번)"
    if not lus:
        given = (G.get("SP_C") or {}).get((d0, away, home)) or (None, None)
        rot = lambda t: LV.rotation(PA, t, [SEASON, PRIOR], allowed=ENT[t]["투수"] or None, given=G.get("ROT", {}).get(t), ent=ENT, temp=G.get("TEMP"))[0]
        sps = {away: given[0] or rot(away), home: given[1] or rot(home)}
        for t in (away, home):
            lus[t] = LV.predict_lineup(PA, t, SEASON, PRIOR, ENT[t]["타자"] or None)[0]
        notes.append(f"7번 {stage} 예측 기록에 이 경기가 없어 선발 = 로테이션(예고 선발) · 라인업 = 직전 경기 기준 예상(6부와 다를 수 있음 — 6부를 돌린 뒤면 같음)")
    st = LVX.home_stadium(PA, home, [SEASON, PRIOR])
    PICK = G["PICK"]
    ms = SS.Side(home, lus[home], sps[home], LV.pen_of(S, home, sps[home], ENT.get(home, {}).get("투수") or None))
    os_ = SS.Side(away, lus[away], sps[away], LV.pen_of(S, away, sps[away], ENT.get(away, {}).get("투수") or None))
    pinfo = {sd.team: PP.pen_side(sd, S, ENT.get(sd.team, {}).get("투수", []), PICK[0], SEA.season, date=TODAY, fatigue=True) for sd in (os_, ms)}
    cls = watch_class(PP.PickSim)
    maker = lambda seed: make_sim(cls, SEA, S, seed, RR, X, st, PICK[1], pinfo)
    eng = lambda seed: PP.make_sim(SEA, S, seed, RR, X, st, PICK[1], pinfo)
    return dict(SEA=SEA, S=S, RR=RR, X=X, ent=ENT, away=os_, home=ms, pinfo=pinfo, seed=0, maker=maker, engine=eng, date=str(d0),
                stadium=st, notes=notes, row=None, src=f"7번 {'6부 ①' if stage == '①' else '7부 ②'}", context=ctx_w, B=PICK[0], M=PICK[1])


def booth_for(ctx, teams, speed, pa, season, ask=None, html_out=None):
    """중계 — 후보 정보(그 날짜 전 올해 기록) · 대타 · 대주자 후보 = 그날 1군 타자."""
    BI, PI = season_info(pa, season, ctx["date"])
    ent = ctx["ent"]
    bench = {sd.team: [int(c) for c in ent.get(sd.team, {}).get("타자", [])] for sd in (ctx["away"], ctx["home"])}
    pr = (ctx["X"] or {}).get("pr") if ctx["X"] is not None else None
    return Booth(ctx["SEA"], Show(speed, html_out=html_out), teams=teams, bench=bench, binfo=BI, pinfo=PI, ask=ask, speed_grp=(pr or {}).get("G"))


def watch(ctx, booth, pan=1, title=""):
    """①② — 3 · 7번이 굴린 판 중 pan 번째(같은 seed — 앞 판들은 조용히 굴리고 그 판만 중계)."""
    sim = ctx["maker"](ctx["seed"])
    for _ in range(int(pan) - 1):
        sim.game(ctx["away"], ctx["home"])
    sim.ctl = booth
    booth.start(sim, ctx["away"], ctx["home"], ctx["date"], ctx["stadium"], title)
    out = sim.game(ctx["away"], ctx["home"])
    sim.ctl = None
    return sim, out


def actual(ctx, booth, raw_game, title=""):
    """③ — 실제 경기(raw_game = 그 경기 원본 투구 줄, 3번 타석표 줄은 ctx['SEA'].pa)를 따라가다 갈라지면 엔진."""
    import _4_pen_pick as PP
    row = ctx["row"]
    SEA = ctx["SEA"]
    pa_g = SEA.pa[SEA.pa.game_id == row.game_id]
    x, txt = actual_rows(raw_game, pa_g)
    S, ent = ctx["S"], ctx["ent"]
    sides = {}
    for t in (row.away_team, row.home_team):
        lu, st, _ = SS.actual_side(SEA.pa, row.game_id, t)
        sd = SS.Side(t, lu, st, [])
        sides[t] = sd
    pinfo = {sd.team: PP.pen_side(sd, S, ent.get(sd.team, {}).get("투수", []), ctx["B"], SEA.season, gid=row.game_id) for sd in sides.values()}
    cls = watch_class(PP.PickSim)
    maker = lambda seed: make_sim(cls, SEA, S, seed, ctx["RR"], ctx["X"], row.stadium, ctx["M"], pinfo)
    a, h = sides[row.away_team], sides[row.home_team]
    booth.show.line(f"{'═' * 60}\n{title}{row.game_date} {a.team} @ {h.team} · {row.stadium} — 실제 경기(실제 문자중계 글 · 구종 · 구속)", bold=True)
    for sd in (a, h):
        booth.show.line(f"{sd.team} 선발 {booth.nm(sd.starter)} · 라인업 " + " · ".join(f"{i + 1}.{booth.nm(c)}" for i, c in enumerate(sd.lineup)))
    if booth.teams:
        booth.show.line(f"맡은 팀: {' · '.join(sorted(booth.teams))} — 실제 교체 · 교체 타이밍에 물어봄(엔터 = 실제대로)", color="#1a5")
    pr = (ctx["X"] or {}).get("pr") if ctx["X"] is not None else None
    rp = Replay(SEA, x, txt, a, h, booth, maker, seed=ctx["seed"] + 1, pr=pr, row=row)
    out = rp.run()
    if out is not None:
        booth.show.line(f"(위 타자 · 투수 표는 갈라진 뒤 엔진 부분만) · 실제 경기는 {a.team} {int(row.final_away_score)} : {int(row.final_home_score)} {h.team}", color="#555")
    return rp, out, (a, h, maker)


def read_game(path, game_id, chunk=200000):
    """원본 투구 기록 CSV(시즌 파일)에서 한 경기만 — 나눠 읽음."""
    out = []
    for c in pd.read_csv(path, chunksize=chunk, low_memory=False):
        m = c[c.game_id == game_id]
        if len(m):
            out.append(m)
        elif out:
            break
    if not out:
        raise ValueError(f"{path} 에 {game_id} 가 없음")
    return pd.concat(out, ignore_index=True)

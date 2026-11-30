"""
2사 1루 도루 — "타자에 따라서는 거의 무조건 뛰어라" (2번 51부, 2026-11-14 사용자)
====================================================================================================
2사 1루에서는 단타 하나로 점수가 안 납니다. 2루에 가 있으면 외야 단타에 들어옵니다. 잡히면 이닝이 끝나지만 2사라 잃는 것도 적습니다.
그러면 "어떤 타자 앞에서는 성공률이 낮아도 뛰는 게 이득" 인가를 실제 기록으로 셉니다.

    import _3_two_out_steal as TS
    D = TS.build(pa)                    # pa = `_3_baserun_actual.run(d)[0]` (주자 신원이 붙은 타석표) — 2사 1루에서 시작한 타석마다 한 줄
    TS.league(D) · TS.by_group(D, opps) · TS.batters(D, opps) · TS.team_matrix(D, opps, pa, "LG", "2026")

세는 법(사용자 11-14)
  대상     2사 1루(2 · 3루 빔)에서 시작한 타석. 1·3루는 뺌(포수가 2루로 잘 안 던져 다른 상황). 실제로 뛴 타석은 넣되 따로 표시(att).
  안 뛴 타석을 이닝 끝까지 따라감 — 그 주자가 2루에 있었다면 달라졌나
           · 안 뛰어도 됨     = 실제로 그 주자가 득점(홈런 · 3루타 · 2루타, 연속 안타 등 — 가만히 있어도 들어옴)
           · 뛰었어야 함     = 실제로는 못 들어왔는데 2루에 있었다면 들어왔을 수 있음
           · 달라질 것 없음   = 2루에 있었어도 못 들어옴(타자가 그냥 아웃 등)
  2루에 있었다면  내야안타 = 3루까지만 · 외야 단타 = 주자의 '단타 때 2루→홈' 확률(2사, 발 묶음 — `_3_speed_group`)로 득점 · 장타 = 득점.
           그 밖(볼넷 · 실책 · 폭투 등)은 실제 그 주자가 간 자리보다 뒤에 있지 않게만.
           Ph0 = 외야 단타에 못 들어오는 주자 · Ph1 = 늘 들어오는 주자로 따라간 득점 확률 → 주자 확률 q 면 Ph0 + (Ph1 − Ph0) × q.
  성공하면 얻는 것(이득) = 2루에 있었다면의 득점 확률 − 실제 득점.
  실패하면 잃는 것(손해) = 그 타석부터 이닝 끝까지 실제로 난 점수 − 다음 이닝 차이.
           다음 이닝 차이 = (실제로 도루 실패 · 견제사로 끝난 뒤의 다음 이닝 득점) − (평소 다음 이닝 득점) — 잡히면 그 타자가 다음 이닝 선두로 나오는 몫.
  손익분기 = 손해 ÷ (이득 + 손해) — 도루 성공률이 이보다 높으면 뛰는 게 이득.
  타자별   그 타자 타석의 이득 · 손해(안 뛴 타석 `MIN_BAT` 이상, 모자라면 리그 값).
  주자     도루 성공률 = 선수 개인(시도 `MIN_SB` 이상) · 모자라면 발 묶음, 2루→홈 = 발 묶음. 도루 성공률은 1루만 있을 때의 2루 도루로 잼(1·3루 도루 제외).

통계적으로 짚을 점
  - 안 뛴 타석만으로 이득 · 손해를 잽니다. 실제로 뛴 타석은 뛸 만해서 뛴 것일 수 있어(선별) 섞지 않았습니다.
  - 주자가 2루에 있으면 수비 위치 · 투수의 공 배합이 달라지는 것은 못 봅니다(타석 결과는 실제 그대로).
  - 타자별 값은 그 타자의 2사 1루 타석 100 ~ 300개에서 나온 것이라 흔들립니다 — 순서로 읽고, 표의 타석 수를 같이 볼 것.
  - 대주자로 바뀐 주자는 이름이 달라져 그 뒤 득점을 못 따라갑니다(그 타석은 '못 들어옴' 쪽으로 — 드묾).
"""

import collections

import numpy as np
import pandas as pd

import _3_baserun_actual as BA
import _3_kbo_offense as KO
import _3_speed_group as SG

MIN_BAT = 100          # 타자별 값 — 안 뛴 2사 1루 타석 이 수 이상
MIN_SB = 30            # 주자 개인 도루 성공률 — 시도 이 수 이상(모자라면 발 묶음)
ATT_FAIL = ("실패", "견제사")


def _odds(p):
    return p / (1 - p)


def _inv(o):
    return o / (1 + o)


def _code(s):
    return pd.to_numeric(s, errors="coerce")


def _lines(mv, ev):
    """주자 글 → [(주자 이름, 글)] — 'N루주자 이름 : 글' 조각마다."""
    out = []
    for t in (mv, ev):
        if not isinstance(t, str) or not t:
            continue
        for seg in t.split(" | "):
            if "주자 " in seg and " : " in seg:
                head, txt = seg.split(" : ", 1)
                out.append((head.split("주자 ", 1)[1].strip(), txt))
    return out


def build(pa):
    """2사 1루에서 시작한 타석마다 한 줄. 열: game_id · pa_no · season · bat_team · batter · bcode · runner · rcode · att(없음 · 성공 · 실패 · 견제사 · 도루실패+실책) ·
    Sa(그 주자 실제 득점) · Ph0 · Ph1(2루에 있었다면의 득점 확률 — 느린/빠른 끝) · rest(그 타석부터 이닝 끝까지 득점) · nxt(다음 이닝 득점) · lead_same(다음 이닝 선두가 그 타자)."""
    pa = pa.copy()
    hr = (pa.outcome == "HR")
    nh = [KO._n_home(m, e) for m, e in zip(pa.runner_moves, pa.runner_events)]
    bs = [KO._batter_scored(m, e) for m, e in zip(pa.runner_moves, pa.runner_events)]
    pa["runs51"] = np.array(nh) + (hr.to_numpy() & ~np.array(bs, bool)).astype(int)
    pa["lines51"] = [_lines(m, e) for m, e in zip(pa.runner_moves, pa.runner_events)]
    pa = pa.sort_values(["game_id", "inning", "half", "pa_no"]).reset_index(drop=True)
    INN = collections.defaultdict(list)
    for r in pa.itertuples():
        INN[(r.game_id, r.inning, r.half)].append(r)
    inn_runs = {k: sum(x.runs51 for x in v) for k, v in INN.items()}
    rows = []
    start = pa[(pa.outs == 2) & (pa.on_1b > 0) & (pa.on_2b == 0) & (pa.on_3b == 0)]
    for a in start.itertuples():
        seq = INN[(a.game_id, a.inning, a.half)]
        i0 = next(i for i, x in enumerate(seq) if x.pa_no == a.pa_no)
        r = a.runner_1b
        my = [t for nm, t in a.lines51 if nm == r]
        att = ("성공" if any("도루로 2루" in t for t in my) else "실패" if any("도루실패아웃" in t for t in my)
               else "견제사" if any("견제사아웃" in t for t in my) else "도루실패+실책" if any("도루실패 기록" in t for t in my) else "없음")
        nseq = INN.get((a.game_id, a.inning + 1, a.half))
        lead = nseq[0] if nseq else None
        Sa = 0
        d0 = {2: 1.0, 3: 0.0, "H": 0.0}
        d1 = {2: 1.0, 3: 0.0, "H": 0.0}
        for k, x in enumerate(seq[i0:]):
            ls = [t for nm, t in x.lines51 if nm == r]
            if any("홈인" in t for t in ls):
                Sa = 1
                break
            if any("아웃" in t for t in ls):
                break
            oc = x.outcome
            if oc in ("2B", "3B", "HR"):
                d0 = {2: 0, 3: 0, "H": 1.0}; d1 = dict(d0)
            elif oc == "1B":
                d0 = {2: 0, 3: d0[2], "H": d0["H"] + d0[3]}
                d1 = {2: 0, 3: 0, "H": d1["H"] + d1[3] + d1[2]}
            elif oc == "1Bi":
                d0 = {2: 0, 3: d0[2], "H": d0["H"] + d0[3]}
                d1 = {2: 0, 3: d1[2], "H": d1["H"] + d1[3]}
            nx = seq[i0 + k + 1] if i0 + k + 1 < len(seq) else None          # 그 밖: 실제 자리보다 뒤에 있지 않게만
            if nx is not None and nx.runner_3b == r:
                d0 = {2: 0, 3: d0[2] + d0[3], "H": d0["H"]}
                d1 = {2: 0, 3: d1[2] + d1[3], "H": d1["H"]}
        rows.append(dict(game_id=a.game_id, pa_no=a.pa_no, season=str(a.game_id)[-4:], bat_team=a.bat_team, batter=a.batter, bcode=a.batter_code, runner=r,
                         rcode=a.runner_1b_code, att=att, Sa=Sa, Ph0=1.0 if Sa else d0["H"], Ph1=1.0 if Sa else d1["H"],
                         rest=sum(x.runs51 for x in seq[i0:]), nxt=inn_runs.get((a.game_id, a.inning + 1, a.half)),
                         lead_same=(lead is not None and lead.batter_code == a.batter_code)))
    D = pd.DataFrame(rows)
    D["bcode"] = _code(D.bcode)
    D["rcode"] = _code(D.rcode)
    return D


def rates(opps, G=None):
    """리그 · 발 묶음 확률 — {"L2": 2사 단타 2루→홈 리그, "Ls": 도루 성공 리그, "q": {묶음: 2루→홈}, "s": {묶음: 도루 성공}, "G": 묶음 표}."""
    G = SG.load() if G is None else G
    o = opps.assign(code=_code(opps["runner_code"] if "runner_code" in opps.columns else opps["code"]))
    s2 = o[o.item == "s2_score"]
    sb = o[o.item == ("sb1_safe" if (o.item == "sb1_safe").any() else "sb_safe")]      # 1루만 있을 때의 2루 도루(1·3루 도루는 성공률이 달라 뺌 — 기회 표를 extra=True 로 만들었을 때)
    L2 = float(s2[s2.outs == 2].ok.mean())
    Ls = float(sb.ok.mean())
    r2, rs = SG.ratios(s2, G), SG.ratios(sb, G)
    return {"L2": L2, "Ls": Ls, "G": G, "q": {g: _inv(_odds(L2) * r2[g]) for g in r2}, "s": {g: _inv(_odds(Ls) * rs[g]) for g in rs},
            "sb": sb.dropna(subset=["code"]).groupby("code").ok.agg(["size", "mean"])}


def _delta(D):
    N = D[D.att == "없음"]
    C = D[D.att.isin(ATT_FAIL) & D.nxt.notna()]
    return float(C.nxt.mean() - N[N.nxt.notna()].nxt.mean())


def league(D, RT):
    """리그 한 줄 요약(Series) — 타석 · 뛴 것 · 안 뛴 타석의 세 갈래 · 이득 · 손해 · 손익분기 · 실제 성공률."""
    N = D[D.att == "없음"]
    q = RT["L2"]
    ph = N.Ph0 + (N.Ph1 - N.Ph0) * q
    gain = float((ph - N.Sa).mean())
    dl = _delta(D)
    cost = float(N.rest.mean() - dl)
    n_try = int(D.att.isin(["성공", "실패"]).sum())
    return pd.Series({"2사 1루 타석": len(D), "안 뜀": len(N), "도루 성공": int((D.att == "성공").sum()), "도루 실패": int((D.att == "실패").sum()),
                      "견제사": int((D.att == "견제사").sum()), "시도율": float((D.att != "없음").mean()),
                      "안 뛰어도 됨": float((N.Sa == 1).mean()), "뛰었어야 함": float(((N.Sa == 0) & (N.Ph1 > 0)).mean()),
                      "달라질 것 없음": float(((N.Sa == 0) & (N.Ph1 == 0)).mean()),
                      "성공하면 얻는 점수": gain, "남은 이닝 득점": float(N.rest.mean()), "다음 이닝 차이": dl, "실패하면 잃는 점수": cost,
                      "손익분기 성공률": cost / (gain + cost), "실제 성공률": float((D.att == "성공").sum() / max(n_try, 1)),
                      "2사 단타 2루→홈(리그)": q})


def by_group(D, RT):
    """주자 발 묶음마다 — 2루→홈 · 도루 성공률 · 성공 시 이득 · 손익분기 · 여유(성공률 − 손익분기) · 뛸 때마다 득실 · 실제 시도율 · 실제 성공률."""
    N = D[D.att == "없음"]
    cost = float(N.rest.mean() - _delta(D))
    g_of = D.rcode.map(RT["G"])
    rows = []
    for g in sorted(RT["q"]):
        q, s = RT["q"][g], RT["s"][g]
        gain = float((N.Ph0 + (N.Ph1 - N.Ph0) * q - N.Sa).mean())
        be = cost / (gain + cost)
        A = D[g_of == g]
        t = A.att.isin(["성공", "실패"]).sum()
        rows.append({"주자 묶음": g, "단타 때 2루→홈": q, "도루 성공률": s, "성공하면 얻는 점수": gain, "손익분기": be, "여유": s - be,
                     "뛸 때마다 득실": s * gain - (1 - s) * cost, "2사 1루 타석": len(A), "실제 시도율": float((A.att != "없음").mean()) if len(A) else np.nan,
                     "실제 성공률": float((A.att == "성공").sum() / t) if t else np.nan})
    return pd.DataFrame(rows)


def _bat_base(D, min_n):
    N = D[D.att == "없음"]
    g = N.groupby("bcode").agg(안뛴타석=("Sa", "size"), Sa=("Sa", "mean"), P0=("Ph0", "mean"), P1=("Ph1", "mean"), rest=("rest", "mean"),
                              안뛰어도됨=("Sa", lambda s: float((s == 1).mean())))
    g["뛰었어야함"] = N.assign(c=(N.Sa == 0) & (N.Ph1 > 0)).groupby("bcode").c.mean()
    A = D.groupby("bcode").agg(타석=("att", "size"), 시도=("att", lambda s: int((s != "없음").sum())), 성공=("att", lambda s: int((s == "성공").sum())),
                               실패=("att", lambda s: int(s.isin(ATT_FAIL).sum())))
    g = g.join(A)
    g["cost"] = g.rest - _delta(D)
    last = D.sort_values("game_id").groupby("bcode").agg(이름=("batter", "last"), 팀=("bat_team", "last"))
    return g[g.안뛴타석 >= min_n].join(last)


def batters(D, RT, min_n=MIN_BAT):
    """타자마다 — 그 타자 앞에서 주자가 뛰어야 하는가. 손익분기(주자 묶음 5 기준) · 뛰어야 하는 주자 묶음(도루 성공률 > 손익분기인 묶음) · 실제 시도율."""
    g = _bat_base(D, min_n)
    M = pd.DataFrame({k: g.cost / ((g.P0 + (g.P1 - g.P0) * RT["q"][k] - g.Sa) + g.cost) for k in sorted(RT["q"])})
    run = pd.DataFrame({k: RT["s"][k] > M[k] for k in M.columns})
    out = pd.DataFrame({"타자": g.이름, "팀": g.팀, "2사 1루 타석": g.타석, "안 뛴 타석": g.안뛴타석, "뛰었어야 함": g.뛰었어야함, "안 뛰어도 됨": g.안뛰어도됨,
                        "남은 이닝 득점": g.rest, "손익분기(묶음 5 주자)": M[5], "뛰어야 하는 주자 묶음 수": run.sum(axis=1),
                        "뛰어야 하는 묶음": ["".join(str(k) for k in M.columns if run.loc[i, k]) or "없음" for i in g.index],
                        "실제 시도율": g.시도 / g.타석, "성공": g.성공, "실패": g.실패})
    return out.sort_values("손익분기(묶음 5 주자)")


def team_matrix(D, RT, pa, team, season, min_bat=40, min_pa=40):
    """그 팀 그 시즌 — (타자 표, 주자 표, 주자 × 타자 '뛸 때마다 득실'(점) 표).
    타자 = 안 뛴 2사 1루 타석 min_bat 이상, 주자 = 그 시즌 타석 min_pa 이상. 주자 도루 성공률 = 개인(시도 MIN_SB 이상) · 모자라면 발 묶음 · 묶음도 없으면 리그."""
    x = pa[(pa.bat_team == team) & (pa.game_id.astype(str).str[-4:] == str(season))]
    n26 = x.groupby(_code(x.batter_code)).size()
    nm = x.groupby(_code(x.batter_code)).batter.last()
    b = _bat_base(D, min_bat)
    b = b[b.index.isin(n26.index)]
    G, q, s, sb = RT["G"], RT["q"], RT["s"], RT["sb"]
    be5 = b.cost / ((b.P0 + (b.P1 - b.P0) * q[5] - b.Sa) + b.cost)
    B = pd.DataFrame({"타자": b.index.map(nm), "시즌 타석": b.index.map(n26), "안 뛴 타석": b.안뛴타석, "뛰었어야 함": b.뛰었어야함, "안 뛰어도 됨": b.안뛰어도됨,
                      "남은 이닝 득점": b.rest, "손익분기": be5,
                      "뛰어야 하는 묶음": ["".join(str(k) for k in sorted(q) if s[k] > r.cost / ((r.P0 + (r.P1 - r.P0) * q[k] - r.Sa) + r.cost)) or "없음" for r in b.itertuples()],
                      "실제 시도": [f"{int(a)}/{int(c)}" for a, c in zip(b.시도, b.타석)], "성공": b.성공, "실패": b.실패}).sort_values("손익분기")
    rows = []
    for c in n26[n26 >= min_pa].sort_values(ascending=False).index:
        g = G.get(int(c))
        n = int(sb.loc[c, "size"]) if c in sb.index else 0
        if n >= MIN_SB:
            sv, src = float(sb.loc[c, "mean"]), f"선수 {n}회"
        elif g is not None:
            sv, src = s[g], f"묶음 {g}"
        else:
            sv, src = RT["Ls"], "리그"
        rows.append({"주자": nm[c], "묶음": g, "도루 성공률": sv, "출처": src, "_q": q[g] if g is not None else RT["L2"]})
    R = pd.DataFrame(rows)
    R["묶음"] = R["묶음"].astype("Int64")
    order = B.index
    M = pd.DataFrame({nm[i]: {r["주자"]: r["도루 성공률"] * ((b.P0[i] + (b.P1[i] - b.P0[i]) * r["_q"]) - b.Sa[i]) - (1 - r["도루 성공률"]) * b.cost[i] for r in rows} for i in order})
    return B.reset_index(drop=True), R.drop(columns="_q"), M


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 11-25 사용자 — ① 시즌별로(표본이 작아도 됨) ② 잡히면 '그 타자'가 다음 이닝 선두로 나오는 몫을 타자마다 따로
#               ③ % 는 개수(k/n)와 같이 보이게.  위 함수들(league · by_group · batters · team_matrix)은 그대로 둡니다.
#   타자별 다음 이닝 차이 = (그 시즌 그 타자가 선두로 나온 이닝의 평균 득점) − (그 시즌 안 뛴 2사 1루 뒤 평소 다음 이닝 득점)
#   → 손해 = 남은 이닝 득점 − 타자별 다음 이닝 차이.  손해가 음수면 '잡혀서 그 타자가 다음 이닝 선두로 나오는 편이 낫다' 는 뜻.
#   주의: 잡힌 뒤 다음 이닝은 그 타자부터 시작하지만, 비교 대상(평소 다음 이닝)은 누가 선두인지 섞여 있습니다.
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _cnt(k, n):
    """개수와 비율을 같이 — '12/45 (26.67%)'."""
    return f"{int(k)}/{int(n)} ({k / n:.2%})" if n else "0/0"


def _season(s):
    return pd.Series(s).astype(str).str[-4:].values


def lead_innings(pa):
    """반이닝마다 한 줄 — season · bcode(선두 타자 코드) · runs(그 반이닝 득점, `build` 와 같은 셈)."""
    p = pa.copy()
    hr = (p.outcome == "HR")
    nh = [KO._n_home(m, e) for m, e in zip(p.runner_moves, p.runner_events)]
    bs = [KO._batter_scored(m, e) for m, e in zip(p.runner_moves, p.runner_events)]
    p["runs51"] = np.array(nh) + (hr.to_numpy() & ~np.array(bs, bool)).astype(int)
    p = p.sort_values(["game_id", "inning", "half", "pa_no"])
    g = p.groupby(["game_id", "inning", "half"], sort=False)
    first = g.first()
    return pd.DataFrame({"season": _season(first.index.get_level_values(0)), "bcode": _code(first.batter_code).values,
                         "runs": g.runs51.sum().values})


def season_rates(pa):
    """시즌마다 `rates` — {'2026': RT, …}. 발 묶음 표(묶음 번호)는 하나 그대로, 확률은 그 시즌 기록으로."""
    s = _season(pa.game_id)
    return {k: rates(BA.opportunities(pa[s == k], extra=True)) for k in sorted(set(s))}


def _gc(N, q, dl):
    gain = float((N.Ph0 + (N.Ph1 - N.Ph0) * q - N.Sa).mean())
    cost = float(N.rest.mean() - dl)
    return gain, cost


def season_table(D, RTs):
    """시즌 × (리그 + 10개 팀) — 시도 · 성공(개수와 %) · 손익분기 · 여유(실제 성공률 − 손익분기).
    다음 이닝 차이는 그 시즌 리그 값(실패 뒤 다음 이닝 표본 수를 같이 적음)."""
    rows = []
    for s, x in D.groupby("season"):
        RT, dl = RTs[s], _delta(x)
        nfail = int(x[x.att.isin(ATT_FAIL)].nxt.notna().sum())
        for team, z in [("리그", x)] + list(x.groupby("bat_team")):
            g, c = _gc(z[z.att == "없음"], RT["L2"], dl)
            be = c / (g + c)
            ns, nt, na = int((z.att == "성공").sum()), int(z.att.isin(["성공", "실패"]).sum()), int((z.att != "없음").sum())
            sr = ns / nt if nt else np.nan
            rows.append({"시즌": s, "팀": team, "2사 1루 타석": len(z), "시도(견제사 포함)": _cnt(na, len(z)), "도루 성공": _cnt(ns, nt),
                         "실제 성공률": sr, "손익분기": be, "여유": sr - be, "이득": "뛰는 게 이득" if sr > be else "손해",
                         "다음 이닝 차이(리그)": dl, "실패 뒤 다음 이닝 표본": nfail})
    T = pd.DataFrame(rows)
    T["여유 순위"] = T[T.팀 != "리그"].groupby("시즌").여유.rank(ascending=False, method="min").astype("Int64")
    return T


def batters_lead(D, RTs, L, season, min_n=20):
    """그 시즌 타자마다 — 손익분기를 기존(리그 다음 이닝 차이)과 타자별(그 타자가 선두일 때) 두 가지로.
    뛰어야 하는 주자 묶음 = 그 시즌 묶음 도루 성공률 > 손익분기인 묶음(1 느림 ~ 9 빠름)."""
    s = str(season)
    x, RT = D[D.season == s], RTs[s]
    N = x[x.att == "없음"]
    base, dl = float(N.nxt.dropna().mean()), _delta(x)
    Ls = L[L.season == s].groupby("bcode").runs.agg(["size", "mean"])
    g = N.groupby("bcode").agg(이름=("batter", "last"), 팀=("bat_team", "last"), n=("Sa", "size"), Sa=("Sa", "mean"),
                               P0=("Ph0", "mean"), P1=("Ph1", "mean"), rest=("rest", "mean"))
    g = g[g.n >= min_n].join(Ls.rename(columns={"size": "lead_n", "mean": "lead_runs"}))
    g["dlb"] = g.lead_runs - base
    ks = sorted(RT["q"])
    gain = {k: g.P0 + (g.P1 - g.P0) * RT["q"][k] - g.Sa for k in ks}
    be_old = {k: (g.rest - dl) / (gain[k] + g.rest - dl) for k in ks}
    be_new = {k: (g.rest - g.dlb) / (gain[k] + g.rest - g.dlb) for k in ks}
    runs = lambda B: ["".join(str(k) for k in ks if RT["s"][k] > B[k][i]) or "없음" for i in g.index]
    out = pd.DataFrame({"타자": g.이름, "팀": g.팀, "안 뛴 2사 1루 타석": g.n, "남은 이닝 득점": g.rest,
                        "선두로 나온 이닝": g.lead_n, "선두 이닝 평균 득점": g.lead_runs, "타자별 다음 이닝 차이": g.dlb,
                        "손익분기 기존(묶음 5)": be_old[5], "손익분기 타자별(묶음 5)": be_new[5],
                        "손익분기 기존(묶음 1)": be_old[1], "손익분기 타자별(묶음 1)": be_new[1],
                        "뛰어야 하는 묶음 기존": runs(be_old), "뛰어야 하는 묶음 타자별": runs(be_new)})
    info = {"평소 다음 이닝 득점": base, "리그 다음 이닝 차이": dl,
            "묶음 도루 성공률": {k: round(RT["s"][k], 4) for k in ks}}
    return out.sort_values("손익분기 타자별(묶음 5)"), info


def team_matrix_lead(D, RTs, L, pa, team, season, min_bat=20, min_pa=40):
    """`team_matrix` 와 같은 주자 × 타자 '100번 뛰면 몇 점' 표 — 그 시즌 기록만, 손해는 타자별 다음 이닝 차이로."""
    s = str(season)
    B, info = batters_lead(D, RTs, L, s, min_n=min_bat)
    RT = RTs[s]
    xs = pa[(pa.bat_team == team) & (_season(pa.game_id) == s)]
    n_pa = xs.groupby(_code(xs.batter_code)).size()
    nm = xs.groupby(_code(xs.batter_code)).batter.last()
    B = B[B.index.isin(n_pa.index)]
    x = D[(D.season == s) & (D.att == "없음")]
    base = info["평소 다음 이닝 득점"]
    g = x.groupby("bcode").agg(Sa=("Sa", "mean"), P0=("Ph0", "mean"), P1=("Ph1", "mean"), rest=("rest", "mean")).loc[B.index]
    cost = g.rest - B["타자별 다음 이닝 차이"]
    rows = []
    for c in n_pa[n_pa >= min_pa].sort_values(ascending=False).index:
        G = RT["G"].get(int(c))
        n = int(RT["sb"].loc[c, "size"]) if c in RT["sb"].index else 0
        if n >= 10:
            sv, src = float(RT["sb"].loc[c, "mean"]), f"선수 {_cnt(round(RT['sb'].loc[c, 'mean'] * n), n)}"
        elif G is not None:
            sv, src = RT["s"][G], f"묶음 {G}"
        else:
            sv, src = RT["Ls"], "리그"
        rows.append({"주자": nm[c], "묶음": G, "도루 성공률": sv, "출처": src, "_q": RT["q"][G] if G is not None else RT["L2"]})
    R = pd.DataFrame(rows)
    M = pd.DataFrame({B.타자[i]: {r["주자"]: 100 * (r["도루 성공률"] * ((g.P0[i] + (g.P1[i] - g.P0[i]) * r["_q"]) - g.Sa[i])
                                                  - (1 - r["도루 성공률"]) * cost[i]) for r in rows} for i in B.index})
    return B.reset_index(drop=True), R.drop(columns="_q"), M

"""
1사 3루 내야 땅볼 — 3루 주자는 뛰는 게 맞나, 멈춰서 2사 3루가 낫나 (LG 선수별)
================================================================================
(`_9_counterfactual` 4부)

묻는 것
    1아웃 · 주자 3루(다른 주자 없음)에서 내야 땅볼이 나왔을 때 3루 주자가
        뛰면    성공 → 1점 + (대부분 2사 주자없음 · 가끔 1사 1루 · 1사 2루)   /   홈에서 아웃 → 2사 1루
        멈추면  2사 3루
    어느 쪽이 기대 득점(남은 이닝) · 1점 이상 날 확률이 큰가. 답은 '성공 확률이 몇 % 를 넘으면 뛰는 게 낫다(손익분기)' 와
    '이 주자가 뛰면 성공할 확률' 을 견주는 것입니다.

선수별 성공 확률 — 이 상황만 세면 LG 3시즌 35번(박해민 11 · 나머지 1 ~ 5)이라 선수별 비율을 낼 수 없습니다.
그래서 **주자의 추가 진루 능력**을 다섯 가지 기회에서 모아 추정합니다(사용자 결정 10-09 21:16 — 방식 ①).
    GB3  2아웃 전 · 3루 주자 · 내야 땅볼(번트 · 병살 제외)   → 득점했나
    TAG  2아웃 전 · 3루 주자 · 외야 뜬공                       → 태그업 득점했나
    S2H  단타 · 2루 주자                                       → 홈까지 왔나
    S13  단타 · 1루 주자                                       → 3루 이상 갔나
    D1H  2루타 · 1루 주자                                      → 홈까지 왔나
    **뛴 기회만**(진루 성공 또는 뛰다 아웃 — 멈춘 주자는 뺌) 써서, 리그의 '뛴 주자 중 산 비율'(그 시즌 · 기회 종류 · 아웃 수)과의
    차이를 로짓(승산) 척도로 모아 주자마다 '능력 θ' 를 내고, 주자 사이의 실제 차이 크기(τ², 자료에서 추정)만큼만 믿어 리그 쪽으로
    당깁니다(경험적 베이즈). 판정에 쓰는 리그 성공률(1사 3루 땅볼에서 뛴 주자 중 산 비율)과 같은 조건 — P(살음 | 뜀) — 입니다
    (10-12 결정: 예전에는 멈춘 것도 실패로 세어, 뛰는 성향과 산 비율이 섞인 θ 를 P(살음 | 뜀) 에 더했습니다).
    가정: 다른 기회에서 뛰었을 때 잘 사는 주자는 1사 3루 땅볼에서 뛸 때도 같은 만큼(로짓 척도) 더 잘 산다 — 시험이 이 가정을 봅니다.

    실책 · 폭투 · 포일 · 도루가 섞인 기회는 뺍니다. 주자는 이름으로 따라가고(대주자 교체 반영) 코드로 묶습니다.

손익분기는 **기대득점 · 1점 이상 확률표**로 냅니다. 처음엔 뒤 타자가 LG 타자라 LG 표(칸마다 리그 쪽으로 n/(n+K_RE) 당김)를 썼지만,
10-12 시험(전날까지의 표로 그날 LG 타석의 남은 득점 맞히기)에서 리그 표 그대로가 가장 잘 맞아 **리그 표**(K_RE = None)를 씁니다.
3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드 — `_3_re24` 규칙 `_last`)은 표에서 뺍니다(11-23 — 예전: 9회 이후 말 공격이 경기 마지막인 반이닝).

⚠️ 리그 성공률(뛴 주자 중 산 비율)은 **뛰기로 고른 타구**에서 나온 것입니다(타구가 느리거나 수비가 뒤에 있을 때 뜀) — 모든 땅볼에서 뛰면
   이보다 낮을 수 있습니다. 전진 수비 여부 · 점수 차는 자료에 없습니다.

시험 — 안 본 경기로 확인 (`walk_forward`)
    평가 대상 = 1사 3루(주자 3루만) 내야 땅볼에서 뛴 기회. 날짜마다 전날까지의 자료로 그 성공 여부를 예측:
    기준선(그 상황 리그 성공률) vs + 주자 능력 θ(그 밖의 뛴 기회로만, 그때까지 추정). 브라이어 점수, 날짜 군집 SE.
"""

import math
import os
import re

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _3_kbo_offense as K
import _3_re24 as RE
import _3_reach_runs as RR

MOVE = re.compile(r"^\s*([123])루주자\s+(.+?)\s*:\s*(.+?)\s*$")
TYPES = ["GB3", "TAG", "S2H", "S13", "D1H"]
TYPE_KR = {"GB3": "3루 · 내야 땅볼 → 득점", "TAG": "3루 · 외야 뜬공 → 태그업 득점", "S2H": "단타 · 2루 → 홈",
           "S13": "단타 · 1루 → 3루+", "D1H": "2루타 · 1루 → 홈"}
# LG 기대득점표를 리그 쪽으로 당기는 세기(그 칸의 타석 수). None = 리그 표 그대로.
# 10-12 시험: 날짜마다 전날까지(3시즌 누적)의 표로 그날 LG 타석(14,280개)의 남은 득점 · 1점 이상을 맞혀 보니 세게 당길수록 잘 맞고
# 리그 표 그대로가 가장 잘 맞힘(LG 표 그대로는 1.5 SE 못함, 예전 300 은 0.9 SE) — 3시즌 LG 반이닝으로는 'LG 뒤 타자라서 다르다' 가
# 안 본 경기에서 보이지 않아, 리그 표를 씁니다.
K_RE = None
MIN_DAYS = 30         # 시험: 처음 30 경기일은 학습만
THRESH = 2.0
OF = ("좌익수", "중견수", "우익수")


def _parts(texts):
    out, seen = [], set()
    for t in texts:
        if not isinstance(t, str) or not t:
            continue
        for p in t.split("|"):
            p = p.strip()
            m = MOVE.match(p)
            if not m or p in seen:
                continue
            seen.add(p)
            out.append((int(m.group(1)), m.group(2).strip(), m.group(3)))
    return out


def _dest(text, start):
    if "아웃" in text:
        return 0
    if "홈인" in text:
        return 4
    m = re.search(r"([123])루까지", text)
    return int(m.group(1)) if m else start


def _dirty(text):
    return any(k in text for k in ("폭투", "포일", "보크", "실책", "도루", "견제", "주루방해", "다른주자", "재치"))


def _otype(evt, text, outs, b):
    """기회 종류(출발 베이스 b 의 주자에게) — 없으면 None."""
    text = text or ""
    if b == 3 and outs < 2 and "번트" not in text and ((evt == "OUT" and "땅볼" in text) or evt == "FC"):
        return "GB3"
    if b == 3 and outs < 2 and evt in ("OUT", "SF") and "플라이" in text and any(k in text for k in OF):
        return "TAG"
    if b == 2 and evt == "1B":
        return "S2H"
    if b == 1 and evt == "1B":
        return "S13"
    if b == 1 and evt == "2B":
        return "D1H"
    return None


def opportunities(d, verbose=True):
    """주자 추가 진루 기회 — 기회 하나 = 한 행(시즌 · 날짜 · 종류 · 아웃 · 주자 · 성공 · 홈에서 아웃 · 1사 3루 혼자 여부)."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    pa = K.pa_table(d.copy(), verbose=False)
    pa["batter_code"] = _nc.code_str(pa["batter_code"]).values
    P = {k: v for k, v in zip(zip(pa["game_id"], pa["pa_no"]),
                              zip(pa["evt"], pa["pa_result"], pa["d3k_reached"], pa["result_core"], pa["batter_name"]))}
    gm = pa.groupby(["game_id", "bat_team", "batter_name"])["batter_code"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "").to_dict()
    sm = pa.groupby(["season", "bat_team", "batter_name"])["batter_code"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "").to_dict()
    rows, unknown = [], 0
    for (gid, inn, half), g in d.groupby(["game_id", "inning", "half"], sort=False):
        occ = {}
        for r in g.itertuples(index=False):
            sb = r.subs if isinstance(r.subs, str) else ""
            for part in sb.split(RR.SEP):
                m = RR._PINCH.match(part.strip())
                if m:
                    old, new = m.group("old").strip(), m.group("new").strip()
                    for b in (1, 2, 3):
                        if occ.get(b) == old:
                            occ[b] = new
            parts = _parts([r.runner_events_pre, r.runner_moves_pre, r.runner_events, r.runner_moves])
            key = (gid, r.pa_no)
            is_end = isinstance(r.pa_result, str) and r.pa_result != "" and key in P
            # 타석 도중(도루 등) 이동을 먼저 반영 — 타격 플레이 전의 주자 배치
            pre = [(s, n, t) for s, n, t in parts if _dirty(t)]
            bat = [(s, n, t) for s, n, t in parts if not _dirty(t)]
            for s, n, t in pre:
                if occ.get(s) != n:
                    occ[s] = n
                occ.pop(s, None)
                dd = _dest(t, s)
                if 1 <= dd <= 3:
                    occ[dd] = n
            if is_end:
                evt, text, q_d3k, q_core, q_bn = P[key]
                outs = int(r.outs) if r.outs == r.outs else 0
                on = {1: r.on_1b, 2: r.on_2b, 3: r.on_3b}
                by_start = {}
                for s, n, t in bat:
                    by_start.setdefault(s, (n, t))
                dirty_start = {s for s, _, _ in pre}
                alone3 = bool(on[3]) and not on[1] and not on[2]
                for b in (1, 2, 3):
                    if not on[b] or b in dirty_start:
                        continue
                    ot = _otype(evt, text, outs, b)
                    if ot is None:
                        continue
                    if any(s == b and _dirty(t) for s, _, t in parts):
                        continue
                    n, t = by_start.get(b, (occ.get(b, ""), ""))
                    if not n:
                        unknown += 1
                        continue
                    dest = _dest(t, b) if t else b
                    need = {"GB3": 4, "TAG": 4, "S2H": 4, "S13": 3, "D1H": 4}[ot]
                    code = gm.get((gid, r.bat_team, n)) or sm.get((r.season, r.bat_team, n), "")
                    rows.append({"season": str(r.season), "game_date": r.game_date, "game_id": gid, "팀": r.bat_team,
                                 "종류": ot, "아웃": outs, "주자": n, "code": code,
                                 "evt": evt, "성공": int(dest >= need), "아웃됨": int(dest == 0), "도착": dest,
                                 "1사3루혼자": bool(ot == "GB3" and outs == 1 and alone3)})
                # 타격 이동 반영
                for s, n, t in bat:
                    occ.pop(s, None)
                for s, n, t in bat:
                    dd = _dest(t, s)
                    if 1 <= dd <= 3:
                        occ[dd] = n
                b0 = RR._reach_base(evt, q_d3k, q_core, text)
                if b0:
                    occ[b0] = q_bn
            else:
                for s, n, t in bat:
                    occ.pop(s, None)
                    dd = _dest(t, s)
                    if 1 <= dd <= 3:
                        occ[dd] = n
    o = pd.DataFrame(rows)
    if verbose:
        print(f"추가 진루 기회 {len(o):,} (주자 이름을 못 찾은 기회 {unknown:,} 뺌) — " +
              " · ".join(f"{t} {int((o['종류'] == t).sum()):,}" for t in TYPES))
    return o


def _attempts(o):
    """뛴 기회만 — 진루에 성공했거나 뛰다 아웃된 것(멈춘 주자는 뺌). 판정의 P(살음 | 뜀) 과 같은 조건."""
    return o[(o["성공"] == 1) | (o["아웃됨"] == 1)]


def _league_rate(o):
    g = o.groupby(["season", "종류", "아웃"])["성공"].agg(["sum", "size"])
    return ((g["sum"] + 0.5) / (g["size"] + 1)).rename("리그")


def ability(o, team=None):
    """주자 능력 θ(로짓 척도) — 뛴 기회만으로 낸 경험적 베이즈. 반환: (주자 표, τ²). 표의 '기회' 는 뛴 기회 수, 다섯 칸은 '성공/뜀'."""
    o = _attempts(o).copy()
    o = o.join(_league_rate(o), on=["season", "종류", "아웃"])
    o["key"] = np.where(o["code"] != "", o["code"], "이름:" + o["주자"])
    o["e"] = o["성공"] - o["리그"]
    o["i"] = o["리그"] * (1 - o["리그"])
    g = o.groupby("key").agg(주자=("주자", "last"), 기회=("성공", "size"), 성공=("성공", "sum"), 기대=("리그", "sum"),
                             아웃됨=("아웃됨", "sum"), S=("e", "sum"), I=("i", "sum"))
    tau2 = max(((g["S"] ** 2 - g["I"]).sum()) / (g["I"] ** 2).sum(), 1e-6)
    g["θ"] = g["S"] / (g["I"] + 1 / tau2)
    g["θ SE"] = 1 / np.sqrt(g["I"] + 1 / tau2)
    g["믿는 몫"] = g["I"] / (g["I"] + 1 / tau2)
    for t in TYPES:
        q = o[o["종류"] == t].groupby("key")["성공"].agg(["sum", "size"])
        g[t] = (q["sum"].astype(int).astype(str) + "/" + q["size"].astype(str)).reindex(g.index).fillna("-")
    last_team = o.sort_values("game_date").groupby("key")["팀"].last()
    g["팀"] = last_team
    return g.reset_index(), tau2


def _re_tables(d):
    """기대득점 · 1점 이상 확률 — 리그와 LG(…)를 같은 타석 표로. 3아웃 전에 끝난 반이닝(끝내기 · 이닝 도중 콜드)만 뺌.
    11-23 사용자 — 13부와 같은 규칙(`RE.pa_states` 의 `_last`). 예전에는 '9회 이후 말 공격이 경기 마지막인 반이닝'을 빼서
    콜드로 잘린 반이닝은 남고, 3아웃으로 끝난 연장 마지막 말 공격(무승부 등)은 빠졌음."""
    pa = RE.pa_states(d, verbose=False)
    pa = pa[~pa["_last"]].copy()
    pa["any"] = (pa["remain"] > 0).astype(float)
    return pa


def break_even(d, team="LG", k=K_RE):
    """LG(리그 쪽으로 당긴) 기대득점 · 1점 이상 확률표 → 1사 3루 땅볼에서 뛰기의 손익분기 성공률."""
    pa = _re_tables(d)
    lg = pa.groupby("state")[["remain", "any"]].mean()
    tm = pa[pa["bat_team"] == team].groupby("state")[["remain", "any"]].agg(["mean", "size"])
    out = {}
    for col in ("remain", "any"):
        n = tm[(col, "size")].reindex(range(24)).fillna(0)
        m = tm[(col, "mean")].reindex(range(24)).fillna(lg[col])
        L = lg[col].reindex(range(24))
        out[col] = L.copy() if k is None else (n * m + k * L) / (n + k)          # k=None → 리그 표 그대로(10-12 시험)
    S = lambda outs, bases: outs * 8 + bases
    res = {}
    for col, name in (("remain", "기대득점"), ("any", "1점 이상")):
        v = out[col]
        hold = v[S(2, 4)]
        out_home = v[S(2, 1)]
        run_val = 1.0 if col == "any" else None
        res[name] = {"멈춤(2사 3루)": hold, "홈에서 아웃(2사 1루)": out_home,
                     "성공·2사 주자없음": v[S(2, 0)], "성공·1사 1루": v[S(1, 1)], "성공·1사 2루": v[S(1, 2)]}
    return res, out


def decision(o, d, team="LG", show_season="2026"):
    """선수별 성공 확률 vs 손익분기(LG 표). o = opportunities(…) (3시즌), d = 투구 표(같은 시즌들)."""
    a = o[(o["종류"] == "GB3") & o["1사3루혼자"]]
    att = a[(a["성공"] == 1) | (a["아웃됨"] == 1)]
    n_att, n_ok = len(att), int(att["성공"].sum())
    pL = n_ok / n_att
    held = a[(a["성공"] == 0) & (a["아웃됨"] == 0)]
    safe = float((att.loc[att["성공"] == 1, "evt"] == "FC").mean())   # 뛰어 성공했을 때 타자도 산 비율(야수선택)
    res, _ = break_even(d, team)
    be = {}
    for name in ("기대득점", "1점 이상"):
        v = res[name]
        if name == "기대득점":
            succ = 1.0 + (1 - safe) * v["성공·2사 주자없음"] + safe * v["성공·1사 1루"]
        else:
            succ = 1.0
        hold, outh = v["멈춤(2사 3루)"], v["홈에서 아웃(2사 1루)"]
        be[name] = {"멈춤": hold, "뛰어 성공": succ, "홈에서 아웃": outh, "손익분기 성공률": (hold - outh) / (succ - outh)}
    th, tau2 = ability(o)
    seen = set(o[(o["팀"] == team) & (o["season"] == str(show_season))]["code"]) - {""}
    tl = th[th["key"].isin(seen)].copy()
    lo = math.log(pL / (1 - pL))
    se_L = 1 / math.sqrt(n_att * pL * (1 - pL))
    tl["성공 확률"] = 1 / (1 + np.exp(-(lo + tl["θ"])))
    sd = np.sqrt(tl["θ SE"] ** 2 + se_L ** 2)
    tl["하한"] = 1 / (1 + np.exp(-(lo + tl["θ"] - 1.96 * sd)))
    tl["상한"] = 1 / (1 + np.exp(-(lo + tl["θ"] + 1.96 * sd)))
    for name in be:
        p = be[name]["손익분기 성공률"]
        tl[f"판정({name})"] = np.where(tl["하한"] > p, "뛰기", np.where(tl["상한"] < p, "멈춤", "구분 안 됨"))
    here = a[a["팀"] == team].groupby("code").agg(이상황=("성공", "size"), 뛰어득점=("성공", "sum"), 홈아웃=("아웃됨", "sum"))
    tl = tl.join(here, on="key")
    for c in ("이상황", "뛰어득점", "홈아웃"):
        tl[c] = tl[c].fillna(0).astype(int)
    tl = tl.sort_values("기회", ascending=False)
    summ = {"리그 1사 3루 땅볼": len(a), "뜀": n_att, "뛰어 성공": n_ok, "멈춤": len(held), "성공률": pL,
            "성공 때 타자도 삶": safe, "τ(주자 차이 SD, 로짓)": math.sqrt(tau2)}
    return {"요약": summ, "손익분기": be, "상태값": res, "선수": tl}


def walk_forward(o, min_days=MIN_DAYS):
    """시험 — 평가 대상은 1사 3루(주자 3루만) 내야 땅볼에서 **뛴** 기회. 날짜마다 전날까지의 자료로 그 성공을 예측:
    기준선(그 상황의 리그 성공률 = 뛴 주자 중 산 비율) vs + 주자 능력 θ(그 밖의 뛴 기회로만 낸 경험적 베이즈).
    θ 를 대상 상황 밖에서만 만들므로 '다른 기회에서 잘 사는 주자가 이 상황에서도 잘 사는가' 를 직접 봅니다(10-12 결정)."""
    o = _attempts(o).sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    o["key"] = np.where(o["code"] != "", o["code"], "이름:" + o["주자"])
    tgt = o["1사3루혼자"].astype(bool)
    days = sorted(o["game_date"].unique())
    cnt = {}                    # (종류, 아웃) → [성공, 뜀] — θ 재료(대상 밖의 뛴 기회)
    T = [0, 0]                  # 대상 상황 리그 [성공, 뜀]
    S, I = {}, {}
    rows = []
    for i, day in enumerate(days):
        q = o[o["game_date"] == day]
        qt = tgt[q.index]
        if S:
            sv = np.array(list(S.values())); iv = np.array(list(I.values()))
            tau2 = max(((sv ** 2 - iv).sum()) / max((iv ** 2).sum(), 1e-9), 1e-6)
        else:
            tau2 = 1e-6
        base_t = (T[0] + 0.5) / (T[1] + 1)
        for r in q[qt].itertuples(index=False):
            th = S.get(r.key, 0.0) / (I.get(r.key, 0.0) + 1 / tau2)
            pp = 1 / (1 + math.exp(-(math.log(base_t / (1 - base_t)) + th)))
            if i >= min_days:
                rows.append({"game_date": day, "b": (base_t - r.성공) ** 2, "m": (pp - r.성공) ** 2})
        for r in q[qt].itertuples(index=False):
            T[0] += r.성공; T[1] += 1
        qo = q[~qt]
        bases = []
        for r in qo.itertuples(index=False):
            c = cnt.get((r.종류, r.아웃), [0, 0])
            bases.append((c[0] + 0.5) / (c[1] + 1))
        for base, r in zip(bases, qo.itertuples(index=False)):
            c = cnt.setdefault((r.종류, r.아웃), [0, 0]); c[0] += r.성공; c[1] += 1
            S[r.key] = S.get(r.key, 0.0) + (r.성공 - base)
            I[r.key] = I.get(r.key, 0.0) + base * (1 - base)
    s = pd.DataFrame(rows)
    if not len(s):
        return {"요약": pd.DataFrame()}
    x = (s["b"] - s["m"]).groupby(s["game_date"]).agg(["sum", "size"])
    m = x["sum"].sum() / x["size"].sum()
    G = len(x)
    se = math.sqrt(G / max(G - 1, 1) * ((x["sum"] - x["size"] * m) ** 2).sum()) / x["size"].sum()
    summ = pd.DataFrame([{"기회": len(s), "경기일": G, "브라이어 기준선": s["b"].mean(), "브라이어 +주자능력": s["m"].mean(),
                          "개선": m, "SE": se, "개선÷SE": m / se if se > 0 else np.nan}])
    return {"요약": summ}


def verdict(wf, thresh=THRESH):
    s = wf["요약"]
    if not len(s):
        return "평가할 기회가 없습니다."
    r = s.iloc[0]
    z = r["개선÷SE"]
    head = f"+주자능력 − 기준선: 브라이어 개선 {r['개선']:+.5f} ± {r['SE']:.5f} ({z:+.3f} SE)"
    if z >= thresh:
        return head + " → 다른 기회로 낸 주자 능력이 1사 3루 땅볼(뛴 기회)에서도 성공을 더 잘 맞힘(선수별 성공 확률을 쓸 근거 있음)"
    if z <= -thresh:
        return head + " → 주자 능력을 넣으면 1사 3루 땅볼에서 오히려 못 맞힘(가정이 맞지 않음 — 수정 필요)"
    return head + " → 구분 안 됨: 1사 3루 땅볼에서 주자 능력으로 나눈 차이는 리그 평균과 구분되지 않음(선수별 값은 거의 리그 값으로 읽을 것)"

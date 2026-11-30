"""
도루 보정 자책점 — 도루가 없었다면 그 실점은 났을까
==================================================
(`_6_defense_pitching` 4부)

무엇을 묻나
-----------
주자가 뛰어서 산 베이스(도루)를 투수 책임에서 빼면 자책점이 얼마나 줄어드는가.

    ⚠️ 무관심도루 · 이중도루 실패시 진루는 **도루로 셉니다**(사용자 원칙 — 모든 분석 공통, 결국 진루했으므로). 공식 기록은 무관심도루를 도루로 치지 않으므로
       여기 도루 수는 공식 기록보다 조금 많습니다.

두 방식으로 계산해 서로 견줍니다.

    A · 다시 굴리기(기록원 방식)
        반이닝을 처음부터 다시 진행하되 도루만 없었던 일로 합니다. 도루한 주자는 원래 베이스에 남고,
        그 뒤 실제로 일어난 일(안타 · 볼넷 · 땅볼 · 폭투 …)을 그대로 다시 겪습니다. 이때 그 주자가 몇 베이스 가는지는
        **실측 진루 확률**(그해 리그에서 같은 결과 · 같은 출발 베이스 · 같은 아웃 수일 때 주자가 간 곳의 비율)로 정합니다.
        그래서 '도루가 없었다면 그 주자가 들어올 확률' 이 나오고, 실제로 들어온 실점에서 그 확률을 뺀 만큼이
        '도루 덕에 난 실점' 입니다. 그 실점이 자책이었는지는 그 실점에 대해서만 규칙으로 판정합니다(아래).
    B · 기대 실점
        도루 하나가 그 상황의 기대 실점(그해 리그 기대득점표)을 얼마나 올렸는지를 그때 마운드의 투수에게서 뺍니다.
        가정이 없고 모든 도루에 같은 잣대가 적용되지만 소수점이고, 자책 · 비자책을 가르지 않습니다.

도루 실패 · 견제사로 줄어든 기대 실점은 **따로**(별도 셀) 보여 줍니다 — 합치지 않습니다.

자책 판정(A, 빼는 실점에 대해서만 — 규칙 9.16 의 핵심)
------------------------------------------------------
    비자책   그 주자가 실책 · 타격방해로 출루했거나, 그 실점이 들어오기 전에 (아웃 + 실책 출루) 가 이미 3 이상
    자책     그 밖
    책임 투수 그 주자가 출루한 타석의 투수(공식 기록과 같은 기준). 대주자는 원래 주자의 출루 타석을 따릅니다.

남는 한계
---------
    · 다시 굴릴 때 도루한 주자의 위치만 바꾸고 다른 주자 · 아웃 수는 실제 그대로 둡니다(그 주자가 1루에 남아 있었다면
      병살이 됐을 수도 있다는 식의 연쇄는 넣지 않음). 그 주자가 실제보다 앞서 가는 일은 없게 막습니다.
    · 도루를 누가 '허용' 했는지 — 1루 주자가 뛰는 횟수는 투수마다 다르고 해마다 이어집니다(3시즌 실측: 투수 차이 SD
      공당 1.0 %p, 다음 시즌 상관 +0.49 · +0.40). 성공 여부는 대부분 포수 · 주자 몫입니다. 그래서 '도루를 빼면 투수의
      실력이 더 잘 보이는가' 는 시험으로 확인합니다(`walk_forward`).

사용 (노트북)
    import _2_steal_er as SE
    built = SE.build(d, box)          # d = 투구 표(한 시즌), box = 박스스코어(그 시즌) — 오래 걸리는 부분
    out = SE.run_all(built, team="LG", base_dir=_paths.OUT)
"""

import math
import os
import re

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _3_re24 as RE
import _4_adjusted as _adj        # 11-22 — 평균자책 반올림은 `_4_adjusted.kbo_rate` 하나로
from _1_outcomes import outcome_of

MOVE = re.compile(r"^\s*([123])루주자\s+(.+?)\s*:\s*(.+?)\s*$")
SB_KEYS = ("도루로", "이중도루로", "무관심도루로", "이중도루 실패시")   # 무관심도루 · 이중도루 실패시 진루 = 도루(사용자 원칙)
CS_KEYS = ("도루실패", "견제사")
VAR_KEYS = ("폭투", "포일", "보크", "실책", "다른주자수비", "주루방해", "재치")
K_RATE = 197          # 시험: 투수의 자책 비율을 리그 쪽으로 당기는 세기(아웃 수) — 10-12 '그대로' 예측(2026 등판 6,074개) 오차가 가장 작은 값을
                      # 1 단위로 찾음(A 보정도 197 · B 199, 예전 미리 정한 150 은 0.6 SE 차). 세 방식 모두 같은 k 로 견줍니다.
MIN_OUTS = 60         # 표에 넣는 투수: 아웃 60개(20이닝) 이상
CLASS = {"1B": "1B", "1Bi": "1B", "K1B": "1B", "2B": "2B", "3B": "3B", "HR": "HR", "BB": "BB", "HBP": "BB",
         "IBB": "BB", "CI": "BB", "GO": "GO", "FO": "FO", "FOi": "FO", "K": "K"}


def _parts(row_texts):
    """한 줄의 주자 기록 → [(출발 베이스, 이름, 도착 문구)] (같은 문구 중복 제거)."""
    out, seen = [], set()
    for t in row_texts:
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
    """도착 문구 → 도착 베이스(4 = 홈인, 0 = 아웃, start = 제자리)."""
    if "아웃" in text:
        return 0
    if "홈인" in text:
        return 4
    m = re.search(r"([123])루까지", text)
    return int(m.group(1)) if m else start


def _kind(text):
    if any(k in text for k in SB_KEYS):
        return "SB"
    if any(k in text for k in CS_KEYS):
        return "CS"
    if any(k in text for k in VAR_KEYS):
        return "VAR"
    return "BAT"


def _class(pa_result):
    oc = outcome_of(pa_result, full=True) if isinstance(pa_result, str) and pa_result else None
    if oc is None and isinstance(pa_result, str):
        if "땅볼" in pa_result or "야수선택" in pa_result or "병살" in pa_result:
            return "GO"
        if "플라이" in pa_result or "라인드라이브" in pa_result:
            return "FO"
    return CLASS.get(oc, "OTHER")


# ══════════════════════════════════════════════════════════════ 실측 진루 확률
def transitions(d):
    """타석 결과(분류) · 출발 베이스 · 아웃 수 → 주자 도착 분포 {(분류, 출발, 아웃): {도착: 비율}} (타격에 의한 이동만)."""
    end = d[d["pa_result"].notna()]
    cnt = {}
    for r in end.itertuples(index=False):
        cls = _class(r.pa_result)
        parts = _parts([r.runner_events_pre, r.runner_events, r.runner_moves])
        by_base = {}
        for s, _, t in parts:
            by_base.setdefault(s, []).append(t)
        outs = int(r.outs) if r.outs == r.outs else 0
        for b, col in ((1, r.on_1b), (2, r.on_2b), (3, r.on_3b)):
            if not col or col != col:
                continue
            ts = by_base.get(b, [])
            if any(_kind(t) != "BAT" for t in ts):
                continue                                   # 도루 · 폭투 등이 섞인 주자는 표에서 뺌
            dest = _dest(ts[-1], b) if ts else b
            for key in ((cls, b, outs), (cls, b, -1)):
                c = cnt.setdefault(key, {})
                c[dest] = c.get(dest, 0) + 1
    tab = {}
    for k, c in cnt.items():
        n = sum(c.values())
        tab[k] = ({v: c[v] / n for v in c}, n)
    return tab


def _move(tab, cls, base, outs, min_n=20):
    for key in ((cls, base, outs), (cls, base, -1)):
        if key in tab and tab[key][1] >= min_n:
            return tab[key][0]
    return {base: 1.0}


# ══════════════════════════════════════════════════════════════ 다시 굴리기(A) · 기대 실점(B)
def _re_table(d):
    pa = RE.pa_states(d, verbose=False)
    t = RE.re_table(pa, verbose=False)
    return t["RE"].reindex(range(24)).fillna(0.0).to_numpy()


def _st(outs, bases):
    if outs >= 3:
        return None
    return outs * 8 + (1 if 1 in bases else 0) + (2 if 2 in bases else 0) + (4 if 3 in bases else 0)


def build(d, box, verbose=True):
    """투구 표(한 시즌)와 박스스코어 → {"A": 실점별 표, "B": 도루 · 도루 실패 사건 표, "box": 투수 경기 표, "tab": 진루 확률}."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).reset_index(drop=True)
    d = d.assign(pitcher_code=_nc.code_str(d["pitcher_code"]).values)
    tab = transitions(d)
    REt = _re_table(d)
    recA, recB = [], []
    keycols = ["game_id", "game_date", "inning", "half", "field_team", "bat_team"]
    for (gid, inn, half), g in d.groupby(["game_id", "inning", "half"], sort=False):
        meta = g.iloc[0]
        reach = {}                     # 주자 이름 → (출루 타석 투수, 실책 출루 여부)
        disp = {}                      # 도루로 밀린 주자 → {가상 베이스: 확률}
        actual = {}                    # 실제 베이스(이름 → 1 · 2 · 3)
        outs_err = 0                   # 실책 출루 수(아웃이 됐어야 할 것)
        first = g.groupby("pa_no", sort=False).head(1).set_index("pa_no")
        for r in g.itertuples(index=False):
            texts = [r.runner_events_pre, r.runner_events, r.runner_moves]
            parts = _parts(texts)
            is_end = isinstance(r.pa_result, str) and r.pa_result != ""
            if not parts and not is_end:
                continue
            outs_now = int(r.outs) if r.outs == r.outs else 0
            # ── B: 도루 · 도루 실패의 기대 실점 변화(타석 시작 때 주자 배치 기준)
            st0 = first.loc[r.pa_no] if r.pa_no in first.index else r
            bases0 = {b for b, c in ((1, st0.on_1b), (2, st0.on_2b), (3, st0.on_3b)) if c and c == c}
            o0 = int(st0.outs) if st0.outs == st0.outs else 0
            for s, name, t in parts:
                k = _kind(t)
                if k in ("SB", "CS"):
                    before = set(bases0) | {s}
                    if k == "SB":
                        dest = _dest(t, s)
                        after = (before - {s}) | ({dest} if dest < 4 else set())
                        runs = 1.0 if dest == 4 else 0.0
                        so, sa = _st(o0, before), _st(o0, after)
                        if so is None:
                            # 같은 플레이에서 다른 주자의 도루 실패로 이미 3아웃(이중도루 실패시 진루, 2026 3건) — 이닝이 끝나
                            # 기대득점은 0, 홈인했으면 그 1점만(태그 플레이 3아웃 전 득점 인정 — 엔진 tp_ok). 예전엔 REt[None] 이
                            # 24칸 배열로 들어가 4부 시험(B 보정)이 멈췄음(10-12 고침).
                            dv = runs
                        else:
                            dv = (REt[sa] if sa is not None else 0.0) + runs - REt[so]
                        bases0 = after
                    else:
                        after = before - {s}
                        so, sa = _st(o0, before), _st(o0 + 1, after)
                        dv = 0.0 if so is None else (REt[sa] if sa is not None else 0.0) - REt[so]   # 이미 3아웃이면 변화 없음
                        bases0 = after
                        o0 += 1
                    recB.append({"game_id": gid, "game_date": meta.game_date, "pitcher_code": r.pitcher_code,
                                 "field_team": r.field_team, "종류": "도루" if k == "SB" else ("도루 실패" if "도루실패" in t else "견제사"),
                                 "주자": name, "출발": s, "기대실점변화": dv, "무관심": "무관심" in t})
            # ── A: 다시 굴리기
            cls = _class(r.pa_result) if is_end else None
            moved = set()
            for s, name, t in parts:
                k = _kind(t)
                dest = _dest(t, s)
                if k == "SB" and name not in disp:
                    disp[name] = {s: 1.0}
                if name in disp and k != "SB" and not (k == "BAT" and name in moved):
                    dist = disp[name]
                    if dest == 0:
                        dist = {0: 1.0}
                    elif k == "CS":
                        dist = {0: 1.0}
                    elif k == "VAR":
                        step = max(dest - s, 0)
                        dist = _merge({min(b + step, 4) if b > 0 else 0: p for b, p in dist.items()})
                    elif is_end and k == "BAT":
                        nd = {}
                        for b, p in dist.items():
                            if b in (0, 4):
                                nd[b] = nd.get(b, 0) + p
                                continue
                            for b2, q in _move(tab, cls, b, outs_now).items():
                                b2 = min(b2, dest) if b2 != 0 else 0        # 실제보다 앞서 가지 않게
                                nd[b2] = nd.get(b2, 0) + p * q
                        dist = nd
                    disp[name] = dist
                    if k == "BAT":
                        moved.add(name)
                if dest == 4:
                    if name in disp:
                        p_home = disp[name].get(4, 0.0)
                        resp = reach.get(name, (r.pitcher_code, False))
                        unearned = resp[1] or (outs_now + outs_err >= 3)
                        recA.append({"game_id": gid, "game_date": meta.game_date, "inning": inn, "half": half,
                                     "주자": name, "책임투수": resp[0], "field_team": r.field_team,
                                     "실제": 1.0, "도루없었다면": p_home, "도루덕": 1.0 - p_home,
                                     "자책": not unearned})
                        disp.pop(name, None)
                    actual.pop(name, None)
                elif dest == 0:
                    actual.pop(name, None)
                    disp.pop(name, None)
                else:
                    actual[name] = dest
            # 이번 타석에 이동 기록이 없는 밀린 주자 — 타격 결과로 밀려날 수 있음(가상 위치만)
            if is_end:
                for name, dist in list(disp.items()):
                    if name in moved:
                        continue
                    cap = actual.get(name, 3)
                    nd = {}
                    for b, p in dist.items():
                        if b in (0, 4):
                            nd[b] = nd.get(b, 0) + p
                            continue
                        for b2, q in _move(tab, cls, b, outs_now).items():
                            b2 = min(b2, cap) if b2 != 0 else 0
                            nd[b2] = nd.get(b2, 0) + p * q
                    disp[name] = nd
                bat = r.batter_name
                if cls in ("1B", "2B", "3B", "BB", "GO") or "출루" in r.pa_result:
                    err = ("실책" in r.pa_result) or ("타격방해" in r.pa_result)
                    reach[bat] = (r.pitcher_code, err)
                    if "실책" in r.pa_result and "출루" in r.pa_result:
                        outs_err += 1
                    if cls != "HR":
                        actual.setdefault(bat, {"2B": 2, "3B": 3}.get(cls, 1))
            # 대주자 교체 — 원래 주자의 출루 정보를 넘겨받음
            for sub in str(getattr(r, "subs", "") or "").split("|"):
                m = re.search(r"([123])루주자\s+(\S+)\s*:\s*대주자\s+(\S+)", sub)
                if m:
                    a, b = m.group(2), m.group(3)
                    if a in reach:
                        reach[b] = reach[a]
                    if a in disp:
                        disp[b] = disp.pop(a)
                    if a in actual:
                        actual[b] = actual.pop(a)
    A = pd.DataFrame(recA)
    B = pd.DataFrame(recB)
    bx = box.assign(pitcher_code=_nc.code_str(box["pcode"]).values)
    tm = d.groupby("pitcher_code")["field_team"].agg(lambda s: s.value_counts().index[0])
    bx["team"] = bx["pitcher_code"].map(tm).fillna(bx["team"])
    lab = _nc.labels(d, "pitcher")
    bx["name"] = bx["pitcher_code"].map(lab).fillna(bx["name"])
    if verbose:
        nsb = int((B["종류"] == "도루").sum()) if len(B) else 0
        print(f"도루 {nsb:,}(그중 무관심도루 {int(B['무관심'].sum()) if len(B) else 0}) · 도루 실패 {int((B['종류'] == '도루 실패').sum()) if len(B) else 0} · "
              f"견제사 {int((B['종류'] == '견제사').sum()) if len(B) else 0} · 도루한 주자의 실점 {len(A):,}"
              f" → 도루가 없었다면 들어왔을 확률 합 {A['도루없었다면'].sum():.3f} · 도루 덕 실점 {A['도루덕'].sum():.3f}"
              f"(그중 자책 {A.loc[A['자책'], '도루덕'].sum():.3f})" if len(A) else "")
    return {"A": A, "B": B, "box": bx, "tab": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in tab.items()}}


def _merge(d):
    out = {}
    for k, v in d.items():
        out[k] = out.get(k, 0) + v
    return out


# ══════════════════════════════════════════════════════════════ 표
def pitcher_table(built, min_outs=MIN_OUTS):
    """투수별 — 자책점 · 도루 보정 자책점(A · B) · 평균자책점."""
    bx, A, B = built["box"], built["A"], built["B"]
    g = (bx.groupby("pitcher_code").agg(투수=("name", "last"), 팀=("team", lambda s: s.value_counts().index[0]),
                                        경기=("game_id", "nunique"), 아웃=("outs", "sum"), 실점=("run", "sum"), 자책=("er", "sum")))
    a = A[A["자책"]].groupby("책임투수")["도루덕"].sum() if len(A) else pd.Series(dtype=float)
    a_all = A.groupby("책임투수")["도루덕"].sum() if len(A) else pd.Series(dtype=float)
    sb = B[B["종류"] == "도루"] if len(B) else B
    b = sb.groupby("pitcher_code")["기대실점변화"].sum() if len(sb) else pd.Series(dtype=float)
    n_sb = sb.groupby("pitcher_code").size() if len(sb) else pd.Series(dtype=float)
    g["허용 도루"] = n_sb.reindex(g.index).fillna(0).astype(int)
    g["A 도루 덕 실점"] = a_all.reindex(g.index).fillna(0.0)
    g["A 도루 덕 자책"] = a.reindex(g.index).fillna(0.0)
    g["B 도루 기대실점"] = b.reindex(g.index).fillna(0.0)
    ip = g["아웃"] / 3
    g["평균자책"] = 9 * g["자책"] / ip.replace(0, np.nan)
    g["A 보정 평균자책"] = 9 * (g["자책"] - g["A 도루 덕 자책"]) / ip.replace(0, np.nan)
    g["B 보정 평균자책"] = 9 * (g["자책"] - g["B 도루 기대실점"]) / ip.replace(0, np.nan)
    g["A 차이"] = g["A 보정 평균자책"] - g["평균자책"]
    g["B 차이"] = g["B 보정 평균자책"] - g["평균자책"]
    g["이닝"] = (g["아웃"] // 3).astype(int).astype(str) + "." + (g["아웃"] % 3).astype(int).astype(str)
    g = g[g["아웃"] >= min_outs].copy()
    for c in ("A 도루 덕 실점", "A 도루 덕 자책", "B 도루 기대실점"):
        g[c] = g[c].round(3)
    for c in ("A 차이", "B 차이"):                       # 차이는 반올림 전 값끼리 뺀 것
        g[c] = g[c].round(3)
    g["평균자책"] = _adj.kbo_frac(27 * g["자책"], g["아웃"])           # 11-22 — 실제 평균자책은 개수 분수 그대로(보정 값은 소수라 float)
    for c in ("평균자책", "A 보정 평균자책", "B 보정 평균자책"):
        g[c] = _kbo_round(g[c], 2)                       # 11-14 — 평균자책은 기록 규칙대로(셋째 자리에서 반올림, 5 는 올림)
    cols = ["투수", "팀", "경기", "이닝", "허용 도루", "실점", "자책", "평균자책", "A 도루 덕 자책", "A 보정 평균자책", "A 차이",
            "B 도루 기대실점", "B 보정 평균자책", "B 차이", "A 도루 덕 실점"]
    return g[cols].sort_values("A 차이").reset_index(drop=True)


def _kbo_round(s, d=2):
    """기록 규칙 9.21[주] 의 반올림 — `_4_adjusted.kbo_rate` 그대로(11-22 — 한 함수로). 판다스 round 는 5 를 짝수 쪽으로 보내 KBO 표기와 0.01 다를 수 있음."""
    return _adj.kbo_rate(s, d)


def cs_table(built, min_outs=MIN_OUTS):
    """도루 실패 · 견제사로 줄어든 기대 실점 — 투수별(따로 보는 셀)."""
    bx, B = built["box"], built["B"]
    g = bx.groupby("pitcher_code").agg(투수=("name", "last"), 팀=("team", lambda s: s.value_counts().index[0]), 아웃=("outs", "sum"), 자책=("er", "sum"))
    cs = B[B["종류"] != "도루"] if len(B) else B
    if not len(cs):
        return pd.DataFrame()
    c = cs.groupby(["pitcher_code", "종류"]).agg(n=("기대실점변화", "size"), v=("기대실점변화", "sum")).unstack(fill_value=0)
    for kind in ("도루 실패", "견제사"):
        g[kind] = c[("n", kind)].reindex(g.index).fillna(0).astype(int) if ("n", kind) in c.columns else 0
    g["줄어든 기대실점"] = c["v"].sum(axis=1).reindex(g.index).fillna(0.0)
    ip = g["아웃"] / 3
    g["평균자책"] = 9 * g["자책"] / ip.replace(0, np.nan)
    g["도루 실패 없었다면"] = 9 * (g["자책"] - g["줄어든 기대실점"]) / ip.replace(0, np.nan)
    g = g[g["아웃"] >= min_outs].copy()
    g["줄어든 기대실점"] = g["줄어든 기대실점"].round(3)
    g["평균자책"] = _adj.kbo_frac(27 * g["자책"], g["아웃"])           # 11-22 — 실제 평균자책은 개수 분수 그대로
    for col in ("평균자책", "도루 실패 없었다면"):
        g[col] = _kbo_round(g[col], 2)                   # 11-14 — 평균자책은 기록 규칙대로
    return g[["투수", "팀", "도루 실패", "견제사", "줄어든 기대실점", "평균자책", "도루 실패 없었다면"]].sort_values("줄어든 기대실점").reset_index(drop=True)


def agreement(pt):
    """두 방식이 투수별로 비슷한 보정을 내는가 → dict."""
    if len(pt) < 3:
        return {}
    a, b = pt["A 도루 덕 자책"], pt["B 도루 기대실점"]
    return {"투수": len(pt), "A 합": float(a.sum()), "B 합": float(b.sum()), "상관": float(np.corrcoef(a, b)[0, 1]),
            "평균 차이(B − A)": float((b - a).mean()), "차이 SD": float((b - a).std(ddof=1))}


# ══════════════════════════════════════════════════════════════ 시험 — 안 본 경기
def walk_forward(built, k=K_RATE, min_days=20):
    """날짜마다 전날까지의 자책 비율(그대로 · A 보정 · B 보정)로 그날 등판한 투수의 자책을 예측해 견줍니다 → dict.

    예측 = (전날까지 자책 + k × 리그 비율) ÷ (전날까지 아웃 + k) × 그날 아웃.  실제 = 그날 자책(박스스코어).
    보정 기록(A · B)은 리그 전체가 낮아지므로 (리그 자책 ÷ 리그 보정 자책) 을 곱해 수준을 맞춥니다 — 낮게 예측해서 생기는
    차이가 아니라 '누가 더 잘 막는 투수인가' 를 더 잘 가르는지만 봅니다.
    오차는 제곱오차, 개선은 날짜 군집 SE. 'A − 그대로' 가 양수(오차가 줄어듦)면 도루를 뺀 기록이 투수 실력을 더 잘 나타낸 것."""
    bx = built["box"].copy()
    A, B = built["A"], built["B"]
    a = (A[A["자책"]].groupby(["game_id", "책임투수"])["도루덕"].sum() if len(A) else pd.Series(dtype=float))
    sb = B[B["종류"] == "도루"] if len(B) else B
    b = sb.groupby(["game_id", "pitcher_code"])["기대실점변화"].sum() if len(sb) else pd.Series(dtype=float)
    idx = pd.MultiIndex.from_arrays([bx["game_id"], bx["pitcher_code"]])
    bx["erA"] = bx["er"] - a.reindex(idx).fillna(0.0).to_numpy()
    bx["erB"] = bx["er"] - b.reindex(idx).fillna(0.0).to_numpy()
    bx = bx.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    days = sorted(bx["game_date"].unique())
    cum = {}
    rows = []
    tot = {"o": 0.0, "er": 0.0, "erA": 0.0, "erB": 0.0}
    for i, day in enumerate(days):
        today = bx[bx["game_date"] == day]
        if i >= min_days and tot["o"] > 0:
            for r in today.itertuples(index=False):
                c = cum.get(r.pitcher_code, {"o": 0.0, "er": 0.0, "erA": 0.0, "erB": 0.0})
                pr = {}
                for key in ("er", "erA", "erB"):
                    lg = tot[key] / tot["o"]
                    # 수준 맞춤: 보정 기록은 전체가 낮아지므로 리그 자책 수준(그대로)으로 비율을 되돌림 — 순서(누가 더 잘 막나)만 비교
                    pr[key] = (c[key] + k * lg) / (c["o"] + k) * (tot["er"] / tot[key]) * r.outs
                rows.append({"game_date": day, "pitcher_code": r.pitcher_code, "투수": r.name, "아웃": r.outs, "실제": r.er,
                             "그대로": pr["er"], "A": pr["erA"], "B": pr["erB"]})
        for r in today.itertuples(index=False):
            c = cum.setdefault(r.pitcher_code, {"o": 0.0, "er": 0.0, "erA": 0.0, "erB": 0.0})
            for key, v in (("o", r.outs), ("er", r.er), ("erA", r.erA), ("erB", r.erB)):
                c[key] += v
                tot[key] += v
    t = pd.DataFrame(rows)
    if not len(t):
        return {"요약": pd.DataFrame(), "타석": t}
    for c in ("그대로", "A", "B"):
        t[f"e_{c}"] = (t["실제"] - t[c]) ** 2

    def gain(col_a, col_b):
        x = t[col_a] - t[col_b]
        s = x.groupby(t["game_date"]).agg(["sum", "size"])
        m = s["sum"].sum() / s["size"].sum()
        G = len(s)
        se = math.sqrt(G / max(G - 1, 1) * ((s["sum"] - s["size"] * m) ** 2).sum()) / s["size"].sum()
        return m, se

    rows = []
    for name, col in (("A 보정", "e_A"), ("B 보정", "e_B")):
        m, se = gain("e_그대로", col)
        rows.append({"비교": f"{name} − 그대로", "등판": len(t), "경기일": t["game_date"].nunique(),
                     "오차 그대로": t["e_그대로"].mean(), "오차 보정": t[col].mean(), "개선": m, "SE": se,
                     "개선÷SE": m / se if se > 0 else np.nan})
    return {"요약": pd.DataFrame(rows), "등판": t}


def verdict(wf, thresh=2.0):
    s = wf["요약"]
    if not len(s):
        return "평가할 등판이 없습니다."
    out = []
    for _, r in s.iterrows():
        z = r["개선÷SE"]
        if z >= thresh:
            v = "도루를 뺀 기록이 그날 자책을 더 잘 맞힘 → 도루는 투수 실력과 무관한 흔들림에 가깝다"
        elif z <= -thresh:
            v = "도루를 빼면 오히려 못 맞힘 → 도루 허용에도 투수 몫이 있다"
        else:
            v = "차이 구분 안 됨 → 도루를 빼도 빼지 않아도 투수 평가는 비슷하다"
        out.append(f"{r['비교']}: 제곱오차 개선 {r['개선']:+.4f} ± {r['SE']:.4f} ({z:+.3f} SE) — {v}")
    return "\n".join(out)


def run_all(built, team=None, base_dir=".", min_outs=MIN_OUTS):
    pt = pitcher_table(built, min_outs)
    cs = cs_table(built, min_outs)
    os.makedirs(base_dir, exist_ok=True)
    pt.to_csv(os.path.join(base_dir, "도루보정_자책점.csv"), index=False, encoding="utf-8-sig")
    if len(cs):
        cs.to_csv(os.path.join(base_dir, "도루보정_도루실패.csv"), index=False, encoding="utf-8-sig")
    return {"투수": pt, "팀": pt[pt["팀"] == team] if team else pt, "도루실패": cs, "일치": agreement(pt)}

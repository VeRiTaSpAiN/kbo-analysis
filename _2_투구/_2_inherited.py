"""
승계 주자 — 물려준 주자 · 물려받은 주자 · 조정 자책점 (2026-11-15 사용자)
====================================================================================================
무엇을 묻나
  ① 구원투수가 물려받은 주자를 얼마나 들여보냈나(승계 주자 실점률), 앞 투수는 뒤 투수 덕을 얼마나 봤나.
  ② 조정 자책점 — 공식 기록은 주자를 내보낸 투수에게 그 실점을 줍니다(9.16⒢). 사용자: "2아웃 1루에 두고 교체됐는데 바뀐 투수가
     홈런을 맞았으면 사실상 바뀐 투수의 실점". → 교체 순간의 칸(아웃 × 그 주자의 베이스)마다 책임을 정함(`RULE`, 11-15 사용자 — A = 내려간 투수, B = 받은 투수):
        A 책임   무사 2루 · 무사 3루 · 1사 2루 · 1사 3루            (득점 확률 0.44 이상 — 들어올 주자를 남기고 내려감)
        B 책임   2사 1루                                          (0.13 — 받은 투수가 들여보낸 것)
        애매     무사 1루 · 1사 1루 · 2사 2루 · 2사 3루  (0.25 ~ 0.41) → **그 주자가 무엇으로 홈에 들어왔나**로 가름:
                 홈런 · 2루타 · 3루타로 들어오면 B, 그 밖(단타 · 희생플라이 · 땅볼 · 밀어내기 · 폭투 · 보크 · 실책 · 도루)이면 A.
                 폭투 같은 것으로 들어온 점수는 "폭투가 아니었어도 그 뒤에 들어왔을 것" 으로 봄(사용자) — 그래서 B 가 크게 맞은 것으로 치지 않음.
     실점 하나는 통째로 한 투수에게(정수 — 재생 타점과 같은 방식). 투수가 여러 번 바뀌면 교체마다 차례로 판단(그때 그 실점을 지고 있는 투수 → 새 투수).
     예전 방식(득점 확률이 기준 `th` 이하면 받은 투수)도 `inherited(W, th=…)` 로 남겨 둠.

주자 추적(`walk`) — 반이닝마다 주자 하나 = 한 줄
  출루 타석 · 그때 투수(책임 투수) · 실책/타격방해 출루 여부 · 베이스 이동(문자중계 주자 문구) · 대주자 교체 · 끝(득점/아웃/남음) · 그때 투수
  교체(같은 반이닝에서 투수가 바뀜)마다 루상 주자 한 명 = 한 줄(`승계`): 베이스 · 아웃 · 내보낸 투수 · 물려준 투수 · 받은 투수 · 그 뒤 득점했나.
  타석 시작마다 루상 주자 한 명 = 한 번(`기회`) → 베이스 × 아웃 득점 확률 표(`score_prob`).

자책 여부(옮기는 실점에 대해서만 — `_2_steal_er` 와 같은 근사, 규칙 9.16 의 핵심)
  비자책 = 그 주자가 실책 · 타격방해로 출루했거나, 득점 전에 (아웃 + 실책 출루)가 이미 3 이상. 그 밖은 자책.
  조정 자책 = 공식 자책(기록판) − 넘긴 자책 + 받은 자책. 조정 실점도 같은 식(자책 여부와 무관하게 전부).

통계적으로 짚을 점
  - 득점 확률은 '그 베이스 · 그 아웃의 주자가 그 반이닝에 득점한 비율'(5시즌 합, 다른 주자 배치는 안 나눔). 잘린 반이닝(끝내기 등)은 표에서 뺌.
  - 애매한 칸은 득점한 플레이 하나만 봅니다 — 받은 투수가 2루타를 맞아 3루에 보내고 희생플라이로 들어온 점수는 A 몫으로 남습니다(들어온 플레이가 희생플라이).
  - 확률로 나누는 방식(소수)도 같이 계산해 둠(`분수`).
  - 막아 준 승계 주자(득점 확률이 높았는데 안 들어옴)는 실점이 아니라 자책을 옮길 것이 없음 — 승계 주자 실점률 표로만 봅니다.
  - 자책 판정은 근사 — 포일 · 실책으로 한 베이스 더 간 주자의 자책 재구성(9.16⒟)은 하지 않습니다.
"""

import re

import numpy as np
import pandas as pd

import _3_kbo_offense as K
import _1_namecheck as _nc
from _3_reach_runs import _reach_base, SEP

TH = None                     # 예전 방식(득점 확률 기준 하나) — None 이면 아래 RULE 을 씀
# 11-15 사용자 — 교체 순간 (베이스, 아웃) → 책임: "A" 내려간 투수 · "B" 받은 투수 · "?" 애매(들어온 플레이가 장타 · 홈런이면 B, 아니면 A)
RULE = {(2, 0): "A", (3, 0): "A", (2, 1): "A", (3, 1): "A", (1, 2): "B", (1, 0): "?", (1, 1): "?", (2, 2): "?", (3, 2): "?"}
BIG = ("HR", "2B", "3B")      # 애매한 칸에서 받은 투수 책임이 되는 결과(그 주자가 이 타석 결과로 홈인)
MOVE = re.compile(r"^\s*([123])루주자\s+(.+?)\s*:\s*(.+?)\s*$")
_PINCH = re.compile(r"^([123])루주자\s+(?P<old>.+?)\s*:\s*대주자\s+(?P<new>.+?)\s*\(으\)로 교체")
SB_KEYS = ("도루로", "이중도루로", "무관심도루로", "이중도루 실패시")
CS_KEYS = ("도루실패", "견제사")
VAR_KEYS = ("폭투", "포일", "보크", "실책", "다른주자수비", "주루방해", "재치")
BASE_KO = {1: "1루", 2: "2루", 3: "3루"}
OUT_KO = {0: "무사", 1: "1사", 2: "2사"}
TEAM = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "히어로즈"}
POST = ("3333", "4444", "5555", "6666", "7777")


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


def _kind(text):
    if any(k in text for k in SB_KEYS):
        return "SB"
    if any(k in text for k in CS_KEYS):
        return "CS"
    if any(k in text for k in VAR_KEYS):
        return "VAR"
    return "BAT"


def walk(d, verbose=True):
    """투구 표(정규시즌, 여러 시즌 가능) → dict
    "주자"  주자 하나 = 한 줄      "승계"  교체 × 루상 주자 = 한 줄      "기회"  타석 시작 × 루상 주자(베이스 · 아웃 · 득점)
    "이동"  주자 이동 사건(도루 · 진루 — 대주자 평가용)      "대주자" 대주자 교체 = 한 줄"""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).reset_index(drop=True)
    pa = K.pa_table(d.copy(), verbose=False)
    P = {(g, n): (e, k3, c, t, b, bc, o) for g, n, e, k3, c, t, b, bc, o in
         zip(pa.game_id, pa.pa_no, pa.evt, pa.d3k_reached, pa.result_core, pa.pa_result, pa.batter_name, pa.batter_code, pa.bat_order)}
    last = d.groupby("game_id")[["inning", "half"]].last()
    last_half = set(zip(last.index, last.inning, last.half))
    pcode = _nc.code_str(d["pitcher_code"]).values
    d = d.assign(pc_=pcode)
    toks, hand, opp, moves, pinch = [], [], [], [], []
    for (gid, inn, half), g in d.groupby(["game_id", "inning", "half"], sort=False):
        open_, base = {}, {}                 # 이름 → 주자 번호 / 이름 → 베이스
        n0, h0, o0, pending = len(toks), len(hand), len(opp), []
        cur_p, cur_pa, outs_err, n_out = None, None, 0, 0
        season = str(g.season.iloc[0])[:4]

        def _sub(old, new, b, r):
            if old not in open_:
                return False
            i = open_.pop(old)
            open_[new] = i
            base[new] = base.pop(old, b)
            toks[i]["대주자"] = new
            pinch.append({"game_id": gid, "season": season, "이닝": int(inn), "half": half, "pa_no": r.pa_no, "주자번호": i,
                          "팀": r.bat_team, "원래": old, "대주자": new, "베이스": base[new], "아웃": int(r.outs),
                          "점수차": int((r.home_score - r.away_score) * (1 if half == "B" else -1)), "이동위치": len(moves)})
            return True

        for r in g.itertuples(index=False):
            # 투수 교체 — 루상 주자를 새 투수가 물려받음
            if cur_p is not None and r.pc_ != cur_p and open_:
                st = sum(1 << (b - 1) for b in set(base.get(nm, 0) for nm in open_) if b)
                for nm, i in open_.items():
                    hand.append({"game_id": gid, "season": season, "이닝": int(inn), "half": half, "pa_no": r.pa_no, "주자번호": i,
                                 "던진팀": r.field_team, "주자": nm, "베이스": base.get(nm, 0), "아웃": int(r.outs), "주자배치": st,
                                 "내보낸투수": toks[i]["책임투수"], "준투수": cur_p, "받은투수": r.pc_, "받은투수이름": r.pitcher_name})
            cur_p = r.pc_
            # 타석 시작 — 루상 주자의 (베이스, 아웃)
            if r.pa_no != cur_pa:
                cur_pa = r.pa_no
                for nm, i in open_.items():
                    if base.get(nm):
                        opp.append((i, base[nm], int(r.outs)))
            sb = r.subs if isinstance(r.subs, str) else ""
            for part in sb.split(SEP):
                m = _PINCH.match(part.strip())
                if m and not _sub(m.group("old").strip(), m.group("new").strip(), int(m.group(1)), r):
                    pending.append((m.group("old").strip(), m.group("new").strip(), int(m.group(1))))
            parts = _parts([r.runner_events_pre, r.runner_events, r.runner_moves])
            is_end = isinstance(r.pa_result, str) and r.pa_result != ""
            if not parts and not is_end:
                continue
            q = P.get((gid, r.pa_no)) if is_end else None
            evt = q[0] if q else "-"
            new_i = None
            if q is not None and evt != "HR":
                b = _reach_base(q[0], q[1], q[2], q[3])
                if b:
                    err = ("실책" in q[3] and "출루" in q[3]) or ("타격방해" in q[3]) or evt in ("ROE", "CI")
                    toks.append({"game_id": gid, "season": season, "이닝": int(inn), "half": half, "pa_no": r.pa_no,
                                 "공격팀": r.bat_team, "던진팀": r.field_team, "code": _nc.code_str([q[5]])[0], "주자": q[4],
                                 "타순": q[6], "출루결과": evt, "출루베이스": int(b), "실책출루": bool(err),
                                 "책임투수": r.pc_, "끝": "남음", "끝투수": "", "끝pa": np.nan, "자책": False, "대주자": ""})
                    new_i = len(toks) - 1
                    open_[q[4]] = new_i                    # 같은 줄의 '1루주자 타자 : 2루까지 진루'(송구 · 실책 사이 더 감)를 받도록 먼저 올림
                    base[q[4]] = int(b)
                    if evt == "ROE" or ("실책" in q[3] and "출루" in q[3]):
                        outs_err += 1
                else:
                    n_out += 1
            seen_nm = set()
            for s, nm, t in parts:
                dest = _dest(t, s)
                k = _kind(t)
                i = open_.get(nm)
                if i is None:
                    continue
                if i == new_i and k == "BAT":
                    k = "REACH"                            # 출루한 그 플레이에서 타자 본인이 더 간 것 — 진루 확률 표에는 안 넣음
                moves.append((i, r.pa_no, s, dest, k, evt, int(r.outs), r.pc_))
                seen_nm.add(nm)
                if dest == 4:
                    open_.pop(nm)
                    base.pop(nm, None)
                    toks[i].update(끝="득점", 끝투수=r.pc_, 끝pa=r.pa_no,
                                   자책=not (toks[i]["실책출루"] or (int(r.outs) + outs_err >= 3)))
                elif dest == 0:
                    open_.pop(nm)
                    base.pop(nm, None)
                    toks[i].update(끝="아웃", 끝투수=r.pc_, 끝pa=r.pa_no)
                    n_out += 1
                else:
                    base[nm] = dest
            if is_end:                                    # 타석이 끝났는데 이동 문구가 없는 주자 = 제자리(진루 확률 표 · 대주자 평가용)
                for nm, i in open_.items():
                    if nm not in seen_nm and base.get(nm) and i != new_i:
                        moves.append((i, r.pa_no, base[nm], base[nm], "BAT", evt, int(r.outs), r.pc_))
            pending = [(a, b, c) for a, b, c in pending if not _sub(a, b, c, r)]
        cut = ((gid, inn, half) in last_half) and n_out < 3
        for i in range(n0, len(toks)):
            toks[i]["잘림"] = cut
    T = pd.DataFrame(toks)
    T["주자번호"] = np.arange(len(T))
    H = pd.DataFrame(hand)
    if len(H):
        H = H.merge(T[["주자번호", "끝", "끝투수", "자책", "실책출루", "잘림", "code"]], on="주자번호", how="left")
        H["득점"] = (H["끝"] == "득점").astype(int)
    O = pd.DataFrame(opp, columns=["주자번호", "베이스", "아웃"]).merge(T[["주자번호", "끝", "잘림", "season"]], on="주자번호", how="left")
    O = O[O["아웃"] < 3]
    O["득점"] = (O["끝"] == "득점").astype(int)
    M = pd.DataFrame(moves, columns=["주자번호", "pa_no", "출발", "도착", "종류", "타석결과", "아웃", "투수"])
    M["순서"] = np.arange(len(M))
    Pn = pd.DataFrame(pinch)
    if verbose:
        print(f"주자 {len(T):,}명 · 투수 교체 때 루상에 있던 주자 {len(H):,}명(그 뒤 득점 {int(H['득점'].sum()) if len(H) else 0:,}) · 대주자 교체 {len(Pn):,}번")
    return {"주자": T, "승계": H, "기회": O, "이동": M, "대주자": Pn}


def score_prob(W, by_season=False):
    """베이스 × 아웃 득점 확률 — 타석 시작 때 그 자리에 있던 주자가 그 반이닝에 득점한 비율(잘린 반이닝 제외)."""
    o = W["기회"]
    o = o[~o["잘림"].fillna(False).astype(bool)]
    keys = (["season"] if by_season else []) + ["베이스", "아웃"]
    t = o.groupby(keys)["득점"].agg(["mean", "size"]).reset_index().rename(columns={"mean": "득점확률", "size": "기회"})
    return t


def prob_map(W):
    t = score_prob(W)
    return {(int(b), int(o)): float(p) for b, o, p in zip(t["베이스"], t["아웃"], t["득점확률"])}


def score_play(W):
    """득점한 주자마다 홈에 들어온 플레이 — {주자번호: (타석 결과, 종류)}. 종류 BAT = 타격, 그 밖 = 도루 · 폭투 · 실책 등."""
    M = W["이동"]
    m = M[M["도착"] == 4].groupby("주자번호").tail(1)
    return {i: (e, k) for i, e, k in zip(m["주자번호"], m["타석결과"], m["종류"])}


def inherited(W, th=TH, rule=None):
    """승계 줄에 교체 순간 득점 확률 · 칸 책임 · 조정 뒤 그 실점을 지는 투수를 붙임. 반환 (승계 표, 실점 이동 표).
    th 를 주면 예전 방식(확률이 th 이하면 받은 투수), 아니면 `RULE`(rule 로 바꿀 수 있음)."""
    rule = RULE if rule is None else rule
    pm = prob_map(W)
    sp = score_play(W)
    H = W["승계"].copy()
    H["확률"] = [pm.get((int(b), int(o)), np.nan) for b, o in zip(H["베이스"], H["아웃"])]
    H["칸 책임"] = [rule.get((int(b), int(o)), "A") for b, o in zip(H["베이스"], H["아웃"])]
    big = {i for i, (e, k) in sp.items() if k == "BAT" and e in BIG}
    H["들어온 플레이"] = [(sp.get(i, ("", ""))[0] if sp.get(i, ("", ""))[1] == "BAT" and sp.get(i, ("", ""))[0] != "-" else "타격 밖(폭투 · 도루 · 실책 등)") if s_ == 1 else ""
                     for i, s_ in zip(H["주자번호"], H["득점"])]
    H = H.sort_values(["주자번호", "pa_no"]).reset_index(drop=True)
    rows = []
    for i, g in H[H["득점"] == 1].groupby("주자번호", sort=False):
        holder = g["내보낸투수"].iloc[0]
        frac = {holder: 1.0}
        for r in g.itertuples(index=False):
            if th is not None:
                to_b = r.확률 == r.확률 and r.확률 <= th
            else:
                c = rule.get((int(r.베이스), int(r.아웃)), "A")
                to_b = c == "B" or (c == "?" and i in big)
            if to_b:
                holder = r.받은투수
            p = r.확률 if r.확률 == r.확률 else 1.0     # 분수: 지금 지고 있는 몫의 (1 − 확률)이 받은 투수에게
            give = {k: v * (1 - p) for k, v in frac.items()}
            frac = {k: v * p for k, v in frac.items()}
            frac[r.받은투수] = frac.get(r.받은투수, 0) + sum(give.values())
        f0 = g.iloc[0]
        rows.append({"주자번호": i, "game_id": f0["game_id"], "season": f0["season"], "던진팀": f0["던진팀"],
                     "공식": f0["내보낸투수"], "조정": holder, "자책": bool(f0["자책"]),
                     "첫교체확률": f0["확률"], "첫교체베이스": int(f0["베이스"]), "첫교체아웃": int(f0["아웃"]), "첫교체 칸 책임": f0["칸 책임"],
                     "들어온 플레이": f0["들어온 플레이"], "장타 · 홈런": i in big, "분수": frac})
    return H, pd.DataFrame(rows)


def rule_table(W, rule=None):
    """칸마다 — 득점 확률 · 책임 · (첫 교체가 그 칸인) 승계 주자 · 득점 · 그중 받은 투수 몫이 된 실점(5시즌)."""
    rule = RULE if rule is None else rule
    H, mv = inherited(W, th=None, rule=rule)
    H = H[~H["잘림"].fillna(False).astype(bool)]
    f = H.groupby("주자번호", sort=False).head(1)
    mv = mv.assign(옮김=mv["공식"] != mv["조정"])
    rows = []
    for (b, o), g in f.groupby(["베이스", "아웃"]):
        m = mv[(mv["첫교체베이스"] == b) & (mv["첫교체아웃"] == o)]
        c = rule.get((int(b), int(o)), "A")
        rows.append({"교체 상황": f"{OUT_KO.get(int(o), o)} {BASE_KO.get(int(b), b)}", "득점 확률": g["확률"].iloc[0],
                     "책임": {"A": "A(내려간 투수)", "B": "B(받은 투수)", "?": "애매 — 장타 · 홈런으로 들어오면 B"}[c],
                     "승계 주자": len(g), "득점": int(g["득점"].sum()), "그중 장타 · 홈런으로": int(m["장타 · 홈런"].sum()),
                     "받은 투수 몫이 된 실점": int(m["옮김"].sum()), "_o": int(o), "_b": int(b)})
    return pd.DataFrame(rows).sort_values(["_o", "_b"]).drop(columns=["_o", "_b"]).reset_index(drop=True)


def pitcher_table(W, box, names, th=TH, min_outs=60, rule=None):
    """투수 × 시즌 — 승계 주자(받음 · 들여보냄 · 기대) · 물려준 주자(남김 · 뒤에서 들어옴) · 조정 실점/자책/평균자책.
    box = `_2_kbo_pitching.build_boxscores`(game_id · pcode · outs · run · er), names = {코드: 표시 이름}."""
    H, mv = inherited(W, th, rule)
    H = H[~H["잘림"].fillna(False).astype(bool)] if len(H) else H
    first = H.groupby(["주자번호", "받은투수"], sort=False).head(1)
    got = first.groupby(["season", "받은투수"]).agg(승계주자=("득점", "size"), 승계득점=("득점", "sum"), 기대=("확률", "sum")).reset_index().rename(columns={"받은투수": "pcode"})
    lf = H.groupby(["주자번호", "준투수"], sort=False).head(1)
    left = lf.groupby(["season", "준투수"]).agg(남긴주자=("득점", "size"), 남긴득점=("득점", "sum"), 남긴기대=("확률", "sum")).reset_index().rename(columns={"준투수": "pcode"})
    box = box[~box["game_id"].astype(str).str[:4].isin(POST)]
    b = box.assign(pcode=_nc.code_str(box["pcode"]).values, season=box["game_id"].astype(str).str[-4:], team=box["team"].map(TEAM).fillna(box["team"]))
    t = b.groupby(["season", "pcode"]).agg(팀=("team", "last"), 경기=("game_id", "nunique"), 아웃=("outs", "sum"), 실점=("run", "sum"), 자책=("er", "sum")).reset_index()
    t = t.merge(got, on=["season", "pcode"], how="left").merge(left, on=["season", "pcode"], how="left")
    for c, col, w in (("실점_넘김", "공식", None), ("실점_받음", "조정", None), ("자책_넘김", "공식", "자책"), ("자책_받음", "조정", "자책")):
        m = mv[mv["공식"] != mv["조정"]] if len(mv) else mv
        if w and len(m):
            m = m[m[w]]
        s = m.groupby(["season", col]).size().rename(c).reset_index().rename(columns={col: "pcode"}) if len(m) else pd.DataFrame(columns=["season", "pcode", c])
        t = t.merge(s, on=["season", "pcode"], how="left")
    num = ["승계주자", "승계득점", "기대", "남긴주자", "남긴득점", "남긴기대", "실점_넘김", "실점_받음", "자책_넘김", "자책_받음"]
    t[num] = t[num].fillna(0)
    t["조정실점"] = t["실점"] - t["실점_넘김"] + t["실점_받음"]
    t["조정자책"] = t["자책"] - t["자책_넘김"] + t["자책_받음"]
    inn = t["아웃"] / 3
    t["평균자책"] = (t["자책"] * 9 / inn).where(inn > 0)
    t["조정평균자책"] = (t["조정자책"] * 9 / inn).where(inn > 0)
    t["차"] = t["조정평균자책"] - t["평균자책"]
    t["승계실점률%"] = (t["승계득점"] / t["승계주자"] * 100).where(t["승계주자"] > 0)
    t["승계−기대"] = t["승계득점"] - t["기대"]
    t["남긴−기대"] = t["남긴득점"] - t["남긴기대"]
    t["투수"] = t["pcode"].map(names).fillna(t["pcode"])
    t["이닝"] = (t["아웃"] // 3).astype(int).astype(str) + np.where(t["아웃"] % 3 > 0, " " + (t["아웃"] % 3).astype(int).astype(str) + "/3", "")
    for c in ("승계주자", "승계득점", "남긴주자", "남긴득점", "실점_넘김", "실점_받음", "자책_넘김", "자책_받음", "조정실점", "조정자책"):
        t[c] = t[c].astype(int)
    return t[t["아웃"] >= 0].reset_index(drop=True), H, mv


def prob_matrix(W):
    """득점 확률 3 × 3 표(행 = 아웃, 열 = 베이스) + 기회 수."""
    t = score_prob(W)
    a = t.pivot(index="아웃", columns="베이스", values="득점확률").rename(index=OUT_KO, columns=BASE_KO)
    n = t.pivot(index="아웃", columns="베이스", values="기회").rename(index=OUT_KO, columns=BASE_KO)
    return a, n


def threshold_table(W, ths=(0.20, 0.26, 0.30, 0.35, 0.42, 0.50, 0.65)):
    """기준마다 — 받은 투수 몫이 되는 상황(득점 확률이 기준 이하인 칸) · 5시즌 동안 옮겨지는 실점 수(그중 자책).
    (득점한 승계 주자의 실점이 옮겨지는 것 = 그 주자가 거친 교체 가운데 득점 확률이 기준 이하인 것이 하나라도 있음.)"""
    pm = prob_map(W)
    H = W["승계"]
    H = H[H["득점"] == 1]
    p = pd.Series([pm.get((int(b), int(o)), np.nan) for b, o in zip(H["베이스"], H["아웃"])], index=H.index)
    g = pd.DataFrame({"p": p, "i": H["주자번호"], "자책": H["자책"].astype(bool)}).groupby("i").agg(p=("p", "min"), 자책=("자책", "first"))
    rows = []
    for th in ths:
        mv = g[g["p"] <= th]
        cells = sorted(((q, f"{OUT_KO[o]} {BASE_KO[b]}") for (b, o), q in pm.items() if q <= th and o < 3), reverse=True)
        rows.append({"기준": th, "옮기는 실점": len(mv), "그중 자책": int(mv["자책"].sum()), "승계 주자 실점 중 %": len(mv) / max(len(g), 1) * 100,
                     "받은 투수 몫이 되는 교체 상황": " · ".join(c for _, c in cells)})
    return pd.DataFrame(rows)


def persistence(t, min_ir=20):
    """승계 주자를 기대보다 막는 것이 다음 시즌에도 이어지나 — (승계 득점 − 기대) ÷ 승계 주자 의 시즌 간 상관."""
    z = t[t["승계주자"] >= min_ir].assign(r=lambda x: (x["승계득점"] - x["기대"]) / x["승계주자"])
    z = z.assign(nx=(z["season"].astype(int) + 1).astype(str))
    zz = z.merge(z, left_on=["pcode", "nx"], right_on=["pcode", "season"], suffixes=("", "_n"))
    return (float(zz["r"].corr(zz["r_n"])) if len(zz) > 2 else np.nan), len(zz)

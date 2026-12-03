"""
2027 시즌 노트북(7번 `_7_season_2027` · 8번 `_8_season_2027_w`) — 다음 경기 · 다음 10경기 예측 · 예측 기록 · 복기 · 채점
=====================================================================================================================
2026-10-15 사용자 설계. 3번(2026 복기용)과 같은 엔진(`_4_season_sim` — 확정 타자 규칙 · 손별 좌우 · 홈 · 맞대결 · 리그 진루 전이)에
**선수 개인 주루 · 도루**(`_4_season_run`)를 더함. 두 노트북의 차이는 주루 능력의 시즌 무게뿐(설정 `RUN_W`):
  7번 = 그 시즌까지 3시즌 1 : 1 : 1(예전 방식),  8번 = 2027 : 2026 : 2025 = 2 : 0.75 : 0.5(2026 시험에서 고른 비율)

날짜는 넣지 않음(사용자 10-15) — '지금까지 수집된 기록 전부' 로 예측, 예측한 경기는 '기준 경기(수집된 마지막 LG 경기) 다음 j번째 LG 경기'.
경기 전에 아는 것만 씀 — 상대 · 홈/원정 · 선발(발표 전이면 로테이션 예상), 라인업은 직전 경기(2026 시험: 직전 경기가 실제와 가장 잘 맞음,
자리 일치 5.1 / 9 · 선수 7.2 / 9), 그 시즌 경기가 없으면 전년도 시즌 자리별 최다(엔트리 안). 불펜 = 구원 빈도 순(엔트리 안).
"""

import os
import re
import time

import numpy as np
import pandas as pd

import _4_season_run as RS
import _4_season_sim as SS
import _4_ver as VER          # 10-24 — 저장 키 판 번호(모듈 파일 전체 대신)


# ============================================================ 1. 이름 · 엔트리
def find_code(name, pa, seasons, team=None, kind="타자"):
    """이름 → 코드. '이름(코드)' 면 그 코드. 최근 시즌부터 찾고, 팀을 주면 그 팀 기록을 먼저. 못 찾거나 동명이인이면 (None, 이유)."""
    m = re.match(r"^\s*(.+?)\s*\((\d+)\)\s*$", str(name))
    if m:
        return int(m.group(2)), None
    col, nc, tc = (("pitcher_code", "pitcher_name", "field_team") if kind == "투수" else ("batter_code", "batter_name", "bat_team"))
    for s in seasons:
        x = pa[pa.season == s]
        for cond in ((x[tc] == team) & (x[nc] == name), x[nc] == name) if team else (x[nc] == name,):
            c = x[cond][col].value_counts()
            if len(c) == 1:
                return int(c.index[0]), None
            if len(c) > 1:
                return int(c.index[0]), f"{name} 동명이인 {list(c.index)} — '이름(코드)' 로"
    return None, f"{name} 기록 없음"


def team_recent(pa, team, seasons, n_games=30):
    """그 팀이 최근 n경기(가장 최근 시즌부터)에 쓴 투수 · 타자 코드."""
    for s in seasons:
        x = pa[(pa.season == s) & ((pa.bat_team == team) | (pa.field_team == team))]
        if len(x):
            ids = list(dict.fromkeys(x.sort_values(["game_date", "game_id"]).game_id))[-n_games:]
            y = x[x.game_id.isin(ids)]
            return (sorted(set(y[y.field_team == team].pitcher_code.astype(int))),
                    sorted(set(y[y.bat_team == team].batter_code.astype(int))))
    return [], []


def build_entry(ENTRY, pa, seasons, teams):
    """엔트리(이름) → 코드. 팀 목록이 비어 있으면 그 팀이 최근 30경기에 쓴 선수(가장 최근 시즌). 반환 (엔트리, 메모)."""
    ent, notes = {}, []
    for t in teams:
        e = ENTRY.get(t) or {}
        if not e.get("투수") and not e.get("타자"):
            p, b = team_recent(pa, t, seasons)
            ent[t] = {"투수": p, "타자": b}
            notes.append(f"{t}: 엔트리 비어 있음 → 최근 30경기 선수(투수 {len(p)} · 타자 {len(b)})")
            continue
        ent[t] = {"투수": [], "타자": []}
        for kind in ("투수", "타자"):
            for nm in e.get(kind, []):
                c, why = find_code(nm, pa, seasons, t, kind)
                if c is None:
                    notes.append(f"{t} {kind} {why}"); continue
                if why:
                    notes.append(f"{t} {kind} {why}")
                ent[t][kind].append(c)
    return ent, notes


# ============================================================ 2. 라인업 · 로테이션 · 불펜
def cut_before(pa, before):
    """그 날짜 **전** 타석만(12-01 사용자 — 아래 함수들이 표 전체에서 '마지막 경기'를 찾던 것을 날짜 전으로). before 가 None 이면 표 그대로(지금까지와 같음)."""
    return pa if before is None else pa[pa.game_date < str(before)[:10]]


def last_game(pa, team, season, before=None):
    pa = cut_before(pa, before)
    x = pa[(pa.season == season) & ((pa.bat_team == team) | (pa.field_team == team))]
    if not len(x):
        return None
    return x.sort_values(["game_date", "game_id"]).game_id.iloc[-1]


def slot_most(pa, team, season, allowed=None, before=None):
    """그 시즌 그 팀 타순 자리별 최다 선발(allowed 안에서, 겹치지 않게) — 빈 자리는 선발 많은 남은 선수. before = 그 날짜 전 타석만(12-01)."""
    pa = cut_before(pa, before)
    x = pa[(pa.season == season) & (pa.bat_team == team)].sort_values(["game_id", "pa_no"])
    st = x.groupby(["game_id", "bat_order"]).batter_code.first().reset_index()
    if allowed is not None:
        st = st[st.batter_code.isin(set(allowed))]
    cnt = st.groupby(["bat_order", "batter_code"]).size().sort_values(ascending=False)
    slot, used = {}, set()
    for (o, c), _ in cnt.items():
        o, c = int(o), int(c)
        if 1 <= o <= 9 and o not in slot and c not in used:
            slot[o] = c; used.add(c)
    rest = [int(c) for c in st[~st.batter_code.isin(used)].batter_code.value_counts().index]
    for o in range(1, 10):
        if o not in slot and rest:
            slot[o] = rest.pop(0)
    return [slot.get(o) for o in range(1, 10)]


def predict_lineup(pa, team, season, prior, allowed=None, before=None):
    """그 시즌 경기가 있으면 직전 경기 라인업(엔트리에 없는 선수는 그 자리 시즌 최다로 바꿈), 없으면 전년도 시즌 자리별 최다.
    before(12-01 사용자) = 그 날짜 전 타석만 봄(지난 시즌을 날짜별로 다시 굴릴 때 뒤 날짜 경기가 '직전 경기'가 되지 않게). None 이면 표 전체(지금까지와 같음)."""
    pa = cut_before(pa, before)
    g = last_game(pa, team, season)
    if g is None:
        return slot_most(pa, team, prior, allowed), "전년도 자리별 최다"
    lu = SS.actual_side(pa, g, team)[0]
    if allowed is not None and any(c not in set(allowed) for c in lu):
        ok = set(allowed)
        alt = slot_most(pa, team, season, allowed) + [c for c in allowed]
        out = []
        for c in lu:                                     # 엔트리에 없는 선수 → 그 시즌 자리별 최다(엔트리 안) 중 아직 안 쓴 선수
            if c in ok and c not in out:
                out.append(c)
            else:
                out.append(next((x for x in alt if x is not None and x not in out and x not in lu), None))
        lu = out
    return lu, "직전 경기"


def rotation(pa, team, seasons, n=5, allowed=None, given=None, ent=None, temp=None, before=None):
    """그 팀 선발 순서(다음 선발 = 맨 앞) — 늘 n(5)명이 되게 채움(10-24 사용자: 5인 로테이션, 같은 선발은 5경기마다).
    ① given(코드 목록, 설정 `ROTATION`)이 있으면 그 순서 먼저.
    ①-2 (11-29 사용자) 그 팀의 그 시즌 기록이 없을 때(개막 전)만 — 엔트리에 있는 임시선수코드_2027.csv 의 역할 '선발' 새 선수(temp `_csv`), 파일(엔트리) 순서대로.
    ② 그 팀의 그 시즌(seasons[0]) 선발 기록이 있으면: 최근 n 명(오래전에 던진 사람부터) — 엔트리(allowed)에 있는 투수만, 모자라면 엔트리 안에서 그 시즌 선발 등판이 많은 순(예전과 같음).
       그 시즌 선발 기록이 없으면(개막 전 — 11-29 사용자): 전년도(다음 시즌) 정규시즌 선발 등판 많은 순, 같으면 마지막 선발 등판이 늦은 쪽 먼저(엔트리 안).
    ③ 엔트리에 있는 기록 없는 새 선발 — temp(`_4_live_ind.Temp`, 7번 임시 선수)의 역할이 '선발'인 투수(NEW_PLAYERS 역할, 안 적으면 외국인만 선발 — 아시아쿼터 · 국내 · 신인은 역할 모름이라 자동 순서에 안 넣음, 12-01 사용자).
    ④ 그래도 모자라면 엔트리 밖 국내 투수: 올해(seasons[0]) 그 팀 최근 30경기 안 선발(등판 날만 등록되는 5선발 등) → 전년도(seasons[1]) 그 팀 마지막 30경기 안 선발
       (시즌 중 방출된 투수는 빠짐), 그 30경기 안 선발 많이 한 순(같으면 최근 순). 외국인 · 아시아쿼터는 명단 밖이면 채우지 않음(팀에 있으면 보통 1군 — 10-24 사용자),
       올해 다른 팀 명단(ent 의 다른 팀 투수)에 있거나 올해 마지막 등판이 다른 팀인 투수도 뺌."""
    pa = cut_before(pa, before)                               # 12-01 사용자 — before = 그 날짜 전 타석만(None 이면 표 전체 — 지금까지와 같음)
    out = [int(c) if c is not None else None for c in given] if given else []      # None = 이름을 못 찾은 투수(그 경기는 예상에서 빠짐)
    ok = (lambda c: True) if not allowed else (lambda c: c in set(allowed))
    opening = not seasons or not len(pa[(pa.season == seasons[0]) & (pa.field_team == team)])   # 11-29 — 그 팀의 그 시즌 기록이 없음(개막 전)
    if temp is not None and opening:                           # ①-2 11-29 사용자 — 개막 전에만 CSV '선발' 새 선수를 기록 있는 선발보다 먼저(시즌 중은 예전대로 — 11-29 검토 셋)
        for c in (allowed or []):
            if len(out) >= n:
                break
            if c is not None and int(c) in temp._csv and temp.can_start(c) and int(c) not in out:
                out.append(int(c))
    for i, s in enumerate(seasons):
        x = pa[(pa.season == s) & (pa.field_team == team)].sort_values(["game_date", "game_id", "pa_no"])
        if not len(x):
            continue
        st = x.groupby("game_id", sort=False).pitcher_code.first().astype(int)
        if i > 0:                                              # 11-29 사용자 — 그 시즌 선발 기록 없음(개막 전): 전년도 선발 등판 많은 순 · 같으면 마지막 선발이 늦은 쪽
            cnt = st.value_counts()
            last_i = {int(c): j for j, c in enumerate(st)}
            for c in sorted(cnt.index, key=lambda c: (-cnt[c], -last_i[int(c)])):
                if len(out) >= n:
                    break
                if ok(int(c)) and int(c) not in out:
                    out.append(int(c))
            break
        rec = []
        for c in reversed(list(st)):
            if ok(c) and c not in out and c not in rec:
                rec.append(c)
            if len(out) + len(rec) == n:
                break
        out += list(reversed(rec))
        for c in st.value_counts().index:
            if len(out) >= n:
                break
            if ok(int(c)) and int(c) not in out:
                out.append(int(c))
        break
    if temp is not None and len(out) < n:
        for c in (allowed or []):
            if c is not None and temp.can_start(c) and int(c) not in out:      # 11-29 — 역할 빈칸(모름)인 CSV 투수는 안 넣음
                out.append(int(c))
            if len(out) >= n:
                break
    if len(out) < n:
        out += _fill_starters(pa, team, seasons, n - len(out), set(out), ent)
    return out


N_FILL_GAMES = 30       # ③ 엔트리 밖 선발로 채울 때 보는 그 팀 경기 수(올해 최근 · 전년도 마지막)


def _fill_starters(pa, team, seasons, k, have, ent=None):
    """`rotation` ④ — 엔트리 밖 국내 선발 k 명. 올해 최근 30경기 → 전년도 마지막 30경기, 외국인 · 아시아쿼터 · 다른 팀으로 간 투수 뺌."""
    import _4_season_pit as SP
    other = {int(c) for t, v in (ent or {}).items() if t != team for c in (v or {}).get("투수", [])}
    cur = pa[pa.season == seasons[0]] if seasons else pa.iloc[:0]
    if len(cur):
        last = cur.sort_values(["game_date", "game_id", "pa_no"]).groupby("pitcher_code").field_team.last()
        other |= {int(c) for c, t in last.items() if t != team}
    out = []
    for s in list(seasons)[:2]:
        x = pa[(pa.season == s) & (pa.field_team == team)].sort_values(["game_date", "game_id", "pa_no"])
        if not len(x):
            continue
        st = x.groupby("game_id", sort=False).pitcher_code.first().astype(int).iloc[-N_FILL_GAMES:]
        cnt = st.value_counts()
        last_i = {int(c): i for i, c in enumerate(st)}
        nm = x.groupby("pitcher_code").pitcher_name.last()
        for c in sorted(cnt.index, key=lambda c: (-cnt[c], -last_i[int(c)])):
            c = int(c)
            if len(out) >= k:
                return out
            if c not in have and c not in other and c not in out and SP.pitcher_group(nm.get(c, ""), s) == "국내":
                out.append(c)
    return out


def pen_of(S, team, starter, allowed=None):
    """불펜 후보 — 구원 빈도 순(전년도 + 올해), 기록 있는 투수, 엔트리 안."""
    fr = S["freq"]
    cand = [(int(v), int(p)) for (t, p), v in fr.items() if t == team and int(p) != starter
            and (allowed is None or int(p) in set(allowed))]
    return [p for _, p in sorted(cand, reverse=True) if p in S["V"]["pit"]]


# ============================================================ 3. 경기 굴리기
def play(SEA, S, RR, my, opp, home, my_lu, opp_lu, my_sp, opp_sp, ent, n, seed=0, mode="bullpen"):
    """한 경기(LG 쪽 my) — RunSim 으로 n번. 반환 (결과 r, 원정 Side, 홈 Side)."""
    ms = SS.Side(my, my_lu, my_sp, pen_of(S, my, my_sp, ent.get(my, {}).get("투수") or None))
    os_ = SS.Side(opp, opp_lu, opp_sp, pen_of(S, opp, opp_sp, ent.get(opp, {}).get("투수") or None))
    a, h = (os_, ms) if home else (ms, os_)
    r = RS.run_game(RS.make_sim(SEA, S, seed, RR), a, h, mode, n)
    return r, a, h


def dist_txt(x):
    d = np.bincount(x); c = d.cumsum() / d.sum()
    return f"{x.mean():.3f} (중앙 {int(np.searchsorted(c, .5))}, 80 % {int(np.searchsorted(c, .1))}~{int(np.searchsorted(c, .9))})"


def next10(SEA, S, RR, ent, schedule, first=None, n=10000, my="LG", log=print, given_rot=None):
    """다음 경기들 — schedule = [(상대, 홈 여부), …], first = dict(우리선발, 상대선발)(이름 · 발표된 첫 경기만).
    양 팀 선발은 로테이션을 이어서(첫 경기는 first 가 있으면 그것), 라인업은 직전 경기(없으면 전년도 자리별 최다).
    반환 (경기 표, 타자 합, 주루 합, 투수 합, 원자료)."""
    pa, ss = SEA.pa, [SEA.season, SEA.prior_season]
    given_rot = given_rot or {}
    rot = {t: rotation(pa, t, ss, allowed=ent.get(t, {}).get("투수") or None, given=given_rot.get(t), ent=ent)
           for t in {my} | {o for o, _ in schedule}}
    used = {t: 0 for t in rot}
    rows, bat, run, pit, raw = [], {}, {}, {}, []
    for i, (opp, home) in enumerate(schedule):
        def nxt(t):
            r_ = rot.get(t) or [None]
            c = r_[used[t] % len(r_)]; used[t] += 1
            return c
        msp, osp = nxt(my), nxt(opp)
        if i == 0 and first:
            if first.get("우리선발"):
                msp = find_code(first["우리선발"], pa, ss, my, "투수")[0] or msp
            if first.get("상대선발"):
                osp = find_code(first["상대선발"], pa, ss, opp, "투수")[0] or osp
        nm = SEA.names
        no_rec = [nm.get(c, c) for c in (msp, osp) if c is None or c not in S["V"]["pit"]]
        if no_rec:                                       # 사용자 10-15: 기록 없는 선발이 나오는 경기는 예상에서 뺌
            rows.append({"경기": i + 1, "상대": opp, "홈": "홈" if home else "원정", "LG 선발": nm.get(msp, msp),
                         "상대 선발": nm.get(osp, osp), "LG 득점": "— 제외(기록 없는 선발: " + ", ".join(map(str, no_rec)) + ")",
                         "LG 실점": "", "승 %": np.nan, "라인업": ""})
            if log:
                log(f"  {i + 1}/{len(schedule)} {opp} — 기록 없는 선발이라 뺌")
            continue
        mlu, how_m = predict_lineup(pa, my, SEA.season, SEA.prior_season, ent.get(my, {}).get("타자") or None)
        olu, how_o = predict_lineup(pa, opp, SEA.season, SEA.prior_season, ent.get(opp, {}).get("타자") or None)
        r, a, h = play(SEA, S, RR, my, opp, home, mlu, olu, msp, osp, ent, n, seed=i)
        mk, ok = ("home", "away") if home else ("away", "home")
        w, l = (r[mk] > r[ok]).mean(), (r[mk] < r[ok]).mean()
        rows.append({"경기": i + 1, "상대": opp, "홈": "홈" if home else "원정",
                     "LG 선발": nm.get(msp, msp), "상대 선발": nm.get(osp, osp),
                     "LG 득점": dist_txt(r[mk]), "LG 실점": dist_txt(r[ok]), "승 %": round(w / max(w + l, 1e-9) * 100, 2),
                     "라인업": f"LG {how_m} · 상대 {how_o}"})
        raw.append({"경기": i + 1, "상대": opp, "홈": home, "우리선발": msp, "상대선발": osp, "LG라인업": mlu, "상대라인업": olu,
                    "득점": r[mk], "실점": r[ok]})
        side = h if home else a
        for x in SS.bat_lines(r["bat"][mk], side.lineup, nm).to_dict("records"):
            b = bat.setdefault(x["code"], {"선수": x["선수"], "경기": 0, "타석": 0.0, "안타": 0.0, "홈런": 0.0, "볼넷·사구": 0.0, "삼진": 0.0})
            b["경기"] += 1
            for k in ("타석", "안타", "홈런", "볼넷·사구", "삼진"):
                b[k] += x[k]
        for c, d in r["run"].items():
            if c in side.lineup:
                z = run.setdefault(c, {"선수": nm.get(c, c), "도루 시도": 0.0, "도루 성공": 0.0, "득점": 0.0})
                z["도루 시도"] += d.get("sb_try", (0, 0))[1]; z["도루 성공"] += d.get("sb_safe", (0, 0))[1]; z["득점"] += d.get("득점", (0, 0))[1]
        team_of = {p: my for p in [side.starter] + list(side.pen)}
        for x in SS.pit_lines(r, nm, team_of).to_dict("records"):
            if x["팀"] != my:
                continue
            z = pit.setdefault(x["code"], {"투수": x["투수"], "등판": 0.0, "이닝": 0.0, "실점": 0.0, "피안타": 0.0, "삼진": 0.0})
            z["등판"] += x["등판확률"]
            for k in ("이닝", "실점", "피안타", "삼진"):
                z[k] += x[k]
        if log:
            log(f"  {i + 1}/{len(schedule)} {opp} ({'홈' if home else '원정'})")
    f = lambda d, by: pd.DataFrame(d.values()).sort_values(by, ascending=False) if d else pd.DataFrame()
    return pd.DataFrame(rows), f(bat, "타석"), f(run, "도루 시도"), f(pit, "이닝"), raw


# ============================================================ 4. 예측 기록 · 채점
def save_log(path, rows):
    """예측 기록 쌓기 — 같은 (기준 경기, 단계, 순번)은 새것으로 바꿈."""
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        key = set(zip(new["기준경기"], new["단계"], new["순번"].astype(str)))
        old = old[[k not in key for k in zip(old["기준경기"], old["단계"], old["순번"].astype(str))]]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")
    return new


def log_rows(base_gid, stage, raw, n, notebook):
    t = time.strftime("%Y-%m-%d %H:%M", time.localtime())
    out = []
    for x in raw:
        out.append({"저장시각": t, "노트북": notebook, "기준경기": base_gid, "단계": stage, "순번": x["경기"], "상대": x["상대"],
                    "홈": int(bool(x["홈"])), "우리선발": x["우리선발"], "상대선발": x["상대선발"],
                    "LG라인업": " ".join(str(c) for c in x["LG라인업"]), "상대라인업": " ".join(str(c) for c in x["상대라인업"]),
                    "예상득점": round(float(np.mean(x["득점"])), 3), "예상실점": round(float(np.mean(x["실점"])), 3),
                    "승률": round(float((x["득점"] > x["실점"]).mean() / max((x["득점"] != x["실점"]).mean(), 1e-9)), 4),
                    "득점분포": "|".join(str(int(v)) for v in np.bincount(x["득점"])),
                    "실점분포": "|".join(str(int(v)) for v in np.bincount(x["실점"])), "n": n})
    return out


def score_log(L, pa, season, my="LG"):
    """예측 기록 L 을 실제와 맞춤 — 기준 경기 다음 순번째 LG 경기(그 시즌), 상대가 같을 때만. 로그점수 = log P(실제 득점) + log P(실제 실점)."""
    g = pa[(pa.season == season) & ((pa.home_team == my) | (pa.away_team == my))].drop_duplicates("game_id") \
        .sort_values(["game_date", "game_id"]).reset_index(drop=True)
    pos = {gid: i for i, gid in enumerate(g.game_id)}
    rows = []
    for x in L.to_dict("records"):
        b = x["기준경기"]
        j = (pos[b] if b in pos else -1) + int(x["순번"])
        if j >= len(g):
            continue
        row = g.iloc[j]
        home = row.home_team == my
        opp = row.away_team if home else row.home_team
        if opp != x["상대"]:
            continue
        a, o = (row.final_home_score, row.final_away_score) if home else (row.final_away_score, row.final_home_score)
        def lp(dist, y):
            c = np.array([float(v) for v in str(dist).split("|")])
            return float(np.log(max(c[int(y)] / c.sum() if int(y) < len(c) else 0.0, 1e-3)))
        win = 1.0 if a > o else (0.0 if a < o else np.nan)
        pw = float(x["승률"])
        rows.append({**{k: x[k] for k in ("노트북", "기준경기", "단계", "순번", "상대")}, "날짜": row.game_date,
                     "예상득점": float(x["예상득점"]), "실제득점": int(a), "예상실점": float(x["예상실점"]), "실제실점": int(o),
                     "승률": pw, "승": win, "브라이어": (pw - win) ** 2 if win == win else np.nan,
                     "로그점수": lp(x["득점분포"], a) + lp(x["실점분포"], o)})
    return pd.DataFrame(rows)


# ============================================================ 5. 복기(수집된 그 시즌 LG 경기) — 3번과 같은 방식, 엔진만 개인 주루
def review_game(SEA, row, entry, n, RR_of, seed=0, X_of=None):
    """3번 `SS.one_game` 과 같은 구성(경기 전 불펜 반영 · 선발만 · 복기) — RunSim 으로.
    X_of(날짜, S) 를 주면 개인 · 팀 · 구장 값(`_4_season_ind.extras`, 3번 — 리그 평균 대신)."""
    my = SEA.cfg["MY_TEAM"]
    S = SEA.state(row.game_date)
    RR = RR_of(row.game_date)
    X = X_of(row.game_date, S) if X_of else None
    st = row.stadium if X_of else None
    out = {"game_id": row.game_id, "날짜": row.game_date, "원정": row.away_team, "홈": row.home_team, "구장": row.stadium,
           "실제_원정": int(row.final_away_score), "실제_홈": int(row.final_home_score), "메모": []}
    a, na = SS.pregame_side(SEA, S, row.game_id, row.away_team, entry)
    h, nh = SS.pregame_side(SEA, S, row.game_id, row.home_team, entry)
    out["메모"] += na + nh
    for mode in ("bullpen", "starter"):
        r = RS.run_game(RS.make_sim(SEA, S, seed, RR, X, st), a, h, mode, n)
        out[mode] = SS._pack(SEA, r, a, h, row, my)
        out[mode]["주루"] = r["run"]                       # {코드: {항목: (기회, 성공)}} 경기당 평균
        out[mode]["중앙값"] = _med_pack(r, a, h)           # 선수별 경기당 중앙값(경기별 선수 표, 사용자 10-15)
    a2, na2 = SS.postgame_side(SEA, S, row.game_id, row.away_team)
    h2, nh2 = SS.postgame_side(SEA, S, row.game_id, row.home_team)
    out["메모"] += na2 + nh2
    r = RS.run_game(RS.make_sim(SEA, S, seed + 1, RR, X, st), a2, h2, "actual", n)
    out["actual"] = SS._pack(SEA, r, a2, h2, row, my)
    out["actual"]["주루"] = r["run"]
    out["actual"]["중앙값"] = _med_pack(r, a2, h2)
    B, P, inn = SS.actual_lines(SEA.pa, row.game_id)
    out["실제_타자"], out["실제_투수"], out["실제_이닝"] = B, P, inn
    return out


def review_season(SEA, entry, n, folder, RR_of, tag, upto=None, log=print, X_of=None):
    """그 시즌 수집된 LG 경기마다 복기(경기마다 저장 — 코드 · 설정 · 주루 무게 · 그 경기 전날까지 자료가 같으면 저장한 결과).
    upto = 앞에서부터 몇 경기까지만(3번 5부 — 한 경기만 볼 때, 7부와 같은 저장 결과를 씀)."""
    G = SEA.games if upto is None else SEA.games.head(upto)
    import _4_season_ind as IND
    ch = SS.key("판", VER.code(SS, RS, "_4_live", IND if X_of else None))      # 10-24 — 파일 전체 대신 판 번호(`_4_ver`)
    cfg = tuple(sorted(SEA.cfg.items()))
    ek = SS.key(sorted((t, tuple(v["투수"]), tuple(v["타자"])) for t, v in entry.items()))
    res, new = [], 0
    for i, row in enumerate(G.itertuples(index=False)):
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
        k = SS.key(ch, cfg, ek, tag, row.game_id, n, fp)
        k = VER.carry(folder, f"복기_{row.game_id}", k, row.game_id)     # 10-24 — 규칙에 안 걸리는 경기는 지난 결과를 새 열쇠로
        out, hit = SS.cached(folder, f"복기_{row.game_id}", k, lambda: review_game(SEA, row, entry, n, RR_of, i * 7, X_of))
        new += (not hit)
        res.append(out)
        if log and (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(G)}경기 (새로 계산 {new})")
    if log:
        log(f"{len(G)}경기 끝 — 새로 계산 {new}")
    return res


def _med_pack(r, a, h):
    """RS.run_game 의 중앙값 → {코드: {항목: 중앙값}} (양 팀 선발 9명, 타순 자리 기준)."""
    out = {}
    for kk, side in (("away", a), ("home", h)):
        m = r["bat_med"][kk]
        for i, c in enumerate(side.lineup):
            if c is None:
                continue
            d = dict(zip(RS.BAT_STATS, m[i])); d.update(r["run_med"].get(c, {}))
            out[int(c)] = d
    return out


# ============================================================ 5-2. 경기별 선수 성적(3번 7부, 사용자 10-15 — LG 타자, 경기 전 · 복기 · 실제)
BAT_COLS = ("타석", "안타", "2루타", "홈런", "볼넷·사구", "삼진", "도루시도", "도루성공", "득점")


def _raw_runs(raw_dir, gid):
    """원본(네이버) 기록의 선수별 득점 {코드: 득점} — 마지막 이닝의 누적 라인업 표."""
    import gzip
    import json
    try:
        d = json.load(gzip.open(os.path.join(raw_dir, f"{gid}.json.gz"), "rt", encoding="utf-8"))
    except Exception:
        return {}
    inn = d.get("innings") or {}
    keys = sorted((k for k in inn if str(k).isdigit() and isinstance(inn[k], dict) and inn[k].get("homeLineup")), key=int)
    if not keys:
        return {}
    last, out = inn[keys[-1]], {}
    for side in ("homeLineup", "awayLineup"):
        for x in (last.get(side) or {}).get("batter") or []:
            try:
                out[int(x["pcode"])] = out.get(int(x["pcode"]), 0) + int(x.get("run") or 0)
            except (KeyError, TypeError, ValueError):
                pass
    return out


def _sim_bat(g, mode, my):
    """그 방식의 LG 선발 9명 — 경기당 **중앙값**(n 경기 각각의 그 선수 기록의 중앙값, 사용자 10-15)."""
    b = g[mode]["타자"]; b = b[b.팀 == my]
    med = g[mode].get("중앙값") or {}
    rows = {}
    for r in b.to_dict("records"):
        c = int(r["code"]); m = med.get(c, {})
        rows[c] = {"타순": r["타순"], "선수": r["선수"], **{k: m.get(k, np.nan) for k in BAT_COLS}}
    return rows


def game_batter_table(SEA, res, OPS, raw_dir, my="LG"):
    """경기마다 LG 타자 — 경기 전 예상(불펜 반영) · 복기(실제 운용) · 실제를 한 줄에. 한 행 = 한 경기 한 선수.
    예상 · 복기 = 그 방식 라인업에 든 선수(경기당 평균, 대타 · 교체 없음), 실제 = 그 경기에 타석이 있거나 도루 · 득점한 선수(교체 포함).
    예상 · 복기는 **경기당 중앙값**(그 경기를 n번 굴린 각각의 그 선수 기록 — 정수 — 의 중앙값). 도루 = 2루 도루 + 3루 도루, 시도 · 성공.
    실제 득점은 원본 기록(라인업 표), 실제 도루는 주루 기회 표(`RS.opps_by_date`)."""
    ops = OPS[OPS.item.isin(["sb_try", "sb_safe", "sb2_try", "sb2_safe"]) & (OPS.team == my) & OPS.code.notna()].copy()
    ops["item"] = ops.item.str.replace("sb2_", "sb_")                  # 2루 · 3루 도루 합침
    ops["code"] = ops.code.astype(int)
    ops = ops.groupby(["d", "code", "item"]).ok.sum().to_dict()      # sb_try: 기회 중 시도한 수 · sb_safe: 시도 중 성공한 수
    rows = []
    for g in res:
        gid, d = g["game_id"], str(g["날짜"]).replace("-", "")
        opp = g["원정"] if g["홈"] == my else g["홈"]
        pre, rev = _sim_bat(g, "bullpen", my), _sim_bat(g, "actual", my)
        x = SEA.pa[(SEA.pa.game_id == gid) & (SEA.pa.bat_team == my) & SEA.pa.oc.notna()]
        act = {}
        for c, q in x.groupby("batter_code"):
            o = q.oc
            act[int(c)] = {"선수": SEA.names.get(int(c), q.batter_name.iloc[0]), "타순": int(q.bat_order.iloc[0]),
                           "타석": len(q), "안타": int(o.isin(["1Bi", "1B", "2B", "3B", "HR", "4B"]).sum()), "2루타": int((o == "2B").sum()),
                           "홈런": int(o.isin(["HR", "4B"]).sum()), "볼넷·사구": int(o.isin(["BB", "HBP", "IBB"]).sum()),
                           "삼진": int(o.isin(["K", "K1B"]).sum())}
        runs = _raw_runs(raw_dir, gid)
        codes = list(dict.fromkeys(list(pre) + list(rev) + list(act)))
        for c in codes:
            a = act.setdefault(c, {"선수": SEA.names.get(c, str(c)), "타석": 0, "안타": 0, "2루타": 0, "홈런": 0, "볼넷·사구": 0, "삼진": 0})
            a["도루시도"], a["도루성공"] = int(ops.get((d, c, "sb_try"), 0)), int(ops.get((d, c, "sb_safe"), 0))
            a["득점"] = int(runs.get(c, 0))
            ref = pre.get(c) or rev.get(c) or a
            r = {"날짜": g["날짜"], "상대": opp, "홈": "홈" if g["홈"] == my else "원정", "game_id": gid, "code": c,
                 "선수": ref["선수"], "예상 타순": (pre.get(c) or {}).get("타순"), "실제 타순": a.get("타순")}
            for lab, src in (("예상", pre.get(c)), ("복기", rev.get(c)), ("실제", a)):
                for k in BAT_COLS:
                    r[f"{lab} {k}"] = (src or {}).get(k, np.nan) if lab != "실제" else src.get(k, 0)
            rows.append(r)
    return pd.DataFrame(rows)


# ============================================================ 6. ① LG 최적 라인업 — 수비 위치는 '주로 뛴 자리'만(사용자 10-15)
def eligibility(LU, date, codes, min_pos=5, min_share=0.10):
    """원본 선발 라인업(LU — 3시즌)에서 그 경기 전까지 그 자리 선발이 min_pos 경기 이상이면서 그 선수 선발의 min_share 이상인 자리만.
    **지명타자도 같은 기준**(사용자 10-15: 박해민은 2024 ~ 26 지명타자 선발 0 — 예전 '지명타자는 누구나' 는 틀림).
    예: 홍창기 중견수 15경기(선발의 3 %) → 안 됨, 우익수만."""
    d = str(date).replace("-", "")[:8]
    x = LU[(LU.날짜 < d) & LU.code.isin(codes) & (LU.pos.isin([0, 2, 3, 4, 5, 6, 7, 8, 9]))]
    c = x.groupby(["code", "pos"]).size()
    tot = x.groupby("code").size()
    el = {int(k): set() for k in codes}
    for (k, p), n in c.items():
        if n >= min_pos and n >= min_share * tot[k]:
            el[int(k)].add(int(p))
    return el


def _combos(cands, el, cap=20000):
    """수비 8자리 + 지명타자 모두 '그 자리를 맡을 수 있는' 선수로 채운 9명 조합 — {frozenset: {자리: 코드}}."""
    order = sorted([2, 3, 4, 5, 6, 7, 8, 9, 0], key=lambda p: sum(p in el[c] for c in cands))
    out = {}

    def bt(i, used, asg):
        if len(out) >= cap:
            return
        if i == len(order):
            out.setdefault(frozenset(used), dict(asg)); return
        for c in cands:
            if c not in used and order[i] in el[c]:
                bt(i + 1, used | {c}, {**asg, order[i]: c})
    bt(0, frozenset(), {})
    return out


# ============================================================ 6-2. 최적 라인업(3번 9부와 같은 방식 — 마르코프 정확 계산, 리그 진루 전이)
def optimal_lineup(SEA, S, LU, cands, opp, opp_sp, opp_pen, home, top_k=3, min_pos=5, date="9999-12-31", min_share=0.10):
    """후보(코드) 중 수비 위치를 채우는 9명 + 9! 타순 — 기대득점 최대. 반환 dict(타순, 위치, 기대득점, 분포) 또는 None.
    주의: 마르코프 계산은 리그 진루 전이라 개인 주루는 고르는 데 들어가지 않음(시뮬레이션 쪽에서만)."""
    import _4_season_lineup as SL
    M = SL.markov_tables(SEA)
    s_share = float(SEA.prior.pitcher_role.eq("선발").mean()) if len(SEA.prior) else 0.57
    cands = [c for c in cands if SS.has_rec(S, c, "b")]
    vec = SL.batter_vectors(SEA, S, cands, opp_sp, opp_pen, home, s_share, opp)
    mats = {c: SL.player_matrix(v, M) for c, v in vec.items()}
    el = eligibility(LU, date, cands, min_pos, min_share)
    C = _combos(cands, el)
    if not C:
        return None
    quick = sorted(((SL.runs_of([mats[c] for c in sorted(k, key=lambda c: -vec[c][SL.OB].sum())]), k) for k in C), key=lambda t: -t[0])
    best = None
    for _, k in quick[:top_k]:
        nine = list(k)
        o, r = SL.best_order([mats[c] for c in nine])
        if best is None or r > best[1]:
            best = ([nine[i] for i in o], r, C[k])
    d = SL.run_dist([mats[c] for c in best[0]])
    return {"타순": best[0], "위치": {v: k for k, v in best[2].items()}, "기대득점": best[1], "분포": d, "조합수": len(C)}

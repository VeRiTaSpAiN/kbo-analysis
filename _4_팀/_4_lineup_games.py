"""
2번 노트북 5 · 6 · 7부 — 정해 둔 LINEUP 대신 **실제 경기 선발 라인업**으로 (11-16 사용자)
=========================================================================================
사용자 11-16 「코드9는 실제 경기들로 확인 · 코드11도 다양한 라인업으로 비교 · 실제 경기들로 · 코드12 이것도 실제 경기 라인업 여러개」,
「실제 5시즌 시즌별로 실제 라인업 결과로 각각 확인」, 「오스틴이 선발인 경기만」, 「시즌 끝 기준 그대로」.

- 라인업 = 원본(네이버) 기록의 선발 9명 · 타순(`_4_season_lineup.raw_lineups` — 정규시즌만, 포스트시즌 · 5위 결정전 뺌).
- 선수 실력 = 그 시즌 끝 기준 엔진 재료(`_4_lineup_study.Study` — 2번 1부와 같음). 라인업만 경기마다 바뀝니다.
- 같은 9명 · 같은 순서인 경기는 한 번만 계산하고 경기 수만큼 무게를 줍니다(결과는 경기마다 계산한 것과 같음).
"""
import numpy as np
import pandas as pd

import _4_lineup_study as LS

TEAM_CODE = {"LG": "LG", "한화": "HH", "KIA": "HT", "두산": "OB", "롯데": "LT", "삼성": "SS", "SSG": "SK", "NC": "NC", "KT": "KT", "히어로즈": "WO"}


def game_lineups(LU, team, season):
    """원본 선발 라인업 표(`raw_lineups`) → {game_id: (코드 9개 타순대로)} — 그 팀 · 그 시즌 정규시즌, 9명 다 있는 경기만."""
    x = LU[(LU.season.astype(str) == str(season)) & (LU.팀코드 == TEAM_CODE.get(team, team))
           & (LU.game_id.astype(str).str[:4] == str(season))]                 # 정규시즌 game_id 는 날짜로 시작(포스트시즌 3333 · 4444 · 5555 · 7777 · 5위 결정전 6666 은 뺌)
    out = {}
    for g, y in x.sort_values("타순").groupby("game_id"):
        if len(y) == 9 and sorted(y.타순) == list(range(1, 10)):
            out[g] = tuple(int(c) for c in y.code)
    return dict(sorted(out.items()))


def _uniq(lineups):
    """같은 라인업끼리 묶음 → [(라인업, 경기 수)]."""
    s = pd.Series(list(lineups.values())).value_counts()
    return [(tuple(k), int(v)) for k, v in s.items()]


def slot_visits(ST, lineups):
    """경기마다 실제 선발 9명 · 타순의 개인화 마르코프 타석 상황 분포를 타순 자리마다 합친 것 — (9, 24) · 경기 수 · 서로 다른 라인업 수.
    한 경기 안의 분포(자리마다 타석-가중)를 경기마다 같은 무게로 더함."""
    acc, n = np.zeros((9, 24)), 0
    for lu, k in _uniq(lineups):
        vis = np.asarray(LS.Study.visits(ST.mats(ST.vectors(list(lu))), list(lu)), float)[:, :24]
        acc += k * vis / np.maximum(vis.sum(1, keepdims=True), 1e-12)
        n += k
    return acc / max(n, 1), n, len(_uniq(lineups))


def starters_by_slot(lineups, names):
    """타순 자리마다 선발로 가장 많이 선 선수(이름 · 경기 수)."""
    rows = []
    for i in range(9):
        s = pd.Series([lu[i] for lu in lineups.values()]).value_counts()
        rows.append(f"{names.get(int(s.index[0]), s.index[0])}({int(s.iloc[0])})" if len(s) else "")
    return rows


def target_slots(ST, lineups, target, innings=False):
    """TARGET 이 선발인 경기마다 — 나머지 8명은 그 경기 순서 그대로, TARGET 만 1 ~ 9번에 넣은 정확 계산 기대득점 · 득점권 타석 비율.
    반환 표: 경기 · 실제 자리 · 자리(1 ~ 9) · 경기당득점 · 득점권타석% (+ innings 면 1 ~ 9회 기대득점)."""
    bases = np.arange(24) % 8
    rows = []
    games = {g: lu for g, lu in lineups.items() if target in lu}
    by_set = {}
    for g, lu in games.items():
        by_set.setdefault(tuple(sorted(lu)), []).append(g)
    for codes9, gs in by_set.items():
        V = ST.vectors(list(codes9))
        EX = ST.exact(V, ST.RR, ST.X)                  # 9명이 같으면 순서만 바꿔 다시 씀
        M = ST.mats(V)
        memo = {}
        for g in gs:
            lu = list(games[g]); cur = lu.index(target) + 1
            others = [c for c in lu if c != target]
            for slot in range(9):
                order = others[:slot] + [target] + others[slot:]
                key = tuple(order)
                if key not in memo:
                    vis = LS.Study.visits(M, order)
                    sp = vis[slot][(bases & 0b110) > 0].sum() / max(vis[slot].sum(), 1e-12)
                    r = {"경기당득점": float(EX.expected(order)[0]), "득점권타석%": float(sp * 100)}
                    if innings:
                        r.update({f"{i + 1}회": float(v) for i, v in enumerate(LS.Study.by_inning(EX, order))})
                    memo[key] = r
                rows.append({"game_id": g, "실제 자리": cur, "자리": slot + 1, **memo[key]})
    return pd.DataFrame(rows)


def slot_summary(T):
    """`target_slots` 표 → 자리마다 평균 · 실제 자리 대비 차(± 경기 사이 2SE) · 그 자리가 가장 좋았던 경기 수 · 실제로 그 자리에 선 경기 수."""
    if not len(T):
        return pd.DataFrame()
    w = T.pivot(index="game_id", columns="자리", values="경기당득점")
    cur = T.drop_duplicates("game_id").set_index("game_id")["실제 자리"].reindex(w.index)
    base = np.array([w.loc[g, c] for g, c in cur.items()])
    d = w.sub(base, axis=0)
    best = w.idxmax(axis=1)
    out = pd.DataFrame({"경기당득점": w.mean(), "시즌144": w.mean() * 144,
                        "실제 자리 대비(시즌144)": d.mean() * 144,
                        "± 2SE": 2 * d.std(ddof=1) / np.sqrt(len(d)) * 144 if len(d) > 1 else np.nan,
                        "득점권타석%": T.groupby("자리")["득점권타석%"].mean(),
                        "가장 좋은 경기": best.value_counts().reindex(range(1, 10), fill_value=0),
                        "실제로 선 경기": cur.value_counts().reindex(range(1, 10), fill_value=0)})
    out.index.name = "자리"
    return out


def adjacent_pairs(lineups):
    """실제 선발 라인업에서 붙어 있던 두 선수(앞 → 뒤, 9번 → 1번 포함) — {(앞, 뒤): 붙은 경기 수}."""
    c = {}
    for lu in lineups.values():
        for i in range(9):
            k = (lu[i], lu[(i + 1) % 9])
            c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))

"""
자책점 기준 채점 (2026-10-16 사용자: '실제 라인업으로 돌린 시뮬레이션은 실제 득점이 아니라 실책을 뺀 득점 — 사실상 자책점 — 과 비교')
=====================================================================================================================
3번 엔진은 실책 출루를 아웃으로 처리(ERRORS_AS_OUTS)하므로 '실책이 없었다면' 의 득점을 굴립니다 → 채점 대상도 자책점.
팀-경기 자책 득점 = 그 경기 상대 팀의 **팀 자책**(KBO 게임센터 리뷰 투수 표의 TOTAL 줄 — `공식페이지/KBO_팀자책.csv`, 11-14 사용자).
  표에 없는 경기(새 경기 등)는 예전처럼 상대 투수들의 자책(원본 기록 마지막 이닝 누적 투수 표의 er) 합.

통계적으로 짚을 점
  - 팀 자책점과 투수 자책 합은 이어 던질 때 나누는 규칙(9.16⒤ — 구원 투수는 앞선 실책의 덕을 못 봄) 때문에 다름: 투수 합이 팀 자책보다 큼.
    2022 ~ 2026 정규시즌 리그 합 30 · 10 · 46 · 20 · 35점, 7,354 팀-경기 중 78경기(한 경기 최대 6점). 11-14 부터 팀 값은 KBO TOTAL.
  - 폭투 · 보크로 들어온 점수는 자책인데 엔진에는 폭투가 없음 → 자책점 기준으로도 엔진이 조금 낮게 나오는 것이 정상.
  - 승패(브라이어)는 실제 승패 그대로 — 실제로 일어난 결과라서.
"""

import gzip
import json
import os

import numpy as np
import pandas as pd

TEAM = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "히어로즈"}


KBO_ER_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "공식페이지", "KBO_팀자책.csv")
_KBO = {}


def kbo_team_er(path=None):
    """KBO 리뷰 TOTAL 줄의 팀 자책 — {(game_id, 던진 팀): 자책}. 표 파일이 없으면 {}(그러면 투수 자책 합을 씀). 파일이 바뀌면 다시 읽음."""
    path = path or KBO_ER_CSV
    if not os.path.exists(path):
        return {}
    st = os.path.getmtime(path)
    c = _KBO.get(path)
    if c is None or c[0] != st:
        t = pd.read_csv(path, encoding="utf-8-sig")
        c = (st, {(g, tm): int(e) for g, tm, e in zip(t["game_id"], t["팀"], t["자책"])})
        _KBO[path] = c
    return c[1]


def build_kbo_team_er(page_dir, files_csv, out=None):
    """KBO 리뷰 글(`공식페이지/전경기/*.txt`)에서 팀 TOTAL 줄을 뽑아 표로 저장 — 새 경기 리뷰를 받은 뒤 다시 만듦.
    files_csv = 파일 ↔ game_id 표(`결과/공식대조_전경기_파일_*.csv`, 열 '파일' · 'game_id'). 반환 DataFrame(game_id · 팀 · 실점 · 자책 · 투수자책합)."""
    import _1_official as OF
    F = pd.read_csv(files_csv, encoding="utf-8-sig")
    rows = []
    for fn, gid in zip(F["파일"], F["game_id"]):
        txt = OF.read_text(os.path.join(page_dir, fn))
        p = OF.parse_page(txt)
        tl = [c for c in (l.split("\t") for l in txt.split("\n") if l.startswith("TOTAL\t")) if len(c) >= 11]     # 투수 표의 TOTAL(타자 표 TOTAL 은 칸이 없음)
        if len(tl) != 2:
            raise ValueError(f"{fn} — 투수 표 TOTAL 줄이 {len(tl)}개")
        for side, c in zip(("away", "home"), tl):
            rows.append({"game_id": gid, "팀": OF.TEAM_KO[p["teams"][0 if side == "away" else 1]], "실점": int(c[-3]), "자책": int(c[-2]),
                         "투수자책합": sum(x["er"] for x in p["pit"][side])})
    t = pd.DataFrame(rows)
    t.to_csv(out or KBO_ER_CSV, index=False, encoding="utf-8-sig")
    return t


def er_table(raw_dir, game_ids):
    """경기마다 팀(공격) — 득점 · 자책 득점. 자책득점 = 상대 팀의 KBO 팀 자책(TOTAL, 11-14), 표에 없으면 상대 투수들의 er 합. '자책득점_투수합' 열은 예전 값."""
    K = kbo_team_er()
    rows = []
    for gid in game_ids:
        fn = os.path.join(raw_dir, f"{gid}.json.gz")
        try:
            d = json.load(gzip.open(fn, "rt", encoding="utf-8"))
        except Exception:
            continue
        inn = d.get("innings") or {}
        ks = sorted((k for k in inn if str(k).isdigit() and isinstance(inn[k], dict) and inn[k].get("homeLineup")), key=int)
        if not ks:
            continue
        last, m = inn[ks[-1]], d.get("meta") or {}
        for side, opp in (("home", "away"), ("away", "home")):
            P = (last.get(opp + "Lineup") or {}).get("pitcher") or []
            code = m.get(side + "TeamCode")
            es = sum(int(p.get("er") or 0) for p in P)
            oc = m.get(opp + "TeamCode")
            rows.append({"game_id": gid, "팀": TEAM.get(code, code), "득점_원본": sum(int(p.get("run") or 0) for p in P),
                         "자책득점": K.get((gid, TEAM.get(oc, oc)), es), "자책득점_투수합": es})
    return pd.DataFrame(rows)


def _crps_counts(cnt, y):
    c = np.asarray(cnt, float); n = c.sum()
    if n <= 0:
        return np.nan
    k = np.arange(len(c)); F = np.cumsum(c) / n
    grid = np.arange(max(len(c), y + 1) + 1)
    Fg = np.array([F[min(g, len(F) - 1)] if g < len(F) else 1.0 for g in grid])
    return float(((Fg - (grid >= y)) ** 2).sum())


def rescore(df, er):
    """팀-경기 행(분포 = 시뮬레이션 득점 횟수 '|' 문자열) → 자책 득점 기준 로그점수 · CRPS · 편향 열을 더함."""
    d = df.merge(er[["game_id", "팀", "자책득점"]], on=["game_id", "팀"], how="left")
    o = er.rename(columns={"팀": "상대", "자책득점": "자책실점"})[["game_id", "상대", "자책실점"]]
    d = d.merge(o, on=["game_id", "상대"], how="left")
    lp, cr = [], []
    for s, y in zip(d["분포"], d["자책득점"]):
        if pd.isna(y) or not isinstance(s, str):
            lp.append(np.nan); cr.append(np.nan); continue
        c = np.array([float(v) for v in s.split("|")]); y = int(y)
        p = (c[y] if y < len(c) else 0.0) / c.sum()
        lp.append(float(np.log(max(p, 1e-3)))); cr.append(_crps_counts(c, y))
    d["로그점수(자책)"] = lp; d["CRPS(자책)"] = cr
    d["편향(자책−예상)"] = d["자책득점"] - d["예상득점"]
    return d


def as_er(d):
    """`rescore` 결과를 자책 기준으로 바꿔 끼운 표 — 시리즈 · 경기 표(`_4_ps_series`)에 그대로 넣을 수 있게."""
    x = d.copy()
    x["승패득점"], x["승패실점"] = x["실제득점"], x["실제실점"]            # 승패는 실제 경기 결과 그대로
    x["실제득점"], x["실제실점"] = x["자책득점"], x["자책실점"]
    x["로그점수"], x["CRPS"] = x["로그점수(자책)"], x["CRPS(자책)"]
    return x.dropna(subset=["실제득점"])

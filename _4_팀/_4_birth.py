"""
선수 생년 — 신인 판정의 '입단 5년 이내'(KBO 표창규정 제7조) 대신 나이(그 시즌 연도 − 생년 ≤ 25)를 쓰려고 (11-17 사용자)
====================================================================================================
파일 `결과/선수_생년.csv`(코드 · 이름 · 생년월일) — 원본 경기 파일(`raw/{game_id}.json.gz`)의 선수 정보('birth')에서 뽑음.
`fill(pa, raw_dir, path)` = 타석표에 나온 선수 중 파일에 없는 선수만, 그 선수가 나온 경기 원본 하나씩 읽어 채움(새 선수가 생기면 그때 몇 개만 읽음).
처음 파일(11-17)은 Claude 가 2022 ~ 2026 원본에서 뽑아 넣음(정규시즌 · 포스트시즌 타석에 나온 1,081명).
"""
import gzip
import json
import os

import pandas as pd

FILE = "선수_생년.csv"


def _walk(o, res):
    if isinstance(o, dict):
        if "pcode" in o and o.get("birth"):
            try:
                res[int(o["pcode"])] = (str(o["birth"]), o.get("name"))
            except (TypeError, ValueError):
                pass
        for v in o.values():
            _walk(v, res)
    elif isinstance(o, list):
        for v in o:
            _walk(v, res)


def load(path):
    """{코드: (생년월일 'YYYYMMDD', 이름)} — 파일이 없으면 빈 dict."""
    if not os.path.exists(path):
        return {}
    d = pd.read_csv(path, dtype={"생년월일": str}, encoding="utf-8-sig")
    return {int(c): (str(b), n) for c, b, n in zip(d.코드, d.생년월일, d.이름)}


def save(path, have):
    d = pd.DataFrame([(c, n, b) for c, (b, n) in sorted(have.items())], columns=["코드", "이름", "생년월일"])
    d.to_csv(path, index=False, encoding="utf-8-sig")


def fill(pa, raw_dir, path, log=print):
    """타석표 선수 중 파일에 없는 선수를 원본에서 채우고 {코드: 생년(연도 int)} 를 돌려줌. 원본이 없으면 그 선수는 빠짐(나이 조건 없이 판정)."""
    have = load(path)
    need = {}
    for col in ("batter_code", "pitcher_code"):
        x = pa[[col, "game_id"]].dropna()
        x = x.assign(c=x[col].astype(int))
        x = x[~x.c.isin(have)].drop_duplicates("c")
        for c, g in zip(x.c, x.game_id):
            need.setdefault(int(c), str(g))
    if need and raw_dir and os.path.isdir(raw_dir):
        got = {}
        for g in sorted(set(need.values())):
            f = os.path.join(raw_dir, f"{g}.json.gz")
            if os.path.exists(f):
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    _walk(json.load(fh), got)
        add = {c: v for c, v in got.items() if c not in have}
        if add:
            have.update(add)
            save(path, have)
            if log:
                log(f"  선수 생년 {len(add)}명 추가 → {os.path.basename(path)}({len(have)}명)")
    return {c: int(b[:4]) for c, (b, _) in have.items() if b[:4].isdigit()}

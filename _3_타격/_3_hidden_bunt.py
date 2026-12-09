"""숨은 번트(12-05 사용자 1-1) — 원문에 '번트' 글자가 없지만 번트로 보는 타석(1등급)과 규칙 측정에서 빼는 후보(2 ~ 4등급).
판정표 = `판정표/숨은번트_후보_무사_2022_2026.csv`(claude.ai 후보 · 등급). 1등급 = 무사 1 · 2 · 1·2루, 그 타석에 번트파울 · 번트헛스윙이 있었거나 포수 앞, 타자 출루 또는 병살(188건).
1등급은 희생 시도처럼 선수 확률 · 주루 재료에서 빼고, 2 ~ 4등급(986건)은 번트 규칙을 잴 때 분자 · 분모에서 뺌. 2027 은 엔진 판정 규칙 없이 사용자가 판정표에 적음."""
import hashlib
import os

import pandas as pd

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "판정표", "숨은번트_후보_무사_2022_2026.csv")
_M = {}


def _load():
    st = os.stat(FILE)
    k = (st.st_size, st.st_mtime_ns)
    if _M.get("k") != k:
        t = pd.read_csv(FILE, dtype={"season": str, "game_id": str})
        t["pa_no"] = (pd.to_numeric(t.pa_no, errors="coerce") * 10).round()      # 쪼갠 타석(소수 pa_no)도 맞게 — 엔진과 같은 꼴(× 10 반올림)
        if t.pa_no.isna().any() or t.등급.isna().any():
            raise ValueError(f"숨은 번트 판정표에 pa_no · 등급이 빈 줄이 있습니다: {FILE}")
        one = t.등급.astype(str).str.startswith("1")
        _M.update(k=k, h1=set(zip(t.game_id[one], t.pa_no[one].astype(int))), h2=set(zip(t.game_id[~one], t.pa_no[~one].astype(int))),
                  seasons=t.groupby("season").size().to_dict())
    return _M


def _keys(d):
    pn = pd.to_numeric(d["pa_no"], errors="coerce")
    if pn.isna().any():
        raise ValueError(f"숨은 번트 판정: pa_no 가 빈 타석 {int(pn.isna().sum())}개 — 열쇠를 못 만듦")
    return list(zip(d["game_id"].astype(str), (pn * 10).round().astype(int)))


def check(d, hits, what):
    """판정표에 그 시즌 줄이 있는데 하나도 못 붙으면 멈춤(열쇠 꼴 차이로 조용히 0 이 되지 않게)."""
    if "season" not in d.columns:
        return
    sea = d["season"].astype(str).to_numpy()
    tab = _load()["seasons"]
    for s in set(sea):                                       # 리뷰 — 시즌마다: 판정표에 그 시즌 줄이 있고 자료가 그 시즌 전체(타석 3만 줄 이상)인데 하나도 못 붙으면 멈춤
        m = sea == s
        if tab.get(s, 0) >= 20 and m.sum() >= 30000 and not any(h for h, mm in zip(hits, m) if mm):
            raise ValueError(f"숨은 번트 {what}: 판정표에 {s} 시즌 줄 {tab[s]}개가 있는데 하나도 못 붙음(game_id · pa_no 꼴 확인)")


def first(d):
    """1등급(번트로 봄) 타석인가 — 줄마다 bool."""
    h = _load()["h1"]
    out = [k in h for k in _keys(d)]
    check(d, out, "1등급")
    return out


def measure_out(d):
    """2 ~ 4등급(번트 규칙 측정에서 뺌) 타석인가 — 줄마다 bool."""
    h = _load()["h2"]
    out = [k in h for k in _keys(d)]
    check(d, out, "측정뺌")
    return out


def stamp():
    with open(FILE, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

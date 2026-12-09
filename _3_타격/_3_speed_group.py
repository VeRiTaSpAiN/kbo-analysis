"""
발 묶음 (2026-11-14 사용자) — 주자를 느림 1 ~ 빠름 9 아홉 묶음으로 나누고, 주루 확률을 '리그 칸 × 묶음 배율' 로
====================================================================================================
왜: 선수 한 명의 주루 기회는 한 시즌에 수십 번뿐이라 선수별 확률은 흔들립니다. 리그 평균은 느린 선수와 빠른 선수를 못 가릅니다.
    비슷한 발끼리 묶어 그 묶음의 기록을 같이 쓰면 둘 사이가 됩니다(11-14 시험: 묶음 > 선수별 > 리그 — 단타 · 2루타 진루 3항목,
    외야 뜬공 2항목, 땅볼 2→3, 타자 병살 7항목에서. 도루 시도 · 성공과 땅볼 3루주자 득점은 선수 개인 쪽이 나아서 묶음을 안 씀).

묶음 표 = 이 파일 옆 `_3_speed_group.csv` (code · 이름 · 팀 · 묶음 · 근거 · 발점수 · 진루기회 · 도루기회)
  - 발 점수 = 2022 ~ 2026 '단타 1루→3루 · 단타 2루→홈 · 2루타 1루→홈' 의 초과 진루(같은 아웃 수 리그 대비)와 도루 시도율 초과의 평균
    (진루 기회 30 이상 또는 도루 기회 100 이상인 선수만). 기회가 고르게 나뉘도록 아홉으로 자름 — `score` · `cut9`.
  - 사용자가 스탯티즈 2026 추가진루와 대조해 15명을 옮기고 23명을 새로 넣음(근거 칸에 적힘). 표를 고치면 그 값이 그대로 쓰임.
  - 표에 없는 선수 = 리그 칸 그대로(배율 1).

배율(`ratios`)
  - 홀수 묶음(1 · 3 · 5 · 7 · 9)은 자기 묶음 기록만, 짝수 묶음(2 · 4 · 6 · 8)은 양옆 묶음과 합쳐서(사용자 11-14 —
    "1과 2의 중간쯤인 선수는 1과 2를 합친 확률, 극단적인 1과 9는 오로지 1만 · 9만").
  - 배율 = 승산비 — (그 묶음 실제 성공 ÷ 실패) ÷ (같은 칸 리그 확률로 기대한 성공 ÷ 실패). 칸 = 아웃 수(병살은 엔진 기준점 하나).
    표본 30 미만이면 1.
  - 엔진은 리그 전이의 '한 베이스 더' 확률 승산에 이 배율을 곱함(`_4_season_run.RunSim._trans`, 설정 SPEED_GROUP).

통계적으로 짚을 점
  - 묶음 표에 2026 기록이 들어 있어서, 2026 경기를 '경기 전 예측' 으로 다시 돌릴 때는 그 시즌 정보가 조금 미리 들어감
    (묶음 번호만 — 배율은 경기 전날까지 기록으로 잼). 2027 예측은 2026 까지의 표라 문제 없음.
  - 묶음은 '주자로서의 발' — 타자 병살에도 쓰지만 타구 성향(땅볼 방향)은 따로(`_4_season_ind.ball_possible`).
"""

import datetime
import hashlib
import os
import pickle

import numpy as np
import pandas as pd

import _paths
import _4_ver as VER          # 12-05 사용자 답 4 · 12-04 13번 후보 7 — `stamp` 에 손 판 + 자동 코드 지문(`VER.own_hash`) · `_paths` 뒤(경로를 먼저 채움)

CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_3_speed_group.csv")
NG = 9
POOL = {g: ([g] if g % 2 else [g - 1, g, g + 1]) for g in range(1, NG + 1)}      # 홀수 = 자기만, 짝수 = 양옆과 합침
GROUP_ITEMS = ("s1_to3", "s2_score", "d1_score", "sac_fly", "tag23", "g23_free")   # 주자 묶음 배율을 쓰는 진루 항목(병살은 타자 — 따로)
ADV_ITEMS = ("s1_to3", "s2_score", "d1_score")                                      # 발 점수에 쓰는 진루 항목
MIN_ADV, MIN_SB = 30, 100                                                           # 발 점수를 매기는 최소 기회
MIN_N = 30                                                                          # 배율을 재는 최소 표본
_CACHE = {}


def load(path=None):
    """묶음 표 → {선수 코드(int): 묶음(1 ~ 9)}. 파일이 바뀌면 다시 읽음."""
    path = path or CSV
    st = os.path.getmtime(path)
    c = _CACHE.get(path)
    if c is None or c[0] != st:
        t = pd.read_csv(path, encoding="utf-8-sig")
        t = t[t["묶음"].notna()]
        c = (st, {int(a): int(b) for a, b in zip(t["code"], t["묶음"])})
        _CACHE[path] = c
    return c[1]


def stamp(path=None):
    """저장 키(설정 SPEED_GROUP)에 넣는 값 — 11-27 부터 엔진이 묶음 표(CSV)가 아니라 날짜별 묶음(`by_date`)을 쓰므로 계산 방식 판(`VERSION`).
    방식을 고치면 `VERSION` 을 올림(→ 엔진 저장이 다시 계산됨). 묶음 표 CSV 내용의 지문은 `csv_stamp`.
    12-05 사용자 답 4 · 12-04 13번 후보 7 — 손 판에 날짜별 묶음 계산 코드 지문을 붙임(판을 안 올려도 코드가 바뀌면 열쇠가 바뀜 · 손 판도 남김)."""
    return VERSION + "|" + VER.own_hash("_3_speed_group", by_date, runner_ratios, ratios)


def csv_stamp(path=None):
    """묶음 표(CSV) 내용의 지문 — 11-26 까지 `stamp` 가 돌려주던 값."""
    with open(path or CSV, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


def table(path=None):
    """묶음 표 전체(DataFrame)."""
    return pd.read_csv(path or CSV, encoding="utf-8-sig")


def _odds(p):
    return p / (1 - p)


def ratios(ev, G, code="code", cell="outs", min_n=MIN_N, exp=None):
    """기회 표(ok · 선수 코드 · 칸) → {묶음: 승산비}. 리그 기대 = 같은 칸(`cell`, None 이면 전체)의 평균.
    ev 는 한 항목만 담은 표. 표본이 min_n 미만이거나 한쪽으로만 나온 묶음은 1.
    exp(행마다 기대 확률)를 주면 그것을 기대로 — 이미 있는 예측 위에 묶음이 더 설명하는 몫(타자 병살: 타구 성향 + 개인 기록 위에)."""
    out = {g: 1.0 for g in range(1, NG + 1)}
    if not len(ev):
        return out
    ok = ev["ok"].to_numpy(float)
    L = (np.asarray(exp, float) if exp is not None else
         ev.groupby(cell)["ok"].transform("mean").to_numpy(float) if cell else np.full(len(ev), ok.mean()))
    g = pd.to_numeric(ev[code], errors="coerce").map(G).to_numpy(float)
    for k, ks in POOL.items():
        m = np.isin(g, ks)
        n = int(m.sum())
        if n < min_n:
            continue
        O = min(max(ok[m].sum(), 0.5), n - 0.5)
        E = min(max(L[m].sum(), 0.5), n - 0.5)
        out[k] = float(_odds(O / n) / _odds(E / n))
    return out


def runner_ratios(opps, G=None, items=GROUP_ITEMS):
    """주루 기회 표(`_3_baserun_actual.opportunities` — item · code · outs · ok) → {항목: {선수 코드: 승산비}}.
    표에 있는 선수만 들어감(없는 선수는 엔진이 1 로 봄)."""
    G = load() if G is None else G
    out = {}
    for it in items:
        r = ratios(opps[opps["item"] == it], G)
        out[it] = {c: r[g] for c, g in G.items()}
    return out


def rates_table(opps, G=None, items=GROUP_ITEMS + ("g34_free", "sb_try", "sb_safe")):
    """묶음별 실제 확률 표(보기용) — 행 = 묶음 1 ~ 9(짝수는 양옆과 합친 값), 열 = 항목."""
    G = load() if G is None else G
    g = pd.to_numeric(opps["code"], errors="coerce").map(G)
    rows = {}
    for it in items:
        x = opps[opps["item"] == it]
        gg = g[x.index]
        rows[it] = {k: (float(x.ok[gg.isin(ks)].mean()) if gg.isin(ks).any() else np.nan) for k, ks in POOL.items()}
    t = pd.DataFrame(rows)
    t.insert(0, "선수", pd.Series(list(G.values())).value_counts().sort_index())
    t.index.name = "묶음"
    return t


# ============================================================ 묶음 다시 만들기(시즌이 끝나면 — 사용자가 옮긴 선수는 `keep` 으로 그대로)
def score(opps):
    """주루 기회 표(여러 시즌) → 선수별 발 점수 표(코드 색인: 진루기회 · 도루기회 · 발점수). 기회가 모자라면 발점수 NaN."""
    o = opps[pd.to_numeric(opps["code"], errors="coerce").notna()].copy()
    o["code"] = pd.to_numeric(o["code"]).astype(int)
    a = o[o["item"].isin(ADV_ITEMS)].copy()
    a["exp"] = a.groupby(["item", "outs"])["ok"].transform("mean")
    A = a.groupby("code").agg(진루기회=("ok", "size"), 실제=("ok", "sum"), 기대=("exp", "sum"))
    A["초과진루"] = (A["실제"] - A["기대"]) / A["진루기회"]
    s = o[o["item"] == "sb_try"].copy()
    s["exp"] = s.groupby("outs")["ok"].transform("mean")
    S = s.groupby("code").agg(도루기회=("ok", "size"), 시도=("ok", "sum"), 기대시도=("exp", "sum"))
    S["초과시도"] = (S["시도"] - S["기대시도"]) / S["도루기회"]
    T = A.join(S, how="outer").fillna({"진루기회": 0, "도루기회": 0})

    def wz(x, w):
        m = w > 0
        mu = np.average(x[m], weights=w[m])
        sd = np.sqrt(np.average((x[m] - mu) ** 2, weights=w[m]))
        return (x - mu) / sd
    okA, okS = T["진루기회"] >= MIN_ADV, T["도루기회"] >= MIN_SB
    zA = wz(T["초과진루"].fillna(0), T["진루기회"].where(okA, 0))
    zS = wz(T["초과시도"].fillna(0), T["도루기회"].where(okS, 0))
    T["발점수"] = np.where(okA & okS, (zA + zS) / 2, np.where(okA, zA, np.where(okS, zS, np.nan)))
    return T


def cut9(T, keep=None):
    """발 점수 표 → {코드: 묶음}. 기회(진루 + 도루 ÷ 8)가 묶음마다 비슷하게. keep = {코드: 묶음} 은 그대로 덮어씀(사용자가 옮긴 선수)."""
    C = T[T["발점수"].notna()].sort_values("발점수")
    w = C["진루기회"] + C["도루기회"] / 8
    cw = w.cumsum() / w.sum()
    G = {int(c): int(min(int(v * NG), NG - 1) + 1) for c, v in cw.items()}
    G.update({int(c): int(g) for c, g in (keep or {}).items()})
    return G


# ============================================================ 날짜별 묶음 (2026-11-27 사용자 — 묶음 표(CSV)에는 뒤 날짜 기록이 들어 있어 엔진은 이쪽을 씀)
# 기준일 전날까지 2022 ~ 모든 시즌(같은 무게)의 네 지표를 각각 표준화해, 최소 기회를 채운 지표끼리 같은 무게로 평균 → 지표가 둘 이상인 선수만 아홉 묶음.
#   추가 진루   단타 1루→3루 · 단타 2루→홈 · 2루타 1루→홈 의 초과 진루율(같은 항목 · 아웃 수 평균 대비)           최소 30기회
#   병살 회피   1루에 주자 · 2아웃 전 땅볼 아웃에서 병살이 아닌 비율(타석표 '병살값', 번트 뺌)                      최소 30
#   내야안타율  (내야안타 + 번트안타) ÷ (땅볼 아웃 + 내야안타 + 번트 타구: 번트안타 · 번트 아웃 · 희생번트)       최소 60   (쓰리번트 · 그 밖의 번트는 뺌)
#   3루타       3루타 ÷ (2루타 + 3루타)                                                                              최소 15
# 묶음이 없는 선수 = 리그 평균(배율 1, 외국인 · 신인 구분 없음). 엔진은 주 단위(`by_date` — 그 주 월요일 전날까지), 보고서는 `season_end`(그 시즌 마지막 날까지).
# 번트 타석은 통합 CSV(`kbo_all_regular.csv`) 결과 글의 '번트'(`_1_outcomes.is_bunt` 와 같은 판정) — 타석표에는 번트 표시가 없음.
# 저장(자동 · 손으로 바꾸는 스위치 없음): `결과/_자동_발묶음/` — 번트 타석 표(통합 CSV 의 크기 · 수정 시각이 열쇠) · 주마다의 묶음(그 주 전날까지 재료 내용의 해시가 열쇠).
VERSION = "날짜별B2 11-27 v1"
D_MIN = {"추가진루": 30, "병살회피": 30, "내야안타": 60, "3루타": 15}      # 지표마다 최소 기회
D_KEYS = tuple(D_MIN)
D_NEED = 2                                                                  # 지표가 이 수 이상인 선수만 묶음
D_FROM = 2022                                                               # 재료 첫 시즌
BUNT_BIP = ("번트안타", "번트 아웃", "희생번트")                              # 내야안타율 분모에 넣는 번트 타구
BUNT_VER = "v1"
AUTO_DIR = "_자동_발묶음"
_DMEMO = {}


def _auto(name):
    return os.path.join(_paths.OUT, AUTO_DIR, name)


def _read(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:                                   # 깨진 저장본 = 없는 것으로 보고 다시 계산(알림은 남김)
        print(f"[발 묶음] 저장본을 못 읽어 다시 계산합니다({os.path.basename(path)}): {e!r}")
        return None


def _write(path, obj):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump(obj, f, protocol=4)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):                          # 옮기지 못한 임시 파일은 남기지 않음
                os.remove(tmp)
    except (OSError, pickle.PicklingError) as e:
        print(f"[발 묶음] 저장 실패(계산한 값은 그대로 씀): {e!r}")


def week_start(date):
    """그 날짜가 든 주의 월요일 'YYYYMMDD' — 엔진은 이 날짜 전(= 지난 일요일까지) 기록으로 만든 묶음을 그 주 내내 씀."""
    s = str(date)[:10].replace("-", "")
    d = datetime.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    return (d - datetime.timedelta(days=d.weekday())).strftime("%Y%m%d")


def bunt_table(csv=None, save=True):
    """통합 CSV → 번트 타석 표(game_id · pa_no · code · sn · d 'YYYYMMDD' · kind). kind = 번트안타 · 희생번트 · 쓰리번트 · 번트 아웃 · 그 밖.
    CSV 가 커서(450MB) 한 번 읽은 결과를 저장해 다시 씀 — 열쇠 = CSV 의 크기 · 수정 시각(1번이 CSV 를 다시 만들면 바뀜)."""
    csv = csv or os.path.join(_paths.ROOT, "kbo_all_regular.csv")
    st = os.stat(csv)
    key = hashlib.md5(f"{BUNT_VER}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    m = _DMEMO.get("bunt")
    if m is not None and m[0] == key:
        return m[1]
    path = _auto(f"번트타석_{key}.pkl")
    t = _read(path) if save else None
    if t is None:
        raw = pd.read_csv(csv, usecols=["game_id", "pa_no", "pa_result", "batter_code", "game_date", "season"], dtype={"game_id": str}, low_memory=False)
        raw = raw.dropna(subset=["pa_no"]).drop_duplicates(["game_id", "pa_no"], keep="last")
        tx = raw.pa_result.astype(str)
        raw = raw[tx.str.contains("번트", regex=False).to_numpy()]
        tx = raw.pa_result.astype(str)
        kind = np.where(tx.str.contains("번트안타", regex=False), "번트안타",
                        np.where(tx.str.contains("희생번트", regex=False), "희생번트",
                                 np.where(tx.str.contains("쓰리번트", regex=False), "쓰리번트",
                                          np.where(tx.str.contains("아웃", regex=False), "번트 아웃", "그 밖"))))
        t = pd.DataFrame({"game_id": raw.game_id.astype(str).to_numpy(), "pa_no": raw.pa_no.astype(int).to_numpy(),
                          "code": pd.to_numeric(raw.batter_code, errors="coerce").to_numpy(float),
                          "sn": pd.to_numeric(raw.season, errors="coerce").to_numpy(float),
                          "d": raw.game_date.astype(str).str[:10].str.replace("-", "", regex=False).to_numpy(), "kind": kind})
        if not len(t):                                       # 결과 글 칸이 비었거나 형식이 바뀜 — 조용히 넘어가면 번트 타석이 땅볼에 섞임
            raise ValueError(f"통합 CSV 에서 번트 타석을 하나도 못 찾았습니다(pa_result 칸 확인): {csv}")
        if save:
            _write(path, t)
    _DMEMO["bunt"] = (key, t)
    return t


def _sig(PA, OPS):
    """재료 표가 같은지 가볍게 보는 값(커널 안 기억용 — 노트북은 날짜마다 타석표를 새로 걸러 넘겨 객체가 매번 다름). 저장 열쇠는 내용 해시(`_before`)."""
    return (len(PA), str(PA.game_id.iloc[0]) if len(PA) else "", str(PA.game_id.iloc[-1]) if len(PA) else "",
            float(PA.runs.fillna(0).sum()) if "runs" in PA.columns else 0.0, float(PA["병살값"].sum()) if "병살값" in PA.columns else None,
            len(OPS), float(OPS.ok.sum()) if len(OPS) else 0.0)


def events(PA, OPS, bunt=None):
    """타석표 · 주루기회 표(여러 시즌) → 지표마다 사건 표 {지표: DataFrame(code · d · ok [· item · outs])}. 정규시즌 2022 ~ 만(시즌이 숫자 네 자리인 줄)."""
    bt = bunt_table() if bunt is None else bunt
    sig = _sig(PA, OPS) + ((_DMEMO.get("bunt") or (None,))[0],)        # 번트 표 열쇠도(통합 CSV 가 바뀌면 사건 표를 다시)
    m = _DMEMO.get("ev")
    if m is not None and m[0] == sig and bunt is None:
        return m[1]
    need = ["game_id", "pa_no", "season", "game_date", "batter_code", "oc", "s0", "outs"]
    dpc = "병살값"
    if dpc not in PA.columns:                                # 조용히 다른 정의(실제 아웃 수)로 바꾸지 않음
        raise KeyError("타석표에 '병살값' 칸이 없습니다 — `_4_season_sim` 이 만든 타석표가 필요합니다(발 묶음의 병살 회피 지표)")
    p = PA.loc[PA.oc.notna() & PA.batter_code.notna(), need + [dpc]]
    sn = pd.to_numeric(p.season, errors="coerce")
    p = p[(sn >= D_FROM).to_numpy()]
    p = p.assign(code=p.batter_code.astype(int), d=p.game_date.astype(str).str[:10].str.replace("-", "", regex=False),
                 game_id=p.game_id.astype(str), pa_no=p.pa_no.astype(int))
    p = p.merge(bt[["game_id", "pa_no"]].drop_duplicates().assign(bunt=True), on=["game_id", "pa_no"], how="left")
    nb = ~p.bunt.fillna(False).astype(bool)
    dp = p[dpc].astype(float)
    on1 = p.s0.astype(int) % 2 == 1
    cols = ["code", "d", "ok"]
    g = p[(p.oc == "GO") & (p.outs < 2) & on1 & nb]
    ev = {"병살회피": g.assign(ok=1.0 - dp[g.index])[cols]}
    g = p[p.oc.isin(["GO", "1Bi"]) & nb]
    b = bt[bt.kind.isin(BUNT_BIP) & bt.code.notna() & (bt.sn >= D_FROM)]
    ev["내야안타"] = pd.concat([g.assign(ok=(g.oc == "1Bi").astype(float))[cols],
                              pd.DataFrame({"code": b.code.astype(int).to_numpy(), "d": b.d.to_numpy(), "ok": (b.kind == "번트안타").to_numpy(float)})], ignore_index=True)
    g = p[p.oc.isin(["2B", "3B"])]
    ev["3루타"] = g.assign(ok=(g.oc == "3B").astype(float))[cols]
    o = OPS[OPS.code.notna() & OPS.item.isin(ADV_ITEMS)]
    o = o[(pd.to_numeric(o.season, errors="coerce") >= D_FROM).to_numpy()]
    ev["추가진루"] = pd.DataFrame({"code": o.code.astype(int).to_numpy(), "d": o.d.astype(str).to_numpy(), "ok": o.ok.to_numpy(float),
                                 "item": o.item.to_numpy(), "outs": o.outs.to_numpy()})
    ev = {k: ev[k].reset_index(drop=True) for k in D_KEYS}
    if bunt is None:
        _DMEMO["ev"] = (sig, ev)
        _DMEMO.pop("grp", None)
    return ev


def _wz(x, w):
    """기회로 무게를 준 표준화(최소 기회를 채운 선수가 5명 미만이면 그 지표는 안 씀)."""
    m = (w > 0) & x.notna()
    if m.sum() < 5:
        return pd.Series(np.nan, index=x.index)
    mu = np.average(x[m], weights=w[m])
    sd = np.sqrt(np.average((x[m] - mu) ** 2, weights=w[m]))
    return (x - mu) / sd if sd > 0 else pd.Series(np.nan, index=x.index)


def _cut(score, w):
    """발 점수 → {코드: 묶음 1 ~ 9} — 무게(추가 진루 기회 + 1)가 묶음마다 비슷하게. 점수가 같으면 코드 순(계산할 때마다 같은 결과)."""
    C = pd.DataFrame({"s": score, "w": w}).dropna(subset=["s"])
    if not len(C):
        return {}
    C = C.assign(c=C.index).sort_values(["s", "c"], kind="mergesort")
    cw = C.w.cumsum() / C.w.sum()
    return {int(c): int(min(int(v * NG), NG - 1) + 1) for c, v in cw.items()}


def _scores(cutev):
    """기준일 전으로 자른 사건 표들 → (지표별 표준 점수 Z, 지표별 기회 N) — 색인 = 선수 코드."""
    out = {}
    a = cutev["추가진루"]
    if len(a):
        A = a.assign(ex=a.groupby(["item", "outs"]).ok.transform("mean")).groupby("code").agg(n=("ok", "size"), act=("ok", "sum"), ex=("ex", "sum"))
        out["추가진루"] = ((A.act - A.ex) / A.n, A.n.astype(float))
    for k in D_KEYS[1:]:
        x = cutev[k]
        if len(x):
            g = x.groupby("code").ok.agg(["size", "sum"])
            out[k] = (g["sum"] / g["size"] - float(x.ok.mean()), g["size"].astype(float))
    if not out:
        return pd.DataFrame(columns=list(D_KEYS), dtype=float), pd.DataFrame(columns=list(D_KEYS), dtype=float)
    Z = pd.DataFrame({k: _wz(v.where(n >= D_MIN[k]), n.where(n >= D_MIN[k], 0)) for k, (v, n) in out.items()}).reindex(columns=list(D_KEYS))
    N = pd.DataFrame({k: n for k, (v, n) in out.items()}).reindex(index=Z.index, columns=list(D_KEYS)).fillna(0)
    return Z, N


def _b2(Z, N):
    nok = Z.notna().sum(axis=1)
    keep = nok >= D_NEED
    s = Z[keep].mean(axis=1, skipna=True).reindex(Z.index)
    return _cut(s, N["추가진루"] + 1), s, nok


def _before(ev, d0, save=True):
    """d0('YYYYMMDD') 전 사건만으로 만든 묶음 {코드: 묶음}. 같은 재료 · 같은 날짜면 커널 기억 → 저장본(열쇠 = 자른 재료 내용의 해시 + 계산 방식 판) → 계산."""
    memo = _DMEMO.setdefault("grp", {})
    if d0 in memo:
        return memo[d0]
    cutev = {k: ev[k][(ev[k].d < d0).to_numpy()] for k in D_KEYS}
    h = hashlib.md5(f"{VERSION}|{d0}|{D_MIN}|{D_NEED}|{D_FROM}|{NG}".encode())
    for k in D_KEYS:
        h.update(k.encode())
        h.update(pd.util.hash_pandas_object(cutev[k], index=False).to_numpy().tobytes())
    path = _auto(f"묶음_{d0}_{h.hexdigest()[:16]}.pkl")
    G = _read(path) if save else None
    if G is None:
        G = _b2(*_scores(cutev))[0]
        if save:
            _write(path, G)
    memo[d0] = G
    return G


def before(PA, OPS, d0, save=True):
    """기준일(d0 'YYYYMMDD' 또는 'YYYY-MM-DD') 전날까지의 기록으로 만든 묶음 {선수 코드: 묶음 1 ~ 9}(새 dict). 묶음이 없는 선수는 안 들어감 = 리그 평균."""
    return dict(_before(events(PA, OPS), str(d0)[:10].replace("-", ""), save))


def by_date(PA, OPS, date, save=True):
    """엔진용 — 그 날짜 경기에 쓰는 묶음(그 주 월요일 전날까지의 기록, 주 단위로 바뀜)."""
    return before(PA, OPS, week_start(date), save)


def season_end(PA, OPS, season, save=True):
    """보고서용 — 그 시즌 마지막 날까지의 기록으로 만든 묶음."""
    return before(PA, OPS, f"{int(str(season)[:4]) + 1}0101", save)


def detail(PA, OPS, d0):
    """확인용 표 — 선수마다 지표별 표준 점수 · 기회 · 채운 지표 수 · 발 점수 · 묶음(기준일 전날까지)."""
    d0 = str(d0)[:10].replace("-", "")
    ev = events(PA, OPS)
    Z, N = _scores({k: ev[k][(ev[k].d < d0).to_numpy()] for k in D_KEYS})
    G, s, nok = _b2(Z, N)
    T = Z.add_prefix("z ").join(N.add_prefix("기회 "))
    T["지표수"], T["발점수"], T["묶음"] = nok, s, pd.Series(G)
    return T

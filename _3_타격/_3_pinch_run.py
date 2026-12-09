"""
대주자 (2026-11-14 사용자) — 시뮬에서 느린 주자가 나가면 벤치의 대주자로 바꿈
====================================================================================================
사용자 규칙: "보통 7회쯤부터 출루한 타자가 매우 느릴 때 빠른 주자로 교체", 들어오는 선수는 "1군 엔트리 선수 중 선발이 아니었던 선수",
  "실제로 누가 대주자로 갔는지 기록을 이용", 대주자가 낸 점수는 "처음 출루한 타자의 득점", 그 뒤 타석은 "대주자의 타격 성적으로".
  6점 차 이상의 교체는 휴식이라 넣지 않음(빠른 주자도 바꾸고, 들어오는 선수가 빠른 비율이 떨어짐 — 실측).

재료 = 이 파일 옆 CSV 두 개 — **쓰는 시즌마다 '그 시즌 전까지'의 정규시즌 실측으로 만든 표**(12-01 사용자 — 11-14 의 '통산 표'는 2026 을 다시 굴릴 때
  2026 기록이 섞여 있었음). 두 CSV 모두 맨 앞 칸이 `시즌`(= 그 표를 쓰는 시즌)이고, 엔진은 `load(시즌)` 으로 자기 시즌 줄만 읽음.
  시즌이 끝나면 `build` 로 다시 만듦(끝난 시즌이 재료에 붙고, 다음 시즌 줄이 새로 생김).
  재료가 없는 첫 시즌(2022)만 예외로 그 시즌 자신의 기록으로 만든 표를 씀(`재료` 칸에 '같은 시즌'이라고 적힘).
  `_3_pinch_prob.csv`  교체 확률 — 나간 주자 발 칸 × 이닝 칸 × 점수 차 칸, 그리고 아웃 수 배율
      발 칸   0 묶음 없음 · 1 ~ 5 묶음 1 ~ 5 · 6 묶음 6 ~ 7 · 7 묶음 8 ~ 9          (`_3_speed_group`)
      이닝 칸 0 6회 · 1 7회 · 2 8회 · 3 9회 · 4 연장                                (5회까지는 1 % 안팎 — 안 넣음)
      점수 칸 0 4 ~ 5점 뒤 · 1 3점 뒤 · 2 2점 뒤 · 3 1점 뒤 · 4 동점 · 5 1 ~ 2점 앞 · 6 3 ~ 5점 앞   (공격 팀 기준, 6점 이상 차이는 없음)
      확률 = 발 × 이닝 칸의 비율(가상 20번만큼 그 이닝 전체 비율 쪽으로) × 점수 칸 배율 × 아웃 배율
  `_3_pinch_who.csv`   선수별 대주자 출전 횟수(6회 이후 · 5점 차 이내) — 벤치 후보 가운데 이 횟수에 비례해 뽑음

엔진(`_4_season_run.RunSim`, 설정 PINCH_RUN): 타자가 출루한 직후 위 확률로 교체.
  후보 = 그 날짜 그 팀 1군 타자 명단(`day_bat`) 중 지금 라인업에 없고 이미 빠지지 않은 선수.
  후보 중 대주자 기록이 있으면 횟수 비례로, 없으면 발 묶음이 가장 높은 선수(나간 주자보다 빠를 때만). 후보가 없으면 그대로.
  바뀐 선수는 그 타순 자리에 남아 다음 타석을 침(대타는 없음 — 사용자 11-14 "감독의 변수가 커서 안 넣음").

통계적으로 짚을 점
  - 실측 확률은 '출루한 뒤 그 반 이닝 안에 교체' — 엔진은 출루 직후 한 번에 판단(몇 타석 뒤 교체도 같은 것으로).
  - 12-01 사용자 — 표는 쓰는 시즌 전까지의 기록만(예: 2026 을 다시 굴릴 때는 2022 ~ 25, 2027 예측은 2022 ~ 26). 재료 줄에 붙이는 발 묶음도
    그 시즌 전까지의 기록으로 만든 묶음(`_3_speed_group.before(…, 시즌 1월 1일)`) — 엔진이 쓰는 날짜별 묶음과 같은 계산 방식.
  - 재료(출루 사건 · 대주자 교체)는 `_2_inherited.walk` 의 주자 줄 · 대주자 줄에서 뽑음(`events`): 출루한 타석 첫 줄의 아웃 · 점수 차, 그 반 이닝 안에 대주자로 바뀌었나.
    11-14 표(재료 코드가 남아 있지 않음)와는 가깝지만 같지 않음 — 2022 ~ 26 전부로 맞췄을 때 확률 280칸 차이 최대 0.0055 · 평균 0.0009.
  - 대주자로 들어온 선수가 타격 기록이 없으면(타자 벡터 없음) — 사용자 11-14: 무사 1루에서는 희생번트 시도(지난 무사 1루 희생번트 시도의 실측 결과 분포:
    1사 2루 79 % · 모두 삶 9 % · 1사 1루 7 % · 병살 2 % …), 그 밖의 상황은 삼진. 타격 기록이 있는 선수는 자기 성적으로 침.
"""

import os

import numpy as np
import pandas as pd

import _2_inherited as IH            # 12-01 — 재료(출루 사건 · 대주자 교체)를 만드는 `events` 가 씀
import _3_speed_group as SG          # 11-27 — `stamp` 에 발 묶음 계산 방식 판

_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_CSV = os.path.join(_DIR, "_3_pinch_prob.csv")
WHO_CSV = os.path.join(_DIR, "_3_pinch_who.csv")
FIRST_INN, MAX_DIFF = 6, 5
K_CELL, K_M = "공개본에서 뺌", "공개본에서 뺌"
NGC, NIC, NDC = 8, 5, 7
_CACHE = {}


def g_class(g):
    """발 묶음(없으면 0 · None) → 발 칸."""
    g = int(g or 0)
    return g if g <= 5 else 6 if g <= 7 else 7


def inn_class(inn):
    return min(int(inn), 10) - FIRST_INN


def diff_class(d):
    return 0 if d <= -4 else 1 if d == -3 else 2 if d == -2 else 3 if d == -1 else 4 if d == 0 else 5 if d <= 2 else 6


def _tables():
    """두 CSV → {시즌: {"tab", "outs", "who", "재료"}} — 파일이 바뀌면 다시 읽음."""
    st = (os.path.getmtime(PROB_CSV), os.path.getmtime(WHO_CSV))
    c = _CACHE.get("d")
    if c is None or c[0] != st:
        t = pd.read_csv(PROB_CSV, encoding="utf-8-sig", dtype={"시즌": str})
        w = pd.read_csv(WHO_CSV, encoding="utf-8-sig", dtype={"시즌": str})
        if "시즌" not in t.columns or "시즌" not in w.columns:
            raise ValueError(f"대주자 표에 '시즌' 칸이 없음(11-14 옛 형식) — `_3_pinch_run.build` 로 다시 만드세요: {PROB_CSV}")
        out = {}
        for s_, ts in t.groupby("시즌"):
            tab = np.zeros((NGC, NIC, NDC))
            x = ts[ts["종류"] == "확률"]
            if len(x) != NGC * NIC * NDC:
                raise ValueError(f"대주자 확률표 {s_} 시즌 줄 수 {len(x)} — {NGC * NIC * NDC} 이어야 함")
            tab[x["발"].astype(int), x["이닝"].astype(int), x["점수"].astype(int)] = x["값"].to_numpy(float)
            o = ts[ts["종류"] == "아웃"].sort_values("발")["값"].to_numpy(float)
            if len(o) != 3:
                raise ValueError(f"대주자 확률표 {s_} 시즌 아웃 배율 줄 수 {len(o)} — 3 이어야 함")
            ws = w[w["시즌"] == s_]
            out[str(s_)] = {"tab": tab, "outs": o, "who": {int(a): int(b) for a, b in zip(ws["code"], ws["횟수"])}, "재료": str(ts["재료"].iloc[0])}
        c = (st, out)
        _CACHE["d"] = c
    return c[1]


def load(season):
    """그 시즌에 쓰는 표 {"tab": (8, 5, 7) 교체 확률, "outs": (3,) 아웃 배율, "who": {코드: 횟수}} — 그 시즌 전까지의 기록으로 만든 것(새 dict).
    그 시즌 줄이 표에 없으면 멈춤(다른 시즌 표로 조용히 대신하지 않음 — 시즌이 끝났으면 `build` 로 다시 만듦)."""
    T = _tables()
    k = str(season)[:4]
    if k not in T:
        raise KeyError(f"대주자 표에 {k} 시즌 줄이 없음(있는 시즌 {sorted(T)}) — `_3_pinch_run.build` 로 다시 만드세요")
    d = T[k]
    return {"tab": d["tab"], "outs": d["outs"], "who": dict(d["who"])}


def stamp():
    """저장 키(설정 PINCH_RUN)에 넣는 값 — 두 CSV(확률표 · 선수별 횟수표, 모든 시즌 줄) 내용의 지문 + 발 묶음 계산 방식 판(11-27 — 대주자 재료의 발 묶음 `pr["G"]` 가
    날짜별 묶음 `_3_speed_group.by_date` 을 씀). 12-01 — 표가 시즌마다 따로지만 지문은 파일 전체(시즌이 끝나 표를 다시 만들면 모든 시즌이 다시 계산 —
    그때는 새 시즌 재료가 붙어 어차피 다시 굴림)."""
    import hashlib
    h = hashlib.md5()
    for p in (PROB_CSV, WHO_CSV):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12] + "|" + SG.stamp() + "|" + SG.VER.own_hash("_3_pinch_run", load, day_bat)      # 12-05 사용자 답 4 · 12-04 13번 후보 7 — 발 묶음 판 → 발 묶음 지문(손 판 + 코드) · 확률표 읽는 코드


def day_bat(ENT_OF, ROS, season):
    """경기별 1군 명단(`_4_roster.Entries`) → {날짜(YYYY-MM-DD): {팀: [타자 코드]}} — 엔진이 그 날짜 벤치 후보를 찾는 표(`SEA.day_bat` 에 둠).
    같은 날 더블헤더는 첫 경기 명단.
    12-01 사용자 — 명단의 단계는 ENT_OF 가 정함: ① 경기 전날용은 `ENT_OF.staged(1)` 을 넘김(그 팀 직전 경기 명단 — 당일 등록 선수는 벤치 후보에 없음)."""
    out = {}
    x = ROS[ROS.season.astype(str) == str(season)].drop_duplicates(["game_id", "팀"])
    for gid, team, d in zip(x.game_id, x["팀"], x["날짜"]):
        dd = out.setdefault(str(d), {})
        if team not in dd:
            dd[team] = [int(c) for c in ENT_OF.team(gid, team)[1]]
    return out


def fit(ev):
    """출루 사건 표(pr 교체됐나 · g 발 묶음 · inning · diff 공격 팀 점수 차 · outs 출루 타석 전 아웃) → (확률 (8, 5, 7), 아웃 배율 (3,)).
    6회 이후 · 5점 차 이내만. 발 × 이닝 칸 비율을 그 이닝 전체 비율 쪽으로 K_CELL 번만큼 당기고, 점수 칸 · 아웃 배율을 돌아가며 맞춤."""
    x = ev[(ev.inning >= FIRST_INN) & (ev["diff"].abs() <= MAX_DIFF)]
    y = x.pr.to_numpy(float)
    gc = np.array([g_class(0 if pd.isna(g) else g) for g in x.g])
    ic = np.array([inn_class(i) for i in x.inning])
    dc = np.array([diff_class(int(d)) for d in x["diff"]])
    oc = np.minimum(x.outs.to_numpy().astype(int), 2)
    base = np.zeros((NGC, NIC))
    for i in range(NIC):
        Li = y[ic == i].mean()
        for g in range(NGC):
            m = (gc == g) & (ic == i)
            base[g, i] = (y[m].sum() + K_CELL * Li) / (m.sum() + K_CELL)
    md, mo = np.ones(NDC), np.ones(3)
    for _ in range(3):
        for M, cl, n in ((md, dc, NDC), (mo, oc, 3)):
            E = base[gc, ic] * md[dc] * mo[oc]
            for c in range(n):
                m = cl == c
                if m.any():
                    M[c] *= (y[m].sum() + K_M) / (E[m].sum() + K_M)
    tab = np.minimum(base[:, :, None] * md[None, None, :], 0.95)
    return tab, mo


EV_COLS = ["game_id", "season", "date", "code", "pr", "inning", "diff", "outs", "출루결과"]
SUB_COLS = ["game_id", "season", "팀", "원래", "대주자", "inning", "diff"]


def events(d):
    """투구 표(정규시즌 한 시즌 — `SS.load` 가 아니라 원본 CSV 그대로) → (출루 사건 표 EV_COLS, 대주자 교체 표 SUB_COLS).
    출루 사건 = `_2_inherited.walk` 의 주자 줄 하나(출루한 타석마다). pr = 그 반 이닝 안에 대주자로 바뀌었나, inning = 출루한 이닝,
    diff · outs = 출루한 타석 **첫 줄**의 공격 팀 점수 차 · 아웃 수(타석 전 상황). 대주자 교체 = walk 의 대주자 줄(교체 때의 이닝 · 점수 차)."""
    W = IH.walk(d, verbose=False)
    T = W["주자"]
    x = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    f = x.groupby(["game_id", "pa_no"], sort=False).agg(outs=("outs", "first"), hs=("home_score", "first"), as_=("away_score", "first"), date=("game_date", "first")).reset_index()
    T = T.merge(f, on=["game_id", "pa_no"], how="left")
    miss = int(T.outs.isna().sum())
    if miss:
        raise ValueError(f"대주자 재료 — 출루 줄 {miss}개가 타석 첫 줄(아웃 · 점수)을 못 찾음")
    ev = pd.DataFrame({"game_id": T.game_id, "season": T.season.astype(str).str[:4], "date": T.date.astype(str).str[:10],
                       "code": pd.to_numeric(T["code"], errors="coerce"), "pr": (T["대주자"].astype(str) != "").astype(int), "inning": T["이닝"].astype(int),
                       "diff": ((T.hs - T.as_) * np.where(T.half == "B", 1, -1)).astype(int), "outs": T.outs.astype(int), "출루결과": T["출루결과"]})
    P = W["대주자"]
    sub = pd.DataFrame({"game_id": P.game_id, "season": P.season.astype(str).str[:4], "팀": P["팀"], "원래": P["원래"], "대주자": P["대주자"],
                        "inning": P["이닝"].astype(int), "diff": P["점수차"].astype(int)})
    return ev[EV_COLS], sub[SUB_COLS]


def sub_codes(sub, ROS, ev=None):
    """대주자 교체 표에 들어온 선수의 코드 칸(`code`)을 붙임 — 이름은 문자중계 글자라 코드가 없음.
    ① 그 경기 그 팀 명단표(`_4_roster.build` — game_id · 팀 · 이름 · code)에서 이름이 하나뿐이면 그 코드
    ② 못 찾으면 그 시즌 그 팀 명단표 전체에서 그 이름의 코드가 하나뿐일 때
    같은 경기 같은 팀에 같은 이름이 둘이면(동명이인) 넣지 않음 — 못 찾은 줄은 code 가 빈 채로 남고, 부르는 쪽이 수를 알림."""
    R = ROS[["game_id", "season", "팀", "이름", "code"]].drop_duplicates()
    g1 = R.groupby(["game_id", "팀", "이름"]).code.agg(["nunique", "first"])
    k1 = {k: int(v) for k, v, n in zip(g1.index, g1["first"], g1["nunique"]) if n == 1}
    g2 = R.groupby([R.season.astype(str).str[:4], "팀", "이름"]).code.agg(["nunique", "first"])
    k2 = {k: int(v) for k, v, n in zip(g2.index, g2["first"], g2["nunique"]) if n == 1}
    out = []
    for g, s_, t, nm in zip(sub.game_id, sub.season, sub["팀"], sub["대주자"]):
        c = k1.get((g, t, nm))
        if c is None:
            c = k2.get((str(s_)[:4], t, nm))
        out.append(c)
    return sub.assign(code=pd.array(out, dtype="Int64"))


def build(raw_of, seasons, PA, OPS, ROS, save_csv=True, log=print, cache=None):
    """대주자 표 두 개를 재료에서 다시 만듦(시즌이 끝났을 때 · 재료 규칙을 바꿨을 때). 반환 {"prob": 표, "who": 표, "남은": 코드를 못 찾은 교체 표}.
      raw_of(시즌) → 그 시즌 정규시즌 투구 표(원본 CSV 를 읽은 것)      seasons = 재료 시즌들(예: ["2022", …, "2026"])
      PA · OPS = 타석표 · 주루 기회 표(엔진이 쓰는 것 그대로 — 발 묶음 `_3_speed_group.before` 의 재료)      ROS = 경기별 명단표(`_4_roster.build`, 재료 시즌 전부)
    쓰는 시즌 T 마다(첫 재료 시즌 ~ 마지막 재료 시즌 + 1): 재료 = T 전 시즌들의 사건(첫 시즌만 자기 시즌), 발 묶음 = T 1월 1일 전 기록으로 만든 묶음
    (첫 시즌은 다음 해 1월 1일 전), 확률표 = `fit`, 횟수표 = 6회 이후 · 5점 차 이내 대주자 교체를 들어온 선수 코드로 센 것.
    cache = {시즌: (ev, sub)} 를 주면 그 시즌은 다시 걷지 않음(시험용)."""
    seasons = sorted(str(s)[:4] for s in seasons)
    evs, subs = [], []
    for y in seasons:
        if cache is not None and y in cache:
            ev, sub = cache[y]
        else:
            ev, sub = events(raw_of(y))
            if cache is not None:
                cache[y] = (ev, sub)
        log(f"  {y}: 출루 사건 {len(ev):,} · 그 반 이닝 안 교체 {int(ev.pr.sum()):,} · 대주자 교체 줄 {len(sub):,}")
        evs.append(ev); subs.append(sub)
    EV = pd.concat(evs, ignore_index=True)
    SUB = sub_codes(pd.concat(subs, ignore_index=True), ROS)
    use = SUB[(SUB.inning >= FIRST_INN) & (SUB["diff"].abs() <= MAX_DIFF)]
    left = use[use.code.isna()]
    log(f"  대주자 교체(6회 이후 · 5점 차 이내) {len(use):,}건 중 들어온 선수 코드를 못 찾은 것 {len(left):,}건")
    names = {int(c): n for c, n in zip(ROS.code, ROS["이름"])}
    first = seasons[0]
    prob, who = [], []
    for T in [first] + [str(int(y) + 1) for y in seasons]:
        mat = [first] if T == first else [y for y in seasons if y < T]
        src = f"{mat[0]}(같은 시즌 — 앞 시즌 재료 없음)" if T == first else (mat[0] if len(mat) == 1 else f"{mat[0]} ~ {mat[-1]}")
        G = SG.before(PA, OPS, f"{max(int(T), int(first) + 1)}0101")
        ev = EV[EV.season.isin(mat)]
        tab, mo = fit(ev.assign(g=ev.code.map(G)))
        prob += [{"시즌": T, "재료": src, "종류": "확률", "발": g, "이닝": i, "점수": d, "값": round(float(tab[g, i, d]), 5)} for g in range(NGC) for i in range(NIC) for d in range(NDC)]
        prob += [{"시즌": T, "재료": src, "종류": "아웃", "발": o, "이닝": 0, "점수": 0, "값": round(float(mo[o]), 5)} for o in range(3)]
        vc = use[use.season.isin(mat) & use.code.notna()].code.astype(int).value_counts()
        who += [{"시즌": T, "code": int(c), "이름": names.get(int(c), ""), "횟수": int(n)} for c, n in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))]
        m = (ev.inning >= FIRST_INN) & (ev["diff"].abs() <= MAX_DIFF)
        log(f"  쓰는 시즌 {T} ← 재료 {src}: 사건 {int(m.sum()):,} · 교체 {int(ev[m].pr.sum()):,} · 묶음 있는 주자 {len(G):,}명 · 횟수표 {len(vc):,}명 합 {int(vc.sum()):,}")
    prob, who = pd.DataFrame(prob), pd.DataFrame(who)
    if save_csv:
        for path, t in ((PROB_CSV, prob), (WHO_CSV, who)):
            t.to_csv(path + ".tmp", index=False, encoding="utf-8-sig", lineterminator="\n")
            os.replace(path + ".tmp", path)
        _CACHE.clear()
    return {"prob": prob, "who": who, "남은": left}

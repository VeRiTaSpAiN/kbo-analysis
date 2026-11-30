"""
대주자 (2026-11-14 사용자) — 시뮬에서 느린 주자가 나가면 벤치의 대주자로 바꿈
====================================================================================================
사용자 규칙: "보통 7회쯤부터 출루한 타자가 매우 느릴 때 빠른 주자로 교체", 들어오는 선수는 "1군 엔트리 선수 중 선발이 아니었던 선수",
  "실제로 누가 대주자로 갔는지 기록을 이용", 대주자가 낸 점수는 "처음 출루한 타자의 득점", 그 뒤 타석은 "대주자의 타격 성적으로".
  6점 차 이상의 교체는 휴식이라 넣지 않음(빠른 주자도 바꾸고, 들어오는 선수가 빠른 비율이 떨어짐 — 실측).

재료 = 이 파일 옆 CSV 두 개(2022 ~ 2026 정규시즌 실측 — "통산 기록으로 이미 아는 것", 2027 예측은 2026 까지의 값 그대로. 시즌이 끝나면 `build` 로 다시 만듦)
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
  - 표에 2026 기록이 들어 있어 2026 을 경기 전 예측으로 다시 돌릴 때는 조금 미리 아는 셈(사용자 11-14 — 통산 기록으로).
  - 대주자로 들어온 선수가 타격 기록이 없으면(타자 벡터 없음) — 사용자 11-14: 무사 1루에서는 희생번트 시도(지난 무사 1루 희생번트 시도의 실측 결과 분포:
    1사 2루 79 % · 모두 삶 9 % · 1사 1루 7 % · 병살 2 % …), 그 밖의 상황은 삼진. 타격 기록이 있는 선수는 자기 성적으로 침.
"""

import os

import numpy as np
import pandas as pd

import _3_speed_group as SG          # 11-27 — `stamp` 에 발 묶음 계산 방식 판

_DIR = os.path.dirname(os.path.abspath(__file__))
PROB_CSV = os.path.join(_DIR, "_3_pinch_prob.csv")
WHO_CSV = os.path.join(_DIR, "_3_pinch_who.csv")
FIRST_INN, MAX_DIFF = 6, 5
K_CELL, K_M = 20, 5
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


def load():
    """{"tab": (8, 5, 7) 교체 확률, "outs": (3,) 아웃 배율, "who": {코드: 횟수}} — 파일이 바뀌면 다시 읽음."""
    st = (os.path.getmtime(PROB_CSV), os.path.getmtime(WHO_CSV))
    c = _CACHE.get("d")
    if c is None or c[0] != st:
        t = pd.read_csv(PROB_CSV, encoding="utf-8-sig")
        tab = np.zeros((NGC, NIC, NDC))
        x = t[t["종류"] == "확률"]
        tab[x["발"].astype(int), x["이닝"].astype(int), x["점수"].astype(int)] = x["값"].to_numpy(float)
        o = t[t["종류"] == "아웃"].sort_values("발")["값"].to_numpy(float)
        w = pd.read_csv(WHO_CSV, encoding="utf-8-sig")
        c = (st, {"tab": tab, "outs": o, "who": {int(a): int(b) for a, b in zip(w["code"], w["횟수"])}})
        _CACHE["d"] = c
    return c[1]


def stamp():
    """저장 키(설정 PINCH_RUN)에 넣는 값 — 두 CSV(확률표 · 선수별 횟수표) 내용의 지문 + 발 묶음 계산 방식 판(11-27 — 대주자 재료의 발 묶음 `pr["G"]` 가
    날짜별 묶음 `_3_speed_group.by_date` 을 씀. 확률표 · 횟수표 자체는 고정 표 그대로)."""
    import hashlib
    h = hashlib.md5()
    for p in (PROB_CSV, WHO_CSV):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12] + "|" + SG.VERSION


def day_bat(ENT_OF, ROS, season):
    """경기별 1군 명단(`_4_roster.Entries`) → {날짜(YYYY-MM-DD): {팀: [타자 코드]}} — 엔진이 그 날짜 벤치 후보를 찾는 표(`SEA.day_bat` 에 둠).
    같은 날 더블헤더는 첫 경기 명단."""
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


def save(tab, mo, who, names=None):
    rows = [{"종류": "확률", "발": g, "이닝": i, "점수": d, "값": round(float(tab[g, i, d]), 5)} for g in range(NGC) for i in range(NIC) for d in range(NDC)]
    rows += [{"종류": "아웃", "발": o, "이닝": 0, "점수": 0, "값": round(float(mo[o]), 5)} for o in range(3)]
    pd.DataFrame(rows).to_csv(PROB_CSV, index=False, encoding="utf-8-sig")
    w = pd.DataFrame({"code": list(who), "횟수": list(who.values())})
    if names:
        w.insert(1, "이름", w.code.map(names))
    w.sort_values("횟수", ascending=False).to_csv(WHO_CSV, index=False, encoding="utf-8-sig")

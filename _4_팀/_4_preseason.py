"""
시즌 전 예상 성적 — '이 정도는 해야 한다' 기준선 + 80 % 범위 (7번 4부, 2026-10-17 사용자 확정)
=====================================================================================
그 시즌 기록은 하나도 쓰지 않고 전년도 · 전전년도 정규시즌만으로 선수마다 예상 성적을 만든다(타자 600타석 · 투수 144이닝).
실제가 범위 밖이면 '기대 이상 / 이하' 로 평가하는 용도(사용자: 예측보다 삼진이 적으면 잘한 것).

규칙(2026 시즌을 2024 · 25 기록만으로 예측해 고름 — 전 구단 55,883타석 로그우도, 3번 시즌 중 규칙과 따로)
  타자  수 = 전년도 + 1.0 × 전전년도, (수 + 240 × 목표) ÷ (타석 + 240). 최소 타석 없음(적은 기록도 수축).
        목표 = 리그(전년도), 기록 없는 새 외국인 타자는 전년도 외국인 타자 묶음. 지금(3번) 규칙 대비 2026 +309 ± 53.
  투수  수 = 전년도 + w × 전전년도(선발 0.5 · 구원 1.0), (수 + 350 × 목표) ÷ (타석 + 350).
        목표 = 주 역할(선발 · 구원)의 전년도 리그, 기록 없는 새 외국인 · 아시아쿼터는 전년도 같은 집단 · 같은 역할 묶음.
  합계 2026 지금 대비 +320.7 ± 52.8. 리그 100타석당 홈런 2.11 → 2.36 / 실제 2.44.
  w 는 2026 한 시즌으로만 고름(2023 자료 없음) — 최적 근처 평평(타자 w 0.8 ~ 1.2 · K 200 ~ 260).

80 % 범위(2025 · 26 시즌 전 예측으로 검증 — PIT, 시즌 합 80 % 안 78 ~ 86 %, 경기별 누적 75 ~ 88 %, 한 경기 79 ~ 82 %)
  항목 실력 비율 ~ Beta(c × α_항목, c × (α0 − α_항목)), α = 수축 수 + K × 목표(디리클레 사후 모수) → 타석 수만큼 이항.
  넓힘 배율 c(작을수록 넓음 — 해마다 실력이 바뀌는 몫): `WIDEN`. 2025 · 26 같은 패턴.
  시즌 전에는 리그 환경 변화를 모름 — 시즌 중 평가는 '그날까지 리그 실제 ÷ 리그 기대' 로 기대값을 맞춰야 공정(2025 리그 홈런 0.81 배).

통계적으로 짚을 점
  - 범위 밖은 우연으로도 항목마다 20 % — 한 칸보다 극단값(5 % · 95 % 밖)이나 여러 항목이 같은 방향일 때 의미.
  - 신인 · 기록 없는 국내 선수는 리그 평균 출발(시험 안 함 — 신인은 보통 리그보다 약함).
  - 상대 섞임 = 다른 9팀 엔트리를 팀마다 1/9, 팀 안에서는 전년도 출전량 비율(기록 없으면 같은 역할 중앙값).
  - 투수 144이닝 = 아웃 432개(삼진 · 땅볼 · 뜬공 아웃 — 병살 · 주루사는 안 셈).
"""

import re

import numpy as np
import pandas as pd

import _4_season_sim as SS
import _4_season_pit as SP
import _4_live as LV
import _4_adjusted as AD          # 11-28 7번 점검 — 율 반올림 = `AD.kbo_rate`(규칙 9.21[주], 파이썬 round · f-string 반올림 안 씀)

NO, I = SS.NO, SS.IDX
BAT_W, K_BAT = 1.0, 240
PIT_W, K_PIT = {"선발": 0.5, "구원": 1.0}, 350
WIDEN = {"타자": {"삼진": 0.25, "볼넷사구": 0.3, "안타": 0.5, "홈런": 0.3},
         "투수": {"삼진": 0.25, "볼넷사구": 0.3, "안타": 0.5, "홈런": 1.0}}
STAT = {"삼진": [I["K"], I["K1B"]], "볼넷사구": [I["BB"], I["HBP"]], "안타": list(SS.HIT), "홈런": [I["HR"], I["4B"]]}
OUT = [I["K"], I["GO"], I["FO"], I["FOi"]]
TBW = np.zeros(NO); TBW[[I["1Bi"], I["1B"]]] = 1; TBW[I["2B"]] = 2; TBW[I["3B"]] = 3; TBW[[I["HR"], I["4B"]]] = 4
FOREIGN_BAT = {"오스틴", "도슨", "제러드", "위즈덤"}   # 한국 성씨로 시작하는 외국인 타자(이름 자동 구분 예외) — 새 외국인이 그렇다면 더할 것
N_BAT, IP = 600, 144


def _nm(n):
    return str(n).split("(")[0].strip()


def bat_group(name):
    n = _nm(name)
    return "외국인" if (n in FOREIGN_BAT or not SP.korean_name(n)) else "국내"


def _cnt(x, key):
    if not len(x):
        return {}
    return SS._counts(x, key)


def _rates(x):
    c = np.bincount(x.oc.map(I).to_numpy(), minlength=NO).astype(float)
    return c / max(c.sum(), 1)


def inputs(pa, season):
    """전년도 · 전전년도 재료(야수 등판 · 투수 타격 타석 뺌)."""
    x = SP.drop_pos(pa)
    x = x[x.oc.isin(SS.OUTS)]
    p1 = x[x.season == str(int(season) - 1)]
    p2 = x[x.season == str(int(season) - 2)]
    nb = p1.groupby("batter_code").batter_name.first()
    fb = p1[p1.batter_code.isin([c for c, n in nb.items() if bat_group(n) == "외국인"])]
    ps = str(int(season) - 1)
    pools = {(g, r): SP.group_rates(p1, ps, g, r) for g in ("외국인", "아시아쿼터") for r in ("선발", "구원")}
    r1 = (p1.pitcher_role.eq("선발").astype(int) * 2 - 1).groupby(p1.pitcher_code).sum()
    r2 = (p2.pitcher_role.eq("선발").astype(int) * 2 - 1).groupby(p2.pitcher_code).sum() if len(p2) else pd.Series(dtype=float)
    return dict(season=str(season), p1=p1, p2=p2, L=_rates(p1), LR=SP._role_rates(p1), BPOOL=_rates(fb) if len(fb) else _rates(p1),
                pools=pools, r1=r1, r2=r2, B1=_cnt(p1, "batter_code"), B2=_cnt(p2, "batter_code"),
                P1=_cnt(p1, SS.PIT_KEY), P2=_cnt(p2, SS.PIT_KEY),                 # 12-02 사용자 — 투수 결과 · 상대 타자는 기록 투수(역할 r1 · r2 는 던진 투수 흐름)
                bf=p1.groupby(SS.PIT_KEY).size(), bpa=p1.groupby("batter_code").size(),
                names=pd.concat([x.groupby("batter_code").batter_name.last(), x.groupby("pitcher_code").pitcher_name.last(),
                                 x.groupby(SS.PIT_KEY).rec_pitcher_name.last()]).groupby(level=0).last())


def bat_alpha(D, code=None, name=None, group=None):
    """타자 사후 디리클레 모수 α(13) — 기록 없으면 목표 × K."""
    z = np.zeros(NO)
    c = (D["B1"].get(code, z) + BAT_W * D["B2"].get(code, z)) if code is not None else z
    g = group or bat_group(name if name is not None else D["names"].get(code, ""))
    T = D["BPOOL"] if (g == "외국인" and c.sum() == 0) else D["L"]
    return c + K_BAT * T


def pit_role(D, code):
    v = D["r1"].get(code, 0)
    if code not in D["r1"].index:
        v = D["r2"].get(code, 0)
    return "선발" if v > 0 else ("구원" if v < 0 else None)


def pit_alpha(D, code=None, name=None, role=None, group=None):
    z = np.zeros(NO)
    r = role or (pit_role(D, code) if code is not None else None) or "구원"
    c = (D["P1"].get(code, z) + PIT_W[r] * D["P2"].get(code, z)) if code is not None else z
    T = D["LR"][r]
    if c.sum() == 0:
        g = group or SP.pitcher_group(name if name is not None else D["names"].get(code, ""), D["season"])
        if g in ("외국인", "아시아쿼터") and D["pools"].get((g, r)) is not None:
            T = D["pools"][(g, r)]
    return c + K_PIT * T, r


def roster(ENTRY, ENT, pa, seasons, teams, new_role=None, new_group=None):
    """팀마다 [(쪽, 코드 또는 None, 이름, 역할, 집단)] — 기록 없는 이름(신인 · 새 외국인)도 넣음."""
    new_role, new_group = new_role or {}, new_group or {}
    out = {}
    for t in teams:
        rows = [("타자", c, None, None, None) for c in ENT[t]["타자"]] + [("투수", c, None, None, None) for c in ENT[t]["투수"]]
        for kind in ("타자", "투수"):
            for nm in (ENTRY.get(t) or {}).get(kind, []):
                c, why = LV.find_code(nm, pa, seasons, t, kind)
                if c is None:
                    n = _nm(nm)
                    rows.append((kind, None, n, new_role.get(n) if kind == "투수" else None, new_group.get(n)))
        out[t] = rows
    return out


def project(pa, season, ENTRY, ENT, teams, new_role=None, new_group=None, nd=4000, seed=0):
    """시즌 전 예상 → (타자 표, 투수 표). season = 예측할 시즌(그 시즌 기록은 안 씀)."""
    D = inputs(pa, season)
    L = D["L"]
    seasons = [str(int(season) - 1), str(int(season) - 2)]
    R = roster(ENTRY, ENT, pa, seasons, teams, new_role, new_group)
    bat, pit = {}, {}
    for t, rows in R.items():
        for kind, c, n, r, g in rows:
            name = n if c is None else D["names"].get(c, str(c))
            if kind == "타자":
                a = bat_alpha(D, c, name, g)
                use = float(D["bpa"].get(c, 0)) if c is not None else np.nan
                bat[(t, c, name)] = dict(a=a, use=use, grp=g or bat_group(name), n1=float(D["bpa"].get(c, 0)) if c is not None else 0.0)
            else:
                if r is None and (c is None or pit_role(D, c) is None):     # 전년도 · 전전년도 기록 없음 → NEW_ROLE, 없으면 외국인 선발 · 그 밖 구원
                    r = (new_role or {}).get(name) or ("선발" if (g or SP.pitcher_group(name, season)) == "외국인" else "구원")
                a, rr = pit_alpha(D, c, name, r, g)
                use = float(D["bf"].get(c, 0)) if c is not None else np.nan
                pit[(t, c, name)] = dict(a=a, role=rr, use=use, grp=g or SP.pitcher_group(name, season), n1=float(D["bf"].get(c, 0)) if c is not None else 0.0)
    # 기록 없는 선수의 출전량 = 같은 쪽(투수는 같은 역할) 중앙값
    def fill(P, key):
        for k, v in P.items():
            if not v["use"] or np.isnan(v["use"]):
                same = [u["use"] for u in P.values() if u["use"] and not np.isnan(u["use"]) and (key is None or u[key] == v[key])]
                v["use"] = float(np.median(same)) if same else 1.0
    fill(bat, None); fill(pit, "role")
    vec = lambda a: a / a.sum()

    def mix(P, team):
        """다른 9팀 선수 벡터 · 무게(팀마다 1/9, 팀 안에서는 출전량 비율)."""
        V, W = [], []
        others = [t for t in teams if t != team]
        for t in others:
            ks = [k for k in P if k[0] == t]
            u = np.array([P[k]["use"] for k in ks]); u = u / u.sum()
            V += [vec(P[k]["a"]) for k in ks]; W += list(u / len(others))
        return np.array(V), np.array(W)
    rng = np.random.default_rng(seed)

    def line(side, a, opp, w, n=None):
        v = vec(a)
        q = v[None, :] * opp / np.where(L > 0, L, 1)
        q = q / q.sum(1, keepdims=True)
        m = (q * w[:, None]).sum(0)                                   # 상대 섞은 타석당 결과
        if n is None:                                                 # 투수 — 144이닝 = 아웃 432
            n = int(round(IP * 3 / m[OUT].sum()))
        res = dict(타석=n)
        for s, cats in STAT.items():
            m0, ms = v[cats].sum(), m[cats].sum()
            tot = a.sum() * WIDEN[side][s]
            p = np.clip(rng.beta(m0 * tot, (1 - m0) * tot, nd) * ms / m0, 0, 1)
            x = rng.binomial(n, p)
            res[s] = ms * n
            res[s + "_10"], res[s + "_90"] = np.percentile(x, 10), np.percentile(x, 90)
        return res, m, n
    bt, pt = [], []
    for (t, c, name), v in bat.items():
        V, W = mix(pit, t)
        r, m, n = line("타자", v["a"], V, W, N_BAT)
        h, bb, ab = m[STAT["안타"]].sum() * n, m[STAT["볼넷사구"]].sum() * n, n - m[STAT["볼넷사구"]].sum() * n
        tb = (m * TBW).sum() * n
        bt.append(dict(팀=t, 이름=name, 코드=c, 집단=v["grp"], 전년도타석=int(v["n1"]),
                       타율=h / ab, 출루율=(h + bb) / n, 장타율=tb / ab, OPS=(h + bb) / n + tb / ab, **r))
    for (t, c, name), v in pit.items():
        V, W = mix(bat, t)
        r, m, n = line("투수", v["a"], V, W)
        h, bb = m[STAT["안타"]].sum() * n, m[I["BB"]] * n
        pt.append(dict(팀=t, 이름=name, 코드=c, 역할=v["role"], 집단=v["grp"], 전년도타석=int(v["n1"]),
                       피안타율=m[STAT["안타"]].sum() / (1 - m[STAT["볼넷사구"]].sum()), WHIP=(h + bb) / IP, **r))
    B = pd.DataFrame(bt).sort_values(["팀", "OPS"], ascending=[True, False]).reset_index(drop=True)
    P = pd.DataFrame(pt).sort_values(["팀", "역할", "WHIP"], ascending=[True, False, True]).reset_index(drop=True)
    return B, P


def show(df, side):
    """보기 좋게 — '예상 (10 ~ 90 %)'."""
    x = df.copy()
    for s in STAT:
        x[s] = [f"{m:.0f} ({a:.0f} ~ {b:.0f})" for m, a, b in zip(x[s], x[s + "_10"], x[s + "_90"])]
        x = x.drop(columns=[s + "_10", s + "_90"])
    if side == "타자":
        for c in ("타율", "출루율", "장타율", "OPS"):
            x[c] = AD.kbo_rate(x[c]).map(lambda v: f"{v:.3f}")
        return x[["팀", "이름", "집단", "전년도타석", "타율", "출루율", "장타율", "OPS", "홈런", "안타", "볼넷사구", "삼진"]]
    x["피안타율"] = AD.kbo_rate(x.피안타율).map(lambda v: f"{v:.3f}"); x["WHIP"] = x.WHIP.map(lambda v: f"{v:.2f}")
    return x[["팀", "이름", "역할", "집단", "전년도타석", "타석", "피안타율", "WHIP", "삼진", "볼넷사구", "안타", "홈런"]].rename(columns={"타석": "상대타자", "안타": "피안타", "홈런": "피홈런"})

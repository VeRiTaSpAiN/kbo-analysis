"""
두 주자가 깔린 타석 (동시 출루)
==============================
(`_4_offense_lineup` 13부)

앞 타자 a → 뒤 타자 b 가 같은 반이닝에 **연속으로** 타석에 서고, 그다음 타자 c 의 타석이 시작될 때
a · b 가 **둘 다 루상**에 있으면 '두 주자 루상' 한 번입니다. c 가 두 주자를 두고 치는 타점 기회를 그대로 셉니다.

    기회            a → b 연속 타석 (같은 반이닝)
    기회당 비율      두 주자 루상 / 기회                   — 앞 두 타자가 밥상을 차리는 정도
    경기당 횟수      두 주자 루상 / 경기 = 경기당 기회 × 기회당 비율
                    — c 타자가 시즌에 받는 기회. **타순을 정할 때 보는 값**은 이쪽입니다
    그 상황 RE       그때 아웃 · 주자 상태의 기대득점 (같은 시즌 리그 RE24)
    이닝 끝까지 득점  c 타석부터 이닝 끝까지 실제 득점

루상 판정은 타석 시작 상태의 on_1b ~ on_3b(주자의 타순 자리) — 그 자리 대주자도 같은 주자로 셉니다.
출루한 뒤 도루사 · 견제사 · 주루사로 지워졌으면 루상이 아닙니다.

⚠️ 자리 비교는 그 자리에 선 선수에 좌우되고, 1 → 2 는 매 경기 1회(무사 · 첫 선발 상대)에 반드시 기회가
생기지만 9 → 1 은 이닝이 9번까지 와야 생깁니다 — 자리 자체의 효과로 읽지 마십시오. 오스틴을 어디에 둘지 같은
판단은 타석 수 · 아웃 상황까지 넣어 계산하는 엔진(`_4_offense_lineup` 12부)으로 합니다.
"""

import numpy as np
import pandas as pd

import _3_kbo_offense as O

KEY = ["game_id", "inn", "ord"]
_NEXT = ("slot", "batter", "outs", "on_1b", "on_2b", "on_3b", "득점", "이후득점")


def pa_table(p, seasons=None):
    """투구 df -> 타석 df (전 팀). 타석 시작 상태 · 그 타석 득점 · 이닝 끝까지 득점 · 같은 반이닝 다음 두 타석."""
    d = p
    if seasons is not None and "season" in d.columns:
        d = d[d["season"].astype(str).isin([str(s) for s in seasons])]
    pa = O.pa_table(d, verbose=False)
    pa["inn"] = pd.to_numeric(pa["inning"], errors="coerce")
    pa["ord"] = pa["half"].map({"T": 0, "B": 1})
    pa = pa.sort_values(["game_id", "inn", "ord", "pa_no"]).reset_index(drop=True)
    for c in ("home_score", "away_score", "final_home_score", "final_away_score", "outs", "on_1b", "on_2b", "on_3b"):
        pa[c] = pd.to_numeric(pa[c], errors="coerce")
    # 득점 귀속: 이 타석 시작 점수 → 그 경기 다음 타석 시작 점수 (`_3_lineup_actual.pa_stream` 과 같음)
    home = pa["bat_team"] == pa["home_team"]
    our = np.where(home, pa["home_score"], pa["away_score"])
    g = pa.groupby("game_id", sort=False)
    nh, na = g["home_score"].shift(-1), g["away_score"].shift(-1)
    end = np.where(home, nh, na)
    end = np.where(nh.isna(), np.where(home, pa["final_home_score"], pa["final_away_score"]), end)
    pa["득점"] = np.clip(end - our, 0, None)
    pa["slot"] = pd.to_numeric(pa["bat_order"], errors="coerce")
    pa = pa[pa["slot"].notna()].copy()
    pa["slot"] = pa["slot"].astype(int)
    pa["team"], pa["batter"] = pa["bat_team"], pa["batter_name"]
    pa["bs"] = ((pa["on_1b"] > 0).astype(int) + 2 * (pa["on_2b"] > 0).astype(int)
                + 4 * (pa["on_3b"] > 0).astype(int))
    pa["이후득점"] = pa.iloc[::-1].groupby(KEY, sort=False)["득점"].cumsum().iloc[::-1]
    for k in (1, 2):
        sh = pa.groupby(KEY, sort=False)[list(_NEXT)].shift(-k)
        for c in _NEXT:
            pa[f"{c}_{k}"] = sh[c]
    keep = (["game_id", "game_date", "team", "inn", "ord", "pa_no", "slot", "batter", "outs",
             "on_1b", "on_2b", "on_3b", "bs", "득점", "이후득점"] + [f"{c}_{k}" for k in (1, 2) for c in _NEXT])
    return pa[keep].reset_index(drop=True)


def re24(pa):
    """{(아웃, 주자상태): 그 상태에서 이닝 끝까지 평균 득점} — 넘긴 타석 전체(보통 리그)로."""
    return pa.groupby(["outs", "bs"])["이후득점"].mean()


def _on(x, sa, sb):
    """다음다음 타석(c) 시작 때 sa · sb 자리 주자가 둘 다 루상인가."""
    r = x[["on_1b_2", "on_2b_2", "on_3b_2"]].to_numpy()
    sa = np.asarray(sa).reshape(-1, 1)
    sb = np.asarray(sb).reshape(-1, 1)
    return (r == sa).any(axis=1) & (r == sb).any(axis=1)


def _summary(opp, ev, games, re, label, c_pa=None):
    n, k = len(opp), len(ev)
    bs2 = ((ev["on_1b_2"] > 0).astype(int) + 2 * (ev["on_2b_2"] > 0).astype(int) + 4 * (ev["on_3b_2"] > 0).astype(int))
    rv = np.array([re.get((o, b), np.nan) for o, b in zip(ev["outs_2"], bs2)]) if k else np.array([])
    r = {"조합": label, "경기": int(games), "기회": n, "경기당 기회": round(n / games, 3) if games else np.nan,
         "두 주자 루상": k, "기회당 비율%": round(100 * k / n, 2) if n else np.nan,
         "비율 SE%": round(100 * np.sqrt(k / n * (1 - k / n) / n), 2) if n else np.nan,
         "경기당 횟수": round(k / games, 3) if games else np.nan,
         "0아웃": int((ev["outs_2"] == 0).sum()), "1아웃": int((ev["outs_2"] == 1).sum()),
         "2아웃": int((ev["outs_2"] == 2).sum()),
         "그 상황 RE": round(float(np.nanmean(rv)), 3) if k else np.nan,
         "이닝 끝까지 득점": round(float(ev["이후득점_2"].mean()), 3) if k else np.nan,
         "득점 SE": round(float(ev["이후득점_2"].std(ddof=1) / np.sqrt(k)), 3) if k > 1 else np.nan}
    if c_pa is not None:
        r["다음 타자 전체 타석 이후득점"] = round(float(c_pa["이후득점"].mean()), 3) if len(c_pa) else np.nan
    return r


def _games(pa):
    return int(pa.groupby("team")["game_id"].nunique().sum())


def chain(pa, a, b, re):
    """타순 자리 a → b (연속) → c(= b 다음 자리) 타석. 반환 dict."""
    c = b % 9 + 1
    opp = pa[(pa["slot"] == a) & (pa["slot_1"] == b)]
    ev = opp[(opp["slot_2"] == c) & _on(opp, a, b)]
    return _summary(opp, ev, _games(pa), re, f"{a}→{b} → {c}번 타석", pa[pa["slot"] == c])


def consecutive(pa, re):
    """연속한 타순 자리 9개 (1→2 … 9→1)."""
    return pd.DataFrame([chain(pa, a, a % 9 + 1, re) for a in range(1, 10)])


def players(pa, names, re):
    """이름 순서대로 붙은 두 선수(names[i] → names[i+1], 마지막 → 첫째)가 실제로 연속 타석에 섰을 때.
    경기당 횟수는 두 선수가 붙어 선 경기 수와 무관하게 전체 경기로 나눈 값이라 자리 표와 직접 비교하지 마십시오."""
    rows = []
    for i, A in enumerate(names):
        B = names[(i + 1) % len(names)]
        opp = pa[(pa["batter"] == A) & (pa["batter_1"] == B)]
        ev = opp[opp["slot_2"].notna() & _on(opp, opp["slot"], opp["slot_1"])]
        r = _summary(opp, ev, _games(pa), re, f"{A}→{B}")
        rows.append({k: v for k, v in r.items() if k not in ("경기", "경기당 기회", "경기당 횟수")})
    return pd.DataFrame(rows)


def team_compare(pa_all, a, b, re):
    """10개 팀의 같은 자리 조합 — 경기당 횟수 순."""
    rows = [{"팀": tm, **{k: v for k, v in chain(g, a, b, re).items() if k != "조합"}}
            for tm, g in pa_all.groupby("team")]
    return pd.DataFrame(rows).sort_values("경기당 횟수", ascending=False).reset_index(drop=True)

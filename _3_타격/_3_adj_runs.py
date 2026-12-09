"""
조정 득점 — 지워진 주자도 루에 남아 있었다면 (2번 노트북 B 묶음 · 2026-10-15 사용자 정의)
=================================================================================
타자가 타구로 앞 주자를 지우고 대신 루에 섰는데(야수선택 · 땅볼로 출루 · 번트 실패 · '병살타로 출루'),
그 타자가 나중에 홈을 밟으면 — 그 득점은 **그가 지운 주자 전원에게 1점씩** 주고, 그 타자는 0점.

    예) 1 · 2루 → '병살타로 출루'(주자 둘 아웃, 타자 1루, 2사 1루) → 다음 타자 홈런
        공식: 병살타 친 타자 1 · 홈런 타자 1 (팀 2)
        조정: 지워진 두 주자 각 1 · 병살타 친 타자 0 · 홈런 타자 1 (팀 3)

규칙(사용자 결정 10-15)
  · 대상 = 타자가 출루하면서 같은 플레이로 앞 주자가 지워진 경우 — 출루 결과가 야수선택(FC · '땅볼로 출루' ·
    번트 땅볼로 출루) 또는 '병살타로 출루'(GIDP · TP). 낫아웃 '다른주자 수비로 출루' · 실책 출루 중 주자 아웃은 넣지 않음.
  · 대신 나간 타자가 **득점할 때만** 줌. 득점 못 하면 아무도 받지 않음(확률로 추정하지 않음 — 실제 기록만).
  · 대신 나간 타자가 또 지워지면(연쇄) 처음 지워진 주자들까지 이어서 넘김.
  · 보통 병살타(타자도 아웃)처럼 대신 나간 타자가 없으면 대상 아님.
  · 대주자가 홈을 밟아도 처음 나간 타자의 득점(11부 `_3_reach_runs` 와 같음).
  · 그래서 팀 조정 득점은 실제 득점보다 크거나 같음 — '지워진 주자 수 − 1' 만큼(병살타로 출루 뒤 득점이면 +1).
    실제 득점과 합계를 맞대는 지표가 아닙니다.

입력은 11부 `_3_reach_runs.run_all` 이 돌려준 추적 결과(`rr["추적"]` · `rr["타석"]`)를 그대로 씁니다.
"""

import numpy as np
import pandas as pd

import _3_kbo_offense as K

REPLACE_EVT = {"FC", "GIDP", "TP"}            # 대신 나간 타자의 출루 결과
ERASE = {"병살타", "땅볼·야수선택"}            # 지워짐 갈래(_3_reach_runs.ERASE_KINDS)


def links(raw, pa):
    """대신 나간 타자(행) × 그가 지운 주자 목록. raw = 추적 표(출루 하나 = 한 행)."""
    t = raw.reset_index(drop=True).copy()
    P = pa.set_index(["game_id", "pa_no"])
    t["이름"] = [P.loc[(g, p), "batter_name"] if (g, p) in P.index else None for g, p in zip(t.game_id, t.pa_no)]
    out, anom = [], []
    for (gid, inn, half), g in t.groupby(["game_id", "이닝", "half"], sort=False):
        g = g.sort_values("pa_no")
        credit = {}                                       # 행 번호 → 처음 지워진 주자 행 번호들
        for i, r in g.iterrows():
            if r.출루결과 not in REPLACE_EVT:
                continue
            q = P.loc[(gid, r.pa_no)]
            outs = [nm for base, nm, act in K._both(q.runner_moves, q.runner_events)
                    if base != "타자주자" and "아웃" in act and nm != q.batter_name]   # 타자 본인이 뒤에 몰려 아웃된 것은 뺌
            gone = []
            for nm in outs:
                c = g[(g.pa_no < r.pa_no) & (g.끝상태 == "아웃") & g.아웃유형.isin(ERASE)
                      & ((g.이름 == nm) | (g.대주자 == nm))]
                if len(c) == 0:
                    anom.append((gid, inn, half, r.pa_no, nm))
                    continue
                j = c.index[-1]
                gone += credit.get(j, [j])                # 연쇄 — 처음 주자까지
            if gone:
                credit[i] = gone
                out.append({"game_id": gid, "이닝": inn, "half": half, "pa_no": r.pa_no, "팀": r.팀,
                            "대신 나간 타자": r.타자, "code": r.code, "출루결과": r.출루결과,
                            "지워진 주자": " · ".join(t.loc[gone, "타자"]), "_gone": gone, "_i": i,
                            "대신 나간 타자 득점": r.끝상태 == "득점"})
    L = pd.DataFrame(out)
    A = pd.DataFrame(anom, columns=["game_id", "이닝", "half", "pa_no", "못 찾은 주자"])
    return t, L, A


def table(raw, pa, team="LG"):
    """선수별 공식 득점 · 조정 득점, 팀 합계, 사례 목록."""
    t, L, A = links(raw, pa)
    code = pd.Series(t.code.values)
    got = pd.Series(0, index=t.index)                    # 받은 득점(지워졌지만 인정)
    lost = pd.Series(0, index=t.index)                   # 빼앗긴 득점(대신 나가 들어왔지만 0)
    if len(L):
        for _, r in L[L["대신 나간 타자 득점"]].iterrows():
            lost[r._i] += 1
            for j in r._gone:
                got[j] += 1
    t["받은득점"], t["빼앗긴득점"] = got, lost
    t["득점1"] = (t.끝상태 == "득점").astype(int)
    key = ["code", "타자"]
    b = t.groupby(key).agg(주자득점=("득점1", "sum"), 받은득점=("받은득점", "sum"),
                           빼앗긴득점=("빼앗긴득점", "sum")).reset_index()
    import _1_namecheck as _nc
    hr = pd.Series(pa.evt.eq("HR").values, index=_nc.code_str(pa.batter_code).values).groupby(level=0).sum()
    lab = pa.assign(code=_nc.code_str(pa.batter_code).values).groupby("code").batter_label.first()
    b = b.set_index("code").reindex(b.code.tolist() + [c for c in hr.index if c not in set(b.code)])
    b["타자"] = b.타자.fillna(pd.Series(lab))
    b = b.fillna(0)
    b["홈런"] = pd.Series(hr).reindex(b.index).fillna(0).astype(int)
    for c in ("주자득점", "받은득점", "빼앗긴득점"):
        b[c] = b[c].astype(int)
    b["공식득점"] = b.주자득점 + b.홈런
    b["조정득점"] = b.공식득점 + b.받은득점 - b.빼앗긴득점
    b["차이"] = b.조정득점 - b.공식득점
    b = b.reset_index()[["code", "타자", "공식득점", "조정득점", "차이", "받은득점", "빼앗긴득점", "홈런"]]
    b = b.sort_values(["조정득점", "공식득점"], ascending=False).reset_index(drop=True)
    tm = pd.DataFrame([{"팀": team, "공식 득점": int(b.공식득점.sum()), "조정 득점": int(b.조정득점.sum()),
                        "대신 나간 사례": len(L), "그중 대신 나간 타자 득점": int(L["대신 나간 타자 득점"].sum()) if len(L) else 0,
                        "받은 득점 합": int(b.받은득점.sum()), "빼앗긴 득점 합": int(b.빼앗긴득점.sum())}])
    cases = L.drop(columns=["_gone", "_i"]) if len(L) else L
    return {"선수": b, "팀": tm, "사례": cases, "못찾음": A}


# ============================================================ 가상 주자(확률) — 19-2부 (10-15)
REACHED = {"1B", "2B", "3B", "BB", "HBP", "ROE", "FC", "CI"}


def score_table(raw):
    """P(그 주자가 득점 | 베이스, 아웃) — 출루한 플레이 뒤 상태 기준 실측(잘린 반이닝 · 3아웃 동시 제외).
    리그 전체 추적(`_3_reach_runs.track(team=None)`)으로 만드세요 — 한 팀이면 칸이 작아 흔들립니다."""
    T = raw[~raw.잘린반이닝 & raw.아웃.lt(3)]
    return T.assign(s=T.끝상태.eq("득점")).groupby(["베이스", "아웃"]).s.mean()


def virtual(raw, pa, P):
    """타자의 타구로 지워진 주자 전원(보통 병살타 포함)을 '지워지지 않았다면' 으로 보고 득점 확률을 더함.

    가정: 그 주자는 다음 베이스에 살아 있음(3루 주자 → 득점 1), 아웃 수 = 플레이 전 아웃 + 타자 아웃(그 주자 아웃만 뺌),
    득점 확률 = P(베이스, 아웃) 리그 실측. 대신 나간 타자의 실제 득점은 그대로 둠(둘 다 루에 있는 것으로 봄).
    돌려줌: 지워진 주자 한 명 = 한 행(p = 더할 기대 득점)."""
    t = raw.reset_index(drop=True)
    Pa = pa.set_index(["game_id", "pa_no"])
    name = [Pa.loc[(g, p), "batter_name"] if (g, p) in Pa.index else None for g, p in zip(t.game_id, t.pa_no)]
    t = t.assign(이름=name)
    er = t[(t.끝상태 == "아웃") & t.아웃유형.isin(ERASE)]
    rows = []
    for (gid, inn, half), g in er.groupby(["game_id", "이닝", "half"]):
        q = pa[(pa.game_id == gid) & (pa.inning == inn) & (pa.half == half)].sort_values("pa_no")
        for i, r in g.iterrows():
            nm = {r.이름, r.대주자} - {"", None}
            hit = None
            for _, x in q[q.pa_no >= r.pa_no].iterrows():
                for base, n, act in K._both(x.runner_moves, x.runner_events):
                    if n in nm and "아웃" in act and base != "타자주자":
                        hit = (x, int(base[0]))
                        break
                if hit:
                    break
            if not hit:
                rows.append({"팀": r.팀, "code": r.code, "타자": r.타자, "갈래": r.아웃유형, "p": np.nan})
                continue
            x, b0 = hit
            bat_out = 0 if (x.evt in REACHED or "출루" in str(x.result_core)) else 1
            o2, b2 = int(x.outs) + bat_out, b0 + 1
            p = 1.0 if b2 >= 4 else (0.0 if o2 >= 3 else float(P.get((b2, o2), np.nan)))
            rows.append({"game_id": gid, "이닝": inn, "half": half, "pa_no": x.pa_no, "팀": r.팀, "code": r.code,
                         "타자": r.타자, "갈래": r.아웃유형, "원래베이스": b0, "가정베이스": b2, "가정아웃": o2, "p": p})
    return pd.DataFrame(rows)


def virtual_table(V, adj_players):
    """선수별 — 공식 득점 · 조정 득점(19부) · 가상으로 더한 기대 득점 · 가상 조정 득점."""
    b = adj_players.set_index("code").copy()
    b["가상 더함"] = V.groupby("code").p.sum().reindex(b.index).fillna(0).round(3)
    b["지워진 횟수"] = V.groupby("code").size().reindex(b.index).fillna(0).astype(int)
    b["가상 조정득점"] = (b.공식득점 + b["가상 더함"]).round(3)
    return (b.reset_index()[["code", "타자", "공식득점", "조정득점", "지워진 횟수", "가상 더함", "가상 조정득점"]]
            .sort_values("가상 더함", ascending=False).reset_index(drop=True))

"""
대타 · 대주자 성과 (2026-11-15 사용자)
====================================================================================================
대타 — "우투면 좌타, 또는 그 투수 상대로 성적이 좋을 때 넣는다"
  대타 타석 = 'N번타자 A : 대타 B (으)로 교체' 뒤 B 의 첫 타석 결과.
  본 것: 대타 타석 성적(타율 · 출루율 · 장타율 · OPS · 타석당 득점 가치 RE24), 손 유리(투수와 반대 손)/불리, 그 투수 상대 전적(그날 전까지, 5시즌 안),
        같은 선수의 선발 출전 타석 · 빠진 타자의 그 시즌 성적과의 비교.

대주자 — "대주자로 바뀌어서 득점한 건지, 안 바꿔도 득점인지. 대주자가 도루해서 득점했다면 원래 주자는 도루를 안 했을 것"
  교체 순간부터 그 반이닝이 끝날 때까지 실제로 일어난 일을 그대로 두고 **주자만 원래 주자로** 다시 굴립니다(`_2_inherited.walk` 의 주자 추적).
    도루 · 도루 실패 · 견제사   원래 주자는 뛰지 않았다고 봄 → 제자리(도루로 산 베이스도, 도루하다 죽은 것도 없던 일).
                               대주자가 죽은 뒤는 실제 기록이 없으므로 원래 주자가 남은 그 베이스 · 아웃의 리그 득점 확률을 씀
    폭투 · 포일 · 보크 · 실책 · 볼넷 · 사구 · 홈런    대주자와 같은 만큼 진루
    안타 · 뜬공 · 땅볼 때 진루  대주자가 간 만큼을 원래 주자도 갈 확률 = (원래 주자 발 묶음이 거기까지 가는 비율) ÷ (대주자 발 묶음의 비율), 1 이하.
                               못 가면 한 베이스 덜 감. 발 묶음 = `_3_speed_group`(느림 1~3 · 보통 4~6 · 빠름 7~9 — 원래 주자가 표에 없으면 리그,
                               대주자가 없으면 빠름), 비율 = 결과 × 출발 베이스 × 아웃 실측(5시즌 합, 표본 20 미만이면 리그 → 아웃 무시).
                               같은 묶음끼리면 차이 0 — 대주자가 못 간 베이스를 원래 주자가 가는 일은 없다고 봄.
    포스아웃 · 병살 · 주루사    원래 주자도 아웃
  → '원래 주자였어도 득점' 확률(`안바꿔도`) · 대주자 가치 = 실제 득점 − 그 확률. 둘로 나눔:
    도루 몫 = (도루는 그대로 두고 발만 원래 주자) − (도루도 없음)      발 몫 = 실제 − (도루는 그대로 두고 발만 원래 주자)

통계적으로 짚을 점
  - 주자 한 명만 바꿔 굴립니다 — 그 주자가 덜 갔다면 뒤 주자 · 타자가 막혔을 연쇄, 수비 위치 · 투구가 달라졌을 것은 넣지 않습니다.
  - 대주자 한 번의 가치는 0 아니면 ±1 에 가까워 선수 한 명의 한 시즌 합은 크게 흔들립니다(±: 교체마다 독립으로 본 1 SE).
  - 대주자는 뒤 이닝 수비 · 타석도 맡습니다 — 여기서는 주루만 봅니다.
  - 대타는 좋은 투수 · 중요한 순간에 나오므로 선발 출전 타석과 조건이 다릅니다(리그 전체로도 대타 성적이 낮은 것이 보통).
"""

import re

import numpy as np
import pandas as pd

import _3_kbo_offense as K
import _3_re24 as RE
import _3_wo_expect as WOX              # 12-04 사용자 — 끝내기 안타 기대 RE24
import _2_rule1202 as R12              # 12-04 사용자 ㉣ — 타석 도중 투수 교체 타석은 뺌
import _3_re24pp as PP                 # 12-04 사용자 ㉦-4 — 대타 RE24++(공식 표 · 바뀐 타석만 · 끝내기 계속 가정)
import _1_namecheck as _nc
import _2_inherited as IH              # 12-03 — 함수 안 import 를 맨 위로(calc_hash 가 따라가게) · 주자 추적 · 득점 확률 · 이동 글 꼴
from _1_outcomes import outcome_of     # 12-03 — 대주자 나누기(새 규칙): 타구 종류(단타 · 내야안타 · 2루타 · 땅볼 · 뜬공 · 내야뜬공 · 희생번트)

_PH = re.compile(r"^(?:(\d)번타자|대타)\s+(?P<old>.+?)\s*:\s*대타\s+(?P<new>.+?)\s*\(으\)로 교체")
TIER = {1: "느림", 2: "느림", 3: "느림", 4: "보통", 5: "보통", 6: "보통", 7: "빠름", 8: "빠름", 9: "빠름"}
FORCE_KEEP = ("1B", "2B", "3B", "HR", "BB", "HBP", "IBB", "SF")     # 이 결과에서 주자가 죽었으면 더 가다 죽은 것(원래 주자는 자기 분포로)
MIN_N = 20
SPEED_EVT = ("1B", "2B", "OUT", "SF", "FC", "ROE", "GIDP", "SH")   # 발에 따라 한 베이스 더 가고 못 가는 결과(볼넷 · 사구 · 홈런 · 3루타는 누구나 같음)


# ════════════════════════════════════════════════════════════════ 대타
def pinch_hits(d, epa, *, verbose=True):
    """투구 표 → 대타 타석 하나 = 한 줄(결과 · 득점 가치 · 손 유리 · 그 투수 상대 전적 · 빠진 타자), 그리고 전 타석 표.
    epa = 엔진 타석표(2번 `engine_pa()` — RE24++ 의 분석 판정 재료, 12-04 ㉦-4). 득점 가치 두 칸: RE24(공식) · RE24++(사용자 지표) — 둘 다 그 시즌 리그 평균 타석을 빼 0 = 평균."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    pa = RE.pa_states(d, verbose=False)
    tab = RE.re_table(pa, verbose=False)
    pa = RE.re24(pa, tab, verbose=False)
    if pa.season.isna().any():                                       # 12-04 검토 — 시즌이 빈 타석은 아래 시즌 묶음에서 조용히 빠지므로 멈춤
        raise ValueError(f"pinch_hits: 시즌이 빈 타석 {int(pa.season.isna().sum())}개")
    pa = pd.concat([WOX.expect(g, d, str(int(s_)), verbose=False) for s_, g in pa.groupby("season", sort=False)], ignore_index=True)  # 12-04 사용자 — 끝내기 안타는 실제 친 만큼(루타 · 득점 가치 — `_3_wo_expect` 기대 RE24, 13부 · 9 · 10 · 11번과 같은 몫) — 시즌마다
    pa = PP.per_pa(pa, epa, tab, d)                                  # 12-04 ㉦-4 — RE24++(같은 공식 표 · `_3_re24pp`)
    pp_note = pa.attrs.get("RE24++ 알림", "")
    col = "RE24"                                                     # 12-04 ㉦-4 — 득점 가치 = 공식 RE24(오전 '기대 RE24' 를 되돌림) · 사용자 지표는 RE24++ 칸
    # 12-04 사용자 ㉣ — 타석 도중 투수 교체 타석(던진 투수가 둘 이상)은 뺌: 손 유리 · 상대 전적이 마지막 투수 기준이라 앞 투수의 공이 섞임.
    #   리그 평균(0 기준) · 상대 전적 · 전 타석 표에서 빼고, 대타 타석은 '교체 뒤 첫 타석'을 고른 다음에 그 타석이 도중 교체면 뺌(다음 타석으로 넘기지 않음).
    mc = R12.mid_change(d)
    mid = R12.mid_mask(pa, mc)
    # 11-23 사용자 — 득점 가치는 '리그 평균 타석 대비': 타석 RE24 − 그 시즌 리그 평균 타석의 RE24(그래서 리그 평균 타석 = 정확히 0).
    #   타석 RE24 의 리그 평균은 0 이 아님(3아웃 전에 끝난 반이닝의 득점은 RE24 에 들어가지만 그 반이닝은 RE 표를 만들 때 빠짐 — `_3_re24`).
    #   빼기 전 값은 rv0(표의 '득점 가치/100타석(원래)').
    pa["rv0"] = pa[col]
    pa["rv"] = pa[col] - pa[col].where(~mid).groupby(pa["season"]).transform("mean")      # 12-04 ㉣ — 평균은 도중 교체 타석 빼고
    pa["rvp0"] = pa["RE24++"]
    pa["rvp"] = pa["RE24++"] - pa["RE24++"].where(~mid).groupby(pa["season"]).transform("mean")   # 12-04 ㉦-4 — RE24++ 도 그 시즌 리그 평균 타석을 빼 0 = 평균
    pa["bcode"] = _nc.code_str(pa["batter_code"]).values
    fl = d.groupby(["game_id", "pa_no"]).agg(pcode=("pitcher_code", "last"), stance=("stance", "last"), throws=("throws", "last"), game_date=("game_date", "first")).reset_index()
    pa = pa.drop(columns=[c for c in ("pcode", "stance", "throws", "game_date") if c in pa.columns]).merge(fl, on=["game_id", "pa_no"], how="left")
    if len(pa) != len(mid):                                       # 검토 — merge 로 줄 수가 바뀌면 도중 교체 표시(mid)가 어긋나므로 멈춤
        raise ValueError(f"pinch_hits: 투수 · 손 붙이기 뒤 타석 수가 바뀜 {len(mid)} → {len(pa)}")
    pa["pcode"] = _nc.code_str(pa["pcode"]).values
    pa["bb"] = pa.evt.isin(["BB", "IBB", "HBP"]).astype(int)
    pa["sf"] = (pa.evt == "SF").astype(int)
    ann = []
    s = d[d.subs.fillna("").str.contains("대타")]
    for r in s.itertuples(index=False):
        for part in r.subs.split(" | "):
            m = _PH.match(part.strip())
            if m:
                ann.append((r.game_id, r.pa_no, r.bat_team, m.group("old").strip(), m.group("new").strip()))
    A = pd.DataFrame(ann, columns=["game_id", "ann_pa", "팀", "빠진타자", "대타"]).drop_duplicates(["game_id", "대타"], keep="last")
    x = pa.merge(A, left_on=["game_id", "batter_name"], right_on=["game_id", "대타"], how="inner")
    x = x[x.pa_no >= x.ann_pa].sort_values(["game_id", "대타", "pa_no"]).groupby(["game_id", "대타"], sort=False).head(1).copy()
    x["_mid"] = R12.mid_mask(x, mc) if len(x) else np.zeros(0, bool)
    n_mid_x = int(x["_mid"].sum())
    x = x[~x["_mid"]].drop(columns="_mid")                       # 12-04 ㉣ — 대타 타석이 도중 교체면 뺌
    code_of = pa.groupby(["game_id", "batter_name"])["bcode"].first()     # 빠진 타자 코드는 모든 타석으로(검토 — 첫 타석이 도중 교체여도 견주기에서 안 빠지게)
    pa = pa[~mid].reset_index(drop=True)                          # 12-04 ㉣ — 상대 전적 · 전 타석 표에서도 뺌
    x["유리"] = np.where(x.stance.isin(["L", "R"]) & x.throws.isin(["L", "R"]), np.where(x.stance != x.throws, "반대 손(유리)", "같은 손"), "모름")
    # 그 투수 상대 전적 — 그날 전까지
    h = pa[["bcode", "pcode", "game_date", "is_ab", "is_hit", "tb", "bb", "sf"]].sort_values("game_date")
    g = h.groupby(["bcode", "pcode"])
    for c in ("is_ab", "is_hit", "tb", "bb", "sf"):
        h["c_" + c] = g[c].cumsum() - h[c]
    h["c_n"] = g.cumcount()
    day = h.groupby(["bcode", "pcode", "game_date"])[["c_n", "c_is_ab", "c_is_hit", "c_tb", "c_bb", "c_sf"]].first().reset_index()
    x = x.merge(day, on=["bcode", "pcode", "game_date"], how="left")
    x["전적 타석"] = x["c_n"].fillna(0).astype(int)
    den = (x.c_is_ab + x.c_bb + x.c_sf)
    x["전적 OPS"] = ((x.c_is_hit + x.c_bb) / den.where(den > 0) + x.c_tb / x.c_is_ab.where(x.c_is_ab > 0))
    x["빠진코드"] = [code_of.get((g_, n_), "") for g_, n_ in zip(x.game_id, x["빠진타자"])]
    if verbose:
        print(f"대타 교체 {len(A):,}번 · 그중 타석 결과가 있는 대타 타석 {len(x):,}(타석 도중 투수 교체 대타 타석 {n_mid_x} 뺌 · 전 타석에서 도중 교체 {int(mid.sum())} 뺌)")
    x.attrs["뺀 도중 교체 대타 타석"] = n_mid_x
    x.attrs["RE24++ 알림"] = pp_note
    x.attrs["뺀 도중 교체 타석"] = int(mid.sum())
    return x.reset_index(drop=True), pa


def line(x):
    ab, h, tb, bb, sf = x.is_ab.sum(), x.is_hit.sum(), x.tb.sum(), x.bb.sum(), x.sf.sum()
    obp = (h + bb) / (ab + bb + sf) if ab + bb + sf else np.nan
    slg = tb / ab if ab else np.nan
    return pd.Series({"타석": len(x), "타율": h / ab if ab else np.nan, "출루율": obp, "장타율": slg, "OPS": obp + slg,
                      "득점 가치/100타석": x.rv.mean() * 100 if len(x) else np.nan, "± ": x.rv.std(ddof=1) / np.sqrt(len(x)) * 100 if len(x) > 1 else np.nan,
                      "득점 가치/100타석(원래)": x.rv0.mean() * 100 if len(x) and "rv0" in x else np.nan,   # 11-23 — 리그 평균을 빼기 전(타석 RE24 그대로)
                      "득점 가치++/100타석": x.rvp.mean() * 100 if len(x) and "rvp" in x else np.nan,     # 12-04 ㉦-4 — RE24++ − 리그 평균
                      "± (++)": x.rvp.std(ddof=1) / np.sqrt(len(x)) * 100 if len(x) > 1 and "rvp" in x else np.nan})


def ph_summary(X, pa):
    """대타 요약 — ① 전체 · 손 유리별 · 전적별 ② 시즌별 ③ 비교(같은 선수의 선발 출전 타석, 빠진 타자의 시즌 성적)."""
    key = set(zip(X.game_id, X.pa_no))
    ph_games = set(zip(X.game_id, X.bcode))
    other = pa[[(g, b) not in ph_games for g, b in zip(pa.game_id, pa.bcode)]]
    a = pd.concat([line(X).rename("대타 타석 전체"), line(other).rename("(참고) 대타가 아닌 타석 전체")], axis=1).T
    b = X.groupby("유리").apply(line)
    X = X.assign(전적=np.select([X["전적 타석"] == 0, X["전적 타석"] < 5, X["전적 OPS"] >= 0.8], ["처음 만남", "1~4타석", "5타석 이상 · 전적 OPS .800 이상"], "5타석 이상 · 전적 OPS .800 미만"))
    c = X.groupby("전적").apply(line)
    s = X.groupby("season").apply(line)
    # 같은 선수 · 같은 시즌 — 선발 출전(대타로 나온 경기가 아닌) 타석 OPS 를 대타 타석 수로 가중
    so = other.groupby(["season", "bcode"]).apply(lambda t: line(t)[["OPS", "득점 가치/100타석", "타석"]])
    j = X.merge(so.rename(columns={"OPS": "자기 OPS", "득점 가치/100타석": "자기 rv", "타석": "자기 타석"}), left_on=["season", "bcode"], right_index=True, how="left")
    j = j.merge(so.rename(columns={"OPS": "빠진 OPS", "득점 가치/100타석": "빠진 rv", "타석": "빠진 타석"}), left_on=["season", "빠진코드"], right_index=True, how="left")
    ok = j[(j["자기 타석"] >= 50) & (j["빠진 타석"] >= 50)]
    cmp_ = pd.Series({"견준 대타 타석": len(ok), "대타 타석 OPS": line(ok)["OPS"], "대타 타석 득점 가치/100": ok.rv.mean() * 100,
                      "그 선수의 평소 OPS(가중)": ok["자기 OPS"].mean(), "그 선수의 평소 득점 가치/100": ok["자기 rv"].mean(),
                      "빠진 타자의 평소 OPS(가중)": ok["빠진 OPS"].mean(), "빠진 타자의 평소 득점 가치/100": ok["빠진 rv"].mean()})
    return {"전체": a, "손": b, "전적": c, "시즌": s, "비교": cmp_, "줄": j}


def ph_players(X, by=("season", "bcode"), min_pa=15):
    t = X.groupby(list(by)).apply(lambda x: pd.concat([pd.Series({"선수": x.batter_name.iloc[-1], "팀": x["팀"].iloc[-1], "유리%": (x["유리"] == "반대 손(유리)").mean() * 100}), line(x)])).reset_index()
    return t[t["타석"] >= min_pa].sort_values("득점 가치/100타석", ascending=False).reset_index(drop=True)


# ════════════════════════════════════════════════════════════════ 대주자
def tiers(G):
    """발 묶음 표(`_3_speed_group.load`/CSV 의 code · 묶음) → {코드: 느림/보통/빠름}."""
    if G is None:
        return {}
    if isinstance(G, pd.DataFrame):
        G = dict(zip(_nc.code_str(G["code"]), G["묶음"]))
    return {str(k): TIER.get(int(v)) for k, v in G.items() if v == v and int(v) in TIER}


def transitions(W, tier_of):
    """타격 결과 때 주자가 간 곳의 실측 분포 {(묶음, 결과, 출발, 아웃): ({도착: 비율}, 표본)} — 묶음 '전체' 와 아웃 −1(무시) 포함.
    대주자가 들어간 주자는 뺌(발이 원래 주자가 아니므로)."""
    T, M = W["주자"], W["이동"]
    m = M[(M["종류"] == "BAT") & (M["타석결과"] != "-")].merge(T[["주자번호", "code", "대주자"]], on="주자번호")
    m = m[m["대주자"] == ""]
    m["묶음"] = m["code"].map(tier_of).fillna("없음")
    cnt = {}
    for tr, evt, s, o, dst in zip(m["묶음"], m["타석결과"], m["출발"], m["아웃"], m["도착"]):
        for t_ in (tr, "전체"):
            for o_ in (o, -1):
                c = cnt.setdefault((t_, evt, int(s), int(o_)), {})
                c[int(dst)] = c.get(int(dst), 0) + 1
    return {k: ({a: b / sum(c.values()) for a, b in c.items()}, sum(c.values())) for k, c in cnt.items()}


def _move(tab, tier, evt, base, outs):
    for key in ((tier, evt, base, outs), ("전체", evt, base, outs), ("전체", evt, base, -1)):
        if key in tab and tab[key][1] >= MIN_N:
            return tab[key][0]
    return {base: 1.0}


def _step(dist, fn):
    nd = {}
    for b, p in dist.items():
        if b in (0, 4):
            nd[b] = nd.get(b, 0) + p
            continue
        for b2, q in fn(b).items():
            nd[b2] = nd.get(b2, 0) + p * q
    return nd


def _atleast(tab, tier, evt, base, outs, dst):
    return sum(q for b2, q in _move(tab, tier, evt, base, outs).items() if b2 >= dst and b2 != 0)


def pinch_runs(W, G=None, verbose=True):
    """대주자 교체 하나 = 한 줄 — 실제 득점 · 안바꿔도(원래 주자였어도 득점할 확률) · 가치 · 도루 몫 · 발 몫 · 도루 시도/성공."""
    T, M, Pn = W["주자"].set_index("주자번호"), W["이동"], W["대주자"]
    tier_of = tiers(G)
    tab = transitions(W, tier_of)
    pm = IH.prob_map(W)                                  # (베이스, 아웃) → 그 반이닝 득점 확률(리그 5시즌)
    nm_code = {}
    for (s_, tm, nm), c in W["주자"].groupby(["season", "공격팀", "주자"])["code"].agg(lambda v: v.value_counts().index[0]).items():
        nm_code[(s_, tm, nm)] = c
    by_tok = {i: g for i, g in M.groupby("주자번호", sort=False)}
    rows = []
    for e in Pn.itertuples(index=False):
        tok = T.loc[e.주자번호]
        tr = tier_of.get(str(tok["code"]), "전체")
        pc = nm_code.get((e.season, e.팀, e.대주자), "")
        tp = tier_of.get(str(pc), "빠름")                  # 대주자의 발 묶음 — 표에 없으면 빠름으로 봄
        g = by_tok.get(e.주자번호)
        g = g[g["순서"] >= e.이동위치] if g is not None else None
        no, sb = {e.베이스: 1.0}, {e.베이스: 1.0}
        n_sb = n_cs = 0
        if g is not None:
            for s, dst, k, evt, outs in zip(g["출발"], g["도착"], g["종류"], g["타석결과"], g["아웃"]):
                s, dst, outs = int(s), int(dst), int(outs)
                stp = max(dst - s, 0)
                if k == "SB":
                    n_sb += 1
                    sb = _step(sb, lambda b: {min(b + stp, 4): 1.0})
                elif k == "CS":                            # 대주자가 죽음 — 원래 주자는 그 자리에 남아, 그 뒤는 그 베이스 · 아웃의 리그 득점 확률로
                    n_cs += 1
                    sb = _step(sb, lambda b: {0: 1.0})
                    no = _step(no, lambda b, _o=outs: (lambda p_: {4: p_, 0: 1 - p_})(pm.get((b, _o), 0.0)))
                elif dst == 0:                             # 포스아웃 · 병살 · 주루사 — 원래 주자도 아웃
                    no, sb = _step(no, lambda b: {0: 1.0}), _step(sb, lambda b: {0: 1.0})
                elif stp == 0:
                    continue
                else:
                    q = 1.0
                    if k == "BAT" and evt in SPEED_EVT and tr != tp:
                        a, c = _atleast(tab, tr, evt, s, outs, dst), _atleast(tab, tp, evt, s, outs, dst)
                        q = min(1.0, a / c) if c > 0 else 1.0

                    def f(b, _q=q, _stp=stp):
                        out = {min(b + _stp, 4): _q}
                        if _q < 1:
                            b2 = min(b + _stp - 1, 4)
                            out[b2] = out.get(b2, 0) + 1 - _q
                        return out
                    no, sb = _step(no, f), _step(sb, f)
        act = 1.0 if tok["끝"] == "득점" else 0.0
        p_no, p_sb = no.get(4, 0.0), sb.get(4, 0.0)
        rows.append({"game_id": e.game_id, "season": e.season, "이닝": e.이닝, "팀": e.팀, "원래": e.원래, "원래코드": tok["code"], "원래 발": tr,
                     "대주자": e.대주자, "대주자코드": pc, "대주자 발": tp, "베이스": e.베이스, "아웃": e.아웃, "점수차": e.점수차, "득점": act, "끝": tok["끝"],
                     "안바꿔도": p_no, "가치": act - p_no, "도루 몫": p_sb - p_no, "발 몫": act - p_sb, "도루": n_sb, "도루 실패 · 견제사": n_cs})
    R = pd.DataFrame(rows)
    if verbose and len(R):
        print(f"대주자 {len(R):,}번 — 득점 {int(R['득점'].sum()):,} · 원래 주자였어도 득점 {R['안바꿔도'].sum():.1f} · 대주자 가치 {R['가치'].sum():+.1f}점"
              f"(도루 몫 {R['도루 몫'].sum():+.1f} · 발 몫 {R['발 몫'].sum():+.1f})")
    return R, tab


def pr_table(R, by=("season", "팀", "대주자"), min_n=1):
    g = R.groupby(list(by))
    t = g.agg(교체=("득점", "size"), 득점=("득점", "sum"), 안바꿔도=("안바꿔도", "sum"), 가치=("가치", "sum"), 도루몫=("도루 몫", "sum"), 발몫=("발 몫", "sum"),
              도루=("도루", "sum"), 실패=("도루 실패 · 견제사", "sum"), sd=("가치", "std")).reset_index()
    t["±"] = (t["sd"].fillna(0) * np.sqrt(t["교체"]))
    t["득점"] = t["득점"].astype(int)
    t = t.rename(columns={"도루몫": "도루 몫", "발몫": "발 몫", "실패": "도루 실패 · 견제사", "안바꿔도": "안 바꿔도 득점"}).drop(columns="sd")
    return t[t["교체"] >= min_n].sort_values("가치", ascending=False).reset_index(drop=True)


def pr_kinds(R):
    """득점한 대주자를 셋으로 — 안 바꿔도 득점(확률 0.9 이상) · 대주자 덕(0.5 미만) · 그 사이. 그리고 득점 못 한 대주자 중 죽은 것."""
    s = R[R["득점"] == 1]
    k = pd.cut(s["안바꿔도"], [-0.01, 0.5, 0.9, 1.01], labels=["대주자 덕(원래 주자면 득점 확률 0.5 미만)", "그 사이", "안 바꿔도 득점(0.9 이상)"])
    a = k.value_counts().reindex(k.cat.categories).rename("득점한 대주자").to_frame()
    a["그중 도루 있음"] = [int((s[k == c]["도루"] > 0).sum()) for c in a.index]
    lost = R[(R["득점"] == 0) & (R["안바꿔도"] > 0)]
    return a, pd.Series({"득점 못 한 대주자": int((R["득점"] == 0).sum()), "그중 도루 실패 · 견제사로 죽음": int(((R["득점"] == 0) & (R["도루 실패 · 견제사"] > 0)).sum()),
                         "원래 주자였다면 났을 득점(합)": float(lost["안바꿔도"].sum())})


# ════════════════════════════════════════════════════════════════ 대주자 — 새 규칙(12-03 사용자 확정)
"""
대주자 득점 나누기 — 새 규칙(12-02 ~ 03 사용자 확정, 2번 54부 · `결과/대주자_교체.csv` 의 `가치` 가 이 값 — 예전 값은 `가치(옛)`)
  안바꿔도   = 원래 선수였다면 득점했을 확률(도루 없는 세계: 원래 선수는 뛰지 않음)
  발만 원래  = 도루는 그대로 두고 발만 원래 선수
  득점(다시 판정) = 대주자의 실제 득점. 단 '지운 사건'이 있으면(아래 ⑤ ⑥) 대주자 자신의 발 묶음 칸으로 다시 굴린 값
  가치 = 득점(다시 판정) − 안바꿔도 = 도루 몫(발만 원래 − 안바꿔도) + 발 몫(득점(다시 판정) − 발만 원래)
규칙
  ① 칸 = (발 묶음, 타구 종류, 주자 상황(여덟), 출발 루, 아웃) — 단타 · 내야안타 · 2루타는 주자 상황을 안 가름. 희생번트는 주자 상황을 가름.
     칸의 표본이 50(`PR_TH`) 이 될 때까지 그 시즌 → 앞 시즌 → (모자라면) 뒤 시즌 순으로 더함(앞 시즌을 다 써도 모자라면 뒤 시즌 빌림 — 칸에 '빌린 방향').
  ② 표에 없는 대주자(발 묶음 표에 없는 선수)는 '표밖 대주자' 묶음을 따로 만듦(그 선수들이 교체 뒤 움직인 줄로).
  ③ 안타 · 뜬공 · 땅볼 때 대주자가 간 만큼 원래 선수가 갈 확률 = (원래 묶음이 거기까지 간 비율) ÷ (대주자 묶음의 비율), 1 이하 — 못 가면 한 베이스 덜.
     대주자에 밀려 뒤처진 원래 선수는 그 루에서 원래 묶음 칸의 절대 확률로 다시 판정 · 대주자가 그 반이닝에 끝난 뒤에도 원래 선수가 남았으면 남은 타석을 이어 굴림.
  ④ 도루 실패 = 원래 선수는 그 루에 남고 그 뒤는 (루, 아웃)의 리그 득점 확률(53부 `IH.prob_map`). **아웃 = 실패 전 아웃**(12-03 사용자 — 문구가 타석 끝 줄에 붙어
     줄의 아웃이 이미 늘어난 경우(타석 시작 아웃보다 크면) 하나 뺌: 2026-07-19 박해민 무사 1루 도루 실패는 1사 값이 아니라 무사 값).
  ⑤ 도루 바로 뒤 같은 타석의 폭투 · 포일 · 실책 진루는 없던 것(12-02 사용자 — 41건) — 그 뒤는 그 루에서 다시 판정.
  ⑥ **대주자 견제사 = 엔진처럼 지움**(12-03 사용자 — ⑤ 와 같은 원칙): 견제사는 없던 일 — 원래 선수도 대주자도 그 루에 남고 그 뒤는 (루, 견제 전 아웃)의
     리그 득점 확률. 대주자의 '득점(다시 판정)' 도 그 확률(실제 0 이 아님 — 견제사로 대주자를 깎지 않음).
  ⑦ 겹쳐 세지 않음(12-03 사용자): 대주자 주루는 이 표(54부)가 맡고, 47부 주루 득점(`_3_bat_run_value`)에서는 대주자 주루 기회를 모두 뺌(12-03 넷째 답 — 도루만 → 안타 때 진루 등 전부).
통계적으로 짚을 점: 주자 한 명만 바꿔 굴림(뒤 주자 · 타자의 연쇄는 안 넣음) · 교체 한 번의 가치는 0 아니면 ±1 근처라 선수 한 시즌 합은 크게 흔들림.
"""
PR_TH = 50                                   # 칸 표본 — 이 수가 될 때까지 시즌을 더함
PR_HIT = ("1B", "1Bi", "2B")
PR_SIT = ("GO", "FO", "FOi", "SH")
PR_SPEED = PR_HIT + PR_SIT
PR_NOTAB = "표밖 대주자"
_BIT = {1: 1, 2: 2, 3: 4}


def _pr_key(tr, fine, sit, s, o):
    if fine in PR_HIT:
        return (tr, fine, -1, s, o)
    if fine in PR_SIT:
        return (tr, fine, sit, s, o)
    return ("모두", fine, sit, s, o)


def _pr_pa(d):
    """타석 하나 = 한 줄 — 회 · 초말 · 타석 시작 아웃 · 타석 결과(마지막 줄) · 타구 종류(fine)."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    pa = d.groupby(["game_id", "pa_no"], sort=False).agg(inning=("inning", "first"), half=("half", "first"), outs=("outs", "first"),
                                                         pres=("pa_result", "last")).reset_index()
    pa["fine"] = [outcome_of(t, full=True, foi_label="FOi") if isinstance(t, str) and t else None for t in pa["pres"]]
    pa.loc[pa["fine"].isna() & pa["pres"].fillna("").str.contains("번트"), "fine"] = "SH"
    return pa


def _pr_cells(W, PA):
    """타구 때 주자 줄(한 주자 · 한 타석 = 한 줄: 첫 출발 → 마지막 도착, 아웃이면 0) + 타구 종류 · 주자 상황."""
    T, M = W["주자"], W["이동"]
    m = M[(M["종류"] == "BAT") & (M["타석결과"] != "-")].merge(T[["주자번호", "game_id", "season", "code", "대주자", "묶음"]], on="주자번호").sort_values("순서")
    g = m.groupby(["주자번호", "pa_no"], sort=False)
    c = g.agg(출발=("출발", "first"), 도착=("도착", "last"), 죽음=("도착", lambda v: int((v == 0).any())), evt=("타석결과", "first"), 아웃=("아웃", "first"),
              game_id=("game_id", "first"), season=("season", "first"), code=("code", "first"), 대주자=("대주자", "first"), 묶음=("묶음", "first"),
              순서=("순서", "first")).reset_index()
    c.loc[c["죽음"] == 1, "도착"] = 0
    c = c.merge(PA[["game_id", "pa_no", "fine"]], on=["game_id", "pa_no"], how="left")
    c["fine"] = c["fine"].fillna(c["evt"])
    c.loc[c["evt"] == "SH", "fine"] = "SH"
    st = c.groupby(["game_id", "pa_no"])["출발"].agg(lambda v: sum(1 << (int(b) - 1) for b in set(v)))
    c["상황"] = st.reindex(pd.MultiIndex.from_arrays([c.game_id, c.pa_no])).values
    return c


def _pr_codes(d, W):
    """대주자 이름 → 코드: ① 같은 경기 · 같은 팀 타석 ② 그 시즌 · 그 팀 타석 ③ 주자 추적의 출루 이름. 못 찾으면 빈칸."""
    p = d.drop_duplicates(["game_id", "pa_no"])[["game_id", "season", "bat_team", "batter_name", "batter_code"]]
    p = p[p.batter_code.notna()].copy()
    p["bc"] = _nc.code_str(p.batter_code).values
    p["season"] = p.season.astype(int).astype(str)
    g1 = {k: v.value_counts().index[0] for k, v in p.groupby(["game_id", "bat_team", "batter_name"])["bc"]}
    g2 = {k: v.value_counts().index[0] for k, v in p.groupby(["season", "bat_team", "batter_name"])["bc"]}
    g3 = {k: str(v.value_counts().index[0]) for k, v in W["주자"].groupby(["season", "공격팀", "주자"])["code"]}
    out = []
    for e in W["대주자"].itertuples(index=False):
        a, b, c3 = g1.get((e.game_id, e.팀, e.대주자)), g2.get((str(e.season), e.팀, e.대주자)), g3.get((str(e.season), e.팀, e.대주자), "")
        out.append((a, "같은 경기 타석") if a else ((b, "그 시즌 팀 타석") if b else ((c3, "출루 이름") if c3 else ("", "못 찾음"))))
    return out


def _pr_pickoffs(d, W):
    """견제사 이동 — {(경기, 타석, 출발 루)} (원문 주자 글에 '견제사' — 53부 주자 추적은 도루 실패와 같은 종류 'CS' 로 묶음)."""
    out = set()
    cols = ["runner_events_pre", "runner_events", "runner_moves"]
    m = np.zeros(len(d), dtype=bool)
    for c in cols:                                       # 열마다 글자 찾기(줄마다 파이썬 함수를 부르지 않게 — 12-03 검토)
        m |= d[c].fillna("").astype(str).str.contains("견제사", regex=False).to_numpy()
    x = d[m]
    for r in x.itertuples(index=False):
        for b, nm, t in IH._parts([r.runner_events_pre, r.runner_events, r.runner_moves]):
            if "견제사" in t:
                out.add((r.game_id, r.pa_no, int(b)))
    return out


class _PR:
    """대주자 나누기 재료(한 번 만들어 교체마다 씀)."""

    def __init__(self, W, d, G):
        self.tier_of = tiers(G)
        T = W["주자"].copy()
        T["묶음"] = T["code"].astype(str).map(self.tier_of).fillna("없음")
        W = dict(W, 주자=T)
        PA = _pr_pa(d)
        self.c = _pr_cells(W, PA)
        self.info = {(g_, p_): (f_, int(o_) if o_ == o_ else 0, 0) for g_, p_, f_, o_ in zip(PA.game_id, PA.pa_no, PA.fine, PA.outs)}
        self.info.update({(g_, p_): (f_, int(o_), int(s_)) for g_, p_, f_, o_, s_ in zip(self.c.game_id, self.c.pa_no, self.c.fine, self.c.아웃, self.c.상황)})
        ended = PA[PA["pres"].notna() & (PA["pres"] != "")]
        self.half = {k: list(v) for k, v in ended.groupby(["game_id", "inning", "half"], sort=False)["pa_no"]}
        self.pa_half = {(g_, p_): (i_, h_) for g_, p_, i_, h_ in zip(PA.game_id, PA.pa_no, PA.inning, PA.half)}
        self.pa0 = {(g_, p_): int(o_) for g_, p_, o_ in zip(PA.game_id, PA.pa_no, PA.outs) if o_ == o_}
        self.pm = IH.prob_map(W)
        Pn = W["대주자"].copy()
        cc = _pr_codes(d, W)
        Pn["pc"] = [x[0] for x in cc]
        Pn["how"] = [x[1] for x in cc]
        Pn["표"] = [str(x[0]) in self.tier_of for x in cc]
        self.Pn, self.T = Pn, T
        self.M = W["이동"]
        self.pk = _pr_pickoffs(d, W)
        self.gid = dict(zip(T["주자번호"], T["game_id"]))
        subs = {}
        for i, pos, ok in zip(Pn["주자번호"], Pn["이동위치"], Pn["표"]):
            subs.setdefault(i, []).append((pos, ok))
        self.cnt, self.n_new = self._counts(subs)
        self._lc = {}

    def _counts(self, subs):
        cnt = {}

        def put(tr, f_, sit, s, o, dst, ss):
            k = _pr_key(tr, f_, int(sit), int(s), int(o))
            dd = cnt.setdefault(k, {}).setdefault(str(ss), {})
            dd[int(dst)] = dd.get(int(dst), 0) + 1
        c = self.c
        base = c[c["대주자"] == ""]
        for x in zip(base["묶음"], base["fine"], base["상황"], base["출발"], base["아웃"], base["도착"], base["season"]):
            put(*x)
        n_new = 0
        u = c[c["대주자"] != ""]
        for i, od, f_, sit, s, o, dst, ss in zip(u["주자번호"], u["순서"], u["fine"], u["상황"], u["출발"], u["아웃"], u["도착"], u["season"]):
            cur = [ok for pos, ok in subs.get(i, []) if pos <= od]
            if cur and not cur[-1] and _pr_key(PR_NOTAB, f_, int(sit), int(s), int(o))[0] != "모두":
                put(PR_NOTAB, f_, sit, s, o, dst, ss)
                n_new += 1
        return cnt, n_new

    def lookup(self, k, season):
        ck = (k, season)
        if ck in self._lc:
            return self._lc[ck]
        S = int(season)
        order = list(range(S, 2021, -1)) + list(range(S + 1, S + 30))
        acc, n, used, later = {}, 0, 0, False
        by = self.cnt.get(k, {})
        years = sorted(int(y) for y in {yy for v in self.cnt.values() for yy in v}) if not hasattr(self, "_years") else self._years
        self._years = years
        for y in order:
            if y > max(years):
                break
            dd = by.get(str(y), {})
            for a, b in dd.items():
                acc[a] = acc.get(a, 0) + b
            n += sum(dd.values())
            used += 1
            later = later or y > S
            if n >= PR_TH:
                break
        way = "모자람" if n < PR_TH else ("뒤 시즌 빌림" if later else ("그 시즌만" if used == 1 else "앞 시즌"))
        self._lc[ck] = (acc, n, used, way)
        return self._lc[ck]


def _atl(acc, n, dst):
    return sum(v for a, v in acc.items() if a >= dst and a != 0) / n if n else 0.0


def _pr_roll(P, e, tr, tp, g, mode):
    """주자 한 명을 다시 굴림 — mode '없음' = 도루 없는 세계 · '그대로' = 도루는 그대로 두고 발만 tr 묶음. 반환 (득점 확률, 기록)."""
    gid, season = e.game_id, str(e.season)
    dist = {int(e.베이스): 1.0}
    log = {"n": [], "seas": [], "way": [], "이어": 0, "지움": 0, "견제사": 0, "csq": np.nan, "csb": np.nan}
    gone, last_pa, last_kind, stop = False, None, None, False

    def A(b, fine, sit, o, cap):
        acc, n, used, way = P.lookup(_pr_key(tr, fine, sit, b, o), season)
        log["n"].append(n); log["seas"].append(used); log["way"].append(way)
        if n == 0:
            return {b: 1.0}
        out = {}
        for a, v in acc.items():
            a2 = min(a, cap) if a != 0 else 0
            out[a2] = out.get(a2, 0) + v / n
        return out

    def outs_before(outs, pa_no):      # ④ — 줄의 아웃이 타석 시작 아웃보다 크면 문구가 타석 끝 줄에 붙은 것 → 하나 뺌
        return outs - 1 if outs > P.pa0.get((gid, pa_no), outs) else outs
    rows = []
    if g is not None and len(g):
        bat = (g["종류"] == "BAT") & (g["타석결과"] != "-")
        for pa_no, x in g.groupby("pa_no", sort=False):
            xb = x[bat.loc[x.index]]
            prev = None
            for r, isb in zip(x.itertuples(index=False), bat.loc[x.index]):
                if isb:
                    prev = r.종류
                    continue
                kd = r.종류 if r.종류 != "BAT" else "VAR"
                if kd == "VAR" and prev == "SB" and r.도착 > r.출발:
                    kd = "VOID"                                         # ⑤
                if kd == "CS" and (gid, r.pa_no, int(r.출발)) in P.pk:
                    kd = "PK"                                           # ⑥
                rows.append((r.순서, kd, int(r.출발), int(r.도착), pa_no, int(r.아웃)))
                prev = r.종류
            if len(xb):
                rows.append((xb["순서"].iloc[0], "BAT", int(xb["출발"].iloc[0]), 0 if (xb["도착"] == 0).any() else int(xb["도착"].iloc[-1]), pa_no, int(xb["아웃"].iloc[0])))
        rows.sort()
    for _, k, s, dst, pa_no, outs in rows:
        stp = max(dst - s, 0)
        nd = {}
        last_pa, last_kind = pa_no, k

        def add(b, p):
            if p:
                nd[b] = nd.get(b, 0) + p
        for b, p in dist.items():
            if b in (0, 4):
                add(b, p)
                continue
            if k == "VOID":
                add(b, p)
            elif k == "PK":                                              # ⑥ 견제사 지움 — 두 세계 모두 (루, 견제 전 아웃)의 리그 득점 확률
                q = P.pm.get((b, outs_before(outs, pa_no)), 0.0)
                add(4, p * q); add(0, p * (1 - q))
            elif k == "SB":
                add(min(b + stp, 4) if (mode == "그대로" and b == s) else b, p)
            elif k == "CS":
                if mode == "그대로" and b == s:
                    add(0, p)
                elif mode == "없음":
                    q = P.pm.get((b, outs_before(outs, pa_no)), 0.0)
                    add(4, p * q); add(0, p * (1 - q))
                    log["csq"], log["csb"] = q, b
                else:
                    add(b, p)
            elif k == "VAR":
                if dst == 0:
                    add(0 if b == s else b, p)
                else:
                    add(min(b + stp, 4), p)
            else:
                fine, o, sit = P.info.get((gid, pa_no), (None, outs, 0))
                if b == s:
                    if dst == 0:
                        add(0, p)
                    elif stp == 0:
                        add(b, p)
                    else:
                        q = 1.0
                        if fine in PR_SPEED and tr != tp:
                            a1, n1, u1, w1 = P.lookup(_pr_key(tr, fine, sit, s, o), season)
                            a2, n2, u2, w2 = P.lookup(_pr_key(tp, fine, sit, s, o), season)
                            log["n"] += [n1, n2]; log["seas"] += [u1, u2]; log["way"] += [w1, w2]
                            x1, x2 = _atl(a1, n1, dst), _atl(a2, n2, dst)
                            q = min(1.0, x1 / x2) if x2 > 0 else 1.0
                        add(min(b + stp, 4), p * q); add(min(b + stp - 1, 4), p * (1 - q))
                else:
                    sit2 = (sit & ~_BIT.get(s, 0)) | _BIT[b]
                    for a, v in A(b, fine, sit2, o, dst if dst in (1, 2, 3, 4) else 4).items():
                        add(a, p * v)
        dist = nd
        if k in ("VOID", "PK"):
            log["지움"] += 1
        if k == "PK":
            log["견제사"] += 1
        if (k == "CS" and mode == "없음") or k == "PK":
            stop = True
        if k in ("CS", "PK") or dst in (0, 4):
            gone = True
    left = sum(p for b, p in dist.items() if b in (1, 2, 3))
    if gone and not stop and left > 1e-9 and last_pa is not None:          # ③ 이어 굴림
        ih = P.pa_half.get((gid, last_pa))
        for pa_no in P.half.get((gid, ih[0], ih[1]), []) if ih else []:
            if pa_no < last_pa or (pa_no == last_pa and last_kind not in ("SB", "CS", "VOID")):
                continue
            fine, o, sit = P.info.get((gid, pa_no), (None, 0, 0))
            if fine is None:
                continue
            nd = {}
            for b, p in dist.items():
                if b in (0, 4):
                    nd[b] = nd.get(b, 0) + p
                    continue
                for a, v in A(b, fine, sit | _BIT[b], o, 4).items():
                    nd[a] = nd.get(a, 0) + p * v
            dist = nd
            log["이어"] += 1
            if sum(p for b, p in dist.items() if b in (1, 2, 3)) < 1e-9:
                break
    return dist.get(4, 0.0), log


def pinch_runs_new(W, d, G, verbose=True):
    """대주자 교체 하나 = 한 줄 — 새 규칙(12-03 사용자, 위 설명). W = 53부 주자 추적(`IH.walk`) · d = 같은 시즌 투구 표 · G = 발 묶음 표(`_3_speed_group.table()`).
    칸: 득점 · 득점(다시 판정) · 안바꿔도 · 발만 원래 · 가치 · 도루 몫 · 발 몫 · 도루 · 도루 실패 · 견제사 · 견제사(지움) · 도루 뒤 진루 지움 · 칸 표본 · 빌린 방향 …"""
    P = _PR(W, d, G)
    T = P.T.set_index("주자번호")
    by_tok = {i: g for i, g in P.M.groupby("주자번호", sort=False)}
    rows = []
    for e in P.Pn.itertuples(index=False):
        tok = T.loc[e.주자번호]
        tr = tok["묶음"]
        tp = P.tier_of.get(str(e.pc)) if e.표 else PR_NOTAB
        g = by_tok.get(e.주자번호)
        g = g[g["순서"] >= e.이동위치] if g is not None else None
        p0, L0 = _pr_roll(P, e, tr, tp, g, "없음")
        p1, L1 = _pr_roll(P, e, tr, tp, g, "그대로")
        act = 1.0 if tok["끝"] == "득점" else 0.0
        pr = _pr_roll(P, e, tp, tp, g, "그대로")[0] if L1["지움"] else act
        kinds = g["종류"] if g is not None else pd.Series(dtype=object)
        rows.append({"game_id": e.game_id, "season": str(e.season), "이닝": e.이닝, "팀": e.팀, "원래": e.원래, "원래코드": str(tok["code"]), "원래 발": tr,
                     "대주자": e.대주자, "대주자코드": e.pc, "대주자코드 찾은 길": e.how, "대주자 발": tp, "베이스": e.베이스, "아웃": e.아웃, "점수차": e.점수차,
                     "득점": act, "끝": tok["끝"], "득점(다시 판정)": pr, "안바꿔도": p0, "발만 원래": p1,
                     "가치": pr - p0, "도루 몫": p1 - p0, "발 몫": pr - p1,
                     "도루": int((kinds == "SB").sum()), "도루 실패 · 견제사": int((kinds == "CS").sum()), "견제사(지움)": L1["견제사"],
                     "도루 뒤 진루 지움": L1["지움"] - L1["견제사"], "도루 실패 때 루": L0["csb"], "도루 실패 때 리그 득점 확률": L0["csq"],
                     "칸 표본(최소)": min(L0["n"]) if L0["n"] else np.nan, "쓴 시즌 수(최대)": max(L0["seas"]) if L0["seas"] else np.nan,
                     "빌린 방향": " · ".join(sorted(set(L0["way"]))) if L0["way"] else "", "이어 굴린 타석 수": L0["이어"]})
    R = pd.DataFrame(rows)
    R.attrs["표밖 대주자 재료 줄"] = P.n_new
    if verbose and len(R):
        print(f"대주자 {len(R):,}번 — 득점 {int(R['득점'].sum()):,} · 득점(다시 판정) {R['득점(다시 판정)'].sum():.1f} · 원래 선수였어도 {R['안바꿔도'].sum():.1f} · "
              f"가치 {R['가치'].sum():+.1f}(도루 몫 {R['도루 몫'].sum():+.1f} · 발 몫 {R['발 몫'].sum():+.1f}) · 견제사 지움 {int(R['견제사(지움)'].sum())} · 도루 뒤 진루 지움 {int(R['도루 뒤 진루 지움'].sum())}")
    return R

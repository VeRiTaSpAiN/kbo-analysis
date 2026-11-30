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
import _1_namecheck as _nc

_PH = re.compile(r"^(?:(\d)번타자|대타)\s+(?P<old>.+?)\s*:\s*대타\s+(?P<new>.+?)\s*\(으\)로 교체")
TIER = {1: "느림", 2: "느림", 3: "느림", 4: "보통", 5: "보통", 6: "보통", 7: "빠름", 8: "빠름", 9: "빠름"}
FORCE_KEEP = ("1B", "2B", "3B", "HR", "BB", "HBP", "IBB", "SF")     # 이 결과에서 주자가 죽었으면 더 가다 죽은 것(원래 주자는 자기 분포로)
MIN_N = 20
SPEED_EVT = ("1B", "2B", "OUT", "SF", "FC", "ROE", "GIDP", "SH")   # 발에 따라 한 베이스 더 가고 못 가는 결과(볼넷 · 사구 · 홈런 · 3루타는 누구나 같음)


# ════════════════════════════════════════════════════════════════ 대타
def pinch_hits(d, verbose=True):
    """투구 표 → 대타 타석 하나 = 한 줄(결과 · 득점 가치 · 손 유리 · 그 투수 상대 전적 · 빠진 타자), 그리고 전 타석 표."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    pa = RE.pa_states(d, verbose=False)
    pa = RE.re24(pa, RE.re_table(pa, verbose=False), verbose=False)
    col = "RE24" if "RE24" in pa.columns else [c for c in pa.columns if c.lower().startswith("re24")][0]
    # 11-23 사용자 — 득점 가치는 '리그 평균 타석 대비': 타석 RE24 − 그 시즌 리그 평균 타석의 RE24(그래서 리그 평균 타석 = 정확히 0).
    #   타석 RE24 의 리그 평균은 0 이 아님(3아웃 전에 끝난 반이닝의 득점은 RE24 에 들어가지만 그 반이닝은 RE 표를 만들 때 빠짐 — `_3_re24`).
    #   빼기 전 값은 rv0(표의 '득점 가치/100타석(원래)').
    pa["rv0"] = pa[col]
    pa["rv"] = pa[col] - pa.groupby("season")[col].transform("mean")
    pa["bcode"] = _nc.code_str(pa["batter_code"]).values
    fl = d.groupby(["game_id", "pa_no"]).agg(pcode=("pitcher_code", "last"), stance=("stance", "last"), throws=("throws", "last"), game_date=("game_date", "first")).reset_index()
    pa = pa.drop(columns=[c for c in ("pcode", "stance", "throws", "game_date") if c in pa.columns]).merge(fl, on=["game_id", "pa_no"], how="left")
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
    code_of = pa.groupby(["game_id", "batter_name"])["bcode"].first()
    x["빠진코드"] = [code_of.get((g_, n_), "") for g_, n_ in zip(x.game_id, x["빠진타자"])]
    if verbose:
        print(f"대타 교체 {len(A):,}번 · 그중 타석 결과가 있는 대타 타석 {len(x):,}")
    return x.reset_index(drop=True), pa


def line(x):
    ab, h, tb, bb, sf = x.is_ab.sum(), x.is_hit.sum(), x.tb.sum(), x.bb.sum(), x.sf.sum()
    obp = (h + bb) / (ab + bb + sf) if ab + bb + sf else np.nan
    slg = tb / ab if ab else np.nan
    return pd.Series({"타석": len(x), "타율": h / ab if ab else np.nan, "출루율": obp, "장타율": slg, "OPS": obp + slg,
                      "득점 가치/100타석": x.rv.mean() * 100 if len(x) else np.nan, "± ": x.rv.std(ddof=1) / np.sqrt(len(x)) * 100 if len(x) > 1 else np.nan,
                      "득점 가치/100타석(원래)": x.rv0.mean() * 100 if len(x) and "rv0" in x else np.nan})   # 11-23 — 리그 평균을 빼기 전(타석 RE24 그대로)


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
    import _2_inherited as IH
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

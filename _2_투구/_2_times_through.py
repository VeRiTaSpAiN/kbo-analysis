"""
선발 투수 — 같은 타자를 몇 번째 만나는가(상대 횟수)에 따른 성적
==================================================================
(`_7_defense_usage` 4부)

무엇을 묻나
-----------
선발 투수는 같은 타자를 한 경기에 두세 번 만납니다. 타자가 그 투수를 **두 번째 · 세 번째 만날 때** 더 잘 치는가,
그 정도가 **투수마다 다른가**(어떤 투수는 두 번째 만남에 유독 약한가)를 봅니다.

    상대 횟수(만남)  = 그 경기에서 그 타자가 그 선발을 몇 번째 상대하는가 (끝난 타석 기준, 1 · 2 · 3 이상)
    바퀴            = 그 선발이 상대한 k번째 타석 → (k − 1) // 9 + 1   (같은 등판 안 비교에만 씀)

단위가 '이닝'이 아닌 이유: 이닝은 어느 타순이 걸리느냐에 따라 달라집니다(1회는 상위 타순, 2회는 하위 타순).
3시즌 선발의 이닝별 타석 가치는 1회가 높고 2회가 낮은데, 이것은 투수가 아니라 타순 효과입니다.

값 — 타석 결과의 득점 가치
--------------------------
타석마다 결과(삼진 · 땅볼 · 뜬공 · 볼넷 · 단타 … — 타순 엔진과 같은 '자유 타격 타석' 14개 결과, `_2_matchup.pa_frame`)에
**그 결과가 평균적으로 기대득점을 얼마나 바꾸는가**를 붙입니다. 가중값은 이 자료의 RE24(`_3_re24`, 시즌별 리그 기대득점표)를
결과별로 평균한 것입니다(다른 리그의 표준 가중값을 빌리지 않음). 단위는 **점/타석**이고 리그 평균 타석이 0 근처입니다.
읽기 쉬운 타율 · 출루율 · 장타율 · OPS · 삼진% · 볼넷% 를 옆에 붙입니다.

치우침 — 표를 읽을 때 반드시 알아야 할 것
----------------------------------------
① **세 번째 만남은 살아남은 등판만** 있습니다. 27타자 이상 상대한 등판은 7 ~ 8번에 한 번이고, 그날 잘 던진 투수만
   거기까지 갑니다. 그래서 세 번째 만남의 값은 실제보다 좋게(벌점이 작게) 나옵니다. 첫 번째 대 두 번째는
   대부분의 등판(18타자 이상 약 87 %)이 두 바퀴를 채우므로 이 문제가 작습니다 — `within_start` 가 같은 등판 안에서 따로 봅니다.
② **타자 구성**이 만남마다 다릅니다(세 번째는 상위 타순 비중이 높고, 대타는 늦게 나와도 첫 만남). 타자의 그 시즌 평균
   (그 타석을 뺀 평균을 리그 쪽으로 수축)을 빼서 맞춘 값(`v_adj`)을 같이 냅니다.
③ **익숙해짐과 피로는 가를 수 없습니다.** 두 번째 만남은 투구 수도 늘어난 뒤입니다. '언제 내릴까'에는 둘의 합이 필요하므로
   가르지 않습니다.
④ **투수별 값은 표본이 작습니다.** 한 시즌 첫 · 두 번째 만남이 각 200타석 안팎이라 투수 한 명의 차이는 표준오차가
   리그 평균 효과의 몇 배입니다. 그래서 투수별 표는 순위가 아니라 **리그 평균 쪽으로 당긴 값**을 내고, 개인차가
   있다는 증거가 있는지(동질성 검정)와 있어도 얼마 이하인지(상한)를 같이 냅니다.

시험 — 안 본 경기로 확인 (`walk_forward`)
----------------------------------------
경기 날짜마다 **그 전날까지의 자료만으로** 그날 선발이 상대할 타석의 값을 예측하고 실제와 견줍니다(전 날짜 누적).

    기준선    전날까지 선발 타석의 평균
    ① 평소    + 그 투수 · 그 타자의 평소 성적(리그 쪽으로 수축 — 수축 세기는 ① 예측 오차가 가장 작은 값, 10-12 시험)
    ② 리그    + 리그 평균 '만남 효과'
    ③ 투수별  + 그 투수만의 '만남 효과'(개인차가 추정되는 만큼만 반영)

② 가 ① 보다 잘 맞히면 리그 효과는 안 본 경기에서도 성립하는 것이고, ③ 이 ② 보다 잘 맞혀야 투수별 값을 쓸 근거가 됩니다.
한 경기만으로는 아무것도 가를 수 없어(타석 하나의 값은 표준편차 약 0.5점) 전 날짜를 쌓고, 날짜 단위로 표준오차를 냅니다.

사용 (노트북)
    import _2_times_through as TT
    built = TT.build(d)                                  # 오래 걸리는 부분(타석 표 · RE24 · 결과 판정) — 자동 건너뛰기 대상
    out = TT.run_all(built, show_season="2026", team="LG", base_dir=_paths.OUT)
"""

import math
import os

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _2_matchup as M
import _2_rule1202 as R12          # 12-04 사용자 6 — 타석 도중 투수 교체 타석(`mid_change`)
import _3_re24 as RE

# 수축 세기(타석) — 10-12 시험: walk_forward ① '평소' 예측(전날까지 · 2025 · 2026 선발 타석 63,152개)의 제곱오차가 가장 작은 값을
# 1 단위로 찾음(값은 공개본에서 뺌). k 는 ① 에만 들어가고 ② − ① · ③ − ② 비교는
# 같은 k 에서 하므로, k 를 이 시험으로 고른 영향은 작습니다.
K_BAT = "공개본에서 뺌"          # 타자 평소 성적의 수축 세기(타석)
K_PIT = "공개본에서 뺌"          # 투수 평소 성적의 수축 세기(타석)
MIN_N = 60           # 투수별 표 · 개인차 추정에 넣는 문턱: 첫 번째 · 두 번째 만남 각각 이 타석 이상
MIN_PITCHES = 300    # 구종 수를 세는 문턱(선발로 던진 공)
TYPE_SHARE = 0.10    # 구종으로 치는 비중
MEET = {1: "첫 번째", 2: "두 번째", 3: "세 번째 이상"}
HITS = ("1B", "1Bi", "2B", "3B", "HR", "4B")          # 4B = 4루타(그라운드홈런, 10-12)

KEEP = ["season", "game_date", "game_id", "pa_no", "inning", "bat_team", "field_team", "pitcher_code", "pitcher_name",
        "pitcher_label", "throws", "batter_code", "batter_name", "stance", "bat_order", "evt", "is_hit", "is_ab", "tb",
        "outcome", "RE24", "v", "v_adj", "sp", "start", "k", "meet", "n_bf", "n_types"]


# ══════════════════════════════════════════════════════════════ 타석 표
def build(d, k_bat=K_BAT, verbose=True):
    """투구 표(여러 시즌) → {"pa": 타석 표, "가중값": 결과별 득점 가치}.

    타석 표의 열
        outcome  엔진과 같은 14개 결과(분석 제외 타석은 비어 있음 — 희생번트 · 고의4구 · 타격방해 등)
        v        그 결과의 득점 가치(점/타석) · v_adj = v − 그 타자의 그 시즌 평소(그 타석 제외 · 수축)
        sp       선발이 던진 타석인가 · start = 등판(경기 + 투수) · k = 그 선발이 상대한 몇 번째 타석 · n_bf = 그 등판의 상대 타자 수
        meet     그 타자가 그 선발을 몇 번째 만나는가(희생번트 · 고의4구로 끝난 타석도 한 번으로 셈)
        n_types  그 투수가 그 시즌 선발로 던진 공에서 비중 10 % 이상인 구종 수(300구 미만이면 비어 있음)
    """
    seasons = sorted(d["season"].astype(str).unique())
    parts = []
    for s in seasons:
        ds = d[d["season"].astype(str) == s]
        pa = RE.pa_states(ds, verbose=False)
        res = RE.re24(pa, RE.re_table(pa, verbose=False), verbose=False)
        mf = M.pa_frame(ds, report=False)[["game_id", "pa_no", "outcome"]]
        parts.append(res.merge(mf, on=["game_id", "pa_no"], how="left"))
    pa = pd.concat(parts, ignore_index=True)
    for c in ("pitcher_code", "batter_code"):
        pa[c] = _nc.code_str(pa[c]).values
    pa["season"] = pa["season"].astype(str)
    pa = pa.sort_values(["game_date", "game_id", "pa_no"]).reset_index(drop=True)
    # 12-04 사용자 ㉢ — 결과는 기록 투수(규칙 9.16⒣ `rec_pitcher_code`) 기준, 순서(선발 판정 · 몇 번째 타석 · 만남 횟수)는 던진 투수 기준.
    #   던진 투수 코드는 thrower_code 로 남기고 pitcher_code(결과를 묶는 열)를 기록 투수로 덮음. 기록 투수 칸이 비면 멈춤.
    pa["thrower_code"] = pa["pitcher_code"]
    if "rec_pitcher_code" not in pa.columns:                   # 검토 — 칸이 없으면 조용히 던진 투수로 돌아가지 않게 멈춤
        raise KeyError("times_through.build: 타석표에 rec_pitcher_code(기록 투수) 칸이 없습니다 — 12-02 부터 1번이 만든 kbo_*.csv 가 필요")
    _rp = pd.to_numeric(pa["rec_pitcher_code"], errors="coerce")
    if _rp.isna().any():
        raise ValueError(f"times_through.build: 기록 투수 칸이 빈 타석 {int(_rp.isna().sum())}개")
    pa["pitcher_code"] = _nc.code_str(_rp.astype(int)).values
    _nm = d.loc[d.pitcher_code.notna(), ["pitcher_code", "pitcher_name"]].drop_duplicates("pitcher_code")
    _nm = dict(zip(_nc.code_str(_nm.pitcher_code).values, _nm.pitcher_name))
    pa["pitcher_name"] = pa["pitcher_code"].map(_nm)                                    # 이름도 기록 투수
    if pa["pitcher_name"].isna().any():                                                 # 검토 — 던진 투수 이름으로 메우지 않고 멈춤
        raise ValueError("times_through.build: 이름을 못 찾은 기록 투수 코드 " + str(sorted(set(pa.loc[pa.pitcher_name.isna(), "pitcher_code"]))[:5]))

    # 12-04 사용자 6 — 타석 도중 투수 교체 타석은 결과 분석에서 뺌(outcome 을 비움 — 두 투수의 공이 섞인 타석). 순서 세기(몇 번째 타석 · 만남)에는 남김.
    _mid = R12.mid_mask(pa, R12.mid_change(d))
    pa.loc[_mid, "outcome"] = np.nan
    pa.attrs["도중 교체 뺌"] = int(_mid.sum())

    # 결과별 득점 가치 — 표를 만든 반이닝(3아웃 전에 끝난 반이닝 — 끝내기 · 이닝 도중 콜드 — 만 뺌, `_3_re24` 의 `_last`, 11-22 규칙)의 RE24 평균
    ok = pa["outcome"].notna()
    w = pa[ok & ~pa["_last"]].groupby("outcome")["RE24"].mean()
    pa["v"] = pa["outcome"].map(w)

    # 타자 구성 보정 — 그 타자의 그 시즌 평소(그 타석을 뺀 편차 합 ÷ (타석 수 + k))
    a = pa[ok]
    mu = a["v"].mean()
    g = a.groupby(["season", "batter_code"])["v"]
    n, sm = g.transform("size"), g.transform("sum")
    b_hat = ((sm - a["v"]) - (n - 1) * mu) / ((n - 1) + k_bat)
    pa["v_adj"] = np.nan
    pa.loc[ok, "v_adj"] = (a["v"] - b_hat).values

    # 선발 — 상대 순서 · 만남 횟수 (끝난 타석 전부로 셈)
    sp = (pa["pitcher_role"] == "선발").to_numpy()
    pa["sp"] = sp
    pa["start"] = np.where(sp, pa["game_id"].astype(str) + "|" + pa["thrower_code"].astype(str), "")      # 12-04 ㉢ — 순서는 던진 투수
    for c in ("k", "meet", "n_bf"):
        pa[c] = np.nan
    q = pa[sp]
    k = q.groupby("start", sort=False).cumcount() + 1
    pa.loc[sp, "k"] = k.values
    pa.loc[sp, "meet"] = (q.groupby(["start", "batter_code"], sort=False).cumcount() + 1).values
    pa.loc[sp, "n_bf"] = k.groupby(q["start"]).transform("max").values

    # 표시 이름(동명이인만 코드 뒷자리) · 구종 수
    lab = _nc.labels(d, "pitcher")
    pa["pitcher_label"] = pa["pitcher_code"].map(lab).fillna(pa["pitcher_name"])
    pa = pa.merge(repertoire(d), on=["season", "pitcher_code"], how="left")

    out = pa[[c for c in KEEP if c in pa.columns]].copy()
    if verbose:
        s_ = out[out["sp"] & out["outcome"].notna()]
        print(f"타석 {len(out):,} (분석 타석 {int(ok.sum()):,}) · 선발 등판 {out.loc[out['sp'], 'start'].nunique():,} · "
              f"선발 분석 타석 {len(s_):,} · 시즌 {seasons} · 타석 도중 투수 교체로 분석에서 뺀 타석 {int(_mid.sum()):,}(12-04)")
    return {"pa": out, "가중값": w.sort_values(), "도중 교체 뺌": int(_mid.sum())}


def repertoire(d, min_pitches=MIN_PITCHES, share=TYPE_SHARE):
    """투수 · 시즌마다 선발로 던진 공에서 비중이 share 이상인 구종 수 → [season pitcher_code n_types]."""
    q = d[(d["pitcher_role"] == "선발") & d["pitch_type"].notna()]
    g = (q.assign(season=q["season"].astype(str), pitcher_code=_nc.code_str(q["pitcher_code"]).values)
          .groupby(["season", "pitcher_code", "pitch_type"]).size().rename("n").reset_index())
    tot = g.groupby(["season", "pitcher_code"])["n"].transform("sum")
    g = g[(tot >= min_pitches) & (g["n"] / tot >= share)]
    return g.groupby(["season", "pitcher_code"]).size().rename("n_types").reset_index()


def starters(pa):
    """선발의 분석 타석만 + 만남 구간 m(1 · 2 · 3 = 세 번째 이상)."""
    q = pa[pa["sp"] & pa["outcome"].notna()].copy()
    q["m"] = q["meet"].clip(upper=3).astype(int)
    return q


# ══════════════════════════════════════════════════════════════ 통계 도우미
def _cluster_means(q, col, by, cluster="start"):
    """집단(by)별 평균과 '첫 집단과의 차이' — 표준오차는 군집(등판) 단위(같은 등판의 타석은 서로 독립이 아님).

    평균 = 합 ÷ 타석 수(비율 추정량)이므로 선형화(델타 방법)로 군집 분산을 냅니다.
    반환: 열 [타석, 평균, 표준오차, 차이, 차이SE] — 첫 집단의 차이는 0."""
    S = q.groupby([cluster, by])[col].sum().unstack(fill_value=0.0)
    N = q.groupby([cluster, by])[col].size().unstack(fill_value=0).reindex(columns=S.columns, fill_value=0)
    tn = N.sum()
    mean = S.sum() / tn
    infl = (S - N * mean) / tn                         # 등판 × 집단
    G = len(S)
    c = G / max(G - 1, 1)
    out = pd.DataFrame({"타석": tn.astype(int), "평균": mean, "표준오차": np.sqrt(c * (infl ** 2).sum())})
    first = S.columns[0]
    out["차이"] = mean - mean[first]
    out["차이SE"] = [0.0 if lv == first else float(np.sqrt(c * ((infl[lv] - infl[first]) ** 2).sum())) for lv in S.columns]
    return out


def _slash(q):
    """타율 · 출루율 · 장타율 · OPS · 삼진% · 볼넷% · 홈런% (분석 타석 기준)."""
    n = len(q)
    ab, h, tb = q["is_ab"].sum(), q["is_hit"].sum(), q["tb"].sum()
    oc = q["outcome"]
    on = int(oc.isin(HITS + ("BB", "HBP")).sum())
    avg, obp, slg = h / ab if ab else np.nan, on / n if n else np.nan, tb / ab if ab else np.nan
    return {"타율": avg, "출루율": obp, "장타율": slg, "OPS": obp + slg,
            "삼진%": 100 * oc.isin(("K", "K1B")).mean(), "볼넷%": 100 * (oc == "BB").mean(), "홈런%": 100 * (oc == "HR").mean()}


def _ci(x, se):
    return f"{x - 1.96 * se:+.4f} ~ {x + 1.96 * se:+.4f}"


# ══════════════════════════════════════════════════════════════ 리그 효과
def league_table(sp):
    """만남 횟수별 — 타석 · 타율 … · 득점 가치(원값 · 타자 구성 보정)와 첫 번째 만남과의 차이.
    `보정 차이 SE` · `95% 구간` · `차이 ÷ SE` 는 보정 차이의 것(등판 군집)."""
    raw, adj = _cluster_means(sp, "v", "m"), _cluster_means(sp, "v_adj", "m")
    rows = []
    for m in raw.index:
        r = {"만남": MEET[m], "타석": int(raw.at[m, "타석"])}
        r.update({k: round(v, 3 if k in ("타율", "출루율", "장타율", "OPS") else 2) for k, v in _slash(sp[sp["m"] == m]).items()})
        r["득점가치"] = round(raw.at[m, "평균"], 4)
        r["차이"] = round(raw.at[m, "차이"], 4)
        r["보정 득점가치"] = round(adj.at[m, "평균"], 4)
        r["보정 차이"] = round(adj.at[m, "차이"], 4)
        r["보정 차이 SE"] = round(adj.at[m, "차이SE"], 4)
        r["95% 구간"] = "" if m == raw.index[0] else _ci(adj.at[m, "차이"], adj.at[m, "차이SE"])
        r["차이 ÷ SE"] = "" if m == raw.index[0] else round(adj.at[m, "차이"] / adj.at[m, "차이SE"], 3)
        rows.append(r)
    return pd.DataFrame(rows)


def by_season(sp):
    """시즌마다 — 두 번째 · 세 번째 이상 만남의 보정 차이(첫 번째 대비)와 SE."""
    rows = []
    for s, q in sp.groupby("season"):
        t = _cluster_means(q, "v_adj", "m")
        r = {"시즌": s, "선발 등판": q["start"].nunique(), "타석": len(q)}
        for m in (2, 3):
            if m in t.index:
                r[f"{MEET[m]} − 첫 번째"] = round(t.at[m, "차이"], 4)
                r[f"SE({m})"] = round(t.at[m, "차이SE"], 4)
        rows.append(r)
    return pd.DataFrame(rows)


def by_inning(sp, max_inning=7):
    """선발의 이닝별 값 — 이닝 단위로 보면 타순 효과가 섞인다는 것을 보여 주는 참고표."""
    q = sp[sp["inning"] <= max_inning]
    g = q.groupby("inning")
    t = pd.DataFrame({"타석": g.size(), "득점가치": g["v"].mean().round(4), "평균 타순 자리": g["bat_order"].mean().round(3),
                      "1 ~ 3번 타순 비중%": (100 * g["bat_order"].apply(lambda x: x.between(1, 3).mean())).round(2)})
    return t.reset_index().rename(columns={"inning": "이닝"})


def within_start(sp):
    """같은 등판 안에서 바퀴끼리 — 그 바퀴까지 채운 등판만(투수 · 그날 상태가 같음). 등판마다 (뒤 바퀴 − 앞 바퀴) 평균의 평균.

    18타자 이상 등판은 대부분이라 첫 · 두 번째 비교는 치우침이 작고, 27타자 이상 등판은 잘 던진 날만 남은 것입니다."""
    n_all = sp["start"].nunique()
    rows = []
    for need, a, b, lab in ((18, (1, 9), (10, 18), "두 번째 − 첫 번째 바퀴"),
                            (27, (10, 18), (19, 27), "세 번째 − 두 번째 바퀴"),
                            (27, (1, 9), (19, 27), "세 번째 − 첫 번째 바퀴")):
        q = sp[sp["n_bf"] >= need]
        A = q[q["k"].between(*a)].groupby("start")["v_adj"].mean()
        B = q[q["k"].between(*b)].groupby("start")["v_adj"].mean()
        dd = (B - A).dropna()
        se = dd.std(ddof=1) / math.sqrt(len(dd)) if len(dd) > 1 else np.nan
        rows.append({"비교": lab, "조건": f"{need}타자 이상 상대한 등판", "등판": len(dd), "전체 등판 중%": round(100 * len(dd) / n_all, 2),
                     "앞 바퀴": round(A.reindex(dd.index).mean(), 4), "뒤 바퀴": round(B.reindex(dd.index).mean(), 4),
                     "차이": round(dd.mean(), 4), "SE": round(se, 4), "차이 ÷ SE": round(dd.mean() / se, 3)})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════ 투수 유형별
def type_table(sp):
    """투수 유형 · 맞대결 유형마다 '두 번째 − 첫 번째'(타자 구성 보정)와, 유형 사이의 차이.

    유형은 결과를 보고 정한 것이 아니라 미리 정한 세 가지뿐입니다(던지는 손 · 구종 수 · 타자와 같은 손인가).
    세 번 견주므로 '차이 ÷ SE' 가 2 를 조금 넘는 정도는 우연히도 나옵니다."""
    q = sp[sp["m"] <= 2].copy()
    q["던지는 손"] = q["throws"].map({"L": "좌완", "R": "우완"})
    nt = q["n_types"]
    q["구종 수"] = np.where(nt.isna(), None, np.where(nt <= 3, "3개 이하", np.where(nt == 4, "4개", "5개 이상")))
    same = ((q["stance"] == q["throws"]) & q["stance"].isin(["L", "R"]))
    q["맞대결"] = np.where(q["stance"].isin(["L", "R", "S"]), np.where(same, "같은 손", "반대 손"), None)
    rows = []
    for var, levels in (("던지는 손", ["우완", "좌완"]), ("구종 수", ["3개 이하", "4개", "5개 이상"]), ("맞대결", ["같은 손", "반대 손"])):
        base = None
        for lv in levels:
            z = q[q[var] == lv]
            if z["m"].nunique() < 2:
                continue
            t = _cluster_means(z, "v_adj", "m")
            dlt, se = float(t.at[2, "차이"]), float(t.at[2, "차이SE"])
            r = {"기준": var, "유형": lv, "투수-시즌": z.groupby(["season", "pitcher_code"]).ngroups,
                 "첫 번째 타석": int(t.at[1, "타석"]), "두 번째 타석": int(t.at[2, "타석"]),
                 "두 번째 − 첫 번째": round(dlt, 4), "SE": round(se, 4), "95% 구간": _ci(dlt, se)}
            if base is None:
                base = (dlt, se)
                r["첫 유형과의 차이"], r["차이 ÷ SE"] = "", ""
            else:
                dd, sd = dlt - base[0], math.sqrt(se ** 2 + base[1] ** 2)
                r["첫 유형과의 차이"], r["차이 ÷ SE"] = round(dd, 4), round(dd / sd, 3)
            rows.append(r)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════ 투수별 (수축)
def _chi2_sf(q, df):
    try:
        from scipy.stats import chi2
        return float(chi2.sf(q, df))
    except Exception:                                    # scipy 가 없으면 정규 근사(Wilson–Hilferty)
        if df <= 0:
            return np.nan
        z = ((q / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
        return 0.5 * math.erfc(z / math.sqrt(2))


def _chi2_ppf(p, df):
    try:
        from scipy.stats import chi2
        return float(chi2.ppf(p, df))
    except Exception:
        from statistics import NormalDist
        z = NormalDist().inv_cdf(p)
        return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def heterogeneity(d, se):
    """투수마다의 차이 d(표준오차 se)가 '모두 같은 값 + 표본오차'로 설명되는가 → dict.

    평균 = 정밀도(1/se²) 가중 평균 · Q = Σ (d − 평균)² / se² (개인차가 없으면 자유도 n − 1 의 카이제곱) ·
    개인차 분산(τ²) = max(0, (Q − 자유도) ÷ (Σw − Σw² ÷ Σw)) · 상한 = Q(τ) 가 카이제곱 5 % 분위와 같아지는 τ(95 % 신뢰 상한)."""
    d, se = np.asarray(d, float), np.asarray(se, float)
    w = 1 / se ** 2
    mu = float((w * d).sum() / w.sum())
    Q, df = float((w * (d - mu) ** 2).sum()), len(d) - 1
    tau2 = max(0.0, (Q - df) / (w.sum() - (w ** 2).sum() / w.sum())) if df > 0 else 0.0

    def q_of(t2):
        ww = 1 / (se ** 2 + t2)
        m = (ww * d).sum() / ww.sum()
        return float((ww * (d - m) ** 2).sum())

    lo_q = _chi2_ppf(0.05, df) if df > 0 else np.nan
    if df <= 0 or q_of(0.0) <= lo_q:
        upper = 0.0
    else:
        a, b = 0.0, max(4 * d.var(), 1e-6)
        while q_of(b) > lo_q:
            b *= 2
        for _ in range(60):
            c = (a + b) / 2
            a, b = (c, b) if q_of(c) > lo_q else (a, c)
        upper = b
    return {"투수": len(d), "평균": mu, "평균SE": float(1 / math.sqrt(w.sum())), "Q": Q, "자유도": df, "p": _chi2_sf(Q, df),
            "개인차 표준편차": math.sqrt(tau2), "개인차 표준편차 상한": math.sqrt(upper),
            "관측 표준편차": float(d.std(ddof=1)) if len(d) > 1 else np.nan, "표본오차만의 기대": float(math.sqrt((se ** 2).mean())),
            "|z| > 2": int((np.abs((d - mu) / se) > 2).sum()), "우연 기대": round(0.0455 * len(d), 3)}


def pitcher_table(sp, min_n=MIN_N):
    """투수 · 시즌마다 '두 번째 − 첫 번째'(타자 구성 보정)와 리그 평균 쪽으로 당긴 값 → (표, 동질성 dict).

    표준오차는 만남 구간별 리그 공통 분산 ÷ 타석 수(투수 한 명의 표본분산은 불안정해 쓰지 않음).
    당긴 차이 = 평균 + B × (원래 차이 − 평균), B = τ² ÷ (τ² + se²) — 개인차 분산 추정이 0 이면 전원 리그 평균이 됩니다."""
    q = sp[sp["m"] <= 2]
    var = q.groupby("m")["v_adj"].var()
    g = q.groupby(["season", "pitcher_code", "m"])["v_adj"].agg(["size", "mean"]).unstack("m")
    n3 = sp[sp["m"] == 3].groupby(["season", "pitcher_code"])["v_adj"].agg(["size", "mean"])
    t = pd.DataFrame({"첫 번째 타석": g[("size", 1)], "두 번째 타석": g[("size", 2)],
                      "첫 번째": g[("mean", 1)], "두 번째": g[("mean", 2)]}).dropna()
    t = t[(t["첫 번째 타석"] >= min_n) & (t["두 번째 타석"] >= min_n)].copy()
    t["차이"] = t["두 번째"] - t["첫 번째"]
    t["SE"] = np.sqrt(var[1] / t["첫 번째 타석"] + var[2] / t["두 번째 타석"])
    h = heterogeneity(t["차이"], t["SE"])
    B = h["개인차 표준편차"] ** 2 / (h["개인차 표준편차"] ** 2 + t["SE"] ** 2)
    t["z"] = (t["차이"] - h["평균"]) / t["SE"]
    t["당긴 차이"] = h["평균"] + B * (t["차이"] - h["평균"])
    t["세 번째 이상 타석"] = n3["size"].reindex(t.index).fillna(0).astype(int)
    t["세 번째 이상"] = n3["mean"].reindex(t.index)
    info = (sp.groupby(["season", "pitcher_code"])
              .agg(투수=("pitcher_label", "last"), 팀=("field_team", lambda x: x.value_counts().index[0]), 선발=("start", "nunique")))
    t = info.join(t, how="inner").reset_index()
    for c in ("첫 번째 타석", "두 번째 타석"):
        t[c] = t[c].astype(int)
    for c in ("첫 번째", "두 번째", "차이", "SE", "당긴 차이", "세 번째 이상"):
        t[c] = t[c].round(4)
    t["z"] = t["z"].round(3)
    cols = ["season", "투수", "팀", "선발", "첫 번째 타석", "두 번째 타석", "세 번째 이상 타석", "첫 번째", "두 번째", "세 번째 이상",
            "차이", "SE", "z", "당긴 차이", "pitcher_code"]
    return t[cols].rename(columns={"season": "시즌"}).sort_values(["시즌", "두 번째 타석"], ascending=[True, False]).reset_index(drop=True), h


def persistence(ptab):
    """같은 투수의 '두 번째 − 첫 번째' 차이가 다음 시즌에도 이어지는가 — 시즌 쌍마다 상관(개인차가 진짜면 양수)."""
    w = ptab.pivot_table(index="pitcher_code", columns="시즌", values="차이")
    rows, ss = [], sorted(w.columns)
    for a, b in zip(ss[:-1], ss[1:]):
        j = w[[a, b]].dropna()
        if len(j) >= 5:
            r = float(np.corrcoef(j[a], j[b])[0, 1])
            rows.append({"시즌": f"{a} → {b}", "두 시즌 다 있는 투수": len(j), "차이의 상관": round(r, 3),
                         "상관이 0 일 때의 SE": round(1 / math.sqrt(len(j) - 1), 3)})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════ 시험 — 매 경기 누적
def walk_forward(pa, eval_seasons=None, k_bat=K_BAT, k_pit=K_PIT, min_n=30):
    """경기 날짜마다 그 전날까지의 자료로 그날 선발 타석의 값을 예측해 실제와 견줍니다 → dict.

    그날의 예측(전부 전날까지의 타석으로만 계산)
        기준선   μ_선발 = 전날까지 선발 타석의 평균
        ① 평소   μ + 타자 평소(편차 합 ÷ (타석 + k_bat)) + 선발 보정 + 투수 평소(편차 합 ÷ (타석 + k_pit))
        ② 리그   ① + δ[만남]  — δ = ① 의 잔차를 만남 구간(1 · 2 · 3 이상)별로 평균한 것
        ③ 투수별 ② + 그 투수의 (두 번째 이후 − 첫 번째) 잔차 차이를 개인차 추정만큼 수축한 값(개인차 분산 추정이 0 이면 ② 와 같음)
    새로 나온 투수 · 타자는 평소 = 리그 평균.

    반환
        "요약"    시즌마다 · 합계 — 타석 · 제곱오차(기준선 … ③) · 한 단계씩의 개선과 날짜 군집 SE
        "효과"    만남 구간마다 — 예측한 효과(δ 평균) vs 안 본 경기에서의 실제(① 의 잔차 평균 ± SE)
        "월별"    달마다 ② − ① · ③ − ② 개선
        "타석"    평가한 타석마다의 예측 · 실제(파일 저장용)
        "설정"    수축 세기 · 평가 시즌
    eval_seasons: None 이면 자료의 첫 시즌을 뺀 나머지(첫 시즌은 학습 재료로만)."""
    a = pa[pa["outcome"].notna()].sort_values(["game_date", "game_id", "pa_no"]).reset_index(drop=True)
    seasons = sorted(a["season"].unique())
    eval_seasons = [str(s) for s in (eval_seasons or seasons[1:] or seasons)]
    y = a["v"].to_numpy(float)
    date = a["game_date"].astype(str).to_numpy()
    is_sp = a["sp"].to_numpy(bool)
    pid = pd.factorize(a["pitcher_code"])[0]
    bid = pd.factorize(a["batter_code"])[0]
    m = np.where(is_sp, a["meet"].clip(upper=3).fillna(1).to_numpy(), 1).astype(int) - 1      # 0 · 1 · 2
    nP, nB = pid.max() + 1, bid.max() + 1
    days = np.unique(date[np.isin(a["season"].to_numpy(), eval_seasons)])
    start_of = pd.Series(np.arange(len(a))).groupby(date).min()
    end_of = pd.Series(np.arange(len(a))).groupby(date).max() + 1
    rec = []
    for dday in days:
        i0, i1 = int(start_of[dday]), int(end_of[dday])
        if i0 < 2000:
            continue
        yt, st, pt, bt, mt = y[:i0], is_sp[:i0], pid[:i0], bid[:i0], m[:i0]
        mu = yt.mean()
        b_hat = np.bincount(bt, yt - mu, nB) / (np.bincount(bt, minlength=nB) + k_bat)
        r1 = (yt - mu - b_hat[bt])[st]
        ps, ms = pt[st], mt[st]
        mu_sp = r1.mean()
        a_hat = np.bincount(ps, r1 - mu_sp, nP) / (np.bincount(ps, minlength=nP) + k_pit)
        r = r1 - mu_sp - a_hat[ps]
        nm = np.bincount(ms, minlength=3)
        delta = np.bincount(ms, r, 3) / np.maximum(nm, 1)
        # 투수별 만남 효과 — (두 번째 이후 − 첫 번째) 잔차 차이의 개인차를 추정해 그만큼만 반영
        late = (ms > 0).astype(int)
        rr = r - delta[ms]
        n_pl = np.bincount(ps * 2 + late, minlength=nP * 2).reshape(nP, 2).astype(float)
        s_pl = np.bincount(ps * 2 + late, rr, nP * 2).reshape(nP, 2)
        okp = (n_pl[:, 0] >= min_n) & (n_pl[:, 1] >= min_n)
        d_p = np.zeros(nP)
        d_p[okp] = s_pl[okp, 1] / n_pl[okp, 1] - s_pl[okp, 0] / n_pl[okp, 0]
        s2 = rr.var()
        se2 = np.full(nP, np.inf)
        se2[okp] = s2 * (1 / n_pl[okp, 0] + 1 / n_pl[okp, 1])
        tau2 = 0.0
        if okp.sum() >= 10:
            w_ = 1 / se2[okp]
            mu_d = (w_ * d_p[okp]).sum() / w_.sum()
            Q = (w_ * (d_p[okp] - mu_d) ** 2).sum()
            tau2 = max(0.0, (Q - (okp.sum() - 1)) / (w_.sum() - (w_ ** 2).sum() / w_.sum()))
        shr = np.where(okp, tau2 / (tau2 + se2), 0.0) * d_p
        f1 = np.where(n_pl.sum(1) > 0, n_pl[:, 0] / np.maximum(n_pl.sum(1), 1), 0.5)       # 첫 만남 비중 — 투수 평균은 그대로 두도록
        # 그날의 선발 타석
        idx = np.arange(i0, i1)[is_sp[i0:i1]]
        if not len(idx):
            continue
        p_, b_, m_ = pid[idx], bid[idx], m[idx]
        base0 = yt[st].mean()
        p1 = mu + b_hat[b_] + mu_sp + a_hat[p_]
        p2 = p1 + delta[m_]
        p3 = p2 + np.where(m_ == 0, -(1 - f1[p_]) * shr[p_], f1[p_] * shr[p_])
        rec.append(pd.DataFrame({"i": idx, "기준선": base0, "p1": p1, "p2": p2, "p3": p3, "δ": delta[m_], "τ": math.sqrt(tau2)}))
    if not rec:
        return {"요약": pd.DataFrame(), "효과": pd.DataFrame(), "월별": pd.DataFrame(), "타석": pd.DataFrame(),
                "설정": {"평가 시즌": eval_seasons}}
    R = pd.concat(rec, ignore_index=True)
    t = a.loc[R["i"], ["season", "game_date", "game_id", "field_team", "pitcher_code", "pitcher_label", "batter_name", "meet", "v"]].reset_index(drop=True)
    t = pd.concat([t, R.drop(columns="i")], axis=1)
    t["m"] = t["meet"].clip(upper=3).astype(int)
    for k_, c in (("e0", "기준선"), ("e1", "p1"), ("e2", "p2"), ("e3", "p3")):
        t[k_] = (t["v"] - t[c]) ** 2
    t["g01"], t["g12"], t["g23"] = t["e0"] - t["e1"], t["e1"] - t["e2"], t["e2"] - t["e3"]
    t["r1"] = t["v"] - t["p1"]

    def gain(q, col):
        """평균 개선과 날짜 군집 SE."""
        s = q.groupby("game_date")[col].agg(["sum", "size"])
        mean = s["sum"].sum() / s["size"].sum()
        G = len(s)
        se = math.sqrt(G / max(G - 1, 1) * ((s["sum"] - s["size"] * mean) ** 2).sum()) / s["size"].sum()
        return mean, se

    def summary(q, label):
        r = {"구간": label, "경기일": q["game_date"].nunique(), "선발 타석": len(q),
             "제곱오차 기준선": round(q["e0"].mean(), 5), "① 평소": round(q["e1"].mean(), 5),
             "② 리그": round(q["e2"].mean(), 5), "③ 투수별": round(q["e3"].mean(), 5)}
        for col, nm_ in (("g01", "① − 기준선"), ("g12", "② − ①"), ("g23", "③ − ②")):
            g_, se_ = gain(q, col)
            r[f"개선 {nm_} (×10⁴)"] = round(1e4 * g_, 3)
            r[f"SE {nm_}"] = round(1e4 * se_, 3)
            r[f"{nm_} ÷ SE"] = round(g_ / se_, 3) if se_ > 0 else np.nan
        return r

    summ = pd.DataFrame([summary(q, s) for s, q in t.groupby("season")] + ([summary(t, "합계")] if t["season"].nunique() > 1 else []))
    eff = []
    for mm, q in t.groupby("m"):
        s = q.groupby("game_date")["r1"].agg(["sum", "size"])
        mean = s["sum"].sum() / s["size"].sum()
        G = len(s)
        se = math.sqrt(G / max(G - 1, 1) * ((s["sum"] - s["size"] * mean) ** 2).sum()) / s["size"].sum()
        eff.append({"만남": MEET[mm], "타석": len(q), "예측한 효과": round(q["δ"].mean(), 4), "안 본 경기의 실제": round(mean, 4),
                    "SE": round(se, 4), "95% 구간": _ci(mean, se)})
    eff = pd.DataFrame(eff)
    t["월"] = t["game_date"].astype(str).str[:7]
    mon = (t.groupby("월").agg(선발타석=("v", "size"), g12=("g12", "mean"), g23=("g23", "mean"), τ=("τ", "mean")).reset_index())
    mon["② − ① (×10⁴)"], mon["③ − ② (×10⁴)"] = (1e4 * mon["g12"]).round(3), (1e4 * mon["g23"]).round(3)
    mon["개인차 표준편차 추정"] = mon["τ"].round(4)
    mon = mon[["월", "선발타석", "② − ① (×10⁴)", "③ − ② (×10⁴)", "개인차 표준편차 추정"]]
    return {"요약": summ, "효과": eff, "월별": mon, "타석": t.drop(columns=["월"]),
            "설정": {"평가 시즌": eval_seasons, "k_bat": k_bat, "k_pit": k_pit, "min_n": min_n}}


def last_day(wf, team):
    """시험의 마지막 줄 — 그 팀 선발의 가장 최근 등판에서 만남 구간별 예측과 실제(한 경기만으로는 판정이 안 된다는 것을 보는 표)."""
    t = wf.get("타석")
    if t is None or not len(t):
        return pd.DataFrame()
    q = t[t["field_team"] == team]
    if not len(q):
        return pd.DataFrame()
    q = q[q["game_date"] == q["game_date"].max()]
    g = q.groupby("m")
    out = pd.DataFrame({"타석": g.size(), "② 리그 예측(평균)": g["p2"].mean().round(3), "실제(평균)": g["v"].mean().round(3),
                        "타석 하나의 표준편차": round(float(t["v"].std()), 3)}).reset_index()
    out.insert(0, "투수", q["pitcher_label"].iloc[0])
    out.insert(0, "날짜", q["game_date"].iloc[0])
    out["m"] = out["m"].map(MEET)
    return out.rename(columns={"m": "만남"})


# ══════════════════════════════════════════════════════════════ 한 번에
def run_all(built, show_season=None, team="LG", base_dir=".", min_n=MIN_N, verbose=True, wf=None):
    """`build` 의 결과로 표 전부를 만들고 CSV 로 저장합니다 → dict. wf=False 면 시험(walk_forward)을 하지 않습니다.

    열쇠: 가중값 · 리그 · 시즌별 · 이닝별 · 같은등판 · 유형 · 투수(전 시즌) · 투수_표시(show_season) · {team}_투수 · 동질성 · 이어짐 ·
          시험(walk_forward 결과) · 마지막날 · 저장(파일 이름 목록)"""
    pa, w = built["pa"], built["가중값"]
    sp = starters(pa)
    seasons = sorted(sp["season"].unique())
    show_season = str(show_season or seasons[-1])
    out = {"가중값": w.round(4).rename("득점 가치(점/타석)").rename_axis("결과").reset_index(),
           "리그": league_table(sp), "시즌별": by_season(sp), "이닝별": by_inning(sp), "같은등판": within_start(sp),
           "유형": type_table(sp)}
    ptab, het = pitcher_table(sp, min_n=min_n)
    out["투수"], out["동질성"], out["이어짐"] = ptab, het, persistence(ptab)
    show = ptab[ptab["시즌"] == show_season].drop(columns=["pitcher_code"]).reset_index(drop=True)
    out["투수_표시"] = show
    out[f"{team}_투수"] = show[show["팀"] == team].reset_index(drop=True)
    if wf is False:                                      # 시험은 15번 노트북에서 따로(10-15) — 여기서는 안 함
        wf = {"요약": pd.DataFrame(), "효과": pd.DataFrame()}
        out["시험"], out["마지막날"] = None, pd.DataFrame()
    else:
        wf = walk_forward(pa) if wf is None else wf      # wf 를 주면 그대로(노트북이 '시험은 한 번만' 으로 따로 계산 — 10-10)
        out["시험"], out["마지막날"] = wf, last_day(wf, team)
    out["표시 시즌"], out["시즌"] = show_season, seasons
    out["등판"] = {"전체": sp["start"].nunique(), "18타자 이상%": round(100 * (sp.groupby("start")["n_bf"].first() >= 18).mean(), 2),
                 "27타자 이상%": round(100 * (sp.groupby("start")["n_bf"].first() >= 27).mean(), 2),
                 "등판당 상대 타자 중앙값": float(sp.groupby("start")["n_bf"].first().median())}

    tag = "_".join(seasons)
    files = {f"선발상대횟수_리그_{tag}.csv": out["리그"], f"선발상대횟수_시즌별_{tag}.csv": out["시즌별"],
             f"선발상대횟수_같은등판_{tag}.csv": out["같은등판"], f"선발상대횟수_유형_{tag}.csv": out["유형"],
             f"선발상대횟수_투수_{tag}.csv": ptab.drop(columns=["pitcher_code"]),
             f"선발상대횟수_시험_요약_{tag}.csv": wf["요약"], f"선발상대횟수_시험_효과_{tag}.csv": wf["효과"]}
    os.makedirs(base_dir, exist_ok=True)
    for fn, df in files.items():
        if len(df):
            df.to_csv(os.path.join(base_dir, fn), index=False, encoding="utf-8-sig")
    out["저장"] = [fn for fn, df in files.items() if len(df)]
    if verbose:
        print(f"선발 등판 {out['등판']['전체']:,} · 등판당 상대 타자 중앙값 {out['등판']['등판당 상대 타자 중앙값']:.0f} · "
              f"18타자 이상 {out['등판']['18타자 이상%']}% · 27타자 이상 {out['등판']['27타자 이상%']}%")
        print(f"{len(out['저장'])}개 파일 저장 — " + ", ".join(out["저장"]))
    return out

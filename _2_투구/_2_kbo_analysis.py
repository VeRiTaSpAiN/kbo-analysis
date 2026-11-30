"""
KBO 투구 데이터 분석

1) 헛스윙 확률 모델 → 구위 지표 (Stuff+ / Location+)
2) 구종 군집화 → 라벨 검증·재분류
3) 타자 스카우팅 리포트 → 약점 존·구종

헛스윙+ (11-16 사용자) — 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`). 원래 헛스윙 모델 · Stuff+ 는 그대로 두고,
같은 특징으로 헛스윙+ 를 목표로 한 모델을 하나 더 학습해 'Stuff+(헛스윙+)' · 'Location+(헛스윙+)' 를 옆에 둡니다.

의존: scikit-learn
    pip install scikit-learn
"""

import os
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import _1_namecheck as _nc
import _2_edge_zone as _ez
import _2_popup as PP

PLATE_HALF = 0.7083

# pitch_result 표기 (2024~2026 전수 조사)
#   볼 / 스트라이크 / 헛스윙 / 파울 / 타격 / 번트파울 / 번트헛스윙
# 번트 시도(번트파울·번트헛스윙)는 스윙이 아니므로 헛스윙 모델·Stuff+·타자 약점에서
# 뺍니다(선구안 _2_plate_discipline 과 같은 기준). is_bunt 로만 표시.
SWING_RESULTS = {"타격", "파울", "헛스윙"}
WHIFF_RESULTS = {"헛스윙"}
BUNT_RESULTS = {"번트파울", "번트헛스윙"}

# 구위(Stuff) — 위치를 뺀 공 자체의 속성
STUFF_FEATURES = ["speed_kmh", "pfx_x", "pfx_z", "x0", "z0",
                  "vx0", "vz0", "flight_time", "platoon"]
# 위치까지 포함 — 실제 헛스윙 유발력
# 카운트는 **투구 전** 값(balls_pre · strikes_pre)입니다. 수집 데이터의 balls · strikes 는 그 공을
# 던진 뒤의 값이라 그대로 넣으면 정답이 새어 들어갑니다 — 스윙한 공 중 투구 후 3스트라이크는 전부
# 헛스윙, 0스트라이크는 전부 헛스윙 아님. 2026 한 시즌 실측: 투구 후 값이면 AUC 0.877, 투구 전 값이면
# 0.773, 카운트를 빼면 0.766 (2026-10-08 수정, 결과/규칙감사 · 인수인계 24번).
LOC_FEATURES = STUFF_FEATURES + ["plate_x", "plate_z", "balls_pre", "strikes_pre",
                                 "dist_center", "in_zone_num"]


# ---------------------------------------------------------------- 전처리
def prepare(d):
    """좌우 투수를 같은 축으로 맞추고 모델 입력 컬럼을 만듦.

    좌투수는 무브먼트·로케이션 부호를 뒤집어 우투 기준으로 정렬한다.
    이렇게 해야 '몸쪽/바깥쪽'이 좌우 투수 간에 같은 의미가 된다.
    """
    x = d.copy()

    # 투수·타자 신원은 코드로 — 이름 열을 표시이름(동명이인만 코드 뒷자리, 예
    # 이승현(0146))으로 바꿔 두면 아래의 이름 기준 groupby 가 전부 코드 기준이 됩니다.
    # 박스스코어·기록표·_2_matchup 과 같은 표기입니다(_1_namecheck.labels).
    x = _nc.attach(x, ("batter", "pitcher"))
    for w in ("batter", "pitcher"):
        if f"{w}_label" in x.columns:
            x[f"{w}_name"] = x[f"{w}_label"]

    # 타자 기준 좌우축. 아래 flip 은 '투수' 손 기준이라 몸쪽/바깥쪽 라벨에
    # 쓰면 안 됩니다 — 투타 손이 다르면 의미가 정확히 반대가 됩니다
    # (실측: '밖-몸쪽'/'밖-바깥' 라벨 정확도 46.7%, 투타 손이 다른 조합은 0%).
    # 포수 시점에서 우타자의 몸쪽은 plate_x < 0, 좌타자는 plate_x > 0 이므로
    # 좌타자를 뒤집어 '음수 = 몸쪽' 으로 통일합니다. zone_cell 이 이 값을 씁니다.
    _px_raw = pd.to_numeric(d["plate_x"], errors="coerce")
    x["plate_x_bat"] = np.where(x["stance"].astype(str).eq("R"),
                                _px_raw, -_px_raw)

    flip = np.where(x["throws"] == "L", -1.0, 1.0)
    for col in ("pfx_x", "plate_x", "x0", "vx0"):
        if col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce") * flip

    for col in ("speed_kmh", "pfx_z", "z0", "vz0", "flight_time",
                "plate_z", "balls", "strikes"):
        x[col] = pd.to_numeric(x[col], errors="coerce")

    # 투구 전 볼카운트 — 헛스윙 모델 입력(LOC_FEATURES). 전체 투구 순서로 계산합니다.
    x["balls_pre"], x["strikes_pre"] = _ez.pre_count(x)

    # 플래툰: 투타 같은 손이면 1
    x["platoon"] = ((x["throws"].fillna("") == x["stance"].fillna(""))
                    & (x["throws"] != "")).astype(int)

    # 존 중심에서의 거리
    top = pd.to_numeric(x["top_sz"], errors="coerce")
    bot = pd.to_numeric(x["bottom_sz"], errors="coerce")
    zc = (top + bot) / 2
    x["dist_center"] = np.sqrt(x["plate_x"] ** 2 + (x["plate_z"] - zc) ** 2)
    x["in_zone_num"] = pd.to_numeric(x["in_zone"], errors="coerce")

    # 스윙 / 헛스윙 — pitch_result 에서 파생
    pr = x["pitch_result"].fillna("").astype(str).str.strip()
    x["is_swing"] = pr.isin(SWING_RESULTS).astype(int)
    x["is_whiff"] = pr.isin(WHIFF_RESULTS).astype(int)
    x["is_popup"] = PP.popup(x).astype(int)                                     # 11-16 — 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼)
    x["is_whiff_p"] = ((x["is_whiff"] == 1) | (x["is_popup"] == 1)).astype(int)  # 헛스윙+
    x["is_bunt"] = pr.isin(BUNT_RESULTS).astype(int)
    x["is_called_strike"] = (pr == "스트라이크").astype(int)
    x["is_inplay"] = (pr == "타격").astype(int)
    return x


def _fit_predict(x, features, target="is_whiff", folds=4, seed=0):
    """교차검증 예측 확률 + 성능. 데이터 누수 없이 전 행의 확률을 얻음."""
    m = x.dropna(subset=features + [target])
    if len(m) < 500 or m[target].nunique() < 2:
        return None, None, None

    X, y = m[features].values, m[target].values
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_depth=6,
        min_samples_leaf=40, l2_regularization=1.0, random_state=seed)

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    score = {"AUC": round(roc_auc_score(y, prob), 4),
             "LogLoss": round(log_loss(y, prob), 4),
             "표본": len(m), "실제헛스윙률": round(y.mean() * 100, 2)}

    model.fit(X, y)          # 전체 재학습 (신규 데이터 예측용)
    return pd.Series(prob, index=m.index), score, model


# --------------------------------------------- 1. 헛스윙 모델 → 구위 지표
def whiff_model(d, verbose=True):
    """스윙한 공만 대상으로 헛스윙 확률을 학습.
    11-16 — 헛스윙+(헛스윙 + 빗맞은 타구) 목표 모델도 같은 특징으로 하나 더(p_whiffp_stuff · p_whiffp_loc, 이름 'stuff+' · 'loc+').

    반환: (확률 붙은 df, 성능 dict, 모델 dict)
    """
    x = prepare(d)
    sw = x[x["is_swing"] == 1].copy()
    if verbose:
        print(f"학습 대상: 스윙 {len(sw):,}개 / 전체 {len(x):,}개")

    out, scores, models = x.copy(), {}, {}
    for name, feats, tgt, col in (("stuff", STUFF_FEATURES, "is_whiff", "p_whiff_stuff"), ("loc", LOC_FEATURES, "is_whiff", "p_whiff_loc"),
                                  ("stuff+", STUFF_FEATURES, "is_whiff_p", "p_whiffp_stuff"), ("loc+", LOC_FEATURES, "is_whiff_p", "p_whiffp_loc")):
        prob, score, model = _fit_predict(sw, feats, target=tgt)
        if prob is None:
            if verbose:
                print(f"  {name}: 표본 부족 — 건너뜀")
            continue
        out.loc[prob.index, col] = prob
        scores[name], models[name] = score, model
        if verbose:
            print(f"  {name:5s} AUC {score['AUC']}  LogLoss {score['LogLoss']}  "
                  f"표본 {score['표본']:,}")
    return out, scores, models


def stuff_plus(d_scored, min_swings=500):
    """투수별 구위 지표. 리그 평균 = 100, 높을수록 헛스윙을 잘 만듦.

    Stuff+     공 자체(구속·무브먼트·릴리스)만으로 낸 값
    Location+  위치·카운트까지 포함. Stuff+ 와의 차이가 제구 기여분
    '(헛스윙+)' · '헛스윙률+' 열(11-16) = 같은 것을 헛스윙+(헛스윙 + 빗맞은 타구) 목표 모델로
    """
    sw = d_scored[d_scored["is_swing"] == 1]
    if "p_whiff_stuff" not in sw.columns:
        return pd.DataFrame()

    lg_s = sw["p_whiff_stuff"].mean()
    lg_l = sw["p_whiff_loc"].mean() if "p_whiff_loc" in sw.columns else np.nan

    rows = []
    for (name, team), g in sw.groupby(["pitcher_name", "field_team"]):
        if len(g) < min_swings:
            continue
        all_p = d_scored[(d_scored.pitcher_name == name) &
                         (d_scored.field_team == team)]
        rec = {
            "투수": name, "팀": team,
            "투구수": len(all_p), "스윙": len(g),
            "Stuff+": round(g["p_whiff_stuff"].mean() / lg_s * 100, 3),
            "실제헛스윙률": round(g["is_whiff"].mean() * 100, 2),
            "기대헛스윙률": round(g["p_whiff_stuff"].mean() * 100, 2),
        }
        if not np.isnan(lg_l):
            rec["Location+"] = round(g["p_whiff_loc"].mean() / lg_l * 100, 3)
            rec["제구기여"] = round(rec["Location+"] - rec["Stuff+"], 3)
        # 기대 대비 초과분 — 양수면 모델이 설명 못 한 이득
        rec["초과"] = round(rec["실제헛스윙률"] - rec["기대헛스윙률"], 2)
        if "p_whiffp_stuff" in sw.columns:                                    # 11-16 — 헛스윙+ 목표
            lp = sw["p_whiffp_stuff"].mean()
            rec["Stuff+(헛스윙+)"] = round(g["p_whiffp_stuff"].mean() / lp * 100, 3)
            rec["실제헛스윙률+"] = round(g["is_whiff_p"].mean() * 100, 2)
            rec["기대헛스윙률+"] = round(g["p_whiffp_stuff"].mean() * 100, 2)
            if "p_whiffp_loc" in sw.columns:
                rec["Location+(헛스윙+)"] = round(g["p_whiffp_loc"].mean() / sw["p_whiffp_loc"].mean() * 100, 3)
                rec["제구기여(헛스윙+)"] = round(rec["Location+(헛스윙+)"] - rec["Stuff+(헛스윙+)"], 3)
            rec["초과(헛스윙+)"] = round(rec["실제헛스윙률+"] - rec["기대헛스윙률+"], 2)
        rows.append(rec)

    tab = pd.DataFrame(rows)
    return tab.sort_values("Stuff+", ascending=False) if len(tab) else tab


def stuff_by_pitch_type(d_scored, min_swings=30):
    """구종별 Stuff+. 투수의 어떤 공이 좋은지."""
    sw = d_scored[(d_scored["is_swing"] == 1) & (d_scored["pitch_type"] != "")]
    if "p_whiff_stuff" not in sw.columns:
        return pd.DataFrame()
    lg = sw["p_whiff_stuff"].mean()

    rows = []
    for (name, pt), g in sw.groupby(["pitcher_name", "pitch_type"]):
        if len(g) < min_swings:
            continue
        rows.append({
            "투수": name, "구종": pt, "스윙": len(g),
            "평균구속": round(g["speed_kmh"].mean(), 3),
            "Stuff+": round(g["p_whiff_stuff"].mean() / lg * 100, 3),
            "실제헛스윙률": round(g["is_whiff"].mean() * 100, 2),
            **({"Stuff+(헛스윙+)": round(g["p_whiffp_stuff"].mean() / sw["p_whiffp_stuff"].mean() * 100, 3),
                "실제헛스윙률+": round(g["is_whiff_p"].mean() * 100, 2)} if "p_whiffp_stuff" in sw.columns else {}),
        })
    tab = pd.DataFrame(rows)
    return tab.sort_values("Stuff+", ascending=False) if len(tab) else tab


# ------------------------------------------------- 2. 구종 군집화 / 라벨 검증
CLUSTER_FEATURES = ["speed_kmh", "d_speed", "d_pfx_x", "d_pfx_z"]

# 투수의 직구로 볼 라벨 (직구 라벨이 없는 투수는 상위 구속으로 대체)
FASTBALL_LABELS = {"직구", "포심", "투심", "싱커"}


def add_fastball_relative(x, min_fb=20):
    """각 투수의 직구 기준선을 잡고, 모든 공을 그 기준 대비 차이로 표현.

    구속·무브먼트의 절대값은 투수마다 크게 다릅니다. 리그를 통째로 묶으면
    '느린 투수의 직구'와 '빠른 투수의 변화구'가 같은 군집에 들어갑니다.
    직구 대비 상대값을 쓰면 구종 구분이 투수 간에 같은 의미를 갖습니다.
    """
    x = x.copy()
    base_cols = ["speed_kmh", "pfx_x", "pfx_z"]

    fb = x[x["pitch_type"].isin(FASTBALL_LABELS)]
    ref = fb.groupby("pitcher_name")[base_cols].mean()
    cnt = fb.groupby("pitcher_name").size()
    ref = ref[cnt >= min_fb]

    # 직구 표본이 부족한 투수는 자기 공 중 구속 상위 25% 를 기준으로
    missing = set(x["pitcher_name"].dropna()) - set(ref.index)
    if missing:
        sub = x[x["pitcher_name"].isin(missing)]
        top = sub[sub["speed_kmh"] >= sub.groupby("pitcher_name")["speed_kmh"]
                  .transform(lambda s_: s_.quantile(0.75))]
        alt = top.groupby("pitcher_name")[base_cols].mean()
        ref = pd.concat([ref, alt])

    for c in base_cols:
        x["fb_" + c] = x["pitcher_name"].map(ref[c])
    x["d_speed"] = x["speed_kmh"] - x["fb_speed_kmh"]
    x["d_pfx_x"] = x["pfx_x"] - x["fb_pfx_x"]
    x["d_pfx_z"] = x["pfx_z"] - x["fb_pfx_z"]
    return x


def cluster_pitches(d, k=10, seed=0, min_n=1000, prepared=False):
    """투수의 직구 대비 상대값으로 구종을 다시 나눔. 네이버 라벨과 대조.

    k 는 리그 전체 구종 수보다 넉넉해야 합니다 (라벨 12종 → 기본 10).
    반환: (군집 붙은 df, 군집 프로파일, 라벨 불일치 요약)
    """
    x = d.copy() if prepared else prepare(d)
    x = add_fastball_relative(x)
    m = x.dropna(subset=CLUSTER_FEATURES)
    if len(m) < min_n:
        return x, pd.DataFrame(), pd.DataFrame()

    z = StandardScaler().fit_transform(m[CLUSTER_FEATURES])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
    x.loc[m.index, "cluster"] = km.labels_

    labeled = x[(x["pitch_type"] != "") & x["cluster"].notna()]
    ct = pd.crosstab(labeled["cluster"], labeled["pitch_type"])

    rep = ct.idxmax(axis=1)
    x.loc[x["cluster"].notna(), "cluster_label"] = \
        x.loc[x["cluster"].notna(), "cluster"].map(rep)

    prof = (m.assign(cluster=km.labels_)
              .groupby("cluster")[["speed_kmh", "d_speed", "d_pfx_x", "d_pfx_z"]]
              .mean())
    prof["투구수"] = ct.sum(axis=1)
    prof["대표라벨"] = rep
    prof["순도%"] = (ct.max(axis=1) / ct.sum(axis=1) * 100).round(2)
    prof["2위라벨"] = ct.apply(
        lambda r: r.sort_values(ascending=False).index[1] if len(r) > 1 else "", axis=1)

    lab = x[(x["pitch_type"] != "") & x["cluster_label"].notna()]
    mismatch = lab[lab["pitch_type"] != lab["cluster_label"]]
    summary = (mismatch.groupby(["pitch_type", "cluster_label"])
                       .size().reset_index(name="건수")
                       .sort_values("건수", ascending=False))
    summary["비율%"] = (summary["건수"] /
                       summary["pitch_type"].map(lab["pitch_type"].value_counts())
                       * 100).round(2)
    return x, prof, summary


# ---------------------------------------------- 2-2. 직구 세부 분리 (포심/투심)
# 네이버의 직구/투심 라벨은 궤적과 잘 맞지 않습니다(투심이 여러 궤적 군집에 흩어짐).
# 그래서 두 라벨을 합쳐 투수별로 다시 나눕니다.
FB_FAMILY = {"직구", "투심"}
FB_SPLIT_FEATURES = ["pfx_x", "pfx_z", "speed_kmh"]


def split_fastballs(d, min_fb=150, min_gap=3.0, seed=0, prepared=False, verbose=True):
    """투수별로 직구 계열을 포심/투심 2개로 분리.

    prepare() 를 거친 뒤라 pfx_x 는 우투 기준으로 정렬돼 있고,
    값이 작을수록(음수) 팔 쪽으로 휘는 공 = 투심입니다.

    min_gap: 두 군집의 pfx_x 중심 차이가 이보다 작으면 실제로는 한 종류로 보고
             나누지 않습니다. 구종이 하나뿐인 투수에게 억지 분할을 막습니다.

    반환: (pitch_type2 컬럼이 붙은 df, 투수별 요약)
    """
    x = d.copy() if prepared else prepare(d)
    x["pitch_type2"] = x["pitch_type"]

    fb_mask = x["pitch_type"].isin(FB_FAMILY) & x[FB_SPLIT_FEATURES].notna().all(axis=1)
    rows, n_split, n_single = [], 0, 0

    for name, g in x[fb_mask].groupby("pitcher_name"):
        rec = {"투수": name, "직구계열": len(g)}
        if len(g) < min_fb:
            x.loc[g.index, "pitch_type2"] = "포심"
            rec.update({"분리": "표본부족", "포심": len(g), "투심": 0})
            rows.append(rec); n_single += 1
            continue

        z = StandardScaler().fit_transform(g[FB_SPLIT_FEATURES])
        km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(z)
        cx = g.groupby(km.labels_)["pfx_x"].mean()
        gap = abs(cx.iloc[0] - cx.iloc[1])

        if gap < min_gap:
            x.loc[g.index, "pitch_type2"] = "포심"
            rec.update({"분리": "단일", "포심": len(g), "투심": 0,
                        "pfx_x차": round(gap, 3)})
            n_single += 1
        else:
            sinker = cx.idxmin()          # pfx_x 가 작을수록 팔 쪽 = 투심
            lab = np.where(km.labels_ == sinker, "투심", "포심")
            x.loc[g.index, "pitch_type2"] = lab
            rec.update({"분리": "분리", "포심": int((lab == "포심").sum()),
                        "투심": int((lab == "투심").sum()),
                        "pfx_x차": round(gap, 3)})
            n_split += 1

        sub = x.loc[g.index]
        for lb in ("포심", "투심"):
            gg = sub[sub.pitch_type2 == lb]
            if len(gg):
                rec[f"{lb}_구속"] = round(gg.speed_kmh.mean(), 3)
                rec[f"{lb}_pfx_x"] = round(gg.pfx_x.mean(), 3)
                rec[f"{lb}_pfx_z"] = round(gg.pfx_z.mean(), 3)
        rows.append(rec)

    if verbose:
        print(f"직구 계열 {int(fb_mask.sum()):,}구 / 투수 {n_split + n_single}명")
        print(f"  2종으로 분리 {n_split}명 / 단일로 유지 {n_single}명")
        vc = x.loc[fb_mask, "pitch_type2"].value_counts()
        print(f"  포심 {vc.get('포심', 0):,}  투심 {vc.get('투심', 0):,}")
        cross = pd.crosstab(x.loc[fb_mask, "pitch_type"],
                            x.loc[fb_mask, "pitch_type2"])
        print("\n네이버 라벨 × 재분류")
        print(cross.to_string())

    summ = pd.DataFrame(rows)
    if len(summ):
        summ = summ.sort_values("직구계열", ascending=False).reset_index(drop=True)
    return x, summ


def pitcher_mismatch(d_clustered, min_n=30):
    """투수별로 라벨과 궤적이 자주 어긋나는 구종. 재분류 후보."""
    lab = d_clustered[(d_clustered["pitch_type"] != "") &
                      (d_clustered.get("cluster_label").notna())]
    rows = []
    for (name, pt), g in lab.groupby(["pitcher_name", "pitch_type"]):
        if len(g) < min_n:
            continue
        top = g["cluster_label"].value_counts()
        if top.index[0] == pt:
            continue
        rows.append({
            "투수": name, "라벨": pt, "실제궤적": top.index[0],
            "투구수": len(g), "불일치%": round(top.iloc[0] / len(g) * 100, 2),
            "평균구속": round(g["speed_kmh"].mean(), 3),
            "직구대비구속": round(g["d_speed"].mean(), 3),
            "수평무브": round(g["pfx_x"].mean(), 3),
            "수직무브": round(g["pfx_z"].mean(), 3),
        })
    tab = pd.DataFrame(rows)
    return tab.sort_values("투구수", ascending=False) if len(tab) else tab


# ------------------------------------------------------ 3. 타자 스카우팅
def zone_cell(r):
    """존 9칸 + 존 밖 4방향. 반환: '상-좌' / '밖-낮음' 등"""
    # plate_x 가 아니라 plate_x_bat (타자 기준 축) 을 씁니다.
    # prepare() 의 plate_x 는 투수 손 기준으로 뒤집혀 있어, 그대로 쓰면
    # 좌우 라벨이 투타 조합에 따라 뒤바뀝니다.
    px = r.get("plate_x_bat")
    if px is None or (isinstance(px, float) and pd.isna(px)):
        px = r.get("plate_x")
    pz = r.get("plate_z")
    top, bot = r.get("top_sz"), r.get("bottom_sz")
    if pd.isna(px) or pd.isna(pz) or pd.isna(top) or pd.isna(bot):
        return None
    inside = abs(px) <= PLATE_HALF and bot <= pz <= top
    if not inside:
        if pz > top:
            return "밖-높음"
        if pz < bot:
            return "밖-낮음"
        return "밖-몸쪽" if px < 0 else "밖-바깥"   # 음수 = 타자 몸쪽
    # 좌/우 대신 타자 기준 몸쪽/바깥으로 적습니다 — 같은 '좌' 가 우타에겐
    # 몸쪽, 좌타에겐 바깥이 되어 타자 스카우팅 표에서 섞이기 때문입니다.
    col = ("몸" if px < -PLATE_HALF / 3
           else ("바" if px > PLATE_HALF / 3 else "중"))
    third = (top - bot) / 3
    row = "하" if pz < bot + third else ("상" if pz > top - third else "중")
    return f"{row}-{col}"


def batter_report(d, batter, min_n=8):
    """한 타자의 존별·구종별 약점. 헛스윙률 높은 순(헛스윙률+ 열도 같이 — 11-16)."""
    if "is_swing" not in d.columns:
        d = prepare(d)
    g = d[d["batter_name"] == batter].copy()
    if not len(g):
        return None, None

    g["zone_cell"] = g.apply(zone_cell, axis=1)
    sw = g[g["is_swing"] == 1]

    def agg(keys):
        rows = []
        for key, gg in sw.groupby(keys):
            if len(gg) < min_n:
                continue
            rec = dict(zip(keys if isinstance(keys, list) else [keys],
                           key if isinstance(key, tuple) else [key]))
            rec.update({
                "스윙": len(gg),
                "헛스윙률": round(gg["is_whiff"].mean() * 100, 2),
                "헛스윙률+": round(gg["is_whiff_p"].mean() * 100, 2),
                "인플레이률": round((gg["pitch_result"] == "타격").mean() * 100, 2),
            })
            rows.append(rec)
        t = pd.DataFrame(rows)
        return t.sort_values("헛스윙률", ascending=False) if len(t) else t

    by_zone = agg(["zone_cell"])
    by_pitch = agg(["pitch_type", "zone_cell"])
    return by_zone, by_pitch


def league_zone_baseline(d, min_n=200):
    """(구종, 존) 조합별 리그 평균 헛스윙률. 타자 약점의 기준선."""
    if "is_swing" not in d.columns:
        d = prepare(d)
    if "zone_cell" not in d.columns:
        d = d.copy()
        d["zone_cell"] = d.apply(zone_cell, axis=1)
    sw = d[(d["is_swing"] == 1) & d["zone_cell"].notna() & (d["pitch_type"] != "")]
    t = sw.groupby(["pitch_type", "zone_cell"]).agg(
        리그스윙=("is_whiff", "size"), 리그헛스윙률=("is_whiff", "mean"), **{"리그헛스윙률+": ("is_whiff_p", "mean")}).reset_index()
    t["리그헛스윙률"] = (t["리그헛스윙률"] * 100).round(2)
    t["리그헛스윙률+"] = (t["리그헛스윙률+"] * 100).round(2)
    return t[t["리그스윙"] >= min_n]


def batter_weakness_table(d, min_swings=300, min_cell=40, baseline=None):
    """타자별 최대 약점. 리그 평균 대비 초과 헛스윙률 기준(약점 칸은 원래 헛스윙으로 고르고, 그 칸의 헛스윙률+ 도 옆에 — 11-16).

    단순 헛스윙률로 정렬하면 '낮은 유인구는 누구나 헛친다'는 상식만 나옵니다.
    리그 평균을 빼야 그 타자 고유의 약점이 드러납니다.
    """
    d = prepare(d) if "is_swing" not in d.columns else d.copy()
    d["zone_cell"] = d.apply(zone_cell, axis=1)
    sw = d[(d["is_swing"] == 1) & d["zone_cell"].notna() & (d["pitch_type"] != "")]

    if baseline is None:
        baseline = league_zone_baseline(sw)
    lg = baseline.set_index(["pitch_type", "zone_cell"])["리그헛스윙률"]
    lgp = baseline.set_index(["pitch_type", "zone_cell"])["리그헛스윙률+"] if "리그헛스윙률+" in baseline.columns else None

    rows = []
    for (name, team), g in sw.groupby(["batter_name", "bat_team"]):
        if len(g) < min_swings:
            continue
        cells = g.groupby(["pitch_type", "zone_cell"]).agg(
            n=("is_whiff", "size"), whiff=("is_whiff", "mean"), whiff_p=("is_whiff_p", "mean"))
        cells = cells[cells["n"] >= min_cell]
        if not len(cells):
            continue
        cells["whiff"] *= 100
        cells["lg"] = lg.reindex(cells.index)
        cells = cells.dropna(subset=["lg"])
        if not len(cells):
            continue
        cells["excess"] = cells["whiff"] - cells["lg"]
        worst = cells["excess"].idxmax()
        r = cells.loc[worst]
        rows.append({
            "타자": name, "팀": team, "스윙": len(g),
            "전체헛스윙률": round(g["is_whiff"].mean() * 100, 2),
            "약점구종": worst[0], "약점존": worst[1],
            "약점헛스윙률": round(r["whiff"], 2),
            "리그평균": round(r["lg"], 2),
            "초과%p": round(r["excess"], 2),
            "표본": int(r["n"]),
            "전체헛스윙률+": round(g["is_whiff_p"].mean() * 100, 2),
            "약점헛스윙률+": round(r["whiff_p"] * 100, 2),
            "리그평균+": round(float(lgp.get(worst, np.nan)), 2) if lgp is not None else np.nan,
        })
    tab = pd.DataFrame(rows)
    return tab.sort_values("초과%p", ascending=False) if len(tab) else tab


# ------------------------------------------------------------ 일괄 실행
def run_all(d, base_dir, min_swings=500, min_cell=40, verbose=True):
    """세 분석을 다 돌리고 CSV로 저장. refresh() 에서 호출."""
    os.makedirs(base_dir, exist_ok=True)
    out = {}

    if verbose:
        print("\n" + "=" * 60 + "\n1) 헛스윙 확률 모델\n" + "=" * 60)
    scored, scores, models = whiff_model(d, verbose)
    out["scored"], out["scores"] = scored, scores

    sp = stuff_plus(scored, min_swings)
    if len(sp):
        sp.to_csv(os.path.join(base_dir, "구위지표_Stuff+.csv"),
                  index=False, encoding="utf-8-sig")
        out["stuff"] = sp
        if verbose:
            print(f"\n  투수 {len(sp)}명  →  구위지표_Stuff+.csv")
            print(sp.head(10).to_string(index=False))

    spt = stuff_by_pitch_type(scored)
    if len(spt):
        spt.to_csv(os.path.join(base_dir, "구위지표_구종별.csv"),
                   index=False, encoding="utf-8-sig")
        out["stuff_pitch"] = spt

    if verbose:
        print("\n" + "=" * 60 + "\n2) 구종 군집화\n" + "=" * 60)
    clustered, prof, mism = cluster_pitches(scored, prepared=True)
    out["clustered"] = clustered
    if len(prof):
        prof.to_csv(os.path.join(base_dir, "구종군집_프로파일.csv"),
                    encoding="utf-8-sig")
        out["cluster_profile"] = prof
        if verbose:
            print(prof.to_string())
        pm = pitcher_mismatch(clustered)
        if len(pm):
            pm.to_csv(os.path.join(base_dir, "구종라벨_불일치.csv"),
                      index=False, encoding="utf-8-sig")
            out["mismatch"] = pm
            if verbose:
                print(f"\n  라벨-궤적 불일치 {len(pm)}건 → 구종라벨_불일치.csv")

    if verbose:
        print("\n" + "=" * 60 + "\n2-2) 직구 세부 분리 (포심/투심)\n" + "=" * 60)
    scored, fb_summ = split_fastballs(scored, prepared=True, verbose=verbose)
    out["scored"] = scored
    if len(fb_summ):
        fb_summ.to_csv(os.path.join(base_dir, "직구_포심투심.csv"),
                       index=False, encoding="utf-8-sig")
        out["fastball_split"] = fb_summ
        if verbose:
            print("\n투수별 (직구 계열 많은 순 10명)")
            print(fb_summ.head(10).to_string(index=False))

    if verbose:
        print("\n" + "=" * 60 + "\n3) 타자 스카우팅\n" + "=" * 60)
    bw = batter_weakness_table(scored, min_cell=min_cell)
    if len(bw):
        bw.to_csv(os.path.join(base_dir, "타자_약점.csv"),
                  index=False, encoding="utf-8-sig")
        out["weakness"] = bw
        if verbose:
            print(f"  타자 {len(bw)}명 → 타자_약점.csv")
            print(bw.head(10).to_string(index=False))

    return out

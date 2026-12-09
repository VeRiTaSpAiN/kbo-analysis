"""
투구 데이터 -> 타순 엔진 매치업 연결
=====================================
투구 CSV(kbo_2026_pitches.csv)의 pa_result 를 엔진과 같은 15개 결과로 집계해
투수별 확률벡터를 만들고, 타자 확률벡터와 결합합니다.

    OUTCOMES = ("K","GO","FO","BB","1Bi","1B","2B","3B","HR","K1B","FOi",
                "HBP","IBB","CI","4B")      # 4B = 4루타(그라운드홈런, 10-12)

FO 는 외야 뜬공, FOi 는 내야 뜬공입니다. 투수 쪽 벡터도 갈라야 타자 벡터와
결합할 때 뜬공이 한쪽으로 쏠리지 않습니다.

결합 두 가지를 나란히 냅니다.

    log5    p ∝ p_타자 · p_투수 / p_리그        (오즈비. 정석)
    linear  p = (1-a)·p_타자 + a·p_투수         (단순 가중평균)

리그 평균을 타자·투수와 같은 출처(투구 CSV)에서 뽑는 것이 핵심입니다.
STATIZ(타자)와 네이버(투수)를 섞으면 분모 정의가 어긋나는데, log5 의
분모를 네이버 쪽으로 두면 '투수가 리그 평균 대비 얼마나 억제하는가'라는
비율만 남아 출처 차이가 상쇄됩니다.

⚠️ 타자 벡터와 같은 '자유 타격 타석' 기준입니다 — 희생번트·희생 시도 번트(주자 있고
   2아웃 전)·고의4구·타격방해 제외, 기습번트는 포함(C1·B2). 그라운드홈런은 4루타(4B)로 따로(10-12).
   희생플라이는 FO 에 포함시킵니다.

⚠️ 1Bi(내야안타) 분리는 pa_result 텍스트에 내야안타 표기가 있을 때만
   가능합니다. 없으면 전부 1B 로 들어가고, INFIELD_HIT_FRAC 로 팀 평균
   비율만큼 떼어낼 수 있습니다.

⚠️ AdvParams(주루)는 건드리지 않습니다. 주루는 타자 능력이지
   상대 투수와 무관합니다. 투수는 rates 만 바꿉니다.
"""

import numpy as np
import pandas as pd

from _3_engine import OUTCOMES, AdvParams, LineupEvaluator

from _1_outcomes import outcome_of as _oc, is_sac_attempt, is_iphr

import _1_namecheck as _nc


def map_outcome(text, sac=None):
    """15개 결과 판정. 규칙은 _1_outcomes.py 에 있습니다(4루타 4B 만 여기서 — is_iphr).

    뜬공은 야수 위치로 FO(외야) / FOi(내야) 로 갈라져 나옵니다.
    사구·고의4구·타격방해도 각자 결과(HBP/IBB/CI)로 나오고, 실책·야수선택
    출루는 타구 종류에 따라 GO / FO / FOi 에 포함됩니다 — `full=True` 가
    그 일을 합니다. _4_offense_lineup 의 타자 확률벡터와 같은 함수·같은 인자를 쓰므로
    두 쪽이 어긋날 수 없습니다. None 이 되는 것은 희생번트(SH)와 분석 제외 타석입니다.

    sac: 번트 시도가 희생 시도(주자 있고 2아웃 전)인가 — is_sac_attempt(). None 이면
         타석 상태를 모르는 것이라 번트 전부를 뺍니다. pa_frame 이 타석 시작 상태로
         계산해 넘기므로 기습번트(주자 없음·2아웃)는 벡터에 남습니다(B2).
    """
    # 4루타(그라운드홈런) — 홈런과 다른 결과 4B(10-12). 판정은 _1_outcomes.is_iphr 하나.
    if is_iphr(text):
        return "4B"
    # model=True: 타격방해·희생 시도 번트·고의4구는 분석에서 제외
    # (A3·A4·B2·B13) — 타자 벡터(rates_from_counts(excl=))와 같은 기준.
    return _oc(text, foi_label="FOi", full=True, model=True, sac=sac)


def _sac_flags(d, pa):
    """타석별 희생 시도 여부. 주자·아웃은 **타석 시작**(첫 투구 행) 값으로 봅니다 —
    마지막 투구 행은 도루·폭투로 바뀐 뒤의 상태일 수 있습니다."""
    need = {"outs", "on_1b", "on_2b", "on_3b", "pa_no", "game_id"}
    if not need <= set(d.columns):
        return [None] * len(pa)
    order = ["game_id", "pa_no"] + (["pitch_no_in_pa"] if "pitch_no_in_pa" in d.columns else [])
    first = (d.sort_values(order).groupby(["game_id", "pa_no"], sort=False)
               [["outs", "on_1b", "on_2b", "on_3b"]].first())
    st = first.reindex(pd.MultiIndex.from_frame(pa[["game_id", "pa_no"]]))
    return [is_sac_attempt(t, a, b, c, o) for t, a, b, c, o in
            zip(pa["pa_result"], st["on_1b"].values, st["on_2b"].values,
                st["on_3b"].values, pd.to_numeric(st["outs"], errors="coerce").fillna(0).values)]


def pa_frame(d, report=True):
    """투구 df -> 타석 df. 타석당 1행, outcome / pitcher_label 부착."""
    pa = d[d["pa_result"].fillna("") != ""].copy()
    pa["outcome"] = [map_outcome(t, s) for t, s in zip(pa["pa_result"], _sac_flags(d, pa))]
    #  신원은 이름이 아니라 코드입니다. pitcher_name 으로 묶으면 팀 구분조차
    #  없어 다른 팀 동명이인까지 합쳐집니다(김도현 KIA/SSG 등).
    pa = _nc.attach(pa, "pitcher")

    if report:
        unmapped = pa[pa["outcome"].isna()]
        keep = len(pa) - len(unmapped)
        print(f"타석 {len(pa):,}개 중 {keep:,}개 매핑 "
              f"({keep/len(pa)*100:.2f}%), 제외/미매핑 {len(unmapped):,}개")
        if len(unmapped):
            head = (unmapped["pa_result"]
                    .str.split(":").str[-1].str.strip().str[:20]
                    .value_counts().head(12))
            print("  제외/미매핑 상위:")
            for k, v in head.items():
                print(f"    {v:>5}  {k}")
    return pa[pa["outcome"].notna()]


def _vec(counts, infield_frac=0.0):
    """카운트 dict -> 확률벡터. 내야안타 표기가 없으면 1B 에서 비율만큼 이관."""
    c = {o: float(counts.get(o, 0)) for o in OUTCOMES}
    if infield_frac > 0 and c["1Bi"] == 0 and c["1B"] > 0:
        move = c["1B"] * infield_frac
        c["1Bi"], c["1B"] = move, c["1B"] - move
    tot = sum(c.values())
    if tot <= 0:
        return None, 0
    return {o: c[o] / tot for o in OUTCOMES}, int(tot)


def league_vector(pa, infield_frac=0.0):
    """리그 전체 타석 분포. log5 의 분모."""
    return _vec(pa["outcome"].value_counts().to_dict(), infield_frac)


def pitcher_vectors(pa, min_pa=50, infield_frac=0.0, by="code+team", codes=None):
    """{투수: (확률벡터, 타석수)}. 실측만 사용, 수축 없음.

    codes: 주면 그 투수 코드만(명단 문턱 — 예: `_1_qualify.codes(_1_qualify.pitchers(p, 1))` 규정이닝 완화).
           이적 투수는 코드가 넘으면 팀마다 다 남습니다. min_pa 는 그대로 함께 적용됩니다(1 이면 끔).

    키는 pitcher_label 입니다 — 동명이인만 코드 뒷자리가 붙습니다
    (왕옌청 / 박준영(2731) / 박준영(6709)).

    by  "code+team"  소속별로 분리 (기본). 이적 투수는 팀마다 따로
        "code"       한 사람 = 하나. 이적 기록을 합침
    """
    if "pitcher_label" not in pa.columns:
        pa = _nc.attach(pa, "pitcher")
    if codes is not None:
        pa = pa[_nc.code_str(pa["pitcher_code"]).isin(set(codes)).values]
    if by == "code":
        groups = ((lab, g) for lab, g in pa.groupby("pitcher_label"))
    else:
        #  이적한 투수만 팀을 덧붙입니다. 한 팀에서만 던졌으면 라벨 그대로.
        multi = pa.groupby("pitcher_label")["field_team"].nunique()
        multi = set(multi[multi > 1].index)
        groups = ((f"{lab}@{tm}" if lab in multi else lab, g)
                  for (lab, tm), g in pa.groupby(["pitcher_label",
                                                  "field_team"]))
    out = {}
    for key, g in groups:
        v, n = _vec(g["outcome"].value_counts().to_dict(), infield_frac)
        if v and n >= min_pa:
            out[key] = (v, n)
    return out


def team_pitching_vector(pa, team, exclude=None, role=None, infield_frac=0.0):
    """팀 투수진 합산 벡터. role='선발'|'구원' 으로 거를 수 있음."""
    if "pitcher_label" not in pa.columns:
        pa = _nc.attach(pa, "pitcher")
    g = pa[pa["field_team"] == team]
    if role and "pitcher_role" in g.columns:
        g = g[g["pitcher_role"] == role]
    if exclude:
        #  라벨과 원래 이름 둘 다 받습니다. 이름을 주면 동명이인이 같이
        #  빠지므로, 동명이인은 라벨로 주세요.
        ex = set(exclude)
        g = g[~(g["pitcher_label"].isin(ex) | g["pitcher_name"].isin(ex))]
    return _vec(g["outcome"].value_counts().to_dict(), infield_frac)


# ------------------------------------------------------------------ 결합
def log5(bat, pit, lg):
    """오즈비 결합. p ∝ p_타자 · p_투수 / p_리그"""
    raw = {}
    for o in OUTCOMES:
        L = lg.get(o, 0)
        raw[o] = 0.0 if L <= 0 else bat.get(o, 0) * pit.get(o, 0) / L
    s = sum(raw.values())
    if s <= 0:
        return dict(bat)
    return {o: raw[o] / s for o in OUTCOMES}


def linear(bat, pit, a=0.5):
    """단순 가중평균. a=0 이면 타자만, a=1 이면 투수만."""
    out = {o: (1 - a) * bat.get(o, 0) + a * pit.get(o, 0) for o in OUTCOMES}
    s = sum(out.values())
    return {o: v / s for o, v in out.items()}


# --------------------------------------------------- 선발 잔류 확률 (이닝별)
def _pick_starts(st, pitcher=None, team=None):
    """starts_table 결과에서 한 투수(또는 한 팀 선발 전체)의 등판만.

    pitcher: 표시이름(동명이인은 코드 뒷자리) · 원래 이름 · '이름@팀'(이적 투수, pits 키).
        표시이름으로 먼저 찾고, 없을 때만 원래 이름으로 찾습니다 — 원래 이름으로 먼저
        찾으면 같은 이름의 두 사람(한화 박준영 둘)이 합쳐집니다.
    """
    if pitcher:
        if "@" in pitcher:
            pitcher, team = pitcher.split("@", 1)
        g = st[st["label"] == pitcher]
        if not len(g):
            g = st[st["name"] == pitcher]
        if team:
            g = g[g["team"] == team]
        return g
    if team:
        return st[st["team"] == team]
    return st


def starts_table(d, innings=9):
    """선발 등판 한 경기 = 한 행 (이닝은 '나왔는가' 가 아니라 실제 몫으로).

    반환 열: game_id team code label name  아웃(잡은 아웃)  타자(상대한 타자)
            bf_1..bf_9   그 이닝에 선발이 상대한 타자
            pa_1..pa_9   그 이닝의 전체 타자(구원 포함) — 0 이면 그 이닝이 없었음
    잡은 아웃 = 선발이 던지는 동안 나온 타자 아웃 + 루상 아웃(포스·태그·도루실패·견제사…).
    타자 출루 판정은 `_3_reach_runs._reach_base`(낫아웃·희생번트 야수선택·희생플라이 실책 포함).
    d 는 투구 단위 전체를 넘기세요(그 경기들의 구원 투구까지 있어야 이닝 전체 타자를 셉니다).
    한 번 만들어 starter_share(starts=) · _2_bullpen.starter_outs(starts=) 에 넘기면 빠릅니다.
    """
    import _3_kbo_offense as _K
    from _3_reach_runs import _reach_base
    if "pitcher_label" not in d.columns:
        d = _nc.attach(d, "pitcher")
    x = d[["game_id", "field_team", "inning", "pa_no", "pitch_no_in_pa", "pitcher_code",
           "pitcher_name", "pitcher_label", "pitcher_role", "pa_result",
           "runner_moves", "runner_events"]].copy()
    x["code"] = _nc.code_str(x["pitcher_code"]).values
    x = x.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    # 경기·수비팀마다 선발 = 선발 역할로 처음 나온 투수
    s0 = (x[x["pitcher_role"] == "선발"].groupby(["game_id", "field_team"], sort=False)
            .first()[["code", "pitcher_label", "pitcher_name"]].reset_index())
    x = x.merge(s0[["game_id", "field_team", "code"]].rename(columns={"code": "_sc"}),
                on=["game_id", "field_team"], how="inner")
    x["_is"] = x["code"] == x["_sc"]
    # 타석 결과 행 — 타자 아웃 / 이닝별 타자
    pa = _K.pa_table(d[d["game_id"].isin(set(s0["game_id"]))].copy(), verbose=False)
    pa = pa[["game_id", "pa_no", "evt", "d3k_reached", "result_core", "pa_result"]]
    pa["_bo"] = [(e != "HR") and not _reach_base(e, k, c, t) for e, k, c, t in
                 zip(pa["evt"], pa["d3k_reached"], pa["result_core"], pa["pa_result"])]
    r = x[x["pa_result"].fillna("") != ""].merge(pa[["game_id", "pa_no", "_bo"]],
                                                on=["game_id", "pa_no"], how="left")
    r["_bo"] = r["_bo"].fillna(False).astype(bool)
    r["inning"] = pd.to_numeric(r["inning"], errors="coerce")
    # 루상 아웃 — 선발이 던진 행의 주자 이동에서
    mv = x[x["_is"] & (x["runner_moves"].notna() | x["runner_events"].notna())]
    ro = pd.Series([sum(1 for _, _, a in _K._both(m, e) if "아웃" in a and "홈인" not in a)
                    for m, e in zip(mv["runner_moves"], mv["runner_events"])], index=mv.index)
    ro = ro.groupby([mv["game_id"], mv["field_team"]]).sum()
    key = ["game_id", "field_team"]
    rs = r[r["_is"]]
    out = s0.rename(columns={"field_team": "team", "pitcher_label": "label",
                             "pitcher_name": "name"}).set_index(["game_id", "team"])
    out["타자"] = rs.groupby(key).size().reindex(out.index).fillna(0).astype(int)
    bo = rs.groupby(key)["_bo"].sum().reindex(out.index).fillna(0)
    out["아웃"] = (bo + ro.reindex(out.index).fillna(0)).astype(int)
    for i in range(1, innings + 1):
        ri = r[r["inning"] == i]
        out[f"pa_{i}"] = ri.groupby(key).size().reindex(out.index).fillna(0).astype(int)
        out[f"bf_{i}"] = ri[ri["_is"]].groupby(key).size().reindex(out.index).fillna(0).astype(int)
    return out.reset_index()


def starter_share(d, pitcher=None, team=None, innings=9, mode="pa", starts=None):
    """이닝별 선발의 몫(0~1)을 실측에서 산출. 반환: 길이 innings 의 배열.

    mode="pa"  (기본) 경기마다 '그 이닝 타자 중 선발이 상대한
               비율' 을 구해, 그 이닝이 있었던 경기들로 평균. 6회 1사에서 내려간 경기는
               6회 타자 중 선발이 상대한 만큼만 선발로 셉니다. 확률을 타석 단위로 섞으니
               이게 맞는 비중입니다.
    mode="appeared"  비교용 — 그 이닝에 나왔으면 1(6회 한 명만 상대해도 6회 전체가 선발).
    pitcher 를 주면 그 투수의 등판으로, team 만 주면 그 팀 선발 전체로.
    starts: starts_table(d) 결과를 넘기면 다시 만들지 않습니다(투수가 많을 때).
    ⚠️ 못 찾으면 오류를 냅니다 — np.ones(완투)로 조용히 9이닝 완투가 되는 것을 막기 위해서입니다.
    """
    if mode == "appeared":
        g = d[d["pitcher_role"] == "선발"] if "pitcher_role" in d.columns else d
        if pitcher:
            if "pitcher_label" not in g.columns:
                g = _nc.attach(g, "pitcher")
            g = g[(g["pitcher_label"] == pitcher) | (g["pitcher_name"] == pitcher)]
        elif team:
            g = g[g["field_team"] == team]
        if not len(g):
            raise ValueError(f"starter_share: 선발 기록 없음 — {pitcher or team}")
        g = g[g["pitch_result"].notna() | g["pa_result"].notna()] if "pitch_result" in g.columns else g   # 경기 끝 머리글 줄 빼고(10-09)
        last = g.groupby("game_id")["inning"].max()
        n = len(last)
        return np.array([(last >= i).sum() / n for i in range(1, innings + 1)])

    st = starts if starts is not None else starts_table(d, innings=innings)
    g = _pick_starts(st, pitcher, team)
    if not len(g):
        raise ValueError(f"starter_share: 선발 기록 없음 — {pitcher or team}")
    out = []
    for i in range(1, innings + 1):
        pa_i, bf_i = g[f"pa_{i}"].to_numpy(float), g[f"bf_{i}"].to_numpy(float)
        ok = pa_i > 0
        out.append(float((bf_i[ok] / pa_i[ok]).mean()) if ok.any() else 0.0)
    return np.array(out)


# ------------------------------------------------ 이닝별 매치업 평가기
class MatchupEvaluator:
    """이닝마다 상대 투수가 바뀌는 라인업 평가기.

    LineupEvaluator 와 같은 인터페이스(rotations/expected_runs/runs_by_inning)를
    노출하므로 engine.evaluate_all 에 그대로 넣을 수 있습니다.

    per_inning_rates: 길이 innings 의 리스트. 각 원소는 선수 9명(또는 전체)의
        확률벡터 리스트. 같은 객체를 여러 이닝이 공유하면 테이블을 재사용합니다.
    """

    def __init__(self, per_inning_rates, params=AdvParams(), max_pa=18):
        self.innings = len(per_inning_rates)
        # 동일한 rates 세트는 한 번만 평가기로 만듦 (전수탐색 속도)
        self._evs, self._map = [], []
        seen = {}
        for r in per_inning_rates:
            key = id(r)
            if key not in seen:
                seen[key] = len(self._evs)
                self._evs.append(LineupEvaluator(r, params=params,
                                                 max_pa=max_pa, innings=1))
            self._map.append(seen[key])

    def _tables(self, lineup):
        return [ev._inning_tables(lineup) for ev in self._evs]

    def expected_runs(self, lineup, innings=None):
        tb = self._tables(lineup)
        p = np.zeros(9); p[0] = 1.0
        total = 0.0
        for i in range(self.innings if innings is None else innings):
            er, nxt = tb[self._map[i]]
            total += p @ er
            p = p @ nxt
        return float(total)

    def runs_by_inning(self, lineup):
        tb = self._tables(lineup)
        p = np.zeros(9); p[0] = 1.0
        out = np.zeros(self.innings)
        for i in range(self.innings):
            er, nxt = tb[self._map[i]]
            out[i] = p @ er
            p = p @ nxt
        return out

    def rotations(self, lineup, innings=None):
        """회전 9개를 한 번에. engine.evaluate_all 이 이 메서드만 씁니다."""
        tb = self._tables(lineup)
        P = np.eye(9)
        total = np.zeros(9)
        for i in range(self.innings if innings is None else innings):
            er, nxt = tb[self._map[i]]
            total += P @ er
            P = P @ nxt
        lus = [tuple(lineup[(s + r) % 9] for s in range(9)) for r in range(9)]
        return lus, total


# ------------------------------------------------------------ 조립 헬퍼
def build_game_rates(batter_rates, starter_vec, bullpen_vec, lg,
                     share, method="log5", alpha=0.5, hard_switch=None):
    """이닝별 매치업 확률벡터 리스트를 만듦.

    share: 이닝별 선발 잔류 확률 (starter_share 결과)
    hard_switch: 정수 k 를 주면 k 이닝까지 선발, 이후 불펜으로 딱 자름.
        이러면 rates 세트가 2개뿐이라 전수탐색이 훨씬 빠릅니다.
    """
    combine = log5 if method == "log5" else (lambda b, p, l: linear(b, p, alpha))

    def mix(w):
        """선발 w, 불펜 (1-w) 로 섞은 투수 벡터."""
        if w >= 0.999:
            return starter_vec
        if w <= 0.001:
            return bullpen_vec
        v = {o: w * starter_vec.get(o, 0) + (1 - w) * bullpen_vec.get(o, 0)
             for o in OUTCOMES}
        s = sum(v.values())
        return {o: x / s for o, x in v.items()}

    if hard_switch:
        rs = [combine(b, starter_vec, lg) for b in batter_rates]
        rb = [combine(b, bullpen_vec, lg) for b in batter_rates]
        return [rs if i < hard_switch else rb for i in range(len(share))]

    out, cache = [], {}
    for w in share:
        key = round(float(w), 3)
        if key not in cache:
            pv = mix(key)
            cache[key] = [combine(b, pv, lg) for b in batter_rates]
        out.append(cache[key])
    return out


def summarize(names, batter_rates, pitcher_vec, lg, method="log5", alpha=0.5):
    """결합 전후 타자 지표를 표로. 어떻게 눌렸는지 확인용."""
    combine = log5 if method == "log5" else (lambda b, p, l: linear(b, p, alpha))
    rows = []
    for n, b in zip(names, batter_rates):
        m = combine(b, pitcher_vec, lg)
        def line(r):
            ob = r["BB"] + r["1Bi"] + r["1B"] + r["2B"] + r["3B"] + r["HR"]
            sl = ((r["1Bi"] + r["1B"]) + 2*r["2B"] + 3*r["3B"] + 4*r["HR"]) / \
                 max(1 - r["BB"], 1e-9)
            return ob, sl
        ob0, sl0 = line(b)
        ob1, sl1 = line(m)
        rows.append({"name": n,
                     "OBP_원본": round(ob0, 3), "OBP_매치업": round(ob1, 3),
                     "SLG_원본": round(sl0, 3), "SLG_매치업": round(sl1, 3),
                     "K%_원본": round(b["K"] * 100, 2),
                     "K%_매치업": round(m["K"] * 100, 2)})
    return pd.DataFrame(rows)

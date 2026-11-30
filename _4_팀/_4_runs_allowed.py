"""
4번 16부 · 실점 줄이기 (11-25 사용자 「분석은 타격보다 투수 — 득점을 늘려라보다 실점을 줄여라」)
==========================================================================================
선발 · 불펜 중 누가 문제인지 → 몇 회에 많이 줬는지 · 그때 누가 던졌는지 → 주자 있을 때 누구를 올렸는지(불 끄기) →
7 ~ 9회 접전에 누구를 썼는지 → 선발 5회 → 좌우(타자 손)마다 → 다음 해로 이어지는지 → 상황마다 기용 추천.

자료 두 가지(섞지 않음)
- 선발 · 구원 표(①) · 투수 줄 = **공식 실점** — KBO 게임센터 리뷰(`공식페이지/전경기/`, `_1_official.read_page`)의 투수 기록.
  책임 투수 기준(승계 주자 실점은 내보낸 투수 몫). 선발 = 그 팀 투수 기록 첫 줄.
- 이닝 · 상황 · 좌우 표(② ~ ⑥) = 타석표(3번 `타석표`)의 **그 투수가 던질 때 들어온 점수**(승계 주자 실점 포함, 실책 실점 포함).
  아웃 = 그 타석에서 난 아웃(`outs_made`) — 타석 사이 견제사 · 도루 실패 아웃은 안 셈(9이닝당 값이 공식보다 조금 높게 나옴).
- 피안타율 · 삼진 · 볼넷은 **기록 규칙 그대로**(11-25 사용자 「희생플라이를 타수에 넣었냐」 — 처음 판이 타석표 결과 칸으로 세어 희생플라이를
  타수에 넣었음): 공식 타석 분류 `_3_kbo_offense.pa_table` 의 `evt` · `is_ab` · `is_hit`(규칙 9.02 — 볼넷 · 고의4구 · 몸 맞는 공 · 희생번트 ·
  희생플라이 · 타격방해는 타수 아님, 그라운드홈런은 홈런, 낫아웃 · 쓰리번트는 삼진)를 타석마다 붙여 씀. 엔진 결과 칸(oc)은 안 씀.
  KBO 리뷰 투수 기록의 타수 · 피안타 · 삼진 합과 맞춰 봄(`check_record`).

이어짐 시험(⑦, 11-25 클라우드 2022 ~ 26 10개 구단): 상황별 실점(불 끄기 · 접전 · 선발 5회)은 다음 해 상관이 0 근처,
삼진 − 볼넷 % 는 0.4 ~ 0.6 · 작년 삼진 − 볼넷 % 가 다음 해 불 끄기 · 선발 5회 실점을 그 실점 자체보다 잘 맞힘 →
기용 추천(⑧)은 실점이 아니라 **삼진 − 볼넷 %** 로 줄 세우고, 좌우는 그 손 타자 상대 값으로. 실점 결과는 참고 칸.

엔진(3 · 5 · 6 · 7 · 8번) 저장 열쇠에 들어가지 않음 — 이 파일을 고쳐도 다른 노트북은 다시 계산하지 않습니다(4번 16부만).
"""
import glob
import hashlib
import os
import re

import numpy as np
import pandas as pd

import _1_official as OF
import _4_season_pit as SP          # 투수 집단(국내 · 외국인 · 아시아쿼터) — 엔진과 같은 판정(`pitcher_group`)

WALK_EVT = ("BB", "HBP")            # 공식 분류(evt) — 볼넷(고의4구 포함) · 몸 맞는 공. 삼진 − 볼넷 % 의 볼넷에서는 고의4구를 뺌(벤치 판단)
REC_COLS = ["game_id", "pa_no", "evt", "is_ab", "is_hit", "result_core"]
MIN_INH = 15                        # 불 끄기 — 그 시즌 물려받은 주자가 이 수 이상인 투수만(이어짐 시험과 같은 기준)
MIN_PA_SIT = 40                     # 접전 7 ~ 9회 · 선발 5회 — 그 상황 타석이 이 수 이상
MIN_PA_KB = 60                      # 기용 추천 — 그 시즌 구원(또는 선발) 타석이 이 수 이상
MIN_PA_HAND = 25                    # 좌우 — 그 손 타자 상대 타석이 이 수 이상이어야 좌우 순위에 넣음(적으면 표에는 두고 순위는 '표본 적음')
MIN_PA_CORR = 100                   # 이어짐 시험 — 전체 실점 · 삼진 − 볼넷 % 는 그 시즌 타석이 이 수 이상
HAND = {"L": "좌타자", "R": "우타자"}
# 리뷰 페이지의 팀 코드(`_1_official._team_code`) → 타석표의 팀 이름(field_team 과 같게)
CODE2TEAM = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "키움"}


# ============================================================ 공식 투수 기록(리뷰)
def pages_fp(page_dir):
    """리뷰 페이지 폴더 지문 — 파일 이름 · 내용 md5(크기 + 수정 시각이 아니라 내용, 11-24 사용자)."""
    h = hashlib.md5()
    for f in sorted(glob.glob(os.path.join(page_dir, "*.txt"))):
        h.update(os.path.basename(f).encode("utf-8"))
        with open(f, "rb") as fh:
            h.update(hashlib.md5(fh.read()).digest())
    return h.hexdigest()[:12]


def official_lines(page_dir, pa, seasons):
    """정규시즌 경기의 공식 투수 줄 — 한 줄 = 투수 × 경기. 정규시즌 판정 = 타석표에 같은 날 · 같은 원정 · 홈 경기가 있는 페이지
    (포스트시즌 · 5위 결정전은 날짜가 달라 빠짐). 더블헤더 `_1` · `_2` 는 둘 다 넣음."""
    reg = pa[pa.season.astype(str).isin(set(seasons))]
    keys = set(zip(reg.game_date.astype(str).str.replace("-", ""), reg.away_team.astype(str), reg.home_team.astype(str)))
    rows, bad = [], []
    for f in sorted(glob.glob(os.path.join(page_dir, "*.txt"))):
        m = re.match(r"(\d{8})_([^_]+)_([^_.]+)(?:_\d)?\.txt$", os.path.basename(f))
        if not m or (m.group(1), m.group(2), m.group(3)) not in keys:
            continue
        try:
            pg = OF.read_page(f)
        except Exception as e:                       # 읽지 못한 페이지는 목록만(조용히 빼지 않음)
            bad.append((os.path.basename(f), str(e)[:80]))
            continue
        for side, team in zip(("away", "home"), pg["teams"]):
            for i, r in enumerate(pg["pit"][side]):
                rows.append({"file": os.path.basename(f), "date": m.group(1), "season": m.group(1)[:4], "team": CODE2TEAM.get(team, team),
                             "name": r["name"], "role": "선발" if i == 0 else "구원", "outs": r["outs"], "bf": r["bf"],
                             "ab": r["ab"], "hit": r["hit"], "so": r["so"], "bbhbp": r["bbhbp"], "run": r["run"], "er": r["er"]})
    return pd.DataFrame(rows), bad


def role_table(off):
    """① 팀 × 시즌 — 선발 · 구원 이닝 · 9이닝당 실점 · 평균자책점 · 선발 평균 이닝 · 리그 안 순위."""
    g = off.groupby(["season", "team", "role"])[["outs", "run", "er"]].sum()
    g["이닝"] = g.outs / 3
    g["실점/9"] = g.run * 27 / g.outs
    g["ERA"] = g.er * 27 / g.outs
    t = g[["이닝", "run", "실점/9", "ERA"]].unstack("role")
    t.columns = [f"{b} {'실점' if a == 'run' else a}" for a, b in t.columns]
    st = off[off.role == "선발"].groupby(["season", "team"]).agg(n=("file", "size"), o=("outs", "sum"))
    t["선발 평균 이닝"] = st.o / st.n / 3
    for c in ("선발 실점/9", "구원 실점/9"):
        t[c + " 순위(적은 순)"] = t.groupby(level="season")[c].rank(method="min").astype(int)
    t["선발 평균 이닝 순위(긴 순)"] = t.groupby(level="season")["선발 평균 이닝"].rank(ascending=False, method="min").astype(int)
    t["구원 이닝 순위(많은 순)"] = t.groupby(level="season")["구원 이닝"].rank(ascending=False, method="min").astype(int)
    return t


def league_role(off):
    g = off.groupby(["season", "role"])[["outs", "run", "er"]].sum()
    g["실점/9"] = g.run * 27 / g.outs
    g["ERA"] = g.er * 27 / g.outs
    return g


def pitcher_lines(off, team, season):
    """그 팀 · 그 시즌 투수마다(선발 · 구원 따로) — 공식 실점 · 이닝 · 9이닝당 · 리그 대비 실점(리그 그 역할 9이닝당 실점으로 같은 이닝을 던졌다면)."""
    lg = league_role(off).loc[season]
    x = off[(off.team == team) & (off.season == season)]
    out = []
    for role in ("선발", "구원"):
        p = x[x.role == role].groupby("name").agg(경기=("file", "size"), outs=("outs", "sum"), 실점=("run", "sum"), 자책=("er", "sum"))
        if not len(p):
            continue
        p["이닝"] = p.outs / 3
        p["실점/9"] = p.실점 * 27 / p.outs.where(p.outs > 0)
        p["ERA"] = p.자책 * 27 / p.outs.where(p.outs > 0)
        p["리그 대비 실점(+ 가 더 줌)"] = p.실점 - p.outs / 27 * lg.loc[role, "실점/9"]
        if role == "선발":
            p["평균 이닝"] = p.outs / p.경기 / 3
        p.insert(0, "역할", role)
        out.append(p.drop(columns="outs").sort_values("리그 대비 실점(+ 가 더 줌)", ascending=False))
    return pd.concat(out)


# ============================================================ 타석표 재료
def record_table(raw):
    """공식 타석 분류 — `_3_kbo_offense.pa_table`(1번 · 9번과 같은 규칙)의 타석마다 evt · 타수 여부 · 안타 여부. 노트북이 통합 CSV 로 한 번 만들어 저장."""
    import _3_kbo_offense as K
    t = K.pa_table(raw, verbose=False)
    t = t[REC_COLS].copy()
    t["pa_no"] = t.pa_no.astype(float)
    return t


def prep(pa, seasons, rec):
    """타석표에 실점 · 아웃 · 수비 팀 리드(타석 전) · 등판 묶음(같은 경기 같은 투수가 이어 던진 타석) · 그 등판의 첫 반이닝 · 주자 수 ·
    공식 타석 분류(rec — 타수 · 안타 · 삼진 · 볼넷)를 붙임. 공식 분류가 없는 타석(타석표에만 있는 줄)은 타수 · 안타 · 삼진 · 볼넷 모두 0."""
    x = pa[pa.season.astype(str).isin(set(seasons))].sort_values(["game_id", "pa_no"]).reset_index(drop=True).copy()
    x["pa_no"] = x.pa_no.astype(float)
    x = x.merge(rec, on=["game_id", "pa_no"], how="left", validate="one_to_one")
    x["season"] = x.season.astype(str)
    x["r"] = pd.to_numeric(x.runs, errors="coerce").fillna(0)
    x["o"] = pd.to_numeric(x.outs_made, errors="coerce").fillna(0)
    hb = x.is_home_bat.astype(bool)
    x["_h"] = np.where(hb, x.r, 0.0)
    x["_a"] = np.where(hb, 0.0, x.r)
    g = x.groupby("game_id")
    H, A = g._h.cumsum() - x._h, g._a.cumsum() - x._a
    x["lead"] = np.where(hb, A - H, H - A).astype(int)
    x["inn"] = x.inning.astype(int)
    x["rel"] = ~x.pitcher_role.eq("선발")
    x["역할"] = np.where(x.rel, "구원", "선발")
    x["first"] = x.pitcher_code.ne(x.groupby(["game_id", "field_team"]).pitcher_code.shift())
    x["stint"] = x["first"].cumsum()
    x["on"] = (x.s0 % 8).astype(int).map(lambda b: bin(b).count("1"))
    x["half_id"] = x.game_id.astype(str) + "_" + x.inning.astype(str) + x.half.astype(str)
    x["ab"] = x.is_ab.fillna(0).astype(int).astype(bool)
    x["hit"] = x.is_hit.fillna(0).astype(int).astype(bool)
    x["K"] = x.evt.eq("SO")
    x["BBx"] = x.evt.isin(WALK_EVT) & ~x.oc.eq("IBB")
    # 11-25 사용자 — '쓰리번트 실패'(쓰리번트 삼진 · 쓰리번트 파울 플라이 포구) 표시만. 기록 · 삼진 − 볼넷 % 에는 지금처럼 들어감(뺄지는 사용자가 나중에 정함)
    x["쓰리번트실패"] = x.result_core.fillna("").astype(str).str.contains("쓰리번트") if "result_core" in x.columns else False
    return x.drop(columns=["_h", "_a"])


def stints(x):
    """등판 한 번 = 한 줄 — 첫 타석의 주자 수(물려받은 주자) · 리드 · 이닝, 그 첫 반이닝 안에 들어온 점수."""
    s = x.groupby("stint").agg(game_id=("game_id", "first"), season=("season", "first"), team=("field_team", "first"),
                               pit=("pitcher_code", "first"), name=("pitcher_name", "first"), rel=("rel", "first"),
                               inn=("inn", "first"), on0=("on", "first"), lead0=("lead", "first"), half0=("half_id", "first"))
    same = x.half_id.to_numpy() == s.half0.reindex(x.stint).to_numpy()
    s["그 이닝 실점"] = x[same].groupby("stint").r.sum().reindex(s.index).fillna(0)
    return s


def _rate(g, base=None):
    g = g.copy()
    g["실점/9"] = g.실점 * 27 / g.아웃.where(g.아웃 > 0)
    if base is not None:
        g["리그 대비 실점(+ 가 더 줌)"] = g.실점 - g.아웃 * base
    return g


def inning_table(x, team, season):
    """② 회마다 실점 — 그 팀 vs 10개 구단 평균 · 순위(많이 준 순) · 그 팀 선발 / 구원 몫. 10 = 연장."""
    y = x[x.season == season].assign(회=lambda d: np.minimum(d.inn, 10))
    t = y.groupby(["field_team", "회"]).r.sum().unstack(fill_value=0)
    me = y[y.field_team == team].groupby(["역할", "회"]).r.sum().unstack(fill_value=0).reindex(columns=t.columns, fill_value=0)
    out = pd.DataFrame({team: t.loc[team], "10개 구단 평균": t.mean(), "차(+ 가 더 줌)": t.loc[team] - t.mean(),
                        "순위(많이 준 순)": t.rank(ascending=False, method="min").loc[team].astype(int)}).T
    out.loc[f"{team} 선발 몫"] = me.loc["선발"] if "선발" in me.index else 0
    out.loc[f"{team} 구원 몫"] = me.loc["구원"] if "구원" in me.index else 0
    out.columns = [f"{c}회" if c < 10 else "연장" for c in out.columns]
    return out


def inning_pitchers(x, team, season, innings, top=6):
    """그 회(들)에 그 팀에서 실점이 많았던 투수 — 리그 같은 회 9이닝당 실점 대비."""
    y = x[(x.season == season) & x.inn.isin(innings)]
    base = y.r.sum() / max(y.o.sum(), 1)
    g = y[y.field_team == team].groupby(["pitcher_code", "pitcher_name", "역할"]).agg(타석=("r", "size"), 실점=("r", "sum"), 아웃=("o", "sum"))
    g = _rate(g, base).reset_index(level="pitcher_code", drop=True)
    return g.sort_values("리그 대비 실점(+ 가 더 줌)", ascending=False).head(top), base * 27


def fireman(S, team, season):
    """③ 불 끄기 — 구원이 주자를 두고 올라온 등판: 횟수 · 물려받은 주자 · 그 이닝 실점 · 주자당. 10개 구단 비교도."""
    m = S[S.rel & (S.on0 > 0) & (S.season == season)]
    lg = m.groupby("team").agg(등판=("on0", "size"), 물려받은주자=("on0", "sum"), 그이닝실점=("그 이닝 실점", "sum"))
    lg["주자당 실점"] = lg.그이닝실점 / lg.물려받은주자
    lg["순위(적은 순)"] = lg["주자당 실점"].rank(method="min").astype(int)
    me = m[m.team == team].groupby(["pit", "name"]).agg(등판=("on0", "size"), 물려받은주자=("on0", "sum"), 그이닝실점=("그 이닝 실점", "sum"))
    me["주자당 실점"] = me.그이닝실점 / me.물려받은주자
    return me.reset_index(level="pit", drop=True).sort_values("등판", ascending=False), lg.sort_values("주자당 실점")


def close_late(x, team, season, lo=-1, hi=3):
    """④ 7 ~ 9회 접전(수비 팀 기준 lo ~ hi 점, 타석 전) 구원 — 누구를 썼나 · 9이닝당 실점 · 리그 같은 상황 대비."""
    y = x[(x.season == season) & x.rel & x.inn.between(7, 9) & x.lead.between(lo, hi)]
    base = y.r.sum() / max(y.o.sum(), 1)
    g = y[y.field_team == team].groupby(["pitcher_code", "pitcher_name"]).agg(타석=("r", "size"), 실점=("r", "sum"), 아웃=("o", "sum"))
    return _rate(g, base).reset_index(level="pitcher_code", drop=True).sort_values("타석", ascending=False), base * 27


def starter_inning(x, team, season, inning=5):
    """⑤ 선발의 그 회(기본 5회) — 선발마다 타석 · 실점 · 9이닝당 · 리그 선발 같은 회 대비."""
    y = x[(x.season == season) & ~x.rel & (x.inn == inning)]
    base = y.r.sum() / max(y.o.sum(), 1)
    g = y[y.field_team == team].groupby(["pitcher_code", "pitcher_name"]).agg(타석=("r", "size"), 실점=("r", "sum"), 아웃=("o", "sum"))
    return _rate(g, base).reset_index(level="pitcher_code", drop=True).sort_values("실점", ascending=False), base * 27


def _line(y):
    n = len(y)
    ab = int(y.ab.sum())
    return pd.Series({"타석": n, "피안타율": y.hit.sum() / ab if ab else np.nan, "삼진%": 100 * y.K.mean() if n else np.nan,
                      "볼넷%": 100 * y.BBx.mean() if n else np.nan, "삼진 − 볼넷 %": 100 * (y.K.mean() - y.BBx.mean()) if n else np.nan})


def platoon(x, team, season, rel=True, min_pa=MIN_PA_KB):
    """⑥ 좌우 — 그 팀 투수(구원 rel=True / 선발 False)마다 전체 · 좌타자 상대 · 우타자 상대 타석 · 피안타율 · 삼진% · 볼넷% · 삼진 − 볼넷 %.
    타자 손 = 타석표 `bhand`(스위치는 투수 반대 손). 투수 던지는 손은 `throws`. 피안타율 = 공식 안타 ÷ 공식 타수(희생플라이 · 희생번트 빠짐)."""
    y = x[(x.season == season) & (x.field_team == team) & (x.rel == rel)]
    rows = []
    for (code, name), z in y.groupby(["pitcher_code", "pitcher_name"]):
        if len(z) < min_pa:
            continue
        r = {"투수": name, "손": z.throws.mode().iloc[0] if len(z.throws.mode()) else ""}
        for k, v in _line(z).items():
            r[f"전체 {k}"] = v
        for h in ("L", "R"):
            for k, v in _line(z[z.bhand == h]).items():
                r[f"{HAND[h]} {k}"] = v
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        t["좌우 차(삼진 − 볼넷 %, 좌 − 우)"] = t["좌타자 삼진 − 볼넷 %"] - t["우타자 삼진 − 볼넷 %"]
        t = t.sort_values("전체 삼진 − 볼넷 %", ascending=False).reset_index(drop=True)
    return t


def league_kbb(x, season):
    """리그 그 시즌 — 역할 × 타자 손 삼진 − 볼넷 % · 피안타율(비교 기준)."""
    y = x[x.season == season]
    out = {}
    for rel, nm in ((False, "선발"), (True, "구원")):
        z = y[y.rel == rel]
        out[(nm, "전체")] = _line(z)
        for h in ("L", "R"):
            out[(nm, HAND[h])] = _line(z[z.bhand == h])
        for t in ("L", "R"):                       # 투수 손 × 타자 손 — 리그 전체의 같은 손 · 다른 손 차이(개인 좌우 차보다 이 차이가 해마다 안정)
            for h in ("L", "R"):
                out[(nm, f"{'좌투' if t == 'L' else '우투'} vs {HAND[h]}")] = _line(z[(z.throws == t) & (z.bhand == h)])
    return pd.DataFrame(out).T


# ============================================================ ⑥-2 삼진 − 볼넷 % 기준점(11-25 사용자 「리그평균 · 팀평균 · 아시아쿼터 평균처럼 적합한 기준」)
QUANTS = (("하위 25%", 0.25), ("중앙", 0.5), ("상위 25%", 0.75), ("상위 10%", 0.9))
MIN_PA_DIST = {"선발": 300, "구원": 100}     # 개인 분포에 넣는 그 시즌 그 역할 타석
MIN_PA_GROUP = 1000                          # 집단 기준점 — 그 집단 · 그 역할 타석이 이 수 미만이면 기준으로 안 씀(2026 외국인 구원은 229타석 · 몇 명뿐)


def _kbb(y):
    n = len(y)
    return pd.Series({"타석": n, "삼진%": 100 * y.K.mean() if n else np.nan, "볼넷%": 100 * y.BBx.mean() if n else np.nan,
                      "삼진 − 볼넷 %": 100 * (y.K.mean() - y.BBx.mean()) if n else np.nan})


def baselines(x, season):
    """그 시즌 삼진 − 볼넷 % 기준점 — 역할(선발 · 구원)마다 따로(두 역할의 기준이 4%p 안팎 다름).
    반환 dict: '리그'(역할 × 전체) · '팀'(10개 구단 × 역할 + 순위) · '집단'(국내 · 외국인 · 아시아쿼터 × 역할) · '투수 손'(좌투 · 우투 × 역할) ·
    '개인 분포'(역할마다 그 역할 MIN_PA_DIST 타석 이상 투수의 분위). 아시아쿼터는 2026 이 첫해."""
    y = x[x.season == season].copy()
    y["집단"] = [SP.pitcher_group(n, season) for n in y.pitcher_name]
    lg = pd.DataFrame({r: _kbb(y[y.역할 == r]) for r in ("선발", "구원")}).T
    lg.loc["전체"] = _kbb(y)
    tm = y.groupby(["field_team", "역할"]).apply(_kbb)["삼진 − 볼넷 %"].unstack()
    tm["전체"] = y.groupby("field_team").apply(_kbb)["삼진 − 볼넷 %"]
    for c in ("선발", "구원", "전체"):
        tm[f"{c} 순위"] = tm[c].rank(ascending=False, method="min").astype(int)
    gp = y.groupby(["집단", "역할"]).apply(_kbb)
    gp["기준으로 씀"] = np.where(gp.타석 >= MIN_PA_GROUP, "예", f"아니오({MIN_PA_GROUP}타석 미만)")
    hd = y.groupby([np.where(y.throws.eq("L"), "좌투", "우투"), "역할"]).apply(_kbb)
    hd.index.names = ["투수 손", "역할"]
    rows = []
    for r in ("선발", "구원"):
        p = y[y.역할 == r].groupby("pitcher_code").apply(_kbb)
        p = p[p.타석 >= MIN_PA_DIST[r]]["삼진 − 볼넷 %"]
        rows.append({"역할": r, "투수 수": len(p), "기준 타석": MIN_PA_DIST[r], **{k: p.quantile(q) for k, q in QUANTS}})
    return {"리그": lg, "팀": tm.sort_values("구원", ascending=False), "집단": gp, "투수 손": hd,
            "개인 분포": pd.DataFrame(rows).set_index("역할"), "_집단 이름": dict(zip(y.pitcher_name, y.집단))}


def place(v, dist_row):
    """개인 분포에서 그 값이 어디쯤인가 — '상위 10% 안' · '상위 25% 안' · '중앙 위' · '중앙 아래' · '하위 25%'."""
    if v != v:
        return ""
    if v >= dist_row["상위 10%"]:
        return "상위 10% 안"
    if v >= dist_row["상위 25%"]:
        return "상위 25% 안"
    if v >= dist_row["중앙"]:
        return "중앙 위"
    if v >= dist_row["하위 25%"]:
        return "중앙 아래"
    return "하위 25%"


# ============================================================ ⑦ 이어짐 시험
def _pairs(t, val, n_col, min_n):
    t = t[t[n_col] >= min_n].reset_index()
    t["next"] = (t.season.astype(int) + 1).astype(str)
    j = t.merge(t, left_on=["pit", "next"], right_on=["pit", "season"], suffixes=("", "_다음"))
    if len(j) < 5:
        return len(j), np.nan, np.nan
    r = float(np.corrcoef(j[val], j[val + "_다음"])[0, 1])
    return len(j), r, (1 - r * r) / np.sqrt(len(j) - 2)


def persistence(x, S):
    """같은 투수의 이어진 두 시즌 짝(10개 구단 · 가진 시즌 전부) — 올해 값과 다음 해 값의 상관(± 근사 표준오차 (1 − r²) ÷ √(n − 2)).
    0 에 가까우면 그해 결과일 뿐(운), 높으면 그 투수의 성질. 기용 추천을 무엇으로 할지 정하는 근거."""
    rows = []
    def add(nm, t, val, n_col, min_n, unit):
        n, r, se = _pairs(t, val, n_col, min_n)
        rows.append({"지표": nm, "최소 표본": f"{min_n}{unit}", "짝 수": n, "다음 해 상관": r, "± 표준오차": se})
    fm = S[S.rel & (S.on0 > 0)].groupby(["pit", "season"]).agg(n=("on0", "sum"), y=("그 이닝 실점", "sum"))
    fm["v"] = fm.y / fm.n
    add("불 끄기 — 물려받은 주자당 그 이닝 실점", fm, "v", "n", MIN_INH, " 주자")
    xs = x.rename(columns={"pitcher_code": "pit"})
    def sit(m):
        g = xs[m].groupby(["pit", "season"]).agg(n=("r", "size"), y=("r", "sum"), o=("o", "sum"))
        g["v"] = g.y * 27 / g.o.clip(lower=1)
        return g
    add("접전 7 ~ 9회 9이닝당 실점(구원)", sit(xs.rel & xs.inn.between(7, 9) & xs.lead.between(-1, 3)), "v", "n", MIN_PA_SIT, " 타석")
    add("선발 5회 9이닝당 실점", sit(~xs.rel & (xs.inn == 5)), "v", "n", MIN_PA_SIT, " 타석")
    for rel, nm in ((True, "구원"), (False, "선발")):
        add(f"{nm} 전체 9이닝당 실점", sit(xs.rel == rel), "v", "n", MIN_PA_CORR, " 타석")
    for rel, nm in ((True, "구원"), (False, "선발")):
        for h in (None, "L", "R"):
            m = (xs.rel == rel) if h is None else ((xs.rel == rel) & (xs.bhand == h))
            g = xs[m].groupby(["pit", "season"]).agg(n=("r", "size"), k=("K", "sum"), b=("BBx", "sum"), ab=("ab", "sum"), hh=("hit", "sum"))
            g["v"] = (g.k - g.b) / g.n
            g["avg"] = g.hh / g.ab.where(g.ab > 0)
            mn = MIN_PA_CORR if h is None else MIN_PA_CORR // 2
            tag = "" if h is None else f" — {HAND[h]} 상대"
            add(f"{nm} 삼진 − 볼넷 %{tag}", g, "v", "n", mn, " 타석")
            if h is not None:
                add(f"{nm} 피안타율{tag}", g, "avg", "n", mn, " 타석")
        # 좌우 차 자체가 이어지나(그 투수만의 좌우 성질인지)
        g = xs[xs.rel == rel].groupby(["pit", "season", "bhand"]).agg(n=("r", "size"), k=("K", "sum"), b=("BBx", "sum")).unstack("bhand")
        g = g.dropna()
        d = pd.DataFrame({"n": g[("n", "L")].combine(g[("n", "R")], min), "v": (g[("k", "L")] - g[("b", "L")]) / g[("n", "L")]
                          - (g[("k", "R")] - g[("b", "R")]) / g[("n", "R")]})
        add(f"{nm} 좌우 차(삼진 − 볼넷 %, 좌 − 우)", d, "v", "n", MIN_PA_CORR // 2, " 타석(적은 쪽 손)")
    # 작년 삼진 − 볼넷 % 로 다음 해 상황 실점 맞히기
    for rel, nm, tgt_nm, tgt in ((True, "구원", "불 끄기 주자당 실점", fm),
                                 (True, "구원", "접전 7 ~ 9회 9이닝당 실점", sit(xs.rel & xs.inn.between(7, 9) & xs.lead.between(-1, 3))),
                                 (False, "선발", "선발 5회 9이닝당 실점", sit(~xs.rel & (xs.inn == 5)))):
        kb = xs[xs.rel == rel].groupby(["pit", "season"]).agg(n=("r", "size"), k=("K", "sum"), b=("BBx", "sum"))
        kb = kb[kb.n >= MIN_PA_CORR]
        kb["kb"] = (kb.k - kb.b) / kb.n
        kb = kb.reset_index()
        kb["next"] = (kb.season.astype(int) + 1).astype(str)
        mn = MIN_INH if tgt is fm else MIN_PA_SIT
        tt = tgt[tgt.n >= mn].reset_index()
        j = kb.merge(tt, left_on=["pit", "next"], right_on=["pit", "season"])
        r = float(np.corrcoef(j.kb, j.v)[0, 1]) if len(j) >= 5 else np.nan
        rows.append({"지표": f"작년 {nm} 삼진 − 볼넷 % → 올해 {tgt_nm}", "최소 표본": "", "짝 수": len(j), "다음 해 상관": r,
                     "± 표준오차": (1 - r * r) / np.sqrt(len(j) - 2) if len(j) >= 5 else np.nan})
    return pd.DataFrame(rows)


# ============================================================ ⑧ 기용 추천
def usage_pick(x, S, team, season, lg, bl=None):
    """구원 상황마다 — 삼진 − 볼넷 % 로 줄 세움(이어지는 지표). 좌타자 · 우타자 차례는 그 손 상대 값(그 손 타석 MIN_PA_HAND 미만이면 '표본 적음').
    옆 칸에 그 상황 실제 실점(참고 — 다음 해로 안 이어짐)."""
    pl = platoon(x, team, season, rel=True)
    if not len(pl):
        return {}
    fm, _ = fireman(S, team, season)
    cl, _ = close_late(x, team, season)
    lg_all = lg.loc[("구원", "전체"), "삼진 − 볼넷 %"]
    out = {}
    def tab(col, n_col, extra=None, hand=None):
        t = pl[["투수", "손", n_col, col] + ([c for c in pl.columns if c.endswith("피안타율") and (hand is None or c.startswith(HAND[hand]))])].copy()
        if hand is not None:
            ok = t[n_col] >= MIN_PA_HAND
            t["순위"] = np.where(ok, t[col].rank(ascending=False, method="min"), np.nan)
            t.loc[~ok, "비고"] = "표본 적음"
            base = lg.loc[("구원", HAND[hand]), "삼진 − 볼넷 %"]
        else:
            t["순위"] = t[col].rank(ascending=False, method="min")
            base = lg_all
        t["리그 구원 대비(%p)"] = t[col] - base
        if extra is not None:
            t = t.merge(extra, left_on="투수", right_index=True, how="left")
        return t.sort_values(["순위", col], ascending=[True, False]).reset_index(drop=True)
    fm_ref = fm[["등판", "주자당 실점"]].rename(columns={"등판": "참고: 주자 있을 때 등판", "주자당 실점": "참고: 주자당 실점(안 이어짐)"})
    fm_ref.index = fm_ref.index.get_level_values(0) if isinstance(fm_ref.index, pd.MultiIndex) else fm_ref.index
    cl_ref = cl[["타석", "실점/9"]].rename(columns={"타석": "참고: 접전 타석", "실점/9": "참고: 접전 9이닝당 실점(안 이어짐)"})
    t0 = tab("전체 삼진 − 볼넷 %", "전체 타석", extra=fm_ref.join(cl_ref, how="outer"))
    if bl is not None:                     # 기준점 칸 — 팀 구원 · 같은 집단 구원 · 개인 분포 자리(11-25)
        gname, gp, dist = bl["_집단 이름"], bl["집단"], bl["개인 분포"].loc["구원"]
        t0.insert(t0.columns.get_loc("리그 구원 대비(%p)") + 1, f"{team} 구원 대비(%p)", t0["전체 삼진 − 볼넷 %"] - bl["팀"].loc[team, "구원"])
        t0.insert(t0.columns.get_loc("리그 구원 대비(%p)"), "집단", [gname.get(n, "") for n in t0.투수])
        t0.insert(t0.columns.get_loc(f"{team} 구원 대비(%p)") + 1, "같은 집단 구원 대비(%p)",
                  [v - gp.loc[(g, "구원"), "삼진 − 볼넷 %"] if (g, "구원") in gp.index and gp.loc[(g, "구원"), "타석"] >= MIN_PA_GROUP else np.nan
                   for v, g in zip(t0["전체 삼진 − 볼넷 %"], t0.집단)])
        t0.insert(t0.columns.get_loc("같은 집단 구원 대비(%p)") + 1, "리그 구원 안 자리", [place(v, dist) for v in t0["전체 삼진 − 볼넷 %"]])
    out["주자 있을 때 · 접전 7 ~ 9회 — 전체 삼진 − 볼넷 %"] = t0
    out["다음 타자가 좌타자일 때 — 좌타자 상대 삼진 − 볼넷 %"] = tab("좌타자 삼진 − 볼넷 %", "좌타자 타석", hand="L")
    out["다음 타자가 우타자일 때 — 우타자 상대 삼진 − 볼넷 %"] = tab("우타자 삼진 − 볼넷 %", "우타자 타석", hand="R")
    return out


def three_bunt(x, team):
    """쓰리번트 실패 건수 — 시즌 × 10개 구단 합 · 그 팀 투수 상대(상대 타자가 실패 — 기록상 그 팀 투수 삼진) · 그 팀 타자(기록상 그 팀 타자 삼진). 표시만(엔진 · 지표에는 지금처럼 삼진)."""
    y = x[x["쓰리번트실패"]]
    s = pd.DataFrame({"10개 구단": y.groupby("season").size(),
                      f"{team} 투수 상대(삼진이 {team} 투수에게 붙음)": y[y.field_team == team].groupby("season").size(),
                      f"{team} 타자(삼진이 {team} 타자에게 붙음)": y[y.bat_team == team].groupby("season").size()}).fillna(0).astype(int)
    who = y[(y.field_team == team) | (y.bat_team == team)][["season", "game_date", "bat_team", "batter_name", "field_team", "pitcher_name", "result_core"]]
    return s, who.sort_values(["season", "game_date"]).reset_index(drop=True)


def check_record(off, x):
    """공식 분류(타석표에 붙인 것)와 KBO 리뷰 투수 기록 — 팀 × 시즌 타수 · 피안타 · 삼진 합을 맞춰 봄. 차이가 있는 줄만 돌려줌."""
    a = off.groupby(["season", "team"])[["ab", "hit", "so"]].sum()
    b = x.groupby(["season", "field_team"]).agg(ab=("ab", "sum"), hit=("hit", "sum"), so=("K", "sum"))
    b.index.names = ["season", "team"]
    d = (b - a).rename(columns=lambda c: f"우리 − 공식 {c}")
    return d[(d != 0).any(axis=1)]


def build(pa, page_dir, seasons, team, rec):
    """16부 전체 — 노트북은 이 결과를 저장해 두고 표만 보여 줌. 반환 dict."""
    season = seasons[-1]
    off, bad = official_lines(page_dir, pa, seasons)
    x = prep(pa, seasons, rec)
    S = stints(x)
    lg = league_kbb(x, season)
    bl = baselines(x, season)
    res = {"기준점": bl, "season": season, "team": team, "읽지 못한 페이지": bad, "공식 경기 수": off.groupby("season").file.nunique().to_dict(),
           "역할표": role_table(off), "리그 역할": league_role(off), "투수 줄": pitcher_lines(off, team, season),
           "회": inning_table(x, team, season), "리그 좌우": lg, "기록 대조": check_record(off, x)}
    res["회 투수"] = {}
    for nm, inns in (("1 ~ 3회", range(1, 4)), ("4 ~ 6회", range(4, 7)), ("7 ~ 9회", range(7, 10)), ("연장", range(10, 20))):
        res["회 투수"][nm] = inning_pitchers(x, team, season, list(inns))
    res["불 끄기"] = fireman(S, team, season)
    res["접전"] = close_late(x, team, season)
    res["선발 5회"] = starter_inning(x, team, season, 5)
    res["좌우 구원"] = platoon(x, team, season, rel=True)
    res["좌우 선발"] = platoon(x, team, season, rel=False)
    res["이어짐"] = persistence(x, S)
    res["기용"] = usage_pick(x, S, team, season, lg, bl)
    res["쓰리번트"] = three_bunt(x, team)
    return res

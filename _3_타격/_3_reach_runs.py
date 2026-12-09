"""
출루 → 득점 · 잔루 · 지워진 주자 · 타점 기회
===========================================
(`_5_offense_metrics` 11부. 10부 `_3_wlob` 도 이 추적을 씁니다)

세 가지를 봅니다.

  ① 팀   출루 = 득점 + 잔루 + 지워진 주자
         공식 잔루는 이닝이 끝날 때 루상에 남은 주자만 셉니다. 병살로 지워진
         주자는 잔루에 안 들어가므로, 잔루만 보면 병살을 많이 친 팀이 오히려
         '덜 남긴' 것처럼 보입니다. 그래서 출루와 득점을 직접 맞대 봅니다.
  ② 타자 출루한 만큼 얼마나 득점했나 (득점 / 출루)
  ③ 타자 주자가 있을 때 타점을 올린 **횟수** (주자 수·타점 수와 무관)

정의
----
  출루      타자가 실제로 1~3루에 선 경우 — 안타·볼넷·사구·고의4구·실책·야수선택·
           낫아웃·타격방해, '희생번트 야수선택으로 출루'·'병살타로 출루'까지.
           **홈런은 뺍니다** — 치자마자 득점이라 주자로서 들어온 게 아닙니다.
           **땅볼·실책·야수선택 등으로 나갔는데 그 플레이에서 3아웃이 나 이닝이
           끝난 경우는 출루가 아닙니다**(예: 2사 1루 '유격수 앞 땅볼로 출루' — 1루주자
           포스아웃으로 3아웃). 안타·볼넷·사구로 나간 뒤 같은 플레이에서 3아웃이
           나면(다른 주자 아웃, 본인이 더 가다 아웃) 출루이고 잔루입니다.
  득점      그 주자가 그 반이닝에 홈을 밟았나. **대주자가 밟아도 처음 나간
           타자의 득점**으로 셉니다(대주자 교체를 따라가 이름을 이어 붙임).
  지워짐    **타자의 타구로** 루상에서 아웃된 주자 — 두 갈래.
              병살타        병살타·삼중살 타석에서 아웃
              땅볼·야수선택  병살이 아닌 땅볼·야수선택·실책·번트 때 포스·태그아웃
  잔루      득점도 지워짐도 아닌 주자 — 두 갈래.
              이닝 종료     반이닝이 끝날 때 루상에 남음(끝내기·강우 콜드로 잘린
                           반이닝의 남은 주자 포함)
              주루 아웃     도루실패·견제사·폭투/포일 사이 진루실패·주루사(안타·뜬공
                           때 더 가다 아웃, 타구맞음, 공과). **언제 죽었든 잔루**
              대주자 주루 아웃  (12-03 사용자) 대주자가 들어온 뒤 대주자가 죽은 주루 아웃(도루실패 · 견제사 · 주루사).
                           팀 잔루에는 들어가지만 ② 타자 표에서는 처음 나간 타자의 잔루에서 빼고 칸을 따로 둠.
  타점 기회  타석 **시작** 때 주자가 한 명이라도 있던 타석. 분석 기준과 같게
           희생 시도(주자 있고 2아웃 전 번트)·고의4구·타격방해는 뺍니다(4루타 = 그라운드홈런은 넣음, 10-12).
  타점 타석  그 기회에서 타점이 1점 이상 난 타석 수. 타점은 공식 규칙대로 —
           병살타·실책 출루·폭투·포일·보크·도루·실책으로 들어온 점수는 타점이
           아닙니다(`_3_kbo_offense.pa_table` 의 rbi).

추적 방식
---------
반이닝 안에서 투구 순서대로 읽으며 '출루한 주자 = 표 한 장' 을 이름으로 들고
다닙니다. 타석 결과 행에서 타자가 나가면 표를 만들고, runner_moves·runner_events 의
'홈인' 은 득점, '아웃' 은 아웃으로 그 이름의 표를 닫습니다. subs 의
'N루주자 A : 대주자 B (으)로 교체' 를 만나면 A 의 표를 B 이름으로 넘깁니다.
반이닝이 끝날 때 열린 표가 이닝 종료 잔루입니다. 아웃카운트도 행마다 세서
(타자 아웃 + 주자 아웃) 출루한 플레이가 끝난 뒤의 아웃(`아웃`)과 그 플레이로
3아웃이 났는지(`삼아웃동시`)를 표에 적습니다. 선수 신원은 표를 만들 때의 타자
코드로 묶습니다(표시이름은 `_1_namecheck` — 동명이인만 코드 뒷자리).

검증 (run_all 이 찍습니다)
-------------------------
  · 주자 득점 + 홈런 = 스코어보드 득점
  · 끝까지 간 반이닝은 타자 아웃 + 주자 아웃 = 3
  · 이름을 못 찾은 홈인·아웃·대주자, 같은 이름이 두 번 열린 경우 = 0
  · 반이닝 끝에 남은 주자 ≤ 3
2026 LG: 출루 1,865 = 득점 558 + 잔루 1,045 + 지워짐 262 (출루에서 뺀 3아웃 동시 54),
         558 + 홈런 123 = 681 = 스코어보드.

사용:
    import _paths, pandas as pd
    import _3_reach_runs as RR
    d = pd.read_csv("kbo_all_regular.csv", low_memory=False)
    out = RR.run_all(d, season="2026", team="LG", base_dir=_paths.OUT)
    out["팀"] · out["지워짐"] · out["타자"] · out["타점기회"]
"""

import os
import re

import numpy as np
import pandas as pd

import _3_kbo_offense as K
import _1_namecheck as _nc
import _3_hidden_bunt as HB      # 12-05 사용자 1-1 3번
from _1_outcomes import is_sac_attempt, is_sf_error

SEP = " | "
_PINCH = re.compile(r"^[1-3]루주자\s+(?P<old>.+?)\s*:\s*대주자\s+(?P<new>.+?)\s*\(으\)로 교체")

# 출루 시 서는 베이스 (홈런 제외)
BASE_OF = {"1B": 1, "BB": 1, "HBP": 1, "ROE": 1, "FC": 1, "CI": 1, "2B": 2, "3B": 3}
# 같은 플레이에서 3아웃이 나도 출루로 남기는 결과 — 안타·볼넷·사구·타격방해
KEEP_ON_THIRD_OUT = {"1B", "2B", "3B", "BB", "HBP", "CI"}

ERASE_KINDS = ["병살타", "땅볼·야수선택"]          # 지워짐 (타자의 타구로)
PINCH_OUT = "대주자 주루 아웃"                        # 12-03 사용자 — 대주자가 들어온 뒤의 주루 아웃(도루 실패 · 견제사 · 주루사)은 처음 나간 타자의 잔루가 아니라 따로 셈
RUNOUT_KINDS = ["도루·견제", "주루사", PINCH_OUT]     # 잔루 중 주루 아웃
LOB_KINDS = ["이닝 종료"] + RUNOUT_KINDS


def _reach_base(evt, d3k, core, text=""):
    """타석 결과 → 타자가 선 베이스(1~3). 못 나갔거나 홈런이면 None.

    text = 괄호까지 포함한 원문(pa_result). '중견수 희생플라이 (중견수 실책)' 처럼
    희생플라이를 떨어뜨려 타자가 1루에 산 경우는 기록이 희생플라이(9.08⒟)라
    evt 가 SF 지만 타자는 주자입니다(2026 리그 3건 — 빼면 반이닝 아웃이 4개가 됨).
    """
    b = BASE_OF.get(evt)
    if evt == "SO" and bool(d3k):
        b = 1                                   # 낫아웃 출루
    if evt in ("SH", "GIDP", "TP") and "출루" in str(core):
        b = 1                                   # 희생번트 야수선택·병살타로 출루 (C2·C4)
    if evt == "SF" and is_sf_error(text):
        b = 1                                   # 희생플라이 실책 — 타자 1루
    return b


def _out_kind(act, evt):
    """루상 아웃의 갈래. act = 주자 이동 문구(괄호 제거), evt = 그 행의 타석 결과('-' = 타석 밖)."""
    if any(k in act for k in ("도루실패", "견제사", "진루실패")):
        return "도루·견제"
    if evt in ("GIDP", "TP"):
        return "병살타"
    if "포스아웃" in act and evt in ("FC", "OUT", "ROE", "SH", "SO"):
        return "땅볼·야수선택"
    if "태그아웃" in act and evt in ("FC", "ROE", "SH"):
        return "땅볼·야수선택"
    return "주루사"


def _subset(d, season):
    if season is None:
        return d
    s = [season] if isinstance(season, (str, int)) else list(season)
    return d[d.season.astype(int).astype(str).isin([str(x) for x in s])]


# ------------------------------------------------------------------ 추적
def track(d, season="2026", team="LG", verbose=True):
    """출루한 주자 하나 = 한 행(raw), 반이닝 하나 = 한 행(H), 이상 기록(A), 타석표(pa).

    raw 는 정의를 적용하기 전 추적 결과입니다(끝상태 = 득점/남음/아웃).
    정의를 적용한 표는 `classify(raw)`. team=None 이면 전 팀.
    d 는 전체 투구 데이터를 그대로 넘기세요 — 표시이름(동명이인 뒷자리)을
    전체 기준으로 붙입니다.
    """
    p = _subset(d, season)
    pa = K.pa_table(p.copy(), verbose=False)
    lab = _nc.labels(d, "batter")
    pa["batter_label"] = (pd.Series(_nc.code_str(pa.batter_code).values, index=pa.index)
                          .map(lab).fillna(pa.batter_name))
    if team:
        pa = pa[pa.bat_team == team]
    P = pa.set_index(["game_id", "pa_no"])

    # 경기의 마지막 반이닝 — 그 경기 전체에서 찾습니다.
    _all = p[p.game_id.isin(set(pa.game_id))].sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    last_half = _all.groupby("game_id")[["inning", "half"]].last()
    last_half = set(zip(last_half.index, last_half.inning, last_half.half))

    x = p[p.bat_team == team] if team else p[p.game_id.isin(set(pa.game_id))]
    x = x.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])

    toks, anom, halves = [], [], []
    for (gid, inn, half), g in x.groupby(["game_id", "inning", "half"], sort=False):
        hid = (gid, inn, half)
        open_, pend = {}, []
        bat_out = run_out = 0
        n0 = len(toks)

        def _sub(a, b):
            if a in open_:
                open_[b] = open_.pop(a)
                toks[open_[b]]["대주자"] = b
                return True
            return False

        for r in g.itertuples():
            sb = r.subs if isinstance(r.subs, str) else ""
            for part in sb.split(SEP):
                m = _PINCH.match(part.strip())
                if m and not _sub(m.group("old").strip(), m.group("new").strip()):
                    pend.append((m.group("old").strip(), m.group("new").strip()))

            q, new_i = None, None
            if isinstance(r.pa_result, str) and r.pa_result and (gid, r.pa_no) in P.index:
                q = P.loc[(gid, r.pa_no)]
                if q.evt != "HR":
                    b = _reach_base(q.evt, q.d3k_reached, q.result_core, q.pa_result)
                    if b:
                        if q.batter_name in open_:
                            anom.append(("같은 이름 두 번 열림", gid, inn, half, q.batter_name, ""))
                        toks.append({"game_id": gid, "이닝": int(inn), "half": half,
                                     "pa_no": int(r.pa_no), "팀": q.bat_team,
                                     "code": _nc.code_str([q.batter_code])[0],
                                     "타자": q.batter_label, "출루결과": q.evt, "베이스": int(b),
                                     "끝상태": "남음", "아웃유형": "", "아웃문구": "",
                                     "대주자": "", "아웃": np.nan, "삼아웃동시": False,
                                     "잘린반이닝": False})
                        new_i = len(toks) - 1
                        open_[q.batter_name] = new_i
                    else:
                        bat_out += 1

            evt = q.evt if q is not None else "-"
            for base, nm, act in K._both(r.runner_moves, r.runner_events):
                if evt == "HR" and base == "타자주자":
                    continue                    # 홈런 타자 본인 — 주자 아님
                if "홈인" in act:
                    if nm in open_:
                        toks[open_.pop(nm)]["끝상태"] = "득점"
                    else:
                        anom.append(("홈인 주인 없음", gid, inn, half, nm, act))
                elif "아웃" in act:
                    run_out += 1
                    if nm in open_:
                        i = open_.pop(nm)
                        toks[i]["끝상태"] = "아웃"
                        toks[i]["아웃유형"] = _out_kind(act, evt)
                        toks[i]["아웃문구"] = f"{evt} · {act}"
                    else:
                        anom.append(("아웃 주인 없음", gid, inn, half, nm, act))
            if new_i is not None:               # 출루한 플레이가 끝난 뒤의 아웃
                o = bat_out + run_out
                toks[new_i]["아웃"] = min(o, 3)
                toks[new_i]["삼아웃동시"] = o >= 3
            pend = [(a, b) for a, b in pend if not _sub(a, b)]

        for a, b in pend:
            anom.append(("대주자 원주자 없음", gid, inn, half, a, b))
        cut = (hid in last_half) and (bat_out + run_out < 3)
        for i in range(n0, len(toks)):
            toks[i]["잘린반이닝"] = cut
        halves.append({"game_id": gid, "이닝": int(inn), "half": half,
                       "팀": g.bat_team.iloc[0], "타자아웃": bat_out, "주자아웃": run_out,
                       "남은주자": len(open_), "잘린반이닝": cut})

    raw = pd.DataFrame(toks)
    H = pd.DataFrame(halves)
    H["아웃"] = H.타자아웃 + H.주자아웃
    A = pd.DataFrame(anom, columns=["유형", "game_id", "이닝", "half", "이름", "문구"])
    return raw, H, A, pa


def classify(raw):
    """정의 적용 — (출루 표 T, 출루에서 뺀 표 X).

    T 의 결과 = 득점 / 잔루 / 지워짐,  세부 = 잔루(이닝 종료·도루·견제·주루사) /
    지워짐(병살타·땅볼·야수선택).
    """
    t = raw.copy()
    drop = t.삼아웃동시 & ~t.출루결과.isin(KEEP_ON_THIRD_OUT)
    X = t[drop].copy()
    t = t[~drop].copy()
    t["결과"] = np.where(t.끝상태 == "득점", "득점",
                 np.where((t.끝상태 == "아웃") & t.아웃유형.isin(ERASE_KINDS), "지워짐", "잔루"))
    t["세부"] = np.where(t.결과 == "득점", "",
                 np.where(t.끝상태 == "남음", "이닝 종료", t.아웃유형))
    pin = (t.결과 == "잔루") & t.세부.isin(["도루·견제", "주루사"]) & (t.대주자.fillna("") != "")      # 12-03 사용자 — 대주자가 죽은 주루 아웃
    t.loc[pin, "세부"] = PINCH_OUT
    return t.reset_index(drop=True), X.reset_index(drop=True)


def scoreboard_runs(d, season="2026", team="LG"):
    """스코어보드 득점 합(경기 최종 점수)."""
    p = _subset(d, season)
    g = (p[(p.home_team == team) | (p.away_team == team)]
         .groupby("game_id").agg(home=("home_team", "first"),
                                 fa=("final_away_score", "first"),
                                 fh=("final_home_score", "first")))
    return int(np.where(g.home == team, g.fh, g.fa).sum()), len(g)


def checks(raw, H, A, pa, d, season="2026", team="LG"):
    """검증 네 가지. 표로 돌려주고 찍습니다."""
    sc = int((raw.끝상태 == "득점").sum())
    hr = int((pa.evt == "HR").sum())
    full = H[~H.잘린반이닝]
    rows = [("끝까지 간 반이닝 아웃 = 3", f"{int((full.아웃 == 3).sum())}/{len(full)}", "전부",
             bool((full.아웃 == 3).all())),
            ("이름 못 찾은 기록", str(len(A)), "0", len(A) == 0),
            ("반이닝 끝 남은 주자 ≤ 3", f"최대 {int(H.남은주자.max())}", "≤ 3",
             bool((H.남은주자 <= 3).all()))]
    if team:
        runs, n_g = scoreboard_runs(d, season, team)
        rows.insert(0, ("주자 득점 + 홈런 = 스코어보드", f"{sc} + {hr} = {sc + hr}",
                        f"{runs} ({n_g}경기)", sc + hr == runs))
    c = pd.DataFrame(rows, columns=["검증", "값", "기대", "통과"])
    print(c.to_string(index=False))
    cut = H[H.잘린반이닝]
    print(f"  경기가 끝나며 3아웃 전에 잘린 반이닝 {len(cut)}개(끝내기·강우 콜드) — "
          f"남은 주자 {int(cut.남은주자.sum())}명은 잔루(이닝 종료)로 셈")
    print(f"  대주자로 이어 붙인 주자 {int((raw.대주자 != '').sum())}명 — 그중 득점 "
          f"{int(((raw.대주자 != '') & (raw.끝상태 == '득점')).sum())}")
    if len(A):
        print(A.groupby("유형").size().to_string())
    return c


# ------------------------------------------------------------------ 표
def _count(t, col, kinds, prefix):
    return {f"{prefix}_{k}": int((t[col] == k).sum()) for k in kinds}


def team_table(T, X, pa, team="LG"):
    """① 팀 — 출루 = 득점 + 잔루 + 지워짐."""
    hr = int((pa.evt == "HR").sum())
    n, sc = len(T), int((T.결과 == "득점").sum())
    lob, er = T[T.결과 == "잔루"], T[T.결과 == "지워짐"]
    row = {"팀": team, "출루(홈런 제외)": n, "득점": sc, "잔루": len(lob)}
    row.update(_count(lob, "세부", LOB_KINDS, "잔루"))
    row["지워짐"] = len(er)
    row.update(_count(er, "세부", ERASE_KINDS, "지워짐"))
    row["득점률%"] = round(sc / n * 100, 2) if n else np.nan
    row["출루에서 뺀 3아웃 동시"] = len(X)
    row["홈런"] = hr
    row["팀 득점(=득점+홈런)"] = sc + hr
    row["병살타 수"] = int(pa.evt.isin(["GIDP", "TP"]).sum())
    return pd.DataFrame([row])


def detail_table(T, X):
    """잔루(주루 아웃)·지워짐·출루에서 뺀 것 — 갈래 × 실제 문구."""
    a = T[T.끝상태 == "아웃"].assign(구분=lambda q: q.결과)
    t = (a.groupby(["구분", "세부", "아웃문구"]).size().rename("명").reset_index())
    if len(X):
        x = (X.assign(구분="출루 아님", 세부="3아웃 동시",
                      아웃문구=X.출루결과 + " · 그 플레이에서 3아웃")
               .groupby(["구분", "세부", "아웃문구"]).size().rename("명").reset_index())
        t = pd.concat([t, x], ignore_index=True)
    order = {k: i for i, k in enumerate(ERASE_KINDS + RUNOUT_KINDS + ["3아웃 동시"])}
    t["_o"] = t.세부.map(order)
    return t.sort_values(["_o", "명"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


def by_batter(T, X, pa):
    """② 타자 — 출루한 만큼 득점했나. 코드로 묶습니다."""
    key = ["code", "타자"]
    t = T.groupby(key).size().rename("출루").to_frame()
    for r in ("득점", "잔루", "지워짐"):
        t[r] = T[T.결과 == r].groupby(key).size().reindex(t.index).fillna(0).astype(int)
    for k in LOB_KINDS:
        t[f"잔루_{k}"] = T[(T.결과 == "잔루") & (T.세부 == k)].groupby(key).size().reindex(t.index).fillna(0).astype(int)
    for k in ERASE_KINDS:
        t[f"지워짐_{k}"] = T[(T.결과 == "지워짐") & (T.세부 == k)].groupby(key).size().reindex(t.index).fillna(0).astype(int)
    # 12-03 사용자 — 대주자 주루 아웃은 그 타자의 잔루에서 빼고 칸을 따로(출루 = 득점 + 잔루 + 지워짐 + 대주자 주루 아웃). 팀 표(①)의 잔루에는 그대로 들어감
    t = t.rename(columns={f"잔루_{PINCH_OUT}": PINCH_OUT})
    t["잔루"] = t["잔루"] - t[PINCH_OUT]
    t["득점률%"] = (t.득점 / t.출루 * 100).round(2)
    t = t.reset_index()
    code = _nc.code_str(pa.batter_code).values
    hr = pd.Series(pa.evt.eq("HR").values, index=code).groupby(level=0).sum()
    t["홈런"] = t.code.map(hr).fillna(0).astype(int)
    t["득점(홈런 포함)"] = t.득점 + t.홈런
    xn = X.groupby("code").size() if len(X) else pd.Series(dtype=int)
    t["출루에서 뺀 3아웃 동시"] = t.code.map(xn).fillna(0).astype(int)
    return t.sort_values("출루", ascending=False).reset_index(drop=True)


def rbi_chances(pa):
    """③ 타자 — 주자 있는 타석에서 타점을 올린 횟수(타점 수와 무관)."""
    q = pa[pa.n_runners > 0].copy()
    q["희생시도"] = [is_sac_attempt(t, a, b, c, o) or h for t, a, b, c, o, h in
                 zip(q.pa_result, q.on_1b, q.on_2b, q.on_3b, q.outs, HB.first(q))]      # 12-05 사용자 1-1 3번 — 숨은 번트 1등급도
    q["고의4구"] = q.result_core.fillna("").str.contains("고의4구", regex=False)
    q["타격방해"] = q.evt.eq("CI")
    drop = q.희생시도 | q.고의4구 | q.타격방해               # 4루타(그라운드홈런)는 분석 결과 4B 라 남김(10-12)
    excl = {"희생 시도": int(q.희생시도.sum()), "고의4구": int(q.고의4구.sum()),
            "타격방해": int(q.타격방해.sum())}
    q = q[~drop].copy()
    q["code"] = _nc.code_str(q.batter_code).values
    q["타점타석"] = (q.rbi >= 1).astype(int)
    t = (q.groupby(["code", "batter_label"])
           .agg(주자있는타석=("타점타석", "size"), 타점타석=("타점타석", "sum"))
           .reset_index().rename(columns={"batter_label": "타자"}))
    t["타점타석률%"] = (t.타점타석 / t.주자있는타석 * 100).round(2)
    return t.sort_values("주자있는타석", ascending=False).reset_index(drop=True), excl, q


# ------------------------------------------------------------------ 일괄
def run_all(d, season="2026", team="LG", base_dir=".", min_n=30, verbose=True):
    """추적 → 검증 → 정의 적용 → 표 넷 → CSV 넷."""
    raw, H, A, pa = track(d, season=season, team=team, verbose=verbose)
    T, X = classify(raw)
    ck = checks(raw, H, A, pa, d, season=season, team=team) if verbose else None
    tm = team_table(T, X, pa, team)
    dt = detail_table(T, X)
    bt = by_batter(T, X, pa)
    rc, excl, rq = rbi_chances(pa)

    tot = pd.DataFrame([{"code": "", "타자": f"{team} 전체", "주자있는타석": int(rc.주자있는타석.sum()),
                         "타점타석": int(rc.타점타석.sum())}])
    tot["타점타석률%"] = (tot.타점타석 / tot.주자있는타석 * 100).round(2)

    os.makedirs(base_dir, exist_ok=True)
    tag = f"{team}_{season}"
    for k, t_ in (("팀", tm), ("지워진주자", dt), ("타자", bt),
                  ("타점기회", pd.concat([rc, tot], ignore_index=True))):
        t_.to_csv(os.path.join(base_dir, f"출루득점_{k}_{tag}.csv"), index=False, encoding="utf-8-sig")
    if verbose:
        r = tm.iloc[0]
        print(f"\n[{team} {season}] 출루 {r['출루(홈런 제외)']:,} = 득점 {r.득점:,} + 잔루 {r.잔루:,} "
              f"+ 지워짐 {r.지워짐:,}   (출루에서 뺀 3아웃 동시 {len(X)})")
        print("타점 기회에서 뺀 타석: " + " · ".join(f"{k} {v}" for k, v in excl.items()))
        print(f"→ 결과/출루득점_{{팀,지워진주자,타자,타점기회}}_{tag}.csv")
    return {"팀": tm, "지워짐": dt, "타자": bt, "타점기회": rc, "타점기회_전체": tot,
            "제외": excl, "주자": T, "출루아님": X, "추적": raw, "반이닝": H, "이상": A,
            "검증": ck, "타석": pa, "타점기회_타석": rq, "min_n": min_n}

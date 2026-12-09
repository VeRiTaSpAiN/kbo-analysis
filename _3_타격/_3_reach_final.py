"""
출루한 주자는 결국 어디서 끝났나 — 득점 · 3루 · 2루 · 1루 · 지워짐 · 주루 아웃
=============================================================================
(`_5_offense_metrics` 11부 뒤)

11부(`_3_reach_runs`)는 출루한 주자를 '득점 / 잔루 / 지워짐' 으로만 나눕니다. 여기서는 잔루로 남은 주자가 **몇 루에서 끝났는지**
까지 가르고, **어떻게 나갔는지**(단타 · 2루타 · 3루타 · 볼넷 · 사구 · 실책 · 야수선택 · 낫아웃 …)별로 봅니다.

    출루 상황   출루한 플레이가 끝난 뒤의 아웃 수(0 · 1 · 2) — 10부 보정 잔루와 같은 기준
    출루 방법   그 타석의 결과(1B · 2B · 3B · BB · HBP · ROE · FC · CI · 낫아웃)
    최종 위치   득점 / 3루 · 2루 · 1루에서 끝(반이닝 종료 때 남음) / 지워짐(병살타 · 땅볼 · 야수선택으로 루상 아웃) /
               주루 아웃(도루 실패 · 견제사 · 주루사)
    정의 · 대주자 처리(대주자가 들어와도 처음 출루한 타자의 몫) · 3아웃 동시 출루 제외는 11부와 같습니다.

시험 — 안 본 경기로 확인 (`walk_forward`)
    날짜마다 전날까지의 표로 그날 출루한 주자의 최종 위치(6가지)를 확률로 예측해 실제와 견줍니다.
        기준선   출루 상황(아웃) · 베이스만 보는 표       ← 10부와 같은 정보
        방법별   + 출루 방법까지 나눈 표(기준선 쪽으로 당김 — 세기 K_METHOD, 10-12 에 2025 로 고르고 2026 으로 확인)
    방법별이 기준선보다 잘 맞혀야 '어떻게 나갔는지' 가 최종 위치에 정보를 더한다는 뜻입니다. 점수는 다중 분류 브라이어 점수,
    오차는 날짜 단위로 묶습니다.
"""

import math
import re
import os

import numpy as np
import pandas as pd

import _3_kbo_offense as K
import _1_namecheck as _nc
import _3_reach_runs as RR
import _3_analysis_class as _AC    # 12-04 사용자 14 — 함수 안 import 를 맨 위로(계산 지문이 따라가게 — 규칙 10)
import _1_eta as ETA               # 12-04 사용자 14 — FC 이름 가르기 실패 때 알림 CSV 한 줄(경고 — 계산 지문엔 안 들어감)
import _digits

FINAL = ["득점", "3루", "2루", "1루", "지워짐", "주루 아웃"]
METHOD = {"1B": "단타", "2B": "2루타", "3B": "3루타", "BB": "볼넷", "HBP": "사구", "ROE": "실책 출루",
          "FC": "땅볼 출루(앞 주자 아웃)", "CI": "타격방해", "SO": "낫아웃", "SH": "희생번트 야수선택", "GIDP": "병살타로 출루",
          "TP": "병살타로 출루", "SF": "희생플라이 실책"}
# 시험의 수축 세기(주자 수) — 10-12: 2025 시즌 시험으로 고르고 2026 시즌 시험으로 확인(고른 값이 2026 에서도 가장 잘 맞힘 —
# 예전 값은 2026 에서 2.4 SE 못함, 판정 '구분 안 됨' 은 그대로). 번트(_3_bunt K_CELL)와 달리 처음 보는 시즌에서도 확인돼 바꿈.
K_METHOD = "공개본에서 뺌"        # 방법별 표를 기준선(상황 · 베이스) 쪽으로 당기는 세기 — 예전 미리 정한 값(공개본에서 뺌)
K_BASE = "공개본에서 뺌"            # 기준선(상황 · 베이스) 표를 리그 전체 분포 쪽으로 당기는 세기 — 예전 코드 안의 값(공개본에서 뺌)
MIN_DAYS = 20


def track(d, season="2026", team=None, verbose=True):
    """출루한 주자 하나 = 한 행 — 11부 추적과 같은 규칙에 '지금 몇 루인가' 를 더해 끝난 베이스까지 적습니다."""
    p = RR._subset(d, season)
    pa = K.pa_table(p.copy(), verbose=False)
    lab = _nc.labels(d, "batter")
    pa["batter_label"] = (pd.Series(_nc.code_str(pa.batter_code).values, index=pa.index)
                          .map(lab).fillna(pa.batter_name))
    if team:
        pa = pa[pa.bat_team == team]
    P = pa.set_index(["game_id", "pa_no"])
    x = p[p.bat_team == team] if team else p[p.game_id.isin(set(pa.game_id))]
    x = x.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    toks = []
    for (gid, inn, half), g in x.groupby(["game_id", "inning", "half"], sort=False):
        open_, pend, base = {}, [], {}
        n0 = len(toks)
        bat_out = run_out = 0

        def _sub(a, b):
            if a in open_:
                open_[b] = open_.pop(a)
                base[b] = base.pop(a, None)
                return True
            return False

        for r in g.itertuples():
            sb = r.subs if isinstance(r.subs, str) else ""
            for part in sb.split(RR.SEP):
                m = RR._PINCH.match(part.strip())
                if m and not _sub(m.group("old").strip(), m.group("new").strip()):
                    pend.append((m.group("old").strip(), m.group("new").strip()))
            q, new_i = None, None
            if isinstance(r.pa_result, str) and r.pa_result and (gid, r.pa_no) in P.index:
                q = P.loc[(gid, r.pa_no)]
                if q.evt != "HR":
                    b = RR._reach_base(q.evt, q.d3k_reached, q.result_core, q.pa_result)
                    if b:
                        toks.append({"game_id": gid, "pa_no": float(r.pa_no), "game_date": r.game_date, "이닝": int(inn), "half": half,
                                     "팀": q.bat_team, "code": _nc.code_str([q.batter_code])[0], "타자": q.batter_label,
                                     "출루결과": q.evt, "출루베이스": int(b), "끝상태": "남음", "아웃유형": "",
                                     "끝베이스": int(b), "아웃": np.nan, "삼아웃동시": False})
                        new_i = len(toks) - 1
                        open_[q.batter_name] = new_i
                        base[q.batter_name] = int(b)
                    else:
                        bat_out += 1
            evt = q.evt if q is not None else "-"
            for bs, nm, act in K._both(r.runner_moves, r.runner_events):
                if evt == "HR" and bs == "타자주자":
                    continue
                if "홈인" in act:
                    if nm in open_:
                        toks[open_.pop(nm)]["끝상태"] = "득점"
                        base.pop(nm, None)
                elif "아웃" in act:
                    run_out += 1
                    if nm in open_:
                        i = open_.pop(nm)
                        toks[i]["끝상태"] = "아웃"
                        toks[i]["아웃유형"] = RR._out_kind(act, evt)
                        base.pop(nm, None)
                else:
                    mm = re.search(r"([123])루까지", act)
                    if mm and nm in open_:
                        base[nm] = int(mm.group(1))
                        toks[open_[nm]]["끝베이스"] = int(mm.group(1))
            if new_i is not None:
                o = bat_out + run_out
                toks[new_i]["아웃"] = min(o, 3)
                toks[new_i]["삼아웃동시"] = o >= 3
            pend = [(a, b) for a, b in pend if not _sub(a, b)]
        cut = bat_out + run_out < 3                 # 3아웃 전에 경기가 끝난 반이닝(끝내기 · 콜드) — 남은 주자는 '끝난 위치' 가 아님
        for i in range(n0, len(toks)):
            toks[i]["잘린반이닝"] = cut
    t = pd.DataFrame(toks)
    if not len(t):
        return t
    drop = t["삼아웃동시"] & ~t["출루결과"].isin(RR.KEEP_ON_THIRD_OUT)
    t = t[~drop].copy()
    t["잘린반이닝"] = t["잘린반이닝"].astype(bool)
    t["출루 상황"] = t["아웃"].clip(upper=2).fillna(0).astype(int).astype(str) + "아웃"
    t["출루 방법"] = t["출루결과"].map(METHOD).fillna(t["출루결과"])
    # 11-14 — FC('땅볼로 출루' · '야수선택으로 출루')를 KBO 이름대로: 땅볼 출루(앞 주자 아웃) / 실책 출루 / 야수선택 (`_3_analysis_class.fc_names`)
    try:
        _fc = _AC.fc_names(pa)
        _m = t["출루결과"].eq("FC")
        if _m.any() and ("D", "D3 실책 출루") not in _AC.tables():      # 12-05 묶음 3 리뷰 — 판정표(D3 시트)가 없으면 실책 출루를 못 갈라 FC 가 모두 '땅볼 출루' 쪽 — 알림(계속 돎)
            print("⚠️ 알림 — 판정표 D3(실책 출루) 시트가 없어 FC 를 야수선택 / 땅볼 출루로만 가름(실책 출루 0)")
            ETA.alert_note("_2_records", "20부 출루 최종 위치 — 판정표 D3(실책 출루) 시트가 없어 실책 출루를 못 가름", first="12부 · 출루 최종 위치")
        t.loc[_m, "출루 방법"] = [_fc.get((g, n), "땅볼 출루(앞 주자 아웃)") for g, n in zip(t.loc[_m, "game_id"], t.loc[_m, "pa_no"])]
    except OSError as _e:                                      # 12-05 사용자 답 4 · 12-04 14번 · 묶음 3 리뷰 — 판정표 파일을 못 읽으면(엑셀로 열어 둠 등) 알림을 남기고 멈춤 · 그 밖의 실패도 멈춤(예전 `except Exception` — FC 를 모두 '땅볼 출루' 로 둔 틀린 표가 저장될 수 있었음). 폴더가 없으면 `tables()` 가 빈 표라 여기 안 옴
        # 12-04 사용자 14 — 경고 줄 + `결과/_실행알림.csv` 를 남긴 뒤 멈춤(12-05)
        print(f"⚠️ 경고 — FC 이름 가르기(판정표 D3 실책 출루)를 못 함({type(_e).__name__}: {_e}) — FC 이름 가르기를 못 해 멈춤")
        ETA.alert_note("_2_records", f"20부 출루 최종 위치 — FC 이름 가르기 실패({type(_e).__name__}: {_e})", first="12부 · 출루 최종 위치")
        raise RuntimeError("판정표(D3 실책 출루)를 못 읽어 멈춤 — 엑셀로 열어 두었으면 닫고 다시 돌려 주세요(FC 를 모두 '땅볼 출루' 로 둔 틀린 표를 저장하지 않게)") from _e      # 12-05 묶음 3 리뷰
    t["최종"] = np.where(t["끝상태"] == "득점", "득점",
                 np.where(t["끝상태"] == "남음", t["끝베이스"].astype(int).astype(str) + "루",
                 np.where(t["아웃유형"].isin(RR.ERASE_KINDS), "지워짐", "주루 아웃")))
    if verbose:
        print(f"(3아웃 전에 경기가 끝난 반이닝의 주자 {int(t['잘린반이닝'].sum()):,} 명은 표 · 시험에서 뺍니다 — 이닝이 끝까지 안 가서 최종 위치가 잘림)")
        print(f"출루 주자 {len(t):,} — " + " · ".join(f"{k} {int((t['최종'] == k).sum()):,}" for k in FINAL))
    return t.reset_index(drop=True)


def table(t, by=("출루 상황", "출루베이스", "출루 방법"), min_n=1):
    """묶음별 최종 위치 — 주자 수와 비율(%). 3아웃 전에 끝난 반이닝은 뺍니다."""
    t = t[~t["잘린반이닝"]]
    g = t.groupby(list(by))["최종"].value_counts().unstack(fill_value=0).reindex(columns=FINAL, fill_value=0)
    g.columns.name = None
    n = g.sum(axis=1)
    out = _digits.pct((g.div(n, axis=0) * 100).round(2))
    out.insert(0, "주자", n)
    out = out[out["주자"] >= min_n]
    return out.reset_index()


def player(t, name):
    """선수 한 명 — 출루 방법별 최종 위치(주자 수) + 같은 상황 · 방법의 리그 비율과의 차이(득점 %p)."""
    t = t[~t["잘린반이닝"]]
    q = t[t["타자"] == name]
    if not len(q):
        q = t[t["타자"].astype(str).str.contains(name, regex=False)]
    if not len(q):
        return None
    if q["code"].nunique() > 1:
        print(f"'{name}' 에 해당하는 선수가 여럿입니다 — 표시 이름(코드 뒷자리 포함)으로 다시 찾으세요: {sorted(q['타자'].unique())}")
        return None
    lg = t.groupby(["출루 상황", "출루 방법"])["최종"].apply(lambda s: (s == "득점").mean())
    g = q.groupby(["출루 상황", "출루 방법"])["최종"].value_counts().unstack(fill_value=0).reindex(columns=FINAL, fill_value=0)
    g.columns.name = None
    g.insert(0, "주자", g.sum(axis=1))
    g["득점 %"] = (100 * g["득점"] / g["주자"]).round(2)
    g["리그 득점 %"] = (100 * lg.reindex(g.index)).round(2)
    g["차이 %p"] = (g["득점 %"] - g["리그 득점 %"]).round(2)
    se = np.sqrt(lg.reindex(g.index) * (1 - lg.reindex(g.index)) / g["주자"]) * 100
    g["± (표본)"] = se.round(2)
    return g.reset_index()


def walk_forward(t, k=K_METHOD, min_days=MIN_DAYS, k_base=K_BASE):
    """날짜마다 전날까지의 표로 그날 주자의 최종 위치를 확률로 예측 → 기준선(상황 · 베이스) vs 방법별. 브라이어 점수 · 날짜 군집 SE."""
    t = t[~t["잘린반이닝"]].rename(columns={"출루 상황": "상황", "출루 방법": "방법"})
    t = t.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    days = sorted(t["game_date"].unique())
    nF = len(FINAL)
    fi = {f: i for i, f in enumerate(FINAL)}
    base_c, meth_c, tot = {}, {}, np.zeros(nF)
    rows = []
    for i, day in enumerate(days):
        q = t[t["game_date"] == day]
        if i >= min_days:
            for r in q.itertuples(index=False):
                kb = (r.상황, r.출루베이스)
                km = kb + (r.방법,)
                cb = base_c.get(kb, np.zeros(nF))
                p_lg = (tot + 1) / (tot.sum() + nF)
                p_b = (cb + k_base * p_lg) / (cb.sum() + k_base)
                cm = meth_c.get(km, np.zeros(nF))
                p_m = (cm + k * p_b) / (cm.sum() + k)
                y = np.zeros(nF); y[fi[r.최종]] = 1
                rows.append({"game_date": day, "b": float(((p_b - y) ** 2).sum()), "m": float(((p_m - y) ** 2).sum())})
        for r in q.itertuples(index=False):
            kb = (r.상황, r.출루베이스)
            km = kb + (r.방법,)
            y = np.zeros(nF); y[fi[r.최종]] = 1
            base_c[kb] = base_c.get(kb, np.zeros(nF)) + y
            meth_c[km] = meth_c.get(km, np.zeros(nF)) + y
            tot += y
    s = pd.DataFrame(rows)
    if not len(s):
        return {"요약": pd.DataFrame()}
    x = (s["b"] - s["m"]).groupby(s["game_date"]).agg(["sum", "size"])
    m = x["sum"].sum() / x["size"].sum()
    G = len(x)
    se = math.sqrt(G / max(G - 1, 1) * ((x["sum"] - x["size"] * m) ** 2).sum()) / x["size"].sum()
    summ = pd.DataFrame([{"주자": len(s), "경기일": s["game_date"].nunique(), "브라이어 기준선": s["b"].mean(),
                          "브라이어 방법별": s["m"].mean(), "개선": m, "SE": se, "개선÷SE": m / se if se > 0 else np.nan}])
    return {"요약": summ}


def verdict(wf, thresh=2.0):
    s = wf["요약"]
    if not len(s):
        return "평가할 주자가 없습니다."
    r = s.iloc[0]
    z = r["개선÷SE"]
    head = f"방법별 − 기준선: 브라이어 개선 {r['개선']:+.4f} ± {r['SE']:.4f} ({z:+.3f} SE)"
    if z >= thresh:
        return head + " → 어떻게 나갔는지가 최종 위치에 정보를 더함(방법별 표를 읽을 근거 있음)"
    if z <= -thresh:
        return head + " → 방법별로 나누면 오히려 못 맞힘(칸이 잘게 나뉘어 흔들림만 커짐)"
    return head + " → 구분 안 됨: 방법별 차이는 출루 상황 · 베이스로 대부분 설명됨"


def run_all(t, season="2026", team="LG", base_dir="."):
    """t = track(…) 결과(리그 전체) → 리그 표 · 팀 표를 만들고 CSV 로 저장."""
    lg = table(t, min_n=30)
    my = table(t[t["팀"] == team], min_n=1) if team else None
    os.makedirs(base_dir, exist_ok=True)
    lg.to_csv(os.path.join(base_dir, f"출루최종위치_리그_{season}.csv"), index=False, encoding="utf-8-sig")
    if my is not None:
        my.to_csv(os.path.join(base_dir, f"출루최종위치_{team}_{season}.csv"), index=False, encoding="utf-8-sig")
    return {"주자": t, "리그": lg, "팀": my}

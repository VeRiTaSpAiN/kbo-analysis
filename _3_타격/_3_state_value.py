"""
아웃카운트·주자상태별 타자 가치 (State Value)
============================================

묻는 것: **"이 상황에 누구를 세우는 게 이득인가."**

    무사에는 홍창기·신민재처럼 출루하는 선수가 낫고,
    2사에는 박동원·송찬의처럼 한 방 있는 선수가 낫다.
    병살이 잦은 선수도 2사에는 병살이 아예 없으니 손해가 사라진다.

왜 실측 분할로는 답이 안 나오는가
--------------------------------
아웃카운트로 3분할하면 규정타석 타자도 선수당 150~170타석입니다. wOBA
표준오차가 ±.030 근처로 커져서 실제 차이보다 잡음이 큽니다. 그래서
**표본을 쪼개지 않고 모델로** 계산합니다.

계산 방법
---------
① 리그 평균 타자만 계속 나온다고 보고 24상태(아웃 3 × 주자 8) 상태가치를 구합니다.

       V(s) = R(s) + Σ T(s,s') V(s')        (3아웃 흡수, 반복대입)

   `V(s)` = 그 상태에서 반이닝 끝까지의 기대득점. RE24 표와 같은 물건입니다.

② 선수 p 를 그 상태의 **첫 타석**에만 세우고, 그 뒤는 리그 평균 타자로 둡니다.

       V_p(s) = R_p(s) + Σ T_p(s,s') V(s')

③ 이득 = `V_p(s) − V(s)`. "리그 평균 타자 대신 이 선수를 세우면 몇 점 더 나는가."

아웃카운트 요약은 그 아웃카운트의 8개 주자상태를 **실제 발생 빈도로 가중**해
합칩니다. 0사에는 무주자가 많고 2사에는 주자가 있는 비중이 높은데, 그 현실을
반영해야 "실제로 어느 아웃카운트에서 이득인가" 가 나옵니다.

아웃카운트 차이는 어디서 오는가 (모델 안에 이미 있는 것들)
---------------------------------------------------------
  · **병살** — `AdvParams.gidp` 는 `outcome_transitions` 에서 1루주자 有 &
    2아웃 미만일 때만 발동합니다. 2아웃에서는 항이 꺼지므로 병살이 잦은
    타자의 손해가 자동으로 사라집니다. 이 값이 선수별입니다.
  · **주루** — `OutsOR` 이 아웃카운트별 오즈비를 겁니다. 2루주자 단타 득점이
    0아웃 .491 / 2아웃 .884 로 실측됩니다.
  · **이닝 잔여 타석** — 0아웃은 뒤에 타석이 많아 출루의 가치가 크고,
    2아웃은 출루해도 이닝이 끝날 확률이 높아 값이 급락합니다. 홈런은 상태와
    무관하게 점수가 확정되므로 2아웃에서 상대 가치가 올라갑니다.

확률벡터는 타순 엔진과 같은 '자유 타격 타석' 기준입니다 (C1·B2·B13)
--------------------------------------------------------------------------
  · 희생 시도(주자 있고 2아웃 전의 번트)는 기록 열에서 빼고
    (`rates_from_counts(excl=)`; 기습번트는 남김, B2), 그라운드홈런은 HR 에서 4루타(4B)로 옮기고(10-12),
    고의4구·타격방해는 벡터에서 0 입니다. 타순 엔진(`_4_offense_lineup`)과 같은
    벡터라 두 노트북의 선수 평가가 어긋나지 않습니다.
  · 고의4구는 `AdvParams.ibb`(1루 빈 득점권 타석당 고의4구율, 선수별 k 수축(공개본에서 뺌))로
    그 상황에서만 볼넷 전이로 다시 들어갑니다. 위협적인 타자는 그 상황의 안타
    가치가 조금 깎이고 볼넷이 늘어나는 식으로 반영됩니다.
  · 사구(HBP)는 12번째 결과로 따로 들어갑니다 — 진루 규칙은 볼넷과 같지만
    타자 능력으로는 다른 항목이라 분리해 둡니다.
  · 실책출루·전원세이프 야수선택은 엔진이 타자 아웃으로 간주합니다(A9·A11).

⚠️ 한계
------
  · 도루·주루 파라미터는 리그 공통값(AdvParams 기본)입니다. 선수별 주루는 타순
    엔진 2부에서만 씁니다. 발 빠른 출루형(신민재·박해민)의 무사 가치가 그만큼
    과소평가됩니다.
  · 뒤 타자를 리그 평균으로 고정합니다. 실제 타순의 후속 타자로 바꾸면
    값이 달라지지만, 그건 타순 최적화(`_4_offense_lineup`)가 하는 일입니다.
    여기서는 선수 간 비교를 위해 뒤를 똑같이 맞춥니다.

사용:
    import _paths, pandas as pd
    import _1_naver_batters as NB, _3_state_value as SV, _3_kbo_offense as O
    p   = pd.read_csv("kbo_all_regular.csv", low_memory=False)
    p   = p[p.season.astype(str) == "2026"]
    bat = NB.build(p, min_pa=1)                       # 리그 평균의 바탕 — 문턱 없이
    pa  = O.pa_table(p)
    ok  = Q.codes(Q.batters(p, 2))                     # 명단 = 규정타석(완화)   (import _1_qualify as Q)
    out = SV.run_all(bat, pa, team="LG", season="2026", base_dir="결과", keep=ok)
"""

import dataclasses
import os

import numpy as np
import pandas as pd

from _3_engine import (AdvParams, OutsOR, N_STATE, _bits, build_matrices,
                       rates_from_counts, excl_from_row, excl_pa, ROW_COLS)
from _3_baserun_actual import RUN_K

CNT = ["BB", "SO", "GO", "FO", "H1i", "H1", "H2", "H3", "HR", "K1B", "FOi",
       "HBP", "IBB", "CI"]
# 분석 계수 열(희생시도삼진·희생시도땅볼·희생시도뜬공·희생시도내야뜬공·희생시도안타 · 4루타)
# 과 고의4구 기회 열 — 리그 합산 때 같이 더해야 합니다. 없으면 0.
EXTRA = list(ROW_COLS) + ["고의4구_기회", "고의4구_득점권", "분석볼넷"]      # 12-05 리뷰 — 분석 볼넷(리그 벡터도 선수 벡터와 같게)
SHRINK_K = "공개본에서 뺌"          # 병살 · 야수선택 수축 강도 — 4번 노트북 2부 시험으로 고른 값(10-12, 목표 = 넘긴 표 전체 = 리그)
IBB_K = RUN_K["ibb"]   # 고의4구율 수축 강도 — 4번 노트북 2부 「주루 시험」의 항목별 k(10-12)

# 사구(HBP)는 `_3_engine.OUTCOMES` 의 12번째 결과로 따로 들어갑니다. 진루 규칙은
# 볼넷과 같지만(`outcome_transitions` 의 "BB"/"HBP" 분기) 타자의 능력으로는 다른
# 사건이라, 볼넷에 합치면 선수별 사구 성향이 사라집니다.
# 고의4구(IBB)·타격방해(CI)는 rates_from_counts 가 벡터에서 0 으로 두고, 희생 시도는
# excl 로 뺍니다(C1). 4루타는 HR 에서 4B 로 옮김(10-12). 고의4구는 AdvParams.ibb 로 재투입.
INCLUDE_HBP = True

# _3_baserun_actual.measure_fcroe() 결과를 여기 넣으면 그 시즌 실측 FC·ROE
# 파라미터를 씁니다. None 이면 AdvParams 기본값(3시즌 실측)을 쓰고,
# gidp / fc 는 어느 쪽이든 선수별 수축추정값이 덮어씁니다.
LEAGUE_FCROE = None


def _lgp():
    """LEAGUE_FCROE 에서 gidp·fc 를 뺀 리그 공통 파라미터.

    그 둘은 선수별 수축추정값(gidp_rates)이 덮어쓰므로 여기서 빼야
    `dataclasses.replace` 에 같은 키가 두 번 들어가지 않습니다.
    """
    return {k: v for k, v in (LEAGUE_FCROE or {}).items()
            if k not in ("gidp", "fc")}


def _cols(bat):
    """CNT + 있는 보조 열(EXTRA). 리그 합산·선수 행 어느 쪽에나 씁니다."""
    return CNT + [c for c in EXTRA if c in bat.columns]


def _rates(d, include_hbp=INCLUDE_HBP):
    return rates_from_counts(BB=d["BB"] + d.get("분석볼넷", 0), SO=d["SO"], GO=d["GO"], FO=d["FO"],      # 12-05 리뷰 — 2-0 · 3-0 · 3-1 고의4구 = 분석 볼넷
                             H1=d["H1"], H2=d["H2"], H3=d["H3"], HR=d["HR"],
                             H1i=d["H1i"], K1B=d["K1B"], FOi=d["FOi"],
                             HBP=d.get("HBP", 0) if include_hbp else 0,
                             IBB=d.get("IBB", 0) - d.get("분석볼넷", 0), CI=d.get("CI", 0),
                             excl=excl_from_row(d))[0]


def _model_pa(d, include_hbp=INCLUDE_HBP):
    """확률벡터가 세는 타석 수(분석타석). 사구를 넣으면 분모도 같이 늘어납니다."""
    n = sum(float(d[c]) for c in CNT if c not in ("HBP", "IBB", "CI"))
    n -= excl_pa(excl_from_row(d))          # 4루타는 옮길 뿐 타석에서 빠지지 않음
    n += float(d.get("분석볼넷", 0))                 # 12-05 리뷰 — 분석 볼넷은 확률벡터 타석에 들어감
    return n + (float(d.get("HBP", 0)) if include_hbp else 0.0)


def labels():
    """24상태 이름. s = 아웃*8 + pack(1루,2루,3루)."""
    out = []
    for s in range(N_STATE):
        o, b = divmod(s, 8)
        b1, b2, b3 = _bits(b)
        nm = "".join(x for x, f in (("1", b1), ("2", b2), ("3", b3)) if f) or "무주자"
        out.append(f"{o}사 {nm}")
    return out


def gidp_rates(bat, k=SHRINK_K):
    """선수별 병살·야수선택 성향 (수축).

    분모는 `병살상황 × 그 선수의 땅볼 비율` 입니다. `AdvParams.gidp` 가
    '병살 기회당 병살률'(≈0.10)이 아니라 **'병살 상황 땅볼 전체 중 병살 비율'**
    이기 때문입니다. STATIZ 가 보여주는 8.4% 를 넣으면 안 됩니다.
    ⚠️ GO 는 야수선택·땅볼 실책출루를 포함한 '땅볼 전체' 입니다.
    같은 분모로 `fc`(야수선택 비율)도 함께 냅니다 — 발 빠른 타자는 병살이
    야수선택으로 바뀌므로, fc 를 리그 평균으로 두면 그 차이가 '평범한
    땅볼아웃'(주자 2루)으로 새어 오히려 이득처럼 계산됩니다.
    """
    d = bat.copy()
    if "GBF" in d.columns and d.GBF.sum() > 0:
        d["병살분모"] = d.GBF.astype(float)      # 실측: 포스 상황 땅볼 전체
    else:                                        # GBF 열이 없으면 모델 추정
        # 분모는 확률벡터와 같은 타석 정의를 써야 합니다(사구 포함 여부 일치).
        d["_pa_model"] = d.apply(_model_pa, axis=1)
        d["병살분모"] = d.GDP_OPP * (d.GO / d._pa_model)
    lam = d.GDP.sum() / d.병살분모.sum()
    d["gidp"] = (d.GDP + k * lam) / (d.병살분모 + k)
    if "FCF" in d.columns:
        lam_fc = d.FCF.sum() / d.병살분모.sum()
        d["fc"] = (d.FCF + k * lam_fc) / (d.병살분모 + k)
    else:                                   # FCF 열이 없으면 기본값
        d["fc"] = AdvParams().fc
    # 고의4구율(B13): 1루 빈 득점권 타석당 고의4구. 타순 엔진 2부와 같은 수축(IBB_K).
    if "고의4구_기회" in d.columns and d["고의4구_기회"].sum() > 0:
        lam_ibb = d["고의4구_득점권"].sum() / d["고의4구_기회"].sum()
        d["ibb"] = ((d["고의4구_득점권"] + IBB_K * lam_ibb)
                    / (d["고의4구_기회"] + IBB_K))
        d.attrs["ibb_리그"] = float(lam_ibb)
    else:                                   # 고의4구 열이 없으면 기본값
        d["ibb"] = AdvParams().ibb
        d.attrs["ibb_리그"] = AdvParams().ibb
    return d, float(lam)


def league_value(bat, lam, iters=120, verbose=True):
    """리그 평균 타자 기준 24상태 기대득점 V(s)."""
    lg = _rates(bat[_cols(bat)].sum())
    lam_ibb = float(bat.attrs.get("ibb_리그", AdvParams().ibb))
    P = dataclasses.replace(AdvParams(), gidp=lam, ibb=lam_ibb, **_lgp())
    T, R = build_matrices(lg, P, OutsOR())
    V = np.zeros(N_STATE)
    for _ in range(iters):
        V = R + T[:, :N_STATE] @ V
    if verbose:
        print(f"리그 평균 타자 {len(bat)}명 합산 · gidp λ={lam:.3f} · ibb λ={lam_ibb:.3f}")
        print(f"  0사 무주자 {V[0]:.3f}점  1사 무주자 {V[8]:.3f}  2사 무주자 {V[16]:.3f}")
    return V, lg


def state_freq(pa):
    """24상태 실제 발생 빈도. 아웃카운트 요약의 가중치로 씁니다."""
    b = (pa.on_1b_occ.astype(bool).astype(int)
         + 2 * pa.on_2b_occ.astype(bool).astype(int)
         + 4 * pa.on_3b_occ.astype(bool).astype(int))
    s = pd.to_numeric(pa.outs, errors="coerce").fillna(0).astype(int) * 8 + b
    f = np.bincount(s[s < N_STATE], minlength=N_STATE).astype(float)
    return f


def player_gain(bat, V):
    """선수 × 24상태 이득 행렬 (점/타석, 리그 평균 타자 대비)."""
    rows, idx = [], []
    cols = _cols(bat)
    for _, r in bat.iterrows():
        P = dataclasses.replace(AdvParams(), gidp=float(r.gidp),
                                fc=float(r.get("fc", AdvParams().fc)),
                                ibb=float(r.get("ibb", AdvParams().ibb)),
                                **_lgp())
        T, R = build_matrices(_rates(r[cols]), P, OutsOR())
        rows.append(R + T[:, :N_STATE] @ V - V)
        idx.append(r["name"])
    return pd.DataFrame(rows, index=idx, columns=labels())


def by_outs(gain, freq, bat):
    """아웃카운트 요약 — 그 아웃카운트의 8개 주자상태를 실제 빈도로 가중."""
    g = gain.values
    cols = {}
    for o in range(3):
        sl = slice(o * 8, (o + 1) * 8)
        w = freq[sl] / freq[sl].sum()
        cols[f"{o}사"] = g[:, sl] @ w
    cols["전체"] = g @ (freq / freq.sum())
    t = pd.DataFrame(cols, index=gain.index).round(4)

    # 이적 선수는 팀별로 행이 나뉘어 이름이 중복됩니다. 타석 많은 쪽만 씁니다.
    info = (bat.sort_values("PA", ascending=False)
               .drop_duplicates("name", keep="first").set_index("name"))
    t.insert(0, "PA", info.PA.reindex(t.index).astype(int))
    t.insert(1, "OPS", info.OPS.reindex(t.index))
    t.insert(2, "HR", info.HR.reindex(t.index).astype(int))
    t.insert(3, "gidp", info.gidp.reindex(t.index).round(3))
    if "ibb" in info.columns:
        t.insert(4, "ibb", info.ibb.reindex(t.index).round(3))

    t["2사−0사"] = (t["2사"] - t["0사"]).round(4)
    t["0사순위"] = t["0사"].rank(ascending=False).astype(int)
    t["2사순위"] = t["2사"].rank(ascending=False).astype(int)
    t["순위변동"] = t["0사순위"] - t["2사순위"]      # +면 2사에 상대적으로 유리
    t["시즌환산"] = (t["전체"] * t.PA).round(3)
    return t.reset_index(names="타자").sort_values("전체", ascending=False)


def run_all(bat, pa, team="LG", season="", base_dir=".", top=None, verbose=True, keep=None):
    """리그 RE표 · 선수별 24상태 이득 · 아웃카운트 요약을 만들고 CSV 로 씁니다.

    `bat` 은 `_1_naver_batters.build()` 결과, `pa` 는 상태 빈도를 셀 타석 표
    (투구 CSV 또는 `_3_kbo_offense.pa_table` 결과 — 둘 다 on_*_occ 가 있으면 됩니다).
    ⚠️ bat 은 '리그 평균 타자'(V · 병살 λ · 고의4구 λ)의 바탕이므로 문턱 없이(min_pa=1) 넘기세요.
    타석 문턱으로 자른 bat 으로 평균을 내면 백업 · 신인 타석이 빠져 리그 평균이 올라갑니다.
    명단은 keep(선수 코드 집합, 예: `_1_qualify.codes(_1_qualify.batters(p, 2))`)으로 거릅니다.
    """
    bat, lam = gidp_rates(bat)
    V, lg = league_value(bat, lam, verbose=verbose)
    freq = state_freq(pa)

    tgt = bat[bat.team == team] if team else bat
    if keep is not None:             # 명단 문턱 — 리그 평균(V · λ)은 위에서 bat 전체로 냈습니다
        tgt = tgt[tgt["code"].astype(str).isin(set(keep))]
    if top:
        tgt = tgt.nlargest(top, "PA")
    gain = player_gain(tgt, V)
    outs = by_outs(gain, freq, bat)

    re_tab = pd.DataFrame({"상태": labels(), "리그기대득점": V.round(3),
                           "발생타석": freq.astype(int)})
    suf = f"_{season}" if season else ""
    os.makedirs(base_dir, exist_ok=True)
    files = {
        f"상태가치_리그RE{suf}.csv": re_tab,
        f"상태가치_아웃카운트_{team}{suf}.csv": outs,
        f"상태가치_24상태_{team}{suf}.csv": gain.round(4).reset_index(names="타자"),
    }
    for fn, t in files.items():
        t.to_csv(os.path.join(base_dir, fn), index=False, encoding="utf-8-sig")

    if verbose:
        print(f"\n{team} 타자 {len(tgt)}명 · 24상태 이득 산출")
        for c in ("0사", "1사", "2사"):
            top6 = outs.sort_values(c, ascending=False).타자.head(6).tolist()
            print(f"  {c} 상위: " + " > ".join(top6))
        print(f"\n{len(files)}개 파일 저장 — " + ", ".join(sorted(files)))
    return {"리그RE": re_tab, "아웃카운트": outs, "24상태": gain,
            "V": V, "빈도": freq, "gidp_리그": lam,
            "ibb_리그": float(bat.attrs.get("ibb_리그", AdvParams().ibb))}

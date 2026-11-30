"""
선구안 (Plate Discipline)
=========================
투구 단위 트래킹 데이터에서 타자의 선구안을 계산합니다.

    import _2_plate_discipline as PD
    t = PD.build(d, season="2026")      # 타자별 표
    PD.report(d, season="2026", team="LG")

왜 볼/스트라이크 비율이 선구안이 아닌가
--------------------------------------
스트레이트 볼넷은 투수가 제구를 못 한 결과이지 타자가 잘 본 게 아닙니다.
가만히 서 있기만 해도 볼넷이 쌓이므로, 볼 비율은 타자의 능력과 투수의
제구가 뒤섞인 값입니다.

타자의 판단만 떼어내려면 **투수가 던진 곳**을 기준으로 나눠야 합니다.

    존 밖 공에 휘둘렀는가   -> 선구안 실패      (O-Swing%)
    존 안 공에 휘둘렀는가   -> 적극성          (Z-Swing%)

존 밖 공은 안 휘두르는 게 정답이고 존 안 공은 휘두르는 게 정답이므로,
둘의 차이가 곧 '칠 공과 안 칠 공을 가르는 능력'입니다.

    Disc = Z-Swing% - O-Swing%

O-Swing% 만 보면 함정이 있습니다. 칠 공도 안 치는 소극적 타자가 낮게
나오기 때문입니다. Disc 는 그런 타자를 걸러냅니다 — 안 휘둘러서 O-Swing
이 낮아도 Z-Swing 이 같이 낮으면 차이가 안 벌어집니다.

헛스윙은 어떻게 다루는가
-----------------------
헛스윙을 한 덩어리로 세면 두 가지 다른 능력이 섞입니다.

    존 밖 헛스윙  ->  애초에 휘두르지 말았어야 할 공. 선구안 문제.
                     O-Swing% 에 이미 반영되므로 따로 세지 않습니다.
    존 안 헛스윙  ->  휘두른 판단은 옳았고 못 맞힌 것. 컨택 문제.
                     Z-Contact% 로 잡습니다.

그래서 이 모듈은 헛스윙을 존 안팎으로 갈라 서로 다른 지표에 넣습니다.
SwStr%(전체 헛스윙 비율)는 둘이 합쳐진 값이라 참고용입니다.

헛스윙+ (11-16 사용자) — 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`). 원래 지표 옆에 '+' 지표를 같이 둡니다:
    O-Contact+% · Z-Contact+%  스윙 중 헛스윙+ 가 아닌 공(빗맞은 타구도 못 맞힌 것으로 셈)
    SwStr+%                    전체 투구 중 헛스윙+

존 판정
-------
규칙 <용어의 정의> STRIKE ZONE 은 공의 일부라도 존을 통과하면 스트라이크
입니다. 그래서 플레이트 반폭과 존 상하단에 공 반지름을 더합니다.

    |plate_x| <= 0.7083 + 0.1225
    bottom_sz - 0.1225 <= plate_z <= top_sz + 0.1225

top_sz / bottom_sz 는 타자별 실측입니다(2026 기준 레이예스 3.57 /
김지찬 3.02, 146종). 키 보정이 이미 들어가 있으므로 그대로 씁니다.

번트를 빼는 이유
---------------
번트파울·번트헛스윙은 작전 수행이지 타자의 구질 판단이 아닙니다. 넣으면
번트를 많이 대는 타자가 부당하게 손해를 봅니다. 2026 기준 683구(0.4%).
"""

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _2_popup as PP

# 플레이트 반폭과 공 반지름 (ft). 수집기와 같은 값입니다.
PLATE_HALF = 0.7083
BALL_R = 0.1225

# pitch_result 로 스윙 여부를 판정합니다.
#   볼 / 스트라이크        -> 안 휘두름 (스트라이크는 루킹)
#   타격 / 파울 / 헛스윙   -> 휘두름
SWING = ("타격", "파울", "헛스윙")
WHIFF = ("헛스윙",)
BUNT = ("번트파울", "번트헛스윙")

RATE_COLS = ["Zone%", "O-Swing%", "Z-Swing%", "Disc",
             "O-Contact%", "Z-Contact%", "SwStr%", "O-Contact+%", "Z-Contact+%", "SwStr+%"]
SHOW = ["타자", "팀", "투구"] + RATE_COLS

# 낮을수록 좋은 지표. 순위·백분위를 낼 때 정렬 방향이 반대입니다.
LOWER_BETTER = {"O-Swing%", "SwStr%", "SwStr+%"}

# 비교 기준 (MLB 근년 평균). KBO 값이 여기서 크게 벗어나면 존 판정이나
# 스윙 판정을 의심해야 합니다.
MLB_REF = {"Zone%": 48, "O-Swing%": 31, "Z-Swing%": 67,
           "O-Contact%": 60, "Z-Contact%": 85, "SwStr%": 11}


def _pct(a, b):
    return (a / b.replace(0, np.nan) * 100).round(2)


def pitches(p, season=None, teams=None, verbose=True):
    """투구 df -> 선구안 계산용 투구 df. zone/swing/whiff 컬럼을 붙입니다."""
    d = p
    if season is not None:
        s = [season] if isinstance(season, str) else list(season)
        d = d[d.season.astype(int).astype(str).isin([str(x) for x in s])]
    if teams:
        d = d[d.bat_team.isin([teams] if isinstance(teams, str) else list(teams))]
    d = d.copy()

    n0 = len(d)
    d = d[~d.pitch_result.isin(BUNT)]
    d = d.dropna(subset=["plate_x", "plate_z", "top_sz", "bottom_sz"])
    if verbose:
        print(f"투구 {n0:,} → 분석 {len(d):,}  "
              f"(번트·트래킹 결측 {n0 - len(d):,} 제외)")

    ok_x = d.plate_x.abs() <= PLATE_HALF + BALL_R
    ok_z = ((d.plate_z >= d.bottom_sz - BALL_R)
            & (d.plate_z <= d.top_sz + BALL_R))
    d["zone"] = (ok_x & ok_z).values
    d["swing"] = d.pitch_result.isin(SWING).values
    d["whiff"] = d.pitch_result.isin(WHIFF).values
    d["whiff_p"] = d.whiff.values | PP.popup(d)          # 11-16 — 헛스윙+ (헛스윙 + 빗맞은 타구)

    # 수집기가 넣어둔 in_zone 과 대조합니다. 같은 식이므로 일치해야 정상이고,
    # 어긋나면 수집기와 이 모듈 중 한쪽의 존 정의가 바뀐 것입니다.
    if verbose and "in_zone" in d.columns:
        iz = pd.to_numeric(d.in_zone, errors="coerce")
        m = iz.notna()
        if m.any():
            agree = (iz[m].astype(bool) == d.zone[m]).mean() * 100
            print(f"수집기 in_zone 과 일치율 {agree:.2f}%"
                  + ("" if agree > 99.9 else "   ⚠ 존 정의가 어긋났습니다"))
    return d


def build(p, season=None, teams=None, by="code+team", verbose=True):
    """타자별 선구안 표.

    by  "code+team" 소속별로 분리 (기본) / "code" 이적 합산

    신원은 이름이 아니라 네이버 선수 코드입니다. 이름으로 묶으면 같은 팀
    동명이인이 한 행으로 합쳐집니다.

    컬럼
        투구                      분석 대상 투구 수
        Zone%                     투수가 존에 넣은 비율.
                                  타자 능력이 아니라 '어떻게 상대받았나'입니다.
                                  무서운 타자일수록 낮게 나옵니다.
        O-Swing%                  존 밖 스윙 / 존 밖 투구.  낮을수록 좋음
        Z-Swing%                  존 안 스윙 / 존 안 투구
        Disc                      Z-Swing% - O-Swing%.  높을수록 좋음
        O-Contact%                존 밖 스윙 중 맞힌 비율 (커트 능력)
        Z-Contact%                존 안 스윙 중 맞힌 비율 (컨택 능력)
        SwStr%                    전체 투구 중 헛스윙 비율.  낮을수록 좋음
    """
    d = pitches(p, season=season, teams=teams, verbose=verbose)

    d["Zp"] = d.zone
    d["Op"] = ~d.zone
    d["Zs"] = d.zone & d.swing
    d["Os"] = (~d.zone) & d.swing
    d["Zw"] = d.zone & d.whiff
    d["Ow"] = (~d.zone) & d.whiff
    d["Zwp"] = d.zone & d.whiff_p
    d["Owp"] = (~d.zone) & d.whiff_p

    d["batter_code"] = _nc.code_str(d.batter_code).values
    d = d[d.batter_code != ""]

    key = ["batter_code", "bat_team"] if by == "code+team" else ["batter_code"]
    t = (d.groupby(key)
           .agg(투구=("swing", "size"),
                Zp=("Zp", "sum"), Op=("Op", "sum"),
                Zs=("Zs", "sum"), Os=("Os", "sum"),
                Zw=("Zw", "sum"), Ow=("Ow", "sum"),
                Zwp=("Zwp", "sum"), Owp=("Owp", "sum"))
           .reset_index())

    t["Zone%"] = _pct(t.Zp, t.투구)
    t["O-Swing%"] = _pct(t.Os, t.Op)
    t["Z-Swing%"] = _pct(t.Zs, t.Zp)
    t["O-Contact%"] = _pct(t.Os - t.Ow, t.Os)
    t["Z-Contact%"] = _pct(t.Zs - t.Zw, t.Zs)
    t["SwStr%"] = _pct(t.Zw + t.Ow, t.투구)
    t["Disc"] = (t["Z-Swing%"] - t["O-Swing%"]).round(2)
    t["O-Contact+%"] = _pct(t.Os - t.Owp, t.Os)
    t["Z-Contact+%"] = _pct(t.Zs - t.Zwp, t.Zs)
    t["SwStr+%"] = _pct(t.Zwp + t.Owp, t.투구)

    t["타자"] = t.batter_code.map(_nc.labels(d, "batter")).fillna("?")
    if "bat_team" in t.columns:
        t = t.rename(columns={"bat_team": "팀"})
    else:
        recent = d.sort_values("game_date").groupby("batter_code").bat_team.last()
        t["팀"] = t.batter_code.map(recent)

    if verbose:
        print(f"타자 {len(t)}명")
    return t.sort_values("투구", ascending=False).reset_index(drop=True)


def league(p, season=None, verbose=True):
    """리그 총계. 개별 타자가 다 맞아도 총계가 이상하면 계통 오차입니다."""
    d = pitches(p, season=season, verbose=False)
    Zp = int(d.zone.sum())
    Op = int((~d.zone).sum())
    Zs = int((d.zone & d.swing).sum())
    Os = int(((~d.zone) & d.swing).sum())
    Zw = int((d.zone & d.whiff).sum())
    Ow = int(((~d.zone) & d.whiff).sum())
    Zwp = int((d.zone & d.whiff_p).sum())
    Owp = int(((~d.zone) & d.whiff_p).sum())
    out = {
        "Zone%": round(Zp / (Zp + Op) * 100, 2),
        "O-Swing%": round(Os / Op * 100, 2),
        "Z-Swing%": round(Zs / Zp * 100, 2),
        "O-Contact%": round((Os - Ow) / Os * 100, 2),
        "Z-Contact%": round((Zs - Zw) / Zs * 100, 2),
        "SwStr%": round((Zw + Ow) / len(d) * 100, 2),
    }
    out["Disc"] = round(out["Z-Swing%"] - out["O-Swing%"], 2)
    out["O-Contact+%"] = round((Os - Owp) / Os * 100, 2)
    out["Z-Contact+%"] = round((Zs - Zwp) / Zs * 100, 2)
    out["SwStr+%"] = round((Zwp + Owp) / len(d) * 100, 2)
    if verbose:
        print(f"{'지표':12s}{'KBO':>8}{'MLB 참고':>10}{'차':>8}")
        for k, v in out.items():
            ref = MLB_REF.get(k)
            print(f"{k:12s}{v:>8}" +
                  (f"{ref:>10}{v - ref:>+8.3f}" if ref is not None else ""))
    return out


def percentile(t, min_pitch=300):
    """리그 내 백분위(0~100, 높을수록 상위). 낮을수록 좋은 지표는 뒤집습니다."""
    q = t[t.투구 >= min_pitch].copy()
    for c in RATE_COLS:
        # rank(ascending=True) 는 '작은 값에 낮은 순위'입니다.
        #   높을수록 좋은 지표(Disc 등)  -> ascending=True  (큰 값이 상위)
        #   낮을수록 좋은 지표(O-Swing%) -> ascending=False (작은 값이 상위)
        q[c + "_pct"] = (q[c].rank(pct=True,
                                   ascending=c not in LOWER_BETTER) * 100).round(0)
    return q


def report(p, season="2026", team=None, min_pitch=300, top=20):
    """리그 순위 + 지정 팀 전원."""
    print("=" * 78)
    print(f"{season} 리그 총계")
    print("=" * 78)
    league(p, season=season)

    t = build(p, season=season, verbose=True)
    q = t[t.투구 >= min_pitch]
    print(f"\n순위표 대상: 투구 {min_pitch} 이상 {len(q)}명 "
          f"(전체 {len(t)}명)")

    print(f"\n{'=' * 78}\n판별력 Disc 상위 {top}  —  칠 공은 치고 안 칠 공은 참는 능력")
    print("=" * 78)
    print(q.nlargest(top, "Disc")[SHOW].to_string(index=False))

    print(f"\n{'=' * 78}\n선구안 O-Swing% 낮은 순 {top}  —  존 밖 공에 안 속은 타자")
    print("=" * 78)
    print(q.nsmallest(top, "O-Swing%")[SHOW].to_string(index=False))

    print(f"\n{'=' * 78}\nO-Swing% 높은 순 10  —  존 밖 공에 잘 속는 타자")
    print("=" * 78)
    print(q.nlargest(10, "O-Swing%")[SHOW].to_string(index=False))

    if team:
        print(f"\n{'=' * 78}\n{team} 전원 (Disc 순)")
        print("=" * 78)
        sub = t[t.팀 == team].sort_values("Disc", ascending=False)
        print(sub[SHOW].to_string(index=False))

        pc = percentile(t, min_pitch)
        pc = pc[pc.팀 == team]
        if len(pc):
            print(f"\n{team} 리그 백분위 (100 = 리그 최고)")
            cols = ["O-Swing%", "Z-Swing%", "Disc", "Z-Contact%", "SwStr%", "Z-Contact+%", "SwStr+%"]
            show = pc[["타자", "투구"] + [c + "_pct" for c in cols]]
            show.columns = ["타자", "투구"] + cols
            print(show.sort_values("Disc", ascending=False).to_string(index=False))
    return t

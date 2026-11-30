"""
보정 잔루 (Weighted LOB)
========================
잔루를 사람 수가 아니라 **그 주자가 득점했을 확률**로 잽니다.

    import _3_wlob as WL
    WL.report(d, season="2026", team="LG")

방식
----
잔루로 남은 주자 하나하나에 대해, **그 주자가 출루한 시점의 상태**로 값을
매기고 그대로 고정합니다. 뒤에 진루해도 값은 바뀌지 않습니다.

    값 = P(이 주자가 결국 홈을 밟는다 | 출루 시점 아웃카운트, 선 베이스)

2026-05-17 LG 3회가 이 방식의 전형입니다.

    볼넷          -> 주자① 출루.  무사 1루   -> 값 확정
    헛스윙 삼진    -> 1사
    3루수 땅볼     -> 2사
    스트레이트 볼넷 -> 주자② 출루.  2사 1루   -> 값 확정
    유격수 땅볼    -> 3아웃. 둘 다 잔루

    보정 잔루 = P(무사 1루) + P(2사 1루)

주자①이 그 사이 2루로 갔더라도 무사 1루 값을 그대로 씁니다. 평가 대상이
'이닝의 마지막 상태' 가 아니라 '그 주자를 내보낸 시점의 기회' 이기 때문입니다.

확률 테이블
----------
**실측**입니다. 출루한 주자 전원을 (출루 시점 아웃, 선 베이스) 로 묶고, 그
중 몇 %가 실제로 득점했는지를 셉니다.

    P(득점 | 무사 1루) ≈ 0.40   무사에 1루로 나간 주자 10명 중 4명이 홈을 밟음

팀별로 만드는 것이 기본입니다. 자기 팀 뒤 타순이 얼마나 불러들이는지가
반영되므로 '우리 기준으로 이 잔루가 얼마짜리였나' 가 나옵니다.
표본이 얇은 칸은 리그 값으로 메웁니다.

⚠️ 이 값은 '적어도 1점 날 확률' 과 다릅니다
-------------------------------------------
흔히 쓰는 득점확률표(무사 1루 ≈ 0.44)는 **팀이 그 이닝에 1점 이상 낼 확률**
입니다. 여기서 쓰는 값은 **그 주자 본인이 득점할 확률**이라 더 낮습니다
(무사 1루 ≈ 0.40). 뒤에 나온 타자가 홈런을 쳐서 점수가 나도, 그 주자가
아니라 다른 주자가 득점했다면 여기서는 실패로 셉니다.

출루 시점의 정의
---------------
아웃카운트는 **그 타석이 끝난 뒤** 값입니다. 야수선택으로 출루하면 그
플레이에서 아웃이 하나 늘어나므로, 1사에서 야수선택 출루는 `2사 1루` 가
됩니다. 볼넷·안타는 아웃이 늘지 않아 그대로입니다.

선 베이스는 타격 결과로 정합니다.

    1루  볼넷 · 사구 · 고의4구 · 단타 · 내야안타 · 실책출루 · 야수선택 · 낫아웃출루 · 타격방해
    2루  2루타
    3루  3루타

홈런은 즉시 득점이라 주자가 아니므로 제외합니다.

주자 추적과 출루·잔루 정의 (`_3_reach_runs` 와 같음)
--------------------------------------------------
주자는 `_3_reach_runs.track` 하나로 따라갑니다(투구 순서대로, 대주자 교체를 이어
붙여 처음 나간 타자 몫으로). 10부와 11부의 출루·득점·잔루 수가 같습니다.

  출루 아님   땅볼·실책·야수선택 등으로 나갔는데 그 플레이에서 3아웃이 나 이닝이
             끝난 경우(2사 1루 '유격수 앞 땅볼로 출루' 처럼). 안타·볼넷·사구로 나간
             뒤 같은 플레이에서 3아웃이면 출루이고 잔루 — 아웃카운트 3 이라 값은 0.
  지워짐      타자의 타구로 루상에서 아웃(병살타 · 땅볼·야수선택 포스/태그). 잔루 아님.
  잔루        이닝이 끝날 때 남은 주자 + **주루 아웃**(도루실패·견제사·폭투/포일 사이
             진루실패·주루사) — 주루 아웃은 언제 죽었든 잔루.
"""

import numpy as np
import pandas as pd

import _3_reach_runs as _RR

# 출루 시 서게 되는 베이스
BASE_OF = {"1B": 1, "1Bi": 1, "BB": 1, "HBP": 1, "IBB": 1, "ROE": 1,
           "FC": 1, "CI": 1, "2B": 2, "3B": 3}
# 낫아웃 출루는 evt 가 SO 이므로 따로 잡습니다 (d3k_reached).

STATE_LABEL = {(0, 1): "무사 1루", (0, 2): "무사 2루", (0, 3): "무사 3루",
               (1, 1): "1사 1루", (1, 2): "1사 2루", (1, 3): "1사 3루",
               (2, 1): "2사 1루", (2, 2): "2사 2루", (2, 3): "2사 3루",
               # 안타·볼넷·사구로 나간 플레이에서 3아웃 — 출루·잔루지만 득점 기회 없음(값 0)
               (3, 1): "3아웃 1루", (3, 2): "3아웃 2루", (3, 3): "3아웃 3루"}


def runners(d, season=None, verbose=True):
    """출루한 주자 하나 = 한 행. 추적은 `_3_reach_runs.track`(전 팀).

    반환 컬럼
        half_id 팀 이닝 half 타자 아웃 베이스 상태 득점 지워짐 잔루 세부 잘림
        아웃      출루한 플레이가 끝난 뒤 아웃카운트(0~3)
        베이스    선 베이스 (1/2/3)
        득점      그 주자가 그 이닝에 홈을 밟았나 (대주자가 밟아도 처음 나간 타자 몫)
        지워짐    타자의 타구로 아웃(병살타 · 땅볼·야수선택) — 잔루도 득점도 아님
        잔루      득점도 지워짐도 아님 — 이닝 종료 때 남음 + 주루 아웃(도루실패·견제사·
                 진루실패·주루사). 세부 열에 갈래
        잘림      경기가 끝나며 3아웃 전에 잘린 반이닝(끝내기·강우 콜드)
    """
    raw, H, A, _pa = _RR.track(d, season=season, team=None, verbose=False)
    T, X = _RR.classify(raw)
    t = pd.DataFrame({
        "half_id": T.game_id.astype(str) + "_" + T.이닝.astype(str) + "_" + T.half.astype(str),
        "game_id": T.game_id, "팀": T.팀, "이닝": T.이닝, "half": T.half, "타자": T.타자,
        "아웃": T.아웃.astype(int), "베이스": T.베이스.astype(int),
        "득점": (T.결과 == "득점").astype(int), "지워짐": (T.결과 == "지워짐").astype(int),
        "잔루": (T.결과 == "잔루").astype(int), "세부": T.세부,
        "잘림": T.잘린반이닝.astype(bool)})
    t["상태"] = [STATE_LABEL[(o, b)] for o, b in zip(t.아웃, t.베이스)]
    if verbose and len(t):
        print(f"출루 주자 {len(t):,}  득점 {int(t.득점.sum()):,} "
              f"({t.득점.mean()*100:.2f}%)  지워짐 {int(t.지워짐.sum()):,}  "
              f"잔루 {int(t.잔루.sum()):,} (그중 주루 아웃 {int(t.세부.isin(_RR.RUNOUT_KINDS).sum()):,})  "
              f"· 출루 아님(3아웃 동시) {len(X):,}  · 이름 못 찾은 기록 {len(A)}")
    return t


def score_table(t, team=None, min_n=30, league_fill=None, verbose=True):
    """P(그 주자가 득점) — 출루 시점 상태별 실측."""
    q = t[~t.잘림 & (t.아웃 < 3)]
    if team:
        q = q[q.팀 == team]
    g = (q.groupby(["아웃", "베이스"])
           .agg(N=("득점", "size"), 득점=("득점", "sum")).reset_index())
    g["P"] = (g.득점 / g.N).round(4)
    g["표본부족"] = g.N < min_n
    if league_fill is not None:
        m = league_fill.set_index(["아웃", "베이스"]).P
        bad = g.표본부족
        g.loc[bad, "P"] = [m.get((o, b), np.nan) for o, b
                           in zip(g.loc[bad, "아웃"], g.loc[bad, "베이스"])]
        if verbose and bad.any():
            print(f"  {team or '리그'}: 표본 {min_n} 미만 {int(bad.sum())}칸을 "
                  f"리그 값으로 보정")
    g["상태"] = [STATE_LABEL[(o, b)] for o, b in zip(g.아웃, g.베이스)]
    return g[["아웃", "베이스", "상태", "N", "득점", "P", "표본부족"]]


def matrix(g):
    """3×3 표로."""
    m = g.pivot_table(index="아웃", columns="베이스", values="P")
    m.columns = [f"{c}루" for c in m.columns]
    m.index = [f"{i}사" if i else "무사" for i in m.index]
    return m


def weighted(t, tables):
    """잔루 주자에 값을 매깁니다. tables: {팀: score_table} 또는 {"__league__": ...}"""
    def p_of(team, o, b):
        g = tables.get(team, tables.get("__league__"))
        s = g[(g.아웃 == o) & (g.베이스 == b)]
        return float(s.P.iloc[0]) if len(s) else np.nan

    t = t.copy()
    t["값"] = [0.0 if o >= 3 else p_of(tm, o, b) for tm, o, b in zip(t.팀, t.아웃, t.베이스)]
    t["보정잔루"] = np.where(t.잔루 == 1, t.값, 0.0)
    return t


def by_game(t, team=None):
    """경기 × 팀 단위 보정 잔루."""
    q = t if team is None else t[t.팀 == team]
    g = (q.groupby(["game_id", "팀"])
           .agg(출루=("잔루", "size"), 잔루=("잔루", "sum"),
                득점=("득점", "sum"),
                보정잔루=("보정잔루", "sum")).reset_index())
    g["보정잔루"] = g.보정잔루.round(3)
    g["잔루당"] = (g.보정잔루 / g.잔루.replace(0, np.nan)).round(3)
    return g.sort_values("보정잔루", ascending=False).reset_index(drop=True)


def by_team(t):
    g = (t.groupby("팀")
           .agg(출루=("잔루", "size"), 잔루=("잔루", "sum"),
                득점=("득점", "sum"), 보정잔루=("보정잔루", "sum")).reset_index())
    g["보정잔루"] = g.보정잔루.round(3)
    g["잔루당"] = (g.보정잔루 / g.잔루).round(3)
    g["잔루율%"] = (g.잔루 / g.출루 * 100).round(2)
    g["득점률%"] = (g.득점 / g.출루 * 100).round(2)
    return g.sort_values("보정잔루", ascending=False).reset_index(drop=True)


def by_state(t):
    """어느 상태의 잔루가 가장 비쌌나."""
    q = t[t.잔루 == 1]
    g = (q.groupby(["아웃", "베이스", "상태"])
           .agg(잔루=("값", "size"), 값=("값", "mean"),
                보정잔루=("보정잔루", "sum")).reset_index())
    g["값"] = g.값.round(3)
    g["보정잔루"] = g.보정잔루.round(3)
    return g.sort_values("보정잔루", ascending=False)[
        ["상태", "잔루", "값", "보정잔루"]]


def game_detail(t, game_id, team=None):
    """한 경기의 주자 전원. 손으로 만든 표와 맞춰볼 때 씁니다."""
    q = t[t.game_id == game_id]
    if team:
        q = q[q.팀 == team]
    c = ["이닝", "half", "팀", "타자", "상태", "득점", "지워짐", "잔루", "세부",
         "값", "보정잔루"]
    return q.sort_values(["half", "이닝"])[c]


def report(d, season="2026", team="LG", min_n=30, table="team", top=20):
    t = runners(d, season=season)

    lg = score_table(t, min_n=min_n, verbose=False)
    print("\n" + "=" * 68); print("① P(그 주자가 득점) — 리그 실측")
    print("=" * 68)
    print(matrix(lg).round(3).to_string())
    print("\n표본")
    print(lg.pivot_table(index="아웃", columns="베이스", values="N").to_string())

    tabs = {}
    if table == "team":
        for tm in sorted(t.팀.dropna().unique()):
            tabs[tm] = score_table(t, team=tm, min_n=min_n, league_fill=lg,
                                   verbose=False)
        print(f"\n{team} (팀 실측 · 표본 부족 칸은 리그 보정)")
        print(matrix(tabs[team]).round(3).to_string())
        print(f"\n{team} − 리그")
        print((matrix(tabs[team]) - matrix(lg)).round(3).to_string())
    else:
        tabs["__league__"] = lg
        print("\n→ 리그 테이블로 전 팀을 잽니다 (팀 간 비교 가능)")

    raw = t
    t = weighted(raw, tabs)
    # 여러 팀을 한 표에 놓는 ② ③ 은 리그 확률표로 잽니다. 자기 팀 표로 재면 기준이 팀마다
    # 달라(잘 불러들이는 팀일수록 같은 잔루가 비싸게 잡힘) 비교가 안 됩니다.
    tc = t if table != "team" else weighted(raw, {"__league__": lg})

    print("\n" + "=" * 68); print("② 팀별 보정 잔루 (리그 확률표 기준 · 팀 간 비교 가능)")
    print("=" * 68)
    print(by_team(tc).to_string(index=False))

    print("\n" + "=" * 68); print("③ 상태별 — 어느 잔루가 비쌌나 (리그 확률표 기준)")
    print("=" * 68)
    print(by_state(tc).to_string(index=False))

    basis = f"{team} 확률표" if table == "team" else "리그 확률표"
    print("\n" + "=" * 68); print(f"④ 보정 잔루가 큰 경기 {top} ({team} · {basis} 기준)")
    print("=" * 68)
    print(by_game(t, team=team).head(top).to_string(index=False))
    return t, tabs

"""
진루 포함 타석당 출루 (ABI)
===========================

    ABI = (루타 + 진루) / 타석

분모는 **공식 타석(PA)** 입니다 — 사구·고의4구·희생번트·희생플라이·
실책출루를 모두 포함합니다. 엔진이 쓰는 9개 결과 합(PA_model)이 아닙니다.

  루타  본인 타격의 총루타 (1B=1, 2B=2, 3B=3, HR=4)
  진루  ① 자기 타석에서 주자들이 진루한 베이스 수   -> 타자 크레딧
        ② 자기가 주자일 때 도루로 진루한 베이스 수  -> 주자 크레딧

크레딧 분배
-----------
같은 진루를 타자와 주자 양쪽에 주면 중복이므로 하나에만 줍니다.

    도루/도루자          -> 주자 본인
    타격에 의한 진루      -> 타자
    폭투·포일·실책·보크   -> 아무에게도 주지 않음 (누구의 공로도 아님)
    주자 아웃            -> 0 (감점하지 않음)

베이스 수는 도착 - 출발입니다. 홈인은 도착 4.
    1루주자 -> 3루   = 2
    2루주자 -> 홈    = 2
    3루주자 -> 홈    = 1

데이터
------
runner_moves  (type=24) 득점·장거리 진루
runner_events (type=14) 밀려난 진루·도루·폭투
둘 다 봐야 합니다 — 단타 시 1루주자의 3루 진루가 14 에 60% 들어 있습니다.

주자 정체는 on_1b/2b/3b 의 타순 번호로 특정합니다(baserun_actual 과 동일).
"""

import pandas as pd

from _3_baserun_actual import build_pa_table, attach_runners
from _1_outcomes import parse_move
import _1_qualify as _q

TB_OF = {"1B": 1, "1Bi": 1, "2B": 2, "3B": 3, "HR": 4}

# parse_move 는 (출발, 이름, 도착, 종류) 를 반환합니다.
#   종류: 'steal'(도루) | 'neutral'(폭투·포일·실책) | 'bat'(타격에 의한 진루)


def collect(pa):
    """타석별로 타자 크레딧 진루와 주자 도루 진루를 모은다.

    키는 (이름, 팀) 입니다. 이름만 쓰면 트레이드 선수나 동명이인의 값이
    여러 팀에 같은 값으로 복사됩니다.
    """
    bat_adv = {}          # (타자, 팀) -> 주자를 진루시킨 베이스 수
    steal_adv = {}        # (주자, 팀) -> 도루로 번 베이스 수
    neutral = 0

    for r in pa.itertuples():
        texts = []
        for col in ("runner_moves", "runner_events"):
            v = getattr(r, col, "")
            if isinstance(v, str) and v:
                texts.append(v)
        if not texts:
            continue
        for t in texts:
            for part in t.split(" | "):
                got = parse_move(part)
                if got is None:
                    continue
                frm, name, to, kind = got
                bases = to - frm
                team = getattr(r, "bat_team", None)
                if kind == "steal":
                    k = (name, team)
                    steal_adv[k] = steal_adv.get(k, 0) + bases
                elif kind == "bat":
                    b = r.batter
                    if isinstance(b, str) and b:
                        k = (b, team)
                        bat_adv[k] = bat_adv.get(k, 0) + bases
                else:
                    neutral += bases
    return bat_adv, steal_adv, neutral


def build(p, min_pa=100, verbose=True):
    """선수별 ABI 표.

    반환 컬럼
        PA        타석 (9개 결과의 합)
        TB        본인 루타
        진루_타자  자기 타석에서 주자를 진루시킨 베이스 수
        진루_도루  자기가 주자일 때 도루로 번 베이스 수
        진루      두 항목의 합
        ABI       (TB + 진루) / PA
        TB/PA     비교용 — 진루를 빼면 얼마나 되는가

    min_pa: 숫자면 (이름, 팀) 줄마다 그 타석 이상. `_1_qualify.PerGame(m)` 이면 규정타석(완화) —
            그 기간 합계 타석 ≥ 마지막 소속 팀 경기수 × m 인 선수의 줄(팀마다)만.
    """
    pa = attach_runners(build_pa_table(p))
    bat_adv, steal_adv, neutral = collect(pa)

    # 루타는 9개 결과에서, 타석은 결과가 기록된 모든 타석에서 센다.
    # 분모는 공식 타석(PA) — 사구·희생번트·희생플라이·실책출루 포함.
    ok = pa[pa["outcome"].notna()].copy()
    ok["TB"] = ok["outcome"].map(TB_OF).fillna(0).astype(int)
    tb = (ok.groupby(["batter", "bat_team"])["TB"].sum()
            .reset_index().rename(columns={"batter": "name", "bat_team": "team"}))

    allpa = pa[pa["pa_result"].fillna("") != ""]
    g = (allpa.groupby(["batter", "bat_team"]).size()
              .reset_index(name="PA")
              .rename(columns={"batter": "name", "bat_team": "team"}))
    g = g.merge(tb, on=["name", "team"], how="left").fillna({"TB": 0})
    g["TB"] = g["TB"].astype(int)

    key = list(zip(g["name"], g["team"]))
    g["진루_타자"] = [bat_adv.get(k, 0) for k in key]
    g["진루_도루"] = [steal_adv.get(k, 0) for k in key]
    g["진루"] = g["진루_타자"] + g["진루_도루"]
    g["ABI"] = ((g.TB + g.진루) / g.PA).round(3)
    g["TB/PA"] = (g.TB / g.PA).round(3)
    g["진루/PA"] = (g.진루 / g.PA).round(3)

    keep = _q.mask_name(g, p, min_pa, "name", "team") if _q.is_rule(min_pa) else g.PA >= min_pa
    g = g[keep].sort_values("ABI", ascending=False).reset_index(drop=True)

    if verbose:
        tot_tb, tot_adv, tot_pa = g.TB.sum(), g.진루.sum(), g.PA.sum()
        print(f"선수 {len(g)}명  타석 {tot_pa:,}")
        print(f"  루타 {tot_tb:,}  진루 {tot_adv:,} "
              f"(타자 {g.진루_타자.sum():,} / 도루 {g.진루_도루.sum():,})")
        print(f"  제외된 중립 진루(폭투·포일·실책) {neutral:,} 베이스")
        print(f"  리그 ABI {(tot_tb + tot_adv) / tot_pa:.3f}"
              f"   (TB/PA {tot_tb / tot_pa:.3f})")
    return g


def compare(g, n=15):
    """ABI 상위와 TB/PA 상위를 나란히. 진루가 순위를 얼마나 바꾸는가."""
    a = g.nlargest(n, "ABI")[["name", "team", "PA", "ABI"]].reset_index(drop=True)
    b = g.nlargest(n, "TB/PA")[["name", "team", "TB/PA"]].reset_index(drop=True)
    out = pd.concat([a.add_prefix("ABI_"), b.add_prefix("TB_")], axis=1)
    out.index += 1
    return out


def team_table(g):
    """팀별 합계."""
    t = g.groupby("team").agg(
        선수=("name", "size"), PA=("PA", "sum"), TB=("TB", "sum"),
        진루_타자=("진루_타자", "sum"), 진루_도루=("진루_도루", "sum")).reset_index()
    t["진루"] = t.진루_타자 + t.진루_도루
    t["ABI"] = ((t.TB + t.진루) / t.PA).round(3)
    t["TB/PA"] = (t.TB / t.PA).round(3)
    return t.sort_values("ABI", ascending=False).reset_index(drop=True)

"""
주자 진루 실측 (선수별)
=======================
on_1b/on_2b/on_3b 는 0=빈 베이스, 1~9=그 베이스에 있는 주자의 타순 번호.
따라서 주자 정체는 '그 시점까지 그 타순으로 가장 최근에 타석에 선 선수'로
특정됩니다. 이닝 재구성도 도루 보정도 필요 없습니다.

대타·대주자가 있어 타순 자리당 여러 선수가 나오므로(실측 24%),
경기 단위가 아니라 타석 시점 기준으로 매핑합니다. 대주자는 타석에 서지 않으므로
subs 의 'N루주자 A : 대주자 B (으)로 교체' 를 따라 그 자리의 주자를 B 로 바꿉니다
(attach_runners) — 대주자가 뛴 진루·도루 기회는 대주자 몫입니다.

산출 항목 (engine.AdvParams 와 같은 이름)
    s1_to3    외야단타(1B) 때 1루주자 -> 3루 이상
    s2_score  외야단타(1B) 때 2루주자 -> 홈
    d1_score  2루타(2B) 때 1루주자 -> 홈
    tag23     외야 뜬공아웃(FO, 2아웃 미만) 때 2루주자 -> 3루
    sac_fly   외야 뜬공아웃(FO, 2아웃 미만) 때 3루주자 -> 홈
    tag23_i   내야 뜬공아웃(FOi, 2아웃 미만) 때 2루주자 -> 3루
    sac_fly_i 내야 뜬공아웃(FOi, 2아웃 미만) 때 3루주자 -> 홈
    g23_free  땅볼아웃(GO, 2아웃 미만, 1루 빔) 때 2루주자 -> 3루
    g34_free  땅볼아웃(GO, 2아웃 미만, 비포스) 때 3루주자 -> 홈

⚠️ 뜬공은 야수 위치로 외야(FO) / 내야(FOi) 를 갈랐습니다. 3년 실측으로
   3루주자 득점이 외야 0.824 / 내야 0.014 입니다. 한 덩어리로 두면 0.588 이
   되어 내야 뜬공에 희생플라이 확률이 붙습니다. 판정은 _1_outcomes.fo_zone.
   내야 값은 기회가 640/1281 뿐이고 주자 능력이 아니라 타구가 막는 것이라
   선수별로 나누지 않습니다 — LEAGUE_ONLY 참고.

⚠️ 아웃카운트별 보정은 build_outs_or() 가 따로 만듭니다. 안타 계열은 2아웃에서
   주자가 훨씬 적극적입니다 (2루주자 단타 득점 0아웃 0.491 / 2아웃 0.884).
   선수별로까지 쪼개면 항목당 기회가 3분의 1이 되어 대부분 리그평균으로
   수축되므로, 아웃 효과는 리그 공통 오즈비로 잡고 선수별 값에 곱합니다.

⚠️ 내야안타(1Bi)는 분모에서 제외합니다. 실측으로도 1루주자 3루 진루가
   5건뿐이라 엔진의 '전 주자 한 베이스' 가정이 확인되었습니다.

⚠️ 진루 기록은 두 컬럼에 나뉘어 있습니다. 반드시 둘 다 봐야 합니다.
     runner_moves  (type=24) 득점·장거리 진루
     runner_events (type=14) 밀려난 진루·도루·폭투
   단타 시 1루주자의 3루 진루가 14 에 60% 들어 있어(실측 1621 vs 1047),
   24 만 보면 3루 진루 계열이 절반 이하로 과소집계됩니다.

⚠️ 도루·폭투·포일·실책으로 인한 진루는 성공에서 뺍니다(VARIANCE).
   AdvParams 는 '타자가 주자를 보냈는가'를 재는 값이므로 주자 본인의
   도루나 배터리 실수는 타자 몫이 아닙니다. 도루한 주자의 새 위치는
   다음 타석의 on_1b/2b/3b 에 이미 반영되므로 이중으로 손해 보지 않습니다.

⚠️ g23_free / g34_free 는 병살 타석을 제외합니다.
   엔진이 병살을 gidp 로 따로 처리하므로 섞으면 이중 계산입니다.
   변수 제외 전 실측: 병살 포함 0.588 / 제외 0.679 / 병살만 0.291

   g34_free 의 기존 기본값 0.240 은 baserunning.py 가 '역산 발산'으로
   포기하고 넣어둔 출처 불명 값이며 STATIZ 측정값이 아닙니다.
   따라서 '실측이 기본값과 다르다'는 것은 정의 불일치가 아닙니다.

리그 평균값은 run() 을 돌려 직접 확인하세요. 여기 적어두면 파싱 규칙이
바뀔 때마다 낡습니다.
"""

import re

import numpy as np
import pandas as pd

from _1_outcomes import (outcome_of as _oc, moved_to,
                      is_gidp_model, is_bunt, is_sac_attempt,
                      runner_outs, steal_result)
from _1_namecheck import code_str
from _3_engine import OutsOR, AdvParams
import _3_kbo_offense as _O
import _3_hidden_bunt as HB      # 12-05 사용자 1-1 3번

# 12-02 사용자 — 2-0 · 3-0 · 3-1 카운트의 고의4구는 투수 볼넷 — 감독 거르기(고의4구 항목 `ibb`)의 성공에서 뺌(기회는 그대로).
#   정본은 `_4_season_sim.IBB_AS_BB` — 이 값은 사본(층이 낮은 이 모듈이 엔진 모듈을 import 하지 않게). 다르면 `_4_season_run` 이 import 때 멈춤
IBB_AS_BB = ((2, 0), (3, 0), (3, 1))

# 대주자 교체 문구 (subs). _3_reach_runs 와 같은 형식.
_PINCH = re.compile(r"^[1-3]루주자\s+(?P<old>.+?)\s*:\s*대주자\s+(?P<new>.+?)\s*\(으\)로 교체")


def code_or_none(c):
    """코드 값 -> 문자열 코드 또는 None. 빈 값·NaN(pandas 3 의 문자열 열은 None 을 NaN 으로
    바꿈)·None 은 None."""
    return c if isinstance(c, str) and c else None


def pinch_pairs(texts):
    """subs 글들 -> [(원래 주자, 대주자)] (순서대로, 중복 없이)."""
    out = []
    for t in texts:
        if isinstance(t, str) and t:
            for part in t.split(" | "):
                m = _PINCH.match(part.strip())
                if m:
                    ab = (m.group("old").strip(), m.group("new").strip())
                    if ab not in out:
                        out.append(ab)
    return out

# 항목 -> (출발 베이스, 성공으로 치는 도착 표현)
SPEC = {
    "s1_to3":    (1, ("3루까지", "홈인")),
    "s2_score":  (2, ("홈인",)),
    "d1_score":  (1, ("홈인",)),
    "tag23":     (2, ("3루까지",)),
    "sac_fly":   (3, ("홈인",)),
    "tag23_i":   (2, ("3루까지",)),
    "sac_fly_i": (3, ("홈인",)),
    "g23_free":  (2, ("3루까지",)),
    "g34_free":  (3, ("홈인",)),
    # ---- 태그업·주루사·병살 구성·도루 (결과/규칙감사_2026.md) ----
    "t12":       (1, ("2루까지", "3루까지", "홈인")),   # 외야 뜬공: 1루주자 태그업 (2루 빔)
    "t12_i":     (1, ("2루까지", "3루까지", "홈인")),   # 내야 뜬공: 같은 것
}
# 조건부 아웃(주루사): '목표에 못 간 주자' 중 그 플레이에서 아웃된 비율.
#   (성공 항목, 출발 베이스). 분모 = 성공 항목의 기회 중 성공 못 한 것.
OUTC = {
    "s2_outc":  ("s2_score", 2),
    "s1_outc":  ("s1_to3", 1),
    "d1_outc":  ("d1_score", 1),
    "sf_outc":  ("sac_fly", 3),
    "t23_outc": ("tag23", 2),
    "t12_outc": ("t12", 1),
}
# 병살 구성·도루 항목 (opportunities 안에서 직접 만듭니다)
DP_ITEMS = ("dp12_tpc", "dp12_r12c", "dp12_r2c", "dp123_homec", "dp123_r2c")
SB_ITEMS = ("sb_try", "sb_safe", "sb2_try", "sb2_safe")

# 선수별로 나누지 않고 리그 값을 전원에게 주는 항목.
#   내야 뜬공은 주자의 발이 아니라 타구가 막는 것이고, 기회도 640/1281 뿐
#   입니다(성공 9건/5건). 선수별로 쪼개면 전원 0 이 됩니다.
LEAGUE_ONLY = ("sac_fly_i", "tag23_i",
               # 태그업·주루사·병살 구성 — 건수가 적어 전원 리그값
               "t12", "t12_i", "s2_outc", "s1_outc", "d1_outc", "sf_outc",
               "t23_outc", "t12_outc", "dp12_tpc", "dp12_r12c", "dp12_r2c",
               "dp123_homec", "dp123_r2c", "sb2_try", "sb2_safe", "tp_ok")

# 아웃카운트별로 쪼갤 수 있는 최대 아웃. 2아웃 뜬공·땅볼은 그 자체로
# 이닝 종료라 진루가 없으므로 1 까지만 봅니다.
OUTS_MAX = {"s1_to3": 2, "s2_score": 2, "d1_score": 2,
            "tag23": 1, "sac_fly": 1, "tag23_i": 1, "sac_fly_i": 1,
            "g23_free": 1, "g34_free": 1,
            "sb_try": 2, "t12": 1,
            "ibb": 2}        # 고의4구(B13): 0아웃엔 거의 없고 1·2아웃에 몰림


def outcome_of(text):
    """11개 결과 + 실책출루(ROE). 규칙은 _1_outcomes.py 에 있습니다.

    뜬공은 FO(외야) / FOi(내야) 로 갈라져 나옵니다.
    """
    return _oc(text, roe_label="ROE", foi_label="FOi")


def build_pa_table(p):
    """투구 df -> 타석 df (타석 시작 상태 + 결과 + 진루 + 타순 + 타자 코드 + 대주자 교체)."""
    p = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = p.groupby(["game_id", "pa_no"], sort=False)
    first, last = g.first(), g.last()

    def col(src, name, num=False):
        v = src[name].values
        return pd.to_numeric(v, errors="coerce") if num else v

    pa = pd.DataFrame({
        "game_id": first.index.get_level_values(0),
        "pa_no": first.index.get_level_values(1),
        "inning": col(first, "inning"),
        "half": col(first, "half"),
        # 11-14 — 타석 시작 때 공격 팀 점수 차(앞서면 +) — 점수 차별 도루 시도(`opportunities(extra=True)` 의 sb1_try 에 lead · inn 칸)
        "lead": (np.where(col(first, "half") == "T", 1.0, -1.0) * (col(first, "away_score", num=True) - col(first, "home_score", num=True))
                 if ("away_score" in first.columns and "home_score" in first.columns) else np.nan),
        "bat_team": col(first, "bat_team"),
        "batter": col(last, "batter_name"),
        "bat_order": col(last, "bat_order", num=True),
        "outs": col(first, "outs", num=True),
        "on_1b": np.nan_to_num(col(first, "on_1b", num=True)).astype(int),
        "on_2b": np.nan_to_num(col(first, "on_2b", num=True)).astype(int),
        "on_3b": np.nan_to_num(col(first, "on_3b", num=True)).astype(int),
        "pa_result": pd.Series(col(last, "pa_result")).fillna("").values,
        "balls": np.nan_to_num(col(last, "balls", num=True)).astype(int),        # 12-02 — 타석 결과 줄 카운트(고의4구를 볼넷으로 셀 때)
        "strikes": np.nan_to_num(col(last, "strikes", num=True)).astype(int),
        "runner_moves": pd.Series(col(last, "runner_moves")).fillna("").values,
    })
    pa["batter_code"] = (code_str(last["batter_code"].values).fillna("").values
                         if "batter_code" in last.columns else "")
    # 그 타석 투구 행들의 subs 에서 대주자 교체만 — attach_runners 가 씀
    pa["pinch"] = (g["subs"].agg(pinch_pairs).reindex(first.index).values
                   if "subs" in p.columns else [[] for _ in range(len(pa))])
    # type=14 (도루·밀려난 진루·폭투). v2 CSV 에는 없으므로 없으면 빈 값.
    if "runner_events" in last.columns:
        pa["runner_events"] = pd.Series(last["runner_events"].values).fillna("").values
    else:
        pa["runner_events"] = ""

    pa["outcome"] = pa["pa_result"].apply(outcome_of)
    # 희생 시도(주자 있고 2아웃 전의 번트 — 희생번트·번트안타·실패 번트…)는 분석에서
    # 통째로 빠지므로(B2·B15) 진루·병살·도루 실측에서도 뺍니다. 기습번트(주자 없음·
    # 2아웃)는 분석에 남으므로 여기서도 남깁니다(B2). attach_runners
    # 는 전체 타석으로 돌려야 주자 신원이 이어지므로 여기서는 표시만 하고
    # opportunities 가 거릅니다.
    pa["is_bunt"] = pa["pa_result"].apply(is_bunt)
    pa["is_sac"] = np.array([is_sac_attempt(t, a, b, c, o) for t, a, b, c, o in
                             zip(pa["pa_result"], pa["on_1b"], pa["on_2b"], pa["on_3b"],
                                 pa["outs"].fillna(0))], dtype=bool) | np.asarray(HB.first(pa), dtype=bool)   # 12-05 사용자 1-1 3번 — 숨은 번트 1등급도
    return pa.sort_values(["game_id", "inning", "half", "pa_no"]).reset_index(drop=True)


def attach_runners(pa):
    """각 타석의 1/2/3루 주자 이름(runner_1b …)과 코드(runner_1b_code …)를 붙임.

    '그 시점까지 그 (경기, 팀, 타순번호) 로 가장 최근에 타석에 선 선수'.
    대타 교체 이후에는 자동으로 새 선수가 잡힌다. 대주자는 타석에 서지 않으므로
    pinch 열(build_pa_table)의 '원래 주자 → 대주자' 를 그 타석 전에 적용해 자리 주인을
    바꾼다 — 그 타석에 출루한 타자의 대주자(같은 행에 적힘)면 다음 타석 전에.
    대주자의 코드는 그 경기 타석이 없어, 같은 표 안에서 '같은 시즌 · 같은 팀 · 같은 이름' 의
    타자 코드가 하나뿐이면 그 코드를 씁니다(3시즌 코드 없는 주자 7,372 중 7,327). 그 팀 · 시즌에
    타석이 없거나 같은 팀 · 시즌 동명이인(2025 삼성 김태훈 · 히어로즈 이주형 …)이면 None.
    """
    pa = pa.sort_values(["game_id", "inning", "half", "pa_no"]).reset_index(drop=True)
    cur, cur_c, pend = {}, {}, {}
    r1, r2, r3, c1, c2, c3 = [], [], [], [], [], []
    has_pinch = "pinch" in pa.columns
    has_code = "batter_code" in pa.columns

    for r in pa.itertuples():
        key = (r.game_id, r.bat_team)
        if has_pinch:
            left = []
            for a, b in pend.pop(key, []) + list(r.pinch or []):
                slot = next((s for s in range(1, 10) if cur.get((key[0], key[1], s)) == a),
                            None)
                if slot is None or a == r.batter:
                    left.append((a, b))
                else:
                    cur[(key[0], key[1], slot)] = b
                    cur_c[(key[0], key[1], slot)] = None
            if left:
                pend[key] = left
        for base, lst, lstc in ((r.on_1b, r1, c1), (r.on_2b, r2, c2), (r.on_3b, r3, c3)):
            lst.append(cur.get((key[0], key[1], int(base))) if base else None)
            lstc.append(cur_c.get((key[0], key[1], int(base))) if base else None)
        if r.bat_order and not pd.isna(r.bat_order):
            cur[(key[0], key[1], int(r.bat_order))] = r.batter
            cur_c[(key[0], key[1], int(r.bat_order))] = code_or_none(r.batter_code) if has_code else None

    pa["runner_1b"], pa["runner_2b"], pa["runner_3b"] = r1, r2, r3
    if has_code:                                                     # 대주자 코드: 시즌 · 팀 · 이름이 하나면
        se = pa["game_id"].astype(str).str[-4:]
        bc = pd.Series([code_or_none(c) for c in pa["batter_code"]], index=pa.index, dtype=object)
        tb = pd.DataFrame({"s": se, "t": pa["bat_team"], "n": pa["batter"], "c": bc}).dropna()
        u = tb.groupby(["s", "t", "n"])["c"].agg(lambda x: x.iloc[0] if x.nunique() == 1 else None)
        look = {k: v for k, v in u.items() if v is not None}
        sl, tl = se.tolist(), pa["bat_team"].tolist()
        for nm, cs in ((r1, c1), (r2, c2), (r3, c3)):
            for i, (n, c) in enumerate(zip(nm, cs)):
                if n is not None and c is None:
                    cs[i] = look.get((sl[i], tl[i], n))
    for col, lst in (("runner_1b_code", c1), ("runner_2b_code", c2), ("runner_3b_code", c3)):
        pa[col] = pd.Series(lst, index=pa.index, dtype=object)      # None 그대로(문자열 추론 안 함)
    return pa


def opportunities(pa, extra=False):
    """항목별 기회 행. 반환: DataFrame(item, runner, runner_code, team, outs, ok)

    extra=True (11-14 사용자 — 1·3루 도루 분리, 3번 설정 STEAL_13): 1루 주자 도루를 3루 주자가 있는지로 나눈 항목을 더합니다.
      sb1_try · sb1_safe   = 1루만(3루 빔) — 주자 능력이 갈리는 보통 도루
      sb13_try             = 1·3루에서 1루 주자가 뛰었나
      sb13_res             = 1·3루 도루의 결과(ok 칸에 번호) — 0 2루 세이프 · 3루주자 그대로 / 1 2루 세이프 · 3루주자 아웃 /
                             2 1루주자 아웃 · 3루주자 그대로 / 3 2루 세이프 · 3루주자 득점 / 4 1루주자 아웃 · 3루주자 득점
      (1·3루는 포수가 2루로 잘 안 던져 성공률이 주자 발과 무관 — 5시즌 992번: 80.6 · 7.5 · 6.4 · 4.0 · 1.5 %)
      sb12_res             = 1·2루에서 2루 주자가 3루 도루를 했을 때 1루 주자가 어떻게 됐나(11-14 사용자 — 이중도루, ok 칸에 번호) —
                             0 2루주자 세이프 · 1루주자도 2루로 / 1 2루주자 세이프 · 1루주자 그대로 / 2 2루주자 세이프 · 1루주자 아웃 /
                             3 2루주자 아웃 · 1루주자 2루로 / 4 2루주자 아웃 · 1루주자 그대로   (5시즌 300번: 41.7 · 31.7 · 4.0 · 13.3 · 9.3 %)
    기본(extra=False)은 예전과 똑같은 표.

    선수 신원은 runner_code(선수 코드)입니다 — runner(이름)로 묶으면 리그 동명이인(이재원 ·
    김현수 · 박건우 …)의 기회가 섞입니다. 코드를 모르는 주자(대주자 중 그 팀 · 시즌에 타석이
    없는 선수 · 같은 팀 · 시즌 동명이인)는 None — 리그 값에만 들어가고 선수별 표에는 빠집니다.

    희생 시도 타석(주자 있고 2아웃 전의 번트)은 뺍니다(B2·B15 — 분석 제외). 기습번트는
    남깁니다. 고의4구(ibb)는 타자 항목이라 runner 열에 타자 이름이 들어갑니다.
    """
    if "is_sac" in pa.columns:
        pa = pa[~pa["is_sac"].astype(bool)]
    elif "is_bunt" in pa.columns:
        pa = pa[~pa["is_bunt"].astype(bool)]
    o = pa["outcome"]
    on1, on2, on3 = pa.on_1b > 0, pa.on_2b > 0, pa.on_3b > 0
    lt2 = pa.outs < 2

    # 병살 타석은 g34_free 에서 뺀다.
    #   엔진은 병살을 gidp 파라미터로 따로 처리하므로 여기 섞으면 이중 계산.
    #   실측: 병살 포함 0.588 / 제외 0.679 (병살 상황만 보면 0.291)
    # 분석용 병살(is_gidp_model): '병살타로 출루' 23건 포함(C4), 실책 병살 제외.
    dp = pa["pa_result"].apply(is_gidp_model)

    masks = {
        "s1_to3":    (o == "1B") & on1,
        "s2_score":  (o == "1B") & on2,
        "d1_score":  (o == "2B") & on1,
        "tag23":     (o == "FO") & on2 & lt2,      # 외야 뜬공만
        "sac_fly":   (o == "FO") & on3 & lt2,
        "tag23_i":   (o == "FOi") & on2 & lt2,     # 내야 뜬공
        "sac_fly_i": (o == "FOi") & on3 & lt2,
        "g23_free":  (o == "GO") & on2 & ~on1 & lt2 & ~dp,
        "g34_free":  (o == "GO") & on3 & ~(on1 & on2) & lt2 & ~dp,
    }
    # 1루주자 태그업은 2루가 비었을 때만 셉니다(엔진 조건과 같음)
    masks["t12"]   = (o == "FO")  & on1 & ~on2 & lt2
    masks["t12_i"] = (o == "FOi") & on1 & ~on2 & lt2
    # 주루사 분모를 엔진 조건과 맞춥니다: 1루주자 3루 진루는 3루가 비어 있을 때
    # (2루주자가 없을 때)만 '시도 가능' 으로 봅니다.
    masks["s1_to3"] = masks["s1_to3"] & ~on2

    for _it, _m in list(masks.items()):                     # 12-05 사용자 답 ⑥ — 끝내기에서 득점하지 않은 주자의 이동은 기회 · 시도 모두 뺌(`_skip_1` ~ `_skip_3`, 없으면 그대로)
        _c = f"_skip_{SPEC[_it][0]}"
        if _c in pa.columns:
            masks[_it] = _m & ~pa[_c].fillna(False).astype(bool)
    base_col = {1: "runner_1b", 2: "runner_2b", 3: "runner_3b"}
    rm = pa["runner_moves"].fillna("")
    re_ = pa["runner_events"].fillna("")
    rows = []
    succ = {}
    for item, mask in masks.items():
        frm, dests = SPEC[item]
        sub = pa[mask]
        if not len(sub):
            continue
        ok = pd.Series(
            [moved_to(a, b, frm=frm, dests=dests)
             for a, b in zip(rm[sub.index], re_[sub.index])],
            index=sub.index)
        succ[item] = ok
        rows.append(pd.DataFrame({
            "item": item,
            "runner": sub[base_col[frm]].values,
            "runner_code": sub[base_col[frm] + "_code"].values,
            "team": sub["bat_team"].values,
            "outs": sub["outs"].values,          # build_outs_or 이 씀
            "ok": ok.astype(int).values,
        }))
    # ---- 조건부 아웃(주루사): 성공 못 한 기회 중 그 주자가 플레이에서 아웃
    for item, (src, frm) in OUTC.items():
        if src not in succ:
            continue
        idx = succ[src].index[~succ[src].values]
        if not len(idx):
            continue
        sub = pa.loc[idx]
        out_ = [runner_outs(a, b).get(frm) == "play"
                for a, b in zip(rm[idx], re_[idx])]
        rows.append(pd.DataFrame({
            "item": item, "runner": sub[base_col[frm]].values,
            "runner_code": sub[base_col[frm] + "_code"].values,
            "team": sub["bat_team"].values, "outs": sub["outs"].values,
            "ok": np.asarray(out_, dtype=int)}))
    # ---- 병살 구성(A13): 땅볼 병살에서 누가 아웃됐는가 (조건부 사슬)
    #      outcome 이 아니라 dp(is_gidp_model) 로 고릅니다 — '병살타로 출루' 는
    #      이 모듈의 outcome_of(full=False) 가 ROE 로 돌려 (o == "GO") 에 안 걸립니다.
    #      is_gidp_model 은 땅볼 병살만 참이라 뜬공은 섞이지 않습니다.
    g = pa[dp & lt2]
    if len(g):
        ro = [runner_outs(a, b) for a, b in zip(rm[g.index], re_[g.index])]
        rset = [frozenset(k for k, v in r.items() if v == "play") for r in ro]
        bout = ~g["pa_result"].str.contains("출루").values
        s12 = ((g.on_1b > 0) & (g.on_2b > 0) & ~(g.on_3b > 0)).values
        s123 = ((g.on_1b > 0) & (g.on_2b > 0) & (g.on_3b > 0)).values
        tp = np.array([rs == frozenset({1, 2}) and b for rs, b in zip(rset, bout)], dtype=bool)
        r12 = np.array([rs == frozenset({1, 2}) and not b for rs, b in zip(rset, bout)], dtype=bool)
        r2 = np.array([(2 in rs) and (1 not in rs) for rs in rset], dtype=bool)
        home = np.array([3 in rs for rs in rset], dtype=bool)
        chain = {
            "dp12_tpc":    (s12, tp),
            "dp12_r12c":   (s12 & ~tp, r12),
            "dp12_r2c":    (s12 & ~tp & ~r12, r2),
            "dp123_homec": (s123, home),
            "dp123_r2c":   (s123 & ~home, r2),
        }
        for item, (m, okv) in chain.items():
            if m.sum():
                rows.append(pd.DataFrame({
                    "item": item, "runner": g["batter"].values[m],
                    "runner_code": _codes_of(g["batter_code"])[m],
                    "team": g["bat_team"].values[m], "outs": g["outs"].values[m],
                    "ok": okv[m].astype(int)}))
    # ---- 시간차 플레이(A17): 2아웃·3루주자·안타에서 다른 주자가 태그아웃된 플레이 중
    #      3루주자의 득점이 인정된 비율 (득점이 3아웃보다 먼저였는가)
    tpm = (pa.outs == 2) & on3 & o.isin(["1B", "2B"])
    sub = pa[tpm]
    if len(sub):
        oth = np.array([any(k == "play" and b_ != 3 for b_, k in runner_outs(a, b).items())
                        and ("태그아웃" in a + b or "공과 아웃" in a + b)
                        for a, b in zip(rm[sub.index], re_[sub.index])], dtype=bool)
        if oth.sum():
            s2_ = sub[oth]
            ok3 = s2_["runner_moves"].fillna("").str.contains(r"3루주자[^|]*홈인") | \
                  s2_["runner_events"].fillna("").str.contains(r"3루주자[^|]*홈인")
            rows.append(pd.DataFrame({
                "item": "tp_ok", "runner": s2_["runner_3b"].values,
                "runner_code": s2_["runner_3b_code"].values,
                "team": s2_["bat_team"].values, "outs": s2_["outs"].values,
                "ok": ok3.astype(int).values}))
    # ---- 도루(A19): 타석 전 시도 (기회 = 그 타석 시작 시점의 주자 배치)
    for item_t, item_s, frm, cond in (("sb_try", "sb_safe", 1, on1 & ~on2),
                                      ("sb2_try", "sb2_safe", 2, on2 & ~on3)):
        sub = pa[cond]
        if not len(sub):
            continue
        res = [steal_result(a, b, frm=frm) for a, b in zip(rm[sub.index], re_[sub.index])]
        tried = np.array([r is not None for r in res], dtype=bool)
        rows.append(pd.DataFrame({
            "item": item_t, "runner": sub[base_col[frm]].values,
            "runner_code": sub[base_col[frm] + "_code"].values,
            "team": sub["bat_team"].values, "outs": sub["outs"].values,
            "ok": tried.astype(int)}))
        if tried.sum():
            safe = np.array([r == "safe" for r in res], dtype=bool)[tried]
            rows.append(pd.DataFrame({
                "item": item_s, "runner": sub[base_col[frm]].values[tried],
                "runner_code": sub[base_col[frm] + "_code"].values[tried],
                "team": sub["bat_team"].values[tried], "outs": sub["outs"].values[tried],
                "ok": safe.astype(int)}))
    # ---- 11-14 1·3루 도루 분리(extra) — 위 sb_try · sb_safe 는 그대로 두고 항목을 더함
    if extra:
        sub = pa[on1 & ~on2]
        if len(sub):
            res = [steal_result(a, b, frm=1) for a, b in zip(rm[sub.index], re_[sub.index])]
            tried = np.array([r is not None for r in res], dtype=bool)
            safe = np.array([r == "safe" for r in res], dtype=bool)
            b3 = (sub["on_3b"] > 0).to_numpy()
            txt = (re_[sub.index].fillna("").astype(str) + " | " + rm[sub.index].fillna("").astype(str))
            out3 = txt.str.contains(r"3루주자[^|]*(?:도루실패|견제사)").to_numpy()
            home3 = txt.str.contains(r"3루주자[^|]*(?:도루|홈스틸|다른주자|사이)[^|]*홈인").to_numpy() & ~out3
            code13 = np.where(safe, np.where(out3, 1, np.where(home3, 3, 0)), np.where(home3, 4, 2))

            def _rows(item, m, ok):
                return pd.DataFrame({"item": item, "runner": sub["runner_1b"].values[m],
                                     "runner_code": sub["runner_1b_code"].values[m],
                                     "team": sub["bat_team"].values[m], "outs": sub["outs"].values[m], "ok": ok})
            t1 = _rows("sb1_try", ~b3, tried[~b3].astype(int))
            if "lead" in sub.columns:                        # 11-14 — 점수 차 · 이닝(점수 차별 도루 시도 배율, 3번 설정 STEAL_DIFF)
                t1["lead"] = pd.to_numeric(sub["lead"], errors="coerce").values[~b3]
                t1["inn"] = pd.to_numeric(sub["inning"], errors="coerce").values[~b3]
            rows.append(t1)
            rows.append(_rows("sb1_safe", ~b3 & tried, safe[~b3 & tried].astype(int)))
            rows.append(_rows("sb13_try", b3, tried[b3].astype(int)))
            rows.append(_rows("sb13_res", b3 & tried, code13[b3 & tried].astype(int)))
        sub = pa[on1 & on2 & ~on3]                           # 1·2루 — 2루 주자가 3루 도루를 한 타석에서 1루 주자(이중도루)
        if len(sub):
            r2 = [steal_result(a, b, frm=2) for a, b in zip(rm[sub.index], re_[sub.index])]
            r1 = [steal_result(a, b, frm=1) for a, b in zip(rm[sub.index], re_[sub.index])]
            t2 = np.array([r is not None for r in r2], dtype=bool)
            if t2.any():
                ok2 = np.array([r == "safe" for r in r2], dtype=bool)
                go1 = np.array([r == "safe" for r in r1], dtype=bool)
                out1 = np.array([r == "out" for r in r1], dtype=bool)
                code12 = np.where(ok2, np.where(go1, 0, np.where(out1, 2, 1)), np.where(go1, 3, 4))
                rows.append(pd.DataFrame({"item": "sb12_res", "runner": sub["runner_2b"].values[t2], "runner_code": sub["runner_2b_code"].values[t2],
                                          "team": sub["bat_team"].values[t2], "outs": sub["outs"].values[t2], "ok": code12[t2].astype(int)}))
    # ---- 고의4구(B13): 1루가 빈 득점권 타석 중 고의4구 비율 — 타자 항목(runner = 타자).
    #      outcome_of(full=False) 는 고의4구를 None 으로 돌리므로 원문으로 봅니다.
    sub = pa[~on1 & (on2 | on3)]
    if len(sub):
        rows.append(pd.DataFrame({
            "item": "ibb", "runner": sub["batter"].values,
            "runner_code": _codes_of(sub["batter_code"]),
            "team": sub["bat_team"].values, "outs": sub["outs"].values,
            "ok": (sub["pa_result"].astype(str).str.contains("고의4구", regex=False).values         # 12-02 사용자 — 2-0 · 3-0 · 3-1 은 볼넷(거르기 아님)
                   & ~np.array([(b, s) in IBB_AS_BB for b, s in zip(sub["balls"], sub["strikes"])], dtype=bool)).astype(int)}))
    out = pd.concat(rows, ignore_index=True)
    out["runner_code"] = pd.Series([code_or_none(c) for c in out["runner_code"]], index=out.index, dtype=object)
    return out[out["runner"].notna()].reset_index(drop=True)


def _codes_of(s):
    """타자 코드 열 -> object 배열(빈 값은 None)."""
    return np.array([code_or_none(c) for c in s.values], dtype=object)


def league_rates(opps):
    t = opps.groupby("item")["ok"].agg(성공="sum", 기회="size")
    t["비율"] = (t["성공"] / t["기회"]).round(3)
    return t


def team_rates(opps, team):
    """팀 하나의 진루 항목별 성공 · 기회 · 비율.

    opps: run() 이 돌려주는 진루 기회표(opportunities — 주자 한 명 · 항목 하나 = 한 행).
    team: 공격 팀. 반환: item 별 성공 · 기회 · 비율(성공/기회) 표.
    """
    g = opps[opps["team"] == team]
    t = g.groupby("item")["ok"].agg(성공="sum", 기회="size")
    t["비율"] = (t["성공"] / t["기회"]).round(3)
    return t


def player_rates(opps, min_opp=1, by="runner"):
    """선수 × 항목 성공 · 기회 · 비율. by="runner_code" 면 코드로 묶음(코드 없는 행은 빠짐)."""
    t = opps.dropna(subset=[by]).groupby([by, "item"])["ok"].agg(성공="sum", 기회="size").reset_index()
    t = t[t["기회"] >= min_opp].copy()
    t["비율"] = (t["성공"] / t["기회"]).round(3)
    return t


# 항목별 수축 세기 k(가상 기회 수) — 4번 노트북 2부 「주루 시험」(10-12): 3시즌 진루 기회 62,381건을 그 전날까지의 3시즌 기록으로
# 맞혀 항목마다 가장 잘 맞힌 값. 선수 차이가 큰 항목(도루 시도)은 약하게, 작은 항목(희생플라이)은 세게 당깁니다.
# 앞 시즌(2024 · 2025)으로 고른 항목별 k 가 2026 에서 하나의 k 보다 2.0 SE, 예전 k 보다(값은 공개본에서 뺌) 5.2 SE 잘 맞힘.
# 표에 없는 항목은 '기본'(하나로 묶었을 때 가장 잘 맞힌 20).
RUN_K = "공개본에서 뺌"


def _k_of(k, item):
    """k 가 숫자면 그대로, dict 면 그 항목 값(없으면 '기본')."""
    return k.get(item, k.get("기본", 20)) if isinstance(k, dict) else k


def build_params(names, opps, k=RUN_K, target=None, codes=None):
    """선수별 파라미터. w = 기회/(기회+k) 로 목표값과 섞음. k = 숫자 하나 또는 항목별 dict(기본 RUN_K).

    codes: names 와 같은 순서의 선수 코드. 주면 선수 기록을 **코드**로 찾습니다(권장 — 이름으로
        찾으면 리그 동명이인의 기록이 섞이고, '이재원(8106)' 같은 표시이름은 못 찾아 리그값이 됨).
        코드가 None 인 자리는 리그값. 안 주면 예전처럼 이름으로 찾습니다.
    target: 수축 목표 dict. 안 주면 리그 평균.
    반환: (rows, 목표 dict) — rows 는 engine.AdvParams(**row) 로 쓸 수 있게
    항목 키만 담고, 기회수는 '_기회' 접미로 따로 담는다.
    """
    lg = league_rates(opps)["비율"].to_dict()
    base = dict(target or lg)
    by = "runner_code" if codes is not None else "runner"
    keys = [code_or_none(c) for c in codes] if codes is not None else list(names)
    if codes is not None and len(keys) != len(names):
        raise ValueError("codes 와 names 의 길이가 다릅니다")
    t = player_rates(opps, by=by)
    grp = {kk: g for kk, g in t.groupby(by)}
    empty = t.iloc[0:0]

    rows = []
    for n, key in zip(names, keys):
        g = grp.get(key, empty) if key is not None else empty
        row = {"name": n}
        for item, avg in base.items():
            if item in LEAGUE_ONLY:
                # 내야 뜬공 — 주자 능력이 아니라 타구가 막는 것. 전원 리그값.
                row[item] = round(avg, 3)
                row[item + "_기회"] = -1          # -1 = 리그 공통이라는 표시
                continue
            r = g[g["item"] == item]
            if len(r):
                s, o = int(r["성공"].iloc[0]), int(r["기회"].iloc[0])
                w = o / (o + _k_of(k, item))
                row[item] = round(w * (s / o) + (1 - w) * avg, 3)
                row[item + "_기회"] = o
            else:
                row[item] = round(avg, 3)
                row[item + "_기회"] = 0
        rows.append(row)
    return rows, base


def build_outs_or(opps, verbose=True):
    """아웃카운트별 오즈비 배율. 반환: (engine.OutsOR, 표 DataFrame)

    배율 = odds(그 아웃카운트) / odds(통합).  엔진은 이 배율을 선수별 기본값에
    오즈 공간에서 곱합니다:  p_adj = m*p / (1 - p + m*p)

    왜 곱셈이 아니라 오즈비인가 — sac_fly 0.824 에 1.18 을 그냥 곱하면 0.97 이
    되어 확률이 터집니다. 오즈비는 1 에 가까운 값을 1 쪽으로만 밀어 안전합니다.

    표본이 얇은 칸은 보정을 걸지 않고 1.0 으로 둡니다.
    조건: 기회 >= MIN_OPP 이고 성공·실패가 각각 MIN_HIT 건 이상.
    기회 수만 보면 안 됩니다 — 내야 뜬공은 기회가 461건이어도 성공이 8건
    뿐이라 오즈비가 1.238 로 나오는데 이건 순전히 잡음입니다.
    """
    MIN_OPP, MIN_HIT = 30, 10
    # 고의4구는 0아웃에 8/2,498 처럼 '드물다는 것 자체가 확실한' 칸이 있습니다
    # (비율 .003 ± .001). 성공 10건 기준을 그대로 두면 1.0 으로 떨어져 0아웃에
    # 리그 평균 .020 을 쓰게 되므로, 이 항목만 기준을 5건으로 낮춥니다.
    MIN_HIT_ITEM = {"ibb": 5}

    def odds(x):
        return x / (1 - x) if 0 < x < 1 else float("nan")

    kw, rows = {}, []
    for item, lim in OUTS_MAX.items():
        g = opps[opps["item"] == item]
        if not len(g):
            continue
        pool = g["ok"].mean()
        mult = [1.0, 1.0, 1.0]
        line = {"항목": item, "통합": f"{int(g.ok.sum())}/{len(g)}",
                "통합률": round(pool, 3)}
        _min_hit = MIN_HIT_ITEM.get(item, MIN_HIT)
        for oc in range(lim + 1):
            h = g[g["outs"] == oc]
            line[f"{oc}아웃"] = f"{int(h.ok.sum())}/{len(h)}" if len(h) else "-"
            nz = int(h["ok"].sum())
            if (len(h) >= MIN_OPP and nz >= _min_hit and len(h) - nz >= _min_hit
                    and 0 < pool < 1):
                m = odds(h["ok"].mean()) / odds(pool)
                mult[oc] = round(float(m), 3)
                line[f"{oc}률"] = round(float(h["ok"].mean()), 3)
                line[f"{oc}배율"] = mult[oc]
            else:
                line[f"{oc}률"] = round(float(h["ok"].mean()), 3) if len(h) else None
                line[f"{oc}배율"] = 1.0        # 표본 부족 -> 보정 안 함
        kw[item] = tuple(mult)
        rows.append(line)
    tab = pd.DataFrame(rows)
    if verbose:
        print(tab.to_string(index=False))
        print("배율 = odds(그 아웃) / odds(통합). 1 보다 크면 주자가 더 많이 갔다는 뜻.")
        print("기회 30건 미만인 칸은 1.0 (보정 안 함).")
    return OutsOR(**kw), tab


FCROE_KEYS = ("gidp", "fc", "fc_nf", "fc_noout", "fc_lead", "fc_home",
              "fc_home13", "roe_gf", "roe_gn", "roe_f", "g2_safe",
              "roe_x2", "roe_1to3", "roe_2home")


def measure_fcroe(p, verbose=True, errors_as_outs=True):
    """야수선택(FC)·실책출루(ROE) 리그 파라미터를 투구 데이터에서 직접 잽니다.

    반환: AdvParams 에 그대로 넣을 수 있는 dict (FCROE_KEYS).

    땅볼을 세 구간으로 나눠 각 구간의 구성비를 셉니다.
        ① 2아웃            g2_safe = 타자가 살아 이닝이 이어진 비율
        ② 포스(1루주자 有) gidp / fc / roe_gf
        ③ 비포스(1루 빔)   fc_nf / roe_gn
    나머지 값은 '살아남은 뒤 주자가 한 칸 더 갔는가' / '어느 주자를 잡았는가'
    의 실측 비율입니다. 자세한 뜻은 AdvParams 주석을 보십시오.

    ⚠️ 다음 타석의 시작 상태로 플레이 직후 상태를 읽습니다. 반이닝의 마지막
       타석은 다음 타석이 없어 '이닝 종료' 로만 취급합니다.
    """
    need = {"evt", "s_from"}
    pa = p if need <= set(p.columns) else _O.pa_table(p, verbose=False)
    pa = pa.sort_values(["game_id", "inning", "half", "pa_no"]).reset_index(drop=True)
    t = pa.result_core.fillna("")
    # 희생 시도(주자 있고 2아웃 전의 번트)는 분석에서 통째로 뺍니다(B2) — 번트 땅볼·
    # 번트병살·번트 실책 출루가 야수선택·병살·실책 비율에 섞이지 않게. 기습번트(주자
    # 없음·2아웃)는 확률벡터에 땅볼·내야뜬공으로 남으므로 여기서도 셉니다(B2).
    # 다음 타석 상태(nxt)는 순서대로 읽어야 하므로 행을 지우지 않고 cat 을 None 으로 둡니다.
    _bunt = np.array([is_sac_attempt(x, a, b, c, o) for x, a, b, c, o in
                      zip(pa.pa_result.fillna(""), pa.on_1b, pa.on_2b, pa.on_3b,
                          pa.outs.fillna(0))], dtype=bool) | np.asarray(HB.first(pa), dtype=bool)   # 12-05 사용자 1-1 3번 — 숨은 번트 1등급도
    fly = (t.str.contains("플라이") | t.str.contains("뜬공")
           | t.str.contains("직선") | t.str.contains("라인드라이브"))

    def _cat(evt, txt, isfly):
        if evt == "ROE":
            return "ROE_F" if isfly else "ROE_G"
        if evt == "FC":
            return "FC"
        if evt in ("GIDP", "TP"):
            return "GIDP"
        if evt == "OUT" and "땅볼" in txt and "병살" not in txt:
            return "GO"
        if evt in ("OUT", "SF") and isfly:
            return "FLYOUT"
        return None
    pa["cat"] = [None if b else _cat(e, x, f)
                 for e, x, f, b in zip(pa.evt, t, fly, _bunt)]
    nxt = (pa.groupby(["game_id", "inning", "half"], sort=False)
             [["outs", "on_1b", "on_2b", "on_3b"]].shift(-1))
    def _pk(a, b, c):
        return (np.asarray(a > 0, int) + 2 * np.asarray(b > 0, int)
                + 4 * np.asarray(c > 0, int))
    pa["sf_"] = _pk(pa.on_1b, pa.on_2b, pa.on_3b)
    pa["st_"] = _pk(nxt.on_1b.fillna(0), nxt.on_2b.fillna(0), nxt.on_3b.fillna(0))
    pa["do_"] = nxt.outs - pa.outs
    pa["ok_"] = nxt.outs.notna()
    pa["rn_"] = pa.runs_scored_on_pa.fillna(0).astype(int)

    g = pa[pa.cat.isin(["GO", "GIDP", "FC", "ROE_G"])]
    r2 = g.outs == 2
    fr = (~r2) & (g.sf_ % 2 == 1)
    nf = (~r2) & (g.sf_ % 2 == 0)
    fl = pa[pa.cat.isin(["FLYOUT", "ROE_F"])]
    share = lambda q, k: float((q.cat == k).mean()) if len(q) else 0.0
    out = {"gidp": share(g[fr], "GIDP"), "fc": share(g[fr], "FC"),
           "roe_gf": share(g[fr], "ROE_G"), "fc_nf": share(g[nf], "FC"),
           "roe_gn": share(g[nf], "ROE_G"), "roe_f": share(fl, "ROE_F"),
           "g2_safe": float((g[r2].do_ == 0).sum() / len(g[r2]))}
    fc = pa[(pa.cat == "FC") & pa.ok_ & (pa.outs < 2)]
    a = fc[fc.sf_ % 2 == 1]
    out["fc_noout"] = float((a.do_ == 0).mean())
    b = fc[(fc.sf_ == 3) & (fc.do_ == 1)]                 # 1·2루
    out["fc_lead"] = float((b.st_ == 3).mean())
    c = fc[(fc.sf_ == 7) & (fc.do_ == 1)]                 # 만루
    out["fc_home"] = float((c.rn_ == 0).mean())
    e = fc[(fc.sf_ == 5) & (fc.do_ == 1)]                 # 1·3루
    out["fc_home13"] = float((e.st_ == 3).mean())
    ro = pa[(pa.cat == "ROE_G") & pa.ok_ & (pa.do_ == 0)]
    out["roe_x2"] = float((ro[ro.sf_ == 0].st_ == 2).mean())
    out["roe_1to3"] = float((ro[ro.sf_ == 1].st_ == 5).mean())
    out["roe_2home"] = float((ro[ro.sf_.isin([2, 3])].rn_ > 0).mean())
    out = {k: round(float(v), 4) for k, v in out.items()}
    if errors_as_outs:
        # A9·A10·A15: 실책출루와 전원세이프 야수선택은 엔진에서
        # '타자 아웃' 으로 간주합니다. 분모(그 상황 땅볼 전체)는 그대로 두고
        # 실책 몫을 0 으로, 야수선택은 '주자가 실제로 아웃된 것' 만 남깁니다.
        # (_1_naver_batters.FCF 도 같은 정의로 세므로 선수별 fc 와 맞습니다.)
        _nfc = fc[fc.sf_ % 2 == 0]
        _nf_noout = float((_nfc.do_ == 0).mean()) if len(_nfc) else 0.0
        raw = dict(out)
        out["fc"] = round(out["fc"] * (1 - out["fc_noout"]), 4)
        out["fc_nf"] = round(out["fc_nf"] * (1 - _nf_noout), 4)
        for k in ("roe_gf", "roe_gn", "roe_f", "g2_safe", "fc_noout"):
            out[k] = 0.0
        if verbose:
            print("실책·전원세이프 야수선택 → 타자 아웃 간주:  "
                  f"fc {raw['fc']:.4f}→{out['fc']:.4f}  fc_nf {raw['fc_nf']:.4f}→{out['fc_nf']:.4f}  "
                  f"roe_gf {raw['roe_gf']:.4f}→0  roe_gn {raw['roe_gn']:.4f}→0  "
                  f"roe_f {raw['roe_f']:.4f}→0  g2_safe {raw['g2_safe']:.4f}→0")
    if verbose:
        print(f"땅볼 {len(g):,}  (포스 {int(fr.sum()):,} · 비포스 "
              f"{int(nf.sum()):,} · 2아웃 {int(r2.sum()):,})  뜬공 {len(fl):,}")
        for k in FCROE_KEYS:
            print(f"  {k:10s} {out[k]:.4f}")
    return out


def to_advparams(rows, gidp_values=None, fc_values=None, league=None):
    """build_params 결과 -> engine.AdvParams 리스트.

    gidp_values / fc_values: 선수별 병살·야수선택 비율 (estimate_gidp /
        estimate_fc 결과의 첫 값). 같은 분모를 쓰므로 함께 넣어야 합니다.
    league: measure_fcroe() 가 돌려준 리그 공통 FC·ROE 파라미터 dict.
        넣으면 AdvParams 기본값 대신 그 시즌 실측값을 씁니다.
    """
    out = []
    for i, r in enumerate(rows):
        kw = {k: v for k, v in r.items()
              if k != "name" and not k.endswith("_기회")}
        if league:
            kw.update(league)
        if gidp_values is not None:
            kw["gidp"] = gidp_values[i]
        if fc_values is not None:
            kw["fc"] = fc_values[i]
        out.append(AdvParams(**kw))
    return out


def run(p, seasons=None, verbose=True):
    """전체 파이프라인. 반환: (pa, opps, 리그평균표)

    seasons: ['2024','2025','2026'] 처럼 지정하면 그 시즌만.
    """
    if seasons is not None and "season" in p.columns:
        p = p[p["season"].astype(str).isin([str(s) for s in seasons])]
        if verbose:
            print(f"시즌 필터: {sorted(p['season'].astype(str).unique())}")
    pa = attach_runners(build_pa_table(p))
    if verbose:
        known = pa[["runner_1b", "runner_2b", "runner_3b"]].notna().sum().sum()
        occ = int((pa.on_1b > 0).sum() + (pa.on_2b > 0).sum() + (pa.on_3b > 0).sum())
        print(f"타석 {len(pa):,}  주자 자리 {occ:,}  "
              f"이름 특정 {known:,} ({known/occ*100:.1f}%)")
    opps = opportunities(pa)
    lg = league_rates(opps)
    if verbose:
        print(f"\n기회 {len(opps):,}건")
        print(lg.to_string())
    return pa, opps, lg

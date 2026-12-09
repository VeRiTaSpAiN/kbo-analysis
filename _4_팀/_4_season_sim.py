"""
시즌 경기별 예상 · 복기 시뮬레이션 (3번 노트북 `_3_season_sim` — 옛 8번, 2026-10-15 사용자 설계)
====================================================================================
LG 경기마다 — 경기 전날까지의 기록(전년도 + 올해)으로 이닝별 예상 득점 · 실점과 선수별 예상 성적을 내고(경기 전 예상),
경기 뒤에는 실제 라인업 · 실제 투수 운용으로 다시 굴려 실제와 견줍니다(복기 — 예측이 아니라 진단).

선수 확률(타석 결과 13개, 예전 엔진 판정 `_1_outcomes`)
  타자(10-15 사용자 확정 — 2026 간이 시험: 시즌 합계 MAE 가 K200 보다 안타 8.3 → 7.2 · 출루 8.2 → 7.8)
    전년도 MIN_PRIOR_PA 타석 이상 → 전년도 벡터 = 전년도 기록을 리그 평균으로 수축(K_BAT 타석),
      올해 벡터 = (올해 결과 수 + K_BLEND × 전년도 벡터) ÷ (올해 타석 + K_BLEND) — 올해 타석이 쌓일수록 올해 쪽
    전년도 MIN_PRIOR_PA 타석 미만(신인 · 새 외국인 · 복귀 · 부상 시즌) → 전년도 안 씀:
      (올해 결과 수 + K_NEW × 리그) ÷ (올해 타석 + K_NEW), 올해 MIN_CUR_PA 타석 미만이면 '기록 없음'
      — 경기 전 라인업에 넣지 않음 · 복기는 그 경기 실제 결과(사용자 10-15). 수축 없이 그대로 쓰면 확률 0 이 생김(2026: 홈런 74경기).
      설정 BAT_NEW_START='집단'(10-22 사용자) → '기록 없음'을 없앰: 올해 MIN_CUR_PA 타석 미만도 (올해 + K_NEW × 집단) ÷ (올해 타석 + K_NEW),
      집단 = 전년도 MIN_PRIOR_PA 타석 미만 타자들의 전년도 결과 합. 경기 전 라인업에서 빼지 않고 복기도 이 확률로(실제 결과로 대신하지 않음).
      설정 BAT_NEW_BASE=w(11-08 사용자, 3번만) → MIN_CUR_PA 갈림 없이 늘 (올해 + K_NEW × 기준) ÷ (올해 타석 + K_NEW), 기준 = (1 − w) × 집단 + w × 리그.
      11-08 클라우드 시험(2025 · 26 전년도 MIN_PRIOR_PA 타석 미만 타자 각 1.7만 타석, 타자 × 투수 log5 로그우도): 고른 w · K_NEW 가 지금 규칙보다 +23.7 ± 20.3 · +13.9 ± 16.8,
      지금 규칙은 올해 20 ~ 99타석 구간을 wOBA 꼴 0.02 높게(리그 평균 기준이 너무 높음) · 0 ~ 19 를 0.025 낮게 봤음 → w 0.5 면 두 해 모두 ±0.006 안. None = 예전 그대로(7번).
    설정 BAT_RULE='감쇠'(11-09 사용자, 3번) → 위 두 갈래 대신 **모든 타자**를 한 식으로:
      v = (올해 + Σₙ BAT_LAM ⁿ × n년 전 결과 수 + BAT_K_DECAY × 기준) ÷ (올해 타석 + Σₙ BAT_LAM ⁿ × n년 전 타석 + BAT_K_DECAY), n = 1 … 있는 만큼(2022까지)
      기준 = 전년도 MIN_PRIOR_PA 미만이면 (1 − BAT_NEW_BASE) × 집단 + BAT_NEW_BASE × 리그, 이상이면 리그.
      11-09 클라우드 시험(2022 ~ 2026 타석표, 2024 · 25 · 26 각각 주 단위 '전날까지' 로그우도, 투수 지금 규칙 고정, 세 해 합 · ± 경기 묶음 SE):
      고른 λ · K 혼합 기준 +349 ± 32(전년도 기준 미만 +148 · 이상 +201) · 기준 이상은 리그 기준이 더 나아(+233) 합치면 ≈ +381. 깊이 1년 +55 → 2년 +293 → 4년 +349.
      사용자 문턱식(문턱을 채우면 멈춤 — 값은 공개본에서 뺌)은 K10 −2,359 · 혼합형 +103 — 멈추는 쪽이 손해.
      고른 값 근처는 2SE 안, K 가 크면 급락. 리그 수준 보정(지난 시즌 결과를 올해 리그 수준으로 비례) +0 → 안 넣음.
  투수: 예전 그대로 — 전년도(K_PIT 수축, 없으면 리그) 위에 올해를 K_BLEND_PIT(설정에 없으면 K_BLEND)로. 올해 · 전년도 기록이
    하나도 없으면 '기록 없음'.
맞대결(투수 × 타자)
  좌우 배율 = 그 (타자 손, 투수 손) 리그 비율 × 리그 전체 ÷ (그 타자 손 리그 비율 × 그 투수 손 리그 비율) — 선수 벡터에 이미 자기 손
  효과가 들어 있어 손별 평균으로 나눔(10-15: 예전 '÷ 리그 전체' 는 좌타 +2.5 % · 우타 −2.3 % 로 손 효과를 두 번 넣었음).
  log5(타자, 투수, 리그) × 좌우 배율을 기준으로, 맞대결 기록(전년도 + 올해 전날까지) n 타석을 K_H2H 로 섞음:
  (n × 맞대결 + K_H2H × log5) ÷ (n + K_H2H). K 값들은 임시 — 2018 ~ 2025 시험으로 고를 예정(사용자 10-15).
진루 = 전년도 리그 실측 전이(결과 × 아웃 · 주자 → 다음 상태 · 득점), 실책 출루 = 타자 아웃(엔진 규칙, 설정 ERRORS_AS_OUTS).
투수 운용(불펜 반영)
  교체 = 전년도 실측 '타석이 끝난 뒤 그 투수가 내려간 비율' — 역할(선발 · 구원) × 투구 수 × 그 경기 실점 × 그 이닝 실점 × 이닝이
  끝났나 칸별(칸 표본이 작으면 위 칸으로 수축). 대량 실점 · 100구 교체를 따로 정하지 않고 실제 비율로(사용자 10-15).
  투구 수 = 그 투수의 타석당 투구 수 실측에서 뽑음(표본이 적으면 리그). 다음 투수 = 다음 타자 손과 같은 손 중
  그 팀에서 구원으로 자주 나온 순(전년도 + 올해 전날까지), 이미 나온 투수는 제외. 연투 · 휴식은 넣지 않음.
불펜 미반영 = 선발이 끝까지 던짐.
"""

import bisect
import hashlib
import os
import pickle
import random
import time

import numpy as np
import pandas as pd

import _1_auto as AUTO          # 12-04 사용자 13 — 타석표 이름표에 구장 이름 규칙(`VER.park_names`)의 계산 지문
import _1_outcomes as OC
import _2_rule1202 as R12       # 12-04 사용자 8 — 타석 도중 투수 교체 타석(`mid_change` — 2번 27 · 54부 · 29 · 34부와 같은 정본)
import _3_analysis_class as AC  # 12-04 사용자 14 — 함수 안 import 를 맨 위로(계산 지문이 따라가게 — 규칙 10)
import _3_kbo_offense as K
import _3_hidden_bunt as HB     # 12-05 사용자 1-1 3번 — 숨은 번트 판정 한 함수
import _3_walkoff as WO         # 12-04 사용자 8 — 끝내기 조건 한 함수(예전 이 모듈 안 사본)
import _4_ver as VER            # 11-26 — 선 쪽 고정 표(`VER.side_on`)

OUTS = ("K", "K1B", "GO", "FO", "FOi", "BB", "HBP", "1Bi", "1B", "2B", "3B", "HR", "4B")
NO = len(OUTS)
IBB = NO
ALL = OUTS + ("IBB",)
OVER = 24
IDX = {o: i for i, o in enumerate(OUTS)}
HIT = [IDX[o] for o in ("1Bi", "1B", "2B", "3B", "HR", "4B")]
# 12-02 사용자 — 2-0 · 3-0 · 3-1 카운트에서 나온 고의4구(다섯 시즌 정규 262 · 포스트 7)는 엔진에서 투수 볼넷(BB)으로 셈 — 감독 거르기 규칙(`ibb_rates` ·
#   `_4_season_ind.ibb_rule`)에서도 빠짐. 공식 기록 표의 고의4구 칸은 그대로. 카운트 = 타석 결과 줄의 balls · strikes(타석 안 마지막 값과 같음 — 882타석 확인).
#   정본은 여기 하나 — `_3_baserun_actual.IBB_AS_BB` · `_4_adjusted.IBB_AS_BB` 는 같은 값의 사본(다르면 `_4_season_run` · `_4_pitchdiff` 가 import 때 멈춤)
IBB_AS_BB = ((2, 0), (3, 0), (3, 1))
# 12-04 사용자 8 — 2-1 카운트 고의4구 가운데 마지막 두 공이 연속 볼인 것(다섯 시즌 정규 9 — 2번 23부 볼넷++ `_2_walk_type.IBB_21` 과 같은 판정)도 볼넷.
#   **임시** — 사용자가 뺄 수 있음(False 로). 9 · 10 · 11번(`_4_adjusted.IBB_AS_BB`)에는 넣지 않음(엔진 · 23부만).
IBB_21_BB = True
MID_COL = "도중교체"     # 12-04 사용자 8 — 타석 도중 투수 교체 타석(투수 입력 재료에서 뺌 — `_counts` 가 투수 열쇠로 셀 때)
WO_COL = "끝내기"        # 12-04 사용자 8 — 끝내기 타석(`_3_walkoff`)
# 12-02 사용자 — 투수 몫 결과(상대 타자 · 결과 13칸 · 맞대결)는 기록 투수(규칙 9.16⒣ — 1번 `parse_relay` 가 만든 `rec_pitcher_code`).
#   마운드 순서 · 투구 수 · 피로 · 강판 · 불펜 고르기 · 복기 순서는 던진 투수(`pitcher_code`) 그대로
PIT_KEY = "rec_pitcher_code"
TRACK = ["cross_plate_x", "top_sz", "bottom_sz", "x0", "y0", "z0", "vx0", "vy0", "vz0", "ax", "ay", "az",
         "plate_x", "plate_z", "flight_time", "pfx_x", "pfx_z", "in_zone", "speed_mph"]


# ============================================================ 1. 타석 표
def load(path="kbo_all_regular.csv"):
    cols = pd.read_csv(path, nrows=0).columns
    d = pd.read_csv(path, low_memory=False, usecols=[c for c in cols if c not in TRACK])
    d = d[d.season.notna()].copy()
    d["season"] = d.season.astype(int).astype(str)
    return d


def _state(o, b1, b2, b3):
    return int(o) * 8 + int(b1 > 0) + 2 * int(b2 > 0) + 4 * int(b3 > 0)


def _n_out(res, mv, ev):
    """그 타석 글에 적힌 아웃 수 — 타자 결과의 '아웃'(낫아웃 출루 글은 빼고 봄) + 주자 글마다 '아웃'(겹친 글은 한 번). 경기 마지막 타석에만 씀."""
    import re as _re
    res = _re.sub(r"낫\s?아웃", "", res if isinstance(res, str) else "")
    segs = []
    for s_ in (mv, ev):
        if isinstance(s_, str):
            segs += [e.strip() for e in s_.split(" | ") if e.strip()]
    return int("아웃" in res) + sum(1 for e in dict.fromkeys(segs) if "아웃" in e)


_POS_RX = None


def fielder_of(t):
    """타석 결과 글에서 그 타구를 잡은 야수(투수 · 포수 · 1루수 · 2루수 · 3루수 · 유격수 · 좌익수 · 중견수 · 우익수) — 11-10 '가능 타구'.
    번트 · 실책 · 파울플라이 글은 None(타구 성질 분포에서 뺌). 2027 부터 사용자가 직접 판정한 값이 있으면 그 값이 우선(직접수정 체계)."""
    global _POS_RX
    if not isinstance(t, str):
        return None
    if _POS_RX is None:
        import re as _re
        _POS_RX = (_re.compile("(투수|포수|1루수|2루수|3루수|유격수|좌익수|중견수|우익수)"), _re.compile("번트|실책|파울플라이"))
    t = t.split(":", 1)[-1]
    if _POS_RX[1].search(t):
        return None
    m = _POS_RX[0].search(t)
    return m.group(1) if m else None


_DIR_RX = None


def direction_of(t):
    """안타 글의 타구 방향(좌익수 왼쪽 · 좌익수 · 좌익수 오른쪽 · 좌중간 · 중견수 왼쪽 · 중견수 · 중견수 오른쪽 · 우중간 · 우익수 왼쪽 · 우익수 · 우익수 오른쪽) — 11-10 '가능 타구'
    (단타 때 1루 주자의 3루 진루). 내야 쪽 · 번트 · 실책 글은 None."""
    global _DIR_RX
    if not isinstance(t, str):
        return None
    if _DIR_RX is None:
        import re as _re
        _DIR_RX = (_re.compile(r"^(좌익수 왼쪽|좌익수 오른쪽|좌익수|좌중간|중견수 왼쪽|중견수 오른쪽|중견수|우중간|우익수 왼쪽|우익수 오른쪽|우익수)"),
                   _re.compile("번트|실책"))
    t = t.split(":", 1)[-1].strip()
    if _DIR_RX[1].search(t):
        return None
    m = _DIR_RX[0].match(t)
    return m.group(1) if m else None


ANALYSIS_FC = True       # 11-14 사용자 — 야수선택(모두 삶)을 전이표에 실측대로 넣음(땅볼인데 아웃이 안 나는 갈래). False 면 예전처럼 뺌
ANALYSIS_END = True      # 11-14 사용자 — 전이표 재료의 끝 상황을 분석 끝 상황으로(안타 뒤 실책 진루 · 안타 때 더 가다 잡힌 아웃 · 땅볼 때 송구 사이 진루를 뺌, 타석표 s1a · runs_a · outs_made_a)
ANALYSIS_DP = True       # 11-14 사용자 — 실책이 낀 땅볼의 병살 여부를 분석 타석표의 병살 확률로(타석표 '병살값'). False 면 실제 아웃 수 그대로
ANALYSIS_OC = True       # 11-14 사용자 — 타석 결과 칸에 분석 결과를 씀(기록은 KBO 그대로). False 면 11-12 까지와 같음


IPHR_AS_3B = True        # 11-19 사용자 — 그라운드홈런은 엔진에서 3루타 타구로(타석 결과 칸 '3B' · 타석표 '그홈' 칸). 득점 · 타점 · 끝 상황은 실제 그대로이고
#                          (타자 득점을 그 타석에서 인정 — 뒤 타석에서 다시 세지 않음), 전이표 · 타구 × 24상황 표 재료에서는 그 타석을 뺌(타자가 득점하는 3루타가 섞이지 않게).
#                          예전 '4B' 칸(홈런과 같은 진루)은 한 해 2 ~ 5개뿐이라 좌우 · 홈 배율이 0 이 되는 손 조합이 생겼음. False 면 예전


# 11-30 사용자 — 투구 수 재료는 실제 그대로(던진 공은 던진 대로 · 공 줄이 없는 자동 고의4구는 0구). 중계 공 줄이 빠지거나 겹쳐 기록판
#   (= KBO 게임센터 확인, `결과/공식대조_판정.csv` 11-09 '투구 수만 다름 — 중계가 끊겨 보정한 경기')과 다른 2024 세 경기 14등판은
#   엔진 재료에서만 기록판에 맞춤(수집 CSV 는 그대로). 공 번호가 끊긴 타석에 더하고, 겹친 타석에서 빼고, 자리를 모르면 그 등판 마지막 타석에.
#   열쇠 = (경기, 타석 번호 × 10) → 더할 공 수.
PITCH_FIX = {
    ("20240404LTHH02024", 530): 2, ("20240404LTHH02024", 550): 2, ("20240404LTHH02024", 590): -2,    # 윌커슨 82 → 84(3 · 4구 빠짐 / 4 · 5구 빠짐 / 2 · 3구 겹침)
    ("20240404LTHH02024", 930): -1,                                                                  # 박상원 13 → 12(1구 겹침)
    ("20240404LTHH02024", 900): 2,                                                                   # 김상수 22 → 24(문현빈 유격수 땅볼 — 공 줄 없음 · 등판 마지막 타석)
    ("20240504OBLG02024", 520): -1,                                                                  # 이병헌 21 → 20(1구 겹침)
    ("20240504OBLG02024", 870): 1,                                                                   # 박명근 9 → 10(2구 빠짐)
    ("20240504OBLG02024", 271): -1,                                                                  # 최준호 66 → 65(2구 겹침)
    ("20240504OBLG02024", 580): 1,                                                                   # 손주영 96 → 97(1구 빠짐)
    ("20240504OBLG02024", 880): -1,                                                                  # 김진성 15 → 14(5구 겹침)
    ("20240724WOOB02024", 930): 1,                                                                   # 김연주 19 → 20(자리 모름 — 등판 마지막 타석)
    ("20240724WOOB02024", 371): 1,                                                                   # 하영민 103 → 104(1구 빠짐)
    ("20240724WOOB02024", 840): 1,                                                                   # 이영하 19 → 20(1구 빠짐)
    ("20240724WOOB02024", 560): -1,                                                                  # 곽빈 110 → 109(1구 겹침)
    ("20240724WOOB02024", 760): 2,                                                                   # 조영건 31 → 33(자리 모름 — 등판 마지막 타석)
    ("20240724WOOB02024", 650): 1, ("20240724WOOB02024", 661): 1,                                    # 김강률 15 → 17(1 · 2구 빠짐 · 8구 겹침 / 1구 빠짐)
}
PITCH_FIX_SUM = {      # (경기, 투수 코드) → 기록판 투구 수. 맞춘 뒤 등판 합이 이 값과 다르면 멈춤(수집 CSV 가 다시 만들어져 공 줄이 바뀐 경우)
    ("20240404LTHH02024", 53546): 84, ("20240404LTHH02024", 67703): 12, ("20240404LTHH02024", 76430): 24,
    ("20240504OBLG02024", 52204): 20, ("20240504OBLG02024", 53139): 10, ("20240504OBLG02024", 53259): 65,
    ("20240504OBLG02024", 67143): 97, ("20240504OBLG02024", 75867): 14,
    ("20240724WOOB02024", 54368): 20, ("20240724WOOB02024", 64350): 104, ("20240724WOOB02024", 66291): 20,
    ("20240724WOOB02024", 68220): 109, ("20240724WOOB02024", 69360): 33, ("20240724WOOB02024", 77263): 17,
}
_PITCH_FIX_GAMES = frozenset(g for g, _ in PITCH_FIX)


def pitch_counts(d, pa):
    """타석마다 (투구, 시작투구, 끝투수투구, 도중투구) — 11-30 사용자.
    투구 = 그 타석의 실제 공 줄(`pitch_result` 가 있는 줄) 수 + `PITCH_FIX`. 공 줄이 없는 자동 고의4구는 0(예전엔 1).
    시작투구 = 그 타석을 끝낸 투수가 그 경기에서 이 타석 전까지 던진 실제 공 수(맞춤 포함). 예전엔 1번 `pitcher_pitch_no` − 1 이었는데,
      그 칸은 공이 아닌 줄(교체 · 고의4구 결과 · 경기 끝 메모)에도 번호가 붙어 부풀려졌음.
    끝투수투구 = 그 타석을 끝낸 투수가 그 타석에서 던진 공(맞춤 포함). 타석 도중에 투수가 바뀌지 않은 타석은 투구와 같음
      (앞 투수 3구 뒤 교체 · 다음 투수 2구로 끝냄 → 투구 5 · 끝투수투구 2).
    도중투구 = 그 투수가 그 경기에서 **마지막으로 끝낸 타석** 뒤에, 자기가 끝내지 못한 타석에서 더 던진 공 — 그 마지막 줄에만 실림(그 밖의 줄은 0). 두 경우:
      ① 타석 도중에 내려감(앞 예의 3구) ② 주루사 등으로 이닝이 끝나 타석이 완성되지 않은 채 내려감(타석표에 줄이 없는 공).
      그 투수의 타석 뒤 투구 수(강판 투구 수) = 시작투구 + 끝투수투구 + 도중투구(`pc_after`) — 등판 마지막 줄의 이 값 = 기록판 투구 수.
      등판 중간에 낀 미완료 타석 공 · 끝낸 타석이 아직 없을 때 던진 공은 도중투구에 안 실리고, 그 뒤 타석의 시작투구에 들어 있음.
    공 줄이 없는데 고의4구가 아닌 타석(맞춤 표에 없는 것)이 있거나, 맞춘 등판의 합이 기록판과 다르거나, 투수 코드가 빈 줄이 있으면 목록을 찍고 멈춤."""
    if pa.pitcher_code.isna().any():
        raise ValueError("투수 코드가 빈 타석이 있습니다 — 수집 원본을 확인해야 합니다(빈 채로 두면 투구 수 · 강판 · 등판 계산에서 조용히 빠짐):\n"
                         + pa.loc[pa.pitcher_code.isna(), ["game_id", "pa_no", "pitcher_name", "pa_result"]].head(30).to_string(index=False))
    _nb = d.pitch_result.notna() & d.pitcher_code.isna()
    if _nb.any():
        raise ValueError("투수 코드가 빈 공 줄이 있습니다 — 수집 원본을 확인해야 합니다:\n"
                         + d.loc[_nb, ["game_id", "pa_no", "pitch_result"]].head(30).to_string(index=False))
    b = d.loc[d.pitch_result.notna(), ["game_id", "pa_no", "pitcher_code"]]
    n_pa = b.groupby(["game_id", "pa_no"]).size()
    ix = pd.MultiIndex.from_arrays([pa.game_id, pa.pa_no])
    fix = np.zeros(len(pa), dtype=int)
    for i in np.flatnonzero(pa.game_id.isin(_PITCH_FIX_GAMES).to_numpy()):
        fix[i] = PITCH_FIX.get((pa.game_id.iat[i], int(round(float(pa.pa_no.iat[i]) * 10))), 0)
    npit = n_pa.reindex(ix).fillna(0).astype(int).to_numpy() + fix
    zero = (npit <= 0) & ~pa.pa_result.fillna("").str.contains("고의4구", regex=False).to_numpy()
    if zero.any():
        raise ValueError("공 줄이 없는 타석(고의4구 아님)이 있습니다 — 기록판 투구 수를 확인해 `_4_season_sim.PITCH_FIX` 에 넣을지 정해야 합니다:\n"
                         + pa.loc[zero, ["game_id", "pa_no", "pitcher_code", "pa_result"]].to_string(index=False))
    own = b.groupby(["game_id", "pitcher_code", "pa_no"]).size().rename("n").reset_index()
    rows = pd.DataFrame({"game_id": pa.game_id.to_numpy(), "pitcher_code": pa.pitcher_code.to_numpy(), "pa_no": pa.pa_no.to_numpy(),
                         "fix": fix, "row": np.arange(len(pa))})
    t = own.merge(rows, on=["game_id", "pitcher_code", "pa_no"], how="outer")
    t["n"] = t.n.fillna(0) + t.fix.fillna(0)
    t = t.sort_values(["game_id", "pitcher_code", "pa_no"], kind="stable")
    t["before"] = t.groupby(["game_id", "pitcher_code"]).n.cumsum() - t.n
    tot = t[t.game_id.isin(_PITCH_FIX_GAMES)].groupby(["game_id", "pitcher_code"]).n.sum()
    bad = [(g, p, int(n), PITCH_FIX_SUM[(g, int(p))]) for (g, p), n in tot.items()
           if (g, int(p)) in PITCH_FIX_SUM and int(n) != PITCH_FIX_SUM[(g, int(p))]]
    if bad:
        raise ValueError("맞춘 등판의 투구 수 합이 기록판과 다릅니다(경기 · 투수 · 지금 합 · 기록판) — 수집 CSV 의 공 줄이 바뀌었으면 "
                         "`_4_season_sim.PITCH_FIX` 를 다시 맞춰야 합니다: " + str(bad))
    fin = t[t.row.notna()].set_index("row")
    start = fin.before.reindex(np.arange(len(pa))).fillna(0)
    own_n = fin.n.reindex(np.arange(len(pa))).fillna(0)
    # 타석 도중에 내려간 투수의 공(타석표 줄이 없는 줄) → 같은 경기 · 같은 투수가 그 전에 마지막으로 끝낸 타석 줄에
    #   — 그 투수가 그 경기에서 **마지막으로** 끝낸 타석 줄에만(중간에 낀 미완료 타석 공은 다음 줄의 시작투구에 이미 들어 있음 — 중간 줄에 실으면 그 줄의 타석 뒤 투구 수가 부풀려짐)
    t["_last"] = t.row.groupby([t.game_id, t.pitcher_code]).ffill()
    t["_end"] = t.row.groupby([t.game_id, t.pitcher_code]).transform("last")
    midr = t[t.row.isna() & t["_last"].notna() & (t["_last"] == t["_end"]) & (t.n > 0)]
    mid = midr.groupby("_last").n.sum().reindex(np.arange(len(pa))).fillna(0)
    return npit, start.astype(int).to_numpy(), own_n.astype(int).to_numpy(), mid.astype(int).to_numpy()


# ---------------------------------------------------------------- 11-30 사용자 — 새 칸 셋(끝투수투구 · 도중투구 · 엔진제외_범위)
EXC_COL = "엔진제외_범위"
NEW_COLS = ("끝투수투구", "도중투구", EXC_COL, PIT_KEY, "IBB볼넷", MID_COL, WO_COL)      # 12-02 — 기록 투수 · 고의4구를 볼넷으로 센 표시 · 12-04 도중 교체 · 끝내기
_EXC_ROWS = (VER.EXC_GAME, VER.EXC_APP)                      # 배우는 재료에서 타석 줄째 뺌
_EXC_PITCH = (VER.EXC_GAME, VER.EXC_APP, VER.EXC_PITCH)      # 투구 수 · 강판 재료에서 뺌(타석 결과는 '투구수만' 줄도 남음)


def need_cols(pa, where=""):
    """타석표에 새 칸(끝투수투구 · 도중투구 · 엔진제외_범위)이 없으면 빠진 칸 이름을 찍고 멈춤(11-30 사용자 — 옛 저장본을 조용히 쓰지 않게)."""
    miss = [c for c in NEW_COLS if c not in pa.columns]
    if miss:
        raise KeyError(f"타석표에 칸이 없습니다: {miss}{' — ' + where if where else ''} · 11-30 뒤의 `_4_season_sim.pa_table` 로 다시 만든 타석표가 필요합니다")


def mat(pa):
    """배우는 재료용 타석표 — `엔진제외_범위` 가 경기째 · 등판전부인 줄을 뺌(선수 벡터 · 리그 평균 · 전이 · 고의4구 · 좌우 · 구장 · 맞대결 등 확률을 배우는 계산).
    흐름 계산(피로 · 연투 · 명단 · 등판 횟수 · 손 표 · 그날 나온 선수 · 주 역할)은 이 함수를 거치지 않은 표를 씀."""
    need_cols(pa, "mat")
    return pa[~pa[EXC_COL].isin(_EXC_ROWS)]


def mat_pitch(pa):
    """투구 수 · 강판 재료용 타석표 — 경기째 · 등판전부 · 투구수만 줄을 뺌(강판 표 · 팀 강판 · 투수별 강판 · 강판 이닝 · 투구 수 표본)."""
    need_cols(pa, "mat_pitch")
    return pa[~pa[EXC_COL].isin(_EXC_PITCH)]


def pc_after(pa):
    """타석 뒤 그 투수의 투구 수(강판 투구 수) = 시작투구 + 끝투수투구 + 도중투구 — 강판 표 · 팀 강판 · 투수별 강판이 같이 씀."""
    return (pa["시작투구"] + pa["끝투수투구"] + pa["도중투구"]).to_numpy()


_HEAD_RX = None


def exc_col(d, pa):
    """타석마다 `엔진제외_범위`(안뺌 / 경기째 / 등판전부 / 투구수만) — 판정표 `판정표/엔진제외_경기등판.csv`(`VER.exc_table`)를 붙임.
    자동으로 찾은 것과 판정표가 다르면 목록을 찍고 멈춤(판단은 사용자 — 빼지 않기로 한 것은 판정표에 '안뺌' 줄로 적음):
      ① 원본 안내문의 '헤드샷 관련 퇴장' 투수와 바로 다음 투수 ② 선발이 타자 두 명 이하만 상대한 경기 ③ 판정표의 등판이 그 경기 타석표에 없음."""
    global _HEAD_RX
    T = VER.exc_table()
    games, apps = T["games"], T["apps"]
    gid = pa.game_id.astype(str).to_numpy()
    pc = pa.pitcher_code.astype(int).to_numpy()
    out = np.array([VER.EXC_GAME if g in games else apps.get((g, p), VER.EXC_NONE) for g, p in zip(gid, pc)], dtype=object)
    have = set(gid)
    seen = set(zip(gid, pc))
    bad = [f"판정표의 등판이 타석표에 없음: {g} {p} ({k})" for (g, p), k in apps.items() if g in have and (g, p) not in seen]
    known = lambda g, p: g in games or (g, int(p)) in apps
    if "other_events" not in d.columns:
        raise KeyError("원본에 'other_events' 칸이 없습니다 — 헤드샷 퇴장을 판정표와 맞춰 볼 수 없습니다")
    ev = d.other_events
    hs = d[ev.notna() & ev.astype(str).str.contains("헤드샷 관련 퇴장", regex=False)]
    if len(hs):
        import re as _re
        if _HEAD_RX is None:
            _HEAD_RX = _re.compile(r"헤드샷 관련 퇴장: (\S+) (.+?)\s*(\||$)")
        order = [c for c in ("game_id", "pa_no", "pitch_no_in_pa") if c in d.columns]
        for g0, hh in hs.groupby("game_id"):
            g = d[d.game_id == g0].sort_values(order, kind="stable").reset_index(drop=True)
            for i in np.flatnonzero((g.other_events.notna() & g.other_events.astype(str).str.contains("헤드샷 관련 퇴장", regex=False)).to_numpy()):
                r = g.iloc[i]
                m = _HEAD_RX.search(str(r.other_events))
                name = m.group(2).strip() if m else None
                if name is not None and r.pitcher_name == name:
                    ej = r.pitcher_code
                else:
                    cand = g[g.pitcher_name == name].pitcher_code.dropna().unique() if name is not None else []
                    ej = cand[0] if len(cand) == 1 else None
                if ej is None or ej != ej:
                    bad.append(f"헤드샷 퇴장 투수를 못 찾음: {g0} {r.other_events}")
                    continue
                if not known(str(g0), ej):
                    bad.append(f"헤드샷 퇴장 투수가 판정표에 없음: {g0} {name}({int(ej)})")
                after = g[(g.index > i) & (g.field_team == r.field_team) & (g.pitcher_code != ej) & g.pitcher_code.notna()]
                if len(after) and not known(str(g0), after.pitcher_code.iloc[0]):
                    bad.append(f"헤드샷 퇴장 바로 다음 투수가 판정표에 없음: {g0} {after.pitcher_name.iloc[0]}({int(after.pitcher_code.iloc[0])})")
    st = pa[pa.pitcher_role.eq("선발")].groupby(["game_id", "pitcher_code"]).size()
    for (g0, p0), n in st[st <= 2].items():
        if not known(str(g0), p0):
            bad.append(f"선발이 타자 {int(n)}명만 상대한 경기가 판정표에 없음: {g0} 투수 {int(p0)}")
    if bad:
        raise ValueError("엔진 제외 판정표(`판정표/엔진제외_경기등판.csv`)와 자동으로 찾은 것이 다릅니다 — 사용자가 판단해 판정표에 넣어야 합니다"
                         "(빼지 않으려면 뺄범위 '안뺌'):\n  " + "\n  ".join(bad))
    return out


def pa_table(d):
    """타석마다 엔진 결과 · 시작/끝 상태 · 득점 · 투구 수 · 그 투수의 시작 투구 수 · 교체 여부."""
    pa = K.pa_table(d, verbose=False).sort_values(["game_id", "pa_no"]).reset_index(drop=True)
    pa["stadium"] = VER.park_names(pa.stadium, pa.game_date)        # 12-02 사용자 — 옛 대전 · 한밭 = '한밭' · 2025-03-28 부터 대전 = '대전 볼파크'(`_4_ver.park_name`)
    if PIT_KEY not in pa.columns:                                   # 12-02 사용자 — 기록 투수 칸(1번을 다시 돌리기 전의 옛 타석표면 멈춤)
        raise KeyError(f"타석표에 `{PIT_KEY}`(기록 투수) 칸이 없습니다 — 12-02 부터 1번(_1_collect)이 만듭니다. 1번을 다시 돌려 `kbo_*.csv` 를 새로 만드세요")
    _rp = pd.to_numeric(pa[PIT_KEY], errors="coerce")
    if _rp.isna().any():                                            # 조용히 던진 투수로 바꾸지 않고 멈춤
        raise ValueError("기록 투수 칸이 빈 타석:\n" + pa.loc[_rp.isna(), ["game_id", "pa_no", "pitcher_name", "pa_result"]].head(30).to_string(index=False))
    pa[PIT_KEY] = _rp.astype(pa.pitcher_code.dtype)
    _nm = d.loc[d.pitcher_code.notna(), ["pitcher_code", "pitcher_name"]].drop_duplicates("pitcher_code")
    pa["rec_pitcher_name"] = pa[PIT_KEY].map(pd.Series(_nm.pitcher_name.to_numpy(), index=pd.to_numeric(_nm.pitcher_code).to_numpy()))
    if pa.rec_pitcher_name.isna().any():                            # 이름이 없으면 묶음(외국인 · 신인) 판정이 조용히 '국내' 가 됨 → 멈춤
        raise ValueError("기록 투수 이름을 못 찾은 타석:\n" + pa.loc[pa.rec_pitcher_name.isna(), ["game_id", "pa_no", PIT_KEY]].head(30).to_string(index=False))
    _ro = VER.rec_only_note(pa.season, pa.pitcher_code, pa[PIT_KEY], pa.rec_pitcher_name)      # 12-02 사용자 — 기록 투수로만 나오는 코드는 알림 한 줄(멈추지 않음 · 계산은 그대로)
    if _ro:
        print(_ro)
    _h1 = np.asarray(HB.first(pa), dtype=bool)                     # 12-05 사용자 1-1 3번 — 숨은 번트 1등급(188건)도 희생 시도처럼 선수 확률에서 뺌
    sac = [OC.is_sac_attempt(t, a, b, c, o) or bool(h) for t, a, b, c, o, h in zip(pa.pa_result, pa.on_1b, pa.on_2b, pa.on_3b, pa.outs, _h1)]
    oc = []
    for t, s in zip(pa.pa_result, sac):
        if OC.is_iphr(t):
            oc.append("3B" if IPHR_AS_3B else "4B"); continue      # 11-19 — 그라운드홈런 = 3루타 타구(IPHR_AS_3B)
        if OC.outcome_of(t, full=True, foi_label="FOi") == "IBB":
            oc.append("IBB"); continue
        oc.append(OC.outcome_of(t, full=True, foi_label="FOi", model=True, sac=s))
    pa["oc"] = oc
    pa.loc[_h1, "oc"] = None                                        # 12-05 사용자 1-1 3번 — 숨은 번트 1등급은 원문에 '번트' 글자가 없어 `outcome_of` 가 못 빼므로 여기서 비움(선수 확률에서 뺌)
    # 12-05 사용자 1-1 — 번트 규칙 재료 칸(엔진 결과 판정은 안 바꿈): 희생 시도 · 숨은 번트 1등급 = 번트시도, 2 ~ 4등급 = 번트측정뺌(규칙 측정의 분자 · 분모에서 뺌), 번트갈래(9.08)
    pa["숨은번트"] = _h1
    pa["번트시도"] = np.asarray(sac, dtype=bool)
    pa["번트측정뺌"] = np.asarray(HB.measure_out(pa), dtype=bool)
    _tx = pa.pa_result.fillna("").astype(str)
    pa["번트갈래"] = np.where(~pa["번트시도"], "", np.select([_tx.str.contains("병살"), _tx.str.contains("번트안타") & ~pa["숨은번트"], _tx.str.contains("희생번트") & ~pa["숨은번트"]],
                                                         ["병살", "번트안타", "희생번트"], "실패(타수)"))
    _b = pd.to_numeric(pa.balls, errors="coerce").fillna(0).astype(int).to_numpy()
    _s = pd.to_numeric(pa.strikes, errors="coerce").fillna(0).astype(int).to_numpy()
    pa["IBB볼넷"] = (pa.oc.to_numpy() == "IBB") & np.array([(b_, s_) in IBB_AS_BB for b_, s_ in zip(_b, _s)], dtype=bool)   # 12-02 사용자 — 위 `IBB_AS_BB`
    _n21 = 0
    if IBB_21_BB:                                                   # 12-04 사용자 8 — 2-1 고의4구 가운데 마지막 두 공이 연속 볼(임시 · `_2_walk_type.ibb_pas` 와 같은 판정)
        _c21 = (pa.oc.to_numpy() == "IBB") & (_b == 2) & (_s == 1)
        if _c21.any():
            _k21 = set(zip(pa.game_id[_c21], pa.pa_no[_c21]))
            _pr = d[pd.to_numeric(d.pitch_no_in_pa, errors="coerce").fillna(0) >= 1]
            _pr = _pr[[k in _k21 for k in zip(_pr.game_id, _pr.pa_no)]]
            _pr = _pr.assign(_pn=pd.to_numeric(_pr.pitch_no_in_pa, errors="coerce")).sort_values(["game_id", "pa_no", "_pn"])     # 검토 — 공 번호를 숫자로 정렬
            _nopitch = len(_k21) - _pr.groupby(["game_id", "pa_no"]).ngroups
            if _nopitch:
                print(f"  알림 — 2-1 고의4구 가운데 공 줄이 없는 타석 {_nopitch}(볼넷으로 안 셈)")
            _l2 = _pr.groupby(["game_id", "pa_no"]).pitch_result.agg(lambda v: tuple(v.astype(str))[-2:])
            _m21 = _c21 & np.array([_l2.get((g, n), ()) == ("볼", "볼") for g, n in zip(pa.game_id, pa.pa_no)], dtype=bool)
            _n21 = int(_m21.sum())
            pa["IBB볼넷"] = pa["IBB볼넷"].to_numpy() | _m21
    pa.loc[pa["IBB볼넷"], "oc"] = "BB"
    print(f"  타석표 — 2-0 · 3-0 · 3-1 고의4구를 볼넷으로 센 타석 {int(pa['IBB볼넷'].sum()) - _n21}(다섯 시즌 정규 262 · 포스트 7) · 2-1 연속 볼(임시, 12-04) {_n21}(다섯 시즌 정규 9) · 남은 고의4구 {int((pa.oc == 'IBB').sum())}")
    _mc = R12.mid_change(d)
    pa[MID_COL] = R12.mid_mask(pa, _mc)                              # 12-04 사용자 8 — 타석 도중 투수 교체(투수 입력 재료에서 뺌 — `pit_view`)
    if len(_mc) and not pa[MID_COL].any():                          # 검토 — 열쇠 꼴이 달라 조용히 0 이 되지 않게
        raise ValueError(f"pa_table: 도중 교체 타석 {len(_mc)}개를 타석표에 하나도 못 붙임(game_id · pa_no 꼴 확인)")
    print(f"  타석표 — 타석 도중 투수 교체 타석 {int(pa[MID_COL].sum())}(다섯 시즌 정규 242 — 투수 입력 재료에서 뺌, 타자 쪽 · 흐름은 그대로)")
    pa["그홈"] = [bool(OC.is_iphr(t)) for t in pa.pa_result]        # 11-19 — 그라운드홈런 타석(전이표 · 타구 표 재료에서 뺌, 기록 표시에 씀)
    _dpv = {}
    if ANALYSIS_DP:                                                 # 11-14 — 실책 때문에 병살이 안 된 땅볼의 병살 값(확률, `_3_analysis_class.dp_override`)
        _dpv = AC.dp_override(d, pa)
    if ANALYSIS_OC:                                                 # 11-14 — 분석 결과가 엔진 판정과 다른 타석(내야수 맞고 내야수 1루타 = 내야안타 등, `_3_analysis_class.oc_override`)
        ov = AC.oc_override(d, pa)
        if ov:
            key = list(zip(pa.game_id, pa.pa_no.astype(float)))
            pa["oc"] = [ov[k][0] if k in ov else o for k, o in zip(key, pa.oc)]
    pa["야수"] = [fielder_of(t) for t in pa.pa_result]              # 11-10 — 잡은 야수(가능 타구, `_4_season_ind.ball_possible`)
    pa["방향"] = [direction_of(t) for t in pa.pa_result]            # 11-10 — 안타 방향(단타 때 1루 주자 3루 진루)
    pa["투구"], pa["시작투구"], pa["끝투수투구"], pa["도중투구"] = pitch_counts(d, pa)   # 11-30 — 실제 공 줄만 셈(고의4구 0구 · 기록판 맞춤 · 공이 아닌 줄은 안 셈) · 끝낸 투수 몫 · 타석 도중에 내려간 투수 몫
    pa[EXC_COL] = exc_col(d, pa)                                    # 11-30 — 배우는 재료에서 뺄 범위(판정표, 자동으로 찾은 것과 다르면 멈춤)
    pa["s0"] = [_state(o, a, b, c) for o, a, b, c in zip(pa.outs, pa.on_1b, pa.on_2b, pa.on_3b)]
    half = pa.game_id + "_" + pa.inning.astype(str) + pa.half.astype(str)
    same = half.eq(half.shift(-1))
    last_game = pa.game_id.ne(pa.game_id.shift(-1))
    # 경기 마지막 타석(11-08 고침 — 예전엔 9회 이후 말 공격이면 모두 끝내기로, 1아웃 이하 시작이면 모두 중단 경기로 보고 비웠음:
    #   2026 홈팀이 지거나 비긴 356경기의 마지막 3아웃 타석 · 병살로 끝난 경기 등이 전이표 · 엔진 기준 득점에서 빠졌음)
    #   끝내기 = 말 공격 · 홈팀 승. 그 밖은 그 타석 글에 적힌 아웃으로 3아웃이 됐을 때만 이닝 끝(우천 중단 등은 비움).
    # 12-04 사용자 8 — 끝내기 = `_3_walkoff` 한 함수(경기 마지막 타석 · 말 공격 · 홈팀 승 · 결승점이 그 타석에서 남). 예전 사본(마지막 타석 · 말 · 홈팀 승)과 다른 곳:
    #   콜드 등으로 말 공격 중 끝난 경기의 마지막 타석(결승점이 그 타석에서 나지 않음)은 끝내기가 아님 — 그 타석은 3아웃이 아니면 아래 `~(last_game & ~ended3)` 로 비움(같음).
    _wt = WO.walkoff_pas(d.reset_index(drop=True))
    pa[WO_COL] = WO.mask(pa, _wt)
    if len(_wt) and int(pa[WO_COL].sum()) != len(_wt):               # 검토 — 끝내기 타석을 다 붙였는지(조용히 0 · 일부만이 되지 않게)
        raise ValueError(f"pa_table: 끝내기 타석 {len(_wt)}개 가운데 {int(pa[WO_COL].sum())}개만 타석표에 붙음")
    walk = pd.Series(pa[WO_COL].to_numpy(), index=pa.index)
    # 12-05 사용자 답 ⑥ ⑦ — 새 원칙: 불확실 끝내기(단타 · 남은 주자 2루타)는 결과를 비워 선수 확률에서 뺌. 넣는 끝내기는 결과 그대로 + 글에서 읽은 끝 상태(`WO.end_state`) —
    #   끝 상태가 애매한 타석 · 안타 아닌 끝내기(희생플라이 · 뜬공 · 땅볼 …)에서 득점하지 않은 주자가 남은 타석은 전이표(끝 상태)에서만 뺌(그 주자의 이동을 셀 수 없어서 — 12-05 답 ⑥ 예외)
    _dd = d.reset_index(drop=True)
    _wdrop = WO.mask(pa, WO.drop_pas(_dd, _wt))
    _wes = WO.end_state(_dd, _wt)
    pa.loc[_wdrop, "oc"] = None
    _ok = _wes[(_wes.애매 == "") & ~_wes.뺌 & (_wes.득점안한주자.map(len) == 0)]
    if len(_wt) and (int(_wes.뺌.sum()) + len(_ok) + int(((_wes.애매 != "") & ~_wes.뺌).sum()) + int(((_wes.애매 == "") & ~_wes.뺌 & (_wes.득점안한주자.map(len) > 0)).sum()) != len(_wt)
                     or ((_wes.애매 != "") & ~_wes.뺌).sum() > 0.3 * max(1, int((~_wes.뺌).sum()))):      # 리뷰 — 합이 안 맞거나 애매가 30 % 를 넘으면(주자 글 꼴이 바뀜 등) 멈춤
        raise ValueError(f"pa_table: 끝내기 끝 상태 — 넣음 {len(_ok)} · 뺌 {int(_wes.뺌.sum())} · 애매 {int(((_wes.애매 != '') & ~_wes.뺌).sum())} / {len(_wt)} — 주자 글 꼴 확인")
    _wfill = dict(zip(zip(_ok.game_id.astype(str), _ok.pa_no.astype(float)), _ok.s1))
    print(f"  타석표 — 끝내기 {len(_wt)}: 뺌(불확실) {int(_wdrop.sum())} · 끝 상태 넣음 {len(_wfill)} · 끝 상태 애매 {int((_wes.애매 != '').sum())}"
          f" · 득점 안 한 주자가 남은 안타 아닌 끝내기(전이표에서 뺌) {int(((_wes.애매 == '') & (_wes.득점안한주자.map(len) > 0)).sum())}")
    n_out = [_n_out(a, b, c) for a, b, c in zip(pa.pa_result, pa.runner_moves, pa.runner_events)]
    ended3 = (pd.to_numeric(pa.outs, errors="coerce").fillna(0) + pd.Series(n_out, index=pa.index)) >= 3
    end_ok = (~same) & pa.oc.isin(["K", "GO", "FO", "FOi"]) & ~walk & ~(last_game & ~ended3)
    pa["s1"] = np.where(same, pa.s0.shift(-1), np.where(end_ok, OVER, np.nan))
    if _wfill:                                                      # 12-05 답 ⑥ — 넣는 끝내기의 기록된 끝 상태
        _kk = list(zip(pa.game_id.astype(str), pd.to_numeric(pa.pa_no, errors="coerce").astype(float)))
        pa["s1"] = [_wfill.get(k, v) if w else v for k, v, w in zip(_kk, pa.s1, walk)]
    pa["runs"] = pa.runs_scored_on_pa
    sc = np.where(pa.half.eq("T"), pa.away_score, pa.home_score).astype(float)
    pa["score_ok"] = (~same) | (pd.Series(sc).shift(-1) - sc == pa.runs)
    o1 = np.where(pa.s1 == OVER, 3, pa.s1 // 8)
    pa["outs_made"] = (o1 - pa.outs).clip(lower=0)
    # 11-14 — 병살 값: 실제로 아웃이 둘 이상 났으면 1, 아니면 0. 실책이 낀 땅볼은 분석 타석표의 병살 확률(0 ~ 1)
    pa["병살값"] = (pa.outs_made >= 2).astype(float)
    if _dpv:
        _k = list(zip(pa.game_id, pa.pa_no.astype(float)))
        _v = np.array([_dpv.get(k, np.nan) for k in _k])
        _m = ~np.isnan(_v) & (pa.oc == "GO").to_numpy() & (pa.outs_made.fillna(0) < 2).to_numpy()
        pa.loc[_m, "병살값"] = _v[_m]
    pa["이닝끝"] = ~same
    # 11-14 — 야수선택(앞 주자를 노려 던졌는데 모두 삶, KBO '야선'): 타자 확률은 땅볼 그대로이고, 전이표에는 실측대로 넣음(사용자 — "야수선택이라는 실책은 시뮬에도 있어야")
    pa["야선"] = (pa.evt.eq("FC") & pa.pa_result.fillna("").str.contains("야수선택으로 출루") & ~pa.pa_result.fillna("").str.contains("번트")).to_numpy()
    # 11-14 — 분석 끝 상황(`_3_analysis_class.end_override`): 기록의 끝 상황(s1 · runs · outs_made)은 그대로 두고 옆에 s1a · runs_a · outs_made_a.
    #   다시 맞춰 본 실제 끝 상황이 기록과 같은 타석만 바꿈(이닝을 끝낸 주루사는 아웃 수 3 · 득점으로 맞춰 봄). 전이표 · 타구 표 · 타구 성질이 이 칸을 씀(`aview`).
    pa["s1a"], pa["runs_a"], pa["outs_made_a"] = pa.s1, pa.runs, pa.outs_made
    pa["직접"] = False                                               # 11-14 — 직접 수정 타석(`_3_analysis_class.direct` — 판정표/직접수정)
    if ANALYSIS_END:
        _ev = AC.end_override(d, pa)
        if _ev:
            _k = list(zip(pa.game_id, pa.pa_no.astype(float)))
            _o = pd.to_numeric(pa.outs, errors="coerce").fillna(0).astype(int).to_numpy()
            _s1, _rn, _sm, _chg = pa.s1.to_numpy(float), pd.to_numeric(pa.runs, errors="coerce").to_numpy(float), same.to_numpy(), pa["타석중상태변화"].to_numpy(bool).copy()
            a1, ar, ao = pa.s1a.to_numpy(float).copy(), pa.runs_a.to_numpy(float).copy(), pa.outs_made_a.to_numpy(float).copy()
            _dr = pa["직접"].to_numpy(bool).copy()
            for i, k in enumerate(_k):
                v = _ev.get(k)
                if v is None:
                    continue
                if v[5] is None:                                    # 11-14 직접 수정 — 사용자가 정한 끝 상황을 그대로(다시 맞춰 보지 않음, 타석 도중 도루가 있어도)
                    _dr[i] = True
                    if v[4] == "직접수정 뒤":                        # 앞 타석을 고쳐 달라진 상황에서의 결과 — 시작 상황이 기록과 달라 전이표 재료에서 뺌
                        _chg[i] = True
                else:
                    if _chg[i]:
                        continue
                    am, arn, aout = v[5]
                    act = OVER if _o[i] + aout >= 3 else (_o[i] + aout) * 8 + am
                    if _s1[i] == _s1[i]:
                        if act != _s1[i] or arn != _rn[i]:
                            continue
                    elif _sm[i] or _o[i] + aout < 3 or arn != _rn[i]:
                        continue
                a1[i] = OVER if _o[i] + v[2] >= 3 else (_o[i] + v[2]) * 8 + v[0]
                ar[i], ao[i] = v[1], v[2]
            pa["s1a"], pa["runs_a"], pa["outs_made_a"], pa["직접"] = a1, ar, ao, _dr
            pa["타석중상태변화"] = _chg
    # 그 타석 뒤 투수가 바뀌었나(같은 경기 · 같은 수비 팀의 다음 타석 투수가 다름) — 경기 끝 타석은 판단 안 함
    key = pa.game_id + "_" + pa.field_team.astype(str)
    nxt = pa.groupby(key).pitcher_code.shift(-1)
    pa["교체"] = np.where(nxt.isna(), np.nan, (nxt != pa.pitcher_code).astype(float))
    # 그 투수가 이 타석 전까지 그 경기에서 준 실점 · 그 이닝 수비 팀 실점
    pa["_r"] = pa.runs.fillna(0)
    pa["경기실점"] = pa.groupby([pa.game_id, pa.pitcher_code])._r.cumsum() - pa._r
    pa["이닝실점"] = pa.groupby(half)._r.cumsum() - pa._r
    # 11-10 — 타구 성질(복기용): 그 타석이 실제로 놓였던 항목(엔진 `_4_season_run.item_of_x` 와 같은 갈림)과 그 결과(1 = 병살 / 진루 / 득점 됨, 0 = 안 됨).
    #   '이미 판정된 타구' — 복기 시뮬이 같은 항목 상황을 만나면 이 값을 그대로 씀. 다른 상황을 만나면 잡은 야수 · 방향별 리그 비율(2027 부터 사용자 판정).
    _o = (pa.s0 // 8).to_numpy(); _b = (pa.s0 % 8).to_numpy().astype(int)
    _on1, _on2, _on3 = (_b & 1) > 0, (_b & 2) > 0, (_b & 4) > 0
    _s1 = pa.s1a.fillna(OVER).to_numpy(); _nb3 = (np.where(_s1 == OVER, 0, _s1 % 8).astype(int) & 4) > 0
    _r = pd.to_numeric(pa.runs_a, errors="coerce").fillna(0).to_numpy(); _om = pa.outs_made_a.fillna(0).to_numpy()
    _oc = pa.oc.to_numpy(); _lt2 = _o < 2
    _ball = np.where(np.isin(_oc, ["GO", "FO"]), pa["야수"].to_numpy(), np.where(np.isin(_oc, ["1B", "2B"]), pa["방향"].to_numpy(), None))
    _item = np.full(len(pa), None, dtype=object); _flag = np.full(len(pa), np.nan)
    for _nm, _m, _f in (
            ("s2_score", (_oc == "1B") & _on2, _r >= _on3.astype(int) + 1),
            ("s1_to3", (_oc == "1B") & _on1 & ~_on2, _nb3 | (_r >= _on3.astype(int) + 1)),
            ("d1_score", (_oc == "2B") & _on1, _r >= _on2.astype(int) + _on3.astype(int) + 1),
            ("sac_fly", (_oc == "FO") & _lt2 & _on3, _r >= 1),
            ("tag23", (_oc == "FO") & _lt2 & _on2 & ~_on3, _nb3),
            ("gidp", (_oc == "GO") & _lt2 & _on1, pa["병살값"].to_numpy()),
            ("g34_free", (_oc == "GO") & _lt2 & _on3 & ~_on1, _r >= 1),
            ("g23_free", (_oc == "GO") & _lt2 & _on2 & ~_on1 & ~_on3, _nb3)):
        _item[_m] = _nm; _flag[_m] = _f[_m].astype(float)
    _okp = (pa.s1a.notna() & pa.score_ok & ~pa["타석중상태변화"].astype(bool)).to_numpy() & pd.notna(_ball) \
        & ~(np.isin(_oc, ["GO", "FO", "FOi"]) & (_om == 0))
    pa["타구"] = _ball
    pa["성질항목"] = np.where(_okp, _item, None)
    pa["성질값"] = np.where(_okp & pd.notna(_item), _flag, np.nan)
    pa["bhand"] = np.where(pa.stance.eq("S"), np.where(pa.throws.eq("R"), "L", "R"),
                           np.where(pa.stance.isin(["L", "R"]), pa.stance, "R"))
    pa["is_home_bat"] = pa.bat_team.eq(pa.home_team)
    keep = ["game_id", "game_date", "season", "inning", "half", "pa_no", "bat_team", "field_team", "home_team", "away_team",
            "stadium", "final_away_score", "final_home_score", "batter_code", "batter_name", "pitcher_code", "pitcher_name",
            PIT_KEY, "rec_pitcher_name", "IBB볼넷", "pitcher_role", "stance", "throws", "bat_order", "oc", "s0", "s1", "runs", "score_ok", "outs", "outs_made", "투구",
            "시작투구", "이닝끝", "교체", "경기실점", "이닝실점", "bhand", "is_home_bat", "타석중상태변화", "야수", "방향", "타구", "성질항목", "성질값", "병살값", "s1a", "runs_a", "outs_made_a", "야선", "직접", "그홈",
            "끝투수투구", "도중투구", EXC_COL, MID_COL, WO_COL, "숨은번트", "번트시도", "번트측정뺌", "번트갈래"]      # 12-05 사용자 1-1 — 번트 칸 넷
    return pa[keep].copy()


# ============================================================ 2. 전이 · 고의4구 · 배율
def aview(pa):
    """전이 재료용 — 끝 상황 · 득점 · 아웃 수를 분석 칸(s1a · runs_a · outs_made_a)으로 바꾼 타석표. 칸이 없으면(옛 저장본) 그대로."""
    if "s1a" not in pa.columns:
        return pa
    return pa.assign(s1=pa["s1a"], runs=pa["runs_a"], outs_made=pa["outs_made_a"])


def transitions(pa, errors_as_outs=True):
    pa = aview(pa)
    t = pa[pa.oc.notna() & pa.s1.notna() & pa.score_ok].copy()
    if IPHR_AS_3B and "그홈" in t.columns:                          # 11-19 — 그라운드홈런(결과 칸 '3B')은 3루타 전이 재료에서 뺌(끝 상황이 '타자 득점' 이라)
        t = t[~t["그홈"].astype(bool)]
    if errors_as_outs:
        t = t[~t["타석중상태변화"]]
        keep = t["야선"].astype(bool) if ("야선" in t.columns and ANALYSIS_FC) else False     # 11-14 — 야수선택(모두 삶)은 실측대로 남김
        t = t[~(t.oc.isin(["GO", "FO", "FOi"]) & (t.outs_made == 0)) | keep]
    t["s1"] = t.s1.astype(int)
    g = t.groupby(["oc", "s0", "s1", "runs"]).size().rename("n").reset_index()
    T = []
    for oc in ALL:
        row = []
        for s in range(24):
            sub = g[(g.oc == oc) & (g.s0 == s)]
            if len(sub) == 0:
                row.append(([1.0], [_rule(oc, s)]))
                continue
            p = sub.n.to_numpy(float); c = np.cumsum(p / p.sum()); c[-1] = 1.0
            row.append((c.tolist(), list(zip(sub.s1.astype(int), sub.runs.astype(int)))))
        T.append(row)
    return T


def _rule(oc, s):
    o, b = s // 8, s % 8
    b1, b2, b3 = b & 1, (b >> 1) & 1, (b >> 2) & 1
    if oc in ("K", "GO", "FO", "FOi"):
        return (OVER if o == 2 else s + 8), 0
    if oc in ("BB", "HBP", "IBB", "K1B"):
        return o * 8 + 1 + 2 * (b2 or b1) + 4 * (b3 or (b2 and b1)), int(b1 and b2 and b3)
    if oc in ("HR", "4B"):
        return o * 8, 1 + b1 + b2 + b3
    k = {"1Bi": 1, "1B": 1, "2B": 2, "3B": 3}[oc]
    runs, nb = 0, 1 << (k - 1)
    for base, on in ((1, b1), (2, b2), (3, b3)):
        if on:
            if base + k >= 4:
                runs += 1
            else:
                nb |= 1 << (base + k - 1)
    return o * 8 + nb, runs


def ibb_rates(pa):
    q = [0.0] * 24
    x = pa[pa.oc.notna()]
    for s, gr in x.groupby("s0"):
        if (s % 8 & 1) == 0 and (s % 8 & 6):
            q[int(s)] = float((gr.oc == "IBB").mean())
    return q


def _rates(x):
    c = x.oc.value_counts().reindex(OUTS, fill_value=0).to_numpy(float)
    return c / max(c.sum(), 1)


def env(pa3):
    """좌우 · 홈 배율(여러 시즌 리그).
    좌우 = 그 (타자 손, 투수 손) 칸 비율 × 전체 ÷ (그 타자 손 비율 × 그 투수 손 비율) — 타자 · 투수 벡터에 자기 손 효과가 이미
           들어 있으므로 손별 평균으로 나눔(이중 반영 막기, 10-15 사용자 '손별로 나누기'). 실제 노출로 평균 내면 손마다 ≈ 1.
    홈 = 그 칸 결과 비율 ÷ 전체."""
    x = pa3[pa3.oc.isin(OUTS)]
    r = _rates(x)
    rb = {k: _rates(g) for k, g in x.groupby("bhand")}
    rp = {k: _rates(g) for k, g in x.groupby("throws")}
    plat = {}
    for (bh, th), g in x.groupby(["bhand", "throws"]):
        den = rb[bh] * rp[th]
        plat[(bh, th)] = np.where(den > 0, _rates(g) * r / np.where(den > 0, den, 1), 1.0)
    home = {bool(k): np.where(r > 0, _rates(g) / np.where(r > 0, r, 1), 1.0) for k, g in x.groupby("is_home_bat")}
    return {"plat": plat, "home": home}


# ============================================================ 3. 선수 벡터
def pit_view(x, key):
    """12-04 사용자 8 — 투수 열쇠(`PIT_KEY`)로 셀 때 타석 도중 투수 교체 타석(`MID_COL`)을 뺌(두 투수의 공이 섞인 타석 — 투수 입력 재료에서 뺌).
    타자 열쇠로만 셀 때는 그대로. 칸이 없으면(옛 타석표) 멈춤."""
    keys = key if isinstance(key, (list, tuple)) else [key]
    if PIT_KEY not in keys:
        return x
    if MID_COL not in x.columns:
        raise KeyError(f"타석표에 '{MID_COL}' 칸이 없습니다 — 12-04 뒤의 `pa_table` 로 다시 만든 타석표가 필요합니다")
    return x[~x[MID_COL].astype(bool)]


def _counts(x, key):
    x = pit_view(x, key)                                     # 12-04 사용자 8 — 투수 쪽은 도중 교체 타석을 뺌
    x = x[x.oc.isin(OUTS)]
    oi = x.oc.map(IDX).to_numpy()
    out = {}
    for k, idx in x.groupby(key).indices.items():
        out[k] = np.bincount(oi[idx], minlength=NO).astype(float)
    return out


K_GROUPS = {"삼진": ("K", "K1B"), "볼넷": ("BB", "HBP"), "홈런": ("HR", "4B"), "단타": ("1B", "1Bi"), "장타": ("2B", "3B"), "땅볼": ("GO",), "뜬공": ("FO", "FOi")}


def k_items(base, spec=None):
    """항목별 수축 세기(11-11 사용자) — 결과 13칸마다의 세기. base = 적지 않은 묶음의 세기, spec = {묶음 이름: 세기}(묶음 = `K_GROUPS`:
    삼진 · 볼넷(사구 포함) · 홈런 · 단타(내야안타 포함) · 장타(2 · 3루타) · 땅볼 · 뜬공(내야 뜬공 포함))."""
    k = np.full(NO, float(base))
    for g, v in (spec or {}).items():
        for o in K_GROUPS[g]:
            k[IDX[o]] = float(v)
    return k


def vectors(prior, cur, k_bat, k_pit, k_blend, k_blend_pit=None, min_prior=0, k_new=None, min_cur=0, new_start=None, extra_bat=(), new_base=None,
            prior_more=(), bat_rule=None, bat_lam="공개본에서 뺌", bat_k="공개본에서 뺌", bat_k_item=None, bat_gbase=None):
    """전년도 · 올해(전날까지) 타석표 → 선수 벡터. 돌려줌: bat/pit = {코드: (벡터, 올해 타석, 전년도 타석)}, 리그.
    타자: 전년도 min_prior 타석 이상 → 전년도(k_bat 수축) 위에 올해를 k_blend 로. 미만 → 전년도 안 씀,
          (올해 + k_new × 리그) ÷ (올해 타석 + k_new), 올해 min_cur 타석 미만이면 벡터 없음('기록 없음'). k_new=None 이면 예전 방식.
          new_start='집단'(10-22 사용자) — 올해 min_cur 타석 미만도 빼지 않고 (올해 + k_new × 집단) ÷ (올해 타석 + k_new),
          집단 = 전년도 min_prior 타석 미만 타자들의 전년도 결과 합(시험 `claude/기록없음타자_확률시험_20261022.md` — 리그 평균 대비
          +6.1 ± 4.3). extra_bat = 아직 타석이 없는 타자 코드(그날 경기 라인업)도 이 식(올해 0타석 → 집단 그대로)으로.
    new_base=w(11-08 사용자, 설정 BAT_NEW_BASE — 3번만): new_start='집단' 일 때 올해 타석 수와 상관없이 늘 (올해 + k_new × 기준) ÷ (올해 타석 + k_new),
          기준 = (1 − w) × 집단 + w × 리그(min_cur 갈림 없음). None 이면 예전 그대로(min_cur 미만 집단 · 이상 리그).
    bat_rule='감쇠'(11-09 사용자, 설정 BAT_RULE — 3번만): 타자는 위 갈림 대신 전부
          (올해 + Σ bat_lam ⁿ × n년 전 + bat_k × 기준) ÷ (올해 타석 + Σ bat_lam ⁿ × n년 전 타석 + bat_k), n년 전 = prior(1년 전) 다음 prior_more(2 · 3 · 4년 전 타석표 순서).
          기준 = 전년도 min_prior 미만이면 (1 − new_base) × 집단 + new_base × 리그, 이상이면 리그. None 이면 예전 그대로.
    bat_k_item={묶음: 세기}(11-11 사용자, 설정 BAT_K_ITEM — 3번만): 감쇠 규칙의 bat_k 를 항목마다 다르게(`k_items`) — 결과 칸 c 마다 (수 + K_c × 기준_c) ÷ (타석 합 + K_c) 뒤 합 1 로 맞춤.
          11-11 클라우드 시험(2024 · 25 · 26 주 단위 전날까지, 167,420타석, 모든 항목 150 대비 로그우도 ± 경기 묶음 SE): 두 해로 맞추고 뺀 해 채점 +102 ± 15(해마다 +34 · +32 · +37),
          반올림 값(삼진 40 · 홈런 70 · 땅볼 80 · 단타 250 · 장타 400, 볼넷 · 뜬공 150) +106 ± 15. 경기 다시뽑기 2,000번 — 삼진 29 ~ 50 · 홈런 59 ~ 85 · 땅볼 59 ~ 101 · 단타 207 ~ 296 · 장타 353 ~ 505(90 %),
          볼넷 121 ~ 173 · 뜬공 145 ~ 207(150 과 구분 안 됨). 타자 사이 퍼짐으로 따로 계산한 안정화 타석도 같은 순서(삼진 41 · 땅볼 83 · 홈런 99 · 볼넷 158 · 단타 208 · 장타 816).
    bat_gbase(11-17 사용자, 설정 GROUP_BASE — `_4_season_pit.GroupBase.bat`): 감쇠 규칙의 기준을 외국인 · 아시아쿼터 · 신인 타자는 그 묶음 평균으로(국내 기존 타자는 위 기준 그대로).
    투수: 전년도(k_pit 수축, 없으면 리그) 위에 올해를 k_blend_pit(None 이면 k_blend)로."""
    Lp = _rates(prior) if len(prior) else _rates(cur)
    out = {"league": Lp}
    kbp = k_blend if k_blend_pit is None else k_blend_pit
    for who, key, kk, kbl in (("bat", "batter_code", k_bat, k_blend), ("pit", PIT_KEY, k_pit, kbp)):      # 12-02 — 투수는 기록 투수
        cp, cc = _counts(prior, key), _counts(cur, key)
        res = {}
        codes = set(cp) | set(cc)
        G = None
        if who == "bat" and ((k_new is not None and new_start == "집단") or bat_rule == "감쇠"):
            sm = [v for v in cp.values() if v.sum() < min_prior]
            G = np.sum(sm, axis=0) if sm else np.zeros(NO)
            G = G / G.sum() if G.sum() > 0 else Lp
            codes |= {int(b) for b in extra_bat}
        cpm = [_counts(x, key) for x in prior_more] if (who == "bat" and bat_rule == "감쇠") else []   # 2 · 3 · 4년 전
        kv_ = k_items(bat_k, bat_k_item) if bat_k_item else bat_k                                       # 11-11 — 항목별 세기(없으면 숫자 하나)
        for c_ in cpm:
            codes |= set(int(k) for k in c_)
        for code in codes:
            c0 = cp.get(code); c1 = cc.get(code)
            n0 = float(c0.sum()) if c0 is not None else 0.0
            n1 = float(c1.sum()) if c1 is not None else 0.0
            if who == "bat" and bat_rule == "감쇠":                         # 11-09 — 감쇠 규칙(모든 타자 한 식)
                w_ = new_base if new_base is not None else 0.5
                Bw = ((1.0 - w_) * G + w_ * Lp) if n0 < min_prior else Lp
                if bat_gbase is not None:                                   # 11-17 — 외국인 · 아시아쿼터 · 신인은 묶음 평균 기준(GROUP_BASE)
                    gb = bat_gbase(int(code))
                    if gb is not None:
                        Bw = gb
                tot = (c1.copy() if c1 is not None else np.zeros(NO)); wn = n1
                if c0 is not None:
                    tot = tot + bat_lam * c0; wn += bat_lam * n0
                for i_, c_ in enumerate(cpm, 2):
                    cm = c_.get(code)
                    if cm is not None:
                        tot = tot + (bat_lam ** i_) * cm; wn += (bat_lam ** i_) * float(cm.sum())
                v = (tot + kv_ * Bw) / (wn + kv_)
                res[int(code)] = (v / v.sum(), n1, n0)
                continue
            if who == "bat" and k_new is not None and n0 < min_prior:   # 전년도 표본 적음 — 올해만(약한 수축)
                if G is not None and new_base is not None:               # 11-08 — 기준 = (1 − w) 집단 + w 리그, 타석 수 갈림 없음
                    Bw = (1.0 - new_base) * G + new_base * Lp
                    v = ((c1 if c1 is not None else 0.0) + k_new * Bw) / (n1 + k_new)
                    res[int(code)] = (v / v.sum(), n1, n0)
                    continue
                if n1 < max(min_cur, 1):
                    if G is None:
                        continue
                    v = ((c1 if c1 is not None else 0.0) + k_new * G) / (n1 + k_new)     # 10-22 — 기록 없음도 집단 출발
                    res[int(code)] = (v / v.sum(), n1, n0)
                    continue
                v = (c1 + k_new * Lp) / (n1 + k_new)
                res[int(code)] = (v / v.sum(), n1, n0)
                continue
            v0 = (c0 + kk * Lp) / (n0 + kk) if n0 else Lp          # 전년도(수축) — 없으면 리그
            v = (c1 + kbl * v0) / (n1 + kbl) if n1 else v0         # 올해 쪽으로
            res[int(code)] = (v / v.sum(), n1, n0)
        out[who] = res
    return out


def fold_k1b(V):
    """낫아웃 출루는 시뮬에서 없음(11-10 사용자, 설정 NO_K1B) — 타자 · 투수 벡터와 리그의 낫아웃 출루(K1B) 몫을 삼진(K)으로 합침.
    맞대결 확률은 타자 × 투수 ÷ 리그라 셋 다 합쳐야 삼진 확률이 그대로 이어짐. V 를 그 자리에서 고쳐 돌려줌."""
    a, b = IDX["K"], IDX["K1B"]
    def f(v):
        v = np.array(v, dtype=float); v[a] += v[b]; v[b] = 0.0
        return v
    V["league"] = f(V["league"])
    for who in ("bat", "pit"):
        if who in V:
            V[who] = type(V[who])({k: (f(t[0]),) + tuple(t[1:]) for k, t in V[who].items()}) if type(V[who]) is dict else V[who]
            if type(V[who]) is not dict:                      # dict 를 감싼 다른 꼴 — 값만 바꿈
                for k in list(V[who].keys()):
                    t = V[who][k]; V[who][k] = (f(t[0]),) + tuple(t[1:])
    return V


def fold_k1b_h2h(H):
    """맞대결 기록({(타자, 투수): 결과 13칸 수})의 낫아웃 출루를 삼진으로(NO_K1B, 11-11) — 벡터 · 리그만 접고 맞대결 기록을 그대로 두면
    `matchup` 이 맞대결 수를 섞을 때 낫아웃 출루 확률이 조금 되살아남(낫아웃 출루가 있던 타자 · 투수 쌍)."""
    a, b = IDX["K"], IDX["K1B"]
    out = {}
    for k, v in H.items():
        if v[b]:
            v = v.copy(); v[a] += v[b]; v[b] = 0.0
        out[k] = v
    return out


def fold_k1b_list(rp):
    """복기 실제 결과 목록({코드: [결과 번호 …]})의 낫아웃 출루를 삼진으로(NO_K1B)."""
    a, b = ALL.index("K"), ALL.index("K1B")
    return {c: [a if o == b else o for o in v] for c, v in rp.items()}


def h2h(prior, cur):
    x = pd.concat([prior, cur])
    x = x[x.oc.isin(OUTS)]
    return _counts(x, ["batter_code", PIT_KEY])          # 12-02 사용자 — 맞대결도 기록 투수


def matchup(bvec, pvec, L, plat, home_f, hh, k_h2h):
    v = bvec * pvec / np.where(L > 0, L, 1) * plat * home_f
    v = np.where(L > 0, v, 0); v = v / v.sum()
    if hh is not None and k_h2h is not None:
        n = hh.sum()
        if n:
            v = (hh + k_h2h * v) / (n + k_h2h)
    return v / v.sum()


# ============================================================ 4. 교체 · 투구 수 · 손
# 11-26 사용자 — 강판 투구 수 칸을 역할마다 따로 · 두 겹으로(시험: 2023 ~ 26 주 단위 전날까지 예측, 지금 대비 로그 손실 −691.9 ± 106.7, 4시즌 모두 +.
#   투구 수 구간별 실제 ÷ 예상이 0.9 ~ 1.1 밖인 칸 21 → 4). 예전: 선발 · 구원 공통 [0, 15, 30, 45, 60, 75, 85, 95, 105, 115] 한 겹 · 당김 20.
#   넓은 칸(역할 × 투구 수 × 이닝 끝) = 촘촘하게 — 선발 80 ~ 110구 2구 · 구원 0 ~ 15구 1구. 잔 칸(× 경기 실점 × 이닝 실점) = 선발 80 ~ 110구 5구 · 구원 0 ~ 20구 3구.
#   잔 칸은 그 타석의 넓은 칸 쪽으로 PULL_SHRINK 타석만큼 당김(값은 공개본에서 뺌).
#   구원 75구 이상은 넓은 칸 · 잔 칸 모두 한 칸(11-26 사용자 — 예전 경계 85 · 95 · 105 · 115 로 나누면 전년도에 1타석뿐인 칸이 강판율 1 이 됨:
#   2026 이민석 102구 · 이의리 85구. 시험: 합치면 구원 로그 손실 −86.7 ± 76.4, 강판율 1 인 구원 타석 8 → 0). 오프너 뒤 긴 구원을 구원 표로 볼지는 나중에 정함.
_PB_HEAD, _PB_TAIL_S, _PB_TAIL_R = [0, 15, 30, 45, 60, 75], [115, 1000], [18, 21, 30, 45, 60, 75, 1000]
PB_FINE = {"선발": _PB_HEAD + list(range(80, 111, 5)) + _PB_TAIL_S, "구원": [0, 3, 6, 9, 12, 15] + _PB_TAIL_R}
PB_TOP = {"선발": _PB_HEAD + list(range(80, 111, 2)) + _PB_TAIL_S, "구원": list(range(0, 16)) + _PB_TAIL_R}
PULL_SHRINK = "공개본에서 뺌"


def _role(role):
    return "선발" if role == "선발" else "구원"


def _pb(p, role, top=False):
    """타석 뒤 투구 수 p 의 칸 번호 — 역할마다 따로, top=True 면 넓은 칸(촘촘), 아니면 잔 칸."""
    return bisect.bisect_right((PB_TOP if top else PB_FINE)[_role(role)], p) - 1


def pb_arr(role, pc, top=False):
    """`_pb` 의 배열 판 — role · pc 는 같은 길이."""
    role, pc = np.asarray(role), np.asarray(pc, float)
    out = np.empty(len(pc), int)
    for r in ("선발", "구원"):
        m = (role == "선발") if r == "선발" else (role != "선발")
        out[m] = np.searchsorted(np.asarray((PB_TOP if top else PB_FINE)[r], float), pc[m], side="right") - 1
    return out


def pull_v(tab, role, pc, gr, ir, ie):
    """강판 확률 한 칸 — (v, lt, bt). pc = 타석 뒤 투구 수(칸 번호 아님).
    lt = 넓은 칸 강판율, v = 잔 칸의 (교체 + k × lt) ÷ (타석 + k)(k = PULL_SHRINK, 전년도에 없던 잔 칸이면 lt), bt = 넓은 칸 번호(팀 배율 표의 칸)."""
    role = _role(role)
    bt = bisect.bisect_right(PB_TOP[role], pc) - 1
    lt = tab.get((role, bt, -1, -1, ie), 0.0)
    f = tab.get((role, bisect.bisect_right(PB_FINE[role], pc) - 1, min(gr, 6), min(ir, 4), ie))
    if f is None:
        return lt, lt, bt
    k = PULL_SHRINK[role]
    return (f[0] + k * lt) / (f[1] + k), lt, bt


def pull_table(prior):
    """전년도: 타석이 끝난 뒤 그 투수가 내려간 비율 — 표 {(역할, 잔 칸, 경기 실점, 이닝 실점, 이닝 끝): (교체 수, 타석 수), (역할, 넓은 칸, −1, −1, 이닝 끝): 강판율}.
    읽을 때는 `pull_v`(잔 칸을 그 타석의 넓은 칸 쪽으로 PULL_SHRINK 타석만큼 당김 — 11-26, 예전엔 표에 당긴 값을 넣어 둠)."""
    x = mat_pitch(prior)                                     # 11-30 — 경기째 · 등판전부 · 투구수만 줄은 강판 재료에서 뺌
    x = x[x.교체.notna()].copy()
    x["역할"] = np.where(x.pitcher_role.eq("선발"), "선발", "구원")
    pc = pc_after(x)                                         # 11-30 — 시작투구 + 끝투수투구 + 도중투구(예전: 시작투구 + 투구 — 타석 도중에 바뀌면 앞 투수 공이 끝낸 투수에게 붙었음)
    x["bf"] = pb_arr(x["역할"].to_numpy(), pc); x["bt"] = pb_arr(x["역할"].to_numpy(), pc, top=True)
    x["gr"] = (x.경기실점 + x.runs.fillna(0)).clip(upper=6).astype(int)
    x["ir"] = (x.이닝실점 + x.runs.fillna(0)).clip(upper=4).astype(int)
    x["ie"] = x.이닝끝.astype(int)
    top = x.groupby(["역할", "bt", "ie"]).교체.agg(["sum", "size"])
    full = x.groupby(["역할", "bf", "gr", "ir", "ie"]).교체.agg(["sum", "size"])
    tab = {}
    for (r, bf, gr, ir, ie), (s, n) in zip(full.index, full.to_numpy()):
        tab[(r, int(bf), int(gr), int(ir), int(ie))] = (float(s), float(n))
    for (r, bt, ie), (s, n) in zip(top.index, top.to_numpy()):
        tab[(r, int(bt), -1, -1, int(ie))] = float(s) / float(n)
    return tab


def pull_summary(prior):
    """사람이 읽을 표 — 선발이 내려간 시점(투구 수 · 실점). 11-30 — 강판 표와 같은 재료(제외 줄 뺌 · 투구 수 = 시작투구 + 끝투수투구 + 도중투구)."""
    x = mat_pitch(prior)
    x = x[(x.교체 == 1) & x.pitcher_role.eq("선발")]
    x = x.assign(_end=x["끝투수투구"] + x["도중투구"])
    g = x.groupby([x.game_id, x.pitcher_code]).agg(투구=("시작투구", "last"), 실점=("경기실점", "last"),
                                                    마지막투구=("_end", "last"), 마지막실점=("runs", "last"))
    g["투구 수"] = g.투구 + g.마지막투구
    g["실점"] = g.실점 + g.마지막실점.fillna(0)
    return g[["투구 수", "실점"]]


def pitch_lists(prior, cur, min_n=30):
    """타석당 투구 수 표본(투수별 30타석 이상 · 리그) — **옛 표본 길**(결과와 상관없이 뽑음). 11-30 사용자: 투구 수는 공 하나씩(`_4_pitchseq`)으로 뽑고,
    이 표본은 '옛 길 허용'을 켠 엔진(5번 옛 운용 규칙 비교)만 씀. 표본 = 끝낸 투수가 그 타석에서 던진 공(끝투수투구), 제외 줄(경기째 · 등판전부 · 투구수만)은 뺌."""
    x = mat_pitch(pd.concat([prior, cur]))
    lg = x["끝투수투구"].to_numpy()
    out = {int(k): lg[v] for k, v in x.groupby("pitcher_code").indices.items() if len(v) >= min_n}
    return out, lg


def hands(d, switch=None):
    """타자 · 투수 손 표 — 타석 기록의 최빈값. switch(명단 '양타' 선수 코드)를 주면 그 타자는 "S"(11-26 사용자 — 타석표의 선 쪽 칸은 타석마다
    실제로 선 쪽이라 최빈값이 "S" 가 되는 선수가 없어, 예전엔 스위치히터가 한쪽 손(대개 좌타)으로 고정됐음)."""
    b = d.groupby("batter_code").stance.agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "R")
    p = d.groupby("pitcher_code").throws.agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "R")
    hb = {int(k): v for k, v in b.items()}
    for c in (switch or ()):
        hb[int(c)] = "S"
    return hb, {int(k): v for k, v in p.items()}


def hand_rows(d, season):
    """그 날짜 전 손 표의 재료(12-01 사용자 — 손 표가 그 시즌 뒤 날짜 타석까지 본 최빈값이던 것을 날짜 전으로) → {"b": 표(code · d · h), "p": 표}.
    d 칸 = 그 타석 날짜(그 시즌 season 타석만, 앞 시즌 타석은 빈 글자 — 언제나 '전'). `hands_before` 가 날짜마다 잘라 최빈값을 냄."""
    out = {}
    day = np.where(d.season.astype(str) == str(season), d.game_date.astype(str), "")
    for k, code, col in (("b", "batter_code", "stance"), ("p", "pitcher_code", "throws")):
        t = pd.DataFrame({"code": d[code].to_numpy(), "d": day, "h": d[col].to_numpy()}).dropna(subset=["code", "h"])
        t["code"] = t.code.astype(int)
        out[k] = t.groupby(["code", "d", "h"], sort=True).size().rename("n").reset_index()
    return out


def hands_before(rows, date):
    """`hand_rows` 재료 → 그 날짜 **전** 타석만의 (타자 손 표, 투수 손 표). 최빈값 · 같은 수면 글자 순 첫째(`hands` 의 `mode().iloc[0]` 와 같은 규칙).
    그 날짜 전 타석이 하나도 없는 선수는 표에 없음(부르는 쪽이 명단의 투타 글자 등 그때 아는 정보로 채움 — `Season._side_keys`)."""
    date = str(date)
    out = []
    for k in ("b", "p"):
        t = rows[k]
        t = t[t.d < date]
        c = t.groupby(["code", "h"], sort=True).n.sum().unstack(fill_value=0)
        out.append({int(i): str(h) for i, h in c.idxmax(axis=1).items()} if len(c) else {})
    return out[0], out[1]


def hands_of(SEA, V=None):
    """(타자 손 표, 투수 손 표) — 날짜 재료 V 에 그 날짜 전 손 표(`V['hands']`, 12-01)가 있으면 그것, 없으면 시즌 손 표(`SEA.hb` · `SEA.hp`)."""
    h = V.get("hands") if isinstance(V, dict) else None
    return (h[0], h[1]) if h else (SEA.hb, SEA.hp)


# 스위치히터를 '다음 투수 고르기 · 불펜 고르기'에서 좌타로 치는 몫(11-26 사용자 — 실측). 2022 ~ 26 정규시즌 투수 교체 27,536건에서 새 투수가 좌투인 비율:
#   첫 타자 좌타 4228/12917 (32.73%) · 우타 1992/13955 (14.27%) · 양타 183/664 (27.56%) → (27.56 − 14.27) ÷ (32.73 − 14.27) = 0.72.
#   시즌별로는 0.35 · 0.29 · 0.67 · 0.87 · 1.41(2022 ~ 26, 양타 앞 교체가 시즌에 39 ~ 241건이라 흔들림). 선수별 값은 안 씀.
#   쓰는 곳: `Sim._next_pitcher` · `_4_ps_sched` · `_4_ps_pull`(다음 투수) · `_4_pen_pick.nL3`(다음 세 타자 중 좌타 수). 타석 확률(어느 쪽 타석에 서나)과는 별개(`bat_side`).
SWITCH_L = 0.72

_HAND_OF = {"양타": "S", "좌타": "L", "우타": "R"}


def switch_table(ROS):
    """명단표(`_4_roster.build`) → {선수 코드: ((시즌, 손 'S'/'L'/'R'), …)} — 명단에 한 번이라도 '양타'로 적힌 선수만, 시즌마다 그 시즌 명단의 타석 손.
    (11-27 사용자 — 양타 표기는 '그 시즌까지 모은 명단'이 아니라 '그 시즌 명단'. 예: 장승현은 2023 명단만 양타 → 2024 이후는 그 시즌 명단대로 우타.)
    명단표에 투타 칸이 없으면(11-26 전에 만든 표) 멈춤 — 조용히 빈 표를 돌려주면 스위치히터가 다시 한쪽 손으로 고정됨."""
    if "투타" not in ROS.columns:
        raise KeyError("경기별명단에 '투타' 칸이 없습니다 — 11-26 뒤의 `_4_roster.build` 로 다시 만든 명단표가 필요합니다")
    t = ROS[["code", "season", "투타"]]
    t = t[t["투타"].notna()]
    tx = t["투타"].astype(str).str.strip()
    h = tx.str[-2:].map(_HAND_OF).where(~tx.str.contains("양타", regex=False), "S")      # '양타' 글자가 들어 있으면 양타(11-26 판정 그대로), 아니면 끝 두 글자(좌타 · 우타)
    t = t.assign(_c=t.code.astype(int), _s=t.season.astype(str).str[:4].astype(int), _h=h)[h.notna().to_numpy()]
    sw = set(t.loc[t._h == "S", "_c"])
    t = t[t._c.isin(sw)]
    out = {}
    for (c, s), v in t.groupby(["_c", "_s"])._h:
        out.setdefault(int(c), []).append((int(s), str(v.mode().iloc[0])))
    return {c: tuple(sorted(v)) for c, v in sorted(out.items())}


def switch_at(tbl, season):
    """`switch_table` 의 표 → 그 시즌의 {선수 코드: 손}. 그 시즌 명단에 없는 선수는 그 전 가장 가까운 시즌의 명단(아직 명단이 없는 다음 시즌 — 7번 — 도 이 길).
    그 시즌 뒤에야 처음 명단에 오른 선수는 넣지 않음(손 표의 타석 기록 최빈값 그대로)."""
    s = int(str(season)[:4])
    out = {}
    for c, v in tbl.items():
        h = [x for y, x in v if y <= s]
        if h:
            out[int(c)] = h[-1]
    return out


def hand_days(ROS):
    """명단표 → 선수마다 명단 투타 글자의 날짜별 기록 {코드: [(날짜, 시즌, 타석 손 'S'/'L'/'R' 또는 None, 던지는 손 'L'/'R' 또는 None), …]}(날짜 순, 같은 날 여러 줄이면 첫 줄).
    12-01 사용자 — 양타 표기를 '그 시즌 명단 전체'가 아니라 그 날짜까지 명단에 적힌 것만 보려고(`switch_on`), 그리고 그 날짜 전 타석이 없는 선수의 손을 명단 글자로 채우려고(`roster_hands`)."""
    if "투타" not in ROS.columns:
        raise KeyError("경기별명단에 '투타' 칸이 없습니다 — 11-26 뒤의 `_4_roster.build` 로 다시 만든 명단표가 필요합니다")
    t = ROS[["code", "날짜", "season", "투타"]]
    t = t[t["투타"].notna()]
    tx = t["투타"].astype(str).str.strip()
    bh = tx.str[-2:].map(_HAND_OF).where(~tx.str.contains("양타", regex=False), "S")
    th = tx.str[:1].map({"좌": "L", "우": "R"})
    t = t.assign(_c=t.code.astype(int), _d=t["날짜"].astype(str).str[:10], _s=t.season.astype(str).str[:4].astype(int), _b=bh, _t=th)
    t = t.drop_duplicates(["_c", "_d"]).sort_values(["_c", "_d"], kind="mergesort")
    out = {}
    for c, d, s_, b, h in zip(t._c, t._d, t._s, t._b, t._t):
        out.setdefault(int(c), []).append((d, int(s_), b if isinstance(b, str) else None, h if isinstance(h, str) else None))
    return out


def _upto(recs, date, incl):
    return [r for r in recs if (r[0] <= date if incl else r[0] < date)]


def switch_on(days, season, date, incl=True):
    """`hand_days` 기록 → 그 날짜에 아는 {선수 코드: 손} — `switch_at` 과 같은 뜻(명단에 '양타'로 적힌 적이 있는 선수만 · 그 시즌 명단의 손 · 그 시즌 명단에 아직 없으면 그 전 가장 가까운 시즌)을
    **그 날짜까지 적힌 명단만**으로(12-01 사용자). incl = 그 날짜 명단도 봄(당일 엔트리를 아는 단계) · False = 그 날짜 전 명단만(① 경기 전날)."""
    s, date = int(str(season)[:4]), str(date)[:10]
    out = {}
    for c, recs in days.items():
        r = [x for x in _upto(recs, date, incl) if x[1] <= s and x[2] is not None]
        if not r or not any(x[2] == "S" for x in r):
            continue
        last = r[-1][1]                                       # 가장 가까운 시즌(그 시즌 포함)
        h = pd.Series([x[2] for x in r if x[1] == last]).mode()
        out[int(c)] = str(h.iloc[0])
    return out


def roster_hands(days, date, incl=True):
    """`hand_days` 기록 → 그 날짜에 명단 글자로 아는 ({선수: 타석 손 'L'/'R'}, {선수: 던지는 손}) — 가장 최근 줄. 양타('S')는 여기서 안 넣음(`switch_on` 이 넣음)."""
    date = str(date)[:10]
    hb, hp = {}, {}
    for c, recs in days.items():
        r = _upto(recs, date, incl)
        if not r:
            continue
        b = [x[2] for x in r if x[2] in ("L", "R")]
        t = [x[3] for x in r if x[3] in ("L", "R")]
        if b:
            hb[int(c)] = b[-1]
        if t:
            hp[int(c)] = t[-1]
    return hb, hp


def apply_switch(hb, codes):
    """손 표(그 자리에서 고침)에 명단 양타를 넣음 — codes 가 {코드: 손}(`switch_at` · `_4_roster.switch_codes(ROS, 시즌)`)이면 그 손대로("S" · 그 시즌 명단이 좌타 / 우타로
    적은 선수는 "L" / "R"), 코드 묶음이면 모두 "S"(예전 방식)."""
    if isinstance(codes, dict):
        bad = {c: h for c, h in codes.items() if h not in ("S", "L", "R")}
        if bad:
            raise ValueError(f"set_switch — 손은 S · L · R 이어야 합니다(시즌 없이 만든 표를 넘겼는지 확인): {list(bad.items())[:3]}")
        hb.update({int(c): h for c, h in codes.items()})
    else:
        hb.update({int(c): "S" for c in codes})


def fix_map(V):
    """날짜 재료의 선 쪽 고정 표 {선수: 'L'/'R'}(없으면 None)."""
    f = V.get("side") if isinstance(V, dict) else None
    return f or None


def side_fixed(V, b):
    """그 날짜에 그 타자의 선 쪽이 고정돼 있으면 'L'/'R', 아니면 None(11-27 사용자 — 고정 기간에는 다음 투수 고르기 · 불펜 좌타 수도 고정된 쪽으로)."""
    f = fix_map(V)
    return f.get(b) if f else None


def side_of(hb, hp, V, b, p):
    """손 표 · 날짜 재료만으로(시뮬 객체 없이) 그 타자가 그 투수를 상대로 서는 쪽 — 스위치히터는 선 쪽 고정 표(`V['side']`) → 투수 반대쪽."""
    ph = hp.get(p, "R"); bh = hb.get(b, "R")
    if bh == "S":
        f = V.get("side") if isinstance(V, dict) else None
        bh = (f.get(b) if f else None) or ("L" if ph == "R" else "R")
    return bh, ph


def bat_side(sim, b, p):
    """그 타자가 그 투수를 상대로 서는 쪽과 투수 손 → (타자 쪽 'L'/'R', 투수 손). 엔진의 타석 확률 · 고의4구 유불리가 같이 씀(11-26).
    ① 복기(그 경기 실제 선 쪽 — `Side.bat_side`)가 있으면 그 값 ② 스위치히터("S")는 선 쪽 고정 표(`V['side']` — 그 날짜에 고정된 선수)
    ③ 아니면 투수 반대쪽. 스위치히터가 아니면 손 표 그대로."""
    ph = sim.hp.get(p, "R")
    ov = getattr(sim, "_side_ov", None)
    if ov:
        s = ov.get((b, p))
        if s is not None:
            return s, ph
    bh = sim.hb.get(b, "R")
    if bh == "S":
        f = sim.V.get("side") if isinstance(sim.V, dict) else None
        bh = (f.get(b) if f else None) or ("L" if ph == "R" else "R")
    return bh, ph


def actual_sides(pa, gid, team):
    """복기용 — 그 경기 그 팀 타자가 투수마다 실제로 선 쪽 {(타자, 투수): 'L'/'R'}(타석표의 선 쪽 칸, 한 맞대결에 여러 타석이면 최빈값) +
    추적 기록이 없어 선 쪽을 모르는 맞대결 목록(「추적없음_추정」 — 엔진이 고정 표 · 투수 반대쪽으로 추정)."""
    g = pa[(pa.game_id == gid) & (pa.bat_team == team) & pa.batter_code.notna() & pa.pitcher_code.notna()]
    out, guess = {}, []
    for (b, p), x in g.groupby(["batter_code", "pitcher_code"]):
        s = x.stance[x.stance.isin(["L", "R"])]
        if len(s):
            out[(int(b), int(p))] = s.mode().iloc[0]
        else:
            guess.append((int(b), int(p)))
    return out, guess


def relief_freq(prior, cur):
    """팀별 구원 등판 횟수(전년도 + 올해 전날까지) — 다음 투수 고르는 순서."""
    x = pd.concat([prior, cur])
    r = x[x.pitcher_role.eq("구원")].drop_duplicates(["game_id", "pitcher_code"])
    return r.groupby(["field_team", "pitcher_code"]).size()


# ============================================================ 5. 시뮬레이터
class Side:
    """한 팀 — 라인업 9명(코드), 선발, 불펜 후보(코드, 자주 나온 순), 실제 운용(복기용: [(투수, 상대 타자 수)])."""
    def __init__(self, team, lineup, starter, pen, actual_usage=None, replay=None):
        self.team, self.lineup, self.starter, self.pen, self.usage = team, lineup, starter, pen, actual_usage
        self.bat_side = {}                  # 복기(11-26): {(타자, 투수): 그 경기에서 실제로 선 쪽} — `postgame_side` 가 채움, 예측은 빈 채로
        self.replay = replay or {}          # 복기: 기록 없는 선수 코드 → 그 경기 실제 결과 순서(결과 번호) — 그때만 실제대로(사용자 10-15)


class Sim:
    def __init__(self, V, H2H, E, T, q, pull, plists, hb, hp, k_h2h, max_inn=11, seed=0, old_pitch=False):
        self.V, self.H2H, self.E, self.T, self.q = V, H2H, E, T, q
        self.pull, self.pl, self.hb, self.hp, self.k_h2h = pull, plists, hb, hp, k_h2h
        _h = V.get("hands") if isinstance(V, dict) else None      # 12-01 사용자 — 날짜 재료에 그 날짜 전 손 표가 있으면 그것(시즌 손 표는 그 시즌 뒤 날짜 타석까지 본 값)
        if _h:
            self.hb, self.hp = _h[0], _h[1]
        self.max_inn, self.rng = max_inn, random.Random(seed)
        self.cache = {}
        self.old_pitch = bool(old_pitch)                     # 11-30 사용자 — '옛 길 허용'(설정 `OLD_PITCH`): 투구 수를 옛 표본에서 뽑아도 되는 엔진(5번 옛 운용 규칙 비교)만 True

    def _cum(self, b, p, home_bat):
        key = (b, p, home_bat)
        c = self.cache.get(key)
        if c is None:
            L = self.V["league"]
            bv = self.V["bat"].get(b, (L,))[0]
            pv = self.V["pit"].get(p, (L,))[0]
            bh, ph = bat_side(self, b, p)                    # 11-26 — 스위치히터: 복기는 실제 선 쪽, 예측은 고정 표 · 투수 반대쪽
            v = matchup(bv, pv, L, self.E["plat"].get((bh, ph), np.ones(NO)), self.E["home"][home_bat],
                        self.H2H.get((b, p)), self.k_h2h)
            c = np.cumsum(v); c[-1] = 1.0
            c = c.tolist(); self.cache[key] = c
        return c

    def _old_pitch_stop(self):
        """11-30 사용자 — 투구 수를 실제로 뽑는 순간, 공 하나씩 재료가 없는데 '옛 길 허용'도 아니면 멈춤(결과와 상관없는 옛 표본으로 조용히 넘어가지 않게)."""
        if not self.old_pitch:
            raise RuntimeError("투구 수를 뽑으려는데 공 하나씩 재료(X['pseq'] — 설정 PITCH_SEQ + 공 한 줄 표 `_4_pitchseq.ROWS`)가 없습니다. "
                               "옛 표본 길은 설정 OLD_PITCH 를 켠 엔진(5번 옛 운용 규칙 비교)만 씁니다.")

    def _pitches(self, p):
        """타석당 투구 수를 옛 표본에서 뽑음 — 5번 옛 운용 규칙 비교 전용(11-30 사용자: 새 방식과 나란히 비교한 뒤 지울지 정함)."""
        self._old_pitch_stop()
        a = self.pl[0].get(p)
        if a is None:
            a = self.pl[1]
        return int(a[int(self.rng.random() * len(a))])

    def _pull(self, role, pc, gr, ir, ie):
        return self.rng.random() < pull_v(self.pull, role, pc, gr, ir, ie)[0]

    def _next_pitcher(self, side, used, next_batter):
        bh = self.hb.get(next_batter, "R")
        if bh == "S":                                        # 11-26 사용자 — 스위치히터 앞: 난수 하나로 SWITCH_L(0.72) 확률 좌타 · 나머지 우타로 침(스위치히터가 아니면 난수를 안 뽑아 예전과 같음)
            bh = side_fixed(self.V, next_batter) or ("L" if self.rng.random() < SWITCH_L else "R")   # 11-27 사용자 — 선 쪽 고정 기간이면 고정된 쪽(난수 안 뽑음)
        cand = [p for p in side.pen if p not in used]
        if not cand:
            return None
        if bh in ("L", "R"):
            same = [p for p in cand if self.hp.get(p, "R") == bh]
            if same:
                return same[0]
        return cand[0]

    def game(self, away, home, mode="bullpen"):
        ov = {**getattr(away, "bat_side", {}), **getattr(home, "bat_side", {})} or None   # 11-26 — 복기: 그 경기 실제 선 쪽(`bat_side` 가 먼저 봄)
        if "_side_ov" in self.__dict__ and self._side_ov != ov:      # 같은 시뮬로 선 쪽이 다른 경기를 이어 굴리면 타석 확률 저장이 낡음 → 비움(보통은 경기마다 같아 그대로)
            self.cache.clear()
            for _a in ("_tg", "_pcum", "_trc"):
                if isinstance(self.__dict__.get(_a), dict):
                    self.__dict__[_a].clear()
        self._side_ov = ov
        return self._game0(away, home, mode)

    def _game0(self, away, home, mode="bullpen"):
        """한 경기. mode = 'bullpen'(교체 규칙) · 'starter'(선발 끝까지) · 'actual'(실제 운용 — 투수마다 실제 상대 타자 수)."""
        R = {"away": [0] * self.max_inn, "home": [0] * self.max_inn}
        bat = {"away": np.zeros((9, NO + 1)), "home": np.zeros((9, NO + 1))}   # 마지막 칸 = 고의4구
        pit = {}
        st = {}
        for k, side in (("away", away), ("home", home)):
            st[k] = {"pos": 0}
        # 수비 쪽 투수 상태: home 투수가 away 를 상대
        def def_state(side):
            if mode == "actual" and side.usage:
                return {"seq": list(side.usage), "i": 0, "p": side.usage[0][0], "bf": 0, "pc": 0, "gr": 0, "used": {side.usage[0][0]}}
            return {"p": side.starter, "role": "선발", "pc": 0, "gr": 0, "used": {side.starter}, "bf": 0}
        D = {"away": def_state(home), "home": def_state(away)}     # D[k] = k 팀이 공격할 때 마주하는 투수 상태
        self._rp = {}                                               # 복기 실제 결과 읽는 위치(경기마다 처음부터)
        score = {"away": 0, "home": 0}
        inn = 0
        for inn in range(1, self.max_inn + 1):
            for k, side_bat, side_def in (("away", away, home), ("home", home, away)):
                if k == "home" and inn >= 9 and score["home"] > score["away"]:
                    break
                need = (score["away"] - score["home"] + 1) if (k == "home" and inn >= 9) else None
                r = self._half(k, side_bat, side_def, D[k], st[k], bat[k], pit, mode, need)
                R[k][inn - 1] = r
                score[k] += r
            if inn >= 9 and score["home"] != score["away"]:
                break
        return score, R, bat, pit, inn

    def _half(self, k, sb, sd, ds, sp, bmat, pit, mode, need):
        s, runs, ir = 0, 0, 0
        home_bat = (k == "home")
        T, q = self.T, self.q
        while True:
            b = sb.lineup[sp["pos"]]
            p = ds["p"]
            u = self.rng.random()
            rp = None
            if mode == "actual":
                if p in sd.replay:
                    rp = ("p", p, sd.replay[p])
                elif b in sb.replay:
                    rp = ("b", b, sb.replay[b])
            if rp is not None and rp[2]:
                i = self._rp.get(rp[:2], 0)
                oc = rp[2][i % len(rp[2])]                         # 실제 결과 차례대로(타석이 더 많으면 처음부터 다시)
                self._rp[rp[:2]] = i + 1
            elif q[s] and u < q[s]:
                oc = IBB
            else:
                oc = bisect.bisect_right(self._cum(b, p, home_bat), self.rng.random())
                if oc >= NO:
                    oc = NO - 1
            tc, tr = T[oc][s]
            ns, r = tr[bisect.bisect_right(tc, self.rng.random())] if len(tc) > 1 else tr[0]
            bmat[sp["pos"], oc] += 1
            npc = 0 if oc >= NO else self._pitches(p)              # 11-30 사용자 — 고의4구 = 늘 0구(엔진은 타석 시작 때 거를지 정함)
            ds["pc"] += npc; ds["bf"] += 1
            o0 = s // 8
            dout = (3 if ns == OVER else ns // 8) - o0
            runs += r; ir += r; ds["gr"] += r
            P = pit.setdefault(p, np.zeros(NO + 4))                # 결과 13 + 고의4구 + 아웃 + 실점 + 투구
            P[oc] += 1; P[NO + 1] += dout; P[NO + 2] += r; P[NO + 3] += npc
            sp["pos"] = (sp["pos"] + 1) % 9
            walk = need is not None and runs >= need
            if walk and (oc >= NO or OUTS[oc] not in ("HR", "4B")):
                runs = need
            end = ns == OVER
            # 투수 교체
            if mode == "bullpen" and not walk:
                if self._pull(ds.get("role", "구원"), ds["pc"], ds["gr"], ir, int(end)):
                    nxt = self._next_pitcher(sd, ds["used"], sb.lineup[sp["pos"]])
                    if nxt is not None:
                        ds.update(p=nxt, role="구원", pc=0, gr=0, bf=0); ds["used"].add(nxt)
            elif mode == "actual" and not walk:
                seq = ds["seq"]
                if ds["i"] < len(seq) - 1 and ds["bf"] >= seq[ds["i"]][1]:
                    ds["i"] += 1
                    ds.update(p=seq[ds["i"]][0], pc=0, gr=0, bf=0)
            if walk or end:
                return runs
            s = ns


def run_game(sim, away, home, mode, n):
    """n 경기 굴려 요약 — 점수 분포 · 이닝별 평균 · 선수별 평균 성적."""
    A = np.zeros(n, int); Hh = np.zeros(n, int)
    inn_sum = {"away": np.zeros(sim.max_inn), "home": np.zeros(sim.max_inn)}
    bsum = {"away": np.zeros((9, NO + 1)), "home": np.zeros((9, NO + 1))}
    psum, papp = {}, {}
    for g in range(n):
        score, R, bat, pit, inn = sim.game(away, home, mode)
        A[g], Hh[g] = score["away"], score["home"]
        for k in ("away", "home"):
            inn_sum[k] += np.array(R[k]); bsum[k] += bat[k]
        for p, v in pit.items():
            psum[p] = psum.get(p, 0) + v; papp[p] = papp.get(p, 0) + 1
    return {"away": A, "home": Hh, "inn": {k: v / n for k, v in inn_sum.items()},
            "bat": {k: v / n for k, v in bsum.items()}, "pit": {p: v / n for p, v in psum.items()},
            "papp": {p: c / n for p, c in papp.items()}, "n": n}


def bat_lines(m, lineup, names, run=None):
    """타순 자리별 평균 → 선수별 예상 성적(경기당). run(= `run_game` 의 'run') 에 '번트 희생번트' 칸이 있으면 '희생번트' 칸을 붙임(가 단계 답 ⑮ — 타수 = 타석 − 볼넷 · 사구 − 희생번트 …)."""
    rows = []
    sac = run if (run and any("번트 기회" in d for d in run.values())) else None      # 리뷰 — 번트 규칙이 켜졌으면(기회를 셈) 희생번트 0 인 경기도 칸을 만듦
    for i, c in enumerate(lineup):
        v = m[i]
        pa = v.sum()
        h = v[HIT].sum()
        rows.append({"타순": i + 1, "code": c, "선수": names.get(c, c), "타석": pa, "안타": h, "홈런": v[IDX["HR"]] + v[IDX["4B"]],
                     "2루타": v[IDX["2B"]], "3루타": v[IDX["3B"]], "볼넷·사구": v[IDX["BB"]] + v[IDX["HBP"]] + v[NO],
                     "삼진": v[IDX["K"]] + v[IDX["K1B"]]})
        if sac is not None:
            rows[-1]["희생번트"] = float(sac.get(c, {}).get("번트 희생번트", (0, 0))[1])
    return pd.DataFrame(rows)


def pit_lines(r, names, team_of):
    rows = []
    for p, v in r["pit"].items():
        rows.append({"code": p, "투수": names.get(p, p), "팀": team_of.get(p, ""), "등판확률": r["papp"][p],
                     "상대타자": v[:NO + 1].sum(), "이닝": v[NO + 1] / 3, "실점": v[NO + 2], "피안타": v[HIT].sum(),
                     "피홈런": v[IDX["HR"]] + v[IDX["4B"]], "볼넷·사구": v[IDX["BB"]] + v[IDX["HBP"]] + v[NO],
                     "삼진": v[IDX["K"]] + v[IDX["K1B"]], "투구": v[NO + 3],
                     "책임실점": v[NO + 4] if len(v) > NO + 4 else v[NO + 2]})      # 11-14 — 책임 주자 기준 실점(공식 기록 방식, 설정 RESP_RUNNER). '실점' = 던지는 동안 들어온 점수
        if any("번트 기회" in d for d in (r.get("run") or {}).values()):       # 가 단계 답 ⑮ — 번트 규칙이 켜졌을 때만(희생번트 0 이어도 칸)
            rows[-1]["희생번트"] = float(r["run"].get(p, {}).get("희생번트 허용", (0, 0))[1])
        t = (r.get("ptal") or {}).get(p)
        if t is not None:                                   # 11-17 공 하나씩(PITCH_SEQ) — 경기당 공 결과(고의4구 공은 빠짐)
            rows[-1].update({"볼": t[0], "루킹": t[1], "헛스윙": t[2], "파울": t[3], "인플레이": t[5], "스트라이크": t[1] + t[2] + t[3] + t[5]})
    return pd.DataFrame(rows)


def summary(r, my_home):
    my = r["home"] if my_home else r["away"]; op = r["away"] if my_home else r["home"]
    n = r["n"]
    w, t, l = (my > op).mean(), (my == op).mean(), (my < op).mean()
    return {"예상득점": my.mean(), "예상실점": op.mean(), "승": w, "무": t, "패": l, "승_SE": np.sqrt(w * (1 - w) / n)}


def run_dist(x, mx=20):
    return np.bincount(np.clip(x, 0, mx), minlength=mx + 1) / len(x)


# ============================================================ 6. 경기 하나 준비
def game_list(pa, season, team):
    g = pa[(pa.season == season) & ((pa.home_team == team) | (pa.away_team == team))]
    return (g.drop_duplicates("game_id")[["game_id", "game_date", "away_team", "home_team", "stadium",
                                          "final_away_score", "final_home_score"]]
            .sort_values(["game_date", "game_id"]).reset_index(drop=True))


def actual_side(pa, gid, team):
    """실제 선발 라인업(타순 자리마다 첫 타자) · 실제 선발 · 실제 투수 운용(투수, 상대 타자 수) — 그 경기 타석표에서."""
    b = pa[(pa.game_id == gid) & (pa.bat_team == team)].sort_values("pa_no")
    lu = b.drop_duplicates("bat_order").sort_values("bat_order")
    lineup = [int(c) for c in lu.batter_code.head(9)]
    f = pa[(pa.game_id == gid) & (pa.field_team == team)].sort_values("pa_no")
    seq = []
    for p, g in f.groupby((f.pitcher_code != f.pitcher_code.shift()).cumsum()):
        seq.append((int(g.pitcher_code.iloc[0]), len(g)))
    return lineup, (seq[0][0] if seq else None), seq


def actual_lines(pa, gid):
    """실제 성적(그 경기) — 타자 · 투수."""
    x = pa[pa.game_id == gid]
    xb = x[x.oc.isin(OUTS + ("IBB",))]
    def cnt(g, oc):
        return int(g.oc.isin(oc).sum())
    B = xb.groupby(["batter_code", "bat_team"]).apply(lambda g: pd.Series({
        "타석": len(g), "안타": cnt(g, ["1Bi", "1B", "2B", "3B", "HR", "4B"]), "홈런": cnt(g, ["HR", "4B"]),
        "볼넷·사구": cnt(g, ["BB", "HBP", "IBB"]), "삼진": cnt(g, ["K", "K1B"])})).reset_index()
    P = x.groupby(["pitcher_code", "field_team"]).apply(lambda g: pd.Series({
        "상대타자": len(g), "이닝": g.outs_made.fillna(0).sum() / 3, "실점": g.runs.fillna(0).sum(),
        "피안타": cnt(g, ["1Bi", "1B", "2B", "3B", "HR", "4B"]), "삼진": cnt(g, ["K", "K1B"]),
        "투구": int(pc_after(g).max())})).reset_index()      # 11-30 — 그 투수가 그 경기에서 던진 공 = 등판 마지막 줄의 타석 뒤 투구 수(기록판과 같음)
    inn = x.groupby(["half", "inning"]).runs.sum().unstack(0).fillna(0)
    return B, P, inn


# ============================================================ 7. 저장
def key(*parts):
    h = hashlib.md5()
    for p in parts:
        h.update(repr(p).encode("utf-8")); h.update(b"\0")
    return h.hexdigest()[:16]


def code_hash():
    h = hashlib.md5(open(__file__, "rb").read())
    # 12-04 사용자 13 · 8 — 타석표를 만드는 데 쓰는 모듈도(결과 판정 `_1_outcomes` · 타석표 `_3_kbo_offense` · 도중 교체 `_2_rule1202` · 끝내기 `_3_walkoff`) +
    #   구장 이름 규칙(`_4_ver.park_names` · `park_name` · `DAEJEON_NEW_FROM` — `_4_ver` 파일 전체는 MOD 판을 올릴 때마다 바뀌어 넣지 않고 그 함수만 계산 지문으로)
    for _m in (OC, K, R12, WO, HB):                                 # 12-05 사용자 1-1 — 숨은 번트 판정 모듈(`_3_hidden_bunt`)도
        h.update(open(_m.__file__, "rb").read())
    h.update(HB.stamp().encode())                                   # 12-05 사용자 1-1 — 숨은 번트 판정표 내용(표를 고치면 번트 칸 · 결과 칸을 다시 만듦)
    h.update(AUTO.calc_hash(VER.park_names, VER.park_name).encode())
    h.update(repr((VER.DAEJEON_NEW_FROM, WO.stamp())).encode())     # 검토 — 새 구장 첫 날짜 상수 · 2027 끝내기 판정 표 지문(표를 고치면 '끝내기' 칸을 다시 만듦)
    if ANALYSIS_OC or ANALYSIS_DP:                                  # 11-14 — 분석 타석표 모듈 · 판정표가 바뀌면 타석표를 다시 만들게
        h.update(open(AC.__file__, "rb").read())
        h.update(AC.engine_stamp().encode())                # 엔진이 쓰는 판정 값만(엑셀을 저장만 했거나 엔진이 안 쓰는 판정표를 고친 것으로는 안 바뀜)
    h.update(VER.exc_stamp().encode())                      # 11-30 — 엔진 제외 판정표(`판정표/엔진제외_경기등판.csv`) 내용 — 표를 고치면 타석표(`엔진제외_범위` 칸)를 다시 만듦
    return h.hexdigest()[:12]


def cached(folder, name, k, fn, notes=None):
    """folder/name.pkl 에 {열쇠, 값} 저장 — 열쇠가 같으면 읽기만, 아니면 fn() 을 계산해 저장. 반환 (값, 저장본을 읽었나).
    notes = 리스트를 주면 '저장본을 못 읽음' 알림을 화면에 찍지 않고 거기에 넣음(일꾼 프로세스 안에서 부를 때 — 부르는 쪽이 결과와 같이 돌려줘 부모가 찍게, 11-28 검토).
    읽기: 파일이 깨졌거나 형식이 맞지 않을 때(_READ_BAD)만 알리고 다시 계산, 그 밖의 오류(메모리 · 디스크 · 권한 등)는 그대로 멈춤(11-28 사용자).
    저장: 임시 파일 이름에 프로세스 번호를 붙임(name.pkl.<pid>.tmp — 동시에 도는 일꾼끼리 안 겹치게). 실패하면 이 호출의 임시 파일만 지우고 한 번 더,
    그래도 실패하면 계산한 값은 이번 실행에서 그대로 쓰고 크게 경고(저장이 안 됐으니 다음 실행에서 다시 계산, 11-28 사용자) — 다시 시도는 디스크 · 권한 오류(OSError)만,
    직렬화 · 메모리 오류와 Ctrl+C 등은 그대로 멈춤. 저장 알림 · 경고도 notes 가 있으면 거기에(일꾼 → 부모), 두 번 실패한 것은 SAVE_FAILS 에 적음(11-28 검토)."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                old = pickle.load(f)
            if old.get("key") == k:
                return old["value"], True
        except _READ_BAD as e:                       # 11-28 — 깨졌거나 형식이 다른 저장본만(예전엔 모든 오류)
            _say(f"  ⚠️ 알림 — 저장본을 못 읽어 다시 계산합니다: {path} ({type(e).__name__}: {e})", notes)
    v = fn()
    tmp = f"{path}.{os.getpid()}.tmp"
    for n_try in (1, 2):
        try:
            with open(tmp, "wb") as f:
                pickle.dump({"key": k, "value": v}, f, protocol=4)
            os.replace(tmp, path)
            _mark_new()
            return v, False
        except OSError as e:                         # 11-28 검토 — 디스크 · 권한 · 파일 잠금만 다시 시도(직렬화 · 메모리 오류 등은 아래에서 멈춤)
            _drop_tmp(tmp)
            if n_try == 1:
                _say(f"  ⚠️ 알림 — 저장 실패, 1초 뒤 한 번 더 시도합니다: {path} ({type(e).__name__}: {e})", notes)
                time.sleep(1)
            else:
                SAVE_FAILS.append((folder, name))
                _say(f"  {'⚠️' * 3} 경고 — 저장을 두 번 실패했습니다: {path} ({type(e).__name__}: {e})\n"
                     f"       계산한 값은 이번 실행에서 그대로 쓰지만 저장되지 않았으므로 다음 실행에서 다시 계산합니다(디스크 공간 · 권한 확인).", notes)
        except BaseException:
            _drop_tmp(tmp)
            raise
    return v, False


# 11-28 사용자 — 저장본이 깨졌거나(잘린 파일 · 다른 형식) 옛 판 객체라 못 읽을 때만 다시 계산. MemoryError · OSError(디스크 · 권한) 등은 멈춤.
_READ_BAD = (pickle.UnpicklingError, EOFError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError)
SAVE_FAILS = []     # 11-28 검토 — 이 프로세스에서 저장을 두 번 실패한 (폴더, 이름) — `_4_par_games` 일꾼이 '끝남'으로 올리지 않게


_MARK = [0.0]


def _mark_new():
    """새로 저장했다는 표시(11-30 — 시간 기록 `_1_eta` 가 '새로 계산'과 '건너뜀'을 가르는 데 씀): `결과/_자동기록_저장도구.json` 의 수정 시각을 바꿈.
    일꾼 프로세스가 저장해도 부모 노트북이 알 수 있게 파일로 남김. 0.2초에 한 번만 · 실패해도 계산과 무관(조용히 넘어감)."""
    now = time.time()
    if now - _MARK[0] < 0.2:
        return
    _MARK[0] = now
    try:
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "결과", "_자동기록_저장도구.json")
        with open(p, "w", encoding="utf-8") as f:
            f.write('{"설명": "저장 도구(_4_season_sim.cached)가 새로 저장한 마지막 시각 — 시간 기록(_1_eta)용 표시 파일", "시각": %.3f, "pid": %d}\n' % (now, os.getpid()))
    except OSError:
        pass


def _say(msg, notes):
    """알림 한 줄 — notes 리스트가 있으면 거기에(일꾼 → 부모가 찍음), 없으면 화면에."""
    if notes is None:
        print(msg)
    else:
        notes.append(msg)


def _drop_tmp(tmp):
    """이 호출이 쓰다 만 임시 파일만 지움(11-28 검토 — 다른 .tmp 는 안 건드림)."""
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError as e2:
            print(f"  ⚠️ 알림 — 쓰다 만 임시 파일을 못 지웠습니다: {tmp} ({type(e2).__name__}: {e2})")


def replay_lists(pa, gid, codes_b, codes_p):
    """복기용 — 기록 없는 타자 · 투수의 그 경기 실제 결과 순서(결과 번호, 고의4구 = IBB 번호). 희생번트 · 타격방해 등은 뺌."""
    x = pa[(pa.game_id == gid) & pa.oc.isin(ALL)].sort_values("pa_no")
    m = {o: i for i, o in enumerate(ALL)}
    out = {}
    for c in codes_b:
        out[int(c)] = [m[o] for o in x[x.batter_code == c].oc]
    for c in codes_p:
        out[int(c)] = [m[o] for o in x[x.pitcher_code == c].oc]
    return out


def replay_props(pa, gid, codes_b, codes_p, actual=False):
    """`replay_lists` 와 같은 차례로 — 타석마다 (성질항목, 성질값(0 · 1 · None), 타구(잡은 야수 · 안타 방향)). 11-10 가능 타구(복기).
    타석표에 열이 없으면(옛 저장본) 빈 dict.
    actual=True(11-12 사용자, 설정 BALL24): 뒤에 (실제 시작 상황 s0, 끝 상황 s1, 득점)을 붙임(11-14 — 끝 상황 · 득점은 분석 칸 s1a · runs_a: "경기 뒤에는 그날 실책을 빼고 몇 점을 냈어야 하나") — 복기에서 시뮬 상황이 실제와 **똑같으면 실제 결과 그대로**
      쓰려고(`_4_season_run.RunSim._half`). 깨끗하지 않은 타석(실책이 낀 아웃 결과 · 타석 중 도루 · 폭투 등으로 상황이 바뀐 타석 · 점수가 안 맞는 타석 ·
      낫아웃 출루 · 끝 상황을 모르는 타석)은 (None, None, None) — 그 타석은 표로 굴림."""
    if "성질항목" not in pa.columns:
        return {}
    x = pa[(pa.game_id == gid) & pa.oc.isin(ALL)].sort_values("pa_no")
    def rows(g):
        base = [(i if isinstance(i, str) else None, (None if f != f else (int(f) if f in (0, 1) else float(f))), b if isinstance(b, str) else None)
                for i, f, b in zip(g["성질항목"], g["성질값"], g["타구"])]
        if not actual:
            return base
        g = aview(g)                                        # 11-14 사용자 — 복기의 '실제 결과' 도 분석 끝 상황(실책으로 더 간 진루 · 안타 때 더 가다 잡힌 아웃 등을 뺀 것)
        ok = (g.s1.notna() & g.score_ok & ~g["타석중상태변화"] & ~(g.oc.isin(["GO", "FO", "FOi"]) & (g.outs_made == 0)) & (g.oc != "K1B")).to_numpy()
        return [t + ((int(a0), int(a1), int(r)) if k else (None, None, None))
                for t, k, a0, a1, r in zip(base, ok, g.s0, g.s1.fillna(OVER), g.runs.fillna(0))]
    out = {}
    for c in codes_b:
        out[int(c)] = rows(x[x.batter_code == c])
    for c in codes_p:
        out[int(c)] = rows(x[x.pitcher_code == c])
    return out


# ============================================================ 8. 엔트리 · 이름
def names(pa):
    b = pa.groupby("batter_code").batter_name.last()
    p = pa.groupby("pitcher_code").pitcher_name.last()
    out = {int(k): v for k, v in b.items()}
    out.update({int(k): v for k, v in p.items()})
    return out


def entries_from_data(pa, season, n_games=3):
    """팀마다 그 시즌 첫 n 경기에 나온 투수 · 타자(이름) — 엔트리 셀을 미리 채우는 용도."""
    x = pa[pa.season == season]
    out = {}
    for t in sorted(x.bat_team.dropna().unique()):
        gids = (x[(x.bat_team == t) | (x.field_team == t)].drop_duplicates("game_id")
                .sort_values(["game_date", "game_id"]).game_id.head(n_games))
        y = x[x.game_id.isin(gids)]
        out[t] = {"투수": list(dict.fromkeys(y[y.field_team == t].pitcher_name)),
                  "타자": list(dict.fromkeys(y[y.bat_team == t].batter_name))}
    return out


def resolve_entries(entry, pa, season):
    """이름 → 코드(그 팀 그 시즌 기록에서, 동명이인은 '이름(코드)'). 못 찾으면 목록으로 돌려줌."""
    import re
    x = pa[pa.season == season]
    res, miss = {}, []
    for t, e in entry.items():
        res[t] = {"투수": [], "타자": []}
        for kind, col, tc, nc in (("투수", "pitcher_code", "field_team", "pitcher_name"), ("타자", "batter_code", "bat_team", "batter_name")):
            for nm in e.get(kind, []):
                m = re.match(r"^\s*(.+?)\s*\((\d+)\)\s*$", str(nm))
                if m:
                    res[t][kind].append(int(m.group(2))); continue
                c = x[(x[tc] == t) & (x[nc] == nm)][col].value_counts()
                if len(c) == 0:
                    c = x[x[nc] == nm][col].value_counts()
                if len(c) == 0:
                    miss.append((t, kind, nm)); continue
                if len(c) > 1:
                    miss.append((t, kind, f"{nm} — 동명이인 {list(c.index)} · '이름(코드)' 로"))
                res[t][kind].append(int(c.index[0]))
    return res, miss


# ============================================================ 9. 시즌 재료 · 경기 준비
def day_batters(pa, date):
    """그날 경기에 나온 타자 코드 — 경기 전 발표 라인업으로 알 수 있는 '아직 올해 타석이 없는 타자'에게도 벡터를 주려고(10-22, BAT_NEW_START).
    누가 나오는지만 쓰고 그날 결과는 안 씀."""
    return pa.loc[pa.game_date == date, "batter_code"].dropna().astype(int).unique()


def day_lineup(pa, date):
    """그날 경기의 선발 라인업 타자 코드(타순 자리마다 첫 타자 — `actual_side` 와 같은 규칙) — 경기 전에 발표되는 라인업(② 당일 단계가 아는 것). 교체로 나온 타자는 안 들어감."""
    x = pa.loc[pa.game_date == date, ["game_id", "bat_team", "bat_order", "pa_no", "batter_code"]].dropna(subset=["batter_code"])
    x = x.sort_values(["game_id", "pa_no"], kind="mergesort").drop_duplicates(["game_id", "bat_team", "bat_order"])
    return x.batter_code.astype(int).unique()


STAGES = (None, 1, 2)


def stage_of(cfg):
    """설정 `STAGE` — 경기 전 예측이 아는 명단의 단계(12-01 사용자). 없음(None) = 지금까지와 같음(③ 경기 뒤 — 그날 실제로 나온 선수까지 앎: 복기 · 진단).
      1 = ① 경기 전날: 전날까지 알려진 명단(그 팀 직전 경기 엔트리 + 전날까지의 등록 · 말소) + 예고 선발만. 당일 등록 · 말소 · 당일 결장 · 발표 라인업은 모름.
      2 = ② 경기 당일: 당일 엔트리 전체 + 발표 라인업 + 선발. 그날 교체로 실제로 나온 선수가 누구인지는 모름.
    설정에 들어 있어 경기마다 저장하는 결과의 열쇠(설정 전체가 들어감)와 날짜 재료가 단계마다 따로 잡힘."""
    st = (cfg or {}).get("STAGE")
    if st not in STAGES:
        raise ValueError(f"설정 STAGE 는 1(경기 전날) · 2(경기 당일) 또는 없음: {st!r}")
    return st


class Season:
    """한 시즌 — 전년도 고정 재료(전이 · 고의4구 · 교체표 · 배율)."""
    def __init__(self, pa, season, prior, cfg):
        self.pa, self.season, self.prior_season, self.cfg = pa, season, prior, cfg
        need_cols(pa, "Season")                              # 11-30 — 새 칸(끝투수투구 · 도중투구 · 엔진제외_범위)이 없는 옛 타석표면 멈춤
        pm = mat(pa)                                         # 11-30 — 배우는 재료: 경기째 · 등판전부 줄 뺌
        self.prior = pm[pm.season == prior]                  # 전년도 = 배우는 재료(전이 · 고의4구 · 선수 벡터 · 맞대결 · 선발 타석 비율 등)
        self.prior_f = pa[pa.season == prior]                # 전년도 흐름용(실제 있었던 일 — 제외 줄도 남음: 구원 등판 횟수 · 강판 표는 안에서 따로 거름)
        self.prior_more = [x for x in (pm[pm.season == str(int(prior) - k)] for k in (1, 2, 3)) if len(x)]   # 11-09 — 2 · 3 · 4년 전(있는 만큼, BAT_RULE 감쇠용)
        self.T = transitions(self.prior, cfg["ERRORS_AS_OUTS"])
        self.q = ibb_rates(self.prior)
        self.pull = pull_table(self.prior_f)                 # 강판 표는 안에서 거름(투구수만까지)
        env_seasons = [str(int(prior) - i) for i in range(cfg["ENV_YEARS"])]
        self.E = env(pm[pm.season.isin(env_seasons)])
        self.hb, self.hp = hands(pa[pa.season.isin([prior, season])])
        self.hb0 = dict(self.hb)                             # 11-26 — 스위치히터를 "S" 로 바꾸기 전 손 표(타석 기록 최빈값) — A1 임시 처리가 씀
        self.hand_src = hand_rows(pa[pa.season.isin([prior, season])], season)
        self.hand_known = (set(self.hand_src["b"].code), set(self.hand_src["p"].code))      # 타석 기록으로 손을 아는 선수(이 밖의 선수 = 노트북이 손 표에 직접 넣은 임시 선수 등)      # 12-01 사용자 — 그 날짜 전 손 표의 재료(`_side_keys` 가 날짜마다 `V['hands']` 로). 위 hb · hp 는 날짜가 없는 계산(4번 등)용으로 그대로
        self.names = names(pa)
        self.games = game_list(pa, season, cfg["MY_TEAM"])

    def set_switch(self, codes):
        """명단 '양타' 선수를 손 표에 "S" 로(11-26 사용자). 손 표 사전은 그 자리에서 고침(같은 객체 — 복사본 · 일꾼이 같이 봄).
        11-27 — codes 가 {코드: 손}이면 그 시즌 명단의 손대로(`apply_switch`)."""
        apply_switch(self.hb, codes)

    def _side_keys(self, V, date):
        """그 날짜 재료에 스위치히터용 칸 둘 — 'side' {선수: 선 쪽 고정}(선 쪽 고정 표) · 'hb0'(예전 손 표). 시뮬은 `self.V` 로 읽음.
        12-01 사용자 — 'hands' (타자 손 표, 투수 손 표) = **그 날짜 전** 타석의 최빈값(`hands_before`). 그 위에, 그날 1군 명단(`self.extra` — `_4_season_pit.RosterExtra`)이 붙어 있으면
          ① 그 날짜 전 타석이 없는 선수는 그 날짜까지(① 단계는 전날까지) 명단에 적힌 투타 글자로 채우고 ② 명단 '양타' 선수는 그 날짜까지 적힌 명단대로("S" 등 — `switch_on`).
          명단이 없으면(4번 등) 그 날짜 전 타석이 없는 선수와 "S" 인 선수는 시즌 손 표 그대로. 시뮬(`Sim.__init__`) · `hands_of` 가 이 칸을 시즌 손 표보다 먼저 읽음."""
        V["side"] = VER.side_on(date)
        V["hb0"] = self.__dict__.get("hb0") or {}
        src = getattr(self, "hand_src", None)                # 줄인 시즌 재료(동시 계산 자식)도 같은 칸을 읽게 getattr(없으면 전체 재료에서 채움)
        if src is not None:
            hb, hp = hands_before(src, date)
            kb, kp = getattr(self, "hand_known", (set(), set()))
            for c, h in self.hb.items():                     # 타석 기록이 전혀 없는데 손 표에 직접 넣은 선수(7번 임시 선수 `_4_live_ind.Temp.register`)는 그 손 그대로
                if c not in kb:
                    hb.setdefault(c, h)
            for c, h in self.hp.items():
                if c not in kp:
                    hp.setdefault(c, h)
            ext = self.__dict__.get("extra")
            days = getattr(ext, "days", None) if ext is not None else None
            if days is not None:
                incl = stage_of(self.cfg) != 1
                rb, rp = roster_hands(days, date, incl)
                for c, h in rb.items():
                    hb.setdefault(c, h)
                for c, h in rp.items():
                    hp.setdefault(c, h)
                hb.update(switch_on(days, self.season, date, incl))
            else:                                            # 명단이 없는 계산 — 그 날짜 전 타석이 없는 선수와 "S" 는 시즌 손 표 그대로(예전과 같음)
                hb.update({c: h for c, h in self.hb.items() if h == "S" or c not in hb})
                for c, h in self.hp.items():
                    hp.setdefault(c, h)
            V["hands"] = (hb, hp)
        return V

    def _day_bat_codes(self, date):
        """출발 벡터를 줄 '그날 타자' — 단계(`stage_of`)마다: 없음 = 그날 실제로 나온 타자 · 2 = 발표 라인업(선발 9명) · 1 = 없음(전날에는 라인업을 모름)."""
        st = stage_of(self.cfg)
        return day_batters(self.pa, date) if st is None else (day_lineup(self.pa, date) if st == 2 else ())

    def state(self, date):
        """date 전날까지 — 선수 벡터 · 맞대결 · 투구 수 · 구원 빈도."""
        c = self.cfg
        cur_f = self.pa[(self.pa.season == self.season) & (self.pa.game_date < date)]      # 흐름용
        cur = mat(cur_f)                                     # 11-30 — 배우는 재료
        V = vectors(self.prior, cur, c["K_BAT"], c["K_PIT"], c["K_BLEND"], c.get("K_BLEND_PIT"),
                    c.get("MIN_PRIOR_PA", 0), c.get("K_NEW"), c.get("MIN_CUR_PA", 0),
                    c.get("BAT_NEW_START"), self._day_bat_codes(date) if c.get("BAT_NEW_START") else (),
                    new_base=c.get("BAT_NEW_BASE"),
                    prior_more=self.prior_more, bat_rule=c.get("BAT_RULE"), bat_lam=c.get("BAT_LAM", "공개본에서 뺌"), bat_k=c.get("BAT_K_DECAY", "공개본에서 뺌"),   # 11-09 감쇠
                    bat_k_item=c.get("BAT_K_ITEM"))                                                                                              # 11-11 항목별 세기
        if c.get("NO_K1B"):
            V = fold_k1b(V)                                   # 11-10 — 낫아웃 출루는 시뮬에서 없음
        H = h2h(self.prior, cur)
        if c.get("NO_K1B"):
            H = fold_k1b_h2h(H)                              # 11-11 — 맞대결 기록의 낫아웃 출루도 삼진으로
        return {"cur": cur, "V": self._side_keys(V, date), "H": H, "pl": pitch_lists(self.prior_f, cur_f),
                "freq": relief_freq(self.prior_f, cur_f)}      # 구원 등판 횟수 = 흐름(제외 줄도 셈)

    def sim(self, S, seed):
        c = self.cfg
        return Sim(S["V"], S["H"], self.E, self.T, self.q, self.pull, S["pl"], self.hb, self.hp,
                   c["K_H2H"], max_inn=c["MAX_INN"], seed=seed, old_pitch=c.get("OLD_PITCH"))


def pre_state(SEA, S, date):
    """경기 전(② 당일 — 당일 엔트리 + 발표 라인업 + 선발) 굴림에 쓸 날짜 재료(12-01 사용자 — 경기 전 굴림이 그날 교체로 실제로 나온 선수를 미리 알지 않게).
    S 가 단계 없이(③) 만든 재료면: ② 와 선수 묶음이 같을 때(S['same']) 그대로, 다르면 ② 재료를 새로 만듦. 설정 STAGE 가 있는 재료(① · ②)는 그대로.
    'same' 칸이 없는 재료(명단을 안 쓰는 옛 틀 · 포스트시즌)는 그대로 — 그쪽은 이번에 안 고침."""
    if stage_of(SEA.cfg) is not None or not hasattr(SEA, "state_stage"):
        return S
    if "same" not in S:
        raise KeyError("pre_state — 날짜 재료에 'same' 칸이 없습니다(12-01 전 코드로 만든 재료) — `SEA.state(날짜)` 로 다시 만든 재료를 넘길 것")
    return S if S["same"] else SEA.state_stage(date, 2)


def post_state(SEA, S, date):
    """경기 뒤(③ — 그날 실제로 나온 선수까지) 계산에 쓸 날짜 재료 — 진단('실제 라인업 예상') · 복기용. S 가 단계 설정(① · ②)으로 만든 재료면:
    ③ 과 선수 묶음이 같을 때 그대로, 다르면 ③ 재료를 새로 만듦. 단계 없이 만든 재료는 그대로."""
    if stage_of(SEA.cfg) is None or not hasattr(SEA, "state_stage"):
        return S
    if "same" not in S:
        raise KeyError("post_state — 날짜 재료에 'same' 칸이 없습니다(12-01 전 코드로 만든 재료)")
    return S if S["same"] else SEA.state_stage(date, None)


def has_rec(S, code, kind):
    return int(code) in S["V"]["bat" if kind == "b" else "pit"]


def _rank_bat(S, codes):
    V = S["V"]["bat"]
    return sorted(codes, key=lambda c: -(V[c][1] + V[c][2]) if c in V else 0)


def pregame_side(SEA, S, gid, team, entry, lineup=None):
    """경기 전 — 실제 발표 라인업 · 선발(경기 전에 알 수 있는 것)에서 기록 없는 선수는 빼고 엔트리의 기록 있는 선수로 채움.
    12-01 사용자 — lineup(코드 9개, 모르는 자리는 None)을 주면 발표 라인업 대신 그 라인업(① 경기 전날 — 라인업을 모르므로 그 날짜 전 기록으로 예상한 것: `_4_live.predict_lineup(before=날짜)`).
      선발은 그대로 실제 선발(예고 선발). 설정 STAGE 가 1 인데 lineup 을 안 주면 멈춤(발표 라인업을 조용히 쓰면 미래 자료가 샘)."""
    act, starter, seq = actual_side(SEA.pa, gid, team)
    if lineup is None:
        if stage_of(SEA.cfg) == 1:
            raise ValueError("pregame_side — 설정 STAGE 1(경기 전날)은 예상 라인업(lineup=…)을 넘겨야 합니다(발표 라인업은 전날에 모름)")
        lineup = act
    else:
        lineup = [None if c is None else int(c) for c in lineup]
        if len(lineup) != 9:
            raise ValueError(f"pregame_side — lineup 은 9명: {lineup}")
    ent = entry.get(team, {"투수": [], "타자": []})
    note = []
    bench = [c for c in _rank_bat(S, ent["타자"]) if has_rec(S, c, "b") and c not in lineup]
    if not ent["타자"]:                                    # 엔트리를 비워 두면 그 팀이 지금까지 쓴 타자
        bench = [c for c in _rank_bat(S, list(S["V"]["bat"])) if c not in lineup]
    for i, c in enumerate(lineup):
        if (c is None or not has_rec(S, c, "b")) and bench:
            nb = bench.pop(0); note.append(f"{SEA.names.get(c, c)} → {SEA.names.get(nb, nb)}(기록 없음)")
            lineup[i] = nb
    if any(c is None for c in lineup):
        raise ValueError(f"pregame_side — {team} {gid} 라인업에 채우지 못한 자리가 있음: {lineup}")
    pens = ent["투수"] or list(S["V"]["pit"])
    fr = S["freq"]
    def relief_n(p):
        return int(fr.get((team, p), 0))
    if starter is None or not has_rec(S, starter, "p"):
        cands = [p for p in pens if has_rec(S, p, "p")]
        if cands:
            d0 = SEA.pa.loc[SEA.pa.game_id == gid, "game_date"].iloc[0]                 # 11-26 — 그 경기 날짜 전 선발 횟수만(예전: 전 시즌 · 전 날짜)
            gs = SEA.pa[(SEA.pa.pitcher_role == "선발") & (SEA.pa.field_team == team) & (SEA.pa.game_date < d0)].drop_duplicates(["game_id", "pitcher_code"]).pitcher_code.value_counts()
            nb = max(cands, key=lambda p: gs.get(p, 0))
            note.append(f"선발 {SEA.names.get(starter, starter)} → {SEA.names.get(nb, nb)}(기록 없음)")
            starter = nb
    pen = [p for p in pens if p != starter and has_rec(S, p, "p")]
    pen = sorted(pen, key=lambda p: -relief_n(p))
    pen = [p for p in pen if relief_n(p) > 0] or pen
    return Side(team, lineup, starter, pen), note


def postgame_side(SEA, S, gid, team):
    """경기 뒤 — 실제 라인업 · 실제 투수 운용. 기록 없는 선수는 그 경기 실제 결과로(사용자 10-15)."""
    lineup, starter, seq = actual_side(SEA.pa, gid, team)
    nb = [c for c in lineup if not has_rec(S, c, "b")]
    npc = [p for p, _ in seq if not has_rec(S, p, "p")]
    rp = replay_lists(SEA.pa, gid, nb, npc)
    if SEA.cfg.get("NO_K1B"):
        rp = fold_k1b_list(rp)
    note = [f"{SEA.names.get(c, c)}(기록 없음 — 실제 결과)" for c in nb + npc]
    sd = Side(team, lineup, starter, [], actual_usage=seq, replay=rp)
    sd.bat_side, sd.side_guess = actual_sides(SEA.pa, gid, team)      # 11-26 — 복기는 그 경기 실제 선 쪽. side_guess = 추적 기록이 없어 추정하는 맞대결(「추적없음_추정」)
    if SEA.cfg.get("BALL_DIR"):                              # 11-10 — 실제 결과를 쓰는 타석은 그 타구의 성질도 같이
        sd.replay_prop = replay_props(SEA.pa, gid, nb, npc, actual=bool(SEA.cfg.get("BALL24")))
    return sd, note


def one_game(SEA, row, entry, n, seed=0):
    """경기 하나 — 경기 전 예상(불펜 반영 · 선발만) + 경기 뒤 복기(실제 운용) + 실제 성적."""
    my = SEA.cfg["MY_TEAM"]
    gid, date = row.game_id, row.game_date
    S = SEA.state(date)
    out = {"game_id": gid, "날짜": date, "원정": row.away_team, "홈": row.home_team, "구장": row.stadium,
           "실제_원정": int(row.final_away_score), "실제_홈": int(row.final_home_score), "메모": []}
    a, na = pregame_side(SEA, S, gid, row.away_team, entry)
    h, nh = pregame_side(SEA, S, gid, row.home_team, entry)
    out["메모"] += na + nh
    for mode in ("bullpen", "starter"):
        r = run_game(SEA.sim(S, seed), a, h, mode, n)
        out[mode] = _pack(SEA, r, a, h, row, my)
    a2, na2 = postgame_side(SEA, S, gid, row.away_team)
    h2, nh2 = postgame_side(SEA, S, gid, row.home_team)
    out["메모"] += na2 + nh2
    r = run_game(SEA.sim(S, seed + 1), a2, h2, "actual", n)
    out["actual"] = _pack(SEA, r, a2, h2, row, my)
    B, P, inn = actual_lines(SEA.pa, gid)
    out["실제_타자"], out["실제_투수"], out["실제_이닝"] = B, P, inn
    return out


def _pack(SEA, r, a, h, row, my):
    team_of = {}
    for side in (a, h):
        for p in ([side.starter] + list(side.pen) + [p for p, _ in (side.usage or [])]):
            team_of[p] = side.team
    my_home = row.home_team == my
    return {"요약": summary(r, my_home), "이닝": r["inn"],
            "타자": pd.concat([bat_lines(r["bat"]["away"], a.lineup, SEA.names, r.get("run")).assign(팀=a.team),
                               bat_lines(r["bat"]["home"], h.lineup, SEA.names, r.get("run")).assign(팀=h.team)], ignore_index=True),
            "투수": pit_lines(r, SEA.names, team_of),
            "분포": {"원정": run_dist(r["away"]), "홈": run_dist(r["home"])}}


# ============================================================ 10. 투수 × 타자 예상 성적(시즌 전)
def vec_stats(v):
    bb = v[IDX["BB"]] + v[IDX["HBP"]]
    ab = 1 - bb
    h = v[HIT].sum()
    tb = v[IDX["1Bi"]] + v[IDX["1B"]] + 2 * v[IDX["2B"]] + 3 * v[IDX["3B"]] + 4 * (v[IDX["HR"]] + v[IDX["4B"]])
    return {"타율": h / ab if ab else np.nan, "출루율": h + bb, "장타율": tb / ab if ab else np.nan,
            "홈런%": (v[IDX["HR"]] + v[IDX["4B"]]) * 100, "삼진%": (v[IDX["K"]] + v[IDX["K1B"]]) * 100, "볼넷%": bb * 100}


def matchup_tables(SEA, S, entry, n_pa=600):
    """엔트리 전원 투수 × 타자(다른 팀끼리) 맞대결 확률 → 쌍 표, 타자 · 투수 600타석 예상(실제 만날 비율 가중).
    가중: 상대 9팀 같은 무게 · 그 팀 안에서 선발이 상대하는 타석 비율(전년도 리그) × 선발 등판 비율 + 구원 비율 × 구원 상대 타자 비율.
    기록 없는 선수는 뺌. 홈 · 원정은 평균."""
    P = SEA.prior
    s_share = float(P.pitcher_role.eq("선발").mean())
    gs = P[P.pitcher_role == "선발"].drop_duplicates(["game_id", "pitcher_code"]).pitcher_code.value_counts()
    rbf = P[P.pitcher_role == "구원"].pitcher_code.value_counts()
    bpa = P.batter_code.value_counts()
    L = S["V"]["league"]
    homef = (SEA.E["home"][True] + SEA.E["home"][False]) / 2
    rows = []
    teams = list(entry)
    B = {t: [c for c in entry[t]["타자"] if has_rec(S, c, "b")] for t in teams}
    Pt = {t: [c for c in entry[t]["투수"] if has_rec(S, c, "p")] for t in teams}
    sim = SEA.sim(S, 0)
    def pv(b, p):
        bh, ph = side_of(*hands_of(SEA, S["V"]), S["V"], b, p)       # 12-01 — 그 날짜 전 손 표 · 11-27 — 스위치히터: 선 쪽 고정 표 → 투수 반대쪽(엔진 `bat_side` 와 같은 규칙)
        return matchup(S["V"]["bat"][b][0], S["V"]["pit"][p][0], L, SEA.E["plat"].get((bh, ph), np.ones(NO)), homef,
                       S["H"].get((b, p)), SEA.cfg["K_H2H"])
    pair = []
    for tb in teams:
        for b in B[tb]:
            for tp in teams:
                if tp == tb:
                    continue
                for p in Pt[tp]:
                    v = pv(b, p)
                    hh = S["H"].get((b, p))
                    pair.append({"타자": SEA.names.get(b, b), "타자팀": tb, "투수": SEA.names.get(p, p), "투수팀": tp,
                                 "맞대결타석": int(hh.sum()) if hh is not None else 0, "b": b, "p": p, **vec_stats(v), "vec": v})
    Q = pd.DataFrame(pair)
    def w_pitchers(tp):
        ps = Pt[tp]
        st = np.array([gs.get(p, 0) for p in ps], float); rl = np.array([rbf.get(p, 0) for p in ps], float)
        ws = st / st.sum() if st.sum() else np.zeros(len(ps)); wr = rl / rl.sum() if rl.sum() else np.zeros(len(ps))
        return dict(zip(ps, s_share * ws + (1 - s_share) * wr))
    W = {t: w_pitchers(t) for t in teams}
    bt = []
    for tb in teams:
        for b in B[tb]:
            q = Q[Q.b == b]
            if q.empty:
                continue
            v = sum(W[r.투수팀][r.p] * r.vec for r in q.itertuples()) / len([t for t in teams if t != tb])
            v = v / v.sum()
            bt.append({"타자": SEA.names.get(b, b), "팀": tb, **{k: round(x, 3) for k, x in vec_stats(v).items()},
                       "안타(600)": v[HIT].sum() * n_pa, "홈런(600)": (v[IDX["HR"]] + v[IDX["4B"]]) * n_pa,
                       "볼넷·사구(600)": (v[IDX["BB"]] + v[IDX["HBP"]]) * n_pa, "삼진(600)": (v[IDX["K"]] + v[IDX["K1B"]]) * n_pa})
    WB = {}
    for t in teams:
        n = np.array([bpa.get(b, 0) for b in B[t]], float)
        WB[t] = dict(zip(B[t], n / n.sum() if n.sum() else n))
    pt = []
    for tp in teams:
        for p in Pt[tp]:
            q = Q[Q.p == p]
            if q.empty:
                continue
            v = sum(WB[r.타자팀][r.b] * r.vec for r in q.itertuples()) / len([t for t in teams if t != tp])
            v = v / v.sum()
            pt.append({"투수": SEA.names.get(p, p), "팀": tp, "피" + "타율": round(vec_stats(v)["타율"], 3),
                       "피출루율": round(vec_stats(v)["출루율"], 3), "피장타율": round(vec_stats(v)["장타율"], 3),
                       "피안타(600)": v[HIT].sum() * n_pa, "피홈런(600)": (v[IDX["HR"]] + v[IDX["4B"]]) * n_pa,
                       "볼넷·사구(600)": (v[IDX["BB"]] + v[IDX["HBP"]]) * n_pa, "삼진(600)": (v[IDX["K"]] + v[IDX["K1B"]]) * n_pa})
    Q = Q.drop(columns=["vec", "b", "p"])
    return Q, pd.DataFrame(bt), pd.DataFrame(pt), s_share


# ============================================================ 11. 채점
def score_rows(res, my):
    rows = []
    for g in res:
        my_home = g["홈"] == my
        ar, ao = (g["실제_홈"], g["실제_원정"]) if my_home else (g["실제_원정"], g["실제_홈"])
        for mode in ("bullpen", "starter", "actual"):
            m = g[mode]; s = m["요약"]
            dm = m["분포"]["홈" if my_home else "원정"]; do = m["분포"]["원정" if my_home else "홈"]
            n = len(dm)
            lp = -np.log(dm[min(ar, n - 1)] + 1e-3) - np.log(do[min(ao, n - 1)] + 1e-3)
            win = 1.0 if ar > ao else (0.0 if ar < ao else np.nan)
            pw = s["승"] / max(s["승"] + s["패"], 1e-9)
            rows.append({"game_id": g["game_id"], "날짜": g["날짜"], "방식": mode, "예상득점": s["예상득점"], "예상실점": s["예상실점"],
                         "실제득점": ar, "실제실점": ao, "승확률": pw, "승": win,
                         "브라이어": (pw - win) ** 2 if win == win else np.nan, "로그점수": lp})
    return pd.DataFrame(rows)


# ============================================================ 12. 시즌 돌리기 · 표
def season_run(SEA, entry, n, folder, upto=None, seed=0, log=print):
    """LG 경기를 날짜 순서대로 — 경기마다 저장(코드 · 설정 · 엔트리 · 그 경기 전날까지 자료가 같으면 저장한 결과)."""
    G = SEA.games if upto is None else SEA.games.head(upto)
    ch, cfg = code_hash(), VER.cfg_key(SEA.cfg)
    ek = key(sorted((t, tuple(v["투수"]), tuple(v["타자"])) for t, v in entry.items()))
    res, new = [], 0
    for i, row in enumerate(G.itertuples(index=False)):
        cur = SEA.pa[(SEA.pa.season == SEA.season) & (SEA.pa.game_date < row.game_date)]
        fp = (len(cur), int(cur.runs.fillna(0).sum()), int(SEA.pa[SEA.pa.game_id == row.game_id].shape[0]))
        k = key(ch, cfg, ek, row.game_id, n, seed, fp)
        out, hit = cached(folder, f"경기_{row.game_id}", k, lambda: one_game(SEA, row, entry, n, seed + i * 7))
        new += (not hit)
        res.append(out)
        if log and (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(G)}경기 (새로 계산 {new})")
    if log:
        log(f"{len(G)}경기 끝 — 새로 계산 {new} · 저장한 결과 {len(G) - new}")
    return res


def game_table(res, my):
    rows = []
    for g in res:
        my_home = g["홈"] == my
        ar, ao = (g["실제_홈"], g["실제_원정"]) if my_home else (g["실제_원정"], g["실제_홈"])
        r = {"날짜": g["날짜"], "상대": g["원정"] if my_home else g["홈"], "홈": "홈" if my_home else "원정",
             "실제": f"{ar}:{ao}"}
        for mode, lab in (("bullpen", "경기전"), ("starter", "선발만"), ("actual", "복기")):
            s = g[mode]["요약"]
            r[f"{lab} 득점"] = round(s["예상득점"], 3); r[f"{lab} 실점"] = round(s["예상실점"], 3); r[f"{lab} 승%"] = round(s["승"] * 100, 2)
        r["메모"] = " · ".join(g["메모"])[:120]
        rows.append(r)
    return pd.DataFrame(rows)


def inning_table(g, mode, my):
    my_home = g["홈"] == my
    I = g[mode]["이닝"]
    a, h = I["away"], I["home"]
    t = pd.DataFrame({"이닝": range(1, len(a) + 1), f"{g['원정']}(원정)": a.round(3), f"{g['홈']}(홈)": h.round(3)})
    act = g["실제_이닝"]
    t["실제 원정"] = t.이닝.map(act["T"] if "T" in act else {}).fillna(0).astype(int)
    t["실제 홈"] = t.이닝.map(act["B"] if "B" in act else {}).fillna(0).astype(int)
    return t


def player_season(res, my, mode="bullpen"):
    """우리 팀 선수 — 경기마다 예상(경기 전) 합 vs 실제 합. 같은 타순 자리 기준 · 예상은 선발 라인업만 셈."""
    rows = []
    for g in res:
        b = g[mode]["타자"]; b = b[b.팀 == my]
        a = g["실제_타자"]; a = a[a.bat_team == my].set_index("batter_code")
        for r in b.to_dict("records"):
            x = a.loc[r["code"]] if r["code"] in a.index else None
            rows.append({"code": r["code"], "선수": r["선수"], "경기": 1, "예상 타석": r["타석"], "예상 안타": r["안타"],
                         "예상 홈런": r["홈런"], "예상 볼넷·사구": r["볼넷·사구"], "예상 삼진": r["삼진"],
                         "실제 타석": x["타석"] if x is not None else 0, "실제 안타": x["안타"] if x is not None else 0,
                         "실제 홈런": x["홈런"] if x is not None else 0, "실제 볼넷·사구": x["볼넷·사구"] if x is not None else 0,
                         "실제 삼진": x["삼진"] if x is not None else 0})
    t = pd.DataFrame(rows).groupby(["code", "선수"]).sum(numeric_only=True).reset_index()
    t["예상 타율"] = (t["예상 안타"] / (t["예상 타석"] - t["예상 볼넷·사구"])).round(3)
    t["실제 타율"] = (t["실제 안타"] / (t["실제 타석"] - t["실제 볼넷·사구"]).replace(0, np.nan)).round(3)
    return t.sort_values("경기", ascending=False).reset_index(drop=True)

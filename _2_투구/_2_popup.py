"""
헛스윙+ — 2번 공통 (2026-11-16 사용자)
====================================================================================================
사용자 뜻(11-16): 헛스윙률에 **거의 못 맞힌 타구**도 넣어 본다 — 헛스윙과 같은 '못 맞힌 스윙'.
원래 헛스윙률은 그대로 두고 옆에 **헛스윙률+** 를 같이 둡니다(둘을 견주려고).

    빗맞은 타구 = 타격(인플레이)으로 끝난 공 중 타석 결과가
        · 포수 뜬공 · 투수 뜬공 — 그 야수가 잡은 뜬공 · 파울플라이 · 인필드플라이(아웃이든 그 뜬공을 놓친 실책 출루든)
        · 포수 땅볼 — 홈플레이트 앞에 떨어진 타구(아웃 · 출루(야수선택 · 실책) · 병살타 — 포수 앞 · 왼쪽 내야안타는 안타라 뺌)
      뺌: 번트(번트는 스윙이 아님) · '투수 맞고 ○○ 플라이'(투수를 맞고 뜬 라이너) · 다른 야수의 뜬공 · 땅볼.
    헛스윙+ = 헛스윙 + 빗맞은 타구.  헛스윙률+ = 헛스윙+ ÷ 스윙.

**한계 — 파울은 분류하지 않아 뺐습니다.** 사용자 뜻은 '파울 중 일부'(거의 못 맞힌 파울)도 넣는 것이지만, 자료에는 아웃이 안 된
파울이 모두 '파울' 하나로만 적혀 있어(파울팁 · 타구 방향 · 높이 없음) 가를 수 없습니다(`LIMIT`).

고친 기록(11-16 사용자): 처음 내야 뜬공 전부 → '잘 맞았어도 내야 뜬공이 나올 수 있다' 로 포수가 처리한 타구만 → 포수 뜬공 + 투수 뜬공 + 포수 땅볼.
자료에는 타구 속도 · 각도가 없어 '누가 잡았나' 로만 가립니다. 야수를 바꾸려면 `FLY_FIELDERS` · `GROUND_FIELDERS` 만 고치면 됩니다(모든 모듈이 이 파일만 봄).
"""

import re
import warnings

import numpy as np
import pandas as pd

FLY_FIELDERS = ("포수", "투수")      # 뜬공 · 파울플라이 · 인필드플라이를 넣을 야수
GROUND_FIELDERS = ("포수",)           # 땅볼을 넣을 야수(포수 땅볼 = 홈플레이트 앞에 떨어진 타구)


def _re(fly=FLY_FIELDERS, ground=GROUND_FIELDERS):
    parts = []
    if fly:
        f = "(?:" + "|".join(fly) + ")"
        parts += [rf":\s*{f}\s*(?:파울)?플라이\s*(?:아웃|실책)", rf":\s*{f}\s*인필드플라이"]
    if ground:
        g = "(?:" + "|".join(ground) + ")"
        parts += [rf":\s*{g}\s*(?:앞\s*|왼쪽\s*|오른쪽\s*)?땅볼", rf":\s*{g}\s*병살타"]
    return re.compile("|".join(parts))


POP_RE = _re()
LABEL = "헛스윙률+"
NAME = "빗맞은 타구"
LIMIT = "한계: 파울은 분류하지 않아 뺌(자료에 아웃 안 된 파울의 종류가 없음)"


def is_popup(pitch_result, pa_result):
    """공마다 '빗맞은 타구'(헛스윙+ 에 더하는 타구)인가(bool 배열). pitch_result · pa_result = 같은 길이의 열(타석 결과는 타석 마지막 공에만 있음)."""
    r = pd.Series(np.asarray(pitch_result, dtype=object)).astype(str)
    t = pd.Series(np.asarray(pa_result, dtype=object)).fillna("").astype(str)
    hit = t.str.contains(POP_RE) & ~t.str.contains("번트")
    return (r.eq("타격") & hit).to_numpy()


def popup(df):
    """df(pitch_result · pa_result 열)의 공마다 '빗맞은 타구'인가."""
    if "pa_result" not in df.columns:                  # 타석 결과가 없는 표 — 못 가려 헛스윙+ = 헛스윙(알림)
        warnings.warn("pa_result 열이 없어 빗맞은 타구를 0 으로 둡니다(헛스윙+ = 헛스윙)")
        return np.zeros(len(df), bool)
    return is_popup(df["pitch_result"].values, df["pa_result"].values)


def whiff_plus(df, whiff=None):
    """공마다 헛스윙+ (헛스윙 또는 빗맞은 타구). whiff = 이미 있는 헛스윙 배열(없으면 pitch_result == '헛스윙')."""
    w = (df["pitch_result"].astype(str).eq("헛스윙").to_numpy() if whiff is None else np.asarray(whiff).astype(bool))
    return w | popup(df)

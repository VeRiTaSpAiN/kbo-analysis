"""
타구 분류 — 문자중계 타석 결과 문장 → 타구 종류 · 방향(야수)
================================================================
12번 노트북(수비 위치 분석)이 씁니다. 수집 기록은 건드리지 않고, 분석용 분류만 만듭니다.

사용자 결정(2026-11-20)
- 타구 종류: 땅볼 / 라인드라이브 / 뜬공. 안타는 문장에 종류가 없어서 따로 '안타' 로 둠
  (단, 내야안타는 땅볼로 봄).
- 방향: 아웃 문장이 처리한 야수만 알려 주므로 야수별 갈래가 최대
  · 내야 5갈래: 3루수 · 유격수 · 2루수 · 1루수 · 투수(포수 포함)
  · 외야 3갈래: 좌익수 · 중견수 · 우익수 — '좌중간' · '우중간' 안타는 양쪽에 반씩
- 'X 맞고 …' 타구는 처음 맞은 야수 쪽.
- 뺌: 홈런 · 번트 · 내야 뜬공(내야 플라이 · 인필드플라이 · 내야 파울플라이) · 외야 파울플라이 ·
  파울 희생플라이 · 삼진 · 낫아웃 · 볼넷 · 고의4구 · 사구 · 타격방해.
- 넣음: 실책 출루 · 땅볼로 출루 · 야수선택(모두 그 야수 쪽 타구).
"""

import re

INF = ["투수", "포수", "1루수", "2루수", "3루수", "유격수"]
OF = ["좌익수", "중견수", "우익수"]
FIELDERS = INF + OF

# 갈래 이름(그림 · 표에 쓰는 순서) — 투수 · 포수는 한 갈래
DIRS = ["3루수", "유격수", "2루수", "1루수", "투수", "좌익수", "중견수", "우익수"]
DIR_OF = {"투수": "투수", "포수": "투수", "1루수": "1루수", "2루수": "2루수",
          "3루수": "3루수", "유격수": "유격수",
          "좌익수": "좌익수", "중견수": "중견수", "우익수": "우익수"}

TYPES = ["땅볼", "라인드라이브", "뜬공", "안타"]

_EXCLUDE = ["삼진", "낫 아웃", "낫아웃", "볼넷", "고의4구", "몸에 맞는", "타격방해",
            "번트", "홈런", "타구맞음"]

_FIELDER_RE = re.compile(r"(투수|포수|1루수|2루수|3루수|유격수|좌익수|중견수|우익수|좌중간|우중간|좌전|중전|우전)")
_SPOT = {"좌전": "좌익수", "중전": "중견수", "우전": "우익수"}


def strip_name(text):
    """'김호령 : 좌익수 앞 1루타' → '좌익수 앞 1루타'."""
    if not isinstance(text, str):
        return ""
    return text.split(" : ", 1)[1].strip() if " : " in text else text.strip()


def _first_spot(s):
    """문장 맨 앞(괄호 앞)에서 처음 나오는 야수 · 방향 낱말."""
    head = s.split("(", 1)[0]
    m = _FIELDER_RE.search(head)
    return m.group(1) if m else None


def _paren_first_fielder(s):
    """'(유격수->1루수 포구 실책)' 처럼 괄호 안에서 처음 나오는 야수."""
    if "(" not in s:
        return None
    m = _FIELDER_RE.search(s.split("(", 1)[1])
    return m.group(1) if m else None


def _dir_weights(spot):
    if spot == "좌중간":
        return {"좌익수": 0.5, "중견수": 0.5}
    if spot == "우중간":
        return {"중견수": 0.5, "우익수": 0.5}
    if spot in _SPOT:
        spot = _SPOT[spot]
    if spot in DIR_OF:
        return {DIR_OF[spot]: 1.0}
    return None


def classify(pa_result):
    """타석 결과 문장 하나를 분류합니다.

    돌려주는 값: (타구 종류, {갈래: 무게}, 이유)
      - 분석에 넣는 타구면 종류는 TYPES 중 하나, 이유는 None
      - 빼는 타석이면 (None, None, 이유)
    """
    s = strip_name(pa_result)
    if not s:
        return None, None, "빈 문장"
    for w in _EXCLUDE:
        if w in s:
            return None, None, w
    if "파울" in s:                      # 파울플라이 · 파울 희생플라이 — 모두 뺌
        return None, None, "파울"
    if "인필드플라이" in s:
        return None, None, "인필드플라이"

    spot = _first_spot(s)

    # 실책 출루 중 '투수 실책으로 출루 (1루수->투수 포구 실책)' 처럼
    # 앞 낱말이 실책한 야수이고 괄호 첫 야수가 타구를 처음 잡은 야수인 경우
    if "실책으로 출루" in s and not any(w in s for w in ["땅볼", "플라이", "라인드라이브"]):
        p = _paren_first_fielder(s)
        if p:
            spot = p
        typ = "땅볼"
    elif "라인드라이브" in s:
        typ = "라인드라이브"
    elif "플라이" in s:                   # 플라이 아웃 · 희생플라이 · 플라이 실책
        typ = "뜬공"
    elif any(w in s for w in ["땅볼", "병살타", "삼중살", "야수선택", "내야안타"]):
        typ = "땅볼"
    elif re.search(r"[123]루타", s):
        typ = "안타"
    else:
        return None, None, "모르는 문장"

    if spot is None:
        return None, None, "야수 없음"
    w = _dir_weights(spot)
    if w is None:
        return None, None, "야수 없음"

    # 내야 뜬공(내야수가 잡은 플라이 · 플라이 실책)은 뺌 — 라인드라이브는 남김
    if typ == "뜬공" and all(k in ("투수", "1루수", "2루수", "3루수", "유격수") for k in w):
        return None, None, "내야 뜬공"
    return typ, w, None

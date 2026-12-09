"""
KBO 공격 기록

투구 단위 CSV(kbo_all_regular.csv)에서 타석 테이블을 만들고
누적 타격 기록 · 상황별 성적 · 타순별 생산성 · 주루 지표를 냅니다.

pa_result 표기(2024~2026 전수 조사 기준):
    "타자명 : 결과 (부연)"
    홈런은 부연이 "(홈런거리:125M)" 이라 콜론이 2개 → 첫 콜론으로만 분리

사용:
    import pandas as pd, kbo_offense as O
    d = pd.read_csv("kbo_all_regular.csv", low_memory=False)
    O.run_all(d, base_dir=".")
"""

import os
import re
import numpy as np
import pandas as pd

SEP = " | "

# wOBA 가중치. KBO 리그 환경에 맞춘 근사값이며 시즌마다 달라집니다.
# 정확한 값이 필요하면 선형 가중치를 직접 추정해 넘기세요.
WOBA_W = {"BB": 0.69, "HBP": 0.72, "1B": 0.89, "2B": 1.27, "3B": 1.62, "HR": 2.10}


# ============================================================ 타석 결과 분류
def _split_pa(text):
    """'타자명 : 결과 (부연)' → (타자명, 결과, 부연). 첫 콜론만 사용."""
    if not isinstance(text, str) or ":" not in text:
        return None, "", ""
    name, rest = text.split(":", 1)
    rest = rest.strip()
    m = re.search(r"\((.*)\)\s*$", rest)
    paren = m.group(1) if m else ""
    core = rest[:m.start()].strip() if m else rest
    return name.strip(), core, paren


def classify(core, paren=""):
    """결과 문자열 → 타격 결과 코드. 순서가 중요합니다.

    paren: 괄호 안 부연('유격수 실책' 등). 반드시 함께 넘기세요.
        '유격수 앞 땅볼로 출루 (유격수 실책)' 처럼 실책 표기가 괄호 안에만
        있는 경우가 약 1,600건 있습니다. core 만 보면 야수선택(FC)으로
        잘못 분류됩니다.
    """
    t = core
    # 타구맞음 — 누가 맞았는지에 따라 정반대입니다.
    #   주자가 맞음 -> 주자 아웃, 타자는 안타     (규칙 5.09⒝⑺)
    #   타자가 맞음 -> 타자 아웃, 주자는 원위치   (규칙 5.09⒜⑺)
    # 원본은 `타구맞음 아웃` 한 표기로 뭉쳐 있고, `_1_fixes.REWRITE_RESULT` 가
    # 타자 쪽을 `타자 타구맞음` 으로 고쳐 넣습니다 (3시즌 8건 중 5건).
    if "타구맞음" in t:
        return "OUT" if "타자" in t else "1B"
    if "홈런" in t:
        return "HR"
    # 삼진·낫아웃을 실책/야수선택보다 먼저 (낫아웃 실책 출루 때문에)
    # 쓰리번트는 규칙 5.09⒜⑷ 상 삼진입니다 — 원문에 '삼진' 글자가 없어
    # (예: '포수 쓰리번트 아웃') 이 조건 없이는 번트 아웃으로 새어나갑니다.
    # 번트 시도라는 사실은 result_core 의 '번트' 글자로 따로 남습니다.
    if "삼진" in t or "낫 아웃" in t or "낫아웃" in t or "쓰리번트" in t:
        return "SO"
    if "3루타" in t:
        return "3B"
    if "2루타" in t:
        return "2B"
    if "1루타" in t or "내야안타" in t or "번트안타" in t:
        return "1B"
    if "볼넷" in t or "고의4구" in t:
        return "BB"
    if "몸에 맞는" in t:
        return "HBP"
    if "타격방해" in t:
        return "CI"
    # 번트 타석은 실책·야수선택 판정보다 먼저 봅니다 (규칙 9.08).
    # 순서를 뒤에 두면 '희생번트 실책으로 출루' 가 ROE 로 새어나가
    # _1_outcomes 와 희생번트 집계가 달라집니다.
    if "희생번트" in t:
        # '희생번트 야수선택으로 출루' — 야수가 선행주자를 잡으려다 실패한 전원
        # 세이프가 3시즌 37건 중 36건이라 규칙 9.08⒝ 의 희생번트(SH)가 기본입니다
        # (C2, 공식 기록과 일치). 주자가 첫 베이스에서 아웃된 9.08⒞ 의
        # 타수(FC)는 주자 이동이 필요해 pa_table 이 sh_fc_is_ab 로 뒤집습니다.
        # 9.08⒜ 타자 본인이 실책으로 살았으면 희생번트.
        return "SH"

    # 희생플라이도 실책·야수선택 판정보다 먼저 봅니다 (규칙 9.08⒟).
    # 9.08⒟ — "비거리가 충분한 플라이를 쳐서 야수가 포구했거나, **포구했다면
    # 득점할 수 있었을 상황에서 야수가 잡지 못했을 때**, 주자가 득점하면
    # 희생플라이를 기록한다." 즉 실책으로 타자가 살아나가도 희생플라이이고
    # 타수에서 빠집니다. 순서를 뒤에 두면 '희생플라이 실책으로 출루' 가
    # ROE 로 새어나가 타수가 하나 더 잡힙니다(3시즌 1건, 2024-08-25 김성욱).
    if "희생플라이" in t:
        return "SF"

    # 실책 판정은 괄호 안까지 봅니다. '땅볼로 출루 (유격수 실책)' 이 대표적.
    if "실책으로 출루" in t or ("출루" in t and "실책" in paren):
        return "ROE"
    if "야수선택으로 출루" in t or "땅볼로 출루" in t:
        return "FC"
    if "삼중살" in t:
        return "TP"
    if "병살" in t:
        # 'N루수 병살타로 출루' 23건: 주자 이동을 보면 전부 주자 2명이 포스·태그
        # 아웃(3루수 3루 포스 → 2루 포스 등)이고 타자만 1루에 산 **포스 더블
        # 플레이**입니다. 규칙 9.02⒜⒄ 의 병살타(C4) — '출루' 글자가 있어도 야수선택이 아닙니다.
        return "GIDP"
    if "희생번트" in t:
        return "SH"
    # 희생플라이는 위(실책 판정 앞)에서 이미 걸렀습니다.
    return "OUT"


from _1_outcomes import (is_gidp as _is_gidp_rule, is_iphr as _is_iphr,
                         sh_fc_is_ab as _sh_fc_is_ab)
import _1_rule915 as _r915
import _1_team as _tm           # 12-02 — 타석표에 옛 구단 이름(키움)이 남아 있으면 멈춤
import _1_namecheck as _nc         # 11-25 — 선수 표의 이름 라벨(동명이인만 코드 뒷자리 — 투수 표와 같은 함수)
import _4_adjusted as _adj        # 11-22 — 율 반올림은 `_4_adjusted.kbo_rate` 하나로(9.21[주] · 분수 그대로)

HIT = {"1B", "2B", "3B", "HR"}
# 타수에서 빼는 결과
NOT_AB = {"BB", "HBP", "SH", "SF", "CI"}
# 타자가 살아나간 결과
REACHED = HIT | {"BB", "HBP", "ROE", "FC", "CI"}
TB = {"1B": 1, "2B": 2, "3B": 3, "HR": 4}


# ------------------------------------------------------------ 주자 이동 파싱
_RUNNER = re.compile(r"^(?P<base>[1-3]루주자|타자주자)\s+(?P<name>.+?)\s*:\s*(?P<act>.+)$")


def _parse_moves(cell):
    """'1루주자 홍창기 : 2루까지 진루' 들 → [(base, name, act), ...]"""
    if not isinstance(cell, str) or not cell.strip():
        return []
    out = []
    for part in cell.split(SEP):
        m = _RUNNER.match(part.strip())
        if not m:
            continue
        act = re.sub(r"\(.*?\)", "", m.group("act")).strip()
        out.append((m.group("base"), m.group("name"), act))
    return out


# 타자의 공로가 아닌 진루·득점 (규칙 9.04). 타점에서 제외합니다.
#   (11-08 사용자 "파싱할 때는 실제 기록과 같아야") 3시즌 공식 기록판 대조로 넣음:
#   '다른주자수비하는 사이 홈인' — 공식 타점 없음 14건 중 14건(9.04⒞ 야수선택에 의한 득점)
#   '주루방해로 홈인'           — 공식 타점 없음 3건 중 3건
#   '주자의 재치로 홈인'        — 공식 타점 없음 28건 중 28건(주자가 스스로 더 간 득점 — 거의 다 앞서 실책으로 진루한 주자)
NON_RBI = ("폭투", "포일", "보크", "도루", "실책", "다른주자수비", "주루방해", "재치")

# KBO 기록 정정 현황에서 타점이 바뀐 타석 — {(game_id, 정정 뒤 타석 결과 글): 타점}
#   2026-09-16 KT@한화 7회초 오윤석: 안타 → 실책 출루(KBO 09/23 정정 '타점 1→0') — 주자 글은 그냥 '홈인' 이라 위 규칙으론 타점이 됨.
#   (2026-07-29 심우준 '타점 1→0' 은 주자 글이 '실책으로 홈인' 이라 규칙대로 0.)
RBI_FIX = {("20260916KTHH02026", "오윤석 : 2루수 맞고 유격수 포구 실책으로 출루"): 0}
# 11-09 — 기록판(네이버 박스스코어) 타점이 규칙 · 글과 다른데 정정 현황에 없던 7건(신윤후 2024-05-23 · 김휘집 2024-07-18 ·
#   데이비슨 2025-05-10 · 최형우 2025-05-18 · 최지훈 2026-05-14 · 손아섭 2026-07-05 · 박동원 2026-09-26)을 한때 기록판 값으로
#   넣었다가 뺌 — KBO 게임센터(공식)로 대조하니 7건 모두 규칙 값(고치기 전 우리 값)이 맞고 기록판이 틀림(사용자 11-09 "다 고쳐야지").
#   같이 본 데이비슨 2024-09-04 · 박해민 2025-07-09 · 양의지 2025-09-12 · 김형준 2026-08-20 · 심우준 2026-07-29 도 KBO = 우리 값.               # 1사 1 · 2루 2루타 · 오태곤 '실책으로 홈인' 포함


def _parse_moves_raw(cell):
    """_parse_moves 와 같지만 괄호를 지우지 않습니다.

    타점 판정에는 '폭투로 홈인' 같은 부연이 필요한데, _parse_moves 는
    괄호를 지워버려 그 정보를 잃습니다. 기존 소비자는 그대로 두고
    타점 계산만 이 함수를 씁니다.
    """
    if not isinstance(cell, str) or not cell.strip():
        return []
    out = []
    for part in cell.split(SEP):
        m = _RUNNER.match(part.strip())
        if not m:
            continue
        out.append((m.group("base"), m.group("name"), m.group("act").strip()))
    return out


def _both_raw(mv, ev):
    return _parse_moves_raw(mv) + _parse_moves_raw(ev)


def _both(moves_cell, events_cell):
    """한 타석의 주자 이동은 runner_moves 또는 runner_events 한쪽에만 기록됩니다.

    두 컬럼은 타석 단위로 상호 배타적이므로(전수 확인) 합쳐서 읽어야
    진루를 빠짐없이 셀 수 있습니다.
    """
    return _parse_moves(moves_cell) + _parse_moves(events_cell)


def _n_home(mv, ev):
    """실제 득점 (원인 불문)."""
    return sum(1 for _, _, a in _both(mv, ev) if "홈인" in a)


def _kbo_round(x, d=3):
    """기록 규칙 9.21[주] 의 율 반올림 — `_4_adjusted.kbo_rate` 그대로(11-22 — 한 함수로). x 는 Fraction(정확) 또는 float."""
    return float(_adj.kbo_rate(x, d)) if isinstance(x, _adj.Fraction) else float(_adj.kbo_rate(pd.Series([x]), d).iloc[0])


def _n_home_rbi(mv, ev):
    """타점이 인정되는 득점만 셉니다 — 규칙 9.04.

    타점은 '타자가 안타·희생번트·희생플라이·내야아웃·야수선택으로 주자를
    득점시키거나, 만루에서 4사구·방해·주루방해로 타자가 주자가 됨에 따라'
    생깁니다. 폭투·포일·보크·도루·실책으로 들어온 득점은 타자 공로가
    아니므로 타점이 아닙니다.

    가장 흔한 오분류가 '삼진인데 그 사이 폭투로 3루주자 홈인' 입니다 — 타점이 아닙니다.

    9.04(a)(2) — 실책 출루 타석이라도 주자의 홈인 글이 그냥 '홈인'(실책 · 폭투 등 부연 없음)이면
       실책이 없었어도 득점했다고 본 것이라 타점입니다. 3시즌 공식 기록판 대조 44건 중 44건 타점(11-08).
       '실책으로 홈인' 은 실책 덕의 득점이라 타점 아님(NON_RBI '실책').
    """
    n = 0
    for _, _, a in _both_raw(mv, ev):
        if "홈인" not in a:
            continue
        if any(k in a for k in NON_RBI):
            continue
        n += 1
    return n


def _batter_scored(mv, ev):
    return any(b == "타자주자" and "홈인" in a for b, _, a in _both(mv, ev))


# ================================================================ 타석 테이블
# 타석 '시작' 상태로 써야 하는 컬럼. 첫 투구 행에서 가져옵니다.
STATE_COLS = ("outs", "on_1b", "on_2b", "on_3b", "away_score", "home_score")


def pa_table(d, verbose=True):
    """타석 결과가 붙은 행만 뽑아 타석 단위 테이블 생성."""
    need = ["pa_result", "batter_name", "pitcher_name", "bat_team", "field_team",
            "inning", "outs", "on_1b", "on_2b", "on_3b", "balls", "strikes",
            "bat_order", "season", "game_id", "runner_moves", "runner_events",
            "pitch_no_in_pa", "away_score", "home_score", "pa_no"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise KeyError(f"컬럼 없음: {miss}")
    for c in ("bat_team", "field_team"):                  # 12-02 — 구단 이름이 바뀐 뒤(키움 → 히어로즈) 옛 타석표를 읽으면 그 팀만 조용히 0건이 됨 → 멈춤
        _tm.must_clean(d[c], f"타석표 {c}")

    # 규칙 9.15(b) — 2스트라이크 후 들어온 대타의 삼진은 앞 타자 기록입니다.
    # 원본이 교체 시점에 블록을 쪼개므로 그냥 두면 대타에게 붙습니다(3시즌 7건).
    d = _r915.apply(d)

    # ⚠️ 상태 컬럼은 **타석 첫 투구** 값을 써야 합니다.
    #
    # 원본은 투구마다 그 시점 상태를 싣습니다. 결과가 달린 행은 마지막 투구
    # 행이므로, **타석 도중에 주자가 움직이면 끝 상태가 들어옵니다.**
    #   [실례] 2024-03-26 한화@SSG 5회초 문현빈 타석
    #       1~5구  on_1b=5(안치홍)             ← 타석 시작 = 1루
    #       도루 -> 2루, 포수 송구 실책 -> 3루
    #       6구    on_1b=0 on_3b=5  볼넷        ← 마지막 투구 = 3루
    #   그냥 두면 이 타석이 '3루 주자 상태에서 시작' 으로 집계됩니다.
    #
    # 3시즌 173,834타석 실측: 주자상태 변화 5,205(2.99%) · 아웃 607(0.35%)
    # · 점수 391(0.22%). 기대득점(RE24)·상태가치·득점권 집계는 전부 '타석
    # 시작 상태' 기준이므로 첫 투구 값이 맞습니다.
    # 볼카운트(balls/strikes)는 타석이 끝난 카운트라 마지막 행 값을 씁니다.
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    _st = (d.groupby(["game_id", "pa_no"], sort=False)[list(STATE_COLS)].first())

    pa = d[d.pa_result.fillna("") != ""].copy()
    _ix = pd.MultiIndex.from_arrays([pa.game_id, pa.pa_no])
    _end = pa[list(STATE_COLS)].to_numpy(copy=True)
    for _c in STATE_COLS:
        pa[_c] = _st[_c].reindex(_ix).to_numpy()
    # 타석 도중에 상태가 움직였는지 — 필요한 분석이 골라 쓸 수 있게 남깁니다.
    pa["타석중상태변화"] = (_end != pa[list(STATE_COLS)].to_numpy()).any(axis=1)
    parsed = pa.pa_result.map(_split_pa)
    pa["result_name"] = [p[0] for p in parsed]
    pa["result_core"] = [p[1] for p in parsed]
    pa["result_paren"] = [p[2] for p in parsed]
    pa["evt"] = [classify(c, p) for c, p in
                 zip(pa.result_core, pa.result_paren)]
    # C2: '희생번트 야수선택으로 출루' 는 기본 SH(9.08⒝). 번트로 진루하던
    # 주자가 첫 베이스에서 아웃된 경우(9.08⒞)만 타수(FC) — 주자 이동으로 판정.
    _shfc = pa.result_core.str.contains("희생번트 야수선택", regex=False)
    if _shfc.any():
        _ab = _shfc & np.array([_sh_fc_is_ab(a, b) for a, b in
                                zip(pa.runner_moves.fillna(""),
                                    pa.runner_events.fillna(""))], dtype=bool)
        pa.loc[_ab, "evt"] = "FC"
    # 낫아웃 출루: evt 는 삼진("SO") 그대로 두고 따로 표시합니다.
    # evt 값을 바꾸면 NOT_AB / REACHED 와 뒤 집계가 전부 흔들립니다.
    # '스트라이크 낫아웃 폭투'(67) · '낫아웃 포일'(25) 에는 '출루' 라는
    # 글자가 없습니다. '출루' 만 보면 92건을 놓칩니다.
    pa["d3k_reached"] = (pa.evt == "SO") & pa.result_core.str.contains(
        "출루|폭투|포일", na=False, regex=True)

    # 규칙 기준 병살 판정(_1_outcomes.is_gidp). evt 와 별도로 들고 갑니다 —
    # evt 를 바꾸면 NOT_AB / REACHED 가 같이 흔들리기 때문입니다.
    pa["gidp_rule"] = pa.result_core.map(_is_gidp_rule)

    pa["season"] = pa.season.astype(str).str.replace(r"\.0$", "", regex=True)
    pa["bat_order"] = pd.to_numeric(pa.bat_order, errors="coerce")

    pa["is_hit"] = pa.evt.isin(HIT).astype(int)
    pa["is_ab"] = (~pa.evt.isin(NOT_AB)).astype(int)
    pa["reached"] = pa.evt.isin(REACHED).astype(int)
    pa["tb"] = pa.evt.map(TB).fillna(0).astype(int)
    # 4루타 = 그라운드 홈런(인사이드 파크) — 기록(공식)은 홈런에 포함되고 따로도 셉니다.
    # 엔진 확률벡터에서는 홈런(HR)과 다른 결과 4B 로 둡니다(진루는 같음, 10-12). 3시즌 12건.
    # 판정은 `_1_outcomes.is_iphr` 하나만 씁니다 — 여기서 따로 "그라운드" 를 찾으면
    # 표현이 하나 늘 때 조용히 어긋납니다.
    pa["4루타"] = (pa.evt.eq("HR")
                    & pa.result_core.map(_is_iphr)).astype(int)

    # 득점권 · 주자 상태
    # on_1b/on_2b/on_3b 는 0/1 이 아니라 그 루에 있는 "주자의 타순 번호". 0 = 빈 루
    for b in ("on_1b", "on_2b", "on_3b"):
        pa[b] = pd.to_numeric(pa[b], errors="coerce").fillna(0).astype(int)
        pa[b + "_occ"] = (pa[b] > 0).astype(int)
    pa["risp"] = ((pa.on_2b_occ + pa.on_3b_occ) > 0).astype(int)
    pa["n_runners"] = pa.on_1b_occ + pa.on_2b_occ + pa.on_3b_occ
    pa["base_state"] = (pa.on_1b_occ.astype(str) + pa.on_2b_occ.astype(str)
                        + pa.on_3b_occ.astype(str)).map(
        {"000": "주자없음", "100": "1루", "010": "2루", "001": "3루",
         "110": "1·2루", "101": "1·3루", "011": "2·3루", "111": "만루"})
    pa["outs"] = pd.to_numeric(pa.outs, errors="coerce")
    pa["count_str"] = (pd.to_numeric(pa.balls, errors="coerce").astype("Int64").astype(str)
                       + "-" +
                       pd.to_numeric(pa.strikes, errors="coerce").astype("Int64").astype(str))

    # 득점 · 타점
    n_home = [_n_home(m, e) for m, e in zip(pa.runner_moves, pa.runner_events)]
    n_home = pd.Series(n_home, index=pa.index)
    bat_home = pd.Series([_batter_scored(m, e) for m, e in
                          zip(pa.runner_moves, pa.runner_events)], index=pa.index)
    # 홈런인데 타자주자 홈인이 기록 안 된 경우 보정
    pa["runs_scored_on_pa"] = n_home + ((pa.evt == "HR") & ~bat_home).astype(int)
    # 타점은 실제 득점과 다릅니다 (규칙 9.04).
    #   · 폭투·포일·보크·도루·실책으로 들어온 득점은 제외 (_n_home_rbi)
    #   · 병살타·삼중살타로 들어온 득점은 제외 (9.04(b)(1))
    #   · 실책 출루 타석은 그냥 '홈인' 만 타점 (9.04(a)(2), 11-08 — 예전엔 실책 출루 전부 0)
    rbi_home = pd.Series([_n_home_rbi(m, e) for m, e in
                          zip(pa.runner_moves, pa.runner_events)], index=pa.index)
    rbi_home = rbi_home + ((pa.evt == "HR") & ~bat_home).astype(int)
    pa["rbi"] = np.where(pa.evt.isin({"GIDP", "TP"}), 0, rbi_home)
    # 11-14 사용자 — 병살을 끝내려던 송구가 실책이 되어 타자가 산 타석('병살 실책으로 출루')은 그 사이 주자가 그냥 '홈인' 이어도 타점 없음
    #   (기록 규칙 타점 3항 · 9.04⒝ — 5시즌 13타석 중 걸리는 것은 허경민 2022-05-21 한 건, KBO 리뷰 타점 0)
    pa.loc[pa.pa_result.astype(str).str.contains("병살 실책으로 출루", regex=False), "rbi"] = 0
    # KBO 기록 정정 현황으로 타점이 바뀐 타석(글로는 못 가름 — `_1_fixes` REWRITE_RESULT 주석의 '타점 a→b', 11-08)
    for (gid, res), v in RBI_FIX.items():
        pa.loc[(pa.game_id == gid) & (pa.pa_result.astype(str).str.strip() == res), "rbi"] = v

    if verbose:
        print(f"타석 {len(pa):,}  경기 {pa.game_id.nunique():,}")
        print(pa.evt.value_counts().to_string())
        unk = pa[pa.evt == "OUT"].result_core.value_counts()
        print(f"\nOUT 로 분류된 표현 {len(unk)}종 (상위 10)")
        print(unk.head(10).to_string())
    return pa


# ==================================================== 0-2. 타석 밖에서 난 득점
def nonpa_runs(d, verbose=True):
    """타석으로 세지 않는 득점만 뽑습니다.

    왜 필요한가
    -----------
    pa_table 은 `pa_result` 가 있는 행만 남깁니다. 그런데 **타석이 완결되기
    전에 이닝이나 경기가 끝나면** 그 블록에는 타석 결과가 없고 진루·득점만
    실립니다. 그 득점이 통째로 사라집니다. 3시즌 실측 10건입니다.

      · 끝내기 폭투 (4건) — 폭투로 3루주자가 들어와 경기가 끝남.
        타자는 타석을 마치지 못했습니다.
      · 이중도루 실패 시 득점 (6건) — 3루주자가 홈을 밟는 사이 후속주자가
        태그아웃되어 스리아웃. 규칙 5.08⒝ 가 득점을 무효로 하는 것은
        ①타자주자가 1루 도달 전 아웃 ②포스아웃 ③선행주자 아웃 뿐이고,
        후속주자의 태그아웃은 여기 해당하지 않으므로 **득점은 인정**됩니다.
        실측으로도 6건 모두 스코어보드가 +1 했습니다.

    이 행들은 **타석이 아닙니다.** 타석표에 넣으면 결과가 빈 타석이 생겨
    타율·출루율의 분모가 오염되므로, 득점만 따로 셉니다.

    반환: game_id · season · inning · half · bat_team · runs · text
    """
    need = ["game_id", "season", "inning", "half", "bat_team",
            "pa_result", "runner_moves", "runner_events"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise KeyError(f"컬럼 없음: {miss}")

    x = d[d.pa_result.fillna("") == ""].copy()
    for c in ("runner_moves", "runner_events"):
        x[c] = x[c].fillna("")
    x["runs"] = [_n_home(m, e) for m, e in zip(x.runner_moves, x.runner_events)]
    x = x[x.runs > 0]
    if not len(x):
        if verbose:
            print("타석 밖 득점 없음")
        return x.assign(text="")

    x["text"] = (x.runner_moves + " | " + x.runner_events).str.strip(" |")
    out = x[["game_id", "season", "inning", "half", "bat_team", "runs", "text"]]
    if verbose:
        print(f"타석 밖 득점 {int(out.runs.sum()):,}점 / {len(out):,}건 "
              f"/ {out.game_id.nunique():,}경기")
    return out.reset_index(drop=True)


def total_runs(d, pa=None, verbose=True):
    """타석 득점 + 타석 밖 득점. 스코어보드 합계와 맞아야 합니다."""
    pa = pa_table(d, verbose=False) if pa is None else pa
    a = float(pa.runs_scored_on_pa.sum())
    b = float(nonpa_runs(d, verbose=False).runs.sum() or 0)
    if verbose:
        print(f"타석 득점 {a:,.0f} + 타석 밖 {b:,.0f} = {a + b:,.0f}")
    return a + b


# ============================================================ 1. 누적 타격 기록
def _agg_batting(g):
    c = g.evt.value_counts()
    pa_n = len(g)
    ab = int(g.is_ab.sum())
    h = int(g.is_hit.sum())
    bb, hbp = int(c.get("BB", 0)), int(c.get("HBP", 0))
    sf, sh = int(c.get("SF", 0)), int(c.get("SH", 0))
    d2, d3, hr = int(c.get("2B", 0)), int(c.get("3B", 0)), int(c.get("HR", 0))
    b1 = h - d2 - d3 - hr
    tb = int(g.tb.sum())
    so = int(c.get("SO", 0))
    # 규칙 9.02⒜⒄[주2]: 병살 송구를 야수가 놓쳐 타자가 살아나가도 병살타입니다.
    # classify 는 그 타석을 ROE 로 분류합니다(타자가 실책으로 출루한 건 맞습니다).
    # 그래서 evt 만 세면 _1_outcomes.is_gidp 보다 병살이 적게 나옵니다
    # — 3시즌 실측 5건('1루수 병살 실책으로 출루' 등). 두 모듈이 같은 숫자를
    # 내도록 규칙 판정(gidp_rule)을 더합니다.
    gidp = int(c.get("GIDP", 0)) + int(c.get("TP", 0))
    if "gidp_rule" in g.columns:
        gidp += int((g.gidp_rule & ~g.evt.isin(["GIDP", "TP"])).sum())

    obp_den = ab + bb + hbp + sf
    woba_num = (WOBA_W["BB"] * bb + WOBA_W["HBP"] * hbp + WOBA_W["1B"] * b1
                + WOBA_W["2B"] * d2 + WOBA_W["3B"] * d3 + WOBA_W["HR"] * hr)

    # 4루타(그라운드 홈런)는 홈런(공식)에 포함되어 있고, 따로도 셉니다.
    iphr = int(g["4루타"].sum()) if "4루타" in g.columns else 0

    return pd.Series({
        "PA": pa_n, "타수": ab, "안타": h, "1루타": b1, "2루타": d2, "3루타": d3,
        "홈런": hr, "4루타": iphr, "루타": tb, "타점": int(g.rbi.sum()),
        "볼넷": bb, "사구": hbp, "삼진": so, "희타": sh, "희비": sf, "병살": gidp,
        # 11-14 — 타율 · 출루율 · 장타율은 기록 규칙대로(9.21[주]: 넷째 자리에서 반올림, 5 는 올림 — `_kbo_round`).
        # 11-22 사용자 결정 '(가)' — 개수로 만든 분수 그대로, OPS · ISO 는 반올림 전 값으로 더하고 뺀 뒤 한 번만 반올림.
        # KBO 기록실은 OPS · 피OPS 를 각각 반올림 후 합으로 표시해 0.001 다를 수 있음 — 반올림 방식 차이일 뿐 기록은 같음(사용자 결정 2026-11-22)
        "타율": _kbo_round(_adj.Fraction(int(h), int(ab))) if ab else np.nan,
        "출루율": _kbo_round(_adj.Fraction(int(h + bb + hbp), int(obp_den))) if obp_den else np.nan,
        "장타율": _kbo_round(_adj.Fraction(int(tb), int(ab))) if ab else np.nan,
        "OPS": _kbo_round(_adj.Fraction(int(h + bb + hbp), int(obp_den)) + _adj.Fraction(int(tb), int(ab))) if ab and obp_den else np.nan,
        "ISO": _kbo_round(_adj.Fraction(int(tb - h), int(ab))) if ab else np.nan,
        "wOBA": _kbo_round(woba_num / obp_den) if obp_den else np.nan,      # 11-25 사용자 — round() → `kbo_rate`(5 는 올림). 무게가 소수라 분수가 아닌 소수 경로
        "BB%": _kbo_round(_adj.Fraction(int(100 * bb), int(pa_n)), 2) if pa_n else np.nan,
        "K%": _kbo_round(_adj.Fraction(int(100 * so), int(pa_n)), 2) if pa_n else np.nan,
    })


def _by_code(pa):
    """11-25 사용자 — 선수 표는 이름이 아니라 선수 코드로 묶음(CLAUDE.md 6절 — 같은 이름의 다른 선수가 한 줄로 합쳐지지 않게).
    반환 (batter_code 를 문자열로 바꾼 pa, {코드: 표시 이름}) — 동명이인만 이름 뒤에 코드 뒷자리(`_1_namecheck.labels`).
    코드가 빈 타석은 이름을 코드 자리에 넣음(빠뜨리지 않게). batter_code 열이 없는 자료면 (pa, None) — 예전처럼 이름으로 묶음.
    `pa_table` 은 그대로 둠(엔진 타석표가 그 함수를 씀) — 표를 만드는 함수에서만 부름."""
    if "batter_code" not in pa.columns:
        return pa, None
    code = _nc.code_str(pa.batter_code).fillna("").astype(str).to_numpy()      # 빈 코드가 결측으로 남는 pandas 판에서도 "" 로
    name = pa.batter_name.astype(str).to_numpy()
    return pa.assign(batter_code=np.where(code == "", name, code)), _nc.labels(pa, cols=("batter_code", "batter_name"))


def _put_name(t, lab):
    """코드로 묶은 표에 표시 이름 열(batter_name)을 코드 열 바로 앞에 넣음."""
    t = t.copy()
    t.insert(list(t.columns).index("batter_code"), "batter_name", [lab.get(c, c) for c in t.batter_code])
    return t


def _signed_rate(x, d=3):
    """차이 값(음수 가능)의 반올림 — 분수는 `kbo_rate` 그대로(0 에서 먼 쪽), 소수는 크기를 반올림한 뒤 부호를 붙임(소수 경로는 음수에서 내림이라)."""
    if isinstance(x, _adj.Fraction):
        return float(_adj.kbo_rate(x, d))
    if x != x:
        return np.nan
    return float(np.sign(x)) * _kbo_round(abs(float(x)), d) + 0.0      # + 0.0 — 반올림해 0 이 된 음수가 -0.0 으로 찍히지 않게


def _qual_pa(pa, t):
    """11-25 사용자 — '규정타석'(규칙 9.22(a): 팀 경기 수 × 3.1, 소수점 아래 버림) · '규정'(타석 ≥ 규정타석) 열.
    시즌 중 이적 선수는 모든 팀 합계 타석을 마지막 소속 팀의 경기 수와 견줌(`_1_qualify` 와 같은 방식) — 그 선수 모든 줄에 같은 값.
    선수는 코드(batter_code)로 가림 — 코드 열이 없는 자료만 이름으로. 표시만 — 분석 문턱(min_pa)과는 따로. pa 에 든 경기만 셈(정규시즌만 넘길 것)."""
    who = "batter_code" if "batter_code" in t.columns else "batter_name"
    games = pa[["season", "game_id", "bat_team"]].drop_duplicates().groupby(["season", "bat_team"]).size()
    last = pa.sort_values("game_id", kind="stable").groupby(["season", who]).bat_team.last()
    tot = t.groupby(["season", who]).PA.sum()
    key = list(zip(t.season, t[who]))
    need = [int(games.get((s, last.get((s, n))), 0)) * 31 // 10 for s, n in key]      # × 3.1 버림(정수 계산)
    t = t.copy()
    t["규정타석"] = need
    t["규정"] = [g > 0 and int(tot.get(k, 0)) >= g for k, g in zip(key, need)]
    return t


def batting(pa, by=("season", "batter_name", "bat_team"), min_pa=100):
    """선수별 누적 타격 기록. by 를 바꾸면 팀별·통산도 됩니다."""
    by = list(by)
    lab = None
    if by == ["season", "batter_name", "bat_team"]:
        pa, lab = _by_code(pa)                                   # 11-25 사용자 — 선수 코드로 묶음(동명이인)
    t = pa.groupby(["season", "batter_code", "bat_team"] if lab is not None else by).apply(_agg_batting, include_groups=False).reset_index()
    if lab is not None:
        t = _put_name(t, lab)
    if by == ["season", "batter_name", "bat_team"]:
        t = _qual_pa(pa, t)
    t = t[t.PA >= min_pa]
    ren = {"season": "시즌", "batter_name": "타자", "bat_team": "팀"}
    t = t.rename(columns={k: v for k, v in ren.items() if k in t.columns})
    sort_key = "wOBA" if "wOBA" in t.columns else "OPS"
    return t.sort_values(sort_key, ascending=False).reset_index(drop=True)


def team_batting(pa):
    """팀별 타격 기록."""
    return batting(pa, by=("season", "bat_team"), min_pa=0)


def league_batting(pa):
    """시즌별 리그 전체."""
    return batting(pa, by=("season",), min_pa=0)


# ============================================================ 2. 상황별 성적
def situational(pa, split, min_pa=50, by_player=False):
    """split 컬럼 기준 성적.

    split: 'risp' / 'base_state' / 'outs' / 'count_str' / 'inning' 등
    by_player=True 면 선수별로, False 면 리그 전체.
    """
    lab = None
    if by_player:
        pa, lab = _by_code(pa)                                   # 11-25 사용자 — 선수 코드로 묶음(동명이인)
    keys = ["season"] + ((["batter_code"] if lab is not None else ["batter_name"]) if by_player else []) + [split]
    t = pa.groupby(keys).apply(_agg_batting, include_groups=False).reset_index()
    if lab is not None:
        t = _put_name(t, lab)
    t = t[t.PA >= min_pa]
    return t.rename(columns={"season": "시즌", "batter_name": "타자",
                             "risp": "득점권", "base_state": "주자",
                             "outs": "아웃", "count_str": "볼카운트"}) \
            .reset_index(drop=True)


def clutch(pa, min_pa=50, min_risp=30):
    """득점권 성적과 전체 성적의 차이. 양수면 득점권에 강함."""
    pa, lab = _by_code(pa)                                       # 11-25 사용자 — 선수 코드로 묶음(동명이인)
    who = "batter_code" if lab is not None else "batter_name"
    all_t = pa.groupby(["season", who]).apply(
        _agg_batting, include_groups=False).reset_index()
    risp = pa[pa.risp == 1].groupby(["season", who]).apply(
        _agg_batting, include_groups=False).reset_index()

    m = all_t.merge(risp, on=["season", who], suffixes=("_전체", "_득점권"))
    m = m[(m["PA_전체"] >= min_pa) & (m["PA_득점권"] >= min_risp)]
    if lab is not None:
        m = _put_name(m, lab)
    out = m[["season", "batter_name"] + (["batter_code"] if lab is not None else []) + ["PA_전체", "PA_득점권",
             "타율_전체", "타율_득점권", "wOBA_전체", "wOBA_득점권", "타점_득점권"]].copy()
    # 11-25 사용자 — 차이는 반올림한 두 값이 아니라 개수로 만든 두 값을 그대로 빼고 마지막에 한 번만 반올림(CLAUDE.md 6절 11-22 '(가)')
    def _avg(r, s):
        return _adj.Fraction(int(r[f"안타_{s}"]), int(r[f"타수_{s}"])) if r[f"타수_{s}"] else None
    def _woba(r, s):
        den = r[f"타수_{s}"] + r[f"볼넷_{s}"] + r[f"사구_{s}"] + r[f"희비_{s}"]
        num = (WOBA_W["BB"] * r[f"볼넷_{s}"] + WOBA_W["HBP"] * r[f"사구_{s}"] + WOBA_W["1B"] * r[f"1루타_{s}"]
               + WOBA_W["2B"] * r[f"2루타_{s}"] + WOBA_W["3B"] * r[f"3루타_{s}"] + WOBA_W["HR"] * r[f"홈런_{s}"])
        return num / den if den else np.nan
    _rows = m.to_dict("records")
    out["타율차"] = [np.nan if (_avg(r, "득점권") is None or _avg(r, "전체") is None) else _signed_rate(_avg(r, "득점권") - _avg(r, "전체")) for r in _rows]
    out["wOBA차"] = [_signed_rate(_woba(r, "득점권") - _woba(r, "전체")) for r in _rows]
    return out.rename(columns={"season": "시즌", "batter_name": "타자"}) \
              .sort_values("wOBA차", ascending=False).reset_index(drop=True)


# ============================================================ 3. 타순별 생산성
def by_order(pa):
    """타순 위치별 리그 평균 생산성."""
    t = pa.dropna(subset=["bat_order"]).groupby(
        ["season", "bat_order"]).apply(_agg_batting, include_groups=False).reset_index()
    t["bat_order"] = t.bat_order.astype(int)
    return t.rename(columns={"season": "시즌", "bat_order": "타순"}) \
            .sort_values(["시즌", "타순"]).reset_index(drop=True)


def team_by_order(pa):
    """팀별 타순 생산성. 어느 팀 어느 자리가 구멍인지."""
    t = pa.dropna(subset=["bat_order"]).groupby(
        ["season", "bat_team", "bat_order"]).apply(
        _agg_batting, include_groups=False).reset_index()
    t["bat_order"] = t.bat_order.astype(int)
    return t.rename(columns={"season": "시즌", "bat_team": "팀", "bat_order": "타순"}) \
            .sort_values(["시즌", "팀", "타순"]).reset_index(drop=True)


# ================================================================ 4. 주루 지표
def _events_long(d):
    """runner_events(type14) 를 (선수, 행동) 단위로 펼침."""
    ev = d[d.runner_events.fillna("") != ""]
    rows = []
    for _, r in ev.iterrows():
        for base, name, act in _parse_moves(r.runner_events):
            rows.append({"season": str(r.season).replace(".0", ""),
                         "team": r.bat_team, "base": base,
                         "name": name, "act": act})
    return pd.DataFrame(rows)


def stealing(d):
    """도루 · 도루자. runner_events 에서만 집계."""
    e = _events_long(d)
    if not len(e):
        return pd.DataFrame()
    # 규칙 9.07(g): 수비 측 무관심을 틈탄 진루는 도루로 기록하지 않고
    # 무관심 진루 또는 야수선택으로 기록합니다. 공식 도루에서 빠지므로
    # SB 에 넣으면 도루 수가 공표값보다 많아집니다.
    # [주2] 3점차 이내 또는 볼카운트 3B-2S 에서의 진루는 무관심 진루가
    #       아니지만, 그 판정은 기록원이 이미 해서 라벨을 붙였다고 봅니다.
    _steal = e.act.str.contains("도루로|이중도루로|삼중도루로")
    _indiff = e.act.str.contains("무관심")
    e["SB"] = (_steal & ~_indiff).astype(int)
    e["DI"] = _indiff.astype(int)                 # 무관심 진루 (도루 아님)
    # '도루실패 기록하며 2루까지 진루'(15)·'3루까지'(4)·'1루까지'(2) 21건은
    # '도루실패아웃' 을 포함하지 않으므로 따로 셉니다.
    # '이중도루 실패시 N루까지 진루' 는 기록(공식 · 스탯티즈)상 도루도 도루자도 아님 — 규칙 9.07: 다른 주자가
    # 잡히면 진루한 주자에게 도루를 주지 않고, 도루자는 잡힌 주자의 기록(10-12 사용자 · 스탯티즈 대조).
    e["CS"] = (e.act.str.contains("도루실패아웃")
               | e.act.str.contains("도루실패 기록하며")).astype(int)
    e["PO"] = e.act.str.contains("견제사").astype(int)

    t = (e.groupby(["season", "team", "name"])[["SB", "CS", "PO", "DI"]]
           .sum().reset_index())
    t = t[(t.SB + t.CS + t.PO + t.DI) > 0]
    t["시도"] = t.SB + t.CS
    t["성공률"] = _adj.kbo_rate(_adj.kbo_frac(100 * t.SB, t.시도), 2)      # 11-25 사용자 — 개수 분수 그대로 → `kbo_rate`(시도 0 이면 NaN)
    return t.rename(columns={"season": "시즌", "team": "팀", "name": "주자",
                             "SB": "도루", "CS": "도루자", "PO": "견제사",
                             "DI": "무관심진루"}) \
            .sort_values(["시즌", "도루"], ascending=[True, False]).reset_index(drop=True)


def runner_names(pa):
    """(game_id, bat_team, 타순) → 그 시점의 선수명. 대타·대주자 교체 반영.

    on_1b 등이 담고 있는 타순 번호로 주자를 특정하기 위한 매핑.
    같은 타순의 가장 최근 타자를 그 자리의 선수로 봅니다.
    """
    src = pa.dropna(subset=["bat_order"]).sort_values(["game_id", "pa_no"]) \
            if "pa_no" in pa.columns else pa.dropna(subset=["bat_order"])
    m = {}
    for gid, team, order, name in zip(src.game_id, src.bat_team,
                                      src.bat_order.astype(int), src.batter_name):
        m[(gid, team, order)] = name
    return m


def _runner_at(nmap, gid, team, order):
    return nmap.get((gid, team, int(order)), "") if order else ""


ADV_SPECS = [
    # (타석 결과, 출발 루, 성공 조건 키워드, 라벨)
    ("1B", 1, ("3루까지", "홈인"), "단타때_1루→3루+"),
    ("1B", 2, ("홈인",), "단타때_2루→홈"),
    ("2B", 1, ("홈인",), "2루타때_1루→홈"),
]


def extra_bases(pa, min_opp=20):
    """추가 진루율.

    분모는 '해당 루에 주자가 있던 타석' 전부입니다.
    주자가 제자리에 머물면 runner_moves 에 아무 기록도 남지 않으므로,
    기록이 있는 경우만 세면 성공률이 크게 부풀려집니다.
    """
    nmap = runner_names(pa)
    rows = []
    for evt, start, kws, label in ADV_SPECS:
        sub = pa[(pa.evt == evt) & (pa[f"on_{start}b"] > 0)]
        if not len(sub):
            continue
        key = f"{start}루주자"
        for gid, team, season, order, mv, ev in zip(
                sub.game_id, sub.bat_team, sub.season,
                sub[f"on_{start}b"], sub.runner_moves, sub.runner_events):
            acts = {b: a for b, _, a in _both(mv, ev)}
            act = acts.get(key, "")
            rows.append({"season": season, "team": team, "type": label,
                         "name": _runner_at(nmap, gid, team, order),
                         "success": int(any(k in act for k in kws))})
    e = pd.DataFrame(rows)
    if not len(e):
        return pd.DataFrame(), pd.DataFrame()

    league = (e.groupby(["season", "type"])
                .agg(기회=("success", "size"), 성공=("success", "sum")).reset_index())
    league["비율"] = _adj.kbo_rate(_adj.kbo_frac(100 * league.성공, league.기회), 2)      # 11-25 — `kbo_rate`

    e = e[e.name != ""]
    player = (e.groupby(["season", "name", "team", "type"])
                .agg(기회=("success", "size"), 성공=("success", "sum")).reset_index())
    player = player[player.기회 >= min_opp]
    player["비율"] = _adj.kbo_rate(_adj.kbo_frac(100 * player.성공, player.기회), 2)

    ren = {"season": "시즌", "name": "주자", "team": "팀", "type": "상황"}
    return (league.rename(columns=ren),
            player.rename(columns=ren).sort_values(
                ["시즌", "상황", "비율"], ascending=[True, True, False]
            ).reset_index(drop=True))


# ================================================================== 일괄 실행
def run_all(d, base_dir=".", min_pa=100, season_files=True, verbose=True):
    os.makedirs(base_dir, exist_ok=True)
    if verbose:
        print("=" * 60 + "\n타석 테이블\n" + "=" * 60)
    pa = pa_table(d, verbose)
    out = {"pa": pa}

    jobs = [
        ("선수 타격", batting(pa, min_pa=min_pa), "타격_선수.csv"),
        ("팀 타격", team_batting(pa), "타격_팀.csv"),
        ("리그 타격", league_batting(pa), "타격_리그.csv"),
        ("득점권", situational(pa, "risp", by_player=False), "상황_득점권.csv"),
        ("주자상태", situational(pa, "base_state", by_player=False), "상황_주자.csv"),
        ("아웃카운트", situational(pa, "outs", by_player=False), "상황_아웃.csv"),
        ("볼카운트", situational(pa, "count_str", by_player=False), "상황_볼카운트.csv"),
        ("클러치", clutch(pa), "상황_클러치.csv"),
        ("타순별", by_order(pa), "타순_리그.csv"),
        ("팀 타순별", team_by_order(pa), "타순_팀.csv"),
        ("도루", stealing(d), "주루_도루.csv"),
    ]
    def _save(tab, fname):
        tab.to_csv(os.path.join(base_dir, fname), index=False, encoding="utf-8-sig")
        if season_files and "시즌" in tab.columns:
            stem = fname[:-4]
            for s_, g_ in tab.groupby("시즌"):
                g_.to_csv(os.path.join(base_dir, f"{stem}_{s_}.csv"),
                          index=False, encoding="utf-8-sig")

    for label, tab, fname in jobs:
        if tab is None or not len(tab):
            continue
        _save(tab, fname)
        out[label] = tab
        if verbose:
            print(f"\n{'=' * 60}\n{label}  →  {fname}  ({len(tab):,}행)\n{'=' * 60}")
            for s_, g_ in (tab.groupby("시즌") if "시즌" in tab.columns
                           else [("", tab)]):
                print(g_.head(10).to_string(index=False))

    lg_adv, pl_adv = extra_bases(pa)
    if len(lg_adv):
        _save(lg_adv, "주루_추가진루_리그.csv")
        _save(pl_adv, "주루_추가진루_선수.csv")
        out["추가진루_리그"], out["추가진루_선수"] = lg_adv, pl_adv
        if verbose:
            print(f"\n{'=' * 60}\n추가 진루율 (리그)\n{'=' * 60}")
            print(lg_adv.to_string(index=False))
    return out

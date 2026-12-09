"""
KBO 번트 분석 — 번트를 시도한 타석은, 같은 상황에서 시도하지 않은 타석과 어떻게 달랐나
======================================================================================
(`_9_counterfactual` 2부 · 3부)

무엇을 묻나
-----------
    2부  주자가 있고 2아웃 전(희생 상황)에 번트를 시도한 타석 — 그 반이닝에 점수가 났는가 · 몇 점 났는가
    3부  주자가 없거나 2아웃일 때 번트를 시도한 타석 — 그냥 쳤을 때보다 더 자주 나갔는가

**'번트를 지시하면 어떻게 되는가' 는 이 자료로 답할 수 없습니다.** 중계 기록에는 번트를 누가 정했는지(벤치 사인인지
타자 판단인지)가 없습니다. 타자가 스스로 대는 번트는 수비 위치 · 투수를 보고 유리해 보일 때 골라 대므로, 그것이 섞인
결과는 '모든 타석에 일괄 지시했을 때' 보다 좋게 나옵니다. 그래서 여기서 내는 값은 전부
**'번트를 시도한 타석은 … 였다'** 이고, 실험이 아니라 관찰 비교입니다.

번트를 시도한 타석 — 결과를 보고 고르지 않는다
----------------------------------------------
    ① 번트로 끝난 타석 — 희생번트 · 번트안타 · 번트 아웃 · 번트 뜬공 · 쓰리번트 · 번트 실책 출루 (원문에 '번트')
    ② 번트 파울 · 번트 헛스윙 공이 하나라도 있는 타석 — 그 뒤 강공으로 돌아서 다른 결과로 끝난 타석 포함

예전에는 ① 만 셌습니다. 그것은 **결과를 보고 고른 것**입니다 — 번트가 페어 지역에 들어간 타석만 남고, 번트를 실패해
스트라이크만 늘어난 뒤 삼진 · 범타로 끝난 타석이 통째로 빠집니다(3시즌 희생 상황 시도의 36 %, 주자 없을 때 시도의 60 %).
'번트를 대기로 한 선택' 의 결과를 보려면 ① + ② 전부가 번트 쪽이어야 합니다.

⚠️ 번트 자세만 잡았다가 배트를 거둔 공(볼 · 지켜본 스트라이크)은 원본에 번트로 남지 않습니다. 그런 타석은 셀 수 없습니다.
⚠️ 타석이 끝나지 않은 번트 시도(번트 파울 뒤 대타로 교체 · 번트 헛스윙 때 주자가 잡혀 이닝 종료, 3시즌 13개)는 결과가 없어 빠집니다.

안 댔다면의 예상 — 무엇과 비교하나
----------------------------------
번트를 시도하는 타석은 아무 타석이 아닙니다. 약한 타자가 대고(지시), 발 빠른 타자가 대고(스스로), 뒤 타순이 다릅니다.
그래서 같은 상황(주자 · 아웃)의 **번트를 시도하지 않은 타석**으로 식을 맞춰 '이 타자가 이 상황에서 안 댔다면' 을 예상합니다.

    결과 = 상황(주자 · 아웃)별 상수 + 시즌 + b1·타자 평소 + b2·타자 평소 출루 + b3·투수 평소 + b4·다음 타자 평소 + b5·타자 타석 수

    타자 평소      그 타자의 그 시즌 타석 결과 득점 가치(이 리그의 RE24 로 낸 값) 평균 — 번트를 시도하지 않은 타석만,
                   그 타석 자신은 빼고, 리그 평균 쪽으로 당김(세기 K_BAT 타석 — 10-12 시험으로 고름)
    타자 평소 출루  같은 방식의 출루율(안타 · 볼넷 · 사구, 세기 K_BAT_OB)
    투수 평소      그 투수의 그 시즌 값(세기 K_PIT)
    다음 타자 평소  대기 타석 타자의 값 — 남은 이닝 득점은 뒤 타순에 달려 있음(9번 뒤에는 1번이 옴)
    타자 타석 수    그 타자의 그 시즌 타석 수(로그) — 타석이 적은 타자는 '평소' 가 리그 평균 쪽으로 많이 당겨져 실제보다 좋게
                   잡힙니다(3시즌 50타석 이하 타자의 실제 값 −0.086, 당긴 값 −0.009). 번트를 지시받는 타자에 이런 타자가
                   많아, 넣지 않으면 '안 댔다면' 이 부풀려집니다

    차이 = 시도 타석의 (실제 − 예상) 평균       ← '시도한 타석이 안 댔다면보다 얼마나 달랐나'

표준오차는 **경기 단위 군집**입니다(같은 반이닝의 타석은 남은 득점을 함께 나눠 가짐). 시도 타석 쪽의 변동과
식을 추정한 오차를 둘 다 넣습니다(영향함수). '보정 전 차이' 는 타자 · 투수 · 다음 타자 항을 뺀 식(상황 + 시즌만)의 값입니다.

남는 한계: 식에 없는 것(수비 위치, 주자의 발, 점수 차 · 이닝에 따른 상대 운용)은 맞추지 못합니다.

누가 정했는지 가늠하기 — 주자 없을 때 번트를 대는 타자인가 (2부)
---------------------------------------------------------------
주자가 없을 때의 번트는 희생이 아니므로 대부분 타자 판단입니다. 그 타자가 같은 시즌 **희생 상황이 아닌 타석**에서
번트를 얼마나 자주 시도했는지로 희생 상황의 시도를 셋으로 나눕니다(경계는 시도 횟수 분포만 보고 정함 — 결과를 보고 고르지 않음).

    0번    한 번도 시도하지 않은 타자 — 스스로 번트를 대지 않는 타자라 지시 번트일 가능성이 높음
    가끔   100타석에 TEND_CUT×100 번 미만
    자주   그 이상 — 살려고 대는 번트가 섞였을 가능성이 높음(번트안타 비율이 '0번' 의 몇 배)

묶음에 따라 결론이 달라지면 '섞임에 따라 결론이 달라진다' 고 적고, 같으면 섞임이 결론을 바꾸지 못한다는 근거가 됩니다.
누가 정했는지를 가려내는 것은 아닙니다(발이 빨라 같은 지시 번트도 더 자주 사는 것일 수 있음).

시험 — 안 본 경기로 확인 (`walk_forward`)
----------------------------------------
경기 날짜마다 **그 전날까지의 자료만으로** 그날 번트를 시도한 타석의 결과를 예측하고 실제와 견줍니다(전 날짜 누적).

    기준선   상황(주자 · 아웃) 평균
    ① 평소   + 타자 · 투수 · 다음 타자의 평소(전날까지의 값) + 그 무렵의 높낮이(지난 CAL_DAYS 일) — '번트를 안 댔다면' 의 예상
    ② 번트   + 전날까지 추정한 번트 시도 효과(상황별, 전체 쪽으로 당김 — 세기 K_CELL)
    ③ 2부    + 성향 묶음(0번 · 가끔 · 자주)마다 다른 효과     3부  + 타자마다 다른 효과(개인차가 추정되는 만큼만)

두 가지로 판정합니다(문턱 2 SE 는 미리 정한 값).
    ⓐ 안 본 경기의 실제 = 시도 타석의 (실제 − ①) − 같은 달 · 같은 상황에서 번트를 안 댄 타석의 (실제 − ①)
    ⓑ ② 가 ① 보다 줄인 예측 오차(제곱오차)
둘 다 넘으면 번트 시도 효과가 안 본 경기에서도 성립, 하나만 넘으면 경계, 아니면 0 과 구분되지 않는 것입니다.
③ 이 ② 보다 잘 맞혀야 묶음별 · 타자별 값을 따로 쓸 근거가 됩니다. 한 경기로는 가를 수 없어 전 날짜를 쌓고
날짜 단위로 표준오차를 냅니다.

사용 (노트북)
    import _3_bunt as B
    built = B.build(d)                                   # 오래 걸리는 부분 — 자동 건너뛰기 대상
    out = B.run_all(built, show_season="2026", team="LG", base_dir=_paths.OUT)
"""

import math
import os

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _2_matchup as M
import _2_rule1202 as R12          # 12-04 사용자 6 — 2-0 · 3-0 · 3-1 고의4구 = 볼넷(2번 27부와 같은 `view`)
import _3_re24 as RE
import _3_walkoff as WO          # 12-05 사용자 답 ⑨ — 불확실 끝내기(`drop_pas`)
import _4_season_sim as SS         # 12-04 사용자 6 — 그 카운트의 정본(`SS.IBB_AS_BB`) — 부르기만
from _1_outcomes import is_bunt

# 평소의 수축 세기(타석) — 10-12 시험: 번트 안 댄 분석 타석(3시즌 157,395개)의 득점 가치 · 출루를 전날까지(시즌 넘겨 누적, _asof 와 같은 방식)의
# 타자 · 투수 평소로 맞혀 제곱오차가 가장 작은 값을 1 단위로 찾음. 득점 가치는 타자 193 · 투수 307(예전 미리 정한 200 · 300 과 구분 안 됨),
# 출루는 타자 262(득점 가치와 최선이 달라 따로 둠).
K_BAT = "공개본에서 뺌"            # 타자 평소(득점 가치)
K_BAT_OB = "공개본에서 뺌"         # 타자 평소 출루
K_PIT = "공개본에서 뺌"            # 투수 평소(득점 가치)
# 시험 안의 세기 — 10-12 에 2025 평가일로 골라 2026 으로 확인해 보니 고른 값(공개본에서 뺌)이 2026 에서 오히려 못 맞혀(후보끼리 차이도
# 2025 에서 1.4 SE 안 — 잡음) 미리 정한 값을 그대로 둡니다. 번트 효과 자체를 당기는 세기를 같은 시험 결과로 고르면 판정이 유리해지는 문제도 있음.
K_CELL = "공개본에서 뺌"           # 시험: 상황별 · 묶음별 번트 효과를 전체 쪽으로 당기는 세기(시도 타석) — 미리 정한 값(위 확인)
K_CAL = "공개본에서 뺌"            # 시험: 그 무렵의 높낮이(지난 CAL_DAYS 일 번트 안 댄 타석의 평균 오차)를 0 쪽으로 당기는 세기(타석) — 미리 정한 값(위 확인)
CAL_DAYS = 45          # 시험: 높낮이를 재는 기간(일) — 시즌 전체 평균으로 재면 시즌 안의 흐름(봄에 낮고 여름에 높음)을 늦게 따라감
MIN_MATCH = 30         # 시험: 같은 달 · 같은 상황의 번트 안 댄 타석이 이만큼 있어야 상황까지 맞춰 견줌(아니면 그 달 전체)
WIN_DAYS = 365         # 시험: '타자 타석 수' 를 세는 기간(지난 1년) — 시즌을 넘겨 계속 쌓으면 해마다 커져 예상이 한쪽으로 밀림
MIN_CTRL = 200         # 식을 맞추는 데 필요한 비교 타석(그 상황의 시도 없는 타석) 최소
MIN_SHOW = 30          # 표에 따로 보이는 상황의 시도 타석 최소(그 아래는 '그 밖' 으로 합침)
MIN_BAT = 10           # 타자별 표 · 개인차 추정에 넣는 시도 타석 최소
TEND_CUT = 0.02        # 성향 경계: 희생 상황이 아닌 타석 100개에 2번
THRESH = 2.0           # 판정 문턱: 차이 ÷ 표준오차 — 미리 정한 값
BUNT_PITCH = ("번트파울", "번트헛스윙")
COVS = ["타자평소", "타자출루", "투수평소", "다음타자", "타자타석"]
TEND = ["0번", "가끔", "자주"]
BASE_KR = {0: "주자없음", 1: "1루", 2: "2루", 3: "1·2루", 4: "3루", 5: "1·3루", 6: "2·3루", 7: "만루"}

KEEP = ["season", "game_date", "game_id", "pa_no", "inning", "half", "bat_team", "field_team",
        "batter_code", "batter_name", "batter_label", "pitcher_code", "rec_pitcher_code", "pitcher_name", "bat_order",
        "outs", "bases", "state", "pa_result", "evt", "is_hit", "outcome", "_last", "v",
        "잔여득점", "득점", "출루", "병살", "끊김", "번트공", "번트끝", "시도", "상황", "희생번트", "번트안타", "쓰리번트",
        "번트실책출루", "비교타석", "타자평소", "타자출루", "투수평소", "다음타자", "타자타석", "희생시도수", "성향", "성향횟수", "성향타석"]


# ══════════════════════════════════════════════════════════════ 타석 표
def _order(df):
    x = df.copy()
    x["inn"] = pd.to_numeric(x["inning"], errors="coerce")
    x["ord"] = x["half"].map({"T": 0, "B": 1})
    return x.sort_values(["game_id", "inn", "ord", "pa_no"]).reset_index(drop=True)


def rest_runs(pa):
    """타석 시작 시점부터 **그 반이닝이 끝날 때까지** 공격팀이 낸 점수(`잔여득점`)와 1점 이상 났는지(`득점`).

    점수 열은 '타석 시작 시점' 값입니다. 그래서 `다음 반이닝 첫 타석의 (우리 팀) 점수 − 이 타석의 (우리 팀) 점수`
    로 구합니다. 마지막 반이닝은 최종 스코어를 씁니다. `runs_scored_on_pa` 를 더하는 방식과 달리 폭투 · 보크처럼
    타석 결과 행 밖에서 나는 점수까지 들어옵니다.
    """
    x = _order(pa)
    home = x.bat_team == x.home_team
    x["우리점수"] = np.where(home, x.home_score, x.away_score)
    x["_half"] = x.groupby(["game_id", "inn", "ord"], sort=False).ngroup()
    first = x.groupby("_half", sort=True).first()
    nxt_home = first.home_score.shift(-1)
    nxt_away = first.away_score.shift(-1)
    last_of_game = first.game_id != first.game_id.shift(-1)
    nxt_home = nxt_home.where(~last_of_game, first.final_home_score)
    nxt_away = nxt_away.where(~last_of_game, first.final_away_score)
    end = np.where(first.bat_team == first.home_team, nxt_home, nxt_away)
    x["잔여득점"] = (pd.Series(end, index=first.index).reindex(x._half).values - x["우리점수"]).clip(lower=0)
    x["득점"] = (x["잔여득점"] > 0).astype(float)
    return x.drop(columns=["_half", "우리점수", "inn", "ord"])


def _usual(pa, col, by, k, loo=True):
    """선수(by)의 그 시즌 '평소' = 비교 타석(번트를 시도하지 않은 분석 타석)에서 col 의 (값 − 그 시즌 리그 평균) 합 ÷ (타석 + k).

    loo=True 면 그 타석 자신은 빼고 셉니다(자기 결과가 자기 예상에 들어가지 않게)."""
    base = pa["비교타석"].to_numpy(bool)
    x = pd.to_numeric(pa[col], errors="coerce").to_numpy(float)
    mu = pa.loc[base].groupby("season")[col].mean()
    dev = np.where(base, x - pa["season"].map(mu).to_numpy(float), 0.0)
    dev = np.nan_to_num(dev)
    g = pd.DataFrame({"s": pa["season"].to_numpy(), "b": pa[by].to_numpy(), "dev": dev, "n": base.astype(float)}).groupby(["s", "b"], sort=False)
    S, N = g["dev"].transform("sum").to_numpy(), g["n"].transform("sum").to_numpy()
    if loo:
        S, N = S - dev, N - base
    return S / (N + k)


def build(d, k_bat=K_BAT, k_pit=K_PIT, k_bat_ob=K_BAT_OB, verbose=True):
    """투구 표(여러 시즌) → {"pa": 타석 표, "가중값": 결과별 득점 가치, "제외": 셀 수 없던 것}.

    타석 표의 열
        상황      "희생"(주자 있고 2아웃 전) · "주자없음" · "2아웃주자" — 타석 시작 시점(엔진 · 기대득점표와 같은 기준)
        시도      번트를 시도한 타석(번트로 끝남 `번트끝` 또는 번트 파울 · 헛스윙 공 `번트공` ≥ 1)
        득점      그 반이닝에 이 타석부터 1점 이상 났는가 · 잔여득점 = 몇 점 났는가(점수 열로 계산)
        출루      안타 · 볼넷 · 사구(실책 출루는 아님)
        병살      한 타석에 아웃이 2개 이상 생겼는가(병살타 · 삼중살 · 번트병살 · 뜬공 뒤 주자 아웃) — 원본의 다음 조각의 아웃 수로 셈
        끊김      9회 이후 말 공격(끝내기로 중간에 끝날 수 있음) — `잔여득점` 비교에서만 뺌
        v         타석 결과의 득점 가치(이 자료의 RE24 를 결과별로 평균 — 분석 제외 타석은 비어 있음)
        비교타석   '평소' 를 재는 타석 = 분석 타석 가운데 번트를 시도하지 않은 것
        타자평소 · 타자출루 · 투수평소 · 다음타자 · 타자타석   식에 넣는 값(모듈 설명 참고)
        희생시도수  그 타자가 그 시즌 희생 상황에서 번트를 시도한 타석 수
        성향      그 타자가 그 시즌 희생 상황이 아닌 타석에서 번트를 시도한 정도("0번" · "가끔" · "자주")
    """
    seasons = sorted(d["season"].astype(str).unique())
    parts, retab = [], {}
    for s in seasons:
        ds = d[d["season"].astype(str) == s]
        pa = RE.pa_states(ds, verbose=False)
        retab[s] = RE.re_table(pa, verbose=False)                      # 12-05 마무리 답 3 — 끝내기 반이닝 잘린 득점에 더할 기대 득점(13부와 같은 표)
        res = RE.re24(pa, retab[s], verbose=False)
        dv = R12.view(ds.reset_index(drop=True), SS.IBB_AS_BB, pitcher=False)[0]      # 12-04 사용자 6 — 2-0 · 3-0 · 3-1 고의4구 = 볼넷(예전엔 고의4구 전부 모형 밖)
        mf = M.pa_frame(dv, report=False)[["game_id", "pa_no", "outcome"]]
        parts.append(res.merge(mf, on=["game_id", "pa_no"], how="left"))
    pa = pd.concat(parts, ignore_index=True)
    for c in ("pitcher_code", "batter_code"):
        pa[c] = _nc.code_str(pa[c]).values
    # 12-04 사용자 6 — 투수 몫(투수평소)은 기록 투수(규칙 9.16⒣ `rec_pitcher_code`, 2번 29부 · 엔진과 같게). 칸이 없거나 비면 멈춤.
    if "rec_pitcher_code" not in pa.columns:
        raise KeyError("bunt.build: 타석표에 rec_pitcher_code(기록 투수) 칸이 없습니다 — 12-02 부터 1번이 만든 kbo_*.csv 가 필요")
    _rp = pd.to_numeric(pa["rec_pitcher_code"], errors="coerce")
    if _rp.isna().any():
        raise ValueError(f"bunt.build: 기록 투수 칸이 빈 타석 {int(_rp.isna().sum())}개")
    pa["rec_pitcher_code"] = _nc.code_str(_rp.astype(int)).values
    pa["season"] = pa["season"].astype(str)
    pa = rest_runs(pa)
    # 12-05 마무리 사용자 답 3 — 끝내기로 잘린 반이닝: 그 반이닝 타석의 잔여득점에 '끝난 시점 상태(끝내기 타석의 기록된 끝 상태 — `WO.end_state`)의
    #   남은 기대 득점'(그 시즌 RE 표)을 더함. 끝 상태를 모르는(애매 · 글 없는 주자) 반이닝만 비교에서 뺌(아래 '끊김').
    _es = WO.end_state(d.reset_index(drop=True))
    _ek = list(zip(_es.game_id.astype(str), _es.pa_no.astype(float)))
    _wrow = pa[WO.mask(pa, _es)][["game_id", "pa_no", "inning", "half", "season"]]
    _end = dict(zip(_ek, _es.s1))
    _addv, _cut = {}, set()
    for g, pno, inn, sea in zip(_wrow.game_id.astype(str), pd.to_numeric(_wrow.pa_no).astype(float), _wrow.inning, _wrow.season.astype(str)):
        e = _end.get((g, pno))
        if e is None or e != e:
            _cut.add((g, int(inn))); continue
        e = int(e)
        rv = 0.0 if e >= 24 else float(retab[sea].at[e, "RE"])         # 리뷰 — 'RE' 칸을 이름으로(예전 판은 첫 칸 '아웃'을 더하는 잘못)
        if rv != rv:
            _cut.add((g, int(inn))); continue                          # 표본 없는 상태(RE 빈칸) → 비교에서 뺌
        _addv[(g, int(inn))] = rv
    if len(_wrow) != len(_es):                                         # 리뷰 — 끝내기 타석을 일부라도 못 맞추면 멈춤
        raise ValueError(f"_3_bunt.build: 끝내기 타석 {len(_es)}개 중 {len(_wrow)}개만 타석표에 맞음(game_id · pa_no 꼴 확인)")
    _hk = list(zip(pa.game_id.astype(str), pd.to_numeric(pa.inning, errors="coerce").fillna(-1).astype(int)))
    _isB = (pa["half"].astype(str) == "B").to_numpy()
    _add = np.array([_addv.get(k, 0.0) if b else 0.0 for k, b in zip(_hk, _isB)])
    pa["잔여득점"] = pa["잔여득점"] + _add
    pa["_끝내기반이닝애매"] = np.array([(k in _cut) and b for k, b in zip(_hk, _isB)], dtype=bool)
    print(f"  36부 — 끝내기 반이닝 {len(_addv) + len(_cut)}: 잔여득점에 남은 기대 득점을 더한 반이닝 {len(_addv)}(타석 {int((_add != 0).sum())}) · 끝 상태 몰라 뺀 반이닝 {len(_cut)}")

    # 번트 파울 · 번트 헛스윙 공이 있는 타석
    bp = d[d["pitch_result"].isin(BUNT_PITCH)]
    bp = (bp.assign(pa_no=pd.to_numeric(bp["pa_no"], errors="coerce")).groupby(["game_id", "pa_no"]).size()
            .rename("번트공").reset_index())
    pa = pa.merge(bp, on=["game_id", "pa_no"], how="left")
    orphan = len(bp) - int(pa["번트공"].notna().sum())          # 결과가 없는 조각(타석 도중 타자 교체 · 주자 아웃으로 이닝 종료)
    pa["번트공"] = pa["번트공"].fillna(0).astype(int)

    full = pa["pa_result"].fillna("")
    pa["번트끝"] = full.map(is_bunt).to_numpy(bool)
    pa["시도"] = pa["번트끝"] | (pa["번트공"] > 0)
    runner = pa["bases"] > 0
    pa["상황"] = np.where(runner & (pa["outs"] < 2), "희생", np.where(runner, "2아웃주자", "주자없음"))
    pa["희생번트"] = pa["evt"].eq("SH")
    pa["번트안타"] = full.str.contains("번트안타", regex=False)
    pa["쓰리번트"] = full.str.contains("쓰리번트", regex=False)
    pa["번트실책출루"] = pa["번트끝"] & full.str.contains("실책", regex=False)
    # 병살 = 한 타석에 아웃이 2개 이상 생김(다음 타석의 아웃 수로 셈). 번트 쪽과 안 댄 쪽을 같은 잣대로 재려는 것 —
    # 원문의 '병살타' 로 세면 번트병살타 · 번트 뜬공 뒤 주자 아웃이 빠지고, 안 댄 쪽의 직선타 병살도 빠집니다.
    # '다음' 은 원본의 다음 조각입니다(결과 없이 끊긴 타석 · 교체 표시 · 경기 끝 표시도 그 시점의 아웃 수를 들고 있음). 다음 '끝난 타석' 으로
    # 세면 2아웃째 타자 뒤에 주자가 견제사 · 도루자로 잡혀 이닝이 끝난 경우가 병살로 잘못 들어가고, 경기의 마지막 타석은 셀 수 없게 됩니다.
    blk = d.assign(pa_no=pd.to_numeric(d["pa_no"], errors="coerce")).dropna(subset=["pa_no"])
    blk = (blk.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).groupby(["game_id", "pa_no"], sort=False)
              .agg(_o=("outs", "first"), _i=("inning", "first"), _h=("half", "first")).reset_index().sort_values(["game_id", "pa_no"]))
    same = ((blk["game_id"].shift(-1) == blk["game_id"]) & (blk["_i"].shift(-1) == blk["_i"]) & (blk["_h"].shift(-1) == blk["_h"])).to_numpy()
    blk["_after"] = np.where(same, pd.to_numeric(blk["_o"].shift(-1), errors="coerce").to_numpy(float), 3.0)
    pa = pa.merge(blk[["game_id", "pa_no", "_after"]], on=["game_id", "pa_no"], how="left")
    pa["병살"] = np.where(pa["_after"].isna(), np.nan, (pa["_after"] - pa["outs"] >= 2).astype(float))
    # 끊김 = 9회 이후 말 공격 — 결승점이 나면 3아웃 전에 끝나 '몇 점 났는가' 가 잘립니다. 득점 수 비교에서만 뺍니다.
    # (경기의 마지막 반이닝 `_last` 로 빼면 안 됩니다: 9회초는 원정팀이 못 따라잡았을 때만 마지막이라 결과를 보고 고르는 것이 됩니다.)
    _dp = WO.drop_pas(d.reset_index(drop=True))
    pa["끊김"] = WO.mask(pa, _dp) | pa["_끝내기반이닝애매"].to_numpy(bool)      # 불확실 끝내기 타석 + 끝 상태를 몰라 기대 득점을 더하지 못한 끝내기 반이닝
    if len(_dp) and not pa["끊김"].any():                                   # 리뷰 — 열쇠 꼴이 달라 조용히 0 이 되지 않게
        raise ValueError(f"_3_bunt.build: 불확실 끝내기 {len(_dp)}타석을 타석표에서 하나도 못 찾음")     # 12-05 사용자 답 ⑨ — '9회 이후 말 공격 통째로 뺌' 장치를 없앰: 불확실 끝내기 타석만 득점 수 비교에서 뺌(잘린 반이닝의 다른 타석은 기록 그대로)
    pa["출루"] = (pa["is_hit"].astype(bool) | pa["evt"].isin(["BB", "HBP"])
                  | (pa["evt"].eq("IBB") & pa["outcome"].eq("BB"))).astype(float)       # 12-04 사용자 6 — 볼넷으로 바꾼 고의4구도 볼넷처럼 출루

    # 결과별 득점 가치 — 표를 만든 반이닝(각 경기의 마지막 반이닝 제외)의 RE24 평균
    ok = pa["outcome"].notna()
    w = pa[ok & ~pa["_last"]].groupby("outcome")["RE24"].mean()
    pa["v"] = pa["outcome"].map(w)
    pa["비교타석"] = ok & ~pa["시도"]

    pa["타자평소"] = _usual(pa, "v", "batter_code", k_bat)
    pa["타자출루"] = _usual(pa, "출루", "batter_code", k_bat_ob)
    pa["투수평소"] = _usual(pa, "v", "rec_pitcher_code", k_pit)          # 12-04 사용자 6 — 기록 투수(예전 던진 투수 pitcher_code)
    pa["타자타석"] = np.log1p(pa.groupby(["season", "batter_code"])["비교타석"].transform("sum").to_numpy(float))
    pa["희생시도수"] = (pa["시도"] & (pa["상황"] == "희생")).groupby([pa["season"], pa["batter_code"]]).transform("sum").astype(int)
    pa["_b"] = _usual(pa, "v", "batter_code", k_bat, loo=False)
    o = pa.sort_values(["game_id", "bat_team", "pa_no"])
    pa["다음타자"] = o.groupby(["game_id", "bat_team"], sort=False)["_b"].shift(-1).reindex(pa.index).fillna(0.0)

    # 성향 — 희생 상황이 아닌 타석에서 번트를 시도한 정도(타자 · 시즌)
    nf = (pa[pa["상황"] != "희생"].groupby(["season", "batter_code"])["시도"].agg(["sum", "size"])
            .rename(columns={"sum": "성향횟수", "size": "성향타석"}))
    pa = pa.join(nf, on=["season", "batter_code"])
    pa[["성향횟수", "성향타석"]] = pa[["성향횟수", "성향타석"]].fillna(0).astype(int)
    pa["성향"] = _tend(pa["성향횟수"].to_numpy(), pa["성향타석"].to_numpy())

    lab = _nc.labels(d, "batter")
    pa["batter_label"] = pa["batter_code"].map(lab).fillna(pa["batter_name"])
    pa = pa.sort_values(["game_date", "game_id", "pa_no"]).reset_index(drop=True)
    out = pa[[c for c in KEEP if c in pa.columns]].copy()
    if verbose:
        a = out[out["시도"]]
        print(f"타석 {len(out):,} · 번트를 시도한 타석 {len(a):,} = 번트로 끝남 {int(a['번트끝'].sum()):,} + "
              f"번트 파울 · 헛스윙 뒤 다른 결과 {int((~a['번트끝']).sum()):,} · 시즌 {seasons}")
        if orphan:
            print(f"  (타석이 끝나지 않았거나 — 주자 아웃으로 이닝 종료 · 타석 도중 타자 교체 — 결과가 없는 번트 시도 {orphan}개는 뺌)")
    return {"pa": out, "가중값": w.sort_values(), "제외": {"결과 없는 시도(타자 교체 · 이닝 종료)": orphan}}


def _tend(n, pa_n, cut=TEND_CUT):
    """성향 묶음 — 시도 0 → "0번", 비율 < cut → "가끔", 그 이상 → "자주"."""
    n, pa_n = np.asarray(n, float), np.asarray(pa_n, float)
    rate = n / np.maximum(pa_n, 1)
    return np.where(n <= 0, TEND[0], np.where(rate < cut, TEND[1], TEND[2]))


# ══════════════════════════════════════════════════════════════ 보정 비교
class Adjusted:
    """결과 y 하나에 대한 보정 비교 한 벌.

    상황(state = 아웃 × 주자)마다 비교 타석(시도 없음)에 y = 상수 + 시즌 + b·covs 를 맞추고(최소제곱),
    시도 타석마다 예상 = 그 식의 값, d = 실제 − 예상.  `att(mask)` 가 시도 타석의 부분집합에 대해
    평균 차이와 경기 군집 표준오차를 냅니다. 비교 타석이 MIN_CTRL 에 못 미치는 상황의 시도 타석은 빠집니다."""

    def __init__(self, q, y, covs=COVS, cluster="game_id", min_ctrl=MIN_CTRL):
        cols = [y] + list(covs)
        q = q[q[cols].notna().all(axis=1)].reset_index(drop=True)
        self.q, self.name = q, y
        self.T = q["시도"].to_numpy(bool)
        self.cell = q["state"].to_numpy(int)
        self.y = q[y].to_numpy(float)
        seasons = sorted(q["season"].unique())
        X = [np.ones(len(q))] + [(q["season"] == s).to_numpy(float) for s in seasons[1:]] + [q[c].to_numpy(float) for c in covs]
        self.X = np.column_stack(X)
        self.cl, uniq = pd.factorize(q[cluster])
        self.G = len(uniq)
        self.pred = np.full(len(q), np.nan)
        self.fit = {}
        for c in np.unique(self.cell[self.T]):
            mc = self.cell == c
            iC = np.flatnonzero(mc & ~self.T)
            if len(iC) < min_ctrl:
                continue
            Xc = self.X[iC]
            Ainv = np.linalg.pinv(Xc.T @ Xc)
            beta = Ainv @ (Xc.T @ self.y[iC])
            e = self.y[iC] - Xc @ beta
            iT = np.flatnonzero(mc & self.T)
            self.pred[iT] = self.X[iT] @ beta
            self.fit[int(c)] = (iC, Ainv, Xc * e[:, None], beta)
        self.use = self.T & ~np.isnan(self.pred)
        self.d = self.y - self.pred

    def att(self, mask=None):
        """시도 타석(부분집합)의 실제 · 예상 · 차이 · 표준오차 → dict(없으면 None).

        θ = 평균(실제 − X·β).  영향함수 = 시도 타석 (d − θ)/n  −  비교 타석 (ΣX_시도)ᵀ A⁻¹ X e / n  → 경기별로 더해 분산."""
        S = self.use if mask is None else (self.use & np.asarray(mask, bool))
        n = int(S.sum())
        if n == 0:
            return None
        est = float(self.d[S].mean())
        infl = np.bincount(self.cl[S], (self.d[S] - est) / n, self.G)
        for c, (iC, Ainv, U, _) in self.fit.items():
            iT = np.flatnonzero(S & (self.cell == c))
            if len(iT):
                infl -= np.bincount(self.cl[iC], U @ (Ainv @ self.X[iT].sum(axis=0)), self.G) / n
        se = math.sqrt(self.G / max(self.G - 1, 1) * float((infl ** 2).sum()))
        return {"n": n, "실제": float(self.y[S].mean()), "예상": float(self.pred[S].mean()), "차이": est, "SE": se, "infl": infl}

    def diff(self, a, b):
        """두 부분집합의 차이(a − b)와 표준오차(같은 경기 · 같은 식을 함께 쓰는 것까지 반영)."""
        if a is None or b is None:
            return None
        infl = a["infl"] - b["infl"]
        return {"차이": a["차이"] - b["차이"], "SE": math.sqrt(self.G / max(self.G - 1, 1) * float((infl ** 2).sum()))}


def _row(name, a, raw=None):
    """att 결과 → 표의 한 줄."""
    if a is None:
        return None
    r = {"구분": name, "시도 타석": a["n"], "실제": a["실제"], "예상(안 댔다면)": a["예상"], "차이": a["차이"], "표준오차": a["SE"],
         "차이÷SE": a["차이"] / a["SE"] if a["SE"] > 0 else np.nan}
    if raw is not None:
        r["보정 전 차이"] = raw["차이"]
    return r


def _table(adj, raw, groups, digits=4):
    rows = []
    for name, m in groups:
        r = _row(name, adj.att(m), raw.att(m) if raw is not None else None)
        if r:
            rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        for c in ("실제", "예상(안 댔다면)", "차이", "표준오차", "보정 전 차이"):
            if c in t.columns:
                t[c] = t[c].round(digits)
        t["차이÷SE"] = t["차이÷SE"].round(3)
    return t


def _cell_label(state):
    return f"{BASE_KR[int(state) % 8]} {int(state) // 8}아웃"


def _groups(q, kind, min_show=MIN_SHOW):
    """표의 줄 묶음 → [(이름, mask)] — 전체 · 시즌별 · 상황별."""
    g = [("전체", np.ones(len(q), bool))]
    for s in sorted(q["season"].unique()):
        g.append((f"{s}", (q["season"] == s).to_numpy()))
    T = q["시도"].to_numpy(bool)
    if kind == "희생":
        cnt = q.loc[T].groupby("state").size().sort_values(ascending=False)
        big = [c for c, n in cnt.items() if n >= min_show]
        for c in big:
            g.append((_cell_label(c), (q["state"] == c).to_numpy()))
        if len(big) < len(cnt):
            g.append(("그 밖의 상황", (~q["state"].isin(big)).to_numpy()))
    else:
        for o in (0, 1, 2):
            g.append((f"주자없음 {o}아웃", ((q["상황"] == "주자없음") & (q["outs"] == o)).to_numpy()))
        g.append(("주자있음 2아웃", (q["상황"] == "2아웃주자").to_numpy()))
    return g


def effect(q, y, kind, covs=COVS, digits=4):
    """결과 y 의 효과표(전체 · 시즌 · 상황) + 보정 비교 객체들 → (표, adj, raw)."""
    adj, raw = Adjusted(q, y, covs), Adjusted(q, y, [])
    return _table(adj, raw, _groups(adj.q, kind), digits), adj, raw


def by_ending(adj, raw, digits=4):
    """결과를 보고 고르면 얼마나 달라지나 — 번트로 끝난 타석만 / 시도 뒤 다른 결과 / 시도한 타석 전부."""
    e = adj.q["번트끝"].to_numpy(bool)
    return _table(adj, raw, [("번트로 끝난 타석만 (예전 방식)", e), ("번트 시도 뒤 다른 결과로 끝남", ~e),
                             ("번트를 시도한 타석 전부", np.ones(len(e), bool))], digits)


def by_tendency(adj, raw, digits=4):
    """성향 묶음별 차이 + (자주 − 0번) → (표, dict)."""
    s = adj.q["성향"].to_numpy()
    t = _table(adj, raw, [(k, s == k) for k in TEND], digits)
    q = adj.q[adj.use]
    info = q.groupby("성향").agg(번트로끝남=("번트끝", "sum"), 번트안타=("번트안타", "sum"), 타자=("batter_code", "nunique"))
    t["번트로 끝남"] = t["구분"].map(info["번트로끝남"]).fillna(0).astype(int)
    t["번트안타"] = t["구분"].map(info["번트안타"]).fillna(0).astype(int)
    t["번트 중 번트안타 %"] = (100 * t["번트안타"] / t["번트로 끝남"].clip(lower=1)).round(2)
    dd = adj.diff(adj.att(s == TEND[2]), adj.att(s == TEND[0]))
    return t, dd


def neg_control(adj, min_att=5, digits=4):
    """보정이 맞는지 확인 — **번트를 대는 타자들이 번트를 안 댄 타석**은 예상대로였나.

    식은 번트를 시도하지 않은 타석 전부에 맞춘 것이라 전체 잔차 평균은 0 입니다. 그 가운데 '그 시즌 이 상황에서 번트를
    min_att 번 이상 시도한 타자' 의 타석만 따로 떼어 (실제 − 예상) 평균을 봅니다. 0 에서 벗어나 있으면 식이 번트 타자를
    체계적으로 잘못 예상한다는 뜻이고, 시도 타석의 차이도 그만큼 치우쳐 있습니다."""
    res = np.full(len(adj.q), np.nan)
    for c, (iC, Ainv, U, beta) in adj.fit.items():
        res[iC] = adj.y[iC] - adj.X[iC] @ beta
    q = adj.q
    kind_sac = bool((q["상황"] == "희생").all())
    n_att = (q["희생시도수"] if kind_sac else q["성향횟수"]).to_numpy()
    ok = ~np.isnan(res) & (n_att >= min_att)

    def one(m, name):
        m = ok & m
        n = int(m.sum())
        if not n:
            return None
        mean = float(res[m].mean())
        infl = np.bincount(adj.cl[m], (res[m] - mean) / n, adj.G)
        for c, (iC, Ainv, U, _) in adj.fit.items():          # 이 타석들도 식을 맞추는 데 쓰였으므로 그만큼을 뺌(att 과 같은 방식)
            iS = np.flatnonzero(m & (adj.cell == c))
            if len(iS):
                infl -= np.bincount(adj.cl[iC], U @ (Ainv @ adj.X[iS].sum(axis=0)), adj.G) / n
        se = math.sqrt(adj.G / max(adj.G - 1, 1) * float((infl ** 2).sum()))
        return {"구분": name, "번트 안 댄 타석": n, "타자": int(q.loc[m, "batter_code"].nunique()),
                "실제 − 예상": round(mean, digits), "표준오차": round(se, digits), "÷SE": round(mean / se, 3) if se > 0 else np.nan}

    rows = [one(np.ones(len(q), bool), f"번트를 {min_att}번 이상 시도한 타자 전부")]
    if kind_sac:
        s = q["성향"].to_numpy()
        rows += [one(s == k, f"  그 가운데 성향 {k}") for k in TEND]
    return pd.DataFrame([r for r in rows if r])


# ══════════════════════════════════════════════════════════════ 규모
def scale(pa, kind):
    """상황별 번트 시도 규모 — 시도 타석 · 번트로 끝남 · 시도 뒤 다른 결과 · 시도율."""
    q = pa[pa["상황"] == "희생"] if kind == "희생" else pa[pa["상황"] != "희생"]
    if kind == "희생":
        key = q["state"].map(_cell_label)
    else:
        key = np.where(q["상황"] == "주자없음", "주자없음 " + q["outs"].astype(int).astype(str) + "아웃", "주자있음 2아웃")
    g = q.assign(_k=key).groupby("_k")
    t = pd.DataFrame({"타석": g.size(), "시도 타석": g["시도"].sum().astype(int),
                      "번트로 끝남": g["번트끝"].sum().astype(int),
                      "희생번트": g["희생번트"].sum().astype(int), "번트안타": g["번트안타"].sum().astype(int),
                      "쓰리번트": g["쓰리번트"].sum().astype(int), "실책 출루": g["번트실책출루"].sum().astype(int)})
    t["시도 뒤 다른 결과"] = t["시도 타석"] - t["번트로 끝남"]
    t["시도율 %"] = (100 * t["시도 타석"] / t["타석"]).round(2)
    t["다른 결과 %"] = (100 * t["시도 뒤 다른 결과"] / t["시도 타석"].clip(lower=1)).round(2)
    if kind == "희생":
        big = t[t["시도 타석"] >= MIN_SHOW].sort_values("시도 타석", ascending=False)
        rest = t[t["시도 타석"] < MIN_SHOW]
        if len(rest):
            r = rest.sum(numeric_only=True)
            r["시도율 %"] = round(100 * r["시도 타석"] / r["타석"], 2)
            r["다른 결과 %"] = round(100 * r["시도 뒤 다른 결과"] / max(r["시도 타석"], 1), 2)
            big.loc["그 밖의 상황"] = r
        t = big
    tot = t.sum(numeric_only=True)
    tot["시도율 %"] = round(100 * tot["시도 타석"] / tot["타석"], 2)
    tot["다른 결과 %"] = round(100 * tot["시도 뒤 다른 결과"] / max(tot["시도 타석"], 1), 2)
    t.loc["합계"] = tot
    cols = ["타석", "시도 타석", "번트로 끝남", "희생번트", "번트안타", "쓰리번트", "실책 출루", "시도 뒤 다른 결과"]
    t[cols] = t[cols].astype(int)
    if kind != "희생":
        t = t.drop(columns=["희생번트"])
    return t.rename_axis("상황").reset_index()


# ══════════════════════════════════════════════════════════════ 개인차 · 팀차
def _chi2_sf(q, df):
    try:
        from scipy.stats import chi2
        return float(chi2.sf(q, df))
    except Exception:                                    # scipy 가 없으면 정규 근사(Wilson–Hilferty)
        z = ((q / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
        return 0.5 * math.erfc(z / math.sqrt(2))


def heterogeneity(d, se):
    """여러 값 d(표준오차 se)가 '모두 같은 값 + 표본오차' 로 설명되는가 → dict.

    평균 = 정밀도(1/se²) 가중 평균 · Q = Σ (d − 평균)² / se² (차이가 없으면 자유도 n − 1 의 카이제곱) ·
    개체차 분산(τ²) = max(0, (Q − 자유도) ÷ (Σw − Σw² ÷ Σw)) (DerSimonian–Laird)."""
    d, se = np.asarray(d, float), np.asarray(se, float)
    if len(d) < 2:
        return {"개수": len(d), "평균": float(d.mean()) if len(d) else np.nan, "Q": np.nan, "자유도": 0, "p": np.nan,
                "개체차 표준편차": 0.0, "|z| > 2": 0, "우연 기대": 0.0}
    w = 1 / se ** 2
    mu = float((w * d).sum() / w.sum())
    Q, df = float((w * (d - mu) ** 2).sum()), len(d) - 1
    tau2 = max(0.0, (Q - df) / (w.sum() - (w ** 2).sum() / w.sum()))
    return {"개수": len(d), "평균": mu, "평균SE": float(1 / math.sqrt(w.sum())), "Q": Q, "자유도": df, "p": _chi2_sf(Q, df),
            "개체차 표준편차": math.sqrt(tau2), "관측 표준편차": float(d.std(ddof=1)),
            "표본오차만의 기대": float(math.sqrt((se ** 2).mean())),
            "|z| > 2": int((np.abs((d - mu) / se) > 2).sum()), "우연 기대": round(0.0455 * len(d), 3)}


def _shrunk(t, h):
    """평균 쪽으로 당긴 값 = 평균 + B × (값 − 평균), B = τ² ÷ (τ² + se²) — 개체차 분산 추정이 0 이면 전원 평균."""
    B = h["개체차 표준편차"] ** 2 / (h["개체차 표준편차"] ** 2 + t["표준오차"] ** 2)
    return h["평균"] + B * (t["차이"] - h["평균"])


def by_team(adjs, season, digits=3):
    """팀별(한 시즌) 희생 상황 번트 시도 — 빈도와 결과별 차이 → (표, {결과: 팀차 검정})."""
    a0 = adjs[0]
    q = a0.q
    m_s = (q["season"] == str(season)).to_numpy()
    info = (q[a0.use & m_s].groupby("bat_team")
            .agg(시도=("시도", "size"), 번트로끝남=("번트끝", "sum"), 희생번트=("희생번트", "sum"),
                 번트안타=("번트안타", "sum"), 쓰리번트=("쓰리번트", "sum")))
    rows, het = [], {}
    for team, r in info.sort_values("시도", ascending=False).iterrows():
        row = {"팀": team, "시도 타석": int(r["시도"]), "번트로 끝남": int(r["번트로끝남"]), "희생번트": int(r["희생번트"]),
               "번트안타": int(r["번트안타"]), "쓰리번트": int(r["쓰리번트"])}
        for adj in adjs:
            a = adj.att((adj.q["season"] == str(season)).to_numpy() & (adj.q["bat_team"] == team).to_numpy())
            if a:
                if a["n"] != row["시도 타석"]:
                    row[f"{adj.name} 타석"] = a["n"]          # 결과마다 쓰는 타석이 다를 때(득점 수는 9회 이후 말 공격 제외)
                row[f"{adj.name} 차이"], row[f"{adj.name} SE"] = a["차이"], a["SE"]
        rows.append(row)
    t = pd.DataFrame(rows)
    for adj in adjs:
        if len(t) and f"{adj.name} 차이" in t.columns:
            ok = t[f"{adj.name} 차이"].notna()
            het[adj.name] = heterogeneity(t.loc[ok, f"{adj.name} 차이"], t.loc[ok, f"{adj.name} SE"])      # 반올림 전 값으로
            t[f"{adj.name} 차이"], t[f"{adj.name} SE"] = t[f"{adj.name} 차이"].round(digits), t[f"{adj.name} SE"].round(digits)
            if f"{adj.name} 타석" in t.columns:
                t[f"{adj.name} 타석"] = t[f"{adj.name} 타석"].fillna(t["시도 타석"]).astype(int)
    return t, het


def by_batter(adj, min_n=MIN_BAT, digits=3):
    """타자 · 시즌별 번트 시도(3부) — 실제 출루 vs 안 댔다면의 예상 → (표, 개인차 검정).

    표준오차 = √(시도 타석 전체의 분산 ÷ 그 타자의 시도 타석 수). 타자 한 명의 표본으로 분산을 내면 10타석에 1번 나간
    타자의 오차가 작게 잡혀(0.1 × 0.9) 우연한 극단값이 유의하게 보입니다.
    당긴 차이 = 전체 평균 쪽으로 당긴 값(개인차가 추정되는 만큼만 남김)."""
    q = adj.q
    u = q[adj.use]
    g = u.groupby(["season", "batter_code"])
    info = g.agg(타자=("batter_label", "last"), 팀=("bat_team", "last"), 시도=("시도", "size"), 번트로끝남=("번트끝", "sum"),
                 번트안타=("번트안타", "sum"), 실책출루=("번트실책출루", "sum"))
    info = info[info["시도"] >= min_n]
    s_arr, b_arr = q["season"].to_numpy(), q["batter_code"].to_numpy()
    s2 = float(adj.d[adj.use].var(ddof=1))            # 시도 타석 전체의 (실제 − 예상) 분산 — 타자 한 명의 표본분산은 쓰지 않음
    rows = []
    for (s, b), r in info.iterrows():
        a = adj.att((s_arr == s) & (b_arr == b))
        rows.append({"시즌": s, "타자": r["타자"], "팀": r["팀"], "시도 타석": int(r["시도"]), "번트로 끝남": int(r["번트로끝남"]),
                     "번트안타": int(r["번트안타"]), "실책 출루": int(r["실책출루"]),
                     "실제": a["실제"], "예상(안 댔다면)": a["예상"], "차이": a["차이"], "표준오차": math.sqrt(s2 / a["n"])})
    t = pd.DataFrame(rows)
    if not len(t):
        return t, heterogeneity([], [])
    h = heterogeneity(t["차이"], t["표준오차"])
    t["z"] = ((t["차이"] - h["평균"]) / t["표준오차"]).round(3)
    t["당긴 차이"] = _shrunk(t, h)
    for c in ("실제", "예상(안 댔다면)", "차이", "표준오차", "당긴 차이"):
        t[c] = t[c].round(digits)
    return t.sort_values(["시즌", "시도 타석"], ascending=[False, False]).reset_index(drop=True), h


def team_count(pa, season):
    """팀별(한 시즌) 주자 없음 · 2아웃 번트 시도 빈도."""
    q = pa[(pa["상황"] != "희생") & pa["시도"] & (pa["season"] == str(season))]
    g = q.groupby("bat_team")
    t = pd.DataFrame({"시도 타석": g.size(), "번트로 끝남": g["번트끝"].sum().astype(int), "번트안타": g["번트안타"].sum().astype(int),
                      "실책 출루": g["번트실책출루"].sum().astype(int), "출루": g["출루"].sum().astype(int),
                      "주자없음": g["상황"].apply(lambda x: int((x == "주자없음").sum())),
                      "주자있음 2아웃": g["상황"].apply(lambda x: int((x == "2아웃주자").sum())),
                      "타자 수": g["batter_code"].nunique()})
    return t.sort_values("시도 타석", ascending=False).rename_axis("팀").reset_index()


# ══════════════════════════════════════════════════════════════ 시험 — 안 본 경기
def _before(a, key, x):
    """행마다 '그 선수(key)의 x 를 그 행의 날짜 전날까지 더한 값'. a 는 날짜순이어야 합니다."""
    s = pd.Series(x, index=a.index)
    if key is None:
        tot = s.cumsum()
        day = s.groupby(a["game_date"].to_numpy(), sort=False).cumsum()
    else:
        tot = s.groupby(a[key].to_numpy(), sort=False).cumsum()
        day = s.groupby([a[key].to_numpy(), a["game_date"].to_numpy()], sort=False).cumsum()
    return (tot - day).to_numpy(float)          # (그 행까지의 누적) − (같은 날 안의 누적) = 전날까지의 합


def _window(a, key, x, days=WIN_DAYS):
    """행마다 '그 선수(key)의 x 를 그 행의 날짜 전 days 일 동안(그날 제외) 더한 값'."""
    kid = pd.factorize(a[key])[0].astype(np.int64)
    day = pd.to_datetime(a["game_date"].astype(str)).to_numpy().astype("datetime64[D]").astype(np.int64)
    day = day - day.min() + days + 1
    code = kid * 1_000_000 + day                                   # 선수 · 날짜를 한 수로(선수 안에서 날짜순)
    order = np.argsort(code, kind="stable")
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(x, float)[order])])
    sc = code[order]
    lo = np.searchsorted(sc, code - days, side="left")             # 그 선수의 (날짜 − days) 이상 첫 자리
    hi = np.searchsorted(sc, code, side="left")                    # 그 선수의 그날 첫 자리(그날은 뺌)
    return cs[hi] - cs[lo]


def _asof(a, k_bat=K_BAT, k_pit=K_PIT, win_days=WIN_DAYS, k_bat_ob=K_BAT_OB):
    """식에 넣는 값을 '그 행의 날짜 전날까지의 자료' 만으로 다시 계산 → DataFrame.

    평소 값(타자 · 투수)은 시즌을 넘겨 누적하고, 타자 타석 수는 지난 win_days 일만 셉니다(계속 쌓으면 해마다 커지는 값이 됨)."""
    base = a["비교타석"].to_numpy(bool)
    one = base.astype(float)
    v = np.where(base, a["v"].fillna(0).to_numpy(float), 0.0)
    ob = np.where(base, a["출루"].to_numpy(float), 0.0)
    n_all = np.maximum(_before(a, None, one), 1.0)
    mu_v, mu_ob = _before(a, None, v) / n_all, _before(a, None, ob) / n_all
    nb = _before(a, "batter_code", one)
    b_v = (_before(a, "batter_code", v) - nb * mu_v) / (nb + k_bat)
    b_ob = (_before(a, "batter_code", ob) - nb * mu_ob) / (nb + k_bat_ob)
    npit = _before(a, "rec_pitcher_code", one)                     # 12-04 사용자 6 — 기록 투수(예전 던진 투수)
    p_v = (_before(a, "rec_pitcher_code", v) - npit * mu_v) / (npit + k_pit)
    n_win = _window(a, "batter_code", one, win_days) if win_days else nb
    out = pd.DataFrame({"타자평소": b_v, "타자출루": b_ob, "투수평소": p_v, "타자타석": np.log1p(n_win)}, index=a.index)
    o = a.assign(_b=b_v).sort_values(["game_id", "bat_team", "pa_no"])
    out["다음타자"] = o.groupby(["game_id", "bat_team"], sort=False)["_b"].shift(-1).reindex(a.index).fillna(0.0)
    free = (a["상황"] != "희생").to_numpy()
    nf = _before(a, "batter_code", (free & a["시도"].to_numpy(bool)).astype(float))
    pf = _before(a, "batter_code", free.astype(float))
    out["성향"] = _tend(nf, pf)
    return out


def walk_forward(pa, kind, y, eval_seasons=None, k_cell=K_CELL, k_cal=K_CAL, min_ctrl=MIN_CTRL, min_bat=MIN_BAT,
                 min_days=1, win_days=WIN_DAYS, cal_days=CAL_DAYS):
    """경기 날짜마다 그 전날까지의 자료로 그날 번트를 시도한 타석의 결과 y 를 예측해 실제와 견줍니다 → dict.

    kind "희생" = 2부(③ 은 성향 묶음별 효과) · "기습" = 3부(③ 은 타자별 효과).
    그날의 예측(전부 전날까지의 타석으로만 계산 — 식에 넣는 '평소' 도 행마다 그 날짜 전날까지의 값)
        기준선   그 상황(주자 · 아웃)의 전날까지 평균
        ① 평소   그 상황의 시도 없는 타석에 맞춘 식(상수 + 타자 · 투수 · 다음 타자 평소 + 타자 타석 수) + 그 무렵의 높낮이
                 — '안 댔다면' 의 예상. 높낮이 = 전날까지 지난 cal_days 일 동안 번트를 안 댄 타석이 식보다 평균 얼마나 높았나(k_cal 로 당김).
                 리그 득점 수준이 해마다 · 철마다 달라 넣습니다(없으면 번트를 안 댄 타석에서도 예상이 한쪽으로 빗나감 — "확인" 으로 점검).
        ② 번트   ① + δ[상황]  — δ = 전날까지 시도 타석의 (실제 − ①) 평균, 전체 평균 쪽으로 당김(k_cell)
        ③       ② + 성향 묶음별(2부) 또는 타자별(3부, 개인차 추정만큼) 추가 효과
    반환 "요약"(시즌 · 합계별 제곱오차와 한 단계씩의 개선 ± 날짜 군집 SE) · "효과"(예측한 번트 효과 vs 안 본 경기의 실제) ·
         "확인"(① 자체의 치우침 — 같은 날들에 번트를 안 댄 타석의 (실제 − ①)) ·
         "묶음차"(2부: 안 본 경기에서의 실제 (자주 − 0번) ± SE) · "타석"(평가한 타석마다의 예측 · 실제) · "설정".

    안 본 경기의 실제 = 시도 타석의 (실제 − ①) 평균 − **같은 달 · 같은 상황에서 번트를 안 댄 타석의 (실제 − ①) 평균**.
    ① 은 전날까지의 자료로 만든 예상이라, 그 무렵 리그 득점이 예상보다 높거나 낮으면 번트를 댄 타석도 안 댄 타석도 함께 빗나갑니다
    (그 무렵의 높낮이를 넣어도 완전히 따라가지는 못함). 같은 때의 안 댄 타석을 빼면 그 몫이 사라지고 번트 시도만의 차이가 남습니다.
    제곱오차의 개선(ⓑ)은 작은 효과에 둔합니다(남은 이닝 득점의 분산이 약 1.9 인데 0.1점짜리 효과가 줄이는 오차는 0.01).
    ⚠️ 성향 묶음은 전날까지의 기록으로 나눕니다. 그 시즌 전체로 나눈 표(`by_tendency`)와는 묶음이 다릅니다."""
    a = pa.sort_values(["game_date", "game_id", "pa_no"]).reset_index(drop=True)
    cov = _asof(a, win_days=win_days)
    in_u = (a["상황"] == "희생").to_numpy() if kind == "희생" else (a["상황"] != "희생").to_numpy()
    yv = pd.to_numeric(a[y], errors="coerce").to_numpy(float)
    if y == "잔여득점":
        yv = np.where(a["끊김"].to_numpy(bool), np.nan, yv)
    ok = in_u & ~np.isnan(yv)
    T = a["시도"].to_numpy(bool)
    cell = a["state"].to_numpy(int)
    X = np.column_stack([np.ones(len(a))] + [cov[c].to_numpy(float) for c in COVS])
    p = X.shape[1]
    date = a["game_date"].astype(str).to_numpy()
    seasons = sorted(a["season"].unique())
    days_u, dayidx = np.unique(date, return_inverse=True)
    dts = pd.to_datetime(pd.Series(days_u))
    dnum = (dts - dts.min()).dt.days.to_numpy()
    lo_idx = np.searchsorted(dnum, dnum - cal_days, side="left")        # 날짜마다: 지난 cal_days 일이 시작하는 날의 번호
    month_u = (dts.dt.year * 12 + dts.dt.month).to_numpy()
    nDay = len(days_u)
    eval_seasons = [str(s) for s in (eval_seasons or seasons[1:] or seasons)]
    is_eval = np.isin(a["season"].to_numpy(), eval_seasons)
    grp = pd.Categorical(cov["성향"], categories=TEND).codes
    bid = pd.factorize(a["batter_code"])[0]
    nB = int(bid.max()) + 1

    XtX, XtY = np.zeros((24, p, p)), np.zeros((24, p))
    nC, sY, nY = np.zeros(24), np.zeros(24), np.zeros(24)
    CY, CN, CX = np.zeros((nDay + 1, 24)), np.zeros((nDay + 1, 24)), np.zeros((nDay + 1, 24, p))   # 번트 안 댄 타석의 누적(자리 j = j−1 번째 날까지)
    tr = []                                                 # 지금까지의 시도 타석(행 번호)
    idx = pd.Series(np.arange(len(a))).groupby(date, sort=True)
    rec, chk, seen = [], [], 0                               # chk = 평가한 날들의 번트 안 댄 타석(행 번호 · 실제 − ①)
    for k, (dday, rows) in enumerate(idx):
        rows = rows.to_numpy()
        rows = rows[ok[rows]]
        ev = rows[is_eval[rows]]
        if len(ev) and seen >= min_days:
            fitted = np.flatnonzero(nC >= min_ctrl)
            beta = np.full((24, p), np.nan)
            for c in fitted:
                beta[c] = np.linalg.pinv(XtX[c]) @ XtY[c]
            # 그 무렵의 높낮이 — 날짜마다 그 전 cal_days 일 동안 번트 안 댄 타석의 (실제 − 식) 평균을 0 쪽으로 당김(식은 지금의 식)
            j = np.arange(k + 1)
            wY, wN, wX = CY[j] - CY[lo_idx[j]], CN[j] - CN[lo_idx[j]], CX[j] - CX[lo_idx[j]]
            num = (wY[:, fitted] - np.einsum("dcp,cp->dc", wX[:, fitted], beta[fitted])).sum(axis=1)
            lvl = num / (wN[:, fitted].sum(axis=1) + k_cal)                # lvl[j] = j 번째 날의 높낮이, lvl[k] = 오늘
            tri = np.asarray(tr, int)
            r = yv[tri] - (X[tri] * beta[cell[tri]]).sum(axis=1) - lvl[dayidx[tri]] if len(tri) else np.zeros(0)
            good = ~np.isnan(r)
            tri, r = tri[good], r[good]
            d_all = r.mean() if len(r) else 0.0
            n_c = np.bincount(cell[tri], minlength=24)
            delta = (np.bincount(cell[tri], r, 24) + k_cell * d_all) / (n_c + k_cell)
            rr = r - delta[cell[tri]]
            te = ev[T[ev]]
            if kind == "희생":                              # ③ 성향 묶음별 추가 효과
                n_g = np.bincount(grp[tri], minlength=3)
                gam = np.bincount(grp[tri], rr, 3) / (n_g + k_cell)
                extra = gam[grp[te]]
                tau = float(np.sqrt((gam ** 2).mean()))
            else:                                           # ③ 타자별 추가 효과 — 개인차 분산을 추정해 그만큼만
                n_b = np.bincount(bid[tri], minlength=nB).astype(float)
                okb = n_b >= min_bat
                d_b = np.zeros(nB)
                d_b[okb] = np.bincount(bid[tri], rr, nB)[okb] / n_b[okb]
                se2 = np.full(nB, np.inf)
                se2[okb] = (rr.var() if len(rr) > 1 else 0.0) / n_b[okb]
                tau2 = 0.0
                if okb.sum() >= 10:
                    w_ = 1 / se2[okb]
                    mu_d = (w_ * d_b[okb]).sum() / w_.sum()
                    Q = (w_ * (d_b[okb] - mu_d) ** 2).sum()
                    tau2 = max(0.0, (Q - (okb.sum() - 1)) / (w_.sum() - (w_ ** 2).sum() / w_.sum()))
                shr = np.where(okb, tau2 / (tau2 + se2), 0.0) * d_b
                extra = shr[bid[te]]
                tau = math.sqrt(tau2)
            p1_all = (X[ev] * beta[cell[ev]]).sum(axis=1) + lvl[k]
            is_t = T[ev]
            p1 = p1_all[is_t]
            keep = ~np.isnan(p1)
            if keep.any():
                te_, c_ = te[keep], cell[te[keep]]
                rec.append(pd.DataFrame({"i": te_, "기준선": sY[c_] / np.maximum(nY[c_], 1), "p1": p1[keep],
                                         "p2": p1[keep] + delta[c_], "p3": p1[keep] + delta[c_] + extra[keep],
                                         "δ": delta[c_], "τ": tau}))
            ic = ev[~is_t]                                   # 그날 번트를 안 댄 타석의 (실제 − ①) — 견줄 상대 · 확인용
            rc_ = yv[ic] - p1_all[~is_t]
            okc = ~np.isnan(rc_)
            if okc.any():
                chk.append(pd.DataFrame({"i": ic[okc], "r": rc_[okc]}))
        # 그날 자료를 더함
        CY[k + 1], CN[k + 1], CX[k + 1] = CY[k], CN[k], CX[k]
        for c in np.unique(cell[rows]):
            rc = rows[cell[rows] == c]
            sY[c] += yv[rc].sum()
            nY[c] += len(rc)
            ctl = rc[~T[rc]]
            if len(ctl):
                Xc = X[ctl]
                XtX[c] += Xc.T @ Xc
                XtY[c] += Xc.T @ yv[ctl]
                nC[c] += len(ctl)
                CY[k + 1, c] += yv[ctl].sum()
                CN[k + 1, c] += len(ctl)
                CX[k + 1, c] += Xc.sum(axis=0)
        tr.extend(rows[T[rows]].tolist())
        seen += 1
    cfg = {"평가 시즌": eval_seasons, "결과": y, "종류": kind, "K_BAT": K_BAT, "K_BAT_OB": K_BAT_OB, "K_PIT": K_PIT, "K_CELL": k_cell, "K_CAL": k_cal,
           "CAL_DAYS": cal_days, "WIN_DAYS": win_days}
    if not rec:
        return {"요약": pd.DataFrame(), "효과": pd.DataFrame(), "확인": None, "묶음차": None, "타석": pd.DataFrame(), "설정": cfg}
    R = pd.concat(rec, ignore_index=True)
    t = a.loc[R["i"], ["season", "game_date", "game_id", "bat_team", "batter_label", "pitcher_name", "inning", "state",
                       "pa_result", "번트끝"]].reset_index(drop=True)
    t["성향"] = cov["성향"].to_numpy()[R["i"].to_numpy()]
    t["실제"] = yv[R["i"].to_numpy()]
    t = pd.concat([t, R.drop(columns="i")], axis=1)
    for k_, c in (("e0", "기준선"), ("e1", "p1"), ("e2", "p2"), ("e3", "p3")):
        t[k_] = (t["실제"] - t[c]) ** 2
    t["g01"], t["g12"], t["g23"] = t["e0"] - t["e1"], t["e1"] - t["e2"], t["e2"] - t["e3"]
    t["r1"] = t["실제"] - t["p1"]

    def gain(q, col):
        """평균과 날짜 군집 SE."""
        s = q.groupby("game_date")[col].agg(["sum", "size"])
        mean = s["sum"].sum() / s["size"].sum()
        G = len(s)
        se = math.sqrt(G / max(G - 1, 1) * ((s["sum"] - s["size"] * mean) ** 2).sum()) / s["size"].sum()
        return mean, se

    def summary(q, label):
        r = {"구간": label, "경기일": q["game_date"].nunique(), "시도 타석": len(q)}
        for k_, c in (("e0", "기준선"), ("e1", "① 평소"), ("e2", "② 번트"), ("e3", "③")):
            r[f"오차 {c}"] = q[k_].mean()
        for col, name in (("g01", "① − 기준선"), ("g12", "② − ①"), ("g23", "③ − ②")):
            m_, s_ = gain(q, col)
            r[f"개선 {name}"], r[f"SE {name}"] = m_, s_
            r[f"비 {name}"] = m_ / s_ if s_ > 0 else np.nan
        return r

    # ── 안 본 경기의 실제 = 시도 타석의 (실제 − ①) − 같은 달 · 같은 상황에서 번트를 안 댄 타석의 (실제 − ①)
    #    ① 은 전날까지의 자료로 만든 예상이라 그 무렵 리그 전체가 예상보다 높거나 낮으면 양쪽이 함께 빗나갑니다. 그 몫을 뺍니다.
    C = pd.concat(chk, ignore_index=True) if chk else pd.DataFrame({"i": [], "r": []})
    ci = C["i"].to_numpy(int)
    rcv = C["r"].to_numpy(float)
    ti = R["i"].to_numpy(int)
    both = np.concatenate([dayidx[ti], dayidx[ci]])
    ym = pd.factorize(month_u[both])[0]                      # 연 · 월(날짜를 읽어서 냄)
    dt = pd.factorize(both)[0]
    nG, nD = int(ym.max()) + 1, int(dt.max()) + 1
    g_t, g_c, d_t, d_c = ym[:len(ti)], ym[len(ti):], dt[:len(ti)], dt[len(ti):]
    c_t, c_c = cell[ti], cell[ci]
    key_c = g_c * 24 + c_c
    n_gc = np.bincount(key_c, minlength=nG * 24).astype(float)
    m_gc = np.bincount(key_c, rcv, nG * 24) / np.maximum(n_gc, 1)
    n_g = np.bincount(g_c, minlength=nG).astype(float)
    m_g = np.bincount(g_c, rcv, nG) / np.maximum(n_g, 1)
    key_t = g_t * 24 + c_t
    by_cell = n_gc[key_t] >= MIN_MATCH                       # 그 달 · 그 상황의 상대가 충분하면 상황까지 맞추고, 아니면 그 달 전체
    base = np.where(by_cell, m_gc[key_t], m_g[g_t])
    r1 = t["r1"].to_numpy(float)
    t["견줄 상대"] = base
    t["r1d"] = r1 - base

    def dr(mask):
        """시도 타석 부분집합의 (실제 − ①) − 상대 → (평균, 날짜 군집 영향 벡터, n). 상대 평균을 추정한 오차까지 넣습니다."""
        m = np.asarray(mask, bool)
        n = int(m.sum())
        est = float((r1[m] - base[m]).mean())
        infl = np.bincount(d_t[m], (r1[m] - base[m] - est) / n, nD)
        w_gc = np.bincount(key_t[m & by_cell], minlength=nG * 24) / n
        w_g = np.bincount(g_t[m & ~by_cell], minlength=nG) / n
        infl -= np.bincount(d_c, w_gc[key_c] * (rcv - m_gc[key_c]) / np.maximum(n_gc[key_c], 1)
                            + w_g[g_c] * (rcv - m_g[g_c]) / np.maximum(n_g[g_c], 1), nD)
        return est, infl, n

    def se_of(infl):
        return math.sqrt(nD / max(nD - 1, 1) * float((infl ** 2).sum()))

    def eff(mask, label):
        m = np.asarray(mask, bool)
        est, infl, n = dr(m)
        s_ = se_of(infl)
        return {"구간": label, "시도 타석": n, "예측한 번트 효과": float(t.loc[m, "δ"].mean()), "안 본 경기의 실제": est, "표준오차": s_,
                "실제÷SE": est / s_ if s_ > 0 else np.nan}

    sea = t["season"].to_numpy()
    parts = [(s_, t[t["season"] == s_]) for s_ in eval_seasons if (sea == s_).any()] + [("합계", t)]
    summ = pd.DataFrame([summary(q, s_) for s_, q in parts])
    effs = [eff(sea == s_, s_) for s_ in eval_seasons if (sea == s_).any()] + [eff(np.ones(len(t), bool), "합계")]
    gap = None
    if kind == "희생":
        tend = t["성향"].to_numpy()
        effs += [eff(tend == k, f"성향 {k}") for k in TEND if (tend == k).any()]
        if (tend == TEND[2]).any() and (tend == TEND[0]).any():          # 안 본 경기에서의 (자주 − 0번)
            e_hi, i_hi, _ = dr(tend == TEND[2])
            e_lo, i_lo, _ = dr(tend == TEND[0])
            se = se_of(i_hi - i_lo)
            gap = {"차이": e_hi - e_lo, "SE": se, "비": (e_hi - e_lo) / se if se > 0 else np.nan}
    # ── 확인 — ① 자체의 치우침: 같은 날들에 번트를 안 댄 타석의 (실제 − ①)
    sea_c = a["season"].to_numpy()[ci]
    late_c = (month_u[dayidx[ci]] % 12 >= 7) | (month_u[dayidx[ci]] % 12 == 0)        # 7월 이후(12월은 나머지 0)

    def ck_row(m, label):
        n = int(m.sum())
        mean = float(rcv[m].mean())
        s_ = se_of(np.bincount(d_c[m], (rcv[m] - mean) / n, nD))
        return {"구간": label, "번트 안 댄 타석": n, "실제 − ①": mean, "표준오차": s_, "÷SE": mean / s_ if s_ > 0 else np.nan}

    rows_ck = []
    for s_ in eval_seasons:
        for lab, m in ((f"{s_} ~6월", (sea_c == s_) & ~late_c), (f"{s_} 7월~", (sea_c == s_) & late_c)):
            if m.any():
                rows_ck.append(ck_row(m, lab))
    check = pd.DataFrame(rows_ck + [ck_row(np.ones(len(ci), bool), "합계")])
    return {"요약": summ, "효과": pd.DataFrame(effs), "확인": check, "묶음차": gap, "타석": t, "설정": cfg}


def judge(z, thresh=THRESH):
    """차이 ÷ 표준오차 → 문구(문턱은 미리 정한 값)."""
    return "0 과 구분됨" if abs(z) >= thresh else "0 과 구분 안 됨"


def verdict(wf, step, thresh=THRESH):
    """시험 요약의 한 단계("② − ①" 등) → (개선, SE, 비, 통과 여부)."""
    s = wf["요약"]
    if not len(s):
        return np.nan, np.nan, np.nan, False
    r = s.iloc[-1]
    ratio = r[f"비 {step}"]
    return r[f"개선 {step}"], r[f"SE {step}"], ratio, bool(ratio >= thresh)


def test_table(wf):
    """시험 요약을 읽기 쉽게 — 제곱오차와 한 단계씩의 개선(± 날짜 군집 SE, 비 = 개선 ÷ SE)."""
    s = wf["요약"]
    if not len(s):
        return s
    t = s[["구간", "경기일", "시도 타석"]].copy()
    for c in ("기준선", "① 평소", "② 번트", "③"):
        t[f"오차 {c}"] = s[f"오차 {c}"].round(4)
    for step in ("① − 기준선", "② − ①", "③ − ②"):
        t[f"개선 {step}"] = [f"{m:+.4f} ± {e:.4f} ({r:+.3f})" for m, e, r in zip(s[f"개선 {step}"], s[f"SE {step}"], s[f"비 {step}"])]
    return t


def test_verdict(wf, thresh=THRESH):
    """시험 한 벌의 판정 문구 — 번트 시도 효과가 안 본 경기에서도 성립하는가.

    두 가지를 봅니다(문턱 = 미리 정한 값). ⓐ 안 본 경기의 실제(같은 달 · 같은 상황의 번트 안 댄 타석과의 차이) ÷ SE 의 크기
    ⓑ 그 효과를 넣었을 때 줄어든 예측 오차 ÷ SE.  둘 다 넘으면 '성립', 하나만 넘으면 '경계', 아니면 '0 과 구분되지 않음'."""
    if not len(wf["요약"]):
        return "평가할 타석이 없습니다."
    g, se, ratio, ok_b = verdict(wf, "② − ①", thresh)
    e = wf["효과"]
    r = e[e["구간"] == "합계"].iloc[0]
    z = r["실제÷SE"]
    ok_a = abs(z) >= thresh
    head = (f"ⓐ 안 본 경기의 실제 {r['안 본 경기의 실제']:+.4f} ± {r['표준오차']:.4f} ({z:+.3f} SE · 전날까지의 예측 {r['예측한 번트 효과']:+.4f}) · "
            f"ⓑ 예측 오차 개선 ② − ① {ratio:+.3f} SE")
    if ok_a and ok_b:
        return head + " → 번트 시도 효과는 안 본 경기에서도 성립"
    if ok_a or ok_b:
        which = "ⓐ 만" if ok_a else "ⓑ 만"
        return head + f" → 경계: 두 기준(각각 {thresh:g} SE 이상) 가운데 {which} 넘음"
    return head + " → 번트 시도 효과는 안 본 경기에서 0 과 구분되지 않음"


def check_line(wf, thresh=THRESH):
    """① 자체의 치우침 — 같은 날들에 번트를 안 댄 타석의 (실제 − ①). 합계와, 시즌 전반 · 후반 가운데 가장 크게 벗어난 구간 → 문구."""
    c = wf.get("확인")
    if c is None or not len(c):
        return ""
    r = c[c["구간"] == "합계"].iloc[0]
    part = c[c["구간"] != "합계"]
    txt = (f"확인 — 같은 날들에 번트를 안 댄 타석 {int(r['번트 안 댄 타석']):,}개의 (실제 − ①): {r['실제 − ①']:+.4f} ± {r['표준오차']:.4f} "
           f"({r['÷SE']:+.3f} SE)")
    worst = None
    if len(part):
        worst = part.loc[part["÷SE"].abs().idxmax()]
        txt += f" · 가장 벗어난 구간 {worst['구간']} {worst['실제 − ①']:+.4f} ({worst['÷SE']:+.3f} SE)"
    bad = abs(r["÷SE"]) >= thresh or (worst is not None and abs(worst["÷SE"]) >= thresh + 0.5)      # 구간 여럿 가운데 최댓값이라 문턱을 조금 높임
    return txt + (" → ① 이 조금 치우친 구간이 있음(ⓑ 에는 섞이고, ⓐ 는 같은 달 · 같은 상황의 안 댄 타석을 빼므로 영향 없음)" if bad
                  else " → ① 은 치우치지 않음")


def group_verdict(wf, thresh=THRESH):
    """③(2부: 성향 묶음별 · 3부: 타자별 효과)이 예측을 낫게 하는가 → 문구."""
    if not len(wf["요약"]):
        return ""
    g, se, ratio, ok = verdict(wf, "③ − ②", thresh)
    kind = wf["설정"]["종류"]
    what = "성향 묶음별 효과" if kind == "희생" else "타자별 효과"
    txt = f"③ {what}: 예측 오차 개선 ③ − ② {ratio:+.3f} SE"
    gap = wf.get("묶음차")
    if gap:
        ok_gap = abs(gap["비"]) >= thresh
        txt += f" · 안 본 경기의 실제 (자주 − 0번) {gap['차이']:+.4f} ± {gap['SE']:.4f} ({gap['비']:+.3f} SE)"
        if ok and ok_gap:
            return txt + " → 묶음에 따른 차이는 안 본 경기에서도 성립"
        if ok_gap:
            return txt + " → 경계: 묶음에 따른 차이가 안 본 경기에서도 구분되지만, 따로 넣어 예측 오차가 줄어들 만큼은 아님"
        if ok:
            return txt + " → 경계: 묶음별 효과를 넣으면 예측 오차는 줄지만, (자주 − 0번) 차이 자체는 구분되지 않음"
        return txt + " → 묶음에 따른 차이는 안 본 경기에서 구분되지 않음"
    return txt + (" → 타자별 값이 예측을 낫게 함" if ok else " → 타자별 값은 예측을 낫게 하지 못함(타자마다 다르다고 말할 근거 없음)")


def team_batters(pa, season, team, kind):
    """한 팀 · 한 시즌의 번트 시도 — 타자별(전원). kind "희생" = 2부 상황, 그 밖 = 3부 상황."""
    m = (pa["season"] == str(season)) & (pa["bat_team"] == team) & pa["시도"]
    m &= (pa["상황"] == "희생") if kind == "희생" else (pa["상황"] != "희생")
    q = pa[m]
    if not len(q):
        return pd.DataFrame()
    g = q.groupby("batter_label")
    t = pd.DataFrame({"시도 타석": g.size(), "번트로 끝남": g["번트끝"].sum().astype(int), "번트안타": g["번트안타"].sum().astype(int)})
    if kind == "희생":
        t["희생번트"] = g["희생번트"].sum().astype(int)
        t["그 반이닝 득점"] = g["득점"].sum().astype(int)
        t["성향"] = g["성향"].first()
    else:
        t["출루"] = g["출루"].sum().astype(int)
    return t.sort_values("시도 타석", ascending=False).rename_axis("타자").reset_index()


def last_day(wf, n=12):
    """평가한 마지막 날의 시도 타석 — 예측과 실제."""
    t = wf["타석"]
    if not len(t):
        return t
    d = t["game_date"].max()
    q = t[t["game_date"] == d].copy()
    q["상황"] = q["state"].map(_cell_label)
    cols = ["game_date", "bat_team", "batter_label", "상황", "pa_result", "기준선", "p1", "p2", "실제"]
    q = q[cols].rename(columns={"game_date": "날짜", "bat_team": "팀", "batter_label": "타자", "pa_result": "타석 결과",
                                "p1": "① 평소", "p2": "② 번트"})
    for c in ("기준선", "① 평소", "② 번트"):
        q[c] = q[c].round(3)
    return q.tail(n).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════ 전체
def _save(df, base_dir, name):
    df.to_csv(os.path.join(base_dir, name), index=False, encoding="utf-8-sig")


def run_tests(pa):
    """2 · 3부 시험 네 가지(희생: 득점 · 잔여득점 / 기습: 출루 · 잔여득점) — 날짜마다 전날까지의 자료로."""
    return {"희생_시험": {"득점": walk_forward(pa, "희생", "득점"), "잔여득점": walk_forward(pa, "희생", "잔여득점")},
            "기습_시험": {"출루": walk_forward(pa, "기습", "출루"), "잔여득점": walk_forward(pa, "기습", "잔여득점")}}


def save_tests(tests, base_dir="."):
    """`run_tests` 결과를 CSV 로(번트시도_시험.csv · 번트시도_시험_타석.csv) — 예전 run_all 의 시험 저장 부분(10-15 분리)."""
    os.makedirs(base_dir, exist_ok=True)
    out = tests
    wf = []
    for part, key in (("2부 희생 상황", "희생_시험"), ("3부 주자 없음 · 2아웃", "기습_시험")):
        for k, w in out[key].items():
            if len(w["요약"]):
                wf.append(w["요약"].assign(부=part, 결과=k))
    if wf:
        s = pd.concat(wf, ignore_index=True)
        _save(s[["부", "결과"] + [c for c in s.columns if c not in ("부", "결과")]], base_dir, "번트시도_시험.csv")
    tp = []
    for part, key in (("2부", "희생_시험"), ("3부", "기습_시험")):
        for k, w in out[key].items():
            if len(w["타석"]):
                tp.append(w["타석"].assign(부=part, 결과=k))
    if tp:
        s = pd.concat(tp, ignore_index=True)
        keep = ["부", "결과", "season", "game_date", "game_id", "bat_team", "batter_label", "pitcher_name", "inning", "state",
                "pa_result", "번트끝", "성향", "기준선", "p1", "p2", "p3", "실제"]
        _save(s[keep].round(4), base_dir, "번트시도_시험_타석.csv")



def run_all(built, show_season=None, team=None, base_dir=".", verbose=True, tests=None):
    """2부(희생 상황) · 3부(주자 없음 · 2아웃) 표와 시험을 만들고 CSV 로 씁니다 → dict.

    효과 · 시험은 built 에 든 시즌 전부로 추정합니다(시즌별 값도 표에 있음). 팀별 · 타자별 표는 show_season 한 시즌."""
    pa = built["pa"]
    seasons = sorted(pa["season"].unique())
    show = str(show_season or seasons[-1])
    out = {"시즌": seasons, "표시 시즌": show, "팀": team, "가중값": built["가중값"], "제외": built.get("제외", {})}

    # ── 2부 · 희생 상황
    q2 = pa[pa["상황"] == "희생"]
    out["희생_규모"] = scale(pa, "희생")
    q2r = q2.assign(잔여득점=q2["잔여득점"].where(~q2["끊김"]))           # 9회 이후 말 공격(끝내기로 잘림)은 득점 수 비교에서 뺌
    e_p, a_p, r_p = effect(q2, "득점", "희생")
    e_r, a_r, r_r = effect(q2r, "잔여득점", "희생")
    out["희생_효과"] = {"득점": e_p, "잔여득점": e_r}
    out["희생_끝남별"] = {"득점": by_ending(a_p, r_p), "잔여득점": by_ending(a_r, r_r)}
    t_p, d_p = by_tendency(a_p, r_p)
    t_r, d_r = by_tendency(a_r, r_r)
    out["희생_성향"] = {"득점": t_p, "잔여득점": t_r}
    out["희생_성향차"] = {"득점": d_p, "잔여득점": d_r}
    q2d = q2[(q2["bases"] % 2) == 1]                                       # 1루에 주자가 있는 상황만 — 병살
    e_d, a_d, r_d = effect(q2d, "병살", "희생")
    out["희생_병살"] = e_d
    out["희생_확인"] = {"득점": neg_control(a_p), "잔여득점": neg_control(a_r)}
    out["희생_팀별"], out["희생_팀차"] = by_team([a_p, a_r], show)
    if tests is not False:                                         # False = 시험은 15번 노트북에서 따로(10-15)
        tests = tests if tests is not None else run_tests(pa)      # tests 를 주면 그대로(노트북이 '시험은 한 번만' 으로 따로 계산 — 10-10)
    out["희생_시험"] = tests["희생_시험"] if tests else None

    # ── 3부 · 주자 없음 · 2아웃
    q3 = pa[pa["상황"] != "희생"]
    out["기습_규모"] = scale(pa, "기습")
    q3r = q3.assign(잔여득점=q3["잔여득점"].where(~q3["끊김"]))
    e_o, a_o, r_o = effect(q3, "출루", "기습")
    e_p3, a_p3, r_p3 = effect(q3, "득점", "기습")
    e_r3, a_r3, r_r3 = effect(q3r, "잔여득점", "기습")
    out["기습_효과"] = {"출루": e_o, "득점": e_p3, "잔여득점": e_r3}
    out["기습_끝남별"] = {"출루": by_ending(a_o, r_o), "잔여득점": by_ending(a_r3, r_r3)}
    out["기습_확인"] = {"출루": neg_control(a_o)}
    out["기습_타자"], out["기습_개인차"] = by_batter(a_o)
    out["기습_팀별"] = team_count(pa, show)
    out["기습_시험"] = tests["기습_시험"] if tests else None

    # ── 저장
    os.makedirs(base_dir, exist_ok=True)

    def stack(dic):
        return pd.concat([t.assign(결과=k)[["결과"] + list(t.columns)] for k, t in dic.items() if len(t)], ignore_index=True)

    _save(stack(out["희생_효과"]), base_dir, "희생번트_효과.csv")
    _save(stack(out["희생_성향"]), base_dir, "희생번트_성향별.csv")
    _save(out["희생_팀별"], base_dir, "희생번트_팀별빈도.csv")
    _save(stack(out["기습_효과"]), base_dir, "기습번트_상황.csv")
    _save(out["기습_타자"], base_dir, "기습번트_타자.csv")
    _save(out["기습_팀별"], base_dir, "기습번트_팀별.csv")
    if tests:
        save_tests(tests, base_dir)

    if verbose:
        a2, a3 = q2[q2["시도"]], q3[q3["시도"]]
        print(f"[2부] 희생 상황(주자 있고 2아웃 전) 번트 시도 {len(a2):,}타석 = 번트로 끝남 {int(a2['번트끝'].sum()):,} "
              f"+ 시도 뒤 다른 결과 {int((~a2['번트끝']).sum()):,}")
        print(f"[3부] 주자 없음 · 2아웃 번트 시도 {len(a3):,}타석 = 번트로 끝남 {int(a3['번트끝'].sum()):,} "
              f"+ 시도 뒤 다른 결과 {int((~a3['번트끝']).sum()):,}")
        print(f"  시즌 {seasons} 로 추정 · 팀별 / 타자별 표는 {show}")
    return out

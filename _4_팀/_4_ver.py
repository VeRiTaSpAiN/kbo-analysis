"""
저장 키 판 번호 — 3 · 7 · 8번 시즌 엔진 (10-24 사용자 「1만 먼저 진행시켜」)
======================================================================
예전에는 저장 키(열쇠)에 **모듈 파일 전체**(`open(X.__file__, "rb").read()`)를 넣어서, 주석 한 줄만 고쳐도 144경기를
처음부터 다시 계산했습니다(3번 한 번에 약 4시간). 이제 파일 대신 아래 `MOD` 의 **판 번호**를 키에 넣습니다.

판을 올리는 때 (Claude 가 모듈을 고칠 때 꼭 지킬 것)
---------------------------------------------------
- 그 모듈을 고쳐 **계산 결과가 바뀌는 수정**이면 그 모듈 판을 올립니다(예: "10-24 v1" → "10-25 v1").
  → 그 모듈을 쓰는 저장 결과만 다시 계산됩니다.
- 주석 · 설명 · 출력 문구 · 다른 노트북 전용 함수만 고쳤으면 **올리지 않습니다** → 아무것도 다시 계산되지 않습니다.
- 헷갈리면 올립니다(다시 계산은 시간만 들고, 안 올리면 옛 결과가 남습니다).
- 설정(CFG) · 자료(타석 수 · 득점 · 명단) · 불펜 고르기 계수는 예전처럼 키에 그대로 들어갑니다 — 판과 상관없이 바뀌면 다시 계산.

규칙에 걸리는 경기만 다시 계산 — 옮겨 쓰기(`CARRY`)
---------------------------------------------------
규칙을 고쳐 일부 경기만 결과가 바뀌면: 판을 올리고(키가 모두 바뀜), 클라우드에서 '규칙을 켜고 끈 두 엔진이 그 경기에서
보는 것(그 경기 명단 · 출전 선수 확률, 리그 평균, 개인 · 구장 값)' 이 완전히 같은 경기를 찾아 `CARRY` 에 한 묶음 넣습니다.
노트북을 돌리면 그 경기들의 지난 저장 결과는 계산 없이 새 키로 옮겨지고, 나머지 경기만 다시 계산합니다.
넣기 전에 표본 경기를 새 코드로 다시 계산해 지난 결과와 같은지 확인합니다(10-24: 안 걸리는 표본 7경기 × 7종류 · 엔진기준득점 144경기 — 프로젝트 문서
`claude/저장키_판번호_20261024.md`).
옮겨 쓰기는 그 묶음의 시각(`때`) 안에 쓰인 파일만, 원본 자료(`kbo_all_regular.csv` · `raw/`)가 확인한 때와 같을 때만 한 번 합니다
— 옮긴 파일은 시각이 바뀌어 다시 옮기지 않고, 원본이 바뀌었으면 옮기지 않고 다시 계산합니다.
"""

import os
import pickle

# ============================================================ 1. 모듈 판
MOD = {
    "_4_season_sim": "11-30 v1",     # 11-30 투구 수 — 고의4구 = 0구(엔진 `Sim._half` · 재료 `pa_table`) · 2024 14등판 기록판 맞춤(`PITCH_FIX`) · 시작투구 = 실제 공 줄 누적(`pitch_counts`, 예전엔 공이 아닌 줄도 셈) · 11-26 v2 구원 75구 이상은 한 칸(넓은 칸 · 잔 칸 모두) · 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-19 그라운드홈런 = 3루타 타구(IPHR_AS_3B — 타석 결과 칸 '3B' · 타석표 '그홈' 칸, 전이표 재료에서 그 타석 뺌, 득점 · 끝 상황은 실제 그대로) · 11-17 묶음 기준점 · 공 결과 칸(설정을 켰을 때만 — 판 그대로였음) · 11-14 직접 수정(판정표/직접수정 — 타석표 '직접' 칸 · 분석 결과 · 끝 상황을 사용자가 정한 값으로, `_3_analysis_class.direct`) · 11-14 분석 끝 상황에 내야 뜬공 귀루 성공(판정표 B) · `pit_lines` 책임실점 열 · 11-14 저장 열쇠의 판정표 지문 = 엔진이 쓰는 판정 값만(`_3_analysis_class.engine_stamp`) · 11-14 복기의 실제 결과(`replay_props` actual)를 분석 끝 상황으로 · 11-14 야수선택(모두 삶)을 전이표에 실측대로(ANALYSIS_FC, 타석표 '야선') · 11-14 전이표 재료의 끝 상황 = 분석 끝 상황(ANALYSIS_END — s1a · runs_a · outs_made_a, `aview`) · 11-14 병살 값(ANALYSIS_DP — 실책이 낀 땅볼은 분석 타석표의 병살 확률, 타석표 '병살값' · 판정표가 바뀌면 타석표 다시) · 11-14 타석 결과 칸에 분석 결과(ANALYSIS_OC — 내야수 맞고 내야수 1루타 · E2 내야안타 → 1Bi, 외야수가 잡은 땅볼 출루 → 1B, 직선타 형태 병살 → FOi, 주자 있는 기습 번트 실책 → GO, `_3_analysis_class.oc_override`) · 11-12 복기 타석에 실제 상황 · 결과(replay_props actual, BALL24) · 11-11 타자 항목별 수축 세기(BAT_K_ITEM, `k_items`) · 11-11 맞대결 기록의 낫아웃 출루도 삼진으로(fold_k1b_h2h) · 11-10 낫아웃 출루 없음(NO_K1B) · 11-10 타석표에 '야수' · '방향' · 타구 성질 열(가능 타구 · 복기) · 11-09 타자 벡터 감쇠 규칙(BAT_RULE, 지난 시즌 전부 0.7ⁿ) · 11-08 경기 마지막 타석 끝 상태 — 전이표 · 엔진 전체
    "_4_season_pit": "11-27 v1",      # 11-19 묶음 판정 바로잡음(사용자 확인 — `ASIA_QUOTA` 2026 에 웰스 · 데일 더하고 긴지로 · 쿠싱 뺌, `GROUP_FIX` 에 '국내' 로 잘못 묶이던 외국인 11명) → 외국인 · 아시아쿼터 묶음 기준점(GROUP_BASE)과 새 외국인 출발점이 바뀜 · 11-17 GroupBase(설정 GROUP_BASE 를 켰을 때만 — 판 그대로였음) · 11-11 투수 감쇠 규칙 · 항목별 세기(PIT_RULE · PIT_K_ITEM) · 11-11 맞대결 기록의 낫아웃 출루도 삼진으로 · 11-10 낫아웃 출루 없음(NO_K1B) · 11-09 Season 이 2 · 3 · 4년 전 타석표(prior_more_m)를 타자 벡터에 넘김 · 10-24 RosterExtra 까지
    "_4_season_run": "11-30 v1",      # 11-30 고의4구 = 늘 0구(`_npc`, 예전엔 평소 투구 수를 더함 — 난수 순서가 바뀜) · 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-14 책임 주자(X['resp']) — 투수 기록 배열이 NO + 5 칸(끝 칸 = 책임 주자 기준 실점) · 11-14 `_steal2` 점수 차별 시도 배율(X['sb_diff']) · 11-14 주루 · 작전 새 규칙(설정으로 켬 — 발 묶음 배율 · 땅볼 3루 주자 팀+개인 · 도루 5시즌 · 1·3루 도루 · 3루 도루 아웃 수 · 6점 차 도루 금지 · 고의4구 규칙 · 대주자; 끄면 예전과 같음) · 11-12 복기 — 똑같은 상황이면 실제 결과 · 타구 × 24상황 표(BALL24) · 11-11 상황 배율(X['ctx'] — 주자 × 아웃 · 선발 바퀴, `_cum_ctx`) · 11-10 가능 타구 — 전이에 타자 타구 승산비(X['bat_adv']) · 복기 타구 성질(prop)
    "_4_season_ind": "11-27 v1",      # 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-19 타구 × 24상황 표 재료에서 그라운드홈런 타석 뺌(`_4_season_sim.IPHR_AS_3B`) · 11-17 투수별 강판 · 강판 이닝 · 점수 차 · 공 하나씩 · 3연투(설정을 켰을 때만 — 판 그대로였음) · 11-14 RESP_RUNNER · 11-14 점수 차별 도루 시도 배율(`run2` STEAL_DIFF → X['sb_diff'], `sb_dcls`) · 11-14 타구 표에 야수선택(모두 삶) 남김 · 11-14 가능 타구 · 타구 표의 끝 상황 = 분석 칸(`SS.aview`) · 11-14 병살 기회의 성공 값 = 타석표 '병살값'(gidp_events · ball_possible) · 11-14 `run2` — 주루 · 작전 새 규칙의 재료(발 묶음 · 팀+개인 · 도루 · 고의4구 규칙 `ibb_rule` · 대주자) · 11-12 타구 × 24상황 전이표 `ball_trans`(설정 BALL24) · 11-11 상황 배율 `ctx_mult`(설정 CTX_MULT) · 11-11 구장 배율: 실제 쪽 낫아웃 출루도 삼진으로(NO_K1B) · 11-10 구장 배율 0 나눗셈 막음(NO_K1B) · 11-10 가능 타구 — ball_possible(병살 기준점 · 2루 주자 진루 · 단타 1루→3루) · ball_rates(복기), 설정 BALL_DIR
    "_3_speed_group": "11-27 v1",     # 11-27 발 묶음 = 날짜별 B2(`by_date`) — 설정 SPEED_GROUP 값(`SG.stamp()` = `SG.VERSION`)이 저장 열쇠에 들어감. 방식을 고치면 VERSION 과 같이 올림
    "_3_pinch_run": "11-27 v1",       # 11-27 대주자 재료의 발 묶음이 날짜별 — 설정 PINCH_RUN 값(`PRN.stamp()` = 두 CSV 지문 + `SG.VERSION`)
    "_4_live": "10-24 v1",
    "_4_pen_pick": "11-27 v1",        # 11-17 PEN_SITU "역할7"(상황 일곱 칸) · PEN_3DAY(3연투 팀 규칙) 추가 — 설정을 켜야 바뀜(꺼 두면 예전과 같아 판 그대로) · 11-17 포스트시즌 불펜 보정(X['ps_pen'] — 새 엔진만) · 맞춤 걸음 줄이기(실제 명단 2024 · 25 · 26 맞춤은 비트까지 같음 — 판 그대로)
    "_4_pitchseq": "11-17 v1",        # 11-17 공 하나씩(PITCH_SEQ) — 설정 PITCH_SEQ 가 저장 열쇠(cfg)에 들어감
    "_4_ps_new": "11-27 v1",          # 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-25 `test_games` 줄에 선발책임실점(책임 주자 9.16) · 투수 기록 PLOG_COLS · 11-17 포스트시즌 새 엔진(3번 엔진 + 포스트시즌 보정 — 5번 3 · 5부 · 6번 0부)
    "_4_roster": "11-27 v1",
    "_4_roster.build": "11-26 v1",    # 경기별 1군 명단표(`build` · `game_roster`) — 3 · 8번이 같은 저장 파일 '경기별명단'
    "_4_season_lineup": "11-27 v1",   # 11-27 스위치히터를 엔진과 같게 — 타자 벡터의 선 쪽 = 선 쪽 고정 표 → 투수 반대쪽(`SS.side_of`), 불펜 섞기 무게 = 고정된 쪽 또는 좌타 몫 0.72(`SS.SWITCH_L`, 예전 (L + R) ÷ 2) · 'side' 칸이 없으면 멈춤
    "_4_lineup_exact": "10-24 v1",
    "_4_par_games": "11-25 v1",       # 11-25 5번 5부 동시 계산 줄에 선발책임실점
    "_4_base_runs": "11-26 v1",      # 11-26 판만 올림(11-25 밤 '실책성 송구' 안타 = 안타 그대로 · 밀려 가는 진루만으로 나눔) · 11-25 타격방해는 그 타석부터 지움 · 파울 플라이 포구 실책 타석 = 파울 플라이 아웃 · '포구 실패' 안타 = 아웃 · 안내문(종류 7)은 사건으로 안 봄 · 투수별 실책 뺀 실점(`pit_out` · `pit_rows`, 책임 주자 9.16) · 11-14 직접 수정 타석은 사용자가 정한 끝 상황 그대로(`_direct`) · 11-08 지울 사건 '견제' → '견제사'(투수 견제 도루실패는 그대로)
    "_4_starter_window": "11-26 v1",  # 11-25 `base_parts` 가 `_4_base_runs.pa_outcome` 을 같이 씀(파울 플라이 포구 실책 · '포구 실패' 안타 · 타격방해)
    "_4_starter_check": "10-24 v1",
    "_4_relief_matchup": "11-30 v1",    # 11-30 판만 올림(`RunSim._npc` 고의4구 0구를 따라 등판 투구 수가 바뀜 — 파일은 그대로) · 11-25 `half_cums` 가 `_4_base_runs.pa_outcome` 을 같이 씀 · 11-14 `outing` 이 `_steal2` 에 이닝을 넘김(점수 차별 도루 시도) · 11-14 — 주루 · 작전 새 규칙을 불펜 맞대결에도(1·3루 도루 · 3루 도루 아웃 수 · 점수 차 도루 금지 · 고의4구 규칙 — 엔진 X 에 켜져 있을 때만) · 상황 배율(CTX_MULT)도 타석 확률에
    "_4_season_checks": "10-24 v1",
    "_4_mirror": "11-26 v1",          # 10-28 사전점검 B-2 — 8번 거울 열쇠(예전 `PP._src` · `PP._sim_src()` 함수 글자 그대로 → 주석에도 4시간)를 판 번호로
    "_4_league": "11-26 v1",          # 10-28 — 3번 7부 (2) 예상 라인업 일치(`lineup_match`) 저장. 10부 (2) `season_replay` 는 따로 `REPLAY_VER`
    "_4_lineup_tier": "10-29 v1",     # 10-29 — 단계별 최적 라인업(사용자 명단 · 세 단계 · 같은 seed) — 3번 10부 (3) · 7번 6부 ①
    # 10-28 사전점검 B-2 — 5번 12부 · 6번 0부 (1-2) · (2) 포스트시즌 엔진(예전 열쇠 = 모듈 파일 전체 → 주석 한 줄에도 1시간)
    "_4_ps_sched": "11-27 v1",        # 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-25 경기마다 투수 기록에 끝 칸 '책임실점'(PLOG_COLS)
    "_4_ps_bullpen": "11-30 v1",      # 11-30 판만 올림(`RunSim._npc` 고의4구 0구를 따라 등판 투구 수가 바뀜 — 파일은 그대로)
    "_4_ps_review": "10-28 v1",
    "_4_ps_forecast": "10-28 v1",
    "_4_ps_pull": "11-27 v1",          # 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-04 포스트시즌 운용 규칙(선발 교체 3칸 · 마무리 · 불펜 묶음) — 5번 23부 시험 · 5번 12부 · 6번
    "_4_ps_rule": "11-27 v1",
    "_4_ps_vectors": "10-28 v1",
    "_4_alt_park": "11-28 v1",        # 11-28 7번 점검 — 2027 잠실 대체구장(`rename` · `prior` · `add`, CORNER_HR · HR_MULT · SINCE) — 7번 8 · 9부 열쇠에(`VER.code("_4_alt_park")`), 값을 고치면 판을 올림
    "_4_postseason": "11-25 v1",      # 11-25 `ps_entries` — 사용자가 승인한 경기의 엔트리 채우기(`ENTRY_FILL`: 2022 플레이오프 3차전 → 4차전 명단) · `entry_check` · `entries_fp` · 11-22 `ps_run_values` 가 쓰는 `_3_re24` 표가 '3아웃 전에 끝난 반이닝만 뺌' 으로 바뀜(_3_re24 는 MOD 에 없어 이 판으로) · 11-14 — 등판 날짜(`pitch_apps`)를 실제로 던진 날(play_date)로 — 서스펜디드 경기(2024 한국시리즈 1차전)
}


# ============================================================ 선 쪽 고정 표 (11-26 사용자 — 스위치히터가 기사로 확인된 기간 동안 한쪽 타석에만 선 경우)
SIDE_FIX_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "판정표", "선쪽고정.csv")
_SIDE_FIX = {}


def side_fix_stamp():
    """선 쪽 고정 표 내용의 지문(없으면 빈 글자) — `code()` 가 엔진 판에 자동으로 붙여, 표를 고치면 엔진 저장이 다시 계산됨(손으로 바꾸는 설정 칸 없음)."""
    import hashlib
    try:
        with open(SIDE_FIX_CSV, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:12]
    except FileNotFoundError:
        return ""


def side_fix():
    """선 쪽 고정 표 → [(선수 코드, 시작일, 끝일, 선쪽 'L'/'R')]. 칸 = 선수코드 · 시작일 · 끝일 · 선쪽 · 출처(날짜 YYYY-MM-DD, 끝일 포함). 파일이 없으면 빈 목록."""
    st = side_fix_stamp()
    if _SIDE_FIX.get("st") != st:
        rows = []
        if st:
            import pandas as pd
            t = pd.read_csv(SIDE_FIX_CSV, encoding="utf-8-sig", dtype=str)
            for r in t.itertuples(index=False):
                side = str(r.선쪽).strip().upper()
                if side not in ("L", "R"):
                    raise ValueError(f"선쪽고정.csv — 선쪽은 L 또는 R: {r}")
                import datetime
                try:
                    a, b = (datetime.date.fromisoformat(str(v).strip()).isoformat() for v in (r.시작일, r.끝일))
                except ValueError:
                    raise ValueError(f"선쪽고정.csv — 시작일 · 끝일은 YYYY-MM-DD: {r}") from None
                if a > b:
                    raise ValueError(f"선쪽고정.csv — 시작일이 끝일보다 늦음: {r}")
                for c0, a0, b0, s0 in rows:
                    if c0 == int(r.선수코드) and a <= b0 and a0 <= b:
                        raise ValueError(f"선쪽고정.csv — 같은 선수의 기간이 겹침: {r} · ({c0}, {a0}, {b0}, {s0})")
                rows.append((int(r.선수코드), a, b, side))
        _SIDE_FIX.update(st=st, rows=rows)
    return _SIDE_FIX["rows"]


def side_on(date):
    """그 날짜에 선 쪽이 고정된 선수 {코드: 'L'/'R'}."""
    d = str(date)[:10]
    return {c: s for c, a, b, s in side_fix() if a <= d <= b}


def code(*mods):
    """저장 키에 넣을 판 — 모듈(또는 MOD 이름)들의 ((이름, 판), …). None 은 건너뜀. MOD 에 없는 이름은 오류(빠뜨리지 않게)."""
    out = []
    for m in mods:
        if m is None:
            continue
        n = m if isinstance(m, str) else m.__name__
        out.append((n, MOD[n]))
    if any(n == "_4_season_sim" for n, _ in out):          # 11-26 — 엔진 판을 쓰는 열쇠에는 선 쪽 고정 표 지문이 자동으로 따라감
        out.append(("선쪽고정", side_fix_stamp()))
    return tuple(out)


# ============================================================ 1-2. 자료 지문 (10-28 사전점검 B-1 · B-2 — ★ 저장 원칙)
# 사용자 10-27: "새로운 기록이 들어와서 기존 기록이 바뀌어야 한다면 저장되어 있던 기록들도 수정되어야 한다."
# → 경기마다 저장하는 결과의 열쇠에 '그 경기가 기대는 자료' 의 지문을 넣음. 시간을 줄이려고 지문을 빼지 않음.
def _rows_md5(PA):
    """{game_id: 그 경기 타석 행 전체(열 이름 · 값)의 md5} — 행 순서는 (game_id, pa_no)로 고정(11-23)."""
    import hashlib
    import pandas as pd
    cols = sorted(map(str, PA.columns))
    X = PA.rename(columns=str)[cols].sort_values(["game_id", "pa_no"], kind="mergesort").reset_index(drop=True)
    rh = pd.util.hash_pandas_object(X.astype(str), index=False).to_numpy()
    head = "|".join(cols).encode()
    gid = X.game_id.astype(str).to_numpy()
    starts = [0] + [i for i in range(1, len(gid)) if gid[i] != gid[i - 1]] + [len(gid)]
    out = {}
    for a, b in zip(starts, starts[1:]):
        h = hashlib.md5(head)
        h.update(rh[a:b].tobytes())
        out[gid[a]] = h.hexdigest()
    return out


def _pitch_md5(R):
    """{game_id: 그 경기 공 한 줄 표(`_4_pitchseq.rows` — 타석 번호 · 던지기 전 카운트 칸 · 공 결과 칸) 내용의 md5} — 공 순서는 표 그대로(타석 안 투구 순), 경기 · 타석 순으로 고정(11-26)."""
    import hashlib
    import numpy as np
    import pandas as pd
    X = R[["game_id", "pa_no", "st", "cat"]].assign(game_id=R.game_id.astype(str)).sort_values(["game_id", "pa_no"], kind="mergesort").reset_index(drop=True)
    rh = pd.util.hash_pandas_object(X[["pa_no", "st", "cat"]].astype(str), index=False).to_numpy()
    gid = X.game_id.to_numpy()
    starts = [0] + (np.flatnonzero(gid[1:] != gid[:-1]) + 1).tolist() + [len(gid)] if len(gid) else [0]
    out = {}
    for a, b in zip(starts, starts[1:]):
        out[gid[a]] = hashlib.md5(rh[a:b].tobytes()).hexdigest()
    return out


def game_parts(PA, pitch=None):
    """`game_fp` 가 경기마다 잇는 재료 — (타석 행 md5 {game_id: md5}, 공 결과 칸 md5 {game_id: md5} 또는 pitch 를 안 주면 None).
    시즌과 무관(같은 타석표 · 같은 공 한 줄 표면 같은 값)이라, 여러 시즌의 `game_fp` 를 낼 때 한 번만 만들어 parts 로 넘김(11-27 사용자, 8번 ② E).
    커널에 기억하지 않음 — 부른 쪽이 그 타석표 · 공 한 줄 표와 같은 자리에서 만들어 들고 있다가 넘길 것(표를 바꾸면 다시 만들 것)."""
    return (_rows_md5(PA), None if pitch is None else _pitch_md5(pitch))


def game_fp(PA, season, pitch_dir=None, pitch=None, parts=None):
    """경기 자료 지문 {game_id: 지문} — 7번 9부 ① `FP_G`(10-27)와 같은 사슬.
    PA 의 다른 시즌(전년도 · 전전년도 …) 경기 전부의 지문 + 그 시즌 그 경기까지(날짜 · 경기 번호 순, 그 경기 포함) 경기 지문을 차례로 이어 붙인 해시.
    앞 경기 기록이 정정되면 그 경기와 그 뒤 경기만 지문이 바뀌고, 새 경기가 붙기만 하면 앞 경기 지문은 그대로.
    11-23 사용자 — 경기 지문 = 그 경기 타석 행 내용의 md5(`_rows_md5`). 예전에는 경기별 CSV 의 크기 + 수정 시각(`_1_auto.file_stamp`)이라
    1번이 내용이 같은 CSV 를 다시 쓰기만 해도 다시 계산됐음. pitch_dir 는 예전 호출과 맞추려고 남김(쓰지 않음).
    11-23 읽기 시험(3번 저장 타석표 282,187행): 같은 자료 → 같음 · 행 순서만 섞음 → 같음 · 2026 한 경기 한 행 → 그 경기부터 끝까지만 바뀜 ·
    2022 한 행 → 2026 지문 전부 바뀜.
    11-26 사용자(8번 ① K5) — pitch = 공 한 줄 표(`_4_pitchseq.rows`)를 주면 경기 지문에 그 경기 공 결과 칸도 넣음(공 하나씩 PITCH_SEQ 를 쓰는 엔진 —
    투구 결과만 정정돼도 그 경기부터 다시). 안 주면 예전과 같은 지문(3 · 7번은 그 노트북 점검 때).
    11-27 사용자(8번 ② E) — parts = 같은 PA · pitch 로 방금 낸 `game_parts(PA, pitch)`(주면 28만 줄 해시를 다시 하지 않음, 지문은 같음)."""
    import hashlib
    if parts is None:
        parts = game_parts(PA, pitch)
    elif (pitch is None) != (parts[1] is None):
        raise ValueError("game_fp — parts 는 같은 pitch 로 만든 `game_parts(PA, pitch)` 여야 합니다(공 한 줄 표를 준 쪽과 안 준 쪽이 섞임)")
    rows, pm = parts
    if pm is not None:
        rows = {g: f"{v}+{pm.get(g, '')}" for g, v in rows.items()}
    h = hashlib.md5()
    for g in sorted(PA.loc[PA.season != season, "game_id"].astype(str).unique()):
        h.update(f"{g}|{rows[g]};".encode())
    out = {}
    cur = PA[PA.season == season].drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    for g in cur.game_id:
        h.update(f"{g}|{rows[str(g)]};".encode())
        out[g] = h.hexdigest()[:16]
    return out


def ps_fp(PA_post, season, pitch_dir=None):
    """포스트시즌 경기 자료 지문 {game_id: 지문}(10-28 — 5번 12부 · 6번 0부 (2)). `game_fp` 와 같은 사슬:
    다른 시즌 포스트시즌 경기(교체 배율 · 구원 비율을 잼) 지문 + 그 시즌 포스트시즌 그 경기까지(날짜 · 경기 번호 순, 그 경기 포함)를 이어 붙인 해시.
    정규시즌 자료는 노트북 열쇠의 `kbo_all_regular.csv` 지문으로 따로 들어감. 11-23 — 경기 지문 = 그 경기 행 내용의 md5(`game_fp` 와 같음)."""
    import hashlib
    P = PA_post.assign(_s=PA_post.season.astype(str))
    rows = _rows_md5(PA_post)
    h = hashlib.md5()
    for g in sorted(P.loc[P._s != str(season), "game_id"].astype(str).unique()):
        h.update(f"{g}|{rows[g]};".encode())
    out = {}
    cur = P[P._s == str(season)].drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    for g in cur.game_id:
        h.update(f"{g}|{rows[str(g)]};".encode())
        out[g] = h.hexdigest()[:16]
    return out


def lu_fp(LU):
    """3번 10부 라인업 저장 열쇠의 원본 라인업 지문(10-28 사전점검 B-2) — f(game_id, game_date) → (그 날짜 전까지 LU 지문, 그 경기 LU 지문).
    라인업 계산이 LU 에서 보는 것: 자리 자격(`_4_season_lineup.eligibility`)과 예상 라인업(`expected_lineup`)은 날짜 < 그 경기,
    실제 자리 · 자리 보충은 그 경기 줄만. 예전 열쇠(LU 전체의 줄 수 · 코드 합 · 자리 합)는 원본 하나를 다시 받거나
    포스트시즌 경기가 붙기만 해도 전 경기(1,440 팀-경기 약 19시간)가 다시 돌았음."""
    import bisect
    import hashlib
    cols = list(LU.columns)
    L = LU.sort_values(cols, kind="mergesort").reset_index(drop=True)
    rows = L[cols].astype(str).agg("|".join, axis=1)
    by_game = {g: hashlib.md5("\n".join(r).encode()).hexdigest()[:16] for g, r in rows.groupby(L.game_id.astype(str))}
    days = rows.groupby(L["날짜"].astype(str))
    dates = sorted(days.groups)
    before, h = {}, hashlib.md5()
    for d in dates:
        before[d] = h.hexdigest()[:16]
        h.update("\n".join(days.get_group(d)).encode()); h.update(b"\0")
    last = h.hexdigest()[:16]

    def f(gid, date):
        d = str(date).replace("-", "")[:8]
        i = bisect.bisect_left(dates, d)
        return (before[dates[i]] if i < len(dates) else last, by_game.get(str(gid)))
    return f


# ============================================================ 2. 옮겨 쓰기(규칙에 안 걸리는 경기)
CARRY = []      # 묶음 목록 — 파일 끝에서 채움


def carry(folder, name, k, gid=None, key_of=None):
    """저장 파일 `name` 이 옮겨 쓰기 묶음에 해당하면(그 폴더 · 그 시각 안에 쓰였고 · 안 걸리는 경기 · 그 종류) 값은 그대로 두고
    열쇠만 새 열쇠로 바꿔 씀. 반환은 언제나 k(그대로 `SS.cached` 에 넘기면 됨).
    gid = 경기 번호(경기마다 저장), None = 시즌 통째 저장 하나. key_of(값) = 값에 따라 열쇠가 다를 때(3번 10부 자리 보충)."""
    path = os.path.join(folder, f"{name}.pkl")
    try:
        mt = os.stat(path).st_mtime
    except OSError:
        return k
    base = os.path.basename(os.path.normpath(folder))
    for b in CARRY:
        if base != b["폴더"] or not (b["때"][0] <= mt <= b["때"][1]) or not _data_ok(b):
            continue
        if gid is None:
            ok = name in b["통째"]
        else:
            ok = gid in b["경기"] and name.endswith(gid) and name[:-len(gid)] in b["앞"]
        if not ok:
            continue
        try:
            with open(path, "rb") as f:
                old = pickle.load(f)
            v = old["value"]
            nk = key_of(v) if key_of else k
            if old.get("key") != nk:
                with open(path + ".tmp", "wb") as f:
                    pickle.dump({"key": nk, "value": v}, f, protocol=4)
                os.replace(path + ".tmp", path)
                MOVED.append(name)
        except Exception:
            pass
        break
    return k


MOVED = []      # 이번 커널에서 옮긴 파일 이름(확인용)
_OK = {}


def _data_ok(b):
    """원본 자료가 그 묶음을 확인한 때와 같은지 — `kbo_all_regular.csv`(크기 · 수정 시각 초)와 `raw/` 경기 파일(그 시즌들 수 · 크기 합).
    다르면(1번 수집으로 기록이 바뀜) 옮기지 않고 다시 계산. 커널(프로세스)마다 한 번만 셈."""
    if b["이름"] not in _OK:
        ok = False
        try:
            import _paths
            st = os.stat(os.path.join(_paths.ROOT, "kbo_all_regular.csv"))
            seasons, n, size = b["자료"]["raw"]
            fs = [f for f in os.listdir(_paths.RAW) if f.endswith(".json.gz") and f[-12:-8] in seasons]
            ok = ((st.st_size, int(st.st_mtime)) == b["자료"]["kbo_all_regular.csv"] and
                  (len(fs), sum(os.path.getsize(os.path.join(_paths.RAW, f)) for f in fs)) == (n, size))
        except Exception:
            ok = False
        _OK[b["이름"]] = ok
    return _OK[b["이름"]]


RAW_MD5_DIR = "_자동_원본md5"        # 결과 폴더 아래 — 원본 파일마다 (크기 · 수정 시각) → 내용 md5 를 기억(바뀐 파일만 다시 읽음)


def _raw_scan(raw_dir, seasons):
    """그 시즌들 수집 원본의 [(파일 이름, 크기, 수정 시각 ns)] — 이름 순. 고르는 파일은 `_4_roster.raw_stamp` 와 같은 규칙.
    11-27 사용자(8번 ② I) — `ros_key` 가 원본 묶음(파일 수 · 크기 합)과 내용 md5 를 낼 때 파일마다 두 번 확인하던 것을 한 번으로.
    부를 때마다 새로 훑음(커널에 기억하지 않음 — 노트북을 켜 둔 채 원본이 바뀌어도 옛 값을 쓰지 않게)."""
    root = os.path.abspath(raw_dir)
    out = []
    for name in sorted(f for f in os.listdir(raw_dir) if f.endswith(".json.gz") and f[-12:-8] in seasons):
        st = os.stat(os.path.join(root, name))
        out.append((name, st.st_size, st.st_mtime_ns))
    return out


def raw_md5(raw_dir, seasons, scan=None):
    """그 시즌들 수집 원본(`raw/*.json.gz`) 내용의 md5 — 파일 이름 순으로 (이름 | 그 파일 md5)를 이은 해시 (11-26 사용자, 8번 ① K6).
    303MB 를 매번 다 읽지 않게 파일마다 (크기, 수정 시각) → md5 를 `결과/_자동_원본md5/raw_md5.pkl` 에 기억하고 크기 · 시각이 바뀐 파일만 다시 읽음.
    기억 파일이 없거나 깨졌으면 전부 다시 읽음(값은 같음). 고르는 파일은 `_4_roster.raw_stamp` 와 같은 규칙.
    scan = 방금 `_raw_scan(raw_dir, seasons)` 으로 훑은 목록(주면 다시 훑지 않음 — 같은 호출 안에서만 넘길 것)."""
    import hashlib
    import _paths
    mdir = os.path.join(_paths.OUT, RAW_MD5_DIR)
    mpath = os.path.join(mdir, "raw_md5.pkl")
    try:
        with open(mpath, "rb") as f:
            memo = pickle.load(f)
    except Exception:                                  # 기억 파일은 속도용 — 없거나 깨졌으면(어떤 오류든) 전부 다시 읽음, 값은 같음
        memo = {}
    if not isinstance(memo, dict):
        memo = {}
    root = os.path.abspath(raw_dir)
    h = hashlib.md5(); new = 0
    for name, size, mtime_ns in (_raw_scan(raw_dir, seasons) if scan is None else scan):
        fp_ = os.path.join(root, name)
        sig = (size, mtime_ns)
        e = memo.get(fp_)
        if e is None or e[0] != sig:
            with open(fp_, "rb") as f:
                e = memo[fp_] = (sig, hashlib.md5(f.read()).hexdigest())
            new += 1
        h.update(f"{name}|{e[1]};".encode())
    if new:
        tmp = f"{mpath}.{os.getpid()}.tmp"             # 노트북 둘이 동시에 써도 서로의 임시 파일을 안 건드리게
        try:
            os.makedirs(mdir, exist_ok=True)
            with open(tmp, "wb") as f:
                pickle.dump(memo, f, protocol=4)
            os.replace(tmp, mpath)
        except OSError as e:                           # 기억을 못 남겨도 md5 값은 맞음 — 다음에 다시 읽을 뿐이라 멈추지 않고 알리기만
            print(f"[원본 md5 기억 파일을 못 썼습니다 — 다음 실행 때 다시 읽음] {type(e).__name__}: {e}")
    return h.hexdigest()


def df_fp(df):
    """표 내용 지문(열 이름 · 값 전부, 줄 순서 그대로) 16자 — 불펜 모형 열쇠에 타석표 · 명단표 내용을 넣음(11-26 K6, 예전엔 줄 수 · 득점 합만).
    부를 때마다 계산(표 객체 기준 기억은 두지 않음 — 같은 객체의 값을 제자리에서 바꾸면 옛 지문이 나오므로, 사용자 11-26).
    열 하나씩 글자로 바꿔 해시(표 전체를 한꺼번에 바꾸면 메모리가 크게 오름). 줄 순서가 다르면 다른 지문(타석표 · 명단표는 만드는 순서가 정해져 있음)."""
    import hashlib
    import pandas as pd
    h = hashlib.md5("|".join(map(str, df.columns)).encode())
    for c in df.columns:
        h.update(pd.util.hash_pandas_object(df[c].astype(str), index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def ros_key(SS, RO, raw_dir, seasons, folder):
    """'경기별명단' 저장 열쇠 — 명단표 판 + 원본 묶음(파일 수 · 크기) + 원본 내용 md5(`raw_md5`, 11-26 K6 — 크기가 같은 정정도 잡음).
    예전 열쇠(10-17 `_4_roster.py` 파일 전체 + 같은 원본 묶음)로
    저장된 명단표는 만드는 코드(`build` · `game_roster`)가 그 뒤로 그대로라 한 번만 새 열쇠로 옮김(다시 읽는 약 400초 아낌).
    예전 파일은 `_bak/1024_roster/_4_roster.py` — 없으면 옮기지 않고 다시 읽음.
    11-26 사용자 — md5 를 더하기 전 열쇠로 저장된 명단표는 옮기지 않음(그 사이 같은 크기 정정이 있었는지 알 수 없음 → 전부 다시 읽음, 옛 파일은 `SS.cached` 가 덮어씀)."""
    scan = _raw_scan(raw_dir, seasons)                        # 11-27 (8번 ② I) — 원본 파일을 한 번만 훑어 묶음 · md5 둘 다에 씀
    stamp = (len(scan), sum(size for _, size, _ in scan))     # = `RO.raw_stamp(raw_dir, seasons)`(파일 수 · 크기 합)
    k = SS.key(code("_4_roster.build"), stamp, raw_md5(raw_dir, seasons, scan))
    path = os.path.join(folder, "경기별명단.pkl")
    try:
        import _paths
        bak = os.path.join(_paths.ROOT, "_bak", "1024_roster", "_4_roster.py")
        if os.path.exists(path) and os.path.exists(bak):
            with open(path, "rb") as f:
                old = pickle.load(f)
            if old.get("key") != k:
                with open(bak, "rb") as f:
                    k_old = SS.key(f.read(), stamp)
                if old.get("key") == k_old:
                    with open(path + ".tmp", "wb") as f:
                        pickle.dump({"key": k, "value": old["value"]}, f, protocol=4)
                    os.replace(path + ".tmp", path)
                    MOVED.append("경기별명단")
    except Exception:
        pass
    return k


# ------------------------------------------------------------ 10-24 묶음 — 1군 명단 0기록 선수에게도 확률(ROSTER_START, `_4_season_pit.RosterExtra`)
# 2026 LG 144경기 중 이 규칙을 켜고 꺼도 엔진이 보는 것이 완전히 같은 100경기(클라우드 10-24 — 그 경기 명단 · 출전 선수 확률,
# 리그 평균, 개인 · 구장 값 `_4_season_ind.extras` 비교). 나머지 44경기는 바뀜(다른 팀 명단 선수가 새로 확률을 받아 구장 배율이
# 바뀐 21경기 포함 — `park` 은 확률 있는 타자 × 투수의 지난 타석으로 셈). 시각 = 3번 10-23 22:39 실행 시작 ~ 10-24 수정 전(KST).
_UNAFF_1024 = frozenset("""
20260401HTLG02026 20260402HTLG02026 20260403LGWO02026 20260404LGWO02026 20260405LGWO02026 20260407LGNC02026
20260408LGNC02026 20260414LTLG02026 20260415LTLG02026 20260416LTLG02026 20260418LGSS02026 20260419LGSS02026
20260421HHLG02026 20260422HHLG02026 20260505OBLG02026 20260509LGHH02026 20260510LGHH02026 20260512SSLG02026
20260515LGSK02026 20260516LGSK02026 20260517LGSK02026 20260519LGHT02026 20260522WOLG02026 20260523WOLG02026
20260524WOLG02026 20260527LGLT02026 20260528LGLT02026 20260529HTLG02026 20260604LGKT02026 20260605LGNC02026
20260606LGNC02026 20260607LGNC02026 20260609SKLG02026 20260611SKLG02026 20260614LTLG02026 20260616LGHT02026
20260617LGHT02026 20260618LGHT02026 20260619OBLG02026 20260620OBLG02026 20260621OBLG02026 20260623SSLG02026
20260624SSLG02026 20260625SSLG02026 20260701LGWO02026 20260702LGWO02026 20260703HHLG02026 20260704HHLG02026
20260707LGSS02026 20260708LGSS02026 20260709LGSS02026 20260716KTLG02026 20260717KTLG02026 20260718KTLG02026
20260719KTLG02026 20260721NCLG02026 20260726LGHH02026 20260728WOLG02026 20260729WOLG02026 20260730WOLG02026
20260731LGOB02026 20260801LGOB02026 20260802LGOB02026 20260804LGSK02026 20260811LGWO02026 20260812LGWO02026
20260813LGWO02026 20260814SKLG02026 20260815SKLG02026 20260816SKLG02026 20260818KTLG02026 20260819KTLG02026
20260820KTLG02026 20260821LGHH02026 20260823LGHH02026 20260826NCLG02026 20260827NCLG02026 20260829LGLT02026
20260901LGOB02026 20260902LGOB02026 20260904SSLG02026 20260905SSLG02026 20260906SSLG02026 20260908WOLG02026
20260912LGSS02026 20260913LGSS02026 20260915LGNC02026 20260916LGNC02026 20260926LGHT02026 20260929LGSK02026
20260930LGSK02026 20261001LGSK02026 20261003HTLG02026 20261004HTLG02026 20261005HTLG02026 20261006NCLG02026
20261007OBLG02026 20261009LGLT02026 20261010LGLT02026 20261012LGHT02026
""".split())

CARRY.append({
    "이름": "10-24 ROSTER_START",
    "폴더": "_자동_3_season_sim",
    "때": (1792762740.0, 1792805400.0),        # 2026-10-23 22:39 ~ 2026-10-24 10:30 KST
    "앞": ("확률B복기_", "확률A복기_", "명단복기_", "복기_", "확률B선발구간_", "불펜맞대결_", "확률B라인업_"),
    "경기": _UNAFF_1024,
    "자료": {"kbo_all_regular.csv": (294954963, 1791812842), "raw": (("2024", "2025", "2026"), 2197, 187110949)},   # 10-24 확인 때 원본
    "통째": ("엔진기준득점",),                 # 시즌 통째 저장 — 10-24 클라우드에서 144경기 다시 계산해 한 글자도 같음
})

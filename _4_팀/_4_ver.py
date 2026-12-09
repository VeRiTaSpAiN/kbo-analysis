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

import _1_auto as AUTO          # 12-05 사용자 답 4 · 12-04 13번 — 손 판 옆 자동 코드 지문(`own_hash`). `_1_auto` 는 표준 라이브러리만 import(순환 없음)

# ============================================================ 1. 모듈 판
MOD = {
    "_4_season_sim": "12-05 v2",      # 12-05 사용자 답 ⑥ ⑦ — 불확실 끝내기 결과 비움 · 넣는 끝내기 끝 상태(`_3_walkoff.end_state`) (그 전 12-05 v1: 12-05 사용자 — 숨은 번트 1등급 188건 선수 확률에서 뺌(`_3_hidden_bunt`) · 번트 칸 넷 · 기록표 희생번트 칸 (그 전 12-04 v1: 12-04 사용자 8 · 13 — 타석 도중 투수 교체 타석(`도중교체`)을 투수 입력(`_counts` 투수 열쇠)에서 뺌 · 2-1 연속 볼 고의4구 = 볼넷(임시 `IBB_21_BB`) · 끝내기 = `_3_walkoff`(`끝내기` 칸) · 타석표 이름표에 `_1_outcomes` · `_3_kbo_offense` · `_2_rule1202` · `_3_walkoff` · 구장 이름 계산 지문 (그 전 12-02 v1:      # 12-02 사용자 — 기록 투수(`PIT_KEY` — 투수 벡터 · 맞대결) · 2-0 · 3-0 · 3-1 고의4구 = 볼넷(`IBB_AS_BB`) · 구장 이름(옛 대전 · 한밭 = 한밭, 새 구장 = 대전 볼파크) (그 전 12-01 v1: 12-01 명단 열쇠 · 단계별 명단 묶음 — 그 날짜 전 손 표(날짜 재료 `V['hands']` — 시뮬 …)))
    "_4_season_pit": "12-04 v1",      # 12-04 사용자 8 · 9 — 역할 · 묶음 비율에서 도중 교체 타석 뺌 · 아시아쿼터 타자 = 외국인 묶음 기준점(설정 ASIA_BAT_AS_FOREIGN) (그 전 12-02 v1:      # 12-02 사용자 — 투수 결과 · 묶음 기준점을 기록 투수로 (그 전 12-01 v3: 12-01 v3 — 역할 `ROLE_ANY`('합침' — 역할 모르는 기록 없는 투수의 출발점 = 선발 ·  …)
    "_4_season_run": "12-05 v2",      # 12-05 사용자 답 ⑥ ⑦ — 주루 기회 끝내기 새 원칙(`_3_walkoff.opp_marks`) (그 전 12-05 v1: 12-05 사용자 — 희생 번트 규칙(BUNT_RULE) · 무기록 대주자 무조건 번트 없앰 (그 전 12-04 v1: 12-04 사용자 8 — 주루 기회(`opps_by_date`)에서 끝내기 타석(`_3_walkoff`) 뺌 (그 전 12-02 v1:      # 12-02 — 고의4구 항목(`_3_baserun_actual` ibb: 2-0 · 3-0 · 3-1 은 거르기 아님)이 바뀜 · 사본 검사 줄(새 다시 계산 없음 — 1번 새 CSV 로 어차피 전부) / 그 전 11-30 v2:      # 11-30 엔진 수정 묶음 — 주루 기회에서 '경기째' 경기 뺌 · 투구 수를 뽑을 때 공 하나씩 재료가 없으면 멈춤(옛 표본 길은 OLD_PITCH 만) · 11-30 고의4구 = 늘 0구(`_npc`, 예전엔 평소 투구 수를 더함 — 난수 순서가 바뀜) · 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-14 책임 주자(X['resp']) — 투수 기록 배열이 NO + 5 칸(끝 칸 = 책임 주자 기준 실점) · 11-14 `_steal2` 점수 차별 시도 배율(X['sb_diff']) · 11-14 주루 · 작전 새 규칙(설정으로 켬 — 발 묶음 배율 · 땅볼 3루 주자 팀+개인 · 도루 5시즌 · 1·3루 도루 · 3루 도루 아웃 수 · 6점 차 도루 금지 · 고의4구 규칙 · 대주자; 끄면 예전과 같음) · 11-12 복기 — 똑같은 상황이면 실제 결과 · 타구 × 24상황 표(BALL24) · 11-11 상황 배율(X['ctx'] — 주자 × 아웃 · 선발 바퀴, `_cum_ctx`) · 11-10 가능 타구 — 전이에 타자 타구 승산비(X['bat_adv']) · 복기 타구 성질(prop)))
    "_4_season_ind": "12-05 v1",      # 12-05 사용자 — 희생 번트 규칙 재료(`bunt_rule` · `bunt_prob`) · 고의4구 방식(IBB_MODE 승산 · 곱상한) (그 전 12-04 v1: 12-04 사용자 8 — 개인 좌우 투수 쪽에서 도중 교체 타석 뺌 (그 전 12-02 v1:      # 12-02 사용자 — 고의4구 규칙에 '말 9회 이후 동점 1·3루' 칸(`q13`) (그 전 12-01 v1: 12-01 명단 열쇠 — 경기 자료 지문에 붙이는 그 경기 몫(`game_marks` · `day_marks …))
    "_3_speed_group": "11-27 v1",     # 11-27 발 묶음 = 날짜별 B2(`by_date`) — 설정 SPEED_GROUP 값(`SG.stamp()` = `SG.VERSION`)이 저장 열쇠에 들어감. 방식을 고치면 VERSION 과 같이 올림
    "_3_pinch_run": "12-01 v1",       # 12-01 대주자 확률표 · 횟수표를 쓰는 시즌마다 '그 시즌 전까지' 기록으로(`PRN.load(시즌)`) — 그 전 11-27 v1: 재료의 발 묶음이 날짜별. 설정 PINCH_RUN 값(`PRN.stamp()` = 두 CSV 지문 + `SG.VERSION`)
    "_4_live": "12-01 v1",     # 12-01 `last_game` · `slot_most` · `predict_lineup` · `rotation` 에 before(그 날짜 전 타석만) — 안 주면 예전과 같음
    "_4_pen_pick": "12-01 v1",        # 12-01 투수 손 표 `hp_of(시즌, 날짜)`(모형 맞춤 · 상황 표는 그 등판 날짜 전 타석만) · 예측 때는 날짜 재료의 손 표(`hp_at`) · 모형 열쇠의 선 쪽 고정 = 맞추는 시즌 범위(`key_of`) · `review_game` 단계(경기 전 두 방식 = ② 재료 `SS.pre_state`, 설정 STAGE 1 이면 ① 굴림 — 저장 이름 '…전날_경기') · 11-30 엔진 수정 묶음 — 등판 투구 수 = 실제 던진 공(기록판) · 손 표는 그 시즌 이하(`hands_upto`) · 모형 맞춤 · 상황별 등판 몫에서 엔진 제외 등판 뺌 · 11-17 PEN_SITU "역할7"(상황 일곱 칸) · PEN_3DAY(3연투 팀 규칙) 추가 — 설정을 켜야 바뀜(꺼 두면 예전과 같아 판 그대로) · 11-17 포스트시즌 불펜 보정(X['ps_pen'] — 새 엔진만) · 맞춤 걸음 줄이기(실제 명단 2024 · 25 · 26 맞춤은 비트까지 같음 — 판 그대로)
    "_4_pitchseq": "12-02 v1",        # 12-02 검토 — 볼넷으로 센 고의4구 타석도 공 한 줄 표에서 뺌 / 그 전 12-01 v1:        # 12-01 사용자 — 공 한 줄 표에 '투구수만' 타석의 공을 다시 넣음(퇴장 전까지 던진 공은 성향 재료) · 11-30 엔진 수정 묶음 — 공 한 줄 표에서 엔진 제외 줄(경기째 · 등판전부) 뺌 · 11-17 공 하나씩(PITCH_SEQ) — 설정 PITCH_SEQ 가 저장 열쇠(cfg)에 들어감
    "_4_ps_new": "11-30 v2",          # 11-30 엔진 수정 묶음 — 강판 투구 수 = 시작투구 + 끝투수투구 + 도중투구 · X 없이는 멈춤 · 손 표 그 시즌 이하 · 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-25 `test_games` 줄에 선발책임실점(책임 주자 9.16) · 투수 기록 PLOG_COLS · 11-17 포스트시즌 새 엔진(3번 엔진 + 포스트시즌 보정 — 5번 3 · 5부 · 6번 0부)
    "_4_roster": "12-02 v1",     # 12-02 구단 이름 '키움' → '히어로즈'(사전 값) · 등록 말소 기록의 옛 이름은 바꿔 받음 · 12-01 `Entries` 단계(`staged(1)` — 그 팀 직전 경기 명단 · 당일 결장 안 씀) · `apply_moves(stage=1)` 전날까지 줄만 · `today(stage=1)`
    "_4_roster.build": "12-02 v1",    # 12-02 구단 이름 '키움' → '히어로즈'(사전 값) — 옛 '경기별명단' 저장분(팀 칸 '키움')을 안 읽게 · 경기별 1군 명단표(`build` · `game_roster`) — 3 · 8번이 같은 저장 파일 '경기별명단'
    "_4_season_lineup": "12-02 v1",   # 12-02 구단 이름 '키움' → '히어로즈'(사전 값) · 12-01 타자 벡터 · 불펜 섞기 무게의 손 = 날짜 재료의 그 날짜 전 손 표(`SS.hands_of`) · 11-27 스위치히터를 엔진과 같게 — 타자 벡터의 선 쪽 = 선 쪽 고정 표 → 투수 반대쪽(`SS.side_of`), 불펜 섞기 무게 = 고정된 쪽 또는 좌타 몫 0.72(`SS.SWITCH_L`, 예전 (L + R) ÷ 2) · 'side' 칸이 없으면 멈춤
    "_4_lineup_exact": "10-24 v1",
    "_4_par_games": "11-25 v1",       # 11-25 5번 5부 동시 계산 줄에 선발책임실점
    "_4_base_runs": "11-26 v1",      # 11-26 판만 올림(11-25 밤 '실책성 송구' 안타 = 안타 그대로 · 밀려 가는 진루만으로 나눔) · 11-25 타격방해는 그 타석부터 지움 · 파울 플라이 포구 실책 타석 = 파울 플라이 아웃 · '포구 실패' 안타 = 아웃 · 안내문(종류 7)은 사건으로 안 봄 · 투수별 실책 뺀 실점(`pit_out` · `pit_rows`, 책임 주자 9.16) · 11-14 직접 수정 타석은 사용자가 정한 끝 상황 그대로(`_direct`) · 11-08 지울 사건 '견제' → '견제사'(투수 견제 도루실패는 그대로)
    "_4_starter_window": "11-26 v1",  # 11-25 `base_parts` 가 `_4_base_runs.pa_outcome` 을 같이 씀(파울 플라이 포구 실책 · '포구 실패' 안타 · 타격방해)
    "_4_starter_check": "11-30 v2",      # 11-30 엔진 수정 묶음 — 실제 선발 투구 수 = 끝투수투구 + 도중투구(그 투수가 던진 공)
    "_4_relief_matchup": "12-05 v1",    # 12-05 사용자 — 구원 점검 고리에 번트 규칙(엔진과 같음) (그 전 11-30 v1: 11-30 판만 올림(`RunSim._npc` 고의4구 0구를 따라 등판 투구 수가 바뀜 — 파일은 그대로) · 11-25 `half_cums` 가 `_4_base_runs.pa_outcome` 을 같이 씀 · 11-14 `outing` 이 `_steal2` 에 이닝을 넘김(점수 차별 도루 시도) · 11-14 — 주루 · 작전 새 규칙을 불펜 맞대결에도(1·3루 도루 · 3루 도루 아웃 수 · 점수 차 도루 금지 · 고의4구 규칙 — 엔진 X 에 켜져 있을 때만) · 상황 배율(CTX_MULT)도 타석 확률에)
    "_4_season_checks": "10-24 v1",
    "_4_mirror": "11-26 v1",          # 10-28 사전점검 B-2 — 8번 거울 열쇠(예전 `PP._src` · `PP._sim_src()` 함수 글자 그대로 → 주석에도 4시간)를 판 번호로
    "_4_league": "12-02 v1",          # 12-02 구단 이름 '키움' → '히어로즈'(사전 값) · `ALL_TEAMS` · 12-01 상대 불펜 무게의 투수 손 · 선발 상대 타자 벡터의 손 = 날짜 재료의 그 날짜 전 손 표(`PP.hp_at` · `SS.hands_of`) · 11-30 엔진 수정 묶음 — 상대 불펜 무게의 투수 손 표를 그 시즌 이하로(`B.hp_of`) ·          # 10-28 — 3번 7부 (2) 예상 라인업 일치(`lineup_match`) 저장. 10부 (2) `season_replay` 는 따로 `REPLAY_VER`
    "_4_live_ind": "12-01 v3",        # 12-01 v3 — 임시 투수 역할 빈칸: 외국인 선발 · 그 밖(아시아쿼터 포함)은 역할 모름(`SP.ROLE_ANY` 선발 · 구원 합친 값 — 예전: 구원) / 12-01 v2 — 임시 투수 역할 기본값: 외국인 선발 · 아시아쿼터 구원(예전: 아시아쿼터도 선발) / 12-01 — 판 표에 처음 넣음(7번 날짜별 장부의 엔진판 글자용 — `play` · `Temp` · `now_extra`). 다른 저장 열쇠에는 안 들어감
    "_4_day": "12-05 v1",      # 12-05 사용자 답 ⑰ ⑯ — ② 더블헤더 앞 경기 명단 · ③ 외국인 번트 알림 (그 전 12-04 v1: 12-04 사용자 11 — 엔진판(`version`)에 모듈 일곱 더함 (그 전 12-03 v2:      # 12-03 v2 열셋째 사용자 — 경기 전 1군 명단(`_4_daylist`): ② = 그날 받은 명단이 정본 · ① = 그 팀 마지막 경기 날 받은 명단 + 그 뒤 등록 · 말소 · 받기 실패 · 등록말소와 다름 · 엑셀 알림 (그 전 12-03 v1: 12-03 사용자 — ① ② 그날 1군 검사(선수명단 CSV `LIST_CSV` · 기록 사슬 — `_4_roster27.day_check`: 포수 1 · 투수 10 · 타자 9 미만 · 코드 없음 · 같은 코드 둘이면 멈춤, 나머지 알림) (그 전 12-02 v2: 12-02 사용자 — 일정 표 구장 칸을 날짜로(`VER.park_name`) · 배율 표에 없는 구장 멈춤 글에 실측 · 크기 (그 전 12-02 v1: 12-02 장부 칸(견준시각 · 구장 · 구장대조 · 첫공시각) · 배율 표에 없는 구장이면 실전 멈춤 ·  …))
    "_4_daylist": "12-05 v1",  # 12-05 — `team_ent(dh=)` (그 전 12-04 v1: 12-04 사용자 16 — 판 올리기 잊음(12-03 고친 것) (그 전 12-03 v1:  # 12-03 열셋째 사용자 — 날짜별 7번 경기 전 1군 명단 받기 · 출전 가르기 · 명단 CSV · 월별 엑셀 쓰기 · 되읽기(7번 날짜별 장부의 엔진판 글자에만 들어감))
    "_4_lineup_tier": "10-29 v1",     # 10-29 — 단계별 최적 라인업(사용자 명단 · 세 단계 · 같은 seed) — 3번 10부 (3) · 7번 6부 ①
    # 10-28 사전점검 B-2 — 5번 12부 · 6번 0부 (1-2) · (2) 포스트시즌 엔진(예전 열쇠 = 모듈 파일 전체 → 주석 한 줄에도 1시간)
    "_4_ps_sched": "11-30 v2",        # 11-30 엔진 수정 묶음 — 등판 표 투구 = 실제 던진 공 · '나올 확률' 표와 교체 배율에서 엔진 제외 줄 뺌 · 강판 투구 수 새 칸 · 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-25 경기마다 투수 기록에 끝 칸 '책임실점'(PLOG_COLS)
    "_4_ps_bullpen": "11-30 v1",      # 11-30 판만 올림(`RunSim._npc` 고의4구 0구를 따라 등판 투구 수가 바뀜 — 파일은 그대로)
    "_4_ps_review": "12-04 v1",       # 12-04 사용자 16 — 판 올리기 잊음(11-26 고친 것이 판에 안 들어갔을 수 있음 — 5 · 6번 복기 다시 계산) (그 전 10-28 v1)
    "_4_ps_forecast": "12-02 v1", # 12-02 구단 이름 '키움' → '히어로즈'(사전 값)
    "_4_ps_pull": "11-30 v2",          # 11-30 엔진 수정 묶음 — 선발 교체 맞춤에서 엔진 제외 줄 뺌 · 강판 투구 수 새 칸 · 11-26 강판 투구 수 칸 — 역할별 두 겹(넓은 칸 선발 2구 · 구원 1구, 잔 칸 선발 5구 · 구원 3구) · 당김 선발 160 · 구원 30(`SS.pull_v`) · 11-04 포스트시즌 운용 규칙(선발 교체 3칸 · 마무리 · 불펜 묶음) — 5번 23부 시험 · 5번 12부 · 6번
    "_4_ps_rule": "11-30 v2",      # 11-30 엔진 수정 묶음 — PostSeason 틀을 재료(엔진 제외 줄 뺌)와 흐름으로 나눔
    "_4_ps_vectors": "12-02 v1",      # 12-02 사용자 — 포스트시즌 벡터 복사본도 기록 투수
    "_4_alt_park": "11-28 v1",        # 11-28 7번 점검 — 2027 잠실 대체구장(`rename` · `prior` · `add`, CORNER_HR · HR_MULT · SINCE) — 7번 8 · 9부 열쇠에(`VER.code("_4_alt_park")`), 값을 고치면 판을 올림
    "_4_postseason": "12-02 v2",      # 12-02 사용자 — 옛 길 결과 세기를 기록 투수(`_rpc`) · `_3_backtest` 고의4구 볼넷 (그 전 12-02 v1: 12-02 구단 이름 '키움' → '히어로즈'(사전 값) · 11-25 `ps_entries` — 사용자가  …)
}


# ============================================================ 구장 이름 (12-02 사용자)
#   원문 '대전' 글자 하나에 옛 구장(2022 ~ 23)과 새 구장(2025-03-28 ~)이 같이 붙어 있음 — 원문에 가를 칸이 없어 날짜로 가름.
#   옛 '대전' 과 '한밭'(2024 — KBO 공식 페이지는 2022 한화 홈경기도 '한밭') = 같은 옛 이글스파크 → '한밭' 하나로.
#   새 구장(한화생명 볼파크) → '대전 볼파크'. 청주는 따로 그대로.
#   부르는 곳: 엔진 타석표(`_4_season_sim.pa_table`) · 9 · 10 · 11번 타석표(`_4_adjusted.pa_records`, 12-02) · 4번 구장 계수 재료(`_4_goal100.pa_tables`) · 7번 날짜별 일정 표 구장 칸(`_4_day`).
DAEJEON_NEW_FROM = "2025-03-28"      # 새 구장 첫 경기(옛 구장 마지막 경기 2023-10-16 — 겹침 없음). 이 규칙을 고치면 `_4_season_sim` · `_4_day` 판을 올림. 9 · 10 · 11번 타석표 저장 열쇠는 `_4_adjusted` 파일 지문이라 이 파일만 고치면 안 바뀜 → 그때 `_4_adjusted` 도 같이 고쳐 열쇠를 바꿈(12-02 검토)


def park_name(stadium, date):
    """그 날짜 경기의 분석용 구장 이름 — '대전' 만 바꿈(날짜 앞 = '한밭', 그날부터 = '대전 볼파크'), 나머지(빈 값 포함)는 그대로."""
    if stadium != "대전":
        return stadium
    if len(str(date)) < 10 or str(date)[4] != "-":                # 12-02 검토 — 날짜를 못 읽으면 조용히 새 구장으로 가지 않게 멈춤
        raise ValueError(f"구장 '대전' 경기의 날짜를 못 읽음: {date!r}")
    return "대전 볼파크" if str(date)[:10] >= DAEJEON_NEW_FROM else "한밭"


def park_names(stadiums, dates):
    """`park_name` 을 줄마다 — 타석표 칸(구장 · 날짜)을 받아 목록으로."""
    return [park_name(s, d) for s, d in zip(stadiums, dates)]


# ============================================================ 기록 투수로만 나오는 코드 — 알림 한 줄 (12-02 사용자)
#   그 시즌 타석표에서 기록 투수(`rec_pitcher_code`, 규칙 9.16⒣)로는 나오는데 타석을 끝낸 던진 투수(`pitcher_code`)로는 한 번도 안 나오는 투수.
#   역할(선발 · 구원) · 던지는 손 · 누계 이닝은 던진 투수 흐름으로 찾으므로 이런 코드는 못 찾고 그 자리의 기본값으로 계산됨(자리마다 다름).
#   멈추지 않고 알림만(사용자 12-02). 부르는 곳: 타석표를 만드는 두 곳(`_4_season_sim.pa_table` · `_4_adjusted.pa_records`) — 저장된 타석표를 읽을 때는 안 찍힘.
def rec_only_note(seasons, thrown, rec, names):
    """줄마다 (시즌, 던진 투수 코드, 기록 투수 코드, 기록 투수 이름) → 알림 글 한 줄, 없으면 None. 계산에는 안 씀(알림만)."""
    t, r, nm = {}, {}, {}
    for s, a, b, n in zip(seasons, thrown, rec, names):
        s = str(s)[:4]
        if a == a:                                             # 빈 값(NaN)이 아닌 것만
            t.setdefault(s, set()).add(int(a))
        r.setdefault(s, set()).add(int(b))
        nm[int(b)] = n
    only = [(s, c) for s in sorted(r) for c in sorted(r[s] - t.get(s, set()))]
    if not only:
        return None
    return (f"  알림 — 그 시즌에 기록 투수로만 나오는 투수 {len(only)}명(타석을 끝낸 적이 없어 역할 · 손을 못 찾음 → 기본값으로 계산): "
            + " · ".join(f"{s} {nm[c]}({c})" for s, c in only[:20]) + (" …" if len(only) > 20 else ""))


# ============================================================ 선 쪽 고정 표 (11-26 사용자 — 스위치히터가 기사로 확인된 기간 동안 한쪽 타석에만 선 경우)
SIDE_FIX_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "판정표", "선쪽고정.csv")
_SIDE_FIX = {}


def side_fix_stamp(start=None, end=None):
    """선 쪽 고정 표 지문(없으면 빈 글자). 인수 없이 부르면 표 파일 전체의 지문(표를 다시 읽을지 가르는 데 · 커널 안 임시 재료 구분에 씀).
    12-01 사용자 — start · end(YYYY-MM-DD, 끝일 포함)를 주면 **그 기간과 겹치는 줄만**의 지문(겹치는 줄이 없으면 빈 글자).
      저장 열쇠에는 이쪽을 넣음: 모형 열쇠 = 맞추는 시즌 범위(`side_fix_span`), 통째 저장 = 그 시즌 범위, 경기 = 그 경기 몫(`game_extra`).
      예전에는 `code()` 가 엔진 판마다 표 전체 지문을 붙여, 한 줄을 고치면 표와 무관한 저장(4번 등)까지 전부 다시 계산됐음."""
    import hashlib
    if start is None and end is None:
        try:
            with open(SIDE_FIX_CSV, "rb") as f:
                return hashlib.md5(f.read()).hexdigest()[:12]
        except FileNotFoundError:
            return ""
    if start is None or end is None:
        raise ValueError("side_fix_stamp — start · end 는 둘 다 주거나 둘 다 비움")
    a0, b0 = str(start)[:10], str(end)[:10]
    rows = sorted(r for r in side_fix() if r[1] <= b0 and a0 <= r[2])
    return hashlib.md5(repr(rows).encode()).hexdigest()[:12] if rows else ""


def side_fix_span(seasons):
    """그 시즌들(앞 네 글자 — '2026' · '2026P' 모두)의 첫 해 1월 1일 ~ 끝 해 12월 31일과 겹치는 선 쪽 고정 줄의 지문(12-01) — 시즌 범위로 만드는 저장(불펜 모형 · 시즌 통째)의 열쇠용."""
    ys = sorted(int(str(s)[:4]) for s in ([seasons] if isinstance(seasons, (str, int)) else seasons))
    if not ys:
        raise ValueError("side_fix_span — 시즌이 비어 있음")
    return side_fix_stamp(f"{ys[0]}-01-01", f"{ys[-1]}-12-31")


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


def progress(done, total, label=""):
    """긴 반복문의 진행 알림(11-30 사용자 — 실행 시간 규칙: 도는 중에 '끝날 예상'을 다시 계산하고 멈추는 선을 넘으면 경고 줄 + `결과/_실행알림.csv`).
    노트북이 시간 기록(`_1_eta`)을 켰을 때만 그쪽으로 넘김 — 엔진 모듈이 `_1_eta` 를 import 하지 않게 여기서 이어 줌. 계산 결과 · 저장 열쇠와 무관하고 오류는 삼킴."""
    import sys
    m = sys.modules.get("_1_eta")
    if m is not None and hasattr(m, "progress"):
        try:
            m.progress(done, total, label)
        except Exception:
            pass


# ============================================================ 엔진 제외 판정표 (11-30 사용자 — 배우는 재료에서 뺄 경기 · 등판)
# `판정표/엔진제외_경기등판.csv` 칸 = 경기 · 팀 · 투수코드 · 뺄범위 · 이유 · 판단한날.
#   뺄범위: 경기째(그 경기 타석 전부 — 팀 · 투수코드는 빈칸) · 등판전부(그 경기 그 투수 타석 전부) · 투구수만(타석 결과는 남기고 투구 수 · 강판 재료에서만)
#           · 안뺌(봤지만 빼지 않기로 한 등판 — 자동으로 찾은 것과 맞춰 보는 검사에서 '이미 판단함'으로 침).
#   타석표를 만들 때 한 번만 읽어 `엔진제외_범위` 칸에 붙임(`_4_season_sim.pa_table`). 흐름 계산(피로 · 연투 · 명단 · 등판 횟수 · 손 표)에는 모든 줄이 남음.
#   내용 지문은 타석표 코드 지문 `_4_season_sim.code_hash()` 에 들어감 — 표를 고치면 타석표와 그 뒤 저장이 다시 계산됨(손으로 바꾸는 설정 칸 없음).
EXC_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "판정표", "엔진제외_경기등판.csv")
EXC_COLS = ("경기", "팀", "투수코드", "뺄범위", "이유", "판단한날")
EXC_NONE, EXC_GAME, EXC_APP, EXC_PITCH = "안뺌", "경기째", "등판전부", "투구수만"
EXC_KINDS = (EXC_NONE, EXC_GAME, EXC_APP, EXC_PITCH)
_EXC = {}


def _exc_file_md5():
    """판정표 파일 바이트의 md5(다시 읽을지 가르는 데만 씀). 파일이 없으면 멈춤(없는 채로 넘어가면 뺄 경기 · 등판이 조용히 재료에 들어감)."""
    import hashlib
    try:
        with open(EXC_CSV, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:12]
    except FileNotFoundError:
        raise FileNotFoundError(f"엔진 제외 판정표가 없습니다: {EXC_CSV}") from None


def exc_stamp():
    """엔진 제외 판정표의 **뜻** 지문 — 실제로 빼는 줄(경기째 경기 · 등판전부 / 투구수만 등판)만 정렬해 해시. 저장 열쇠에는 이 값을 넣음.
    이유 · 판단한날 글자를 고치거나 '안뺌' 줄을 더하는 것으로는 안 바뀜(그런 수정에 타석표부터 몇 시간 다시 계산하지 않게) — 뺄범위가 바뀌면 바뀜."""
    import hashlib
    t = exc_table()
    rows = sorted([(g, "", EXC_GAME) for g in t["games"]] + [(g, str(p), k) for (g, p), k in t["apps"].items() if k != EXC_NONE])
    return hashlib.md5(repr(rows).encode()).hexdigest()[:12]


def exc_table():
    """엔진 제외 판정표 → {"games": {경기: 줄 번호}, "apps": {(경기, 투수 코드): 뺄범위}}. 형식이 틀리면 어느 줄이 왜 틀렸는지 찍고 멈춤."""
    st = _exc_file_md5()
    if _EXC.get("st") != st:
        import csv
        import datetime
        with open(EXC_CSV, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if not rows or tuple(c.strip() for c in rows[0]) != EXC_COLS:
            raise ValueError(f"엔진제외_경기등판.csv — 머리줄은 {','.join(EXC_COLS)} 이어야 합니다: {rows[0] if rows else '(빈 파일)'}")
        games, apps, bad = {}, {}, []
        for n, r in enumerate(rows[1:], 2):
            if not any(c.strip() for c in r):
                continue
            if len(r) != len(EXC_COLS):
                bad.append(f"{n}줄 — 칸 수 {len(r)}(여섯 칸이어야 함 · 이유에 쉼표가 있으면 따옴표로 감쌈): {r}"); continue
            g, team, pc, kind, why, day = (c.strip() for c in r)
            try:
                datetime.date.fromisoformat(day)
            except ValueError:
                bad.append(f"{n}줄 — 판단한날은 YYYY-MM-DD: {day!r}"); continue
            if not g or kind not in EXC_KINDS or not why:
                bad.append(f"{n}줄 — 경기 · 이유는 비울 수 없고 뺄범위는 {' / '.join(EXC_KINDS)} 중 하나: {r}"); continue
            if kind == EXC_GAME:
                if team or pc:
                    bad.append(f"{n}줄 — 경기째는 팀 · 투수코드를 비움: {r}"); continue
                if g in games:
                    bad.append(f"{n}줄 — 같은 경기가 두 번({games[g]}줄): {g}"); continue
                games[g] = n
            else:
                if not team or not pc.isdigit():
                    bad.append(f"{n}줄 — {kind} 줄은 팀과 투수코드(숫자)가 있어야 함: {r}"); continue
                if (g, int(pc)) in apps:
                    bad.append(f"{n}줄 — 같은 경기 · 같은 투수가 두 번: {g} {pc}"); continue
                apps[(g, int(pc))] = kind
        both = sorted({g for g, _ in apps} & set(games))
        if both:
            bad.append(f"경기째로 뺀 경기에 등판 줄이 또 있음(둘 중 하나만): {both}")
        if bad:
            raise ValueError("엔진제외_경기등판.csv 형식이 틀렸습니다:\n  " + "\n  ".join(bad))
        _EXC.update(st=st, games=games, apps=apps)
    return {"games": _EXC["games"], "apps": _EXC["apps"]}


def _bunt_table_stamp():
    """`_4_팀/_4_bunt_rule.csv`(희생 번트 배율표) 내용 md5 앞 12자 — 없으면 ''(파일이 없는 옛 판과 같음)."""
    import hashlib
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_4_bunt_rule.csv")
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        return " · 번트표 " + hashlib.md5(f.read()).hexdigest()[:12]


def code(*mods):
    """저장 키에 넣을 판 — 모듈(또는 MOD 이름)들의 ((이름, 판), …). None 은 건너뜀. MOD 에 없는 이름은 오류(빠뜨리지 않게)."""
    out = []
    for m in mods:
        if m is None:
            continue
        n = m if isinstance(m, str) else m.__name__
        out.append((n, MOD[n] + (_bunt_table_stamp() if n == "_4_season_ind" else "")))      # 12-05 리뷰 — 번트 배율표 내용도 엔진 판에(CSV 를 고치면 저장 열쇠가 바뀜)
    return tuple(out)      # 12-01 사용자 — 선 쪽 고정 표 지문을 엔진 판에 자동으로 붙이던 것(11-26)을 뺌. 표를 읽는 저장만 열쇠에 직접 넣음(`side_fix_stamp(시작, 끝)` · `side_fix_span` · `game_extra`)


# ============================================================ 1-1. 설정 열쇠 (12-05 사용자 답 4 · 12-04 15번 '이름표를 정확하게')
#   감쇠 규칙(타자 BAT_RULE · 투수 PIT_RULE = '감쇠')에서는 아래 여덟 값이 계산에 닿지 않음(`_4_season_sim.vectors` 감쇠 갈래 ·
#   `_4_season_pit.pit_vectors` 감쇠 갈래 · 투수 벡터는 역할 리그(PIT_LEAGUE '역할…') 또는 포스트시즌 3번 규칙(VEC_RULE '3번')에서 통째로 덮어씀 ·
#   기록 없는 타자 집단 출발(BAT_NEW_START) 이 켜져 있으면 `_4_par_games.newbat_codes` 도 K_NEW · MIN_CUR_PA 를 안 씀) → 그 값만 바꿔도 다시 계산하지 않게 열쇠에서 뺌.
#   8번 코드 셀 1 `KEY_SKIP`(11-26)과 같은 판정. 엔진에 넘기는 설정(cfg)에서는 지우지 않음(열쇠에서만). 규칙이 하나라도 다르면 빼지 않음.
UNUSED_UNDER_DECAY = ("K_BAT", "K_PIT", "K_BLEND", "K_BLEND_PIT", "PIT_K", "PIT_K_COMP", "MIN_CUR_PA", "K_NEW")


def decay_all(cfg):
    """감쇠 규칙이 타자 · 투수 모두에 걸려 여덟 값이 계산에 안 닿는가(8번 `_DECAY_ALL` 과 같은 식 + 포스트시즌 3번 규칙)."""
    c = dict(cfg or {})
    if not (c.get("BAT_RULE") == "감쇠" and c.get("PIT_RULE") == "감쇠" and bool(c.get("BAT_NEW_START"))):
        return False
    if "VEC_RULE" in c:                       # 포스트시즌(`_4_ps_rule.PostSeason`) — VEC_RULE '3번' 이면 `_state3`(감쇠 · 투수 벡터 덮어씀)
        return c.get("VEC_RULE") == "3번"
    return str(c.get("PIT_LEAGUE", "")).startswith("역할")


def own_hash(mods, *objs):
    """손 판 옆에 붙이는 자동 코드 지문(12-05 사용자 답 4 · 12-04 13번 후보 7) — objs 가 실제로 부르는 함수 · 클래스 · 상수(`AUTO.calc_hash`) 가운데
    mods(모듈 이름 하나 또는 여럿) 안의 것만(주석 · 설명문 빼고). 엔진 쪽 모듈까지 끌려와 엔진을 고칠 때마다 다시 계산되지 않게 — 엔진은 `MOD` 판이 지킴."""
    import sys
    mods = (mods,) if isinstance(mods, str) else tuple(mods)
    tag = tuple(os.stat(sys.modules[m].__file__).st_mtime_ns for m in mods if m in sys.modules)      # 경기마다 부르는 열쇠 — 같은 파일이면 한 번만 계산
    ck = (mods, tuple(id(o) for o in objs))
    hit = _OWN.get(ck)
    if hit is not None and hit[0] == tag:
        return hit[1]
    d = AUTO.calc_hash(*objs, detail=True)
    got = [f"{k}={v}" for k, v in sorted(d.items()) if k.rsplit(".", 1)[0] in mods]
    if not got:
        raise ValueError(f"own_hash: {mods} 안에서 따라간 코드가 없음 — 함수 · 모듈 이름 확인")
    _OWN[ck] = (tag, AUTO.text_hash(*got))
    return _OWN[ck][1]


_OWN = {}


def cfg_key(cfg, keep_my_team=True, keep=()):
    """저장 열쇠에 넣는 설정 — ((이름, 값), …) 이름순. 감쇠 규칙이면 여덟 값(keep 에 든 것은 남김)을 빼고, keep_my_team=False 면 MY_TEAM 도 뺌.
    MY_TEAM 은 그 팀 쪽으로 요약을 저장하는 곳(복기 · 라인업 · 날짜별 장부 등)에서는 남김(기본)."""
    skip = set(UNUSED_UNDER_DECAY) - set(keep) if decay_all(cfg) else set()
    if not keep_my_team:
        skip.add("MY_TEAM")
    return tuple(sorted((k, v) for k, v in dict(cfg or {}).items() if k not in skip))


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


def _other_seasons(seasons, season, others):
    """사슬 앞에 넣을 '다른 시즌' 줄 고르기 — others "앞" = 그 시즌보다 앞 시즌만 · "전부" = 그 시즌이 아닌 시즌 전부(뒤 시즌 포함)."""
    if others == "전부":
        return seasons.astype(str) != str(season)
    if others != "앞":
        raise ValueError(f'others 는 "앞" 또는 "전부": {others!r}')
    return seasons.astype(str).str[:4].astype(int) < int(str(season)[:4])


def game_fp(PA, season, pitch_dir=None, pitch=None, parts=None, others="앞"):
    """경기 자료 지문 {game_id: 지문} — 7번 9부 ① `FP_G`(10-27)와 같은 사슬.
    PA 의 그 시즌보다 **앞 시즌**(전년도 · 전전년도 …) 경기 전부의 지문 + 그 시즌 그 경기까지(날짜 · 경기 번호 순, 그 경기 포함) 경기 지문을 차례로 이어 붙인 해시.
    앞 경기 기록이 정정되면 그 경기와 그 뒤 경기만 지문이 바뀌고, 새 경기가 붙기만 하면 앞 경기 지문은 그대로.
    11-30 사용자 — 예전에는 '그 시즌이 아닌 시즌 전부'라 뒤 시즌 경기(2027)가 하나 붙을 때마다 2026 이하 시즌의 지문이 전부 바뀌었음.
      엔진 재료는 그 시즌 이하만 쓰므로(불펜 손 표도 11-30 에 그 시즌 이하로) 앞 시즌만 넣음. others="전부" 는 뒤 시즌을 일부러 쓰는 계산용(예전 방식).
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
    for g in sorted(PA.loc[_other_seasons(PA.season, season, others), "game_id"].astype(str).unique()):
        h.update(f"{g}|{rows[g]};".encode())
    out = {}
    cur = PA[PA.season == season].drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    for g in cur.game_id:
        h.update(f"{g}|{rows[str(g)]};".encode())
        out[g] = h.hexdigest()[:16]
    return out


def ps_fp(PA_post, season, pitch_dir=None, others="앞"):
    """포스트시즌 경기 자료 지문 {game_id: 지문}(10-28 — 5번 12부 · 6번 0부 (2)). `game_fp` 와 같은 사슬:
    앞 시즌 포스트시즌 경기(교체 배율 · 구원 비율을 잼) 지문 + 그 시즌 포스트시즌 그 경기까지(날짜 · 경기 번호 순, 그 경기 포함)를 이어 붙인 해시.
    11-30 사용자 — others "앞"(기본) = 앞 시즌만. "전부" = 그 시즌이 아닌 시즌 전부(예전 방식 — 5번 3부처럼 '그 시즌을 뺀 포스트시즌 전부'로 보정을 맞추는 계산은 뒤 시즌도 쓰므로 이쪽).
    정규시즌 자료는 노트북 열쇠의 `kbo_all_regular.csv` 지문으로 따로 들어감. 11-23 — 경기 지문 = 그 경기 행 내용의 md5(`game_fp` 와 같음)."""
    import hashlib
    P = PA_post.assign(_s=PA_post.season.astype(str))
    rows = _rows_md5(PA_post)
    h = hashlib.md5()
    for g in sorted(P.loc[_other_seasons(P._s, season, others), "game_id"].astype(str).unique()):
        h.update(f"{g}|{rows[g]};".encode())
    out = {}
    cur = P[P._s == str(season)].drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    for g in cur.game_id:
        h.update(f"{g}|{rows[str(g)]};".encode())
        out[g] = h.hexdigest()[:16]
    return out


def game_extra(fp, date_of, codes_of=None, more_of=None, day_of=None):
    """경기 자료 지문 {game_id: 지문}에 **그 경기 몫**을 덧붙인 새 사전(12-01 사용자 — 명단 열쇠). 지문 뒤에 '+몫'을 붙이고, 이미 붙어 있으면 '+' 뒤를 갈아 끼움(셀을 다시 돌려도 두 번 안 붙음).
    사슬(`game_fp` — 앞 경기 지문을 이어 붙인 누적 해시) 밖에 붙이는 까닭: 안에 넣으면 그 뒤 경기 지문이 전부 바뀜. 몫은 그 경기 하나만 다시 돌게 함.
      ① 선 쪽 고정: 그 날짜에 걸린 고정 줄(선수 · 선 쪽) 가운데 그 경기 명단(codes_of(game_id) — 두 팀 1군 명단 선수 코드)에 있는 선수 줄. codes_of 를 안 주거나 그 경기 명단을 모르면(None) 그 날짜에 걸린 줄 전부.
      ② 그 경기 선수들의 값: more_of(game_id) → 글자로 바꿀 수 있는 값(`_4_season_ind.game_marks` 는 선수마다 묶음(외국인 · 아시아쿼터 · 신인 · 국내) · 그 날짜 손 표의 손). 안 주면 뺌.
      ③ 그날 구장 · 상황 배율 값 지문: day_of(날짜) → 글자(`_4_season_ind.day_marks`). 안 주면 뺌.
    date_of = {game_id: 날짜} 또는 f(game_id). 날짜를 모르는 경기가 있으면 멈춤(조용히 몫 없이 넘어가면 옛 저장을 읽음)."""
    import hashlib
    get_d = date_of.get if isinstance(date_of, dict) else date_of
    out = {}
    for g, v in fp.items():
        d = get_d(g)
        if d is None:
            raise KeyError(f"game_extra — 경기 날짜를 모름: {g}")
        d = str(d)[:10]
        if len(d) != 10 or d[4] != "-" or d[7] != "-":
            raise ValueError(f"game_extra — 날짜는 YYYY-MM-DD: {g} {d!r}")
        cs = None if codes_of is None else codes_of(g)       # 그 경기 명단을 모르면(None) 그 날짜에 걸린 줄 전부
        codes = None if cs is None else {int(c) for c in cs}
        side = sorted((c, s) for c, a, b, s in side_fix() if a <= d <= b and (codes is None or c in codes))      # 그 날짜에 그 선수가 고정된 쪽만(기간의 시작 · 끝일은 안 넣음 — 끝일을 하루 고쳐도 그 하루의 경기만 바뀌게)
        grp = None if more_of is None else more_of(g)
        day = None if day_of is None else str(day_of(d))
        ex = hashlib.md5(repr((side, grp, day)).encode()).hexdigest()[:10]
        out[g] = f"{str(v).split('+')[0]}+{ex}"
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
    k = SS.key(code("_4_roster.build"), stamp, raw_md5(raw_dir, seasons, scan), own_hash("_4_roster", RO.build))      # 12-05 사용자 답 4 · 12-04 13번 후보 3 — 명단표를 만드는 코드(`build` · `game_roster` · 구단 이름 사전 `TEAMS`). `_1_team` 은 이 계산에 안 쓰여 안 넣음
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

"""
올해 포스트시즌 앞으로의 경기 · 시리즈 예측 — 5번 12부 엔진 그대로 (6번 새 부, 2026-10-16 사용자)
=====================================================================================================
엔진 = 3번 엔진(확정 수축 규칙 · 개인화 — 리그 평균값 없음) + 포스트시즌 운용(`_4_ps_sched` — 불펜 피로 실측 · 선발 위기 교체 ·
선발 자원 구원 · 구원 교체 배율). 5번 12부에서 2024 · 25 포스트시즌으로 검증한 것과 같은 함수를 씁니다.

  다음 경기   그날 기준 상태(선수 실력 = 정규시즌까지, 피로 = 정규시즌 막판 + 이미 치른 포스트시즌 경기)로 n 경기.
  남은 경기   일정 · 홈 · 지정 선발대로 경기마다 n_future 경기 — 시리즈 승리 확률과 최종 결과(3 : 0 · 3 : 1 …) 확률을 정확히 합침.
  라인업      지정(이름 9개)이 있으면 그대로, 없으면 5번 규칙 — 그 팀 직전 포스트시즌 경기 실제 라인업, 없으면 정규시즌 마지막 20경기
              자리별 최다. 엔트리 밖 · 기록 없는 선수는 엔트리 안 타자(OPS 높은 순)로 채움.
  시리즈 상태 이미 치른 이 라운드 경기(원본에 들어온 경기)를 세어 다음 차전부터.

통계적으로 짚을 점
  - 남은 경기는 경기끼리 독립 · 불펜 피로는 '다음 경기 날 상태 그대로'(그 사이 등판으로 지치는 것은 안 넣음 — 5번 12부와 같은 근사).
    단, 앞 차전 선발로 정한 투수는 그 뒤 2일 동안 구원 후보에서 뺌(실측 0회).
  - 승률의 ± 는 굴린 횟수의 흔들림뿐입니다. 5번 12부 검증에서 이 엔진의 경기 승패 브라이어는 동전(0.25)과 큰 차이가 없었고,
    시리즈 확률 브라이어는 0.139(동전 기준 0.167, 시리즈 8개) — 숫자를 '맞힌다' 가 아니라 '이 정도 우세' 로 읽어야 합니다.
  - 5번 검증에서 포스트시즌 득점은 예상보다 경기당 약 0.55점 낮았습니다(엔진 기준 득점, ±0.36). 득점 수준은 조금 높게 나올 수 있고,
    승률은 양 팀에 같이 작용해 영향이 작습니다.
"""

import numpy as np
import pandas as pd

import _4_season_ind as IND
import _4_season_run as RS
import _4_season_sim as SS
import _4_ps_sched as SC

ROUND_CODE = {"와일드카드": "4444", "준플레이오프": "3333", "플레이오프": "5555", "한국시리즈": "7777"}


def codes(pa, season, team, names):
    """이름(동명이인은 '이름(코드)') → [(종류 '투수'/'타자', 코드)], 못 찾은 이름. 그 시즌 그 팀 기록에서, 투수 먼저."""
    import re
    x = pa[pa.season == season]
    out, miss = [], []
    for nm in names or []:
        m = re.match(r"^\s*(.+?)\s*\((\d+)\)\s*$", str(nm))
        if m:
            c = int(m.group(2)); nm = m.group(1)
            kind = "투수" if (x.pitcher_code == c).any() else "타자"
            out.append((kind, c)); continue
        hit = None
        for kind, col, tc, nc in (("투수", "pitcher_code", "field_team", "pitcher_name"), ("타자", "batter_code", "bat_team", "batter_name")):
            c = x[(x[tc] == team) & (x[nc] == nm)][col].value_counts()
            if not len(c):
                c = x[x[nc] == nm][col].value_counts()
            if len(c):
                hit = (kind, int(c.index[0])) if len(c) == 1 else None
                if len(c) > 1:
                    miss.append(f"{team} {nm} — 동명이인 {list(c.index)} · '이름(코드)' 로")
                break
        if hit:
            out.append(hit)
        elif not any(nm in s for s in miss):
            miss.append(f"{team} {nm}")
    return out, miss


def entry_codes(pa, season, entry, exclude=None, bench=None):
    """{팀: [이름 …]} → {팀: {'투수': [코드], '타자': [코드], '불펜제외': [코드], '벤치': [코드]}}, 못 찾은 이름."""
    out, miss = {}, []
    for t, names in entry.items():
        cs, m = codes(pa, season, t, names); miss += m
        ex, m2 = codes(pa, season, t, (exclude or {}).get(t, [])); miss += m2
        bn, m3 = codes(pa, season, t, (bench or {}).get(t, [])); miss += m3
        out[t] = {"투수": [c for k, c in cs if k == "투수"], "타자": [c for k, c in cs if k == "타자"],
                  "불펜제외": [c for _, c in ex], "벤치": [c for _, c in bn]}
    return out, miss


def stadium_of(pa, season, team):
    x = pa[(pa.season == season) & (pa.home_team == team)]
    return x.stadium.mode().iloc[0] if len(x) else None


FIRST_RULES = ("최근20", "최근20+수비보정", "휴식제외+수비보정", "수비자리별(시즌+8×최근20)", "수비자리별(최근20)",
               "수비자리별(시즌+8×최근20)·타순마지막경기", "수비자리별(최근20)·타순마지막경기",
               "수비자리별(시즌+8×최근20)·지명자리·타순마지막경기")
# '…·지명자리·…'(10-25 사용자 "지명타자는 보통 정해져있잖아") = 지명타자도 수비 8자리처럼 한 자리로 — 지명 선발(시즌 + 8 × 최근 20)이 가장 많은 선수.
#   예전엔 9번째 = 남은 선수 중 선발(어느 자리든) 최다라, 남의 자리를 메우던 내야 유틸리티가 들어감(2024 두산 이유찬 166 vs 제러드 164, LG 구본혁 213 vs 문성주 135).
#   시험(10-25, 첫 경기 13 팀-경기, 5위 결정전 제외): 선수 8.00 → 8.08(2024 LG · 두산 +1, 2025 NC −1), 자리 5.85 → 5.62.
PLATOON_LO = 0.5      # '직전+좌우'(10-25) — 이 손 상대 선발 비율이 반대 손 상대의 이만큼 이하이고
PLATOON_HI = 0.5      #   반대 손 상대로는 그 자리 선발이 이만큼 이상(그 선수가 그 팀에서 선발로 나온 첫 ~ 마지막 날 사이 경기 기준)일 때만 바꿈.
                      #   시험(10-25, 그 뒤 경기 59 팀-경기): 직전 복사 7.88 → 7.92(6경기 바뀜, 이득 4 · 손해 2). 비율 없이 '이 손 상대 그 자리 선발 최다' 로 다 바꾸면 23경기 바뀌고 7.81(이득 7 · 손해 8) —
                      #   부상으로 출전이 적었던 주전(2025 홍창기 등)까지 바뀌어서. 문턱 (0.33, 0.5) 7.93 · (0.5, 0.3) 7.90 · (0.67, 0.4) 7.90.
RECENT_W = 8          # '수비자리별(시즌+8×최근20)' — 최근 20경기 선발 1번 = 시즌 선발 8번 무게(20경기 × 8 = 160 ≈ 시즌 144경기, 반반)
LAST_FULL_K = 7       # '…·타순마지막경기' — 뽑은 9명 중 이만큼 이상이 선발로 선 마지막 정규시즌 경기의 타순을 그대로(없는 선수는 빈 자리에)
LAST_AGREE = 4        # '…·타순마지막경기' — 그 마지막 경기 순서가 최근 20경기 최다 자리와 이만큼 이상 같을 때만 씀(아니면 막판 변칙 라인업으로 보고 최근 20 최다 자리).
                      #   5번 16부 시험(첫 경기 14 팀-경기): 자리 적중 최근20 최다 5.21 · 마지막 경기 그대로 6.00(2026 처럼 막판에 쉰 팀은 4.67) · 이 적응형 6.07(±2SE 0.89 로 가장 안정)


def _order_last_full(players, x, k=LAST_FULL_K):
    """타순 = 뽑은 9명 중 k명 이상이 선 **마지막 경기** 순서(10-25 사용자 "자리를 왜 이렇게 못 맞추나" → 선수 9명을 맞혔다고 치고 재면
    최근 20경기 최다 자리 5.79 · 시즌 최다 4.36 · 마지막 경기 순서 6.71 ~ 6.79 / 9 — 감독은 포스트시즌 타순을 시즌 막판 마지막 모양으로 짬).
    그 경기에 없던 선수는 비는 자리에 차례로. 그런 경기가 없으면 None(부르는 쪽이 최근 20 최다 자리로)."""
    gids = list(dict.fromkeys(x.sort_values(["날짜", "game_id"]).game_id))
    for g in reversed(gids):
        y = x[x.game_id == g].sort_values("타순")
        if len(set(y.code) & set(players)) >= k:
            base = [c if c in players else None for c in y.code.head(9)]
            rest = [c for c in players if c not in base]
            return [c if c is not None else rest.pop(0) for c in base], str(y.날짜.iloc[0])
    return None, None
REST_K = 3            # '휴식 경기' = 시즌 선발 상위 9명 중 이만큼 이상 빠진 경기
TEAM_CODE = {"LG": "LG", "한화": "HH", "KIA": "HT", "두산": "OB", "롯데": "LT", "삼성": "SS", "SSG": "SK", "NC": "NC", "KT": "KT", "히어로즈": "WO"}
FIELD = (2, 3, 4, 5, 6, 7, 8, 9)


def _slot_most(x):
    cnt = x.groupby(["타순", "code"]).size().sort_values(ascending=False)
    slot, used = {}, set()
    for (o, c), _ in cnt.items():
        o, c = int(o), int(c)
        if 1 <= o <= 9 and o not in slot and c not in used:
            slot[o] = c; used.add(c)
    return [slot.get(o) for o in range(1, 10)]


def _feasible(lineup, el):
    """9명이 수비 8자리(포 · 1 · 2 · 3루 · 유 · 좌 · 중 · 우)를 채울 수 있나 — 이분 매칭, 한 명은 지명타자."""
    match = {}

    def go(p, seen):
        for c in lineup:
            if c is not None and p in el.get(c, set()) and c not in seen:
                seen.add(c)
                if c not in match or go(match[c], seen):
                    match[c] = p
                    return True
        return False
    return sum(go(p, set()) for p in FIELD) == 8


def _pick9_by_position(bats, tot, bypos, dh=False):
    """수비 8자리마다 그 자리 선발(무게)이 가장 많은 엔트리 선수(후보가 적은 자리부터, 겹치지 않게) + 지명타자 = 남은 선수 중 선발 최다. 반환 9명(모자라면 적게).
    dh=True(10-25) = 지명타자(pos 0)도 한 자리로 같이 — 지명 선발 최다, 남은 선수 최다로 채우지 않음(모자라면 부르는 쪽이 채움)."""
    pos_c = {p: sorted([(float(n), int(c)) for (c, pp_), n in bypos.items() if int(pp_) == p and int(c) in bats], reverse=True) for p in (FIELD + (0,) if dh else FIELD)}
    used, out = set(), []
    for p in sorted(pos_c, key=lambda p: len(pos_c[p])):
        for n, c in pos_c[p]:
            if c not in used:
                used.add(c); out.append(c); break
    if dh:
        return out
    rest = [c for c in sorted(bats, key=lambda c: -float(tot.get(c, 0))) if c not in used]
    if rest:
        out.append(rest[0])
    return out


def _order_by_slot(players, x):
    """선수들에게 타순 자리 — x(선발 표)에서 그 선수가 가장 많이 선 자리부터, 충돌이면 다음 자리. 남는 자리는 남는 선수로."""
    cnt = x[x.code.isin(players)].groupby(["code", "타순"]).size().sort_values(ascending=False)
    slot, used = {}, set()
    for (c, o), _ in cnt.items():
        o = int(o)
        if c in used or o in slot or not 1 <= o <= 9:
            continue
        slot[o] = int(c); used.add(c)
    rest = [c for c in players if c not in used]
    for o in range(1, 10):
        if o not in slot and rest:
            slot[o] = rest.pop(0)
    return [slot.get(o) for o in range(1, 10)]


def first_lineup(pa, season, team, LU, bats, rule="최근20", last_n=None):
    """팀의 첫 포스트시즌 경기 예상 라인업(정규시즌 재료만) — 반환 (라인업 9, 출처 문구).
    rule '최근20' = 정규시즌 마지막 last_n 경기 타순 자리별 최다(예전 그대로, `RS.last_lineup`) — 6번 0부 기본.
    rule '최근20+수비보정'(10-25 사용자 — 5번 16부 (2) 시험: 2024 전체 + 2025 와일드카드 · 준PO 첫 경기 9 팀-경기에서 '최근20' 이 선수 7.78 · 자리 4.89 로 가장 맞았고,
    수비 보정은 그 경기들에서 한 번도 걸리지 않아 점수가 같음. 2026 삼성처럼 9명이 수비 8자리를 못 채우는 경우(포수 둘 · 2루 없음)만 고침) =
      ① 마지막 last_n 경기 타순 자리별 최다('최근20' 과 같은 `RS.last_lineup`)
      ② 엔트리 밖 · 빈 자리는 엔트리 타자 중 시즌 선발 많은 순으로
      ③ 9명이 수비 8자리를 못 채우면 시즌 선발이 가장 적은 선수부터 엔트리 후보로 바꿔 채워질 때까지(수비 자리 = 그 시즌 그 자리 선발 1경기 이상).
    rule '휴식제외+수비보정' = ①에서 휴식 경기(시즌 선발 상위 9명 중 REST_K 명 이상 빠진 경기)를 뺀 마지막 last_n 경기(선발 라인업 표 LU 기준) — 같은 시험에서 선수 7.67 · 자리 4.67, 채택 안 함.
    rule '수비자리별(시즌+8×최근20)'(10-25 사용자 "선수 9명을 먼저, 자리는 그 뒤 — 최근만 보지 말고 시즌 전체도") = 수비 8자리마다 그 자리 선발이 가장 많은 엔트리 선수
      (무게 = 시즌 선발 + RECENT_W × 최근 last_n 경기 선발, 후보 적은 자리부터, 겹치지 않게) + 지명타자 = 남은 선수 중 최다 → 타순 = 최근 last_n 경기 그 선수 최다 자리(충돌이면 다음).
      같은 시험에서 선수 8.00 · 자리 4.89, 포수 2명 예측 0. **5번 16부 기본값.**
    rule '수비자리별(최근20)' = 위에서 무게를 최근 last_n 경기만으로 — 같은 시험에서 선수 8.11 · 자리 5.22 로 가장 높았지만 '마지막 20경기에만 나온 선수' 를 막지 못해 참고용(사용자 10-25).
    LU = `_4_season_lineup.raw_lineups` 표(game_id · 날짜 · season · 팀코드 · code · 타순 · pos). 없거나 그 팀 기록이 없으면 '최근20' 으로."""
    last_n = last_n or SC.LAST_N
    if rule not in FIRST_RULES:
        raise ValueError(f"first_lineup rule {rule!r} — {FIRST_RULES} 중 하나")
    tc = TEAM_CODE.get(team, team)
    x = None
    if LU is not None and rule != "최근20":
        x = LU[(LU.season.astype(str) == str(season)) & (LU.팀코드 == tc) & ~LU.game_id.astype(str).str[:4].isin(set(ROUND_CODE.values()) | set(SC.NOT_PS))]   # 10-25 5위 결정전(6666)도 뺌 — 정규시즌 아님(예전엔 정규시즌으로 섞이고 날짜가 "66661001" 로 잡혀 마지막 경기 취급)
    if x is None or not len(x):
        return RS.last_lineup(pa, season, team, last_n), f"정규시즌 마지막 {last_n}경기 자리별 최다"
    x = x.assign(code=x.code.astype(int))
    tot = x.groupby("code").size()
    top9 = set(tot.sort_values(ascending=False).index[:9])
    gids = list(dict.fromkeys(x.sort_values(["날짜", "game_id"]).game_id))
    present = x.groupby("game_id").code.apply(set)
    bats = [int(c) for c in bats] if bats else []
    if rule.startswith("수비자리별"):
        x20 = x[x.game_id.isin(set(gids[-last_n:]))]
        tot20, bypos20 = x20.groupby("code").size(), x20.groupby(["code", "pos"]).size()
        if rule.startswith("수비자리별(최근20)"):
            wt, wp = tot20, bypos20
            who = f"수비 자리별 선발 최다 9명(최근 {last_n}경기)"
        else:
            wt, wp = tot.add(RECENT_W * tot20, fill_value=0), x.groupby(["code", "pos"]).size().add(RECENT_W * bypos20, fill_value=0)
            who = f"수비 자리별 선발 최다 9명(시즌 + {RECENT_W} × 최근 {last_n}경기)"
        pool = bats or [int(c) for c in tot.index]
        dh = "지명자리" in rule
        if dh:
            who = who.replace("최다 9명", "최다 9명(지명타자도 한 자리)")
        nine = _pick9_by_position(pool, wt, wp, dh=dh)
        bench = [c for c in sorted(pool, key=lambda c: -float(wt.get(c, 0))) if c not in nine]
        while len(nine) < 9 and bench:
            nine.append(bench.pop(0))
        mode = _order_by_slot(nine, x20)
        if rule.endswith("타순마지막경기"):
            lu, d_last = _order_last_full(nine, x)
            if lu is not None:
                agree = sum(int(a == b) for a, b in zip(lu, mode))
                if agree >= LAST_AGREE:
                    return lu, f"{who} → 타순 = 그 9명 중 {LAST_FULL_K}명 이상 선 마지막 경기({d_last}) 순서(최근 {last_n}경기 최다 자리와 {agree}자리 같음)"
                return mode, f"{who} → 타순 최근 {last_n}경기 최다 자리(마지막 경기 {d_last} 순서는 최다 자리와 {agree}자리만 같아 변칙으로 봄)"
        return mode, f"{who} → 타순 최근 {last_n}경기 최다 자리"
    if rule == "휴식제외+수비보정":
        keep = [g for g in gids if len(top9 - present.get(g, set())) < REST_K][-last_n:]
        src = f"휴식 경기({len(gids) - len([g for g in gids if len(top9 - present.get(g, set())) < REST_K])}개) 뺀 정규시즌 마지막 {len(keep)}경기 자리별 최다"
        lu = _slot_most(x[x.game_id.isin(set(keep))])
    else:                                                   # '최근20+수비보정' — 바탕은 '최근20' 과 똑같이(타석표 `RS.last_lineup`), 수비 보정만 더함
        lu = RS.last_lineup(pa, season, team, last_n)
        src = f"정규시즌 마지막 {last_n}경기 자리별 최다"
    bench = [c for c in sorted(bats, key=lambda c: -int(tot.get(c, 0))) if c not in lu]
    if bats:
        lu = [c if (c is not None and c in bats) else (bench.pop(0) if bench else c) for c in lu]
    el = {int(c): {int(p) for p in g.pos.unique() if int(p) in FIELD} for c, g in x.groupby("code")}
    fixed = []
    if not _feasible(lu, el):
        cand = [c for c in sorted(bats, key=lambda c: -int(tot.get(c, 0))) if c not in lu]
        for i in sorted(range(9), key=lambda i: int(tot.get(lu[i], 0)) if lu[i] is not None else -1):
            done = False
            for b in cand:
                trial = list(lu); trial[i] = b
                if _feasible(trial, el):
                    fixed.append((lu[i], b)); lu = trial; done = True; break
            if done:
                break
    if fixed:
        src += f" · 수비 자리 보정 {fixed}"
    return lu, src


def sp_hands(pa):
    """(game_id, 타격 팀) → 그 팀이 상대한 선발 투수 손('L'/'R') — 그 경기 그 팀 첫 타석의 투수(10-25). pa = 타석표(throws · pa_no 있음)."""
    d = pa.sort_values(["game_id", "pa_no"]).drop_duplicates(["game_id", "bat_team"])
    return {(str(g), t): h for g, t, h in zip(d.game_id, d.bat_team, d.throws)}


def platoon_next(prev, prev_pos, hand, prev_hand, x, x_hand, bats, lo=PLATOON_LO, hi=PLATOON_HI):
    """'직전+좌우'(10-25 사용자 — 그 뒤 경기 상대 선발 좌우) — 직전 포스트시즌 경기 라인업에서 시작해, 상대 선발 손이 직전 경기와 다를 때만
    자리마다 그 선수가 '반대 손 상대로는 그 자리 주전(선발 비율 ≥ hi)인데 이 손 상대로는 그 비율의 lo 배 이하' 이면
    엔트리 타자 중 정규시즌 이 손 상대 그 자리 선발이 가장 많은 선수(라인업에 없는)로 바꿈 — 그 선수보다 많을 때만, 타순은 그 자리 그대로.
    prev · prev_pos = 직전 경기 타순 1 ~ 9 선수 · 선발 수비 위치(0 = 지명), x = 그 시즌 그 팀 정규시즌 선발 라인업 표(`first_lineup` 의 x 와 같음),
    x_hand = {game_id: 그 경기 상대 선발 손}. 비율의 기간 = 그 선수가 그 팀에서 선발로 나온 첫 날 ~ 마지막 날(중간에 온 선수 · 다친 선수)."""
    lu = list(prev)
    if not hand or not prev_hand or hand == prev_hand or x is None or not len(x):
        return lu
    other = "L" if hand == "R" else "R"
    x = x.assign(code=x.code.astype(int), h=x.game_id.map(x_hand))
    gh = x.drop_duplicates("game_id")[["game_id", "날짜", "h"]]
    used = set(lu)
    for i, (c, p) in enumerate(zip(prev, prev_pos)):
        xc = x[x.code == c]
        if c is None or not len(xc):
            continue
        win = gh[(gh.날짜 >= xc.날짜.min()) & (gh.날짜 <= xc.날짜.max())]
        n_now, n_oth = int((win.h == hand).sum()), int((win.h == other).sum())
        if not n_now or not n_oth:
            continue
        xp = x[(x.pos == p) & x.game_id.isin(set(win.game_id))]
        r_now = ((xp.code == c) & (xp.h == hand)).sum() / n_now
        r_oth = ((xp.code == c) & (xp.h == other)).sum() / n_oth
        if r_oth >= hi and r_now <= lo * r_oth:
            cnt = xp[xp.h == hand].groupby("code").size()
            cands = sorted([(int(cnt.get(b, 0)), int(b)) for b in bats if int(b) not in used], reverse=True)
            if cands and cands[0][0] > int(cnt.get(c, 0)):
                b = cands[0][1]
                used.discard(c); used.add(b); lu[i] = b
    return lu


def lineup_for(SEA, S, team, ent, names, date, rule="최근20", LU=None):
    """지정 이름 9개 → 코드, 없으면 그 팀 직전 포스트시즌 경기 실제 라인업 → 첫 경기 규칙(`first_lineup`, rule). 반환 (라인업, 출처, 못 찾음, 대체).
    rule · LU 는 첫 경기에만 쓰임(기본 '최근20' = 예전 그대로 — 6번 0부). 10-25 — 5번 16부가 '휴식제외+수비보정' 으로 시험."""
    e = ent.get(team, {})
    bat = [c for c in e.get("타자", []) if c not in e.get("벤치", [])]
    miss = []
    if names:
        cs, miss = codes(SEA.pa, SEA.season, team, names)
        lu, src = [c for _, c in cs], "지정"
    else:
        g = SEA.games[(SEA.games.game_date < date) & ((SEA.games.home_team == team) | (SEA.games.away_team == team))
                      & SEA.games.game_id.map(SC.is_ps)]
        if len(g):
            lu, _, _ = SS.actual_side(SEA.pa, g.game_id.iloc[-1], team)
            src = f"직전 포스트시즌 경기({g.game_date.iloc[-1]})"
        else:
            lu, src = first_lineup(SEA.pa, SEA.season, team, LU, bat, rule)
        lu = [c if c is None or not bat or c in bat else None for c in lu]
    filled = SC._fill(S, list(lu), bat)
    swapped = [(a, b) for a, b in zip(lu, filled) if a != b]
    return filled, src, miss, swapped


def series_dist(probs, need_a, need_b, tie_to_a=False):
    """경기마다 (A 승률, 무승부율) → 최종 (A 승수, B 승수) 확률표(무승부 = 재경기, 와일드카드는 무승부면 A 진출)."""
    out = {}

    def go(k, a, b, w, pr):
        if a == 0 or b == 0:
            out[(w[0], w[1])] = out.get((w[0], w[1]), 0) + pr; return
        if k >= len(probs):
            out[("미정", "미정")] = out.get(("미정", "미정"), 0) + pr; return
        pa, pt = probs[k]; pb = 1 - pa - pt
        if tie_to_a:
            go(k + 1, a - 1, b, (w[0] + 1, w[1]), pr * pa); go(k + 1, a, b - 1, (w[0], w[1] + 1), pr * pb)
            out[("무승부 진출", w[1])] = out.get(("무승부 진출", w[1]), 0) + pr * pt; return
        s = pa + pb
        go(k + 1, a - 1, b, (w[0] + 1, w[1]), pr * pa / s); go(k + 1, a, b - 1, (w[0], w[1] + 1), pr * pb / s)
    go(0, need_a, need_b, (0, 0), 1.0)
    return out


def _pit_dist(a):
    """11-04 사용자 — 등판한 경기들만의 항목별 평균 · 중앙값 · 최빈값(+ 그 값이 나온 비율). a = (n, SC.PLOG_STATS) int16, 안 나온 경기 -1.
    이닝은 아웃 단위로 세어 ÷ 3(최빈값 5⅔ = 17아웃). 등판이 없으면 빈 dict."""
    if a is None:
        return {}
    a = a[a[:, 0] >= 0]
    if not len(a):
        return {}
    out = {}
    for j, k in enumerate(SC.PLOG_STATS):
        x = a[:, j].astype(int)
        bc = np.bincount(x - x.min()); m = int(bc.argmax()) + int(x.min())
        name, div = ("이닝", 3) if k == "아웃" else (k, 1)
        out[f"{name} 평균"] = round(float(x.mean()) / div, 3)
        out[f"{name} 중앙값"] = round(float(np.median(x)) / div, 3)
        out[f"{name} 최빈값"] = round(m / div, 3)
        out[f"{name} 최빈 비율"] = round(float(bc.max()) / len(x), 3)
    return out


def _pit_rows(r, game_no, date, staff, sp, av, n):
    """한 차전 시뮬레이션 r → 투수 한 줄씩. 등판 시 평균 = 경기당 합 ÷ 등판확률(등판한 시뮬레이션만의 평균과 같음)."""
    NO, IDX = SS.NO, SS.IDX
    hit = [IDX[o] for o in ("1Bi", "1B", "2B", "3B", "HR", "4B")]
    out = []
    for t, codes in staff.items():
        for p in dict.fromkeys(codes):
            pa_ = float(r["papp"].get(p, 0.0))
            v = r["pit"].get(p)
            row = {"차전": game_no, "날짜": date, "팀": t, "code": p, "역할": "선발" if p == sp[t] else "불펜",
                   "나올 수 있는 확률": 1.0 if p == sp[t] else round(float(av.get(p, 1.0)), 3),
                   "등판확률": round(pa_, 4), "등판 수(시뮬)": int(round(pa_ * n))}
            if v is not None and pa_ > 0:
                c = {"이닝": v[NO + 1] / 3, "실점": v[NO + 2], "피안타": v[hit].sum(), "피홈런": v[IDX["HR"]] + v[IDX["4B"]],
                     "볼넷·사구": v[IDX["BB"]] + v[IDX["HBP"]] + v[NO], "삼진": v[IDX["K"]] + v[IDX["K1B"]], "투구": v[NO + 3],
                     "상대타자": v[:NO + 1].sum()}
                row.update({f"등판 시 {k}": round(float(x) / pa_, 3) for k, x in c.items()})
                row["경기당 이닝(기대)"] = round(float(c["이닝"]), 3)
                row["경기당 실점(기대)"] = round(float(c["실점"]), 3)
                row["등판 시 9이닝당 실점"] = round(27 * float(c["실점"]) / max(float(v[NO + 1]), 1e-9), 2)
            row.update(_pit_dist((r.get("pit_games") or {}).get(p)))        # 11-04 — 최빈값 · 중앙값(경기마다 기록을 모았을 때만)
            out.append(row)
    return out


def forecast(SEA, PA_reg, OPS, weights, fat, sp_rates, pull_c, crisis, rnd, seed_rank, sp_plan, dates, ent, lineups,
             n_next=20000, n_future=5000, seed=0, log=print, pit_out=None, game_exclude=None, lu_rule="최근20", lu_table=None,
             pen_all=None, only_next=False, pit_dist=False, rules=None):
    """이 라운드의 남은 경기 예측. seed_rank = {팀: 정규시즌 순위}(작을수록 상위 = 1차전 홈), sp_plan = {팀: [1차전 선발 코드, …]},
    dates = [1차전 날짜, …], ent = `entry_codes` 결과, lineups = {팀: 이름 9개 또는 None}.
    반환 (차전 표, 최종 결과 표, 다음 경기 상세 {팀: 타자 중앙값 표}, 메모).
    pit_out(리스트)을 주면 차전 · 팀 · 투수마다 한 줄씩 채움(10-16 사용자 — 불펜 투수별): 나올 수 있는 확률(피로 · 휴식),
    등판확률, 등판했을 때 평균(이닝 · 실점 · 피안타 · 피홈런 · 볼넷·사구 · 삼진 · 투구 · 상대타자), 경기당 기대 이닝 · 실점.
    game_exclude = {차전: {팀: {'투수': [이름], '타자': [이름]}}}(10-17) — 그 차전에만 못 나오는 선수(예: 1차전 손주영 · 신민재).
    투수는 그 차전 불펜 후보에서, 타자는 그 차전 라인업에서 빼고 빈자리를 엔트리 안 타자로 채움(다른 차전은 그대로).
    lu_rule · lu_table(10-25) = 팀의 첫 포스트시즌 경기 예상 라인업 규칙(`first_lineup`)과 선발 라인업 표 — 기본 '최근20' 은 예전 그대로.
    pen_all = {차전: {팀: [이름]}}(11-01) — 그 차전에 그 팀 선발 자원도 전원 불펜 대기: 적은 투수는 나올 수 있는 확률 1.0, 그 팀 불펜 순서는
    경기마다 무작위(마지막 경기 등). 2일 안에 선발로 나온 투수는 그대로 빠짐. 비면 예전 그대로.
    only_next = True(11-04 사용자 "2차전 돌리면 2차전만") — 다음 경기 하나만 굴리고 시리즈 최종 결과 표는 빈 표(남은 차전 · n_future 안 씀). 기본 False 는 예전 그대로.
    pit_dist = True(11-04 사용자) — 투수 표에 항목별 평균 · 중앙값 · 최빈값(+ 비율) 열을 더함(경기마다 투수 기록을 모음, 메모리 조금 더). 기본 False 는 예전 그대로.
    rules = `_4_ps_pull.Rules`(11-04 사용자) — 선발 교체 3칸 · 마무리 규칙 · 불펜(이닝 단위 비율). 투수 표: 투수마다 개인 성적 +
    '불펜 몫 %'(나올 확률 비율), 역할 = 선발 · 불펜(비율) · 마무리. 기본 None 은 예전 그대로.
    rules = `_4_ps_new.NewRules`(11-17) — 3번 엔진 + 포스트시즌 보정. 투수 표 역할 = 선발 · 불펜 · 불펜(세이브 상황 최다 — 표시만), '나올 수 있는 확률' 열 없음."""
    hi, lo = sorted(seed_rank, key=lambda t: seed_rank[t])
    code = ROUND_CODE[rnd]
    pat = SC.home_pattern(rnd, SEA.season); need0 = dict(zip((hi, lo), SC.WINS[rnd]))
    played = SEA.games[SEA.games.game_id.astype(str).str[:4].eq(code)
                       & SEA.games.home_team.isin([hi, lo]) & SEA.games.away_team.isin([hi, lo])]
    wins = {hi: 0, lo: 0}
    for d in played.itertuples(index=False):
        if d.final_home_score != d.final_away_score:
            wins[d.home_team if d.final_home_score > d.final_away_score else d.away_team] += 1
        elif rnd == "와일드카드":
            wins[hi] = need0[hi]
    k0 = len(played)
    need = {t: need0[t] - wins[t] for t in (hi, lo)}
    memo = [f"{rnd} {hi}(상위) vs {lo} — 지금까지 {k0}경기 {hi} {wins[hi]}승 · {lo} {wins[lo]}승"]
    if need[hi] <= 0 or need[lo] <= 0:
        return pd.DataFrame(), pd.DataFrame(), {}, memo + ["시리즈 끝남"]
    date0 = dates[k0]
    S = SEA.state(date0)
    RR = RS.runner_rates(OPS, weights, upto=str(date0).replace("-", ""), cur_season=SEA.season,
                         k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
    X = IND.extras(PA_reg, OPS, SEA, S, weights, date0)
    app = SC.appearances(SEA.pa)
    sp_pool = set(app[(app.role == "선발") & (app.season == SEA.season)].groupby("p").size().loc[lambda s: s >= 5].index)
    LU = {}
    for t in (hi, lo):
        lu, src, miss, sw = lineup_for(SEA, S, t, ent, lineups.get(t), date0, rule=lu_rule, LU=lu_table)
        LU[t] = lu
        memo.append(f"{t} 라인업 — {src}" + (f" · 못 찾음 {miss}" if miss else "") +
                    (f" · 기록 없음/엔트리 밖 → 대체 {sw}" if sw else ""))
    rows, probs, detail = [], [], {}
    n_games = sum(need.values()) - 1
    if only_next:                                                            # 11-04 — 다음 경기만
        n_games = min(n_games, 1)
    for j in range(n_games):
        g = k0 + j
        if g >= len(pat) or g >= len(dates):
            break
        date = dates[g]
        home = hi if pat[g] == "H" else lo
        away = lo if home == hi else hi
        sp = {t: sp_plan[t][g] if g < len(sp_plan[t]) else sp_plan[t][-1] for t in (hi, lo)}
        recent = {t: [sp_plan[t][i] for i in range(max(0, g - 2), g) if i < len(sp_plan[t])
                      and (pd.Timestamp(date) - pd.Timestamp(dates[i])).days <= 2] for t in (hi, lo)}
        pens, av, LUg = {}, {}, dict(LU)
        pall = (pen_all or {}).get(g + 1, {})
        for t in (hi, lo):
            e = dict(ent.get(t, {}))
            gxd = (game_exclude or {}).get(g + 1, {}).get(t, {})
            gx = [c for _, c in codes(SEA.pa, SEA.season, t, gxd.get("투수", []))[0]]
            gxb = {c for _, c in codes(SEA.pa, SEA.season, t, gxd.get("타자", []))[0]}
            if gxb & set(LU[t]):                                                  # 그 차전만 못 나오는 타자 → 빈자리 채움
                bat = [c for c in e.get("타자", []) if c not in e.get("벤치", []) and c not in gxb]
                LUg[t] = SC._fill(S, [None if c in gxb else c for c in LU[t]], bat)
                memo.append(f"{g + 1}차전 {t} 라인업 — 못 나오는 타자 자리를 대체: {[c for c in LU[t] if c in gxb]} → {[c for c in LUg[t] if c not in LU[t]]}")
            e["투수"] = [c for c in e.get("투수", []) if c not in e.get("불펜제외", []) and c not in recent[t] and c not in gx]
            pens[t], a_ = SC.pen_for(SEA, S, t, sp[t], e, sp_pool, app, date0, fat, sp_rates)
            if pall.get(t):                                                       # 11-01 — 선발 자원 전원 대기(확률 1.0)
                full, pmiss = codes(SEA.pa, SEA.season, t, pall[t])
                full = [c for _, c in full if c in pens[t]]
                a_ = {**a_, **{c: 1.0 for c in full}}
                memo.append(f"{g + 1}차전 {t} — 선발 자원 전원 대기(나올 수 있는 확률 1.0 · 불펜 순서 무작위): {len(full)}명"
                            + (f" · 못 찾음/불펜 후보 아님 {pmiss}" if pmiss else ""))
            av.update(a_)
        n = n_next if j == 0 else n_future
        NEW = getattr(rules, "NEW", False)                                   # 11-17 새 엔진(`_4_ps_new.NewRules`) — 불펜 후보 피로 · 최근 등판 = 그 차전 날짜 기준
        r = SC.play(SEA, S, RR, {**X, "date": str(date)[:10]} if NEW else X, home, away, LUg[home], LUg[away], sp[home], sp[away], pens[home], pens[away], av, pull_c,
                    stadium_of(PA_reg, SEA.season, home), n, seed + g, crisis, shuffle=[t for t in (hi, lo) if pall.get(t)],
                    plog=pit_dist and pit_out is not None, rules=rules)
        hw = float((r["home"] > r["away"]).mean()); tie = float((r["home"] == r["away"]).mean())
        p_hi = hw if home == hi else 1 - hw - tie
        if pit_out is not None:
            RG = r.get("rules")
            staff = {t: [sp[t]] + list(pens[t]) for t in (hi, lo)}
            rows_p = _pit_rows(r, g + 1, date, staff, sp, av, n)
            if RG and NEW:                                                        # 11-17 새 엔진 — 마무리는 데이터(세이브 상황 등판 최다 — 표시만), 나올 수 있는 확률(옛 피로 표)은 안 씀
                for row in rows_p:
                    row.pop("나올 수 있는 확률", None)
                    if row["code"] == RG["closer"].get(row["팀"]) and row["역할"] != "선발":
                        row["역할"] = "불펜(세이브 상황 최다)"
            elif RG:                                                              # 11-04 — 마무리 · 불펜 비율 표시(등판확률 = 시뮬레이션)
                for row in rows_p:
                    t, c = row["팀"], row["code"]
                    cs, ps_, _ = RG["bull"].get(t, ([], [], []))
                    if c == RG["closer"].get(t):
                        row["역할"] = "마무리"; row["나올 수 있는 확률"] = 1.0
                    elif c in list(cs):
                        i_ = list(cs).index(c)
                        row["역할"] = "불펜(비율)"
                        row["불펜 몫 %"] = round(100 * float(ps_[i_]) / float(np.sum(ps_)), 2)
                        if c not in rules.pool:
                            row["나올 수 있는 확률"] = 1.0
            pit_out.extend(rows_p)
        probs.append((p_hi, tie))
        for t in (hi, lo):
            mine, theirs = (r["home"], r["away"]) if t == home else (r["away"], r["home"])
            w_, l_ = int((mine > theirs).sum()), int((mine < theirs).sum())
            p = w_ / max(w_ + l_, 1)
            rows.append({"차전": g + 1, "날짜": date, "홈": home, "팀": t, "상대": hi if t == lo else lo,
                         "선발": sp[t], "상대 선발": sp[hi if t == lo else lo],
                         "예상 득점(평균)": round(float(mine.mean()), 3), "예상 실점(평균)": round(float(theirs.mean()), 3),
                         "득점 중앙값": float(np.median(mine)), "실점 중앙값": float(np.median(theirs)),
                         "승률(무승부 뺌)": round(p, 4), "±": round(float(np.sqrt(p * (1 - p) / max(w_ + l_, 1))), 4),
                         "무승부": round(tie, 4), "굴린 수": n, "분포": "|".join(str(int(v)) for v in np.bincount(mine.astype(int)))})
        if j == 0:
            for t, side in ((home, "home"), (away, "away")):
                med = np.asarray(r["bat_med"][side])
                detail[t] = pd.DataFrame(med, columns=list(RS.BAT_STATS)).assign(타순=range(1, 10), code=LUg[t])
        if log:
            log(f"  {g + 1}차전 {date} {away}@{home} · {sp[away]} vs {sp[home]} · {hi} 승률 {p_hi / max(1 - tie, 1e-9):.3f} (n {n:,})")
    if only_next:                                                            # 11-04 — 다음 경기만이면 시리즈 확률 없음
        return pd.DataFrame(rows), pd.DataFrame(columns=["결과", "승자", "확률"]), detail, memo
    dist = series_dist(probs, need[hi], need[lo], tie_to_a=(rnd == "와일드카드"))
    fin = pd.DataFrame([{"결과": f"{hi} {a + wins[hi] if isinstance(a, int) else a} : {b + wins[lo] if isinstance(b, int) else b} {lo}",
                         "승자": (hi if (a == need[hi] or a == "무승부 진출") else lo), "확률": round(p, 4)}
                        for (a, b), p in dist.items()]).sort_values("확률", ascending=False)
    return pd.DataFrame(rows), fin, detail, memo

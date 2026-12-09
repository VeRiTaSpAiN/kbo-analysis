"""
시즌 성적 · 보정 성적 (2026-10-18 사용자 — 9번 노트북)
=====================================================
  기록 성적 — 공식 규칙(타석 · 타수 · 안타 … 희생플라이 · 희생번트 · 실책 출루, `_1_naver_batters.pa_table` 판정 그대로).
  보정 성적 — **누구를 상대로 했나**를 걷어 낸 성적: 타자는 '리그 평균 투수만 상대했다면', 투수는 '리그 평균 타자만 상대했다면'.
     보정 1 = 상대 선수만, 보정 2 = 상대 선수 + 좌우(타자 손 × 투수 손) + 구장 + 홈 · 원정(사용자 10-18: 둘 다 해서 비교).

모형 — 다항 로짓(우리 엔진의 log5 · 오즈비를 결과 종류 여러 개로 넓힌 것), 타석 i 의 결과 c:
    log P(c) / P(땅볼) = α_c + 타자_b,c + 투수_p,c (+ 좌우_c + 구장_c + 홈_c)
  결과 종류 9개(뭉치지 않음): 삼진(낫아웃 포함) · 볼넷 · 사구 · 1루타(내야안타 포함) · 2루타 · 3루타 · 홈런 · 땅볼 · 뜬공(내야뜬공 · 희생플라이 포함).
  모형 밖(실제 수 그대로): 고의4구 · 희생번트 · 타격방해, 그리고 희생 시도 번트(주자 있고 2아웃 전) — 작전 · 벤치 결정이라 상대 수준과 무관.
  타자 · 투수를 **한 모형에서 함께** 맞춤 — 투수 피홈런율도 그 투수가 만난 타자들에 따라 달라지므로(강타자만 만난 투수는 나빠 보임).

수축(사용자 10-18: 시험해서 고르기, 리그 평균 말고 더 나은 방식도) — 선수 효과마다 사전 평균 μ · 세기 λ(타석 수 단위):
    A 그냥 둠(λ ≈ 0) · B 리그 평균(μ = 0) · C 본인 전년도들(μ = 2024 · 25 로 맞춘 그 선수 효과, 없으면 0)
  시험 = 그 시즌 경기를 둘로 나눠(홀 · 짝 경기) 한쪽으로 맞추고 다른 쪽 타석 결과를 맞히는 교차검증(타석당 로그우도). 2024 · 25 · 26.
보정 성적 만들기 — 상대 선수 효과는 고른 수축 판으로, **그 선수 자신은 수축 없이**(그 선수가 실제로 한 것) 다시 맞춘 뒤
  리그 실제 타석들의 상대 · 좌우 · 구장 · 홈 분포(같은 손 선수 기준)로 평균한 확률로 바꿔 셈 — 효과 0 을 '평균'으로 쓰면 수축 때문에 모두 한쪽으로 밀림.

통계적으로 짚을 점
  - 단순 비율 보정(홈런 × 리그 피홈런율 ÷ 그 투수 피홈런율)은 ① 표본 적은 투수(10타석 2피홈런 = 20 %)가 튀고 ② 그 투수 기록에
    이 타자 몫이 섞이고 ③ 투수 기록이 만난 타자 수준에 물들어 있음 → 수축 + 함께 맞추기로 셋 다 처리.
  - 보정 성적은 '그 선수가 한 것'을 상대 수준만 바꿔 다시 센 것이라 표본 잡음은 그대로 — 100타석 선수의 보정 타율도 ±.04 정도 흔들림.
  - 구장 효과는 그 시즌 한 해로 재므로 경기가 적은 제2구장(포항 · 울산 등)은 크게 튐 → 구장만 λ(공개본에서 뺌)로 리그 쪽 수축.
  - 투수 이닝은 타석 사이 아웃 수 차이로 셈(견제사 · 도루사로 끝난 결과 없는 타석의 아웃은 그때 투수에게, 11-08). 자책점 없음.
"""

import hashlib
import inspect
import io
import re
from fractions import Fraction

import numpy as np
import pandas as pd

import _1_naver_batters as NB
import _1_rule915 as R915
import _1_team as TM          # 12-02 — 타석표에 옛 구단 이름(키움)이 남아 있으면 멈춤
import _3_walkoff as WO       # 12-04 사용자 8 — 끝내기 안타 몫의 끝내기 판정 = 끝내기 조건 한 함수(예전 이 모듈 안 사본 — 같은 조건)
import _4_ver as VER          # 12-02 사용자 — 구장 이름(옛 대전 · 한밭 = '한밭' · 2025-03-28 부터 대전 = '대전 볼파크', `VER.park_name`)

CATS = ["GO", "K", "BB", "HBP", "1B", "2B", "3B", "HR", "FO"]          # 0 = 땅볼(기준)
# 12-02 사용자 — 2-0 · 3-0 · 3-1 카운트의 고의4구는 보정 모형에서만 볼넷(cat = BB · 표시 칸 `an_ibb_bb`). 기록 표의 공식 고의4구(IBB) 칸 · outcome 은 그대로.
#   정본은 `_4_season_sim.IBB_AS_BB` — 이 값은 사본(9 · 10 · 11번 열쇠에 엔진 모듈을 넣지 않게). 다르면 `_4_pitchdiff` 가 import 때 멈춤
IBB_AS_BB = ((2, 0), (3, 0), (3, 1))
CAT_OF = {"K": "K", "K1B": "K", "BB": "BB", "HBP": "HBP", "1Bi": "1B", "1B": "1B", "2B": "2B", "3B": "3B", "HR": "HR",
          "GO": "GO", "FO": "FO", "FOi": "FO"}
C = len(CATS)
TINY = 0.05

# ------------------------------------------------------------ 끝내기 안타 몫(사용자 결정 2026-11-28 — 분석에서만, 공식 기록 · cat 은 그대로)
#   규칙 9.06(f): 끝내기 안타는 결승 주자가 간 만큼만 루타(담장 넘긴 홈런은 예외) → 2 · 3루타성 타구가 1 · 2루타로 기록됨.
#   분석에서는 그 타석 결과를 하나로 정하지 않고 1 · 2 · 3루타 몫으로 나눔: 같은 시즌 · 같은 방향 안타(끝내기 아닌 것)의 리그 1 · 2 · 3루타 비율에서
#   기록 루타 이상만 남겨 다시 나눔(진짜 루타 ≥ 기록 루타). 기준 비율은 9회 이후 · 3점 차 이내 · 주자 있음으로 좁힌 안타(외야가 앞으로 나와 있으므로),
#   그 방향의 좁힌 안타가 WO_MIN 개 미만이면 같은 방향 전체. 그 방향 안타에 기록 이상 루타가 하나도 없으면 기록 그대로.
#   끝내기 = 경기 마지막 타석 · 말 공격 · 홈팀 승 · 타석 전 홈 점수 ≤ 원정 점수(그 타석에서 결승점, 비로 끝난 경기 제외). 홈런은 나누지 않음.
#   2022 ~ 26 정규시즌 130타석 — 루타 170 → 199.0(11-28 읽기 보고). 2027 부터는 직접 판정(그때 바꿈).
WO_COLS = ["an_wo_1B", "an_wo_2B", "an_wo_3B"]          # 끝내기 안타 타석의 1 · 2 · 3루타 몫(그 밖 타석은 빈 값) — 분석 칸(an_)
WO_MIN = 30                                              # 좁힌 기준 비율을 쓰는 최소 안타 수(지난 타점 보고의 '표본 30 미만이면 합침'과 같은 값)
WO_HIT = {"1B": 1, "1Bi": 1, "2B": 2, "3B": 3}            # 나누는 안타(타석표 outcome) → 기록 루타
_RX_DIR = re.compile(r"\s*(1루타|2루타|3루타|내야안타|번트안타|안타)$")   # 타석 결과 글 '이름 : 방향 N루타' 에서 방향만 남김


def walkoff_shares(x, wo, res, inning, away_s, home_s, on_base):
    """타석표 x(pa_records 안, 같은 줄 순서) → 끝내기 안타 타석의 1 · 2 · 3루타 몫 표(WO_COLS + 'an_wo_기준'). 그 밖 타석은 빈 값.
    wo = 경기 마지막 타석 · 말 공격 · 홈팀 승(pa_records 의 끝내기 판정), res = 타석 결과 글, inning · away_s · home_s · on_base = 타석 첫 공의 회 · 점수 · 주자 있음.
    기준 비율은 x 안의 같은 시즌 타석에서만 셈."""
    nb = pd.Series(x["outcome"].values).map(WO_HIT).values.astype(float)
    hit = ~np.isnan(nb)
    bad = wo & hit & (np.isnan(home_s) | np.isnan(away_s))             # 11-28 검토 — 점수 칸이 비어 끝내기 판정이 조용히 빠지지 않게
    if bad.any():
        raise ValueError(f"walkoff_shares: 경기 마지막 안타 타석의 점수 칸이 비었습니다 — {list(x.loc[bad, 'game_id'])[:5]}")
    tgt = wo & hit & (home_s <= away_s)
    d = pd.Series(res).fillna("").astype(str).str.split(":").str[-1].str.strip().str.replace(_RX_DIR, "", regex=True).str.strip().values
    nod = tgt & (d == "")
    if nod.any():                                                      # 11-28 검토 — 방향을 못 읽은 끝내기 안타끼리 묶이지 않게
        raise ValueError(f"walkoff_shares: 끝내기 안타의 방향 글을 못 읽었습니다 — {list(zip(x.loc[nod, 'game_id'], pd.Series(res)[nod]))[:5]}")
    bat_home = x["bat_team"].values == x["home_team"].values
    diff = np.where(bat_home, home_s - away_s, away_s - home_s)
    narrow = (inning >= 9) & (np.abs(diff) <= 3) & on_base
    season = x["season"].values
    ref = hit & ~wo & (d != "")
    S = np.full((len(x), 3), np.nan)
    src = np.full(len(x), None, object)
    for i in np.flatnonzero(tgt):
        m = ref & (d == d[i]) & (season == season[i])
        lab = "같은 방향 전체"
        if (m & narrow).sum() >= WO_MIN:
            m, lab = m & narrow, "9회 이후 · 3점 차 이내 · 주자 있음"
        c = np.bincount(nb[m].astype(int), minlength=4)[1:4].astype(float)
        b0 = int(nb[i])
        c[:b0 - 1] = 0.0
        if c.sum() == 0:
            c, lab = np.eye(3)[b0 - 1], lab + " · 기록 이상 없음 → 기록 그대로"
        S[i] = c / c.sum()
        src[i] = f"{lab} ({d[i]})"
    out = pd.DataFrame(S, columns=WO_COLS, index=x.index)
    out["an_wo_기준"] = src
    return out


def walkoff_note(pa):
    """타석표(여러 시즌) → 시즌마다 끝내기 안타 몫 한 줄 알림(11-28 검토 — 몇 타석 · 기록 루타 → 몫 루타 · 기준 종류). 노트북 코드 셀 2 가 찍음."""
    out = []
    for s, t in pa[pa[WO_COLS[0]].notna()].groupby("season"):
        rec = int(t["outcome"].map(WO_HIT).sum())
        sh = float((t[WO_COLS].to_numpy(float) * [1, 2, 3]).sum())
        kinds = t["an_wo_기준"].str.replace(r"\s*\(.*\)$", "", regex=True).value_counts().to_dict()
        out.append(f"  {s} 끝내기 안타 {len(t)}타석 — 루타 기록 {rec} → 몫 {sh:.1f}(분석만 · 공식 기록 그대로) · 기준 {kinds}")
    return out


def cat_matrix(x):
    """모형 타석 x(cat 있음) → 결과 9종 행렬(타석 × 9) — 보통 타석은 기록 결과 하나에 1, 끝내기 안타 타석은 1 · 2 · 3루타 몫(WO_COLS, 사용자 11-28).
    x 에 WO_COLS 가 없으면(옛 타석표) 멈춤 — 조용히 기록 결과 그대로 쓰지 않게."""
    Y = np.zeros((len(x), C))
    Y[np.arange(len(x)), x["cat"].map({c: i for i, c in enumerate(CATS)}).values.astype(int)] = 1.0
    S = x[WO_COLS].to_numpy(float)
    m = np.flatnonzero(~np.isnan(S).any(1))
    if len(m):
        Y[m] = 0.0
        Y[np.ix_(m, [CATS.index(c) for c in ("1B", "2B", "3B")])] = S[m]
    return Y


def src_key(*objs):
    h = hashlib.md5()
    for o in objs:
        h.update(inspect.getsource(o).encode() if callable(o) else repr(o).encode())
    return h.hexdigest()[:16]


# ============================================================ 1. 타석표(공식 판정)
WALK_ADV = {(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)}      # 규칙 9.16⒣ — 이 볼카운트로 넘긴 볼넷은 앞 투수 (`_1_official` 과 같음)
_RX_PCH = re.compile(r"투수\s+(.+?)\s*:\s*투수\s+(.+?)\s*\(으\)로 교체")


def _n_out_text(res, segs):
    """그 타석 글에 적힌 아웃 수 — 타자 결과에 '아웃'(낫아웃 출루 글은 빼고 봄 — '낫 아웃 (포수 태그아웃)' 은 아웃) + 주자 글마다 '아웃'.
    segs = 그 타석 주자 글(겹친 글은 한 번만). 경기 마지막 타석 · 끝내기 · 타석 도중 교체에만 씀."""
    res = re.sub(r"낫\s?아웃", "", res if isinstance(res, str) else "")
    return int("아웃" in res) + sum(1 for e in segs if "아웃" in e)


def _segs(rows):
    """타석 줄들 → 주자 글(runner_events · runner_moves) 순서대로, 겹친 글은 한 번만 — [(글, 줄 번호)]."""
    out, seen = [], set()
    for k, (ev, mv) in enumerate(zip(rows["runner_events"].values, rows["runner_moves"].values)):
        for col in (ev, mv):
            if isinstance(col, str):
                for e in col.split(" | "):
                    e = e.strip()
                    if e and e not in seen:
                        seen.add(e); out.append((e, k))
    return out


def pa_records(p):
    """투구 df → 타석 df: `_1_naver_batters.pa_table` 판정 + 투수 · 손 · 구장 · 홈 · 아웃."""
    for _c in ("bat_team", "field_team", "home_team"):       # 12-02 — 구단 이름이 바뀐 뒤(키움 → 히어로즈) 옛 타석표를 읽으면 멈춤
        if _c in p.columns:
            TM.must_clean(p[_c], f"타석표 {_c}")
    pa = NB.pa_table(p)
    d = R915.apply(p).sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = d.groupby(["game_id", "pa_no"], sort=False)
    first, last = g.first(), g.last()
    keep = pd.Series(last["pa_result"].values).fillna("").str.strip().ne("").values
    # 아웃 수(투수 이닝) — 결과 없는 타석(도루실패 · 견제사로 이닝이 끝나 타자가 다음 이닝에 다시 나오는 줄)까지 넣어 셈.
    #   같은 반이닝 다음 타석 시작 아웃 − 지금 시작 아웃, 반이닝 마지막 타석은 3 − 지금 아웃,
    #   경기 마지막 타석이 끝내기(말 공격 · 홈팀 승)면 그 타석 글에 적힌 아웃(끝내기 희생플라이 등).
    #   결과 없는 타석의 아웃은 그때 투수 몫 → 앞 타석 줄의 carry_outs · carry_pc 에 실어 둠.
    #   (11-08 고침 — 예전엔 ① 9회 이후 말 공격의 경기 마지막 타석을 모두 0 으로 둬서 홈팀이 9회말 공격 뒤 진 경기의
    #    마지막 아웃이 빠졌고(2026 362경기 · 378아웃 = 126이닝, 대부분 원정팀 마무리) ② 결과 없는 타석의 아웃이 앞 타석
    #    투수에게 붙었음(2026 27 투수-경기).)
    gid_all = first.index.get_level_values(0).values
    keys_all = first.index
    o0 = pd.to_numeric(first["outs"], errors="coerce").fillna(0).values
    dd = d.set_index(["game_id", "pa_no"])
    has = lambda c: c in d.columns
    # 공 없이 끝난 줄(자동 고의4구 · 견제사 등)에 투수 교체가 함께 적혀 있으면 원본 줄의 투수 코드는 바뀌기 전 투수
    #   → 교체로 들어온 투수 = 같은 반이닝 다음 공을 던진 투수(없으면 그 시즌 같은 팀 같은 이름 투수). 공식 기록과 같음(11-08).
    pc_raw = pd.to_numeric(last["pitcher_code"], errors="coerce").values
    pc_all = pc_raw.copy()
    no_pitch = (pd.Series(last["pitch_text"].values).fillna("").str.strip().eq("").values
                if has("pitch_text") else np.zeros(len(last), bool))
    subs_l = last["subs"].values if has("subs") else [None] * len(last)
    half_all = first["half"].astype(str).values
    inn_all = first["inning"].astype(str).values
    hk_all = gid_all + "_" + inn_all + half_all
    n2c = (d.dropna(subset=["pitcher_code"]).groupby(["field_team", "pitcher_name"]).pitcher_code
             .agg(lambda x: x.iloc[0] if x.nunique() == 1 else np.nan))
    ft_all = last["field_team"].values if has("field_team") else [None] * len(last)
    for i in np.flatnonzero(no_pitch):
        if not isinstance(subs_l[i], str):
            continue
        m = list(_RX_PCH.finditer(subs_l[i]))
        if not m:
            continue
        nxt_pitch = [j for j in range(i + 1, min(i + 4, len(last))) if hk_all[j] == hk_all[i] and not no_pitch[j]]
        if nxt_pitch:
            pc_all[i] = pc_raw[nxt_pitch[0]]
        else:
            c = n2c.get((ft_all[i], m[-1].group(2).strip()))
            if c is not None and not pd.isna(c):
                pc_all[i] = float(c)
    # 결과 없는 줄 중 공 · 주자 글이 하나도 없는 줄(경기 끝 뒤에 붙은 빈 줄 · 우천 중단 뒤 빈 줄)은 순서에서 뺌
    ev_l = pd.Series(last["runner_events"].values if has("runner_events") else [None] * len(last)).fillna("").str.strip().ne("").values
    valid = keep | ~no_pitch | ev_l
    v = np.flatnonzero(valid)
    gv = gid_all[v]
    hk = pd.Series(hk_all[v])
    same = hk.eq(hk.shift(-1)).values
    last_g = pd.Series(gv).ne(pd.Series(gv).shift(-1)).values
    walk = last_g & (half_all[v] == "B") & (
        pd.to_numeric(first["final_home_score"], errors="coerce").values[v]
        > pd.to_numeric(first["final_away_score"], errors="coerce").values[v])
    o0v = o0[v]
    nxt = np.r_[o0v[1:], 0]
    om_v = np.where(same, np.clip(nxt - o0v, 0, None), np.clip(3 - o0v, 0, 3)).astype(float)
    # 경기 마지막 줄 — 끝내기면 그 타석 글의 아웃, 아니면 min(3 − 시작 아웃, 글의 아웃)(우천 등으로 이닝 도중 끝난 경기)
    for k in np.flatnonzero(last_g):
        i = v[k]
        rows = dd.loc[[keys_all[i]]]
        n = _n_out_text(last["pa_result"].values[i], [e for e, _ in _segs(rows)])
        om_v[k] = n if walk[k] else min(om_v[k], n)
    om = np.zeros(len(keep)); om[v] = om_v
    # 결과 없는 타석의 아웃은 그때 투수 몫 → 앞 타석 줄의 carry_outs · carry_pc 에 실어 둠
    carry_o = np.zeros(len(om)); carry_pc = np.full(len(om), np.nan)
    kept_idx = np.flatnonzero(keep)
    for i in np.flatnonzero(~keep & (om > 0)):
        cand = kept_idx[(gid_all[kept_idx] == gid_all[i])]
        if not len(cand):
            continue
        before = cand[cand < i]
        j = before[-1] if len(before) else cand[0]
        carry_o[j] += om[i]
        carry_pc[j] = pc_all[i]
    # 투수가 바뀌는 자리의 주자 아웃(도루실패 · 견제사)
    #   ① 새 투수 첫 공 앞의 일(runner_events_pre 에 '아웃')은 그 줄 투수 몫 — 원본은 그 아웃을 이 타석 시작 아웃에 이미 넣어
    #      앞 타석(앞 투수)에 붙음 → 옮김.
    #   ② 타석 도중 교체 — 앞 투수가 던진 공 뒤 아웃 수가 늘었으면(다음 줄에 '첫 공 앞' 아웃 글이 없을 때) 그 아웃은 앞 투수 몫
    #      (도루 저지 등 공에 딸린 아웃). 투수 견제로 잡은 아웃은 바뀐 뒤 투수 몫이라 옮기지 않음.
    #   옮긴 아웃은 mid_outs · mid_pc(그 줄 투수와 다를 때) 또는 그 줄 아웃(같을 때)으로.
    mid_o = np.zeros(len(om)); mid_pc = np.full(len(om), np.nan)
    pc_first = pd.to_numeric(first["pitcher_code"], errors="coerce").values
    pre_out = (pd.Series(first["runner_events_pre"].values if has("runner_events_pre") else [None] * len(first))
               .fillna("").map(lambda t: sum(1 for e in t.split(" | ") if "아웃" in e)).values)
    pos_v = {i: k for k, i in enumerate(v)}
    for i in np.flatnonzero(valid & (pre_out > 0)):
        k = pos_v[i]
        if k == 0 or not same[k - 1]:
            continue
        j = v[k - 1]
        pj = pc_raw[j] if keep[j] else pc_all[j]
        if pj == pc_first[i]:
            continue
        n = min(pre_out[i], om[j])
        if n <= 0:
            continue
        om[j] -= n
        if pc_first[i] == pc_raw[i]:
            om[i] += n
        else:
            mid_o[i] += n; mid_pc[i] = pc_first[i]
    for i in np.flatnonzero(keep & (pc_first != pc_raw)):
        rows = dd.loc[[keys_all[i]]]
        pcs = pd.to_numeric(rows.pitcher_code, errors="coerce").values
        ov = pd.to_numeric(rows.outs, errors="coerce").fillna(0).values
        pre = (rows["runner_events_pre"].fillna("").values if has("runner_events_pre") else [""] * len(rows))
        n, who = 0, np.nan
        if any("아웃" in e and "견제" in e for e, _ in _segs(rows)):
            continue                     # 투수 견제로 잡은 아웃은 바뀐 뒤 투수 몫(공식 기록 — 2024 · 25 대조)
        for k in range(len(pcs) - 1):
            if pcs[k] != pcs[-1] and ov[k + 1] > ov[k] and "아웃" not in pre[k + 1]:
                n += ov[k + 1] - ov[k]; who = pcs[k]
        n = min(n, om[i])
        if n > 0:
            om[i] -= n
            mid_o[i] += n; mid_pc[i] = who
    om, carry_o, carry_pc, mid_o, mid_pc, pc_k = om[keep], carry_o[keep], carry_pc[keep], mid_o[keep], mid_pc[keep], pc_all[keep]
    first, last = first[keep], last[keep]
    assert len(first) == len(pa) and (first.index.get_level_values(0) == pa.game_id.values).all()
    # 규칙 9.16⒣ (11-08 사용자 "파싱할 때는 실제 기록과 같아야") — 타석 도중 바뀐 투수의 볼넷 · 고의4구:
    #   앞 투수가 2-0 · 2-1 · 3-0 · 3-1 · 3-2 로 넘겼으면 그 타석(상대타자 · 볼넷)은 앞 투수 기록.
    #   기록 성적(pitching_table)만 rec_pitcher_code 로 셈 — 보정 모형은 실제로 던진 투수(pitcher_code) 그대로.
    #   12-02 사용자 — 기록 투수는 타석표의 `rec_pitcher_code` 칸 한 곳에서(1번 `parse_relay` 가 만듦 — 블록이 나뉜 타석 · 공 없는 줄까지 같은 규칙).
    #   여기서 따로 바로잡던 계산은 없앰. 칸이 없으면(1번을 다시 돌리기 전의 옛 타석표) 멈춤.
    if "rec_pitcher_code" not in d.columns:
        raise KeyError("타석표에 `rec_pitcher_code`(기록 투수) 칸이 없습니다 — 12-02 부터 1번(_1_collect)이 만듭니다. 1번을 다시 돌려 `kbo_*.csv` 를 새로 만드세요")
    _rv = pd.to_numeric(last["rec_pitcher_code"], errors="coerce").values      # 타석 결과 줄의 값(groupby.last 는 빈 값을 건너뜀)
    if np.isnan(_rv).any():                                                     # 12-02 검토 — 빈 기록 투수를 던진 투수로 조용히 채우지 않고 멈춤(엔진 `SS.pa_table` 과 같게)
        raise ValueError(f"기록 투수 칸이 빈 타석 {int(np.isnan(_rv).sum())}개 — 1번이 끝까지 돌았는지 확인해 주세요: "
                         f"{list(zip(pa.game_id.values[np.isnan(_rv)], first.index.get_level_values(1)[np.isnan(_rv)]))[:10]}")
    if (_rv % 1 != 0).any():                                                    # 12-02 사용자 — 선수 코드는 정수(소수가 있으면 1번 CSV 가 깨진 것)
        raise ValueError(f"기록 투수 칸에 정수가 아닌 값 {int((_rv % 1 != 0).sum())}개 — `kbo_*.csv` 의 `rec_pitcher_code` 칸을 확인해 주세요")
    rec_pc = _rv.astype("int64")                                                # 12-02 사용자 — 던진 투수 칸(`pitcher_code`)과 같은 정수(실수로 두면 글자로 바꿀 때 '12345.0' 이 되어 코드끼리 안 맞음)
    out = pd.DataFrame({
        "game_id": pa.game_id.values, "pa_no": first.index.get_level_values(1), "game_date": pa.game_date.values,
        "season": first["season"].astype(str).str.replace(r"\.0$", "", regex=True).values,
        "stadium": VER.park_names(first["stadium"].values, pa.game_date.values), "home_team": first["home_team"].values,      # 12-02 사용자 — 엔진 · 4번과 같은 구장 이름(원문 '대전' 을 날짜로 가름)
        "bat_team": pa.team.values, "field_team": last["field_team"].values,
        "batter_code": pd.to_numeric(last["batter_code"], errors="coerce").values, "batter_name": last["batter_name"].values,
        "pitcher_code": pd.to_numeric(last["pitcher_code"], errors="coerce").values, "pitcher_name": last["pitcher_name"].values,
        "rec_pitcher_code": rec_pc, "outs_made": om, "carry_outs": carry_o, "carry_pc": carry_pc,
        "mid_outs": mid_o, "mid_pc": mid_pc,
        "stance": last["stance"].values, "throws": last["throws"].values,
        "inning": first["inning"].values, "half": first["half"].values, "outs": pa.outs.values,
        "outcome": pa.outcome.values, "extra": pa.extra.values, "is_sac": pa.is_sac.values, "sf_error": pa.sf_error.values,
    })
    _pn = d.loc[d.pitcher_code.notna(), ["pitcher_code", "pitcher_name"]].drop_duplicates("pitcher_code")      # 12-02 검토 — 기록 투수 이름(투구 줄 전체에서 — 그 타석 결과를 하나도 안 끝낸 투수도)
    out["rec_pitcher_name"] = out.rec_pitcher_code.map(pd.Series(_pn.pitcher_name.to_numpy(), index=pd.to_numeric(_pn.pitcher_code).to_numpy()))
    if out.rec_pitcher_name.isna().any():
        raise ValueError(f"기록 투수 이름을 투구 줄에서 못 찾음: {sorted(set(out.rec_pitcher_code[out.rec_pitcher_name.isna()]))[:10]}")
    _ro = VER.rec_only_note(out.season, out.pitcher_code, out.rec_pitcher_code, out.rec_pitcher_name)      # 12-02 사용자 — 기록 투수로만 나오는 코드는 알림 한 줄(멈추지 않음 · 계산은 그대로)
    if _ro:
        print(_ro)
    out["is_home_bat"] = out.bat_team.eq(out.home_team)
    out["bhand"] = np.where(out.stance.eq("S"), np.where(out.throws.eq("R"), "L", "R"), np.where(out.stance.isin(["L", "R"]), out.stance, "R"))
    out["phand"] = np.where(out.throws.isin(["L", "R"]), out.throws, "R")
    out["cat"] = out.outcome.map(CAT_OF)
    out.loc[out.is_sac.astype(bool), "cat"] = None                     # 희생 시도 번트는 모형 밖
    _bc = pd.to_numeric(last["balls"], errors="coerce").fillna(0).astype(int).values          # 타석 결과 줄 카운트
    _sc = pd.to_numeric(last["strikes"], errors="coerce").fillna(0).astype(int).values
    out["an_ibb_bb"] = out.outcome.eq("IBB").values & np.array([(b_, s_) in IBB_AS_BB for b_, s_ in zip(_bc, _sc)], dtype=bool)
    out.loc[out.an_ibb_bb, "cat"] = "BB"                               # 12-02 사용자 — 모형만 볼넷(outcome = 공식 IBB 그대로)
    # 11-28 사용자 — 끝내기 안타 몫(분석 칸 an_wo_*, cat · outcome 은 공식 그대로). 끝내기 판정은 위 walk(경기 마지막 줄 · 말 · 홈팀 승)와 같음.
    wo_all = np.zeros(len(keep), bool); wo_all[v] = walk
    lost = v[walk & ~keep[v]]
    if len(lost):                                                      # 11-28 검토 — 경기 마지막 줄이 결과 없는 줄(폭투 · 보크 끝내기 등)이면 그 경기는 몫을 안 붙임 — 알림
        print(f"  알림 — 끝내기가 타석 결과 없는 줄로 끝난 경기 {len(lost)}개(끝내기 안타 몫 없음): {list(gid_all[lost])[:5]}")
    num = lambda c: pd.to_numeric(first[c], errors="coerce").values
    on_base = (pd.to_numeric(first["on_1b"], errors="coerce").fillna(0).values != 0) | (pd.to_numeric(first["on_2b"], errors="coerce").fillna(0).values != 0) \
        | (pd.to_numeric(first["on_3b"], errors="coerce").fillna(0).values != 0)
    _wo = WO.mask(out, WO.walkoff_pas(p.reset_index(drop=True)))       # 12-04 사용자 8 — 끝내기 = `_3_walkoff`(경기 마지막 타석 · 말 · 홈팀 승 · 결승점이 그 타석 — 예전 사본과 같은 조건)
    out = pd.concat([out, walkoff_shares(out, _wo, last["pa_result"].values, num("inning"), num("away_score"), num("home_score"), on_base)], axis=1)
    out = out.sort_values(["game_id", "pa_no"]).reset_index(drop=True)
    return out


# ------------------------------------------------------------ 원본(통합 CSV) 시즌별 지문 · 시즌만 읽기 (11-27 시간 줄이기 — 9 · 10 · 11번 코드 셀 2 가 같이 씀)
#   예전: 파일 전체 지문 하나 + 통째로 읽어 시즌을 거름 → 2027 경기가 하루 늘면 지난 시즌 타석표까지 모두 다시 만들었음.
#   지금: 시즌마다 지문(머리글 + 그 시즌 줄들의 내용) → 그 시즌 줄이 그대로면 타석표를 다시 안 만들고, 만들 때도 그 시즌 줄만 읽음.
#   자료형은 SRC_DTYPE 로 고정(2026-11-27 통합 CSV 를 통째로 읽었을 때 pandas 가 고른 것 그대로) — 시즌만 읽어도 통째로 읽은 것과 같은 값이고 다른 시즌 내용에 안 흔들림.
#   머리글에 SRC_DTYPE 에 없는 칸이 생기거나 정수 칸에 빈 값이 생기면 멈춤(조용히 다른 자료형으로 읽지 않음) → 그때 SRC_DTYPE 를 고침.
SRC_CHUNK = 8 << 20
_SRC_STR = ("game_id game_date play_date stadium away_team home_team round_code game_type winner_code win_team win_pitcher lose_pitcher pitch_id half half_kr bat_team "
            "field_team half_src pitcher_name batter_name stance throws pitcher_role prev_pitcher_name pitch_type pitch_result pitch_text pa_result runner_moves "
            "runner_events runner_moves_pre runner_events_pre subs other_events inning_start batter_intro")
_SRC_INT = ("season dheader final_away_score final_home_score pitch_no_in_pa inning pitcher_code batter_code bat_order pitcher_app_no pitcher_pitch_no "
            "pitcher_batters_faced is_pitcher_change outs on_1b on_2b on_3b away_score home_score")
_SRC_FLT = ("rec_pitcher_code pa_no pitch_seq balls strikes speed_kmh speed_mph cross_plate_x top_sz bottom_sz x0 y0 z0 vx0 vy0 vz0 ax ay az plate_x plate_z flight_time pfx_x pfx_z in_zone")
SRC_DTYPE = {**{c: "str" for c in _SRC_STR.split()}, **{c: "int64" for c in _SRC_INT.split()}, **{c: "float64" for c in _SRC_FLT.split()}}


def src_scan(path):
    """통합 CSV 를 한 번 훑어 원본 지문을 시즌별로 — {"all": 파일 전체 지문(`_1_auto.file_hash(path)` 와 같은 값), "season": {시즌: 머리글 + 그 시즌 줄들의 내용 md5},
    "span": {시즌: [(시작 바이트, 끝 바이트), …]}, "head": 머리글 줄}. 시즌 = season 칸 글자('.0' 은 뗌).
    줄마다 시즌을 확인함(시즌이 섞여 놓여 있어도 맞음). 시즌 칸을 못 읽는 줄(빈 줄 등) · 따옴표 안 줄바꿈이 있으면 멈춤(ValueError)."""
    allh, hs, span = hashlib.md5(), {}, {}
    with open(path, "rb") as f:
        head = f.readline(); allh.update(head)
        cols = head.lstrip(b"\xef\xbb\xbf").rstrip(b"\r\n").split(b",")
        if b"season" not in cols:
            raise ValueError(f"{path}: 머리글에 season 칸이 없습니다")
        rx = re.compile(rb"^" + rb"[^,\n]*," * cols.index(b"season") + rb"(\d{4})(?:\.0)?,", re.M)
        pos, rest = len(head), b""

        def put(s, a, b, buf):
            if s not in hs:
                hs[s] = hashlib.md5(head); span[s] = []
            hs[s].update(buf)
            if span[s] and span[s][-1][1] == a:
                span[s][-1] = (span[s][-1][0], b)
            else:
                span[s].append((a, b))
        while True:
            blk = f.read(SRC_CHUNK)
            buf = rest + blk
            if blk:
                cut = buf.rfind(b"\n") + 1
                buf, rest = buf[:cut], buf[cut:]
            else:
                rest = b""
            if buf:
                allh.update(buf)
                n = buf.count(b"\n") + (0 if buf.endswith(b"\n") else 1)
                ss = rx.findall(buf)
                bad, i = len(ss) != n, buf.find(b'"')
                while i >= 0 and not bad:                               # 따옴표가 있는 줄만 봄 — 따옴표 수가 홀수면 줄바꿈이 칸 안에 있는 것
                    a, b = buf.rfind(b"\n", 0, i) + 1, buf.find(b"\n", i)
                    b = len(buf) if b < 0 else b
                    bad, i = buf.count(b'"', a, b) % 2 == 1, buf.find(b'"', b)
                if bad:
                    raise ValueError(f"{path}: {pos:,} 바이트 근처에 시즌 칸을 못 읽는 줄(빈 줄 · 따옴표 안 줄바꿈 등)이 있습니다 — 줄 {n:,} · 읽은 시즌 {len(ss):,}")
                if len(set(ss)) == 1:
                    put(ss[0].decode(), pos, pos + len(buf), buf)
                else:                                                   # 시즌이 바뀌는 덩어리 — 줄마다
                    a = 0
                    for s, line in zip(ss, buf.split(b"\n")):          # 줄 기준은 위 줄 수와 같게 \n 만(칸 안의 \r 에 안 흔들리게)
                        line = line + b"\n" if a + len(line) < len(buf) else line
                        put(s.decode(), pos + a, pos + a + len(line), line); a += len(line)
                pos += len(buf)
            if not blk:
                break
    allh.update(b"\0")
    return {"all": allh.hexdigest()[:12], "season": {s: h.hexdigest()[:12] for s, h in hs.items()}, "span": span, "head": head}


def src_read(path, scan, seasons, usecols=None):
    """통합 CSV 에서 그 시즌(들) 줄만 읽음 — scan = `src_scan(path)`. 자료형은 SRC_DTYPE 고정, season 칸은 글자('.0' 뗌)로 바꿔 돌려줌(통째로 읽어 시즌을 거른 것과 같은 값).
    여러 시즌이면 파일에 놓인 순서대로. 멈추는 때(ValueError): 그 시즌이 파일에 없음 · 머리글에 SRC_DTYPE 에 없는 칸 · 읽은 줄의 지문이 scan 과 다름(그 사이 파일이 바뀜) ·
    자료형이 안 맞음(예: 정수 칸에 빈 값). usecols = 읽을 칸 목록(없는 칸이 있으면 pandas 가 멈춤)."""
    seasons = [seasons] if isinstance(seasons, str) else list(seasons)
    miss = [s for s in seasons if s not in scan["span"]]
    if miss:
        raise ValueError(f"{path}: {miss} 시즌 줄이 없습니다(있는 시즌 {sorted(scan['span'])})")
    head = scan["head"]
    new = [c for c in head.lstrip(b"\xef\xbb\xbf").rstrip(b"\r\n").decode("utf-8").split(",") if c not in SRC_DTYPE]
    if new:
        raise ValueError(f"{path}: 자료형을 정해 두지 않은 칸 {new} — `_4_adjusted.SRC_DTYPE` 에 넣어 주세요")
    hs, bufs = {s: hashlib.md5(head) for s in seasons}, [head]
    with open(path, "rb") as f:
        for a, b, s in sorted((a, b, s) for s in seasons for a, b in scan["span"][s]):
            f.seek(a); buf = f.read(b - a)
            hs[s].update(buf); bufs.append(buf)
    bad = [s for s in seasons if hs[s].hexdigest()[:12] != scan["season"][s]]
    if bad:
        raise ValueError(f"{path}: 지문을 잰 뒤 파일이 바뀌었습니다({bad} 시즌) — 지문을 재는 셀(코드 셀 2, `AD.src_scan`)부터 다시 돌려 주세요")
    raw = io.BytesIO(b"".join(bufs)); del bufs
    try:
        d = pd.read_csv(raw, low_memory=True, dtype=SRC_DTYPE, usecols=usecols)      # 11-27 — 조각 읽기(메모리). 칸마다 자료형을 정해 둬서(SRC_DTYPE) 한 번에 읽은 것과 값 · 자료형이 같음
    except (ValueError, TypeError) as e:
        raise ValueError(f"{path} {seasons}: 못 읽습니다(칸 목록 usecols 또는 정해 둔 자료형 `_4_adjusted.SRC_DTYPE` 이 파일과 안 맞음) — {e}") from e
    if "season" in d.columns:
        d["season"] = d.season.astype(str).str.replace(r"\.0$", "", regex=True)
    return d


# ============================================================ 2. 기록 성적
def _slash(t):
    t["H"] = t[["1B", "2B", "3B", "HR"]].sum(1)
    t["AB"] = t.PA - t.BB - t.IBB - t.HBP - t.SH - t.SF - t.CI
    t["TB"] = t["1B"] + 2 * t["2B"] + 3 * t["3B"] + 4 * t.HR
    t["타율"] = t.H / t.AB.where(t.AB > 0)
    t["출루율"] = (t.H + t.BB + t.IBB + t.HBP) / (t.AB + t.BB + t.IBB + t.HBP + t.SF).where(lambda x: x > 0)
    t["장타율"] = t.TB / t.AB.where(t.AB > 0)
    t["OPS"] = t.출루율 + t.장타율
    return t


def _round_frac(x, d):
    """분수(Fraction)를 소수 d 자리로 — d+1 째 자리에서 반올림, 5 는 올림(0 에서 먼 쪽). 부동소수 오차 없음(11-22)."""
    n = int((abs(x) * 10 ** d + Fraction(1, 2)) // 1)
    return float((-n if x < 0 else n) / Fraction(10 ** d))


def kbo_rate(s, d=3):
    """규칙 9.21 [주] '율을 산출할 때는 소수점 이하 4자리까지 계산하여 반올림한다' — 4자리 아래는 버리고, 4째 자리에서 반올림(5 는 올림)(11-08).
    모든 율 · 합성 율의 마지막 반올림은 이 함수 하나로(11-22 사용자 — 파이썬 round() 는 짝수 쪽 반올림이라 쓰지 않음).
    s 가 Fraction(또는 Fraction 이 든 Series — `kbo_frac`)이면 분수 그대로 정확히(121/400 → .303 · 41/80 → .513 · 13/16 → .813),
    float 이면 예전 식(1e-6 여유 — 보정 성적처럼 개수가 소수인 경우)."""
    if isinstance(s, Fraction):
        return _round_frac(s, d)
    if isinstance(s, pd.Series) and s.dtype == object:
        return s.map(lambda v: _round_frac(v, d) if isinstance(v, Fraction) else float(kbo_rate(pd.Series([v]), d).iloc[0])).astype(float)
    s = pd.to_numeric(s, errors="coerce")
    t = np.floor(s * 10 ** (d + 1) + 1e-6) / 10 ** (d + 1)
    return np.floor(t * 10 ** d + 0.5 + 1e-9) / 10 ** d


def kbo_frac(num, den):
    """개수로 만든 율을 분수 그대로 — 행마다 Fraction(분자, 분모)(둘 다 정수일 때), 분모 ≤ 0 이면 NaN, 개수가 소수(보정 수)면 float.
    더하고 뺀 뒤(OPS = 출루율 + 장타율, ISO = 장타율 − 타율 …) `kbo_rate` 로 한 번만 반올림(11-22 사용자 '(가)')."""
    num, den = pd.Series(num), pd.Series(den)
    out = []
    for a, b in zip(num, den):
        if pd.isna(a) or pd.isna(b) or b <= 0:
            out.append(np.nan)
        elif float(a).is_integer() and float(b).is_integer():
            out.append(Fraction(int(a), int(b)))
        else:
            out.append(float(a) / float(b))
    return pd.Series(out, index=num.index, dtype=object)


WILSON_Z = 1.959964          # Wilson 범위의 z — 95 %


def wilson(k, n, z=WILSON_Z):
    """비율 k ÷ n 의 Wilson 95 % 범위 (아래, 위) — 0 ~ 1 사이 비율(타율 · 출루율 · 삼진% 등)에만 씀(통계 방법 3, 11-27).
    k · n 은 Series(같은 index) 또는 수. 분모가 0 이하 · 결측이면 NaN. 장타율 · OPS 처럼 1 을 넘을 수 있는 값에는 쓰지 않음."""
    k = pd.to_numeric(pd.Series(k), errors="coerce").astype(float)
    n = pd.to_numeric(pd.Series(n), errors="coerce").astype(float)
    n = n.where(n > 0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half).clip(lower=0), (mid + half).clip(upper=1)


def wilson_text(k, n, pct=False):
    """표에 붙이는 Wilson 95 % 범위 글자 — 율은 '0.281 ~ 0.334', pct=True 면 % 로 '18.20 ~ 24.10'. 분모가 0 이면 빈 칸."""
    lo, hi = wilson(k, n)
    m, d = (100.0, 2) if pct else (1.0, 3)
    lo, hi = kbo_rate(lo * m, d), kbo_rate(hi * m, d)          # 끝값도 kbo_rate 반올림(5 는 올림 — 사용자 11-27)
    return pd.Series([f"{a:.{d}f} ~ {b:.{d}f}" if pd.notna(a) and pd.notna(b) else "" for a, b in zip(lo, hi)], index=lo.index)


def add_wilson(t, specs):
    """표 t 의 비율 칸마다 '<칸> 95% 범위' 칸을 바로 뒤에 넣은 새 표 — specs = [(칸 이름, 분자, 분모, % 인가)].
    보이는 율은 그대로 두고 범위만 붙임. 9 · 11번 3부 '기록' 표에만(보정 표에는 안 붙임 — 사용자 11-27)."""
    x = t.copy()
    for name, k, n, pct in specs:
        x.insert(x.columns.get_loc(name) + 1, f"{name} 95% 범위", wilson_text(k, n, pct).reindex(x.index).values)
    return x


def kbb_pct(so, bb, hbp, bf):
    """삼진 − 볼넷 % = (삼진 − 볼넷 − 사구) ÷ 상대타자 × 100 — 고의4구 뺌 · 사구 포함, 4번 16부(`_4_runs_allowed`)와 같은 정의(사용자 11-27).
    bb 는 고의4구를 뺀 볼넷 수(이 모듈 표의 BB 칸)."""
    return (so - bb - hbp) / bf * 100


def _kbo_rates(t):
    """9 · 11번 표의 타율 · 출루율 · 장타율 · OPS → kbo_rate. OPS = 반올림 전 출루율 + 장타율을 더한 뒤 한 번만 반올림(11-22 사용자 결정 '(가)').
    KBO 기록실은 OPS · 피OPS 를 각각 반올림 후 합으로 표시해 0.001 다를 수 있음 — 반올림 방식 차이일 뿐 기록은 같음(사용자 결정 2026-11-22)."""
    obp = kbo_frac(t.H + t.BB + t.IBB + t.HBP, t.AB + t.BB + t.IBB + t.HBP + t.SF)
    slg = kbo_frac(t.TB, t.AB)
    t["타율"] = kbo_rate(kbo_frac(t.H, t.AB))
    t["출루율"] = kbo_rate(obp)
    t["장타율"] = kbo_rate(slg)
    t["OPS"] = kbo_rate(obp + slg)
    return t


def counts(pa, key):
    """선수(또는 팀)마다 공식 기록 수."""
    x = pa.copy()
    x["c"] = x.outcome.map({"K": "SO", "K1B": "SO", "BB": "BB", "HBP": "HBP", "IBB": "IBB", "CI": "CI", "1Bi": "1B", "1B": "1B",
                            "2B": "2B", "3B": "3B", "HR": "HR", "GO": "GO", "FO": "FO", "FOi": "FO"})
    x.loc[x.extra.eq("SH"), "c"] = "SH"
    t = x.pivot_table(index=key, columns="c", values="game_id", aggfunc="size", fill_value=0)
    for c in ["SO", "BB", "HBP", "IBB", "CI", "1B", "2B", "3B", "HR", "GO", "FO", "SH"]:
        if c not in t:
            t[c] = 0
    t["SF"] = x[x.extra.eq("SF")].groupby(key).size().reindex(t.index).fillna(0).astype(int)
    t["ROE"] = x[x.extra.eq("ROE") | x.sf_error.astype(bool)].groupby(key).size().reindex(t.index).fillna(0).astype(int)
    t["PA"] = t[["SO", "BB", "HBP", "IBB", "CI", "1B", "2B", "3B", "HR", "GO", "FO", "SH"]].sum(1)
    t["outs"] = x.groupby(key).outs_made.sum().reindex(t.index).fillna(0)
    t["G"] = x.groupby(key).game_id.nunique().reindex(t.index)
    return _slash(t)


def batting_table(pa, season):
    x = pa[pa.season == season]
    t = _kbo_rates(counts(x, "batter_code"))
    nm = x.groupby("batter_code").batter_name.last(); tm = x.groupby("batter_code").bat_team.agg(lambda s: "/".join(dict.fromkeys(s)))
    t.insert(0, "팀", tm); t.insert(0, "선수", nm)
    cols = ["선수", "팀", "G", "PA", "AB", "H", "2B", "3B", "HR", "BB", "IBB", "HBP", "SO", "SH", "SF", "ROE", "타율", "출루율", "장타율", "OPS"]
    return t[cols].sort_values("PA", ascending=False)


def pitching_table(pa, season):
    x = pa[pa.season == season]
    # 기록 투수 = 9.16⒣ 를 적용한 투수(rec_pitcher_code, 11-08) — 아웃(이닝)은 실제로 아웃을 잡은 그 타석 투수
    key = "rec_pitcher_code" if "rec_pitcher_code" in x else "pitcher_code"
    t = _kbo_rates(counts(x, key))
    t["outs"] = x.groupby("pitcher_code").outs_made.sum().reindex(t.index).fillna(0)
    for oc, pc in (("carry_outs", "carry_pc"), ("mid_outs", "mid_pc")):      # 결과 없는 타석 · 타석 도중 교체 전 아웃(11-08)
        if oc in x:
            t["outs"] += x[x[oc] > 0].groupby(pc)[oc].sum().reindex(t.index).fillna(0)
    nm = x.groupby("pitcher_code").pitcher_name.last().reindex(t.index)
    tm = x.groupby("pitcher_code").field_team.agg(lambda s: "/".join(dict.fromkeys(s))).reindex(t.index)
    if key == "rec_pitcher_code":                                    # 12-02 — 기록 투수로만 나오는 코드(던진 타석 결과가 하나도 없는 투수)의 이름 · 팀
        nm = nm.fillna(x.groupby("rec_pitcher_code").rec_pitcher_name.last().reindex(t.index))      # 이름은 `pa_records` 가 투구 줄에서 붙임(없으면 거기서 멈춤)
        tm = tm.fillna(x.groupby("rec_pitcher_code").field_team.agg(lambda s: "/".join(dict.fromkeys(s))).reindex(t.index))
    st = x.sort_values("pa_no").groupby(["game_id", "field_team"]).pitcher_code.first().value_counts()
    t.insert(0, "팀", tm); t.insert(0, "선수", nm)
    t["선발"] = st.reindex(t.index).fillna(0).astype(int)
    t["이닝"] = (t.outs // 3).astype(int).astype(str) + "." + (t.outs % 3).astype(int).astype(str)
    t = t.rename(columns={"PA": "상대타자"})
    t["삼진%"] = t.SO / t.상대타자 * 100; t["볼넷%(고의4구 포함)"] = (t.BB + t.IBB) / t.상대타자 * 100; t["피홈런%"] = t.HR / t.상대타자 * 100
    t["삼진 − 볼넷 %"] = kbb_pct(t.SO, t.BB, t.HBP, t.상대타자)
    t = t.rename(columns={"타율": "피타율", "출루율": "피출루율", "장타율": "피장타율", "OPS": "피OPS"})
    cols = ["선수", "팀", "G", "선발", "이닝", "outs", "상대타자", "AB", "H", "2B", "3B", "HR", "BB", "IBB", "HBP", "SO", "삼진%", "볼넷%(고의4구 포함)", "삼진 − 볼넷 %",
            "피홈런%", "피타율", "피출루율", "피장타율", "피OPS"]
    return t[cols].sort_values("상대타자", ascending=False)


# ============================================================ 3. 모형
class Data:
    """모형에 넣는 타석(희생 시도 · 고의4구 · 희생번트 · 타격방해 뺌 — 2-0 · 3-0 · 3-1 고의4구는 볼넷으로 들어옴, 12-02) — 정수 번호로.
    투수 = 기록 투수(`rec_pitcher_code`, 12-02 사용자 — 타석 · 삼진 · 볼넷은 기록 투수 몫, 타석 도중 아웃은 던진 투수 몫이라 모형 밖)."""
    def __init__(self, pa, bmap=None, pmap=None, smap=None, w=None):
        x = pa[pa.cat.notna()]
        self.df = x
        self.bmap = bmap or {c: i for i, c in enumerate(sorted(x.batter_code.unique()))}
        self.pmap = pmap or {c: i for i, c in enumerate(sorted(x.rec_pitcher_code.unique()))}
        self.smap = smap or {s: i for i, s in enumerate(sorted(x.stadium.astype(str).unique()))}
        self.b = x.batter_code.map(self.bmap).values
        self.p = x.rec_pitcher_code.map(self.pmap).values
        self.s = x.stadium.astype(str).map(self.smap).fillna(-1).astype(int).values
        self.s_ref = int(np.bincount(np.maximum(self.s, 0), minlength=len(self.smap)).argmax())
        self.h = ((x.bhand.values == "L") * 2 + (x.phand.values == "L")).astype(int)   # 0 RR · 1 RL · 2 LR · 3 LL
        self.home = x.is_home_bat.astype(int).values
        self.y = x.cat.map({c: i for i, c in enumerate(CATS)}).values.astype(int)
        self.w = np.ones(len(x)) if w is None else np.asarray(w, float)
        self.Y = cat_matrix(x)                                        # 11-28 — 끝내기 안타 타석은 1 · 2 · 3루타 몫(y 는 기록 결과 그대로)
        self.wo = ~np.isnan(x[WO_COLS].to_numpy(float)).any(1)        # 몫으로 나눈 타석(아래 _wsum · loglik 가 그 줄만 따로 셈 — 나머지 줄은 예전 계산 그대로)
        self.ok = (self.b >= 0) & (self.p >= 0)


def _wsum(D):
    """결과 종류마다 무게 합 — 예전 np.bincount(D.y, D.w) 에 끝내기 몫 타석의 (몫 − 기록 1개) × 무게만 더함(다른 타석은 예전 값 그대로, 11-28)."""
    s = np.bincount(D.y, D.w, C)
    if D.wo.any():
        s = s + ((D.Y[D.wo] - np.eye(C)[D.y[D.wo]]) * D.w[D.wo, None]).sum(0)
    return s


def _eta(D, th, extra):
    e = th["a"][None, :] + th["B"][D.b] + th["P"][D.p]
    if extra:
        e = e + th["H"][D.h] + th["S"][np.maximum(D.s, 0)] * (D.s >= 0)[:, None] + th["M"][D.home]
    return e


def _prob(e):
    e = e - e.max(1, keepdims=True)
    q = np.exp(e); return q / q.sum(1, keepdims=True)


def fit(D, lam_b, lam_p, mu_b=None, mu_p=None, extra=False, lam_ctx="공개본에서 뺌", lam_park="공개본에서 뺌", iters=300, tol=1e-5, th=None):
    """다항 로짓 — 블록마다 대각 뉴턴(땅볼 칸은 0 고정). λ = 사전 정밀도(타석 수 단위), μ = 사전 평균."""
    nb, npc, ns = len(D.bmap), len(D.pmap), len(D.smap)
    if th is None:
        th = {"a": np.log((_wsum(D) + 1) / (D.w.sum() + C)), "B": np.zeros((nb, C)), "P": np.zeros((npc, C)),
              "H": np.zeros((4, C)), "S": np.zeros((ns, C)), "M": np.zeros((2, C))}
        th["a"] -= th["a"][0]
    mu_b = np.zeros((nb, C)) if mu_b is None else mu_b
    mu_p = np.zeros((npc, C)) if mu_p is None else mu_p
    # λ 는 타석 수 단위(엔진 K_BAT 처럼) — 결과 종류마다 타석 하나의 정보량 p(1 − p) 를 곱해 로짓 척도로
    pc = _wsum(D) / D.w.sum()
    v = pc * (1 - pc)
    blocks = [("a", None, 0.0, 0.0), ("B", D.b, lam_b * v, mu_b), ("P", D.p, lam_p * v, mu_p)]
    if extra:
        blocks += [("H", D.h, lam_ctx * v, 0.0), ("S", np.maximum(D.s, 0), lam_park * v, 0.0), ("M", D.home, lam_ctx * v, 0.0)]
    for it in range(iters):
        mx = 0.0
        for name, idx, lam, mu in blocks:
            Pr = _prob(_eta(D, th, extra))
            R = (D.Y - Pr) * D.w[:, None]
            V = Pr * (1 - Pr) * D.w[:, None]
            if idx is None:
                g = R.sum(0); h = V.sum(0)
                step = g / np.maximum(h, 1e-9)
            else:
                n = th[name].shape[0]
                g = np.zeros((n, C)); h = np.zeros((n, C))
                for c in range(1, C):
                    g[:, c] = np.bincount(idx, R[:, c], n); h[:, c] = np.bincount(idx, V[:, c], n)
                g -= lam * (th[name] - mu); h += lam
                step = g / np.maximum(h, 1e-9)
            step[..., 0] = 0.0
            if name in ("H", "M"):
                step[0] = 0.0                                              # 기준 칸(우타 × 우투 · 원정) 0 고정 — α 와 겹치지 않게
            elif name == "S":
                step[D.s_ref] = 0.0                                        # 기준 구장(타석 가장 많은 곳) 0 고정
            step = np.clip(step, -1.0, 1.0)
            th[name] = th[name] + step
            mx = max(mx, float(np.abs(step).max()))
        if mx < tol:
            break
    th["iters"] = it + 1
    return th


def loglik(D, th, extra):
    Pr = _prob(_eta(D, th, extra))
    ll = np.log(np.maximum(Pr[np.arange(len(D.y)), D.y], 1e-12))
    if D.wo.any():                                                     # 11-28 — 끝내기 몫 타석은 Σ 몫 × log 확률
        ll[D.wo] = (np.log(np.maximum(Pr[D.wo], 1e-12)) * D.Y[D.wo]).sum(1)
    return float((ll * D.w).sum() / D.w.sum())


def _subset(D, mask):
    E = object.__new__(Data)
    for k in ("bmap", "pmap", "smap", "s_ref"):
        setattr(E, k, getattr(D, k))
    for k in ("b", "p", "s", "h", "home", "y", "w", "Y", "wo"):
        setattr(E, k, getattr(D, k)[mask])
    E.df = D.df[mask]
    return E


# ============================================================ 4. 수축 시험
def prior_effects(pa, season, maps, lam, extra, w2="공개본에서 뺌"):
    """방식 C 의 사전 평균 — 그 시즌 전 두 시즌(전전년도 무게 w2)을 리그 쪽 λ 로 맞춘 선수 효과를 그 시즌 번호에 맞춰 옮김."""
    s1, s2 = str(int(season) - 1), str(int(season) - 2)
    x = pa[pa.season.isin([s1, s2]) & pa.cat.notna()]
    if not len(x):
        return None, None
    w = np.where(x.season == s2, w2, 1.0)
    D0 = Data(x, w=w)
    th = fit(D0, lam, lam, extra=extra)
    bmap, pmap = maps
    mb = np.zeros((len(bmap), C)); mp = np.zeros((len(pmap), C))
    for c, i in bmap.items():
        j = D0.bmap.get(c)
        if j is not None:
            mb[i] = th["B"][j]
    for c, i in pmap.items():
        j = D0.pmap.get(c)
        if j is not None:
            mp[i] = th["P"][j]
    return mb, mp


def shrink_test(pa, season, grid, extra=False, log=print):
    """그 시즌 — 홀 · 짝 경기 교차검증. 방식(A 그냥 둠 · B 리그 평균 · C 본인 전년도들) × 타자 λ × 투수 λ(타석 수) → 타석당 로그우도(클수록 좋음)."""
    x = pa[(pa.season == season) & pa.cat.notna()]
    D = Data(x)
    games = sorted(x.game_id.unique())
    half = x.game_id.map({g: k % 2 for k, g in enumerate(games)}).values
    folds = [(_subset(D, half != f), _subset(D, half == f)) for f in (0, 1)]
    pri = prior_effects(pa, season, (D.bmap, D.pmap), 100.0, extra)
    rows = []
    for meth in ("A", "B", "C"):
        if meth == "C" and pri[0] is None:
            continue
        combos = [(TINY, TINY)] if meth == "A" else [(kb, kp) for kb in grid for kp in grid]
        for kb, kp in combos:
            ll = []
            th = None
            for tr, te in folds:
                mb, mp = pri if meth == "C" else (None, None)
                th = fit(tr, kb, kp, mb, mp, extra=extra, iters=150)
                ll.append(loglik(te, th, extra))
            rows.append({"시즌": season, "방식": meth, "타자 λ": kb, "투수 λ": kp, "로그우도(타석당)": float(np.mean(ll))})
        if log:
            log(f"  {season} 방식 {meth} 끝")
    return pd.DataFrame(rows)


def pick_shrink(R):
    """시험 결과 → 고른 방식 · λ — 세 방식을 같은 시즌(C 가 있는 시즌)끼리 견줘 평균 로그우도가 가장 큰 것."""
    seas = sorted(R[R.방식 == "C"].시즌.unique()) or sorted(R.시즌.unique())
    m = R[R.시즌.isin(seas)].groupby(["방식", "타자 λ", "투수 λ"])["로그우도(타석당)"].mean().sort_values(ascending=False)
    (meth, kb, kp), ll = m.index[0], m.iloc[0]
    return {"방식": meth, "타자 λ": kb, "투수 λ": kp, "로그우도": ll, "시즌": seas}


# ============================================================ 5. 보정 성적
def _mix_base(D, th, extra, role):
    """'리그 평균 상대 · 중립 환경' = 리그 실제 타석들의 상대 · 환경 분포(같은 손 선수 기준). 그 타석들을 묶어 (상대 · 환경 효과, 무게) 로.
    효과 0 을 '평균'으로 쓰면 안 됨 — 수축 때문에 효과의 타석 가중 평균이 0 이 아니라 모든 선수가 한쪽으로 밀림(10-18 시험: 보정 OPS 가 모두 +0.03)."""
    other = th["P"][D.p] if role == "타자" else th["B"][D.b]
    e = other.copy()
    if extra:
        e = e + th["H"][D.h] + th["S"][np.maximum(D.s, 0)] * (D.s >= 0)[:, None] + th["M"][D.home]
    oid = D.p if role == "타자" else D.b
    hand = (D.h // 2) if role == "타자" else (D.h % 2)                       # 1 = 좌
    out = {}
    for side in (0, 1):
        m = hand == side if extra else np.ones(len(e), bool)
        key = np.stack([oid[m], D.h[m], np.maximum(D.s, 0)[m], D.home[m]], 1) if extra else oid[m][:, None]
        u, inv, cnt = np.unique(key, axis=0, return_index=False, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        ee = np.zeros((len(u), C)); np.add.at(ee, inv, e[m]); ee /= cnt[:, None]
        out[side] = (ee, cnt / cnt.sum())
    return out


def adjusted(D, th, extra, role, iters=60):
    """선수(role)마다 — 상대 · 환경 효과는 고정, 그 선수 효과만 수축 없이 다시 맞춘 뒤 리그 실제 상대 · 환경 분포로 평균한 확률.
    반환 {선수 번호: (확률 벡터 C, 모형 타석)}."""
    idx = D.b if role == "타자" else D.p
    n = len(D.bmap) if role == "타자" else len(D.pmap)
    key = "B" if role == "타자" else "P"
    other = th["P"][D.p] if role == "타자" else th["B"][D.b]
    base = th["a"][None, :] + other
    if extra:
        base = base + th["H"][D.h] + th["S"][np.maximum(D.s, 0)] * (D.s >= 0)[:, None] + th["M"][D.home]
    own = th[key].copy()
    for _ in range(iters):
        Pr = _prob(base + own[idx])
        g = np.zeros((n, C)); h = np.zeros((n, C))
        for c in range(1, C):
            g[:, c] = np.bincount(idx, (D.Y - Pr)[:, c] * D.w, n); h[:, c] = np.bincount(idx, (Pr * (1 - Pr))[:, c] * D.w, n)
        g -= TINY * own; h += TINY
        st = np.clip(g / np.maximum(h, 1e-9), -1, 1); st[:, 0] = 0
        own += st
        if np.abs(st).max() < 1e-6:
            break
    mix = _mix_base(D, th, extra, role)
    hand = ((D.h // 2) if role == "타자" else (D.h % 2))
    pa_n = np.bincount(idx, D.w, n)
    side_of = pd.Series(hand).groupby(idx).agg(lambda s: int(s.mode().iloc[0])).to_dict()
    out = {}
    for k in range(n):
        if pa_n[k] == 0:
            continue
        ee, w = mix[side_of.get(k, 0)] if extra else mix[0]
        v = (w[:, None] * _prob(th["a"][None, :] + own[k][None, :] + ee)).sum(0)
        out[k] = (v, pa_n[k])
    return out


def adjusted_table(pa, season, D, th, extra, role, raw):
    """보정 확률 → 공식 형식 성적(모형 밖 수 — 고의4구 · 희생번트 · 타격방해 · 희생 시도 — 는 실제 그대로 더함)."""
    adj = adjusted(D, th, extra, role)
    inv = {i: c for c, i in (D.bmap if role == "타자" else D.pmap).items()}
    return table_from({inv[k]: vn for k, vn in adj.items()}, pa, season, role, raw)


def table_from(adj, pa, season, role, raw):
    """{선수 코드: (결과 9종 비율, 모형 타석)} → 공식 형식 성적(모형 밖 수는 실제 그대로) — 모형 보정 · 가중 보정 공용."""
    x = pa[pa.season == season]
    keycol = "batter_code" if role == "타자" else "rec_pitcher_code"      # 12-02 사용자 — 투수는 기록 투수
    # 희생플라이 — 뜬공 중 실제 희생플라이 비율을 보정 뜬공 수에 곱함(상황 의존이라 따로 보정 안 함)
    sf = x[x.extra.eq("SF")].groupby(keycol).size()
    fo = x[x.cat.eq("FO")].groupby(keycol).size()
    rows = []
    for code, (v, n) in adj.items():
        r = raw.loc[code] if code in raw.index else None
        if r is None:
            continue
        cnt = dict(zip(CATS, v * n))
        sf_k = float(sf.get(code, 0)) / max(float(fo.get(code, 0)), 1) * cnt["FO"]
        rows.append({keycol: code, "PA": r.PA if role == "타자" else r.상대타자, "1B": cnt["1B"], "2B": cnt["2B"], "3B": cnt["3B"], "HR": cnt["HR"],
                     "BB": cnt["BB"], "HBP": cnt["HBP"], "SO": cnt["K"], "SF": sf_k})
    t = pd.DataFrame(rows).set_index(keycol)
    ibb_out = x.outcome.eq("IBB") & ~x.an_ibb_bb.astype(bool)          # 12-02 — 율 계산엔 모형 밖 고의4구만(2-0 · 3-0 · 3-1 은 이미 모형 BB 에 있음 — 두 번 안 셈)
    for col, m in (("IBB", ibb_out), ("CI", x.outcome.eq("CI")), ("SH", x.extra.eq("SH"))):
        t[col] = x[m].groupby(keycol).size().reindex(t.index).fillna(0)
    # 희생 시도 번트(모형 밖, 공식 기록엔 땅볼 · 뜬공 · 안타 · 삼진으로 들어감) — 실제 결과 그대로 더함
    #   11-27 — `pa_records` 가 이 타석들의 cat 을 None 으로 지우므로 실제 결과(outcome)로 고름. 예전 `x.cat.notna()` 는 늘 0줄이라
    #   번트안타 · 삼진이 보정 성적에서 빠졌음(2026 번트안타 50 · 삼진 3). 땅볼 · 뜬공은 표에 칸이 없어(타수에 남음) 더할 것이 없음.
    sac = x[x.is_sac.astype(bool)]
    sac_c = sac.outcome.map(CAT_OF)
    for c_m, c_t in (("1B", "1B"), ("2B", "2B"), ("3B", "3B"), ("HR", "HR"), ("BB", "BB"), ("HBP", "HBP"), ("K", "SO")):
        t[c_t] = t[c_t] + sac[sac_c.eq(c_m)].groupby(keycol).size().reindex(t.index).fillna(0)
    t = _kbo_rates(_slash(t))                                          # 율은 모형 밖 고의4구로(두 번 안 셈 — 12-02 검토)
    t["IBB"] = x[x.outcome.eq("IBB")].groupby(keycol).size().reindex(t.index).fillna(0)     # 12-02 사용자 — 표의 고의4구 칸은 공식 그대로(BB 칸은 모형 — 2-0 · 3-0 · 3-1 고의4구가 들어 있음)
    return t


def opp_quality(D, th, extra, role):
    """상대 난이도 — 그 선수가 만난 상대들을 리그 평균 선수(효과 0)가 상대했을 때의 기대 출루율 · 장타율(낮을수록 어려운 상대)."""
    other = th["P"][D.p] if role == "타자" else th["B"][D.b]
    Pr = _prob(th["a"][None, :] + other)
    idx = D.b if role == "타자" else D.p
    n = len(D.bmap) if role == "타자" else len(D.pmap)
    ci = {c: i for i, c in enumerate(CATS)}
    on = Pr[:, [ci["BB"], ci["HBP"], ci["1B"], ci["2B"], ci["3B"], ci["HR"]]].sum(1)
    hit_tb = Pr[:, ci["1B"]] + 2 * Pr[:, ci["2B"]] + 3 * Pr[:, ci["3B"]] + 4 * Pr[:, ci["HR"]]
    ab = 1 - Pr[:, ci["BB"]] - Pr[:, ci["HBP"]]
    cnt = np.bincount(idx, minlength=n)
    inv = {i: c for c, i in (D.bmap if role == "타자" else D.pmap).items()}
    o = np.bincount(idx, on, n) / np.maximum(cnt, 1)
    s = np.bincount(idx, hit_tb, n) / np.maximum(np.bincount(idx, ab, n), 1e-9)
    return pd.DataFrame({"상대 난이도 출루율": o, "상대 난이도 장타율": s}, index=[inv[i] for i in range(n)])


# ============================================================ 6. 가중 보정(사용자 10-18 2차 설계)
"""
가중 보정 — 기록 하나하나에 '그 상대가 그 기록을 얼마나 내주는 선수였나'로 무게를 줌(타자 · 투수, 결과 9종 모두).
  타자 b 가 투수 j 에게 친 결과 c 한 개의 무게 = 기준 비율_c ÷ 그 타석의 기대 비율_c
      기대 비율 = 상황 기대(보정1: 리그 비율 · 보정2: 좌우 × 홈 · 원정 × 구장) × 투수 j 의 배율 θ_j,c
      기준 비율 = 보정1: 리그 비율 · 보정2: 같은 손 타자의 리그 비율(중립 구장 · 홈 원정 반반)
  예) 리그 피안타율 .240, 전상현 배율 0.6(→ 기대 .144) → 전상현에게 친 안타 1개 = 1.67개.
  선수마다 무게 준 결과 9종을 실제 타석 수에 맞게 다시 나눔(합 = 타석; 기대값은 같고 흔들림만 줄임).

상대 배율 θ — 얼마나 믿나(사용자 10-18: 리그 평균 쪽으로, 당기는 정도는 시험해서; 적게 던진 투수는 2024 · 25 도):
      θ_j,c = (O26 + w1·O25 + w2·O24 + k·L_c) ÷ (E26 + w1·E25 + w2·E24 + k·L_c)
  O = 그 상대가 내준 c 의 실제 수, E = 같은 상황에서 리그 평균 상대였다면의 기대 수(그 해 리그 비율 기준 — 해마다 타고투저 차이 걷어 냄).
  k = 리그 평균 쪽으로 당기는 세기(타석 수 — 상대 타석이 k 면 자기 기록 반 · 리그 반), w1 · w2 = 전년도 · 전전년도 무게.
  결과 종류마다 (k, w1, w2) 따로 — 2026 경기를 홀 · 짝으로 나눠 한쪽(+ 전년도들)으로 θ 를 재고 다른 쪽 그 상대의 실제 결과를 맞히는
  교차검증(타석당 로그우도, 클수록 좋음).
  그 선수 자신의 맞대결은 θ 에서 뺌(빼지 않으면 오스틴이 어떤 투수에게 많이 칠수록 그 투수가 '쉬운 투수'가 돼 오스틴 안타가 깎이는 이중 계산).

구장(보정2) — 홈 · 원정 비교: 그 구장 경기의 실제 수 ÷ 그 구장 홈팀의 원정 경기 비율로 본 기대 수(같은 팀끼리 견줘 팀 전력을 걷어 냄),
  같은 식으로 리그(1) 쪽 수축 · 전년도 무게를 교차검증으로 고르고, 2026 타석 가중 평균이 1 이 되게 맞춤.
좌우 · 홈 원정 — 그 해 리그 비율(표본 수천 타석이라 수축 불필요).

통계적으로 짚을 점
  - 곱셈 가중(역비율 가중)은 '타자 실력 × 상대 배율' 이 곱으로 작동할 때 평균적으로 맞음 — 로짓 모형과 근사적으로 같고 흔들림은 조금 더 큼.
  - 상대 기록은 그 시즌 기록 그대로(사용자 10-18) — 상대가 만난 상대들 수준(투수 기록에 섞인 타자 수준)은 걷어 내지 않음.
"""

WK_GRID = [0, 5, 10, 15, 20, 25, 35, 50, 70, 100, 140, 200, 280, 400, 560, 800, 1100, 1600, 2200, 3200, 4500, 6400, 9000, 12800, 25600]   # 약 1.4배 간격(사용자 10-18: 더 흔들어 보기)
WW_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
_CI = {c: i for i, c in enumerate(CATS)}


def _yr(pa, yr):
    x = pa[(pa.season == str(yr)) & pa.cat.notna()]
    return x, cat_matrix(x)                                            # 11-28 — 끝내기 안타 타석은 1 · 2 · 3루타 몫


def wt_context(pa, yr):
    """그 해 리그 비율 — 전체 · 좌우 4칸 · 타자 손 · 투수 손 · 홈 원정, 팀별 원정 경기 비율(구장 기대용)."""
    x, Y = _yr(pa, yr)
    h = ((x.bhand.values == "L") * 2 + (x.phand.values == "L")).astype(int)
    m = x.is_home_bat.values.astype(int)
    road = {}
    for T in pd.unique(x.home_team):
        k = (x.home_team.values != T) & ((x.bat_team.values == T) | (x.field_team.values == T))
        road[T] = Y[k].mean(0)
    return {"L": Y.mean(0), "Lh": np.vstack([Y[h == k].mean(0) for k in range(4)]),
            "Lb": np.vstack([Y[h // 2 == k].mean(0) for k in range(2)]), "Lp": np.vstack([Y[h % 2 == k].mean(0) for k in range(2)]),
            "Lm": np.vstack([Y[m == k].mean(0) for k in range(2)]), "road": road}


def _halves(x):
    games = sorted(x.game_id.unique())
    return x.game_id.map({g: k % 2 for k, g in enumerate(games)}).values


def _theta(O, E, Op, Ep, k, w1, w2, L):
    num = O + w1 * Op[0] + w2 * Op[1] + k * L
    den = E + w1 * Ep[0] + w2 * Ep[1] + k * L
    return np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)


def _tune(n_ent, tr, te, pri, L, label, kgrid, wgrid):
    """한 결과 종류 — tr/te = 두 방향의 (학습 (ent, y, e), 시험 (ent, y, e)), pri = [(ent, y, e) 전년도, 전전년도]."""
    Op = [np.bincount(p[0], p[1], n_ent) for p in pri]; Ep = [np.bincount(p[0], p[2], n_ent) for p in pri]
    rows = []
    folds = []
    for (a, b) in zip(tr, te):
        # 11-27 시간 줄이기 — 실제 결과 y 가 0 · 1 뿐이면 로그를 한 번만(y = 1 은 log p, y = 0 은 log(1 − p) — 예전 식과 타석마다 같은 값). 아니면 예전 식 그대로
        folds.append((np.bincount(a[0], a[1], n_ent), np.bincount(a[0], a[2], n_ent), b, b[1] > 0, bool(((b[1] == 0) | (b[1] == 1)).all())))
    n_te = sum(len(b[1]) for _, _, b, _, _ in folds)
    for k in kgrid:
        for w1 in wgrid:
            for w2 in wgrid:
                if w2 > w1:
                    continue                                               # 전전년도 무게 ≤ 전년도 무게(오래된 기록일수록 덜 믿음)
                ll = 0.0
                for O, E, (ent, y, e), hit, bin01 in folds:
                    th = _theta(O, E, Op, Ep, k, w1, w2, L)
                    p = np.clip(e * th[ent], 1e-5, 1 - 1e-5)
                    if bin01:
                        ll += float(np.log(np.where(hit, p, 1 - p)).sum())
                    else:
                        ll += float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
                rows.append({"결과": label, "k": k, "w1": w1, "w2": w2, "로그우도(타석당)": ll / n_te})
    return rows


def _codes(xs, col):
    u = sorted(set().union(*[set(x[col].values) for x in xs]))
    return {c: i for i, c in enumerate(u)}


# ---------------- 구장
def _park_oe(x, Y, ctx, smap):
    ent = x.stadium.astype(str).map(smap).values.astype(int)
    if not len(x):                                                     # 그 해 기록 없음(예: 2025 기준 2023)
        return ent, Y, np.zeros((0, C))
    e = np.vstack([ctx["road"][t] for t in x.home_team.values])
    return ent, Y, e


def park_cv(pa, season, kgrid=WK_GRID, wgrid=WW_GRID):
    yrs = [str(int(season) - d) for d in (0, 1, 2)]
    data = [(_yr(pa, y), wt_context(pa, y)) for y in yrs]
    smap = _codes([d[0][0] for d in data], "stadium")
    (x, Y), ctx = data[0]
    ent, _, e = _park_oe(x, Y, ctx, smap)
    hv = _halves(x)
    pri = [_park_oe(dx, dY, dc, smap) for (dx, dY), dc in data[1:]]
    rows = []
    for c, lab in enumerate(CATS):
        tr = [(ent[hv != f], Y[hv != f, c], e[hv != f, c]) for f in (0, 1)]
        te = [(ent[hv == f], Y[hv == f, c], e[hv == f, c]) for f in (0, 1)]
        pr = [(p[0], p[1][:, c], p[2][:, c]) for p in pri]
        rows += _tune(len(smap), tr, te, pr, ctx["L"][c], lab, kgrid, wgrid)
    return pd.DataFrame(rows)


def wt_pick(R, pooled=False):
    """결과 종류마다 로그우도가 가장 큰 (k, w1, w2) + 비교용: 그냥 둠(0,0,0) · 리그만(w=0 최선).
    pooled = 결과 9종 합으로 한 조합(구장 — 구장이 11곳뿐이라 종류마다 고르면 시험 잡음에 휘둘림, 10-18 시험: 포항 2루타 배율 1.95)."""
    out = []
    if pooled:
        tot = R.groupby(["k", "w1", "w2"])["로그우도(타석당)"].sum().idxmax()
    for lab, g in R.groupby("결과", sort=False):
        best = g.loc[g["로그우도(타석당)"].idxmax()] if not pooled else g.set_index(["k", "w1", "w2"]).loc[tot].to_frame().T.assign(k=tot[0], w1=tot[1], w2=tot[2]).iloc[0]
        lo = g[(g.w1 == 0) & (g.w2 == 0)]
        lg = lo.loc[lo["로그우도(타석당)"].idxmax()]
        raw = g[(g.k == 0) & (g.w1 == 0) & (g.w2 == 0)]["로그우도(타석당)"].iloc[0]
        out.append({"결과": lab, "k": best.k, "w1": best.w1, "w2": best.w2, "로그우도": best["로그우도(타석당)"],
                    "리그만 k": lg.k, "리그만 대비": best["로그우도(타석당)"] - lg["로그우도(타석당)"],
                    "그냥 둠 대비": best["로그우도(타석당)"] - raw})
    return pd.DataFrame(out).set_index("결과")


def park_factors(pa, season, pick):
    yrs = [str(int(season) - d) for d in (0, 1, 2)]
    data = [(_yr(pa, y), wt_context(pa, y)) for y in yrs]
    smap = _codes([d[0][0] for d in data], "stadium")
    oe = [_park_oe(dx, dY, dc, smap) for (dx, dY), dc in data]
    n = len(smap)
    L = data[0][1]["L"]
    PF = np.ones((n, C))
    for c, lab in enumerate(CATS):
        k, w1, w2 = pick.loc[lab, ["k", "w1", "w2"]]
        O = [np.bincount(o[0], o[1][:, c], n) for o in oe]; E = [np.bincount(o[0], o[2][:, c], n) for o in oe]
        PF[:, c] = _theta(O[0], E[0], O[1:], E[1:], k, w1, w2, L[c])
    ent26 = oe[0][0]
    PF /= PF[ent26].mean(0, keepdims=True)                                     # 2026 타석 가중 평균 = 1
    return pd.DataFrame(PF, index=[s for s, _ in sorted(smap.items(), key=lambda kv: kv[1])], columns=CATS)


# ---------------- 상대 배율
def _expect(x, ctx, version, PF):
    L = ctx["L"]
    if version == 1:
        return np.broadcast_to(L, (len(x), C)).copy()
    h = ((x.bhand.values == "L") * 2 + (x.phand.values == "L")).astype(int)
    m = x.is_home_bat.values.astype(int)
    pf = PF.reindex(x.stadium.astype(str).values).fillna(1.0).values
    return ctx["Lh"][h] * (ctx["Lm"][m] / L) * pf


def _roles(role):
    return ("batter_code", "rec_pitcher_code") if role == "타자" else ("rec_pitcher_code", "batter_code")      # 12-02 사용자 — 투수는 기록 투수


def wt_cv(pa, season, role, version, PF=None, kgrid=WK_GRID, wgrid=WW_GRID):
    """role 의 상대(타자 → 투수, 투수 → 타자) 배율 — 결과 종류마다 (k, w1, w2) 격자 교차검증."""
    _, oc = _roles(role)
    yrs = [str(int(season) - d) for d in (0, 1, 2)]
    data = []
    for y in yrs:
        x, Y = _yr(pa, y); ctx = wt_context(pa, y)
        data.append((x, Y, _expect(x, ctx, version, PF), ctx))
    omap = _codes([d[0] for d in data], oc)
    x, Y, e, ctx = data[0]
    ent = x[oc].map(omap).values.astype(int)
    hv = _halves(x)
    pri = [(dx[oc].map(omap).values.astype(int), dY, de) for dx, dY, de, _ in data[1:]]
    rows = []
    for c, lab in enumerate(CATS):
        tr = [(ent[hv != f], Y[hv != f, c], e[hv != f, c]) for f in (0, 1)]
        te = [(ent[hv == f], Y[hv == f, c], e[hv == f, c]) for f in (0, 1)]
        pr = [(p[0], p[1][:, c], p[2][:, c]) for p in pri]
        rows += _tune(len(omap), tr, te, pr, ctx["L"][c], lab, kgrid, wgrid)
    return pd.DataFrame(rows)


def wt_adjusted(pa, season, role, version, pick, PF=None):
    """가중 보정 — {선수 코드: (결과 9종 비율, 모형 타석)}, 상대 배율표(만난 상대들이 그 기록을 내주는 정도 ÷ 리그 평균 상대 — 타자 쪽은 1 보다 크면 쉬운 투수, 투수 쪽은 1 보다 크면 강한 타자)."""
    pc, oc = _roles(role)
    yrs = [str(int(season) - d) for d in (0, 1, 2)]
    data = []
    for y in yrs:
        x, Y = _yr(pa, y); ctx = wt_context(pa, y)
        data.append((x, Y, _expect(x, ctx, version, PF), ctx))
    omap = _codes([d[0] for d in data], oc)
    x, Y, e, ctx = data[0]
    no = len(omap)
    ent = x[oc].map(omap).values.astype(int)
    pmap = {c: i for i, c in enumerate(sorted(x[pc].unique()))}
    pl = x[pc].map(pmap).values.astype(int)
    pair, pinv = np.unique(pl.astype(np.int64) * no + ent, return_inverse=True)
    pinv = pinv.ravel()
    pri = [(dx[oc].map(omap).values.astype(int), dY, de) for dx, dY, de, _ in data[1:]]
    L = ctx["L"]
    if version == 1:
        ref = np.broadcast_to(L, (len(x), C))
    else:
        hand = (x.bhand.values == "L").astype(int) if role == "타자" else (x.phand.values == "L").astype(int)
        ref = (ctx["Lb"] if role == "타자" else ctx["Lp"])[hand]
    rhat = np.zeros((len(x), C))
    for c, lab in enumerate(CATS):
        k, w1, w2 = pick.loc[lab, ["k", "w1", "w2"]]
        O = np.bincount(ent, Y[:, c], no); E = np.bincount(ent, e[:, c], no)
        Op = [np.bincount(p[0], p[1][:, c], no) for p in pri]; Ep = [np.bincount(p[0], p[2][:, c], no) for p in pri]
        Oq = np.bincount(pinv, Y[:, c], len(pair)); Eq = np.bincount(pinv, e[:, c], len(pair))
        th = _theta(O[ent] - Oq[pinv], E[ent] - Eq[pinv], [o[ent] for o in Op], [q[ent] for q in Ep], k, w1, w2, L[c])
        rhat[:, c] = e[:, c] * th / th.mean()
        # ↑ 리그 실제 상대 = 기준 — θ 의 타석 평균이 1 이 아님(많이 뛰는 주전은 자기 기록대로, 적게 뛰는 선수는 1 쪽으로 당겨져
        #   평균이 한쪽으로 쏠림; 10-18 시험: 투수가 만난 타자 배율 평균 안타 1.017 · 홈런 1.022) → 평균 1 로 맞춤(모형 보정의 _mix_base 와 같은 이유)
    W = ref / np.maximum(rhat, 1e-9)
    n = len(pmap)
    A = np.vstack([np.bincount(pl, Y[:, c] * W[:, c], n) for c in range(C)]).T
    N = np.bincount(pl, minlength=n).astype(float)
    V = A / np.maximum(A.sum(1, keepdims=True), 1e-12)
    inv = {i: c for c, i in pmap.items()}
    adj = {inv[i]: (V[i], N[i]) for i in range(n)}
    hit = [_CI[c] for c in ("1B", "2B", "3B", "HR")]
    def ratio(cols):
        return np.bincount(pl, rhat[:, cols].sum(1), n) / np.bincount(pl, ref[:, cols].sum(1), n)
    opp = pd.DataFrame({"상대 배율 안타": ratio(hit), "상대 배율 홈런": ratio([_CI["HR"]]), "상대 배율 볼넷": ratio([_CI["BB"]]),
                        "상대 배율 삼진": ratio([_CI["K"]])}, index=[inv[i] for i in range(n)])
    return adj, opp


def wt_shake(pa, season, role, version, pick, raw, PF=None, mults=(0.25, 0.5, 1, 2, 4), kgrid=WK_GRID, wgrid=WW_GRID):
    """흔들기 — 고른 k 를 결과 종류 모두 같은 배수로 바꿨을 때 ① 교차검증 로그우도 손실(9종 합, 타석 수 곱한 합 — 2 이상이면 의미 있게 나쁨)
    ② 보정 성적표. 반환 ({배수: 손실}, {배수: 성적표})."""
    ks = sorted(set(list(kgrid) + [float(k) * m for k in pick.k for m in mults]))
    R = wt_cv(pa, season, role, version, PF, ks, wgrid)
    n = len(pa[(pa.season == season) & pa.cat.notna()])
    best = R.groupby("결과")["로그우도(타석당)"].max()
    loss, tabs = {}, {}
    for m in mults:
        p = pick.copy(); p["k"] = p.k * m
        l = 0.0
        for lab, r in p.iterrows():
            g = R[(R.결과 == lab) & (R.w1 == r.w1) & (R.w2 == r.w2) & np.isclose(R.k, r.k)]
            l += (best[lab] - g["로그우도(타석당)"].iloc[0]) * n
        loss[m] = l
        a, _ = wt_adjusted(pa, season, role, version, p, PF)
        tabs[m] = table_from(a, pa, season, role, raw)
    return loss, tabs

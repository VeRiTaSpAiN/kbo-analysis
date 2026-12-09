"""
4번 16부 · 실점 줄이기 (11-25 사용자 「분석은 타격보다 투수 — 득점을 늘려라보다 실점을 줄여라」)
==========================================================================================
선발 · 불펜 중 누가 문제인지 → 몇 회에 많이 줬는지 · 그때 누가 던졌는지 → 주자 있을 때 누구를 올렸는지(불 끄기) →
7 ~ 9회 접전에 누구를 썼는지 → 선발 5회 → 좌우(타자 손)마다 → 다음 해로 이어지는지 → 상황마다 기용 추천.

자료(섞지 않음)
- 선발 · 구원 표(①) · 투수 줄 = **공식 실점** — KBO 게임센터 리뷰(`공식페이지/전경기/`, `_1_official.read_page`)의 투수 기록.
  책임 투수 기준(승계 주자 실점은 내보낸 투수 몫). 선발 = 그 팀 투수 기록 첫 줄.
  투수 줄의 이름 = **그때 이름**(12-02 사용자 — 공식 페이지는 개명 뒤 이름이라 다른 표와 어긋났음: 김상수 → 김태혁 등. 득점 표가 공식 줄을
  나온 순서로 투수 코드에 맞춘 것을 그대로 써서 그 경기 타석표 · 원문의 이름으로 바꿈 — `then_names`).
  **같은 시즌 · 같은 팀의 동명이인 투수**(삼성 이승현 둘 · 2026 한화 박준영 둘)는 선수 코드로 가르고 이름 뒤에 표시를 붙임(12-02 사용자 — `dup_labels`):
  ① 던지는 손이 다르면 (좌) · (우) ② 손이 같으면 생년 ③ 생년도 같으면 입단 연도(선수 코드 앞 두 자리) ④ 다 같으면 이름 그대로 두고 알림. 16부의 모든 표에 같은 표시.
- 회 · 접전 · 선발 5회 표(② · ④ · ⑤)와 ⑦ 의 실점 = **득점 표**(`run_table` — 12-02 사용자): 원문(`raw/`)을 직접 읽어 득점 하나 = 한 줄.
  책임 투수 = 규칙 9.16⒢(남긴 주자 — 1번 승패 판정과 같은 `_2_kbo_pitching._trace_916`), 회 · 리드(그 득점이 난 타석 전, 수비 팀 기준)도 원문에서 직접
  (타석표에 없는 득점 — 타석 결과 없이 끝난 끝내기 · 타석 사이 득점 뒤 이닝이 끝난 곳 — 도 들어감). 경기 × 투수 합은 ① 의 공식 실점과 같게 맞춤:
  끝까지 못 따라간 반이닝 · 공식과 다른 반이닝은 공식 실점에 맞추되 **먼저 내려간 투수부터 앞 득점**을 채움(9.16⒢ 순서) — 그 목록은 `맞춤` 표.
  · 선발 / 구원 가름 = **책임 투수의 역할**: 구원이 던질 때 들어왔어도 선발이 남긴 주자면 선발 실점('접전 구원' 에서 빠지고 '선발 5회' · 선발 몫으로).
  · 리그 기준 실점(같은 회 · 같은 상황 9이닝당)도 득점 표로 셈.
  · **⑤ 선발 5회 = 회당 실점**(12-02 사용자): 값 = 그 회에 오른 경기당 선발 책임 실점(실점 ÷ 그 회 등판 수). 9이닝당이 아님 — 실점에는 구원이 던질 때 들어온
    선발의 남긴 주자가 들어가는데 아웃은 선발이 잡은 것뿐이라 9이닝당은 뒤 회일수록 부풀었음. 그 회에 아웃 없이 내려간 선발도 '등판 1 · 이닝 0 · 실점 n' 으로 들어감.
    리그 기준 · ⑦ 이어짐의 '선발 5회' 도 같은 식.
- 아웃 · 타석의 상황(회 · 리드)과 불 끄기(③)의 등판 · 물려받은 주자는 타석표(3번 `타석표`). 아웃 = 그 타석에서 난 아웃(`outs_made`) — 타석 사이 견제사 · 도루 실패 아웃은 안 셈
  (9이닝당 값이 공식보다 조금 높게 나옴). 타석의 리드 = 앞 반이닝까지는 득점 표 점수 + 그 반이닝 안은 타석표 득점. 불 끄기의 '그 이닝 실점' 은 **득점 표의
  그 반이닝 득점 가운데 그 투수가 던질 때 들어온 것**(12-02 사용자 — 던진 투수 기준은 그대로(물려받은 주자 실점을 보는 표), 세는 곳만 타석표 → 득점 표:
  타석 결과 없이 끝난 득점(끝내기 폭투 · 이중도루 실패 때 홈인으로 이닝 끝)이 들어가고, 타석 도중 바뀐 투수는 자기가 던질 때 들어온 점수만).
- 피안타율 · 삼진 · 볼넷은 **기록 규칙 그대로**(11-25 사용자 「희생플라이를 타수에 넣었냐」 — 처음 판이 타석표 결과 칸으로 세어 희생플라이를
  타수에 넣었음): 공식 타석 분류 `_3_kbo_offense.pa_table` 의 `evt` · `is_ab` · `is_hit`(규칙 9.02 — 볼넷 · 고의4구 · 몸 맞는 공 · 희생번트 ·
  희생플라이 · 타격방해는 타수 아님, 그라운드홈런은 홈런, 낫아웃 · 쓰리번트는 삼진)를 타석마다 붙여 씀. 엔진 결과 칸(oc)은 안 씀.
  KBO 리뷰 투수 기록의 타수 · 피안타 · 삼진 합과 맞춰 봄(`check_record`).

이어짐 시험(⑦, 11-25 클라우드 2022 ~ 26 10개 구단): 상황별 실점(불 끄기 · 접전 · 선발 5회)은 다음 해 상관이 0 근처,
삼진 − 볼넷 % 는 0.4 ~ 0.6 · 작년 삼진 − 볼넷 % 가 다음 해 불 끄기 · 선발 5회 실점을 그 실점 자체보다 잘 맞힘 →
기용 추천(⑧)은 실점이 아니라 **삼진 − 볼넷 %** 로 줄 세우고, 좌우는 그 손 타자 상대 값으로. 실점 결과는 참고 칸.

**표마다 투수 칸의 뜻(12-02 사용자)**: 타석 · 피안타율 · 삼진 · 볼넷(삼진 − 볼넷 %) = **기록 투수**(규칙 9.16⒣ — 타석 도중 2-0 · 2-1 · 3-0 · 3-1 · 3-2 에서
  바뀐 투수의 볼넷은 앞 투수 몫, 타석표 `rec_pitcher_code` → 여기 칸 `rp`). 실점 = **책임 투수**(득점 표 — 규칙 9.16⒢, 12-02 사용자). 아웃 · 등판(불 끄기) =
  **던진 투수**(`pitcher_code` — 그 투수가 잡은 아웃). 그래서 한 표 안에서 '타석' · '실점' · '아웃' 의 투수가 다를 수 있음.
- 2-0 · 3-0 · 3-1 고의4구(정규 262)는 타석표 `oc` 가 볼넷(`_4_season_sim.IBB_AS_BB`)이라 볼넷(BBx)에 들어감(12-02 사용자).

**⑩ 감독 책임(12-03 사용자 — 정의 · 기회 · 계산 · 읽는 법은 `manager_blame`)**: 득점 표의 득점 하나 = 감독 책임 한 번까지(규칙 셋 가운데 어느 것에 걸렸는지 칸으로 남김).
  구원 = 앞 이닝 3아웃째를 잡고 다음 이닝에도 올라 아웃 없이 내려간 구원이 남긴 주자의 실점(마무리 · 연장 예외), 선발(12-04 사용자 — 2022 ~ 26 만) = 흔들린 회 다음 회 무너짐
  · 같은 회 출루가 쌓인 뒤 무너짐(`_starter_blame`), 2027 부터 선발은 판정표 '감독 실수' 줄만(자동 두 경우는 후보 찾기 — 판정표에 날짜순으로 쌓음). 지표 '감독 책임 뺀 평균자책점++' = 자책에서 감독 책임 자책만 뺀 평균자책.
  감독 책임 득점의 자책 여부(12-03 넷째 답): 그 경기 실점 = 자책 → 자책, 아니면 판정표 사용자 칸 → 판정표 자동 칸 → **규칙 9.16 반이닝 다시 짜기**
  (`_4_er_judge` — 공식 수 맞춤까지) → 그래도 못 가리면 범위. 선발 두 경우에 걸린 회는 '교체 타이밍 후보' 표로도 돌려줌(판정표 `판정표/교체타이밍실수_후보.csv` 에 쌓는 데 씀 — `update_judge_table`) · 팀별 · 투수별 횟수 표.
**⑪ 투수가 맞은 비자책(12-03 넷째 답)**: 비자책 득점(공식 실점 − 자책)을 득점 플레이로 나눔 — 투수(홈런 · 안타 · 볼넷 · 폭투 · 보크) · 아웃 타구 ·
  수비 · 못 가림, 감독 책임 칸 같이(`_4_er_judge.unearned_table`).

엔진(3 · 5 · 6 · 7 · 8번) 저장 열쇠에 들어가지 않음 — 이 파일을 고쳐도 다른 노트북은 다시 계산하지 않습니다(4번 16부만).
"""
import glob
import gzip
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

import _1_auto as AUTO            # 12-05 사용자 답 4 — 58부 · 16부가 같은 재료 · 같은 저장 열쇠(`blame_run`)
import _1_official as OF
import _2_kbo_pitching as KP        # 12-02 — 득점 표의 책임 투수 = 1번 승패 판정과 같은 반이닝 따라가기(`_trace_916`, 규칙 9.16⒢ · ⒣)
import _4_birth as BIRTH             # 12-02 — 동명이인 투수 표시(손이 같으면 생년 — `결과/선수_생년.csv`)
import _4_season_pit as SP          # 투수 집단(국내 · 외국인 · 아시아쿼터) — 엔진과 같은 판정(`pitcher_group`)
import _4_er_judge as ERJ           # 12-03 넷째 답 — 규칙 9.16 반이닝 다시 짜기(자책 판정) · 투수가 맞은 비자책 표
from _2_kbo_decisions import KBO_DEC  # 12-03 — 감독 책임 마무리 판정: 공식 세이브(경기 → {투수 코드: '세' …})
import _4_season_sim as SS          # 12-05 사용자 답 4 — `blame_run` 의 저장(`SS.cached` · `SS.key` · 타석표 지문 `SS.code_hash`). 순환 없음(`_4_season_sim` 은 이 모듈을 안 부름)

WALK_EVT = ("BB", "HBP")            # 공식 분류(evt) — 볼넷(고의4구 포함) · 몸 맞는 공. 삼진 − 볼넷 % 의 볼넷에서는 고의4구를 뺌(벤치 판단)
REC_COLS = ["game_id", "pa_no", "evt", "is_ab", "is_hit", "result_core"]
PITCH_COLS = ["n_pitch", "n_ball"]   # 12-04 사용자 — 타석마다 공 수 · 그중 볼(문자중계 공 줄) — 감독 책임 흔들림의 볼 비율
MIN_INH = 15                        # 불 끄기 — 그 시즌 물려받은 주자가 이 수 이상인 투수만(이어짐 시험과 같은 기준)
MIN_PA_SIT = 40                     # 접전 7 ~ 9회 · 선발 5회 — 그 상황 타석이 이 수 이상
MIN_PA_KB = 60                      # 기용 추천 — 그 시즌 구원(또는 선발) 타석이 이 수 이상
MIN_PA_HAND = 25                    # 좌우 — 그 손 타자 상대 타석이 이 수 이상이어야 좌우 순위에 넣음(적으면 표에는 두고 순위는 '표본 적음')
MIN_PA_CORR = 100                   # 이어짐 시험 — 전체 실점 · 삼진 − 볼넷 % 는 그 시즌 타석이 이 수 이상
HAND = {"L": "좌타자", "R": "우타자"}
# 리뷰 페이지의 팀 코드(`_1_official._team_code`) → 타석표의 팀 이름(field_team 과 같게)
CODE2TEAM = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC", "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "히어로즈"}


# ============================================================ 공식 투수 기록(리뷰)
def pages_fp(page_dir):
    """리뷰 페이지 폴더 지문 — 파일 이름 · 내용 md5(크기 + 수정 시각이 아니라 내용, 11-24 사용자)."""
    h = hashlib.md5()
    for f in sorted(glob.glob(os.path.join(page_dir, "*.txt"))):
        h.update(os.path.basename(f).encode("utf-8"))
        with open(f, "rb") as fh:
            h.update(hashlib.md5(fh.read()).digest())
    return h.hexdigest()[:12]


def official_lines(page_dir, pa, seasons):
    """정규시즌 경기의 공식 투수 줄 — 한 줄 = 투수 × 경기. 정규시즌 판정 = 타석표에 같은 날 · 같은 원정 · 홈 경기가 있는 페이지
    (포스트시즌 · 5위 결정전은 날짜가 달라 빠짐). 더블헤더 `_1` · `_2` 는 둘 다 넣음."""
    reg = pa[pa.season.astype(str).isin(set(seasons))]
    keys = set(zip(reg.game_date.astype(str).str.replace("-", ""), reg.away_team.astype(str), reg.home_team.astype(str)))
    gg = reg.drop_duplicates("game_id")
    gid = {(str(d).replace("-", ""), str(a), str(h), str(g)[12]): str(g) for g, d, a, h in zip(gg.game_id, gg.game_date, gg.away_team, gg.home_team)}   # 12-02 — 페이지 ↔ 경기 번호(더블헤더는 번호 13째 글자 1 · 2 = 파일 끝 `_1` · `_2`)
    rows, bad = [], []
    for f in sorted(glob.glob(os.path.join(page_dir, "*.txt"))):
        m = re.match(r"(\d{8})_([^_]+)_([^_.]+)(?:_(\d))?\.txt$", os.path.basename(f))
        if not m or (m.group(1), m.group(2), m.group(3)) not in keys:
            continue
        try:
            pg = OF.read_page(f)
        except Exception as e:                       # 읽지 못한 페이지는 목록만(조용히 빼지 않음)
            bad.append((os.path.basename(f), str(e)[:80]))
            continue
        for side, team in zip(("away", "home"), pg["teams"]):
            for i, r in enumerate(pg["pit"][side]):
                rows.append({"file": os.path.basename(f), "game_id": gid.get((m.group(1), m.group(2), m.group(3), m.group(4) or "0")),
                             "ord": i, "date": m.group(1), "season": m.group(1)[:4], "team": CODE2TEAM.get(team, team),
                             "name": r["name"], "role": "선발" if i == 0 else "구원", "outs": r["outs"], "bf": r["bf"],
                             "ab": r["ab"], "hit": r["hit"], "so": r["so"], "bbhbp": r["bbhbp"], "run": r["run"], "er": r["er"]})
    return pd.DataFrame(rows), bad


def role_table(off):
    """① 팀 × 시즌 — 선발 · 구원 이닝 · 9이닝당 실점 · 평균자책점 · 선발 평균 이닝 · 리그 안 순위."""
    g = off.groupby(["season", "team", "role"])[["outs", "run", "er"]].sum()
    g["이닝"] = g.outs / 3
    g["실점/9"] = g.run * 27 / g.outs
    g["ERA"] = g.er * 27 / g.outs
    t = g[["이닝", "run", "실점/9", "ERA"]].unstack("role")
    t.columns = [f"{b} {'실점' if a == 'run' else a}" for a, b in t.columns]
    st = off[off.role == "선발"].groupby(["season", "team"]).agg(n=("file", "size"), o=("outs", "sum"))
    t["선발 평균 이닝"] = st.o / st.n / 3
    for c in ("선발 실점/9", "구원 실점/9"):
        t[c + " 순위(적은 순)"] = t.groupby(level="season")[c].rank(method="min").astype(int)
    t["선발 평균 이닝 순위(긴 순)"] = t.groupby(level="season")["선발 평균 이닝"].rank(ascending=False, method="min").astype(int)
    t["구원 이닝 순위(많은 순)"] = t.groupby(level="season")["구원 이닝"].rank(ascending=False, method="min").astype(int)
    return t


def league_role(off):
    g = off.groupby(["season", "role"])[["outs", "run", "er"]].sum()
    g["실점/9"] = g.run * 27 / g.outs
    g["ERA"] = g.er * 27 / g.outs
    return g


def pitcher_lines(off, team, season):
    """그 팀 · 그 시즌 투수마다(선발 · 구원 따로) — 공식 실점 · 이닝 · 9이닝당 · 리그 대비 실점(리그 그 역할 9이닝당 실점으로 같은 이닝을 던졌다면)."""
    lg = league_role(off).loc[season]
    x = off[(off.team == team) & (off.season == season)]
    out = []
    for role in ("선발", "구원"):
        xr = x[x.role == role]
        if not len(xr):
            continue
        # 12-02 사용자 — 줄 = 선수 코드(동명이인이 한 줄로 합쳐지지 않게). 코드를 못 붙인 줄(한 공도 안 던진 투수 등)만 이름으로 묶음
        who = xr.pit.astype(float).fillna(-1.0) if "pit" in xr.columns else pd.Series(-1.0, index=xr.index)
        p = xr.groupby([who.rename("_who"), "name"]).agg(경기=("file", "size"), outs=("outs", "sum"), 실점=("run", "sum"), 자책=("er", "sum")).reset_index(level="_who", drop=True)
        p["이닝"] = p.outs / 3
        p["실점/9"] = p.실점 * 27 / p.outs.where(p.outs > 0)
        p["ERA"] = p.자책 * 27 / p.outs.where(p.outs > 0)
        p["리그 대비 실점(+ 가 더 줌)"] = p.실점 - p.outs / 27 * lg.loc[role, "실점/9"]
        if role == "선발":
            p["평균 이닝"] = p.outs / p.경기 / 3
        p.insert(0, "역할", role)
        out.append(p.drop(columns="outs").sort_values("리그 대비 실점(+ 가 더 줌)", ascending=False))
    return pd.concat(out)


def then_names(off, oc):
    """공식 투수 줄(off)의 이름을 **그때 이름**으로(12-02 사용자) → (바꾼 표, 정보 dict). oc = 득점 표의 '공식'(경기 × 팀 × 자리마다 투수 코드 · 그때 이름).
    공식 페이지는 지금 이름(개명 뒤)이라 다른 표(타석표 · 원문 이름)와 어긋났음. 코드가 붙은 줄 = 그 경기의 그때 이름. 코드가 안 붙은 줄(공식 줄 끝의
    '한 공도 안 던진 투수' · 득점 표가 공식 줄과 원문 투수를 못 맞춘 경기) = 같은 시즌 · 같은 팀에서 그 공식 이름이 한 가지 그때 이름으로만 맞춰졌으면 그 이름,
    아니면 공식 이름 그대로. 칸: `name` = 그때 이름 · `name_off` = 공식 페이지 이름 · `pit` = 투수 코드(못 붙였으면 빈칸)."""
    k = ["game_id", "team", "ord"]
    m = off.merge(oc[k + ["pit", "이름"]], on=k, how="left", validate="many_to_one")
    m["name_off"] = m.name
    seen = m[m.이름.notna()].groupby(["season", "team", "name_off"]).이름.agg(lambda v: v.iloc[0] if v.nunique() == 1 else None).dropna().to_dict()
    back = pd.Series([seen.get(t) for t in zip(m.season, m.team, m.name_off)], index=m.index)
    m["name"] = m.이름.where(m.이름.notna(), back.where(back.notna(), m.name_off))
    no = m.이름.isna()
    rec_ = no & ~(m.bf.eq(0) & m.run.eq(0) & m.outs.eq(0))          # 12-02 사용자 — 알림 조건: 상대 타자 0 이어도 실점 · 아웃이 있으면 기록이 있는 줄
    info = {"코드를 못 붙인 줄": int(no.sum()), "그중 한 공도 안 던진 줄(상대 타자 0)": int((no & m.bf.eq(0)).sum()),
            "그중 기록이 있는 줄(상대 타자 · 아웃 · 실점 중 하나라도)": int(rec_.sum()),
            "못 붙인 줄 목록": [f"{d} {t} {n}(상대 타자 {int(b)} · 아웃 {int(o)} · 실점 {int(r)})" for d, t, n, b, o, r in zip(m.date[no], m.team[no], m.name_off[no], m.bf[no], m.outs[no], m.run[no])],
            "이름이 바뀐 줄": int((m.name != m.name_off).sum()),
            "바뀐 이름(시즌 · 팀 · 공식 이름 → 그때 이름)": sorted({f"{s} {t} {a} → {b}" for s, t, a, b in zip(m.season, m.team, m.name_off, m.name) if a != b})}
    return m.drop(columns="이름"), info


_ENTRY_DECADE = {"5": 2020, "6": 2010, "7": 2000, "9": 1990}      # 선수 코드 첫 자리 → 입단 연대(둘째 자리 = 그 연대의 해: 51454 → 2021, 60146 → 2010, 78756 → 2008)


def dup_labels(x, births=None):
    """같은 시즌 · 같은 팀에 이름이 같은 투수(코드가 다름)의 표시 이름(12-02 사용자) → ({(시즌, 코드): '이름(표시)'}, 갈린 곳 목록, 못 가른 곳 목록).
    x = `prep` 의 타석표. births = {코드: 생년(int)}. 순서: ① 던지는 손(그 시즌 그 투수가 던진 타석의 `throws`)이 모두 다르면 (좌) · (우)
    ② 생년이 모두 다르면 (○○○○년생) ③ 입단 연도(선수 코드 앞 두 자리)가 모두 다르면 (○○○○ 입단) ④ 그래도 같으면 이름 그대로 — 못 가른 곳 목록에 넣음(사용자에게 알림)."""
    births = births or {}
    c4 = ["season", "team", "pit", "name"]
    t = pd.concat([x[["season", "field_team", "pitcher_code", "pitcher_name"]].set_axis(c4, axis=1),
                   x[["season", "field_team", "rp", "rp_name"]].set_axis(c4, axis=1)]).dropna().drop_duplicates()
    hand = x.groupby(["season", "pitcher_code"]).throws.agg(lambda v: v.mode().iloc[0] if len(v.mode()) else "").to_dict()
    lab, split, bad = {}, [], []
    for (s, tm, nm), g in t.groupby(["season", "team", "name"]):
        codes = sorted({int(c) for c in g.pit})
        if len(codes) < 2:
            continue
        hd = [hand.get((s, c), hand.get((s, float(c)), "")) for c in codes]
        by = [births.get(c) for c in codes]
        en = [_ENTRY_DECADE[str(c)[0]] + int(str(c)[1]) if len(str(c)) == 5 and str(c)[0] in _ENTRY_DECADE else None for c in codes]
        if all(h in ("L", "R") for h in hd) and len(set(hd)) == len(codes):
            how, tag = "던지는 손", ["좌" if h == "L" else "우" for h in hd]
        elif all(b is not None for b in by) and len(set(by)) == len(codes):
            how, tag = "생년", [f"{b}년생" for b in by]
        elif all(e is not None for e in en) and len(set(en)) == len(codes):
            how, tag = "입단 연도(선수 코드 앞 두 자리)", [f"{e} 입단" for e in en]
        else:
            bad.append(f"{s} {tm} {nm} — 코드 {codes} · 손 {hd} · 생년 {by} · 입단 {en}")
            continue
        for c, tg in zip(codes, tag):
            lab[(s, c)] = f"{nm}({tg})"
        split.append(f"{s} {tm} {nm} → " + " · ".join(f"{nm}({tg}) {c}" for c, tg in zip(codes, tag)) + f" [{how}]")
    return lab, split, bad


def label_names(x, lab):
    """타석표의 투수 이름 칸(`pitcher_name` · `rp_name`)을 표시 이름으로 — 원래 이름은 `pitcher_name0` · `rp_name0` 에 남김(투수 집단 판정은 원래 이름으로)."""
    x = x.copy()
    x["pitcher_name0"], x["rp_name0"] = x.pitcher_name, x.rp_name
    if lab:
        for cc, cn in (("pitcher_code", "pitcher_name"), ("rp", "rp_name")):
            new = pd.Series([lab.get((s, int(c))) if c == c else None for s, c in zip(x.season, x[cc])], index=x.index, dtype=object)
            x[cn] = new.where(new.notna(), x[cn])
    return x


# ============================================================ 득점 표(12-02 사용자 — 원문에서 득점 하나 = 한 줄 · 책임 투수는 규칙 9.16⒢)
_PLAY_T = KP._PA_T + KP._RUN_T      # 타자 결과 줄 · 주자 줄
_RX_SUB = re.compile(r"^투수\s+.+?\s*:\s*투수\s+(.+?)\s*\(으\)로 교체")
# 12-03 사용자 — 등판을 원문 교체 줄에서 셈. 넓힌 글 꼴: '투수 A : 투수 B (으)로 교체' · '우익수 나성범 : 투수 정해영 (으)로 교체' · '대타 ○ : 투수 ○ (으)로 교체'
#   · '1루수 강백호 : 투수(으)로 수비위치 변경'(야수가 마운드로). 2025 ~ 26 에는 '대타 · 야수 : 투수' 꼴이 첫 줄인 등판이 171.
_RX_IN = re.compile(r"^\S+\s+.+?\s*:\s*투수\s+.+?\s*\(으\)로 교체|^\S+\s+.+?\s*:\s*투수\s*\(으\)로 수비위치 변경")
ENT_COLS = ["season", "game_id", "inn", "home_bat", "team", "pit", "이름", "on", "out", "seq", "글"]
RUN_COLS = ["season", "game_id", "inn", "home_bat", "field_team", "bat_team", "n", "seq", "pa_seq", "lead", "runner", "pit", "이름", "역할", "던진", "따라감", "맞춤"]


def _code(c):
    """투수 코드를 한 꼴(정수 글자)로 — 타석표는 숫자(55121.0), 원문은 글자('55121')."""
    try:
        return str(int(float(c)))
    except (TypeError, ValueError):
        return ""


def _game_halves(obj):
    """원문 한 경기 → [((회, 초말), 줄들)…] 반이닝 순서. 줄 = `_2_kbo_pitching._trace_916` 이 읽는 꼴
    (seqno, (회, 초말 '0' 초 · '1' 말), 줄 종류, 투수 코드, 글, 볼, 스트라이크, 그 줄에 적힌 공격 팀 점수 또는 None) + 뒤에 덧붙인 칸
    (1루 · 2루 · 3루 주자, 아웃 — 12-03 등판 줄의 '올라온 순간' 에 씀. `_trace_916` 은 앞 여덟 칸만 자리로 읽음)."""
    L = []
    for ik, inn in (obj.get("innings") or {}).items():
        for tr in (inn or {}).get("textRelays") or []:
            hoa = str(tr.get("homeOrAway"))
            for o in tr.get("textOptions") or []:
                if o.get("seqno") is None:
                    continue
                g = o.get("currentGameState") or {}
                try:
                    sc = int(g["homeScore"] if hoa == "1" else g["awayScore"])
                except (KeyError, TypeError, ValueError):
                    sc = None
                L.append((float(o["seqno"]), (str(ik), hoa), str(o.get("type")), str(g.get("pitcher") or ""), str(o.get("text") or "").strip(),
                          g.get("ball"), g.get("strike"), sc, g.get("base1"), g.get("base2"), g.get("base3"), g.get("out")))
    L.sort(key=lambda e: e[0])
    halves = {}
    for e in L:
        halves.setdefault(e[1], []).append(e)
    return list(halves.items())


def _half_runs(H, score0):
    """반이닝 줄 H · 그 반이닝을 시작할 때 공격 팀 점수 → dict(runs = 득점 줄들(순서대로), err = 못 따라간 사유 또는 None, score = 끝났을 때 공격 팀 점수,
    order = 그 반이닝에 나온 투수 코드(나온 순서), names = 교체 줄에 적힌 {투수 코드: 이름}).
    득점 줄 = dict(seq 그 득점이 난 플레이의 마지막 줄 · pa_seq 그 타석의 첫 줄(타자 소개 줄) · runner 득점 주자 · charged 책임 투수 코드 · thrown 그때 던진 투수 코드).
    책임 투수는 `KP._trace_916`(규칙 9.16⒢ · ⒣). 득점 수는 줄에 적힌 점수로 따로 세어(타자 결과 줄 · 주자 줄만 — 머리 줄의 점수는 안 믿음) 서로 맞춰 봄:
    끝까지 못 따라갔거나 두 수가 다르면 점수로 센 득점만 남기고 책임 투수는 빈칸('' — `run_table` 이 공식 실점으로 채움)."""
    plays, err = KP._trace_916(H)
    pos = {e[0]: i for i, e in enumerate(H)}

    def row(i, who, pc):
        pa = next((H[k][0] for k in range(i, -1, -1) if H[k][2] == "8"), -1.0)
        th = next((H[k][3] for k in range(i, -1, -1) if H[k][2] in _PLAY_T + ("1",) and H[k][3]), "")
        return {"seq": H[i][0], "pa_seq": pa, "runner": who, "charged": pc, "thrown": th}

    ev, sc = [], score0
    for i, e in enumerate(H):
        if e[2] in _PLAY_T and e[7] is not None and e[7] > sc:
            ev += [i] * (e[7] - sc)
            sc = e[7]
    tr = [(pos[p["last"]], who, pc) for p in plays for who, pc in p["runs"]]
    if err is None and len(tr) != len(ev):
        err = f"따라간 득점 수({len(tr)})와 줄의 점수로 센 득점 수({len(ev)})가 다름"
    runs = [row(i, who, pc) for i, who, pc in tr] if err is None else [row(i, "", "") for i in ev]
    order = list(dict.fromkeys(e[3] for e in H if e[2] in _PLAY_T + ("1",) and e[3]))
    names = {}
    for e in H:
        m = _RX_SUB.match(e[4]) if e[2] == "2" else None
        if m and e[3]:
            names[e[3]] = m.group(1).strip()
    return {"runs": runs, "err": err, "score": sc, "order": order, "names": names}


def _half_entries(H):
    """반이닝 줄 H → 그 반이닝의 등판 줄들(원문 교체 줄 — 넓힌 글 꼴 `_RX_IN`) [dict(seq · pit 새 투수 코드 · on 올라온 순간 주자 수 · out 아웃 · 글)…], 투수 코드가 빈 교체 줄 수.
    주자 · 아웃은 그 교체 줄에 적힌 상태 — 타석 도중 교체 · 첫 공 전 견제사가 있어도 올라온 순간 그대로(타석표의 첫 타석 상태와 12곳이 달랐고 모두 원문이 맞았음)."""
    out, blank = [], 0
    for e in H:
        if e[2] != "2" or not _RX_IN.match(e[4]):
            continue
        if not e[3]:
            blank += 1
            continue
        out.append({"seq": e[0], "pit": _code(e[3]), "on": sum(1 for b in e[8:11] if str(b) not in ("0", "None", "")), "out": e[11], "글": e[4]})
    return out, blank


def _tally(rows):
    """득점 줄들 → {책임 투수 코드: 득점 수}(책임 투수가 빈 줄은 뺌)."""
    out = {}
    for r in rows:
        if r["charged"]:
            out[_code(r["charged"])] = out.get(_code(r["charged"]), 0) + 1
    return dict(sorted(out.items()))


def _match_official(app, names, rows):
    """원문에 나온 투수 코드(app — 그 경기 그 팀, 나온 순서) ↔ 공식 리뷰 투수 줄(rows — [(이름, 실점, 상대 타자 수)…] 줄 순서 = 나온 순서) → ({코드: 공식 실점}, {그때 이름: 공식 이름} 또는 사유 글).
    공식 줄 끝의 '상대 타자 0 · 실점 0' 투수(교체가 발표된 뒤 한 공도 못 던지고 경기가 끝남 — 강우 콜드 등, 원문에는 교체 줄만 있음)는 떼고 맞춤.
    이름이 아니라 **자리(나온 순서)** 로 맞춤 — 공식 페이지는 지금 이름(개명 뒤 이름: 김상수 → 김태혁 등)이고 원문 · 타석표는 그때 이름이라 이름으로는 어긋남.
    맞추는 조건: 줄 수가 같고, 자리마다 이름이 같거나 · 다르면 양쪽 그 이름이 상대 쪽 어디에도 없을 때(개명)만. 아니면 못 맞춤(틀리게 고르지 않게)."""
    rows = list(rows)
    while len(rows) > len(app) and rows[-1][1] == 0 and rows[-1][2] == 0:
        rows.pop()
    a, b = [names(c) for c in app], [r[0] for r in rows]
    if any(n == _code(c) for n, c in zip(a, app)):          # 12-02 검토 — 이름을 못 찾은 코드(이름 자리에 코드 글자)가 있으면 '개명' 으로 통과시키지 않음
        return None, f"이름을 못 찾은 투수 코드가 있음({' · '.join(a)})"
    if len(a) != len(b):
        return None, f"투수 수가 다름(원문 {len(a)} · 공식 {len(b)})"
    alias = {}
    for x, y in zip(a, b):
        if x != y:
            if x in b or y in a:
                return None, f"투수 순서가 다름(원문 {' · '.join(a)} / 공식 {' · '.join(b)})"
            alias[x] = y
    return {_code(c): int(r[1]) for c, r in zip(app, rows)}, alias


def _fit_official(sub, off_g, order):
    """한 경기 한 수비 팀의 득점 줄(sub — dict 들, 반이닝 열쇠 'inn')을 공식 실점(off_g = {투수 코드: 실점} — 0 은 뺌)에 맞춤 → (바꾼 반이닝 회 또는 None, 사유).
    맞출 반이닝 = 못 따라간 반이닝(하나일 때만). 다 따라갔는데 공식과 다르면 '차이 난 투수가 모두 나온 · 득점이 있는 반이닝' 가운데 맞출 수 있는 곳이 하나일 때만.
    그 반이닝의 투수별 몫 = 공식 실점 − 다른 반이닝에서 따라간 실점. 득점 순서대로 **먼저 내려간(먼저 나온) 투수부터** 그 몫만큼 채움(9.16⒢ — 남긴 주자가 앞선 주자).
    못 맞추면 아무것도 안 바꿈(틀리게 고르지 않게)."""
    by = {}
    for r in sub:
        by.setdefault(r["inn"], []).append(r)
    unt = [i for i, v in by.items() if any(not r["charged"] for r in v)]
    if len(unt) > 1:
        return None, "못 따라간 반이닝이 둘 이상"
    T = _tally(sub)
    dif = {n for n in set(T) | set(off_g) if T.get(n, 0) != off_g.get(n, 0)}
    cand = unt or [i for i in by if dif <= {_code(c) for c in order[i]}]
    sol = []
    for i in cand:
        here = [_code(c) for c in order[i]]
        oth = _tally([r for k, v in by.items() if k != i for r in v])
        req = [(c, off_g.get(c, 0) - oth.get(c, 0)) for c in here]
        rest = {n for n in set(off_g) | set(oth) if off_g.get(n, 0) != oth.get(n, 0)} - set(here)
        if rest or any(q < 0 for _, q in req) or sum(q for _, q in req) != len(by[i]):
            continue
        sol.append((i, req))
    if len(sol) != 1:
        return None, ("맞출 수 있는 반이닝이 없음" if not sol else "맞출 수 있는 반이닝이 둘 이상")
    i, req = sol[0]
    fill = [c for c, q in req for _ in range(q)]
    for r, c in zip(sorted(by[i], key=lambda r: r["n"]), fill):
        r["charged"], r["fit"] = c, True
    return i, ""


def _set_lead(rows):
    """한 경기의 득점 줄들에 lead(그 득점이 난 타석 전, 수비 팀 기준 점수 차)를 적음 — 반이닝 순서(회 → 초 → 말)대로 이 표의 득점을 직접 세어.
    같은 타석(pa_seq)에서 난 득점들은 같은 값(타석 전 점수 차)."""
    sc = {False: 0, True: 0}                             # 공격 쪽(말 공격 = True)마다 지금까지 득점
    by = {}
    for r in rows:
        by.setdefault((r["inn"], r["home_bat"]), []).append(r)
    for (inn, hb) in sorted(by):
        v = sorted(by[(inn, hb)], key=lambda r: r["n"])
        k, got = 0, 0
        while k < len(v):
            j = k
            while j < len(v) and v[j]["pa_seq"] == v[k]["pa_seq"]:
                j += 1
            for r in v[k:j]:
                r["lead"] = sc[not hb] - (sc[hb] + got)
            got += j - k
            k = j
        sc[hb] += got


def run_table(pa, raw_dir, off, seasons):
    """득점 표 — 정규시즌(타석표에 있는 경기)의 득점 하나 = 한 줄. 반환 dict(표 · 맞춤 · 정보). off = `official_lines` 의 공식 투수 줄.
    표 칸: season · game_id · inn(회) · home_bat(말 공격인가) · field_team · bat_team · n(그 반이닝 몇 번째 득점) · seq · pa_seq ·
          lead(그 득점이 난 타석 전, 수비 팀 기준 점수 차 — 이 표의 득점을 직접 세어 만듦) · runner · pit(책임 투수 코드, 못 가리면 빈칸) · 이름 ·
          역할(책임 투수가 그 경기 선발이면 '선발' 아니면 '구원' — 책임 투수를 못 가렸거나 선발을 못 찾은 경기는 빈칸: 팀 합에는 들어가고 선발 / 구원 몫에는 안 들어감, 건수는 정보에) · 던진(그때 던진 투수 코드) · 따라감(9.16⒢ 로 끝까지 따라간 반이닝인가) · 맞춤(공식 실점에 맞춰 채운 줄인가).
    맞춤 = 못 따라간 반이닝 · 공식(리뷰 투수 기록)과 달랐던 반이닝 목록(한 줄 = 반이닝 — 까닭 · 따라간 값 · 공식에 맞춘 값 · 처리).
    공식 = 경기 × 팀 × 투수 코드마다 공식 실점(공식 줄을 나온 순서로 원문 투수 코드에 맞춘 것 — `_match_official`) · ord(공식 줄의 자리) · 이름(그 경기의 그때 이름).
    정보 = 경기 수 · 득점 수 · 책임 투수 ≠ 던진 투수 득점 수 · 공식과 대조(경기 × 팀 득점 수 · 경기 × 투수 실점이 다른 곳 · 책임 투수를 못 가린 득점) · 등판 줄(센 수 · 뺀 수).
    등판(12-03 사용자) = 구원 등판 하나 = 한 줄(`ENT_COLS` — 원문 교체 줄에서: 그 경기 그 팀에서 그 투수가 처음 나온 줄만 · 선발 뺌 · 올라온 순간의 회 · 주자 수 · 아웃).
          공도 플레이도 없이 끝난 등판은 공식 투수 줄 끝의 '0타자' 줄 수만큼만 넣고, 넘치면 뺀 뒤 정보에 적음(공식과 맞춘 경기에서만 가림)."""
    seasons = set(map(str, seasons))
    reg = pa[pa.season.astype(str).isin(seasons)]
    G = reg.drop_duplicates("game_id")[["game_id", "season", "game_date", "away_team", "home_team"]]
    name = {}
    for cc, cn in (("pitcher_code", "pitcher_name"), (SP.SS.PIT_KEY, "rec_pitcher_name")):
        d = reg[["game_id", cc, cn]].dropna().drop_duplicates()
        name.update({(g, _code(c)): str(n) for g, c, n in zip(d.game_id.astype(str), d[cc], d[cn])})
    st = reg[reg.pitcher_role.eq("선발")].drop_duplicates(["game_id", "field_team", "pitcher_code"])
    if st.duplicated(["game_id", "field_team"]).any():
        raise ValueError("타석표에 선발이 둘인 경기 · 팀이 있음 — 득점 표의 선발 / 구원을 못 가림")
    starter = {(str(g), str(t)): _code(c) for g, t, c in zip(st.game_id, st.field_team, st.pitcher_code)}
    off = off[off.game_id.notna()]
    off_rows = {k: list(zip(v.name, v.run, v.bf)) for k, v in off.sort_values("ord").groupby(["game_id", "team"])}      # 경기 × 팀 — 공식 투수 줄(나온 순서)
    rows, fits, n_half, alias, bad_p, off_code, no_st = [], [], 0, {}, [], [], []
    ents, ent_info = [], {"교체 줄": 0, "둘째 줄(뺌)": 0, "선발 줄(뺌)": 0, "투수 코드가 빈 교체 줄": 0, "공식 투수 줄에 없는 등판(뺌)": [], "두 번 등판 의심": [],
                       "선발을 못 찾아 등판 줄을 안 센 경기 · 팀": [], "공식과 대조 못 한 경기의 타석 없는 등판(그대로 넣음)": []}
    for g in G.itertuples(index=False):
        gid = str(g.game_id)
        with gzip.open(os.path.join(raw_dir, f"{gid}.json.gz"), "rt", encoding="utf-8") as fh:
            obj = json.load(fh)
        score = {"0": 0, "1": 0}
        side = {"0": [], "1": []}                        # 공격 쪽('0' = 원정 공격 · 홈 팀 수비)마다 득점 줄
        order = {"0": {}, "1": {}}
        errs = {"0": {}, "1": {}}
        ent = {"0": [], "1": []}                         # 12-03 사용자 — 공격 쪽마다 그 수비 팀의 등판 줄(원문 교체 줄)
        for (ik, hoa), H in _game_halves(obj):
            if hoa not in score:
                raise ValueError(f"{gid} {ik}회 — 초 · 말을 못 읽음({hoa})")
            h = _half_runs(H, score[hoa])
            n_half += 1
            he, blank = _half_entries(H)
            ent[hoa] += [dict(e, inn=int(ik)) for e in he]
            ent_info["투수 코드가 빈 교체 줄"] += blank
            score[hoa] = h["score"]
            order[hoa][int(ik)] = h["order"]
            for c, n in h["names"].items():
                name.setdefault((gid, _code(c)), n)
            if h["err"]:
                errs[hoa][int(ik)] = h["err"]
            for n, r in enumerate(h["runs"]):
                side[hoa].append(dict(r, game_id=gid, season=str(g.season), inn=int(ik), home_bat=(hoa == "1"), n=n, fit=False, traced=h["err"] is None,
                                      field_team=(g.away_team if hoa == "1" else g.home_team), bat_team=(g.home_team if hoa == "1" else g.away_team)))
        nm = lambda c, gid=gid: name.get((gid, _code(c)), _code(c))
        lab = f"{str(g.game_date)[:10]} {g.away_team}@{g.home_team}"
        for hoa in ("0", "1"):
            team = g.away_team if hoa == "1" else g.home_team
            sub, orow = side[hoa], off_rows.get((gid, team))
            in_half = lambda i, sub=sub: [r for r in sub if r["inn"] == i]
            txt = lambda t: " · ".join(f"{nm(k)} {v}" for k, v in t.items())
            before = {i: _tally(in_half(i)) for i in {r["inn"] for r in sub}}
            app = list(dict.fromkeys(c for i in sorted(order[hoa]) for c in order[hoa][i]))      # 그 팀 투수 — 원문에 나온 순서
            done, why, og = None, "", None
            if orow is None:
                why = "공식 페이지의 투수 기록을 못 찾음"
            else:
                og, al = _match_official(app, nm, orow)
                if og is None:
                    why = f"공식 투수 줄과 원문 투수를 못 맞춤 — {al}"
                else:
                    alias.update({(str(g.season), team, a): b for a, b in al.items()})
                    off_code += [(gid, team, i, c, nm(c), v) for i, (c, v) in enumerate(og.items())]      # i = 공식 줄의 자리(`official_lines` 의 ord — 나온 순서)
                    og = {k: v for k, v in sorted(og.items()) if v}
                    if any(not r["charged"] for r in sub) or _tally(sub) != og:
                        done, why = _fit_official(sub, og, order[hoa])
                    if _tally(sub) != og:
                        bad_p.append(gid)
            half = lambda i, hoa=hoa: f"{i}회{'말' if hoa == '1' else '초'}"
            row = lambda i, why_, a, b, act: {"시즌": str(g.season), "경기": lab, "game_id": gid, "반이닝": i, "수비 팀": team, "까닭": why_,
                                              "득점": a, "따라간 값": b[0], "공식에 맞춘 값": b[1], "처리": act}
            for i, e in sorted(errs[hoa].items()):       # 못 따라간 반이닝은 득점이 없어도 목록에(12-02 사용자)
                n_run = len(in_half(i))
                fits.append(row(half(i), f"못 따라감 — {e}", n_run, ("", txt(_tally(in_half(i))) if done == i else ""),
                                "득점 없는 반이닝 — 바뀌는 것 없음" if not n_run else "공식 실점에 맞춤(먼저 내려간 투수부터)" if done == i else f"못 맞춤 — {why}"))
            if done is not None and done not in errs[hoa]:
                fits.append(row(half(done), "따라간 값이 공식 투수 실점과 다름", len(in_half(done)), (txt(before[done]), txt(_tally(in_half(done)))),
                                "공식 실점에 맞춤(먼저 내려간 투수부터)"))
            elif done is None and why and not any(in_half(i) for i in errs[hoa]):
                fits.append(row("(경기 전체)", "따라간 값이 공식 투수 실점과 다름" if og is not None else "공식과 대조하지 못함", len(sub), (txt(_tally(sub)), ""),
                                f"못 맞춤 — {why}" + (f"(공식: {txt(og)})" if og is not None else "")))
            st_code = starter.get((gid, str(team)))
            # 12-03 사용자 — 등판 = 그 경기 그 팀에서 그 투수가 처음 나온 교체 줄만 · 선발은 뺌(지명타자가 없어져 투수가 타순에 적힌 줄 · 다음 회에 다시 적힌 줄은 등판이 아님)
            ent_info["교체 줄"] += len(ent[hoa])
            seen, zero = set(), 0
            n_tail = (len(orow) - len(app)) if (orow is not None and og is not None) else None      # 공식 줄 끝의 '공 없이 끝난 등판' 줄 수(공식과 맞춘 경기만 앎)
            if st_code is None and ent[hoa]:             # 선발을 모르면 '선발이 타순에 적힌 줄' 을 구원 등판으로 셀 수 있음 — 그 경기 · 팀은 안 세고 알림(타석표 방식 그대로 남음)
                ent_info["선발을 못 찾아 등판 줄을 안 센 경기 · 팀"].append(f"{lab} {team}")
            last = None                                  # 바로 앞 교체 줄의 투수
            for e in ([] if st_code is None else sorted(ent[hoa], key=lambda e: e["seq"])):
                again, last = e["pit"] in seen and last != e["pit"], e["pit"]
                if e["pit"] in seen:
                    ent_info["둘째 줄(뺌)"] += 1
                    if again:                            # 그 사이에 다른 투수의 교체 줄이 있었음 — 내려갔다 다시 올라온 것일 수 있음(같은 반이닝 안이어도 잡음)
                        ent_info["두 번 등판 의심"].append(f"{lab} {team} {nm(e['pit'])} {e['inn']}회 둘째 줄")
                    continue
                seen.add(e["pit"])
                if e["pit"] == st_code:
                    ent_info["선발 줄(뺌)"] += 1
                    continue
                if e["pit"] not in {_code(c) for c in app}:      # 공도 플레이도 없이 끝난 등판 — 공식 줄 끝에 '0타자' 줄로 있어야 함
                    zero += 1
                    if n_tail is None:                   # 공식 투수 줄과 못 맞춘 경기 — 가릴 수 없어 그대로 넣고 알림
                        ent_info["공식과 대조 못 한 경기의 타석 없는 등판(그대로 넣음)"].append(f"{lab} {team} {nm(e['pit'])} {e['inn']}회")
                    if n_tail is not None and zero > n_tail:
                        ent_info["공식 투수 줄에 없는 등판(뺌)"].append(f"{lab} {team} {nm(e['pit'])} {e['inn']}회")
                        continue
                ents.append({"season": str(g.season), "game_id": gid, "inn": e["inn"], "home_bat": hoa == "1", "team": team, "pit": e["pit"], "이름": nm(e["pit"]),
                             "on": e["on"], "out": e["out"], "seq": e["seq"], "글": e["글"]})
            thrown = [c for i in sorted(order[hoa]) for c in order[hoa][i]]
            thrown = [c for k, c in enumerate(thrown) if k == 0 or c != thrown[k - 1]]
            if len(thrown) != len(set(thrown)):          # 내려갔다가 다시 올라온 투수(투수 → 야수 → 다시 투수) — '첫 줄만' 으로는 둘째 등판을 못 셈. 다섯 시즌에 0 — 생기면 알림
                ent_info["두 번 등판 의심"].append(f"{lab} {team} {' · '.join(nm(c) for c in thrown)}")
            if st_code is None and sub:                  # 12-02 검토 — 타석표에서 그 경기 그 팀 선발을 못 찾으면 전원 '구원' 으로 떨어뜨리지 않고 역할을 비움(알림)
                no_st.append(f"{lab} {team}")
            for r in sub:
                r["이름"] = nm(r["charged"]) if r["charged"] else ""
                r["역할"] = ("선발" if _code(r["charged"]) == st_code else "구원") if (r["charged"] and st_code is not None) else ""
        _set_lead(side["0"] + side["1"])
        rows += side["0"] + side["1"]
    R = pd.DataFrame(rows)
    R["pit"] = pd.to_numeric(R.charged.where(R.charged.ne("")), errors="coerce")
    R["던진"] = pd.to_numeric(R.thrown.where(R.thrown.ne("")), errors="coerce")
    R = R.rename(columns={"traced": "따라감", "fit": "맞춤"})[RUN_COLS].sort_values(["game_id", "inn", "home_bat", "n"]).reset_index(drop=True)
    # 공식 대조 — 경기 × 수비 팀 득점 수 · 경기 × 투수(이름) 실점
    d = pd.concat([R.groupby(["game_id", "field_team"]).size().rename("득점 표"), off.groupby(["game_id", "team"]).run.sum().rename("공식")], axis=1).fillna(0)
    bad_n = d[d["득점 표"] != d["공식"]]
    oc = pd.DataFrame(off_code, columns=["game_id", "team", "ord", "pit", "이름", "run"])
    oc["pit"] = pd.to_numeric(oc.pit, errors="coerce")
    E = pd.DataFrame(ents, columns=ENT_COLS)
    E["pit"] = pd.to_numeric(E.pit, errors="coerce")
    ent_info["구원 등판(원문)"] = E.groupby("season").size().to_dict()
    info = {"경기": len(G), "반이닝": n_half, "득점": R.groupby("season").size().to_dict(), "등판 줄": ent_info,
            "책임 투수 ≠ 던진 투수": R[R.pit.notna() & R.pit.ne(R.던진)].groupby("season").size().to_dict(),
            "책임 투수를 못 가린 득점": int(R.pit.isna().sum()),
            "공식과 득점 수가 다른 경기 · 팀": [(g, t, int(r["득점 표"]), int(r["공식"])) for (g, t), r in bad_n.iterrows()],
            "공식과 투수 실점이 다른 경기": sorted(set(bad_p)),
            "선발을 못 찾아 역할을 비운 경기 · 팀": no_st,
            "공식 페이지에 경기 번호를 못 붙인 경기": sorted(set(map(str, G.game_id)) - set(off.game_id.astype(str))),
            "공식 페이지와 이름이 다른 투수(개명 — 시즌 · 팀 · 그때 이름 → 공식 이름)": sorted(f"{s} {t} {a} → {b}" for (s, t, a), b in alias.items())}
    return {"표": R, "맞춤": pd.DataFrame(fits, columns=["시즌", "경기", "game_id", "반이닝", "수비 팀", "까닭", "득점", "따라간 값", "공식에 맞춘 값", "처리"]), "정보": info, "공식": oc, "등판": E}


def _lead_from_runs(x, R):
    """타석표 줄마다 리드(타석 전, 수비 팀 기준) — 앞 반이닝까지는 득점 표 점수, 그 반이닝 안은 타석표 득점(`r`)의 누계."""
    hr = R.groupby(["game_id", "inn", "home_bat"]).size().rename("n").reset_index()
    hx = pd.DataFrame({"game_id": x.game_id.astype(str), "inn": x.inn.astype(int), "home_bat": x.is_home_bat.astype(bool)}).drop_duplicates()
    h = hx.merge(hr, on=["game_id", "inn", "home_bat"], how="outer")
    h["n"] = h.n.fillna(0).astype(int)
    h = h.sort_values(["game_id", "inn", "home_bat"]).reset_index(drop=True)
    h["_h"] = np.where(h.home_bat, h.n, 0)
    h["_a"] = np.where(h.home_bat, 0, h.n)
    g = h.groupby("game_id")
    h["H0"], h["A0"] = g._h.cumsum() - h._h, g._a.cumsum() - h._a
    k = pd.MultiIndex.from_arrays([x.game_id.astype(str), x.inn.astype(int), x.is_home_bat.astype(bool)])
    b = h.set_index(["game_id", "inn", "home_bat"])[["H0", "A0"]].reindex(k)
    hb = x.is_home_bat.astype(bool).to_numpy()
    within = (x.groupby(["game_id", "inn", "is_home_bat"]).r.cumsum() - x.r).to_numpy()
    H0, A0 = b.H0.to_numpy(), b.A0.to_numpy()
    return np.where(hb, A0 - (H0 + within), H0 - (A0 + within)).astype(int)


def _name_map(x, season):
    """그 시즌 {투수 코드: 이름} — 던진 투수 · 기록 투수 칸 둘 다(득점 표의 책임 투수 이름을 찾는 데)."""
    y = x[x.season == season]
    m = dict(zip(y.rp.astype(float), y.rp_name))
    m.update(zip(y.pitcher_code.astype(float), y.pitcher_name))
    return m


# ============================================================ 타석표 재료
def record_table(raw):
    """공식 타석 분류 — `_3_kbo_offense.pa_table`(1번 · 9번과 같은 규칙)의 타석마다 evt · 타수 여부 · 안타 여부. 노트북이 통합 CSV 로 한 번 만들어 저장."""
    import _3_kbo_offense as K
    t = K.pa_table(raw, verbose=False)
    t = t[REC_COLS].copy()
    t["pa_no"] = t.pa_no.astype(float)
    # 12-04 사용자 — 타석마다 공 수 · 볼 수(공 줄 = pitch_result 가 있는 줄, 볼 = '볼'). 공이 없는 타석(자동 고의4구 등)은 0
    pt = raw[raw.pitch_result.notna()]
    c = (pt.assign(_b=pt.pitch_result.eq("볼"), pa_no=pt.pa_no.astype(float)).groupby(["game_id", "pa_no"])._b.agg(["size", "sum"])
         .rename(columns={"size": "n_pitch", "sum": "n_ball"}))
    t = t.merge(c.reset_index(), on=["game_id", "pa_no"], how="left", validate="one_to_one")
    t[PITCH_COLS] = t[PITCH_COLS].fillna(0).astype(int)
    return t


def prep(pa, seasons, rec, R=None):
    """타석표에 실점 · 아웃 · 수비 팀 리드(타석 전) · 등판 묶음(같은 경기 같은 투수가 이어 던진 타석) · 그 등판의 첫 반이닝 · 주자 수 ·
    공식 타석 분류(rec — 타수 · 안타 · 삼진 · 볼넷)를 붙임. 공식 분류가 없는 타석(타석표에만 있는 줄)은 타수 · 안타 · 삼진 · 볼넷 모두 0.
    R = 득점 표(`run_table` 의 '표')를 주면 리드를 **앞 반이닝까지는 득점 표 점수 + 그 반이닝 안은 타석표 득점**으로 셈(12-02 사용자 — 리드 · 회는 원문에서.
    타석표에 없는 득점이 있던 경기는 그 뒤 타석의 리드가 1점 어긋나 있었음). `lead0` = 예전 식(타석표 득점만) — 몇 타석이 달라졌는지 세는 데만 씀."""
    x = pa[pa.season.astype(str).isin(set(seasons))].sort_values(["game_id", "pa_no"]).reset_index(drop=True).copy()
    x["pa_no"] = x.pa_no.astype(float)
    x = x.merge(rec, on=["game_id", "pa_no"], how="left", validate="one_to_one")
    x["season"] = x.season.astype(str)
    x["r"] = pd.to_numeric(x.runs, errors="coerce").fillna(0)
    x["o"] = pd.to_numeric(x.outs_made, errors="coerce").fillna(0)
    hb = x.is_home_bat.astype(bool)
    x["_h"] = np.where(hb, x.r, 0.0)
    x["_a"] = np.where(hb, 0.0, x.r)
    g = x.groupby("game_id")
    H, A = g._h.cumsum() - x._h, g._a.cumsum() - x._a
    x["lead"] = np.where(hb, A - H, H - A).astype(int)
    x["inn"] = x.inning.astype(int)
    x["lead0"] = x.lead
    if R is not None:
        x["lead"] = _lead_from_runs(x, R)
    x["rel"] = ~x.pitcher_role.eq("선발")
    x["역할"] = np.where(x.rel, "구원", "선발")
    x["rp"] = x[SP.SS.PIT_KEY]                         # 12-02 사용자 — 기록 투수(타석 · 삼진 · 볼넷 몫)
    x["rp_name"] = x.rec_pitcher_name
    x["first"] = x.pitcher_code.ne(x.groupby(["game_id", "field_team"]).pitcher_code.shift())
    x["stint"] = x["first"].cumsum()
    x["on"] = (x.s0 % 8).astype(int).map(lambda b: bin(b).count("1"))
    x["half_id"] = x.game_id.astype(str) + "_" + x.inning.astype(str) + x.half.astype(str)
    x["ab"] = x.is_ab.fillna(0).astype(int).astype(bool)
    x["hit"] = x.is_hit.fillna(0).astype(int).astype(bool)
    x["K"] = x.evt.eq("SO")
    x["BBx"] = x.evt.isin(WALK_EVT) & ~x.oc.eq("IBB")
    # 11-25 사용자 — '쓰리번트 실패'(쓰리번트 삼진 · 쓰리번트 파울 플라이 포구) 표시만. 기록 · 삼진 − 볼넷 % 에는 지금처럼 들어감(뺄지는 사용자가 나중에 정함)
    x["쓰리번트실패"] = x.result_core.fillna("").astype(str).str.contains("쓰리번트") if "result_core" in x.columns else False
    return x.drop(columns=["_h", "_a"])


def stints(x, R, E=None):
    """등판 한 번 = 한 줄 — 첫 타석의 주자 수(물려받은 주자) · 리드 · 이닝(타석표), 그 첫 반이닝 안에 그 투수가 던질 때 들어온 점수.
    E = 득점 표의 '등판'(원문 교체 줄 — 12-03 사용자)을 주면 구원 등판의 회 · 물려받은 주자 수를 **올라온 순간(원문)** 으로 바꾸고, 타석표에 없는 등판
    (올라와서 타석을 하나도 못 끝낸 등판)을 줄로 보탬. 그런 줄은 `lead0` · `half0` 이 빈칸. attrs['등판 맞춤'] = 바뀐 수 · 보탠 수 · 원문에 없는 타석표 구원 등판 수.
    예: 2026-04-23 LG 김유영 — 6회 2사 주자 2 에 올라와 주자가 죽어 이닝 끝 → 타석표는 '7회 첫 타석 · 주자 0', 원문은 '6회 · 주자 2'.
    그 이닝 실점 = 득점 표 R 에서 같은 경기 · 같은 반이닝 · `던진` 이 그 투수인 득점 수(12-02 사용자 — 예전에는 타석표 득점 `r` 의 합: 타석 결과 없이
    끝난 득점이 빠지고, 타석 도중 바뀐 투수에게 앞 투수가 던질 때 들어온 점수가 붙었음). 던진 투수 기준은 그대로(책임 투수가 아님)."""
    s = x.groupby("stint").agg(game_id=("game_id", "first"), season=("season", "first"), team=("field_team", "first"),
                               pit=("pitcher_code", "first"), name=("pitcher_name", "first"), rel=("rel", "first"),
                               inn=("inn", "first"), on0=("on", "first"), lead0=("lead", "first"), half0=("half_id", "first"))
    s["home_bat"] = x.groupby("stint").is_home_bat.first().astype(bool).reindex(s.index)
    if E is not None:
        e = E.assign(game_id=E.game_id.astype(str), pit=E.pit.astype(float))
        if e.duplicated(["game_id", "pit"]).any():
            raise ValueError("등판 줄(원문)에 같은 경기 같은 투수가 둘 이상 — 첫 줄만 남겼어야 함")
        at = {(str(g), float(p)): (int(i), int(o), bool(h)) for g, p, i, o, h in zip(e.game_id, e.pit, e.inn, e.on, e.home_bat)}      # 올라온 순간 — (회, 주자 수, 말 공격인가)
        k = list(zip(s.game_id.astype(str), s.pit.astype(float)))
        hit = np.array([key_ in at for key_ in k]) & s.rel.to_numpy()
        m = np.array([at[key_] for key_, h in zip(k, hit) if h], dtype=int).reshape(-1, 3)
        moved = int(((s.loc[hit, "inn"].to_numpy() != m[:, 0]) | (s.loc[hit, "on0"].to_numpy() != m[:, 1])).sum())
        s.loc[hit, "inn"] = m[:, 0]
        s.loc[hit, "on0"] = m[:, 1]
        s.loc[hit, "home_bat"] = m[:, 2].astype(bool)
        have = {key_ for key_, r in zip(k, s.rel.to_numpy()) if r}
        add = e[[(str(g), float(p)) not in have for g, p in zip(e.game_id, e.pit)]].reset_index(drop=True)
        shown = {(str(a), float(c)): n for a, c, n in zip(x.season, x.pitcher_code, x.pitcher_name)}      # 표에 쓰는 이름(동명이인 표시가 붙은 이름) — 보탠 줄도 같은 이름으로
        names = [shown.get((str(a), float(c)), n) for a, c, n in zip(add.season, add.pit, add["이름"])]
        new = pd.DataFrame({"game_id": add.game_id.to_numpy(dtype=object), "season": add.season.astype(str).to_numpy(dtype=object), "team": add.team.to_numpy(dtype=object),
                            "pit": add.pit.to_numpy(dtype=float), "name": np.array(names, dtype=object), "rel": True, "inn": add.inn.to_numpy(dtype=int),
                            "on0": add.on.to_numpy(dtype=int), "lead0": np.nan, "half0": None, "home_bat": add.home_bat.to_numpy(dtype=bool)},
                           index=pd.RangeIndex(-1, -1 - len(add), -1))      # 보탠 줄의 색인은 음수(타석표 등판 묶음 번호와 안 겹치게)
        info = {"회 · 주자 수가 바뀐 등판": moved, "보탠 등판(타석표에 없음)": len(add), "원문 등판 줄이 없는 타석표 구원 등판": int((s.rel.to_numpy() & ~hit).sum())}
        s = pd.concat([s, new]) if len(new) else s
        s.attrs["등판 맞춤"] = info
    key = pd.MultiIndex.from_arrays([s.game_id.astype(str), s.inn.astype(int), s.home_bat.astype(bool), s.pit.astype(float)])
    if key.duplicated().any():           # 한 반이닝에 같은 투수의 등판 묶음이 둘이면 그 반이닝 득점을 두 번 세게 됨 — 조용히 넘기지 않음
        raise ValueError(f"한 반이닝에 같은 투수의 등판 묶음이 둘 이상({int(key.duplicated().sum())}곳) — 불 끄기 실점을 못 가림")
    n = R[R.던진.notna()].groupby([R.game_id.astype(str), R.inn.astype(int), R.home_bat.astype(bool), R.던진.astype(float)]).size()
    s["그 이닝 실점"] = n.reindex(key).fillna(0).astype(int).to_numpy()
    return s


def fire_lost(x, R, S=None):
    """③ 불 끄기에 못 들어간 득점(12-02 사용자 — 알림): 득점 표에는 있는데 그 반이닝에 그 `던진` 투수의 타석이 타석표에 하나도 없는 득점
    (올라와서 타석 결과 없이 이닝 · 경기가 끝난 등판 — 등판을 타석표에서 세어 그 등판이 없음) + `던진` 투수가 빈 득점. 반환 dict(가진 시즌 합 · 시즌별 · 목록(앞 30))."""
    have = set(zip(x.game_id.astype(str), x.inn.astype(int), x.is_home_bat.astype(bool), x.pitcher_code.astype(float)))
    if S is not None:                    # 12-03 사용자 — 등판을 원문에서 세면 그 등판 줄이 있는 반이닝도 '들어간 것'
        have |= set(zip(S.game_id.astype(str), S.inn.astype(int), S.home_bat.astype(bool), S.pit.astype(float)))
    Rt = R[R.던진.notna()]
    miss = ~pd.Series(list(zip(Rt.game_id.astype(str), Rt.inn.astype(int), Rt.home_bat.astype(bool), Rt.던진.astype(float))), index=Rt.index).isin(have)
    m = Rt[miss]
    nm = dict(zip(x.pitcher_code.astype(float), x.pitcher_name))
    return {"못 들어간 득점": int(len(m)), "시즌별": m.groupby("season").size().to_dict(), "던진 투수가 빈 득점": int(R.던진.isna().sum()),
            "목록": [f"{g[:8]} {i}회{'말' if hb else '초'} {ft} 수비({bt} 공격) 던진 투수 {nm.get(float(p), int(p))}" for g, bt, ft, i, hb, p in
                     zip(m.game_id.astype(str), m.bat_team, m.field_team, m.inn, m.home_bat, m.던진)][:30]}


_LOST = []                           # `_pa_rec` 가 표에 못 넣은 기록 투수 타석 수(표마다) — `build` 가 비우고 합쳐서 알림


def _pa_rec(z, g, keys, levels):
    """표 g(던진 투수로 묶은 실점 · 아웃)의 줄마다 타석 수 — 기록 투수(`rp`) 몫으로 셈(12-02 사용자). keys = z 를 묶는 칸(첫 칸 rp),
    levels = g 의 색인에서 같은 값을 꺼낼 자리(첫 자리 = 투수 코드)."""
    n = z.groupby(keys).size()
    idx = [tuple(g.index.get_level_values(i)[j] for i in levels) for j in range(len(g))]
    want = [k if len(k) > 1 else k[0] for k in idx]
    lost = int(n[~n.index.isin(set(want))].sum())      # 12-02 사용자 — 그 상황에 던진 투수 줄이 없는 기록 투수의 타석은 표에 안 들어감 → 세어 두고 `build` 가 알림 한 줄
    if lost:
        _LOST.append(lost)
    return n.reindex(want).fillna(0).astype(int).to_numpy()


def _rate(g, base=None):
    g = g.copy()
    g["실점/9"] = g.실점 * 27 / g.아웃.where(g.아웃 > 0)
    if base is not None:
        g["리그 대비 실점(+ 가 더 줌)"] = g.실점 - g.아웃 * base
    return g


def inning_table(R, team, season):
    """② 회마다 실점 — 그 팀 vs 10개 구단 평균 · 순위(많이 준 순) · 그 팀 선발 / 구원 몫. 10 = 연장.
    12-02 사용자 — 득점 표(실제 득점 · 회는 원문)로 세고, 선발 / 구원 몫 = **책임 투수의 역할**(구원이 던질 때 들어온 선발의 남긴 주자는 선발 몫)."""
    y = R[R.season == season].assign(회=lambda d: np.minimum(d.inn, 10))
    t = y.groupby(["field_team", "회"]).size().unstack(fill_value=0)
    me = y[y.field_team == team].groupby(["역할", "회"]).size().unstack(fill_value=0).reindex(columns=t.columns, fill_value=0)
    out = pd.DataFrame({team: t.loc[team], "10개 구단 평균": t.mean(), "차(+ 가 더 줌)": t.loc[team] - t.mean(),
                        "순위(많이 준 순)": t.rank(ascending=False, method="min").loc[team].astype(int)}).T
    out.loc[f"{team} 선발 몫"] = me.loc["선발"] if "선발" in me.index else 0
    out.loc[f"{team} 구원 몫"] = me.loc["구원"] if "구원" in me.index else 0
    out.columns = [f"{c}회" if c < 10 else "연장" for c in out.columns]
    return out


def _runs_outs(z, rz, names, role=True):
    """그 팀 · 그 상황의 투수 줄 — 실점 = 책임 투수(득점 표 rz 의 `pit`), 아웃 = 던진 투수(타석표 z 의 `pitcher_code`). 한쪽에만 있는 투수도 줄을 둠(0).
    role=True 면 역할(선발 · 구원)마다 따로 — 실점은 책임 투수의 역할, 아웃은 그 타석의 역할. 색인 = (투수 코드[, 역할]), 칸 = 이름 · 실점 · 아웃."""
    ks = ["역할"] if role else []
    a = z.groupby(["pitcher_code"] + ks).o.sum().rename("아웃").reset_index().rename(columns={"pitcher_code": "pit"})
    b = rz[rz.pit.notna()].groupby(["pit"] + ks).size().rename("실점").reset_index()
    a["pit"], b["pit"] = a.pit.astype(float), b.pit.astype(float)
    g = a.merge(b, on=["pit"] + ks, how="outer")
    g[["실점", "아웃"]] = g[["실점", "아웃"]].fillna(0).astype(int)
    g["이름"] = [names.get(c, str(int(c))) for c in g.pit]
    return g.set_index(["pit"] + ks)[["이름", "실점", "아웃"]]


def _named(g, role=True):
    """`_runs_outs` 줄의 색인을 (이름[, 역할])로 — 보여 주는 표."""
    g = g.reset_index()
    return g.set_index(["이름"] + (["역할"] if role else [])).drop(columns="pit").rename_axis(index={"이름": "pitcher_name"})


def inning_pitchers(x, R, team, season, innings, top=6):
    """그 회(들)에 그 팀에서 실점이 많았던 투수. 실점 = 책임 투수(득점 표) · 아웃 = 던진 투수 · 타석 = 기록 투수. 반환 (표, 리그 같은 회 9이닝당 실점, 리그 선발 회당 실점).
    12-02 사용자 — **선발 줄만 회당**(⑤ 선발 5회와 같은 식), 구원 줄은 예전 그대로 9이닝당:
      선발 줄: 등판(회) = 그 회들 가운데 선발이 타석을 하나라도 던졌거나 그 회 득점의 책임 투수인 (경기 × 회) 수 · 회당 실점 = 실점 ÷ 등판(회) ·
               리그 대비 실점 = 실점 − 등판(회) × 리그 선발 같은 회 회당 실점. (선발 실점에는 구원이 던질 때 들어온 남긴 주자가 들어가는데 아웃은 선발이 잡은 것뿐이라
               9이닝당으로 세면 값이 부풀었음 — 6회 1사 만루에서 내려가고 구원이 만루 홈런을 맞으면 선발은 '등판(회) 1 · 아웃 1 · 실점 3'.)
      구원 줄: 실점/9 = 실점 × 27 ÷ 아웃 · 리그 대비 실점 = 실점 − 아웃 × 리그 같은 회 아웃당 실점(선발 · 구원 합친 리그 값 — 예전 그대로)."""
    y = x[(x.season == season) & x.inn.isin(innings)]
    ry = R[(R.season == season) & R.inn.isin(innings)]
    base = len(ry) / max(y.o.sum(), 1)                                                                    # 12-02 사용자 — 리그 기준도 득점 표(실제 득점)
    ys, rs = y[~y.rel], ry[ry.역할.eq("선발") & ry.pit.notna()]

    def apps(yy, rr):                    # 선발이 그 회에 오른 횟수 {투수 코드: (경기 × 회) 수}
        k = (set(zip(yy.game_id.astype(str), yy.inn.astype(int), yy.pitcher_code.astype(float)))
             | set(zip(rr.game_id.astype(str), rr.inn.astype(int), rr.pit.astype(float))))
        return pd.Series([p for _, _, p in k], dtype=float).value_counts()
    base_s = len(rs) / max(int(apps(ys, rs).sum()), 1)                                                     # 리그 — 그 회들에 오른 선발 (경기 × 회)당 책임 실점
    z = y[y.field_team == team]
    g = _runs_outs(z, ry[ry.field_team == team], _name_map(x, season))
    g.insert(1, "타석", _pa_rec(z, g, ["rp", "역할"], [0, 1]))                                               # 타석 = 기록 투수(12-02)
    st = g.index.get_level_values("역할") == "선발"
    n = apps(ys[ys.field_team == team], rs[rs.field_team == team]).reindex(g.index.get_level_values("pit")).fillna(0).astype(int).to_numpy()
    if (st & (n == 0) & (g.실점.to_numpy() > 0)).any():      # 선발 줄에 실점이 있는데 등판(회)이 0 — 위 식으로는 생길 수 없음. 조용히 빈칸으로 두지 않음
        raise ValueError("회 투수 표: 실점이 있는 선발 줄의 등판(회)이 0")
    g.insert(1, "등판(회)", pd.array(np.where(st, n, -1), dtype="Int64"))
    g["등판(회)"] = g["등판(회)"].mask(~st)                                                                 # 구원 줄은 빈칸
    g["회당 실점"] = np.where(st & (n > 0), g.실점 / np.maximum(n, 1), np.nan)
    g["실점/9"] = np.where(st, np.nan, g.실점 * 27 / g.아웃.where(g.아웃 > 0))
    g["리그 대비 실점(+ 가 더 줌)"] = np.where(st, g.실점 - n * base_s, g.실점 - g.아웃 * base)
    g = _named(g)
    return g.sort_values("리그 대비 실점(+ 가 더 줌)", ascending=False).head(top), base * 27, base_s


def fireman(S, team, season):
    """③ 불 끄기 — 구원이 주자를 두고 올라온 등판: 횟수 · 물려받은 주자 · 그 이닝 실점(득점 표 — 그 반이닝에 그 투수가 던질 때 들어온 득점 수) · 주자당. 10개 구단 비교도."""
    m = S[S.rel & (S.on0 > 0) & (S.season == season)]
    lg = m.groupby("team").agg(등판=("on0", "size"), 물려받은주자=("on0", "sum"), 그이닝실점=("그 이닝 실점", "sum"))
    lg["주자당 실점"] = lg.그이닝실점 / lg.물려받은주자
    lg["순위(적은 순)"] = lg["주자당 실점"].rank(method="min").astype(int)
    me = m[m.team == team].groupby(["pit", "name"]).agg(등판=("on0", "size"), 물려받은주자=("on0", "sum"), 그이닝실점=("그 이닝 실점", "sum"))
    me["주자당 실점"] = me.그이닝실점 / me.물려받은주자
    return me.reset_index(level="pit", drop=True).sort_values("등판", ascending=False), lg.sort_values("주자당 실점")


def close_late(x, R, team, season, lo=-1, hi=3):
    """④ 7 ~ 9회 접전(수비 팀 기준 lo ~ hi 점, 타석 전) 구원 — 누구를 썼나 · 9이닝당 실점 · 리그 같은 상황 대비.
    실점 = 책임 투수가 구원인 득점(득점 표 — 회 · 리드는 그 득점이 난 타석 전) · 아웃 = 구원이 던진 타석의 아웃 · 타석 = 기록 투수."""
    y = x[(x.season == season) & x.rel & x.inn.between(7, 9) & x.lead.between(lo, hi)]
    ry = R[(R.season == season) & R.역할.eq("구원") & R.inn.between(7, 9) & R.lead.between(lo, hi)]      # 12-02 사용자 — 책임 투수가 구원인 득점만(선발이 남긴 주자는 빠짐)
    base = len(ry) / max(y.o.sum(), 1)
    z = y[y.field_team == team]
    g = _runs_outs(z, ry[ry.field_team == team], _name_map(x, season), role=False)
    g.insert(1, "타석", _pa_rec(z, g, ["rp"], [0]))
    return _named(_rate(g, base), role=False).sort_values("타석", ascending=False), base * 27


def starter_inning(x, R, team, season, inning=5):
    """⑤ 선발의 그 회(기본 5회) — 선발마다 그 회 등판 · 타석 · 이닝 · 실점 · **회당 실점**(실점 ÷ 등판) · 리그 선발 같은 회 대비. 반환 (표, 리그 회당 실점).
    12-02 사용자 — 9이닝당이 아니라 '그 회에 오른 경기당 선발 책임 실점'. 실점 = 책임 투수가 선발인 그 회 득점(득점 표 — 선발이 남긴 주자가 구원 때 들어온 것도 선발 몫).
    등판 = 그 회에 선발이 타석을 하나라도 던졌거나 그 회 득점의 책임 투수인 경기 수. 이닝 = 선발이 그 회에 잡은 아웃 ÷ 3(아웃 없이 내려가면 0).
    예: 5회 무사 만루에서 아웃 없이 내려가고 구원이 만루 홈런 → 등판 1 · 이닝 0 · 실점 3. 리그 대비 실점 = 실점 − 등판 × 리그 회당 실점."""
    y = x[(x.season == season) & ~x.rel & (x.inn == inning)]
    ry = R[(R.season == season) & R.역할.eq("선발") & (R.inn == inning) & R.pit.notna()]
    def apps(yy, rr):
        k = set(zip(yy.game_id.astype(str), yy.pitcher_code.astype(float))) | set(zip(rr.game_id.astype(str), rr.pit.astype(float)))
        return pd.Series([p for _, p in k], dtype=float).value_counts()
    base = len(ry) / max(int(apps(y, ry).sum()), 1)                                                          # 리그 — 그 회에 오른 선발 등판당 책임 실점
    z, rz = y[y.field_team == team], ry[ry.field_team == team]
    g = _runs_outs(z, rz, _name_map(x, season), role=False)
    g.insert(1, "등판", apps(z, rz).reindex(g.index).fillna(0).astype(int).to_numpy())
    g.insert(2, "타석", _pa_rec(z, g, ["rp"], [0]))
    g.insert(3, "이닝", g.아웃 / 3)
    g["회당 실점"] = g.실점 / g.등판.where(g.등판 > 0)
    g["리그 대비 실점(+ 가 더 줌)"] = g.실점 - g.등판 * base
    return _named(g.drop(columns="아웃"), role=False).sort_values("실점", ascending=False), base


def _line(y):
    n = len(y)
    ab = int(y.ab.sum())
    return pd.Series({"타석": n, "피안타율": y.hit.sum() / ab if ab else np.nan, "삼진%": 100 * y.K.mean() if n else np.nan,
                      "볼넷%": 100 * y.BBx.mean() if n else np.nan, "삼진 − 볼넷 %": 100 * (y.K.mean() - y.BBx.mean()) if n else np.nan})


def platoon(x, team, season, rel=True, min_pa=MIN_PA_KB):
    """⑥ 좌우 — 그 팀 투수(구원 rel=True / 선발 False)마다 전체 · 좌타자 상대 · 우타자 상대 타석 · 피안타율 · 삼진% · 볼넷% · 삼진 − 볼넷 %.
    타자 손 = 타석표 `bhand`(스위치는 투수 반대 손). 투수 던지는 손은 `throws`. 피안타율 = 공식 안타 ÷ 공식 타수(희생플라이 · 희생번트 빠짐)."""
    y = x[(x.season == season) & (x.field_team == team) & (x.rel == rel)]
    rows = []
    for (code, name), z in y.groupby(["rp", "rp_name"]):          # 12-02 사용자 — 좌우 삼진 · 볼넷은 기록 투수
        if len(z) < min_pa:
            continue
        r = {"투수": name, "손": z.throws.mode().iloc[0] if len(z.throws.mode()) else ""}
        for k, v in _line(z).items():
            r[f"전체 {k}"] = v
        for h in ("L", "R"):
            for k, v in _line(z[z.bhand == h]).items():
                r[f"{HAND[h]} {k}"] = v
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        t["좌우 차(삼진 − 볼넷 %, 좌 − 우)"] = t["좌타자 삼진 − 볼넷 %"] - t["우타자 삼진 − 볼넷 %"]
        t = t.sort_values("전체 삼진 − 볼넷 %", ascending=False).reset_index(drop=True)
    return t


def league_kbb(x, season):
    """리그 그 시즌 — 역할 × 타자 손 삼진 − 볼넷 % · 피안타율(비교 기준)."""
    y = x[x.season == season]
    out = {}
    for rel, nm in ((False, "선발"), (True, "구원")):
        z = y[y.rel == rel]
        out[(nm, "전체")] = _line(z)
        for h in ("L", "R"):
            out[(nm, HAND[h])] = _line(z[z.bhand == h])
        for t in ("L", "R"):                       # 투수 손 × 타자 손 — 리그 전체의 같은 손 · 다른 손 차이(개인 좌우 차보다 이 차이가 해마다 안정)
            for h in ("L", "R"):
                out[(nm, f"{'좌투' if t == 'L' else '우투'} vs {HAND[h]}")] = _line(z[(z.throws == t) & (z.bhand == h)])
    return pd.DataFrame(out).T


# ============================================================ ⑥-2 삼진 − 볼넷 % 기준점(11-25 사용자 「리그평균 · 팀평균 · 아시아쿼터 평균처럼 적합한 기준」)
QUANTS = (("하위 25%", 0.25), ("중앙", 0.5), ("상위 25%", 0.75), ("상위 10%", 0.9))
MIN_PA_DIST = {"선발": 300, "구원": 100}     # 개인 분포에 넣는 그 시즌 그 역할 타석
MIN_PA_GROUP = 1000                          # 집단 기준점 — 그 집단 · 그 역할 타석이 이 수 미만이면 기준으로 안 씀(2026 외국인 구원은 229타석 · 몇 명뿐)


def _kbb(y):
    n = len(y)
    return pd.Series({"타석": n, "삼진%": 100 * y.K.mean() if n else np.nan, "볼넷%": 100 * y.BBx.mean() if n else np.nan,
                      "삼진 − 볼넷 %": 100 * (y.K.mean() - y.BBx.mean()) if n else np.nan})


def baselines(x, season):
    """그 시즌 삼진 − 볼넷 % 기준점 — 역할(선발 · 구원)마다 따로(두 역할의 기준이 4%p 안팎 다름).
    반환 dict: '리그'(역할 × 전체) · '팀'(10개 구단 × 역할 + 순위) · '집단'(국내 · 외국인 · 아시아쿼터 × 역할) · '투수 손'(좌투 · 우투 × 역할) ·
    '개인 분포'(역할마다 그 역할 MIN_PA_DIST 타석 이상 투수의 분위). 아시아쿼터는 2026 이 첫해."""
    y = x[x.season == season].copy()
    y["집단"] = [SP.pitcher_group(n, season) for n in (y.rp_name0 if "rp_name0" in y.columns else y.rp_name)]       # 12-02 — 삼진 − 볼넷 % 기준점은 기록 투수 몫 · 집단 판정은 원래 이름(동명이인 표시가 붙기 전)
    lg = pd.DataFrame({r: _kbb(y[y.역할 == r]) for r in ("선발", "구원")}).T
    lg.loc["전체"] = _kbb(y)
    tm = y.groupby(["field_team", "역할"]).apply(_kbb)["삼진 − 볼넷 %"].unstack()
    tm["전체"] = y.groupby("field_team").apply(_kbb)["삼진 − 볼넷 %"]
    for c in ("선발", "구원", "전체"):
        tm[f"{c} 순위"] = tm[c].rank(ascending=False, method="min").astype(int)
    gp = y.groupby(["집단", "역할"]).apply(_kbb)
    gp["기준으로 씀"] = np.where(gp.타석 >= MIN_PA_GROUP, "예", f"아니오({MIN_PA_GROUP}타석 미만)")
    hd = y.groupby([np.where(y.throws.eq("L"), "좌투", "우투"), "역할"]).apply(_kbb)
    hd.index.names = ["투수 손", "역할"]
    rows = []
    for r in ("선발", "구원"):
        p = y[y.역할 == r].groupby("rp").apply(_kbb)
        p = p[p.타석 >= MIN_PA_DIST[r]]["삼진 − 볼넷 %"]
        rows.append({"역할": r, "투수 수": len(p), "기준 타석": MIN_PA_DIST[r], **{k: p.quantile(q) for k, q in QUANTS}})
    return {"리그": lg, "팀": tm.sort_values("구원", ascending=False), "집단": gp, "투수 손": hd,
            "개인 분포": pd.DataFrame(rows).set_index("역할"), "_집단 이름": dict(zip(y.rp_name, y.집단))}


def place(v, dist_row):
    """개인 분포에서 그 값이 어디쯤인가 — '상위 10% 안' · '상위 25% 안' · '중앙 위' · '중앙 아래' · '하위 25%'."""
    if v != v:
        return ""
    if v >= dist_row["상위 10%"]:
        return "상위 10% 안"
    if v >= dist_row["상위 25%"]:
        return "상위 25% 안"
    if v >= dist_row["중앙"]:
        return "중앙 위"
    if v >= dist_row["하위 25%"]:
        return "중앙 아래"
    return "하위 25%"


# ============================================================ ⑦ 이어짐 시험
def _pairs(t, val, n_col, min_n):
    t = t[t[n_col] >= min_n].reset_index()
    t["next"] = (t.season.astype(int) + 1).astype(str)
    j = t.merge(t, left_on=["pit", "next"], right_on=["pit", "season"], suffixes=("", "_다음"))
    if len(j) < 5:
        return len(j), np.nan, np.nan
    r = float(np.corrcoef(j[val], j[val + "_다음"])[0, 1])
    return len(j), r, (1 - r * r) / np.sqrt(len(j) - 2)


def persistence(x, S, R):
    """같은 투수의 이어진 두 시즌 짝(10개 구단 · 가진 시즌 전부) — 올해 값과 다음 해 값의 상관(± 근사 표준오차 (1 − r²) ÷ √(n − 2)).
    0 에 가까우면 그해 결과일 뿐(운), 높으면 그 투수의 성질. 기용 추천을 무엇으로 할지 정하는 근거."""
    rows = []
    def add(nm, t, val, n_col, min_n, unit):
        n, r, se = _pairs(t, val, n_col, min_n)
        rows.append({"지표": nm, "최소 표본": f"{min_n}{unit}", "짝 수": n, "다음 해 상관": r, "± 표준오차": se})
    fm = S[S.rel & (S.on0 > 0)].groupby(["pit", "season"]).agg(n=("on0", "sum"), y=("그 이닝 실점", "sum"))
    fm["v"] = fm.y / fm.n
    add("불 끄기 — 물려받은 주자당 그 이닝 실점", fm, "v", "n", MIN_INH, " 주자")
    xs = x.rename(columns={"pitcher_code": "pit"})                                  # 실점 · 아웃 = 던진 투수
    xk = x.drop(columns=["pitcher_code"]).rename(columns={"rp": "pit"})            # 12-02 사용자 — 삼진 · 볼넷 = 기록 투수
    Rp = R[R.pit.notna()]
    def sit(m, mr, per_game=False):
        """m = 타석표 줄(타석 수 · 아웃 = 던진 투수) · mr = 득점 표 줄(실점 = 책임 투수, 12-02 사용자 — 16부 다른 표와 같은 기준).
        그 상황에 던진 타석이 하나도 없는 책임 투수의 실점은 여기서 빠지지만, 그런 투수는 타석 0 이라 최소 표본에 걸려 어차피 짝에 안 들어감(결과 같음 — 12-02 검토).
        per_game=True(회당) 이면 분모 = 그 상황에 오른 경기 수 — 타석이 없어도 그 상황 득점의 책임 투수인 경기는 넣음(분자와 같은 범위)."""
        g = xs[m].groupby(["pit", "season"]).agg(n=("r", "size"), o=("o", "sum"), ng=("game_id", "nunique"))
        y = Rp[mr.reindex(Rp.index)].groupby(["pit", "season"]).size()
        g["y"] = y.reindex(pd.MultiIndex.from_arrays([g.index.get_level_values(0).astype(float), g.index.get_level_values(1)])).fillna(0).to_numpy()
        if per_game:                    # 회당(그 회에 오른 경기당 — 12-02 사용자, 선발 5회). 등판 = `starter_inning` 과 같게: 그 회에 타석을 던진 경기 ∪ 그 회 득점의 책임 투수인 경기
            ka = xs.loc[m, ["pit", "season", "game_id"]]
            kb = Rp.loc[mr.reindex(Rp.index), ["pit", "season", "game_id"]]
            kk = pd.concat([ka.assign(pit=ka.pit.astype(float), game_id=ka.game_id.astype(str)), kb.assign(pit=kb.pit.astype(float), game_id=kb.game_id.astype(str))]).drop_duplicates()
            ng = kk.groupby(["pit", "season"]).size()
            g["ng"] = ng.reindex(pd.MultiIndex.from_arrays([g.index.get_level_values(0).astype(float), g.index.get_level_values(1)])).to_numpy()
        g["v"] = g.y / g.ng.clip(lower=1) if per_game else g.y * 27 / g.o.clip(lower=1)
        return g
    _close = sit(xs.rel & xs.inn.between(7, 9) & xs.lead.between(-1, 3), R.역할.eq("구원") & R.inn.between(7, 9) & R.lead.between(-1, 3))
    _st5 = sit(~xs.rel & (xs.inn == 5), R.역할.eq("선발") & (R.inn == 5), per_game=True)
    add("접전 7 ~ 9회 9이닝당 실점(구원)", _close, "v", "n", MIN_PA_SIT, " 타석")
    add("선발 5회 회당 실점(오른 경기당)", _st5, "v", "n", MIN_PA_SIT, " 타석")
    for rel, nm in ((True, "구원"), (False, "선발")):
        add(f"{nm} 전체 9이닝당 실점", sit(xs.rel == rel, R.역할.eq(nm)), "v", "n", MIN_PA_CORR, " 타석")
    for rel, nm in ((True, "구원"), (False, "선발")):
        for h in (None, "L", "R"):
            m = (xs.rel == rel) if h is None else ((xs.rel == rel) & (xs.bhand == h))
            g = xk[m].groupby(["pit", "season"]).agg(n=("r", "size"), k=("K", "sum"), b=("BBx", "sum"), ab=("ab", "sum"), hh=("hit", "sum"))
            g["v"] = (g.k - g.b) / g.n
            g["avg"] = g.hh / g.ab.where(g.ab > 0)
            mn = MIN_PA_CORR if h is None else MIN_PA_CORR // 2
            tag = "" if h is None else f" — {HAND[h]} 상대"
            add(f"{nm} 삼진 − 볼넷 %{tag}", g, "v", "n", mn, " 타석")
            if h is not None:
                add(f"{nm} 피안타율{tag}", g, "avg", "n", mn, " 타석")
        # 좌우 차 자체가 이어지나(그 투수만의 좌우 성질인지)
        g = xk[xk.rel == rel].groupby(["pit", "season", "bhand"]).agg(n=("r", "size"), k=("K", "sum"), b=("BBx", "sum")).unstack("bhand")
        g = g.dropna()
        d = pd.DataFrame({"n": g[("n", "L")].combine(g[("n", "R")], min), "v": (g[("k", "L")] - g[("b", "L")]) / g[("n", "L")]
                          - (g[("k", "R")] - g[("b", "R")]) / g[("n", "R")]})
        add(f"{nm} 좌우 차(삼진 − 볼넷 %, 좌 − 우)", d, "v", "n", MIN_PA_CORR // 2, " 타석(적은 쪽 손)")
    # 작년 삼진 − 볼넷 % 로 다음 해 상황 실점 맞히기
    for rel, nm, tgt_nm, tgt in ((True, "구원", "불 끄기 주자당 실점", fm),
                                 (True, "구원", "접전 7 ~ 9회 9이닝당 실점", _close),
                                 (False, "선발", "선발 5회 회당 실점", _st5)):
        kb = xk[xk.rel == rel].groupby(["pit", "season"]).agg(n=("r", "size"), k=("K", "sum"), b=("BBx", "sum"))
        kb = kb[kb.n >= MIN_PA_CORR]
        kb["kb"] = (kb.k - kb.b) / kb.n
        kb = kb.reset_index()
        kb["next"] = (kb.season.astype(int) + 1).astype(str)
        mn = MIN_INH if tgt is fm else MIN_PA_SIT
        tt = tgt[tgt.n >= mn].reset_index()
        j = kb.merge(tt, left_on=["pit", "next"], right_on=["pit", "season"])
        r = float(np.corrcoef(j.kb, j.v)[0, 1]) if len(j) >= 5 else np.nan
        rows.append({"지표": f"작년 {nm} 삼진 − 볼넷 % → 올해 {tgt_nm}", "최소 표본": "", "짝 수": len(j), "다음 해 상관": r,
                     "± 표준오차": (1 - r * r) / np.sqrt(len(j) - 2) if len(j) >= 5 else np.nan})
    return pd.DataFrame(rows)


# ============================================================ ⑧ 기용 추천
def usage_pick(x, S, R, team, season, lg, bl=None):
    """구원 상황마다 — 삼진 − 볼넷 % 로 줄 세움(이어지는 지표). 좌타자 · 우타자 차례는 그 손 상대 값(그 손 타석 MIN_PA_HAND 미만이면 '표본 적음').
    옆 칸에 그 상황 실제 실점(참고 — 다음 해로 안 이어짐)."""
    pl = platoon(x, team, season, rel=True)
    if not len(pl):
        return {}
    fm, _ = fireman(S, team, season)
    cl, _ = close_late(x, R, team, season)
    lg_all = lg.loc[("구원", "전체"), "삼진 − 볼넷 %"]
    out = {}
    def tab(col, n_col, extra=None, hand=None):
        t = pl[["투수", "손", n_col, col] + ([c for c in pl.columns if c.endswith("피안타율") and (hand is None or c.startswith(HAND[hand]))])].copy()
        if hand is not None:
            ok = t[n_col] >= MIN_PA_HAND
            t["순위"] = np.where(ok, t[col].rank(ascending=False, method="min"), np.nan)
            t.loc[~ok, "비고"] = "표본 적음"
            base = lg.loc[("구원", HAND[hand]), "삼진 − 볼넷 %"]
        else:
            t["순위"] = t[col].rank(ascending=False, method="min")
            base = lg_all
        t["리그 구원 대비(%p)"] = t[col] - base
        if extra is not None:
            t = t.merge(extra, left_on="투수", right_index=True, how="left")
        return t.sort_values(["순위", col], ascending=[True, False]).reset_index(drop=True)
    fm_ref = fm[["등판", "주자당 실점"]].rename(columns={"등판": "참고: 주자 있을 때 등판", "주자당 실점": "참고: 주자당 실점(안 이어짐)"})
    fm_ref.index = fm_ref.index.get_level_values(0) if isinstance(fm_ref.index, pd.MultiIndex) else fm_ref.index
    cl_ref = cl[["타석", "실점/9"]].rename(columns={"타석": "참고: 접전 타석", "실점/9": "참고: 접전 9이닝당 실점(안 이어짐)"})
    t0 = tab("전체 삼진 − 볼넷 %", "전체 타석", extra=fm_ref.join(cl_ref, how="outer"))
    if bl is not None:                     # 기준점 칸 — 팀 구원 · 같은 집단 구원 · 개인 분포 자리(11-25)
        gname, gp, dist = bl["_집단 이름"], bl["집단"], bl["개인 분포"].loc["구원"]
        t0.insert(t0.columns.get_loc("리그 구원 대비(%p)") + 1, f"{team} 구원 대비(%p)", t0["전체 삼진 − 볼넷 %"] - bl["팀"].loc[team, "구원"])
        t0.insert(t0.columns.get_loc("리그 구원 대비(%p)"), "집단", [gname.get(n, "") for n in t0.투수])
        t0.insert(t0.columns.get_loc(f"{team} 구원 대비(%p)") + 1, "같은 집단 구원 대비(%p)",
                  [v - gp.loc[(g, "구원"), "삼진 − 볼넷 %"] if (g, "구원") in gp.index and gp.loc[(g, "구원"), "타석"] >= MIN_PA_GROUP else np.nan
                   for v, g in zip(t0["전체 삼진 − 볼넷 %"], t0.집단)])
        t0.insert(t0.columns.get_loc("같은 집단 구원 대비(%p)") + 1, "리그 구원 안 자리", [place(v, dist) for v in t0["전체 삼진 − 볼넷 %"]])
    out["주자 있을 때 · 접전 7 ~ 9회 — 전체 삼진 − 볼넷 %"] = t0
    out["다음 타자가 좌타자일 때 — 좌타자 상대 삼진 − 볼넷 %"] = tab("좌타자 삼진 − 볼넷 %", "좌타자 타석", hand="L")
    out["다음 타자가 우타자일 때 — 우타자 상대 삼진 − 볼넷 %"] = tab("우타자 삼진 − 볼넷 %", "우타자 타석", hand="R")
    return out


def three_bunt(x, team):
    """쓰리번트 실패 건수 — 시즌 × 10개 구단 합 · 그 팀 투수 상대(상대 타자가 실패 — 기록상 그 팀 투수 삼진) · 그 팀 타자(기록상 그 팀 타자 삼진). 표시만(엔진 · 지표에는 지금처럼 삼진)."""
    y = x[x["쓰리번트실패"]]
    s = pd.DataFrame({"10개 구단": y.groupby("season").size(),
                      f"{team} 투수 상대(삼진이 {team} 투수에게 붙음)": y[y.field_team == team].groupby("season").size(),
                      f"{team} 타자(삼진이 {team} 타자에게 붙음)": y[y.bat_team == team].groupby("season").size()}).fillna(0).astype(int)
    who = y[(y.field_team == team) | (y.bat_team == team)][["season", "game_date", "bat_team", "batter_name", "field_team", "pitcher_name", "result_core"]]
    return s, who.sort_values(["season", "game_date"]).reset_index(drop=True)


def check_record(off, x):
    """공식 분류(타석표에 붙인 것)와 KBO 리뷰 투수 기록 — 팀 × 시즌 타수 · 피안타 · 삼진 합을 맞춰 봄. 차이가 있는 줄만 돌려줌."""
    a = off.groupby(["season", "team"])[["ab", "hit", "so"]].sum()
    b = x.groupby(["season", "field_team"]).agg(ab=("ab", "sum"), hit=("hit", "sum"), so=("K", "sum"))
    b.index.names = ["season", "team"]
    d = (b - a).rename(columns=lambda c: f"우리 − 공식 {c}")
    return d[(d != 0).any(axis=1)]


# ============================================================ ⑩ 감독 책임(12-03 사용자)
# 12-04 사용자 — 선발 감독 책임 = 아래 두 경우만(2022 ~ 26 · 다음 회 · 같은 회 실측(claude.ai)에서 자동 규칙의 근거가 없어 '크게 무너진 두 경우'만 셈).
#   선발 '지난 규칙'(문턱 값은 공개본에서 뺌) · '흔들린 회 다음 회'(옛 흔들림 임시 기준)는 뺌. 구원 '다음 이닝 넘김'은 그대로.
#   2027 부터는 경기를 보고 직접 판정 — 자동 두 경우는 '판정할 후보' 찾기에만 쓰고(판정표 `판정표/교체타이밍실수_후보.csv` 에 날짜순으로 쌓음 · 사용자 칸은 덮어쓰지 않음),
#   판정 칸이 '감독 실수' 인 줄의 그 회 그 투수 책임 실점만 감독 책임(`judge_table` · `manager_blame`).
A_INN = "공개본에서 뺌"                       # 흔들린 회 — 선발이 이 회들 가운데 한 회를 처음부터 끝까지 던짐
A_RUN_MAX = "공개본에서 뺌"                        # 그 회 그 선발 책임 실점 이 수 이하
A_REACH, A_BALL = "공개본에서 뺌", "공개본에서 뺌"            # 흔들림 = 그 회 출루(`_reach`) 이 수 이상 또는 그 회 그 선발 투구 중 볼 비율 이 값 이상
A_NEXT = "공개본에서 뺌"                           # 다음 회에도 올라와 그 회 그 선발 책임 실점 이 수 이상 → 그 회 그 선발 책임 실점 = 감독 책임
B_NTH, B_AFTER = "공개본에서 뺌", "공개본에서 뺌"                # 같은 회 출루 이 수째를 내준 뒤에도 다음 타자를 상대 + 그 뒤 그 반이닝 그 선발 책임 실점 이 수 이상 → 그 뒤 실점 = 감독 책임
STARTER_AUTO_LAST = 2026             # 이 시즌까지만 선발 자동 규칙(A · B)
RULE_REL, RULE_A, RULE_B = "구원 — 다음 이닝 넘김", "선발 — 흔들린 회 다음 회 무너짐", "선발 — 같은 회 출루 4명째 뒤 무너짐"
RULE_J = "선발 — 감독 실수(직접 판정)"   # 12-04 사용자 — 2027 이후 시즌: 판정표 '판정' 칸이 '감독 실수' 인 줄의 그 회 그 투수 책임 실점만
# 12-04 사용자 — 판정표(`판정표/교체타이밍실수_후보.csv`, UTF-8 BOM · 엑셀로 열어 판정). 열쇠 = 경기(game_id) · 투수 코드 · 회. 사용자가 적은 줄 · 판정은 덮어쓰지 않음.
JUDGE_COLS = ["시즌", "날짜", "경기", "팀", "투수(코드)", "회", "걸린 규칙", "앞 회", "그 회 내용", "감독 책임 후보 실점", "판정", "메모", "출처", "game_id"]
JUDGE_OK = ("", "감독 실수", "아님", "모름")
SRC_OLD, SRC_WAIT, SRC_USER = "자동(2022 ~ 26 — 판정 없이 두 경우로 셈)", "자동 후보(판정 대기)", "사용자 추가"
_CODE_RE = r"\((\d+)\)\s*$"
RULE_NOTE = ("선발 = 흔들린 회 다음 회 무너짐 · 같은 회 출루가 쌓인 뒤 무너짐(문턱 값은 공개본에서 뺌) — "
             f"{STARTER_AUTO_LAST} 까지 자동, 그 뒤 시즌은 직접 판정")
EV_KR = {"SO": "삼진", "1B": "안타", "2B": "2루타", "3B": "3루타", "HR": "홈런", "HBP": "몸에 맞는 볼", "GIDP": "병살타", "ROE": "실책 출루", "SH": "희생번트",
         "SF": "희생플라이", "CI": "타격방해", "TP": "삼중살"}
CAND_COLS = ["season", "game_id", "날짜", "field_team", "bat_team", "pit", "이름", "걸린 규칙", "회", "흔들린 회", "흔들린 회 출루", "흔들린 회 실점", "흔들린 회 볼 비율",
             "흔들린 회 내용", "그 회 실점", "그 회 아웃", "그 회 내용", "감독 책임 실점", "걸린 까닭", "내려간 때", "두 경우 겹침", "셈"]
BLAME_COLS = ["season", "game_id", "날짜", "inn", "home_bat", "field_team", "bat_team", "runner", "pit", "이름", "역할", "던진", "걸린 규칙", "자책 판정", "근거"]


def _reach(x):
    """선발 규칙의 출루(12-03 사용자) = 안타 · 볼넷(고의4구는 2-0 · 3-0 · 3-1 만 — 타석표 `oc` 가 볼넷) · 몸에 맞는 볼 · 실책이 아닌 야수선택
    (옛 야수선택 기준 `_3_analysis_class.fc_names` — 글이 '야수선택으로 출루': 앞 주자를 노렸는데 모두 삶). 실책 출루 · 낫아웃 · 타격방해 · 땅볼 출루(앞 주자 아웃)는 안 셈."""
    txt = x.result_core.fillna("").astype(str) if "result_core" in x.columns else pd.Series("", index=x.index)
    return (x.hit | (x.evt.eq("BB") & ~x.oc.eq("IBB")) | x.evt.eq("HBP") | (x.evt.eq("FC") & txt.str.contains("야수선택으로 출루"))).to_numpy()


def _run_pos(x, R):
    """득점 표 줄마다 그 반이닝 안의 타석 자리 — 타석표 득점(`r`)을 앞에서부터 세어 k 번째 득점이 난 타석(pa_no). 타석표 득점보다 많으면 inf(반이닝 끝)."""
    cum = {}
    for k, g in x.sort_values("pa_no").groupby(["game_id", "inn", "is_home_bat"], sort=False):
        c = g.r.to_numpy().cumsum()
        cum[(str(k[0]), int(k[1]), bool(k[2]))] = (c, g.pa_no.to_numpy())
    out = np.full(len(R), np.inf)
    for i, (g_, inn, hb, n) in enumerate(zip(R.game_id.astype(str), R.inn.astype(int), R.home_bat.astype(bool), R.n.astype(int))):
        v = cum.get((g_, inn, hb))
        if v is not None:
            j = int(np.searchsorted(v[0], n, side="right"))
            if j < len(v[1]):
                out[i] = v[1][j]
    return out


def _half_missing(x, R):
    """득점 표 줄마다 그 반이닝(경기 · 회 · 초말)이 타석표에 아예 없는가(12-04 사용자 — `_run_pos` 의 inf 를 둘로 나눔).
    True = 반이닝이 타석표에 없어 자리를 못 붙임(알림), False 인데 inf = 타석표 득점보다 많음(끝나지 않은 마지막 타석 도중 득점)."""
    have = set(zip(x.game_id.astype(str), x.inn.astype(int), x.is_home_bat.astype(bool)))
    return np.array([(g_, i_, h_) not in have for g_, i_, h_ in zip(R.game_id.astype(str), R.inn.astype(int), R.home_bat.astype(bool))], dtype=bool)


def _half_list(R, mask):
    """득점 표에서 mask 줄을 반이닝마다 묶은 목록 — ['경기 회초/말 N점', …](12-04 사용자 — 자리 못 붙인 득점 (가) · (나) 목록, 다 남김 · 찍을 때 10개까지)."""
    Rm = R[np.asarray(mask, dtype=bool)]
    return [f"{g_} {int(i_)}회{'말' if h_ else '초'} {int(k_)}점" for (g_, i_, h_), k_ in
            Rm.groupby([Rm.game_id.astype(str), Rm.inn.astype(int), Rm.home_bat.astype(bool)]).size().items()]


def _ev(a):
    """타석 결과 한 낱말(교체 타이밍 후보 표의 회 내용)."""
    if a.evt == "BB":
        return "고의4구" if a.oc == "IBB" else "볼넷"
    if a.evt == "OUT":
        return "땅볼 아웃" if a.oc == "GO" else "뜬공 아웃"
    if a.evt == "FC":
        return "야수선택(모두 세이프)" if a.o == 0 else "땅볼(앞 주자 아웃)"
    if a.evt == "SO" and a.o == 0:
        return "낫아웃 출루"
    return EV_KR.get(a.evt, str(a.evt))


def _inn_text(z, rr_inn, pos_of):
    """그 회 그 선발의 타석들 → '안타 → 볼넷(1점) → …' (괄호 = 그 타석에 든 그 선발 책임 득점, 타석 사이 · 내려간 뒤 득점은 끝에)."""
    by_pa = {}
    for i_ in rr_inn:
        by_pa[pos_of[i_]] = by_pa.get(pos_of[i_], 0) + 1
    parts, seen = [], 0
    for a in z.itertuples():
        n = by_pa.get(a.pa_no, 0)
        seen += n
        parts.append(_ev(a) + (f"({n}점)" if n else ""))
    rest = len(rr_inn) - seen
    return " → ".join(parts) + (f" → 그 밖 {rest}점(타석 사이 · 내려간 뒤 남긴 주자)" if rest else "")


def judge_table(path):
    """판정표 읽기(12-04 사용자) — 없으면 빈 표. 칸이 다르거나 · 판정 칸에 정한 값(감독 실수 / 아님 / 모름 / 빈칸) 밖 · 같은 열쇠(경기 · 투수 코드 · 회) 둘 이상 ·
    투수 코드 · 회를 숫자로 못 읽는 줄이 있으면 몇째 줄인지 알리고 멈춤(사용자 손 판정이 조용히 빠지지 않게)."""
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=JUDGE_COLS + ["_pit", "_inn"])
    try:
        t = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)      # 메모의 'NA' 같은 글자를 빈칸으로 바꾸지 않음
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"판정표 {path} 를 못 읽음({type(e).__name__}) — 엑셀로 열어 두었으면 닫고, 엑셀에서 저장할 때는 'CSV UTF-8' 로 저장해 주세요") from e
    miss = [c for c in JUDGE_COLS if c not in t.columns]
    if miss:
        raise ValueError(f"판정표 {path} 에 칸 {miss} 이 없음(12-04 꼴: {JUDGE_COLS})")
    for c in ("판정", "game_id", "시즌", "회", "투수(코드)"):
        t[c] = t[c].str.strip()
    t.loc[t.시즌.eq(""), "시즌"] = t.game_id.str[-4:]                 # 사용자 추가 줄의 시즌 빈칸 — game_id 끝 네 자리(시즌)로
    odd = sorted(set(t.판정) - set(JUDGE_OK))
    if odd:
        raise ValueError(f"판정표 '판정' 칸에 감독 실수 · 아님 · 모름 · 빈칸 말고 다른 값: {odd}")
    pit = t["투수(코드)"].str.extract(_CODE_RE)[0]
    inn = t.회.str.replace("회", "", regex=False).str.strip()
    bad = pit.isna() | ~inn.str.isdigit() | (t.game_id == "") | ~t.시즌.str.fullmatch(r"\d{4}") | (t.시즌 != t.game_id.str[-4:])
    if bad.any():
        raise ValueError(f"판정표 {list(t.index[bad][:5] + 2)}째 줄 — 투수(코드)는 '이름(코드)' 꼴 · 회는 숫자 · game_id 는 빈칸이 아니고 · 시즌은 game_id 끝 네 자리와 같아야 함 — {path}")
    t["_pit"], t["_inn"] = pit.astype(float), inn.astype(int)
    k = ["game_id", "_pit", "_inn"]
    if t.duplicated(k).any():
        raise ValueError(f"판정표에 같은 열쇠(경기 · 투수 코드 · 회)가 둘 이상: {t[t.duplicated(k, keep=False)][['game_id', '투수(코드)', '회']].values.tolist()[:5]}")
    return t


def judge_stamp(path):
    """판정표 가운데 감독 책임 계산에 쓰는 줄(2027 이후 · '감독 실수')만의 지문 — 저장 열쇠용(후보 줄을 덧붙이거나 아님 · 모름을 적은 것으로는 안 바뀜)."""
    t = judge_table(path)
    t = t[(pd.to_numeric(t.시즌, errors="coerce") > STARTER_AUTO_LAST) & t.판정.eq("감독 실수")]      # 12-05 묶음 3 리뷰 — `manager_blame` 의 줄 고르기와 같은 식      # 감독 책임 계산에 쓰는 줄만(아님 · 모름 · 2026 까지 줄의 판정은 계산과 무관)
    return hashlib.md5(repr(sorted(zip(t.game_id, t._pit, t._inn))).encode()).hexdigest()[:12]


def judge_rows(c):
    """후보 표(`_starter_blame` 의 후보) → 판정표 꼴 줄."""
    rows = []
    for r in c.to_dict("records"):
        a_txt = ""
        if r["흔들린 회"] != "":
            br = f" · 볼 비율 {float(r['흔들린 회 볼 비율']):.0%}" if r["흔들린 회 볼 비율"] != "" else ""
            a_txt = f"{r['흔들린 회']}회 · 출루 {r['흔들린 회 출루']} · {r['흔들린 회 실점']}실점{br} | {r['흔들린 회 내용']}"
        rows.append({"시즌": str(r["season"]), "날짜": r["날짜"], "경기": f"{r['field_team']} 수비 · {r['bat_team']} 공격", "팀": r["field_team"],
                     "투수(코드)": f"{r['이름']}({int(r['pit'])})", "회": str(int(r["회"])), "걸린 규칙": str(r["걸린 규칙"]).replace("선발 — ", ""), "앞 회": a_txt,
                     "그 회 내용": f"{r['그 회 아웃']}아웃 · {r['그 회 실점']}실점 | {r['그 회 내용']}", "감독 책임 후보 실점": str(r["감독 책임 실점"]),
                     "판정": "", "메모": "", "출처": SRC_OLD if r["셈"] == "자동" else SRC_WAIT, "game_id": str(r["game_id"])})
    return pd.DataFrame(rows, columns=JUDGE_COLS)


def update_judge_table(path, cand):
    """판정표에 2027 이후 시즌 후보 줄을 날짜순으로 덧붙임(12-04 사용자) — 이미 있는 열쇠(경기 · 투수 코드 · 회)의 줄과 사용자가 적은 칸은 그대로 둠.
    반환 (덧붙인 줄 수, 판정 안 한 2027 이후 줄 표, 쓰기 실패 글 또는 None). 쓰기 = 임시 파일 → 바꿔치기(엑셀로 열어 둔 채면 실패 — 호출한 쪽이 크게 알림, 다음 실행 때 다시)."""
    old = judge_table(path)
    new = judge_rows(cand[cand.셈.eq("판정 대기")]) if len(cand) else pd.DataFrame(columns=JUDGE_COLS)
    extra = [c for c in old.columns if c not in JUDGE_COLS and c not in ("_pit", "_inn")]      # 사용자가 엑셀에서 더한 칸은 그대로 둠
    have = set(zip(old.game_id, old._pit, old._inn))
    keyn = list(zip(new.game_id, new["투수(코드)"].str.extract(_CODE_RE)[0].astype(float), new.회.astype(int)))
    add = new[[k not in have for k in keyn]]
    out = pd.concat([old[JUDGE_COLS + extra], add], ignore_index=True).fillna("")
    out = out.assign(_o=pd.to_numeric(out.회, errors="coerce")).sort_values(["game_id", "_o"], kind="stable").drop(columns="_o")      # game_id 앞 여덟 자리 = 날짜(엑셀이 날짜 꼴을 바꿔도 순서 그대로)
    err = None
    if len(add):
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            out.to_csv(tmp, index=False, encoding="utf-8-sig")
            os.replace(tmp, path)
        except OSError as e:
            err = f"{type(e).__name__}: {e} — 아래 판정 대기 가운데 {len(add)}건은 아직 파일에 없음"
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
    late = out[pd.to_numeric(out.시즌, errors="coerce") > STARTER_AUTO_LAST]
    return (len(add) if err is None else 0), late[late.판정.eq("")], err


def _starter_blame(x, R, pos):
    """선발 두 경우(12-04 사용자) — ({득점 표 색인: 규칙} 두 개(흔들린 회 다음 회 · 같은 회), 걸린 횟수 둘, 후보 표(한 줄 = 선발 × 걸린 회 — 두 경우가 같은 회면 한 줄)).
    흔들린 회 다음 회 무너짐: 선발이 A_INN 범위 회 가운데 한 회를 처음부터 끝까지 던지고(그 반이닝 첫 · 마지막 타석이 그 선발) 그 회 책임 실점 A_RUN_MAX 이하인데 흔들림(출루 A_REACH+ 또는
      그 회 투구 중 볼 비율 A_BALL+), 다음 회 첫 타자에게도 던졌고 그 회 그 선발 책임 실점 A_NEXT+ → 그 회 그 선발 책임 실점.
    같은 회 출루 B_NTH명째 뒤 무너짐: 어느 회든 선발이 그 회 출루 B_NTH명째를 내준 뒤 다음 타자도 상대했고, 그 출루 타석 뒤 그 반이닝에 그 선발 책임 실점이 B_AFTER+ → 그 실점.
    출루 = `_reach`. 책임 실점 = 득점 표(규칙 9.16⒢). 시즌이 `STARTER_AUTO_LAST` 뒤면 감독 책임에는 안 넣고 '판정할 후보'로만 남김(후보 표 '셈' = 판정 대기 — 12-04 사용자)."""
    a_rule, b_rule, n_a, n_b, cand = {}, {}, 0, 0, {}
    need = [c for c in PITCH_COLS if c not in x.columns]
    if need:                                              # 옛 공식 타석 분류(공 수 칸 없음) — 볼 비율 흔들림을 조용히 빼지 않게 멈춤
        raise ValueError(f"감독 책임: 타석표에 공 수 칸 {need} 이 없음 — 공식 타석 분류(`record_table`)를 다시 만들어야 함")
    xs = x.assign(_re=_reach(x))
    hk = ["game_id", "inn", "is_home_bat"]
    srt = x.sort_values("pa_no")
    first = srt.drop_duplicates(hk).set_index(hk).pitcher_code
    last = srt.drop_duplicates(hk, keep="last").set_index(hk).pitcher_code
    nxt = srt.groupby(hk).pitcher_code.shift(-1)
    xs = xs.assign(_nx=nxt.reindex(xs.index))
    Rs = R[R.역할.eq("선발") & R.pit.notna()]
    rk = {k: g for k, g in Rs.groupby([Rs.game_id.astype(str), Rs.pit.astype(float)])}
    pos_all = dict(zip(R.index, pos))

    def add(gid, pc, y, inn, rule, idx, extra):
        k = (gid, pc, inn)
        c = cand.get(k)
        if c is None:
            zj = y[y.inn == inn]
            rr = rk.get((gid, pc), R.iloc[0:0])
            ij = list(rr.index[(rr.inn.astype(int) == inn).to_numpy()])
            last_ = y.iloc[-1]
            c = {"season": str(y.season.iloc[0]), "game_id": gid, "날짜": f"{gid[:4]}-{gid[4:6]}-{gid[6:8]}", "field_team": y.field_team.iloc[0],
                 "bat_team": y.bat_team.iloc[0], "pit": pc, "이름": y.pitcher_name.iloc[-1], "회": inn, "흔들린 회": "", "흔들린 회 출루": "", "흔들린 회 실점": "",
                 "흔들린 회 볼 비율": "", "흔들린 회 내용": "", "그 회 실점": len(ij), "그 회 아웃": int(zj.o.sum()), "그 회 내용": _inn_text(zj, ij, pos_all),
                 "내려간 때": (f"{int(last_.inn)}회를 끝까지 던짐(다음 회 교체 또는 경기 끝)" if last_._nx != last_._nx
                               else f"{int(last_.inn)}회 {int(y[y.inn == last_.inn].o.sum())}아웃 뒤 강판"),
                 "_rules": [], "_why": [], "_idx": set()}
            cand[k] = c
        c["_rules"].append(rule); c["_why"].append(extra.pop("걸린 까닭")); c["_idx"] |= set(idx)
        c["셈"] = "자동" if int(c["season"]) <= STARTER_AUTO_LAST else "판정 대기"
        c.update(extra)

    for (gid, pc), y in xs[~xs.rel].sort_values("pa_no").groupby([xs.game_id.astype(str), xs.pitcher_code.astype(float)], sort=False):
        auto = int(y.season.iloc[0]) <= STARTER_AUTO_LAST          # 12-04 사용자 — 2027 이후는 후보만 찾음(감독 책임은 판정표 '감독 실수' 줄로)
        rr = rk.get((gid, pc), R.iloc[0:0])
        hb = bool(y.is_home_bat.iloc[0])
        g0 = y.game_id.iloc[0]
        inns = sorted(set(y.inn.astype(int)))
        rin = rr.inn.astype(int).to_numpy()
        runs_in = pd.Series(rin).value_counts().to_dict()
        # 흔들린 회 다음 회 무너짐
        for i in [i for i in inns if A_INN[0] <= i <= A_INN[1] and (i + 1) in inns]:
            if first.get((g0, i, hb)) != pc or last.get((g0, i, hb)) != pc:
                continue                                  # 그 회를 처음부터 끝까지 던지지 않음
            if runs_in.get(i, 0) > A_RUN_MAX or first.get((g0, i + 1, hb)) != pc or runs_in.get(i + 1, 0) < A_NEXT:
                continue
            z = y[y.inn == i]
            n_re, n_p, n_bl = int(z._re.sum()), int(z.n_pitch.sum()), int(z.n_ball.sum())
            br = n_bl / n_p if n_p else float("nan")
            if not (n_re >= A_REACH or (n_p and br >= A_BALL)):
                continue
            ij = rr.index[rin == i + 1]
            if auto:
                for i_ in ij:
                    a_rule[i_] = RULE_A
                n_a += 1
            ii = rr.index[rin == i]
            why = " · ".join(w for w, c_ in ((f"출루 {n_re}", n_re >= A_REACH), (f"볼 비율 {br:.0%}", bool(n_p) and br >= A_BALL)) if c_)
            add(gid, pc, y, i + 1, RULE_A, ij, {"흔들린 회": i, "흔들린 회 출루": n_re, "흔들린 회 실점": int(runs_in.get(i, 0)), "흔들린 회 볼 비율": round(br, 3) if n_p else "",
                                               "흔들린 회 내용": _inn_text(z, ii, pos_all), "걸린 까닭": f"{i}회 흔들림({why}) → {i + 1}회 {len(ij)}점"})
        # 같은 회 출루 4명째 뒤 무너짐
        for j in inns:
            z = y[y.inn == j]
            hit = z[(z._re.cumsum() == B_NTH) & z._re]
            if not len(hit):
                continue
            h = hit.iloc[0]
            if h._nx != h.pitcher_code:                   # 4명째 뒤 바로 바꿨거나 이닝이 끝남
                continue
            m = (rin == j) & (pos[rr.index.to_numpy()] > h.pa_no)
            if int(m.sum()) < B_AFTER:
                continue
            ij = rr.index[m]
            if auto:
                for i_ in ij:
                    b_rule[i_] = RULE_B
                n_b += 1
            add(gid, pc, y, j, RULE_B, ij, {"걸린 까닭": f"{j}회 출루 {B_NTH}명째 뒤에도 던짐 → 그 뒤 {len(ij)}점"})
    rows = []
    for c in cand.values():
        c["걸린 규칙"] = " + ".join(c.pop("_rules"))
        c["걸린 까닭"] = " / ".join(c.pop("_why"))
        c["감독 책임 실점"] = len(c.pop("_idx"))
        c["두 경우 겹침"] = "예" if " + " in c["걸린 규칙"] else ""
        rows.append(c)
    C = pd.DataFrame(rows, columns=CAND_COLS) if rows else pd.DataFrame(columns=CAND_COLS)
    return a_rule, b_rule, n_a, n_b, C[CAND_COLS].sort_values(["season", "game_id", "회"]).reset_index(drop=True)


def _rosters(raw_dir, games, home_away):
    """그 경기 1군 투수 명단 {(경기, 팀): set(코드)} — 원문(`raw/`)의 innings 블록 Entry · Lineup 의 투수(야수로도 적힌 선수 뺌). home_away = {경기: (원정 팀, 홈 팀)}."""
    out, bad = {}, []
    for gid in games:
        try:
            with gzip.open(os.path.join(raw_dir, f"{gid}.json.gz"), "rt", encoding="utf-8") as fh:
                inns = (json.load(fh).get("innings") or {})
        except (OSError, ValueError) as e:
            bad.append(f"{gid}({type(e).__name__})")      # 못 읽은 경기 — 키를 안 만들어 `_closer` 가 '명단 못 읽음'(나올 수 있었음 · 감독 책임 쪽)으로 봄, 목록은 정보에
            continue
        if not inns:
            bad.append(f"{gid}(innings 없음)")
            continue
        for side, team in (("away", home_away[gid][0]), ("home", home_away[gid][1])):
            pit, bat = set(), set()
            for blk in inns.values():
                if not isinstance(blk, dict):
                    continue
                for kind in ("Entry", "Lineup"):
                    v = blk.get(f"{side}{kind}") or {}
                    pit |= {float(q["pcode"]) for q in v.get("pitcher") or [] if q.get("pcode")}
                    bat |= {float(q["pcode"]) for q in v.get("batter") or [] if q.get("pcode") and not (q.get("pos") in ("투수", 1, "1") or q.get("posName") == "투수")}
            out[(gid, team)] = pit - bat
    out["_못 읽음"] = bad
    return out


def _relief_blame(x, R, S, E, raw_dir):
    """구원 규칙 — 앞 이닝 3아웃째를 잡고 다음 이닝에도 올라 아웃 없이 내려간 구원이 남긴 주자의 실점. 마무리 · 연장 예외는 `_closer` · 남은 구원 수로.
    반환 ({득점 표 색인: 규칙}, 등판 표(판정 · 근거 포함))."""
    xx = x.sort_values("pa_no")
    hk = ["game_id", "inn", "is_home_bat"]
    last = xx.groupby(hk).pitcher_code.last()
    ent = E.assign(game_id=E.game_id.astype(str)).sort_values("seq")
    ent1 = ent.drop_duplicates(["game_id", "inn", "home_bat"])                      # 그 반이닝 첫 교체 줄
    e1 = {(g, int(i), bool(h)): (float(p), int(o), int(n)) for g, i, h, p, o, n in zip(ent1.game_id, ent1.inn, ent1.home_bat, ent1.pit, ent1.out, ent1.on)}
    faced = set(zip(xx.game_id.astype(str), xx.inn.astype(int), xx.is_home_bat.astype(bool), xx.pitcher_code.astype(float)))
    faced |= set(zip(R.game_id.astype(str), R.inn.astype(int), R.home_bat.astype(bool), R.던진.astype(float)))
    rel = S[S.rel]
    entry = {(str(g), float(p)): int(i) for g, p, i in zip(rel.game_id, rel.pit, rel.inn)}
    team_of = {(str(g), float(p)): t for g, p, t in zip(rel.game_id, rel.pit, rel.team)}
    rows = []
    for (gid, inn, hb), pc in last.items():
        gid, pc = str(gid), float(pc)
        if (gid, pc) not in entry:
            continue
        nx = e1.get((gid, int(inn) + 1, bool(hb)))
        if nx is None or nx[0] == pc or nx[1] != 0 or not ((gid, int(inn) + 1, bool(hb), pc) in faced or nx[2] > 0):
            continue                                                               # 다음 이닝에 안 올랐거나 · 아웃을 잡았거나 · 끝까지 던짐
        rows.append({"game_id": gid, "inn": int(inn) + 1, "home_bat": bool(hb), "pit": pc, "team": team_of[(gid, pc)], "올라온 회": entry[(gid, pc)], "남긴 주자": nx[2]})
    Z = pd.DataFrame(rows, columns=["game_id", "inn", "home_bat", "pit", "team", "올라온 회", "남긴 주자"])
    if not len(Z):
        return {}, Z
    Z["season"] = Z.game_id.str[-4:]
    Z["갈래"] = np.select([Z["올라온 회"] >= 10, Z["올라온 회"] == 9, (Z["올라온 회"] == 8) & (Z.inn == 9)], ["연장에 올라옴", "9회에 올라옴", "8회에 올라와 막고 9회 등판"], "그 밖")
    Rl = R[R.pit.notna() & R.던진.notna() & (R.pit != R.던진)]
    left = Rl.groupby([Rl.game_id.astype(str), Rl.inn.astype(int), Rl.home_bat.astype(bool), Rl.pit.astype(float)]).groups
    Z["실점"] = [len(left.get((g, i, h, p), [])) for g, i, h, p in zip(Z.game_id, Z.inn, Z.home_bat, Z.pit)]
    need = Z[Z.갈래 != "그 밖"]
    J = _closer(x, S, E, need, raw_dir) if len(need) else pd.DataFrame(columns=["판정", "근거", "기존 마무리"])
    Z = Z.join(J)
    Z.attrs["명단 못 읽은 경기"] = J.attrs.get("명단 못 읽은 경기", [])
    Z["판정"] = Z["판정"].fillna("감독 책임")
    Z["근거"] = Z["근거"].fillna("마무리 · 연장 예외 아님")
    out = {}
    for r in Z[Z.판정.eq("감독 책임")].itertuples():
        for i_ in left.get((r.game_id, r.inn, r.home_bat, r.pit), []):
            out[i_] = RULE_REL
    return out, Z


def _closer(x, S, E, Z, raw_dir):
    """마무리 · 연장 예외(12-03 사용자) — Z 줄마다 (판정 · 근거 · 기존 마무리).
    마무리(9회에 올라옴 / 8회에 올라와 막고 9회 등판) = 본인이 기존 마무리이거나 기존 마무리가 없거나 쉬는 날이면 '본인 몫', 아니면 '감독 책임'.
      기존 마무리 = 그 경기 전까지 그 시즌 팀 세이브 1위(동률이면 모두). 팀 세이브 0 이면 그 시즌 그 경기 전까지 9회 등판이 가장 많은 투수, 그것도 없으면 지난 시즌 그 팀 9회 등판 1위.
      쉬는 날 = 그날 1군 명단에 없음 / 전날 · 전전날 이틀 다 던짐 / 그날 이미 던짐(이 경기에서 먼저 · 더블헤더 앞 경기). 지고 있던 9회도 같은 규칙.
    연장(10회 이후에 올라옴) = 그날 1군 투수 가운데 아직 안 나온 구원(선발 요원 뺌 — 그 시즌 그 날 전까지 등판의 절반 이상이 선발, 시즌 첫 등판 전이면 지난 시즌)이 0명이면 '본인 몫'."""
    a = x.sort_values("pa_no")[["game_id", "season", "field_team", "pitcher_code", "pa_no", "inn", "rel"]].assign(game_id=x.game_id.astype(str), pit=x.pitcher_code.astype(float))
    A = a.groupby(["game_id", "pit"]).agg(season=("season", "first"), team=("field_team", "first"), 순서=("pa_no", "min"), 선발=("rel", lambda v: not v.iloc[0])).reset_index()
    e = E.assign(game_id=E.game_id.astype(str), pit=E.pit.astype(float))
    have = set(zip(A.game_id, A.pit))
    add = e[[(g, p) not in have for g, p in zip(e.game_id, e.pit)]]
    A = pd.concat([A, pd.DataFrame({"game_id": add.game_id, "pit": add.pit, "season": add.season.astype(str), "team": add.team, "순서": add.inn * 1000.0 + 999, "선발": False})], ignore_index=True)
    A["d"] = pd.to_datetime(A.game_id.str[:8])
    A["dh"] = A.game_id.str[12].astype(int)
    dates = A.groupby("pit").d.agg(set).to_dict()
    order = {(g, p): o for g, p, o in zip(A.game_id, A.pit, A.순서)}
    day_games = A.drop_duplicates(["team", "game_id"]).groupby(["team", "d"]).game_id.agg(list).to_dict()
    g9 = set(zip(a[a.rel & (a.inn == 9)].game_id, a[a.rel & (a.inn == 9)].pit)) | set(zip(e[e.inn == 9].game_id, e[e.inn == 9].pit))
    A["9회"] = [(g, p) in g9 for g, p in zip(A.game_id, A.pit)]
    sv = [(g, float(p)) for g, dd in KBO_DEC.items() for p, v in dd.items() if v == "세"]
    A["세"] = pd.Series(list(zip(A.game_id, A.pit))).isin(set(sv)).to_numpy()
    info = A.drop_duplicates("game_id").set_index("game_id")[["d", "dh"]]
    one = pd.Timedelta(days=1)
    home_away = {str(g): (a_, h_) for g, a_, h_ in zip(x.game_id, x.away_team, x.home_team)}
    ros = _rosters(raw_dir, sorted(set(Z.game_id)), home_away) if raw_dir else {"_못 읽음": ["원문 폴더를 안 받음"]}
    bad_ros = ros.pop("_못 읽음", [])

    def before(team, season, d, dh):
        y = A[(A.team == team) & (A.season == season)]
        return y[(y.d < d) | ((y.d == d) & (y.dh < dh))]

    def leaders(team, season, d, dh):
        b = before(team, season, d, dh)
        c = b[b.세].groupby("pit").size()
        if len(c):
            return sorted(c[c == c.max()].index), f"팀 세이브 1위({int(c.max())}세)"
        c = b[b["9회"]].groupby("pit").size()
        if len(c):
            return sorted(c[c == c.max()].index), f"팀 세이브 0 — 그 시즌 9회 등판 1위({int(c.max())}번)"
        p = A[(A.team == team) & (A.season == str(int(season) - 1)) & A["9회"]].groupby("pit").size()
        if len(p):
            return sorted(p[p == p.max()].index), f"팀 세이브 0 · 그 시즌 9회 등판 없음 — 지난 시즌 9회 등판 1위({int(p.max())}번)"
        return [], "기존 마무리 없음"

    def status(c, gid, team, p):
        d, dh = info.loc[gid, "d"], info.loc[gid, "dh"]
        if (gid, team) not in ros:                       # 명단을 못 읽은 경기 — '명단 없음(쉬는 날)' 으로 뒤집지 않고 나올 수 있었다고 봄(감독 책임 쪽 — 정보에 목록)
            return "나올 수 있었음(명단 못 읽음)"
        if c not in ros[(gid, team)]:
            return "명단 없음"
        if (gid, c) in order:
            return "이미 던짐(이 경기에서 먼저)" if order[(gid, c)] < order[(gid, p)] else "나올 수 있었음(이 경기 뒤에 나옴)"
        if any((g, c) in order for g in day_games.get((team, d), []) if g != gid and info.loc[g, "dh"] < dh):
            return "이미 던짐(더블헤더 앞 경기)"
        ds = dates.get(c, set())
        if (d - one in ds) and (d - 2 * one in ds):
            return "전날 · 전전날 이틀 다 던짐"
        return "나올 수 있었음"
    nm = dict(zip(x.pitcher_code.astype(float), x.pitcher_name))
    rows = {}
    for i, r in Z.iterrows():
        gid, team, p, season = r.game_id, r.team, float(r.pit), str(r.season)
        d, dh = info.loc[gid, "d"], info.loc[gid, "dh"]
        if r.갈래 == "연장에 올라옴":
            used = {c for (g, c), o in order.items() if g == gid and o <= order.get((gid, p), 0)}
            rest = sorted(ros.get((gid, team), set()) - used)
            reliever = []
            for c in rest:
                h = A[(A.pit == c) & (A.d < d)]
                s_ = h[h.season == season]
                s_ = s_ if len(s_) else h[h.season == str(int(season) - 1)]
                if not (len(s_) and s_.선발.mean() >= 0.5):
                    reliever.append(c)
            j = "본인 몫" if ((gid, team) in ros and not reliever) else "감독 책임"
            rows[i] = {"판정": j, "근거": f"남은 구원 {len(reliever)}명" + (f"({' · '.join(nm.get(c, str(int(c))) for c in reliever[:6])})" if reliever else "") + ("" if (gid, team) in ros else " — 명단을 못 읽어 감독 책임으로 둠"), "기존 마무리": ""}
            continue
        L, how = leaders(team, season, d, dh)
        lab = " · ".join(nm.get(c, str(int(c))) for c in L)
        if p in L:
            rows[i] = {"판정": "본인 몫", "근거": f"본인이 기존 마무리({how})", "기존 마무리": lab}
            continue
        st = {c: status(c, gid, team, p) for c in L}
        if not L or all(not v.startswith("나올 수") for v in st.values()):
            rows[i] = {"판정": "본인 몫", "근거": "기존 마무리 없음" if not L else f"기존 마무리 쉬는 날({' · '.join(st.values())})", "기존 마무리": lab}
        else:
            rows[i] = {"판정": "감독 책임", "근거": f"기존 마무리가 나올 수 있었음({how} · {' · '.join(st.values())})", "기존 마무리": lab}
    J = pd.DataFrame.from_dict(rows, orient="index")
    J.attrs["명단 못 읽은 경기"] = bad_ros
    return J


def _er_judge(path):
    """자책 판정표(`판정표/자책판정_감독책임.csv`) → {(경기, 회, 말 공격인가, 득점 주자, 투수 코드): (자책 · 비자책 · 모름, 근거)}. 사용자 '판정' 칸이 차 있으면 그것, 아니면 자동 판정."""
    if not path or not os.path.exists(path):
        print(f"  ⚠️ 알림 — 자책 판정표가 없음({path}) — 감독 책임 득점의 자책 여부는 '실점 = 자책' 경기 밖은 모두 범위로 셈")
        return {}
    t = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    odd = sorted(set(t.판정.str.strip()) - {"", "자책", "비자책", "모름"})
    if odd:                                              # 사용자 판정 칸 오타가 조용히 '모름' 이 되지 않게
        raise ValueError(f"자책 판정표 '판정' 칸에 자책 · 비자책 · 모름 · 빈칸 말고 다른 값: {odd}")
    k = ["game_id", "회", "초말", "득점주자", "투수코드"]
    if t.duplicated(k).any():
        raise ValueError(f"자책 판정표에 같은 득점(경기 · 회 · 초말 · 득점 주자 · 투수)이 둘 이상: {t[t.duplicated(k, keep=False)][k].values.tolist()[:5]}")
    out = {}
    for n_row, r in enumerate(t.itertuples(index=False), start=2):
        v = r.판정.strip() or r.자동판정.strip()
        try:
            key = (r.game_id, int(r.회), r.초말 == "말", r.득점주자, float(r.투수코드))
        except ValueError:                               # 손으로 고친 줄의 회 · 투수코드가 비었거나 글자 — 몇째 줄인지 알리고 멈춤
            raise ValueError(f"자책 판정표 {n_row}째 줄의 회({r.회!r}) · 투수코드({r.투수코드!r})를 숫자로 못 읽음 — {path}")
        out[key] = (v if v in ("자책", "비자책") else "모름", "사용자 판정" if r.판정.strip() else f"자동 판정({r.근거[:40]})")
    return out


def manager_blame(x, R, S, E, off, raw_dir=None, er_file=None, er_auto=None, judge_file=None):
    """⑩ 감독 책임(12-03 사용자) — 득점 표(R)의 득점 하나 = 감독 책임 한 번까지.
    정의
      구원(다음 이닝 넘김): 앞 이닝 3아웃째를 잡은 구원이 다음 이닝에도 올라 아웃 0 으로 내려갔으면, 그가 남긴 주자의 실점(책임은 그 구원 · 그때 던진 투수는 다른 투수) = 감독 책임.
          예외(본인 몫) — 마무리: 9회에 올라옴 / 8회에 올라와 막고 9회 등판 중 기존 마무리가 없거나 쉬는 날(또는 본인이 기존 마무리) · 연장(10회 이후에 올라옴): 그날 남은 구원 0명(`_closer`).
      선발(12-04 사용자 — 두 경우만 · 2022 ~ 26, `_starter_blame`): 흔들린 회 다음 회 무너짐 · 같은 회 출루가 쌓인 뒤 무너짐.
      2027 이후 선발: 두 경우는 후보 찾기에만 쓰고, 판정표(`judge_file`) '판정' 칸이 '감독 실수' 인 줄(자동 후보 · 사용자 추가)의 그 회 그 투수 책임 실점만 감독 책임.
      조합: 한 득점이 여러 규칙에 걸려도 한 번만 셈('걸린 규칙' 칸에 모두 적음).
    기회 = 그 시즌 그 투수의 책임 실점(득점 표). 계산 = 자책은 공식 리뷰 투수 줄(실점 = 자책이면 모두 자책 · 아니면 자책 판정표 → 규칙 9.16 자동 판정
      `er_auto`(`_4_er_judge.verdicts` — {(경기, 회, 말 공격인가, n): (판정, 근거)}, 12-03 넷째 답) · 그래도 모르면 범위).
    읽는 법 = 감독 책임 뺀 평균자책점++ 는 평균자책에서 감독 책임 자책만 뺀 값 — 투수 본인 몫만 남긴 평균자책(낮을수록 좋음). 범위(최소 ~ 최대)는 자책 여부를 못 가린 득점 때문.
    반환 dict(득점 · 등판(구원) · 규칙별 · 정보)."""
    R = R.reset_index(drop=True)
    pos = _run_pos(x, R)
    miss = _half_missing(x, R)      # 12-04 사용자 — 자리 못 붙인 득점(inf) 가운데 반이닝이 타석표에 아예 없는 것(알림)
    ra, rb, n_a, n_b, cand = _starter_blame(x, R, pos)
    rel, Z = _relief_blame(x, R, S, E, raw_dir)
    # 12-04 사용자 — 2027 이후 시즌: 판정표 '감독 실수' 줄의 그 회 그 투수 책임 실점만 감독 책임(자동 후보 · 사용자 추가 줄 모두)
    JT = judge_table(judge_file)
    js = pd.to_numeric(JT.시즌, errors="coerce")
    jl = JT[(js > STARTER_AUTO_LAST) & JT.판정.eq("감독 실수")]
    rj, j_none, j_old = {}, [], int(((js <= STARTER_AUTO_LAST) & JT.판정.ne("")).sum())
    if len(jl):
        Rr = R[R.pit.notna()]
        rkey = Rr.groupby([Rr.game_id.astype(str), Rr.pit.astype(float), Rr.inn.astype(int)]).groups
        for g_, p_, i_ in zip(jl.game_id.astype(str), jl._pit, jl._inn):
            ix = rkey.get((g_, float(p_), int(i_)), [])
            if not len(ix):
                j_none.append(f"{g_} {int(p_)} {int(i_)}회")      # '감독 실수' 라 적었는데 그 회 그 투수 책임 실점이 득점 표에 없음 — 알림
            for k_ in ix:
                rj[k_] = RULE_J
    idx = sorted(set(ra) | set(rb) | set(rel) | set(rj))
    B = R.loc[idx].copy()
    B["걸린 규칙"] = [" + ".join(r for r in (rel.get(i), ra.get(i), rb.get(i), rj.get(i)) if r) for i in idx]
    B["날짜"] = B.game_id.astype(str).str[:8]
    J = _er_judge(er_file)
    auto = er_auto or {}
    ofg = off[off.pit.notna()].groupby([off.game_id.astype(str), off.pit.astype(float)])[["run", "er"]].sum()
    verdict, why, used_j, n_auto = [], [], set(), 0
    for r in B.itertuples():
        k = (str(r.game_id), float(r.pit))
        if k in ofg.index and int(ofg.loc[k, "run"]) == int(ofg.loc[k, "er"]):
            verdict.append("자책"); why.append("그 경기 실점 = 자책")
            continue
        kk = (str(r.game_id), int(r.inn), bool(r.home_bat), str(r.runner), float(r.pit))
        v = J.get(kk)
        if v and v[0] in ("자책", "비자책"):
            used_j.add(kk)
        else:                                            # 12-03 넷째 답 — 판정표에 없거나 판정표도 '모름' 이면 규칙 9.16 자동 판정(공식 수 맞춤까지)
            if v:
                used_j.add(kk)
            a_ = auto.get((str(r.game_id), int(r.inn), bool(r.home_bat), int(r.n)))
            if a_:
                v = a_
                n_auto += 1
        verdict.append(v[0] if v else "모름"); why.append(v[1] if v else ("공식 줄 없음" if k not in ofg.index else "판정표 · 자동 판정 모두 못 가림 — 범위"))
    B["자책 판정"], B["근거"] = verdict, why
    B = B[[c for c in BLAME_COLS if c in B.columns]].reset_index(drop=True)
    rule = pd.DataFrame({"구원": B["걸린 규칙"].str.contains(RULE_REL, regex=False), "A": B["걸린 규칙"].str.contains(RULE_A, regex=False),
                         "B": B["걸린 규칙"].str.contains(RULE_B, regex=False), "J": B["걸린 규칙"].str.contains(RULE_J, regex=False), "season": B.season})
    by = rule.groupby("season").agg(구원=("구원", "sum"), A=("A", "sum"), B=("B", "sum"), J=("J", "sum"))
    by["선발 두 경우 겹침"] = (rule.A & rule.B).groupby(rule.season).sum()
    by["합(득점 하나 한 번)"] = rule.groupby("season").size()
    by = by.rename(columns={"구원": RULE_REL, "A": RULE_A, "B": RULE_B, "J": RULE_J}).fillna(0).astype(int)
    # 12-04 사용자 — 팀별 횟수(시즌 × 팀): 걸린 회 수(두 경우가 같은 회면 한 번) · 구원 넘긴 이닝(감독 책임 등판) · 감독 책임 득점
    cnt = cand[cand.셈.eq("자동")]
    cnt = cnt.assign(A=cnt["걸린 규칙"].str.contains(RULE_A, regex=False), B=cnt["걸린 규칙"].str.contains(RULE_B, regex=False))
    TC = cnt.groupby(["season", "field_team"]).agg(**{"흔들린 회 다음 회": ("A", "sum"), "같은 회 출루 4명째 뒤": ("B", "sum"), "선발 합(겹침 한 번)": ("A", "size")})
    if len(Z):
        zr = Z[Z.판정.eq("감독 책임")]
        TC = TC.join(zr.groupby(["season", "team"]).size().rename("구원 넘긴 이닝").rename_axis(["season", "field_team"]), how="outer")
    else:                                                  # 구원 대상 등판이 하나도 없으면(빈 표 — season · 판정 칸 없음) 0 칸만
        TC["구원 넘긴 이닝"] = 0
    # 12-05 사용자 답 4(58부) — 2027 이후 선발 감독 책임(판정표 '감독 실수' 직접 판정)도 걸린 회 수로 따로 칸(자동 두 경우 칸 · 합에는 안 섞음)
    bj = B[B["걸린 규칙"].str.contains(RULE_J, regex=False)].drop_duplicates(["game_id", "pit", "inn"])
    TC = TC.join(bj.groupby([bj.season.astype(str), "field_team"]).size().rename("감독 실수(직접 판정)").rename_axis(["season", "field_team"]), how="outer")
    TC = TC.join(B.groupby([B.season.astype(str), "field_team"]).size().rename("감독 책임 득점"), how="outer").fillna(0).astype(int)
    _st = x[["season", "field_team"]].dropna().astype(str).drop_duplicates()      # 12-05 묶음 3 리뷰 — 한 시즌 내내 0 인 팀도 줄(0)로(빠진 줄과 0 을 헷갈리지 않게)
    TC = TC.reindex(pd.MultiIndex.from_frame(_st.sort_values(["season", "field_team"]), names=["season", "field_team"]).union(TC.index), fill_value=0)
    # 12-04 사용자 — 투수별 표는 선수 코드로 묶고 이름은 가장 최근 이름(개명 선수 합치기 규칙 11-09 — 타석표의 가장 늦은 경기 이름)
    xl = x[x.pitcher_code.notna()].sort_values(["game_id", "pa_no"])
    latest = xl.groupby(xl.pitcher_code.astype(float)).pitcher_name.last()
    PC = (cnt.groupby("pit").agg(**{"흔들린 회 다음 회": ("A", "sum"), "같은 회 출루 4명째 뒤": ("B", "sum"), "합(겹침 한 번)": ("A", "size"), "감독 책임 실점": ("감독 책임 실점", "sum"),
                                  "팀": ("field_team", lambda s: " · ".join(dict.fromkeys(s)))})
          .reset_index())
    if len(bj):      # 12-05 사용자 답 4 — 직접 판정 '감독 실수' 칸(그 줄만 있는 투수도 들어감). 회 수 = 걸린 (경기 · 회), 실점 = 그 회 그 투수 책임 실점(2027 이후라 자동 줄과 안 겹침)
        bjr = B[B["걸린 규칙"].str.contains(RULE_J, regex=False)]
        PJ = (bjr.assign(_gi=bjr.game_id.astype(str) + "|" + bjr.inn.astype(str), pit=bjr.pit.astype(float))
              .groupby("pit").agg(**{"감독 실수(직접 판정)": ("_gi", "nunique"), "_실점": ("_gi", "size"), "_팀": ("field_team", lambda s: " · ".join(dict.fromkeys(s)))}).reset_index())
        PC = PC.assign(pit=PC.pit.astype(float)).merge(PJ, on="pit", how="outer")
        PC["감독 책임 실점"] = PC["감독 책임 실점"].fillna(0) + PC["_실점"].fillna(0)
        PC["팀"] = PC["팀"].fillna(PC["_팀"])
        PC = PC.drop(columns=["_실점", "_팀"])
    else:
        PC["감독 실수(직접 판정)"] = 0
    for c_ in ("흔들린 회 다음 회", "같은 회 출루 4명째 뒤", "합(겹침 한 번)", "감독 실수(직접 판정)", "감독 책임 실점"):
        PC[c_] = PC[c_].fillna(0).astype(int)
    PC = PC.sort_values(["합(겹침 한 번)", "감독 실수(직접 판정)", "감독 책임 실점"], ascending=False).reset_index(drop=True)
    PC.insert(1, "이름", PC.pit.astype(float).map(latest))
    fill = (x.assign(_f=pd.to_numeric(x.n_pitch, errors="coerce").fillna(0) > 0).groupby("season")._f.mean() * 100).round(2).to_dict()      # 12-04 사용자 — 공 수 채움 비율(%)
    _z0 = (pd.to_numeric(x.n_pitch, errors="coerce").fillna(0) == 0) & ~x.result_core.fillna("").astype(str).str.contains("자동 고의4구")
    zero = {str(k): int(v) for k, v in _z0.groupby(x.season).sum().items()}      # 공 줄이 없는데 자동 고의4구도 아닌 타석(있으면 볼 비율에서 빠짐 — 알림)
    info = {"선발 흔들린 회 다음 회 무너짐(걸린 회)": n_a, "선발 같은 회 출루 4명째 뒤 무너짐(걸린 회)": n_b, "선발 규칙": RULE_NOTE,
            "공 수 채움 비율(%, 시즌별 — 공 줄이 있는 타석)": fill, "공 줄 없는 타석(자동 고의4구 빼고, 시즌별)": zero,
            f"{STARTER_AUTO_LAST + 1} 이후 판정 대기 후보(이번 계산)": int(cand.셈.eq("판정 대기").sum()) if len(cand) else 0,
            "직접 판정 '감독 실수' 줄(감독 책임으로 셈)": int(len(jl)), "그 득점": len(rj),
            "'감독 실수' 인데 그 회 그 투수 책임 실점이 없는 줄": j_none, f"{STARTER_AUTO_LAST} 까지 줄에 적힌 판정(자동 시즌이라 안 씀)": j_old,
            "구원 대상 등판(다음 이닝 아웃 0 으로 내려감)": int(len(Z)), "그중 마무리 · 연장 예외로 본인 몫": int((Z.판정 == "본인 몫").sum()) if len(Z) else 0,
            "자책 판정 — 판정표 줄": len(J), "그중 이번 감독 책임 득점에 쓰인 줄": len(used_j),
            "판정표에 있는데 이번에 안 쓰인 줄(열쇠 — 주자 이름 · 투수가 안 맞으면 여기에)": [f"{g} {i}회{'말' if h else '초'} {r_}" for (g, i, h, r_, p_) in sorted(set(J) - used_j)][:10], "규칙 9.16 자동 판정으로 가린 득점": n_auto,
            "자책 모름(범위) 득점": int((B["자책 판정"] == "모름").sum()),
            "명단 못 읽은 경기(마무리 · 연장 판정 — 감독 책임 쪽으로 둠)": Z.attrs.get("명단 못 읽은 경기", []) if len(Z) else [],
            "책임 투수를 못 가린 득점(선발 · 구원 규칙에 안 들어감)": int(R.pit.isna().sum()),
            # 12-04 사용자 — 예전 '득점 자리를 못 붙인 득점' 하나를 둘로 나눔: (가) 반이닝은 타석표에 있는데 타석표 득점보다 많은 득점 = 끝나지 않은 마지막 타석 도중 득점
            # (2022 ~ 26 16점 — 이중도루 실패 홈인 10 · 끝내기 폭투 6) · (나) 반이닝이 타석표에 아예 없는 득점(0 이 아니면 4번이 알림 — 경기 · 회 · 점수). 둘 다 반이닝 끝으로 봄.
            # (가)의 타석을 '타석 아님 · 득점만 있는 줄'로 타석표에 넣는 일은 1번 노트북 검사 때 고칠 목록(인수인계 1-0절 '1번부터 다시 점검할 때 할 것')
            "끝나지 않은 마지막 타석 도중 득점(이중도루 실패 홈인 · 끝내기 폭투 — 반이닝 끝으로 봄)": int((np.isinf(pos) & ~miss).sum()),
            "끝나지 않은 마지막 타석 도중 득점 목록(경기 · 회 · 점수)": _half_list(R, np.isinf(pos) & ~miss),      # 12-04 사용자 ㉰ — (가)도 목록(다른 원인이 끼면 보이게)
            "반이닝이 타석표에 아예 없는 득점(반이닝 끝으로 봄)": int(miss.sum()),
            "반이닝이 타석표에 없는 득점 목록(경기 · 회 · 점수)": _half_list(R, miss),
            "공식 세이브 기록이 없는 경기(마무리 판정)": int(len(set(Z.game_id) - set(KBO_DEC))) if len(Z) else 0}
    keys = [(str(g), int(i), bool(h), int(n)) for g, i, h, n in zip(R.loc[idx].game_id, R.loc[idx].inn, R.loc[idx].home_bat, R.loc[idx].n)]
    return {"득점": B, "등판(구원)": Z, "규칙별": by, "정보": info, "득점 열쇠": keys, "교체 타이밍 후보": cand, "팀별 횟수": TC, "투수별 횟수": PC}


def era_pp(off, B, team, season):
    """감독 책임 뺀 평균자책점++ — 그 팀 그 시즌 투수마다(공식 리뷰 이닝 · 실점 · 자책) + 감독 책임 실점 · 그중 자책(최소 ~ 최대) · 평균자책 · ++(최소 ~ 최대).
    자책 범위: 투수 × 경기마다 판정한 득점은 그대로, '모름' 득점 u 개는 [max(0, u − 남은 비자책), min(u, 자책 − 판정 자책)]."""
    o = off[(off.season.astype(str) == str(season)) & (off.team == team) & off.pit.notna()]
    g = o.groupby([o.game_id.astype(str), o.pit.astype(float)]).agg(run=("run", "sum"), er=("er", "sum"))
    b = B[(B.season.astype(str) == str(season)) & (B.field_team == team)]
    lo, hi = {}, {}
    for (gid, p), y in b.groupby([b.game_id.astype(str), b.pit.astype(float)]):
        ke, kn = int((y["자책 판정"] == "자책").sum()), int((y["자책 판정"] == "비자책").sum())
        u = len(y) - ke - kn
        if (gid, p) in g.index:
            run, er = int(g.loc[(gid, p), "run"]), int(g.loc[(gid, p), "er"])
            a_, b_ = ke + max(0, u - max(0, (run - er) - kn)), ke + max(0, min(u, er - ke))
        else:                                            # 공식 줄이 없는 경기 · 투수 — 모르는 득점은 0 ~ 전부(자책으로 굳히지 않음)
            a_, b_ = ke, ke + u
        lo[p], hi[p] = lo.get(p, 0) + a_, hi.get(p, 0) + b_
    t = o.groupby(o.pit.astype(float)).agg(투수=("name", "last"), 아웃=("outs", "sum"), 실점=("run", "sum"), 자책=("er", "sum"))
    cnt = b.groupby(b.pit.astype(float)).size()
    miss = sorted(set(cnt.index) - set(t.index))
    if miss:                                             # 감독 책임 득점이 있는데 공식 투수 줄이 없는 투수 — 표에서 조용히 빠지지 않게 알림
        print(f"  ⚠️ 알림 — 평균자책점++: 감독 책임 득점이 있는데 공식 리뷰 투수 줄이 없는 투수 {len(miss)}명(표에 없음): {[int(c) for c in miss][:10]}")
    t["감독 책임 실점"] = cnt.reindex(t.index).fillna(0).astype(int)
    for nm_, key in (("구원 넘긴 이닝", RULE_REL), ("선발 흔들린 회 다음 회", RULE_A), ("선발 같은 회 출루 4명째 뒤", RULE_B), ("선발 감독 실수(직접 판정)", RULE_J)):
        t[nm_] = b[b["걸린 규칙"].str.contains(key, regex=False)].groupby(b.pit.astype(float)).size().reindex(t.index).fillna(0).astype(int)
    t["그중 자책 최소"] = pd.Series(lo).reindex(t.index).fillna(0).astype(int)
    t["그중 자책 최대"] = pd.Series(hi).reindex(t.index).fillna(0).astype(int)
    ip = t.아웃.where(t.아웃 > 0)
    t["이닝"] = t.아웃 // 3 + (t.아웃 % 3) / 10
    t["평균자책"] = t.자책 * 27 / ip
    t["감독 책임 뺀 평균자책점++(최소)"] = (t.자책 - t["그중 자책 최대"]) * 27 / ip
    t["감독 책임 뺀 평균자책점++(최대)"] = (t.자책 - t["그중 자책 최소"]) * 27 / ip
    t["차(평균자책 − ++ 최대)"] = t.평균자책 - t["감독 책임 뺀 평균자책점++(최대)"]
    cols = ["투수", "이닝", "실점", "자책", "평균자책", "감독 책임 실점", "구원 넘긴 이닝", "선발 흔들린 회 다음 회", "선발 같은 회 출루 4명째 뒤", "선발 감독 실수(직접 판정)", "그중 자책 최소", "그중 자책 최대",
            "감독 책임 뺀 평균자책점++(최소)", "감독 책임 뺀 평균자책점++(최대)", "차(평균자책 − ++ 최대)"]
    return t[cols].sort_values("이닝", ascending=False).reset_index(drop=True)


def build(pa, page_dir, seasons, team, rec, runs, births=None, raw_dir=None, er_file=None, er_pa=None, judge_file=None):
    """16부 전체 — 노트북은 이 결과를 저장해 두고 표만 보여 줌. 반환 dict. runs = `run_table` 결과(득점 표 — 노트북이 따로 저장해 둠, 처음 한 번 약 4분).
    births = {코드: 생년}(동명이인 투수 표시 — 없으면 손 · 입단 연도로만).
    er_pa = {시즌: `_4_er_judge.pa_records`}(12-03 넷째 답 — 자책 판정 · 투수가 맞은 비자책 표. 노트북이 따로 저장해 둠, 처음 한 번 약 5분). 안 주면 ⑪ 없이 · ⑩ 자책은 판정표까지만."""
    season = seasons[-1]
    if judge_file is None and any(int(s_) > STARTER_AUTO_LAST for s_ in seasons):      # 12-04 검토 — 2027 이후 선발 감독 책임이 조용히 0 이 되지 않게
        raise ValueError(f"{STARTER_AUTO_LAST} 뒤 시즌이 있는데 판정표(judge_file)를 안 넘김 — 선발 감독 책임은 판정표 '감독 실수' 줄로만 셈")
    _LOST.clear()
    if "등판" not in runs:               # 12-03 — 옛 꼴 득점 표(등판 줄 없음)를 받으면 불 끄기가 조용히 타석표 방식으로 돌아감 → 멈춤
        raise ValueError("득점 표에 '등판'(원문 등판 줄)이 없음 — `run_table` 을 다시 돌린 득점 표를 넘길 것")
    off, bad = official_lines(page_dir, pa, seasons)
    off, nm_info = then_names(off, runs["공식"])          # 12-02 사용자 — 투수 줄 이름 = 그때 이름
    R = runs["표"]
    x = prep(pa, seasons, rec, R)
    lab, dup_split, dup_bad = dup_labels(x, births)       # 12-02 사용자 — 같은 시즌 · 같은 팀 동명이인 투수는 코드로 가르고 이름 뒤에 표시
    x = label_names(x, lab)
    off["name"] = [lab.get((s, int(p)), n) if p == p else n for s, p, n in zip(off.season, off.pit.astype(float), off.name)]
    nm_info = dict(nm_info, **{"동명이인 가른 곳": dup_split, "동명이인 못 가른 곳": dup_bad})
    S = stints(x, R, runs["등판"])             # 12-03 사용자 — 구원 등판 · 물려받은 주자는 원문 교체 줄에서(득점 표가 원문을 읽을 때 같이 셈)
    lg = league_kbb(x, season)
    bl = baselines(x, season)
    res = {"기준점": bl, "season": season, "team": team, "읽지 못한 페이지": bad, "공식 줄 이름": nm_info, "공식 경기 수": off.groupby("season").file.nunique().to_dict(),
           "역할표": role_table(off), "리그 역할": league_role(off), "투수 줄": pitcher_lines(off, team, season),
           "회": inning_table(R, team, season), "리그 좌우": lg, "기록 대조": check_record(off, x),
           "득점 표 정보": dict(runs["정보"], **{"리드가 달라진 타석": x[x.lead != x.lead0].groupby("season").size().to_dict()}), "득점 표 맞춤": runs["맞춤"]}
    res["회 투수"] = {}
    for nm, inns in (("1 ~ 3회", range(1, 4)), ("4 ~ 6회", range(4, 7)), ("7 ~ 9회", range(7, 10)), ("연장", range(10, 20))):
        res["회 투수"][nm] = inning_pitchers(x, R, team, season, list(inns))
    res["불 끄기"] = fireman(S, team, season)
    res["접전"] = close_late(x, R, team, season)
    res["선발 5회"] = starter_inning(x, R, team, season, 5)
    res["좌우 구원"] = platoon(x, team, season, rel=True)
    res["좌우 선발"] = platoon(x, team, season, rel=False)
    res["이어짐"] = persistence(x, S, R)
    res["기용"] = usage_pick(x, S, R, team, season, lg, bl)
    res["쓰리번트"] = three_bunt(x, team)
    auto, ER = None, None
    if er_pa is not None:                                 # 12-03 넷째 답 — 규칙 9.16 반이닝 다시 짜기(약 1분 30초) → 공식 수 맞춤 → 득점 플레이
        J, st = ERJ.judge_all(R, x, er_pa)
        J, A = ERJ.official_fill(J, off)
        ER = ERJ.play_kind(J)
        auto = ERJ.verdicts(ER)
        res["자책 판정 정보"] = dict(ERJ.summary(ER, A), **st)
    res["감독 책임"] = manager_blame(x, R, S, runs["등판"], off, raw_dir, er_file, auto, judge_file)          # 12-03 사용자 ⑩ · 12-04 판정표(2027 이후 '감독 실수')
    res["평균자책점++"] = era_pp(off, res["감독 책임"]["득점"], team, season)
    if ER is not None:                                    # 12-03 넷째 답 ⑪ — 투수가 맞은 비자책(전체 + 감독 책임 칸)
        res["비자책 표"] = ERJ.unearned_table(ER, A, res["감독 책임"]["득점 열쇠"])
        res["비자책 득점"] = ER
    res["불 끄기 알림"] = dict(fire_lost(x, R, S), **{"등판 줄": runs["정보"].get("등판 줄"), "등판 맞춤": S.attrs.get("등판 맞춤")})          # 12-02 사용자 — 불 끄기에 못 들어간 득점 · 던진 투수가 빈 득점(알림만)
    res["빠진 기록 투수 타석"] = int(sum(_LOST))          # 12-02 사용자 — 회 투수 · 접전 · 선발 5회 표에서 던진 투수 줄이 없어 빠진 기록 투수 타석(표 여럿의 합)
    if res["빠진 기록 투수 타석"]:
        print(f"  알림 — 16부 투수별 표(회 투수 · 접전 · 선발 5회): 그 상황에 던진 투수 줄이 없어 타석 수에 못 넣은 기록 투수 타석 {res['빠진 기록 투수 타석']}(표 여럿의 합)")
    return res


# ============================================================ 12-05 사용자 답 4 — 2번 58부 · 4번 16부가 같은 재료 · 같은 저장(감독 책임 한 곳)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE_FILE = os.path.join(_ROOT, "판정표", "교체타이밍실수_후보.csv")
ER_FILE = os.path.join(_ROOT, "판정표", "자책판정_감독책임.csv")


def judge_file_stamp():
    """`judge_stamp(JUDGE_FILE)` — 인자 없는 꼴(`_4_csv_stamp` 대응표 '판정표' 칸이 인자 없이 부름). 2027 이후 '감독 실수' 줄만의 지문."""
    return judge_stamp(JUDGE_FILE)


def blame_run(pa3, src, src_fp, seasons, team, out_dir, raw_dir):
    """4번 16부 코드 셀 19 의 재료 만들기 · 16부 계산(12-04 판 줄 15 ~ 46)을 그대로 옮긴 것 — 2번 58부와 4번 16부가 같은 함수 · 같은 저장 파일 · 같은 열쇠.
    pa3 = 3번 '타석표'(`SS.pa_table`), src = 통합 CSV 이름(`kbo_all_regular.csv`), src_fp = 그 내용 md5(`AUTO.file_hash`).
    저장 폴더 = `결과/_자동_12_goal_100wins/실점줄이기`(4번 폴더 — 먼저 돈 쪽이 만들고 나중 쪽은 읽음).
    반환 dict(RAR · REC · RUNS · ER_PA · 각 '저장한 결과' 여부 · PAGE_DIR · FOLDER_RA · ER_FILE · JUDGE_FILE)."""
    seasons = [str(s) for s in seasons]
    span = f"{min(seasons)}_{max(seasons)}"      # 12-05 묶음 3 리뷰 — 시즌 범위가 다른 2번(SEASONS_ALL) · 4번(SEASONS)이 같은 저장 파일을 서로 덮어 번갈아 다시 계산하지 않게 이름에 범위
    PAGE_DIR = os.path.join(_ROOT, "공식페이지", "전경기")
    FOLDER_RA = os.path.join(out_dir, "_자동_12_goal_100wins", "실점줄이기")
    # 공식 타석 분류(규칙 9.02) — 처음 한 번 약 1분
    _rec_src = [os.path.join(_ROOT, _d, _f) for _d, _f in (("_3_타격", "_3_kbo_offense.py"), ("_1_수집", "_1_outcomes.py"), ("_1_수집", "_1_rule915.py"))]
    _rec_k = SS.key(*[open(_p, "rb").read() for _p in _rec_src], src_fp, AUTO.calc_hash(record_table))
    REC, _rh = SS.cached(FOLDER_RA, "공식타석분류", _rec_k, lambda: record_table(SS.load(src)))
    _pfp = pages_fp(PAGE_DIR)
    # 득점 표 — 처음 한 번 약 4분
    _run_games = sorted(set(pa3[pa3.season.astype(str).isin(seasons)].game_id.astype(str)))
    _run_k = SS.key(AUTO.calc_hash(run_table, official_lines), SS.code_hash(), src_fp, AUTO.season_stamp(seasons, kinds=(), games=_run_games), _pfp, tuple(seasons))
    RUNS, _run_hit = SS.cached(FOLDER_RA, f"득점표_{span}", _run_k, lambda: run_table(pa3, raw_dir, official_lines(PAGE_DIR, pa3, seasons)[0], seasons))
    _rk = SS.key(open(__file__, "rb").read(), open(os.path.join(_ROOT, "_1_수집", "_1_official.py"), "rb").read(), open(SP.__file__, "rb").read(), _rec_k,
                 src_fp, _pfp, tuple(seasons), team, _run_k)
    _bp = set(pa3.pitcher_code.dropna().astype(int)) | set(pa3[SS.PIT_KEY].dropna().astype(int))
    _births = {_c: int(_b[:4]) for _c, (_b, _) in BIRTH.load(os.path.join(out_dir, BIRTH.FILE)).items() if _b[:4].isdigit() and _c in _bp}
    _rk = SS.key(_rk, tuple(sorted(_births.items())))
    _rk = SS.key(_rk, open(ER_FILE, "rb").read() if os.path.exists(ER_FILE) else b"", open(os.path.join(_ROOT, "_2_투구", "_2_kbo_decisions.py"), "rb").read())
    _rk = SS.key(_rk, judge_stamp(JUDGE_FILE))
    # 자책 판정 타석 기록 — 처음 한 번 약 5분
    _er_k = SS.key(AUTO.calc_hash(ERJ.load_pa), open(ERJ.EA.__file__, "rb").read(), tuple(ERJ.PA_COLS), AUTO.season_stamp(seasons, kinds=("regular",), raw=False), tuple(seasons))
    ER_PA, _er_hit = SS.cached(FOLDER_RA, f"자책판정_타석기록_{span}", _er_k, lambda: ERJ.load_pa(_ROOT, seasons))
    _rk = SS.key(_rk, _er_k, open(ERJ.__file__, "rb").read(), open(ERJ.EA.__file__, "rb").read())
    RAR, _hit = SS.cached(FOLDER_RA, f"실점줄이기_{team}_{span}", _rk, lambda: build(pa3, PAGE_DIR, seasons, team, REC, RUNS, _births, raw_dir=raw_dir, er_file=ER_FILE, er_pa=ER_PA, judge_file=JUDGE_FILE))
    return {"RAR": RAR, "hit": _hit, "REC": REC, "rec_hit": _rh, "RUNS": RUNS, "run_hit": _run_hit, "ER_PA": ER_PA, "er_hit": _er_hit,
            "PAGE_DIR": PAGE_DIR, "FOLDER_RA": FOLDER_RA, "ER_FILE": ER_FILE, "JUDGE_FILE": JUDGE_FILE}


def er_file_stamp():
    """자책 판정표(`판정표/자책판정_감독책임.csv`) 내용 지문 — 인자 없는 꼴(`_4_csv_stamp` 대응표 '판정표' 칸). 없으면 None."""
    if not os.path.exists(ER_FILE):
        return None
    with open(ER_FILE, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


def pages_stamp():
    """공식 리뷰 페이지(`공식페이지/전경기`) 내용 지문 — 인자 없는 꼴(`_4_csv_stamp` 대응표 '판정표' 칸 · 득점 표 재료). 약 15초."""
    return pages_fp(os.path.join(_ROOT, "공식페이지", "전경기"))


def blame_tables(rar):
    """16부 결과(`RAR`)의 감독 책임 팀별 · 투수별 횟수 — CSV 로 쓸 꼴(팀별은 season · field_team 을 칸으로)."""
    mb = rar["감독 책임"]
    return mb["팀별 횟수"].reset_index(), mb["투수별 횟수"].copy()

"""12-02 사용자 규칙을 2번 조정 지표 부의 입력 표(`d` — 통합 CSV 공 줄)에 씌운 사본 — 12-04 사용자 결정(2번 · 조정 지표 묶음 2).

규칙(정본은 `_4_season_sim` — 여기는 그 값을 인자로 받아 씀, 네 번째 사본을 만들지 않음)
  (가) 고의4구 가운데 볼카운트 2-0 · 3-0 · 3-1 에서 준 것(`SS.IBB_AS_BB`)은 볼넷 — 결과 줄 `pa_result` 의 '고의4구' 낱말을 '볼넷' 으로 바꿈.
       판정은 엔진 `SS.pa_table` 과 같음: 결과 줄 글이 `_1_outcomes.outcome_of(full=True, foi_label="FOi") == "IBB"` 이고 그 줄의 (balls, strikes) 가 규칙 안.
       공식 기록 표의 고의4구 칸은 그대로(이 사본은 조정 지표 계산에만 씀).
  (나) 투수 = 기록상 책임 투수(`SS.PIT_KEY` = `rec_pitcher_code` — 규칙 9.16⒣, 1번 `parse_relay` 가 결과 줄에만 적음).
       `pitcher_code` · `pitcher_name` 을 기록 투수 것으로 덮음(이름은 그 코드가 던진 줄의 이름 — 엔진과 같음).
       pa_whole=True 면 그 타석의 모든 줄을, False 면 결과 줄만 덮음(구종 · 투구 수 같은 던진 공 재료를 쓰는 부는 False).
기록 투수 칸이 빈 결과 줄 · 이름을 못 찾은 코드는 멈춤(조용히 던진 투수로 두지 않음 — 엔진과 같음).
"""
import numpy as np
import pandas as pd

import _1_outcomes as OC

IBB_WORD, BB_WORD = "고의4구", "볼넷"


def _result_rows(d):
    """타석 결과가 붙은 줄(`_3_kbo_offense.pa_table` 이 뽑는 줄 — pa_result 가 있음)."""
    return d.pa_result.notna() & d.pa_result.astype(str).str.strip().ne("")


def ibb_bb_mask(d, ibb_as_bb):
    """결과 줄 가운데 규칙 (가) 로 볼넷이 되는 줄(불리언 Series, d 의 색인)."""
    rule = {tuple(x) for x in ibb_as_bb}
    sub = d.loc[_result_rows(d)]
    ibb = np.array([OC.outcome_of(t, full=True, foi_label="FOi") == "IBB" for t in sub.pa_result.astype(str)], dtype=bool)
    b = pd.to_numeric(sub.balls, errors="coerce").fillna(0).astype(int).to_numpy()
    s = pd.to_numeric(sub.strikes, errors="coerce").fillna(0).astype(int).to_numpy()
    cnt = np.array([(b_, s_) in rule for b_, s_ in zip(b, s)], dtype=bool)
    out = pd.Series(False, index=d.index)
    out.loc[sub.index[ibb & cnt]] = True
    return out


def view(d, ibb_as_bb, pit_key="rec_pitcher_code", ibb=True, pitcher=True, pa_whole=False):
    """규칙 (가) · (나) 를 씌운 사본(바뀐 칸만 새로 — `assign`). 돌려줌: (사본, 정보 dict)."""
    if not d.index.is_unique:                                            # 색인이 겹치면 줄 맞춤이 조용히 틀림 → 멈춤
        raise ValueError("view: 입력 표 색인이 겹칩니다 — reset_index 한 표를 넘기세요")
    info, new = {}, {}
    if ibb:
        m = ibb_bb_mask(d, ibb_as_bb)
        txt = d.pa_result.copy()
        txt.loc[m] = txt.loc[m].astype(str).str.replace(IBB_WORD, BB_WORD, regex=False)
        left = [t for t in txt.loc[m].astype(str) if OC.outcome_of(t, full=True, foi_label="FOi") == "IBB"]
        if left:                                                         # '고의4구' 와 다른 꼴의 글 — 바뀌지 않았으면 조용히 넘기지 않음
            raise ValueError(f"view: 볼넷으로 바꿀 고의4구 가운데 글이 안 바뀐 줄 {len(left)}개 — 예: {left[:3]}")
        new["pa_result"] = txt
        new["IBB볼넷"] = m                                               # 12-04 ㉠ — 볼넷으로 바꾼 줄 표시(엔진 타석표 칸 이름과 같음 · 34부가 그 카운트를 도달로 셈)
        info["고의4구 → 볼넷 타석"] = int(m.sum())
        info["고의4구 → 볼넷 시즌별"] = {str(k): int(v) for k, v in m.groupby(d.season.astype(str)).sum().items() if v}
    if pitcher:
        if pit_key not in d.columns:
            raise KeyError(f"입력 표에 `{pit_key}`(기록 투수) 칸이 없습니다 — 1번(12-02 부터)이 만든 kbo_*.csv 가 필요")
        res = _result_rows(d)
        rp = pd.to_numeric(d.loc[res, pit_key], errors="coerce")
        if rp.isna().any():
            raise ValueError("기록 투수 칸이 빈 결과 줄:\n" + d.loc[rp[rp.isna()].index, ["game_id", "pa_no", "pitcher_name", "pa_result"]].head(30).to_string(index=False))
        nm = d.loc[d.pitcher_code.notna(), ["pitcher_code", "pitcher_name"]].drop_duplicates("pitcher_code")
        name_of = pd.Series(nm.pitcher_name.to_numpy(), index=pd.to_numeric(nm.pitcher_code).to_numpy())
        rname = rp.map(name_of)
        if rname.isna().any():
            raise ValueError("기록 투수 이름을 못 찾은 결과 줄:\n" + d.loc[rname[rname.isna()].index, ["game_id", "pa_no", pit_key]].head(30).to_string(index=False))
        code = pd.to_numeric(d.pitcher_code, errors="coerce")
        name = d.pitcher_name.copy()
        if pa_whole:
            kk = pd.DataFrame({"g": d.loc[res, "game_id"].to_numpy(), "p": d.loc[res, "pa_no"].to_numpy(), "c": rp.to_numpy()})
            if kk.groupby(["g", "p"]).c.nunique().gt(1).any():          # 같은 타석 결과 줄이 둘인데 기록 투수가 다르면 멈춤
                raise ValueError("view: 한 타석에 기록 투수가 둘인 결과 줄이 있음 — pa_whole 덮기를 정할 수 없음")
            cmap = dict(zip(zip(kk.g, kk.p), kk.c))
            c_all = pd.Series([cmap.get(k, np.nan) for k in zip(d.game_id, d.pa_no)], index=d.index, dtype="float64")
            hit = c_all.notna()
            code = code.where(~hit, c_all)
            name = name.where(~hit, c_all.map(name_of))
        else:
            code = code.copy(); code.loc[rp.index] = rp
            name.loc[rp.index] = rname
        info["기록 투수 ≠ 던진 투수 타석"] = int((pd.to_numeric(d.loc[res, "pitcher_code"], errors="coerce") != rp).sum())
        if code.notna().all() and d.pitcher_code.notna().all():          # 원래 정수 칸이면 정수로(코드 → 이름표 맞춤이 실수 꼴 '123.0' 으로 어긋나지 않게)
            code = code.astype(d.pitcher_code.dtype)
        new["pitcher_code"] = code
        new["pitcher_name"] = name
    return d.assign(**new), info


def mid_change(d):
    """타석 도중 투수 교체 타석(12-04 사용자 ㉣ ㉤ — 그 타석 공을 던진 투수가 둘 이상, 공 줄(pitch_no_in_pa ≥ 1)의 pitcher_code 로 셈).
    돌려줌: 열쇠 표(game_id 글 · pa_no 실수 · 던진 투수 수). 2022 ~ 26 정규 242타석(35 · 42 · 53 · 43 · 69 — 변경이력 '타석 도중 투수 교체 242타석'과 같음).
    pitcher_code 가 빈 공 줄이 있으면 멈춤(조용히 한 명으로 세지 않게)."""
    p = d[pd.to_numeric(d.pitch_no_in_pa, errors="coerce").fillna(0) >= 1]
    if p.pitcher_code.isna().any():
        raise ValueError("mid_change: 투수 코드가 빈 공 줄:\n" + p.loc[p.pitcher_code.isna(), ["game_id", "pa_no", "pitch_no_in_pa"]].head(20).to_string(index=False))
    n = p.groupby([p.game_id.astype(str), pd.to_numeric(p.pa_no, errors="coerce").astype(float)]).pitcher_code.nunique()
    n = n[n > 1]
    return pd.DataFrame({"game_id": n.index.get_level_values(0), "pa_no": n.index.get_level_values(1), "던진 투수 수": n.to_numpy()})


def mid_mask(t, mc):
    """표 t(game_id · pa_no 칸) 의 줄마다 타석 도중 교체 타석인가(bool 배열). mc = `mid_change` 결과."""
    k = set(zip(mc.game_id.astype(str), mc.pa_no.astype(float)))
    return np.array([(str(g), float(n)) in k for g, n in zip(t["game_id"], pd.to_numeric(t["pa_no"], errors="coerce"))], dtype=bool)

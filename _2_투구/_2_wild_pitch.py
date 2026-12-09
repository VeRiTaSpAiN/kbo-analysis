"""
폭투 · 포일 득점 가치 (2번 49부, 2026-11-11 사용자 — 보크는 제외)
===============================================================
3번 엔진은 폭투 · 포일을 굴리지 않습니다(실책 · 보크도). 그래서 실제 득점과 '엔진 기준 득점' 사이가 비는데(2026 팀-경기당 약 0.45점),
그 가운데 폭투 · 포일 몫이 누구 것인지 — 준 팀 · 얻은 팀 · 투수 · 포수 — 를 득점으로 셉니다.

    import _2_wild_pitch as WP
    E = WP.events(d, ["2024", "2025", "2026"])        # 폭투 · 포일 한 건 = 한 행(간 베이스 · 직접 득점 · 득점 가치)
    WP.league(E, d) · WP.teams(E) · WP.pitchers(E, d) · WP.catchers(E, d, LU)

세는 법
  사건     문자중계 주자 줄('1루주자 박성한 : 폭투로 2루까지 진루', '3루주자 … : 포일로 홈인')에서 폭투 · 포일로 간 주자마다 출발 · 도착 베이스.
           한 공에 주자 여럿이 가면 한 건으로 묶음. 그때 잡힌 주자('… 아웃')는 안 셈.
  득점 가치 주자 한 명이 a루 → b루(홈)로 간 값 = 그 이동이 가능한 상황들의 (간 뒤 기대득점 + 득점 − 가기 전 기대득점)을 상황 빈도로 평균(아웃 수마다, 그 시즌 RE 표 = 13부와 같은 표).
           문자중계의 공 줄에 적힌 주자 상황은 사건 앞인지 뒤인지가 줄마다 달라(타석 마지막 공에 몰아 적힌 줄이 있음) 그 줄의 상황을 그대로 쓰지 않고 이렇게 평균값을 씁니다.
  낫아웃   폭투 · 포일로 타자가 나간 것(낫아웃 출루)은 따로 건수만 — 이 표의 득점 가치에는 안 넣음.
  KBO 대조 11-14 — 폭투가 투수 교체 줄에 같이 적힌 14경기는 바뀌기 전 투수의 폭투로(`PITCHER_FIX`), 앞 주자가 잡히고 뒤 주자만 간 2건은 사건에서 뺌(`NOT_WP`) — KBO 리뷰 요약과 같게.
           남은 차이 2경기(2022-07-02 정철원 · 2026-06-07 이민우 — KBO 가 1개 더 많음)는 한 타석에 폭투가 두 번 난 타석(`SPLIT_WP`) — 차이 0.
  포수     경기 시작 포수(원본 선발 수비 위치 `_4_season_lineup.raw_lineups`) + 교체 줄('… : 포수 이주헌 (으)로 교체', '… : 포수(으)로 수비위치 변경')을 따라가 공마다 앉아 있던 포수.

읽을 때
  - 폭투는 기록상 투수 책임, 포일은 포수 책임이지만 막는 것은 둘이 같이 합니다. 그래서 투수 표(폭투)와 포수 표(앉아 있을 때의 폭투 + 포일)를 따로 내고 합치지 않습니다.
  - 기회 = 주자가 있을 때 던진 공. 율 = 공 1,000개당 건수.
  - 포수 값에는 그 포수가 받은 투수들의 제구가 섞여 있습니다(투수를 빼고 보는 보정은 아직 없음).
"""

import re

import numpy as np
import pandas as pd

import _3_re24 as RE24

KINDS = ("폭투", "포일")
_SEG = re.compile(r"([123])루주자 [^:|]+ : ([^|]*)")
_TXT = ("runner_moves", "runner_events", "runner_moves_pre", "runner_events_pre")
_C_IN = re.compile(r"포수 (\S+) \(으\)로 교체")
_C_MOVE = re.compile(r"(?:\S+ )?(\S+) : 포수\(으\)로 수비위치 변경")


# 11-14 사용자 — KBO 게임센터 리뷰의 폭투 · 포일 요약과 맞춤(3,677경기 대조)
# ① 폭투 글이 투수 교체 줄에 같이 적힌 타석 가운데 KBO 가 **바뀌기 전 투수**의 폭투로 적은 14경기 — {game_id: (KBO 의 투수 = 바뀌기 전, 그 줄에 적힌 투수 = 바뀐 뒤)}.
#    (교체 줄에 폭투가 같이 적힌 경기는 219경기인데 나머지는 바뀐 투수의 폭투가 맞아서 글로는 못 가름 — 경기를 적어 둠. 새 시즌은 리뷰 대조에서 나오면 여기에 더함)
PITCHER_FIX = {
    "20220529SKHT02022": ("조요한", "최민준"),
    "20230421KTOB02023": ("배제성", "조이현"),
    "20230510SKHT02023": ("앤더슨", "최지민"),
    "20230725SKSS02023": ("노경은", "고효준"),
    "20231002LGKT02023": ("하준호", "김영현"),
    "20240410SSLT02024": ("최성훈", "김태훈"),
    "20240411KTNC02024": ("이상동", "주권"),
    "20240607HTOB02024": ("전상현", "최지민"),
    "20250408NCKT02025": ("목지훈", "김시훈"),
    "20250601HHNC02025": ("김승일", "김범수"),
    "20250904LGKT02025": ("전용주", "손동현"),
    "20260331KTHH02026": ("스기모토", "김민수"),
    "20260729KTNC02026": ("전사민", "최요한"),
    "20260927WONC02026": ("이용준", "전사민"),
}
# ② 앞 주자가 '폭투사이 · 포일사이 진루실패아웃' 으로 잡히고 뒤 주자만 간 타석 가운데 KBO 가 폭투 · 포일로 안 적은 2건 — {(game_id, 이닝, 투수)}. 사건에서 뺌.
NOT_WP = {("20220421KTLG02022", 2, "손주영"), ("20260509LGHH02026", 3, "왕옌청")}
# ③ 한 타석에서 폭투가 두 번 난 타석 — {(game_id, pa_no)}. 원본 문자중계에는 폭투 줄 사이에 공이 끼어 있는데(4구 → 폭투 → 5구 → 폭투),
#    통합 표는 타석 도중 주자 줄을 마지막 공 줄에 몰아 적어 한 건으로 보임. 이 타석은 주자 줄 하나를 폭투 한 건으로 셈(11-14, KBO 요약: 정철원 2 · 이민우 3).
#    (같은 공에 주자 둘이 간 폭투는 원본에서 주자 줄이 붙어 있음 — 그건 지금처럼 한 건. 새 시즌은 리뷰 대조에서 차이가 나면 여기에 적음)
SPLIT_WP = {("20220702OBKT02022", 52), ("20260607HHLT02026", 93)}


def _seasons(season):
    return [str(season)] if isinstance(season, (str, int)) else [str(s) for s in season]


def move_values(d, season):
    """{(아웃, 출발, 도착): 득점 가치} — 그 시즌 RE 표와 상황 빈도로. 도착 4 = 홈."""
    pa = RE24.pa_states(d, season=season, verbose=False)
    t = RE24.re_table(pa, verbose=False)
    R, N = t.RE.to_numpy(), t.N.to_numpy()
    out = {}
    for o in range(3):
        for a in (1, 2, 3):
            for b in range(a + 1, 5):
                num = den = 0.0
                for s in range(8):
                    bit = 1 << (a - 1)
                    if not s & bit or (b < 4 and s & (1 << (b - 1))):
                        continue
                    ns = (s & ~bit) | (0 if b == 4 else 1 << (b - 1))
                    w = N[o * 8 + s]
                    num += w * (R[o * 8 + ns] + (b == 4) - R[o * 8 + s]); den += w
                out[(o, a, b)] = num / den if den else 0.0
    return out


def events(d, season):
    """폭투 · 포일 한 건 = 한 행. 열: 시즌 · game_id · pa_no · 수비팀 · 공격팀 · 투수코드 · 투수 · 종류 · 베이스 · 직접득점 · 득점가치 · _row(원본 줄 번호)."""
    rows = []
    for s in _seasons(season):
        x = d[d.season.astype(int).astype(str) == s]
        MV = move_values(d, s)
        txt = x[[c for c in _TXT if c in x.columns]].fillna("").astype(str).agg(" | ".join, axis=1)
        hit = txt.str.contains("|".join(KINDS))
        outs = pd.to_numeric(x.outs, errors="coerce")
        for i in np.where(hit.to_numpy())[0]:
            if pd.isna(outs.iat[i]):
                continue
            o = min(int(outs.iat[i]), 2); kind = None; bases = runs = 0; val = 0.0; segs = []
            for a, what in _SEG.findall(txt.iat[i]):
                k = next((q for q in KINDS if q in what), None)
                if k is None or "아웃" in what:
                    continue
                a = int(a); m = re.search(r"([23])루까지", what)
                b = 4 if "홈인" in what else (int(m.group(1)) if m else None)
                if b is None or b <= a:
                    continue
                kind = kind or k; bases += b - a; runs += b == 4; val += MV[(o, a, b)]
                segs.append((k, b - a, int(b == 4), MV[(o, a, b)]))
            if kind is None:
                continue
            r = x.iloc[i]
            pc, pn = r.pitcher_code, r.pitcher_name
            if "사이 진루실패아웃" in txt.iat[i] and (r.game_id, int(r.inning), pn) in NOT_WP:
                continue                                         # ② KBO 가 폭투 · 포일로 안 적은 타석
            fx = PITCHER_FIX.get(r.game_id)
            if fx and kind == "폭투" and pn == fx[1] and f"투수 {fx[0]} : 투수 {fx[1]}" in str(getattr(r, "subs", "")):
                old = x[(x.game_id == r.game_id) & (x.pitcher_name == fx[0])]      # ① KBO 는 바뀌기 전 투수의 폭투
                if len(old):
                    pc, pn = type(pc)(old.pitcher_code.iloc[0]), fx[0]
            if (r.game_id, int(r.pa_no)) in SPLIT_WP:           # ③ 한 타석에 폭투 두 번 — 주자 줄마다 한 건
                for k2, b2, r2, v2 in segs:
                    rows.append((s, r.game_id, r.pa_no, r.field_team, r.bat_team, pc, pn, k2, b2, r2, v2, x.index[i]))
                continue
            rows.append((s, r.game_id, r.pa_no, r.field_team, r.bat_team, pc, pn, kind, bases, int(runs), val, x.index[i]))
    return pd.DataFrame(rows, columns=["시즌", "game_id", "pa_no", "수비팀", "공격팀", "투수코드", "투수", "종류", "베이스", "직접득점", "득점가치", "_row"])


def league(E, d):
    """시즌 · 종류마다 건 · 간 베이스 · 직접 득점 · 득점 가치 · 건당 · 팀-경기당."""
    g = d.groupby(d.season.astype(int).astype(str)).game_id.nunique() * 2
    t = E.groupby(["시즌", "종류"]).agg(건=("베이스", "size"), 베이스=("베이스", "sum"), 직접득점=("직접득점", "sum"), 득점가치=("득점가치", "sum")).reset_index()
    t["건당 득점가치"] = t.득점가치 / t.건
    t["팀경기당 득점가치"] = t.득점가치 / t.시즌.map(g)
    return t


def unearned_reach(d, season):
    """낫아웃 폭투 · 포일 출루(타석 수) — 시즌마다."""
    x = d[d.season.astype(int).astype(str).isin(_seasons(season))]
    last = x.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).groupby(["game_id", "pa_no"]).agg(pr=("pa_result", "last"), s=("season", "last"))
    pr = last.pr.fillna("").astype(str)
    m = pr.str.contains("낫아웃|낫 아웃") & pr.str.contains("폭투|포일")
    return last[m].groupby(last.s.astype(int).astype(str)).size()


def teams(E):
    """시즌 · 팀마다 수비 때 준 것(폭투 · 포일 건수와 득점 가치) · 공격 때 얻은 것 · 순(얻음 − 줌)."""
    a = E.groupby(["시즌", "수비팀"]).agg(폭투=("종류", lambda s: int((s == "폭투").sum())), 포일=("종류", lambda s: int((s == "포일").sum())),
                                      **{"준 득점가치": ("득점가치", "sum")}).rename_axis(["시즌", "팀"])
    b = E.groupby(["시즌", "공격팀"]).득점가치.sum().rename("얻은 득점가치").rename_axis(["시즌", "팀"])
    t = a.join(b, how="outer").fillna(0).reset_index()
    t["순(얻음 − 줌)"] = t["얻은 득점가치"] - t["준 득점가치"]
    return t


def _on(d):
    return (d[["on_1b", "on_2b", "on_3b"]].apply(pd.to_numeric, errors="coerce").fillna(0) > 0).any(axis=1)


def pitchers(E, d):
    """시즌 · 투수마다 주자 있을 때 던진 공 · 폭투 · 율(공 1,000개당) · 득점 가치."""
    x = d[_on(d)]
    n = x.groupby([x.season.astype(int).astype(str), "pitcher_code"]).size().rename("주자 있을 때 공").rename_axis(["시즌", "투수코드"])
    nm = d.groupby("pitcher_code").pitcher_name.last(); tm = d.groupby([d.season.astype(int).astype(str), "pitcher_code"]).field_team.last().rename_axis(["시즌", "투수코드"])
    w = E[E.종류 == "폭투"].groupby(["시즌", "투수코드"]).agg(폭투=("종류", "size"), 득점가치=("득점가치", "sum"))
    t = n.to_frame().join(w).fillna(0).join(tm.rename("팀")).reset_index()
    t["투수"] = t.투수코드.map(nm); t["폭투"] = t.폭투.astype(int)
    t["율(1,000공당)"] = t.폭투 / t["주자 있을 때 공"] * 1000
    return t[["시즌", "투수", "팀", "주자 있을 때 공", "폭투", "율(1,000공당)", "득점가치", "투수코드"]]


def catcher_by_pitch(d, LU):
    """공마다 앉아 있던 포수 이름(원본 줄 순서의 Series) — 시작 포수(LU: game_id · side · pos 2 · 이름) + 교체 줄. 모르면 NaN."""
    start = {(r.game_id, r.side): r.이름 for r in LU[LU.pos == 2].itertuples()}
    x = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    side = np.where(x.field_team.to_numpy() == x.home_team.to_numpy(), "home", "away")
    gid = x.game_id.to_numpy(); subs = x.subs.fillna("").astype(str).to_numpy() if "subs" in x.columns else np.full(len(x), "")
    out = np.empty(len(x), object); cur = {}
    for i in range(len(x)):
        k = (gid[i], side[i])
        if k not in cur:
            cur[k] = start.get(k)
        s = subs[i]
        if s and "포수" in s:
            for seg in s.split("|"):
                m = _C_IN.search(seg)
                if m:
                    cur[k] = m.group(1)
                else:
                    m = _C_MOVE.search(seg.strip())
                    if m:
                        cur[k] = m.group(1)
        out[i] = cur[k]
    return pd.Series(out, index=x.index).reindex(d.index)


def catchers(E, d, LU):
    """시즌 · 포수마다 주자 있을 때 받은 공 · 그때의 폭투 · 포일 · 율 · 득점 가치 · 리그 율이었다면의 기대 건수와의 차."""
    c = catcher_by_pitch(d, LU)
    sea = d.season.astype(int).astype(str)
    on = _on(d)
    n = d[on].groupby([sea[on], c[on]]).size().rename("주자 있을 때 공").rename_axis(["시즌", "포수"])
    tm = d.groupby([sea, c]).field_team.last().rename("팀").rename_axis(["시즌", "포수"])
    e = E.assign(포수=c.reindex(E._row).to_numpy())
    w = e.groupby(["시즌", "포수"]).agg(폭투=("종류", lambda s: int((s == "폭투").sum())), 포일=("종류", lambda s: int((s == "포일").sum())), 득점가치=("득점가치", "sum"))
    t = n.to_frame().join(w).fillna(0).join(tm).reset_index()
    t["건"] = (t.폭투 + t.포일).astype(int); t["율(1,000공당)"] = t.건 / t["주자 있을 때 공"] * 1000
    lg = t.groupby("시즌").apply(lambda g: g.건.sum() / g["주자 있을 때 공"].sum())
    lv = t.groupby("시즌").apply(lambda g: g.득점가치.sum() / max(g.건.sum(), 1))
    t["리그 율이면"] = t["주자 있을 때 공"] * t.시즌.map(lg)
    t["막은 건(리그 대비)"] = t["리그 율이면"] - t.건
    t["막은 득점(리그 대비)"] = t["리그 율이면"] * t.시즌.map(lv) - t.득점가치
    known = float(c[on].notna().mean()) if on.any() else np.nan
    return t[["시즌", "포수", "팀", "주자 있을 때 공", "폭투", "포일", "건", "율(1,000공당)", "득점가치", "막은 건(리그 대비)", "막은 득점(리그 대비)"]], known


def year_corr(t, who, col, min_n, ncol="주자 있을 때 공"):
    """해 사이 이어짐 — 두 해 모두 min_n 이상인 선수의 col 상관. 반환 [(앞 해, 뒤 해, 선수 수, 상관)]."""
    q = t[t[ncol] >= min_n].pivot_table(index=who, columns="시즌", values=col)
    ys = sorted(q.columns); out = []
    for a, b in zip(ys, ys[1:]):
        z = q[[a, b]].dropna()
        out.append((a, b, len(z), float(np.corrcoef(z[a], z[b])[0, 1]) if len(z) > 3 else np.nan))
    return out

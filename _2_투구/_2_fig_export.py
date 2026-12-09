"""
그림 저장 — 선수 전원 그림을 폴더로 (2026-11-15 사용자)
====================================================================================================
노트북 화면에는 우리 팀 · 고른 선수만 보이고, 전원 그림은 여기서 PNG 로 저장합니다(노트북 파일이 그림으로 13MB 까지 커져서).

폴더(뿌리 = 결과/그림_{시즌})
  투수_무브먼트묶음/좌투 · 우투/{44부 '모든 구종이 같은' 묶음 이름 | 혼자}/
      _묶음_무브먼트.png            그 묶음 투수들 무브먼트를 나란히(묶음 폴더만)
      {투수}_{팀}_무브먼트.png       투수 한 명 무브먼트(cm)
      {투수}_{팀}_카드.png          로케이션 + 무브먼트 + 구속 분포 + 구종 사용 + 볼카운트별 구종(33부 카드)
  타자_핫존/{팀}/{타자}.png          컨택 · 헛스윙 · 헛스윙+ · 스윙 4칸(33부 핫존) — 본 공이 `min_pitches` 이상인 타자
  투구위치/{팀}/투수_홈런.png …       위치 × 구종별 홈런 · 장타 · 헛스윙 · 헛스윙+(41 · 42부 그림을 10개 팀 전부) — 값 그림 + 리그 대비 그림
  (헛스윙+ = 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼) — 11-16 사용자, `_2_popup`)

같은 자료 · 같은 코드면 다시 그리지 않습니다(뿌리 폴더의 `_지문.txt`). 투수 · 타자는 선수 코드로 그려 동명이인도 따로 저장합니다.
"""

import os

import numpy as np
import pandas as pd


def safe(s):
    return "".join(ch for ch in str(s) if ch.isalnum() or ch in "()-_ ·") .strip() or "이름없음"


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path, dpi):
    plt = _plt()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def same_stamp(root, stamp):
    """뿌리 폴더의 지문이 stamp 와 같은가(같으면 다시 안 그림)."""
    try:
        with open(os.path.join(root, "_지문.txt"), encoding="utf-8") as f:
            return f.read().strip() == str(stamp)
    except OSError:
        return False


def write_stamp(root, stamp):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "_지문.txt"), "w", encoding="utf-8") as f:
        f.write(str(stamp))


def group_folders(same):
    """44부 `same_groups` 결과 {손: 표} → {투수 코드: (좌투/우투, 묶음 이름 또는 '혼자')}."""
    out = {}
    for h, S in same.items():
        hn = {"L": "좌투", "R": "우투"}.get(h, str(h))
        for code, g in zip(S.index, S["같은 묶음"]):
            out[code] = (hn, safe(g) if isinstance(g, str) and g else "혼자")
    return out


def export_pitchers(dv, info, same, root, V, dpi=100, ncol=3, log=print):
    """투수 전원 — 무브먼트 그림 · 카드를 44부 묶음 폴더로. dv = `_2_kbo_pitch_viz.enrich` 결과, info = 44부 PG_INFO, same = PG_SAME."""
    plt = _plt()
    base = os.path.join(root, "투수_무브먼트묶음")
    fold = group_folders(same)
    by_code = {c: g for c, g in dv.groupby("pitcher_code", sort=False)}
    n = 0
    for code, (hn, gname) in fold.items():
        g = by_code.get(code)
        if g is None or not len(g) or code not in info.index:
            continue
        lab, team, cnt = info.loc[code, "표시"], info.loc[code, "팀"], info.loc[code, "공"]
        d0 = os.path.join(base, hn, gname)
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        V.movement_chart(g, f"{lab}({team} · {cnt}구)", ax=ax)
        _save(fig, os.path.join(d0, f"{safe(lab)}_{safe(team)}_무브먼트.png"), dpi)
        fig = V.pitcher_profile(g.assign(pitcher_name=lab), lab)
        if fig is not None:
            _save(fig, os.path.join(d0, f"{safe(lab)}_{safe(team)}_카드.png"), dpi)
        n += 1
        if log and n % 50 == 0:
            log(f"  투수 {n}/{len(fold)}")
    ng = 0
    for h, S in same.items():
        hn = {"L": "좌투", "R": "우투"}.get(h, str(h))
        for gname, x in S[S["같은 묶음"] != ""].groupby("같은 묶음", sort=False):
            codes = [c for c in x.sort_values("공", ascending=False).index if c in by_code]
            if not codes:
                continue
            nrow = (len(codes) + ncol - 1) // ncol
            nc = min(ncol, len(codes))
            fig, axes = plt.subplots(nrow, nc, figsize=(5 * nc, 5.6 * nrow))
            axes = np.atleast_1d(axes).ravel()
            for ax, c in zip(axes, codes):
                V.movement_chart(by_code[c], f"{info.loc[c, '표시']}({info.loc[c, '팀']} · {info.loc[c, '공']}구)", ax=ax)
            for ax in axes[len(codes):]:
                ax.axis("off")
            fig.suptitle(f"{gname} ({len(codes)}명 · 모든 구종 무브먼트 같음)", fontsize=14, fontweight="bold")
            fig.tight_layout()
            _save(fig, os.path.join(base, hn, safe(gname), "_묶음_무브먼트.png"), dpi)
            ng += 1
    if log:
        log(f"투수 {n}명 그림(무브먼트 · 카드) · 묶음 그림 {ng}개 → {base}")
    return n, ng


def export_batters(dv, root, V, labels=None, min_pitches=300, dpi=100, log=print):
    """타자 — 컨택 · 헛스윙 · 헛스윙+ · 스윙 핫존 4칸을 팀 폴더로(본 공이 min_pitches 이상). labels = {코드: 표시 이름}."""
    plt = _plt()
    base = os.path.join(root, "타자_핫존")
    n = 0
    for code, g in dv.groupby("batter_code", sort=False):
        if len(g) < min_pitches:
            continue
        name = (labels or {}).get(str(code), None) or g["batter_name"].iloc[-1]
        team = g["bat_team"].value_counts().index[0]
        gg = g.assign(batter_name=name)
        fig, axes = plt.subplots(1, 4, figsize=(22.4, 6.4))
        ok = False
        for ax, m in zip(axes, ("contact", "whiff", "whiff_plus", "swing")):
            ok = (V.batter_hot_zone(gg, name, m, ax=ax) is not None) or ok
        if not ok:
            plt.close(fig)
            continue
        fig.suptitle(f"{name} ({team}) — 본 공 {len(g):,}", fontsize=14, fontweight="bold")
        fig.subplots_adjust(wspace=0.38)
        _save(fig, os.path.join(base, safe(team), f"{safe(name)}.png"), dpi)
        n += 1
        if log and n % 50 == 0:
            log(f"  타자 {n}")
    if log:
        log(f"타자 {n}명 핫존 → {base}")
    return n


def export_zone(T, ZX, root, season, min_n=30, dpi=90, log=print):
    """위치 × 구종별 홈런 · 장타 · 헛스윙 · 헛스윙+ — 10개 팀 투수 · 타자(41 · 42부와 같은 그림, 당긴 값 + 리그 대비)."""
    base = os.path.join(root, "투구위치")
    os.makedirs(root, exist_ok=True)
    n = 0
    for col, who in (("field_team", "투수"), ("bat_team", "타자")):
        K = ZX.team_k(T, col, min_n)
        for team in sorted(T[col].dropna().unique()):
            tv = ZX.team_view(T, col, team, K)
            tv.to_csv(os.path.join(root, f"투구위치_{safe(team)}_{who}.csv"), index=False, encoding="utf-8-sig")
            for o, cm in (("홈런", "Reds"), ("장타", "Oranges"), ("헛스윙", "Blues"), ("헛스윙+", "Purples")):
                f = "{:.1f}" if o.startswith("헛스윙") else "{:.2f}"
                fig = ZX.grid_figure(tv, f"{o}% 당김", o, f"{team} {who} {season} — {o} 비율(당김, %)", cmap=cm, fmt=f)
                _save(fig, os.path.join(base, safe(team), f"{who}_{o}.png"), dpi)
                fig = ZX.grid_figure(tv, f"{o} 리그 대비", o, f"{team} {who} — {o} 리그 대비(당김 − 리그, %p) · 빨강 = 리그보다 많음", cmap="RdBu_r", fmt=f, center=0.0)
                _save(fig, os.path.join(base, safe(team), f"{who}_{o}_리그대비.png"), dpi)
                n += 2
    if log:
        log(f"투구 위치 그림 {n}장(10개 팀 × 투수 · 타자) → {base}")
    return n

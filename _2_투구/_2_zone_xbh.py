"""
투구 위치 · 구종별 홈런 · 장타 · 헛스윙 (14번 노트북, 2026-10-10)
==================================================================
위치는 13칸 — 스트라이크존 9칸(3 × 3) + 존 바깥 네 구석(위 몸쪽 · 위 바깥쪽 · 아래 몸쪽 · 아래 바깥쪽, Statcast 와 같은 방식).
좌우는 **몸쪽 · 바깥쪽**으로 맞춥니다 — 좌타자는 포수 시점 좌우를 뒤집어 우타자와 같은 모양으로(+ 가 몸쪽). 표 · 그림은 좌타 · 우타 따로.

존
    가로  |x| ≤ 0.83 피트(홈플레이트 반폭 0.708 + 공 반지름 0.12) — 데이터의 존 안 · 밖 표시와 95.6% 일치
    세로  그 투구의 타자 존 아래(bottom_sz) ~ 위(top_sz)
    9칸은 가로 · 세로를 각각 3등분. 존 밖은 존 가운데(가로 0 · 세로 존 중간) 기준으로 위 · 아래 × 몸쪽 · 바깥쪽.

결과(사용자 결정 10-10)
    홈런    홈런(그라운드 홈런 포함)
    장타    2루타 · 3루타 전부 + 외야수 뒤로 넘긴 단타(중계 문장의 '뒤' — 좌익수 뒤 1루타 등). 홈런은 따로.
    헛스윙  헛스윙 ÷ 스윙(헛스윙 + 파울 + 타격). 번트(번트파울 · 번트헛스윙 · 번트로 끝난 타석의 마지막 공)는 스윙에서 뺌.
    홈런 · 장타 비율의 분모 = 그 칸 · 그 구종으로 던진 공 전부(볼 포함 — 그 칸에 던지면 얼마나 맞나).
    헛스윙+ (11-16 사용자) = (헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`)) ÷ 스윙 — 헛스윙 옆에 같은 표 · 그림으로.

팀(LG) 값은 리그 쪽으로 당깁니다(경험적 베이즈, 베타-이항). 당기는 세기 k 는 10개 팀의 칸별 값이 리그와 다른 정도에서
표본오차로 생기는 몫을 뺀 '팀 사이 진짜 차이' 로 정합니다(결과마다 하나, 모멘트 추정):
    팀 값(당김) = (n · 팀 실측 + k · 리그) ÷ (n + k)
팀 사이 진짜 차이가 없으면 k 가 무한대 → 팀 값 = 리그.
"""

import math

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import _2_popup as PP


def _safe(t):
    """맑은 고딕에 없는 빼기 기호(U+2212)를 '-' 로 바꿈 — 그림 글자 전용."""
    return str(t).replace("\u2212", "-")

X_HALF = 0.83
TYPES = ["직구", "투심", "커터", "슬라이더", "스위퍼", "커브", "체인지업", "포크"]
CELLS = ["높은 몸쪽", "높은 가운데", "높은 바깥쪽",
         "가운데 몸쪽", "한가운데", "가운데 바깥쪽",
         "낮은 몸쪽", "낮은 가운데", "낮은 바깥쪽",
         "존밖 위 몸쪽", "존밖 위 바깥쪽", "존밖 아래 몸쪽", "존밖 아래 바깥쪽"]
OUTS = {"홈런": ("hr", "공"), "장타": ("xbh", "공"), "헛스윙": ("whiff", "스윙"), "헛스윙+": ("whiffp", "스윙")}
NUM = {"hr": "홈런", "xbh": "장타", "whiff": "헛스윙", "whiffp": "헛스윙+"}          # 결과 열 → 개수 열 이름


def setup_font():
    have = {f.name for f in fm.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Noto Sans CJK JP"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


setup_font()


# ───────────────────────────────────────────────────────── 투구 표
def cells(q):
    """투구 행(plate_x · plate_z · top_sz · bottom_sz · side) → (칸 번호 0 ~ 12, 존 안 여부). 좌타는 좌우를 뒤집어 + = 몸쪽."""
    u = np.where(q["side"].eq("L"), q["plate_x"], -q["plate_x"])          # + = 몸쪽
    z, lo, hi = q["plate_z"].to_numpy(), q["bottom_sz"].to_numpy(), q["top_sz"].to_numpy()
    inz = (np.abs(u) <= X_HALF) & (z >= lo) & (z <= hi)
    col = np.clip(((X_HALF - u) / (2 * X_HALF) * 3).astype(int), 0, 2)    # 0 몸쪽 · 1 가운데 · 2 바깥쪽
    row = np.clip(((hi - z) / (hi - lo) * 3).astype(int), 0, 2)           # 0 높은 · 1 가운데 · 2 낮은
    outer = 9 + np.where(z >= (lo + hi) / 2, 0, 2) + np.where(u >= 0, 0, 1)
    return np.where(inz, row * 3 + col, outer), inz


def pitch_table(p):
    """투구 df(한 시즌) → 투구마다 칸 · 구종 · 타자 좌우 · 결과 표시. 위치가 없는 공은 뺍니다(뺀 수는 attrs['위치 없음'])."""
    q = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).copy()
    last = ~q.duplicated(["game_id", "pa_no"], keep="last")
    res = q["pa_result"].fillna("")
    core = res.str.replace(r"^\S+ : ", "", regex=True)
    pr = q["pitch_result"].fillna("")
    bunt_pa = core.str.contains("번트")
    inplay = last & pr.eq("타격")
    q["hr"] = (inplay & core.str.contains("홈런")).astype(int)
    q["xbh"] = (inplay & (core.str.contains("2루타|3루타") | (core.str.contains("1루타|안타") & core.str.contains("뒤")))
                & ~core.str.contains("홈런")).astype(int)
    swing = pr.isin(["헛스윙", "파울", "타격"]) & ~(inplay & bunt_pa)
    q["swing"] = swing.astype(int)
    q["whiff"] = (pr.eq("헛스윙")).astype(int)
    q["whiffp"] = (q["whiff"].astype(bool) | (inplay & PP.is_popup(pr.values, res.values))).astype(int)    # 11-16 — 헛스윙+
    st = q["stance"].astype(str)
    q["side"] = np.where(st.eq("S"), np.where(q["throws"].eq("R"), "L", "R"), st)
    q["타자"] = np.where(q["side"].eq("L"), "좌타", np.where(q["side"].eq("R"), "우타", None))
    q["구종"] = np.where(q["pitch_type"].isin(TYPES), q["pitch_type"], "기타")
    n0 = len(q)
    q = q.dropna(subset=["plate_x", "plate_z", "top_sz", "bottom_sz", "타자"])
    q["칸"], inz = cells(q)
    q["칸이름"] = np.array(CELLS)[q["칸"].to_numpy()]
    out = q[["game_id", "game_date", "bat_team", "field_team", "batter_name", "pitcher_name", "타자", "구종", "칸", "칸이름",
             "hr", "xbh", "swing", "whiff", "whiffp", "in_zone"]].copy()
    out.attrs["위치 없음"] = n0 - len(q)
    out.attrs["존 일치"] = float((inz == (q["in_zone"].fillna(-1).to_numpy() == 1)).mean())
    return out


def agg(t, by):
    """by 묶음마다 공 · 스윙 수와 홈런 · 장타 · 헛스윙 · 헛스윙+ 개수 · 비율."""
    g = t.groupby(by, observed=True).agg(공=("hr", "size"), 스윙=("swing", "sum"), 홈런=("hr", "sum"),
                                         장타=("xbh", "sum"), 헛스윙=("whiff", "sum"), **{"헛스윙+": ("whiffp", "sum")})
    g["홈런%"] = g["홈런"] / g["공"] * 100
    g["장타%"] = g["장타"] / g["공"] * 100
    g["헛스윙%"] = g["헛스윙"] / g["스윙"].where(g["스윙"] > 0) * 100
    g["헛스윙+%"] = g["헛스윙+"] / g["스윙"].where(g["스윙"] > 0) * 100
    return g


# ───────────────────────────────────────────────────────── 팀 값 당기기 (경험적 베이즈)
def team_k(t, team_col, min_n=30):
    """결과마다 당기는 세기 k — 10개 팀 × 타자 좌우 × 구종 × 칸 마다 (팀 값 − 리그)² 에서 이항 표본오차를 빼 '팀 사이 진짜 분산'
    τ² = c · p(1 − p) 를 추정(모멘트), k = 1 / c. 반환 {결과: (k, c, 칸 수)}. c ≤ 0 이면 k = inf(팀 차이 없음)."""
    keys = ["타자", "구종", "칸"]
    lg = agg(t, keys)
    tm = agg(t, [team_col] + keys).reset_index()
    out = {}
    for name, (col, den) in OUTS.items():
        num = NUM[col]
        x = tm.merge(lg[[num, den]].rename(columns={num: "L_num", den: "L_den"}).reset_index(), on=keys)
        x = x[x[den] >= min_n]
        p_lg = x["L_num"] / x["L_den"]
        p = x[num] / x[den]
        v = p_lg * (1 - p_lg)
        ok = v > 0
        n = x[den][ok]
        # Σ n² (p − p_lg)² − Σ n v  =  c Σ n² v   (n 가중 모멘트)
        c = float(((n ** 2 * (p[ok] - p_lg[ok]) ** 2).sum() - (n * v[ok]).sum()) / (n ** 2 * v[ok]).sum())
        out[name] = (1 / c if c > 0 else math.inf, c, int(ok.sum()))
    return out


def team_view(t, team_col, team, k):
    """한 팀의 타자 좌우 × 구종(+전체) × 칸 표 — 실측 · 당김 · 리그 · 리그 대비."""
    rows = []
    for typ in TYPES + ["전체"]:
        tt = t if typ == "전체" else t[t["구종"] == typ]
        lg = agg(tt, ["타자", "칸"])
        me = agg(tt[tt[team_col] == team], ["타자", "칸"]).reindex(lg.index).fillna(0)
        for (side, cell), L in lg.iterrows():
            m = me.loc[(side, cell)]
            r = {"구종": typ, "타자": side, "칸": int(cell), "칸이름": CELLS[int(cell)], "공": int(m["공"]), "스윙": int(m["스윙"])}
            for name, (col, den) in OUTS.items():
                num = NUM[col]
                n, x = float(m[den]), float(m[num])
                pl = float(L[num] / L[den]) if L[den] > 0 else np.nan
                kk = k[name][0]
                sh = pl if math.isinf(kk) else (x + kk * pl) / (n + kk) if n + kk > 0 else pl
                r.update({name: int(x), f"{name}% 실측": x / n * 100 if n > 0 else np.nan, f"{name}% 당김": sh * 100,
                          f"{name}% 리그": pl * 100, f"{name} 리그 대비": (sh - pl) * 100})
            rows.append(r)
    return pd.DataFrame(rows)


def league_view(t):
    rows = []
    for typ in TYPES + ["전체"]:
        tt = t if typ == "전체" else t[t["구종"] == typ]
        g = agg(tt, ["타자", "칸"]).reset_index()
        g.insert(0, "구종", typ)
        rows.append(g)
    x = pd.concat(rows, ignore_index=True)
    x["칸이름"] = [CELLS[int(c)] for c in x["칸"]]
    return x


# ───────────────────────────────────────────────────────── 시험 — 팀의 칸별 차이가 이어지나
def persist_frame(t, team_col, cut_date, min_n=30):
    """앞 · 뒤 반 시즌 각각, 팀 × 타자 좌우 × 구종 × 칸 단위로 '팀 값 − 그 반 시즌 리그 값' 과 표본오차.
    반환 {결과: (앞 표, 뒤 표)} — `_1_persist.test(…, val="v", n="n", se="se")` 에 그대로."""
    keys = ["타자", "구종", "칸"]
    out = {}
    halves = (t[t["game_date"].astype(str) <= cut_date], t[t["game_date"].astype(str) > cut_date])
    for name, (col, den) in OUTS.items():
        num = NUM[col]
        fr = []
        for h in halves:
            lg = agg(h, keys)[[num, den]].rename(columns={num: "L_num", den: "L_den"})
            tm = agg(h, [team_col] + keys)[[num, den]].reset_index().merge(lg.reset_index(), on=keys)
            tm = tm[tm[den] >= min_n]
            pl = tm["L_num"] / tm["L_den"]
            tm["v"] = (tm[num] / tm[den] - pl) * 100
            tm["n"] = tm[den]
            tm["se"] = np.sqrt(pl * (1 - pl) / tm[den]) * 100
            fr.append(tm.set_index([team_col] + keys)[["v", "n", "se"]])
        out[name] = tuple(fr)
    return out


# ───────────────────────────────────────────────────────── 그림
_POS = {i: (i % 3, 2 - i // 3) for i in range(9)}                         # 안쪽 9칸 (열, 행) — 행 2 = 위


def _draw(ax, vals, counts, vmin, vmax, cmap, fmt, title, center=None):
    """13칸 한 판 — 바깥 네 구석(큰 사각형 넷) 위에 존 9칸. 왼쪽 = 몸쪽."""
    norm = plt.Normalize(vmin, vmax) if center is None else plt.matplotlib.colors.TwoSlopeNorm(center, vmin, vmax)
    cm = plt.get_cmap(cmap)
    for c, (x0, y0) in {9: (-1, 1.5), 10: (1.5, 1.5), 11: (-1, -1), 12: (1.5, -1)}.items():
        v = vals.get(c, np.nan)
        ax.add_patch(Rectangle((x0, y0), 2.5, 2.5, facecolor=cm(norm(v)) if np.isfinite(v) else "#eee", edgecolor="white", lw=1))
        tx, ty = x0 + (0.35 if c in (9, 11) else 2.15), y0 + (2.2 if c in (9, 10) else 0.3)
        ax.text(tx, ty, (fmt.format(v) if np.isfinite(v) else "–") + f"\n{counts.get(c, 0)}", ha="center", va="center", fontsize=6.5)
    for c, (cx, cy) in _POS.items():
        v = vals.get(c, np.nan)
        ax.add_patch(Rectangle((cx, cy), 1, 1, facecolor=cm(norm(v)) if np.isfinite(v) else "#eee", edgecolor="black", lw=0.8))
        ax.text(cx + 0.5, cy + 0.5, (fmt.format(v) if np.isfinite(v) else "–") + f"\n{counts.get(c, 0)}",
                ha="center", va="center", fontsize=7)
    ax.set_xlim(-1, 4); ax.set_ylim(-1, 4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(_safe(title), fontsize=8)


def grid_figure(df, value, count, title, cmap="Reds", fmt="{:.2f}", center=None, vrange=None):
    """구종(행 9 = 8구종 + 전체) × 타자(열 2) 13칸 그림. df = league_view / team_view 결과."""
    fig, axes = plt.subplots(len(TYPES) + 1, 2, figsize=(5.2, 2.5 * (len(TYPES) + 1)))
    v = df[value].replace([np.inf, -np.inf], np.nan)
    if vrange is None:
        vmin, vmax = (float(np.nanpercentile(v, 2)), float(np.nanpercentile(v, 98)))
        if center is not None:
            a = max(abs(vmin - center), abs(vmax - center), 1e-9)
            vmin, vmax = center - a, center + a
    else:
        vmin, vmax = vrange
    for i, typ in enumerate(TYPES + ["전체"]):
        for j, side in enumerate(["우타", "좌타"]):
            s = df[(df["구종"] == typ) & (df["타자"] == side)]
            _draw(axes[i, j], dict(zip(s["칸"], s[value])), dict(zip(s["칸"], s[count].astype(int))),
                  vmin, vmax, cmap, fmt, f"{typ} · {side}", center)
    fig.suptitle(_safe(title + "\n(왼쪽 = 몸쪽 · 칸 안: 값 / 개수)"), fontsize=9)
    fig.tight_layout()
    return fig


# ───────────────────────────────────────────────────────── 5부 — 루킹 삼진(타자 · 시즌별)
def kl_pitches(p):
    """한 시즌 투구 → 투구마다 투구 전 스트라이크(같은 타석 앞 공의 카운트 — 데이터의 카운트는 던진 뒤 값), 존 칸, 스윙 여부,
    타석 끝 표시 · 루킹 삼진(마지막 공이 '스트라이크'(지켜봄) 인 삼진)."""
    q = p.sort_values(["game_id", "pa_no", "pitch_no_in_pa"]).copy()
    q["pre_s"] = q.groupby(["game_id", "pa_no"])["strikes"].shift(1).fillna(0).clip(upper=2)
    last = ~q.duplicated(["game_id", "pa_no"], keep="last")
    core = q["pa_result"].fillna("").str.replace(r"^\S+ : ", "", regex=True)
    pr = q["pitch_result"].fillna("")
    q["pa_end"] = (last & core.ne("")).astype(int)
    q["k"] = (q["pa_end"].astype(bool) & core.str.contains("삼진")).astype(int)
    q["kl"] = (q["k"].astype(bool) & pr.eq("스트라이크")).astype(int)
    q["swing"] = pr.isin(["헛스윙", "파울", "타격", "번트파울", "번트헛스윙"]).astype(int)
    st = q["stance"].astype(str)
    q["side"] = np.where(st.eq("S"), np.where(q["throws"].eq("R"), "L", "R"), st)
    ok = q[["plate_x", "plate_z", "top_sz", "bottom_sz"]].notna().all(axis=1) & q["side"].isin(["L", "R"])
    q["칸"] = -1
    q["존안"] = False
    c, inz = cells(q[ok])
    q.loc[ok, "칸"] = c
    q.loc[ok, "존안"] = inz
    return q


def kl_players(q, team, min_pa=100, labels=None):
    """선수(코드)별 — 타석 · 삼진 · 루킹 삼진 · 2S 도달 · 2S 타석당 루킹 · 2S 존 안 공 지켜봄 · 루킹 삼진 위치 13칸.
    team=None 이면 리그 전체 선수. 소속은 그 시즌 그 팀(타석을 그 팀에서 친 것만)."""
    x = q if team is None else q[q["bat_team"] == team]
    x = x.assign(_c=x["batter_code"].astype(str))
    pa = x[x["pa_end"] == 1]
    two = x[x["pre_s"] >= 2]
    g = pa.groupby("_c").agg(타석=("pa_end", "size"), 삼진=("k", "sum"), 루킹삼진=("kl", "sum"))
    g["2S 도달"] = two.groupby("_c")[["game_id", "pa_no"]].apply(lambda t: len(t.drop_duplicates())).reindex(g.index).fillna(0)
    z2 = two[two["존안"]]
    g["2S 존안 공"] = z2.groupby("_c").size().reindex(g.index).fillna(0)
    g["2S 존안 지켜봄"] = z2[z2["swing"] == 0].groupby("_c").size().reindex(g.index).fillna(0)
    kl = pa[(pa["kl"] == 1) & (pa["칸"] >= 0)]
    cc = kl.groupby(["_c", "칸"]).size().unstack(fill_value=0).reindex(columns=range(13), fill_value=0).reindex(g.index).fillna(0)
    cc.columns = CELLS
    g = g.join(cc.astype(int))
    g = g[g["타석"] >= min_pa].copy()
    g["루킹K%"] = g["루킹삼진"] / g["타석"] * 100
    g["2S 도달%"] = g["2S 도달"] / g["타석"] * 100
    g["2S 타석당 루킹%"] = g["루킹삼진"] / g["2S 도달"].where(g["2S 도달"] > 0) * 100
    g["2S 존안 지켜봄%"] = g["2S 존안 지켜봄"] / g["2S 존안 공"].where(g["2S 존안 공"] > 0) * 100
    out = g[CELLS[9:]].sum(axis=1)
    g["루킹K 중 존밖%"] = out / g[CELLS].sum(axis=1).where(g[CELLS].sum(axis=1) > 0) * 100
    g.insert(0, "선수", [labels.get(c, c) if labels else c for c in g.index])
    return g


def eb_rate(num, den, min_den=100):
    """리그 선수들의 비율로 베타-이항 당기는 세기 k(모멘트) — 반환 (리그 비율, k). 선수 사이 진짜 차이가 없으면 k = inf."""
    m = den >= min_den
    n, x = den[m].astype(float), num[m].astype(float)
    p0 = x.sum() / n.sum()
    v = p0 * (1 - p0)
    c = float(((n ** 2 * (x / n - p0) ** 2).sum() - (n * v).sum()) / (n ** 2 * v).sum())
    return p0, (1 / c if c > 0 else math.inf)


def shrink(num, den, p0, k):
    """(개수 + k · 리그) ÷ (분모 + k). k = inf 면 모두 리그 값."""
    if math.isinf(k):
        return p0 + 0 * num
    return (num + k * p0) / (den + k)


def change_table(T, col_num, col_den, seasons):
    """시즌마다 LG 선수 표(T[시즌]) → 두 시즌 이상 있는 선수의 시즌별 비율과 마지막 두 시즌 차이 ± SE(이항, 두 시즌 독립) · Holm."""
    names = sorted(set().union(*[set(T[s].index) for s in seasons]))
    rows = []
    for c in names:
        r = {"code": c, "선수": next(T[s].loc[c, "선수"] for s in seasons if c in T[s].index)}
        have = [s for s in seasons if c in T[s].index]
        if len(have) < 2:
            continue
        for s in seasons:
            if c in T[s].index:
                r[f"{s} 타석"] = int(T[s].loc[c, col_den]); r[f"{s} %"] = T[s].loc[c, col_num] / T[s].loc[c, col_den] * 100
        a, b = have[-2], have[-1]
        n1, x1, n2, x2 = (float(T[a].loc[c, col_den]), float(T[a].loc[c, col_num]), float(T[b].loc[c, col_den]), float(T[b].loc[c, col_num]))
        p = (x1 + x2) / (n1 + n2)
        se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) * 100 if 0 < p < 1 else np.nan
        d = (x2 / n2 - x1 / n1) * 100
        r.update({"비교": f"{a} → {b}", "차이(%p)": d, "SE": se, "÷SE": d / se if se and se > 0 else np.nan,
                  "p": math.erfc(abs(d / se) / math.sqrt(2)) if se and se > 0 else np.nan})
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        o = t["p"].sort_values().index
        run, holm = 0.0, {}
        for i, j in enumerate(o):
            run = max(run, min(1.0, t.loc[j, "p"] * (len(o) - i)))
            holm[j] = run
        t["Holm p"] = pd.Series(holm)
    return t


def cell_figure(counts, title, ncols=4, share=True):
    """선수(행 이름) × 13칸 개수 표 → 선수마다 13칸 그림(칸 안: 비율 % / 개수). counts 의 열 = CELLS."""
    names = list(counts.index)
    nrows = max(1, math.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.7 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(names):]:
        ax.axis("off")
    for ax, nm in zip(axes, names):
        cnt = counts.loc[nm, CELLS].astype(int)
        tot = max(int(cnt.sum()), 1)
        vals = {i: cnt.iloc[i] / tot * 100 for i in range(13)}
        _draw(ax, vals, {i: int(cnt.iloc[i]) for i in range(13)}, 0, 40, "Purples", "{:.0f}%", f"{nm} ({tot})")
    fig.suptitle(_safe(title + "\n(왼쪽 = 몸쪽 · 칸 안: 그 선수 루킹 삼진 중 비율 / 개수)"), fontsize=9)
    fig.tight_layout()
    return fig


# ───────────────────────────────────────────────────────── 5부 — 루킹 삼진 핫콜드존
def kl_zone(q, team=None, min_pa=1):
    """선수(코드) × 칸 — 2스트라이크에서 그 칸에 온 공(n) · 그중 루킹 삼진(x). team=None 이면 리그 전체 선수.
    2스트라이크에서 스윙 없이 스트라이크 판정 = 루킹 삼진이므로 x = 그 칸에서 지켜보다 당한 수."""
    x = q if team is None else q[q["bat_team"] == team]
    x = x.assign(_c=x["batter_code"].astype(str))
    pa = x[x["pa_end"] == 1].groupby("_c").size()
    keep = set(pa[pa >= min_pa].index)
    t = x[(x["pre_s"] >= 2) & (x["칸"] >= 0) & x["_c"].isin(keep)]
    n = t.groupby(["_c", "칸"]).size().unstack(fill_value=0).reindex(columns=range(13), fill_value=0)
    k = t[t["kl"] == 1].groupby(["_c", "칸"]).size().unstack(fill_value=0).reindex(index=n.index, columns=range(13), fill_value=0)
    return n, k


def kl_zone_k(n, k, min_n=5):
    """칸마다 리그 비율 p 와 당기는 세기 K(선수 × 칸 모멘트, 칸 공통) — τ² = c · p(1 − p), K = 1 / c."""
    p = k.sum() / n.sum().where(n.sum() > 0)
    N, X = n.to_numpy(float), k.to_numpy(float)
    P = np.broadcast_to(p.to_numpy(), N.shape)
    m = (N >= min_n) & (P > 0) & (P < 1)
    v = P * (1 - P)
    c = float(((N ** 2 * (X / np.where(N > 0, N, 1) - P) ** 2)[m].sum() - (N * v)[m].sum()) / (N ** 2 * v)[m].sum())
    return p, (1 / c if c > 0 else math.inf)


def hotcold_figure(panels, p_lg, K, title, ncols=4, vmax=None):
    """panels = [(이름, n 칸 13개, x 칸 13개)] → 핫콜드존. 색 = 당긴 비율 − 리그(%p, 빨강 = 리그보다 많이 당함),
    칸 안 = 실측 % / 당한 수 · 공 수. 첫 판이 '리그' 면 그 판은 리그 값 그대로(회색)."""
    pl = p_lg.to_numpy(float)
    diffs = []
    for nm, n, x in panels:
        n, x = np.asarray(n, float), np.asarray(x, float)
        sh = pl if math.isinf(K) else (x + K * pl) / (n + K)
        diffs.append((sh - pl) * 100)
    vm = vmax or max(1.0, float(np.nanpercentile(np.abs(np.concatenate([d for (nm, *_), d in zip(panels, diffs) if nm != "리그"]) if len(panels) > 1 else [1.0]), 98)))
    norm = plt.matplotlib.colors.TwoSlopeNorm(0.0, -vm, vm)
    cm = plt.get_cmap("RdBu_r")
    nrows = max(1, math.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.7 * ncols, 2.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(panels):]:
        ax.axis("off")
    for ax, (nm, n, x), dv in zip(axes, panels, diffs):
        n, x = np.asarray(n, float), np.asarray(x, float)

        def face(i):
            if nm == "리그":
                return "#dddddd"
            return cm(norm(dv[i])) if n[i] > 0 else "#f3f3f3"

        def txt(i):
            if nm == "리그":
                return f"{pl[i] * 100:.0f}%\n{int(x[i])}/{int(n[i])}"
            return (f"{x[i] / n[i] * 100:.0f}%" if n[i] > 0 else "–") + f"\n{int(x[i])}/{int(n[i])}"
        for c, (x0, y0) in {9: (-1, 1.5), 10: (1.5, 1.5), 11: (-1, -1), 12: (1.5, -1)}.items():
            ax.add_patch(Rectangle((x0, y0), 2.5, 2.5, facecolor=face(c), edgecolor="white", lw=1))
            ax.text(x0 + (0.4 if c in (9, 11) else 2.1), y0 + (2.15 if c in (9, 10) else 0.35), txt(c), ha="center", va="center", fontsize=6)
        for c, (cx, cy) in _POS.items():
            ax.add_patch(Rectangle((cx, cy), 1, 1, facecolor=face(c), edgecolor="black", lw=0.8))
            ax.text(cx + 0.5, cy + 0.5, txt(c), ha="center", va="center", fontsize=6.5)
        ax.set_xlim(-1, 4); ax.set_ylim(-1, 4); ax.set_aspect("equal"); ax.axis("off")
        tot_n, tot_x = int(n.sum()), int(x.sum())
        ax.set_title(_safe(f"{nm}  {tot_x}/{tot_n}"), fontsize=8)
    fig.suptitle(_safe(title + f"\n칸 = 2스트라이크에서 그 칸 공 중 루킹 삼진(실측 % · 당한 수/공 수) · 색 = 당긴 값 − 리그(±{vm:.0f}%p, 빨강 = 많이 당함)"
                 + (" · 당기는 세기 K = inf" if math.isinf(K) else f" · 당기는 세기 K = {K:.0f}개") + " · 왼쪽 = 몸쪽"), fontsize=8)
    fig.tight_layout()
    return fig

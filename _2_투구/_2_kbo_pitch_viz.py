"""
KBO 투구 데이터 시각화

입력: kbo_2026_pitches.csv (또는 pitches/*.csv 합친 DataFrame)
출력: 스트라이크존 로케이션 맵 / 무브먼트 차트 / 투수 프로파일 카드 / 타자 핫존

좌표계(자료) — 계산은 자료 단위 그대로, 그림 · 표는 cm 로 보여 줌(11-05 사용자 "단위 싹다 SI — 길이는 cm", 구속은 km/h)
  plate_x : 포수 시점 좌우 (자료 ft → 그림 cm). 음수=포수 기준 왼쪽
  plate_z : 지면 기준 높이 (자료 ft → 그림 cm)
  pfx_x   : 수평 무브먼트 (자료 inch → 그림 · 표 cm). 음수=포수 기준 왼쪽으로 휨
  pfx_z   : 수직 무브먼트 (자료 inch → 그림 · 표 cm). 양수=덜 떨어짐(라이징)

헛스윙+ (11-16 사용자) — 헛스윙 + 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼 · `_2_popup`). 원래 헛스윙 지표는 그대로 두고 옆에 '+' 지표를 같이 둡니다
  (Whiff+% · Z-Whiff+% · O-Whiff+% · SwStr+% · CSW+% · 헛스윙률+ …, 핫존 metric='whiff_plus', 헛스윙 위치 그림에 빗맞은 타구 표시).
"""

import os

import matplotlib

# 노트북 안이면 인라인 백엔드를 그대로 두고, 스크립트 실행이면 파일 저장용 Agg 로.
def _pick_backend():
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            return          # 노트북/IPython — 백엔드 건드리지 않음
    except Exception:
        pass
    matplotlib.use("Agg")


_pick_backend()

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import _1_namecheck as _nc
import _2_popup as PP

# ---------------------------------------------------------------- 한글 폰트
def setup_font():
    """한글 폰트 자동 탐색. Windows/Mac/Linux 순으로 후보를 훑음."""
    candidates = [
        "Malgun Gothic",        # Windows
        "AppleGothic",          # macOS
        "NanumGothic", "NanumBarunGothic",
        "Noto Sans CJK KR", "Noto Sans KR",
        "Noto Sans CJK JP",     # CJK 통합 폰트 — 한글 포함
        "Source Han Sans KR", "WenQuanYi Zen Hei",
    ]
    have = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in have:
            plt.rcParams["font.family"] = name
            break
    else:
        print("⚠ 한글 폰트를 못 찾음. 제목이 네모로 나오면 폰트 설치 필요")
    plt.rcParams["axes.unicode_minus"] = False


setup_font()

PLATE_HALF = 0.7083          # ft(자료 단위 — 계산용)
BALL_R = 0.1225
FT_CM, IN_CM = 30.48, 2.54   # 11-05 — 그림 · 표에 보여 줄 때만 cm 로

# 구종별 고정 색 — 여러 차트에서 같은 구종이 같은 색으로 보이게
PITCH_COLORS = {
    "직구": "#d62728", "포심": "#d62728", "투심": "#ff7f0e", "싱커": "#ff9896",
    "커터": "#8c564b", "슬라이더": "#1f77b4", "스위퍼": "#17becf",
    "커브": "#2ca02c", "체인지업": "#9467bd", "포크": "#7f7f7f",
    "스플리터": "#7f7f7f", "너클볼": "#bcbd22",
}
DEFAULT_COLOR = "#c7c7c7"


def color_of(pitch_type):
    return PITCH_COLORS.get(pitch_type, DEFAULT_COLOR)


# ------------------------------------------------------------ 타석결과 분류
def classify_pa(text):
    """'정수빈 : 1루수 땅볼 아웃 (...)' -> '땅볼'"""
    if not isinstance(text, str) or not text:
        return ""
    t = text
    if "삼진" in t:
        return "삼진"
    if "볼넷" in t or "4구" in t:
        return "볼넷"
    if "몸에" in t or "사구" in t:
        return "몸맞공"
    if "홈런" in t:
        return "홈런"
    if "3루타" in t:
        return "3루타"
    if "2루타" in t:
        return "2루타"
    if "안타" in t:
        return "안타"
    if "땅볼" in t or "병살" in t:
        return "땅볼"
    if "뜬공" in t or "플라이" in t or "파울플라이" in t:
        return "뜬공"
    if "직선" in t or "라인드" in t:
        return "직선타"
    if "희생" in t:
        return "희생타"
    if "실책" in t:
        return "실책출루"
    return "기타"


SWING_MISS = {"헛스윙"}
CONTACT = {"타격", "파울"}
CALLED_STRIKE = {"스트라이크"}
CALLED_BALL = {"볼"}


def classify_pitch(r):
    """존 안/밖 × 스윙 여부 × 결과 → 8분류"""
    z = r["in_zone"]
    if z == "" or pd.isna(z):
        return "존판정불가"
    z = int(z)
    res = r["pitch_result"]

    if res in SWING_MISS:
        return "존내헛스윙" if z else "유인헛스윙"
    if res in CONTACT:
        return "존내컨택" if z else "유인컨택"
    if res in CALLED_STRIKE:
        return "루킹삼진성" if z else "존밖스트라이크"     # 후자 = 판정 이득
    if res in CALLED_BALL:
        return "존내볼판정" if z else "볼"                 # 전자 = 판정 손해
    return "기타"


def enrich(df):
    """분석용 파생 컬럼 추가.

    투수·타자 이름은 표시이름(코드 기준, 동명이인만 코드 뒷자리)으로 바뀝니다 —
    pitcher_profile / batter_hot_zone / compare 에 동명이인을 넘길 때는
    '이승현(0146)' 처럼 뒷자리를 붙이십시오.
    `count` 는 **투구 전** 카운트입니다 — 수집 데이터의 balls/strikes 는 투구 후
    값이라 타석 안에서 한 칸 밀어 복원합니다(_2_sequencing 과 같은 방식). 투구 후 값을
    그대로 쓰면 '볼카운트별 구종 선택' 이 한 칸 밀리고 4-x·x-3 같은 없는 카운트가 나옵니다.
    """
    d = df.copy()
    d = _nc.attach(d, ("batter", "pitcher"))
    for w in ("batter", "pitcher"):
        if f"{w}_label" in d.columns:
            d[f"{w}_name"] = d[f"{w}_label"]
    d["pa_type"] = d["pa_result"].apply(classify_pa)

    d["is_swing"] = d["pitch_result"].isin(SWING_MISS | CONTACT).astype(int)
    d["is_whiff"] = d["pitch_result"].isin(SWING_MISS).astype(int)
    d["is_popup"] = PP.popup(d).astype(int)                                  # 11-16 — 빗맞은 타구(포수 · 투수 뜬공, 포수 땅볼)
    d["is_whiff_p"] = ((d.is_whiff == 1) | (d.is_popup == 1)).astype(int)   # 헛스윙+ = 헛스윙 + 빗맞은 타구
    d["is_contact"] = d["pitch_result"].isin(CONTACT).astype(int)
    d["is_strike_called"] = d["pitch_result"].isin(CALLED_STRIKE).astype(int)
    d["is_ball_called"] = d["pitch_result"].isin(CALLED_BALL).astype(int)

    # 존 안/밖 (Z=존내, O=존밖). in_zone 이 빈 값이면 NaN
    zi = pd.to_numeric(d["in_zone"], errors="coerce")
    d["zone"] = zi.map({1: "Z", 0: "O"})

    # 존 안/밖 × 스윙 결과
    d["is_z_swing"] = ((d.zone == "Z") & (d.is_swing == 1)).astype(int)
    d["is_o_swing"] = ((d.zone == "O") & (d.is_swing == 1)).astype(int)   # 체이스
    d["is_z_whiff"] = ((d.zone == "Z") & (d.is_whiff == 1)).astype(int)
    d["is_o_whiff"] = ((d.zone == "O") & (d.is_whiff == 1)).astype(int)   # 유인 성공
    d["is_z_whiff_p"] = ((d.zone == "Z") & (d.is_whiff_p == 1)).astype(int)
    d["is_o_whiff_p"] = ((d.zone == "O") & (d.is_whiff_p == 1)).astype(int)
    d["is_z_take"] = ((d.zone == "Z") & (d.is_swing == 0)).astype(int)
    d["is_o_take"] = ((d.zone == "O") & (d.is_swing == 0)).astype(int)

    d["pitch_class"] = d.apply(classify_pitch, axis=1)
    # 투구 전 카운트 복원: 타석 안에서 직전 투구의 결과 카운트. 1구째는 0-0.
    for c in ("pa_no", "pitch_no_in_pa", "balls", "strikes"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    g = d.groupby(["game_id", "pa_no"], sort=False)
    b_pre = g["balls"].shift(1).fillna(0).astype(int).clip(0, 3)
    s_pre = g["strikes"].shift(1).fillna(0).astype(int).clip(0, 2)
    d["count"] = b_pre.astype(str) + "-" + s_pre.astype(str)
    return d.sort_index()


def _rate(a, b):
    return round(a / b * 100, 2) if b else None


def discipline(d, by="pitcher_name", min_pitches=50):
    """존 안/밖으로 가른 스윙·헛스윙 지표.

    Zone%      전체 투구 중 존 통과 비율
    Z-Swing%   존내 공에 스윙한 비율
    O-Swing%   존밖 공에 스윙한 비율 (= 체이스율)
    Z-Whiff%   존내 스윙 중 헛스윙
    O-Whiff%   존밖 스윙 중 헛스윙
    SwStr%     전체 투구 중 헛스윙 (구위 지표)
    CSW%       루킹스트라이크 + 헛스윙 (종합 지표)
    '+' 가 붙은 열(11-16) = 헛스윙 자리에 헛스윙+ (헛스윙 + 빗맞은 타구)
    """
    rows = []
    for key, g in d.groupby(by):
        if len(g) < min_pitches:
            continue
        z = g[g.zone == "Z"]
        o = g[g.zone == "O"]
        zs, os_ = g.is_z_swing.sum(), g.is_o_swing.sum()
        rec = {
            by: key, "투구수": len(g),
            "Zone%": _rate(len(z), len(z) + len(o)),
            "Z-Swing%": _rate(zs, len(z)),
            "O-Swing%": _rate(os_, len(o)),
            "Z-Whiff%": _rate(g.is_z_whiff.sum(), zs),
            "O-Whiff%": _rate(g.is_o_whiff.sum(), os_),
            "Whiff%": _rate(g.is_whiff.sum(), g.is_swing.sum()),
            "SwStr%": _rate(g.is_whiff.sum(), len(g)),
            "CSW%": _rate(g.is_whiff.sum() +
                          ((g.zone == "Z") & (g.is_strike_called == 1)).sum(), len(g)),
            "헛스윙_존내": int(g.is_z_whiff.sum()),
            "헛스윙_존밖": int(g.is_o_whiff.sum()),
            "Z-Whiff+%": _rate(g.is_z_whiff_p.sum(), zs),
            "O-Whiff+%": _rate(g.is_o_whiff_p.sum(), os_),
            "Whiff+%": _rate(g.is_whiff_p.sum(), g.is_swing.sum()),
            "SwStr+%": _rate(g.is_whiff_p.sum(), len(g)),
            "CSW+%": _rate(g.is_whiff_p.sum() +
                           ((g.zone == "Z") & (g.is_strike_called == 1)).sum(), len(g)),
            "빗맞은 타구": int(g.is_popup.sum()),
        }
        if "field_team" in g.columns and by == "pitcher_name":
            rec["팀"] = g.field_team.iloc[0]
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("투구수", ascending=False)


# --------------------------------------------- 헛스윙 로케이션 (존 안/밖 분리)
def whiff_map(d, title="", ax=None):
    """헛스윙만 존 안/밖 색을 갈라서 표시 + 빗맞은 타구(11-16 — 보라 세모 = 빗맞은 타구, 헛스윙+ 의 나머지 몫)."""
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(5.4, 6.2))

    top, bottom = zone_bounds(d)
    draw_zone(ax, top, bottom)

    v = d.dropna(subset=["plate_x", "plate_z"])
    taken = v[v.is_swing == 0]
    ax.scatter(taken.plate_x * FT_CM, taken.plate_z * FT_CM, s=22, color="#dddddd",
               edgecolor="#bbbbbb", linewidth=0.4, zorder=1, label=f"안 침 ({len(taken)})")
    pop = v[v.is_popup == 1] if "is_popup" in v.columns else v.iloc[:0]
    con = v[(v.is_contact == 1) & ~v.index.isin(pop.index)]
    ax.scatter(con.plate_x * FT_CM, con.plate_z * FT_CM, s=42, color="#9ecae1",
               edgecolor="white", linewidth=0.5, zorder=2, label=f"컨택 ({len(con)})")
    ax.scatter(pop.plate_x * FT_CM, pop.plate_z * FT_CM, s=70, marker="^", color="#9467bd",
               edgecolor="black", linewidth=0.6, zorder=3, label=f"빗맞은 타구 ({len(pop)})")

    zw = v[v.is_z_whiff == 1]
    ow = v[v.is_o_whiff == 1]
    ax.scatter(ow.plate_x * FT_CM, ow.plate_z * FT_CM, s=110, marker="X", color="#d62728",
               edgecolor="black", linewidth=0.7, zorder=4,
               label=f"유인 헛스윙 ({len(ow)})")
    ax.scatter(zw.plate_x * FT_CM, zw.plate_z * FT_CM, s=110, marker="X", color="#ff9896",
               edgecolor="black", linewidth=0.7, zorder=4,
               label=f"존내 헛스윙 ({len(zw)})")

    ax.set_xlim(-2.4 * FT_CM, 2.4 * FT_CM)
    ax.set_ylim(-0.3 * FT_CM, 5.2 * FT_CM)
    ax.set_aspect("equal")
    ax.set_xlabel("좌우 (cm) — 포수 시점")
    ax.set_ylabel("높이 (cm)")
    ax.set_title(title or "헛스윙 · 빗맞은 타구 위치", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.15)
    return ax


# ------------------------------------------------------------ 존 그리기
def draw_zone(ax, top=3.4, bottom=1.6, lw=1.6):
    """top · bottom = 자료 단위(ft) — 그림은 cm 로 그림(11-05)."""
    ph, top, bottom = PLATE_HALF * FT_CM, top * FT_CM, bottom * FT_CM
    ax.add_patch(Rectangle((-ph, bottom), ph * 2, top - bottom,
                           fill=False, ec="black", lw=lw, zorder=5))
    # 9분할 보조선
    for i in (1, 2):
        x = -ph + ph * 2 * i / 3
        ax.plot([x, x], [bottom, top], color="black", lw=0.4, alpha=0.35, zorder=5)
        y = bottom + (top - bottom) * i / 3
        ax.plot([-ph, ph], [y, y], color="black", lw=0.4,
                alpha=0.35, zorder=5)
    # 홈플레이트
    ax.plot([-ph, ph, ph, 0, -ph, -ph],
            [v * FT_CM for v in (0.15, 0.15, 0.05, -0.05, 0.05, 0.15)],
            color="black", lw=1.0, alpha=0.6, zorder=5)


def zone_bounds(d):
    top = d["top_sz"].dropna()
    bot = d["bottom_sz"].dropna()
    return (top.mean() if len(top) else 3.4,
            bot.mean() if len(bot) else 1.6)


# ------------------------------------------------- 1. 스트라이크존 로케이션 맵
def strike_zone_map(d, title="", ax=None, by="pitch_type", size=70):
    """투구 위치 산포도. by 컬럼 값별로 색을 나눔."""
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(5.2, 6))

    top, bottom = zone_bounds(d)
    draw_zone(ax, top, bottom)

    v = d.dropna(subset=["plate_x", "plate_z"])
    for key, g in v.groupby(by):
        ax.scatter(g["plate_x"] * FT_CM, g["plate_z"] * FT_CM, s=size, alpha=0.75,
                   color=color_of(key) if by == "pitch_type" else None,
                   edgecolor="white", linewidth=0.6,
                   label=f"{key} ({len(g)})", zorder=3)

    ax.set_xlim(-2.4 * FT_CM, 2.4 * FT_CM)
    ax.set_ylim(-0.3 * FT_CM, 5.2 * FT_CM)
    ax.set_aspect("equal")
    ax.set_xlabel("좌우 (cm) — 포수 시점")
    ax.set_ylabel("높이 (cm)")
    ax.set_title(title or "투구 로케이션", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.15)
    return ax


# ------------------------------------------------------- 2. 무브먼트 차트
def movement_chart(d, title="", ax=None, size=70):
    """pfx_x vs pfx_z. 구종이 뭉치는 정도를 봄."""
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(5.5, 5.5))

    v = d.dropna(subset=["pfx_x", "pfx_z"])
    for key, g in v.groupby("pitch_type"):
        ax.scatter(g["pfx_x"] * IN_CM, g["pfx_z"] * IN_CM, s=size, alpha=0.75,
                   color=color_of(key), edgecolor="white", linewidth=0.6,
                   label=f"{key} ({len(g)})", zorder=3)
        # 구종별 중심점
        ax.scatter(g["pfx_x"].mean() * IN_CM, g["pfx_z"].mean() * IN_CM, s=size * 3,
                   marker="X", color=color_of(key), edgecolor="black",
                   linewidth=1.0, zorder=4)

    ax.axhline(0, color="black", lw=0.8, alpha=0.4)
    ax.axvline(0, color="black", lw=0.8, alpha=0.4)
    lim = max(20, np.nanmax(np.abs(np.r_[v["pfx_x"].values, v["pfx_z"].values])) * 1.15) * IN_CM \
        if len(v) else 20 * IN_CM
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("수평 무브먼트 (cm)")
    ax.set_ylabel("수직 무브먼트 (cm)")
    ax.set_title(title or "무브먼트  (X = 구종 평균)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.15)
    return ax


# ---------------------------------------------------- 3. 투수 프로파일 카드
def pitcher_profile(d, pitcher, save=None):
    """한 투수의 로케이션 + 무브먼트 + 구속분포 + 구종사용률을 한 장에."""
    g = d[d["pitcher_name"] == pitcher]
    if not len(g):
        return None

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1], height_ratios=[1.35, 1],
                          hspace=0.28, wspace=0.25)

    strike_zone_map(g, "로케이션", fig.add_subplot(gs[0, 0]))
    movement_chart(g, "무브먼트", fig.add_subplot(gs[0, 1]))

    # 구속 분포
    ax3 = fig.add_subplot(gs[0, 2])
    sp = g.dropna(subset=["speed_kmh"])
    for key, gg in sp.groupby("pitch_type"):
        ax3.hist(gg["speed_kmh"], bins=12, alpha=0.65, color=color_of(key),
                 label=f"{key} {gg['speed_kmh'].mean():.0f}km/h")
    ax3.set_xlabel("구속 (km/h)")
    ax3.set_ylabel("투구수")
    ax3.set_title("구속 분포", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.15)

    # 구종 사용률
    ax4 = fig.add_subplot(gs[1, 0])
    use = g[g["pitch_type"] != ""]["pitch_type"].value_counts()
    ax4.barh(use.index[::-1], use.values[::-1],
             color=[color_of(k) for k in use.index[::-1]])
    for i, v in enumerate(use.values[::-1]):
        ax4.text(v, i, f" {v} ({v/len(g)*100:.0f}%)", va="center", fontsize=9)
    ax4.set_title("구종 사용", fontsize=12, fontweight="bold")
    ax4.set_xlim(0, use.max() * 1.35 if len(use) else 1)
    ax4.grid(alpha=0.15, axis="x")

    # 볼카운트별 구종 사용률
    ax5 = fig.add_subplot(gs[1, 1:])
    cnt = g[g["pitch_type"] != ""]
    if len(cnt):
        tab = pd.crosstab(cnt["count"], cnt["pitch_type"], normalize="index") * 100
        order = sorted(tab.index, key=lambda c: (int(c[0]), int(c[2]))
                       if c[0].isdigit() else (9, 9))
        tab = tab.loc[order]
        bottom = np.zeros(len(tab))
        for col in tab.columns:
            ax5.bar(tab.index, tab[col], bottom=bottom, color=color_of(col),
                    label=col, width=0.72)
            bottom += tab[col].values
        ax5.set_ylabel("사용률 (%)")
        ax5.set_xlabel("볼카운트 (볼-스트라이크)")
        ax5.set_ylim(0, 100)
        ax5.legend(fontsize=8, ncol=len(tab.columns), loc="upper center",
                   bbox_to_anchor=(0.5, 1.14))
    ax5.set_title("볼카운트별 구종 선택", fontsize=12, fontweight="bold", pad=24)
    ax5.grid(alpha=0.15, axis="y")

    # 헤더
    team = g["field_team"].iloc[0]
    zone_rate = g[g["in_zone"] != ""]["in_zone"].mean() * 100 \
        if (g["in_zone"] != "").any() else float("nan")
    whiff = g["is_whiff"].sum() / g["is_swing"].sum() * 100 if g["is_swing"].sum() else 0
    whiff_p = g["is_whiff_p"].sum() / g["is_swing"].sum() * 100 if g["is_swing"].sum() else 0
    fig.suptitle(
        f"{pitcher}  ({team})   투구 {len(g)}  "
        f"평균 {sp['speed_kmh'].mean():.3f}km/h  최고 {sp['speed_kmh'].max():.0f}  "
        f"존 {zone_rate:.0f}%  헛스윙 {whiff:.0f}%  헛스윙+ {whiff_p:.0f}%",
        fontsize=15, fontweight="bold", y=0.98)

    if save:
        fig.savefig(save, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


# ------------------------------------------------------------ 4. 타자 핫존
def batter_hot_zone(d, batter, metric="contact", save=None, ax=None):
    """존 3x3 격자에 지표를 색으로. metric: contact | whiff | whiff_plus(헛스윙+ ÷ 스윙, 11-16) | swing"""
    g = d[(d["batter_name"] == batter)].dropna(subset=["plate_x", "plate_z"])
    if not len(g):
        return None

    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(5.6, 6.4))

    top, bottom = zone_bounds(g)
    xs = np.linspace(-PLATE_HALF, PLATE_HALF, 4)
    ys = np.linspace(bottom, top, 4)

    grid = np.full((3, 3), np.nan)
    counts = np.zeros((3, 3), dtype=int)
    for i in range(3):          # 위에서 아래로
        for j in range(3):
            cell = g[(g.plate_x >= xs[j]) & (g.plate_x < xs[j+1]) &
                     (g.plate_z >= ys[2-i]) & (g.plate_z < ys[3-i])]
            counts[i, j] = len(cell)
            if not len(cell):
                continue
            if metric in ("whiff", "whiff_plus"):
                sw = cell["is_swing"].sum()
                col = "is_whiff_p" if metric == "whiff_plus" else "is_whiff"
                grid[i, j] = cell[col].sum() / sw * 100 if sw else np.nan
            elif metric == "swing":
                grid[i, j] = cell["is_swing"].mean() * 100
            else:
                grid[i, j] = (cell["pitch_result"] == "타격").mean() * 100

    im = ax.imshow(grid, cmap="RdYlBu_r", vmin=0, vmax=100,
                   extent=[-PLATE_HALF * FT_CM, PLATE_HALF * FT_CM, bottom * FT_CM, top * FT_CM],
                   origin="upper", alpha=0.85, aspect="auto")
    for i in range(3):
        for j in range(3):
            if counts[i, j]:
                cx = (xs[j] + xs[j+1]) / 2
                cy = (ys[2-i] + ys[3-i]) / 2
                ax.text(cx * FT_CM, cy * FT_CM, f"{grid[i,j]:.0f}%\n({counts[i,j]})",
                        ha="center", va="center", fontsize=9, fontweight="bold")

    draw_zone(ax, top, bottom)
    out = g[(g.plate_x.abs() > PLATE_HALF) | (g.plate_z > top) | (g.plate_z < bottom)]
    ax.scatter(out.plate_x * FT_CM, out.plate_z * FT_CM, s=25, color="#888", alpha=0.5, zorder=3)

    ax.set_xlim(-2.2 * FT_CM, 2.2 * FT_CM)
    ax.set_ylim(-0.3 * FT_CM, 5.0 * FT_CM)
    ax.set_xlabel("좌우 (cm) — 포수 시점")
    ax.set_ylabel("높이 (cm)")
    label = {"contact": "인플레이 비율", "whiff": "헛스윙률", "whiff_plus": "헛스윙률+", "swing": "스윙률"}[metric]
    ax.set_title(f"{batter}  {label}  (투구 {len(g)})", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.045, label=label + " (%)")

    if save:
        ax.figure.savefig(save, dpi=130, bbox_inches="tight")
        plt.close(ax.figure)
    return ax


# ------------------------------------------------- 5. 모든 투수 일괄 처리
def pitcher_table(d, min_pitches=30):
    """투수별 요약 지표 테이블. 분류/정렬용."""
    rows = []
    for (name, team), g in d.groupby(["pitcher_name", "field_team"]):
        if len(g) < min_pitches:
            continue
        sp = g.dropna(subset=["speed_kmh"])
        mv = g.dropna(subset=["pfx_x", "pfx_z"])
        z = g[g["in_zone"] != ""]
        use = g[g["pitch_type"] != ""]["pitch_type"].value_counts(normalize=True) * 100
        rows.append({
            "투수": name, "팀": team, "투구수": len(g),
            "경기": g["game_id"].nunique(),
            "평균구속": round(sp["speed_kmh"].mean(), 3) if len(sp) else None,
            "최고구속": sp["speed_kmh"].max() if len(sp) else None,
            "구종수": len(use),
            "주무기": use.index[0] if len(use) else "",
            "주무기비율": round(use.iloc[0], 2) if len(use) else None,
            "존비율": round(z["in_zone"].mean() * 100, 2) if len(z) else None,
            "헛스윙률": _rate(g["is_whiff"].sum(), g["is_swing"].sum()),
            "존내헛스윙률": _rate(g["is_z_whiff"].sum(), g["is_z_swing"].sum()),
            "유인헛스윙률": _rate(g["is_o_whiff"].sum(), g["is_o_swing"].sum()),
            "체이스율": _rate(g["is_o_swing"].sum(), (g["zone"] == "O").sum()),
            "SwStr%": _rate(g["is_whiff"].sum(), len(g)),
            "헛스윙률+": _rate(g["is_whiff_p"].sum(), g["is_swing"].sum()),             # 11-16 — 헛스윙 + 빗맞은 타구
            "존내헛스윙률+": _rate(g["is_z_whiff_p"].sum(), g["is_z_swing"].sum()),
            "유인헛스윙률+": _rate(g["is_o_whiff_p"].sum(), g["is_o_swing"].sum()),
            "SwStr+%": _rate(g["is_whiff_p"].sum(), len(g)),
            "수평무브(cm)": round(mv["pfx_x"].mean() * IN_CM, 3) if len(mv) else None,   # 11-05 — inch → cm
            "수직무브(cm)": round(mv["pfx_z"].mean() * IN_CM, 3) if len(mv) else None,
        })
    return pd.DataFrame(rows).sort_values("투구수", ascending=False)


def render_all_pitchers(d, outdir, min_pitches=30, verbose=True):
    """투구수 기준을 넘는 모든 투수의 프로파일 카드를 PNG로 저장."""
    os.makedirs(outdir, exist_ok=True)
    tab = pitcher_table(d, min_pitches)
    for i, r in enumerate(tab.itertuples(), 1):
        safe = "".join(c for c in r.투수 if c.isalnum() or c in "가-힣")
        path = os.path.join(outdir, f"{r.팀}_{safe}.png")
        pitcher_profile(d, r.투수, save=path)
        if verbose and (i % 20 == 0 or i == len(tab)):
            print(f"  [{i}/{len(tab)}] {r.투수}")
    return tab


# ============================================================
# 노트북 표시용 — 화면에 띄우면서 원하면 PNG도 같이 저장
# ============================================================
def show(fig_or_ax, save=None, dpi=130):
    """차트를 화면에 띄우고, save 경로를 주면 파일로도 남김."""
    fig = getattr(fig_or_ax, "figure", fig_or_ax)
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    plt.show()
    return fig


def look(d, pitcher=None, batter=None, save_dir=None):
    """투수 또는 타자 하나를 화면에 펼쳐 봄.

    save_dir 을 주면 PNG 도 함께 남긴다(보관용).
    """
    def path(kind, name):
        if not save_dir:
            return None
        safe = "".join(c for c in name if c.isalnum())
        return os.path.join(save_dir, f"{kind}_{safe}.png")

    if pitcher:
        g = d[d.pitcher_name == pitcher]
        if not len(g):
            print(f"'{pitcher}' 데이터 없음"); return
        show(pitcher_profile(d, pitcher), path("profile", pitcher))
        show(whiff_map(g, f"{pitcher} — 헛스윙 · 빗맞은 타구 위치"), path("whiff", pitcher))
        print(discipline(d[d.pitcher_name == pitcher],
                         by="pitch_type", min_pitches=20).to_string(index=False))

    if batter:
        g = d[d.batter_name == batter]
        if not len(g):
            print(f"'{batter}' 데이터 없음"); return
        show(batter_hot_zone(d, batter, "whiff"), path("hotzone", batter))
        show(batter_hot_zone(d, batter, "whiff_plus"), path("hotzone_plus", batter))
        show(whiff_map(g, f"{batter} — 스윙 결과"), path("whiff_bat", batter))


def compare(d, names, metric="movement", ncol=3, figsize=(5, 5.6)):
    """여러 투수를 한 화면에 나란히. metric: movement | zone | whiff"""
    names = [n for n in names if (d.pitcher_name == n).any()]
    if not names:
        print("해당 투수 없음"); return
    nrow = (len(names) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, min(ncol, len(names)),
                             figsize=(figsize[0] * min(ncol, len(names)),
                                      figsize[1] * nrow))
    axes = np.atleast_1d(axes).ravel()

    fn = {"movement": movement_chart, "zone": strike_zone_map,
          "whiff": whiff_map}[metric]
    for ax, name in zip(axes, names):
        fn(d[d.pitcher_name == name], name, ax=ax)
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    return fig

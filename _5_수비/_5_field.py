"""
야구장 그림 — 야수 자리별 타구 비율을 구장 위에 칠합니다 (12번 노트북).

네이버 문장은 야수 자리까지만 알려 주므로(좌표 없음) 점이 아니라 자리별 영역으로 그립니다.
그림 좌표 = 홈 (0, 0), 펜스까지 1. 내야가 잘 보이도록 내야를 실제보다 크게 그림
(실제 165ft 까지 → 그림 0.55, 그 뒤 펜스까지 → 0.55 ~ 1).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyBboxPatch, Rectangle
from matplotlib.colors import to_rgba

BG = "#0f1419"
GRASS_A, GRASS_B = "#1d3a29", "#1a3425"
DIRT = "#4d3d2f"
CHALK = "#d9dcd6"
ACCENT = "#ff6a3d"
INK, SUB = "#f5f5f2", "#a3acb6"

IN_EDGE = 0.55          # 내야 · 외야 경계
DIRT_R = 0.50           # 내야 흙 끝


def disp(r_ft):
    """실제 거리(피트) → 그림 반지름."""
    return r_ft / 165 * IN_EDGE if r_ft <= 165 else IN_EDGE + (r_ft - 165) / (400 - 165) * (1 - IN_EDGE)


def fence(deg):
    """그림 반지름으로 본 펜스(좌우 100m · 중앙 122m)."""
    return disp(328 + 72 * np.cos(np.deg2rad(2 * deg)))


def xy(deg, r):
    a = np.deg2rad(90 - deg)
    return r * np.cos(a), r * np.sin(a)


def _arc(a0, a1, r, n=60):
    t = np.linspace(a0, a1, n)
    return [xy(x, fence(x) if r is None else r) for x in t]


def _band(a0, a1, r0, r1):
    return _arc(a0, a1, r0) + _arc(a1, a0, r1)


# 자리별 영역: (갈래, 각도 시작, 끝, 반지름 안, 밖) — 각도 0 = 중견수, - = 3루 쪽
SECTORS = [
    ("3루수", -45, -24, 0.10, IN_EDGE), ("유격수", -24, -4, 0.10, IN_EDGE),
    ("투수", -4, 4, 0.10, 0.33),
    ("2루수", 4, 24, 0.10, IN_EDGE), ("1루수", 24, 45, 0.10, IN_EDGE),
    ("좌익수", -45, -15, IN_EDGE, None), ("중견수", -15, 15, IN_EDGE, None), ("우익수", 15, 45, IN_EDGE, None),
]
LABEL_AT = {"3루수": (-35, 0.40), "유격수": (-14, 0.47), "투수": (0, 0.215), "2루수": (14, 0.47),
            "1루수": (35, 0.40), "좌익수": (-30, 0.77), "중견수": (0, 0.84), "우익수": (30, 0.77)}


def draw_ground(ax):
    """구장 바탕 — 잔디 줄무늬 · 워닝트랙 · 내야 흙 · 베이스 · 파울선."""
    ax.set_facecolor(BG)
    edges = np.linspace(-45, 45, 19)
    for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
        ax.add_patch(Polygon([(0, 0)] + _arc(a0, a1, None), closed=True, lw=0,
                             fc=GRASS_A if i % 2 else GRASS_B, zorder=0))
    t = np.linspace(-45, 45, 120)
    track = [xy(a, fence(a)) for a in t] + [xy(a, fence(a) - 0.035) for a in t[::-1]]
    ax.add_patch(Polygon(track, closed=True, lw=0, fc=DIRT, alpha=0.75, zorder=0.5))
    # 내야 흙(부채꼴) → 내야 잔디(베이스 안쪽 마름모)
    ax.add_patch(Polygon([(0, 0)] + _arc(-45, 45, DIRT_R), closed=True, lw=0, fc=DIRT, zorder=0.6))
    b1, b2, b3 = xy(45, disp(90)), (0, disp(127.3)), xy(-45, disp(90))
    k = 0.86
    ax.add_patch(Polygon([(0, 0.05), (b1[0] * k, b1[1] * k + 0.02), (0, b2[1] - 0.03),
                          (b3[0] * k, b3[1] * k + 0.02)], closed=True, lw=0, fc=GRASS_A, zorder=0.7))
    ax.plot([0, b1[0], b2[0], b3[0], 0], [0, b1[1], b2[1], b3[1], 0], color=CHALK, lw=0.8, alpha=0.6, zorder=2.9)
    ax.add_patch(Circle((0, disp(60.5)), 0.03, fc=DIRT, lw=0, zorder=0.8))
    ax.add_patch(Circle((0, 0), 0.045, fc=DIRT, lw=0, zorder=0.8))
    for a in (-45, 45):
        x, y = xy(a, fence(a))
        ax.plot([0, x], [0, y], color=CHALK, lw=1.3, zorder=3, solid_capstyle="round")
    for (x, y) in (b1, b2, b3):
        ax.add_patch(Rectangle((x - 0.009, y - 0.009), 0.018, 0.018, fc=CHALK, lw=0, zorder=3))
    ax.add_patch(Polygon([(-0.009, 0.004), (0.009, 0.004), (0.009, -0.004), (0, -0.012), (-0.009, -0.004)],
                         fc=CHALK, lw=0, zorder=3))


def draw_field(ax, share, title=None, sub=None, vmax=None, accent=ACCENT, scale=1.0):
    """share = {갈래: 비율 0~1}. 많이 간 자리일수록 진한 색 · 큰 숫자."""
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-0.76, 0.76); ax.set_ylim(-0.06, 1.16)
    draw_ground(ax)
    vmax = vmax or max(share.values() or [1])
    r, g, b, _ = to_rgba(accent)
    for name, a0, a1, r0, r1 in SECTORS:
        v = min(share.get(name, 0.0) / vmax, 1.0)
        ax.add_patch(Polygon(_band(a0, a1, r0, r1), closed=True, fc=(r, g, b, 0.82 * v ** 1.3),
                             ec=(1, 1, 1, 0.16), lw=0.7, zorder=1.5))
    for name, (deg, rad) in LABEL_AT.items():
        v = share.get(name, 0.0)
        x, y = xy(deg, rad)
        small = name == "투수"
        w, h = (0.105, 0.075) if small else (0.15, 0.095)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.025",
                                    fc=(0.06, 0.08, 0.10, 0.80), ec=(1, 1, 1, 0.14), lw=0.6, zorder=4))
        ax.text(x, y + h * 0.14, f"{v * 100:.0f}%", ha="center", va="center", color=INK,
                fontsize=(10 if small else 14) * scale, weight="bold", zorder=5)
        ax.text(x, y - h * 0.28, name, ha="center", va="center", color=SUB,
                fontsize=(6.5 if small else 7.5) * scale, zorder=5)
    if title:
        ax.text(-0.74, 1.14, title, ha="left", va="top", color=INK, fontsize=13 * scale, weight="bold")
    if sub:
        ax.text(-0.74, 1.075, sub, ha="left", va="top", color=SUB, fontsize=8.5 * scale)


def new_figure(n, width=6.0, height=5.4):
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), facecolor=BG, squeeze=False)
    return fig, axes[0]

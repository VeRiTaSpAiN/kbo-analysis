"""
보여 주는 소수 자리 통일 (2026-11-14 사용자)
==========================================
- KBO 에 있는 기록은 KBO 대로 — 타율 · 출루율 · 장타율 · OPS · 승률 = 셋째 자리, 평균자책 · WHIP = 둘째 자리, 게임차 = 첫째 자리,
  이닝은 ⅓ 표기 그대로. (이 값들은 만드는 곳에서 이미 기록 규칙대로 반올림해 둠 — 여기서는 그 자리를 그대로 보여 줌)
- `%` 칸은 **둘째 자리**(0.00 %).
- 그 밖의 소수는 **셋째 자리**.
- 반올림은 기록 규칙처럼 5 는 올림.
- 개수처럼 정수만 든 칸은 정수로.

이 파일은 **보여 줄 때만** 자리를 맞춥니다 — 계산하는 값과 저장하는 CSV 는 그대로입니다.
노트북 첫 셀의 `import _digits; _digits.install()` 한 줄이 켭니다(여러 번 불러도 한 번만).

칸마다 자리를 정하는 순서 (`digits`)
----------------------------------
1. 표에 `pct(표)` 로 표시해 둔 것(칸 이름에 % 가 없는 백분율 표) → 2
2. 칸 이름에 `%` → 2
3. 칸 이름이 '이닝' · 'IP' → 손대지 않음
4. 칸 이름에 평균자책 · ERA · 방어율 · WHIP → 2,  게임차 · 승차 → 1
   구속(구속 · km/h · speed) → 1 (00.0 km/h),  무브먼트(무브 · pfx · cm · 가로 · 세로) → 2 (00.00) — 11-14 사용자
5. 칸 이름이 '…률' · '…율' · '…비율' · '…비중' 으로 끝나고 값이 1 을 넘음(백분율로 적은 칸) → 2
6. 나머지 → 3

아주 작은 값만 든 칸(가장 큰 절댓값이 0.01 보다 작음 — 브라이어 · 제곱오차 차이 같은 시험 값)은 셋째 자리로 자르면
전부 0.000 이 되므로 손대지 않습니다.
"""

import math
import re

KBO2 = re.compile(r"평균자책|ERA|방어율|WHIP")
KBO1 = re.compile(r"게임차|승차")
SPEED = re.compile(r"구속|km/?h|speed", re.I)          # 11-14 사용자 — 구속 = 00.0 km/h
MOVE = re.compile(r"무브|pfx|cm|^(?:가로|세로)", re.I)    # 11-14 사용자 — 무브먼트 = 00.00
RAW = {"이닝", "IP"}
KBO3 = re.compile(r"(타율|출루율|장타율|승률)$")
RATE = re.compile(r"(률|율|비율|비중)$")
TINY = 0.01
_ON = False


def _txt(name):
    if isinstance(name, tuple):
        return " ".join(str(x) for x in name)
    return "" if name is None else str(name)


def digits(name, vmax=None):
    """칸 이름(과 그 칸의 가장 큰 절댓값) → 보여 줄 소수 자리. None = 손대지 않음."""
    s = _txt(name)
    if "%" in s:
        return 2
    if s.strip() in RAW:
        return None
    if KBO2.search(s):
        return 2
    if KBO1.search(s):
        return 1
    if SPEED.search(s):
        return 1
    if MOVE.search(s.strip()):
        return 2
    if vmax is not None and vmax > 1 and RATE.search(s.strip()) and not KBO3.search(s.strip()):
        return 2
    return 3


def half_up(x, d):
    """d 자리까지 — 5 는 올림(파이썬 round 는 짝수 쪽으로 감)."""
    k = 10 ** d
    return math.copysign(math.floor(abs(x) * k + 0.5 + 1e-9) / k, x)


def text(x, d):
    v = half_up(float(x), d)
    return f"{0.0 if v == 0 else v:.{d}f}"


def rate(x, d=2):
    """숫자 하나를 d 자리로(5 는 올림) — 글 안에 넣을 때."""
    try:
        return half_up(float(x), d)
    except (TypeError, ValueError):
        return x


def pct(obj, d=2):
    """칸 이름에 % 가 없는 백분율 표(교차표 등)를 '모든 칸 d 자리' 로 표시해 돌려줌."""
    try:
        obj.attrs["digits"] = d
    except Exception:
        pass
    return obj


def _is_float(v):
    return isinstance(v, float) or (hasattr(v, "dtype") and getattr(v.dtype, "kind", "") == "f" and getattr(v, "ndim", 1) == 0)


def _maker(name, col, na_rep, forced=None):
    """칸 하나의 글자 만들기 함수(없으면 None = pandas 가 하던 대로)."""
    import numpy as np
    kind = getattr(col.dtype, "kind", "O")
    if kind == "f":
        vals = col.to_numpy(dtype=float, na_value=np.nan)
        obj = False
    elif kind == "O":
        fl = [float(v) for v in col if _is_float(v)]
        if not fl:
            return None
        vals = np.asarray(fl, dtype=float)
        obj = True
    else:
        return None
    ok = vals[np.isfinite(vals)]
    if not len(ok):
        return None
    vmax = float(np.abs(ok).max())
    whole = bool(np.all(ok == np.round(ok))) and vmax < 1e15
    d = forced if forced is not None else digits(name, vmax)
    if d is None or (not whole and 0 < vmax < TINY and forced is None):
        return None

    def f(v):
        if not _is_float(v):
            return v if isinstance(v, str) else (na_rep if v is None else str(v))
        v = float(v)
        if math.isnan(v):
            return na_rep
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if whole and not obj:
            return str(int(v))
        return text(v, d)
    return f


def frame_formatters(frame, na_rep="NaN"):
    forced = frame.attrs.get("digits") if isinstance(getattr(frame, "attrs", None), dict) else None
    per = forced if isinstance(forced, dict) else {}
    forced = forced if isinstance(forced, int) else None
    out = {}
    if not frame.columns.is_unique:
        return out
    for c in frame.columns:
        f = _maker(c, frame[c], na_rep, per.get(c, forced))
        if f is not None:
            out[c] = f
    return out


def install():
    """pandas 가 표 · 열을 글자로 바꾸는 곳(화면 표시 · print · to_string · to_html)에 자리 규칙을 얹음. CSV 저장은 그대로."""
    global _ON
    if _ON:
        return
    import pandas.io.formats.format as F

    df_init = F.DataFrameFormatter.__init__

    def _df_init(self, frame, *a, **k):
        if not a and not k.get("formatters") and k.get("float_format") is None:
            try:
                fm = frame_formatters(frame, k.get("na_rep", "NaN"))
                if fm:
                    k["formatters"] = fm
            except Exception:
                pass
        df_init(self, frame, *a, **k)

    F.DataFrameFormatter.__init__ = _df_init

    sr_init = F.SeriesFormatter.__init__

    def _sr_init(self, series, *a, **k):
        if not a and k.get("float_format") is None:
            try:
                forced = series.attrs.get("digits")
                f = _maker(series.name, series, k.get("na_rep", "NaN"), forced if isinstance(forced, int) else None)
                if f is not None and getattr(series.dtype, "kind", "O") == "f":
                    k["float_format"] = f
            except Exception:
                pass
        sr_init(self, series, *a, **k)

    F.SeriesFormatter.__init__ = _sr_init
    _ON = True

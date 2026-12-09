"""
여러 경기를 동시에 — 경기끼리 독립인 긴 계산을 CPU 코어 수만큼 나눠 돌림 (2026-10-21 사용자)
===========================================================================================
  season_lineups  3번 9 · 10부 — `_4_pen_pick.season_lineups` 와 같은 계산 · 같은 저장(이름 · 열쇠 · 값).
                  단 자리 자격으로 9자리를 못 채우는 경기만 그날 실제 선발 자리를 더함(10-22 사용자, `_lineup_one`)
  stage_replay    5번 10부 (2) — `_4_ps_rule.stage_replay` 와 같은 계산 · 같은 표(줄 순서까지). cache_dir 를 주면 경기마다 저장(10-22)
  replay          5번 3 · 6 · 8부 — `_4_ps_replay.replay` 와 같은 계산 · 같은 표(새 타자 규칙 `bat_rule` 안에서도)(10-22)
  cached_parallel 경기(판)마다 `SS.cached` 로 저장하는 원래 함수를 고치지 않고 그대로 동시에(10-22) — 3번 7 · 8부, 8번 거울,
                  4번 12부(판), 5번 12부(`_4_ps_review.season_review` — `SC.schedule_run` 과 같은 계산을 경기마다 저장)
  split_games     3번 8부 (2) ① — 경기끼리 독립이고 난수 없는 원래 함수(`_4_base_runs.season_base_runs`)를 경기 목록 조각으로 나눠 동시에,
                  조각 표를 원래 순서로 이어 붙임(10-22)
  mc_compare      3번 9부 — `_4_pen_pick.mc_compare` 의 라인업 네 가지를 동시에(라인업마다 같은 seed 로 새로 굴림 → 같은 표)(10-22)

결과가 같은 이유
  - 경기 하나는 그 경기 전날까지의 기록만 씀 — 앞 경기의 계산 결과를 이어받지 않음.
  - 난수가 있는 계산(5번)은 경기마다 seed(경기 표 색인)로 새 난수를 만들므로 어느 프로세스 · 어떤 순서로 돌려도 같은 난수.
    3번 10부(마르코프 정확 계산)는 난수가 없음.
  - 저장 열쇠 · 저장 이름 · 표 순서는 하나씩 돌리는 원래 함수와 똑같이 만듦 → 이미 저장한 경기는 그대로 읽고,
    동시 계산으로 저장한 경기는 원래 함수로 돌려도 그대로 읽힘(서로 섞어 써도 됨).
  - 3번 10부: 노트북의 RR_OF · X_OF(lambda)는 다른 프로세스로 넘길 수 없어서 일하는 쪽이 같은 식으로 다시 만듦 →
    시작할 때 첫 경기 하나로 노트북 함수와 값이 같은지(직렬화 바이트 비교) 확인하고, 다르면 동시 계산을 하지 않고
    원래 함수로 하나씩 돌림(노트북 식을 고쳤는데 여기를 안 고친 경우를 막음).
  - 행렬 곱의 numpy 스레드 수가 하나씩 돌릴 때와 달라 소수 15째 자리가 다를 수는 있음(순위가 바뀌는 건 기대득점이
    그 자리까지 똑같을 때뿐).

동시 개수 = min(논리 프로세서 − 2, (남은 메모리 − 1.5GB) ÷ 하나당 메모리, 계산할 경기 수) — `_3_opp_parallel` 와 같은 규칙.
하나당 메모리(10-22 실측, 리눅스 시험): 3번 10부 약 0.61GB → 0.75GB 로 잡음(사용자 10-22) · 5번 10부 (2) 최대 1.34GB(LG 최적 9명) → 1.5GB.
윈도우 주피터(spawn)에서 돌도록 일하는 함수는 모두 이 파일 안에 있고, 큰 재료는 임시 파일 하나로 한 번만 넘김.
중단(■)하면 남은 경기는 취소하고 돌던 프로세스도 끝냄 — 끝난 경기는 이미 저장돼 다시 돌리면 이어서 계산.
pool_slim(11-19) `_pool` 과 같고 SEA · S 는 자식이 쓰는 칸만 넘김(7번 6 · 7부 — 자식 메모리 줄이기). 빠진 칸을 자식이 쓰면
                전체 재료 파일에서 채움 — 결과는 늘 같음.
날짜 재료 따로(11-19 (2)) `cached_parallel(swaps=…)` · `season_lineups` — 날짜 재료(선수 벡터 · 주루 · 개인 값)를 부모가 날짜마다 한 번만 만들어
                임시 폴더에 두고, 경기를 굴리는 자식은 시즌 재료에서 `MAT_DROP` 칸을 뺀 것만 가짐(자식 1.62 → 0.77GB 실측 · 저장 파일은 바이트까지 같음).
                날짜 재료가 없거나 재료가 바뀌었으면 자식이 전체 재료로 원래대로 계산. 동시 개수는 실제 자식 메모리(`MAT_SLIM_GB` · `MAT_FULL_GB`)로 정함.
"""

import functools
import hashlib
import os
import pickle
import tempfile
import threading
import time

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
RESERVE_GB = 1.5          # 윈도우 · 노트북 · 다른 프로그램 몫으로 남길 메모리


# ============================================================ 동시 개수 · 프로세스 묶음
def avail_gb():
    """지금 남은 메모리(GB). 못 재면 None — `_3_opp_parallel._avail_gb` 와 같음."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS(); m.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 1e9
        except Exception:
            return None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except Exception:
        return None
    return None


def auto_workers(n_tasks, per_worker_gb):
    """(동시 개수, 설명)."""
    cores = os.cpu_count() or 1
    by_cpu = max(1, cores - 2)
    av = avail_gb()
    by_mem = max(1, int((av - RESERVE_GB) // per_worker_gb)) if av is not None else by_cpu
    n = max(1, min(by_cpu, by_mem, n_tasks))
    why = (f"논리 프로세서 {cores}개 → 최대 {by_cpu} · 남은 메모리 "
           + (f"{av:.1f}GB → 최대 {by_mem}" if av is not None else "모름")
           + f" (하나당 약 {per_worker_gb:g}GB, {RESERVE_GB:g}GB 남김)")
    return n, why


def _pool(fn, tasks, nw, payload, on_done, feeder=None):
    """tasks 를 nw 개 프로세스(spawn)로. payload(큰 재료)는 임시 파일 하나로 — 프로세스마다 한 번 읽음.
    on_done(task, 결과) 를 끝나는 순서대로 부름.
    feeder(11-27, 8번 ② A) = 일을 조금씩 더 내주는 반복자(한 번에 일 목록 하나) — 부모가 다음 일의 재료를 만드는 동안 먼저 맡긴 일은 일꾼이 계산.
    None 이면 예전과 같음(처음에 전부 맡김)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    nthr = max(1, max(1, (os.cpu_count() or 1) - 2) // nw)
    fd, path = tempfile.mkstemp(prefix="kbo_par_", suffix=".pkl")
    with os.fdopen(fd, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    child_env = dict({v: str(nthr) for v in _THREAD_VARS}, PYTHONDONTWRITEBYTECODE="1")
    old = {v: os.environ.get(v) for v in child_env}
    os.environ.update(child_env)                     # 자식: numpy 스레드 nthr 개 · .pyc 안 만듦
    try:
        ex = ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(path,))
        try:
            futs = {ex.submit(fn, t): t for t in tasks}
            seen = set()
            if feeder is not None:
                it = iter(feeder)
                while True:                              # 부모가 재료를 하나 만들 때마다 — 그 재료로 굴릴 수 있게 된 일을 맡기고, 그새 끝난 일을 거둠
                    for v, x in old.items():             # 부모가 재료를 만드는 동안은 부모의 원래 환경 변수(스레드 수)로 — 예전에 재료를 만들던 때와 같게(11-27 검토)
                        if x is None:
                            os.environ.pop(v, None)
                        else:
                            os.environ[v] = x
                    try:
                        more = next(it)
                    except StopIteration:
                        break
                    finally:
                        os.environ.update(child_env)     # 일꾼을 띄울 때는 다시 자식용 값
                    for t in more:
                        futs[ex.submit(fn, t)] = t
                    for f in [f for f in futs if f not in seen and f.done()]:
                        seen.add(f)
                        on_done(futs[f], f.result())
            for f in as_completed([f for f in futs if f not in seen]):
                on_done(futs[f], f.result())
        except BaseException:
            procs = list((getattr(ex, "_processes", None) or {}).values())
            ex.shutdown(wait=False, cancel_futures=True)
            for p_ in procs:
                try:
                    p_.terminate()
                except Exception:
                    pass
            raise
        ex.shutdown(wait=True)
    finally:
        for v, x in old.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x
        try:
            os.remove(path)
        except OSError:
            pass
    return nthr


_P = {}                                              # 자식 프로세스의 재료(_init 이 채움)


def _init(path):
    import sys
    sys.dont_write_bytecode = True
    with open(path, "rb") as f:
        _P.update(pickle.load(f))


# ============================================================ 11-19 자식 재료 줄이기(사용자 「메모리 줄이자」)
# 7번 6 · 7부 자식 하나 1.07GB(11-18 실측) 의 대부분 = 자식이 안 쓰는 SEA 칸(타석표 pa · pa_m, 지난 시즌 표 prior · prior_more_m …,
# 묶음 기준점 gb — 2026-03-28 리허설 재료로 직렬화 347MB 중 346MB). 남길 칸 = 클라우드 추적(11-19)으로 `_4_live_ind.play` ·
# `_4_live_pen.opening_lineup` 이 자식에서 읽는 칸 + 작은 칸. S 는 cur(그 시즌 타석표)만 안 씀.
SEA_KEEP = ("season", "prior_season", "cfg", "E", "T", "q", "pull", "hb", "hp", "hb0", "names", "pos_codes", "pseq")   # 11-26 hb0 = "S" 로 바꾸기 전 손 표(선 쪽 고정 · hb0 는 날짜 재료 V 에도 실려 감)
S_KEEP = ("V", "H", "pl", "freq")
_FULL = {}                                            # 자식 — 전체 재료(빠진 칸을 처음 쓸 때만 읽음)
_MISSED = set()                                       # 자식 — 줄인 재료에 없어 전체에서 채운 칸 이름
_ARMED = set()


def _full_of(path):
    if not path:
        return None
    if path not in _FULL:
        with open(path, "rb") as f:
            _FULL[path] = pickle.load(f)
    return _FULL[path]


def _slim_getattr(self, k):
    """줄인 SEA 에 없는 칸 — 전체 재료 파일에서 채움(자식에서만 클래스에 붙임). 전체에도 없으면 원래처럼 AttributeError."""
    d = object.__getattribute__(self, "__dict__")
    path = d.get("_par_full")
    if path is None or k.startswith("__"):
        raise AttributeError(k)
    v = getattr(_full_of(path)["SEA"], k)
    d[k] = v
    _MISSED.add(f"SEA.{k}")
    return v


class SlimS(dict):
    """줄인 S — 없는 칸을 읽으면 전체 재료 파일에서 채움."""

    def __missing__(self, k):
        full = _full_of(self.__dict__.get("_par_full"))
        if full is None or k not in full["S"]:
            raise KeyError(k)
        v = full["S"][k]
        self[k] = v
        _MISSED.add(f"S[{k!r}]")
        return v

    def get(self, k, d=None):
        try:
            return self[k]
        except KeyError:
            return d

    def __contains__(self, k):
        return dict.__contains__(self, k) or k in self.__dict__.get("_keys", ())


def _can_hook(cls):
    return not any("__getattr__" in c.__dict__ for c in cls.__mro__)


def _arm():
    """자식 — 줄인 SEA 의 클래스에 `_slim_getattr` 를 붙임(한 번)."""
    for v in _P.values():
        d = getattr(v, "__dict__", None)
        if isinstance(d, dict) and "_par_full" in d and not isinstance(v, dict):
            cls = type(v)
            if cls not in _ARMED and _can_hook(cls):
                cls.__getattr__ = _slim_getattr
            _ARMED.add(cls)


def _slim_task(fn, t):
    _arm()
    return fn(t), sorted(_MISSED)


def pool_slim(fn, tasks, nw, payload, on_done, sea_keep=SEA_KEEP, s_keep=S_KEEP):
    """`_pool` 과 같고 payload 의 "SEA"(시즌 재료) · "S"(그날 상태 dict) 는 자식이 쓰는 칸만(sea_keep · s_keep) 넘김(11-19).
    전체 SEA · S 는 따로 임시 파일 하나 — 자식이 빠진 칸을 쓰면 그 파일을 읽어 채움(결과는 늘 같고 그 자식 메모리만 예전만큼).
    on_done(task, 결과) 는 `_pool` 과 같음. 반환 dict(thr = 자식 numpy 스레드, full_mb · slim_mb = 직렬화 크기, missed = 전체에서 채운 칸)."""
    sea, S = payload.get("SEA"), payload.get("S")
    p2 = dict(payload)
    fd, full = tempfile.mkstemp(prefix="kbo_full_", suffix=".pkl")
    missed = set()
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump({"SEA": sea, "S": S}, f, protocol=4)
        if sea is not None and hasattr(sea, "__dict__") and _can_hook(type(sea)):
            o = object.__new__(type(sea))
            o.__dict__.update({k: v for k, v in vars(sea).items() if k in sea_keep})
            o.__dict__["_par_full"] = full
            p2["SEA"] = o
        if type(S) is dict:
            o = SlimS({k: S[k] for k in s_keep if k in S})
            o._par_full, o._keys = full, tuple(S)
            p2["S"] = o
        info = {"full_mb": os.path.getsize(full) / 1e6,
                "slim_mb": len(pickle.dumps({k: p2[k] for k in ("SEA", "S") if k in p2}, protocol=4)) / 1e6}

        def _done(t, r):
            missed.update(r[1])
            on_done(t, r[0])
        info["thr"] = _pool(functools.partial(_slim_task, fn), tasks, nw, p2, _done)
    finally:
        try:
            os.remove(full)
        except OSError:
            pass
    info["missed"] = sorted(missed)
    return info


# ============================================================ 11-19 (2) 날짜 재료 따로(사용자 「날짜 재료 따로」)
# 3번 7 · 8 · 10부 · 7번 9부 · 8번 3부(`cached_parallel(swaps=…)` · `season_lineups`)의 자식 하나 = 1.62GB(11-19 실측, 가정 0.75GB) —
# 대부분 = 날짜 재료(선수 벡터 `SEA.state` · 주루 `RR_of` · 개인 값 `X_of`)를 만드는 데만 쓰는 시즌 재료(pa_m · 지난 시즌 표 · 묶음 기준점 · PAX · OPS).
# 같은 날 경기는 날짜 재료가 같은데 경기마다 · 부마다 다시 만들었음(한 번 6 ~ 7초).
#   ① 날짜 재료를 날짜마다 한 번만 만들어 임시 폴더에 둠(`_mat_build` — 부모가 하나씩: 하나씩 돌릴 때와 글자 그대로 같은 재료)
#   ② 경기를 굴리는 자식에게는 시즌 재료에서 MAT_DROP 칸을 뺀 것(`_slim_sea`)과 날짜 재료를 읽는 RR_of · X_of(`MatRR` · `MatX`)를 넘김
#   ③ 날짜 재료가 없거나 · 뺀 칸을 자식이 쓰거나 · 시즌 재료 / S 가 바뀌어 있으면 전체 재료 파일을 읽어 원래대로 계산(결과는 늘 같고 그 자식 메모리만 예전만큼)
#   ④ 부를 때마다 첫 경기 날짜를 부모가 원래 식으로 계산해 날짜 재료 파일과 견줌 — 다르면 날짜 재료를 안 쓰고 예전 방식으로
# 날짜 재료는 같은 재료(시즌 재료의 칸들 · 설정(MY_TEAM 빼고) · 주루 기회 · 주루 무게 · 모듈 파일)면 부 · 팀이 달라도 다시 씀(`_mat_fp`).
# 실측(11-19, 2026-07-03 한 경기 · 3번 7부 5,000번): 자식 1.62 → 0.76GB · 저장 파일은 바이트까지 같음.
MAT_DROP = ("pa_m", "prior_m", "prior2_m", "prior_more_m", "prior_more", "gb", "pa_f", "prior_f", "prior2_f")   # 경기를 굴리는 자식에게 안 넘기는 시즌 재료 칸(날짜 재료를 만들 때만 씀)
MAT_FULL_GB = 1.7        # 시즌 재료를 다 가진 자식 하나(날짜 재료를 못 쓸 때의 자식) — 11-19 실측 1.62 ~ 1.67GB
MAT_SLIM_GB = 0.85       # 줄인 재료로 경기를 굴리는 자식 하나 — 11-19 실측 0.46 ~ 0.80GB(3번 7부 5,000번 0.77 ~ 0.80)
_MATS = {}               # 부모 — {지문: {"dir" 임시 폴더, "full" 전체 재료 파일, "refs" 재료(지문의 id 가 다시 쓰이지 않게 잡아 둠)}}
_MAT_LAST = {}           # 자식 — 마지막으로 읽은 날짜 재료 {(폴더, 날짜): {"SX": bytes, "RR": bytes}}
_MAT_PAIR = {}           # 자식 — `state` 가 돌려준 S 와 같은 파일에서 나온 X {id(S): (S, X, S 지문)}
_SLIM_CLS = {}
_MAT_SWEPT = []


def _peak_gb():
    """이 프로세스가 쓴 메모리 최대(GB) — 못 재면 None."""
    try:
        import psutil
        m = psutil.Process().memory_info()
        return float(getattr(m, "peak_wset", m.rss)) / 1e9
    except Exception:
        return None


def _deep_eq(a, b):
    """두 값이 같은가 — 직렬화 바이트가 같으면 같음, 다르면 속을 하나씩(다른 프로세스에서 만든 값은 바이트가 달라도 값이 같을 수 있음)."""
    try:
        if pickle.dumps(a, protocol=4) == pickle.dumps(b, protocol=4):
            return True
    except Exception:
        pass
    import numpy as np
    import pandas as pd
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a) == set(b) and all(_deep_eq(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_deep_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, (set, frozenset)):
        return a == b
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype == object:
            return all(_deep_eq(x, y) for x, y in zip(a.ravel().tolist(), b.ravel().tolist()))
        return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, (pd.DataFrame, pd.Series, pd.Index)):
        return bool(a.equals(b))
    if isinstance(a, float):
        return a == b or (a != a and b != b)
    if isinstance(a, np.generic):
        return bool(a == b) or bool(a != a and b != b)
    da, db = getattr(a, "__dict__", None), getattr(b, "__dict__", None)
    if isinstance(da, dict) and isinstance(db, dict):
        return _deep_eq(da, db)
    try:
        return bool(a == b)
    except Exception:
        return False


def _dig(S):
    return hashlib.md5(pickle.dumps(S, protocol=4)).digest()


def _cfg_sig(cfg):
    """설정 지문 — MY_TEAM 은 뺌(날짜 재료는 어느 팀 기준인지와 무관, 부를 때마다 첫 날짜로 확인)."""
    if not isinstance(cfg, dict):
        return repr(cfg)
    return repr(sorted((str(k), repr(v)) for k, v in cfg.items() if k != "MY_TEAM"))


def _mat_file(mdir, date):
    return os.path.join(mdir, "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(date)) + ".mat")


def _mat_calc(SEA, rr, xo, date):
    """그 날짜 재료 — 자식이 경기마다 하던 계산 그대로(`SEA.state` → `RR_of` → `X_of`)."""
    S = SEA.state(date)
    RR = rr(date)
    X = xo(date, S)
    return S, RR, X


def _mat_write(mdir, date, S, RR, X):
    path = _mat_file(mdir, date)
    with open(path + ".tmp", "wb") as f:
        pickle.dump({"SX": pickle.dumps((S, X), protocol=4), "RR": pickle.dumps(RR, protocol=4)}, f, protocol=4)
    os.replace(path + ".tmp", path)


def _mat_read(mdir, date):
    """그 날짜 재료 파일 내용(없으면 None) — 마지막 한 날짜는 기억."""
    key = (mdir, str(date))
    if key not in _MAT_LAST:
        if not mdir:
            return None
        path = _mat_file(mdir, date)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            v = pickle.load(f)
        _MAT_LAST.clear()
        _MAT_LAST[key] = v
    return _MAT_LAST[key]


def _slim_same(self):
    """줄인 시즌 재료가 만들 때 그대로인가 — 설정(MY_TEAM 빼고)이 같고 칸이 바뀌거나 늘거나 줄지 않았나(games · state 는 봐줌)."""
    d = self.__dict__
    if _cfg_sig(d.get("cfg")) != d.get("_mat_cfg"):
        return False
    ids = d.get("_mat_ids") or {}
    n = 0
    for k, v in d.items():
        if k in ("games", "cfg", "state") or k.startswith("_mat_"):
            continue
        if ids.get(k) != id(v):
            return False
        n += 1
    return n == len(ids)


def _slim_cls(base):
    """줄인 시즌 재료의 클래스(base 를 이어받음) — `state` 는 날짜 재료 파일에서, 뺀 칸은 처음 쓸 때 전체 재료 파일에서."""
    cls = _SLIM_CLS.get(base)
    if cls is None:
        def state(self, date):
            m = _mat_read(self.__dict__.get("_mat_dir"), date) if _slim_same(self) else None
            if m is None:                                    # 날짜 재료가 없거나 시즌 재료가 바뀜 → 원래 계산(뺀 칸은 전체 재료에서)
                _MISSED.add(f"state({date})")
                return base.state(self, date)
            S, X = pickle.loads(m["SX"])
            _MAT_PAIR.clear()
            _MAT_PAIR[id(S)] = (S, X, _dig(S))
            return S

        def __getattr__(self, k):
            d = object.__getattribute__(self, "__dict__")
            if k.startswith("__") or k not in d.get("_mat_has", ()):
                raise AttributeError(k)
            v = getattr(_full_of(d["_mat_full"])["SEA"], k)
            d[k] = v
            _MISSED.add(f"SEA.{k}")
            return v

        def __reduce__(self):                                # 다른 프로세스로 — 칸 번호(id)는 받는 쪽에서 다시 적음
            return _slim_new, (base, {k: v for k, v in self.__dict__.items() if k != "_mat_ids"})

        def __copy__(self):                                  # 얕은 복사(`LG.with_games` · `for_team`) — 칸 번호를 그대로 들고 감(복사 뒤 바꾼 칸을 알아봄)
            o = object.__new__(type(self))
            o.__dict__.update(self.__dict__)
            return o
        cls = type("Slim" + base.__name__, (base,), {"state": state, "__getattr__": __getattr__, "__reduce__": __reduce__, "__copy__": __copy__,
                                                    "__doc__": "줄인 시즌 재료(`_4_par_games._slim_sea`) — 날짜 재료는 파일에서."})
        _SLIM_CLS[base] = cls
    return cls


def _slim_new(base, d):
    o = object.__new__(_slim_cls(base))
    o.__dict__.update(d)
    if "_mat_ids" not in o.__dict__:
        o.__dict__["_mat_ids"] = {k: id(v) for k, v in d.items() if k not in ("games", "cfg", "state") and not k.startswith("_mat_")}
    return o


def _slim_ok(sea):
    """이 시즌 재료를 줄일 수 있나 — 보통 객체이고 state 를 따로 바꿔 끼우지 않았고 뺄 칸이 하나라도 있음."""
    d = getattr(sea, "__dict__", None)
    return (isinstance(d, dict) and "state" not in d and "_mat_dir" not in d and hasattr(type(sea), "state") and _can_hook(type(sea))
            and type(sea) not in _SLIM_CLS.values() and any(k in d for k in MAT_DROP) and hasattr(sea, "games"))


def _slim_sea(sea, mdir, full):
    """시즌 재료에서 MAT_DROP 칸을 뺀 것 — 경기를 굴리는 자식용."""
    d = {k: v for k, v in vars(sea).items() if k not in MAT_DROP}
    d["_mat_dir"], d["_mat_full"], d["_mat_has"], d["_mat_cfg"] = mdir, full, frozenset(vars(sea)), _cfg_sig(getattr(sea, "cfg", None))
    d.pop("_mat_ids", None)
    return _slim_new(type(sea), d)


class MatRR:
    """자식용 RR_of — 날짜 재료 파일에서(없으면 전체 재료로 원래 계산)."""
    def __init__(self, mdir, full):
        self.mdir, self.full = mdir, full

    def __call__(self, d):
        m = _mat_read(self.mdir, d)
        if m is None:
            _MISSED.add(f"RR_of({d})")
            return _full_of(self.full)["RR"](d)
        return pickle.loads(m["RR"])


class MatX:
    """자식용 X_of — `state` 가 돌려준 그 S 면 같은 파일의 X. S 가 그 뒤 바뀌었거나 다른 S 면 파일의 S 와 견줘 같을 때만 파일의 X,
    아니면 전체 재료로 원래 계산(X 는 S 에서 만드는 값이라 S 가 다르면 파일의 X 를 쓰면 안 됨)."""
    def __init__(self, mdir, full):
        self.mdir, self.full = mdir, full

    def __call__(self, d, S):
        hit = _MAT_PAIR.get(id(S))
        if hit is not None and hit[0] is S and _dig(S) == hit[2]:
            _MAT_PAIR.clear()
            return hit[1]
        m = _mat_read(self.mdir, d)
        if m is not None:
            S2, X2 = pickle.loads(m["SX"])
            if _deep_eq(S2, S):
                return X2
        _MISSED.add(f"X_of({d})")
        return _full_of(self.full)["X"](d, S)


def _sea_sig(sea):
    return (type(sea).__module__, type(sea).__qualname__,
            tuple(sorted((k, id(v)) for k, v in vars(sea).items() if k not in ("cfg", "games"))), _cfg_sig(getattr(sea, "cfg", None)))


def _code_stamp():
    """이 폴더 모듈 파일(최상위 · `_1_수집` ~ `_4_팀`) 전부의 크기 · 수정 시각 — 같은 커널에서 모듈을 고쳐 다시 불러오면 날짜 재료를 새로 만듦.
    (불러온 모듈만 보면 부마다 불러온 모듈이 늘어 지문이 달라짐 — 그래서 파일 전부)"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = []
    for sub in [""] + sorted(n for n in os.listdir(root) if n[:1] == "_" and n[1:2].isdigit() and os.path.isdir(os.path.join(root, n))):
        d = os.path.join(root, sub)
        for n in sorted(os.listdir(d)):
            if n.endswith(".py"):
                try:
                    st = os.stat(os.path.join(d, n))
                    out.append((sub + "/" + n, st.st_size, st.st_mtime_ns))
                except OSError:
                    pass
    return tuple(out)


def _side_sig(sea):
    import _4_ver as VER
    hb = getattr(sea, "hb", None) or {}
    return (VER.side_fix_stamp(), tuple(sorted(int(c) for c, v in hb.items() if v == "S")),
            hashlib.md5(repr(sorted((int(c), str(v)) for c, v in hb.items())).encode()).hexdigest()[:12])   # 11-27 — 손 표 전체(그 시즌 명단이 좌타 / 우타로 적은 선수도 제자리에서 바뀜)


def _mat_fp(sea, rr, xo):
    """날짜 재료 지문 — 같으면 부 · 팀이 달라도 같은 날짜 재료(시즌 재료의 칸들 · 설정 · 주루 기회 · 타석표 · 주루 무게 · 모듈 파일)."""
    P = xo.PAX
    pax = (len(P), float(P.runs.fillna(0).sum()) if "runs" in P else 0.0, str(P.game_id.iloc[0]) if len(P) else "", str(P.game_id.iloc[-1]) if len(P) else "")
    return (_sea_sig(sea), _sea_sig(xo.SEA), id(rr.OPS), id(xo.OPS), pax, tuple(sorted(rr.RUN_W.items())), tuple(sorted(xo.RUN_W.items())),
            str(rr.season), repr(sorted(rr.run_k.items())), _code_stamp(),
            _side_sig(sea), _side_sig(xo.SEA), __import__("_4_ver").exc_stamp())               # 11-30 엔진 제외 판정표 지문 · 11-26 — 선 쪽 고정 표 지문 · 손 표의 "S" 선수(손 표는 제자리에서 고쳐 id 가 그대로)


def _mat_sweep():
    """지난 실행이 남긴 날짜 재료 임시 폴더(그 프로세스가 이미 끝난 것)를 지움 — 프로세스마다 한 번."""
    if _MAT_SWEPT:
        return
    _MAT_SWEPT.append(1)
    import shutil
    try:
        import psutil
        alive = psutil.pid_exists
    except Exception:
        return
    tmp = tempfile.gettempdir()
    for n in os.listdir(tmp):
        if n.startswith("kbo_mat_"):
            try:
                if not alive(int(n.split("_")[2])):
                    shutil.rmtree(os.path.join(tmp, n), ignore_errors=True)
            except Exception:
                pass


def _mat_drop(fp=None):
    """날짜 재료 임시 폴더를 지움(fp 없으면 전부 — 프로세스가 끝날 때)."""
    import shutil
    for k in ([fp] if fp is not None else list(_MATS)):
        reg = _MATS.pop(k, None)
        if reg:
            shutil.rmtree(reg["dir"], ignore_errors=True)


def _mat_reg(sea, rr, xo):
    """이 재료의 날짜 재료 임시 폴더(없으면 만듦 — 전체 재료 파일도). 재료가 바뀌면(지문이 다르면) 지난 폴더는 지움."""
    import atexit
    fp = _mat_fp(sea, rr, xo)
    reg = _MATS.get(fp)
    if reg is None:
        _mat_sweep()
        if not _MATS:
            atexit.register(_mat_drop)
        for k in list(_MATS):
            _mat_drop(k)
        mdir = tempfile.mkdtemp(prefix=f"kbo_mat_{os.getpid()}_")
        full = os.path.join(mdir, "full.pkl")
        pm = getattr(xo.SEA, "pa_f", None)                    # PAX 가 시즌 재료의 흐름용 틀(pa_f — 11-30 전에는 pa_m)과 같은 표면 한 번만 적음
        if pm is None:
            pm = getattr(xo.SEA, "pa_m", None)
        xf = Xof(pm, xo.OPS, xo.SEA, xo.RUN_W) if (pm is not None and pm is not xo.PAX and len(pm) == len(xo.PAX) and pm.equals(xo.PAX)) else xo
        with open(full, "wb") as f:
            pickle.dump({"SEA": sea, "RR": rr, "X": xf}, f, protocol=4)
        reg = _MATS[fp] = {"dir": mdir, "full": full, "refs": (sea, rr, xo, list(vars(sea).values()), list(vars(xo.SEA).values()))}
    return reg


def _mat_build(reg, sea, rr, xo, need, n_workers, log, label):
    """need 날짜의 날짜 재료를 **부모가 하나씩** 만듦(하루 6 ~ 7초 — 한 시즌 약 190일이면 20분쯤, 커널마다 한 번).
    자식에게 시키지 않는 까닭(11-19 시험): 다른 프로세스에서 만들면 투수별 강판 계수(`pull_p`)가 소수 16째 자리에서 달라짐(프로세스마다 고르는
    행렬 계산 방식 차이) — 부모가 만들면 '하나씩' 돌릴 때와 글자 그대로 같은 재료. 이 PC 는 계산 프로세스를 2개 넘게 늘려도 처리량이 늘지 않기도 함."""
    t0 = time.time()
    if log:
        log(f"{label}날짜 재료 {len(need)}일 — 부모에서 하나씩(하루 약 7초)")
    for i, d in enumerate(need):
        _mat_write(reg["dir"], d, *_mat_calc(sea, rr, xo, d))
        if log and (i + 1) % 20 == 0:
            log(f"  {label}날짜 재료 [{i + 1}/{len(need)}] 경과 {_fmt(time.time() - t0)} · 남은 예상 {_fmt((time.time() - t0) / (i + 1) * (len(need) - i - 1))}")
    if log:
        log(f"{label}날짜 재료 끝 — {_fmt(time.time() - t0)}")


def _mat_setup(sea, rr, xo, dates, n_workers=None, log=print, label="", first_only=False):
    """날짜 재료를 준비하고(없는 날짜만 만듦) 첫 날짜를 부모가 원래 식으로 계산해 파일과 견줌.
    반환 {"dir", "full", "sea" 줄인 시즌 재료, "rr" · "x" 자식용 RR_of · X_of} — 쓸 수 없으면(줄일 수 없는 재료 · 확인이 다름) None.
    first_only(11-27, 8번 ② A) — 첫 날짜만 만들고 확인한 뒤, 아직 안 만든 날짜를 반환값의 "rest"(날짜순)에 담아 돌려줌(부른 쪽이 만들어 가며 일꾼에게 넘김)."""
    dates = sorted(set(dates), key=str)
    if not dates or not isinstance(rr, RRof) or not isinstance(xo, Xof) or not _slim_ok(sea):
        return None
    reg = _mat_reg(sea, rr, xo)
    need = [d for d in dates if not os.path.exists(_mat_file(reg["dir"], d))]
    rest = []
    if first_only:
        rest = [d for d in need if str(d) != str(dates[0])]
        need = [d for d in need if str(d) == str(dates[0])]
    if need:
        _mat_build(reg, sea, rr, xo, need, n_workers, log if not first_only else None, label)
    d0 = dates[0]
    m = _mat_read(reg["dir"], d0)
    _MAT_LAST.clear()
    ok = m is not None
    if ok:
        S0, RR0, X0 = _mat_calc(sea, rr, xo, d0)
        S1, X1 = pickle.loads(m["SX"])
        ok = _deep_eq(S0, S1) and _deep_eq(X0, X1) and _deep_eq(RR0, pickle.loads(m["RR"]))
    if not ok:
        if log:
            log(f"{label}⚠ 날짜 재료 확인({d0})이 원래 계산과 달라 날짜 재료를 쓰지 않음 — 예전 방식으로 계산(결과는 같음)")
        _mat_drop(next((k for k, v in _MATS.items() if v is reg), None))
        return None
    return {"dir": reg["dir"], "full": reg["full"], "sea": _slim_sea(sea, reg["dir"], reg["full"]),
            "rr": MatRR(reg["dir"], reg["full"]), "x": MatX(reg["dir"], reg["full"]), "rest": rest}


def _game_dates(sea, names):
    """저장 이름들 → 그 경기 날짜(이름에 든 game_id 로). 하나라도 못 찾으면 None."""
    G = getattr(sea, "games", None)
    if G is None or "game_id" not in G or "game_date" not in G:
        return None
    by = dict(zip(G.game_id.astype(str), G.game_date))
    lens = sorted({len(k) for k in by}, reverse=True)
    out = []
    for nm in names:
        g = next((nm[-n:] for n in lens if nm[-n:] in by), None)
        if g is None:
            g = next((k for k in by if k in nm), None)
        if g is None:
            return None
        out.append(by[g])
    return out


def _same(a, b):
    """두 값이 같은가 — 직렬화 바이트로(DataFrame · dict · numpy 모두)."""
    da = hashlib.md5(pickle.dumps(a, protocol=4)).hexdigest()
    db = hashlib.md5(pickle.dumps(b, protocol=4)).hexdigest()
    return da == db


def _fmt(s):
    return f"{s / 60:.1f}분" if s >= 60 else f"{s:.0f}초"


# ============================================================ 3번 10부 — 경기마다 라인업 최적화
def _rr(d, OPS, RUN_W, season, run_k):
    """노트북 RR_OF 와 같은 식."""
    import _4_season_run as RS
    import _4_season_ind as IND
    return RS.runner_rates(OPS, RUN_W, upto=str(d).replace("-", ""), cur_season=season,
                           k=IND.runner_k(run_k), items=RS.ITEMS + IND.RUN_ITEMS)


def _x(d, S, PAX, OPS, SEA, RUN_W):
    """노트북 X_OF 와 같은 식(PAX = SP.drop_pos(PA))."""
    import _4_season_ind as IND
    return IND.extras(PAX, OPS, SEA, S, RUN_W, d)


def _lineup_jobs(SEA, E, M, ctx, LU, upto, top_k, min_pos, min_share, folder=None, fp=None, extra=None):
    """`_4_pen_pick.season_lineups` 와 똑같은 저장 이름 · 열쇠(`PP.lineup_key`) — [(경기 색인, row, ent, 이름, 열쇠)].
    10-28 사전점검 — LU 는 그 경기 날짜 전까지 + 그 경기 줄만(`_4_ver.lu_fp`), fp = {game_id: 경기 자료 지문}, extra = 주루 k 등."""
    import _4_pen_pick as PP
    import _4_season_sim as SS
    import _4_roster as RO
    import _4_season_lineup as SL
    import _4_ver as VER
    G = SEA.games if upto is None else SEA.games.head(upto)
    ch = PP.lineup_ch(M, ctx)      # 10-24 — 파일 전체 대신 판 번호(`_4_ver`), `PP.season_lineups` 와 같음
    cfg = VER.cfg_key(SEA.cfg)
    luf = VER.lu_fp(LU)
    jobs = []
    for i, row in enumerate(G.itertuples(index=False)):
        ent = E(row)
        k = PP.lineup_key(SEA, row, ent, ch, cfg, luf, top_k, min_pos, min_share, fp, extra)
        act, _, _ = SS.actual_side(SEA.pa, row.game_id, SEA.cfg["MY_TEAM"])   # 실제 선발 9명(`_lineup_one` 과 같음)
        if newbat_codes(SEA, row.game_date, act):           # 10-22 — 실제 라인업에 기록 없는 타자 → 그 경기만 새 열쇠
            k = _k_new(k)
        nm = f"{PP.tag_of(M)}라인업_{row.game_id}"
        if folder:
            VER.carry(folder, nm, k, row.game_id, key_of=lambda v, k=k: k if v.get("조합수", 1) > 0 else _k_fill(k))   # 10-24 — 옮겨 쓰기
        jobs.append((i, row, ent, nm, k))
    return jobs


NEWBAT_VER = "10-22 v1"    # 기록 없는 타자 확률(집단 출발) 판 — 고치면 올림(그런 타자가 실제 라인업에 있던 경기만 다시 계산)


def newbat_codes(SEA, date, codes):
    """codes 중 그 경기 전 '기록 없음' 타자(전년도 MIN_PRIOR_PA 미만 · 올해 MIN_CUR_PA 미만) — 엔진 `SS.vectors` 와 같은 셈(pa_m 기준)."""
    import _4_season_sim as SS
    c = SEA.cfg
    if c.get("K_NEW") is None or c.get("BAT_NEW_START"):      # BAT_NEW_START(10-22) — 엔진 벡터에 이미 집단 출발이 들어 있음
        return []
    pm = getattr(SEA, "pa_m", SEA.pa); pr = getattr(SEA, "prior_m", SEA.prior)
    cur = pm[(pm.season == SEA.season) & (pm.game_date < date) & pm.oc.isin(SS.OUTS)]
    n0 = pr[pr.oc.isin(SS.OUTS)].groupby("batter_code").size(); n1 = cur.groupby("batter_code").size()
    return [int(b) for b in codes if n0.get(b, 0) < c.get("MIN_PRIOR_PA", 0) and n1.get(b, 0) < max(c.get("MIN_CUR_PA", 0), 1)]


def newbat_vectors(SEA, date, codes):
    """기록 없는 타자 확률(10-22 사용자 · 시험 `claude/기록없음타자_확률시험_20261022.md`) —
    (올해 결과 + K_NEW × 집단) ÷ (올해 타석 + K_NEW), 집단 = 전년도 MIN_PRIOR_PA 미만 타자들의 전년도 결과 합.
    2025 · 26 시험(3번 조건)에서 리그 평균 대비 타석당 로그우도 +6.1 ± 4.3(×1000). 반환 {코드: (벡터, 올해 타석, 전년도 타석)}."""
    import numpy as np
    import _4_season_sim as SS
    c = SEA.cfg
    pm = getattr(SEA, "pa_m", SEA.pa); pr = getattr(SEA, "prior_m", SEA.prior)
    pr = pr[pr.oc.isin(SS.OUTS)]
    n0 = pr.groupby("batter_code").size()
    small = set(n0[n0 < c.get("MIN_PRIOR_PA", 0)].index)
    G = np.bincount(pr[pr.batter_code.isin(small)].oc.map(SS.IDX).to_numpy(), minlength=SS.NO).astype(float)
    G = G / G.sum()
    cur = pm[(pm.season == SEA.season) & (pm.game_date < date) & pm.oc.isin(SS.OUTS)]
    out = {}
    for b in codes:
        x = cur[cur.batter_code == b]
        c1 = np.bincount(x.oc.map(SS.IDX).to_numpy(), minlength=SS.NO).astype(float)
        v = (c1 + c["K_NEW"] * G) / (c1.sum() + c["K_NEW"])
        out[int(b)] = (v / v.sum(), float(c1.sum()), float(n0.get(b, 0)))
    return out


class _BatV(dict):
    """선수 벡터 dict 그대로(목록 · `in` · [] 는 원래 선수만 — '기록 없음' 판정은 그대로) + `.get` 만 기록 없는 타자에게 집단 출발 벡터."""
    def __init__(self, base, extra):
        super().__init__(base)
        self._extra = extra

    def get(self, k, d=None):
        if dict.__contains__(self, k):
            return dict.__getitem__(self, k)
        return self._extra.get(k, d)


FILL_VER = "10-22 v1"      # 자리 보충 규칙 판 — 규칙을 고치면 올림(보충이 쓰인 경기만 다시 계산)


def _k_fill(k):
    """자리 보충을 시도한 경기의 저장 열쇠 — 원래 열쇠 + 보충 규칙 판."""
    import _4_season_sim as SS
    import _4_ver as VER
    return SS.key(k, "자리보충", FILL_VER, VER.own_hash("_4_par_games", _lineup_one))      # 12-05 사용자 답 4 · 12-04 13번 후보 7 — 손 판 + 자동 코드 지문


def _k_new(k):
    """기록 없는 타자가 실제 라인업에 있는 경기의 기본 열쇠 — 원래 열쇠 + 집단 출발 판."""
    import _4_season_sim as SS
    import _4_ver as VER
    return SS.key(k, "기록없음타자", NEWBAT_VER, VER.own_hash("_4_par_games", newbat_codes, newbat_vectors, _BatV))      # 12-05 사용자 답 4 · 12-04 13번 후보 7


def _saved_lineup(folder, name, k):
    """3번 10부 저장 결과 — 열쇠가 원래 것이고 9자리를 채운 경기(조합 1개 이상), 또는 보충 열쇠면 (True, 값).
    원래 열쇠인데 조합이 0개인 경기(10-22 전 결과)는 보충 규칙으로 다시 계산.
    k 는 기록 없는 타자가 있는 경기면 `_k_new` 를 거친 열쇠(`_lineup_jobs`)."""
    hit, v = _saved(folder, name, k)
    if hit and v.get("조합수", 1) > 0:
        return True, v
    return _saved(folder, name, _k_fill(k))


def _saved(folder, name, k):
    """저장한 결과가 있고 열쇠가 같으면 (True, 값)."""
    path = os.path.join(folder, f"{name}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                old = pickle.load(f)
            if old.get("key") == k:
                return True, old["value"]
        except Exception:
            pass
    return False, None


def _lineup_one(SEA, row, ent, LU, M_, top_k, min_pos, min_share, RR, X, B, M, ctx):
    """`SL.one_game_x` 그대로 + 자리 보충(10-22 사용자): 자리 자격(그 자리 선발 ≥ min_pos · 선수 선발의 min_share 이상)으로
    9자리(수비 8 + 지명타자)를 서로 다른 후보로 채우는 조합이 하나도 없을 때만, 그날 실제 선발 라인업에서 그 선수가 선 자리를
    자격에 더함(예: 2026-05-06 ~ 08 — 문보경이 빠져 1루수 · 지명타자 자격이 오스틴 한 명). 조합이 있는 경기는 원래와 똑같음.
    + 기록 없는 타자(10-22 사용자): 그날 실제 선발 중 '기록 없음' 타자의 확률을 리그 평균 대신 집단 출발(`newbat_vectors`)로 —
    실제 · 실제 9명 최적 타순에만 쓰임(예상 · 최적 후보에서 빼는 규칙은 그대로).
    반환 (값, 보충을 시도했나)."""
    import _4_pen_pick as PP
    import _4_season_lineup as SL
    base = SL.eligibility
    st = {"tried": False, "added": []}

    def el_fill(LU_, date, codes, min_pos_=5, min_share_=0.10):
        el = base(LU_, date, codes, min_pos_, min_share_)
        if SL.combos(list(codes), el, cap=1):
            return el
        st["tried"] = True
        x = LU_[(LU_.game_id == row.game_id) & LU_.code.isin(codes) & LU_.pos.isin(SL.FIELD + [0])]
        for c, p in zip(x.code, x.pos):
            if int(p) not in el[int(c)]:
                el[int(c)].add(int(p)); st["added"].append((int(c), int(p)))
        return el

    import _4_season_sim as SS
    act, _, _ = SS.actual_side(SEA.pa, row.game_id, SEA.cfg["MY_TEAM"])
    nb = newbat_codes(SEA, row.game_date, act)              # 실제 선발 중 기록 없는 타자 — 실제 · 실제 9명 최적 타순 계산에만 쓰임
    st_orig = SEA.state
    if nb:
        ext = newbat_vectors(SEA, row.game_date, nb)

        def st_new(date):
            S_ = st_orig(date)
            S_["V"] = dict(S_["V"], bat=_BatV(S_["V"]["bat"], ext))
            return S_
        SEA.state = st_new                                  # 이 경기 계산 동안만(끝나면 되돌림)
    SL.eligibility = el_fill                             # one_game_x 안의 자리 자격 계산만 바꿔 끼움(끝나면 되돌림)
    try:
        out = SL.one_game_x(SEA, row, ent, LU, M_, top_k, min_pos, min_share, RR, X,
                            pen_w_of=PP.pen_w_of(B, M, ctx, SEA.season, gid=row.game_id, ent=ent))
    finally:
        SL.eligibility = base
        if nb:
            del SEA.state
    if nb:
        out["메모"].append("기록 없는 타자 확률 = 전년도 MIN_PRIOR_PA 타석 미만 집단 출발(10-22): "
                         + " · ".join(f"{SEA.names.get(c, c)}({ext[c][1]:.0f}타석)" for c in nb))
        out["기록없음타자"] = list(nb)
    if st["tried"]:
        nm = SEA.names
        out["메모"].append("자리 자격만으로는 9자리를 못 채워 그날 실제 선발 자리를 더함(10-22): "
                         + (" · ".join(f"{nm.get(c, c)} {SL.POS.get(p, p)}" for c, p in st["added"]) or "더할 자리 없음"))
        out["자리보충"] = list(st["added"])
    return out, st["tried"]


def _lineup_task(t):
    """자식 — 경기 하나 계산 · 저장(원래 함수와 같은 파일 · 열쇠). 반환 (색인, 걸린 초)."""
    import _4_season_sim as SS
    i, name, k = t
    P = _P
    t0 = time.time()
    SEA = P["SEA"]
    row = next(SEA.games.iloc[[i]].itertuples(index=False))
    ent = P["E"](row)
    d = row.game_date
    if P.get("MAT"):                                       # 11-19 날짜 재료 따로 — 날짜 재료 파일에서(없으면 전체 재료로 원래 계산)
        RR = MatRR(*P["MAT"])(d)
        X = MatX(*P["MAT"])(d, SEA.state(d))
    else:
        RR = _rr(d, P["OPS"], P["RUN_W"], SEA.season, P["run_k"])
        X = _x(d, SEA.state(d), P["PAX"], P["OPS"], SEA, P["RUN_W"])
    v, tried = _lineup_one(SEA, row, ent, P["LU"], P["M_"], P["top_k"], P["min_pos"], P["min_share"], RR, X, P["B"], P["M"], P["ctx"])
    SS.cached(P["folder"], name, _k_fill(k) if tried else k, lambda: v)
    return i, time.time() - t0, sorted(_MISSED), _peak_gb()


def season_lineups(SEA, E, B, M, ctx, LU, folder, OPS, RUN_W, PAX, run_k, RR_of, X_of, upto=None, top_k=3, min_pos=5,
                   min_share=0.10, n_workers=None, per_worker_gb=0.75, log=print, fp=None, extra=None):
    """`_4_pen_pick.season_lineups(SEA, E, B, M, ctx, LU, folder, upto, top_k, min_pos, min_share, RR_of=RR_of, X_of=X_of)` 와
    같은 반환 · 같은 저장 — 저장 안 된 경기만 동시에.
    OPS · RUN_W · PAX(= SP.drop_pos(PA)) · run_k(= _3_baserun_actual.RUN_K) 는 노트북 RR_OF · X_OF 를 다른 프로세스에서
    다시 만들 재료. RR_of · X_of(노트북 함수)는 첫 경기 확인과, 동시 계산을 안 할 때 하나씩 돌리는 데 씀.
    n_workers: None = 자동, 1 = 하나씩(원래 함수와 같은 방식).
    다른 점 하나(10-22 사용자) — 자리 자격으로 9자리를 못 채우는 경기만 그날 실제 선발 자리를 더해 최적을 고름(`_lineup_one`).
    그 경기는 '원래 열쇠 + 보충 규칙 판'으로 저장, 나머지 경기는 원래와 같은 열쇠 · 같은 값(예전 저장 결과 그대로 읽힘).
    fp · extra(10-28 사전점검) — `_lineup_jobs` 와 같음(경기 자료 지문 · 주루 k 등)."""
    import _4_pen_pick as PP
    import _4_season_sim as SS
    import _4_season_lineup as SL
    t0 = time.time()
    M_ = SL.markov_tables(SEA)
    jobs = _lineup_jobs(SEA, E, M, ctx, LU, upto, top_k, min_pos, min_share, folder, fp, extra)
    res, todo = {}, []
    for i, row, ent, name, k in jobs:
        hit, v = _saved_lineup(folder, name, k)
        if hit:
            res[i] = v
        else:
            todo.append((i, row, ent, name, k))
    nw, why = auto_workers(len(todo), per_worker_gb) if n_workers is None else (max(1, int(n_workers)), "직접 지정")
    nw = min(nw, max(1, len(todo)))
    if todo and nw > 1:                                  # 첫 경기로 노트북 RR_OF · X_OF 와 이 파일의 식이 같은지
        d = todo[0][1].game_date
        S = SEA.state(d)
        ok_rr = _same(RR_of(d), _rr(d, OPS, RUN_W, SEA.season, run_k))
        ok_x = _same(X_of(d, S), _x(d, S, PAX, OPS, SEA, RUN_W))
        if not (ok_rr and ok_x):
            nw, why = 1, ("노트북 RR_OF · X_OF 와 동시 계산용 식이 달라 하나씩(" +
                          ", ".join(n for n, o in (("RR_OF", ok_rr), ("X_OF", ok_x)) if not o) + " — `_4_par_games._rr` · `_x` 를 노트북과 맞추세요)")
    mat = None
    if todo and nw > 1:
        # 11-19 날짜 재료 따로 — `cached_parallel` 과 같은 방식(같은 재료면 그쪽이 만든 날짜 재료를 그대로 씀)
        try:
            mat = _mat_setup(SEA, RRof(OPS, RUN_W, SEA.season, run_k), Xof(PAX, OPS, SEA, RUN_W), [t[1].game_date for t in todo], n_workers, log)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            mat = None
            if log:
                log(f"날짜 재료를 못 만듦({type(e).__name__}: {e}) — 예전 방식으로")
        if n_workers is None:
            nw, why = auto_workers(len(todo), max(per_worker_gb, MAT_SLIM_GB if mat else MAT_FULL_GB))
            nw = min(nw, max(1, len(todo)))
    if log:
        log(f"{len(jobs)}경기 — 저장한 결과 {len(res)} · 새로 계산 {len(todo)}"
            + (f" · 동시 {nw}개 ({why})" + (" · 날짜 재료 따로" if mat else "") if todo and nw > 1 else f" · 하나씩 ({why})" if todo else ""))
    secs = []

    def _tick(k_, sec):
        secs.append(sec)
        if log:
            el = time.time() - t0
            left = sum(secs) / len(secs) * (len(todo) - k_) / nw
            log(f"  [{k_}/{len(todo)}] {_fmt(sec)} · 경과 {_fmt(el)} · 남은 예상 {_fmt(left)}")

    if todo and nw == 1:
        for n_, (i, row, ent, name, k) in enumerate(todo, 1):
            s0 = time.time()
            v, tried = _lineup_one(SEA, row, ent, LU, M_, top_k, min_pos, min_share, RR_of(row.game_date),
                                   X_of(row.game_date, SEA.state(row.game_date)), B, M, ctx)
            res[i], _ = SS.cached(folder, name, _k_fill(k) if tried else k, lambda: v)
            _tick(n_, time.time() - s0)
    elif todo:
        payload = {"SEA": SEA, "E": E, "B": B, "M": M, "ctx": ctx, "LU": LU, "M_": M_, "OPS": OPS, "RUN_W": RUN_W, "PAX": PAX,
                   "run_k": run_k, "top_k": top_k, "min_pos": min_pos, "min_share": min_share, "folder": folder}
        if mat:                                              # 11-19 — 줄인 시즌 재료 + 날짜 재료 폴더(주루 기회 · PAX 는 날짜 재료를 만들 때만 씀)
            payload.update(SEA=mat["sea"], OPS=None, PAX=None, MAT=(mat["dir"], mat["full"]))
        cnt = [0]
        missed, peaks = set(), []

        def _done(t, r):
            cnt[0] += 1
            if len(r) > 3:
                missed.update(r[2])
                if r[3]:
                    peaks.append(r[3])
            _tick(cnt[0], r[1])
        try:
            _pool(_lineup_task, [(i, name, k) for i, _, _, name, k in todo], nw, payload, _done)
        except BaseException:
            if log:
                log(f"중단 — 끝난 {cnt[0]}경기는 저장됨, 다시 돌리면 이어서 계산합니다")
            raise
        if log and peaks:
            log(f"자식 하나당 메모리 최대 {max(peaks):.2f}GB · 지금 남은 메모리 {avail_gb() or float('nan'):.1f}GB")
        if log and missed:
            log(f"⚠ 자식이 줄인 재료에 없는 것을 써서 전체 재료를 읽음(결과는 같음, 그 자식 메모리만 예전만큼): {', '.join(sorted(missed)[:8])}")
        for i, row, ent, name, k in todo:
            hit, v = _saved_lineup(folder, name, k)
            if not hit:
                raise RuntimeError(f"{name} — 동시 계산 뒤 저장한 결과를 못 읽음")
            res[i] = v
    if log:
        log(f"{len(jobs)}경기 끝 — 새로 계산 {len(todo)} · 저장한 결과 {len(jobs) - len(todo)} · {_fmt(time.time() - t0)}")
    return [res[i] for i, *_ in jobs]


# ============================================================ 5번 10부 (2) — 포스트시즌 경기마다 3단계
def _stage_game(S_r, g, i, blend, cand, pri, my_team, use, pen, mix, fh, fa, w_team, w_h2h, ratio, n_sims, extra_max,
                b9_top_a, b9_top_b):
    """`_4_ps_rule.stage_replay` 의 경기 하나(안쪽 반복) 그대로 — 그 경기 줄들."""
    import numpy as np
    import _4_postseason as PS
    import _4_ps_best9 as B9
    import _4_ps_replay as RP
    import _4_ps_rule as PR
    rows = []
    eh, ea = PS.exit_outs(S_r, g.home_sp, g.home, ratio)[0], PS.exit_outs(S_r, g.away_sp, g.away, ratio)[0]
    pk = g.get("stadium")
    plans = [("① 예상 라인업", "예측 운용", blend[g.home], blend[g.away]),
             ("② 실제 라인업", "예측 운용", list(g.home_lu), list(g.away_lu)),
             ("③ 복기", "실제 운용", list(g.home_lu), list(g.away_lu))]
    if my_team in (g.home, g.away):
        opp, sp, ex = (g.away, g.away_sp, ea) if g.home == my_team else (g.home, g.home_sp, eh)
        b9 = B9.best9(S_r, cand, pri, my_team, opp, sp, ex, w_team, w_h2h, mix=mix, top_a=b9_top_a, top_b=b9_top_b, park=pk)
        lh = b9["lineup"] if g.home == my_team else blend[g.home]
        la = b9["lineup"] if g.away == my_team else blend[g.away]
        plans.append((f"① {my_team} 최적(처방)", "예측 운용", list(lh), list(la)))
    ch, ca = {}, {}
    for stage, how, lh, la in plans:
        ch_, ca_ = ch.setdefault(tuple(lh), {}), ca.setdefault(tuple(la), {})
        if how == "예측 운용":
            oh = PS.offense(S_r, lh, g.home, g.away, g.away_sp, ea, w_team, w_h2h, cache=ch_, mix=mix,
                            pen_sp=(pen or {}).get((g.game_id, g.away)), hf=fh, park=pk)
            oa = PS.offense(S_r, la, g.away, g.home, g.home_sp, eh, w_team, w_h2h, cache=ca_, mix=mix,
                            pen_sp=(pen or {}).get((g.game_id, g.home)), hf=fa, park=pk)
        else:
            oh = RP.usage_offense(S_r, lh, g.home, g.away, use[(g.game_id, g.away)], w_team, w_h2h, cache=ch_, hf=fh, park=pk)
            oa = RP.usage_offense(S_r, la, g.away, g.home, use[(g.game_id, g.home)], w_team, w_h2h, cache=ca_, hf=fa, park=pk)
        r = PS.ps_simulate(oh, oa, n_games=n_sims, seed=i, extra_max=extra_max)
        H, A = r["home"], r["away"]
        for tm, opp_, side, mine, theirs, a_my, a_op, lu, act in (
                (g.home, g.away, "홈", H, A, g.홈득점, g.원정득점, lh, list(g.home_lu)),
                (g.away, g.home, "원정", A, H, g.원정득점, g.홈득점, la, list(g.away_lu))):
            w_, l_ = int((mine > theirs).sum()), int((mine < theirs).sum())
            s_, n_ = PR.lineup_match(lu, act)
            rows.append({"시즌": str(S_r["season"]), "game_id": g.game_id, "날짜": g.날짜, "라운드": g.라운드, "팀": tm, "상대": opp_,
                         "홈원정": side, "단계": stage, "투수운용": how, "예상득점": round(float(mine.mean()), 3),
                         "예상실점": round(float(theirs.mean()), 3), "승률": round(w_ / max(w_ + l_, 1), 4),
                         "실제득점": int(a_my), "실제실점": int(a_op), "라인업 자리 일치": s_, "라인업 선수 일치": n_,
                         "타순": " ".join(S_r["blab"].get(c, c) for c in lu),
                         "분포": "|".join(str(int(v)) for v in np.bincount(mine.astype(int))), "n_sims": int(n_sims)})
    return rows


_RCACHE = {}                                         # 자식 — 마지막으로 읽은 라운드 재료


def _stage_task(t):
    j, i, g, path = t
    t0 = time.time()
    if _RCACHE.get("path") != path:
        _RCACHE.clear()
        with open(path, "rb") as f:
            _RCACHE.update(pickle.load(f), path=path)
    R = _RCACHE
    rows = _stage_game(R["S_r"], g, i, R["blend"], R["cand"], R["pri"], _P["my_team"], R["use"], _P["pen"], _P["mix"],
                       _P["fh"], _P["fa"], _P["w_team"], _P["w_h2h"], _P["ratio"], _P["n_sims"], _P["extra_max"],
                       _P["b9_top_a"], _P["b9_top_b"])
    return j, rows, time.time() - t0


def _save_rows(cache_dir, t, keys, out):
    """경기 하나의 줄들을 저장(경기마다 저장을 켰을 때)."""
    if cache_dir is None:
        return
    import _4_season_sim as SS
    v = out[t[0]]
    SS.cached(cache_dir, f"3단계_{t[2].game_id}", keys[t[0]], lambda: v)


def stage_replay(S, G, p_post, hf, w_blend, my_team, raw_dir="raw", ratio=1.0, w_team=1.0, w_h2h=1.0, n_sims=5000, mix=None,
                 pen=None, games=None, n_sp=4, min_recent=None, recent_n=20, extra_max=15, b9_top_a=10, b9_top_b=3,
                 log=None, n_workers=None, per_worker_gb=1.5, progress=print, cache_dir=None, cache_key=None):
    """`_4_ps_rule.stage_replay` 와 같은 인자 · 같은 표(줄 순서까지) — 경기를 동시에.
    cache_dir · cache_key(10-22) — 주면 경기마다 저장('3단계_{game_id}'). cache_key = 노트북 계산 열쇠(코드 · 설정 · 정규시즌 데이터 · 1부 표)이고
    경기마다 열쇠에 그 라운드 엔트리 · 그 경기 표 줄 · 실제 투수 운용 · 시드(경기 표 색인)를 더함 → 포스트시즌 경기가 새로 들어와도
    그 경기(와 엔트리가 바뀐 라운드)만 계산.
    라운드 재료(엔트리 · 예상 라인업 · LG 후보)는 원래처럼 여기서 하나씩 만들고, 경기마다의 계산(LG 최적 9명 · 단계별 시뮬레이션)만 나눔.
    LG 경기(최적 9명 — 다른 경기의 5 ~ 8배)를 먼저 보내 끝 시각을 맞춤(순서는 결과와 상관없음)."""
    import pandas as pd
    import _4_postseason as PS
    import _4_ps_best9 as B9
    import _4_ps_rule as PR
    games = PS.PS_SP_GAMES if games is None else games
    min_recent = PS.PS_SP_MIN_RECENT if min_recent is None else min_recent
    t0 = time.time()
    use = PS.ps_usage(p_post, list(G["game_id"]))
    E = PS.ps_entries(raw_dir, list(G["game_id"]))
    fh, fa = (hf["홈"], hf["원정"]) if hf else (None, None)
    rounds, tasks = [], []
    tmpdir = tempfile.mkdtemp(prefix="kbo_par_rd_")
    try:
        for rd, G_r, S_r, common in PS.ps_rounds(S, G, raw_dir=raw_dir, mode="엔트리", games=games, n_sp=n_sp, min_recent=min_recent):
            teams = sorted(set(G_r["home"]) | set(G_r["away"]))
            x = E[E["game_id"].isin(set(G_r["game_id"]))]
            ent = {tm: set(x.loc[x["팀"] == tm, "code"].astype(str)) for tm in teams}
            blend = {tm: PR.blend_lineup(S["p"], tm, ent[tm], w_blend, recent_n) for tm in teams}
            pri = cand = None
            if my_team in teams:
                pri = B9.positions(raw_dir, my_team, S["season"], recent_n)
                cand = B9.candidates(S, my_team, ent[my_team])
            ug = {k: v for k, v in use.items() if k[0] in set(G_r["game_id"])}
            R = {"S_r": S_r, "blend": blend, "cand": cand, "pri": pri, "use": ug}
            rounds.append((rd, G_r, R))
        n_all = sum(len(G_r) for _, G_r, _ in rounds)
        nw, why = auto_workers(n_all, per_worker_gb) if n_workers is None else (max(1, int(n_workers)), "직접 지정")
        nw = min(nw, max(1, n_all))
        if progress:
            progress(f"  {S['season']} {n_all}경기 — " + (f"동시 {nw}개 ({why})" if nw > 1 else f"하나씩 ({why})"))
        out, keys = {}, {}
        j = 0
        for ri, (rd, G_r, R) in enumerate(rounds):
            path = os.path.join(tmpdir, f"round_{ri}.pkl")
            if cache_dir is not None:
                import _4_season_sim as SS
                x = E[E["game_id"].isin(set(G_r["game_id"]))]
                # 라운드 재료(S_r · 예상 라인업 · LG 후보)는 그 라운드 팀별 엔트리 합집합에만 달림(`PS.ps_rounds`) — 경기 목록은 안 넣음
                # → 같은 엔트리로 경기가 하나 더 들어오면 앞 경기들은 그대로 읽음
                rfp = SS.key(sorted((tm, sorted(map(str, set(x.loc[x["팀"] == tm, "code"])))) for tm in sorted(set(x["팀"]))),
                             games, n_sp, min_recent, recent_n, w_blend)
            for i, g in G_r.iterrows():
                if cache_dir is not None:
                    k = SS.key(cache_key, str(S["season"]), rd, rfp, i, sorted((c, repr(v)) for c, v in g.to_dict().items()),
                               R["use"].get((g.game_id, g.home)), R["use"].get((g.game_id, g.away)),
                               (pen or {}).get((g.game_id, g.home)), (pen or {}).get((g.game_id, g.away)), my_team, repr(mix), repr(fh), repr(fa),
                               w_team, w_h2h, ratio, n_sims, extra_max, b9_top_a, b9_top_b)
                    hit, v = _saved(cache_dir, f"3단계_{g.game_id}", k)
                    keys[j] = k
                    if hit:
                        out[j] = v; j += 1
                        continue
                lg = my_team in (g.home, g.away)
                tasks.append((j, i, g, path, lg, ri, rd))
                j += 1
            if nw > 1 and any(t[5] == ri for t in tasks):
                with open(path, "wb") as f:
                    pickle.dump(R, f, protocol=4)
        n_tot = j
        if progress and cache_dir is not None:
            progress(f"  {S['season']} 저장한 경기 {n_tot - len(tasks)} · 새로 계산 {len(tasks)}")
        nw = min(nw, max(1, len(tasks)))
        secs = []

        def _tick(t, sec):
            secs.append(sec)
            if log:
                log(f"  {S['season']} {t[6]} {t[2].away}@{t[2].home}")
            if progress:
                left = sum(secs) / len(secs) * (len(tasks) - len(secs)) / nw
                progress(f"    [{len(secs)}/{len(tasks)}] {t[6]} {t[2].away}@{t[2].home} {_fmt(sec)} · 경과 {_fmt(time.time() - t0)} · 남은 예상 {_fmt(left)}")

        if nw == 1:
            for t in tasks:
                s0 = time.time()
                R = rounds[t[5]][2]
                out[t[0]] = _stage_game(R["S_r"], t[2], t[1], R["blend"], R["cand"], R["pri"], my_team, R["use"], pen, mix, fh, fa,
                                        w_team, w_h2h, ratio, n_sims, extra_max, b9_top_a, b9_top_b)
                _save_rows(cache_dir, t, keys, out)
                _tick(t, time.time() - s0)
        else:
            payload = {"my_team": my_team, "pen": pen, "mix": mix, "fh": fh, "fa": fa, "w_team": w_team, "w_h2h": w_h2h,
                       "ratio": ratio, "n_sims": n_sims, "extra_max": extra_max, "b9_top_a": b9_top_a, "b9_top_b": b9_top_b}
            order = sorted(tasks, key=lambda t: (not t[4], t[5], t[0]))       # LG 경기 먼저, 그다음 라운드 순
            by_j = {t[0]: t for t in tasks}

            def _done(t_, r):
                out[r[0]] = r[1]
                _save_rows(cache_dir, by_j[r[0]], keys, out)
                _tick(by_j[r[0]], r[2])
            if tasks:
                _pool(_stage_task, [(t[0], t[1], t[2], t[3]) for t in order], nw, payload, _done)
        rows = [r for jj in range(n_tot) for r in out[jj]]
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
    return pd.DataFrame(rows)


# ============================================================ 공통 — 경기(판)마다 SS.cached 로 저장하는 원래 함수를 동시에 (10-22)
class RRof:
    """노트북 `RR_OF = lambda d: RS.runner_rates(OPS, RUN_W, …)` 와 같은 계산 — 다른 프로세스로 넘길 수 있는 객체."""
    def __init__(self, OPS, RUN_W, season, run_k):
        self.OPS, self.RUN_W, self.season, self.run_k = OPS, RUN_W, season, run_k

    def __call__(self, d):
        return _rr(d, self.OPS, self.RUN_W, self.season, self.run_k)


class Xof:
    """노트북 `X_OF = lambda d, S: IND.extras(SP.drop_pos(PA), OPS, SEA, S, RUN_W, d)` 와 같은 계산(PAX = SP.drop_pos(PA))."""
    def __init__(self, PAX, OPS, SEA, RUN_W):
        self.PAX, self.OPS, self.SEA, self.RUN_W = PAX, OPS, SEA, RUN_W

    def __call__(self, d, S):
        return _x(d, S, self.PAX, self.OPS, self.SEA, self.RUN_W)


def _has_log(fn):
    import inspect
    try:
        return "log" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _starts(name, prefix):
    return name.startswith(prefix if isinstance(prefix, str) else tuple(prefix))


def _cached_task(t):
    """자식 — 원래 함수를 그대로 부르되 SS.cached 를 바꿔 끼워 맡은 이름만 계산 · 저장(나머지는 건너뜀). 반환 (맡은 이름들, 걸린 초)."""
    import _4_season_sim as SS
    ci, names = t
    fn, kw = _P["calls"][ci]
    prefix, dummy = _P["prefix"], _P["dummy"][ci]
    names, done = set(names), set()
    orig = SS.cached
    t0 = time.time()

    def only(folder, name, k, calc, **kw):                # 11-28 사용자 — notes= 등 SS.cached 의 이름 인자도 그대로 넘김
        if _starts(name, prefix):
            if name in names:
                v, hit = orig(folder, name, k, calc, **kw)
                if (folder, name) in SS.SAVE_FAILS:          # 11-28 검토 — 저장을 두 번 실패했으면 '끝남'으로 올리지 않고 멈춤(부모가 이유를 찍고 남은 것은 하나씩)
                    raise RuntimeError(f"일꾼이 계산한 {name} 을(를) 저장하지 못함(두 번 실패 — 디스크 공간 · 권한 확인)")
                done.add(name)
                return v, hit
            return dummy, True
        return orig(folder, name, k, calc, **kw)
    SS.cached = only
    try:
        fn(**kw)
    except Exception:
        if not names <= done:
            raise
    finally:
        SS.cached = orig
    if not names <= done:
        raise RuntimeError(f"맡은 {len(names - done)}개를 계산하지 못함: {sorted(names - done)[:3]}")
    return sorted(names), time.time() - t0, sorted(_MISSED), _peak_gb()       # 11-19 — 전체 재료에서 채운 칸 · 이 자식 메모리 최대(GB)


def cached_parallel(calls, prefix, swaps=None, dummy=None, n_workers=None, per_worker_gb=0.75, log=print, label="", chunks_per_worker=3, feed_by_date=False):
    """경기(또는 판)마다 `SS.cached(folder, 이름, 열쇠, 계산)` 으로 저장하는 **원래 함수**들을 그대로 동시에(원래 함수는 안 고침).
    calls  = [(함수, {인자 이름: 값})] — 노트북에서 부르던 그대로(여러 개면 한 번에 나눠 계산).
    prefix = 경기마다 저장 이름의 앞부분(예: "확률B복기_") — 이 이름만 나눠 계산, 나머지 SS.cached 는 원래대로.
    swaps  = {인자 이름: 같은 계산을 하는 넘길 수 있는 객체} — 노트북 lambda(RR_OF · X_OF)를 자식 프로세스용으로(`RRof` · `Xof`).
             첫 계산 경기에서 노트북 함수와 값이 같은지(직렬화 바이트) 확인하고, 다르면 동시 계산 없이 원래대로 하나씩.
    dummy  = 건너뛴 경기 자리에 돌려줄 값(호출마다 하나 또는 하나로 공통) — 원래 함수가 결과를 `rows += o` 로 모으면 [], DataFrame 을
             합치면 pd.DataFrame().
    순서: ① 미리 보기 — 원래 함수를 돌리되 저장 안 된 이름만 적고 계산은 안 함 ② 그 이름들을 자식 프로세스에 나눠 원래 함수로 계산 · 저장
          ③ 원래 함수를 그대로 다시 — 모두 저장돼 있어 읽기만 → **반환값 · 저장 파일이 하나씩 돌린 것과 같음**(열쇠 · 난수 seed 모두 원래 함수가 정함).
    ① · ② 에서 문제가 생겨도 ③ 이 원래 함수라 남은 경기는 하나씩 계산(결과는 같음). 반환 [각 호출의 반환값].
    chunks_per_worker = 일꾼 하나에 주는 묶음 수(11-27 사용자, 8번 ② D — 기본 3 은 예전과 같음). 묶음마다 일꾼이 원래 함수를 한 바퀴 돌며 맡은 이름만 계산하므로,
    한 바퀴가 가벼운 함수(8번 거울: 720경기 약 1초)만 크게 줄 것. 어느 경기를 누가 맡는지만 달라지고 경기마다의 계산 · 열쇠 · seed 는 그대로.
    feed_by_date(11-27 사용자, 8번 ② A (가) — 기본 False 는 예전과 같음) = 날짜 재료를 쓰는 길에서, 부모가 날짜 재료를 전부 만든 뒤에야 일꾼이 시작하던 것을
    '첫 날짜만 만들고 확인 → 일꾼을 띄움 → 부모가 날짜순으로 하나씩 만들 때마다 그 날짜까지의 경기 묶음(동시 개수 × 2경기쯤)을 맡김' 으로.
    일꾼은 재료가 이미 있는 경기만 받음(기다리거나 없는 파일을 읽지 않음). 날짜 재료는 같은 부모가 같은 날짜 순서로 만들어 내용이 같음.
    묶음이 날짜별로 잘아져 일꾼이 원래 함수를 더 여러 바퀴 돎 → 한 바퀴가 가벼운 함수(8번 거울)에만 켤 것. 이때 chunks_per_worker 는 안 씀."""
    import _4_season_sim as SS
    t0 = time.time()
    dummies = list(dummy) if isinstance(dummy, (list, tuple)) and len(dummy) == len(calls) and len(calls) > 1 else [dummy] * len(calls)
    dummies = [[] if d is None else d for d in dummies]
    miss = []                                                  # (호출 번호, 이름)
    mfold = {}                                                 # 11-24 — 이름 → 저장 폴더(진행 줄이 저장된 파일 수를 세는 데만 씀)
    orig = SS.cached
    for ci, (fn, kw) in enumerate(calls):
        def probe(folder, name, k, calc, ci=ci, **kw):          # 11-28 사용자 — notes= 등 이름 인자도 그대로 넘김
            if _starts(name, prefix):
                hit, v = _saved(folder, name, k)
                if hit:
                    return v, True
                miss.append((ci, name))
                mfold[name] = folder
                return dummies[ci], True
            return orig(folder, name, k, calc, **kw)
        SS.cached = probe
        try:
            fn(**{**kw, **({"log": None} if _has_log(fn) else {})})
        except Exception as e:
            if log:
                log(f"{label}미리 보기 중 멈춤({type(e).__name__}) — 찾은 {len(miss)}개만 동시에, 나머지는 원래대로")
        finally:
            SS.cached = orig
    n_all = len(miss)
    nw, why = auto_workers(n_all, per_worker_gb) if n_workers is None else (max(1, int(n_workers)), "직접 지정")
    nw = min(nw, max(1, n_all))
    wcalls = []
    for fn, kw in calls:
        kw2 = dict(kw, **(swaps or {}))
        if _has_log(fn):
            kw2["log"] = None
        wcalls.append((fn, kw2))
    if n_all and nw > 1 and swaps:                           # 노트북 lambda 와 넘길 객체가 같은 값을 내는지 — 첫 계산 경기 날짜로
        kw0 = calls[miss[0][0]][1]
        SEA = kw0.get("SEA")
        gid = miss[0][1][len(prefix) if isinstance(prefix, str) else 0:]
        d = None
        if SEA is not None:
            g = SEA.games[SEA.games.game_id == gid]
            d = g.game_date.iloc[0] if len(g) else SEA.games.game_date.iloc[0]
        if d is not None:
            S = SEA.state(d)
            bad = []
            for nm, rep in swaps.items():
                o = kw0.get(nm)
                if o is None:
                    continue
                same = _same(o(d), rep(d)) if nm.lower().startswith("rr") else _same(o(d, S), rep(d, S))
                if not same:
                    bad.append(nm)
            if bad:
                nw, why = 1, f"노트북 {', '.join(bad)} 와 동시 계산용 객체의 값이 달라 하나씩(`_4_par_games.RRof` · `Xof` 를 노트북 식과 맞추세요)"
    mat, mdates = None, None
    if n_all and nw > 1 and swaps and isinstance(swaps.get("RR_of"), RRof) and isinstance(swaps.get("X_of"), Xof):
        # 11-19 날짜 재료 따로 — 날짜 재료를 먼저 만들고(없는 날짜만) 자식에게는 줄인 시즌 재료를 넘김. 쓸 수 없으면 예전 방식(자식 하나 약 MAT_FULL_GB)
        seas = {id(calls[ci][1].get("SEA")): calls[ci][1].get("SEA") for ci in {c for c, _ in miss}}
        try:
            sea0 = next(iter(seas.values())) if len(seas) == 1 else None
            dates = _game_dates(sea0, [nm for _, nm in miss]) if sea0 is not None else None
            if dates:
                mdates = list(dates)                             # miss 와 같은 차례의 경기 날짜(날짜별로 넘길 때 씀)
                mat = _mat_setup(sea0, swaps["RR_of"], swaps["X_of"], dates, n_workers, log, label, first_only=bool(feed_by_date))
        except KeyboardInterrupt:
            raise
        except Exception as e:
            mat = None
            if log:
                log(f"{label}날짜 재료를 못 만듦({type(e).__name__}: {e}) — 예전 방식으로")
        if mat:
            wcalls = [(fn, dict(kw2, **{a: (mat["sea"] if a == "SEA" else mat["rr"] if a == "RR_of" else mat["x"]) for a in ("SEA", "RR_of", "X_of") if a in kw2}))
                      for fn, kw2 in wcalls]
        if n_workers is None:                                    # 동시 개수 — 실제 자식 메모리로 다시(날짜 재료를 만든 뒤의 남은 메모리)
            nw, why = auto_workers(n_all, max(per_worker_gb, MAT_SLIM_GB if mat else MAT_FULL_GB))
            nw = min(nw, max(1, n_all))
    if log:
        log(f"{label}저장 안 된 {n_all}개" + (f" — 동시 {nw}개 ({why})" + (" · 날짜 재료 따로" if mat else "")
                                             + (f" · 날짜 재료 {len(mat['rest'])}일은 부모가 만드는 대로 그 날짜 경기를 넘김" if mat and mat.get("rest") and nw > 1 else "") if n_all and nw > 1
                                             else f" — 하나씩 ({why})" if n_all else " — 모두 저장한 결과"))
    if n_all and nw > 1:
        by = {}
        for ci, nm in miss:
            by.setdefault(ci, []).append(nm)
        tasks, feeder = [], None
        rest = list((mat or {}).get("rest") or [])
        if rest and mdates is not None:
            # 11-27 (8번 ② A) — 날짜순 묶음: 날짜를 차례로 모아 동시 개수 × 2경기가 차면 한 묶음, 묶음은 동시 개수만큼 나눠 맡김.
            #   묶음의 마지막 날짜까지 재료가 만들어지면 맡김(이미 있는 날짜뿐인 묶음은 처음에 바로).
            by_d = {}
            for (ci, nm), d in zip(miss, mdates):
                by_d.setdefault(str(d), []).append((ci, nm))
            rest_s = [str(d) for d in rest]

            def _parts(items):
                byci = {}
                for ci, nm in items:
                    byci.setdefault(ci, []).append(nm)
                out = []
                for ci, nms in byci.items():
                    k = max(1, min(nw, len(nms)))
                    out += [(ci, nms[j::k]) for j in range(k)]
                return out
            pend, acc, order = {}, [], sorted(by_d)
            for i, d in enumerate(order):
                acc += by_d[d]
                if len(acc) >= 2 * nw or i == len(order) - 1:
                    w = [r for r in rest_s if r <= d]
                    (pend.setdefault(w[-1], []) if w else tasks).extend(_parts(acc))
                    acc = []
            got = sorted((ci, nm) for ci, p in tasks + [t for ts in pend.values() for t in ts] for nm in p)
            feed_ok = got == sorted(miss)                # 빠지거나 겹친 경기가 없는지 — 이름까지 견줌(11-27 검토)

            def _feed():
                t1 = time.time()
                for i, d in enumerate(rest):
                    try:
                        _mat_write(mat["dir"], d, *_mat_calc(sea0, swaps["RR_of"], swaps["X_of"], d))
                    except Exception as e:               # 아래 '동시 계산 중 오류' 줄에 원인이 날짜 재료임이 보이게(11-27 검토)
                        raise RuntimeError(f"날짜 재료 {d} 를 만들다 멈춤 — {type(e).__name__}: {e}") from e
                    if log and (i + 1) % 20 == 0:
                        log(f"  {label}날짜 재료 [{i + 1}/{len(rest)}] 경과 {_fmt(time.time() - t1)} · 남은 예상 {_fmt((time.time() - t1) / (i + 1) * (len(rest) - i - 1))}")
                    yield pend.pop(str(d), [])
                if log:
                    log(f"{label}날짜 재료 끝 — {_fmt(time.time() - t1)}(그동안 일꾼은 앞 날짜 경기를 계산)")
            if feed_ok:
                feeder = _feed()
            else:                                        # 날짜별 나누기가 어긋남(일어나지 않아야 함) — 알리고, 남은 날짜 재료를 다 만든 뒤 예전 나누기로
                (log or print)(f"{label}⚠ 날짜별로 나눈 묶음이 계산할 경기 목록과 달라 예전 방식(날짜 재료를 다 만든 뒤 나눔)으로 계산")
                for d in rest:
                    _mat_write(mat["dir"], d, *_mat_calc(sea0, swaps["RR_of"], swaps["X_of"], d))
                tasks, rest = [], []
        if feeder is None and not tasks:
            n_chunk = max(1, min(n_all, nw * max(1, int(chunks_per_worker))))
            for ci, nms in by.items():
                k = max(1, round(n_chunk * len(nms) / n_all))
                for j in range(k):
                    part = nms[j::k]
                    if part:
                        tasks.append((ci, part))
        secs, cnt = [], [0]
        missed, peaks = set(), []

        def _done(t, r):
            cnt[0] += len(r[0]); secs.append(r[1])
            if len(r) > 3:                                       # 11-19 — 전체 재료에서 채운 칸 · 자식 메모리 최대
                missed.update(r[2])
                if r[3]:
                    peaks.append(r[3])
            if log:
                left = (time.time() - t0) / max(cnt[0], 1) * (n_all - cnt[0])
                log(f"  {label}[{cnt[0]}/{n_all}] 경과 {_fmt(time.time() - t0)} · 남은 예상 {_fmt(left)}")

        # 11-24 사용자 — 위 줄은 묶음(동시 개수 × 3)이 끝날 때만 나와, 하나가 오래 걸리는 계산(3번 10부 (3) 은 2시간 넘게)이 멈춘 듯 보였음.
        #   부모가 1분마다 '이번에 새로 저장된 파일 수'를 세어 한 줄(수가 바뀔 때만). 계산 · 묶음 나누기 · 저장 값과 무관(읽기만).
        stop = threading.Event()

        def _fresh(folder, name):
            try:
                return os.path.getmtime(os.path.join(folder, f"{name}.pkl")) >= t0 - 2     # 이 호출이 시작된 뒤에 쓰인 파일만(옛 열쇠의 파일은 안 셈)
            except OSError:
                return False                                     # 아직 없음

        def _tick():
            last = -1
            while not stop.wait(60):
                n = sum(_fresh(fo, nm) for nm, fo in list(mfold.items()))
                if n != last and not stop.is_set():
                    el = time.time() - t0
                    log(f"  {label}[저장 {n}/{n_all}] 경과 {_fmt(el)}" + (f" · 남은 예상 {_fmt(el / n * (n_all - n))}" if n else "") + " (1분마다 저장된 파일 수)")
                    last = n
        ticker = threading.Thread(target=_tick, daemon=True) if log else None
        if ticker:
            ticker.start()
        try:
            _pool(_cached_task, tasks, nw, {"calls": wcalls, "prefix": prefix, "dummy": dummies}, _done, feeder)
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                if log:
                    log(f"{label}중단 — 끝난 {cnt[0]}개는 저장됨, 다시 돌리면 이어서 계산합니다")
                raise
            if log:
                log(f"{label}동시 계산 중 오류({type(e).__name__}: {e}) — 남은 것은 원래대로 하나씩")
        finally:
            stop.set()
            if ticker:
                ticker.join(5)
        if cnt[0] != n_all:
            (log or print)(f"{label}⚠ 동시에 계산한 것 {cnt[0]}개 / 저장 안 된 {n_all}개 — 남은 {n_all - cnt[0]}개는 원래대로 하나씩 계산")   # 11-27 검토 — 말없이 느린 길로 가지 않게
        if log and peaks:
            log(f"{label}자식 하나당 메모리 최대 {max(peaks):.2f}GB · 지금 남은 메모리 {avail_gb() or float('nan'):.1f}GB")
        if log and missed:
            log(f"{label}⚠ 자식이 줄인 재료에 없는 것을 써서 전체 재료를 읽음(결과는 같음, 그 자식 메모리만 예전만큼): {', '.join(sorted(missed)[:8])}"
                + (f" 외 {len(missed) - 8}" if len(missed) > 8 else ""))
    out = [fn(**kw) for fn, kw in calls]                        # ③ 원래 함수 그대로 — 저장한 결과를 읽어 원래와 같은 반환값
    if log:
        log(f"{label}끝 — {_fmt(time.time() - t0)}")
    return out


_SW_MEMO = {}


def swaps_for(OPS, RUN_W, season, run_k, PA, SEA):
    """3번 · 8번 노트북의 RR_OF · X_OF 와 같은 계산을 하는 자식 프로세스용 객체 — `cached_parallel(swaps=…)` 에 넘김.
    (`X_OF = lambda d, S: IND.extras(SP.drop_pos(PA), OPS, SEA, S, RUN_W, d)` — SP.drop_pos(PA) 는 한 번만 만들어 둠)"""
    import _4_season_pit as SP
    k = (id(OPS), id(PA), id(SEA), season, tuple(sorted(RUN_W.items())))
    if k not in _SW_MEMO:
        _SW_MEMO.clear()
        pax = SP.drop_pos(PA, before=SEA.season)     # 11-26 — 노트북 X_OF 와 같게(그 시즌 전 타석 수로 가름)
        pm = getattr(SEA, "pa_f", None)       # 11-19 — 시즌 재료의 표가 같은 표면 그 표를 가리킴(자식에게 같은 표를 두 번 넘기지 않게 — 값은 같음). 11-30 — 흐름용 틀 pa_f(= `SP.drop_pos`)
        if pm is None:
            pm = getattr(SEA, "pa_m", None)
        if pm is not None and len(pm) == len(pax) and pm.equals(pax):
            pax = pm
        _SW_MEMO[k] = {"RR_of": RRof(OPS, RUN_W, season, run_k), "X_of": Xof(pax, OPS, SEA, RUN_W)}
    return _SW_MEMO[k]


# ============================================================ 5번 3 · 6 · 8부 — `_4_ps_replay.replay` 를 경기마다 동시에 (10-22)
def _replay_game(S, S_r, g, i, rd, common, recent, pri, cand, use, b9pre, P):
    """`_4_ps_replay.replay` 의 경기 하나(안쪽 반복) 그대로 — (그 경기 줄들, 새로 고른 최적9 {열쇠: 결과})."""
    import numpy as np
    import _4_postseason as PS
    import _4_ps_best9 as B9
    import _4_ps_replay as RP
    rec_lab = f"최근{P['recent_n']}"
    w_team, w_h2h, mix, pen, hfs = P["w_team"], P["w_h2h"], P["mix"], P["pen"], P["hfs"]
    rows, new9 = [], {}
    lus = {"실제": (list(g.home_lu), list(g.away_lu)),
           "시즌최다": (list(common[g.home]), list(common[g.away])),
           rec_lab: (list(recent[g.home]), list(recent[g.away]))}
    eh, ea = PS.exit_outs(S_r, g.home_sp, g.home, P["ratio"])[0], PS.exit_outs(S_r, g.away_sp, g.away, P["ratio"])[0]
    b9 = {}
    if P["best9"]:
        for tm, opp, sp, ex in ((g.home, g.away, g.away_sp, ea), (g.away, g.home, g.home_sp, eh)):
            key = (str(S["season"]), rd, tm, sp, int(ex)) + ((P["b9_tag"],) if P["b9_tag"] is not None else ())
            if key in b9pre:
                b9[tm] = b9pre[key]
            elif key in new9:
                b9[tm] = new9[key]
            else:
                b9[tm] = B9.best9(S_r, cand[tm], pri[tm], tm, opp, sp, ex, w_team, w_h2h, mix=mix,
                                  top_a=P["b9_top_a"], top_b=P["b9_top_b"], verbose=False, park=g.get("stadium"))
                new9[key] = b9[tm]
        lus["최적9"] = (list(b9[g.home]["lineup"]), list(b9[g.away]["lineup"]))
    if P["kinds"] is not None:
        lus = {k: v for k, v in lus.items() if k in set(P["kinds"])}
    caches = {}
    for src, (lh, la) in lus.items():
        ch, ca = caches.setdefault((g.home, tuple(lh)), {}), caches.setdefault((g.away, tuple(la)), {})
        for hl, hf in hfs.items():
            fh, fa = (hf["홈"], hf["원정"]) if hf else (None, None)
            pk = g.get("stadium")
            offs = {"예측 운용": (PS.offense(S_r, lh, g.home, g.away, g.away_sp, ea, w_team, w_h2h, cache=ch, mix=mix,
                                             pen_sp=(pen or {}).get((g.game_id, g.away)), hf=fh, park=pk),
                                  PS.offense(S_r, la, g.away, g.home, g.home_sp, eh, w_team, w_h2h, cache=ca, mix=mix,
                                             pen_sp=(pen or {}).get((g.game_id, g.home)), hf=fa, park=pk)),
                    "실제 운용": (RP.usage_offense(S_r, lh, g.home, g.away, use[(g.game_id, g.away)], w_team, w_h2h, cache=ch, hf=fh, park=pk),
                                  RP.usage_offense(S_r, la, g.away, g.home, use[(g.game_id, g.home)], w_team, w_h2h, cache=ca, hf=fa, park=pk))}
            for how, (oh, oa) in offs.items():
                if P["usages"] is not None and how not in set(P["usages"]):
                    continue
                r = PS.ps_simulate(oh, oa, n_games=P["n_sims"], seed=i, extra_max=P["extra_max"])
                H, A = r["home"], r["away"]
                for tm, opp, side, mine, theirs, a_my, a_op, lu in ((g.home, g.away, "홈", H, A, g.홈득점, g.원정득점, lh),
                                                                  (g.away, g.home, "원정", A, H, g.원정득점, g.홈득점, la)):
                    w, l = int((mine > theirs).sum()), int((mine < theirs).sum())
                    rows.append({"시즌": str(S["season"]), "game_id": g.game_id, "날짜": g.날짜, "라운드": g.라운드,
                                 "팀": tm, "상대": opp, "홈원정": side, "라인업": src, "홈이점": hl, "투수운용": how,
                                 "예상득점": round(float(mine.mean()), 3), "예상실점": round(float(theirs.mean()), 3),
                                 "승률": round(w / max(w + l, 1), 4), "실제득점": int(a_my), "실제실점": int(a_op),
                                 "선발": S["plab"].get(g.home_sp if side == "홈" else g.away_sp, ""),
                                 "상대선발": S["plab"].get(g.away_sp if side == "홈" else g.home_sp, ""),
                                 "타순": " ".join(S["blab"].get(c, c) for c in lu),
                                 "분포": "|".join(str(int(v)) for v in np.bincount(mine.astype(int))), "n_sims": int(P["n_sims"]),
                                 **({"엔진R/G": round(b9[tm]["value"], 4), "자리": " ".join(b9[tm]["pos"]),
                                     "최적9시험": "통과" if b9[tm]["test"]["통과"] else
                                     f"① {b9[tm]['test']['1위의 ① 순위']} · ② {b9[tm]['test']['1위의 ② 순위']}",
                                     "조합수": b9[tm]["n_combos"]} if src == "최적9" else {})})
    return rows, new9


def _replay_task(t):
    """자식 — 경기 하나. 새 타자 규칙(`_4_ps_rule.bat_rule`) 안에서 부른 경우 재료에 표시가 있어 자식에서도 같은 규칙을 켬."""
    import contextlib
    import _4_ps_rule as PR
    j, i, g, rd, path, b9pre = t
    t0 = time.time()
    if _RCACHE.get("path") != path:
        _RCACHE.clear()
        with open(path, "rb") as f:
            _RCACHE.update(pickle.load(f), path=path)
    R = _RCACHE
    S_r = R["S_r"]
    mark = S_r.get("_bat_rule")
    ctx = PR.bat_rule(S_r, mark[0], mark[1]) if mark else contextlib.nullcontext()
    try:
        with ctx:
            rows, new9 = _replay_game(_P["S"], S_r, g, i, rd, R["common"], R["recent"], R["pri"], R["cand"], R["use"], b9pre, _P)
    finally:
        if mark:
            S_r["_bat_rule"] = mark                     # bat_rule 이 끝날 때 지우는 표시를 되돌림(같은 라운드 다음 경기용)
    return j, rows, new9, time.time() - t0


def replay(S, G, p_post, hfs, raw_dir="raw", ratio=1.0, w_team=1.0, w_h2h=1.0, n_sims=5000, mix=None, pen=None,
           games=None, n_sp=4, min_recent=None, recent_n=None, extra_max=15, verbose=True,
           best9=False, b9_top_a=10, b9_top_b=3, b9_cache=None, b9_tag=None, kinds=None, usages=None,
           n_workers=None, per_worker_gb=1.5, progress=print):
    """`_4_ps_replay.replay` 와 같은 인자 · 같은 표(줄 순서까지) — 경기를 동시에(10-22).
    라운드 재료는 원래처럼 여기서 하나씩, 경기마다의 계산(최적9 · 라인업 × 홈 이점 × 투수 운용 시뮬레이션)만 나눔. 난수 seed = 경기 표 색인(원래와 같음).
    b9_cache 를 주면 원래처럼 이미 고른 최적9 는 다시 고르지 않고, 새로 고른 것은 경기 순서대로 b9_cache 에 더함.
    새 타자 규칙(`with PR.bat_rule(S, P0):` 안에서 부름)도 자식에서 같은 규칙을 켬."""
    import pandas as pd
    import _4_postseason as PS
    import _4_ps_best9 as B9
    games = PS.PS_SP_GAMES if games is None else games
    min_recent = PS.PS_SP_MIN_RECENT if min_recent is None else min_recent
    recent_n = PS.RECENT_N if recent_n is None else recent_n
    t0 = time.time()
    use = PS.ps_usage(p_post, list(G["game_id"]))
    E = PS.ps_entries(raw_dir, list(G["game_id"]))
    P = {"recent_n": recent_n, "w_team": w_team, "w_h2h": w_h2h, "mix": mix, "pen": pen, "hfs": hfs, "ratio": ratio, "best9": best9,
         "b9_tag": b9_tag, "b9_top_a": b9_top_a, "b9_top_b": b9_top_b, "kinds": kinds, "usages": usages, "n_sims": n_sims, "extra_max": extra_max}
    rounds, tasks = [], []
    tmpdir = tempfile.mkdtemp(prefix="kbo_par_rp_")
    try:
        for rd, G_r, S_r, common in PS.ps_rounds(S, G, raw_dir=raw_dir, mode="엔트리", games=games, n_sp=n_sp, min_recent=min_recent):
            teams = sorted(set(G_r["home"]) | set(G_r["away"]))
            x = E[E["game_id"].isin(set(G_r["game_id"]))]
            ent = {tm: set(x.loc[x["팀"] == tm, "code"]) for tm in teams}
            recent = {}
            for tm in teams:
                ids = set(PS.recent_games(S["p"], tm, recent_n))
                recent[tm] = PS.ps_common_lineup(S["p"][S["p"]["game_id"].isin(ids)], tm, ent[tm])[0]
            pri = cand = None
            if best9:
                pri = {tm: B9.positions(raw_dir, tm, S["season"], recent_n) for tm in teams}
                cand = {tm: B9.candidates(S, tm, ent[tm]) for tm in teams}
            ug = {k: v for k, v in use.items() if k[0] in set(G_r["game_id"])}
            rounds.append((rd, G_r, {"S_r": S_r, "common": common, "recent": recent, "pri": pri, "cand": cand, "use": ug}))
        j = 0
        for ri, (rd, G_r, R) in enumerate(rounds):
            path = os.path.join(tmpdir, f"round_{ri}.pkl")
            for i, g in G_r.iterrows():
                tasks.append((j, i, g, rd, path, ri))
                j += 1
        n_all = len(tasks)
        nw, why = auto_workers(n_all, per_worker_gb) if n_workers is None else (max(1, int(n_workers)), "직접 지정")
        nw = min(nw, max(1, n_all))
        if progress:
            progress(f"  {S['season']} {n_all}경기 — " + (f"동시 {nw}개 ({why})" if nw > 1 else f"하나씩 ({why})"))
        b9c = b9_cache if b9_cache is not None else {}
        S_small = {"season": S["season"], "plab": S["plab"], "blab": S["blab"]}   # 경기 계산이 S 에서 쓰는 것만(자식 메모리 절약)

        def pre(g, rd):
            """그 경기 두 팀의 최적9 열쇠 중 이미 고른 것."""
            if not best9:
                return {}
            out = {}
            for tm, sp, side_team in ((g.home, g.away_sp, g.away), (g.away, g.home_sp, g.home)):
                for k in b9c:
                    if k[:4] == (str(S["season"]), rd, tm, sp) and (b9_tag is None or k[-1] == b9_tag):
                        out[k] = b9c[k]
            return out
        out, secs = {}, []

        def _tick(t, sec):
            secs.append(sec)
            if progress:
                left = sum(secs) / len(secs) * (n_all - len(secs)) / nw
                progress(f"    [{len(secs)}/{n_all}] {t[3]} {t[2].away}@{t[2].home} {_fmt(sec)} · 경과 {_fmt(time.time() - t0)} · 남은 예상 {_fmt(left)}")
        if nw == 1:
            for t in tasks:
                s0 = time.time()
                R = rounds[t[5]][2]
                rows, new9 = _replay_game(S_small, R["S_r"], t[2], t[1], t[3], R["common"], R["recent"], R["pri"], R["cand"], R["use"],
                                          b9c if best9 else {}, P)
                out[t[0]] = rows
                if b9_cache is not None:
                    b9_cache.update(new9)
                _tick(t, time.time() - s0)
        else:
            for ri, (rd, G_r, R) in enumerate(rounds):
                with open(os.path.join(tmpdir, f"round_{ri}.pkl"), "wb") as f:
                    pickle.dump(R, f, protocol=4)
            new_all = {}
            by_j = {t[0]: t for t in tasks}
            order = sorted(tasks, key=lambda t: (not (best9 and "LG" in (t[2].home, t[2].away)), t[0]))

            def _done(t_, r):
                out[r[0]] = r[1]; new_all[r[0]] = r[2]
                _tick(by_j[r[0]], r[3])
            _pool(_replay_task, [(t[0], t[1], t[2], t[3], t[4], pre(t[2], t[3])) for t in order], nw, dict(P, S=S_small), _done)
            if b9_cache is not None:
                for jj in range(n_all):                  # 원래처럼 경기 순서대로 더함(이미 있는 열쇠는 그대로)
                    for k, v in new_all.get(jj, {}).items():
                        b9_cache.setdefault(k, v)
        rows = [r for jj in range(n_all) for r in out[jj]]
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
    return pd.DataFrame(rows)


class EntriesOf:
    """5번 12부 `lambda g, E=E: PR.entries(E, g)` 와 같은 계산 — 다른 프로세스로 넘길 수 있는 객체(경기 → 양 팀 엔트리)."""
    def __init__(self, E):
        self.E = E

    def __call__(self, g):
        import _4_ps_rule as PR
        return PR.entries(self.E, g)


# ============================================================ 3번 8부 (2) ① — 경기 목록을 나눠 동시에 (10-22)
def _split_task(t):
    """자식 — 원래 함수를 경기 목록 한 조각으로. 반환 (조각 번호, 결과, 걸린 초)."""
    i, part = t
    t0 = time.time()
    fn, kw, arg = _P["fn"], _P["kw"], _P["arg"]
    return i, fn(**dict(kw, **{arg: part})), time.time() - t0


def _swaps_ok(kw, swaps, d):
    """노트북 lambda(RR_of · X_of)와 넘길 객체가 날짜 d 에서 같은 값을 내는가."""
    SEA = kw.get("SEA")
    S = SEA.state(d) if SEA is not None else None
    for nm, rep in (swaps or {}).items():
        o = kw.get(nm)
        if o is None:
            continue
        if not (_same(o(d), rep(d)) if nm.lower().startswith("rr") else _same(o(d, S), rep(d, S))):
            return False
    return True


def split_games(fn, kw, arg="games", swaps=None, n_workers=None, per_worker_gb=0.75, chunks_per_worker=3, log=print, label=""):
    """경기마다 서로 영향이 없는(난수 없음 · 앞 경기 결과를 안 씀) 원래 함수를 경기 목록(kw[arg], DataFrame)을 차례대로 나눠
    동시에 — 조각 결과(DataFrame)를 원래 순서대로 이어 붙임(`ignore_index`) → 하나씩 돌린 것과 같은 표.
    예: `_4_base_runs.season_base_runs`(3번 8부 (2) ① 엔진 기준 득점). n_workers 1 이면 원래 함수 그대로."""
    import numpy as np
    import pandas as pd
    G = kw[arg]
    nw, why = auto_workers(len(G), per_worker_gb) if n_workers is None else (max(1, int(n_workers)), "직접 지정")
    nw = min(nw, max(1, len(G)))
    if nw > 1 and swaps and len(G) and not _swaps_ok(kw, swaps, G.game_date.iloc[0]):
        nw, why = 1, "노트북 RR_OF · X_OF 와 동시 계산용 객체의 값이 달라 하나씩"
    if nw <= 1:
        if log:
            log(f"{label}{len(G)}경기 — 하나씩 ({why})")
        return fn(**kw)
    t0 = time.time()
    k = min(len(G), nw * chunks_per_worker)
    idx = np.array_split(np.arange(len(G)), k)
    tasks = [(i, G.iloc[ix]) for i, ix in enumerate(idx) if len(ix)]
    kw2 = {a: v for a, v in kw.items() if a != arg}
    kw2.update(swaps or {})
    if "log" in kw2:
        kw2["log"] = None
    out, cnt = {}, [0]
    if log:
        log(f"{label}{len(G)}경기 — {len(tasks)}조각 · 동시 {nw}개 ({why})")

    def _done(t, r):
        out[r[0]] = r[1]; cnt[0] += len(t[1])
        import _4_ver as _VER
        _VER.progress(cnt[0], len(G), label)                 # 11-30 — 실행 시간 규칙: 도는 중 '끝날 예상'을 멈추는 선과 견줌(넘어도 멈추지 않고 알림만)
        if log:
            left = (time.time() - t0) / max(cnt[0], 1) * (len(G) - cnt[0])
            log(f"  {label}[{cnt[0]}/{len(G)}경기] 경과 {_fmt(time.time() - t0)} · 남은 예상 {_fmt(left)}")
    _pool(_split_task, tasks, nw, {"fn": fn, "kw": kw2, "arg": arg}, _done)
    res = pd.concat([out[i] for i, _ in tasks], ignore_index=True)
    if log:
        log(f"{label}끝 — {_fmt(time.time() - t0)}")
    return res


# ============================================================ 3번 9부 — 라인업 네 가지 확인 시뮬레이션을 동시에 (10-22)
_MC_LABS = ("최적", "예상", "실제", "실제9최적")


def _mc_task(t):
    """자식 — `_4_pen_pick.mc_compare` 를 라인업 하나만 남긴 g 로(라인업마다 같은 seed 로 새로 굴리므로 하나씩과 같은 값)."""
    import _4_pen_pick as PP
    lab = t
    P = _P
    g = {k: v for k, v in P["g"].items() if k == lab or k not in _MC_LABS}
    return lab, PP.mc_compare(P["SEA"], P["row"], P["ent"], g, P["n"], P["B"], P["M"], seed=P["seed"], RR=P["RR"], X=P["X"])


def mc_compare(SEA, row, ent, g, n, B, M, seed=0, RR=None, X=None, n_workers=None, per_worker_gb=1.0, log=print):
    """`_4_pen_pick.mc_compare` 와 같은 표 — 라인업(최적 · 예상 · 실제 · 실제9최적)마다 동시에. RR · X 는 값(노트북에서 그날 것으로 계산해 넘김)."""
    import pandas as pd
    import _4_pen_pick as PP
    labs = [l for l in _MC_LABS if g.get(l)]
    nw, why = auto_workers(len(labs), per_worker_gb) if n_workers is None else (max(1, int(n_workers)), "직접 지정")
    nw = min(nw, max(1, len(labs)))
    if nw <= 1:
        return PP.mc_compare(SEA, row, ent, g, n, B, M, seed=seed, RR=RR, X=X)
    t0 = time.time()
    out = {}
    if log:
        log(f"라인업 {len(labs)}개 — 동시 {nw}개 ({why})")
    _pool(_mc_task, labs, nw, {"SEA": SEA, "row": row, "ent": ent, "g": g, "n": n, "B": B, "M": M, "seed": seed, "RR": RR, "X": X},
          lambda t, r: out.__setitem__(r[0], r[1]))
    if log:
        log(f"끝 — {_fmt(time.time() - t0)}")
    return pd.concat([out[l] for l in labs], ignore_index=True)


# ============================================================ 11-11 — 하나씩 돌던 세 곳을 동시에(9 · 11번 4부 · 5번 23부 · 4번 1부)
def model_cv_kinds(PTB, folder, key, log=None):
    """9 · 11번 4부 — 공 난이도 모형 다섯(`_4_pitchdiff.KINDS`)의 교차검증을 모형마다 저장. 노트북이 하던 것과 같은 이름 · 열쇠 · 값
    (`SS.cached(folder, '공모형시험_{모형}', key, BD.model_cv(PTB, 모형))`) — `cached_parallel(prefix='공모형시험_', dummy=(None, None))` 로 모형끼리 동시에.
    반환 {모형: (표, 고른 k)}."""
    import _4_season_sim as SS
    import _4_pitchdiff as BD
    out = {}
    for kind in BD.KINDS:
        v, hit = SS.cached(folder, f"공모형시험_{kind}", key, lambda kind=kind: BD.model_cv(PTB, kind))
        out[kind] = v
        if log and not hit:
            log(f"  공 모형 {kind} 계산")
    return out


def ps23_games(SEA, G, RV, PEN, pull_c, crisis, fat, spr, W, E_of, app, pool, OPS12, PA_REG, n, seed, sn, folder, key, log=print):
    """5번 23부 — 한 시즌 포스트시즌 경기마다 판(지금 · 선발 3칸 · 불펜 새 · 둘 다)을 같은 seed 로 굴려 경기마다 저장.
    노트북 23부의 `calc` 와 경기 반복문을 그대로 옮긴 것(저장 이름 'c_경기_{game_id}' · 열쇠 · 값 · seed(seed + 경기 순번) 같음) —
    `cached_parallel(prefix='c_경기_', dummy=([], []))` 로 경기끼리 동시에. 반환 (행 목록, 등판 목록)."""
    import numpy as np
    import _4_season_sim as SS
    import _4_season_run as RS
    import _4_season_ind as IND
    import _4_ps_sched as SC

    def calc(i, row):
        gid, date = row.game_id, row.game_date
        S = SEA.state(date)
        RR = RS.runner_rates(OPS12, W, upto=str(date).replace("-", ""), cur_season=SEA.season,
                             k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
        X = IND.extras(PA_REG, OPS12, SEA, S, W, date)
        ent = E_of(gid)
        lu = {t: SS.actual_side(SEA.pa, gid, t) for t in (row.home_team, row.away_team)}
        sp = {t: lu[t][1] for t in lu}
        pens, av = {}, {}
        for t in lu:
            pens[t], a_ = SC.pen_for(SEA, S, t, sp[t], ent.get(t, {}), pool, app, date, fat, spr)
            av.update(a_)
        act = {t: SC._fill(S, list(lu[t][0]), ent.get(t, {}).get("타자", [])) for t in lu}
        H, A = row.home_team, row.away_team
        rows, use = [], []
        for name, rules in RV.items():
            r = SC.play(SEA, S, RR, X, H, A, act[H], act[A], sp[H], sp[A], pens[H], pens[A], av, pull_c,
                        row.stadium, n, seed + i, crisis, plog=True, rules=rules)
            hw = float((r["home"] > r["away"]).mean()); tie = float((r["home"] == r["away"]).mean())
            for t, side in ((H, "home"), (A, "away")):
                a = r["pit_games"][sp[t]]; a = a[a[:, 0] >= 0]; o = a[:, 0].astype(int)
                rows.append(dict(시즌=sn, game_id=gid, 날짜=date, 팀=t, 상대=A if t == H else H, 홈원정="홈" if t == H else "원정", 판=name, 선발=sp[t],
                                 이닝평균=o.mean() / 3, 이닝중앙=float(np.median(o)) / 3, 조기강판확률=float((o <= 6).mean()),
                                 선발실점=float(a[:, 1].mean()), 선발책임실점=float(a[:, 7].mean()), 투구평균=float(a[:, 6].mean()),   # 11-25 선발책임실점 = 책임 주자(9.16) 기준
                                 실점평균=float(r["away" if t == H else "home"].mean()),
                                 승률=(hw if t == H else 1 - hw - tie) / max(1 - tie, 1e-9)))
                for p in dict.fromkeys(pens[t]):
                    use.append(dict(시즌=sn, game_id=gid, 팀=t, 판=name, code=p, 등판확률=float(r["papp"].get(p, 0.0)),
                                    마무리=(p == PEN["closer"].get(t))))
        return rows, use

    ROWS, USE = [], []
    for i, row in enumerate(G.itertuples(index=False)):
        t0 = time.time()
        (rw, us), hit = SS.cached(folder, f"c_경기_{row.game_id}", SS.key(key, row.game_id, [(k, v.key() if v else None) for k, v in RV.items()]),
                                  lambda i=i, row=row: calc(i, row))
        ROWS += rw; USE += us
        if log:
            log(f"  {row.game_date} {row.away_team}@{row.home_team} — {'저장한 결과' if hit else f'{time.time() - t0:.0f}초'}")
    return ROWS, USE


def _memo_task(i):
    """자식 — 모듈 함수 하나를 부름. _P['jobs'][i] = (모듈 이름, 함수 이름, 위치 인자, 이름 인자)."""
    import importlib
    t0 = time.time()
    mod, fn, args, kw = _P["jobs"][i]
    return getattr(importlib.import_module(mod), fn)(*args, **kw), time.time() - t0


def memo_parallel(MEMO, jobs, n_workers=None, per_worker_gb=2.0, log=print):
    """4번 1부 — `MEMO(이름, 계산함수, extra=…)` 로 저장하는 서로 독립인 계산 여러 개를 동시에 미리 계산해 **MEMO 와 같은 자리 · 같은 열쇠**로 저장.
    그다음 노트북이 원래대로 `MEMO(…)` 를 부르면 저장한 결과를 읽음(이미 저장돼 있던 것 · 하나만 남은 것은 건드리지 않음 — 원래대로 계산).
    jobs = [(이름, 노트북 계산함수, extra, (모듈 이름, 함수 이름, 위치 인자, 이름 인자), 뒤처리 또는 None)]
      노트북 계산함수 = 열쇠를 만드는 데만 씀(부르지 않음). 자식 프로세스는 모듈 함수를 부르고, 그 결과에 뒤처리(부모에서)를 한 값이
      노트북 계산함수의 결과와 같아야 함(같은 식을 두 번 적는 것이므로 노트북 함수를 고치면 여기도 같이).
    문제가 생기면(직렬화 · 자식 오류) 알리고 그만둠 — 노트북의 MEMO 가 하나씩 계산(결과 같음). 반환 동시에 계산한 이름들."""
    todo = []
    for job in jobs:
        label, fn, extra = job[0], job[1], job[2]
        try:
            if not MEMO.ready(label, fn, extra=extra):
                todo.append(job)
        except Exception as e:
            if log:
                log(f"[동시] {label} — 저장 여부 확인 실패({type(e).__name__}), 원래대로")
    if len(todo) < 2:
        return []
    nw, why = auto_workers(len(todo), per_worker_gb) if n_workers is None else (max(1, int(n_workers)), "직접 지정")
    nw = min(nw, len(todo))
    if nw < 2:
        if log:
            log(f"[동시] {len(todo)}개 — 하나씩 ({why})")
        return []
    if log:
        log(f"[동시] {' · '.join(j[0] for j in todo)} — 동시 {nw}개 ({why})")
    t0 = time.time()
    done = []

    def _done(i, r):
        label, fn, extra, _call, post = todo[i]
        out = r[0] if post is None else post(r[0])
        k, vals = MEMO._key(fn, extra=extra)
        path = MEMO._path(label)
        os.makedirs(MEMO.dir, exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(out, f, protocol=4)
        os.replace(path + ".tmp", path)
        MEMO.rec.set(label, {"열쇠": k, "값": vals})
        MEMO.rec.save()
        done.append(label)
        if log:
            log(f"  [동시] {label} 끝 — {_fmt(r[1])} (경과 {_fmt(time.time() - t0)})")
    try:
        _pool(_memo_task, list(range(len(todo))), nw, {"jobs": [j[3] for j in todo]}, _done)
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        if log:
            log(f"[동시] 오류({type(e).__name__}: {e}) — 남은 것은 원래대로 하나씩")
    return done

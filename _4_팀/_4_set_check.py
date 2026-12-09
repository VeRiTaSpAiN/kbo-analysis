"""설정 값 견주기 — 노트북마다 같아야 하는 설정 값(12-04 사용자 결정 — 열한째 · 열두째 · 열셋째 물음)
================================================================================================
노트북 설정 셀이 `check(노트북 이름, {뜻 이름: 값})` 을 부름:
  ① 자기 값 · 적은 시각을 `결과/_설정_{노트북 이름}.json` 에 씀(임시 파일 → 바꿔 넣기). 다른 노트북의 .ipynb 는 열지 않음.
  ② 다른 대상 노트북의 기록 파일만 읽어 같은 뜻 이름의 값을 견줌.
     상대 기록 없음(아직 안 돌림)   → 경고 줄만(예: '7 · 8번 기록 없음 — 처음 돌 때 확인됨')
     값이 다름                       → 오류로 멈춤(어느 노트북이 언제 어떤 값)
     기록이 깨짐(읽을 수 없음)       → 경고 줄 + `결과/_실행알림.csv` 한 줄(칸 = `_1_eta.ALERT_COLS`), 계속 돎
뜻 이름: 노트북마다 변수 이름이 달라도 같은 뜻이면 같은 뜻 이름으로 넘김
  '아시아쿼터 타자 외국인 묶음' = 2번 13부 코드 셀 34 `RE_ASIA_BAT_AS_FOREIGN` · 3 · 옛 7 · 날짜별 7 · 8번 설정 셀 `ASIA_BAT_AS_FOREIGN`.
대상 노트북(TARGETS) — 옛 7번(`_7_season_2027`)은 날짜별 7번으로 바꿔 끼울 때(12-01 결정 — 리허설 통과 뒤) 여기서 뺌.
검사 자체는 계산이 아니라 저장 이름표에 영향 없음(값은 각 노트북 CFG · 셀이 이름표에 넣음).
"""
import datetime
import json
import os

import _paths
import _1_eta as ETA

TARGETS = ("_2_records", "_3_season_sim", "_7_season_2027", "_7_season_2027_날짜별", "_8_mirror_test")
PREFIX = "_설정_"


def path_of(notebook):
    return os.path.join(_paths.OUT, f"{PREFIX}{notebook}.json")


def _now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S")


def _write(notebook, values):
    rec = {"노트북": notebook, "값": values, "적은 때": _now()}
    p = path_of(notebook)
    tmp = p + f".{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return rec


def check(notebook, values):
    """notebook = 이 노트북 이름(TARGETS 가운데 하나), values = {뜻 이름: 값}(JSON 으로 쓸 수 있는 값 — True · 숫자 · 글).
    반환 {'없음': [...], '같음': [...]}. 값이 다르면 ValueError 로 멈춤."""
    if notebook not in TARGETS:
        raise ValueError(f"set_check: 대상이 아닌 노트북 {notebook!r} — {TARGETS}")
    if not isinstance(values, dict) or not values:
        raise ValueError("set_check: values 는 {뜻 이름: 값} 이어야 합니다")
    json.dumps(values, ensure_ascii=False)                               # 못 쓰는 값이면 여기서 멈춤
    _write(notebook, values)
    none, same, diff = [], [], []
    for other in TARGETS:
        if other == notebook:
            continue
        p = path_of(other)
        if not os.path.exists(p):
            none.append(other)
            continue
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            ov = rec["값"]
            if not isinstance(ov, dict):
                raise ValueError("'값' 이 dict 아님")
        except (OSError, ValueError, KeyError, TypeError) as e:
            msg = f"설정 기록 파일을 읽을 수 없음({type(e).__name__}: {e}) — {os.path.basename(p)} · 그 노트북을 다시 돌리면 새로 씀"
            print(f"⚠️ 경고 — {msg}")
            ETA.alert_note(notebook, msg, first="설정 값 견주기")
            continue
        for k, v in values.items():
            if k not in ov:
                continue
            if ov[k] != v:
                diff.append(f"'{k}': 이 노트북({notebook}) {v!r} ≠ {other} {ov[k]!r}({rec.get('적은 때', '?')})")
            else:
                same.append(f"{other}({k})")
    if none:
        print(f"⚠️ 경고 — 설정 값 견주기: {' · '.join(none)} 기록 없음 — 처음 돌 때 확인됨")
    if not same and not diff and len(none) < len(TARGETS) - 1:          # 검토 — 상대 기록은 있는데 같은 뜻 이름이 하나도 없으면(이름 오타 등) 경고
        print(f"⚠️ 경고 — 설정 값 견주기: 상대 기록에 같은 뜻 이름({', '.join(values)})이 없어 견준 것 0 — 뜻 이름을 확인하세요")
    if diff:
        raise ValueError("설정 값이 노트북끼리 다릅니다 — 같은 값으로 맞추세요:\n  " + "\n  ".join(diff))
    if same:
        print(f"설정 값 견주기 — 같음: {' · '.join(same)}")
    return {"없음": none, "같음": same}

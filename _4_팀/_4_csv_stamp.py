"""2번이 쓰고 4번이 읽는 CSV 의 '만든 코드' 지문 — 12-04 여덟째 사용자 결정(4번 '④ 에 없는 값' 경고를 코드 지문으로)
================================================================================================
2번 47 · 45 · 49 · 53 · 54부가 CSV 를 쓸 때 옆에 `<CSV 이름>.지문.json` 을 적음(`write`):
  {"표": 대응표 이름, "함수": [...], "코드 지문": `_1_auto.calc_hash(그 함수들)`(AST — 주석 · 설명 글 빼고, 그 함수들이 실제로 부르는 코드까지),
   "원본": `_1_auto.file_stamp(kbo_all_regular.csv)`(크기 + 수정 시각), "파이썬": "3.11", "적은 때": 그 PC 시각}
4번(`_4_goal100.extra_values` · `_4_goal_more.extra_more` · `moved_runs` — 12-04 넣음)이 `warn`(= `check` + 경고 · 알림) 으로 지금 코드 지문 · 원본 지문 · 2027 판정 표 지문과 견줘
다르거나 지문 파일이 없으면(옛 CSV) 경고 줄 + `결과/_실행알림.csv` 한 줄을 남기고 계속 돎.
대응표(CSV → 값을 만드는 모듈 함수)는 이 파일 `TABLE` 한 곳에만 둠.
한계: 노트북 설정 값(53부 `IH_RULE` · 시즌 목록 등)과 노트북 셀 코드는 지문에 없음 — 모듈 코드 · 원본 자료만.
  지문은 '적은 때의 코드'(쓸 때 지금 .py 로 셈) — 값이 저장본(MEMO)에서 나왔을 때 그 저장본 열쇠가 대응표 함수를 다 덮지 않으면(53부 `build_boxscores` ·
  54부 `_3_speed_group.table` · 49부 포수 `raw_lineups` 처럼 저장본 밖에서 부르는 것) 옛 코드 값에 새 지문이 붙을 수 있음.
코드 지문은 디스크의 .py 로 셈 — 노트북이 모듈을 읽은 뒤 .py 를 고치고 다시 읽지 않았으면 실제로 돈 코드와 다를 수 있음.
파이썬 판이 다르면(윈도 3.11 · 우분투 3.12) AST 꼴이 달라 지문이 늘 다르게 나오므로, 판이 다르면 '견줄 수 없음'으로 경고(지문을 적고 읽는 쪽은 모두 윈도).
"""
import glob
import importlib
import json
import os
import sys
import time

import _1_auto as AUTO
import _1_eta as ETA              # 12-04 사용자 5 — 알림 CSV 한 줄(`ETA.alert_note`) — 계산 지문에는 안 들어감(경고만)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(_ROOT, "kbo_all_regular.csv")
SUFFIX = ".지문.json"
_WARNED = set()                   # 이 실행에서 이미 알린 (파일, 표, 문제) — `warn` 이 같은 알림을 두 번 남기지 않게

# CSV(결과 폴더 안 이름 꼴) → 그 값을 만드는 모듈 함수 — 2번 셀이 실제로 부르는 함수(12-04 code-explorer 조사)
TABLE = {
    "47부 타격주루": {"글": "2_타격주루득점_*.csv", "함수": ["_3_bat_run_value.season"], "판정표": ["_3_walkoff.stamp", "_3_hidden_bunt.stamp", "_3_re24pp.stamp"]},      # 12-05 사용자 답 4 · 12-04 14번 — 끝내기 · 숨은 번트 · 2027 분석 판정 표 내용
    "45부 조정실책": {"글": "2_조정실책_선수_*.csv", "함수": ["_3_re24.pa_states", "_3_re24pp.analysis_re_table", "_3_error_adj.build", "_3_error_adj.by_player"],
                  "판정표": ["_3_error_adj.stamp", "_3_walkoff.stamp"]},          # 12-04 사용자 1 · 4 — (b) 분석 표 · 2027 실책 판정 표 · 끝내기 판정 표(분석 표가 끝내기를 뺌)
    "49부 폭투포일 투수": {"글": "2_폭투포일_투수_*.csv", "함수": ["_2_wild_pitch.events", "_2_wild_pitch.pitchers"]},
    "49부 폭투포일 포수": {"글": "2_폭투포일_포수_*.csv", "함수": ["_2_wild_pitch.events", "_2_wild_pitch.catchers", "_4_season_lineup.raw_lineups"]},
    "53부 승계주자": {"글": "승계주자_조정자책.csv", "함수": ["_2_inherited.walk", "_2_inherited.pitcher_table", "_2_kbo_pitching.build_boxscores"]},
    "53부 옮긴실점": {"글": "승계주자_옮긴실점.csv", "함수": ["_2_inherited.walk", "_2_inherited.pitcher_table", "_2_kbo_pitching.build_boxscores"]},     # 12-04 사용자 5 — 4번 5부 `moved_runs` 가 읽음
    "54부 대주자": {"글": "대주자_교체.csv", "함수": ["_3_pinch_value.pinch_runs_new", "_3_pinch_value.pinch_runs", "_3_speed_group.table", "_2_inherited.walk"], "판정표": ["_3_speed_group.csv_stamp"]},      # 12-05 — 발 묶음 표 내용
    # 12-05 사용자 답 4 — 2번 58부 감독 책임 횟수(4번 16부 `_4_goal_more.blame_counts` 가 읽음). 함수 = 16부 계산 전체(`build` 가 `manager_blame` 까지 부름) · 판정표 = 2027 이후 '감독 실수' 줄
    "58부 감독책임 팀별": {"글": "2_감독책임_팀별_*.csv", "함수": ["_4_runs_allowed.build", "_4_runs_allowed.blame_tables", "_4_runs_allowed.run_table", "_4_runs_allowed.record_table", "_4_runs_allowed.official_lines", "_4_er_judge.load_pa", "_4_season_sim.pa_table"], "판정표": ["_4_runs_allowed.judge_file_stamp", "_4_runs_allowed.er_file_stamp", "_4_runs_allowed.pages_stamp"]},      # 12-05 묶음 3 리뷰 — 재료 만드는 코드 · 자책 판정표 · 공식 리뷰 페이지도
    "58부 감독책임 투수별": {"글": "2_감독책임_투수별_*.csv", "함수": ["_4_runs_allowed.build", "_4_runs_allowed.blame_tables", "_4_runs_allowed.run_table", "_4_runs_allowed.record_table", "_4_runs_allowed.official_lines", "_4_er_judge.load_pa", "_4_season_sim.pa_table"], "판정표": ["_4_runs_allowed.judge_file_stamp", "_4_runs_allowed.er_file_stamp", "_4_runs_allowed.pages_stamp"]},      # 12-05 묶음 3 리뷰 — 재료 만드는 코드 · 자책 판정표 · 공식 리뷰 페이지도
}


def _funcs(key):
    if key not in TABLE:
        raise KeyError(f"csv_stamp: 대응표에 없는 이름 {key!r} — {list(TABLE)}")
    out = []
    for q in TABLE[key]["함수"]:
        mod, fn = q.rsplit(".", 1)
        out.append(getattr(importlib.import_module(mod), fn))      # 없는 함수면 AttributeError 로 멈춤(대응표가 낡은 것)
    return out


def fingerprint(key):
    """그 표 함수들의 지금 코드 지문(`_1_auto.calc_hash`)."""
    return AUTO.calc_hash(*_funcs(key))


def judge_stamps(key):
    """그 표가 읽는 2027 직접 판정 표 지문들 {함수 이름: 지문 또는 None(표 없음)} — 대응표 '판정표' 칸(12-04 사용자 4)."""
    out = {}
    for q in TABLE[key].get("판정표", []):
        mod, fn = q.rsplit(".", 1)
        out[q] = getattr(importlib.import_module(mod), fn)()
    return out


def _py():
    return f"{sys.version_info[0]}.{sys.version_info[1]}"


def stamp_path(csv_path):
    return csv_path + SUFFIX


def write(csv_path, key):
    """CSV 옆에 지문 파일을 적음(CSV 를 쓴 바로 뒤에 부름). 돌려줌: 적은 내용."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"csv_stamp.write: CSV 가 없습니다 {csv_path}")
    fp = fingerprint(key)                                                # 없는 표 이름이면 여기서 알기 쉬운 말로 멈춤
    rec = {"표": key, "함수": TABLE[key]["함수"], "코드 지문": fp, "판정표": judge_stamps(key), "원본": AUTO.file_stamp(SRC),
           "CSV": AUTO.file_stamp(csv_path), "파이썬": _py(), "적은 때": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = stamp_path(csv_path) + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        os.replace(tmp, stamp_path(csv_path))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return rec


def check(csv_path, key):
    """4번이 부름(2단계) — 문제 목록(빈 목록이면 괜찮음). 지문 파일 없음 · 파이썬 판 다름 · 코드 지문 다름 · 원본 지문 다름."""
    p = stamp_path(csv_path)
    if not os.path.exists(p):
        return [f"지문 파일 없음(옛 CSV — 2번을 다시 돌려야 함): {os.path.basename(csv_path)}"]
    try:                                                                 # 검토 — 깨진 지문 파일 · 모듈을 못 읽어도 4번은 멈추지 않고 경고(머리말 약속)
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if not isinstance(rec, dict):
            raise ValueError("dict 아님")
    except (OSError, ValueError) as e:
        return [f"지문 파일을 읽을 수 없음({type(e).__name__}: {e}): {os.path.basename(p)}"]
    why = []
    if rec.get("CSV") != AUTO.file_stamp(csv_path):                     # 검토 — CSV 를 다시 썼는데 지문은 옛것(짝이 안 맞음)
        why.append("CSV 가 지문을 적은 뒤에 바뀜(지문이 그 CSV 것이 아님) — 2번을 다시 돌려야 함")
    if rec.get("표") != key:
        why.append(f"지문 파일의 표 이름이 다름({rec.get('표')} ≠ {key})")
    if rec.get("파이썬") != _py():
        why.append(f"파이썬 판이 달라 코드 지문을 견줄 수 없음(적은 판 {rec.get('파이썬')} · 지금 {_py()})")
    else:
        try:
            now = fingerprint(key)
        except Exception as e:                                           # 모듈 · 함수를 못 찾음(이름이 바뀜 등) — 경고로
            now = None
            why.append(f"지금 코드 지문을 못 셈({type(e).__name__}: {e})")
        if now is not None and rec.get("코드 지문") != now:
            why.append(f"만든 코드가 바뀜({', '.join(TABLE[key]['함수'])}) — 2번 {key.split()[0]} 를 다시 돌려야 함")
    try:                                                                 # 12-04 사용자 4 — 2027 직접 판정 표를 CSV 를 만든 뒤에 고쳤나
        js = judge_stamps(key)
    except Exception as e:
        js = None
        why.append(f"판정표 지문을 못 셈({type(e).__name__}: {e})")
    if js and "판정표" not in rec:                                       # 검토 — 12-04 전에 적은 지문(판정표 칸 없음)은 따로 알림
        why.append("옛 지문 파일(판정표 칸 없음) — 2번을 다시 돌려야 함")
    elif js is not None and js and rec.get("판정표", {}) != js:
        why.append(f"2027 판정 표가 CSV 를 만든 뒤에 바뀜({', '.join(k for k in js if (rec.get('판정표') or {}).get(k) != js[k])}) — 2번 {key.split()[0]} 를 다시 돌려야 함")
    if AUTO.file_stamp(SRC) is None:                                     # 검토 — 원본이 없으면 None == None 으로 조용히 통과하지 않게
        why.append(f"원본을 찾을 수 없음 {SRC}")
    elif rec.get("원본") != AUTO.file_stamp(SRC):
        why.append("원본 kbo_all_regular.csv 가 CSV 를 만든 뒤에 바뀜 — 2번을 다시 돌려야 함")
    return why


def warn(csv_path, key, notebook="_4_goal_100wins", where=""):
    """4번이 CSV 를 읽을 때 부름(12-04 사용자 5) — `check` 의 문제가 있으면 경고 줄 + `결과/_실행알림.csv` 한 줄(파일 하나에 한 줄). 멈추지 않음.
    반환: 문제 목록(빈 목록이면 괜찮음)."""
    try:
        why = check(csv_path, key)
    except Exception as e:                                               # 검사 자체가 깨져도 4번은 계속(경고로)
        why = [f"지문 검사를 못 함({type(e).__name__}: {e})"]
    seen = (os.path.abspath(csv_path), key, tuple(why))
    if why and seen in _WARNED:                                          # 검토 — 같은 실행에서 같은 파일 · 같은 문제는 한 번만(팀마다 부를 때 알림이 쌓이지 않게)
        return why
    _WARNED.add(seen)
    if why:
        name = os.path.basename(csv_path)
        print(f"⚠️ 경고 — {name}({key}){' · ' + where if where else ''}: " + " / ".join(why) + " — 값은 이 CSV 그대로 씀(계속 돎)")
        ETA.alert_note(notebook, f"{name}({key}) — " + " / ".join(why), first=where)
    return why


def pick(out_dir, key, notebook="_4_goal_100wins", where=""):
    """대응표 글 꼴로 CSV 하나를 고름(`latest` 와 같은 규칙 — '_합_' · 지문 파일 빼고 이름순 마지막). 후보가 둘 이상이면 고른 것 · 나머지를
    경고 줄 + 알림 CSV 에 남김(12-04 — 47부 `2_타격주루득점_2024_2026.csv`(11-09) 가 `2022_2026`(12-04) 보다 이름순 뒤라 옛 파일이 골라짐 — 어느 것을 고를지는 사용자 물음).
    반환: 경로 또는 None."""
    fs = sorted((f for f in glob.glob(os.path.join(glob.escape(out_dir), TABLE[key]["글"])) if "_합_" not in os.path.basename(f) and not f.endswith(SUFFIX)),
                key=lambda f: (os.path.getmtime(f), f))          # 12-05 사용자 답 ⑬ · 22 — 이름순 대신 수정 시각이 가장 최근인 파일(47 · 49부 같이)
    if fs:
        print(f"  {key} — 고른 파일 {os.path.basename(fs[-1])}({time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(fs[-1])))})")
    if len(fs) > 1 and ("pick", key, tuple(fs)) not in _WARNED:
        _WARNED.add(("pick", key, tuple(fs)))
        msg = (f"{key} CSV 후보 {len(fs)}개 — 수정 시각 최신 {os.path.basename(fs[-1])} 을 씀(나머지 "
               + ", ".join(f"{os.path.basename(f)}({time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(f)))})" for f in fs[:-1]) + ")")
        print(f"⚠️ 경고 — {msg}")
        ETA.alert_note(notebook, msg, first=where)
    return fs[-1] if fs else None


def latest(out_dir, key):
    """대응표 글 꼴에 맞는 CSV 가운데 이름순 마지막('_합_' 파일 제외) — 참고용.
    2단계에서 4번은 **자기가 실제로 읽는 파일마다** `check` 를 부를 것(45부는 시즌마다 파일 · 49부 4번 glob 은 '_합_' 를 안 뺌 — 고를 때 이 함수를 같이 쓰게 맞춤)."""
    fs = sorted((f for f in glob.glob(os.path.join(glob.escape(out_dir), TABLE[key]["글"])) if "_합_" not in os.path.basename(f) and not f.endswith(SUFFIX)),
                key=lambda f: (os.path.getmtime(f), f))          # 12-05 — `pick` 과 같은 규칙(수정 시각 최신)
    return fs[-1] if fs else None

"""
가능타점 / 가능득점
===================
자책점과 같은 발상으로 이닝을 재구성합니다. 다만 제거 대상이 더 넓습니다.

제거하는 변수 (타순 엔진과 같은 기준 — A3·A9·A11·B13)
    실책 출루              -> 타자가 아웃된 것으로 처리 (A9)
    전원 세이프 야수선택    -> 타자 아웃 간주, 주자 진루는 땅볼 진루로 그대로 (A11)
    희생번트               -> 아웃만 남기고 주자 진루는 취소
    도루 / 폭투 / 포일 / 실책에 의한 진루 -> 취소 (주자 제자리)

남기는 것
    안타·볼넷·**사구·고의4구**(실제 출루 — 사구는 타자 결과 A3, 고의4구는 B13)·
    삼진·땅볼·뜬공·낫아웃 출루와 그에 따른 주자 진루 (타격의 결과)
    주자가 아웃된 야수선택('N루수 앞 땅볼로 출루', '병살타로 출루') — 실제대로
    (주자 아웃·타자 1루)
    번트안타 — 실제 안타이므로 그대로

⚠️ 아웃카운트가 달라집니다.
   실책 출루를 아웃으로 바꾸면 이닝이 일찍 끝나므로, 실제로는 있었던
   뒷타석이 통째로 사라집니다(그 타석의 홈런도 지워집니다).
   자책점이 같은 방식으로 계산되며, 그래서 실제값보다 확실히 작습니다.

대주자
   'N루주자 A : 대주자 B (으)로 교체' 를 만나면 재구성의 루상에서 A 를 B 로 바꿉니다
   (A 가 재구성에서 이미 지워졌으면 B 도 없음). 득점은 대주자 B 몫 — 공식 기록과 같습니다.
   그 타석에 A 가 아직 루상에 없으면(그 타석에 출루한 타자의 대주자) 다음 타석 전에 바꿉니다.

⚠️ 재구성 상태와 실제 기록의 불일치
   기록된 진루("1루주자 홍창기 : 3루까지 진루")를 적용할 때, 재구성에서
   그 선수가 루상에 없으면(앞서 지워졌으면) 건너뜁니다. 다른 베이스에
   있으면 기록된 도착지가 앞설 때만 옮깁니다.

타점 규정
   병살타로 들어온 득점은 타점으로 세지 않습니다(공식 규칙과 동일).
   재구성에는 실책이 없으므로 실책 득점 예외는 해당 없습니다.

선수 구분
   선수는 타자 코드로, 값은 (코드, 팀)마다 셉니다 — 시즌 중 팀을 옮긴 선수는 팀마다
   그 팀에서 낸 값만, 동명이인은 따로. 진루 기록에는 주자 이름만 있으므로
     ① 타석 시작 때 루상의 주자(attach_runners — on_1b 등의 타순 자리에 마지막으로 선 타자,
        대주자 교체 반영) 중 같은 이름이고 코드가 있는 주자
     ② 아니면(대주자 등) 같은 이름의 타자를 그 경기 그 팀 → 그 시즌 그 팀 → 넘겨받은
        전체 기간에서 찾음
     ③ 그래도 코드를 모르는 대주자(어디에도 타석이 없거나, 전체 기간에서 같은 이름이
        여러 코드)는 '이름@팀' 으로 셈 — 득점은 그 대주자 몫, 타석 0 이라 표에는 안 나옴
   그 경기·그 시즌 그 팀에서 이름이 둘 이상의 코드에 걸리면 그 득점은 누구에게도 넣지
   않습니다(2024~2026 에는 없음).
   표시 이름은 `_1_namecheck.labels` — 동명이인만 코드 뒷자리를 붙입니다.
"""

import re

import numpy as np
import pandas as pd

from _3_baserun_actual import build_pa_table, attach_runners, code_or_none as _code
from _1_namecheck import labels, code_str
import _1_qualify as _q

from _1_outcomes import (outcome_of as _oc, VARIANCE, MOVE_RE, OUT_KIND)

CANCEL = VARIANCE

# 타석 자체를 무효(아웃)로 돌리는 결과 — 실책 출루(A9)와 희생번트.
# 사구·고의4구는 실제 출루로 인정하고(A3·B13), 야수선택은 replay() 가 주자 아웃
# 여부로 가릅니다(A11: 전원 세이프만 타자 아웃 간주).
VOID = ("실책",)
BUNT = ("희생번트",)

# 출루 결과 -> 선 베이스. 사구·고의4구·타격방해·낫아웃 출루도 1루.
TB_BASE = {"1B": 1, "1Bi": 1, "2B": 2, "3B": 3, "HR": 4, "BB": 1,
           "HBP": 1, "IBB": 1, "CI": 1, "K1B": 1}


def clean_outcome(text):
    """재구성용 판정. 변수로 출루한 타석은 'OUT' 으로 돌린다.

    분류 자체는 _1_outcomes 를 쓰고(full=True: 사구 HBP · 고의4구 IBB · 야수선택과
    '땅볼로 출루' 는 GO), 여기서는 '변수 제거' 만 얹는다.
    """
    if not isinstance(text, str) or not text:
        return None
    if "타격방해" in text:                   # 괄호의 '(포수 실책)' 에 VOID 가 걸리지 않게 먼저
        return "CI"
    if any(k in text for k in VOID) or any(k in text for k in BUNT):
        return "OUT"
    return _oc(text, full=True)


def _runner_out_names(*texts):
    """플레이 중 아웃된 주자 이름 (도루사·견제사·폭투 사이·타구맞음 제외)."""
    out = []
    for t in texts:
        if not isinstance(t, str) or not t:
            continue
        for part in t.split(" | "):
            m = MOVE_RE.match(part.strip())
            if not m:
                continue
            name, dest = m.group(2).strip(), m.group(3)
            if "아웃" in dest and not any(k in dest for k, _ in OUT_KIND):
                if name not in out:
                    out.append(name)
    return out


def parse_moves(texts, keep_variance=False):
    """진루 기록 -> [(이름, 도착베이스)]. 변수로 인한 진루는 기본 제외."""
    out = []
    for t in texts:
        if not isinstance(t, str) or not t:
            continue
        for part in t.split(" | "):
            m = MOVE_RE.match(part.strip())
            if not m:
                continue
            name, dest = m.group(2).strip(), m.group(3)
            if "아웃" in dest:
                continue
            if not keep_variance and any(k in dest for k in CANCEL):
                continue                      # 도루·폭투·포일·실책 진루 취소
            if "홈인" in dest:
                to = 4
            else:
                d = re.search(r"([123])루까지", dest)
                if not d:
                    continue
                to = int(d.group(1))
            out.append((name, to))
    return out


def _swap(occ, pairs):
    """대주자 교체 적용. 원래 주자가 루상에 없는 것은 돌려줌(다음 타석 전에 다시)."""
    left = []
    for a, b in pairs:
        if a in occ:
            occ[b] = occ.pop(a)
        else:
            left.append((a, b))
    return left


def _with_codes(pa, p):
    """타석 표에 경기 날짜를 붙임. 타자 코드·루상 주자 코드·대주자 교체(pinch)는
    build_pa_table · attach_runners 가 붙여 옵니다."""
    pa = pa.copy()
    pa["game_date"] = pa["game_id"].map(p.groupby("game_id")["game_date"].first())
    pa["batter_code"] = pa["batter_code"].fillna("")
    return pa


def _resolver(pa, everyone=None):
    """주자 이름 -> (코드, 팀). 머리말 「선수 구분」 ①②③.
    everyone: {이름: 코드 집합} — 넘겨받은 전체 기간의 타자(대주자를 찾을 때)."""
    gm, sm = {}, {}
    for gid, team, name, code in zip(pa["game_id"], pa["bat_team"], pa["batter"],
                                     pa["batter_code"]):
        code = _code(code)
        if code:
            gm.setdefault((gid, team, name), set()).add(code)
            sm.setdefault((team, name), set()).add(code)
    everyone = everyone or {}

    def key(r, name):
        if name == r.batter:
            return (_code(r.batter_code), r.bat_team)
        for nm, code in ((r.runner_1b, r.runner_1b_code), (r.runner_2b, r.runner_2b_code),
                         (r.runner_3b, r.runner_3b_code)):
            if nm == name and _code(code):
                return (code, r.bat_team)
        for c in (gm.get((r.game_id, r.bat_team, name)), sm.get((r.bat_team, name))):
            if c:
                return (next(iter(c)) if len(c) == 1 else None, r.bat_team)
        c = everyone.get(name)
        if c and len(c) == 1:
            return (next(iter(c)), r.bat_team)
        return (f"{name}@{r.bat_team}", r.bat_team)
    return key


def _keyed(rbi_or_runs_pairs, cols):
    """{(코드, 팀): 값} 여러 개 -> 표. 코드를 못 정한 (None, 팀) 은 뺌."""
    keys = sorted({k for d in rbi_or_runs_pairs for k in d if _code(k[0])})
    return pd.DataFrame({
        "code": [k[0] for k in keys], "team": [k[1] for k in keys],
        **{c: [d.get(k, 0) for k in keys] for c, d in zip(cols, rbi_or_runs_pairs)},
    })


def replay(pa, verbose=True, everyone=None):
    """반달 이닝 단위로 재구성. 반환: (선수별 표, 요약 dict)"""
    rbi, runs = {}, {}                 # 가능타점 / 가능득점 — 키 (코드, 팀)
    dropped_pa = kept_pa = 0
    key = _resolver(pa, everyone)

    for _, grp in pa.groupby(["game_id", "inning", "half"], sort=False):
        outs = 0
        occ = {}                       # 이름 -> 베이스(1/2/3)
        pend = []                      # 아직 못 바꾼 대주자 교체

        for r in grp.itertuples():
            pend = _swap(occ, pend + list(getattr(r, "pinch", []) or []))
            if outs >= 3:
                dropped_pa += 1        # 실제로는 있었지만 재구성에선 사라진 타석
                continue
            oc = clean_outcome(r.pa_result)
            if oc is None:
                continue
            kept_pa += 1
            batter = r.batter
            scored = []

            _mv = getattr(r, "runner_moves", "")
            _ev = getattr(r, "runner_events", "")
            moves = parse_moves([_mv, _ev])

            if oc in ("OUT", "K"):
                outs += 1
                continue

            # 야수선택 계열 — 타자가 땅볼로 살아나간 타석('N루수 앞 땅볼로 출루' ·
            # '야수선택으로 출루' · '병살타로 출루'). A11·C4:
            #   주자가 아웃됐으면 실제대로 (그 주자 소멸·아웃 +주자 수, 타자 1루)
            #   전원 세이프면 타자 아웃 간주 — 땅볼아웃처럼 진루만 적용하고 아웃 +1
            if oc == "GO" and "출루" in (r.pa_result or ""):
                outed = [n for n in _runner_out_names(_mv, _ev) if n in occ]
                for name, to in moves:
                    if name not in occ or name in outed:
                        continue
                    if to == 4:
                        scored.append(name)
                        del occ[name]
                    elif to > occ[name]:
                        occ[name] = to
                if outed:
                    for name in outed:
                        del occ[name]
                    outs += len(outed)
                    if outs < 3:
                        for name, b in list(occ.items()):      # 1루가 겹치면 밀어냄
                            if b == 1:
                                occ[name] = 2
                        occ[batter] = 1
                else:
                    outs += 1
                for name in scored:
                    k = key(r, name)
                    runs[k] = runs.get(k, 0) + 1
                if scored and not ("병살" in (r.pa_result or "")):   # 병살타 득점은 타점 아님
                    k = key(r, batter)
                    rbi[k] = rbi.get(k, 0) + len(scored)
                continue

            if oc in ("GO", "FO"):
                # 기록된 진루 중 타격에 의한 것만 적용 (희생플라이·땅볼 진루)
                for name, to in moves:
                    if name not in occ:
                        continue
                    if to == 4:
                        scored.append(name)
                        del occ[name]
                    elif to > occ[name]:
                        occ[name] = to
                outs += 1
                if "병살" in (r.pa_result or "") or "삼중살" in (r.pa_result or ""):
                    outs += 1
            else:
                # 출루 (BB / 안타)
                for name, to in moves:
                    if name not in occ:
                        continue
                    if to == 4:
                        scored.append(name)
                        del occ[name]
                    elif to > occ[name]:
                        occ[name] = to

                base = TB_BASE.get(oc)
                if base == 4:                      # 홈런
                    for name in list(occ):
                        scored.append(name)
                        del occ[name]
                    scored.append(batter)
                elif base:
                    # 같은 베이스에 겹치면 앞 주자를 밀어냄 (볼넷 강제진루 보완)
                    for name, b in list(occ.items()):
                        if b == base:
                            nb = b + 1
                            if nb >= 4:
                                scored.append(name); del occ[name]
                            else:
                                occ[name] = nb
                    occ[batter] = base

            for name in scored:
                k = key(r, name)
                runs[k] = runs.get(k, 0) + 1
            # 병살타 득점은 타점 제외 (공식 규칙)
            if scored and not ("병살" in (r.pa_result or "")):
                k = key(r, batter)
                rbi[k] = rbi.get(k, 0) + len(scored)

    tab = _keyed([rbi, runs], ["가능타점", "가능득점"])
    info = {"재구성 타석": kept_pa, "사라진 타석": dropped_pa,
            "주자 못 정함 득점": sum(v for k, v in runs.items() if not _code(k[0])),
            "타석 없는 대주자 득점": sum(v for k, v in runs.items() if _code(k[0]) and "@" in k[0])}
    if verbose:
        print(f"재구성 타석 {kept_pa:,}  /  아웃 3개 이후 사라진 타석 {dropped_pa:,}")
        print(f"가능타점 합 {tab.가능타점.sum():,}  가능득점 합 {tab.가능득점.sum():,}")
    return tab, info


def actual(pa, everyone=None):
    """실제 타점·득점. 비교 기준. 키는 replay 와 같은 (코드, 팀)."""
    rbi, runs = {}, {}
    key = _resolver(pa, everyone)
    for r in pa.itertuples():
        moves = parse_moves([getattr(r, "runner_moves", ""),
                             getattr(r, "runner_events", "")],
                            keep_variance=True)
        scored = [n for n, to in moves if to == 4]
        if (r.pa_result or "").find("홈런") >= 0:
            scored = scored + [r.batter]
        for n in scored:
            k = key(r, n)
            runs[k] = runs.get(k, 0) + 1
        if scored and "병살" not in (r.pa_result or ""):
            # 도루·폭투로 들어온 득점은 타점이 아니므로 타격 진루만 셈
            bat_scored = [n for n, to in
                          parse_moves([getattr(r, "runner_moves", ""),
                                       getattr(r, "runner_events", "")])
                          if to == 4]
            if (r.pa_result or "").find("홈런") >= 0:
                bat_scored = bat_scored + [r.batter]
            if bat_scored:
                k = key(r, r.batter)
                rbi[k] = rbi.get(k, 0) + len(bat_scored)

    return _keyed([rbi, runs], ["실제타점", "실제득점"])


def _build_one(p, min_pa, verbose, label="", names=None, everyone=None):
    pa = _with_codes(attach_runners(build_pa_table(p)), p)
    poss, info = replay(pa, verbose, everyone)
    act = actual(pa, everyone)

    ok = pa[(pa["pa_result"].fillna("") != "") & (pa["batter_code"] != "")]
    cnt = (ok.groupby(["batter_code", "bat_team"])
             .agg(PA=("pa_no", "size"), 첫경기=("game_date", "min")).reset_index()
             .rename(columns={"batter_code": "code", "bat_team": "team"}))
    if names is None:
        names = labels(p, "batter")

    # 타석이 없어도 득점이 있으면 행(대주자로만 뛴 팀 등) — 타석 0
    g = (cnt.merge(poss, on=["code", "team"], how="outer")
            .merge(act, on=["code", "team"], how="outer"))
    g[["PA", "가능타점", "가능득점", "실제타점", "실제득점"]] = (
        g[["PA", "가능타점", "가능득점", "실제타점", "실제득점"]].fillna(0))
    g["PA"] = g["PA"].astype(int)
    g.insert(0, "name", g["code"].map(names).fillna(g["code"].str.split("@").str[0]))
    for c in ("가능타점", "가능득점", "실제타점", "실제득점"):
        g[c] = g[c].astype(int)

    g["타점차"] = g.가능타점 - g.실제타점
    g["득점차"] = g.가능득점 - g.실제득점
    g["가능타점률"] = (g.가능타점 / g.실제타점.replace(0, np.nan)).round(3)
    g["가능득점률"] = (g.가능득점 / g.실제득점.replace(0, np.nan)).round(3)

    if _q.is_rule(min_pa):        # 규정타석(완화) — 시즌 합계 타석 ≥ 마지막 소속 팀 경기수 × 배수
        g = g[_q.mask_code(g, p, min_pa)].copy()
    else:
        g = g[g.groupby("code").PA.transform("sum") >= min_pa].copy()   # 시즌 합계 타석
    g = g[["name", "team", "PA", "가능타점", "가능득점", "실제타점", "실제득점", "타점차",
           "득점차", "가능타점률", "가능득점률", "code", "첫경기"]]
    if label:
        g.insert(0, "season", label)
    if verbose and len(g):
        print(f"  타점 실제 {g.실제타점.sum():,} -> 가능 {g.가능타점.sum():,} "
              f"({g.가능타점.sum()/max(g.실제타점.sum(),1)*100:.2f}%)")
        print(f"  득점 실제 {g.실제득점.sum():,} -> 가능 {g.가능득점.sum():,} "
              f"({g.가능득점.sum()/max(g.실제득점.sum(),1)*100:.2f}%)")
    return g


def build(p, min_pa=100, seasons=None, by_season=True, verbose=True):
    """가능타점·가능득점 + 실제값 + 차이.

    by_season=True (기본): 시즌별로 따로 계산해 season 컬럼을 붙입니다.
        타점·득점은 시즌 단위 기록이고, 3년을 합치면 트레이드·부상 시즌이
        뒤섞이므로 기본값을 시즌별로 두었습니다.
    by_season=False: 전체를 한 덩어리로 계산합니다.
    seasons: ['2025','2026'] 처럼 지정하면 그 시즌만.
    min_pa: 그 시즌(by_season=False 면 전체) 합계 타석 기준. 팀을 옮긴 선수는 합계가
        넘으면 팀마다 한 줄씩(그 팀에서 낸 값) 모두 남습니다. `_1_qualify.PerGame(m)` 을 넘기면
        규정타석(완화) — 그 시즌 합계 타석 ≥ 마지막 소속 팀 경기수 × m.
    행 = (선수 코드, 팀). code·첫경기(그 팀에서 첫 경기) 열은 career 가 씁니다.
    """
    names = labels(p, "batter")          # 표시 이름은 넘겨받은 전체 기간 기준
    _b = p[["batter_name", "batter_code"]].drop_duplicates()
    _b = _b.assign(batter_code=code_str(_b["batter_code"]).values)
    everyone = (_b[_b.batter_code.fillna("") != ""].groupby("batter_name").batter_code
                  .agg(lambda s: set(s)).to_dict())
    if "season" in p.columns:
        p = p.copy()
        p["season"] = p["season"].astype(str)
        if seasons is not None:
            p = p[p["season"].isin([str(x) for x in seasons])]

    if not by_season or "season" not in p.columns:
        return _build_one(p, min_pa, verbose, names=names, everyone=everyone).sort_values(
            "가능타점", ascending=False).reset_index(drop=True)

    out = []
    for sn in sorted(p["season"].unique()):
        if verbose:
            print(f"\n[{sn}]")
        out.append(_build_one(p[p.season == sn], min_pa, verbose, label=sn, names=names,
                              everyone=everyone))
    g = pd.concat(out, ignore_index=True)
    return g.sort_values(["season", "가능타점"],
                         ascending=[True, False]).reset_index(drop=True)


def career(g):
    """시즌별 표 -> 선수(코드) 통산 한 줄 (참고용). team 은 옮긴 순서대로 'LG→KT'."""
    g = g.sort_values([c for c in ("season", "첫경기") if c in g.columns], kind="stable")
    t = (g.groupby("code", sort=False)
           .agg(name=("name", "first"),
                team=("team", lambda s: "→".join(dict.fromkeys(s))),
                PA=("PA", "sum"), 가능타점=("가능타점", "sum"), 가능득점=("가능득점", "sum"),
                실제타점=("실제타점", "sum"), 실제득점=("실제득점", "sum"))
           .reset_index())
    t["타점차"] = t.가능타점 - t.실제타점
    t["득점차"] = t.가능득점 - t.실제득점
    t["가능타점률"] = (t.가능타점 / t.실제타점.replace(0, np.nan)).round(3)
    t["가능득점률"] = (t.가능득점 / t.실제득점.replace(0, np.nan)).round(3)
    t = t[["name", "team", "PA", "가능타점", "가능득점", "실제타점", "실제득점", "타점차",
           "득점차", "가능타점률", "가능득점률", "code"]]
    return t.sort_values("가능타점", ascending=False).reset_index(drop=True)

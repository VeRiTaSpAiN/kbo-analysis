"""끝내기 타석 — 한 함수(12-04 사용자 결정 3 '끝내기 조건은 한 함수로 통일')
=========================================================================
2번 조정 지표 부(13 · 47 · 48 · 50 · 54부)가 끝내기 타석을 가릴 때 모두 이 함수를 씁니다.
(엔진 `_4_season_sim.pa_table` · `_3_re24._short_halves` · `_4_adjusted` 의 세 사본은 3번 노트북이 쓰는 모듈이라
 3번 실행이 끝난 뒤 '뒤 묶음'에서 이 함수로 바꿉니다 — 그때까지 셋은 그대로.)

끝내기 타석 = 아래를 모두 만족하는 타석(결과 글이 있는 줄)
  ① 그 경기의 마지막 타석 — 결과 없는 공 · 주자 줄(폭투 · 보크 · 주루 끝내기)이 그 뒤 타석 번호로 남아 있으면 '타석 아닌 끝내기'(타석 끝내기 아님 · 알림).
     경기 끝 요약 줄(공 번호 0 · 결과 · 주자 글 없음 — '승리투수: …')은 타석으로 보지 않음.
  ② 말 공격
  ③ 홈팀 승(최종 점수)
  ④ 그 타석 첫 줄의 점수가 홈 ≤ 원정 — 결승점이 그 타석에서 남(비 · 콜드로 끝난 경기의 마지막 말 공격은 빠짐)
점수 칸이 비었으면 멈춤(조용히 끝내기에서 빠지지 않게).

12-05 사용자(가 단계 답 ⑧) — 옛 `판정표/끝내기_판정.csv`(끝내기인가 1/0)는 파일은 그대로 두고 쓰지 않음.

새 원칙(12-04 사용자 · 12-05 답 ⑥ ⑦ ⑧) — '끝내기가 아니었다면 타자의 결과와 그때 주자의 주루가 확실하지 않은 끝내기 타석만 뺀다':
  넣음 = 끝내기 홈런 · 3루타 · 남은 주자가 없는 2루타 · 안타가 아닌 끝내기 전부(희생플라이 · 볼넷 · 몸에 맞는 공 · 실책 · 폭투 · 땅볼 등)
  뺌(불확실) = 끝내기 단타 · 남은 주자가 있는 끝내기 2루타 — `drop_pas`. 남은 주자 = 타석 시작 때 루에 있던 주자 가운데 홈에 못 온 수(타자 빼고)
  2022 ~ 26 의 뺌 110타석은 판정하지 않고 뺀 채로 둠. 2027 부터는 사용자가 `판정표/끝내기_불확실_판정.csv`(칸 game_id · pa_no · 넣음(1/0) · 메모)에
  적으면 1 = 넣음 · 0 = 뺌, 적지 않은 타석은 뺌(알림 목록). 저장 열쇠에는 `stamp()`(새 표 지문)를 넣으세요.
"""
import os

import re as _re

import numpy as np
import pandas as pd

import _1_outcomes as OC

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE_FILE = os.path.join(_ROOT, "판정표", "끝내기_판정.csv")
JUDGE_FROM = 2027
UNC_FILE = os.path.join(_ROOT, "판정표", "끝내기_불확실_판정.csv")      # 12-05 사용자 답 ⑧ — 2027 자리만
_HIT = {"1B": "단타", "1Bi": "단타", "2B": "2루타", "3B": "3루타", "HR": "홈런", "4B": "홈런"}
KEY = ["game_id", "pa_no"]


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _filled(s):
    return s.notna() & s.astype(str).str.strip().ne("")


def stamp():
    """2027 끝내기 판정 표 지문 — **판정이 적힌 줄**(game_id · pa_no · 넣음 · 끝상태)만의 md5(빈 판정 줄을 덧붙여도 안 바뀜 · 마무리 리뷰). 없으면 None."""
    import hashlib
    j = _unc_table()
    v = _num(j["넣음"])
    k = j[v.notna()][["game_id", "pa_no", "넣음", "끝상태"]].astype(str).sort_values(["game_id", "pa_no"])
    return hashlib.md5(k.to_csv(index=False).encode()).hexdigest()[:12] if len(k) else None


def _judge():
    """2027 직접 판정 표 → {(game_id, pa_no): 0/1}. 없으면 빈 dict. 값이 0/1 이 아니면 멈춤."""
    if not os.path.exists(JUDGE_FILE):
        return {}
    j = pd.read_csv(JUDGE_FILE, dtype={"game_id": str}, encoding="utf-8-sig")
    miss = [c for c in ("game_id", "pa_no", "끝내기") if c not in j.columns]
    if miss:
        raise ValueError(f"끝내기 판정 표에 칸이 없습니다: {miss} — {JUDGE_FILE}")
    v = _num(j["끝내기"])
    if not v.isin([0, 1]).all():
        raise ValueError(f"끝내기 판정 표의 '끝내기' 칸은 1 또는 0 이어야 합니다 — {JUDGE_FILE}")
    if _num(j.pa_no).isna().any():                                       # 검토 — 숫자가 아닌 타석 번호는 영원히 안 맞으므로 멈춤
        raise ValueError(f"끝내기 판정 표에 숫자가 아닌 pa_no 가 있습니다 — {JUDGE_FILE}")
    if j.duplicated(["game_id", "pa_no"]).any():                         # 같은 타석이 두 번이면 어느 값인지 모름 → 멈춤
        raise ValueError(f"끝내기 판정 표에 같은 타석이 두 번 있습니다 — {JUDGE_FILE}")
    return {(g, float(p)): int(x) for g, p, x in zip(j.game_id.astype(str), _num(j.pa_no), v)}


def walkoff_pas(d):
    """투구 표 d(여러 시즌 · 정규 / 포스트 섞여도 됨) → 끝내기 타석 표(game_id 글 · pa_no 실수 · season · pa_result · 판정).
    attrs['타석 아닌 끝내기'] = 마지막 줄이 결과 없는 줄인 홈팀 끝내기 승 경기 목록(game_id)."""
    x = d[["game_id", "season", "pa_no", "half", "home_score", "away_score", "final_home_score", "final_away_score", "pa_result"]].copy()
    if not d.index.is_unique:                                  # 검토 — 색인이 겹치면 d.loc 줄 맞춤이 조용히 틀림
        raise ValueError("walkoff_pas: 입력 표 색인이 겹칩니다 — reset_index 한 표를 넘기세요")
    if "pitch_no_in_pa" not in d.columns:
        raise KeyError("walkoff_pas: 투구 표에 pitch_no_in_pa 칸이 없습니다(경기 끝 요약 줄을 가를 수 없음)")
    x = x[x.pa_no.notna()]
    x["game_id"] = x.game_id.astype(str)
    x["pa_no"] = _num(x.pa_no).astype(float)
    x["_pn"] = _num(d.loc[x.index, "pitch_no_in_pa"]).fillna(0)
    x = x.sort_values(["game_id", "pa_no", "_pn"], kind="stable")            # 검토 — 줄 순서에 기대지 않게(타석 첫 줄 = 공 번호 가장 작은 줄 · 결과 줄 = 마지막)
    first = x.groupby(KEY, sort=False).head(1).set_index(KEY)                      # 타석 첫 줄(점수 = 타석 전)
    has = _filled(x.pa_result)
    res = x[has].groupby(KEY, sort=False).tail(1).set_index(KEY)                    # 타석 결과 줄(마지막 결과 줄)
    live = has | (_num(d.loc[x.index, "pitch_no_in_pa"]).fillna(0) > 0)              # 경기 끝 요약 줄(공 번호 0 · 결과 · 주자 글 없음 — '승리투수: …')은 뺌
    for c in ("runner_moves", "runner_events"):
        if c in d.columns:
            live |= _filled(d.loc[x.index, c])
    last_pa = x[live].groupby("game_id").pa_no.max()                                 # 경기의 마지막 타석 번호(결과 없는 공 · 주자 줄 포함)
    last_res = res.reset_index().groupby("game_id").pa_no.max()                      # 결과 있는 마지막 타석 번호
    fh, fa = _num(res.final_home_score), _num(res.final_away_score)
    cand = res[(res.half.astype(str) == "B") & (fh > fa)].reset_index()
    cand = cand[cand.pa_no == cand.game_id.map(last_res)]
    lost = cand[cand.pa_no < cand.game_id.map(last_pa)]                              # 그 뒤 결과 없는 타석으로 끝남
    cand = cand[cand.pa_no >= cand.game_id.map(last_pa)]
    hb = _num(first.loc[list(zip(cand.game_id, cand.pa_no)), "home_score"]).to_numpy()
    ab = _num(first.loc[list(zip(cand.game_id, cand.pa_no)), "away_score"]).to_numpy()
    bad = np.isnan(hb) | np.isnan(ab)
    if bad.any():
        raise ValueError(f"walkoff_pas: 마지막 타석 첫 줄 점수 칸이 비었습니다 — {list(cand.game_id[bad])[:5]}")
    out = cand[hb <= ab][["game_id", "pa_no", "season", "pa_result"]].assign(판정="자동")
    lost_g = sorted(set(lost.game_id))
    j = {}                                                               # 12-05 사용자 답 ⑧ — 옛 끝내기 판정 표(`_judge`)는 쓰지 않음
    if j:
        yr = _num(x.drop_duplicates("game_id").set_index("game_id").season)
        unk = sorted({k[0] for k in j if k[0] not in yr.index})
        if unk:                                                          # 검토 — 이 투구 표에 없는 경기(다른 시즌 · 오타)는 알림(조용히 무시하지 않음)
            print(f"  알림 — 끝내기 판정 표의 경기 {len(unk)}개가 이 투구 표에 없음(다른 시즌이면 괜찮음 · 오타 확인): {unk[:5]}")
        jj = {k: v for k, v in j.items() if yr.get(k[0], np.nan) >= JUDGE_FROM}
        drop = {k for k, v in jj.items() if v == 0}
        out = out[[k not in drop for k in zip(out.game_id, out.pa_no)]]
        have = set(zip(out.game_id, out.pa_no))
        add = [k for k, v in jj.items() if v == 1 and k not in have]
        if add:
            r = res.reset_index().set_index(KEY)
            nf = [k for k in add if k not in r.index]
            if nf:
                raise ValueError(f"끝내기 판정 표의 타석을 투구 표에서 못 찾음: {nf[:5]}")
            ex = r.loc[add, ["season", "pa_result"]].reset_index().assign(판정="사용자")
            out = pd.concat([out, ex], ignore_index=True)
    out = out.reset_index(drop=True)
    out.attrs["타석 아닌 끝내기"] = lost_g
    g_n = x.groupby(x.season.astype(str)).game_id.nunique()
    zero = [s for s, n in g_n.items() if n >= 100 and s not in set(out.season.astype(str))]
    if zero:                                                             # 검토 — 정규 시즌에 끝내기가 0 이면 판정 칸(half · 최종 점수)이 바뀐 것 — 알림
        print(f"  ⚠️ 경고 — 경기 100개 이상인데 끝내기 타석이 0인 시즌 {zero}(half · final_*_score 칸 확인)")
    return out


def mask(t, wo):
    """표 t(game_id · pa_no 칸) 의 줄마다 끝내기 타석인가(bool 배열). wo = `walkoff_pas` 결과."""
    k = set(zip(wo.game_id.astype(str), wo.pa_no.astype(float)))
    return np.array([(str(g), float(p)) in k for g, p in zip(t["game_id"], _num(t["pa_no"]))], dtype=bool)


def note(wo):
    """한 줄 알림 — 시즌마다 끝내기 타석 수 · 타석 아닌 끝내기 경기 수."""
    s = wo.groupby(wo.season.astype(str)).size().to_dict()
    lost = wo.attrs.get("타석 아닌 끝내기", [])
    return (f"끝내기 타석(`_3_walkoff` 한 함수) {sum(s.values())} — 시즌별 {s} · 타석 아닌 끝내기(폭투 · 보크 등 — 타석 끝내기에서 뺌) {len(lost)}경기"
            + (f" {lost[:10]}" + (" …" if len(lost) > 10 else "") if lost else ""))


UNC_COLS = ["game_id", "pa_no", "유형", "넣음", "끝상태", "메모"]    # 12-05 마무리 사용자 답 2 — 유형 = 불확실 · 득점 안 한 주자 · 애매, 넣음 = 1 / 0 / 빈칸(판정 전 = 지금 규칙대로 뺌), 끝상태 = 애매를 넣을 때 0 ~ 24


def _unc_table():
    """2027 끝내기 판정 표(없으면 빈 표). 칸 · 값이 틀리면 멈춤. 넣음 빈칸 = 아직 판정 안 함."""
    if not os.path.exists(UNC_FILE):
        return pd.DataFrame(columns=UNC_COLS)
    j = pd.read_csv(UNC_FILE, dtype={"game_id": str, "유형": str, "메모": str}, encoding="utf-8-sig")
    miss = [c for c in ("game_id", "pa_no", "넣음") if c not in j.columns]
    if miss:
        raise ValueError(f"끝내기 판정 표에 칸이 없습니다: {miss} — {UNC_FILE}")
    for c in UNC_COLS:
        if c not in j.columns:
            j[c] = np.nan
    v = _num(j["넣음"]); e = _num(j["끝상태"])
    _raw_v = j["넣음"].astype(str).str.strip().replace({"nan": ""}); _raw_e = j["끝상태"].astype(str).str.strip().replace({"nan": ""})
    if ((_raw_v != "") & v.isna()).any() or ((_raw_e != "") & e.isna()).any() or (e.notna() & (e != e.round())).any():
        raise ValueError(f"끝내기 판정 표 — '넣음' 은 1 · 0 · 빈칸만, 끝상태는 0 ~ 24 정수만(다른 글자가 있음) — {UNC_FILE}")
    if not (v.isna() | v.isin([0, 1])).all() or _num(j.pa_no).isna().any() or j.duplicated(["game_id", "pa_no"]).any() \
            or not (e.isna() | e.between(0, 24)).all():
        raise ValueError(f"끝내기 판정 표 — '넣음' 은 1 · 0 · 빈칸, 끝상태는 0 ~ 24, pa_no 숫자, 같은 타석 한 번만 — {UNC_FILE}")
    return j


def _unc_judge():
    """{(game_id, pa_no): 0/1} — 판정이 적힌 줄만(빈칸은 지금 규칙)."""
    j = _unc_table()
    v = _num(j["넣음"])
    return {(g, float(p)): int(x) for g, p, x in zip(j.game_id.astype(str), _num(j.pa_no), v) if x == x}


def _unc_end():
    """{(game_id, pa_no): 끝상태} — 애매 타석을 넣을 때 사용자가 적은 끝 상태."""
    j = _unc_table()
    return {(g, float(p)): int(e) for g, p, e in zip(j.game_id.astype(str), _num(j.pa_no), _num(j["끝상태"])) if e == e}


def write_pending(es):
    """12-05 마무리 사용자 답 2 — 2027 부터 사용자가 볼 끝내기(불확실 · 득점 안 한 주자 · 애매)를 판정 표에 판정 칸이 빈 줄로 덧붙임(이미 있는 타석은 그대로). 반환 = 새로 쓴 줄 수."""
    if not len(es):
        return 0
    es = es[_num(es.pa_no).notna()]
    yr = _num(es.season.astype(str).str[:4])
    typ = np.where(es.불확실.astype(bool), "불확실", np.where(es.애매 != "", "애매", np.where(es.득점안한주자.map(len) > 0, "득점 안 한 주자", "")))
    new = es[(yr >= JUDGE_FROM).to_numpy() & (typ != "")].assign(유형=typ[(yr >= JUDGE_FROM).to_numpy() & (typ != "")])
    if not len(new):
        return 0
    j = _unc_table()
    have = set(zip(j.game_id.astype(str), _num(j.pa_no).astype(float)))
    add = new[[(str(g), float(p)) not in have for g, p in zip(new.game_id, new.pa_no)]]
    if not len(add):
        return 0
    rows = pd.DataFrame({"game_id": add.game_id.astype(str), "pa_no": add.pa_no, "유형": add.유형, "넣음": "", "끝상태": "",
                         "메모": [f"{k} · {a}".strip(" ·") for k, a in zip(add.종류, add.애매)]})
    new_file = not os.path.exists(UNC_FILE) or os.path.getsize(UNC_FILE) == 0
    try:                                                               # 리뷰 — 사용자가 적은 줄은 다시 쓰지 않고 덧붙이기만. 못 쓰면 알림만
        rows[UNC_COLS].to_csv(UNC_FILE, mode="w" if new_file else "a", header=new_file, index=False, encoding="utf-8-sig" if new_file else "utf-8")
    except OSError as e:
        print(f"  ⚠ 끝내기 판정 표에 줄을 쓰지 못함({type(e).__name__}: {e}) — 다음에 다시 씁니다")
        return 0
    print(f"  알림 — 2027 끝내기 판정 표에 판정할 줄 {len(rows)}개를 덧붙임(`판정표/끝내기_불확실_판정.csv` — 넣음 1/0 · 애매는 끝상태)")
    return len(rows)


def classify(d, wo=None):
    """끝내기 타석마다 종류(홈런 · 3루타 · 2루타 · 단타 · 안타 아님) · 남은 주자 · 불확실(뺌 후보)을 붙인 표(walkoff_pas 와 같은 줄).
    남은 주자 = 타석 첫 줄 on_1b · on_2b · on_3b 의 주자 수(classify — 불확실 판정은 타석 시작 기준) − (그 타석 득점 − 홈런이면 타자 1), 그 타석 득점 = 최종 홈 점수 − 첫 줄 홈 점수."""
    if wo is None:
        wo = walkoff_pas(d)
    if not len(wo):
        return wo.assign(종류=[], 남은주자=[], 불확실=[])
    need = ["game_id", "pa_no", "on_1b", "on_2b", "on_3b", "home_score", "final_home_score"]
    miss = [c for c in need + ["pitch_no_in_pa"] if c not in d.columns]
    if miss:
        raise KeyError(f"classify: 투구 표에 칸이 없습니다 {miss}")
    x = d[need + ["pitch_no_in_pa"]].copy()
    x["game_id"] = x.game_id.astype(str); x["pa_no"] = _num(x.pa_no).astype(float); x["_pn"] = _num(x.pitch_no_in_pa).fillna(0)
    k = set(zip(wo.game_id.astype(str), wo.pa_no.astype(float)))
    x = x[[t in k for t in zip(x.game_id, x.pa_no)]].sort_values(["game_id", "pa_no", "_pn"], kind="stable")
    f = x.groupby(KEY, sort=False).head(1).set_index(KEY)
    on = sum((_num(f[c]).fillna(0) > 0).astype(int) for c in ("on_1b", "on_2b", "on_3b"))
    runs = (_num(f.final_home_score) - _num(f.home_score))
    out = wo.copy()
    kk = list(zip(out.game_id.astype(str), out.pa_no.astype(float)))
    if any(t not in f.index for t in kk):
        raise ValueError("classify: 끝내기 타석의 첫 줄을 못 찾음")
    oc = [OC.outcome_of(t, full=True) for t in out.pa_result]
    out["종류"] = [_HIT.get(o, "안타 아님") for o in oc]
    hr = np.array([o in ("HR", "4B") for o in oc], dtype=int)
    out["남은주자"] = (on.loc[kk].to_numpy() - (runs.loc[kk].to_numpy() - hr)).astype(int)
    neg = (out.남은주자 < 0)
    if (neg & out.종류.isin(["단타", "2루타", "3루타"])).any():          # 리뷰 — 안타일 때만 멈춤(뺄지 넣을지가 남은 주자로 갈림)
        raise ValueError(f"classify: 남은 주자가 음수인 끝내기 안타 {list(zip(out.game_id[neg], out.pa_no[neg]))[:5]} — 점수 · 주자 칸 확인")
    out["남은주자"] = out.남은주자.clip(lower=0)
    out["불확실"] = out.종류.eq("단타") | (out.종류.eq("2루타") & (out.남은주자 > 0))
    return out


def drop_pas(d, wo=None):
    """새 원칙으로 분석에서 뺄 끝내기 타석(불확실 — 단타 · 남은 주자 있는 2루타). 2027 부터는 `UNC_FILE` 에 1 로 적힌 타석은 넣음(빼지 않음).
    attrs['판정 기다림'] = 2027+ 불확실인데 표에 없는 타석(뺀 채로 — 알림)."""
    c = classify(d, wo)
    u = c[c.불확실].copy() if len(c) else c
    j = _unc_judge()
    yr = _num(u.season) if len(u) else pd.Series(dtype=float)
    keep = [j.get((str(g), float(p))) == 1 and y >= JUDGE_FROM for g, p, y in zip(u.game_id, u.pa_no, yr)]
    wait = [(str(g), float(p)) for g, p, y in zip(u.game_id, u.pa_no, yr) if y >= JUDGE_FROM and (str(g), float(p)) not in j]
    out = u[[not v for v in keep]].reset_index(drop=True) if len(u) else u
    out.attrs["판정 기다림"] = wait
    uk = set(zip(u.game_id.astype(str), u.pa_no.astype(float))) if len(u) else set()
    _tt = _unc_table()
    _typ = {(str(g), float(pp)): str(t) for g, pp, t in zip(_tt.game_id, _num(_tt.pa_no), _tt["유형"])}
    unused = [k for k in j if k not in uk and _typ.get(k, "불확실") in ("불확실", "nan")]      # 리뷰 — 득점 안 한 주자 · 애매 줄은 여기 대상 아님
    out.attrs["판정표에서 안 쓴 줄"] = unused
    if unused and any(_num(pd.Series([k[0][-4:]])).iloc[0] >= JUDGE_FROM for k in unused):
        print(f"  알림 — `판정표/끝내기_불확실_판정.csv` 의 {len(unused)}줄이 불확실 끝내기 타석이 아님(오타 · 다른 시즌 확인): {unused[:5]}")
    if wait:
        print(f"  알림 — 2027 불확실 끝내기(단타 · 남은 주자 2루타) {len(wait)}타석이 `판정표/끝내기_불확실_판정.csv` 에 없음(뺀 채로): {wait[:5]}")
    return out


_SEG = _re.compile(r"([123])루주자\s*[^:]*:\s*([^|]+)")
_BAT = _re.compile(r"타자주자\s*[^:]*:\s*([^|]+)")
_OUTPLAY = {"FO", "FOi", "GO"}     # 뜬공 · 희생플라이 · 땅볼(실책 · 야수선택 출루 포함 — `outcome_of(full=True)` 는 이 셋으로 돌려줌)


def _dest(t):
    """주자 글 한 조각 → 도착('H' 홈인 · 'O' 아웃 · 1 · 2 · 3) 또는 None(애매)."""
    t = t.strip()
    if "홈인" in t or "득점" in t:
        return "H"
    if "아웃" in t:
        return "O"
    m = _re.search(r"([123])루", t)
    return int(m.group(1)) if m else None


def end_state(d, wo=None):
    """12-05 사용자 답 ⑥ — 끝내기 타석의 '기록된 끝 상태'를 주자 글에서 읽음(넣는 115타석용 — `walkoff_pas` 의 모든 줄에 붙이고 뺄 것은 `drop_pas` 가 가름).
    반환 표(walkoff_pas 줄마다): s1(아웃 × 8 + 주자 칸, 3아웃이면 24) · 끝득점 · 애매(그 까닭) · 득점안한주자(출발 루 목록 — 안타 아닌 끝내기에서 주루 기회를 뺄 주자).
    규칙: 타자 = 결과로(홈런 홈 · 3 · 2 · 1루타 · 볼넷 · 몸에 맞는 공 1루 · 뜬공 · 삼진 아웃 · 땅볼은 글에 '출루'면 1루 아니면 아웃, '타자주자 …'가 있으면 그 글).
    주자 = 결과 줄 runner_moves · runner_events 의 'n루주자 … : 홈인 / k루까지 진루 / 아웃'. 글에 없거나 읽을 수 없는 주자가 있으면 제자리로 채우지 않고 애매(사용자 12-05).
    득점 수가 '최종 홈 점수 − 첫 줄 홈 점수'와 다르거나 한 루에 둘이 서면 애매. 타석 도중 주자 글(…_pre)이 있으면 애매."""
    c = classify(d, wo)
    if not len(c):
        return c.assign(s1=[], 끝득점=[], 애매=[], 득점안한주자=[])
    k = set(zip(c.game_id.astype(str), c.pa_no.astype(float)))
    miss_c = [col for col in ("runner_moves", "runner_events", "runner_moves_pre", "runner_events_pre", "outs") if col not in d.columns]
    if miss_c:                                                         # 리뷰 — 칸이 없으면 조용히 애매 0 이 되지 않게
        raise KeyError(f"end_state: 투구 표에 칸이 없습니다 {miss_c}")
    sel = [t in k for t in zip(d.game_id.astype(str), _num(d.pa_no).astype(float))]
    x = d[sel].copy()                                                  # 리뷰 — 끝내기 타석 줄만 복사(메모리)
    x["game_id"] = x.game_id.astype(str); x["pa_no"] = _num(x.pa_no).astype(float); x["_pn"] = _num(x.pitch_no_in_pa).fillna(0)
    x = x.sort_values(["game_id", "pa_no", "_pn"], kind="stable")
    has = _filled(x.pa_result)
    last = x[has].groupby(KEY, sort=False).tail(1).set_index(KEY)
    first = last                                                       # 12-05 — 결과가 난 공 직전 상태(타석 중 폭투 · 도루로 움직인 주자까지 반영)를 시작으로
    pre = {}
    lx = x[has].groupby(KEY, sort=False).tail(1)
    for col in ("runner_moves_pre", "runner_events_pre"):               # 결과 공 바로 앞 주자 글이 있으면 시작 상태가 애매
        if col in lx.columns:
            for kk, v in zip(zip(lx.game_id, lx.pa_no), lx[col]):
                if isinstance(v, str) and v.strip():
                    pre[kk] = True
    _dp = drop_pas(d, wo) if len(c) else None
    dk = set(zip(_dp.game_id.astype(str), _dp.pa_no.astype(float))) if len(c) else set()
    jj, je = _unc_judge(), _unc_end()                                 # 12-05 마무리 답 2 — 2027 판정(득점 안 한 주자 · 애매)
    rows = []
    for g, p, kind, res, sea in zip(c.game_id.astype(str), c.pa_no.astype(float), c.종류, c.pa_result, c.season.astype(str)):
        f, rr = first.loc[(g, p)], last.loc[(g, p)]
        why = None
        outs = int(_num(pd.Series([f.outs])).fillna(0).iloc[0])
        start = [b for b, col in ((1, "on_1b"), (2, "on_2b"), (3, "on_3b")) if _num(pd.Series([f[col]])).fillna(0).iloc[0] > 0]
        txt = " | ".join(str(v) for v in (rr.get("runner_moves"), rr.get("runner_events")) if isinstance(v, str) and v.strip())
        dest = {}
        for b, t in _SEG.findall(txt):
            dv = _dest(t)
            if int(b) in dest and dest[int(b)] != dv:
                why = f"{b}루주자 글이 둘(서로 다름)"
            dest[int(b)] = dv
        o = OC.outcome_of(res, full=True)
        mb = _BAT.search(txt)
        if mb:
            bd = _dest(mb.group(1))
        elif o in ("HR", "4B"):
            bd = "H"
        elif o == "3B":
            bd = 3
        elif o == "2B":
            bd = 2
        elif o in ("1B", "1Bi", "BB", "HBP", "IBB", "K1B"):
            bd = 1
        elif o in ("K", "FO", "FOi", "GO"):                             # 리뷰 — 실책 · 야수선택 · 낫아웃 '출루'면 타자 1루(아니면 아웃)
            bd = 1 if "출루" in str(res) else "O"
        else:
            bd = None
        if (g, p) in pre:
            why = why or "결과 공 직전 주자 글"
        if bd is None:
            why = why or f"타자 결과를 못 읽음({o})"
        outplay = o in _OUTPLAY                                         # 12-05 답 ⑥ 예외 — 희생플라이 · 뜬공 · 땅볼(실책 · 야수선택 포함): 득점 안 한 주자는 그 주자 기회만 뺌
        miss = [b for b in start if b not in dest or dest[b] is None]
        if miss and not outplay:
            why = why or f"도착을 못 읽은 주자 {miss}"
        extra = [b for b in dest if b not in start]
        if extra:
            why = why or f"타석 시작에 없던 {extra}루주자 글"
        scored = sum(1 for b in start if dest.get(b) == "H") + int(bd == "H")
        runs = int(_num(pd.Series([rr.final_home_score])).iloc[0] - _num(pd.Series([f.home_score])).iloc[0])
        if why is None and scored != runs:
            why = f"득점 수 {scored} ≠ 점수 차 {runs}"
        outs_end = outs + sum(1 for b in start if dest.get(b) == "O") + int(bd == "O")
        occ = [dest[b] for b in start if isinstance(dest.get(b), int)] + ([bd] if isinstance(bd, int) else [])
        if why is None and len(occ) != len(set(occ)):
            why = "한 루에 주자 둘"
        s1 = np.nan if why else (24 if outs_end >= 3 else outs_end * 8 + sum(1 << (b - 1) for b in occ))
        nos = [b for b in start if dest.get(b) != "H"] if outplay else []
        if outplay and miss:                                            # 글 없는 주자 = 득점 안 함 → 끝 상태는 모름(전이표에서 뺌), 애매는 아님
            s1 = np.nan
        yr = _num(pd.Series([sea[:4]])).iloc[0]                         # 리뷰 — 시즌 칸으로(game_id 꼴에 기대지 않게)
        if yr >= JUDGE_FROM and jj.get((g, p)) == 1:                   # 사용자가 넣기로 함
            if why and (g, p) in je:
                s1, why = je[(g, p)], ""                               # 애매 → 사용자가 적은 끝 상태
            elif why:
                print(f"  ⚠ 끝내기 판정 표 {g} {p} — 넣음 1 인데 애매 타석의 끝상태가 비어 넣지 못함(끝상태 0 ~ 24 를 적어 주세요)")
            else:
                nos = []                                               # 득점 안 한 주자 → 그대로 넣음
        elif yr >= JUDGE_FROM and (g, p) in je:
            print(f"  ⚠ 끝내기 판정 표 {g} {p} — 끝상태가 적혔는데 넣음이 1 이 아님(지금 규칙대로 뺌)")
        rows.append({"s1": s1, "끝득점": runs, "애매": why or "", "득점안한주자": nos, "뺌": (g, p) in dk})      # 뺌 = `drop_pas`(2027 판정표 반영) — 쓰는 곳은 '불확실' 대신 이 칸
    out = pd.concat([c.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return out                                                         # 판정 표 줄 쓰기는 계산 밖(`write_pending` — 날짜별 7번 코드 셀 3)


def opp_marks(pa, d, strict=True):
    """12-05 사용자 답 ⑥ — 주루 기회 타석표 pa(game_id · pa_no)에 끝내기 표시: 반환 (뺄 타석 bool, pa 에 `_skip_1` ~ `_skip_3` 칸을 붙인 사본, 알림 dict).
    뺄 타석 = 불확실 끝내기(`drop_pas`) · 끝 상태 애매. `_skip_n` = 안타 아닌 끝내기에서 득점하지 않은 n루 주자(그 주자 기회만 뺌)."""
    wo = walkoff_pas(d)
    es = end_state(d, wo)
    drop = mask(pa, drop_pas(d, wo)) | mask(pa, es[es.애매 != ""])
    q = pa.copy()
    sk = {}
    for g, p, nos in zip(es.game_id.astype(str), es.pa_no.astype(float), es.득점안한주자):
        for b in nos:
            sk.setdefault(b, set()).add((g, p))
    kk = list(zip(q.game_id.astype(str), _num(q.pa_no).astype(float)))
    for b in (1, 2, 3):
        q[f"_skip_{b}"] = np.array([k in sk.get(b, ()) for k in kk], dtype=bool)
    if strict and len(wo) and not mask(pa, wo).any():
        raise ValueError(f"opp_marks: 끝내기 타석 {len(wo)}개를 주루 타석표에서 하나도 못 찾음(game_id · pa_no 꼴 확인)")
    return drop, q, {"뺀 타석": int(drop.sum()), "주자만 뺌": int(sum(q[f"_skip_{b}"].sum() for b in (1, 2, 3)))}

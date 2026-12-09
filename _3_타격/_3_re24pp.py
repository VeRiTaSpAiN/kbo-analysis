"""RE24++ — 사용자 지표(12-04 사용자 ㉦-1 · ㉦-4, 12-04 일곱째 물음 1 '나눠 씀')
=========================================================================
RE24(공식 · 표준)    = 그 타석 득점 + RE(끝 상황) − RE(시작 상황). 끝 상황 = 같은 반이닝 다음 타석의 시작 상황(반이닝 끝이면 0).
RE24++(사용자 지표)  = RE24 를 두 군데만 다시 계산 — 표는 **공식 RE 표 그대로**(2번 13부 리그 표 · 54부 그 시즌들 표):
  ① 실책 출루(공식 evt ROE) 가운데 엔진 분석 판정(`oc`)이 아웃(GO · FO · FOi · K)인 타석 — 타자 아웃 · 주자는 시작 자리 그대로 · 득점 0
     (2번 45부 `_3_error_adj.counterfactual` '타자 출루' 와 같은 꼴 — 실책 때문에 간 진루 · 들어온 점수는 없던 일). 엔진 타석표의 s1a 는 실책 출루를 기록 끝 상황 그대로 두므로 따로 셈.
     분석 판정이 안타(외야수가 잡은 땅볼 = 안타 등)인 실책 출루는 기록 끝 상황 그대로(RE24 그대로).
  ①-2 그 밖에 분석 판정이 바뀐 타석 — 엔진 타석표(`_4_season_sim.pa_table` — 2번 `engine_pa()`)의 분석 끝 상황(s1a · runs_a · outs_made_a)이
     기록(s1 · runs · outs_made)과 다른 타석(실책 출루 = 타자 아웃 · 외야수가 잡은 땅볼 = 안타 · 안타 뒤 실책 진루를 뺌 등, `_3_analysis_class.end_override`).
     RE24++ = runs_a + RE(s1a) − RE(시작). s1a 가 이닝 끝(24)이거나 비면 RE(끝) = 0(공식 RE24 와 같음).
  ② 끝내기 타석(`_3_walkoff` — 끝내기 조건 한 함수) — 경기가 계속됐다고 보고 남은 기대 득점을 '끝난 뒤 상황'의 기대 득점으로 셈:
     안타(1B · 1Bi · 2B · 3B)   `_3_wo_expect` 기대 RE24(1 · 2 · 3루타 몫 · 몫별 끝난 뒤 기대 득점 — 13부 · 9 · 10 · 11번과 같은 몫)
     홈런                        득점 + RE(같은 아웃 · 주자 없음) − RE(시작)
     볼넷 · 사구 · 고의4구        밀어내기 — 타자 1루 · 앞 주자 한 베이스씩(밀린 만큼), 득점 + RE(끝) − RE(시작)
     그 밖(뜬공 · 땅볼 · 실책 등)  타자 아웃(분석 판정), 아웃 = 시작 + outs_made_a(빈 값이면 1), 들어온 주자(앞 주자부터 runs_a 명)만 빠지고 나머지 주자는 그 자리
  그 밖의 타석은 RE24 그대로. 끝내기 타석은 가상 값이라 **팀 RE24++ 합은 실제 득점과 맞지 않습니다**(반이닝 합 0 도 깨짐 — 바뀐 타석만 다시 셈).
2번 45부 (b) 는 다른 표(실책 출루 = 아웃으로 새로 만든 분석 표)를 씁니다 — RE24++ 는 '타자가 한 결과를 다시 판정', 45부 (b) 는 '실책이 없던 세상의 기대 비용'(12-04 일곱째 사용자).
이름 근거: 베이스볼 레퍼런스 RE24(Tango 24상황 표 — 실제 점수 + 남은 기대 − 전 기대) · 팬그래프 플레이 기록은 실책 출루 타석에도 공식 결과 그대로 RE24 를 붙임 —
  실책 출루를 아웃으로 다시 센 RE24 는 찾지 못해 '++'(12-04 사용자).
평균 대비 칸(12-04 일곱째 사용자 — 값을 바꾸지 않고 기준점만 뺌, 리그 평균으로 당기는 것이 아님):
  ① 리그 평균 대비 = 값 − (그 시즌 리그 타석당 평균 × 그 타자 타석) — 0 = 그 시즌 리그 평균 타자. RE24 · RE24++ 둘 다.
  ② 묶음 평균 대비 = 값 − (그 타자를 뺀 그 시즌 같은 묶음 타석당 평균 × 그 타자 타석) — 0 = 같은 묶음의 다른 타자들 평균(12-04 여덟째 사용자).
     본인 빼고 남는 타자가 5명(설정 `RE_GROUP_MIN`) 미만이면 빈칸 + 알림.
     묶음 = 외국인 · 아시아쿼터 · 신인 · 국내(기존) — 엔진과 같은 판정(`_4_season_pit.GroupBase.label` 을 엔진과 같은 재료로 불러 씀 — 새 판정 코드 없음).
     신인 = 국내 · 자료(2022 ~)의 전년도까지 누계 타자 60타석 이내 · 나이 25 이하 → 2022 · 2023 은 그 전 기록이 없는 근사.
     7번 명단의 '묶음' 칸(엔진 `GroupBase.fix`)은 쓰지 않음 — 지난 시즌(2022 ~ 26) 기록용.
"""
import os

import numpy as np
import pandas as pd

import _3_walkoff as WO
import _4_season_sim as SS        # 12-04 일곱째 — 묶음 판정 재료(`SS.mat`) — 부르기만(3번 사슬 모듈, 고치지 않음)
import _4_season_pit as SP        # 12-04 일곱째 — 묶음 판정 = 엔진과 같은 `GroupBase.label` — 부르기만
import _4_birth as BIRTH          # 생년(신인 나이 조건) — 읽기만(`load` — `fill` 은 파일에 쓰므로 안 씀)

OVER = 24
# 2027 부터 사용자 직접 판정 자리(12-04 사용자 4 — `_3_walkoff` 끝내기 판정과 같은 꼴): `판정표/분석판정_판정.csv`
#   (칸 game_id · pa_no · 판정 · 메모 — 판정 = '아웃'(타자 아웃 · 주자 그대로 · 득점 0, 실책 출루 → 아웃과 같은 꼴) 또는 '기록'(RE24 그대로))이 있으면
#   그 시즌 ≥ JUDGE_FROM 타석은 자동 분석 판정 대신 표 값(끝내기 타석의 '계속 가정' 은 그대로 — 끝내기 판정은 `_3_walkoff` 표). 2022 ~ 26 은 표를 보지 않음.
#   저장 이름표(54부 대타 MEMO · 13부)에 `stamp()` 를 넣음.
JUDGE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "판정표", "분석판정_판정.csv")
JUDGE_FROM = 2027
JUDGE_VALUES = ("아웃", "기록")
HIT_OC = ("1B", "1Bi", "2B", "3B")
WALK_OC = ("BB", "HBP", "IBB")
OUT_OC = ("GO", "FO", "FOi", "K")
_EP = ["game_id", "pa_no", "oc", "s0", "s1", "runs", "outs_made", "s1a", "runs_a", "outs_made_a"]


def _ne(a, b):
    """NaN 끼리는 같다고 보는 '다름'."""
    a, b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    return ~((a == b) | (a.isna() & b.isna()))


def stamp():
    """2027 분석 판정 표 지문(크기 + 수정 시각, 없으면 None) — 저장 이름표에 넣음."""
    try:
        st = os.stat(JUDGE_FILE)
    except OSError:
        return None
    return f"{st.st_size}-{st.st_mtime_ns // 1_000_000_000}"


def judge():
    """2027 분석 판정 표 → {(game_id 글, pa_no 실수): '아웃' · '기록'}. 없으면 빈 dict. 칸 · 값이 틀리면 멈춤."""
    if not os.path.exists(JUDGE_FILE):
        return {}
    j = pd.read_csv(JUDGE_FILE, dtype={"game_id": str, "판정": str}, encoding="utf-8-sig")
    miss = [c for c in ("game_id", "pa_no", "판정") if c not in j.columns]
    if miss:
        raise ValueError(f"분석 판정 표에 칸이 없습니다: {miss} — {JUDGE_FILE}")
    v = j["판정"].astype(str).str.strip()
    if not v.isin(JUDGE_VALUES).all():
        raise ValueError(f"분석 판정 표의 '판정' 칸은 {JUDGE_VALUES} 가운데 하나여야 합니다 — {JUDGE_FILE}")
    p = pd.to_numeric(j.pa_no, errors="coerce")
    if p.isna().any():
        raise ValueError(f"분석 판정 표에 숫자가 아닌 pa_no 가 있습니다 — {JUDGE_FILE}")
    k = list(zip(j.game_id.astype(str), p.astype(float)))
    if len(set(k)) != len(k):
        raise ValueError(f"분석 판정 표에 같은 타석이 두 번 있습니다 — {JUDGE_FILE}")
    return dict(zip(k, v))


def _push(b):
    """밀어내기 — 주자 비트(1루 1 · 2루 2 · 3루 4) → (끝 비트, 득점)."""
    if not b & 1:
        return b | 1, 0
    if not b & 2:
        return b | 3, 0
    if not b & 4:
        return 7, 0
    return 7, 1


def _drop_lead(b, r):
    """앞 주자(3루 → 2루 → 1루)부터 r 명이 들어왔다고 보고 남은 주자 비트."""
    for bit in (4, 2, 1):
        if r <= 0:
            break
        if b & bit:
            b &= ~bit
            r -= 1
    return b


def per_pa(res, epa, tab, d):
    """RE24 타석표 res(`_3_re24.re24` 결과 — 끝내기 안타 몫을 쓰려면 `_3_wo_expect.expect` 뒤라 '기대 RE24' 칸이 있어야 함) → res + 'RE24++' · 'RE24++ 까닭'.
    epa = 엔진 타석표(2번 `engine_pa()`), tab = res 를 만든 공식 RE 표(행 0 ~ 23, 칸 RE), d = 투구 표(끝내기 판정 — res 의 시즌이 들어 있어야 함).
    멈춤: 엔진 타석표 열쇠가 겹침 · 필요한 RE 칸이 비었음 · 끝내기 안타인데 '기대 RE24' 칸이 없음."""
    if "evt" not in res.columns:
        raise KeyError("re24pp: 타석표에 evt 칸이 없습니다(실책 출루를 가를 수 없음)")
    miss = [c for c in _EP if c not in epa.columns]
    if miss:
        raise KeyError(f"re24pp: 엔진 타석표에 칸이 없습니다 {miss}")
    e = epa[_EP].assign(game_id=epa.game_id.astype(str), pa_no=pd.to_numeric(epa.pa_no, errors="coerce").astype(float))
    if e.duplicated(["game_id", "pa_no"]).any():
        raise ValueError("re24pp: 엔진 타석표에 같은 타석이 두 번 있습니다")
    x = res.copy()
    k = pd.DataFrame({"game_id": x.game_id.astype(str).to_numpy(), "pa_no": pd.to_numeric(x.pa_no, errors="coerce").astype(float).to_numpy()})
    if k.pa_no.isna().any() or e.pa_no.isna().any():                    # 검토 — 빈 타석 번호끼리 잘못 붙지 않게 멈춤
        raise ValueError("re24pp: pa_no 가 빈 타석이 있습니다")
    m = k.merge(e, on=["game_id", "pa_no"], how="left", validate="many_to_one", indicator=True)
    if len(m) != len(x):
        raise ValueError("re24pp: 엔진 타석표 붙이기에서 줄 수가 바뀜")
    no_eng = (m["_merge"] != "both").to_numpy()
    RE = {int(i): float(v) for i, v in tab.RE.items()}

    def re_of(s):
        if s != s or int(s) >= OVER:
            return 0.0
        v = RE.get(int(s), np.nan)
        if v != v:
            raise ValueError(f"re24pp: 공식 RE 표 칸 {int(s)} 이 비었습니다")
        return v

    before = pd.to_numeric(x["RE_before"], errors="coerce").to_numpy()
    val = pd.to_numeric(x["RE24"], errors="coerce").to_numpy(dtype=float).copy()
    why = np.full(len(x), "그대로", dtype=object)
    chg = (_ne(m.s1a, m.s1) | _ne(m.runs_a, m.runs) | _ne(m.outs_made_a, m.outs_made)).to_numpy() & ~no_eng
    _sn = lambda v: pd.to_numeric(v, errors="coerce").astype("Int64").astype(str)     # 시즌 글 꼴 맞춤('2024' · 2024 · 2024.0 → '2024')
    seasons = sorted(_sn(x.season).unique())
    dd = d[_sn(d.season).isin(seasons)]
    if dd.empty:                                                         # 검토 — 시즌 꼴이 달라 끝내기가 조용히 0 이 되지 않게
        raise ValueError(f"re24pp: 투구 표에 그 시즌({seasons})이 없습니다 — 끝내기를 가를 수 없음")
    _wt = WO.walkoff_pas(dd)
    wo = np.asarray(WO.mask(x, _wt), dtype=bool) & ~no_eng
    _wes = WO.end_state(dd, _wt)                                          # 12-05 사용자 답 ⑥ ⑦ — 새 원칙(불확실 = 뺌 · 넣는 안타 = 기록된 끝 상태)
    _wdrop = np.asarray(WO.mask(x, _wes[_wes.뺌]), dtype=bool) & ~no_eng
    _wend = dict(zip(zip(_wes.game_id.astype(str), _wes.pa_no.astype(float)), _wes.s1))
    st = pd.to_numeric(x["state"], errors="coerce").to_numpy()
    roe = (x["evt"].astype(str) == "ROE").to_numpy() & m.oc.isin(OUT_OC).to_numpy() & ~no_eng
    J = judge() if any(int(s) >= JUDGE_FROM for s in seasons if str(s).isdigit()) else {}     # 12-04 사용자 4 — 2027 부터 직접 판정
    n_j = 0
    if J:
        yr = pd.to_numeric(x.season, errors="coerce").to_numpy()
        jv = np.array([J.get((g, p)) if y >= JUDGE_FROM else None for g, p, y in zip(k.game_id, k.pa_no, yr)], dtype=object)
        hit = np.array([v is not None for v in jv], dtype=bool)
        n_j = int(hit.sum())
        roe = np.where(hit, jv == "아웃", roe)
        chg = chg & ~hit
        _ks = set(zip(k.game_id, k.pa_no))
        nf = [kk for kk in J if kk not in _ks]
        if nf:                                                           # 검토 — 이 타석표에 없는 줄(다른 시즌 · 오타)은 알림
            print(f"  알림 — 분석 판정 표의 {len(nf)}줄이 이 타석표에 없음(다른 시즌이면 괜찮음 · 오타 확인): {nf[:5]}")
        _old = int((np.array([J.get((g, p)) is not None for g, p in zip(k.game_id, k.pa_no)]) & (yr < JUDGE_FROM)).sum())
        if _old:
            print(f"  알림 — 분석 판정 표의 {_old}줄은 {JUDGE_FROM} 전 시즌 타석이라 쓰지 않음(2022 ~ 26 은 자동 판정)")
    s1a_gap = int((chg & pd.isna(m.s1a).to_numpy() & (pd.to_numeric(m.s1, errors="coerce") < OVER).to_numpy()).sum())
    for i in np.flatnonzero(chg & ~wo & ~roe):
        val[i] = float(m.runs_a.iat[i]) + re_of(m.s1a.iat[i]) - before[i]
        why[i] = "분석 판정"
    for i in np.flatnonzero(roe & ~wo):
        o1, b0 = int(st[i]) // 8 + 1, int(st[i]) % 8
        val[i] = (0.0 if o1 >= 3 else re_of(o1 * 8 + b0)) - before[i]
        why[i] = "실책 출루 → 아웃"
    has_exp = "기대 RE24" in x.columns
    unk = []
    for i in np.flatnonzero(wo):
        oc, s0 = m.oc.iat[i], int(st[i])
        o0, b0 = s0 // 8, s0 % 8
        if _wdrop[i]:
            val[i] = np.nan; why[i] = "끝내기 불확실 — 뺌"                 # 12-05 — 단타 · 남은 주자 2루타(판정 안 함 · 2027 부터 사용자 판정)
            continue
        _e = _wend.get((str(x.game_id.iat[i]), float(pd.to_numeric(x.pa_no.iat[i], errors="coerce"))))
        if oc in HIT_OC and _e == _e and _e is not None:
            val[i] = float(m.runs.iat[i]) + (0.0 if _e >= OVER else re_of(int(_e))) - before[i]; why[i] = "끝내기 안타(기록된 끝 상태)"
            continue
        if oc in HIT_OC:
            if not has_exp:
                raise KeyError("re24pp: 끝내기 안타에 쓸 '기대 RE24' 칸이 없습니다 — `_3_wo_expect.expect` 를 먼저")
            val[i] = float(x["기대 RE24"].iat[i]); why[i] = "끝내기 안타 몫"
        elif oc == "HR":
            val[i] = float(m.runs.iat[i]) + re_of(o0 * 8) - before[i]; why[i] = "끝내기 홈런(계속 가정)"
        elif oc in WALK_OC:
            b1, r = _push(b0)
            val[i] = r + re_of(o0 * 8 + b1) - before[i]; why[i] = "끝내기 밀어내기(계속 가정)"
        elif roe[i]:                                                     # 검토 — 끝내기 실책 출루(분석 판정 아웃)도 끝내기 아닌 실책 출루와 같게: 타자 아웃 · 주자 그대로 · 득점 0
            o1 = o0 + 1
            val[i] = (0.0 if o1 >= 3 else re_of(o1 * 8 + b0)) - before[i]; why[i] = "끝내기 실책 출루 → 아웃"
        else:
            if oc not in OUT_OC:
                unk.append(str(oc))
            r = float(m.runs_a.iat[i]) if m.runs_a.iat[i] == m.runs_a.iat[i] else float(m.runs.iat[i])
            om = m.outs_made_a.iat[i]
            if om != om:
                om = m.outs_made.iat[i] if m.outs_made.iat[i] == m.outs_made.iat[i] else 1     # 검토 — 분석 칸이 비면 기록 아웃 수(병살 2 등), 그것도 비면 1
            o1 = o0 + int(om)
            after = 0.0 if o1 >= 3 else re_of(o1 * 8 + _drop_lead(b0, int(r)))
            val[i] = r + after - before[i]; why[i] = "끝내기 그 밖(계속 가정)"
    rec = pd.to_numeric(x["RE24"], errors="coerce").to_numpy()
    bad = np.isnan(val) & ~np.isnan(rec) & ~_wdrop                       # 12-05 — 일부러 뺀 불확실 끝내기는 멈춤 검사에서 제외(값은 그대로 빈 칸)
    if bad.any():                                                        # 검토 — 다시 센 값이 빈 칸이면 멈춤(합에서 조용히 빠지지 않게)
        raise ValueError(f"re24pp: RE24++ 가 빈 타석 {int(bad.sum())}개(엔진 칸 · 기대 RE24 확인)")
    val[np.isnan(rec)] = np.nan                                          # RE24 가 빈 타석은 RE24++ 도 빈 칸(두 칸 범위를 맞춤)
    x["RE24++"] = np.round(val, 4)
    x["RE24++ 까닭"] = why
    def n(w):
        return int((why == w).sum())
    x.attrs["RE24++ 알림"] = (f"RE24++ — 실책 출루 → 아웃 {n('실책 출루 → 아웃')} · 그 밖 분석 판정으로 다시 셈 {n('분석 판정')}"
                             + (f"(그중 엔진 분석 끝 상황이 빈 타석 {s1a_gap} — 이닝 끝으로 봄)" if s1a_gap else "") + f" · 끝내기 {int(wo.sum())}(안타 몫 {n('끝내기 안타 몫')} · 홈런 {n('끝내기 홈런(계속 가정)')}"
                             f" · 밀어내기 {n('끝내기 밀어내기(계속 가정)')} · 그 밖 {n('끝내기 그 밖(계속 가정)')})"
                             + (f" · 끝내기 실책 출루 → 아웃 {n('끝내기 실책 출루 → 아웃')}" if n('끝내기 실책 출루 → 아웃') else "")
                             + (f" · ⚠️ 끝내기 결과를 모르는 타석 {len(unk)}(아웃으로 봄: {sorted(set(unk))})" if unk else "")
                             + (f" · 엔진 타석표에 없는 타석 {int(no_eng.sum())}(RE24 그대로)" if no_eng.any() else "")
                             + (f" · 2027 분석 판정 표로 정한 타석 {n_j}" if n_j else ""))
    if no_eng.mean() > 0.01:                                             # 검토 — 엔진 표 시즌 · 타석 번호가 안 맞으면 RE24++ 가 조용히 RE24 가 되므로 멈춤
        raise ValueError(f"re24pp: 엔진 타석표에 없는 타석이 {no_eng.mean():.1%} — 시즌 · 타석 번호 확인")
    return x


def analysis_re_table(epa, pa_re, season, d):
    """2번 45부 (b) 의 기대 득점 표(12-04 사용자 1 — '실책이 없던 세상의 기대 비용') — 실책 출루 = 아웃으로 본 분석 기대 득점 표.
    엔진 타석표 epa(2번 `engine_pa()`)의 그 시즌 분석 전이(시작 상황 s0 → 분석 끝 상황 s1a · 분석 득점 runs_a)를 세어
    마르코프로 풂: RE(s) = Σ_t P(s → t) × (득점 + RE(t)), 이닝 끝(24 · 3아웃)은 0.
      실책 출루(pa_re 의 evt ROE — `_3_re24.pa_states`) 가운데 분석 판정이 아웃(GO · FO · FOi · K)인 타석 = 타자 아웃 · 주자 그대로 · 득점 0
        (엔진 s1a 는 실책 출루를 기록 끝 상황 그대로 두므로 여기서 바꿈 — `per_pa` 의 '실책 출루 → 아웃' 과 같은 꼴).
      뺌: 엔진 제외 '경기째' 타석(`_4_goal100` 득점 가치 재료와 같음) · 끝내기 타석(`_3_walkoff` — 경기가 끝나 잘린 전이) · 분석 끝 상황이 빈 타석.
      엔진 밖 타석(oc 빈칸 — 희생번트 등)도 실제 이닝에 있는 전이라 넣음.
    타석 사이 일(타석이 끝나지 않은 줄의 도루 실패 등)은 그 타석의 시작 → 끝에 들어 있는 만큼만.
    반환 표(행 0 ~ 23, 칸 RE · 전이 수) — `_3_error_adj.build(re_tab=…)` 에 그대로. attrs['알림'] = 뺀 타석 수 등. 상황 하나라도 전이가 0 이면 멈춤."""
    season = str(season)
    e = epa[epa.season.astype(str) == season]
    if e.empty:
        raise ValueError(f"analysis_re_table: 엔진 타석표에 {season} 시즌이 없습니다")
    miss = [c for c in ("game_id", "pa_no", "oc", "s0", "s1a", "runs_a", "엔진제외_범위", "번트시도") if c not in e.columns]
    if miss:
        raise KeyError(f"analysis_re_table: 엔진 타석표에 칸이 없습니다 {miss}")
    e = e[["game_id", "pa_no", "oc", "s0", "s1a", "runs_a", "엔진제외_범위", "번트시도"]].assign(
        game_id=e.game_id.astype(str), pa_no=pd.to_numeric(e.pa_no, errors="coerce").astype(float))
    if e.duplicated(["game_id", "pa_no"]).any():                         # 검토 — 같은 타석이 두 번이면 전이를 두 번 셈
        raise ValueError("analysis_re_table: 엔진 타석표에 같은 타석이 두 번 있습니다")
    n0 = len(e)
    exc = (e["엔진제외_범위"].astype(str) == "경기째").to_numpy()
    dd = d[d.season.astype(str).str[:4] == season]
    if dd.empty:
        raise ValueError(f"analysis_re_table: 투구 표에 {season} 시즌이 없습니다(끝내기를 가를 수 없음)")
    wo = np.asarray(WO.mask(e, WO.drop_pas(dd.reset_index(drop=True))), dtype=bool)     # 12-05 사용자 답 ⑥ ⑦ — 불확실 끝내기만 뺌(넣는 끝내기는 엔진 타석표 끝 상태로)
    ev = pa_re[pa_re.season.astype(str).str[:4] == season][["game_id", "pa_no", "evt"]].assign(
        game_id=lambda t: t.game_id.astype(str), pa_no=lambda t: pd.to_numeric(t.pa_no, errors="coerce").astype(float))
    if ev.duplicated(["game_id", "pa_no"]).any():
        raise ValueError("analysis_re_table: RE24 타석표에 같은 타석이 두 번 있습니다")
    m = e[["game_id", "pa_no"]].merge(ev, on=["game_id", "pa_no"], how="left", validate="many_to_one")
    no_evt = int(m["evt"].isna().sum())
    if no_evt > 0.01 * n0:                                               # 검토 — 실책 출루를 못 가르는 타석이 많으면 멈춤(조용히 RE24 그대로가 되지 않게)
        raise ValueError(f"analysis_re_table: RE24 타석표에서 결과(evt)를 못 붙인 타석 {no_evt:,} / {n0:,}")
    roe = (m["evt"].astype(str) == "ROE").to_numpy() & e.oc.isin(OUT_OC).to_numpy()
    s0 = pd.to_numeric(e.s0, errors="coerce").to_numpy()
    s1 = pd.to_numeric(e.s1a, errors="coerce").to_numpy().copy()
    r = pd.to_numeric(e.runs_a, errors="coerce").to_numpy().copy()
    o1 = s0 // 8 + 1
    s1[roe] = np.where(o1[roe] >= 3, OVER, o1[roe] * 8 + s0[roe] % 8)
    r[roe] = 0.0
    gap = np.isnan(s1) | np.isnan(s0) | np.isnan(r)
    if e["번트시도"].isna().all():
        raise ValueError("analysis_re_table: 엔진 타석표 '번트시도' 칸이 모두 비었습니다 — 12-05 뒤 타석표로 다시")
    bun = e["번트시도"].map(lambda v: v is True or v == 1 or str(v) == "True").to_numpy(bool)      # 12-05 사용자 21 — 번트 타석(희생 시도 · 숨은 번트 1등급) 뺌
    use = ~exc & ~wo & ~gap & ~bun
    if use.sum() < 0.98 * (n0 - int(bun.sum())) or (gap & ~exc & ~wo & ~bun).sum() > 0.01 * n0:          # 12-05 리뷰 — 번트를 뺀 분모로 98 % 유지    # 검토 — 빠지는 타석이 많으면 칸 · 시즌이 어긋난 것(2022 ~ 26: 끝 상황 빔 0.3 % 안팎 = 경기가 끝나 잘린 반이닝 마지막 타석)
        raise ValueError(f"analysis_re_table: 쓸 수 있는 전이가 {use.sum():,} / {n0:,}(끝 상황 빔 {int((gap & ~exc & ~wo & ~bun).sum()):,} · 번트 뺌 {int(bun.sum()):,}) — 엔진 타석표 확인")
    a, b, rr = s0[use].astype(int), s1[use].astype(int), r[use]
    if ((a < 0) | (a >= OVER) | (b < 0) | (b > OVER)).any():
        raise ValueError("analysis_re_table: 상황 번호가 0 ~ 24 밖입니다")
    cnt = np.zeros((OVER, OVER + 1))
    np.add.at(cnt, (a, b), 1.0)
    tot = cnt.sum(axis=1)
    if (tot == 0).any():
        raise ValueError(f"analysis_re_table: 전이가 0 인 상황 {list(np.flatnonzero(tot == 0))} — 표를 풀 수 없음")
    P = cnt[:, :OVER] / tot[:, None]
    R = np.bincount(a, weights=rr, minlength=OVER) / tot
    RE = np.linalg.solve(np.eye(OVER) - P, R)
    out = pd.DataFrame({"RE": RE, "전이 수": tot.astype(int)}, index=pd.RangeIndex(OVER, name="state"))
    out.attrs["알림"] = (f"{season} 분석 기대 득점 표(실책 출루 = 아웃 · 엔진 전이 → 마르코프) — 전이 {int(use.sum()):,} / {n0:,}타석"
                         f"(실책 출루 → 아웃 {int((roe & use).sum())} · 뺌: 엔진 제외 경기째 {int(exc.sum())} · 끝내기 {int((wo & ~exc).sum())}"
                         f" · 분석 끝 상황 빔(경기가 끝나 잘린 반이닝 마지막 타석) {int((gap & ~exc & ~wo).sum())} · 엔진 밖 타석(번트 등) 넣음 {int((e.oc.isna().to_numpy() & use).sum())}"
                         + (f" · 결과를 못 붙인 타석 {no_evt}" if no_evt else "")
                         + (f" · ⚠️ 전이가 30 미만인 상황 {[int(i) for i in np.flatnonzero(tot < 30)]}" if (tot < 30).any() else "")
                         + f" · 가장 적은 상황 전이 {int(tot.min()):,})"
                         + (" — 2027 분석 판정 표(`판정표/분석판정_판정.csv`)는 이 표에 넣지 않음(13 · 54부 RE24++ 만)" if int(season) >= JUDGE_FROM else ""))
    return out


def add_to_leaders(lb, x):
    """`_3_re24.leaders` 표에 타자별 RE24++ 합 칸을 RE24 바로 뒤에(`_3_wo_expect.add_to_leaders` 와 같은 식 — 이름 · 팀으로 묶음)."""
    q = x[x["RE24"].notna()]
    g = q.groupby(["batter_name", "bat_team"])["RE24++"].sum().round(3).reset_index().rename(columns={"batter_name": "타자", "bat_team": "팀"})
    c = lb.merge(g, on=["타자", "팀"], how="left", validate="one_to_one")
    if c["RE24++"].isna().any():
        raise ValueError(f"re24pp.add_to_leaders: RE24++ 를 못 붙인 타자 {int(c['RE24++'].isna().sum())}명")
    col = c.pop("RE24++")
    c.insert(list(c.columns).index("RE24") + 1, "RE24++", col)
    return c


def team_note(x):
    """팀별 RE24 합 · RE24++ 합 · 실제 타석 득점 — 안내 표(끝내기 타석은 가상 값이라 RE24++ 합 ≠ 실제 득점)."""
    return x.groupby("bat_team").agg(RE24=("RE24", "sum"), **{"RE24++": ("RE24++", "sum")}, 실제득점=("_runs", "sum")).round(2)


def batter_groups(epa, season, birth_path):
    """그 시즌 타자 코드 → 묶음(외국인 · 아시아쿼터 · 신인 · 국내). 엔진(`_4_season_pit` 의 시즌 재료 클래스가 `GroupBase` 를 만드는 곳)과 같은 재료 ·
    같은 함수: 흐름 재료 = 야수 등판 · 투수 타격 타석을 뺀 표(`SP.odd_mask`), 배우는 재료 = `SS.mat`, 판정 = `SP.GroupBase(...).label('b', …)`.
    생년은 `결과/선수_생년.csv` 를 읽기만 함(엔진은 `BIRTH.fill` 로 모자란 선수를 원본에서 채워 파일에 씀 — 여기서는 쓰지 않음, 파일에 없는 선수는 나이 조건 없이 판정 — 엔진과 같음)."""
    season = str(season)                                                # 시즌은 4자리 연도 글('2026') — 글 비교로 그 시즌까지 자름
    ss = epa.season.astype(str)
    pa = epa[ss <= season]
    pa_f = pa[~SP.odd_mask(pa, before=season)]
    pa_m = SS.mat(pa_f)
    if not os.path.exists(birth_path):                                  # 검토 — 생년이 없으면 나이 조건이 빠져 신인이 크게 늘므로 멈춤
        raise FileNotFoundError(f"re24pp.batter_groups: 생년 파일이 없습니다 {birth_path}")
    birth = {}
    for c, (b, _) in BIRTH.load(birth_path).items():                     # load = {코드: (생년월일 'YYYYMMDD', 이름)} → {코드: 생년} (`BIRTH.fill` 이 돌려주는 꼴과 같음)
        b = str(b)
        if b[:4].isdigit():
            birth[int(c)] = int(b[:4])
    gb = SP.GroupBase(pa_m, season, birth, flow=pa_f)
    q = epa[ss == season]
    codes = q.groupby("batter_code").batter_name.first()
    nob = [int(c) for c in codes.index if int(c) not in birth]
    if nob:                                                              # 검토 — 생년 모르는 타자(나이 조건 없이 판정 — 엔진과 같음)는 알림
        print(f"  알림 — {season} 생년 파일에 없는 타자 {len(nob)}명(나이 조건 없이 묶음 판정): {nob[:10]}")
    return {int(c): gb.label("b", int(c), None if pd.isna(nm) else nm, season) for c, nm in codes.items()}


def vs_avg(lb, x, groups, min_others=5, min_pa=300, asia_bat_as_foreign=True):
    """리그 표 lb(`add_to_leaders` 뒤 — 타자 · 팀 · PA · RE24 · RE24++) + 타석표 x(한 시즌) + 묶음 {코드: 묶음} →
    (lb + '묶음' · 'RE24 리그 대비' · 'RE24++ 리그 대비' · 'RE24 묶음 대비' · 'RE24++ 묶음 대비', 묶음 요약 표).
    타석당 평균은 그 시즌 모든 타석(RE24 가 있는 타석)으로 — 리그 표(규정 타석 이상)만이 아님.
    묶음 대비(12-04 여덟째 사용자) = 값 − Σ 타석마다 (그 타석 타자를 **뺀** 같은 묶음 · 같은 시즌 타석당 평균). 본인을 빼고 남는 타자가
    min_others(사용자 12-04 — 5) 명 미만이거나 본인 뺀 타석 합이 min_pa(사용자 12-04 — 300) 미만이면 그 타자는 빈칸 + 알림.
    asia_bat_as_foreign(사용자 12-04 — 아시아쿼터 타자는 적어서 외국인 묶음에): 엔진 판정은 그대로 두고 부른 결과에서 타자 '아시아쿼터' → '외국인'.
      표에 '아시아쿼터'(예/아니오) 칸. 아시아쿼터 타자가 많아지면 False 로 따로.
      돌려주는 묶음 요약 표(두 번째 값)는 보여 주기용 — 외국인 줄 이름이 '외국인(아시아쿼터 타자 포함 N명)'(타자 표 '묶음' 칸은 '외국인')이라 이름으로 맞추지 말 것. 리그 대비는 본인 포함 리그 평균(리그는 커서 본인 몫이 작음).
    같은 팀 동명이인이 한 줄로 합쳐진 줄도 타석마다 '그 타석 타자를 뺀' 평균을 써서 맞게 셈."""
    q = x[x["RE24"].notna()].copy()
    # 12-06 사용자 '둘 다 뺌' — per_pa 가 일부러 빈칸으로 둔 불확실 끝내기(단타 · 남은 주자 2루타) 타석은 RE24 · RE24++ 둘 다 평균 대비 계산에서 뺌
    #   (두 평균이 같은 타석으로). 반이닝 통째가 아니라 그 타석만. 리그 표 lb 의 RE24 · RE24++ · PA 칸 값은 그대로 — 대비 칸만 뺀 뒤 타석으로 셈.
    #   모듈 맨 위에 상수를 두지 않음(calc_hash 가 모듈 맨 위 문장을 같이 넣어 per_pa 를 쓰는 54 · 47부 저장이 다시 계산되므로).
    if q["RE24++"].isna().any():
        if "RE24++ 까닭" not in q.columns:                                # 까닭 칸이 없으면 일부러 뺀 타석인지 알 수 없으므로 멈춤
            raise ValueError(f"re24pp.vs_avg: RE24 는 있는데 RE24++ 가 빈 타석 {int(q['RE24++'].isna().sum())}개('RE24++ 까닭' 칸이 없어 뺀 까닭을 모름)")
        _wd = q["RE24++"].isna() & q["RE24++ 까닭"].eq("끝내기 불확실 — 뺌")
        if _wd.any():
            _who = q[_wd].groupby(["batter_name", "bat_team"]).size().sort_values(ascending=False)
            print(f"  알림 — 평균 대비에서 불확실 끝내기 타석 {int(_wd.sum())}개를 RE24 · RE24++ 둘 다 뺌(타자 {len(_who)}명): "
                  + ", ".join(f"{n_}({t_}) {int(k_)}" for (n_, t_), k_ in _who.items()))
            q = q[~_wd].copy()
    q["_code"] = pd.to_numeric(q.batter_code, errors="coerce").astype("Int64")
    q["묶음"] = q["_code"].map(lambda c: groups.get(int(c)) if pd.notna(c) else None)
    unk = sorted(set(q["묶음"].dropna()) - {"국내", "외국인", "아시아쿼터", "신인"})
    if unk:                                                              # 검토 — 엔진 묶음 이름이 바뀌면(철자 등) 아시아쿼터 옮기기가 조용히 안 되므로 멈춤
        raise ValueError(f"re24pp.vs_avg: 모르는 묶음 이름 {unk}")
    real_foreign = q["묶음"].eq("외국인").any()
    q["_asia"] = q["묶음"].eq("아시아쿼터")
    if asia_bat_as_foreign:                                              # 12-04 사용자 — 아시아쿼터 타자는 외국인 묶음(엔진 판정은 그대로, 여기서만 바꿈)
        q.loc[q["_asia"], "묶음"] = "외국인"
    if q["묶음"].isna().any():
        bad = q.loc[q["묶음"].isna(), ["batter_code", "batter_name", "bat_team"]].drop_duplicates().head(10).values.tolist()
        raise ValueError(f"re24pp.vs_avg: 묶음을 못 붙인 타석 {int(q['묶음'].isna().sum())}개 — 예 {bad}")
    if q["RE24++"].isna().any():                                         # 검토 — 두 칸의 평균이 같은 타석으로 나오게(불확실 끝내기를 뺀 뒤에도 빈 타석 = 다른 까닭 → 멈춤)
        raise ValueError(f"re24pp.vs_avg: RE24 는 있는데 RE24++ 가 빈 타석 {int(q['RE24++'].isna().sum())}개(불확실 끝내기 말고 다른 까닭)")
    dup = q.groupby(["batter_name", "bat_team"])["_code"].nunique()
    dup = list(dup[dup > 1].index)
    if dup:                                                              # 같은 팀 동명이인 — 13부 리그 표(`_3_re24.leaders`)가 이름 · 팀으로 이미 한 줄로 합침(예 2026 히어로즈 이주형 둘)
        print(f"  알림 — 같은 팀 동명이인이 리그 표에서 한 줄로 합쳐짐 {dup[:5]} — 묶음 대비는 타석마다 그 타자 묶음 평균을 빼서 맞게 셈(묶음 칸은 둘을 '+' 로)")
    clash = [c_ for c_ in ("묶음", "_code", "아시아쿼터") if c_ in lb.columns]
    if clash:
        raise ValueError(f"re24pp.vs_avg: 리그 표에 이미 {clash} 칸이 있습니다")
    lg = {c: q[c].mean() for c in ("RE24", "RE24++")}
    gm = q.groupby("묶음").agg(선수=("_code", "nunique"), 타석=("RE24", "size"), **{"타석당 RE24": ("RE24", "mean"), "타석당 RE24++": ("RE24++", "mean")})
    if asia_bat_as_foreign and q["_asia"].any():                         # ⑬ 표 이름 — '외국인(아시아쿼터 타자 포함 N명)'
        na = q.loc[q["_asia"], "_code"].nunique()
        gm = gm.rename(index={"외국인": f"외국인(아시아쿼터 타자 포함 {na}명)" if real_foreign else f"외국인(아시아쿼터 타자 {na}명뿐 — 외국인 타자 없음)"})
    tot = pd.DataFrame([[q["_code"].nunique(), len(q), lg["RE24"], lg["RE24++"]]], index=pd.Index(["(리그 전체)"], name="묶음"), columns=gm.columns)
    gm = pd.concat([gm, tot]).astype({"선수": "int64", "타석": "int64"})
    if "season" in q.columns and q.season.astype(str).nunique() > 1:      # 검토 — 묶음 평균은 한 시즌 안에서만(시즌이 섞이면 멈춤)
        raise ValueError(f"re24pp.vs_avg: 타석표에 시즌이 여럿 {sorted(q.season.astype(str).unique())} — 시즌마다 따로 부르세요")
    if q.groupby("_code")["묶음"].nunique().max() > 1:                   # 검토 — 한 타자는 한 시즌에 한 묶음(본인 몫을 코드로 빼는 전제)
        raise ValueError("re24pp.vs_avg: 한 타자에 묶음이 둘 이상")
    # 12-04 여덟째 — 본인 뺀 묶음 평균: (묶음 합 − 본인 합) ÷ (묶음 타석 − 본인 타석), 본인 빼고 남는 타자 < min_others 면 빈칸
    gs = q.groupby("묶음").agg(n=("RE24", "size"), p=("_code", "nunique"), s1=("RE24", "sum"), s2=("RE24++", "sum"))
    bs = q.groupby("_code").agg(n=("RE24", "size"), s1=("RE24", "sum"), s2=("RE24++", "sum"))
    g_of = q["묶음"].to_numpy(); c_of = q["_code"].to_numpy()
    others = gs.p.reindex(g_of).to_numpy() - 1
    rest_n = gs.n.reindex(g_of).to_numpy() - bs.n.reindex(c_of).to_numpy()
    ok = (others >= min_others) & (rest_n >= min_pa) & (rest_n > 0)
    for v, col in (("RE24", "s1"), ("RE24++", "s2")):
        rest_s = gs[col].reindex(g_of).to_numpy() - bs[col].reindex(c_of).to_numpy()
        q[f"_e_{v}"] = np.where(ok, rest_s / np.where(rest_n > 0, rest_n, 1), np.nan)
    season = ",".join(sorted(q.season.astype(str).unique())) if "season" in q.columns else ""
    for g_, r_ in gs[gs.p - 1 < min_others].iterrows():
        print(f"  알림 — {g_} {season} — 본인 빼면 {int(r_.p) - 1}명(사람 문턱 {min_others}명 미만), 묶음 대비 안 냄({int(r_.n):,}타석)")
    bad_pa = pd.DataFrame({"g": g_of, "c": c_of, "o": others, "r": rest_n})[(others >= min_others) & (rest_n < min_pa)].drop_duplicates("c")
    for g_, t_ in bad_pa.groupby("g"):
        print(f"  알림 — {g_} {season} — 본인 빼면 타석 합 {int(t_.r.min()):,} ~ {int(t_.r.max()):,}(타석 문턱 {min_pa} 미만) 타자 {len(t_)}명, 묶음 대비 안 냄")
    key = q.groupby(["batter_name", "bat_team"]).agg(_code=("_code", "first"), 묶음=("묶음", lambda g: "+".join(sorted(set(g)))),
                                                     아시아쿼터=("_asia", lambda a: "예" if a.any() else "아니오"),
                                                     _eRE24=("_e_RE24", lambda v: v.sum(min_count=len(v))), _ePP=("_e_RE24++", lambda v: v.sum(min_count=len(v))),
                                                     _n=("RE24", "size"), _sRE24=("RE24", "sum"), _sPP=("RE24++", "sum")).reset_index().rename(columns={"batter_name": "타자", "bat_team": "팀"})
    c = lb.merge(key, on=["타자", "팀"], how="left", validate="one_to_one")
    if c["묶음"].isna().any():
        raise ValueError(f"re24pp.vs_avg: 리그 표 타자 가운데 묶음을 못 붙인 {int(c['묶음'].isna().sum())}명")
    # 12-06 — 대비 칸은 뺀 뒤 q 의 그 타자 합 · 타석 수로(lb 의 RE24 · PA 는 뺀 타석을 포함하므로 쓰지 않음 — 안 뺀 타자는 값이 같음)
    for v, s, e in (("RE24", "_sRE24", "_eRE24"), ("RE24++", "_sPP", "_ePP")):
        c[f"{v} 리그 대비"] = (c[s] - lg[v] * c["_n"]).round(3)
        c[f"{v} 묶음 대비"] = (c[s] - c[e]).round(3)
    return c.drop(columns=["_code", "_eRE24", "_ePP", "_n", "_sRE24", "_sPP"]), gm.round({"타석당 RE24": 4, "타석당 RE24++": 4})


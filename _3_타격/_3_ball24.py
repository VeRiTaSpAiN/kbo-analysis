"""
24상황 진루 · 득점 — 같은 타구가 다른 상황에서 나왔다면 (2번 50부, 2026-11-11 ~ 12 사용자)
=====================================================================================
사용자가 엑셀(경기마다 손으로)로 하던 '가정한 타점' — 타석마다 "이 타구가 24개 상황(아웃 3 × 주자 8) 각각에서 나왔다면 몇 점" 을 판정해 더하고,
그 경기 팀 합으로 나눠 몫을 보는 표 — 를 모든 경기에 자동으로, 그리고 **점수뿐 아니라 진루로도** 냅니다(손으로는 너무 복잡해 포기했던 것).

    import _3_ball24 as B24
    L, R = B24.build(d, ["2024", "2025", "2026"])    # L 타석 장부(21부) + 타구 분류 + 타격으로 들어온 점수 · R 주루 장부(도루)
    T, W = B24.tables(L)                              # 타구 × 24상황 리그 값(진루 · 득점 · 표본 수) — 타구별 · 넓은 묶음별
    C = B24.cells(L, T, W)                            # 타석마다 24칸(진루 · 득점)
    B24.game(L, C, game_id, "LG")                     # 엑셀과 같은 틀의 경기 표(24칸 — 도루 없음)
    B24.batters(L, C, "2026", R=R)                    # 타자 시즌 표

값
  진루   21부 장부의 '타격 진루' = 타자 진루(안타 1 ~ 4 · 볼넷 1 · 야수선택 1) + 주자 보냄 − 잡힌 주자(병살 · 선행 주자 아웃 하나에 −1).
  득점   타격으로 홈에 들어온 주자 수(+ 홈런 타자) — 폭투 · 포일 · 보크 · 실책 · 도루로 들어온 점수는 안 셈(11-12 사용자).
  도루   **24칸 · 24상황 합 · 팀 몫에는 넣지 않음**(타구가 아님). 선수 시즌 성적(`batters`)의 '실제 진루/타석' 에만 21부처럼 넣음(11-12 사용자
         "도루도 진루 — 개인 선수 성적 볼 때 넣는 것") — 주루(도루 · 이중도루 · 무관심도루 = 간 베이스 수) + 주루 아웃(도루 실패 · 견제사 하나에 −1).
칸 채우기
  실제 상황 칸   그 타석의 실제 결과.
  나머지 23칸    2026 까지 리그 값 = 같은 타구가 그 상황에서 나왔을 때의 리그 평균(`tables`). **2027 부터는 사용자가 직접 판정한 값**(`cells(judge=…)`)이
                 있으면 그 값이 우선(직접 판정이 없는 칸만 리그 값 — 이중평가).
  표본이 적은 칸  그 타구 · 그 상황 표본이 MIN_N 미만이면 넓은 묶음(내야 땅볼 · 외야 뜬공 · 좌익수 쪽 1루타 …)의 값.
타구 분류
  땅볼 · 뜬공 · 직선타 = 잡은 야수 / 안타 = 방향(좌익수 앞 · 우중간 …) × 1 · 2루타, 3루타 한 칸, 내야안타 = 야수 / 삼진 · 볼넷 · 홈런 한 칸씩.
빼는 타석(11-12 사용자 — 21부와 같음)
  몸에 맞는 공 · 타격방해 — 볼넷처럼 주자를 밀지만 완전한 변수라 분석에서는 뺌(24칸 · 타석 수 모두).
  희생번트 시도 타석 · 번트.
  실책 출루 — 타석 수에는 넣고, 24칸은 **그 타구의 리그 값**(실책이 없었다면의 타구로 봄 — 실제 상황 칸도 실제 결과를 쓰지 않음).
끝내기 타석(12-04 사용자 ㉧ — 끝내기 조건은 `_3_walkoff` 한 함수)
  리그 표(타구 × 24상황) 재료에서 뺌(경기가 끝나 주자가 덜 간 진루 · 득점이 리그 값에 섞이지 않게).
  24칸은 실책 출루처럼 **그 타구의 리그 값**(실제 상황 칸도) — 타자 표의 '전체' 칸은 그 값으로 셈.
  타자 표는 '전체'와 '끝내기 제외'(끝내기 타석을 아예 뺀 값)를 나란히: 예) 타석 100 · 24상황 진루/타석 1.20 / 타석 99(끝내기 제외) · 1.19.
  타수 · 안타도 나란히(12-04 일곱째 물음 3 — 예: 100타수 30안타 / 99타수 29안타(끝내기 제외)). 타수 = 장부의 모든 타석(24칸에 안 넣는 사구 · 번트 타석 포함) 가운데
  볼넷 · 고의4구 · 사구 · 희생번트 · 희생플라이 · 타격방해가 아닌 것(공식 기록 규칙), 안타 = 1 · 2 · 3루타 · 홈런.
합치는 법(엑셀 그대로)
  24상황 합 = 24칸을 그대로 더함(상황마다 같은 무게 — 만루도 주자 없음도 한 칸). 팀 몫 = 그 타자의 합 ÷ 그 경기 그 팀 타자들의 합.
  ⚠️ 24칸을 같은 무게로 더하므로 실제로는 드문 상황(만루 등)이 크게 들어갑니다 — '모든 상황에서의 쓸모' 를 보는 값이지 실제 기대 진루가 아닙니다.
     실제 빈도대로 본 값은 21부 '상황 보정 진루' 입니다.
시뮬용
  이 표는 평균값(진루 · 득점)입니다. 시뮬이 쓰는 '주자가 정확히 어디로 가는가' 의 분포는 엔진 쪽(`_4_season_ind.ball_rates`)에 따로 있고, 24상황 전체로 넓히는 것은 3번 엔진 일.
"""

import re

import numpy as np
import pandas as pd

import _3_walkoff as WO      # 12-04 사용자 ㉧ — 끝내기 타석(끝내기 조건 한 함수)

_EVT_ALL = ("1B", "2B", "3B", "HR", "BB", "IBB", "SO", "OUT", "SF", "GIDP", "TP", "FC", "ROE", "HBP", "CI", "SH")   # 장부에 나오는 타석 결과(타수 · 안타를 셀 때 이 밖이면 멈춤)

import _3_pa_advance as PV

MIN_N = 10
POS = "(투수|포수|1루수|2루수|3루수|유격수|좌익수|중견수|우익수)"
_POS = re.compile(POS)
_DIR = re.compile(r"^(좌익수 왼쪽|좌익수 오른쪽|좌익수 앞|좌익수 뒤|좌익수|좌중간|중견수 왼쪽|중견수 오른쪽|중견수 앞|중견수 뒤|중견수|우중간|"
                  r"우익수 왼쪽|우익수 오른쪽|우익수 앞|우익수 뒤|우익수|투수|포수|1루수|2루수|3루수|유격수)")
OF = ("좌익수", "중견수", "우익수")
BASES = ("없음", "1루", "2루", "1,2루", "3루", "1,3루", "2,3루", "만루")           # 주자 3비트(1루 1 · 2루 2 · 3루 4) 순서
# 엑셀 열 순서(무사 · 1사 · 2사 × 없음 · 1루 · 2루 · 3루 · 1,2루 · 1,3루 · 2,3루 · 만루) → 상태 번호(아웃 × 8 + 주자 3비트)
XL_ORDER = [o * 8 + b for o in range(3) for b in (0, 1, 2, 4, 3, 5, 6, 7)]
XL_LABEL = [(f"{o} {BASES[b]}" if b else o) for o in ("무사", "1사", "2사") for b in (0, 1, 2, 4, 3, 5, 6, 7)]


def ball_of(evt, text):
    """(타구, 넓은 묶음) — 타석 결과 종류(21부 evt)와 결과 글에서."""
    c = re.sub(r"\(.*?\)", "", text.split(":", 1)[-1]).strip() if isinstance(text, str) else ""
    if evt == "SO":
        return "삼진", "삼진"
    if evt == "BB":
        return "볼넷", "볼넷"
    if evt == "HR":
        return "홈런", "홈런"
    m = _POS.search(c)
    f = m.group(1) if m else None
    if evt in ("1B", "2B", "3B"):
        if "내야안타" in c or "번트안타" in c:
            return (f or "내야") + " 내야안타", "내야안타"
        if evt == "3B":
            return "3루타", "3루타"
        kind = "1루타" if evt == "1B" else "2루타"
        d = _DIR.match(c)
        zone = d.group(1) if d else None
        base = next((o for o in OF if zone and zone.startswith(o)), None) or (zone if zone in ("좌중간", "우중간") else None)
        return (f"{zone} {kind}" if zone else kind), (f"{base} 쪽 {kind}" if base else kind)
    if "번트" in c:
        return "번트", "번트"
    if "라인드라이브" in c:
        return (f or "") + " 직선타", ("외야 직선타" if f in OF else "내야 직선타")
    if "플라이" in c:
        return (f or "") + " 뜬공", ("외야 뜬공" if f in OF else "내야 뜬공")
    if "땅볼" in c or evt in ("GIDP", "FC", "TP", "ROE", "OUT"):
        return (f or "내야") + " 땅볼", "내야 땅볼"
    return "기타", "기타"


def bat_runs(d):
    """타석마다 타격으로 홈에 들어온 주자 수(+ 홈런 타자 1) — 21부 장부와 같은 규칙으로 주자 줄을 읽음(폭투 · 포일 · 보크 · 실책 · 도루 · 견제는 안 셈).
    반환 Series(index = (game_id, pa_no))."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    end = d[d["pa_result"].notna() & (d["pa_result"].astype(str) != "")]
    out = {}
    for r in end.itertuples(index=False):
        parts = PV._parts([r.runner_events_pre, r.runner_moves_pre, r.runner_events, r.runner_moves])
        cs_here = any(PV.kind(t) == "CS" or "이중도루 실패" in t for _, _, t in parts)
        n = 0
        for s, _name, t in parts:
            k = PV.kind(t)
            if k in ("SB", "CS", "X") or (k == "OTHER" and cs_here):
                continue
            if PV._dest(t, s) == 4:
                n += 1
        out[(r.game_id, r.pa_no)] = n
    return pd.Series(out)


def build(d, seasons, verbose=True, epa=None):
    """타석 장부 + 타구 · 넓은 묶음 · 상태 s(아웃 × 8 + 주자 3비트) · 타격 득점 · 셈(24칸에 넣는 타석) · 실책(실제 칸도 리그 값).
    12-04 사용자 6(분석 판정 — 엔진과 같게): epa = 엔진 타석표(2번 `engine_pa()`, 없으면 멈춤). 엔진 분석 판정이 1루타인데 기록은 안타가 아닌 타석
      (D1 외야수가 잡은 '땅볼로 출루' — 주자의 실수로 지워진 안타)은 타구를 '그 외야수 1루타'(넓은 묶음 '그 외야수 쪽 1루타')로 보고,
      실책 출루처럼 리그 표 재료에서 빼고 24칸(실제 상황 칸도)은 그 타구의 리그 값('분석 안타' 칸 — 셈 · 표시는 '실책' 칸과 같이 씀).
      실책 출루는 예전부터 그 타구(땅볼 · 뜬공 — 사실상 아웃)의 리그 값이라 엔진 '실책 출루 = 타자 아웃' 과 같은 뜻 — 그대로."""
    if epa is None:                                                      # 12-04 사용자 6 — 조용히 분석 판정 없이 돌지 않게
        raise ValueError("ball24.build: 엔진 타석표(epa — 2번 engine_pa())를 넘기세요(분석 판정 — 외야수가 잡은 땅볼 = 안타)")
    seasons = [str(seasons)] if isinstance(seasons, (str, int)) else [str(s) for s in seasons]
    x = d[d.season.astype(int).astype(str).isin(seasons)]
    led = PV.ledger(x, verbose=False)
    L, R = led["타석"], led["주루"]
    R = R.assign(순주루=R["주루"] + R["주루 아웃"]) if len(R) else pd.DataFrame(columns=["season", "game_id", "팀", "이름", "code", "주루", "주루 아웃", "순주루"])
    r = bat_runs(x)
    L["타격 득점"] = r.reindex(pd.MultiIndex.from_frame(L[["game_id", "pa_no"]])).fillna(0).to_numpy().astype(int)
    L.loc[L.evt == "HR", "타격 득점"] += 1
    L.loc[L.evt.isin(["SO", "HBP", "CI", "ROE"]), "타격 득점"] = 0          # 21부와 같음 — 삼진 · 사구 · 실책 출루 타석의 주자 이동은 안 셈
    bb = [ball_of(e, t) for e, t in zip(L.evt, L.pa_result)]
    L["타구"] = [b[0] for b in bb]
    L["넓은"] = [b[1] for b in bb]
    L["s"] = (L["시작아웃"] * 8 + L["시작주자"]).astype(int)
    L["셈"] = ~(L.evt.isin(list(PV.DROP_PA)) | (L["빼기"] == "희생번트 시도") | L["타구"].isin(["번트", "기타"]) | (L.evt == "SH"))
    L["실책"] = L.evt.isin(list(PV.ZERO_PA))
    # 12-04 사용자 6 — 엔진 분석 판정 '외야수가 잡은 땅볼 = 안타'(D1): 엔진 oc 가 1B 인데 기록이 안타가 아닌 타석
    e = epa[epa.season.astype(str).isin(seasons)][["game_id", "pa_no", "oc"]]
    e = e.assign(game_id=e.game_id.astype(str), pa_no=pd.to_numeric(e.pa_no, errors="coerce").astype(float))
    if e.duplicated(["game_id", "pa_no"]).any():
        raise ValueError("ball24.build: 엔진 타석표에 같은 타석이 두 번 있습니다")
    k = pd.DataFrame({"game_id": L.game_id.astype(str).to_numpy(), "pa_no": pd.to_numeric(L.pa_no, errors="coerce").astype(float).to_numpy()})
    eoc = k.merge(e, on=["game_id", "pa_no"], how="left", validate="many_to_one")["oc"].to_numpy()
    if pd.isna(eoc).mean() > 0.02:                                           # 검토 — 엔진 표 시즌 · 타석 번호가 안 맞으면 분석 안타가 조용히 0 이 되므로 멈춤
        raise ValueError(f"ball24.build: 엔진 타석표에 없는 타석이 {pd.isna(eoc).mean():.1%} — 시즌 · 타석 번호 확인")
    ana = L.셈.to_numpy() & (eoc == "1B") & ~L.evt.isin(["1B", "2B", "3B", "HR"]).to_numpy()
    if ana.any():
        ms = [_POS.search(re.sub(r"\(.*?\)", "", str(t).split(":", 1)[-1])) for t in L.pa_result[ana]]      # 잡은 야수 — `ball_of` 와 같은 글 읽기
        f_ = [m.group(1) if m else None for m in ms]
        L.loc[ana, "타구"] = [f"{f} 1루타" if f in OF else "1루타" for f in f_]
        L.loc[ana, "넓은"] = [f"{f} 쪽 1루타" if f in OF else "1루타" for f in f_]
    L["분석 안타"] = ana
    L["실책"] = L["실책"] | L["분석 안타"]                                    # 실책 출루와 같게 — 리그 표 재료에서 빼고 24칸은 리그 값
    _unk = sorted(set(L.evt.astype(str)) - set(_EVT_ALL))
    if L.evt.isna().any() or _unk:                                            # 검토 — 결과가 비거나 모르는 결과가 타수로 조용히 세이지 않게
        raise ValueError(f"ball24.build: 결과(evt)가 빈 타석 {int(L.evt.isna().sum())}개 · 모르는 결과 {_unk}")
    L["안타"] = L.evt.isin(["1B", "2B", "3B", "HR"]).astype(int)              # 12-04 일곱째 물음 3 — 타수 · 안타(공식 기록 규칙: 볼넷 · 고의4구 · 사구 · 희생번트 · 희생플라이 · 타격방해는 타수 아님)
    L["타수"] = (~L.evt.isin(["BB", "IBB", "HBP", "SH", "SF", "CI"])).astype(int)
    wo = WO.walkoff_pas(x)
    _es = WO.end_state(x, wo)                                            # 12-05 사용자 답 ⑥ ⑦ — 새 원칙: 불확실 · 끝 상태 애매 · 득점 안 한 주자가 남은 안타 아닌 끝내기만(그 밖 끝내기는 실제 진루 그대로)
    L["끝내기"] = WO.mask(L, _es[_es.뺌 | (_es.애매 != "") | (_es.득점안한주자.map(len) > 0)])
    if verbose:
        print(WO.note(wo) + f" — 장부에 붙은 끝내기 타석 {int(L.끝내기.sum())}(24칸에 넣는 것 {int((L.셈 & L.끝내기).sum())})")
        print(f"타석 {len(L):,} — 24칸에 넣는 타석 {int(L.셈.sum()):,}(실책 출루 {int((L.셈 & L.실책 & ~L['분석 안타']).sum()):,} · 분석 안타(외야수가 잡은 땅볼 = 1루타, 12-04) {int(L['분석 안타'].sum()):,} = 그 타구의 리그 값) · 뺀 타석 {int((~L.셈).sum()):,}"
              f"(사구 · 타격방해 {int(L.evt.isin(list(PV.DROP_PA)).sum()):,} · 희생번트 시도 등) · 타구 종류 {L[L.셈].타구.nunique()}"
              f" / 주루 기록 {len(R):,}(간 베이스 {int(R['주루'].sum()) if len(R) else 0} · 아웃 {int(-R['주루 아웃'].sum()) if len(R) else 0})")
    return L.reset_index(drop=True), R.reset_index(drop=True)


def _steal(R, keys):
    """주루 장부 → keys(예 ['game_id', '팀', 'code'])마다 순주루(간 베이스 − 아웃) 합. 코드 없는 기록(이름이 겹쳐 못 붙인 것)은 뺌."""
    if R is None or not len(R):
        return pd.Series(dtype=float)
    q = R[R.code.astype(str) != ""]
    return q.groupby(keys).순주루.sum()


def _wo(L):
    """끝내기 칸(12-04 ㉧ — `build` 가 붙임)."""
    if "끝내기" not in L.columns:                                         # 검토 — 옛 장부면 끝내기가 조용히 안 빠지므로 멈춤
        raise KeyError("ball24: 타석 장부에 '끝내기' 칸이 없습니다 — `build` 로 다시 만드세요(12-04 ㉧)")
    return L["끝내기"].astype(bool)


def tables(L):
    """리그 값 — (타구, s) · (넓은 묶음, s) 마다 표본 수 · 평균 진루 · 평균 득점. 실책 출루 · 끝내기 타석(12-04 ㉧)은 재료에서 뺌."""
    q = L[L.셈 & ~L.실책 & ~_wo(L)]
    f = lambda key: q.groupby([key, "s"]).agg(n=("타격 진루", "size"), 진루=("타격 진루", "mean"), 득점=("타격 득점", "mean"))
    return f("타구"), f("넓은")


def _matrix(T, W, balls, wides, col, min_n):
    """(타구 수, 24) — 표본 min_n 이상이면 타구 값, 아니면 넓은 묶음 값(그것도 없으면 0)."""
    M = np.zeros((len(balls), 24))
    for i, (b, w) in enumerate(zip(balls, wides)):
        for s in range(24):
            if (b, s) in T.index and T.at[(b, s), "n"] >= min_n:
                M[i, s] = T.at[(b, s), col]
            elif (w, s) in W.index:
                M[i, s] = W.at[(w, s), col]
    return M


def cells(L, T, W, judge=None, min_n=MIN_N):
    """타석마다 24칸 — {"진루": (n, 24), "득점": (n, 24), "판정": (n, 24) 문자}. 행 = L 의 행 순서(셈 False 인 타석은 0).
    judge(2027 ~) = 사용자 직접 판정 표(열 game_id · pa_no · s · 진루 · 득점) — 있는 칸은 그 값이 우선."""
    pair = L[["타구", "넓은"]].drop_duplicates().reset_index(drop=True)
    idx = L.merge(pair.reset_index(), on=["타구", "넓은"], how="left")["index"].to_numpy()
    out = {}
    use = L.셈.to_numpy()
    act = use & ~L.실책.to_numpy() & ~_wo(L).to_numpy()                 # 12-04 ㉧ — 끝내기 타석은 실제 칸도 리그 값
    s = L.s.to_numpy()
    src = np.full((len(L), 24), "리그", dtype=object)
    for col, real in (("진루", "타격 진루"), ("득점", "타격 득점")):
        A = _matrix(T, W, pair.타구, pair.넓은, col, min_n)[idx]
        A[act, s[act]] = L[real].to_numpy()[act]
        A[~use] = 0.0
        out[col] = A
    src[act, s[act]] = "실제"
    if judge is not None and len(judge):
        pos = {k: i for i, k in enumerate(zip(L.game_id, L.pa_no))}
        for r in judge.itertuples(index=False):
            i = pos.get((r.game_id, r.pa_no))
            if i is None or not use[i] or src[i, int(r.s)] == "실제":
                continue
            out["진루"][i, int(r.s)] = r.진루; out["득점"][i, int(r.s)] = r.득점; src[i, int(r.s)] = "직접"
    out["판정"] = src
    return out


def game(L, C, game_id, team, basis="진루"):
    """엑셀과 같은 틀 — 그 경기 그 팀 타자마다 타석 · 타석 결과 · 실제 값(타격) · 24칸(엑셀 열 순서) · 24상황 합 · 팀 몫. basis '진루' 또는 '득점'. 도루는 안 넣음."""
    m = ((L.game_id == game_id) & (L.bat_team == team)).to_numpy()
    g = L[m]; A = C[basis][m][:, XL_ORDER]
    real = "타격 진루" if basis == "진루" else "타격 득점"
    rows = []
    for (code, name), ix in g.groupby(["batter_code", "batter_name"], sort=False).indices.items():
        gi = g.iloc[ix]; u = gi.셈.to_numpy()
        res = " / ".join(re.sub(r"\(.*?\)", "", t.split(":", 1)[-1]).strip() for t in gi.pa_result.fillna(""))
        rows.append([name, int(u.sum()), res, float(gi[real].to_numpy()[u & ~gi.실책.to_numpy()].sum())] + A[ix].sum(0).tolist() + [str(code)])
    t = pd.DataFrame(rows, columns=["타자", "타석(셈)", "타석 결과", f"실제 {basis}"] + XL_LABEL + ["_code"])
    t["24상황 합"] = t[XL_LABEL].sum(1)
    t["팀 몫"] = t["24상황 합"] / t["24상황 합"].sum() if t["24상황 합"].sum() else 0.0
    return t.drop(columns="_code")


def game_shares(L, C, team=None, season=None, R=None):
    """경기 · 팀 · 타자마다 24상황 합(진루 · 득점)과 팀 몫 — 긴 표(저장용). R 을 주면 그 경기 '도루'(간 베이스 − 실패) 열을 참고로 붙임(합 · 몫에는 안 넣음)."""
    x = L.assign(진루24=C["진루"].sum(1), 득점24=C["득점"].sum(1), 실제진루=np.where(L.셈 & ~L.실책, L["타격 진루"], 0), 실제득점=np.where(L.셈 & ~L.실책, L["타격 득점"], 0))
    if team is not None:
        x = x[x.bat_team == team]
    if season is not None:
        x = x[x.season == str(season)]
    g = x.groupby(["season", "game_id", "game_date", "bat_team", "batter_code", "batter_name"], sort=False).agg(
        타석=("셈", "sum"), 실제진루=("실제진루", "sum"), 실제득점=("실제득점", "sum"), 진루24=("진루24", "sum"), 득점24=("득점24", "sum")).reset_index()
    g["도루"] = 0.0
    sb = _steal(R, ["game_id", "팀", "code"])
    if len(sb):
        k = list(zip(g.game_id, g.bat_team, g.batter_code.astype(str)))
        g["도루"] = [float(sb.get(x_, 0.0)) for x_ in k]
    for c in ("진루24", "득점24"):
        tot = g.groupby(["game_id", "bat_team"])[c].transform("sum")
        g[c.replace("24", " 팀 몫")] = np.where(tot > 0, g[c] / tot.where(tot > 0, 1), 0.0)
    return g.rename(columns={"bat_team": "팀", "batter_name": "타자", "진루24": "24상황 진루 합", "득점24": "24상황 득점 합"})


def batters(L, C, season, min_pa=0, R=None):
    """타자 시즌 표 — 실제 진루/타석 · 24상황 진루/타석(24칸 합 ÷ 24 ÷ 타석) · 실제 타격 득점/타석 · 24상황 득점/타석 · 시즌 팀 몫(개인 24칸 합 ÷ 팀 24칸 합).
    R 을 주면 '도루/타석'(간 베이스 − 실패) 열과 '실제 진루/타석(도루 포함)' = 21부 타석당 진루와 같은 값을 냄. 24상황 값 · 팀 몫에는 도루를 안 넣음."""
    m = (L.season == str(season)).to_numpy()
    x = L[m].assign(진루24=C["진루"][m].sum(1), 득점24=C["득점"][m].sum(1))
    x["실제진루"] = np.where(x.셈 & ~x.실책, x["타격 진루"], 0); x["실제득점"] = np.where(x.셈 & ~x.실책, x["타격 득점"], 0)
    g = x.groupby("batter_code").agg(타자=("batter_name", "last"), 팀=("bat_team", "last"), 타석=("셈", "sum"), 타수=("타수", "sum"), 안타=("안타", "sum"), 실제진루=("실제진루", "sum"), 실제득점=("실제득점", "sum"),
                                     진루24=("진루24", "sum"), 득점24=("득점24", "sum"))
    tt = x.groupby("bat_team").agg(a=("진루24", "sum"), r=("득점24", "sum"))
    own = x.groupby(["batter_code", "bat_team"]).agg(a=("진루24", "sum"), r=("득점24", "sum")).reset_index()
    own["pa"] = own.bat_team.map(tt.a); own["pr"] = own.bat_team.map(tt.r)
    sb = _steal(R[R.season == str(season)] if R is not None and len(R) else R, ["code", "팀"])
    if len(sb):
        k = list(zip(own.batter_code.astype(str), own.bat_team))
        own["sb"] = [float(sb.get(x_, 0.0)) for x_ in k]
    else:
        own["sb"] = 0.0
    sh = own.groupby("batter_code").agg(a=("a", "sum"), pa=("pa", "sum"), r=("r", "sum"), pr=("pr", "sum"), sb=("sb", "sum"))
    g = g[g.타석 > 0]
    n = g.타석
    sbn = sh.sb.reindex(g.index).fillna(0.0)
    # 12-04 사용자 ㉧ — 끝내기 제외(끝내기 타석을 아예 뺀 값)를 '전체' 옆에
    xe = x[~_wo(x).to_numpy()]
    ge = xe.groupby("batter_code").agg(타석=("셈", "sum"), 타수=("타수", "sum"), 안타=("안타", "sum"), 실제진루=("실제진루", "sum"), 실제득점=("실제득점", "sum"), 진루24=("진루24", "sum"), 득점24=("득점24", "sum")).reindex(g.index).fillna(0)
    ne = ge.타석.where(ge.타석 > 0)
    t = pd.DataFrame({"타자": g.타자, "팀": g.팀, "타석(셈)": n.astype(int), "실제 진루/타석(도루 포함)": (g.실제진루 + sbn) / n, "도루/타석": sbn / n,
                      "타격 진루/타석": g.실제진루 / n, "24상황 진루/타석": g.진루24 / 24 / n,
                      "실제 타격 득점/타석": g.실제득점 / n, "24상황 득점/타석": g.득점24 / 24 / n,
                      "진루 팀 몫%": (sh.a / sh.pa).reindex(g.index) * 100, "득점 팀 몫%": (sh.r / sh.pr).reindex(g.index) * 100,
                      "타수": g.타수.astype(int), "안타": g.안타.astype(int),
                      "끝내기 타석": (n - ge.타석).astype(int),
                      "타수(끝내기 제외)": ge.타수.astype(int), "안타(끝내기 제외)": ge.안타.astype(int),
                      "타석(셈 · 끝내기 제외)": ge.타석.astype(int), "타격 진루/타석(끝내기 제외)": ge.실제진루 / ne, "24상황 진루/타석(끝내기 제외)": ge.진루24 / 24 / ne,
                      "실제 타격 득점/타석(끝내기 제외)": ge.실제득점 / ne, "24상황 득점/타석(끝내기 제외)": ge.득점24 / 24 / ne})
    return t[t["타석(셈)"] >= min_pa]


def split_half(L, C, season, min_pa=200, R=None):
    """믿을 만한가 — 홀 · 짝 경기로 나눠 타자마다 값을 따로 구했을 때 이어지는가(반쪽 상관). R 을 주면 '실제 진루/타석(도루 포함)' 줄도."""
    m = (L.season == str(season)).to_numpy()
    x = L[m].assign(a24=C["진루"][m].sum(1) / 24, r24=C["득점"][m].sum(1) / 24)
    x["a"] = np.where(x.셈 & ~x.실책, x["타격 진루"], 0); x["r"] = np.where(x.셈 & ~x.실책, x["타격 득점"], 0)
    x["h"] = x.groupby("batter_code").game_id.transform(lambda s: pd.factorize(s)[0] % 2)
    sb = _steal(R, ["game_id", "code"])
    if len(sb):                                                       # 그 경기 도루를 그 경기 첫 타석에 붙임(타석이 있는 경기만)
        first = ~x.duplicated(["game_id", "batter_code"])
        v = np.array([float(sb.get(k_, 0.0)) for k_ in zip(x.game_id, x.batter_code.astype(str))]) * first.to_numpy()
        x["asb"] = x.a + v
    else:
        x["asb"] = x.a
    g = x.groupby(["batter_code", "h"]).agg(n=("셈", "sum"), a=("a", "sum"), asb=("asb", "sum"), r=("r", "sum"), a24=("a24", "sum"), r24=("r24", "sum")).unstack("h")
    g = g[(g[("n", 0)] >= min_pa / 2) & (g[("n", 1)] >= min_pa / 2)]
    rows = []
    for lab, c in (("실제 진루/타석(도루 포함)", "asb"), ("타격 진루/타석", "a"), ("24상황 진루/타석", "a24"), ("실제 타격 득점/타석", "r"), ("24상황 득점/타석", "r24")):
        rows.append((lab, len(g), float(np.corrcoef(g[(c, 0)] / g[("n", 0)], g[(c, 1)] / g[("n", 1)])[0, 1]) if len(g) > 3 else np.nan))
    return pd.DataFrame(rows, columns=["지표", "타자 수", "반쪽 상관"])

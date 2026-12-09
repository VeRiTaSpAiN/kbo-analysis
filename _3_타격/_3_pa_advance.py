"""
타석당 진루 — 한 타석이 타자 자신과 앞 주자를 몇 베이스 보냈나 (+ 그 타자가 주자로서 간 베이스)
=================================================================================================
(`_5_offense_metrics` 13부)

    타석당 진루 = (타자 진루 + 주자 보냄 − 주자 아웃 + 주루 + 주루 아웃(−)) ÷ 타석

시험은 없습니다(사용자 결정: "리그 평균이 몇인지랑 각각의 선수를 비교하기만 하면 돼").

장부 — 타석마다(타자 몫)
    타자 진루     안타 1~4 · 볼넷(고의4구 포함) +1 · 야수선택 +1. 아웃 · 삼진 0.
    주자 보냄     그 타석의 타격으로 앞 주자가 간 베이스(도착 − 출발, 홈인 = 4). 밀어내기 볼넷도 포함(만루 볼넷 = 타자 1 + 주자 3 = +4).
                  희생플라이 · 진루타처럼 타자가 아웃되며 보낸 루도 포함 — 따로 `아웃되며 보낸 루` 열에도 보입니다.
                  '다른주자 수비하는 사이' 진루도 포함(같은 타석에 도루 실패 · 견제사가 없을 때만).
    주자 아웃     타자가 아웃되는 타구(병살타 · 땅볼 · 뜬공)나 야수선택에서 루상 주자가 잡힌 것 하나에 −1 — **타자 책임**. 베이스 가치 차이는 아직 안 둠.
                  안타 때 더 가다 잡힌 주자는 타자 책임이 아니라 **주자 책임**(아래 주루 아웃, 11-14 사용자 "주자 책임인지 타자 책임인지 구분").
    빼는 타석     몸에 맞는 공 · 타격방해 — 분자 · 분모 모두에서 뺌(타자 능력이 아님. 밀려 간 주자도 안 셈).
                  희생번트 시도 타석(주자 있고 2아웃 전에 번트를 댄 타석 — 번트로 끝났거나 번트 파울 · 헛스윙이 있는 타석) —
                  분자 · 분모 모두에서 빼고 `희생번트로 보낸 루` 열에만 보입니다.
    0 으로 두는 타석 실책 출루 · 낫아웃 — 분모에는 넣고(타자가 친 결과) 그 타석의 진루 · 아웃은 안 셈(실책이 낀 플레이).
    빼는 진루     실책 · 주루방해 · 폭투 · 포일 · 보크로 간 베이스와 그때의 아웃. 삼진 타석의 그냥 진루(타격이 아님).

장부 — 주자로서(주자 몫, 그 주자에게)
    주루          도루 · 이중도루 · 무관심도루 · 이중도루 실패시 진루 · 주자의 재치 = 간 베이스 수.
                  ⚠️ 무관심도루 · 이중도루 실패시 진루를 도루로 셉니다(사용자 원칙 — 분석은 결국 진루했으면 도루).
                  공식 기록과 조금 다릅니다.
    주루 아웃     도루 실패 · 견제사 · 안타 때 더 가다 잡힘(주루사) = **잡힐 때 서 있던 베이스만큼 −**(1루 −1 · 2루 −2 · 3루 −3, 11-14 사용자).
                  예: 2루타 치고 견제사 = +2 −2 = 0. A 가 1루타(+1), B 의 안타로 3루까지(B = 타자 1 + 주자 보냄 2 = +3) 간 뒤 A 가 3루에서 견제사
                  → A = +1 −3 = −2, B 는 +3 그대로(팀 합 = 루에 남은 B 의 1루 하나).
    병살 막은 도루 1루 → 2루 도루 뒤(그 주자가 2루에 있고 1루가 빈 채로) 2아웃 전에 내야 땅볼 아웃이 나오면 도루한 주자에게 +1
                  (11-14 사용자 — 도루를 안 했다면 병살타였을 타구. 2027 부터는 사용자가 직접 판단). `병살 막은 도루` 열에 횟수, 값은 주루에 더함.
    빼는 것       폭투 · 포일 · 보크 · 실책으로 간 베이스와 그때 잡힌 것(성공 · 아웃 모두), '도루실패 기록하며 진루'.
    대주자        대주자가 한 도루는 대주자의 기록. 그 시즌 타석이 없으면 분모를 1 로 두고 숫자만 보입니다.

리그 평균 = 모든 분자의 합 ÷ 실제 타석 수(분모 1 로 둔 대주자는 분모에 안 넣음).

상황 보정 진루(`adjusted`)
    주자가 없을 때 선 타석은 '보낼 주자' 가 없어 진루가 적게 나옵니다. 그래서 타석마다 그 타석이 시작된 상태(아웃 3 × 주자 8 = 24)의
    리그 평균 타격 진루를 빼고 더합니다.
        상황 보정 진루 = [Σ(그 타석 타격 진루 − 그 상태의 리그 평균) + (주루 − 리그 타석당 주루 × 타석)] ÷ 타석
    0 = 같은 상황에 선 리그 평균 타자. 상태별 평균은 그해 값을 3시즌 값 쪽으로 당긴 것(n/(n+K_STATE)) — 칸이 작아도 흔들리지 않게.
"""

import os
import re

import numpy as np
import pandas as pd

import _1_namecheck as _nc
import _3_kbo_offense as K

MOVE = re.compile(r"^\s*([123])루주자\s+(.+?)\s*:\s*(.+?)\s*$")
# 상태별 평균을 3시즌 값 쪽으로 당기는 세기(타석) — 10-12 시험: 날짜마다 (그해 전날까지) 를 (앞 시즌 + 그해 전날까지) 쪽으로 당겨
# 그날 타석(2025 · 2026, 101,177개)의 타격 진루를 맞혀 보니 6,542 가 가장 잘 맞힘(3,200 ~ 9,600 은 1 SE 안 — 상태별 진루는 해마다
# 거의 같음, 예전 미리 정한 200 은 2.9 SE 못함).
K_STATE = "공개본에서 뺌"
BATTER_OUT = {"OUT", "SO", "SF", "GIDP", "TP"}
HIT_EVT = {"1B", "2B", "3B", "HR"}
DROP_PA = {"HBP", "CI"}
ZERO_PA = {"ROE"}
OWN = {"1B": 1, "2B": 2, "3B": 3, "HR": 4, "BB": 1, "FC": 1}
BUNT_PITCH = ("번트파울", "번트헛스윙")
COLS = ["타석", "타자 진루", "주자 보냄", "주자 아웃", "주루", "주루 아웃", "합계", "타석당 진루",
        "아웃되며 보낸 루", "희생번트로 보낸 루", "희생번트 타석"]


def _parts(texts):
    out, seen = [], set()
    for t in texts:
        if not isinstance(t, str) or not t:
            continue
        for p in t.split("|"):
            p = p.strip()
            m = MOVE.match(p)
            if not m or p in seen:
                continue
            seen.add(p)
            out.append((int(m.group(1)), m.group(2).strip(), m.group(3)))
    return out


def _dest(text, start):
    if "아웃" in text:
        return 0
    if "홈인" in text:
        return 4
    m = re.search(r"([123])루까지", text)
    return int(m.group(1)) if m else start


def kind(text):
    """주자 문구 → 'SB'(주루 +) · 'CS'(주루 아웃 −1) · 'X'(뺌) · 'OTHER'(다른 주자 수비하는 사이) · 'BAT'(타격으로)."""
    if "기록하며" in text:
        return "X"
    if "이중도루 실패" in text:                        # 이중도루 실패시 진루 = 도루(분석 원칙, 10-12)
        return "SB"
    if "도루실패" in text or "견제사" in text:
        return "CS"
    if "도루로" in text or "재치로" in text:            # 도루 · 이중도루 · 무관심도루(=도루) · 주자의 재치
        return "SB"
    if any(k in text for k in ("폭투", "포일", "보크", "실책", "주루방해")):
        return "X"
    if "다른주자" in text:
        return "OTHER"
    return "BAT"


def ledger(d, verbose=True):
    """타석 장부(타자 몫)와 주자 장부(주자 몫)를 만듭니다. d = 투구 표(시즌 하나 이상)."""
    d = d.sort_values(["game_id", "pa_no", "pitch_no_in_pa"])
    pa = K.pa_table(d.copy(), verbose=False)
    pa["batter_code"] = _nc.code_str(pa["batter_code"]).values
    first = d.groupby(["game_id", "pa_no"], sort=False).head(1).set_index(["game_id", "pa_no"])
    st = first.reindex(pd.MultiIndex.from_frame(pa[["game_id", "pa_no"]]))
    pa["시작아웃"] = pd.to_numeric(st["outs"], errors="coerce").fillna(0).clip(upper=2).astype(int).values
    occ = [(pd.to_numeric(st[c], errors="coerce").fillna(0) != 0).values for c in ("on_1b", "on_2b", "on_3b")]
    pa["시작주자"] = occ[0] * 1 + occ[1] * 2 + occ[2] * 4
    # 번트 시도(번트로 끝남 · 번트 파울/헛스윙 공)
    bp = d[d["pitch_result"].isin(BUNT_PITCH)].groupby(["game_id", "pa_no"]).size()
    has_bp = pd.MultiIndex.from_frame(pa[["game_id", "pa_no"]]).isin(bp.index)
    bunt = has_bp | pa["pa_result"].fillna("").str.contains("번트", regex=False).values
    pa["희생번트시도"] = bunt & (pa["시작주자"] > 0).values & (pa["시작아웃"] < 2).values

    # 이름 → 코드(그 시즌 · 그 팀에서 이름이 하나뿐일 때)
    nm = pa.groupby(["season", "bat_team", "batter_name"])["batter_code"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "")
    nm = nm.to_dict()
    gm = pa.groupby(["game_id", "bat_team", "batter_name"])["batter_code"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "").to_dict()

    end_key = set(zip(pa["game_id"], pa["pa_no"]))
    P = pa.set_index(["game_id", "pa_no"])
    rows_pa = {}                     # (gid, pa_no) → [타자 진루, 주자 보냄, 주자 아웃, 아웃되며 보낸 루]
    run_rec = []                     # 주자 몫
    stole2 = {}                      # (game_id, inning, half, 팀) → {도루로 1루 → 2루에 가 있는 주자 이름}  (11-14 — 병살 막은 도루)
    INF_GB = re.compile(r": (?:.*?맞고 )?(투수|포수|1루수|2루수|3루수|유격수) 땅볼 아웃")
    txt = d[["runner_events_pre", "runner_moves_pre", "runner_events", "runner_moves"]]
    has = txt.notna().any(axis=1) | d["pa_result"].notna()
    for r in d[has].itertuples(index=False):
        parts = _parts([r.runner_events_pre, r.runner_moves_pre, r.runner_events, r.runner_moves])
        key = (r.game_id, r.pa_no)
        is_end = isinstance(r.pa_result, str) and r.pa_result != "" and key in end_key
        evt = P.at[key, "evt"] if is_end else None
        cs_here = any(kind(t) in ("CS",) or "이중도루 실패" in t for _, _, t in parts)
        if is_end:
            own = OWN.get(evt, 0)
            if evt == "SO" and bool(P.at[key, "d3k_reached"]):
                own = 0
            rec = rows_pa.setdefault(key, [own, 0, 0, 0])
        hk = (r.game_id, r.inning, r.half, r.bat_team)
        on2 = stole2.setdefault(hk, set())

        def _run(name, gain, out, sb=0, ind=0, dp=0):
            run_rec.append({"season": str(r.season), "game_id": r.game_id, "game_date": r.game_date, "팀": r.bat_team, "이름": name,
                            "code": gm.get((r.game_id, r.bat_team, name)) or nm.get((r.season, r.bat_team, name), ""),
                            "주루": gain, "주루 아웃": out, "도루": sb, "무관심": ind, "병살 막은 도루": dp})

        for s, name, t in parts:
            k = kind(t)
            dest = _dest(t, s)
            if k in ("SB", "CS"):
                gone = k == "CS" or dest == 0
                _run(name, (dest - s) if k == "SB" and dest > 0 else 0, -s if gone else 0,          # 11-14 — 잡힐 때 서 있던 베이스만큼
                     int(k == "SB" and "재치" not in t), int("무관심" in t))
                on2.discard(name)
                if k == "SB" and s == 1 and dest == 2 and "도루로" in t:
                    on2.add(name)
                continue
            if k != "OTHER":
                on2.discard(name)                          # 그 주자가 다른 일로 움직임 — '도루로 2루' 표시를 지움
            if not is_end or k == "X" or (k == "OTHER" and cs_here):
                continue
            if evt in DROP_PA or evt in ZERO_PA or (evt == "SO"):
                continue                                   # 몸에 맞는 공 · 타격방해 · 실책 출루 · 삼진(낫아웃 포함) 타석의 주자 이동은 안 셈
            if dest == 0 and evt in HIT_EVT:
                _run(name, 0, -s)                          # 11-14 — 안타 때 더 가다 잡힌 주자 = 주자 책임(타자 몫 아님)
            elif dest == 0:
                rec[2] -= 1
            else:
                gain = max(dest - s, 0)
                rec[1] += gain
                if evt in BATTER_OUT:
                    rec[3] += gain
        if is_end:
            # 11-14 병살 막은 도루 — 도루로 2루에 가 있는 주자가 있고(1루는 빔) 2아웃 전에 내야 땅볼 아웃(번트 아님)
            st1 = getattr(r, "on_1b", None)
            first_empty = not (st1 == st1 and st1 not in (None, 0, "0", "")) or any(k_ == "SB" and s_ == 1 for s_, _, t_ in parts for k_ in (kind(t_),))
            if (on2 and evt == "OUT" and int(P.at[key, "시작아웃"]) < 2 and first_empty and "번트" not in r.pa_result
                    and INF_GB.search(r.pa_result) and not bool(P.at[key, "희생번트시도"])):
                for name in sorted(on2):
                    _run(name, 1, 0, dp=1)
    led = pd.DataFrame([(g, p, *v) for (g, p), v in rows_pa.items()],
                       columns=["game_id", "pa_no", "타자 진루", "주자 보냄", "주자 아웃", "아웃되며 보낸 루"])
    pa = pa.merge(led, on=["game_id", "pa_no"], how="left")
    for c in ("타자 진루", "주자 보냄", "주자 아웃", "아웃되며 보낸 루"):
        pa[c] = pa[c].fillna(0).astype(int)
    pa["빼기"] = np.where(pa["evt"].isin(DROP_PA), "사구·타격방해", np.where(pa["희생번트시도"], "희생번트 시도", ""))
    pa["타격 진루"] = pa["타자 진루"] + pa["주자 보냄"] + pa["주자 아웃"]
    R = pd.DataFrame(run_rec)
    if verbose:
        n = len(pa)
        print(f"타석 {n:,} — 사구·타격방해 {int((pa['빼기'] == '사구·타격방해').sum()):,} · 희생번트 시도 {int((pa['빼기'] == '희생번트 시도').sum()):,} 뺌"
              f" / 주루 기록 {len(R):,} (무관심도루 {int(R['무관심'].sum()) if len(R) else 0} 포함 · 병살 막은 도루 {int(R['병살 막은 도루'].sum()) if len(R) else 0})")
    keep = ["season", "game_id", "game_date", "pa_no", "bat_team", "batter_code", "batter_name", "evt", "pa_result",
            "시작아웃", "시작주자", "희생번트시도", "빼기", "타자 진루", "주자 보냄", "주자 아웃", "아웃되며 보낸 루", "타격 진루"]
    pa = pa[keep].copy()
    pa["season"] = pa["season"].astype(str)
    return {"타석": pa, "주루": R}


def state_means(L_all, season, k=K_STATE):
    """24상태(시작 아웃 × 시작 주자)별 리그 평균 타격 진루 — 그해 값을 3시즌 값 쪽으로 n/(n+k) 로 당김."""
    a = L_all["타석"]
    a = a[a["빼기"] == ""]
    allm = a.groupby(["시작아웃", "시작주자"])["타격 진루"].mean()
    s = a[a["season"] == str(season)].groupby(["시작아웃", "시작주자"])["타격 진루"].agg(["mean", "size"])
    s = s.reindex(allm.index)
    n = s["size"].fillna(0)
    m = (n * s["mean"].fillna(0) + k * allm) / (n + k)
    out = pd.DataFrame({"그해 타석": n.astype(int), "그해 평균": s["mean"].round(3), "3시즌 평균": allm.round(3), "쓰는 값": m.round(4)})
    return out


def table(L, season="2026", states=None, d=None):
    """선수 한 명 = 한 줄. L = ledger(그 시즌) 결과. states = state_means(…) (상황 보정 진루에 씀)."""
    a = L["타석"]
    a = a[a["season"] == str(season)]
    R = L["주루"]
    R = R[R["season"] == str(season)] if len(R) else R
    use = a[a["빼기"] == ""].copy()
    sac = a[a["빼기"] == "희생번트 시도"]
    if states is not None:
        use = use.join(states["쓰는 값"].rename("기대"), on=["시작아웃", "시작주자"])
    key = ["bat_team", "batter_code"]
    g = use.groupby(key).agg(타자=("batter_name", "last"), 타석=("evt", "size"), **{
        "타자 진루": ("타자 진루", "sum"), "주자 보냄": ("주자 보냄", "sum"), "주자 아웃": ("주자 아웃", "sum"),
        "아웃되며 보낸 루": ("아웃되며 보낸 루", "sum")})
    if states is not None:
        g["기대 타격"] = use.groupby(key)["기대"].sum()
    s2 = sac.groupby(key).agg(**{"희생번트로 보낸 루": ("주자 보냄", "sum"), "희생번트 타석": ("evt", "size")})
    g = g.join(s2, how="outer")
    if len(R):
        R = R.copy()
        R["code"] = R["code"].where(R["code"] != "", "이름:" + R["이름"])
        rr = R.groupby(["팀", "code"]).agg(이름=("이름", "last"), 주루=("주루", "sum"), **{"주루 아웃": ("주루 아웃", "sum")},
                                           도루=("도루", "sum"), 무관심=("무관심", "sum"), **{"병살 막은 도루": ("병살 막은 도루", "sum")})
        rr.index.names = key
        g = g.join(rr, how="outer")
        g["타자"] = g["타자"].fillna(g["이름"])
        g = g.drop(columns="이름")
    g = g.reset_index().rename(columns={"bat_team": "팀", "batter_code": "code"})
    for c in ("타석", "타자 진루", "주자 보냄", "주자 아웃", "아웃되며 보낸 루", "희생번트로 보낸 루", "희생번트 타석", "주루", "주루 아웃", "도루", "무관심", "병살 막은 도루"):
        if c not in g:
            g[c] = 0
        g[c] = g[c].fillna(0).astype(int)
    g["합계"] = g["타자 진루"] + g["주자 보냄"] + g["주자 아웃"] + g["주루"] + g["주루 아웃"]
    g["분모"] = g["타석"].where(g["타석"] > 0, 1)
    g["타석당 진루"] = (g["합계"] / g["분모"]).round(3)
    real = int(g["타석"].sum())
    lg = {"타석": real, "합계": int(g["합계"].sum()), "타석당 진루": g["합계"].sum() / real,
          "타격만": (g["타자 진루"] + g["주자 보냄"] + g["주자 아웃"]).sum() / real,
          "주루만": (g["주루"] + g["주루 아웃"]).sum() / real}
    if states is not None:
        run_pa = lg["주루만"]
        bat = g["타자 진루"] + g["주자 보냄"] + g["주자 아웃"]
        adj = (bat - g["기대 타격"].fillna(0) + (g["주루"] + g["주루 아웃"]) - run_pa * g["타석"]) / g["타석"]
        g["상황 보정 진루"] = adj.where(g["타석"] > 0).round(3)
        g["기대 진루(타석당)"] = ((g["기대 타격"] / g["타석"]) + run_pa).where(g["타석"] > 0).round(3)
        g = g.drop(columns="기대 타격")
    # 타석 수로 셋으로 묶음(타석 있는 선수만, 경계는 타석 분포만 보고 정함)
    has = g["타석"] > 0
    g["타석 묶음"] = "타석 없음(대주자)"
    if has.sum() >= 3:
        q = g.loc[has, "타석"].rank(method="first")
        g.loc[has, "타석 묶음"] = pd.qcut(q, 3, labels=["적음", "중간", "많음"]).astype(str)
    if d is not None:
        lab = _nc.labels(d, "batter")
        g["타자"] = [lab.get(c, n) if not str(c).startswith("이름:") else n for c, n in zip(g["code"], g["타자"])]
    return g, lg


def group_ranks(g, col="타석당 진루"):
    """타석 묶음(적음 · 중간 · 많음) 안에서 순위. 표본이 다른 선수를 한 줄로 세우지 않습니다."""
    out = []
    for b in ["많음", "중간", "적음"]:
        q = g[g["타석 묶음"] == b].sort_values(col, ascending=False).copy()
        if not len(q):
            continue
        q.insert(0, "묶음 순위", range(1, len(q) + 1))
        out.append(q)
    return pd.concat(out, ignore_index=True) if out else g.iloc[0:0]


def player(g, name):
    q = g[g["타자"].astype(str).str.contains(name, regex=False)]
    return q if len(q) else None


def run_all(d, season="2026", team="LG", base_dir=".", verbose=True):
    L = ledger(d, verbose=verbose)
    states = state_means(L, season)
    g, lg = table(L, season, states, d=d)
    os.makedirs(base_dir, exist_ok=True)
    g.to_csv(os.path.join(base_dir, f"타석당진루_{season}.csv"), index=False, encoding="utf-8-sig")
    return {"장부": L, "상태": states, "선수": g, "리그": lg, "팀": g[g["팀"] == team] if team else None}

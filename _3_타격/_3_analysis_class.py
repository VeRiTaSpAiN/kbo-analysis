"""
분석 타석표 (2026-11-14 사용자) — 기록은 KBO 그대로 두고, '분석 칸' 만 따로 붙이는 표
====================================================================================================
왜: 기록(안타 · 실책 · 야수선택 · 주루사 …)은 KBO 공식 분류와 똑같이 둡니다. 하지만 분석 · 시뮬에서는 "실책이 없었다면",
    "1루로 던졌다면" 처럼 타구 자체로 보고 싶은 타석이 있습니다(실책 출루 = 땅볼 아웃, 직선타 귀루 실패 = 사실상 병살타 …).
    그 판단을 타석마다 · 주자 줄마다 '분석 묶음 · 분석 결과 · 병살 확률 · 출처' 칸으로 적어 둡니다. 기록 칸은 하나도 안 바뀝니다.

묶음(사용자가 11-13 ~ 11-14 에 정한 것)
  A 태그아웃   A1 안타 치고 타자가 더 가다 아웃 = 안타만 · A2 안타 때 주자 아웃 = 잡힌 주자는 그 앞 베이스까지
              A3 뜬공 = 그대로(진루타가 불가능한 타구) · 직선타 = 병살타 · 희생플라이 = 그대로(희생 가능, 진루 가능 여부는 모름)
              A4 땅볼 아웃 + 병살 확률 · A5 ① 포스아웃과 같음(병살 불가능) · ②~⑥ 수비의 선택(병살 확률은 판정표)
              A5 타자: ① 실책 뒤 = 실책 없었다면으로 · ② 런다운 = 선행 주자 아웃, 후행 주자는 다음 루 · ③ 오버런 = 타자 출루
              A6 병살타 · A7 실책 출루 = 땅볼 아웃 · A8 그대로
  B 포스 아닌 '포스아웃'  B2 외야 뜬공 = 주자의 실수 · 번트 뜬공 = 사실상 병살타 · 내야 뜬공 = 판정표 · B3 직선타 = 사실상 병살타
              B4 낫아웃 만루 = 삼진 · B5 ① 직선타 병살 · ② 수비방해 없앰(판정표) · ③ 판정표
  C 실책 출루 타석에서 '실책' 글 없이 진루  C-가 밀려서 한 베이스 = 땅볼 아웃 + 병살 확률 · C-나 · 다 · 라 = 판정표(주자 줄)
  D '땅볼로 출루'  D1 앞 주자 아웃 · 타자 출루(그대로) + 병살 확률 · D2 이어진 실책 · D3 실책 출루 · D4 야수선택(1루로 던졌다면 타자 아웃)
              D5 주자 쪽 실책 · D6 주루방해 — D2 ~ D6 은 판정표
  E 내야수 쪽 1루타  E1 맞고 외야로 = 외야 단타 · E1-2 맞고 다른 내야수 = 내야안타 · E2 = 판정표
  F 실책 걸린 타석  땅볼 실책 = 땅볼 아웃 + 병살 확률 · F-가 뜬공 실책 = 뜬공 아웃(내야수 실책은 진루 없음, 외야수는 진루 가능)
              F-나 직선타 · F-다 타구 글 없음(땅볼) · F-라 번트 실책 = 기습 번트 아웃 · F-마 병살 실책 · F-바 · 사 희생번트 = 제외
              F-아 희생플라이 · F-자 낫아웃 = 삼진 · F-차 타격방해 = 제외 · F-카 = 내야안타
  G 실책으로 진루  G-가 · 나 원히트 원에러 = 실책 전 자리 · G-다 견제 = 뺌 · G-라 도루는 성공, 실책 진루만 없앰 · G-마 그대로
  H 송구 사이 · 재치  H-가 · 나 그대로(커트 / 홈 송구) · H-다 땅볼 아웃 때 1루 송구 사이 = 없앰 · H-라 런다운 · H-마 판정표

판정표 = `판정표/` 폴더(공개하지 않음)의 엑셀 8개(A5 · B · C · D · D1 · E2 · F · H). 열쇠는 game_id · pa_no.
  노란 '판정' 칸을 채우면 그 값을, 비어 있으면 '자동 판정' 칸을 씁니다(출처 = 직접 판정 / 자동 판정).
  판정표가 필요한 묶음인데 표에 없는 타석(새 시즌)은 '판정필요' = True — `need()` 로 뽑아 새 판정표를 만듭니다.

병살 확률 = 판정표에 적힌 값. 표에 없으면 리그 '그 야수 앞 땅볼 × 타자 손' 의 병살 비율(실제 병살 기회 타석)에 타자 발 묶음 승산비를 곱함.
  짚을 점: 리그 비율과 발 묶음 승산비는 넘겨받은 타석 전체로 잽니다 — 지나간 타석을 설명하는 표라서 그렇게 두었고, 경기 전 예측에 쓸 때는
  그 날짜 전 타석만 넘겨야 미리 보는 일이 없습니다.

쓰는 법
    import _3_analysis_class as AC
    PAT, RT = AC.build(d, pa)        # d = 투구 단위 통합 표, pa = _3_kbo_offense.pa_table(d)
    AC.summary(PAT, RT)              # 묶음별 타석 · 줄 수
    AC.need(PAT, RT)                 # 판정표가 필요한데 없는 줄
"""

import glob
import os
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

TABLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "판정표")
INF = "(투수|포수|1루수|2루수|3루수|유격수)"
ALLF = "(투수|포수|1루수|2루수|3루수|유격수|좌익수|중견수|우익수)"
OFS = ("좌익수", "중견수", "우익수")
GRP = {"1B": "안타", "2B": "안타", "3B": "안타", "HR": "안타", "BB": "볼넷", "IBB": "볼넷", "HBP": "사구", "FC": "야수선택", "OUT": "아웃",
       "GIDP": "병살타", "SH": "희생번트", "SO": "삼진", "SF": "희생플라이", "ROE": "실책출루", "CI": "타격방해", "TP": "삼중살"}
RR = re.compile(r"^(?P<base>[1-3]루주자|타자주자)\s+(?P<name>.+?)\s*:\s*(?P<act>.+)$")
REN = {"카데나스": "카디네스", "스톤 개랫": "스톤", "노성호": "노건우", "김정빈": "김사윤", "채지선": "채원후", "최건": "최이준", "김윤수": "김무신",
       "최채흥": "최지명", "전창민": "전루건", "신용수": "신윤후", "장지수": "장유호"}
POOL = {g: ([g] if g % 2 else [g - 1, g, g + 1]) for g in range(1, 10)}


# ============================================================ 판정표 읽기 (엑셀 — 추가 설치 없이 읽음)
def _xlsx(path):
    """엑셀 파일 → {시트 이름: DataFrame(첫 줄 = 열 이름)}. 글 · 숫자 칸만."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    out = {}
    with zipfile.ZipFile(path) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                ss.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
        rel = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        for sh in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", ns):
            tgt = rel[sh.get(rid)]
            tgt = tgt.lstrip("/") if tgt.startswith("/") else "xl/" + tgt
            rows = []
            for row in ET.fromstring(z.read(tgt)).iter("{%s}row" % ns["m"]):
                cur = {}
                for c in row.findall("m:c", ns):
                    col = 0
                    for ch in re.match(r"[A-Z]+", c.get("r")).group(0):
                        col = col * 26 + ord(ch) - 64
                    t = c.get("t")
                    v = c.find("m:v", ns)
                    if t == "s" and v is not None:
                        val = ss[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter("{%s}t" % ns["m"]))
                    elif v is None or v.text is None:
                        val = None
                    elif t in ("str", "b", "e"):
                        val = v.text
                    else:
                        try:
                            val = float(v.text)
                        except ValueError:
                            val = v.text
                    if val is not None and val != "":
                        cur[col] = val
                rows.append(cur)
            if not rows or not rows[0]:
                continue
            head = rows[0]
            n = max(head)
            cols = [head.get(i, f"_{i}") for i in range(1, n + 1)]
            out[sh.get("name")] = pd.DataFrame([[r.get(i) for i in range(1, n + 1)] for r in rows[1:] if r], columns=cols)
    return out


_TAB = {}
_DIR = {}
DIRECT_DIR = os.path.join(TABLE_DIR, "직접수정")
DIRECT_OC = ("K", "GO", "FO", "FOi", "BB", "HBP", "1Bi", "1B", "2B", "3B", "HR")


def direct(folder=None):
    """직접 수정(11-14 사용자 — 경기를 보고 말로 알려 준 장면, 2027 부터 전 경기) → {(game_id, pa_no): dict}.
    `판정표/직접수정/*.xlsx` 의 '직접수정' 시트 줄마다: 결과코드(엔진 결과 — 비면 기록 그대로) · 끝주자('1·3루' · '2루' · '없음') · 타석득점 · 타석아웃.
      기록(KBO)은 그대로 두고 분석 칸만 바꿈. 뒤 주자 자리는 규칙 없이 사례마다 사용자가 정한 값.
      끝 상황 = 그 타석 시작 아웃 + 타석아웃(3 이상이면 이닝 끝) · 끝주자. 같은 타석이 여러 파일에 있으면 이름이 뒤인 파일.
      종류가 '뒤 타석' 으로 시작하는 줄 = 앞 타석을 고쳐 상황이 달라진 뒤의 타석을 사용자가 정한 것(예: 실책이 없었으면 땅볼 아웃으로 이닝 끝)
      — 고친 판을 이어 굴릴 때(`_4_base_runs`)만 쓰고, 시작 상황이 기록과 달라 전이표 재료에서는 뺌(뒤 = True).
    반환 dict: oc(없으면 None) · mask(1루 1 · 2루 2 · 3루 4 의 합) · runs · outs · 종류 · 분석결과(글) · 뒤."""
    folder = folder or DIRECT_DIR
    fs = sorted(f for f in glob.glob(os.path.join(folder, "*.xlsx")) if not os.path.basename(f).startswith("~$"))
    key = tuple((f, os.path.getmtime(f)) for f in fs)
    if _DIR.get("key") == key:
        return _DIR["val"]
    out = {}
    for f in fs:
        x = _xlsx(f).get("직접수정")
        if x is None or "game_id" not in x.columns:
            continue
        for r in x[x["game_id"].notna()].to_dict("records"):
            if r.get("끝주자") is None or r.get("타석아웃") is None:
                continue                                         # 끝 상황을 아직 못 받은 줄
            oc = r.get("결과코드")
            oc = str(oc).strip() if oc is not None and str(oc).strip() in DIRECT_OC else None
            mask = sum(1 << (int(c) - 1) for c in set(re.findall(r"[123]", str(r["끝주자"]))))
            res = " · ".join(str(r[c]) for c in ("분석 결과 (타자)", "분석 주자 · 끝 상황") if r.get(c) is not None)
            out[(str(r["game_id"]), float(r["pa_no"]))] = dict(oc=oc, mask=mask, runs=int(float(r.get("타석득점") or 0)), outs=int(float(r["타석아웃"])),
                                                              종류=str(r.get("종류") or ""), 분석결과=res, 뒤=str(r.get("종류") or "").startswith("뒤 타석"))
    _DIR.update(key=key, val=out)
    return out


def tables(folder=None):
    """판정표 폴더 → {(파일 머리, 시트): DataFrame}. '쓸판정' = 노란 '판정' 칸(있으면) 아니면 '자동 판정', '출처_' = 직접 판정 / 자동 판정.
    같은 머리의 파일이 여럿이면 이름이 가장 뒤인 것(날짜가 늦은 것)."""
    folder = folder or TABLE_DIR
    files = {}
    for head in ("A5_", "B_", "C_", "D_", "D1_", "E2_", "F_", "H_"):
        fs = sorted(f for f in glob.glob(os.path.join(folder, head + "*.xlsx")) if not os.path.basename(f).startswith("~$"))
        if fs:
            files[head.rstrip("_")] = fs[-1]
    key = tuple((f, os.path.getmtime(f)) for f in files.values())
    if _TAB.get("key") == key:
        return _TAB["val"]
    out = {}
    for head, f in files.items():
        for s, x in _xlsx(f).items():
            if "game_id" not in x.columns:
                continue
            x = x[x["game_id"].notna()].copy()
            x["pa_no"] = x["pa_no"].astype(float)
            j = x["판정"].notna() if "판정" in x.columns else pd.Series(False, index=x.index)
            auto = x["자동 판정"] if "자동 판정" in x.columns else pd.Series(None, index=x.index, dtype=object)
            x["쓸판정"] = np.where(j, x["판정"] if "판정" in x.columns else None, auto)
            x["출처_"] = np.where(j, "직접 판정", "자동 판정")
            out[(head, s)] = x
    _TAB.update(key=key, val=out)
    return out


def _pct(s, pat=r"병살 (?:완성 )?확률 (\d+)%"):
    m = re.search(pat, str(s))
    return int(m.group(1)) / 100 if m else None


# ============================================================ 주자 줄 표
def lines(d, pa):
    """투구 단위 표의 주자 글(runner_moves · runner_events)을 한 줄씩 → 주자 줄 표.
    열: game_id · 날짜 · 회 · pa_no · 공 · 아웃 · 타자 · 칸 · 출발 · 주자 · 글 · 타석결과 · 타석글 · 끝공줄 · 타자본인 · 종류 · 괄호 · 도착 · 결과묶음 · 타구"""
    last = pa.drop_duplicates(["game_id", "pa_no"]).set_index(["game_id", "pa_no"])
    lastp, evt, res = last["pitch_no_in_pa"].to_dict(), last["evt"].to_dict(), last["pa_result"].to_dict()
    ev = d[d["runner_moves"].notna() | d["runner_events"].notna()]
    rows = []
    for gid, date, inn, pn, pit, outs, bat, mv, evs in zip(ev["game_id"], ev["game_date"], ev["inning"], ev["pa_no"], ev["pitch_no_in_pa"],
                                                          ev["outs"], ev["batter_name"], ev["runner_moves"], ev["runner_events"]):
        k = (gid, pn)
        for col, cell in (("moves", mv), ("events", evs)):
            if isinstance(cell, str):
                for part in cell.split(" | "):
                    m = RR.match(part.strip())
                    if m:
                        rows.append((gid, date, inn, pn, pit, outs, bat, col, m.group("base"), m.group("name").strip(), m.group("act"),
                                     lastp.get(k), evt.get(k), res.get(k)))
    R = pd.DataFrame(rows, columns=["game_id", "날짜", "회", "pa_no", "공", "아웃", "타자", "칸", "출발", "주자", "글", "끝공", "타석결과", "타석글"])
    R = R.drop_duplicates(["game_id", "pa_no", "공", "출발", "주자", "글"]).reset_index(drop=True)
    R["끝공줄"] = (R["공"] == R["끝공"]) & R["타석결과"].notna()
    R["타자본인"] = R["주자"].eq(R["타자"]) & R["끝공줄"]

    def norm(a):
        a = re.sub(r"\(.*?\)", "", a).strip()
        return re.sub(ALLF + " 실책", "실책", a)
    R["종류"] = R["글"].map(norm)
    R["괄호"] = R["글"].str.extract(r"\((.*)\)")[0]

    def dest(a):
        if "홈인" in a:
            return "홈"
        m = re.search(r"([123])루까지", a)
        return m.group(1) + "루" if m else ("아웃" if "아웃" in a else "?")
    R["도착"] = R["종류"].map(dest)
    R["결과묶음"] = R["타석결과"].map(GRP).where(R["끝공줄"] | R["타석결과"].notna(), "타석 안 끝남").fillna("타석 안 끝남")
    s = R["타석글"].fillna("")
    R["타구"] = np.select([s.str.contains("번트"), s.str.contains("땅볼|병살타"), s.str.contains("라인드라이브"), s.str.contains("플라이")],
                         ["번트", "땅볼", "직선타", "뜬공"], "")
    R["주자2"] = R["주자"].replace(REN)
    R["ord"] = np.arange(len(R))
    return R


# ============================================================ 리그 병살 확률
def _code(s):
    return s.astype(str).str.replace(r"\.0$", "", regex=True)


def fielder(pa):
    """타구를 잡은 내야수(타석 글 맨 앞 — '맞고' 는 건너뜀). 타구 글 없는 실책('1루수 실책으로 출루')은 던진 야수."""
    t = pa["pa_result"].fillna("")
    f = t.str.extract(r": (?:.*?맞고 )?" + INF)[0]
    thr = t.str.extract(r"\(" + INF + "->")[0]
    nb = t.str.contains(r": (?:\S+ 맞고 )?\S+ 실책으로 출루") & thr.notna()
    return f.where(~nb, thr)


def dp_model(pa, G=None):
    """리그 병살 확률 → 함수 prob(야수, 타자 손, 타자 코드) = (확률, 근거 글). 표본 = 1루에 주자가 있고 0 · 1사인 내야 땅볼(번트 빼고)."""
    if G is None:
        import _3_speed_group as SG
        G = SG.load()
    G = {str(k): int(v) for k, v in G.items()}
    t = pa["pa_result"].fillna("")
    gb = t.str.contains("땅볼|병살타|야수선택으로 출루") & ~t.str.contains("번트") & pa["evt"].isin(["GIDP", "FC", "OUT", "ROE", "TP"])
    g = pa[gb & pa["base_state"].isin(["1루", "1·2루", "1·3루", "만루"]) & (pa["outs"] < 2)].copy()
    g["f"] = fielder(g)
    g = g[g["stance"].isin(["L", "R"]) & g["f"].notna()]
    g["ok"] = g["evt"].isin(["GIDP", "TP"]).astype(float)
    T1 = g.groupby(["f", "stance"])["ok"].mean().to_dict()
    g["L"] = g.groupby(["f", "stance"])["ok"].transform("mean")
    g["g"] = _code(g["batter_code"]).map(G)
    OR = {}
    for k, ks in POOL.items():
        s = g[g["g"].isin(ks)]
        n = len(s)
        if n < 30:
            OR[k] = 1.0
            continue
        O = min(max(s["ok"].sum(), 0.5), n - 0.5)
        E = min(max(s["L"].sum(), 0.5), n - 0.5)
        OR[k] = float((O / (n - O)) / (E / (n - E)))

    def prob(f, stance, code):
        b = T1.get((f, stance))
        if b is None:
            return None, None
        gg = G.get(str(code).replace(".0", ""))
        if gg is None:
            return float(b), "리그(야수 × 타자 손)"
        x = min(max(b, .01), .99)
        x = x / (1 - x) * OR[gg]
        return float(x / (1 + x)), f"리그(야수 × 타자 손) × 타자 발 묶음 {gg}"
    prob.T1, prob.OR = T1, OR
    return prob


# ============================================================ 분석 타석표
def build(d, pa, folder=None, G=None):
    """투구 단위 표 d + 타석표 pa → (타석 쪽 표 PAT, 주자 줄 쪽 표 RT).
    PAT: game_id · pa_no · 분석묶음 · 분석결과 · 병살확률 · 분석주자 · 출처 · 임시 · 판정필요  (분석이 기록과 같은 타석은 안 들어감)
    RT : game_id · pa_no · 공 · 출발 · 주자 · 글 · 묶음 · 분석 · 분석도착 · 출처 · 임시 · 판정필요"""
    TB = tables(folder)
    R = lines(d, pa)
    pa = pa.drop_duplicates(["game_id", "pa_no"]).copy()
    pa["pa_no"] = pa["pa_no"].astype(float)
    R["pa_no"] = R["pa_no"].astype(float)
    pa["f"] = fielder(pa)
    I = pa.set_index(["game_id", "pa_no"])
    res_of, f_of, st_of, bc_of, outs_of, base_of = (I[c].to_dict() for c in ("pa_result", "f", "stance", "batter_code", "outs", "base_state"))
    cnt_of = dict(zip(I.index, zip(I["balls"], I["strikes"]))) if "balls" in I.columns else {}
    prob = dp_model(pa, G)

    def league(k):
        return prob(f_of.get(k), st_of.get(k), bc_of.get(k))

    def T(head, sheet):
        x = TB.get((head, sheet))
        return x if x is not None else pd.DataFrame(columns=["game_id", "pa_no", "쓸판정", "출처_"])

    def recs(head, sheet):
        return {(r["game_id"], r["pa_no"]): r for r in T(head, sheet).to_dict("records")}

    PA, RUN = {}, []

    def put(k, grp, res=None, dp=None, run=None, src="규칙", tmp=False, over=True, need=False):
        v = PA.setdefault(k, dict(묶음=[], 분석결과=None, 병살확률=np.nan, 분석주자=None, 출처=None, 임시=False, 판정필요=False))
        if grp not in v["묶음"]:
            v["묶음"].append(grp)
        if res is not None and (over or v["분석결과"] is None):
            v["분석결과"], v["출처"] = res, src
        if dp is not None and not pd.isna(dp) and (over or pd.isna(v["병살확률"])):
            v["병살확률"] = float(dp)
        if run is not None and (over or v["분석주자"] is None):
            v["분석주자"] = run
        v["임시"] |= bool(tmp)
        v["판정필요"] |= bool(need)

    def rl(r, grp, how, dest=None, src="규칙", tmp=False, need=False):
        RUN.append((r.game_id, r.pa_no, r.공, r.출발, r.주자, r.글, grp, how, dest, src, tmp, need))

    txt = R.groupby(["game_id", "pa_no"])["종류"].agg(" / ".join).to_dict()
    t = pa["pa_result"].fillna("")

    # ---------------------------------------------------------------- D '땅볼로 출루' · 야수선택
    d1 = recs("D1", next((s for (h, s) in TB if h == "D1"), ""))
    dsh = {}
    for s, g in (("D2 땅볼+이어진 실책", "D2"), ("D3 실책 출루", "D3"), ("D4 야수선택", "D4"), ("D5 땅볼+주자쪽 실책", "D5"), ("D6 주루방해", "D6")):
        for k, r in recs("D", s).items():
            dsh[k] = (g, r)
    DRES = {"D2": "땅볼, 앞 주자 아웃 + 병살 완성 확률(아니면 타자 1루). 이어진 실책 진루는 없앰", "D3": "땅볼, 병살 확률(아니면 앞 주자만 아웃). 실책 뒤 일은 안 봄",
            "D4": "땅볼 아웃 (야수선택 = 1루로 던졌다면 타자 아웃)", "D5": "땅볼, 앞 주자 아웃 · 타자 출루 (실책 없었다면 — D1과 같음)",
            "D6": "땅볼, 3루주자 아웃 · 타자 출루 (주루방해 없앰)"}
    fc = pa[pa["evt"].eq("FC")]
    Dk = set()
    for k, s in zip(zip(fc["game_id"], fc["pa_no"]), fc["pa_result"].fillna("")):
        Dk.add(k)
        if k in dsh:
            g, r = dsh[k]
            v = r["쓸판정"]
            put(k, g, DRES[g], _pct(v), v if g in ("D4", "D6") else None, src=r["출처_"], tmp=(g == "D6" and r["출처_"] != "직접 판정"))      # 11-14 사용자 확정 — 주루방해는 없었다고 봄('판정' 칸에 적은 줄은 임시 아님)
            continue
        x = txt.get(k, "")
        out, err = "아웃" in x, "실책" in x
        if "야수선택으로 출루" in s:
            put(k, "D4", DRES["D4"], src="판정 필요", need=True)
        elif out and not err:
            r = d1.get(k)
            if r is not None and isinstance(r.get("자동 판정"), str):
                put(k, "D1 외야수가 잡은 땅볼", "외야 단타 (주자의 실수로 지워진 안타)", src="자동 판정")
            elif r is not None and not pd.isna(r.get("쓸 병살 확률")):
                put(k, "D1", "땅볼, 앞 주자 아웃 · 타자 출루 (그대로)", r["쓸 병살 확률"], src="규칙 + 리그 확률 × " + str(r.get("출처")))
            else:
                v, src = league(k)
                if v is None and f_of.get(k) is None and re.search(": (?:.*?맞고 )?(좌익수|중견수|우익수)", s):
                    put(k, "D1 외야수가 잡은 땅볼", "외야 단타 (주자의 실수로 지워진 안타)")
                else:
                    put(k, "D1", "땅볼, 앞 주자 아웃 · 타자 출루 (그대로)", v, src="규칙" + (" + " + src if src else ""))
        elif out and err:
            v, src = league(k)
            put(k, "D2 또는 D3 (판정 필요)", DRES["D2"], v, src="판정 필요", need=True)
        elif err:
            v, src = league(k)
            put(k, "D3 또는 D5 (판정 필요)", DRES["D3"], v, src="판정 필요", need=True)
        else:
            put(k, "D6", DRES["D6"], src="판정 필요", need=True)

    # ---------------------------------------------------------------- A5 (땅볼로 출루 타석의 태그아웃) — 병살 확률을 판정표 것으로
    a5 = T("A5", "판정")
    a5k = set(zip(a5["game_id"], a5["pa_no"], a5["잡힌 주자"])) if "잡힌 주자" in a5.columns else set()
    for r in a5.to_dict("records"):
        k = (r["game_id"], r["pa_no"])
        v = r["쓸판정"]
        g = "A5 " + str(r.get("묶음"))[:1]
        if k in PA and PA[k]["묶음"][0] == "D1":
            if r["출처_"] == "직접 판정":
                put(k, g, None, {"병살 가능": 1.0, "병살 불가능": 0.0}.get(str(v).strip(), _pct(v)))
                PA[k]["출처"] = "직접 판정"
            else:
                put(k, g, None, _pct(v))
        else:
            put(k, g)

    # ---------------------------------------------------------------- F 실책 걸린 타석 (+ C-가)
    ftab = {}
    for s in ("F-나 직선타 실책", "F-다 타구 글 없음", "F-마 병살 실책", "F-바 희생번트+실책", "F-사 희생번트+야수선택", "F-라 번트 실책(주자 있음)"):
        for k, r in recs("F", s).items():
            ftab[k] = r
    cga = recs("C", "C-가 병살 가능 여부")
    e = pa[t.str.contains("실책|타격방해") | t.str.contains("희생번트 야수선택")]
    Fk = set(zip(e["game_id"], e["pa_no"]))
    for k, s, evt in zip(zip(e["game_id"], e["pa_no"]), e["pa_result"], e["evt"]):
        if k in Dk:
            put(k, "F(실책 글) — D 판정 따름")
            continue
        x = ftab.get(k)
        xs = (lambda dflt: (x["출처_"], False) if x is not None else ("판정 필요", True))
        first = re.search(r": (?:\S+ 맞고 )?(\S+?) ", s)
        first = first.group(1) if first else ""
        if evt == "SH":
            if "야수선택" in s:
                put(k, "F-사", "제외 (희생번트 — 1루로 던졌다면 타자 아웃)")
            else:
                put(k, "F-바", "제외 (희생번트 — 실책 없었다면 타자 아웃 + 주자 진루)")
        elif evt == "SF":
            put(k, "F-아", "희생플라이")
        elif evt == "SO":
            put(k, "F-자", "삼진 (낫아웃 없음 · 주자 움직임 없음)")
        elif evt == "CI":
            put(k, "F-차", "제외 (타격방해)")
        elif evt == "1B":
            put(k, "F-카", "내야안타")
        elif "병살 실책" in s:
            v, src = (_pct(x["쓸판정"]), x["출처_"]) if x is not None else (None, "판정 필요")
            put(k, "F-마", "땅볼, 앞 주자 아웃 + 병살 완성 확률(아니면 타자 1루)", v, src=src, need=x is None)
        elif "땅볼" in s:
            if k in cga:
                put(k, "C-가", "땅볼 아웃", _pct(cga[k]["쓸판정"]), src=cga[k]["출처_"])
            else:
                v, src = league(k)
                put(k, "F1 땅볼 실책 출루", "땅볼 아웃", v, src="규칙" + (" + " + src if src else ""))
        elif "플라이" in s:
            put(k, "F-가", "뜬공 아웃", run="외야수 실책 — 주자 진루 가능성 있음" if first in OFS else "내야수 · 포수 실책 — 주자 진루 없음")
        elif "라인드라이브" in s:
            put(k, "F-나", "직선타 아웃", run="주자 그대로", src=xs(0)[0], need=xs(0)[1])
        elif "번트" in s:
            if base_of.get(k) == "주자없음":
                put(k, "F-라 (주자 없음)", "번트 아웃 (기습 번트 — 분석에 넣음)")      # 11-14 확정 — '희생' 없이 '번트 실책' = 기록원이 기습으로 봄, 실책 = 없었으면 아웃
            else:
                v = str(x["쓸판정"]) if x is not None else "기습"
                put(k, "F-라 (주자 있음)", "번트 아웃 (기습 번트 — 분석에 넣음)" if "기습" in v else "제외 (희생 시도)", src=xs(0)[0], need=xs(0)[1])
        else:
            if x is not None:
                put(k, "F-다", "땅볼 아웃", _pct(x["쓸판정"]), src=x["출처_"])
            else:
                v, src = league(k)
                put(k, "F-다", "땅볼 아웃", v, src="규칙" + (" + " + src if src else ""))

    # ---------------------------------------------------------------- E 내야수 쪽 1루타
    e2 = recs("E2", "E2 내야수 쪽 1루타")
    h = pa[pa["evt"].eq("1B") & ~t.str.contains("내야안타|번트|실책") & t.str.contains(r": " + INF + " ")]
    for k, s in zip(zip(h["game_id"], h["pa_no"]), h["pa_result"]):
        if "맞고" in s:
            if re.search(r"맞고 " + INF, s):
                put(k, "E1-2", "내야안타 (주자는 한 루씩)")
            else:
                put(k, "E1", "외야 단타 (그대로)")
        elif k in e2:
            x = e2[k]
            put(k, "E2", str(x["쓸판정"]).replace(" (추정)", ""), src=x["출처_"])   # 11-14 사용자 — '○루수 왼쪽 · 오른쪽 1루타' 는 외야 단타가 맞음(추정 → 확정)
        else:
            put(k, "E2", "외야 단타", src="판정 필요", need=True)

    # ---------------------------------------------------------------- B 포스가 아닌 '포스아웃'
    bt = recs("B", "판정")
    oe = d[d["other_events"].notna()].groupby(["game_id", "pa_no"])["other_events"].agg(lambda s: " ".join(map(str, s))).to_dict() if "other_events" in d.columns else {}
    b = R[R["종류"].eq("포스아웃")]
    for r in b.itertuples():
        k = (r.game_id, r.pa_no)
        x = bt.get(k)
        g, bip = r.결과묶음, r.타구
        if (g == "아웃" and bip == "뜬공") or g == "희생플라이" or (g == "아웃" and bip == "번트" and "플라이" in str(r.타석글)):
            first = (re.match(ALLF, str(r.괄호)) or [None, None])[1]
            if "번트" in str(r.타석글):
                put(k, "B2 번트 뜬공", "사실상 병살타 (번트 — 엔진 확률에서는 빠짐)")
                rl(r, "B2 번트 뜬공", "타구 탓")
            elif x is not None:
                gg = "B2 내야 뜬공" if "내야" in str(x["묶음"]) else "B2 외야 뜬공 (풀카운트)"
                v = str(x["쓸판정"])
                put(k, gg, "뜬공 아웃", src=x["출처_"])
                rl(r, gg, "귀루 성공으로 봄 (주자 아웃 없앰)" if "귀루 성공" in v else ("주자의 실수 (주루사 그대로)" if x["출처_"] == "자동 판정" else v), src=x["출처_"])
            elif first in OFS:
                put(k, "B2 외야 뜬공", "뜬공 아웃")
                rl(r, "B2 외야 뜬공", "주자의 실수 (주루사 그대로)")
            else:
                put(k, "B2 내야 뜬공", "뜬공 아웃", src="판정 필요", need=True)
                rl(r, "B2 내야 뜬공", "판정 필요", src="판정 필요", need=True)
        elif g == "아웃" and bip == "직선타":
            put(k, "B3", "직선타 병살 (사실상 병살타)")
            rl(r, "B3", "타구 탓 — 주자 아웃을 타자의 병살로")
        elif g == "삼진":
            put(k, "B4", "삼진")
            rl(r, "B4", "낫아웃 없음 — 삼진으로 끝")
        elif g == "아웃":
            al = oe.get((r.game_id, r.pa_no), "") + " " + oe.get((r.game_id, r.pa_no + 1), "")
            if x is not None:
                gg = "B5 ②" if "②" in str(x["묶음"]) else "B5 ③"
                v = str(x["쓸판정"])
                t5 = gg == "B5 ③" and x["출처_"] != "직접 판정"       # 11-14 사용자 — 그 타구 뒤 아웃이 2개 올라간 것을 확인해 '판정' 칸에 적은 줄은 확정(임시 아님)
                put(k, gg, v, _pct(v), src=x["출처_"], tmp=t5)
                rl(r, gg, v, src=x["출처_"], tmp=t5)
            elif "직선타" in al:
                put(k, "B5 ① 직선타 형태", "직선타 병살")
                rl(r, "B5 ①", "직선타 병살")
            else:
                gg = "B5 ②" if re.search("수비방해|충돌 관련|3피트", al) else "B5 ③"
                put(k, gg, "판정 필요", src="판정 필요", need=True)
                rl(r, gg, "판정 필요", src="판정 필요", need=True)
    for k, x in bt.items():                                  # 판정표에만 있는 줄(A8 김인태 — 타자 수비방해)
        if k not in PA and "②" in str(x["묶음"]):
            put(k, "B5 ② (타자 수비방해)", str(x["쓸판정"]), src=x["출처_"])

    # ---------------------------------------------------------------- A 태그아웃 (주자 줄)
    a = R[R["종류"].eq("태그아웃")]
    Ak = set(zip(a["game_id"], a["pa_no"]))
    HIT = {"1B": "1루", "2B": "2루", "3B": "3루"}
    for r in a.itertuples():
        k = (r.game_id, r.pa_no)
        g, bip = r.결과묶음, r.타구
        if g == "안타":
            if r.타자본인:
                put(k, "A1", "안타 그대로 (더 가다 잡힌 아웃은 없앰)", over=False)
                rl(r, "A1", "안타만 — 타자는 그 안타 자리", HIT.get(r.타석결과))
            else:
                put(k, "A2", "안타 그대로", over=False)
                rl(r, "A2", "잡힌 주자는 그 앞 베이스까지 (아웃 없앰)")
        elif g == "아웃" and bip == "뜬공":
            put(k, "A3 뜬공", over=False)
            rl(r, "A3 뜬공", "그대로 — 진루타가 불가능한 타구 (뜬공 아웃 + 주자 아웃)")
        elif g == "아웃" and bip == "직선타":
            put(k, "A3 직선타", "직선타 병살 (사실상 병살타)")
            rl(r, "A3 직선타", "병살타로 (직선타 병살)")
        elif g == "희생플라이":
            put(k, "A3 희생플라이", over=False)
            rl(r, "A3 희생플라이", "그대로 — 희생 가능한 플라이, 진루 가능 플라이인지는 모름")
        elif g == "아웃":
            if k not in PA:
                v, src = league(k)
                put(k, "A4", "땅볼 아웃" if bip == "땅볼" else None, v if bip == "땅볼" else None, src="규칙" + (" + " + src if src else ""))
            else:
                put(k, "A4")
            rl(r, "A4", "주루사 그대로")
        elif g == "야수선택":
            if r.타자본인:
                s = txt.get(k, "")
                if "실책" in s:
                    rl(r, "A5 타자 ① 실책 뒤", "실책 없었다면으로 — 타석 판정(D 묶음) 따름, 이 아웃은 안 봄")
                elif "포스아웃" in s:
                    rl(r, "A5 타자 ③ 오버런", "타자는 출루한 것으로 (아웃 없앰)", "1루")
                else:
                    rl(r, "A5 타자 ② 런다운", "런다운: 선행 주자 아웃, 후행 주자(타자)는 다음 루로", "2루")
                put(k, "A5 타자")
            elif (r.game_id, r.pa_no, r.주자) in a5k:
                rl(r, "A5 ②~⑥", "수비의 선택 — 타석 판정(병살 확률) 따름")
            elif k in dsh:
                rl(r, "A5 (D2 ~ D6 타석 안)", "타석 판정(D 묶음) 따름")
            elif r.출발 == "1루주자" or k in d1:
                rl(r, "A5 ①", "포스아웃과 같음 (병살 불가능)")
                if k in PA and PA[k]["묶음"][0] == "D1":
                    put(k, "A5 ①", None, 0.0)
                    PA[k]["병살확률"] = 0.0
                    PA[k]["출처"] = "규칙 (포스아웃과 같음 · 병살 불가능)"
            else:
                rl(r, "A5 ②~⑥", "판정 필요", src="판정 필요", need=True)
                put(k, "A5 (판정 필요)", need=True)
        elif g == "병살타":
            put(k, "A6", "병살타 (그대로)", over=False)
            rl(r, "A6", "병살타의 한 아웃")
        elif g == "실책출루":
            put(k, "A7", over=False)
            rl(r, "A7", "실책 출루 타석 = 땅볼 아웃으로 — 이 아웃은 안 봄")
        else:
            put(k, "A8", over=False)
            rl(r, "A8", "주루사 그대로 (폭투 뒤 더 가다 = 한 루 성공 + 주루사 · 번트 타석은 제외)")

    # ---------------------------------------------------------------- C 실책 출루 타석에서 '실책' 글 없이 진루한 주자
    c = R[R["종류"].isin(["1루까지 진루", "2루까지 진루", "3루까지 진루", "홈인"]) & R["결과묶음"].eq("실책출루") & ~R["타자본인"]]
    Ck = set(zip(c["game_id"], c["pa_no"]))
    FB = {"타자주자": 0, "1루주자": 1, "2루주자": 2, "3루주자": 3}
    TBs = {"1루": 1, "2루": 2, "3루": 3, "홈": 4}
    first = R.assign(fb=R["출발"].map(FB)).groupby(["game_id", "pa_no", "주자"])["fb"].min().to_dict()
    ctab = {}
    for s, g in (("C-나 두 베이스 이상", "C-나"), ("C-다 득점", "C-다"), ("C-라 2루→3루", "C-라")):
        for r in T("C", s).to_dict("records"):
            ctab[(r["game_id"], r["pa_no"], r.get("주자"))] = (g, r)
    done = set()
    for (gid, pn, nm), q in c.groupby(["game_id", "pa_no", "주자"], sort=False):
        k = (gid, pn)
        f0 = first.get((gid, pn, nm))
        to = max(TBs.get(x, 0) for x in q["도착"])
        bs = str(base_of.get(k, ""))
        b1, b2 = ("1" in bs) or bs == "만루", ("2" in bs) or bs == "만루"
        forced = (f0 == 1) or (f0 == 2 and b1) or (f0 == 3 and b1 and b2)
        n = to - (f0 or 0)
        r0 = q.iloc[0]
        if forced and n == 1:
            put(k, "C-가", over=False)
            RUN.append((gid, pn, r0.공, r0.출발, nm, r0.글, "C-가", "밀려서 한 베이스 — 타석 판정(땅볼 아웃 + 병살 확률) 따름", None, "규칙", False, False))
            continue
        x = ctab.get((gid, pn, nm))
        gg = "C-나" if forced else ("C-다" if to == 4 else "C-라")
        if x is not None:
            put(k, x[0])
            RUN.append((gid, pn, r0.공, r0.출발, nm, r0.글, x[0], str(x[1]["쓸판정"]), None, x[1]["출처_"], False, False))
        else:
            put(k, gg, need=True)
            RUN.append((gid, pn, r0.공, r0.출발, nm, r0.글, gg, "판정 필요", None, "판정 필요", False, True))

    # ---------------------------------------------------------------- G 실책으로 진루
    prev = {}
    for _, q in R.groupby(["game_id", "pa_no", "주자2"], sort=False):
        lastd = None
        for o, dd in zip(q["ord"], q["도착"]):
            prev[o] = lastd
            if dd in TBs:
                lastd = dd
    stl = set(zip(*[R.loc[R["글"].str.contains("도루|폭투|포일|보크"), c] for c in ("game_id", "pa_no")]))
    seen = Dk | Fk | Ck
    g = R[R["종류"].str.contains("실책으로")]
    par = g.groupby(["game_id", "pa_no"])["괄호"].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None).to_dict()
    for r in g.itertuples():
        k = (r.game_id, r.pa_no)
        pv = prev.get(r.ord)
        stay = pv or (r.출발[:2] if r.출발 != "타자주자" else None)
        pp = str(r.괄호 if isinstance(r.괄호, str) else par.get(k))
        if k in seen:
            rl(r, "G (C · D · F 타석 안)", "실책 진루 없앰 — 타석 판정 따름")
        elif "견제" in pp:                                  # 괄호 없는 줄은 같은 타석의 괄호를 물려받음(견제 실책으로 같이 간 주자)
            put(k, "G-다", over=False)
            rl(r, "G-다", "견제 — 분석에서 뺌", stay)
        elif r.결과묶음 == "안타":
            if r.타자본인:
                put(k, "G-가", "안타 그대로 (원히트 원에러)", over=False)
                rl(r, "G-가", "실책 전 자리", pv or HIT.get(r.타석결과))
            else:
                put(k, "G-나", "안타 그대로 (원히트 원에러)", over=False)
                rl(r, "G-나", "실책 전 자리", stay)
        elif r.결과묶음 == "희생번트":
            put(k, "G (희생번트 타석)", over=False)
            rl(r, "G (희생번트 타석)", "제외 (번트 타석)")
        else:
            mid = r.결과묶음 in ("삼진", "볼넷", "사구", "타석 안 끝남")
            if not mid:
                mid = (pp.startswith(("포수 송구", "포수 견제", "투수 견제", "포수->")) and (k in stl or "견제" in pp)) or pp.startswith("포수 송구")
            if mid:
                put(k, "G-라", over=False)
                if "도루실패 기록하며" in r.글:
                    rl(r, "G-라", "귀루 — 원래 자리" if "1루까지" in r.글 else "도루 성공으로 (KBO는 도루자)", r.도착)
                else:
                    rl(r, "G-라", "도루는 성공 그대로, 실책으로 더 간 진루만 없앰", stay)
            else:
                put(k, "G-마", over=False)
                rl(r, "G-마", "일어난 그대로", r.도착)

    # ---------------------------------------------------------------- H 다른 주자 수비하는 사이 · 주자의 재치
    hm = {(r["game_id"], r["pa_no"], r.get("주자")): r for r in T("H", "H-마 주자의 재치").to_dict("records")}
    seenH = seen | Ak
    for r in R[R["종류"].str.contains("다른주자수비|재치")].itertuples():
        k = (r.game_id, r.pa_no)
        pv = prev.get(r.ord)
        stay = pv or (r.출발[:2] if r.출발 != "타자주자" else None)
        if "재치" in r.종류:
            if k in seenH:
                rl(r, "H (이미 본 타석 안) 재치", "타석 판정 따름")
            else:
                x = hm.get((r.game_id, r.pa_no, r.주자))
                put(k, "H-마", over=False, need=x is None)
                rl(r, "H-마", str(x["쓸판정"]) if x is not None else "판정 필요", src=x["출처_"] if x is not None else "판정 필요", need=x is None)
        elif k in seenH:
            rl(r, "H (이미 본 타석 안) 송구 사이", "타석 판정 따름")
        elif r.타자본인 and r.결과묶음 == "안타":
            put(k, "H-가", over=False)
            rl(r, "H-가", "그대로 (커트 / 홈 송구에 따라 갈리는 플레이)", r.도착)
        elif r.결과묶음 in ("안타", "희생플라이", "희생번트"):
            put(k, "H-나", over=False)
            rl(r, "H-나", "그대로 (커트 / 홈 송구에 따라 갈리는 플레이)", r.도착)
        elif r.결과묶음 == "아웃":
            put(k, "H-다", over=False)
            rl(r, "H-다", "야수들의 실수 — 이 진루 없앰", stay)
        else:
            put(k, "H-라", over=False)
            rl(r, "H-라", "낫아웃은 분석에 없음 · 런다운 때 후행 주자는 다음 루", r.도착)

    for k, v in direct().items():                               # 11-14 직접 수정 — 다른 묶음보다 먼저(사용자가 본 것)
        if k in res_of:
            PA.pop(k, None)
            put(k, "직접수정", v["분석결과"], src="직접 수정")
    PAT = pd.DataFrame([dict(game_id=k[0], pa_no=k[1], **{**v, "묶음": " · ".join(v["묶음"])}) for k, v in PA.items()])
    PAT = PAT.rename(columns={"묶음": "분석묶음"})
    PAT["첫묶음"] = PAT["분석묶음"].str.split(" · ").str[0]
    RT = pd.DataFrame(RUN, columns=["game_id", "pa_no", "공", "출발", "주자", "글", "묶음", "분석", "분석도착", "출처", "임시", "판정필요"])
    return PAT, RT


def attach(pa, PAT):
    """타석표에 분석 칸을 붙임(없는 타석은 분석결과 = '그대로')."""
    x = pa.copy()
    x["pa_no"] = x["pa_no"].astype(float)
    x = x.merge(PAT.drop(columns="첫묶음"), on=["game_id", "pa_no"], how="left")
    x["분석결과"] = x["분석결과"].fillna("그대로")
    for c in ("임시", "판정필요"):
        x[c] = x[c].fillna(False).astype(bool)
    return x


def summary(PAT, RT):
    """묶음별 요약 두 장 — (타석: 수 · 병살 확률 있는 수 · 평균 · 임시 · 판정 필요), (주자 줄: 수 · 임시 · 판정 필요)."""
    a = PAT.groupby("첫묶음").agg(타석=("pa_no", "size"), 병살확률_있음=("병살확률", lambda s: int(s.notna().sum())), 병살확률_평균=("병살확률", "mean"),
                                  임시=("임시", "sum"), 판정필요=("판정필요", "sum"))
    b = RT.groupby("묶음").agg(줄=("pa_no", "size"), 도착_있음=("분석도착", lambda s: int(s.notna().sum())), 임시=("임시", "sum"), 판정필요=("판정필요", "sum"))
    return a, b


def need(PAT, RT):
    """판정표가 필요한데 표에 없는 타석 · 주자 줄(새 시즌 타석) — 이것으로 새 판정표를 만듦."""
    return PAT[PAT["판정필요"]], RT[RT["판정필요"]]


# ============================================================ 엔진 타석 결과 칸에 분석 결과를 (11-14 사용자 — 2단계 ①)
def oc_override(d, pa, folder=None):
    """분석 결과가 엔진 판정(`_1_outcomes.outcome_of`)과 다른 타석 → {(game_id, pa_no): (엔진 결과, 묶음)}.
    엔진은 이미 실책 출루 = 타자 아웃 · 낫아웃 = 삼진 · 희생 시도 번트 · 타격방해 제외로 굴리고 있어서, 다른 것은 다섯 가지뿐:
      E1-2 내야수 맞고 다른 내야수가 잡은 1루타 → 1Bi(내야안타)      E2 판정이 내야안타인 타석 → 1Bi
      D1 외야수가 잡은 '땅볼로 출루'(주자의 실수로 지워진 안타) → 1B   B5 ① 직선타 형태(KBO 가 병살타로 안 적은 병살) → FOi
      F-라 주자 있는 번트 실책 출루 가운데 판정이 기습 번트 → GO(희생 시도라고 빼던 타석)
      직접 수정(`direct`)에 결과코드가 있는 타석 → 그 결과(11-14)
    판정표에 없는 타석(새 시즌)의 E2 · F-라 는 안 바꿈(판정 뒤에)."""
    TB = tables(folder)

    def recs(head, sheet):
        x = TB.get((head, sheet))
        return {} if x is None else {(r["game_id"], r["pa_no"]): r for r in x.to_dict("records")}
    e2, fra = recs("E2", "E2 내야수 쪽 1루타"), recs("F", "F-라 번트 실책(주자 있음)")
    dsh = set()
    for s in ("D2 땅볼+이어진 실책", "D3 실책 출루", "D4 야수선택", "D5 땅볼+주자쪽 실책", "D6 주루방해"):
        dsh |= set(recs("D", s))
    oe = d[d["other_events"].notna()].groupby(["game_id", "pa_no"])["other_events"].agg(lambda s: " ".join(map(str, s))).to_dict() if "other_events" in d.columns else {}
    out = {}
    mvs = (pa["runner_moves"].fillna("").astype(str) + " " + pa["runner_events"].fillna("").astype(str)) if "runner_moves" in pa.columns else pd.Series("", index=pa.index)
    for gid, pn, s, evt, mv in zip(pa["game_id"], pa["pa_no"], pa["pa_result"].fillna(""), pa["evt"], mvs):
        k = (gid, float(pn))
        if evt == "1B":
            if "내야안타" in s or "번트" in s or "실책" in s or not re.search(": " + INF + " ", s):
                continue
            if "맞고" in s:
                if re.search("맞고 " + INF, s):
                    out[k] = ("1Bi", "E1-2")
            elif k in e2 and str(e2[k]["쓸판정"]).startswith("내야안타"):
                out[k] = ("1Bi", "E2")
        elif evt == "FC":
            if k not in dsh and "실책" not in s and re.search(r": (?:.*?맞고 )?(좌익수|중견수|우익수) ", s) and not re.search(": (?:.*?맞고 )?" + INF, s):
                out[k] = ("1B", "D1 외야수가 잡은 땅볼")
        elif evt == "OUT":
            if "땅볼 아웃" in s and "번트" not in s and "포스아웃" in mv and "직선타" in (oe.get((gid, pn), "") + " " + oe.get((gid, pn + 1), "")):
                out[k] = ("FOi", "B5 ① 직선타 형태")
        elif evt == "ROE":
            if "번트" in s and k in fra and "기습" in str(fra[k]["쓸판정"]):
                out[k] = ("GO", "F-라 (주자 있음)")
    D = direct()                                                # 11-14 직접 수정 — 결과코드가 있는 줄
    if D:
        have = set(zip(pa["game_id"], pa["pa_no"].astype(float)))
        for k, v in D.items():
            if v["oc"] and k in have:
                out[k] = (v["oc"], "직접수정")
    return out


DP_GROUPS = ("D2", "D3", "F-마", "C-가", "F1 땅볼 실책 출루", "F-다")


def dp_override(d, pa, folder=None, G=None):
    """실책 때문에 병살이 안 된(또는 병살 여부를 알 수 없게 된) 땅볼 타석의 병살 값 → {(game_id, pa_no): 확률}  (11-14 사용자 — 2단계 ②).
      D2 앞 주자 아웃 뒤 이어진 실책 · F-마 병살 실책 = 병살 완성 확률 / D3 실책 출루(앞 주자 쪽 실책) · 땅볼 실책 출루(C-가 · F-다 포함) = 병살 확률.
    D1(앞 주자 아웃 · 타자 출루) · D5(기록원이 타자 세이프로 봄) · D4(1루로 던졌다면 타자만 아웃)는 실제 결과가 곧 답이라 안 바꿈.
    엔진은 이 값을 '그 타석이 병살이었나' 자리에 0 · 1 대신 씀(타자별 병살률 · 가능 타구 · 복기의 타구 성질)."""
    PAT, _ = build(d, pa, folder, G)
    x = PAT[PAT["첫묶음"].isin(DP_GROUPS) & PAT["병살확률"].notna()]
    return dict(zip(zip(x["game_id"], x["pa_no"]), x["병살확률"].astype(float)))


def end_override(d, pa, folder=None):
    """안타 뒤 실책 진루(G-가 · G-나) · 안타 때 더 가다 잡힌 아웃(A1 · A2) · 땅볼 아웃 때 1루 송구 사이 진루(H-다) · 야수선택(모두 삶) 뒤에 이어진 실책 진루(D4)를 뺀
    '분석 끝 상황'  (11-14 사용자 — 2단계 ③ · ④).
    반환 {(game_id, pa_no): (주자 칸(1루 1 · 2루 2 · 3루 4 의 합), 득점, 아웃 수, 다시 맞춰 봤나, 묶음, (실제 주자 칸, 실제 득점, 실제 아웃 수))}.
      실책으로 간 구간과 그 뒤 구간은 없앰(주자는 실책 전 자리) / 안타 타석의 태그아웃은 없앰(주자는 마지막으로 밟은 베이스 = 그 앞 베이스)
      / 땅볼 아웃 타석의 '다른주자수비하는 사이' 구간은 없앰. 뒤 주자가 앞 주자와 겹치면 뒤 주자를 한 베이스 뒤로.
    마지막 공의 주자 줄만 봄 — 타석 도중 도루 · 폭투가 있던 타석은 엔진이 원래 전이표에서 빼므로 여기서도 안 다룸.
    직접 수정(`direct`) 타석은 묶음 '직접수정' · 실제 칸 None — 사용자가 정한 끝 상황을 그대로(11-14)."""
    R = lines(d, pa)
    R = R[R["끝공줄"]]
    # B2 내야 뜬공 때 귀루를 못 해 잡힌 주자 가운데 판정이 '귀루 성공으로 봄' 인 타석(판정표 B) — 그 주자 아웃을 없앰(11-14 사용자: 직선타였다면 직선타로 적혔을 것 → 그냥 귀루 실패, 분석은 귀루 성공)
    bt = tables(folder).get(("B", "판정"))
    b2ok = set() if bt is None else {(g, float(n)) for g, n, m_, v in zip(bt["game_id"], bt["pa_no"], bt["묶음"], bt["쓸판정"]) if "내야" in str(m_) and "귀루 성공" in str(v)}
    p = pa.drop_duplicates(["game_id", "pa_no"])
    info = {(g, float(n)): (e, a, b, c, bn) for g, n, e, a, b, c, bn in zip(p["game_id"], p["pa_no"], p["evt"], p["on_1b"], p["on_2b"], p["on_3b"], p["batter_name"])}
    HITB = {"1B": 1, "2B": 2, "3B": 3, "HR": 4}
    FB = {"1루주자": 1, "2루주자": 2, "3루주자": 3, "타자주자": 0}
    DST = {"1루": 1, "2루": 2, "3루": 3, "홈": 4}
    hit = R["결과묶음"].eq("안타")
    fcs = R["타석글"].fillna("").str.contains("야수선택으로 출루") & ~R["타석글"].fillna("").str.contains("번트")      # D4 야수선택(모두 삶) 뒤에 이어진 실책
    tgt = (hit & (R["종류"].str.contains("실책으로") | R["종류"].eq("태그아웃"))) | (R["결과묶음"].eq("아웃") & R["타구"].eq("땅볼") & R["종류"].str.contains("다른주자수비")) \
        | (fcs & R["종류"].str.contains("실책으로")) | (R["결과묶음"].eq("야수선택") & R["타자본인"] & R["종류"].eq("태그아웃")) \
        | (R["종류"].eq("포스아웃") & pd.Series([k_ in b2ok for k_ in zip(R["game_id"], R["pa_no"].astype(float))], index=R.index))
    keys = set(zip(R.loc[tgt, "game_id"], R.loc[tgt, "pa_no"].astype(float)))
    out = {}
    R = R[[k in keys for k in zip(R["game_id"], R["pa_no"].astype(float))]]
    for (gid, pn), q in R.groupby(["game_id", "pa_no"], sort=False):
        k = (gid, float(pn))
        if k not in info:
            continue
        evt, o1, o2, o3, bname = info[k]
        on = lambda v: bool(v) and v == v
        legs = {}                                            # 주자 → [(출발, 종류, 도착)]
        for r in q.itertuples():
            who = ("B", r.주자) if (r.타자본인 or r.출발 == "타자주자") else ("R", r.주자)
            legs.setdefault(who, []).append((FB[r.출발], r.종류, r.도착))
        runners = []                                         # (시작 자리, 구간들)
        used = set()
        for who, L in legs.items():
            if who[0] == "B":
                continue
            st = min(x[0] for x in L)
            runners.append((st, L))
            used.add(st)
        for b, v in ((1, o1), (2, o2), (3, o3)):
            if on(v) and b not in used:
                runners.append((b, []))
        bl = [L for who, L in legs.items() if who[0] == "B"]
        hb = HITB.get(evt, 1 if evt == "FC" else 0)          # 야수선택 타석의 타자는 1루
        runners.append((-hb, bl[0] if bl else []))            # 타자: 시작 = 안타 자리(음수로 표시)
        grp = set()
        alltxt = " / ".join(q["종류"])
        # '땅볼로 출루' 한 타자가 더 가다 태그아웃(A5 타자): 실책이 끼면 안 다룸(D 묶음 판정) / 앞 주자 포스아웃 뒤 = 오버런, 타자는 1루(③) / 그 밖 = 런다운, 후행 주자(타자)는 다음 루(②)
        bat_tag = None if "실책" in alltxt else ("오버런" if "포스아웃" in alltxt else "런다운")

        def walk(st, L, cut):
            pos, outp = (abs(st) if st <= 0 else st), False
            if st == 0:
                pos = 0
            for frm, kind, dst in L:
                if cut and ("실책으로" in kind or "재치" in kind):
                    grp.add("D4 뒤 실책" if evt == "FC" else "G-가 · G-나")
                    break
                if cut and "다른주자수비" in kind and evt == "OUT":
                    grp.add("H-다")
                    break
                if dst == "아웃":
                    if cut and kind == "태그아웃" and evt in HITB:
                        grp.add("A1 · A2")
                        break
                    if cut and kind == "포스아웃" and evt == "OUT" and k in b2ok:
                        grp.add("B2 내야 뜬공 귀루")
                        break
                    if cut and kind == "태그아웃" and evt == "FC" and st <= 0 and bat_tag:
                        grp.add("A5 타자 ③ 오버런" if bat_tag == "오버런" else "A5 타자 ② 런다운")
                        pos = 1 if bat_tag == "오버런" else 2
                        break
                    outp = True
                    break
                if dst in DST:
                    pos = DST[dst]
            return pos, outp

        def state(cut):
            fin = sorted((walk(st, L, cut) + (abs(st) if st < 0 else st, st <= 0) for st, L in runners), key=lambda t: (-t[2], t[3]))
            mask = runs = outs = 0
            lead = 9
            for pos, outp, st0, isb in fin:                   # 앞 주자부터
                if outp:
                    outs += 1
                    continue
                if pos >= 4:
                    runs += 1
                    continue
                if pos == 0:
                    continue                                  # 타자가 아웃된 타석(땅볼 아웃)
                if pos >= lead:
                    pos = lead - 1
                if pos <= 0:
                    continue
                lead = pos
                mask |= 1 << (pos - 1)
            return mask, runs, outs
        a = state(False)
        n = state(True)
        if evt == "OUT":                                      # 타자 아웃 한 개
            a = (a[0], a[1], a[2] + 1)
            n = (n[0], n[1], n[2] + 1)
        if grp:
            out[k] = (n[0], n[1], n[2], True, " + ".join(sorted(grp)), a)
    D = direct()                                                # 11-14 직접 수정 — 사용자가 정한 끝 상황(다시 맞춰 보지 않고 그대로, 실제 칸 = None)
    if D:
        have = set(zip(pa["game_id"], pa["pa_no"].astype(float)))
        for k, v in D.items():
            if k in have:
                out[k] = (v["mask"], v["runs"], v["outs"], True, "직접수정 뒤" if v["뒤"] else "직접수정", None)
    return out


FC_NAMES = ("땅볼 출루(앞 주자 아웃)", "실책 출루", "야수선택")


def fc_names(pa, folder=None):
    """우리 코드가 FC 한 이름으로 묶은 타석('땅볼로 출루' · '야수선택으로 출루')의 KBO 이름 → {(game_id, pa_no): 이름}  (11-14 사용자 — 2단계 ⑤).
      야수선택 = 글이 '야수선택으로 출루'(앞 주자를 노려 던졌는데 모두 삶 — KBO 기록지 '야선')
      실책 출루 = 판정표 D3 시트의 타석(KBO 타자 칸 '실' — 앞 주자 쪽 실책으로 아무도 못 잡음)
      땅볼 출루(앞 주자 아웃) = 그 밖(KBO 타자 칸 '땅' — 앞 주자가 잡히고 타자만 삶. 주자 쪽 실책 D5 · 주루방해 D6 도 KBO 는 땅볼)
    판정표에 없는 새 시즌 타석은 글만으로는 실책 출루(D3)와 땅볼(D5)이 안 갈려 땅볼 쪽으로 둠 — `need()` 에 '판정 필요'로 나옴."""
    x = tables(folder).get(("D", "D3 실책 출루"))
    d3 = set() if x is None else set(zip(x["game_id"], x["pa_no"]))
    out = {}
    fc = pa[pa["evt"].eq("FC")]
    for gid, pn, s in zip(fc["game_id"], fc["pa_no"], fc["pa_result"].fillna("")):
        k = (gid, float(pn))
        out[k] = "야수선택" if "야수선택으로 출루" in s else ("실책 출루" if k in d3 else "땅볼 출루(앞 주자 아웃)")
    return out


ENGINE_SHEETS = (("B", "판정"), ("E2", "E2 내야수 쪽 1루타"), ("F", "F-라 번트 실책(주자 있음)"), ("F", "F-마 병살 실책"), ("F", "F-다 타구 글 없음"), ("C", "C-가 병살 가능 여부"),
                 ("D", "D2 땅볼+이어진 실책"), ("D", "D3 실책 출루"), ("D", "D4 야수선택"), ("D", "D5 땅볼+주자쪽 실책"), ("D", "D6 주루방해"))


def engine_stamp(folder=None):
    """엔진이 쓰는 판정 값만의 지문 — 3번 저장 열쇠(`_4_season_sim.code_hash`)에 넣음(11-14).
    엔진(`oc_override` · `dp_override`)이 보는 시트의 (game_id · pa_no · 쓸 판정)만 셈 — 엑셀을 열어 저장만 했거나(파일 바이트만 바뀜),
    엔진이 안 쓰는 판정표(A5 · B · C-나 · 다 · 라 · D1 · F-나 · 바 · 사 · H)를 고친 것으로는 다시 계산하지 않음.
    D4 · D5 · D6 은 값은 안 쓰지만 '어느 타석이 D2 ~ D6 인가'(D1 외야수 땅볼을 가르는 데 씀) 때문에 타석 목록만 넣음."""
    import hashlib
    TB = tables(folder)
    h = hashlib.md5()
    for key in ENGINE_SHEETS:
        x = TB.get(key)
        if x is None:
            h.update(("없음|" + "|".join(key)).encode())
            continue
        val = key[1][:2] not in ("D4", "D5", "D6")
        if key[0] == "B":                                    # B 는 '내야 뜬공 귀루 성공' 인 타석만 엔진이 씀(분석 끝 상황)
            x = x[x["묶음"].astype(str).str.contains("내야") & x["쓸판정"].astype(str).str.contains("귀루 성공")]
            val = False
        rows = sorted((str(g), float(n), (str(v) if val else "")) for g, n, v in zip(x["game_id"], x["pa_no"], x["쓸판정"]))
        h.update(("|".join(key) + repr(rows)).encode())
    D = direct()                                                # 11-14 직접 수정 — 줄이 있을 때만(없으면 지문 그대로)
    if D:
        h.update(("직접수정" + repr(sorted((k, v["oc"], v["mask"], v["runs"], v["outs"], v["뒤"]) for k, v in D.items()))).encode())
    return h.hexdigest()[:12]


def stamp(folder=None):
    """판정표 파일 전체의 지문(파일 바이트) — 엑셀로 저장만 해도 바뀜. 엔진 저장 열쇠에는 `engine_stamp` 를 쓸 것."""
    import hashlib
    folder = folder or TABLE_DIR
    h = hashlib.md5()
    for f in sorted(glob.glob(os.path.join(folder, "*.xlsx"))):
        if os.path.basename(f).startswith("~$"):
            continue
        h.update(os.path.basename(f).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:12]

"""
진행 중 포스트시즌 복기 · 채점 — 6번 0부 (2) (2026-10-16)
=====================================================
5번 12부(`_4_ps_sched.schedule_run`)와 같은 계산을 **경기마다 저장**하며 올해 포스트시즌에 돌립니다(새 경기만 계산).
  schedule_run — `_4_ps_sched.schedule_run` 을 그대로 옮기고 `only`(계산할 경기 id 집합)만 더한 것. 경기 순서 · 시드 · 시리즈 문맥은
                 전체를 돌릴 때와 같아 결과가 같음. (`_4_ps_sched.py` 를 고치면 5번 12부의 저장 결과가 모두 다시 계산되어 따로 둠)
  season_review — 경기마다 ① 예상 라인업 · ② 실제 라인업(둘 다 예측 운용 + 피로) · ③ 복기(실제 운용) + 그 경기 전 시리즈 승리 확률.
                  저장 열쇠 = 코드 · 설정 + 그 경기까지의 타석 수 + 그 시리즈 경기 결과(시리즈 실제 승자가 바뀌면 다시).
  base_runs     — 경기마다 엔진 기준 득점(`_4_base_runs.season_base_runs`).
통계적으로 짚을 점
  - 경기 수가 적어(라운드마다 1 ~ 7경기) 평균 치우침은 거의 판단 못 함 — 2024 · 25 결과(4회 이후 −0.62 ± 0.28, 2024 에 몰림)와 같은 방향인지만 봄.
  - 시리즈 승리 확률은 같은 시리즈 경기끼리 묶여 있어 독립 표본이 아님.
"""

import numpy as np
import pandas as pd

import _4_base_runs as BRB
import _4_season_ind as IND
import _4_season_run as RS
import _4_season_sim as SS
from _4_ps_sched import (HOME, WINS, home_pattern, _fill, appearances, crps, is_ps, make_sim, pen_for, play, predicted_lineup, rotation,
                         round_of, series_prob)


def schedule_run(SEA, PA_reg, OPS, E_of, weights, fat, sp_rates, pull_c, n=5000, n_future=1000, log=print, seed=0, crisis=None, only=None,
                 lu_rule=None, LU=None, rules=None, series=True):
    """그 시즌 포스트시즌을 일정대로 — 경기마다 ① 예상 라인업 · ② 실제 라인업(둘 다 예측 운용 + 피로) · ③ 복기(실제 운용) +
    그 경기 전 시리즈 승리 확률. 반환 팀-경기 · 단계 행 표.
    series = False(11-17 사용자 — 포스트시즌은 예상 라인업 · 경기 전 예상 · 경기 후 복기만) — 시리즈 승리 확률(남은 경기 굴림)을 안 함(열은 빈 값).
    rules = `_4_ps_new.NewRules`(11-17 새 엔진)면 ③ 복기도 새 엔진 시뮬(공 하나씩 · 실제 운용)."""
    app = pd.concat([appearances(SEA.pa)])
    rows = []
    G = SEA.games[SEA.games.game_id.map(is_ps)].copy()          # 5위 결정전은 포스트시즌이 아님 — 예측 · 채점 안 함
    G["라운드"] = G.game_id.map(round_of)
    for i, row in enumerate(G.itertuples(index=False)):
        gid, date, rd = row.game_id, row.game_date, row.라운드
        if only is not None and gid not in only:              # 이 판에서 더한 것 — 고른 경기만(시드 · 시리즈 문맥은 전체와 같음)
            continue
        S = SEA.state(date)
        RR = RS.runner_rates(OPS, weights, upto=str(date).replace("-", ""), cur_season=SEA.season,
                             k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
        X = IND.extras(PA_reg, OPS, SEA, S, weights, date)
        ent = E_of(gid)
        sp_pool = set(app[(app.role == "선발") & (app.season == SEA.season)].groupby("p").size().loc[lambda s: s >= 5].index)
        lu_act = {t: SS.actual_side(SEA.pa, gid, t) for t in (row.home_team, row.away_team)}
        sp = {t: lu_act[t][1] for t in lu_act}
        pens, av = {}, {}
        for t in lu_act:
            pens[t], a_ = pen_for(SEA, S, t, sp[t], ent.get(t, {}), sp_pool, app, date, fat, sp_rates)
            av.update(a_)
        pred = {t: predicted_lineup(SEA, S, t, gid, ent.get(t, {}), lu_rule, LU) for t in lu_act}   # 10-27 A-4 — 첫 경기는 예측과 같은 규칙
        act = {t: _fill(S, list(lu_act[t][0]), ent.get(t, {}).get("타자", [])) for t in lu_act}
        H, A = row.home_team, row.away_team
        res = {}
        res["① 예상 라인업"] = play(SEA, S, RR, X, H, A, pred[H][0], pred[A][0], sp[H], sp[A], pens[H], pens[A], av, pull_c,
                                 row.stadium, n, seed + i, crisis, rules=rules)
        if all(list(pred[t][0]) == list(act[t]) for t in (H, A)):   # 11-26 시간 줄이기 — 예상 라인업 = 실제 라인업이면 ② 는 ① 과 입력 · seed 가 모두 같아 결과도 같음 → 다시 굴리지 않음
            res["② 실제 라인업"] = dict(res["① 예상 라인업"])
        else:
            res["② 실제 라인업"] = play(SEA, S, RR, X, H, A, act[H], act[A], sp[H], sp[A], pens[H], pens[A], av, pull_c,
                                     row.stadium, n, seed + i, crisis, rules=rules)
        a2, _ = SS.postgame_side(SEA, S, gid, A); h2, _ = SS.postgame_side(SEA, S, gid, H)
        _rg3 = rules.game({H: list(pens[H]), A: list(pens[A])}, av) if getattr(rules, "NEW", False) else None   # 11-17 새 엔진 — 복기도 같은 시뮬(실제 운용)
        res["③ 복기"] = RS.run_game(make_sim(SEA, S, seed + i, RR, X, row.stadium, {}, pull_c, crisis, rules=_rg3), a2, h2, "actual", n)
        # 시리즈 — 그 경기 전 상태
        ser = G[G.라운드 == rd]
        k = list(ser.game_id).index(gid)
        hi = ser.home_team.iloc[0]; lo_ = ser.away_team.iloc[0]
        done = ser.iloc[:k]
        wins = {hi: 0, lo_: 0}
        for d in done.itertuples(index=False):
            if d.final_home_score != d.final_away_score:
                w = d.home_team if d.final_home_score > d.final_away_score else d.away_team
                wins[w] = wins.get(w, 0) + 1
        need_hi, need_lo = WINS.get(rd, (1, 1))
        need_hi -= wins[hi]; need_lo -= wins[lo_]
        pat = home_pattern(rd, SEA.season)           # 10-27 A-1 — 한국시리즈 2024년까지 2-2-3
        used = {t: rotation(SEA, t, date, app) for t in (hi, lo_)}
        probs = []
        for j in range(need_hi + need_lo - 1 if series else 0):
            gno = k + j
            home_t = hi if (pat[gno] if gno < len(pat) else "H") == "H" else lo_
            away_t = lo_ if home_t == hi else hi
            if j == 0:
                r = res["① 예상 라인업"]
            else:
                def nxt(t):
                    u, rot = used[t]
                    seq = [p for p in rot if p in S["V"]["pit"]] or [sp[t]]
                    last = sp[t]
                    pos = seq.index(last) + 1 if last in seq else 0
                    return seq[(pos + j - 1) % len(seq)]
                sph, spa = nxt(home_t), nxt(away_t)
                r = play(SEA, S, RR, X, home_t, away_t, pred[home_t][0], pred[away_t][0], sph, spa,
                         [p for p in pens[home_t] if p != sph], [p for p in pens[away_t] if p != spa], av, pull_c,
                         row.stadium if home_t == H else None, n_future, seed + 1000 + i * 10 + j, crisis, rules=rules)
            hw = float((r["home"] > r["away"]).mean()); tie = float((r["home"] == r["away"]).mean())
            p_hi = hw if home_t == hi else 1 - hw - tie
            probs.append((p_hi, tie))
        p_series = series_prob(probs, need_hi, need_lo, tie_to_a=(rd == "와일드카드")) if series and need_hi > 0 and need_lo > 0 else np.nan
        # 실제 시리즈 승자 — 먼저 필요한 승수에 닿은 팀(와일드카드는 무승부면 4위)
        need0 = dict(zip((hi, lo_), WINS.get(rd, (1, 1))))
        cnt = {hi: 0, lo_: 0}; winner = None
        for d in ser.itertuples(index=False):
            if d.final_home_score == d.final_away_score:
                if rd == "와일드카드":
                    winner = hi; break
                continue
            w = d.home_team if d.final_home_score > d.final_away_score else d.away_team
            cnt[w] += 1
            if cnt[w] >= need0[w]:
                winner = w; break
        for stage, r in res.items():
            for tm, opp, side, mine, theirs, a_my, a_op in ((H, A, "홈", r["home"], r["away"], row.final_home_score, row.final_away_score),
                                                           (A, H, "원정", r["away"], r["home"], row.final_away_score, row.final_home_score)):
                w_, l_ = int((mine > theirs).sum()), int((mine < theirs).sum())
                d = np.bincount(mine.astype(int))
                y = int(a_my)
                pr = (d[y] if y < len(d) else 0) / max(d.sum(), 1)
                rows.append({"시즌": SEA.season, "game_id": gid, "날짜": date, "라운드": rd, "차전": k + 1, "팀": tm, "상대": opp,
                             "홈원정": side, "단계": stage, "투수운용": "실제 운용" if stage == "③ 복기" else "예측 운용",
                             "예상득점": round(float(mine.mean()), 3), "예상실점": round(float(theirs.mean()), 3),
                             "중앙값득점": float(np.median(mine)), "승률": round(w_ / max(w_ + l_, 1), 4),
                             "실제득점": y, "실제실점": int(a_op), "로그점수": float(np.log(max(pr, 1e-3))),
                             "CRPS": crps(mine, y),
                             "라인업 출처": pred[tm][1] if stage == "① 예상 라인업" else "",
                             "시리즈 승리확률(경기 전)": (p_series if tm == hi else 1 - p_series) if stage == "① 예상 라인업" else np.nan,
                             "시리즈 실제 승자": winner, "분포": "|".join(str(int(v)) for v in d), "n_sims": int(n)})
        if log:
            log(f"  {SEA.season} {rd} {k + 1}차전 {A}@{H}" + (f" · 시리즈 {hi} 승리확률 {p_series:.3f}" if series else ""))
    return pd.DataFrame(rows)


def season_review(SEA, PA_reg, OPS, E_of, weights, fat, sp_rates, pull_c, crisis, n, n_future, folder, key, log=print, lu_rule=None, LU=None,
                  fp_g=None, rules=None, only=None, series=True):
    """올해 포스트시즌(5위 결정전 제외) 경기마다 저장하며 `schedule_run` — 팀-경기 · 단계 행 표.
    series = False(11-17) — 시리즈 승리 확률 없음(열쇠에 그 경기 시리즈 결과도 안 넣음 — 뒤 경기가 들어와도 앞 경기는 그대로).
    fp_g = {game_id: 경기 자료 지문}(10-28 — `_4_ver.ps_fp`, 그 경기까지의 포스트시즌 기록이 정정되면 다시 계산). None 이면 열쇠가 예전과 같음."""
    G = SEA.games[SEA.games.game_id.map(is_ps)].copy()
    G["라운드"] = G.game_id.map(round_of)
    out = []
    for row in G.itertuples(index=False):
        if only is not None and row.game_id not in only:              # (11-04 — 고른 경기만, 6번 복기 = 방금 끝난 경기. None 이면 예전과 같음 · 열쇠 · 시드 그대로)
            continue
        ser = G[G.라운드 == row.라운드]
        fp = (int((SEA.pa.game_date <= row.game_date).sum()),
              tuple((g.game_id, int(g.final_home_score), int(g.final_away_score)) for g in ser.itertuples(index=False)))
        if not series:                                                    # 11-17 — 시리즈 확률이 없으면 그 경기 전까지만
            fp = (fp[0], "시리즈 없음")
        k = SS.key(key, row.game_id, n, n_future if series else 0, fp, lu_rule)          # 10-27 — 첫 경기 라인업 규칙도 열쇠에
        if fp_g is not None:
            k = SS.key(k, fp_g.get(row.game_id))
        if rules is not None:                                             # 11-04 — 포스트시즌 운용 규칙(`_4_ps_pull.Rules`)
            k = SS.key(k, rules.key())
        o, hit = SS.cached(folder, f"일정대로_{row.game_id}", k,
                           lambda gid=row.game_id: schedule_run(SEA, PA_reg, OPS, E_of, weights, fat, sp_rates, pull_c, n, n_future,
                                                                log=None, crisis=crisis, only={gid}, lu_rule=lu_rule, LU=LU, rules=rules,
                                                                series=series))
        if log and not hit:
            log(f"  {row.라운드} {row.game_id} 계산")
        out.append(o)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def base_runs(SEA, raw, weights, PA_reg, OPS, folder, key, log=print, fp_g=None, only=None):
    """올해 포스트시즌 경기마다 엔진 기준 득점(팀 한 줄) — 그 경기 날짜 기준 주루 · 개인 값. fp_g = `season_review` 와 같음(10-28)."""
    G = SEA.games[SEA.games.game_id.map(is_ps)]
    RR_of = lambda d: RS.runner_rates(OPS, weights, upto=str(d).replace("-", ""), cur_season=SEA.season,
                                      k=IND.runner_k(RS.B.RUN_K), items=RS.ITEMS + IND.RUN_ITEMS)
    X_of = lambda d, S: IND.extras(PA_reg, OPS, SEA, S, weights, d)
    out = []
    for g in G.itertuples(index=False):
        if only is not None and g.game_id not in only:                # (11-04 — 고른 경기만, 6번 복기 = 방금 끝난 경기. None 이면 예전과 같음 · 열쇠 · 시드 그대로)
            continue
        k = SS.key(key, g.game_id, int((SEA.pa.game_id == g.game_id).sum()))
        if fp_g is not None:
            k = SS.key(k, fp_g.get(g.game_id))
        o, hit = SS.cached(folder, f"엔진기준득점_{g.game_id}", k,
                           lambda gid=g.game_id: BRB.season_base_runs(SEA, raw[raw.game_id == gid], G[G.game_id == gid], RR_of, X_of))
        out.append(o)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

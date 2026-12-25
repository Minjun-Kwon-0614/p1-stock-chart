"""실험 (r21): 고른 기법들의 '의견'을 섞어 매수·매도 조건을 만들고, 한 종목 전체 기간에서 가장 좋은 조합을 찾는다.

방식
- 각 기법을 그 기법 설정 그대로 돌려서, 날마다 '보유 중(= 매수 의견)'인지 '보유 안 함(= 매도 의견)'인지 구한다
  (기법의 매수·매도 신호는 하루짜리 사건이라 여러 기법이 같은 날 겹치는 일이 드물어서, 의견 상태로 섞는다)
- 매수 조건: 고른 기법 중 일부(예: A·C·E)에서 k개 이상이 매수 의견이면 매수
- 매도 조건: 고른 기법 중 일부(예: D·E·I)에서 k개 이상이 매도 의견이면 매도
  k = 1 → 하나라도, k = 개수 → 모두
- 매수 조건 × 매도 조건 모든 쌍을 한꺼번에 계산 (다음 날 시가 체결, 수수료·세금·슬리피지 포함)
- 1등 조합은 시뮬레이션과 같은 엔진(backtest.run)으로 다시 계산해서 자세한 결과·차트를 보여준다
"""
from __future__ import annotations

import itertools
import string

import numpy as np
import pandas as pd

import backtest as bt

LETTERS = string.ascii_uppercase
MDD_POOL = 300                     # 최대낙폭 순위는 수익률 상위 몇 개 안에서 고를지
DEFAULT_COSTS = {"fee": 0.015, "tax": 0.20, "slip": 0.05}


def rules(n: int, max_size: int) -> list[tuple[tuple[int, ...], int]]:
    """(기법 번호 묶음, k개 이상) 목록"""
    out = []
    for s in range(1, min(max_size, n) + 1):
        for grp in itertools.combinations(range(n), s):
            for k in range(1, s + 1):
                out.append((grp, k))
    return out


def count_candidates(n: int, max_size: int) -> int:
    return len(rules(n, max_size)) ** 2 if n else 0


def rule_label(grp, k, side: str) -> str:
    names = "·".join(LETTERS[g] for g in grp)
    if len(grp) == 1:
        return names
    if k == len(grp):
        return f"{names} 모두"
    if k == 1:
        return f"{names} 중 하나라도"
    return f"{names} 중 {k}개 이상"


def random_win(O: np.ndarray, hold: int, costs: dict) -> float | None:
    """아무 날이나 시가에 사서 hold 거래일 뒤 시가에 팔았을 때 이긴 비율 (비용 포함)."""
    hold = max(int(round(hold or 1)), 1)
    if len(O) <= hold + 1:
        return None
    buy = O[:-hold] * (1 + costs["slip"] / 100) * (1 + costs["fee"] / 100)
    sell = O[hold:] * (1 - costs["slip"] / 100) * (1 - (costs["fee"] + costs["tax"]) / 100)
    return float(np.mean(sell > buy))


def signal_strategy(df: pd.DataFrame, buy: pd.Series, sell: pd.Series, costs: dict) -> dict:
    return {"_sig": (buy.reindex(df.index).fillna(False).astype(bool), sell.reindex(df.index).fillna(False).astype(bool)),
            "buy": {"conds": []}, "sell": {"conds": []}, "stop": 0, "take": 0, "max_hold": 0, "fill": "next_open",
            "capital": 10_000_000, "size_mode": "all", **costs}


def _next_true(M: np.ndarray) -> np.ndarray:
    """규칙 × 날짜 bool → 각 날짜 이후(포함) 처음 True인 날 (없으면 T). 열 하나 더(T)."""
    nb, T = M.shape
    idx = np.where(M, np.arange(T, dtype=np.int32)[None, :], T).astype(np.int32)
    nxt = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    return np.concatenate([nxt, np.full((nb, 1), T, np.int32)], axis=1).astype(np.int16 if T < 32000 else np.int32)


def pair_mdd(buyM: np.ndarray, sellM: np.ndarray, pairs: list, O: np.ndarray, C: np.ndarray, cb: float, cs: float) -> np.ndarray:
    """(매수 규칙, 매도 규칙) 묶음의 최대낙폭을 날짜 순으로 한꺼번에 계산 (매일 종가 평가, 엔진과 같은 규칙)."""
    B = buyM[[i for i, _ in pairs]]
    S = sellM[[j for _, j in pairs]]
    m, T = B.shape
    pos, entry = np.zeros(m, bool), np.ones(m)
    closed, peak, mdd = np.ones(m), np.ones(m), np.zeros(m)
    for d in range(T - 1):
        ex_, en = pos & S[:, d], ~pos & B[:, d]
        closed = np.where(ex_, closed * O[d + 1] * cs / (entry * cb), closed)
        entry = np.where(en, O[d + 1], entry)
        pos = (pos & ~ex_) | en
        cur = np.where(pos, closed * C[d + 1] / (entry * cb), closed)
        np.maximum(peak, cur, out=peak)
        np.minimum(mdd, cur / peak - 1, out=mdd)
    return mdd


class _Clock:
    """전체 진행률·남은 시간·완료 예상 시각을 걸린 시간 기준으로 알려준다 (r28)."""
    def __init__(self, cb, guess: float):
        import time
        self.now, self.cb, self.t0, self.guess, self.f, self.last = time.time, cb, time.time(), guess, 0.0, -9.0

    def __call__(self, what: str, left: float | None = None, force: bool = False):
        """left: 앞으로 남은 시간(초). 모르면 처음 어림값에서 지난 시간을 뺀다."""
        t = self.now()
        if not self.cb or (not force and t - self.last < 0.3):
            return
        self.last, el = t, t - self.t0
        left = max(self.guess - el, 1.0) if left is None else max(left, 0.0)
        self.f = min(max(self.f, el / max(el + left, 1e-9)), 0.99)          # 뒤로 가지 않게
        end = pd.Timestamp.now(tz="Asia/Seoul") + pd.Timedelta(seconds=left)
        self.cb(self.f, f"{self.f * 100:.0f}% · 남은 시간 약 {_fmt_sec(max(left, 1))} · {end:%H:%M}쯤 완료 · {what}")


def run(df: pd.DataFrame, techs: list[tuple[str, dict]], *, start, max_size: int = 3, min_trades: int = 5,
        fractional: bool = False, costs: dict | None = None, progress=None, top_n: int = 30) -> dict:
    """progress(진행률 0~1, 글자) 를 수시로 부른다."""
    import time as _t
    t0 = _t.time()
    costs = costs or DEFAULT_COSTS
    idx = df.index
    lo = int(idx.searchsorted(pd.Timestamp(start)))
    days = idx[lo:]
    T = len(days)
    if T < 60:
        raise ValueError("실험 기간 데이터가 너무 적어요.")
    n = len(techs)
    tick = _Clock(progress, estimate_seconds(count_candidates(n, max_size), T))

    # 1) 기법별 의견 (오늘 종가 시점 의견 = 내일 보유 여부)
    Hm = np.zeros((T, n), bool)
    for j, (_, s) in enumerate(techs):             # 의견은 전체 데이터로 계산 (시뮬레이션의 '의견' 블록과 같은 값)
        tick(f"기법 {LETTERS[j]} 준비 중 ({j + 1}/{n})", force=True)
        Hm[:, j] = bt.opinion(df, s).to_numpy(bool)[lo:]

    t_tech = (_t.time() - t0) / n                    # 기법 하나 계산 시간 → 마지막 단계 시간 어림에 씀

    # 2) 매수 규칙·매도 규칙 → '다음 신호일' 표
    R = rules(n, max_size)
    nb = len(R)
    buyM = np.stack([Hm[:, list(g)].sum(1) >= k for g, k in R])
    sellM = np.stack([(~Hm[:, list(g)]).sum(1) >= k for g, k in R])
    NB, NS = _next_true(buyM), _next_true(sellM)
    O = df["Open"].to_numpy(float)[lo:]
    C = df["Close"].to_numpy(float)[lo:]
    cb = (1 + costs["slip"] / 100) * (1 + costs["fee"] / 100)
    cs = (1 - costs["slip"] / 100) * (1 - (costs["fee"] + costs["tax"]) / 100)
    O_next = np.append(O[1:], O[-1])                # 신호일 d → 체결가 = d+1일 시가
    P = nb * nb

    # 3) 거래 단위로 점프하며 계산 (모든 쌍을 묶음별로 동시에)
    W = T + 1
    NBf = NB.astype(np.int32).ravel()                # 1차원으로 펴서 빠르게 꺼내기: [규칙 * W + 날짜]
    NSf = NS.astype(np.int32).ravel()
    lim = np.int32(T - 1)
    chunk_b = max(1, min(nb // 40 + 1, 100_000 // nb))   # 한 번에 계산할 매수 규칙 수 (잘게 나눠 진행률을 자주 갱신)
    order = np.random.default_rng(0).permutation(nb).astype(np.int32)    # 섞어서 계산해야 남은 시간이 고르게 맞음
    t_last = t_tech * top_n * 3                      # 마지막 단계(상위 조합 다시 계산) 어림
    tick(f"조합 0 / {P:,}", force=True)
    ret_all = np.empty(P, np.float32)
    win_all = np.full(P, np.nan, np.float32)
    ntr_all = np.zeros(P, np.int32)
    done_pairs = 0
    t_start = _t.time()
    for b0 in range(0, nb, chunk_b):
        b1 = min(nb, b0 + chunk_b)
        m = (b1 - b0) * nb
        bs = order[b0:b1]
        boff = np.repeat(bs * W, nb)                                     # 매수 규칙 시작 위치
        soff = np.tile(np.arange(nb, dtype=np.int32) * W, b1 - b0)       # 매도 규칙 시작 위치
        logc = np.zeros(m)                            # 누적 수익 (로그)
        ntr = np.zeros(m, np.int32)
        nwin = np.zeros(m, np.int32)
        act = np.arange(m, dtype=np.int32)
        tpos = np.zeros(m, np.int32)
        while act.size:
            e = NBf[boff[act] + tpos[act]]           # 매수 신호일
            keep = e < lim
            if not keep.all():
                act, e = act[keep], e[keep]
                if not act.size:
                    break
            x = NSf[soff[act] + e + 1]               # 매도 신호일
            lin = np.log(O_next[e] * cb)
            open_ = x >= lim
            if open_.any():                          # 끝날 때까지 보유 → 마지막 종가로 평가하고 끝
                logc[act[open_]] += np.log(C[-1] * cs) - lin[open_]
                cl = ~open_
                act, x, lin = act[cl], x[cl], lin[cl]
            lm = np.log(O_next[x] * cs) - lin
            logc[act] += lm
            ntr[act] += 1
            nwin[act] += lm > 0
            tpos[act] = x + 1
        sl = (bs[:, None].astype(np.int64) * nb + np.arange(nb)).ravel()
        ret_all[sl] = np.exp(logc) - 1
        ntr_all[sl] = ntr
        win_all[sl] = np.where(ntr > 0, nwin / np.maximum(ntr, 1), np.nan)
        done_pairs += m
        tick(f"조합 {done_pairs:,} / {P:,}", (_t.time() - t_start) * (P / done_pairs - 1) + t_last)

    # 4) 순위 세 가지: 수익률 / 승률(거래 min_trades회 이상) / 최대낙폭(수익률 상위 MDD_POOL개 안에서, r27)
    def top_by(order_idx):
        return [divmod(int(f), nb) for f in order_idx[:top_n]]
    k_ = min(top_n * 4, P)
    cand = np.argpartition(-ret_all, k_ - 1)[:k_]
    by_ret = top_by(cand[np.argsort(-ret_all[cand], kind="stable")])
    wkey = np.where(ntr_all >= min_trades, np.nan_to_num(win_all, nan=-1), -2).astype(np.float64)
    wkey = wkey * 1e4 + np.clip(ret_all, -0.99, 9e3) / 1e4     # 승률 같으면 수익률 높은 쪽
    cand = np.argpartition(-wkey, k_ - 1)[:k_]
    by_win = top_by(cand[np.argsort(-wkey[cand], kind="stable")])

    # 낙폭만 보면 거의 안 사는 조합이 1등이 되므로, 수익률 상위(거래 min_trades회 이상) 안에서 고른다
    okey = np.where(ntr_all >= min_trades, ret_all, -np.inf)
    k_ = min(MDD_POOL, P)
    cand = np.argpartition(-okey, k_ - 1)[:k_]
    pool = [divmod(int(f), nb) for f in cand if np.isfinite(okey[f])]
    by_mdd = []
    if pool:
        dd = pair_mdd(buyM, sellM, pool, O, C, cb, cs)
        by_mdd = [pool[q] for q in np.argsort(-dd, kind="stable")[:top_n]]

    # 5) 상위 조합은 시뮬레이션 엔진으로 다시 계산 (표·카드·차트는 이 값)
    cache = {}
    pairs = list(dict.fromkeys(by_ret + by_win + by_mdd))
    t_top = _t.time()
    for q, (i, j) in enumerate(pairs):
        per = (_t.time() - t_top) / q if q else t_tech
        tick(f"상위 조합 정리 {q}/{len(pairs)}", per * (len(pairs) - q))
        bser, sser = pd.Series(buyM[i], index=days), pd.Series(sellM[j], index=days)
        ex_ = bt.run(df, signal_strategy(df, bser, sser, costs), start=days[0], fractional=fractional)
        cache[(i, j)] = ex_

    def rows(lst, key):
        out = []
        for i, j in lst:
            st_ = cache[(i, j)]["stats"]
            out.append({"buy": rule_label(*R[i], "buy"), "sell": rule_label(*R[j], "sell"), "bi": i, "si": j,
                        "ret": float(st_["총수익률"]), "win": st_["승률"], "n": int(st_["거래횟수"]),
                        "mdd": float(st_["최대낙폭"]), "expo": float(st_["보유비중"]), "hold": st_["평균보유일"]})
        if key == "ret":
            out.sort(key=lambda r: -r["ret"])
        elif key == "mdd":                             # 낙폭 작은 순 (같으면 수익률 높은 쪽)
            out.sort(key=lambda r: (-r["mdd"], -r["ret"]))
        else:
            out.sort(key=lambda r: (-(r["win"] if r["n"] >= min_trades and r["win"] is not None else -1), -r["ret"]))
        return out

    top_ret, top_win = rows(by_ret, "ret"), rows(by_win, "win")
    top_mdd = rows(by_mdd, "mdd")
    singles = []
    for j in range(n):
        ri = R.index(((j,), 1))
        f = ri * nb + ri
        singles.append({"tech": LETTERS[j], "ret": float(ret_all[f]),
                        "win": None if np.isnan(win_all[f]) else float(win_all[f]), "n": int(ntr_all[f])})
    best_r, best_w = top_ret[0], top_win[0]
    if progress:
        progress(1.0, f"완료 · {_fmt_sec(_t.time() - t0)} 걸림")
    return {
        "top_ret": top_ret, "top_win": top_win, "top_mdd": top_mdd, "mdd_pool": len(pool), "singles": singles, "n_cand": P, "n_rules": nb, "rules": R,
        "letters": [LETTERS[j] for j in range(n)], "per": f"{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}",
        "bh": float(C[-1] / C[0] - 1), "min_trades": min_trades, "secs": _t.time() - t0,
        "exact_ret": cache[(best_r["bi"], best_r["si"])], "exact_win": cache[(best_w["bi"], best_w["si"])],
        "exact": {f"{i},{j}": v for (i, j), v in cache.items()},   # r26: 표에서 고른 조합의 차트용
        "rand_ret": random_win(O, best_r["hold"] or 20, costs), "rand_win": random_win(O, best_w["hold"] or 20, costs),
        "hold_ret": int(round(best_r["hold"] or 20)), "hold_win": int(round(best_w["hold"] or 20)),
    }


def _fmt_sec(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}분 {s % 60}초" if s >= 60 else f"{s}초"


def estimate_seconds(n_cand: int, n_days: int) -> float:
    """대략적인 예상 시간 (작업 환경 측정: 조합×날짜당 약 5.6e-9초, 서버 여유분 1.5배)"""
    return 3 + n_cand * n_days * 5.6e-9 * 1.5

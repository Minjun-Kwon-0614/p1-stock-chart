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
MIN_TRADES = (5, 10, 30, 50)       # 화면에서 고르는 최소 거래 횟수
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


def _load_fast():
    """C로 만든 계산 함수 (없거나 이 서버에서 안 되면 None → numpy로 계산)."""
    try:
        import ctypes as ct
        import os
        fn = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p1fast_v2.so")).p1_run
        fn.restype = None
        fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int32, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int32, ct.c_double,
                       ct.c_double, ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        return fn
    except Exception:
        return None


FAST = _load_fast()


def _range_table(C: np.ndarray) -> np.ndarray:
    """구간 [a, b]의 최저·최고·낙폭을 두 번만 보고 알 수 있는 표. [단계, 날짜, (최저, 최고, 낙폭)]"""
    T = len(C)
    lv = max(int(T - 1).bit_length(), 1)
    N = 1 << lv
    x = np.concatenate([C, np.full(N - T, C[-1])]).astype(float)
    tab = np.empty((lv, N, 3), np.float32)
    for k in range(lv):
        h = 1 << k
        L, R = x.reshape(-1, 2, h)[:, 0], x.reshape(-1, 2, h)[:, 1]
        out = tab[k].reshape(-1, 2, h, 3)
        Lr = L[:, ::-1]                                        # 왼쪽: i ~ 가운데 앞까지 (뒤에서부터 누적)
        mn = np.minimum.accumulate(Lr, 1)
        out[:, 0, :, 0] = mn[:, ::-1]
        out[:, 0, :, 1] = np.maximum.accumulate(Lr, 1)[:, ::-1]
        out[:, 0, :, 2] = np.maximum.accumulate(1 - mn / Lr, 1)[:, ::-1]
        mx = np.maximum.accumulate(R, 1)                       # 오른쪽: 가운데 ~ i
        out[:, 1, :, 0] = np.minimum.accumulate(R, 1)
        out[:, 1, :, 1] = mx
        out[:, 1, :, 2] = np.maximum.accumulate(1 - R / mx, 1)
    return tab


def _run_numpy(NB, NS, T, On, C, tab, cb, cs, bs, nb, ret, mdd, ntr, nwin, hmax):
    """p1fast.c와 같은 계산 (예비용, 느림)."""
    W, lim = T + 1, T - 1
    NBf, NSf = NB.ravel(), NS.ravel()
    m = len(bs) * nb
    boff, soff = np.repeat(bs.astype(np.int64) * W, nb), np.tile(np.arange(nb, dtype=np.int64) * W, len(bs))
    closed, peak, dd = np.ones(m), np.ones(m), np.zeros(m)
    n_, w_, h_, t = np.zeros(m, np.int32), np.zeros(m, np.int32), np.zeros(m, np.int64), np.zeros(m, np.int64)
    act = np.arange(m)
    while act.size:
        e = NBf[boff[act] + t[act]].astype(np.int64)
        keep = e < lim
        act, e = act[keep], e[keep]
        if not act.size:
            break
        x = NSf[soff[act] + e + 1].astype(np.int64)
        op = x >= lim
        x = np.where(op, lim, x)
        a = e + 1
        k = closed[act] / (On[e] * cb)
        lv = np.maximum(np.frexp((a ^ x).astype(float))[1] - 1, 0)
        u, v = tab[lv, a].astype(float), tab[lv, x].astype(float)
        same = a == x
        mn = np.where(same, C[a], np.minimum(u[:, 0], v[:, 0]))
        mx = np.where(same, C[a], np.maximum(u[:, 1], v[:, 1]))
        d = np.where(same, 0, np.maximum(np.maximum(u[:, 2], v[:, 2]), 1 - v[:, 0] / u[:, 1]))
        pk = peak[act]
        dn = np.maximum(np.maximum(dd[act], 1 - k * mn / pk), d)
        pk = np.maximum(pk, k * mx)
        after = np.where(op, k * C[lim], k * On[x] * cs)
        sold = ~op
        n_[act] += sold
        h_[act] = np.maximum(h_[act], np.where(op, lim - a, x + 1 - a))
        w_[act] += sold & (after > closed[act])
        dd[act] = np.where(op, dn, np.maximum(dn, 1 - after / pk))
        peak[act] = np.maximum(pk, after)
        closed[act] = after
        t[act] = x + 1
        act = act[sold]
    sl = (bs[:, None].astype(np.int64) * nb + np.arange(nb)).ravel()
    ret[sl], mdd[sl], ntr[sl], nwin[sl], hmax[sl] = closed - 1, -dd, n_, w_, h_


def _win(nwin: np.ndarray, n: np.ndarray) -> np.ndarray:
    """승률 (거래가 없으면 −1)"""
    return np.where(n > 0, nwin / np.maximum(n, 1).astype(np.float32), np.float32(-1))


# 내 조건 (r31): 이름 → (화면 글자, 단위, 처음 값, 최소, 최대, 눈금)
FILTERS = {
    "ret": ("최소 수익률", "% 이상", 100.0, -100.0, 1e9, 10.0),
    "win": ("최소 승률", "% 이상", 50.0, 0.0, 100.0, 1.0),
    "mdd": ("최대 낙폭", "% 이내", 40.0, 0.0, 100.0, 1.0),
    "n": ("최소 거래", "회 이상", 50.0, 1.0, 10000.0, 1.0),
    "hmax": ("최대 보유일", "일 이내", 250.0, 1.0, 20000.0, 10.0),
}
# −/＋ 버튼으로 옮겨 다니는 값 (r32, 키보드가 안 나오는 폰에서도 쓰게)
LADDER = {
    "ret": (0, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000, 30000, 50000, 70000, 100000, 200000, 500000, 1000000),
    "win": tuple(range(0, 101, 5)), "mdd": tuple(range(0, 101, 5)),
    "n": tuple(range(5, 10001, 5)),
    "hmax": (5, 10, 20, 40, 60, 90, 120, 180, 250, 375, 500, 750, 1000, 1500, 2000, 3000),
}


def step_value(k: str, v: float, up: bool) -> float:
    """지금 값에서 한 칸 위/아래 값 (끝이면 그대로)"""
    c = [x for x in LADDER[k] if (x > v if up else x < v)]
    return (c[0] if up else c[-1]) if c else v


SORTS = {"ret": "수익률 높은 순", "win": "승률 높은 순", "mdd": "낙폭 작은 순", "n": "거래 많은 순", "hmax": "보유 짧은 순"}


def custom(res: dict, cond: dict, sort: str = "ret", top_n: int = 30) -> dict:
    """전체 조합에서 켜 둔 조건(cond: {이름: 값, % 단위})에 맞는 것만 골라 sort 순으로 top_n개.
    돌려주는 값: n(맞는 조합 수), pairs, best({ret/win/mdd: 조합}). 거래가 없는 조합은 뺀다."""
    A, nb = res["all"], res["n_rules"]
    ok = A["n"] >= max(int(cond.get("n", 1)), 1)
    if "ret" in cond:
        ok &= A["ret"] * 100 >= cond["ret"] - 1e-4
    if "win" in cond:
        ok &= A["nwin"].astype(np.float32) * 100 >= A["n"] * np.float32(cond["win"]) - 1e-2
    if "mdd" in cond:
        ok &= A["mdd"] * 100 >= -abs(cond["mdd"]) - 1e-4
    if "hmax" in cond:
        ok &= A["hmax"] <= int(cond["hmax"])
    sel = np.flatnonzero(ok)
    if not len(sel):
        return {"n": 0, "pairs": [], "best": {}}
    V = {"ret": A["ret"][sel], "mdd": A["mdd"][sel], "win": _win(A["nwin"][sel], A["n"][sel]),
         "n": A["n"][sel].astype(np.float32), "hmax": -A["hmax"][sel].astype(np.float32)}
    ix, two = np.arange(len(sel)), lambda f: divmod(int(sel[f]), nb)
    return {"n": len(sel), "pairs": [two(f) for f in _best(ix, V[sort], V["win"] if sort == "ret" else V["ret"], top_n)],
            "best": {k: two(_best(ix, V[k], V["win"] if k == "ret" else V["ret"], 1)[0]) for k in ("ret", "win", "mdd")}}


def _best(sel: np.ndarray, key: np.ndarray, tie: np.ndarray, top_n: int) -> np.ndarray:
    """sel(조합 번호) 중 key 큰 순, 같으면 tie 큰 순으로 top_n개."""
    if len(sel) > top_n:
        cut = np.partition(key[sel], len(sel) - top_n)[len(sel) - top_n]
        sel = sel[key[sel] >= cut]
    return sel[np.lexsort((-tie[sel], -key[sel]))][:top_n]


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


def run(df: pd.DataFrame, techs: list[tuple[str, dict]], *, start, max_size: int = 3,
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
    del buyM, sellM
    O = df["Open"].to_numpy(float)[lo:]
    C = df["Close"].to_numpy(float)[lo:]
    cb = (1 + costs["slip"] / 100) * (1 + costs["fee"] / 100)
    cs = (1 - costs["slip"] / 100) * (1 - (costs["fee"] + costs["tax"]) / 100)
    O_next = np.append(O[1:], O[-1])                # 신호일 d → 체결가 = d+1일 시가
    P = nb * nb

    # 3) 거래 단위로 점프하며 모든 쌍의 수익률·승률·최대낙폭 계산 (매일 종가 평가, 시뮬레이션 엔진과 같은 규칙)
    tab = _range_table(C)
    fast = FAST if NB.dtype == np.int16 else None
    chunk_b = max(1, nb // 100) if fast else max(1, min(nb // 40 + 1, 100_000 // nb))    # 잘게 나눠 진행률을 자주 갱신
    order = np.random.default_rng(0).permutation(nb).astype(np.int32)    # 섞어서 계산해야 남은 시간이 고르게 맞음
    t_last = t_tech * top_n * 3                      # 마지막 단계(상위 조합 다시 계산) 어림
    tick(f"조합 0 / {P:,}", force=True)
    ret_all, mdd_all = np.empty(P, np.float32), np.empty(P, np.float32)
    ntr_all, nwin_all, hmax_all = (np.empty(P, np.uint16) for _ in range(3))
    ptr = lambda x: x.ctypes.data
    t_start = _t.time()
    for b0 in range(0, nb, chunk_b):
        bs = np.ascontiguousarray(order[b0:b0 + chunk_b])
        if fast:
            fast(ptr(NB), ptr(NS), T, ptr(O_next), ptr(C), ptr(tab), tab.shape[1], cb, cs, ptr(bs), len(bs), nb,
                 ptr(ret_all), ptr(mdd_all), ptr(ntr_all), ptr(nwin_all), ptr(hmax_all))
        else:
            _run_numpy(NB, NS, T, O_next, C, tab, cb, cs, bs, nb, ret_all, mdd_all, ntr_all, nwin_all, hmax_all)
        done = min(b0 + chunk_b, nb) * nb
        tick(f"조합 {done:,} / {P:,}", (_t.time() - t_start) * (P / done - 1) + t_last)
    win_all = _win(nwin_all, ntr_all)

    # 4) 최소 거래 횟수마다 순위 세 가지. 낙폭 순위는 '단순보유보다 더 벌고 손실도 아닌' 조합 전체에서 고른다
    #    (낙폭만 보면 거의 안 사는 조합이 1위가 됨. 기준이 조합 수와 무관해서 섞는 수를 늘려도 1위가 나빠지지 않음)
    bh = float(C[-1] / C[0] - 1)
    ranks = {}
    for mt in MIN_TRADES:
        ok = np.flatnonzero(ntr_all >= mt)
        good = ok[ret_all[ok] > max(bh, 0.0)]
        ranks[mt] = {"n": int(len(ok)), "n_good": int(len(good))}
        for kind, sel, key, tie in (("ret", ok, ret_all, win_all), ("win", ok, win_all, ret_all), ("mdd", good, mdd_all, ret_all)):
            ranks[mt][kind] = [divmod(int(f), nb) for f in _best(sel, key, tie, top_n)]
    singles = []
    for j in range(n):
        ri = R.index(((j,), 1))
        f = ri * nb + ri
        singles.append({"tech": LETTERS[j], "ret": float(ret_all[f]),
                        "win": float(win_all[f]) if ntr_all[f] else None, "n": int(ntr_all[f])})
    res = {
        "ranks": ranks, "singles": singles, "n_cand": P, "n_rules": nb, "rules": R, "raw": df, "opinions": Hm, "start": days[0],
        "costs": costs, "fractional": fractional, "rows": {}, "letters": [LETTERS[j] for j in range(n)],
        "per": f"{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}", "bh": bh,
        "all": {"ret": ret_all, "mdd": mdd_all, "n": ntr_all, "nwin": nwin_all, "hmax": hmax_all},    # r31: 내 조건으로 거르기용
    }

    # 5) 처음 보이는 순위는 시뮬레이션 엔진으로 미리 계산 (다른 기준은 화면에서 고를 때 계산)
    first = next((mt for mt in (30, 10, 5) if ranks[mt]["n"]), 5)
    pairs = list(dict.fromkeys(ranks[first]["ret"] + ranks[first]["win"] + ranks[first]["mdd"]))
    t_top = _t.time()
    for q, (i, j) in enumerate(pairs):
        per = (_t.time() - t_top) / q if q else t_tech
        tick(f"상위 조합 정리 {q}/{len(pairs)}", per * (len(pairs) - q))
        row(res, i, j)
    res["first"], res["secs"] = first, _t.time() - t0
    if progress:
        progress(1.0, f"완료 · {_fmt_sec(res['secs'])} 걸림")
    return res


def detail(res: dict, i: int, j: int) -> dict:
    """조합 하나를 시뮬레이션 엔진(backtest.run)으로 계산 (카드·차트용)."""
    df, H, R = res["raw"], res["opinions"], res["rules"]
    days = df.index[len(df) - len(H):]
    (gb, kb), (gs, ks) = R[i], R[j]
    buy = pd.Series(H[:, list(gb)].sum(1) >= kb, index=days)
    sell = pd.Series((~H[:, list(gs)]).sum(1) >= ks, index=days)
    return bt.run(df, signal_strategy(df, buy, sell, res["costs"]), start=res["start"], fractional=res["fractional"])


def longest_hold(bt_res: dict) -> dict | None:
    """가장 오래 들고 있었던 거래 (지금도 보유 중인 것 포함). days = 거래일 수."""
    tr, days, best = bt_res["trades"], bt_res["equity"].index, None
    if len(tr):
        t = tr.loc[tr["보유일"].idxmax()]
        best = {"days": int(t["보유일"]), "a": t["매수일"], "b": t["매도일"], "open": False}
    if bt_res["open"]:
        a = bt_res["open"]["entry"]
        d = len(days) - 1 - int(days.searchsorted(a))
        if best is None or d > best["days"]:
            best = {"days": d, "a": a, "b": days[-1], "open": True}
    return best


def row(res: dict, i: int, j: int) -> dict:
    """표 한 줄 (한 번 계산하면 기억)."""
    if (i, j) not in res["rows"]:
        d_ = detail(res, i, j)
        st_, lh = d_["stats"], longest_hold(d_)
        res["rows"][(i, j)] = {
            "buy": rule_label(*res["rules"][i], "buy"), "sell": rule_label(*res["rules"][j], "sell"), "bi": i, "si": j,
            "ret": float(st_["총수익률"]), "win": st_["승률"], "n": int(st_["거래횟수"]),
            "mdd": float(st_["최대낙폭"]), "expo": float(st_["보유비중"]),
            "hold": st_["평균보유일"], "hmax": lh["days"] if lh else None, "hopen": bool(lh and lh["open"])}
    return res["rows"][(i, j)]


def _fmt_sec(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}분 {s % 60}초" if s >= 60 else f"{s}초"


def estimate_seconds(n_cand: int, n_days: int) -> float:
    """대략적인 예상 시간 (작업 환경에서 잰 값에 서버 여유분 2배)"""
    return 4 + n_cand * n_days * (1.5e-9 if FAST else 1.0e-8) * 2


# ================================================================ 숫자 비교 (r34): 기본 기법 하나의 숫자 두 가지를 보편적인 값 근처에서 바꿔 비교
# 기법 → (이름, 첫째 숫자 이름, 값들, 둘째 숫자 이름, 값들, 매수·매도 조건 만들기, 짧은 표시). 가운데 값이 기본값
_G3 = (9, 11, 14, 17, 20)
_G4 = (12, 16, 20, 24, 28)
_SL = (18, 22, 26, 30, 34)
NUM = {
    "b1": ("골든크로스", "단기선", (30, 40, 50, 60, 70), "장기선", (120, 160, 200, 240, 280),
           lambda a, b: ({"type": "golden", "a": a, "b": b}, {"type": "dead", "a": a, "b": b}), lambda a, b: f"{a}/{b}일선"),
    "b2": ("RSI", "기간", _G3, "매수 기준", (20, 25, 30, 35, 40),
           lambda a, b: ({"type": "rsi_up", "x": b, "n": a}, {"type": "rsi_down", "x": 100 - b, "n": a}), lambda a, b: f"{a}일 {b}/{100 - b}"),
    "b3": ("MACD", "단기", (8, 10, 12, 14, 16), "장기", _SL,
           lambda a, b: ({"type": "macd_golden", "a": a, "b": b}, {"type": "macd_dead", "a": a, "b": b}), lambda a, b: f"{a}·{b}·9"),
    "b4": ("볼린저밴드", "기간", _G4, "표준편차", (1.5, 1.75, 2.0, 2.25, 2.5),
           lambda a, b: ({"type": "bb_below", "n": a, "k": b}, {"type": "bb_mid_up", "n": a}), lambda a, b: f"{a}일 ±{b:g}"),
    "b5": ("스토캐스틱", "기간", _G3, "매수 기준", (10, 15, 20, 25, 30),
           lambda a, b: ({"type": "stoch_up", "x": b, "n": a}, {"type": "stoch_down", "x": 100 - b, "n": a}), lambda a, b: f"{a}일 {b}/{100 - b}"),
    "b6": ("일목균형표", "전환선", (5, 7, 9, 11, 13), "기준선", _SL,
           lambda a, b: ({"type": "ich_golden", "a": a, "b": b}, {"type": "ich_dead", "a": a, "b": b}), lambda a, b: f"{a}/{b}"),
    "b7": ("터틀", "돌파", _G4, "이탈", (6, 8, 10, 12, 14),
           lambda a, b: ({"type": "new_high", "n": a}, {"type": "new_low", "n": b}), lambda a, b: f"{a}일 돌파/{b}일 이탈"),
    "b8": ("파라볼릭 SAR", "가속", (0.01, 0.015, 0.02, 0.025, 0.03), "최대", (0.1, 0.15, 0.2, 0.25, 0.3),
           lambda a, b: ({"type": "sar_up", "a": a, "b": b}, {"type": "sar_down", "a": a, "b": b}), lambda a, b: f"{a:g}/{b:g}"),
    "b9": ("CCI", "기간", _G4, "기준", (60, 80, 100, 120, 140),
           lambda a, b: ({"type": "cci_up", "x": -b, "n": a}, {"type": "cci_down", "x": b, "n": a}), lambda a, b: f"{a}일 ±{b}"),
    "b10": ("윌리엄스 %R", "기간", _G3, "과매수 폭", (10, 15, 20, 25, 30),
            lambda a, b: ({"type": "wr_up", "x": b - 100, "n": a}, {"type": "wr_down", "x": -b, "n": a}), lambda a, b: f"{a}일 −{100 - b}/−{b}"),
}


def num_key(base: str, a, b) -> str:
    """숫자를 바꾼 기법의 이름표 (예: v:b1:40:160)"""
    return f"v:{base}:{a:g}:{b:g}"


def _num_ab(key: str):
    try:
        _, base, a, b = key.split(":")
        f = lambda x: int(float(x)) if float(x).is_integer() else float(x)
        return (base, f(a), f(b)) if base in NUM else None
    except ValueError:
        return None


def num_label(key: str) -> str | None:
    p = _num_ab(key)
    return f"{NUM[p[0]][0]} {NUM[p[0]][6](p[1], p[2])}" if p else None


def num_short(key: str) -> str:
    p = _num_ab(key)
    return NUM[p[0]][6](p[1], p[2])


def num_spec(key: str) -> dict | None:
    """이름표 → 기본 기법과 같은 매매 방식에 숫자만 바꾼 설정"""
    p = _num_ab(key)
    if not p:
        return None
    s = bt.new_strategy(1)
    s["kind"] = p[0]
    s = {**bt.effective(s), "kind": "custom"}
    b_, s_ = NUM[p[0]][5](p[1], p[2])
    s["buy"] = {"logic": "and", "conds": [{"id": "vb", **b_}]}
    s["sell"] = {"logic": "or", "conds": [{"id": "vs", **s_}]}
    return s


def run_numbers(df: pd.DataFrame, bases: list[str], *, start, fractional: bool = False, progress=None) -> dict:
    """기법마다 5 x 5 = 25가지 숫자를 시뮬레이션 엔진으로 돌려 비교.
    around = 그 칸과 바로 옆 칸들(최대 9칸) 수익률의 중간값 → 이 값이 가장 큰 칸이 추천 (혼자 튀는 숫자를 피하려고)."""
    import time as _t
    t0 = _t.time()
    lo = int(df.index.searchsorted(pd.Timestamp(start)))
    C = df["Close"].to_numpy(float)[lo:]
    if len(C) < 60:
        raise ValueError("실험 기간 데이터가 너무 적어요.")
    total = sum(len(NUM[b][2]) * len(NUM[b][4]) for b in bases)
    tick, done, out = _Clock(progress, 0.08 * total), 0, {}
    for base in bases:
        nm, _, A, _, B, _, _ = NUM[base]
        cells = {}
        for i, a in enumerate(A):
            for j, b in enumerate(B):
                key = num_key(base, a, b)
                r = bt.run(df, num_spec(key), start=df.index[lo], fractional=fractional)
                st_, lh = r["stats"], longest_hold(r)
                cells[(i, j)] = {"key": key, "ret": float(st_["총수익률"]), "win": st_["승률"], "n": int(st_["거래횟수"]),
                                 "mdd": float(st_["최대낙폭"]), "hmax": lh["days"] if lh else None}
                done += 1
                tick(f"{nm} {done}/{total}", (_t.time() - t0) * (total / done - 1))
        for (i, j), c in cells.items():
            c["around"] = float(np.median([cells[(x, y)]["ret"] for x in range(i - 1, i + 2) for y in range(j - 1, j + 2) if (x, y) in cells]))
        pool = [k for k, c in cells.items() if c["n"] >= 5] or list(cells)
        out[base] = {"cells": cells, "best": max(pool, key=lambda k: (cells[k]["around"], cells[k]["ret"])),
                     "top": max(pool, key=lambda k: cells[k]["ret"]), "mid": (len(A) // 2, len(B) // 2)}
    if progress:
        progress(1.0, f"완료 · {_fmt_sec(_t.time() - t0)} 걸림")
    return {"bases": out, "raw": df, "start": df.index[lo], "fractional": fractional, "bh": float(C[-1] / C[0] - 1),
            "per": f"{df.index[lo]:%Y-%m-%d} ~ {df.index[-1]:%Y-%m-%d}", "secs": _t.time() - t0}


# ================================================================ 상승장·하락장 판단 (r37)
# 상승장 = 종가가 두 이평선 모두 위, 하락장 = 둘 다 아래, 그 사이 = 직전 판단 유지. 두 선이 같으면 이평선 하나로 판단
TREND = (20, 40, 60, 100, 150, 200, 250)
# 방식 → (이름, 첫째 선들, 둘째 선들). 둘째가 None이면 첫째 선들끼리 모든 짝(하나만 쓰는 것 포함). 112일 ≈ 반년, 224일 ≈ 1년 (r38)
TREND_BY = {
    "base": ("종가가 112·224일선 위인지 아래인지", (72, 92, 112, 132, 152), (164, 194, 224, 254, 284)),
    "free": ("이평선 7개 비교", TREND, None),
}


def trend_label(x: int, y: int) -> str:
    return f"{x}일선" if x == y else f"{x}일선 + {y}일선"


def trend_state(close: pd.Series, x: int, y: int) -> pd.Series:
    """그날 종가로 내린 판단: 1 상승장 / −1 하락장 / NaN 아직 모름"""
    a, b = close.rolling(x, min_periods=x).mean(), close.rolling(y, min_periods=y).mean()
    ok = a.notna() & b.notna()
    s = pd.Series(np.nan, index=close.index)
    s[ok & (close > a) & (close > b)] = 1.0
    s[ok & (close < a) & (close < b)] = -1.0
    return s.ffill()


def trend_spec(x: int, y: int) -> dict:
    """상승장 판단 다음 날 시가에 사고, 하락장 판단 다음 날 시가에 팔기 (하락장은 쉬기)"""
    s = {**bt.effective(bt.new_strategy(1)), "kind": "custom", "stop": 0.0, "take": 0.0, "max_hold": 0}
    s["buy"] = {"logic": "and", "conds": [{"id": f"u{n}", "type": "above_ma", "n": n} for n in sorted({x, y})]}
    s["sell"] = {"logic": "and", "conds": [{"id": f"d{n}", "type": "below_ma", "n": n} for n in sorted({x, y})]}
    return s


def run_trend(df: pd.DataFrame, *, start, by: str = "free", fractional: bool = False, progress=None) -> dict:
    """이평선 두 개로 장을 판단하는 기준들(base 25가지 / free 28가지) 비교. 판단은 종가로, 채점은 다음 날 시가 이후의 움직임으로만 한다.
    luck = 판단 순서를 통째로 밀어 놓은 모든 경우 중 그 기준들의 1등이 실제 1등만큼 잘 가른 비율 (많이 시험해 생기는 우연까지 반영)."""
    import time as _t
    t0 = _t.time()
    _, X, Y = TREND_BY[by]
    tri, Y = Y is None, Y or X
    keys = [(i, j) for i in range(len(X)) for j in range(i if tri else 0, len(Y))]
    S = {k: trend_state(df["Close"], X[k[0]], Y[k[1]]) for k in keys}
    first = max((s.first_valid_index() or df.index[-1]) for s in S.values())
    lo = max(int(df.index.searchsorted(pd.Timestamp(start))), int(df.index.get_loc(first)))
    days = df.index[lo:]
    O, C = df["Open"].to_numpy(float)[lo:], df["Close"].to_numpy(float)[lo:]
    if len(days) < 250:
        raise ValueError(f"이평선(최대 {max(Y)}일)을 계산하고 나면 남는 기간이 1년도 안 돼요. 더 긴 기간을 골라 주세요.")
    # t일 종가의 판단 → t+1일 시가부터 t+2일 시가까지 (마지막 날은 종가까지)
    r = np.log(np.append(O[2:], C[-1]) / O[1:])
    ppy = len(days) / max((days[-1] - days[0]).days / 365.25, 0.5)            # 1년 거래일 수 (코인은 365)
    ann = lambda v: float(np.exp(v * ppy) - 1)
    tick, cells, Z = _Clock(progress, 0.05 * len(keys)), {}, []
    fr = np.fft.rfft(r)
    for q, k in enumerate(keys):
        s = S[k].to_numpy()[lo:][:-1]
        u = s > 0
        x, y = X[k[0]], Y[k[1]]
        cut = np.flatnonzero(np.diff(s)) + 1
        seg = [(a, b, s[a] > 0, float(r[a:b].sum())) for a, b in zip(np.r_[0, cut], np.r_[cut, len(s)])]
        nu, nd = int(u.sum()), int((~u).sum())
        d = bt.run(df, trend_spec(x, y), start=days[0], fractional=fractional)
        c = {"x": x, "y": y, "share": nu / len(s), "turns": len(cut), "seg": seg,
             "up": ann(r[u].mean()) if nu else None, "down": ann(r[~u].mean()) if nd else None,
             "up_hit": _rate([v > 0 for _, _, w, v in seg if w]), "down_hit": _rate([v < 0 for _, _, w, v in seg if not w]),
             "ret": float(d["stats"]["총수익률"]), "mdd": float(d["stats"]["최대낙폭"]), "n": int(d["stats"]["거래횟수"])}
        c["gap"] = c["up"] - c["down"] if nu and nd else None
        if nu and nd:                                                        # 모든 밀기에 대한 '상승장 평균 − 하락장 평균'
            up_sum = np.fft.irfft(fr * np.conj(np.fft.rfft(u.astype(float))), len(r))
            g = up_sum / nu - (r.sum() - up_sum) / nd
            Z.append((g - g.mean()) / (g.std() or 1.0))
        cells[k] = c
        tick(f"{trend_label(x, y)} {q + 1}/{len(keys)}", (_t.time() - t0) * (len(keys) / (q + 1) - 1))
    for (i, j), c in cells.items():
        near = {(min(a, b), max(a, b)) if tri else (a, b) for a in range(i - 1, i + 2) for b in range(j - 1, j + 2)}
        v = [cells[k]["gap"] for k in near if k in cells and cells[k]["gap"] is not None]
        c["around"] = float(np.median(v)) if v else None
    pool = [k for k, c in cells.items() if c["gap"] is not None and c["turns"] >= 6] or [k for k, c in cells.items() if c["gap"] is not None]
    if not pool:
        raise ValueError("이 기간에는 장이 한 번도 바뀌지 않아서 비교할 수 없어요. 더 긴 기간을 골라 주세요.")
    top = np.max(Z, axis=0)
    if progress:
        progress(1.0, f"완료 · {_fmt_sec(_t.time() - t0)} 걸림")
    return {"by": by, "X": X, "Y": Y, "tri": tri, "cells": cells, "best": max(pool, key=lambda k: (cells[k]["around"], cells[k]["gap"])),
            "top": max(pool, key=lambda k: cells[k]["gap"]), "luck": float((top >= top[0] - 1e-12).mean()),
            "raw": df, "start": days[0], "days": days, "fractional": fractional, "bh": float(C[-1] / C[0] - 1),
            "bh_mdd": float((C / np.maximum.accumulate(C) - 1).min()), "bh_ann": ann(r.mean()),
            "per": f"{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}", "secs": _t.time() - t0}


def _rate(v: list) -> float | None:
    return sum(v) / len(v) if v else None


# ================================================================ 전환 신호 찾기 (r39)
# 묶음마다 하나씩, 최대 3개를 '모두' 만족하면 전환. 하락 전환은 같은 조건을 뒤집은 것. (상승 이름, 하락 이름)
TURN = {
    "p20": ("price", "1년 저점보다 20% 이상 오름", "1년 고점보다 20% 이상 내림"),
    "p30": ("price", "1년 저점보다 30% 이상 오름", "1년 고점보다 30% 이상 내림"),
    "p40": ("price", "1년 저점보다 40% 이상 오름", "1년 고점보다 40% 이상 내림"),
    "hi": ("new", "최근 20일 안에 1년 신고가", "최근 20일 안에 1년 신저가"),
    "c224": ("close", "종가가 224일선 위", "종가가 224일선 아래"),
    "c2": ("close", "종가가 112·224일선 모두 위", "종가가 112·224일선 모두 아래"),
    "ma": ("order", "112일선이 224일선 위", "112일선이 224일선 아래"),
    "slope": ("slope", "224일선이 오르는 중", "224일선이 내리는 중"),
    "v2": ("vol", "최근 20일 안에 거래량 2배로 오른 날", "최근 20일 안에 거래량 2배로 내린 날"),
    "v3": ("vol", "최근 20일 안에 거래량 3배로 오른 날", "최근 20일 안에 거래량 3배로 내린 날"),
}
TURN_GOAL = {"z": "둘 다 잘 가른 순", "up": "상승장 잘 맞힌 순", "down": "하락장 잘 맞힌 순"}


def turn_rules(max_size: int = 3) -> list[tuple[str, ...]]:
    from itertools import combinations
    return [c for n in range(1, max_size + 1) for c in combinations(TURN, n) if len({TURN[k][0] for k in c}) == n]


def turn_label(rule, up: bool) -> str:
    return " + ".join(TURN[k][1 if up else 2] for k in rule)


def _turn_conds(df: pd.DataFrame) -> tuple[dict, dict, int]:
    """날마다 조건이 맞는지 (그날 종가까지의 값만 사용) → 상승 조건, 하락 조건, 모든 값이 준비되는 첫 위치"""
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    lo_, hi_ = c.rolling(250).min(), c.rolling(250).max()
    a, b = c.rolling(112).mean(), c.rolling(224).mean()
    ph, pl = h.rolling(250).max().shift(1), l.rolling(250).min().shift(1)
    vr, ch = v / v.rolling(60).mean().shift(1), c.diff()
    recent = lambda s: s.rolling(20, min_periods=1).max() > 0
    U = {"p20": c >= lo_ * 1.2, "p30": c >= lo_ * 1.3, "p40": c >= lo_ * 1.4, "hi": recent((c > ph).astype(float)),
         "c224": c > b, "c2": (c > a) & (c > b), "ma": a > b, "slope": b > b.shift(20),
         "v2": recent(((vr >= 2) & (ch > 0)).astype(float)), "v3": recent(((vr >= 3) & (ch > 0)).astype(float))}
    D = {"p20": c <= hi_ * 0.8, "p30": c <= hi_ * 0.7, "p40": c <= hi_ * 0.6, "hi": recent((c < pl).astype(float)),
         "c224": c < b, "c2": (c < a) & (c < b), "ma": a < b, "slope": b < b.shift(20),
         "v2": recent(((vr >= 2) & (ch < 0)).astype(float)), "v3": recent(((vr >= 3) & (ch < 0)).astype(float))}
    np_ = lambda d: {k: x.to_numpy(bool) for k, x in d.items()}
    return np_(U), np_(D), 270


def _turn_base(df: pd.DataFrame, start):
    U, D, warm = _turn_conds(df)
    lo = max(int(df.index.searchsorted(pd.Timestamp(start))), warm)
    days = df.index[lo:]
    if len(days) < 250:
        raise ValueError("처음 270일쯤은 조건 계산에 쓰여서, 남는 기간이 1년도 안 돼요. 더 긴 기간을 골라 주세요.")
    O, C = df["Open"].to_numpy(float)[lo:], df["Close"].to_numpy(float)[lo:]
    r = np.log(np.append(O[2:], C[-1]) / O[1:])                # t일 종가 판단 → t+1일 시가 ~ t+2일 시가
    ppy = len(days) / max((days[-1] - days[0]).days / 365.25, 0.5)
    cut = lambda X: {k: x[lo:-1] for k, x in X.items()}
    return cut(U), cut(D), days, r, ppy


def _fill(ev: np.ndarray) -> np.ndarray:
    """마지막으로 나온 전환(+1/−1)을 다음 전환까지 이어 붙임. 처음 전환 전은 0"""
    T = ev.shape[-1]
    at = np.maximum.accumulate(np.where(ev != 0, np.arange(T), 0), axis=-1)
    return np.take_along_axis(ev, at, axis=-1)


def turn_detail(df: pd.DataFrame, up, down, *, start, base=None) -> dict:
    """기준 하나(상승 전환 규칙, 하락 전환 규칙)의 자세한 결과"""
    U, D, days, r, ppy = base or _turn_base(df, start)
    u, d = np.logical_and.reduce([U[k] for k in up]), np.logical_and.reduce([D[k] for k in down])
    s = _fill((u & ~d).astype(np.int8) - (d & ~u).astype(np.int8))
    edge = np.flatnonzero(np.diff(s)) + 1
    seg = [(int(a), int(b), s[a] > 0, float(r[a:b].sum())) for a, b in zip(np.r_[0, edge], np.r_[edge, len(s)]) if s[a] != 0]
    ups, dns = [g for g in seg if g[2]], [g for g in seg if not g[2]]
    ann = lambda m: float(np.exp(r[m].mean() * ppy) - 1) if m.any() else None
    k_ = DEFAULT_COSTS
    cost = float(np.log((1 - (k_["fee"] + k_["slip"] + k_["tax"]) / 100) * (1 - (k_["fee"] + k_["slip"]) / 100)))
    x = np.where(s > 0, r, 0.0)
    for a, b, w, _ in ups:
        x[b - 1] += cost
    mdd = lambda y: float((np.exp(np.r_[0, np.cumsum(y)] - np.maximum.accumulate(np.r_[0, np.cumsum(y)])) - 1).min())
    avg = lambda g: float(np.exp(np.mean([q[3] for q in g])) - 1) if g else None
    return {"up_rule": up, "down_rule": down, "seg": seg, "days": days, "up": ann(s > 0), "down": ann(s < 0),
            "up_avg": avg(ups), "down_avg": avg(dns), "up_n": len(ups), "down_n": len(dns),
            "up_hit": _rate([g[3] > 0 for g in ups]), "down_hit": _rate([g[3] < 0 for g in dns]),
            "len": sum(g[1] - g[0] for g in seg) / max(len(seg), 1), "share": float((s > 0).sum() / max((s != 0).sum(), 1)),
            "ret": float(np.exp(x.sum()) - 1), "mdd": mdd(x), "bh": float(np.exp(r.sum()) - 1), "bh_mdd": mdd(r)}


def run_turns(df: pd.DataFrame, *, start, min_len: int = 60, top_n: int = 20, progress=None) -> dict:
    """상승 전환 규칙 × 하락 전환 규칙을 모두 비교. 장이 평균 min_len 거래일 이상 이어지고 상승장·하락장이 3번 이상씩인 것만.
    luck[목표] = 판단을 통째로 밀어 놓은 모든 경우 중, 전체 기준의 1등 점수가 실제 1등 이상인 비율."""
    import time as _t
    t0 = _t.time()
    base = _turn_base(df, start)
    U, D, days, r, ppy = base
    R, T = turn_rules(), len(r)
    Um = np.array([np.logical_and.reduce([U[k] for k in c]) for c in R])
    Dm = np.array([np.logical_and.reduce([D[k] for k in c]) for c in R])
    sig, mean = r.std() or 1.0, r.mean()
    fr = np.fft.rfft(r)
    tick = _Clock(progress, 20)
    best = {g: np.full(T, -np.inf, np.float32) for g in TURN_GOAL}
    rows, seen = [], set()
    for i in range(len(R)):
        S = _fill((Um[i] & ~Dm).astype(np.int8) - (Dm & ~Um[i]).astype(np.int8))
        nu, nd = (S > 0).sum(1), (S < 0).sum(1)
        ch = np.diff(S, axis=1) != 0
        st_u = (ch & (S[:, 1:] > 0)).sum(1) + (S[:, 0] > 0)
        st_d = (ch & (S[:, 1:] < 0)).sum(1) + (S[:, 0] < 0)
        ok = (st_u >= 3) & (st_d >= 3) & ((nu + nd) >= min_len * (st_u + st_d)) & (nu >= 0.1 * T) & (nd >= 0.1 * T)
        keep = []
        for j in np.flatnonzero(ok):                           # 판단이 완전히 똑같은 기준은 더 간단한 것 하나만
            key = hash(S[j].tobytes())
            if key not in seen:
                seen.add(key)
                keep.append(j)
        if keep:
            s, a, b = S[keep], nu[keep][:, None], nd[keep][:, None]
            su = np.fft.irfft(fr * np.conj(np.fft.rfft((s > 0).astype(np.float64), axis=1)), T, axis=1)
            sd = np.fft.irfft(fr * np.conj(np.fft.rfft((s < 0).astype(np.float64), axis=1)), T, axis=1)
            sc = {"z": (su / a - sd / b) / (sig * np.sqrt(1 / a + 1 / b)), "up": (su / a - mean) * np.sqrt(a) / sig,
                  "down": -sd / np.sqrt(b) / sig}
            for g, x in sc.items():
                np.maximum(best[g], x.max(0), out=best[g], casting="unsafe")
            rows += [(i, int(j), *(float(sc[g][q, 0]) for g in TURN_GOAL)) for q, j in enumerate(keep)]
        tick(f"전환 기준 {(i + 1) * len(R):,} / {len(R) ** 2:,}", (_t.time() - t0) * (len(R) / (i + 1) - 1))
    if not rows:
        raise ValueError("조건에 맞는 기준이 없어요. '장이 이어져야 하는 기간'을 줄이거나 더 긴 기간을 골라 주세요.")
    top = {}
    for q, g in enumerate(TURN_GOAL):
        # 상승장 목표는 상승장에서 벌고, 하락장 목표는 하락장에서 잃은 것(점수 > 0)만 의미가 있음
        top[g] = [(R[x[0]], R[x[1]], x[2 + q]) for x in sorted(rows, key=lambda x: -x[2 + q])[:top_n]]
    if progress:
        progress(1.0, f"완료 · {_fmt_sec(_t.time() - t0)} 걸림")
    det = {g: [turn_detail(df, u, d, start=start, base=base) for u, d, _ in v] for g, v in top.items()}
    return {"top": det, "luck": {g: float((best[g] >= best[g][0] * (1 - 1e-6)).mean()) for g in TURN_GOAL},
            "n_all": len(R) ** 2, "n_ok": len(rows), "raw": df, "start": days[0], "days": days, "min_len": min_len,
            "bh": det["z"][0]["bh"], "bh_mdd": det["z"][0]["bh_mdd"],
            "per": f"{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}", "secs": _t.time() - t0}

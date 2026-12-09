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


def run(df: pd.DataFrame, techs: list[tuple[str, dict]], *, start, max_size: int = 3, sort: str = "ret",
        min_trades: int = 5, fractional: bool = False, costs: dict | None = None, progress=None) -> dict:
    costs = costs or DEFAULT_COSTS
    idx = df.index
    lo = int(idx.searchsorted(pd.Timestamp(start)))
    days = idx[lo:]
    T = len(days)
    if T < 60:
        raise ValueError("실험 기간 데이터가 너무 적어요.")
    n = len(techs)

    # 1) 기법별 의견 (보유 중 = 매수 의견)
    Hm = np.zeros((T, n), bool)
    for j, (_, s) in enumerate(techs):
        if progress:
            progress(0.15 * j / n, f"기법 {LETTERS[j]} 계산 중…")
        Hm[:, j] = bt.run(df, s, start=days[0], fractional=fractional)["held"].to_numpy(bool)
    # 기법은 오늘 종가에 정한 대로 내일 시가부터 보유하므로, '오늘 종가 시점의 의견' = 내일 보유 여부
    Hm = np.vstack([Hm[1:], Hm[-1:]])

    # 2) 매수 규칙·매도 규칙 신호 (규칙 × 날짜)
    R = rules(n, max_size)
    buyM = np.stack([Hm[:, list(g)].sum(1) >= k for g, k in R])          # 매수 의견 k개 이상
    sellM = np.stack([(~Hm[:, list(g)]).sum(1) >= k for g, k in R])      # 매도 의견 k개 이상
    nb = len(R)
    O = df["Open"].to_numpy(float)[lo:]
    C = df["Close"].to_numpy(float)[lo:]
    cb, cs = (1 + costs["slip"] / 100) * (1 + costs["fee"] / 100), (1 - costs["slip"] / 100) * (1 - (costs["fee"] + costs["tax"]) / 100)

    # 3) 모든 (매수 규칙, 매도 규칙) 쌍을 한꺼번에 날짜 순으로 진행
    shape = (nb, nb)
    f32 = np.float32
    pos = np.zeros(shape, bool)
    entry = np.ones(shape, f32)
    closed = np.ones(shape, f32)
    ntr = np.zeros(shape, np.int32)
    nwin = np.zeros(shape, np.int32)
    held = np.zeros(shape, np.int32)
    peak = np.ones(shape, f32)
    mdd = np.zeros(shape, f32)
    O32, C32 = O.astype(f32), C.astype(f32)
    cb, cs = f32(cb), f32(cs)
    step = max(T // 40, 1)
    for d in range(T - 1):
        if progress and d % step == 0:
            progress(0.15 + 0.8 * d / T, f"조합 {nb * nb:,}개 계산 중… {days[d]:%Y-%m}")
        b = buyM[:, d][:, None]
        s_ = sellM[:, d][None, :]
        px = O32[d + 1]
        ex_ = pos & s_
        if ex_.any():
            mult = px * cs / (entry * cb)
            closed = np.where(ex_, closed * mult, closed)
            ntr += ex_
            nwin += ex_ & (mult > 1)
        en = ~pos & b
        entry = np.where(en, px, entry)
        pos = (pos & ~ex_) | en
        held += pos
        cur = closed * np.where(pos, C32[d + 1] * cs / (entry * cb), f32(1))
        np.maximum(peak, cur, out=peak)
        np.minimum(mdd, cur / peak - 1, out=mdd)
    final = closed * np.where(pos, C[-1] * cs / (entry * cb), 1.0)
    ret = final - 1
    win = np.where(ntr > 0, nwin / np.maximum(ntr, 1), np.nan)
    expo = held / max(T - 1, 1)

    # 4) 순위
    flat_ret = ret.ravel()
    if sort == "win":
        key = np.where(ntr.ravel() >= min_trades, np.nan_to_num(win.ravel(), nan=-1), -2)
        order = np.lexsort((-flat_ret, -key))
    else:
        order = np.argsort(-flat_ret, kind="stable")
    top = []
    for f in order[:30]:
        i, j = divmod(int(f), nb)
        top.append({"buy": rule_label(*R[i], "buy"), "sell": rule_label(*R[j], "sell"), "bi": i, "si": j,
                    "ret": float(ret[i, j]), "win": None if np.isnan(win[i, j]) else float(win[i, j]),
                    "n": int(ntr[i, j]), "mdd": float(mdd[i, j]), "expo": float(expo[i, j]),
                    "single": len(R[i][0]) == 1 and R[i][0] == R[j][0]})
    # 기법 단독 결과 (A 매수 의견 / A 매도 의견)
    singles = []
    for j in range(n):
        ri = R.index(((j,), 1))
        singles.append({"tech": LETTERS[j], "ret": float(ret[ri, ri]),
                        "win": None if np.isnan(win[ri, ri]) else float(win[ri, ri]), "n": int(ntr[ri, ri])})

    # 5) 1등 조합을 엔진으로 다시 계산 (자세한 결과·차트용)
    best = top[0]
    bser = pd.Series(buyM[best["bi"]], index=days)
    sser = pd.Series(sellM[best["si"]], index=days)
    exact = bt.run(df, signal_strategy(df, bser, sser, costs), start=days[0], fractional=fractional)
    hold = exact["stats"]["평균보유일"] or 20
    if progress:
        progress(1.0, "완료")
    return {
        "top": top, "singles": singles, "n_cand": nb * nb, "n_rules": nb, "letters": [LETTERS[j] for j in range(n)],
        "per": f"{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}", "bh": float(C[-1] / C[0] - 1),
        "rand_win": random_win(O, hold, costs), "rand_hold": int(round(hold)),
        "best_exact": exact, "best_sig": (bser, sser), "sort": sort, "min_trades": min_trades,
    }

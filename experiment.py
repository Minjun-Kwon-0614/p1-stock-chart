"""실험 (r20): 여러 기법과 그 조합을 한 종목에 돌려, 학습 구간에서 고른 결과가 검증 구간에서도 버티는지 본다.

방식
- 기간을 앞(학습)·뒤(검증)로 나눔. 순위는 학습 구간 성적으로 매기고, 검증 구간 성적은 '처음 보는 기간' 확인용
- 기법 하나: 그 기법 설정 그대로 엔진(backtest.run)에 돌림
- 조합: 각 기법이 '보유 중'인 날을 계산해서
    모두(AND) = 고른 기법이 모두 보유 중인 날만 보유, 하나라도(OR) = 하나라도 보유 중이면 보유
  보유 시작·끝을 신호로 바꿔 같은 엔진(다음 날 시가 체결, 수수료·세금·슬리피지)으로 돌림. 조합에는 손절·익절을 따로 두지 않음
  (각 기법 안의 손절은 그 기법의 보유 여부에 이미 반영됨)
- 무작위 기준: 검증 구간에서 아무 날이나 사서 같은 기간 들고 있었을 때 이긴 비율
"""
from __future__ import annotations

import itertools
import string

import numpy as np
import pandas as pd

import backtest as bt

LETTERS = string.ascii_uppercase
MODE_NAME = {"and": "모두", "or": "하나라도"}


def _combo_strategy(df: pd.DataFrame, state: pd.Series, costs: dict) -> dict:
    st_ = state.reindex(df.index).fillna(False).astype(bool)
    nxt = st_.shift(-1, fill_value=False)           # 오늘 신호 → 내일 시가부터 보유
    return {"_sig": (nxt, ~nxt), "buy": {"conds": []}, "sell": {"conds": []},
            "stop": 0, "take": 0, "max_hold": 0, "fill": "next_open", "capital": 10_000_000,
            "size_mode": "all", "fee": costs["fee"], "tax": costs["tax"], "slip": costs["slip"]}


def _brief(r: dict) -> dict:
    s = r["stats"]
    return {"ret": float(s["총수익률"]), "mdd": float(s["최대낙폭"]), "n": int(s["거래횟수"]),
            "win": s["승률"], "hold": s["평균보유일"], "bh": float(s["단순보유"]), "per": s["기간"],
            "expo": float(s["보유비중"])}


def random_win(df: pd.DataFrame, a, b, hold: int, costs: dict) -> float | None:
    """a~b 구간에서 아무 날이나 시가에 사서 hold 거래일 뒤 시가에 팔았을 때 이긴 비율 (비용 포함)."""
    O = df.loc[a:b, "Open"].to_numpy(float)
    hold = max(int(round(hold or 1)), 1)
    if len(O) <= hold + 1:
        return None
    buy = O[:-hold] * (1 + costs["slip"] / 100) * (1 + costs["fee"] / 100)
    sell = O[hold:] * (1 - costs["slip"] / 100) * (1 - (costs["fee"] + costs["tax"]) / 100)
    return float(np.mean(sell > buy))


def run(df: pd.DataFrame, techs: list[tuple[str, dict]], *, start, split: float = 0.7, maxk: int = 2,
        modes=("and", "or"), fractional: bool = False, costs: dict | None = None, progress=None) -> dict:
    """techs: [(이름, 실행용 설정)] 최대 10개. start: 실험 시작일. split: 학습 비율."""
    costs = costs or {"fee": 0.015, "tax": 0.20, "slip": 0.05}
    idx = df.index
    lo = int(idx.searchsorted(pd.Timestamp(start)))
    days = idx[lo:]
    if len(days) < 120:
        raise ValueError("실험 기간 데이터가 너무 적어요 (최소 약 6개월).")
    cut = int(len(days) * split)
    tr_a, tr_b, te_a = days[0], days[cut - 1], days[cut]
    letters = {name: LETTERS[i] for i, (name, _) in enumerate(techs)}

    # 1) 기법별 '보유 중' 날짜 (전체 실험 기간)
    held = {}
    for name, s in techs:
        held[name] = bt.run(df, s, start=tr_a, fractional=fractional)["held"]
    H = pd.DataFrame(held).fillna(False).astype(bool)

    # 2) 후보 목록: 단독 + 조합
    cands = [(letters[n], "단독", (n,)) for n, _ in techs]
    names = [n for n, _ in techs]
    for k in range(2, min(maxk, len(names)) + 1):
        for mode in modes:
            for grp in itertools.combinations(names, k):
                cands.append(("+".join(letters[g] for g in grp) + f" ({MODE_NAME[mode]})", mode, grp))

    spec = dict(techs)
    rows = []
    for j, (label, mode, grp) in enumerate(cands):
        if progress:
            progress(j / len(cands), f"{j + 1}/{len(cands)} {label}")
        if mode == "단독":
            s = spec[grp[0]]
        else:
            state = H[list(grp)].all(axis=1) if mode == "and" else H[list(grp)].any(axis=1)
            s = _combo_strategy(df, state, costs)
        try:
            tr = _brief(bt.run(df, s, start=tr_a, end=tr_b, fractional=fractional))
            te = _brief(bt.run(df, s, start=te_a, fractional=fractional))
        except Exception:
            continue
        rows.append({"label": label, "mode": mode, "members": grp, "k": len(grp), "train": tr, "test": te})
    if not rows:
        raise ValueError("계산된 결과가 없어요.")
    rows.sort(key=lambda r: r["train"]["ret"], reverse=True)
    for i, r in enumerate(rows):
        r["train_rank"] = i + 1
    for i, r in enumerate(sorted(rows, key=lambda r: r["test"]["ret"], reverse=True)):
        r["test_rank"] = i + 1
    best = rows[0]
    hold = best["test"]["hold"] or best["train"]["hold"] or 20
    return {
        "rows": rows, "letters": letters, "n": len(rows),
        "train_per": f"{tr_a:%Y-%m-%d} ~ {tr_b:%Y-%m-%d}", "test_per": f"{te_a:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}",
        "bh_train": float(df["Close"].loc[tr_b] / df["Close"].loc[tr_a] - 1),
        "bh_test": float(df["Close"].iloc[-1] / df["Close"].loc[te_a] - 1),
        "rand_win": random_win(df, te_a, days[-1], hold, costs), "rand_hold": int(round(hold)),
    }

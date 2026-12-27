"""큰 장 찾기 (r40): 지나고 보니 컸던 상승장·하락장을 얼마나 잡았는지로 전환 신호를 비교한다.

- 큰 장(정답지): 저점에서 up 이상 오른 구간 / 고점에서 down 이상 내린 구간이 번갈아 나옴. 채점에만 쓰고 신호에는 쓰지 않는다.
- 신호: 그날 종가까지의 값으로만 판단 → 다음 날 시가부터 보유.
- 상승 포착 = 큰 상승장의 상승폭(로그) 중 보유하며 얻은 비율(비용 뺌), 하락 회피 = 큰 하락장의 하락폭 중 피한 비율. 큰 장마다 같은 무게.
- 점수 = 상승 포착 + 하락 회피 − 100%. 계속 보유해도, 계속 쉬어도 0점. 완벽하면 100점.
"""
from __future__ import annotations

import ctypes as ct
import os
import time
from itertools import combinations

import numpy as np
import pandas as pd

import experiment as ex

UPS = (0.5, 0.7, 1.0, 1.5, 2.0)
DOWNS = (0.3, 0.35, 0.4, 0.45, 0.5)
DEFS = [(u, d) for u in UPS for d in DOWNS]
BASE = DEFS.index((1.0, 0.4))
WARM, N_SHIFT, CAUGHT = 270, 100, 0.5

# 조건 이름표 → (묶음, 상승장 시작 쪽 설명, 하락장 시작 쪽 설명). 한 규칙에 같은 묶음은 하나만
COND = {
    "r20": ("오른폭", "1년 저점보다 20% 이상 오름", "1년 고점보다 20% 이상 내림"),
    "r30": ("오른폭", "1년 저점보다 30% 이상 오름", "1년 고점보다 30% 이상 내림"),
    "r40": ("오른폭", "1년 저점보다 40% 이상 오름", "1년 고점보다 40% 이상 내림"),
    "deep1": ("바닥", "1년 고점보다 30% 이상 싼 상태", "1년 저점보다 50% 이상 비싼 상태"),
    "deep2": ("바닥", "1년 고점보다 40% 이상 싼 상태", "1년 저점보다 100% 이상 비싼 상태"),
    "deep3": ("바닥", "1년 고점보다 50% 이상 싼 상태", "1년 저점보다 150% 이상 비싼 상태"),
    "far1": ("거리", "224일선보다 15% 이상 아래", "224일선보다 25% 이상 위"),
    "far2": ("거리", "224일선보다 25% 이상 아래", "224일선보다 50% 이상 위"),
    "calm1": ("멈춤", "40일 동안 새 저점 없음", "40일 동안 새 고점 없음"),
    "calm2": ("멈춤", "80일 동안 새 저점 없음", "80일 동안 새 고점 없음"),
    "new": ("신고가", "최근 20일 안에 1년 신고가", "최근 20일 안에 1년 신저가"),
    "c60": ("60일선", "종가가 60일선 위", "종가가 60일선 아래"),
    "c224": ("긴 선", "종가가 224일선 위", "종가가 224일선 아래"),
    "c2": ("긴 선", "종가가 112·224일선 모두 위", "종가가 112·224일선 모두 아래"),
    "order": ("배치", "112일선이 224일선 위", "112일선이 224일선 아래"),
    "slope": ("방향", "224일선이 오르는 중", "224일선이 내리는 중"),
    "v2": ("거래량", "최근 20일 안에 거래량 2배로 오른 날", "최근 20일 안에 거래량 2배로 내린 날"),
    "v3": ("거래량", "최근 20일 안에 거래량 3배로 오른 날", "최근 20일 안에 거래량 3배로 내린 날"),
}
GOAL = {"both": "둘 다", "up": "상승장 놓치지 않기", "down": "하락장 피하기"}


def _load():
    try:
        fn = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p1turn_v1.so")).p1_turn
        fn.restype = None
        fn.argtypes = [ct.c_void_p] * 2 + [ct.c_int32] + [ct.c_void_p] * 2 + [ct.c_int64, ct.c_int32] + [ct.c_void_p] * 4
        return fn
    except Exception:
        return None


FAST = _load()


def rules(size: int) -> list[tuple[str, ...]]:
    return [c for n in range(1, size + 1) for c in combinations(COND, n) if len({COND[k][0] for k in c}) == n]


def label(rule, up: bool) -> str:
    return " + ".join(COND[k][1 if up else 2] for k in rule)


def def_label(k: int) -> str:
    return f"+{DEFS[k][0] * 100:.0f}% / −{DEFS[k][1] * 100:.0f}%"


def conds(df: pd.DataFrame) -> tuple[dict, dict]:
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    lo, hi = c.rolling(250).min(), c.rolling(250).max()
    a60, a, b = c.rolling(60).mean(), c.rolling(112).mean(), c.rolling(224).mean()
    vr, ch = v / v.rolling(60).mean().shift(1), c.diff()
    rec = lambda s: s.astype(float).rolling(20, min_periods=1).max() > 0
    # 새 1년 저점(고점)이 나온 지 며칠 됐나
    ago = lambda s: pd.Series(np.arange(len(s)), s.index) - pd.Series(np.where(s, np.arange(len(s)), np.nan), s.index).ffill()
    dl, dh = ago(c <= lo), ago(c >= hi)
    U = {"r20": c >= lo * 1.2, "r30": c >= lo * 1.3, "r40": c >= lo * 1.4, "deep1": c <= hi * 0.7, "deep2": c <= hi * 0.6, "deep3": c <= hi * 0.5,
         "far1": c <= b * 0.85, "far2": c <= b * 0.75, "calm1": dl >= 40, "calm2": dl >= 80, "new": rec(c > h.rolling(250).max().shift(1)),
         "c60": c > a60, "c224": c > b, "c2": (c > a) & (c > b), "order": a > b, "slope": b > b.shift(20),
         "v2": rec((vr >= 2) & (ch > 0)), "v3": rec((vr >= 3) & (ch > 0))}
    D = {"r20": c <= hi * 0.8, "r30": c <= hi * 0.7, "r40": c <= hi * 0.6, "deep1": c >= lo * 1.5, "deep2": c >= lo * 2, "deep3": c >= lo * 2.5,
         "far1": c >= b * 1.25, "far2": c >= b * 1.5, "calm1": dh >= 40, "calm2": dh >= 80, "new": rec(c < l.rolling(250).min().shift(1)),
         "c60": c < a60, "c224": c < b, "c2": (c < a) & (c < b), "order": a < b, "slope": b < b.shift(20),
         "v2": rec((vr >= 2) & (ch < 0)), "v3": rec((vr >= 3) & (ch < 0))}
    return {k: x.to_numpy(bool) for k, x in U.items()}, {k: x.to_numpy(bool) for k, x in D.items()}


def legs(C: np.ndarray, up: float, down: float) -> list[tuple[int, int, bool]]:
    """(시작 위치, 끝 위치, 상승장인가). 마지막 장은 지금까지의 최고(최저)점까지"""
    out, st, lo, hi = [], 0, 0, 0
    for t in range(1, len(C)):
        if st >= 0 and C[t] > C[hi]:
            hi = t
        if st <= 0 and C[t] < C[lo]:
            lo = t
        if st >= 0 and C[t] <= C[hi] * (1 - down):          # 고점에서 down 이상 내림 → 상승장 끝
            if st > 0:
                out.append((lo, hi, True))
            st, lo = -1, t
        elif st <= 0 and C[t] >= C[lo] * (1 + up):          # 저점에서 up 이상 오름 → 하락장 끝
            if st < 0:
                out.append((hi, lo, False))
            st, hi = 1, t
    if st > 0:
        out.append((lo, hi, True))
    if st < 0:
        out.append((hi, lo, False))
    return out


def prepare(df: pd.DataFrame, start, only: int | None = None, warm: int = WARM, with_conds: bool = True) -> dict | None:
    """종목 하나: 조건·움직임·25가지 정의의 큰 장. 기간이 너무 짧으면 None"""
    lo = max(int(df.index.searchsorted(pd.Timestamp(start))), warm)
    if len(df) - lo < 250:
        return None
    U, D = conds(df) if with_conds else ({}, {})
    O, C = df["Open"].to_numpy(float)[lo:], df["Close"].to_numpy(float)[lo:]
    if not (np.all(O > 0) and np.all(C > 0)):
        O, C = [pd.Series(np.where(x > 0, x, np.nan)).ffill().bfill().to_numpy() for x in (O, C)]
    r = np.log(np.append(O[2:], C[-1]) / O[1:])
    L = []
    for q, (u, d) in enumerate(DEFS):
        g = []
        if only is not None and q != only:
            L.append(g)
            continue
        for a, b, w in legs(C, u, d):
            m = float(r[a:b].sum())
            if b > a and (m > 0.05 if w else m < -0.05):
                g.append((a, b, w, m))
        L.append(g)
    return {"U": {k: x[lo:-1] for k, x in U.items()}, "D": {k: x[lo:-1] for k, x in D.items()}, "r": r, "legs": L, "days": df.index[lo:], "C": C, "lo": lo}


def _next(M: np.ndarray) -> np.ndarray:
    T = M.shape[1]
    x = np.where(M, np.arange(T), T)
    return np.concatenate([np.minimum.accumulate(x[:, ::-1], axis=1)[:, ::-1], np.full((len(M), 1), T)], axis=1).astype(np.int16)


def _and(X: dict, R: list) -> np.ndarray:
    return np.array([np.logical_and.reduce([X[k] for k in c]) for c in R])


def _cost() -> float:
    k = ex.DEFAULT_COSTS
    return float(np.log((1 - (k["fee"] + k["slip"] + k["tax"]) / 100) * (1 - (k["fee"] + k["slip"]) / 100)))


def _weights(P: list[dict], rng) -> tuple[list, np.ndarray]:
    """종목마다 날짜 x 열 무게. 열 = 상승 포착 25 + 하락 맞음 25 + (평균 점수를 밀어 놓은 것) N_SHIFT"""
    n = np.array([[sum(g[2] == w for p in P for g in p["legs"][k]) for k in range(len(DEFS))] for w in (True, False)])
    both = (n[0] > 0) & (n[1] > 0)
    W, cost = [], _cost()
    far = max(len(p["r"]) for p in P)
    shift = rng.integers(far // 20 + 1, far - far // 20, N_SHIFT)      # 모든 종목을 같은 날수만큼 밀어서, 함께 오르내리는 성질을 남김
    for p in P:
        T, K = len(p["r"]), len(DEFS)
        g, e = np.zeros((T, 2 * K)), np.zeros((T, 2 * K))
        for k in range(K):
            for a, b, w, m in p["legs"][k]:
                col, q = (k, 1 / (n[0, k] * m)) if w else (K + k, 1 / (n[1, k] * m))
                g[a:b, col] = p["r"][a:b] * q                     # 하락장: 내린 날 보유하면 +(맞은 만큼)
                e[a:b, col] = cost * q
        s, se = (g[:, :K] - g[:, K:])[:, both].mean(1), (e[:, :K] - e[:, K:])[:, both].mean(1)
        roll = lambda x: np.stack([np.roll(x, -int(q)) for q in shift], 1)
        g, e = np.hstack([g, roll(s)]), np.hstack([e, roll(se)])
        W.append((np.vstack([np.zeros(g.shape[1]), np.cumsum(g, 0)]).astype(np.float32), e.astype(np.float32)))
    return W, n


def _scan(P, W, RU, RD, pu, pd_, step=None):
    K = W[0][0].shape[1]
    out, cnt = np.zeros((len(pu), K), np.float32), np.zeros((len(pu), 3), np.int32)
    pu, pd_ = np.ascontiguousarray(pu, np.int32), np.ascontiguousarray(pd_, np.int32)
    for q, (p, (G, E)) in enumerate(zip(P, W)):
        MU, MD = _and(p["U"], RU), _and(p["D"], RD)
        T = MU.shape[1]
        size = 4000
        if FAST:
            NU, ND = _next(MU), _next(MD)
        for a in range(0, len(pu), size):
            b = min(a + size, len(pu))
            if FAST:
                o, c = np.zeros((b - a, K), np.float32), np.zeros((b - a, 3), np.int32)
                x, y = pu[a:b].copy(), pd_[a:b].copy()
                FAST(NU.ctypes.data, ND.ctypes.data, T, x.ctypes.data, y.ctypes.data, b - a, K, G.ctypes.data, E.ctypes.data, o.ctypes.data, c.ctypes.data)
                out[a:b] += o
                cnt[a:b] += c
            else:
                for m in range(a, b):
                    s = _state(MU[pu[m]], MD[pd_[m]])
                    for i, j in _phases(s):
                        out[m] += G[j] - G[i] + E[i]
                    cnt[m] += _count(s)
            if step:
                step((q + b / len(pu)) / len(P))
    return out, cnt


def _state(u: np.ndarray, d: np.ndarray) -> np.ndarray:
    return ex._fill((u & ~d).astype(np.int8) - (d & ~u).astype(np.int8))


def _phases(s: np.ndarray, v: int = 1) -> list[tuple[int, int]]:
    x = np.diff(np.r_[0, (s == v).astype(np.int8), 0])
    return list(zip(np.flatnonzero(x > 0).tolist(), np.flatnonzero(x < 0).tolist()))


def _count(s):
    return np.array([len(_phases(s, 1)), len(_phases(s, -1)), int((s != 0).sum())], np.int32)


def run(data: list[tuple], *, start_of, min_len: int = 60, progress=None) -> dict:
    """data = [(이름, 가격표)]. start_of(가격표) = 시작 날짜. 2개까지 섞은 규칙을 모두 짝짓고, 잘된 쪽에는 3개 섞은 규칙도 모두 붙여 본다."""
    t0 = time.time()
    P, names = [], []
    for n, d in data:
        p = prepare(d, start_of(d))
        if p:
            P.append(p)
            names.append(n)
    if not P:
        raise ValueError("처음 270일쯤은 조건 계산에 쓰여서, 남는 기간이 1년도 안 돼요. 더 긴 기간을 골라 주세요.")
    W, n = _weights(P, np.random.default_rng(7))
    K = len(DEFS)
    use = (n[0] > 0) & (n[1] > 0)
    if not use.any():
        raise ValueError("이 기간에는 큰 상승장과 큰 하락장이 함께 나온 적이 없어요. 더 긴 기간이나 여러 종목을 골라 주세요.")
    tick = ex._Clock(progress, 15)
    left = lambda f: (time.time() - t0) * (1 / max(f, 0.02) - 1)
    R3 = rules(3)                                                     # 앞쪽이 1~2개 섞은 규칙
    m2 = len(rules(2))
    pu, pd_ = [x.ravel() for x in np.meshgrid(np.arange(m2), np.arange(m2), indexing="ij")]
    total = m2 * m2 + 40 * (len(R3) - m2)
    f1 = m2 * m2 / total
    o1, c1 = _scan(P, W, R3[:m2], R3[:m2], pu, pd_, lambda f: tick(f"1단계 · 기준 {len(pu):,}개", left(f * f1)))

    def ok_(c):
        return (c[:, 0] >= 3) & (c[:, 1] >= 3) & (c[:, 2] >= min_len * (c[:, 0] + c[:, 1]))
    avg = lambda o: (o[:, :K] - o[:, K:2 * K])[:, use].mean(1)
    s1 = np.where(ok_(c1), avg(o1), -np.inf)
    order = np.argsort(-s1)
    pick = lambda x: list(dict.fromkeys(x[order[:3000]].tolist()))[:20]
    ku, kd = pick(pu), pick(pd_)
    ext = np.arange(m2, len(R3))
    qu = np.r_[np.repeat(ext, len(kd)), np.repeat(ku, len(ext))]
    qd = np.r_[np.tile(kd, len(ext)), np.tile(ext, len(ku))]
    o2, c2 = _scan(P, W, R3, R3, qu, qd, lambda f: tick(f"2단계 · 기준 {len(qu):,}개", left(f1 + f * (1 - f1))))
    o, c, pu, pd_ = np.vstack([o1, o2]), np.vstack([c1, c2]), np.r_[pu, qu], np.r_[pd_, qd]
    good = np.flatnonzero(ok_(c))
    if not len(good):
        raise ValueError("조건에 맞는 기준이 없어요. '장이 이어져야 하는 기간'을 줄이거나 더 긴 기간을 골라 주세요.")
    o, c, pu, pd_ = o[good], c[good], pu[good], pd_[good]
    cap, avoid = o[:, :K].copy(), 1 - o[:, K:2 * K]
    score = avg(o)
    top = o[:, 2 * K:].max(0)                                         # 밀어 놓은 경우마다의 1등
    luck = float((1 + (top >= score.max()).sum()) / (1 + N_SHIFT))
    # 함께 움직이는 무작위 주가 150묶음에서 5%·20%·29% 이하가 실제로는 6%·35%·50% 나왔다 → 그만큼 보정
    luck = float(np.interp(luck, [0, 0.05, 0.2, 0.29, 1], [0, 0.06, 0.35, 0.5, 1]))
    if progress:
        progress(1.0, f"완료 · {ex._fmt_sec(time.time() - t0)} 걸림")
    return {"R": R3, "pu": pu, "pd": pd_, "cap": cap, "avoid": avoid, "cnt": c, "use": use, "n": n, "luck": luck, "names": names,
            "n_all": len(o1) + len(o2), "n_ok": len(good), "min_len": min_len, "secs": time.time() - t0,
            "per": f"{min(p['days'][0] for p in P):%Y-%m-%d} ~ {max(p['days'][-1] for p in P):%Y-%m-%d}"}


def values(res: dict, k: int | None) -> tuple[np.ndarray, np.ndarray]:
    """기준마다 (상승 포착, 하락 회피). k=None이면 쓸 수 있는 정의 전체의 평균"""
    return (res["cap"][:, k], res["avoid"][:, k]) if k is not None else (res["cap"][:, res["use"]].mean(1), res["avoid"][:, res["use"]].mean(1))


def best(res: dict, k: int | None, goal: str = "both", top_n: int = 15) -> list[int]:
    """목표별 순위. 한쪽만 볼 때도 다른 쪽이 30%는 되어야 함 (계속 보유·계속 쉬기가 1등이 되지 않게)"""
    a, b = values(res, k)
    s = {"both": a + b - 1, "up": np.where(b >= 0.3, a, -9), "down": np.where(a >= 0.3, b, -9)}[goal]
    out, seen = [], set()
    for i in np.argsort(-s, kind="stable")[:600]:
        key = (round(float(a[i]), 4), round(float(b[i]), 4), int(res["cnt"][i, 0]))
        if s[i] > -9 and key not in seen:                             # 판단이 똑같은 기준은 하나만
            seen.add(key)
            out.append(int(i))
        if len(out) == top_n:
            break
    return out


def report(df: pd.DataFrame, up, down, k: int, start) -> dict | None:
    """종목 하나에서 기준 하나의 성적: 큰 장마다 언제 알았고 얼마나 잡았는지"""
    p = prepare(df, start, k)
    if not p:
        return None
    return _report(p, _state(np.logical_and.reduce([p["U"][x] for x in up]), np.logical_and.reduce([p["D"][x] for x in down])), k)


def _report(p: dict, s: np.ndarray, k: int) -> dict:
    r, C, days, cost = p["r"], p["C"], p["days"], _cost()
    x = np.where(s > 0, r, 0.0)
    ph = _phases(s)
    for a, _ in ph:
        x[a] += cost
    rows = []
    for a, b, w, m in p["legs"][k]:
        hit = np.flatnonzero((s[a:b] > 0) if w else (s[a:b] <= 0))
        t = a + int(hit[0]) if len(hit) else None
        got = float(x[a:b].sum() / m)
        rows.append({"up": w, "from": days[a], "to": days[b], "move": float(C[b] / C[a] - 1), "last": b >= len(C) - 1 or (a, b, w, m) == p["legs"][k][-1],
                     "seen": None if t is None else days[t], "late": None if t is None else float(C[t] / C[a] - 1), "early": t == a,
                     "price": None if t is None else float(C[t]), "p0": float(C[a]), "p1": float(C[b]), "got": got if w else 1 - got})
    mdd = lambda y: float(np.expm1(np.r_[0, np.cumsum(y)] - np.maximum.accumulate(np.r_[0, np.cumsum(y)])).min())
    lose = [float(np.expm1(x[a:b].sum())) for a, b in ph if x[a:b].sum() < 0 and b < len(s)]
    marks = [(days[a], s[a] > 0) for a in np.r_[0, np.flatnonzero(np.diff(s)) + 1] if s[a] != 0]
    U, D = [q for q in rows if q["up"]], [q for q in rows if not q["up"]]
    return {"legs": rows, "marks": marks, "buys": len(ph), "false": len(lose), "false_avg": float(np.mean(lose)) if lose else None,
            "up_n": len(U), "up_hit": sum(q["got"] >= CAUGHT for q in U), "cap": float(np.mean([q["got"] for q in U])) if U else None,
            "dn_n": len(D), "dn_hit": sum(q["got"] >= CAUGHT for q in D), "avoid": float(np.mean([q["got"] for q in D])) if D else None,
            "late": float(np.median([q["late"] for q in U if q["late"] is not None])) if any(q["late"] is not None for q in U) else None,
            "ret": float(np.expm1(x.sum())), "mdd": mdd(x), "bh": float(np.expm1(r.sum())), "bh_mdd": mdd(r), "start": days[0]}


# ================================================================ 골든크로스 / 정배열·역배열 (r41): 두 이평선 숫자를 112·224 근처에서 바꿔 비교
MA_A = (67, 82, 97, 112, 127, 142, 157)
MA_B = (164, 184, 204, 224, 244, 264, 284)
MA_MID = (3, 3)
MA_WARM = 290
MA_KIND = {"golden": "골든크로스", "align": "정배열·역배열"}


def ma_state(close: pd.Series, kind: str, a: int, b: int) -> np.ndarray:
    """그날 종가까지로 내린 판단. 1 상승장, −1 하락장, 0 아직 모름
    golden: a일선이 b일선 위 = 상승장(골든크로스 이후), 아래 = 하락장(데드크로스 이후)
    align: 종가 > a일선 > b일선 = 상승장, 종가 < a일선 < b일선 = 하락장, 그 밖에는 직전 판단 유지"""
    x, y = close.rolling(a).mean().to_numpy(), close.rolling(b).mean().to_numpy()
    c = close.to_numpy(float)
    with np.errstate(invalid="ignore"):
        u, d = (x > y, x < y) if kind == "golden" else ((c > x) & (x > y), (c < x) & (x < y))
    return _state(u, d)


def run_ma(data: list[tuple], *, start_of, progress=None) -> dict:
    """방식 2가지 x 숫자 49가지. 점수는 큰 장 정의 25가지의 평균"""
    t0 = time.time()
    P, names, closes = [], [], []
    for n, d in data:
        p = prepare(d, start_of(d), warm=MA_WARM, with_conds=False)
        if p:
            P.append(p)
            names.append(n)
            closes.append(d["Close"])
    if not P:
        raise ValueError(f"처음 {MA_WARM}일은 이평선 계산에 쓰여서, 남는 기간이 1년도 안 돼요. 더 긴 기간을 골라 주세요.")
    W, n = _weights(P, np.random.default_rng(7))
    K, use = len(DEFS), (n[0] > 0) & (n[1] > 0)
    if not use.any():
        raise ValueError("이 기간에는 큰 상승장과 큰 하락장이 함께 나온 적이 없어요. 더 긴 기간을 골라 주세요.")
    keys = [(kind, i, j) for kind in MA_KIND for i in range(len(MA_A)) for j in range(len(MA_B))]
    out, cnt = np.zeros((len(keys), W[0][0].shape[1])), np.zeros((len(keys), 3), int)
    tick = ex._Clock(progress, 0.3 * len(P))
    for q, (p, c, (G, E)) in enumerate(zip(P, closes, W)):
        for m, (kind, i, j) in enumerate(keys):
            s = ma_state(c, kind, MA_A[i], MA_B[j])[p["lo"]:-1]
            for a, b in _phases(s):
                out[m] += G[b] - G[a] + E[a]
            cnt[m] += _count(s)
        f = (q + 1) / len(P)
        tick(f"{names[q]} {q + 1}/{len(P)}", (time.time() - t0) * (1 / f - 1))
    cap, avoid = out[:, :K][:, use].mean(1), 1 - out[:, K:2 * K][:, use].mean(1)
    score, top = cap + avoid - 1, out[:, 2 * K:].max(0)
    cells = {k: {"cap": float(cap[m]), "avoid": float(avoid[m]), "score": float(score[m]), "buys": int(cnt[m, 0]),
                 "len": float(cnt[m, 2] / max(cnt[m, 0] + cnt[m, 1], 1)),
                 "span": tuple(float(f(out[m, :K][use] - out[m, K:2 * K][use])) for f in (np.min, np.max))} for m, k in enumerate(keys)}
    best_ = {}
    for kind in MA_KIND:
        for i in range(len(MA_A)):
            for j in range(len(MA_B)):
                cells[(kind, i, j)]["around"] = float(np.median([cells[(kind, x, y)]["score"] for x in range(i - 1, i + 2) for y in range(j - 1, j + 2)
                                                                 if (kind, x, y) in cells]))
        best_[kind] = max(((i, j) for k_, i, j in cells if k_ == kind), key=lambda t: (cells[(kind, *t)]["around"], cells[(kind, *t)]["score"]))
    return {"cells": cells, "best": best_, "luck": float((1 + (top >= score.max()).sum()) / (1 + N_SHIFT)), "n": n, "use": use, "names": names,
            "per": f"{min(p['days'][0] for p in P):%Y-%m-%d} ~ {max(p['days'][-1] for p in P):%Y-%m-%d}", "secs": time.time() - t0}


def ma_report(df: pd.DataFrame, kind: str, a: int, b: int, k: int, start) -> dict | None:
    p = prepare(df, start, k, warm=MA_WARM, with_conds=False)
    return _report(p, ma_state(df["Close"], kind, a, b)[p["lo"]:-1], k) if p else None

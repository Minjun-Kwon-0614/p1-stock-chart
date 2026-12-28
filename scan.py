"""종목검색 (r42): 시장 전체에서 조건에 맞는 종목 찾기.

- 검색은 서버의 별도 작업(Job)으로 돌아서, 폰 화면이 꺼지거나 새로고침해도 계속된다.
- 종목마다 조건을 재는 데 필요한 숫자만 남기고 가격표는 버린다 (서버 메모리 절약, 세부 조건은 다시 검색하지 않고 바꿈).

역매공파 = 역배열 · 매집봉 · 공구리 · 파란점선. 공식 수식은 공개돼 있지 않아 공개 자료를 바탕으로 이렇게 정했다:
  역: 112일선 < 224일선 (448일선이 있으면 224일선 < 448일선까지), 종가는 224일선 아래
  매: 최근 60일 안에 거래량이 직전 20일 평균의 N배 이상인 양봉
  공: 최근 20일 최저가가 그 앞 40일 최저가를 깨지 않음 (3%까지는 봐줌)
  파: 볼린저밴드(20, 2) 상단을 26일 앞으로 민 '파란점선'을 종가가 최근에 뚫고, 지금도 그 위(2%까지는 봐줌)
"""
from __future__ import annotations

import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import markets as mk

UA = {"User-Agent": "Mozilla/5.0"}
KST = timezone(timedelta(hours=9))
CONDS = {"ymgp": "역매공파", "soon": "조건 2 (준비 중)"}
SCOPES = {"KR": "🇰🇷 한국 주식", "US": "🇺🇸 미국 주식", "COIN": "🪙 코인", "ALL": "전체"}
STEPS = {"yeok": "역배열", "mae": "매집봉", "gong": "공구리", "pa": "파란점선"}
BARS = 800                                                            # 448일선 + 여유
CROSS_MAX = 10
MIN_VALUE = {"KR": 1e9, "US": 1e7, "COIN": 1e9}                         # 하루 평균 거래대금 (원, 달러, 원)
WORKERS = {"KR": 10, "US": 6, "COIN": 2}
US_TOP = {"NASDAQ": 400, "NYSE": 400, "AMEX": 100}
ETF = re.compile(r"^(?:KODEX|TIGER|KBSTAR|RISE|ACE|SOL|HANARO|KOSEF|KIWOOM|ARIRANG|PLUS|TIMEFOLIO|TIME|WON|KoAct|BNK|FOCUS|히어로즈|마이티|TRUSTON|UNICORN|에셋플러스|1Q|VITA|파워)\s|스팩|ETN|ETF")


def fetch(market: str, code: str) -> pd.DataFrame:
    """최근 약 3년 일봉"""
    if market == "KR":
        r = requests.get(f"https://fchart.stock.naver.com/sise.nhn?timeframe=day&count={BARS}&requestType=0&symbol={code}", headers=UA, timeout=15)
        r.raise_for_status()
        rows = re.findall(r'<item data="(.*?)" />', r.text)
        if not rows:
            return pd.DataFrame()
        d = pd.read_csv(io.StringIO("\n".join(rows)), sep="|", header=None, dtype={0: str}, names=["Date", "Open", "High", "Low", "Close", "Volume"])
        d["Date"] = pd.to_datetime(d["Date"], format="%Y%m%d")
        return d.set_index("Date").sort_index()
    if market == "US":
        return mk.us_prices(code, (datetime.now() - timedelta(days=int(BARS * 1.46))).strftime("%Y-%m-%d"))
    out, to, miss = [], None, 0
    while len(out) < BARS:
        p = {"market": f"KRW-{code}", "count": 200, **({"to": to} if to else {})}
        r = requests.get("https://api.upbit.com/v1/candles/days", params=p, headers=UA, timeout=10)
        if r.status_code == 429 and miss < 10:                        # 요청이 너무 잦으면 잠깐 쉬고 다시
            miss += 1
            time.sleep(0.6)
            continue
        r.raise_for_status()
        b = r.json()
        out += b
        time.sleep(0.15)
        if len(b) < 200:
            break
        to = b[-1]["candle_date_time_utc"].replace("T", " ")
    if not out:
        return pd.DataFrame()
    d = pd.DataFrame(out)
    d["Date"] = pd.to_datetime(d["candle_date_time_kst"].str[:10])
    d = d.rename(columns={"opening_price": "Open", "high_price": "High", "low_price": "Low", "trade_price": "Close", "candle_acc_trade_volume": "Volume"})
    return d.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].sort_index()


def clean(d: pd.DataFrame) -> pd.DataFrame:
    if d is None or d.empty:
        return pd.DataFrame()
    d = d[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna(subset=["Close"])
    d = d[d["Close"] > 0].copy()
    for c in ("Open", "High", "Low"):                                 # 거래정지일의 0은 종가로
        d[c] = d[c].where(d[c] > 0, d["Close"])
    d["Volume"] = d["Volume"].fillna(0)
    return d


def blue(close: pd.Series) -> pd.Series:
    """파란점선: 볼린저밴드(20, 2) 상단을 26일 앞으로 민 선"""
    return (close.rolling(20).mean() + 2 * close.rolling(20).std(ddof=0)).shift(26)


def measure(d: pd.DataFrame) -> dict | None:
    """마지막 날 기준 숫자들. 데이터가 모자라면 None"""
    if len(d) < 260:
        return None
    o, l, c, v = d["Open"], d["Low"], d["Close"], d["Volume"]
    m1, m2 = float(c.iloc[-112:].mean()), float(c.iloc[-224:].mean())
    m3 = float(c.iloc[-448:].mean()) if len(c) >= 448 else None
    now = float(c.iloc[-1])
    avg = v.rolling(20).mean().shift(1)
    ratio = (v / avg.where(avg > 0)).where(c > o).iloc[-60:]
    b = blue(c)
    up = ((c > b) & (c.shift(1) <= b.shift(1))).to_numpy()[-CROSS_MAX:]
    hit = np.flatnonzero(up)
    before, recent = float(l.iloc[-60:-20].min()), float(l.iloc[-20:].min())
    has = bool(ratio.notna().any())
    return {"price": now, "chg": float(now / c.iloc[-2] - 1), "date": d.index[-1],
            "yeok": m1 < m2 and (m3 is None or m2 < m3) and now < m2,
            "vol": float(ratio.max()) if has else 0.0, "vol_day": ratio.idxmax() if has else None,
            "gong": recent >= before * 0.97, "cross": int(len(up) - 1 - hit[-1]) if len(hit) else None,
            "above": bool(now >= float(b.iloc[-1]) * 0.98), "to112": now / m1 - 1, "to224": now / m2 - 1,
            "value": float((c * v).iloc[-20:].mean())}


def steps(r: dict, vol: float, days: int) -> dict[str, bool]:
    """days: 오늘 포함 며칠 안의 돌파까지 볼지 (1 = 오늘)"""
    return {"yeok": r["yeok"], "mae": r["vol"] >= vol, "gong": r["gong"], "pa": r["cross"] is not None and r["cross"] < days and r["above"]}


def pick(rows: list[dict], *, need: int = 4, vol: float = 3, days: int = 5, liquid: bool = True) -> list[dict]:
    out = []
    for r in rows:
        if liquid and r["value"] < MIN_VALUE[r["m"]]:
            continue
        s = steps(r, vol, days)
        if sum(s.values()) >= need:
            out.append({**r, "steps": s, "score": sum(s.values())})
    return sorted(out, key=lambda r: (-r["score"], r["cross"] if r["cross"] is not None else 99, abs(r["to112"])))


def universe(market: str) -> tuple[list[tuple[str, str, str]], str]:
    """검색할 종목 [(코드, 이름, 거래소)], 안내 문구"""
    if market == "KR":
        d, ok, _ = mk.kr_listing()
        d = d[~d["Name"].astype(str).str.contains(ETF)]
        note = "코스피·코스닥 (ETF·스팩 제외)"
        if not ok:
            raise RuntimeError("한국 종목 목록을 불러오지 못했어요. 잠시 뒤에 다시 해 주세요.")
    elif market == "US":
        d, ok = mk.us_listing()
        d = pd.concat([d[d["Market"] == k].head(n) for k, n in US_TOP.items()])
        note = "시가총액 큰 순서로 " + "·".join(f"{k} {n}개" for k, n in US_TOP.items()) if ok else "목록을 못 불러와 대표 종목만"
    else:
        d, ok = mk.coin_listing()
        note = "업비트 원화 마켓" if ok else "목록을 못 불러와 대표 코인만"
    return list(d[["Code", "Name", "Market"]].astype(str).itertuples(index=False, name=None)), note


class Job:
    """시장 하나를 훑는 작업. 화면과 따로 돌아간다."""

    def __init__(self, market: str):
        self.market, self.state, self.note, self.error = market, "run", "", ""
        self.total = self.done = self.failed = self.short = 0
        self.rows: list[dict] = []
        self.t0 = self.t = time.time()
        self.t1 = None
        self.cancel = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _one(self, it):
        if self.cancel.is_set():
            return "stop"
        code, name, ex_ = it
        d = clean(fetch(self.market, code))
        if d.empty:
            raise ValueError("empty")
        old = d.index[-1].tz_localize(None) < pd.Timestamp.now() - pd.Timedelta(days=10)
        if old or d["Volume"].iloc[-5:].sum() <= 0:                    # 거래정지
            return None
        r = measure(d)
        return r and {**r, "m": self.market, "c": code, "n": name, "x": ex_}

    def _run(self):
        try:
            items, self.note = universe(self.market)
            self.total, t = len(items), time.time()
            with ThreadPoolExecutor(WORKERS[self.market]) as pool:
                fs = [pool.submit(self._one, it) for it in items]
                for f in as_completed(fs):
                    try:
                        r = f.result()
                        if r == "stop":
                            continue
                        if r:
                            self.rows.append(r)
                        else:
                            self.short += 1
                    except Exception as e:
                        self.failed += 1
                        self.error = f"{type(e).__name__} {str(e)[:80]}"
                    self.done += 1
                    self.t = t
                    if self.failed >= 40 and self.failed == self.done:   # 처음부터 전부 실패 → 서버가 막은 것
                        self.cancel.set()
            self.state = "error" if self.failed and self.failed == self.done else "stop" if self.cancel.is_set() else "done"
        except Exception as e:
            self.state, self.error = "error", str(e)[:120]
        self.t1 = time.time()

    @property
    def frac(self) -> float:
        return self.done / self.total if self.total else 0.0

    def left(self) -> float | None:
        return (time.time() - self.t) * (self.total / self.done - 1) if self.done >= 20 else None

    def when(self) -> str:
        return datetime.fromtimestamp(self.t1 or self.t0, KST).strftime("%m/%d %H:%M")

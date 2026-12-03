"""미국 주식 · 코인(원화) 목록과 일봉 데이터.

- 미국 주식 목록: 네이버 해외주식 API (나스닥·뉴욕증권거래소 시가총액 상위), 실패하면 기본 목록
- 미국 주식 일봉: FinanceDataReader → 야후 파이낸스 (야후 Close는 액면분할 반영 가격)
- 코인 목록·일봉: 업비트 원화마켓 공개 API (실제 국내 원화 거래 가격). 실패하면 야후 XXX-KRW
"""
from __future__ import annotations

import re
import time

import FinanceDataReader as fdr
import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0"}

US_FALLBACK = pd.DataFrame([
    ("AAPL", "애플", "Apple", "NASDAQ"), ("MSFT", "마이크로소프트", "Microsoft", "NASDAQ"),
    ("NVDA", "엔비디아", "NVIDIA", "NASDAQ"), ("AMZN", "아마존", "Amazon", "NASDAQ"),
    ("GOOGL", "알파벳 A", "Alphabet A", "NASDAQ"), ("META", "메타", "Meta Platforms", "NASDAQ"),
    ("TSLA", "테슬라", "Tesla", "NASDAQ"), ("AVGO", "브로드컴", "Broadcom", "NASDAQ"),
    ("NFLX", "넷플릭스", "Netflix", "NASDAQ"), ("AMD", "AMD", "Advanced Micro Devices", "NASDAQ"),
    ("QQQ", "QQQ", "Invesco QQQ Trust", "NASDAQ"), ("BRK-B", "버크셔 해서웨이 B", "Berkshire Hathaway B", "NYSE"),
    ("JPM", "JP모건", "JPMorgan Chase", "NYSE"), ("V", "비자", "Visa", "NYSE"),
    ("KO", "코카콜라", "Coca-Cola", "NYSE"), ("TSM", "TSMC", "Taiwan Semiconductor", "NYSE"),
    ("SPY", "SPY", "SPDR S&P 500 ETF", "NYSE"),
], columns=["Code", "Name", "NameEng", "Market"])

COIN_FALLBACK = pd.DataFrame([
    ("BTC", "비트코인"), ("ETH", "이더리움"), ("XRP", "리플"), ("SOL", "솔라나"), ("DOGE", "도지코인"),
    ("ADA", "에이다"), ("TRX", "트론"), ("LINK", "체인링크"), ("AVAX", "아발란체"), ("DOT", "폴카닷"),
], columns=["Code", "Name"]).assign(NameEng="", Market="KRW")


# ---------------------------------------------------------------- 미국 주식
def us_listing(pages: int = 10) -> tuple[pd.DataFrame, bool]:
    """나스닥·NYSE 시가총액 상위 종목 (거래소별 pages×60개)."""
    rows = []
    try:
        for ex in ("NASDAQ", "NYSE", "AMEX"):
            for page in range(1, pages + 1):
                url = f"https://api.stock.naver.com/stock/exchange/{ex}/marketValue?page={page}&pageSize=60"
                r = requests.get(url, headers=UA, timeout=10)
                stocks = r.json().get("stocks", [])
                if not stocks:
                    break
                for s in stocks:
                    sym = s.get("symbolCode") or ""
                    if sym:
                        rows.append((sym.replace(".", "-"), s.get("stockName") or s.get("stockNameEng") or sym,
                                     s.get("stockNameEng") or "", ex))
        df = pd.DataFrame(rows, columns=["Code", "Name", "NameEng", "Market"]).drop_duplicates("Code")
        if len(df) < 50:
            raise ValueError("too few")
        return df.reset_index(drop=True), True
    except Exception:
        return US_FALLBACK, False


def us_prices(ticker: str, start: str) -> pd.DataFrame:
    df = fdr.DataReader(ticker, start)   # 숫자가 아닌 티커는 FinanceDataReader가 야후에서 받음
    return df[["Open", "High", "Low", "Close", "Volume"]]


# ---------------------------------------------------------------- 코인 (원화)
def coin_listing() -> tuple[pd.DataFrame, bool]:
    try:
        r = requests.get("https://api.upbit.com/v1/market/all?isDetails=false", headers=UA, timeout=10)
        r.raise_for_status()
        rows = [(m["market"][4:], m.get("korean_name", ""), m.get("english_name", ""), "KRW")
                for m in r.json() if m.get("market", "").startswith("KRW-")]
        df = pd.DataFrame(rows, columns=["Code", "Name", "NameEng", "Market"])
        if df.empty:
            raise ValueError("empty")
        # 자주 보는 코인을 앞으로
        top = {c: i for i, c in enumerate(COIN_FALLBACK["Code"])}
        df["_o"] = df["Code"].map(top).fillna(999)
        return df.sort_values(["_o", "Name"]).drop(columns="_o").reset_index(drop=True), True
    except Exception:
        return COIN_FALLBACK, False


def upbit_daily(symbol: str, max_pages: int = 40) -> pd.DataFrame:
    """업비트 원화마켓 일봉 전체 (한 번에 200개씩 거슬러 올라가며 받음)."""
    out, to = [], None
    for _ in range(max_pages):
        params = {"market": f"KRW-{symbol}", "count": 200}
        if to:
            params["to"] = to
        r = requests.get("https://api.upbit.com/v1/candles/days", params=params, headers=UA, timeout=10)
        if r.status_code == 429:          # 요청 제한: 잠깐 쉬고 다시
            time.sleep(0.5)
            continue
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        out += batch
        to = batch[-1]["candle_date_time_utc"].replace("T", " ")
        if len(batch) < 200:
            break
        time.sleep(0.12)
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    df["Date"] = pd.to_datetime(df["candle_date_time_kst"].str[:10])
    df = df.rename(columns={"opening_price": "Open", "high_price": "High", "low_price": "Low",
                            "trade_price": "Close", "candle_acc_trade_volume": "Volume"})
    return df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].sort_index()


def coin_prices(symbol: str, start: str) -> tuple[pd.DataFrame, str]:
    try:
        df = upbit_daily(symbol)
        if len(df) >= 5:
            return df.loc[start:], "업비트"
    except Exception:
        pass
    df = fdr.DataReader(f"YAHOO:{symbol}-KRW", start)
    return df[["Open", "High", "Low", "Close", "Volume"]], "야후(원화 환산)"


# ---------------------------------------------------------------- 관심목록용 현재가 · 등락률
def _prec(price: float, market: str) -> int:
    if market == "US":
        return 2
    return 0 if price >= 1000 else 2 if price >= 1 else 4 if price >= 0.01 else 8


def quote_kr(code: str) -> dict:
    """네이버 차트 데이터의 최근 2개 일봉 (장중에는 마지막 봉이 오늘 진행 중 값)."""
    url = f"https://fchart.stock.naver.com/sise.nhn?timeframe=day&count=3&requestType=0&symbol={code}"
    r = requests.get(url, headers=UA, timeout=8)
    rows = re.findall(r'<item data="(.*?)" />', r.text)
    closes = [float(x.split("|")[4]) for x in rows]
    if len(closes) < 2:
        raise ValueError("no data")
    return {"price": closes[-1], "chg": closes[-1] / closes[-2] - 1}


def quote_us(ticker: str) -> dict:
    df = fdr.DataReader(ticker, (pd.Timestamp.today() - pd.Timedelta(days=14)).strftime("%Y-%m-%d"))
    c = df["Close"].dropna()
    return {"price": float(c.iloc[-1]), "chg": float(c.iloc[-1] / c.iloc[-2] - 1)}


def quotes_coin(symbols: list[str]) -> dict:
    """업비트 현재가 (여러 코인 한 번에). 등락률은 전일 종가(한국시간 9시) 대비."""
    if not symbols:
        return {}
    r = requests.get("https://api.upbit.com/v1/ticker", params={"markets": ",".join(f"KRW-{s}" for s in symbols)},
                     headers=UA, timeout=8)
    r.raise_for_status()
    return {t["market"][4:]: {"price": float(t["trade_price"]), "chg": float(t["signed_change_rate"])} for t in r.json()}


def quotes(items: list[tuple[str, str]]) -> dict:
    """items: [(시장 'KR'|'US'|'COIN', 코드)] → {"시장:코드": {price, chg, prec, cur}}"""
    from concurrent.futures import ThreadPoolExecutor

    out: dict = {}
    coins = [c for m, c in items if m == "COIN"]
    try:
        for c, q in quotes_coin(coins).items():
            out[f"COIN:{c}"] = q
    except Exception:
        pass

    def one(mc):
        m, c = mc
        try:
            return f"{m}:{c}", (quote_kr(c) if m == "KR" else quote_us(c))
        except Exception:
            return f"{m}:{c}", None

    others = [(m, c) for m, c in items if m != "COIN"]
    if others:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for k, q in ex.map(one, others):
                if q:
                    out[k] = q
    for k, q in out.items():
        m = k.split(":")[0]
        q["prec"] = _prec(q["price"], m)
        q["cur"] = "USD" if m == "US" else "KRW"
    return out

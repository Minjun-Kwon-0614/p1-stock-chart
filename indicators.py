"""보조지표 계산 모음 (pandas만 사용).

모든 함수는 날짜 인덱스를 가진 pandas Series/DataFrame을 받아
같은 인덱스의 결과를 돌려준다. P1 이후 시뮬레이션(백테스트)에서도 그대로 재사용한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    """단순이동평균."""
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    """지수이동평균."""
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """볼린저 밴드: 중심선 = n일 이평, 상·하단 = 중심선 ± k × 표준편차."""
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return pd.DataFrame({"mid": mid, "upper": mid + k * sd, "lower": mid - k * sd})


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """RSI (Wilder 평활 방식)."""
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    out = out.where(loss != 0, 100.0)
    out = out.where(~((gain == 0) & (loss == 0)), 50.0)   # 가격 변화가 전혀 없으면 중립 50
    return out.where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD: 단기 EMA - 장기 EMA, 시그널 = MACD의 EMA, 히스토그램 = 차이."""
    m = ema(close, fast) - ema(close, slow)
    sig = m.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": m, "signal": sig, "hist": m - sig})


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               k: int = 14, d: int = 3, smooth: int = 3) -> pd.DataFrame:
    """슬로우 스토캐스틱 (%K를 smooth일 평균, %D는 그 d일 평균)."""
    hh = high.rolling(k, min_periods=k).max()
    ll = low.rolling(k, min_periods=k).min()
    fast_k = 100 * (close - ll) / (hh - ll).replace(0, np.nan)
    slow_k = fast_k.rolling(smooth, min_periods=smooth).mean()
    return pd.DataFrame({"k": slow_k, "d": slow_k.rolling(d, min_periods=d).mean()})


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """OBV: 상승일 거래량은 더하고 하락일 거래량은 뺀 누적값."""
    sign = close.diff().fillna(0)
    sign = sign.gt(0).astype(int) - sign.lt(0).astype(int)
    return (sign * volume).cumsum()


def ichimoku(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.DataFrame:
    """일목균형표 (9, 26, 52). 선행스팬은 26일 앞으로 밀어 그리는 값이다.

    차트의 마지막 날짜 이후(미래 26일)는 그리지 않는다.
    """
    mid = lambda n: (high.rolling(n, min_periods=n).max() + low.rolling(n, min_periods=n).min()) / 2
    tenkan, kijun = mid(9), mid(26)
    return pd.DataFrame({
        "tenkan": tenkan,
        "kijun": kijun,
        "span_a": ((tenkan + kijun) / 2).shift(26),
        "span_b": mid(52).shift(26),
        "chikou": close.shift(-26),
    })


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """일봉을 주봉('W')·월봉('M')·년봉('Y')으로 바꾼다. 각 봉의 날짜는 그 기간의 마지막 거래일."""
    if rule == "D":
        return df
    freq, old = {"W": ("W-FRI", "W-FRI"), "M": ("ME", "M"), "Y": ("YE", "A")}[rule]
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    g = df.assign(_d=df.index)
    try:
        r = g.resample(freq)
    except ValueError:  # 오래된 pandas는 'ME'/'YE' 대신 'M'/'A'
        r = g.resample(old)
    out = r.agg({**agg, "_d": "last"}).dropna(subset=["Close"])
    return out.set_index("_d").rename_axis("Date")

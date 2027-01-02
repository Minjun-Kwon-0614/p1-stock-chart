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


def ichimoku(high: pd.Series, low: pd.Series, close: pd.Series, a: int = 9, b: int = 26) -> pd.DataFrame:
    """일목균형표 (9, 26, 52). 선행스팬은 26일 앞으로 밀어 그리는 값이다.

    차트의 마지막 날짜 이후(미래 26일)는 그리지 않는다.
    """
    mid = lambda n: (high.rolling(n, min_periods=n).max() + low.rolling(n, min_periods=n).min()) / 2
    tenkan, kijun = mid(a), mid(b)                 # a 전환선, b 기준선 기간
    return pd.DataFrame({
        "tenkan": tenkan,
        "kijun": kijun,
        "span_a": ((tenkan + kijun) / 2).shift(26),
        "span_b": mid(52).shift(26),
        "chikou": close.shift(-26),
    })


def cci(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 20) -> pd.Series:
    """CCI (Lambert): (대표가격 − n일 평균) / (0.015 × 평균편차)."""
    tp = (high + low + close) / 3
    ma = tp.rolling(n, min_periods=n).mean()
    md = tp.rolling(n, min_periods=n).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """윌리엄스 %R: −100(n일 최저) ~ 0(n일 최고)."""
    hh = high.rolling(n, min_periods=n).max()
    ll = low.rolling(n, min_periods=n).min()
    return -100 * (hh - close) / (hh - ll).replace(0, np.nan)


def psar(high: pd.Series, low: pd.Series, af0: float = 0.02, step: float = 0.02, af_max: float = 0.2) -> pd.DataFrame:
    """파라볼릭 SAR (Wilder): sar 값과 추세(1 상승 / −1 하락)."""
    H, L = high.to_numpy(float), low.to_numpy(float)
    n = len(H)
    sar, tr = np.full(n, np.nan), np.zeros(n, int)
    if n < 3:
        return pd.DataFrame({"sar": sar, "trend": tr}, index=high.index)
    up = H[1] >= H[0]
    ep = H[1] if up else L[1]
    cur = L[0] if up else H[0]
    af = af0
    for i in range(1, n):
        if np.isnan(H[i]) or np.isnan(L[i]):
            sar[i], tr[i] = cur, 1 if up else -1
            continue
        cur = cur + af * (ep - cur)
        if up:
            cur = min(cur, L[i - 1], L[i - 2] if i >= 2 else L[i - 1])
            if L[i] < cur:                               # 하락 전환
                up, cur, ep, af = False, ep, L[i], af0
            elif H[i] > ep:
                ep, af = H[i], min(af + step, af_max)
        else:
            cur = max(cur, H[i - 1], H[i - 2] if i >= 2 else H[i - 1])
            if H[i] > cur:                               # 상승 전환
                up, cur, ep, af = True, ep, H[i], af0
            elif L[i] < ep:
                ep, af = L[i], min(af + step, af_max)
        sar[i], tr[i] = cur, 1 if up else -1
    return pd.DataFrame({"sar": sar, "trend": tr}, index=high.index)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """ATR (Wilder 평활): 참범위 = max(고-저, |고-전일종가|, |저-전일종가|)."""
    pc = close.shift()
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def vwap_trend(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, *,
               k: float = 1.0, atr_n: int = 14, n: int = 2, m: float = 1.5, vol_n: int = 20) -> pd.DataFrame:
    """VWAP 추세선 (r16, 민준 수식).

    기준선 = 앵커드 VWAP (전환된 날부터 다시 계산, 대표가격 (고+저+종)/3 × 거래량)
    버퍼   = k × ATR(atr_n)
    상승 전환: 종가 > 선(하락 중 선 = 기준선 + 버퍼, 아래로만 이동)이 n일 이상 연속 AND 그날 거래량 > vol_n일 평균 × m
    하락 전환: 종가 < 선(상승 중 선 = 기준선 − 버퍼, 위로만 이동)이 n일 이상 연속 AND 그날 거래량 > 평균 × m
    m = 0이면 거래량 조건을 쓰지 않음.
    첫 전환 전에는 첫날부터의 VWAP ± 버퍼로 판단하고 선은 그리지 않음.
    돌려주는 열: line(추세선), trend(1 상승 / −1 하락 / 0 아직), vwap(앵커드 VWAP), flip(1 상승 전환 / −1 하락 전환)
    """
    H, L, C = high.to_numpy(float), low.to_numpy(float), close.to_numpy(float)
    V = np.nan_to_num(volume.to_numpy(float))
    A = atr(high, low, close, atr_n).to_numpy(float)
    VM = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1).to_numpy(float)   # 오늘을 뺀 직전 vol_n일 평균
    tp = (H + L + C) / 3
    N = len(C)
    line, trend, vw, flip = (np.full(N, np.nan), np.zeros(N, int), np.full(N, np.nan), np.zeros(N, int))
    pv = vv = 0.0
    st_, cur, up_run, dn_run = 0, np.nan, 0, 0
    for i in range(N):
        pv += tp[i] * V[i]; vv += V[i]
        w = pv / vv if vv > 0 else tp[i]
        vw[i] = w
        if np.isnan(A[i]) or np.isnan(C[i]):
            trend[i] = st_; line[i] = cur if st_ else np.nan
            continue
        buf = k * A[i]
        vol_ok = m <= 0 or (not np.isfinite(VM[i])) or VM[i] <= 0 or V[i] > VM[i] * m   # m=0이면 거래량 조건 없음, 거래량 정보가 없으면 통과
        if st_ == 1:
            cur = max(cur, w - buf)                     # 래칫: 위로만
            dn_run = dn_run + 1 if C[i] < cur else 0
            if dn_run >= n and vol_ok:
                st_, flip[i] = -1, -1
        elif st_ == -1:
            cur = min(cur, w + buf)                     # 래칫: 아래로만
            up_run = up_run + 1 if C[i] > cur else 0
            if up_run >= n and vol_ok:
                st_, flip[i] = 1, 1
        else:
            up_run = up_run + 1 if C[i] > w + buf else 0
            dn_run = dn_run + 1 if C[i] < w - buf else 0
            if up_run >= n and vol_ok:
                st_, flip[i] = 1, 1
            elif dn_run >= n and vol_ok:
                st_, flip[i] = -1, -1
        if flip[i]:                                     # 전환한 날부터 VWAP 다시 계산
            pv, vv = tp[i] * V[i], V[i]
            w = tp[i]; vw[i] = w
            cur = w - buf if st_ == 1 else w + buf
            up_run = dn_run = 0
        trend[i] = st_
        line[i] = cur if st_ else np.nan
    ix = close.index
    return pd.DataFrame({"line": line, "trend": trend, "vwap": np.where(trend != 0, vw, np.nan), "flip": flip}, index=ix)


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


def blue_line(close: pd.Series) -> pd.Series:
    """파란점선: 볼린저밴드(20, 2) 상단을 26일 앞으로 민 선 (r42)"""
    return (close.rolling(20).mean() + 2 * close.rolling(20).std(ddof=0)).shift(26)


def ymgp(df: pd.DataFrame, vol: float = 3.0, days: int = 5, need: int = 4) -> pd.Series:
    """역매공파 네 조건 중 need개 이상이 맞은 상태인지 날마다 (r43). 종목검색(scan.measure·steps)과 같은 기준, 그날까지의 값만 사용"""
    o, l, c, v = df["Open"], df["Low"], df["Close"], df["Volume"]
    m1, m2, m3 = (c.rolling(n).mean() for n in (112, 224, 448))
    avg = v.rolling(20).mean().shift(1)
    ratio = (v / avg.where(avg > 0)).where(c > o)
    b = blue_line(c)
    cross = ((c > b) & (c.shift(1) <= b.shift(1))).astype(float)
    yeok = (m1 < m2) & (m3.isna() | (m2 < m3)) & (c < m2)
    # vol 0 = 매집봉(거래량) 조건을 안 봄 (ver2_r3)
    mae = ratio.rolling(60, min_periods=1).max() >= vol if vol > 0 else pd.Series(True, index=c.index)
    gong = l.rolling(20).min() >= l.shift(20).rolling(40).min() * 0.97
    pa = (cross.rolling(int(days), min_periods=1).max() > 0) & (c >= b * 0.98)
    ok = sum(x.astype(int) for x in (yeok, mae, gong, pa)) >= int(need)
    return ok & (np.arange(len(c)) >= 259)

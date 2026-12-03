"""P1 · 미션 1 — 한국 주식 차트 앱

종목명/코드로 국내 주가(일·주·월봉)를 불러와 캔들차트, 거래량, 이동평균,
볼린저밴드, 일목균형표, RSI, MACD, 스토캐스틱, OBV를 보여준다.

실행:  streamlit run app.py
"""
from __future__ import annotations

import html
import io
import re
from datetime import date, timedelta

import FinanceDataReader as fdr
import pandas as pd
import requests
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

import importlib

import chart_lwc
import indicators as ind
import markets as mk

# 서버가 이전 버전의 보조 파일을 메모리에 들고 있지 않도록 매번 새로 읽는다 (r2 오류 원인)
importlib.reload(ind)
importlib.reload(chart_lwc)
importlib.reload(mk)
build_html = chart_lwc.build_html

REV = "r13"   # 수정할 때마다 r2, r3 … 로 올려서 반영 여부 확인

st.set_page_config(page_title=f"P1-차트 ({REV})", page_icon="📈", layout="wide")

UP, DOWN = "#e0323c", "#2f6fd6"          # 국내 관례: 상승 빨강, 하락 파랑
MA_COLORS = {5: "#00a3a3", 10: "#9c27b0", 20: "#c8a200", 60: "#2e7d32", 112: "#ff5ca8", 120: "#6d4c41",
             224: "#e00000", 240: "#607d8b", 400: "#ff8c00"}
MA_WIDTH = {112: 2, 224: 2}               # 112·224선은 굵게, 나머지는 1
EXTRA_COLORS = ["#8d6e63", "#5c6bc0", "#26a69a", "#ab47bc", "#7cb342", "#f06292", "#455a64", "#ffa726"]
WARMUP_DAYS = 420                         # 240일 이평·일목 계산용 앞쪽 여유분

# 종목 목록을 못 받을 때 쓰는 기본 목록
FALLBACK = pd.DataFrame([
    ("005930", "삼성전자", "KOSPI"), ("000660", "SK하이닉스", "KOSPI"), ("373220", "LG에너지솔루션", "KOSPI"),
    ("207940", "삼성바이오로직스", "KOSPI"), ("005380", "현대차", "KOSPI"), ("000270", "기아", "KOSPI"),
    ("068270", "셀트리온", "KOSPI"), ("035420", "NAVER", "KOSPI"), ("035720", "카카오", "KOSPI"),
    ("005490", "POSCO홀딩스", "KOSPI"), ("051910", "LG화학", "KOSPI"), ("006400", "삼성SDI", "KOSPI"),
    ("105560", "KB금융", "KOSPI"), ("055550", "신한지주", "KOSPI"), ("012450", "한화에어로스페이스", "KOSPI"),
    ("247540", "에코프로비엠", "KOSDAQ"), ("196170", "알테오젠", "KOSDAQ"),
], columns=["Code", "Name", "Market"])


# ---------------------------------------------------------------- 데이터
@st.cache_data(ttl=6 * 3600, show_spinner="종목 목록 불러오는 중…")
def load_listing() -> tuple[pd.DataFrame, bool]:
    try:
        df = fdr.StockListing("KRX")
        df = df[["Code", "Name", "Market"]].dropna()
        df = df[df["Code"].astype(str).str.fullmatch(r"\d{6}")]
        return df.sort_values("Name").reset_index(drop=True), True
    except Exception:
        return FALLBACK, False


@st.cache_data(ttl=12 * 3600, show_spinner="미국 종목 목록 불러오는 중…")
def load_us_listing():
    return mk.us_listing()


@st.cache_data(ttl=12 * 3600, show_spinner="코인 목록 불러오는 중…")
def load_coin_listing():
    return mk.coin_listing()


@st.cache_data(ttl=600, show_spinner="미국 주가 불러오는 중…")
def load_us(code: str, start: str):
    try:
        return _normalize(mk.us_prices(code, start)), "야후", []
    except Exception as e:
        return pd.DataFrame(), "", [f"야후: {type(e).__name__} {str(e)[:80]}"]


@st.cache_data(ttl=600, show_spinner="코인 시세 불러오는 중…")
def load_coin(code: str, start: str):
    try:
        df, src = mk.coin_prices(code, start)
        return _normalize(df), src, []
    except Exception as e:
        return pd.DataFrame(), "", [f"업비트·야후: {type(e).__name__} {str(e)[:80]}"]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.title)
    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.dropna(subset=["Close"]).sort_index()
    df = df[df["Close"] > 0]
    # 거래정지일처럼 시가·고가·저가가 0으로 들어오는 경우 종가로 채움
    for c in ("Open", "High", "Low"):
        df[c] = df[c].where(df[c] > 0, df["Close"])
    return df


def _naver_long(code: str, start: str) -> pd.DataFrame:
    """네이버 차트 데이터를 직접 받는다.

    FinanceDataReader의 네이버 소스는 최근 6,000거래일(약 24년)까지만 요청하도록 고정돼 있어서
    그보다 오래된 데이터가 잘린다. 여기서는 최대 15,000봉을 요청한다.
    """
    url = ("https://fchart.stock.naver.com/sise.nhn?timeframe=day&count=15000&requestType=0&symbol=" + code)
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    rows = re.findall(r'<item data="(.*?)" />', r.text)
    if not rows:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO("\n".join(rows)), sep="|", header=None, dtype={0: str},
                     names=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    return df.set_index("Date").sort_index().loc[start:]


def _yahoo_adjusted(symbol: str, start: str) -> pd.DataFrame:
    """야후의 Close는 액면분할이 반영되지 않은 가격이라 Adj Close 비율로 시가·고가·저가·종가를 맞춘다."""
    df = fdr.DataReader(symbol, start)
    if "Adj Close" in df.columns:
        ratio = (df["Adj Close"] / df["Close"]).fillna(1.0)
        for c in ("Open", "High", "Low", "Close"):
            df[c] = df[c] * ratio
    return df


def _naver_sise_json(code: str, start: str) -> pd.DataFrame:
    """네이버 일별시세 JSON(기간 지정형)으로 받는다. 차트 API보다 오래된 데이터가 있을 때 앞쪽을 채우는 데 쓴다."""
    url = ("https://api.finance.naver.com/siseJson.naver?symbol=" + code + "&requestType=1&startTime="
           + pd.Timestamp(start).strftime("%Y%m%d") + "&endTime=" + date.today().strftime("%Y%m%d") + "&timeframe=day")
    r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    rows = []
    for m in re.finditer(r'\[\s*"(\d{8})"\s*,([^\]]*)\]', r.text):
        nums = [x.strip() for x in m.group(2).split(",")]
        try:
            o, h, l, c, v = (float(x) for x in nums[:5])
        except ValueError:
            continue
        rows.append((m.group(1), o, h, l, c, v))
    df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    if df.empty:
        return df
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    return df.set_index("Date").sort_index()


def _naver_stitched(code: str, start: str) -> pd.DataFrame:
    """네이버 차트 데이터(수정주가)를 기본으로, 그보다 오래된 구간은 일별시세 데이터로 이어 붙인다.

    두 데이터가 겹치는 첫 구간의 가격 비율로 앞쪽을 맞춰서, 액면분할 반영 방식이 달라도
    이어 붙인 곳에서 가격이 튀지 않게 한다.
    """
    chart = _normalize(_naver_long(code, start))
    try:
        old = _normalize(_naver_sise_json(code, start))
    except Exception:
        old = pd.DataFrame()
    if chart.empty:
        return old
    if old.empty or old.index[0] >= chart.index[0]:
        return chart
    overlap = chart.index.intersection(old.index)[:20]
    if len(overlap) < 5:
        return chart
    ratio = float((chart.loc[overlap, "Close"] / old.loc[overlap, "Close"]).median())
    head = old[old.index < chart.index[0]].copy()
    for c in ("Open", "High", "Low", "Close"):
        head[c] = head[c] * ratio
    return pd.concat([head, chart]).sort_index()


@st.cache_data(ttl=600, show_spinner="주가 불러오는 중…")
def load_prices(code: str, market: str, start: str) -> tuple[pd.DataFrame, str, list[str]]:
    """여러 소스를 시도해서 가장 오래된 날짜부터 있는 데이터를 고른다.

    요청한 시작일 근처(40일 이내)부터 데이터가 있는 소스를 찾으면 바로 멈춘다.
    """
    yahoo = f"YAHOO:{code}.{'KQ' if market.startswith('KOSDAQ') else 'KS'}"
    sources = (("KRX", lambda: fdr.DataReader(f"KRX:{code}", start)),
               ("네이버", lambda: _naver_stitched(code, start)),
               ("야후", lambda: _yahoo_adjusted(yahoo, start)))
    want = pd.Timestamp(start) + pd.Timedelta(days=40)
    best, best_label, errors = pd.DataFrame(), "", []
    for label, get in sources:
        if label == "야후" and not best.empty:
            break   # 야후는 수정주가 처리 방식이 달라서 앞의 소스가 모두 실패했을 때만 쓴다
        try:
            df = _normalize(get())
            if len(df) < 5:
                errors.append(f"{label}: 데이터 없음")
                continue
            if best.empty or df.index[0] < best.index[0]:
                best, best_label = df, label
            errors.append(f"{label}: {df.index[0]:%Y-%m-%d}부터 {len(df):,}일")
            if df.index[0] <= want:
                break
        except Exception as e:  # 소스별 실패 사유를 모아서 보여준다
            errors.append(f"{label}: {type(e).__name__} {str(e)[:80]}")
    return best, best_label, errors


# ---------------------------------------------------------------- 화면: 종목 선택
st.markdown(f"### P1-차트 <span style='color:gray;font-size:0.6em'>({REV})</span>", unsafe_allow_html=True)

MKTS = ["한국 주식", "미국 주식", "코인"]
mkt = st.segmented_control("시장", MKTS, default="한국 주식", selection_mode="single", key="mkt",
                           label_visibility="collapsed") or "한국 주식"

if mkt == "한국 주식":
    listing, listing_ok = load_listing()
    labels = (listing["Name"] + " (" + listing["Code"] + ") · " + listing["Market"]).tolist()
    default_code, manual_label, manual_ph = "005930", "목록에 없으면 6자리 종목코드 직접 입력", "예: 005930"
elif mkt == "미국 주식":
    listing, listing_ok = load_us_listing()
    labels = (listing["Name"] + " (" + listing["Code"] + ") · " + listing["NameEng"].str[:28]).tolist()
    default_code, manual_label, manual_ph = "AAPL", "목록에 없으면 티커 직접 입력", "예: PLTR"
else:
    listing, listing_ok = load_coin_listing()
    labels = (listing["Name"] + " (" + listing["Code"] + ")").tolist()
    default_code, manual_label, manual_ph = "BTC", "목록에 없으면 코인 심볼 직접 입력", "예: SUI"

default = next((i for i, c in enumerate(listing["Code"]) if c == default_code), 0)
pick = st.selectbox("종목 검색 (이름이나 코드를 입력)", range(len(labels)),
                    index=default, format_func=lambda i: labels[i], key=f"pick_{mkt}")
code, name, market = listing.iloc[pick][["Code", "Name", "Market"]]

manual = st.text_input(manual_label, placeholder=manual_ph, key=f"manual_{mkt}").strip().upper()
if manual:
    if mkt == "한국 주식" and not (manual.isdigit() and len(manual) == 6):
        st.warning("종목코드는 숫자 6자리예요.")
    else:
        code = manual
        hit = listing[listing["Code"] == code]
        name, market = (hit.iloc[0]["Name"], hit.iloc[0]["Market"]) if len(hit) else (code, "KOSPI" if mkt == "한국 주식" else "")
if not listing_ok:
    st.caption("⚠️ 전체 목록을 받지 못해 주요 종목만 보여요. 직접 입력은 됩니다.")

# ---------------------------------------------------------------- 화면: 설정

with st.expander("차트 설정 (이동평균 · 보조지표)", expanded=False):
    engine = st.radio("차트 방식", ["손가락 확대 차트 (추천)", "기존 차트"], horizontal=True,
                      help="손가락 확대 차트: 두 손가락으로 벌리거나 좁혀서 확대·축소. 안 보이면 기존 차트로 바꿔 보세요.")
    chart_type = st.radio("차트 종류", ["캔들", "라인"], horizontal=True)
    ss = st.session_state
    ss.setdefault("ma_opts", list(MA_COLORS))
    ss.setdefault("mas", [5, 20, 60, 112, 224, 400])

    def add_ma():
        """입력칸의 숫자를 이동평균선 목록에 넣고 바로 켠다."""
        added, bad = [], []
        for tok in str(ss.get("ma_new", "")).replace(" ", "").split(","):
            if tok.isdigit() and 2 <= int(tok) <= 1000:
                n = int(tok)
                if n not in ss.ma_opts:
                    ss.ma_opts = sorted(ss.ma_opts + [n])
                if n not in ss.mas:
                    ss.mas = sorted(ss.mas + [n])
                added.append(n)
            elif tok:
                bad.append(tok)
        ss.ma_msg = (f"{', '.join(map(str, added))}일선 추가했어요. " if added else "") + \
                    (f"‘{', '.join(bad)}’은(는) 2~1000 사이 숫자가 아니라 건너뛰었어요." if bad else "")
        ss.ma_new = ""

    mas = st.multiselect("이동평균선 (일/주/월 단위는 봉 기준)", ss.ma_opts, key="mas")
    try:   # 입력칸(화면 반)과 버튼을 한 줄에: 폰에서도 줄바꿈되지 않는 가로 컨테이너
        row = st.container(horizontal=True, vertical_alignment="bottom")
    except TypeError:   # 예전 Streamlit
        row = st.container()
    with row:
        try:
            st.text_input("이동평균선 직접 입력", key="ma_new", placeholder="예: 33", width=170)
        except TypeError:
            st.text_input("이동평균선 직접 입력", key="ma_new", placeholder="예: 33")
        st.button("추가", on_click=add_ma)
    if ss.get("ma_msg"):
        st.caption(ss.ma_msg)
    mas = sorted(mas)
    overlays = st.multiselect("가격 위에 겹치기", ["볼린저밴드", "일목균형표"], default=[])
    lowers = st.multiselect("아래 패널", ["거래량", "RSI", "MACD", "스토캐스틱", "OBV"], default=["거래량", "RSI", "MACD"])
    log_y = st.checkbox("가격 로그 스케일 (장기 차트에 유용)", value=False)

# ---------------------------------------------------------------- 데이터 준비
# 데이터는 항상 전체 기간을 받고, 차트는 처음에 최근 1년만 보여준다 ('전체' 버튼으로 전체 보기)
fetch_start = date(1990, 1, 1)

if mkt == "한국 주식":
    raw, source, errs = load_prices(code, market, fetch_start.isoformat())
elif mkt == "미국 주식":
    raw, source, errs = load_us(code, fetch_start.isoformat())
else:
    raw, source, errs = load_coin(code, fetch_start.isoformat())
if raw.empty:
    st.error(f"{name}({code}) 주가를 불러오지 못했어요.")
    with st.expander("자세한 오류"):
        st.write("\n".join(f"- {e}" for e in errs))
    st.stop()

# ---------------------------------------------------------------- 요약 숫자 (작은 글씨)
last = raw["Close"].iloc[-1]
prev = raw["Close"].iloc[-2] if len(raw) > 1 else last
chg = last - prev
col = UP if chg > 0 else DOWN if chg < 0 else "#555"
arrow = "▲" if chg > 0 else "▼" if chg < 0 else ""
yr = raw[raw.index >= raw.index[-1] - pd.Timedelta(days=365)]
med = float(raw["Close"].tail(250).median())
PREC = 0 if med >= 1000 else 2 if med >= 1 else 4 if med >= 0.01 else 8   # 가격 소수점 자리
money = (lambda x: f"${x:,.2f}") if mkt == "미국 주식" else (lambda x: f"{x:,.{PREC}f}원")
num = lambda x: f"{x:,.{2 if mkt == '미국 주식' else PREC}f}"
st.markdown(
    f"""<div style="line-height:1.5;margin:4px 0 2px">
<span style="font-size:15px;font-weight:600">{html.escape(str(name))}</span>
<span style="font-size:12px;color:gray"> {code} · {html.escape(str(market))}</span><br>
<span style="font-size:17px;font-weight:600;color:{col}">{money(last)}</span>
<span style="font-size:13px;color:{col}"> {arrow}{num(abs(chg))} ({chg / prev * 100:+.2f}%)</span>
<span style="font-size:12px;color:gray"> · {raw.index[-1]:%m/%d} {"일봉 종가(한국시간 9시 기준)" if mkt == "코인" else "종가"}</span><br>
<span style="font-size:12px;color:#444">52주 최고 <b style="color:{UP}">{num(yr['High'].max())}</b>
 · 최저 <b style="color:{DOWN}">{num(yr['Low'].min())}</b></span></div>""",
    unsafe_allow_html=True)
st.caption(f"데이터 출처: {source} · {raw.index[0]:%Y-%m-%d}부터 {len(raw):,}일 · "
           + ("24시간 거래, 오늘 봉은 진행 중" if mkt == "코인" else "장 마감 후 확정되는 일봉 기준(실시간 아님)"))
# ---------------------------------------------------------------- 봉 버튼 (차트 바로 위, 한 줄)
TF = {"일": ("일봉", "D"), "주": ("주봉", "W"), "월": ("월봉", "M"), "년": ("년봉", "Y")}
pick_tf = st.segmented_control("봉", list(TF), default="일", selection_mode="single",
                               key="tf", label_visibility="collapsed")
tf, rule = TF[pick_tf or "일"]
view_start = date(1990, 1, 1) if rule == "Y" else date.today() - timedelta(days=365)   # 처음 보여줄 구간: 1년 (년봉은 전체)

df = ind.resample_ohlcv(raw, rule)
c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

ma_colors = dict(MA_COLORS)
for k, n in enumerate(x for x in mas if x not in MA_COLORS):   # 직접 추가한 선의 색
    ma_colors[n] = EXTRA_COLORS[k % len(EXTRA_COLORS)]
calc = {f"MA{n}": ind.sma(c, n) for n in mas}
if "볼린저밴드" in overlays:
    calc["bb"] = ind.bollinger(c)
if "일목균형표" in overlays:
    calc["ich"] = ind.ichimoku(h, l, c)
lower_data = {
    "RSI": lambda: ind.rsi(c),
    "MACD": lambda: ind.macd(c),
    "스토캐스틱": lambda: ind.stochastic(h, l, c),
    "OBV": lambda: ind.obv(c, v),
}
lower_calc = {k: lower_data[k]() for k in lowers if k in lower_data}

mask = df.index >= pd.Timestamp(view_start)
if mask.sum() < 2:
    mask[:] = True
view = df[mask]
cut = lambda s: s[mask]

# ---------------------------------------------------------------- 차트
panels = [p for p in lowers if p in ("거래량", *lower_data)]
if engine.startswith("손가락"):
    chart_html, chart_h = build_html(
        df, view_start, chart_type=chart_type, mas={n: calc[f"MA{n}"] for n in mas}, ma_colors=ma_colors,
        ma_width=MA_WIDTH, bb=calc.get("bb"), ich=calc.get("ich"), panels=panels, lower=lower_calc,
        vol_ma=ind.sma(v, 20), log_y=log_y, up=UP, down=DOWN, prec=2 if mkt == "미국 주식" else PREC)
    components.html(chart_html, height=chart_h + 6)
    st.caption("두 손가락으로 벌리면 확대, 좁히면 축소(또는 +/− 버튼) · 한 손가락으로 좌우 이동 · "
               "차트를 짚으면 그날 값 표시 · 왼쪽으로 밀면 상장 초기 데이터까지 볼 수 있어요.")
    render_plotly = False
else:
    render_plotly = True

if render_plotly:
    rows = 1 + len(panels)
    heights = [0.55] + [0.45 / max(1, len(panels))] * len(panels) if panels else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=heights)
    x = view.index

    if chart_type == "캔들":
        fig.add_trace(go.Candlestick(
            x=x, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"], name="가격",
            increasing=dict(line=dict(color=UP), fillcolor=UP), decreasing=dict(line=dict(color=DOWN), fillcolor=DOWN),
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=x, y=view["Close"], name="종가", line=dict(color="#222", width=1.6)), row=1, col=1)

    for n in mas:
        fig.add_trace(go.Scatter(x=x, y=cut(calc[f"MA{n}"]), name=f"{n}이평",
                                 line=dict(color=ma_colors[n], width=1.2 * MA_WIDTH.get(n, 1))), row=1, col=1)
    if "bb" in calc:
        bb = calc["bb"][mask]
        fig.add_trace(go.Scatter(x=x, y=bb["upper"], name="BB 상단", line=dict(color="#8e8e8e", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=bb["lower"], name="BB 하단", line=dict(color="#8e8e8e", width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(142,142,142,0.08)"), row=1, col=1)
    if "ich" in calc:
        ic = calc["ich"][mask]
        fig.add_trace(go.Scatter(x=x, y=ic["tenkan"], name="전환선", line=dict(color="#d81b60", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=ic["kijun"], name="기준선", line=dict(color="#1e88e5", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=ic["span_a"], name="선행스팬1", line=dict(color="rgba(224,50,60,0.5)", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=ic["span_b"], name="선행스팬2", line=dict(color="rgba(47,111,214,0.5)", width=1),
                                 fill="tonexty", fillcolor="rgba(120,120,120,0.10)"), row=1, col=1)

    for r, p in enumerate(panels, start=2):
        if p == "거래량":
            colors = [UP if cl >= op else DOWN for op, cl in zip(view["Open"], view["Close"])]
            fig.add_trace(go.Bar(x=x, y=view["Volume"], name="거래량", marker_color=colors, opacity=0.7), row=r, col=1)
            vma = cut(ind.sma(v, 20))
            fig.add_trace(go.Scatter(x=x, y=vma, name="거래량 20평", line=dict(color="#555", width=1)), row=r, col=1)
        elif p == "RSI":
            fig.add_trace(go.Scatter(x=x, y=cut(lower_calc["RSI"]), name="RSI(14)", line=dict(color="#7b1fa2", width=1.2)), row=r, col=1)
            for lv in (30, 70):
                fig.add_hline(y=lv, line=dict(color="#aaa", width=1, dash="dot"), row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)
        elif p == "MACD":
            mc = lower_calc["MACD"][mask]
            fig.add_trace(go.Bar(x=x, y=mc["hist"], name="MACD 히스토그램",
                                 marker_color=[UP if val >= 0 else DOWN for val in mc["hist"].fillna(0)], opacity=0.6), row=r, col=1)
            fig.add_trace(go.Scatter(x=x, y=mc["macd"], name="MACD(12,26)", line=dict(color="#1565c0", width=1.2)), row=r, col=1)
            fig.add_trace(go.Scatter(x=x, y=mc["signal"], name="시그널(9)", line=dict(color="#ef6c00", width=1.2)), row=r, col=1)
        elif p == "스토캐스틱":
            stc = lower_calc["스토캐스틱"][mask]
            fig.add_trace(go.Scatter(x=x, y=stc["k"], name="%K(14,3)", line=dict(color="#c62828", width=1.2)), row=r, col=1)
            fig.add_trace(go.Scatter(x=x, y=stc["d"], name="%D(3)", line=dict(color="#1565c0", width=1.2)), row=r, col=1)
            for lv in (20, 80):
                fig.add_hline(y=lv, line=dict(color="#aaa", width=1, dash="dot"), row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)
        elif p == "OBV":
            fig.add_trace(go.Scatter(x=x, y=cut(lower_calc["OBV"]), name="OBV", line=dict(color="#00897b", width=1.2)), row=r, col=1)
        fig.update_yaxes(title_text=p, title_font_size=11, row=r, col=1)

    # 주말·휴장일 빈칸 없애기: 데이터에 없는 날짜를 축에서 건너뜀
    if tf == "일봉" and mkt != "코인" and len(x) > 1:
        weekdays = pd.bdate_range(x.min(), x.max())
        holidays = weekdays.difference(x).strftime("%Y-%m-%d").tolist()
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(values=holidays)])

    fig.update_layout(
        height=430 + 150 * len(panels),
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        dragmode="pan",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=10)),
        template="plotly_white",
    )
    fig.update_yaxes(type="log" if log_y else "linear", tickformat=",.2f" if PREC else ",", row=1, col=1)
    fig.update_yaxes(side="right")

    cfg = {"scrollZoom": True, "displaylogo": False,
           "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except TypeError:  # 예전 Streamlit
        st.plotly_chart(fig, use_container_width=True, config=cfg)
    st.caption("+/- 버튼으로 확대·축소, 더블탭하면 원래 크기로 돌아와요.")

# ---------------------------------------------------------------- 데이터 표 · 내려받기
with st.expander("데이터 표 / CSV 내려받기"):
    table = view[["Open", "High", "Low", "Close", "Volume"]].copy()
    table.columns = ["시가", "고가", "저가", "종가", "거래량"]
    table["등락률(%)"] = (view["Close"].pct_change() * 100).round(2)
    st.dataframe(table.iloc[::-1], height=320)
    st.download_button("CSV 내려받기", table.to_csv(encoding="utf-8-sig").encode("utf-8-sig"),
                       file_name=f"{code}_{tf}_{view.index[0]:%Y%m%d}_{view.index[-1]:%Y%m%d}.csv", mime="text/csv")

if errs:
    with st.expander("다른 데이터 소스 상태"):
        st.write("\n".join(f"- {e}" for e in errs))
st.caption("교육용 도구입니다. 투자 판단의 근거로 쓰기 전에 증권사 시세와 대조해 보세요.")

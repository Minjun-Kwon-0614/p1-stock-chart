"""P1 · 미션 1 — 주식 차트 앱

화면: 관심목록(여러 목록, 현재가·등락률) → 종목 검색(☆로 추가) → 차트.
한국 주식·미국 주식·코인(원화)의 캔들차트, 거래량, 이동평균, 볼린저밴드, 일목균형표,
RSI, MACD, 스토캐스틱, OBV를 보여준다. 관심목록은 이 기기 브라우저에 저장된다.

실행:  streamlit run app.py
"""
from __future__ import annotations

import html
import io
import json
import os
import time
import re
from datetime import date, timedelta

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

import importlib

import backtest as bt
import chart_lwc
import cloud
import experiment as ex
import bigmove as bm
import indicators as ind
import markets as mk
import scan
import trials

# 서버가 이전 버전의 보조 파일을 메모리에 들고 있지 않도록 매번 새로 읽는다 (r2 오류 원인)
importlib.reload(ind)
importlib.reload(chart_lwc)
importlib.reload(mk)
importlib.reload(cloud)
importlib.reload(bt)
importlib.reload(ex)
importlib.reload(bm)
importlib.reload(scan)
importlib.reload(trials)
build_html = chart_lwc.build_html

# 버전 표시: 버전 1 정리(2026-12-05) 이후 수정은 P1_ver1_r1, P1_ver1_r2 … 로 올림 (REV_N을 1씩)
VERSION = "ver2"
REV_N = 3                  # 0 = 버전 정리본, 이후 업데이트마다 +1
REV = f"P1_{VERSION}" + (f"_r{REV_N}" if REV_N else "")      # 예: P1_ver1_r2

st.set_page_config(page_title=REV, page_icon="📈", layout="wide")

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
    """코스피·코스닥 전 종목 (r18: KRX가 서버에서 막혀 네이버에서 받음). 실패하면 기본 목록."""
    df, ok, _src = mk.kr_listing()
    if not ok or df.empty:
        return FALLBACK, False
    return df, True


@st.cache_data(ttl=12 * 3600, show_spinner="미국 종목 목록 불러오는 중…")
def load_us_listing():
    return mk.us_listing()


@st.cache_data(ttl=12 * 3600, show_spinner="코인 목록 불러오는 중…")
def load_coin_listing():
    return mk.coin_listing()


def find_items(m: str, q: str, limit: int = 30) -> list[dict]:
    """시장(KR/US/COIN)에서 이름·코드로 종목 찾기 → [{m, c, n, x}] (이름이 검색어로 시작하는 종목 먼저)."""
    lst, _ok = (load_listing() if m == "KR" else load_us_listing() if m == "US" else load_coin_listing())
    ql = q.strip().lower()
    out = []
    if not ql:
        return out
    hay = (lst["Name"].astype(str) + " " + lst["Code"].astype(str) + " " +
           lst.get("NameEng", pd.Series("", index=lst.index)).astype(str)).str.lower()
    hit = lst[hay.str.contains(re.escape(ql), regex=True)]
    exact = hit["Code"].astype(str).str.lower() == ql
    starts = hit["Name"].astype(str).str.lower().str.startswith(ql)
    hit = hit.assign(_s=~exact, _t=~starts).sort_values(["_s", "_t"], kind="stable")
    for _, r in hit.head(limit).iterrows():
        out.append({"m": m, "c": str(r["Code"]), "n": str(r["Name"]), "x": str(r.get("Market", "") if m == "KR" else "")})
    qu = q.strip().upper()
    if not any(o["c"].upper() == qu for o in out):     # 목록에 없는 코드도 직접 시도
        if m == "KR" and re.fullmatch(r"\d{6}", qu):
            out.insert(0, {"m": m, "c": qu, "n": qu, "x": ""})
        elif m != "KR" and re.fullmatch(r"[A-Z0-9.\-]{1,12}", qu):
            out.insert(0, {"m": m, "c": qu, "n": qu, "x": ""})
    return out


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


def _naver_api(code: str, start: str) -> pd.DataFrame:
    """네이버 증권 차트 API: 상장일부터 수정주가 전체 (FinanceDataReader 0.9.210+의 네이버 소스와 같은 주소, ver2_r2)"""
    r = requests.get(f"https://api.stock.naver.com/chart/domestic/item/{code}/day", timeout=25, headers={"User-Agent": "Mozilla/5.0"},
                     params={"startDateTime": pd.Timestamp(start).strftime("%Y%m%d0000"), "endDateTime": date.today().strftime("%Y%m%d0000")})
    r.raise_for_status()
    rows = r.json()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).rename(columns={"localDate": "Date", "openPrice": "Open", "highPrice": "High", "lowPrice": "Low",
                                            "closePrice": "Close", "accumulatedTradingVolume": "Volume"})
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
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


# 네이버 1990-01~02월 가격은 여러 종목에서 액면분할 등이 반영되지 않은 옛 가격이다 (삼성전자 2/28 43,500 → 3/2 423).
# 맞는 비율을 알 수 없어 그 두 달은 모든 한국 종목에서 뺀다 (r36, FinanceDataReader PR #326·#327과 같은 처리)
KR_FIRST = pd.Timestamp("1990-03-02")


def price_jumps(df: pd.DataFrame) -> list:
    """한국 주식에서 하루 가격제한폭(최대 ±30%)을 크게 넘는 변화 → [(날짜, 변화율)]. 상장 첫날들은 뺀다."""
    c = df["Close"].pct_change().iloc[5:]
    c = c[(c < -0.35) | (c > 0.5)]
    return [(d, float(v)) for d, v in c.items()]


@st.cache_data(ttl=600, show_spinner="주가 불러오는 중…")
def load_prices(code: str, market: str, start: str) -> tuple[pd.DataFrame, str, list[str]]:
    """여러 소스를 시도해서 가장 오래된 날짜부터 있는 데이터를 고른다.

    요청한 시작일 근처(40일 이내)부터 데이터가 있는 소스를 찾으면 바로 멈춘다.
    """
    yahoo = f"YAHOO:{code}.{'KQ' if market.startswith('KOSDAQ') else 'KS'}"
    # KRX(fdr 'KRX:')는 쓰지 않는다: 액면분할이 반영되지 않은 당시 가격이다 (ver2_r2).
    # 2026-12-25부터 KRX 접속이 풀려, 예전에는 실패해서 넘어가던 이 소스의 가격이 그대로 들어오는 문제가 있었다
    sources = (("네이버", lambda: _naver_api(code, start)),
               ("네이버(이어 붙임)", lambda: _naver_stitched(code, start)),
               ("야후", lambda: _yahoo_adjusted(yahoo, start)))
    want = max(pd.Timestamp(start), KR_FIRST) + pd.Timedelta(days=40)
    best, best_label, errors = pd.DataFrame(), "", []
    for label, get in sources:
        if label == "야후" and not best.empty:
            break   # 야후는 수정주가 처리 방식이 달라서 앞의 소스가 모두 실패했을 때만 쓴다
        try:
            df = _normalize(get())
            df = df[df.index >= KR_FIRST]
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


# ================================================================ 화면 이동 · 관심목록
# 화면: list(관심목록) → search(+ 버튼, 종목 검색·별 추가) / chart(종목 차트)
# 관심목록은 이 기기의 브라우저에 저장된다 (localStorage, p1ui 컴포넌트가 담당)
p1ui = components.declare_component("p1ui", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "p1ui"))

MKT_OF = {"KR": "한국 주식", "US": "미국 주식", "COIN": "코인"}
CODE_OF = {v: k for k, v in MKT_OF.items()}
DEFAULT_LISTS = {"cur": 0, "lists": [{"name": "관심종목", "items": []}]}

ss = st.session_state
ss.setdefault("view", "list")          # 지금 화면
ss.setdefault("prev_view", "list")     # 차트에서 뒤로 갈 곳
ss.setdefault("save_seq", 0)
ss.setdefault("exit_seq", 0)
ss.setdefault("back_seen", 0)
ss.setdefault("edit", False)
ss.setdefault("seen_nonce", set())
ss.setdefault("auth", None)            # 로그인 정보 {email, access, refresh, uid, exp}
ss.setdefault("auth_seq", 0)           # 로그인 유지 정보를 기기에 저장할 때마다 +1
ss.setdefault("auth_save", None)
ss.setdefault("cloud_updated", "")


def _cloud():
    """Secrets에 Supabase 주소·키가 있으면 온라인 저장 사용. (객체, 안 될 때 이유)"""
    try:
        url = str(st.secrets.get("SUPABASE_URL", "")).strip()
        key = str(st.secrets.get("SUPABASE_KEY", "")).strip()
    except Exception:
        return None, "Streamlit Secrets가 아직 비어 있어요."
    if not url and not key:
        return None, "Secrets에 SUPABASE_URL과 SUPABASE_KEY가 없어요."
    if not url.startswith("https://"):
        return None, "SUPABASE_URL이 없거나 https:// 로 시작하지 않아요."
    if not key:
        return None, "SUPABASE_KEY가 없어요."
    return cloud.Cloud(url, key), ""


CLOUD, CLOUD_WHY = _cloud()


def remember_login(sess):
    ss.auth = sess
    ss.auth_save = json.dumps({"refresh": sess["refresh"], "email": sess["email"]})
    ss.auth_seq += 1


def forget_login():
    if ss.auth and CLOUD:
        CLOUD.sign_out(ss.auth["access"])
    ss.auth, ss.auth_save, ss.cloud_updated = None, "", ""
    ss.auth_seq += 1


def token() -> str:
    """만료가 가까우면 새 토큰으로 바꿔서 돌려줌"""
    if time.time() > ss.auth["exp"]:
        remember_login(CLOUD.refresh(ss.auth["refresh"]))
    return ss.auth["access"]


def pull_cloud(first: bool = False):
    """서버의 관심목록이 더 새로우면 가져오고, 서버에 아직 없으면 지금 목록을 올림"""
    data, upd = CLOUD.load(token())
    if data and isinstance(data.get("lists"), list) and data["lists"]:
        if upd != ss.cloud_updated:
            ss.lists, ss.cloud_updated = data, upd
            ss.save_seq += 1                      # 이 기기에도 같이 저장
    elif first:
        ss.cloud_updated = CLOUD.save(token(), ss.auth["uid"], ss.lists)


def save_lists():
    ss.save_seq += 1                              # 이 기기에 저장
    if ss.auth and CLOUD:                         # 로그인했으면 서버에도 저장
        try:
            ss.cloud_updated = CLOUD.save(token(), ss.auth["uid"], ss.lists)
            ss.cloud_err = ""
        except Exception as e:
            ss.cloud_err = f"서버 저장 실패: {e}"


def strat_dirty() -> bool:
    """기법 화면에서 설정을 바꾸고 아직 저장 안 했는지"""
    sid = ss.get("strat_id")
    d = ss.get("drafts", {}).get(sid)
    saved = next((x for x in ss.get("lists", {}).get("strategies", []) if x["id"] == sid), None)
    return bool(d and saved and json.dumps(d, sort_keys=True) != json.dumps(saved, sort_keys=True))


def go(view: str):
    if view == "chart":
        ss.prev_view = ss.view if ss.view != "chart" else ss.prev_view
    ss.view = view
    ss.edit = False


def new_event(ev) -> bool:
    """컴포넌트 이벤트는 같은 값이 다시 넘어올 수 있어 nonce로 한 번만 처리"""
    if not ev or not isinstance(ev, dict) or ev.get("nonce") in ss.seen_nonce:
        return False
    ss.seen_nonce.add(ev.get("nonce"))
    return True


# ---- 브리지: 저장된 관심목록 불러오기 · 저장 · 휴대폰 뒤로가기
bridge = p1ui(mode="bridge", save=json.dumps(ss.get("lists", DEFAULT_LISTS), ensure_ascii=False)
              if "lists" in ss else None, save_seq=ss.save_seq, exit_seq=ss.exit_seq,
              auth=ss.auth_save, auth_seq=ss.auth_seq, key="bridge", default=None)
if "lists" not in ss:
    if bridge is None:
        st.caption("관심목록 불러오는 중…")
        st.stop()
    try:
        data = json.loads(bridge.get("stored") or "null") or DEFAULT_LISTS
        assert isinstance(data.get("lists"), list) and data["lists"]
    except Exception:
        data = json.loads(json.dumps(DEFAULT_LISTS))
    ss.lists = data
    ss.back_seen = bridge.get("back", 0)
    if CLOUD and bridge.get("auth"):              # 이 기기에 로그인 정보가 남아 있으면 자동 로그인
        try:
            remember_login(CLOUD.refresh(json.loads(bridge["auth"])["refresh"]))
            pull_cloud(first=True)
        except Exception as e:
            ss.auth, ss.auth_save = None, ""
            ss.auth_seq += 1
            ss.cloud_err = f"자동 로그인 실패, 다시 로그인해 주세요 ({e})"
    st.rerun()                                    # 불러온 목록·로그인 정보를 기기에 반영

if bridge and bridge.get("back", 0) > ss.back_seen:       # 휴대폰·브라우저 뒤로가기
    ss.back_seen = bridge["back"]
    if ss.view == "chart":
        go(ss.prev_view if ss.prev_view != "chart" else "list")
    elif ss.view == "strat":                      # 기법 화면 → 기법 목록 (저장 안 한 내용 있으면 먼저 물어봄)
        if strat_dirty():
            ss.pop("leave_to", None)
            ss.ask_save = True
        else:
            go("sim")
    elif ss.view == "expx":                       # 실험 하나 → 실험 목록
        go("exp")
    elif ss.view == "screenx":                    # 검색 하나 → 종목검색 목록
        go("screen")
    elif ss.view in ("search", "screen", "sim", "exp"):  # 종목 추가·종목검색·시뮬레이션·실험 → 관심종목
        go("list")
    else:
        ss.ask_exit = True

L = ss.lists
L["cur"] = min(max(int(L.get("cur", 0)), 0), len(L["lists"]) - 1)
cur_list = L["lists"][L["cur"]]


def item_key(it):
    return f"{it['m']}:{it['c']}"


def in_list(m, c):
    return any(it["m"] == m and it["c"] == c for it in cur_list["items"])


def toggle(m, c, n, x, on):
    items = cur_list["items"]
    if on and not in_list(m, c):
        items.append({"m": m, "c": c, "n": n, "x": x})
    if not on:
        cur_list["items"] = [it for it in items if not (it["m"] == m and it["c"] == c)]
    save_lists()


def open_chart(m, c, n, x):
    ss.item = {"m": m, "c": c, "n": n, "x": x}
    go("chart")


@st.cache_data(ttl=60, show_spinner=False)
def load_quotes(keys: tuple):
    return mk.quotes([tuple(k.split(":", 1)) for k in keys])


def hrow(key: str | None = None):
    """가로 한 줄 컨테이너 (폰에서도 줄바꿈 안 됨). key를 주면 CSS로 위치 고정 가능. 예전 Streamlit이면 일반 컨테이너."""
    try:
        return st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute", key=key)
    except TypeError:
        try:
            return st.container(key=key)
        except TypeError:
            return st.container()


# 화면 맨 위 줄(← · 제목 · ☆ / ☰ · ＋)을 틀고정: 아래로 스크롤해도 그 자리에 남음.
# Streamlit 기본 상단 막대는 숨기고 그 자리를 고정 줄이 씀.
st.markdown("""<style>
header[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 0.5rem !important; }
/* key 클래스는 안쪽 상자에 붙고, 바깥 감싸개(stLayoutWrapper)가 같은 높이라서
   감싸개 쪽에 sticky를 줘야 실제로 고정된다 (r17에서 안 된 이유) */
[data-testid="stLayoutWrapper"]:has(> .st-key-top_list),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_search),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_screen),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_sim),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_strat),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_exp),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_expx),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_screenx),
[data-testid="stLayoutWrapper"]:has(> .st-key-top_chart) {
  position: sticky; top: 0; z-index: 1000; background: #ffffff;
}
.st-key-top_list, .st-key-top_search, .st-key-top_screen, .st-key-top_sim, .st-key-top_strat, .st-key-top_chart,
.st-key-top_exp, .st-key-top_expx, .st-key-top_screenx {
  background: #ffffff; padding: 6px 0 8px; border-bottom: 1px solid #eceef0;
}
/* 아래 탭 바: 화면 맨 아래에 고정 */
[data-testid="stLayoutWrapper"]:has(> .st-key-tabbar) {
  position: fixed; left: 0; right: 0; bottom: 0; z-index: 1001; background: #ffffff;
  border-top: 1px solid #e3e6e9; box-shadow: 0 -2px 8px rgba(0,0,0,.04);
  padding: 4px 8px calc(4px + env(safe-area-inset-bottom));
}
.st-key-tabbar { gap: 4px !important; max-width: 720px; margin: 0 auto; }
.st-key-tabbar > div { flex: 1 1 0 !important; min-width: 0; }
.st-key-tabbar button p { font-size: 11.5px !important; white-space: normal; line-height: 1.2; word-break: keep-all; }
.st-key-tabbar button { width: 100%; border: 0 !important; background: transparent !important; padding: 0 2px !important;
  min-height: 50px; color: #8a9097 !important; font-weight: 600; box-shadow: none !important; }
[data-testid="stMainBlockContainer"]:has(.st-key-tabbar) { padding-bottom: 88px !important; }
/* 조건 카드 머리줄: 설명(왼쪽, 줄바꿈 가능) + ✕(오른쪽, 항상 보임) */
[class*="st-key-condhdr_"] { flex-wrap: nowrap !important; align-items: center !important; }
/* 묶는 방법 줄: 버튼 오른쪽에 작은 숫자 칸 (좁으면 다음 줄로) */
[class*="st-key-fltrow_"] { align-items: center !important; gap: 4px !important; justify-content: flex-start !important; flex-wrap: nowrap !important; }
[class*="st-key-fltrow_"] [data-testid="stCheckbox"] { min-width: 102px; flex: 0 0 auto; }
[class*="st-key-fltrow_"] button { min-width: 34px !important; padding: 0 !important; min-height: 38px; }
[class*="st-key-fltrow_"] input { padding: 0 6px !important; text-align: center; }
[class*="st-key-logicrow_"] { align-items: center !important; gap: 6px !important; justify-content: flex-start !important; }
[class*="st-key-condhdr_"] > div:first-child { flex: 1 1 auto !important; min-width: 0 !important; }
[class*="st-key-condhdr_"] > div:last-child { flex: 0 0 auto !important; }
</style>""", unsafe_allow_html=True)


def wide_button(label, **kw):
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, use_container_width=True, **kw)


TABS = [("list", "★ 관심종목"), ("screen", "🔍 종목검색"), ("sim", "📊 시뮬레이션"), ("exp", "🧪 실험")]


def tab_bar(before_go=None):
    """화면 맨 아래 고정 탭 (관심종목 · 종목검색 · 시뮬레이션 · 실험 · 빈칸). 차트·종목 추가 화면에서는 안 보임.
    before_go(탭): 기법 화면처럼 나가기 전에 확인이 필요하면 False를 돌려 이동을 막음 (r25)"""
    active = {"strat": "sim", "expx": "exp", "screenx": "screen"}.get(ss.view, ss.view)
    st.markdown(f"<style>.st-key-tab_{active} button {{ color: #e0323c !important; }}</style>",
                unsafe_allow_html=True)
    with hrow("tabbar"):
        for v, label in TABS:
            if st.button(label, key=f"tab_{v}") and v != ss.view:
                if before_go is None or before_go(v):
                    go(v)
                st.rerun()
        # 맨 오른쪽 칸은 비워 둠: Streamlit Cloud가 오른쪽 아래에 띄우는 왕관·프로필 아이콘 자리
        st.markdown("<div class='tab-spacer'></div>", unsafe_allow_html=True)


# ---- 종료 확인 창
if ss.get("ask_exit"):
    ss.ask_exit = False          # 창을 X로 닫아도 다시 안 뜨게 한 번만 띄움
    @st.dialog("앱을 종료할까요?")
    def exit_dialog():
        st.write("관심목록은 이 기기에 저장돼 있어요.")
        with hrow():
            if st.button("취소"):
                st.rerun()
            if st.button("종료", type="primary"):
                ss.exit_seq += 1
                ss.exiting = True
                st.rerun()
    exit_dialog()

if ss.get("exiting"):
    st.info("종료 중이에요. 화면이 그대로면 브라우저 탭이나 앱을 직접 닫아 주세요.")
    if st.button("계속 쓰기"):
        ss.exiting = False
        st.rerun()

def account_box():
    """로그인 / 회원가입 / 로그아웃"""
    if not CLOUD:
        st.write("**온라인 저장이 아직 설정되지 않았어요.**")
        st.caption(CLOUD_WHY + " share.streamlit.io → 내 앱 ⋮ → Settings → Secrets에 아래 두 줄을 넣고 Save 하세요.")
        st.code('SUPABASE_URL = "https://xxxx.supabase.co"\nSUPABASE_KEY = "sb_publishable_..."', language="toml")
        return
    if ss.auth:
        st.write(f"**{ss.auth['email']}**")
        st.caption("관심목록이 서버에 저장돼서 다른 기기에서 같은 계정으로 로그인하면 그대로 보여요.")
        if st.button("로그아웃", key="logout"):
            forget_login()
            st.rerun()
        return
    mode = st.segmented_control("계정", ["로그인", "회원가입"], default="로그인", key="acct_mode",
                                label_visibility="collapsed") or "로그인"
    email = st.text_input("이메일", key="acct_email").strip()
    pw = st.text_input("비밀번호 (6자 이상)", type="password", key="acct_pw")
    if st.button(mode, type="primary", key="acct_go"):
        if not email or not pw:
            st.warning("이메일과 비밀번호를 넣어 주세요.")
            return
        ok = False
        try:
            if mode == "로그인":
                sess = CLOUD.sign_in(email, pw)
            else:
                sess = CLOUD.sign_up(email, pw)
                if sess is None:
                    st.success("가입 완료! 메일함의 인증 링크를 누른 뒤 '로그인'으로 들어오세요.")
                    return
            remember_login(sess)
            pull_cloud(first=True)
            ss.cloud_err = ""
            ok = True
        except cloud.CloudError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"연결 실패: {e}")
        if ok:
            st.rerun()   # try 밖에서 (st.rerun은 내부적으로 예외를 써서 화면을 다시 그림)
    st.caption("처음 로그인하면 지금 이 기기의 목록이 서버로 올라가요. 서버에 이미 목록이 있으면 그걸 불러와요.")


# ================================================================ 화면 1: 관심목록
if ss.view == "list":
    if ss.auth and CLOUD:                          # 다른 기기에서 바꾼 내용 가져오기
        try:
            pull_cloud()
            L = ss.lists
            L["cur"] = min(max(int(L.get("cur", 0)), 0), len(L["lists"]) - 1)
            cur_list = L["lists"][L["cur"]]
        except Exception as e:
            ss.cloud_err = f"서버에서 불러오기 실패: {e}"
    if ss.get("cloud_err"):
        st.warning(ss.cloud_err)
    with st.container(key="top_list"):          # 프로젝트 이름 + ☰·＋ 줄을 함께 고정
        st.markdown(f"<div style='font-size:13px;font-weight:600;color:#555;margin:-2px 0 -6px'>{REV}</div>",
                    unsafe_allow_html=True)
        with hrow():
            with st.popover(f"☰ {cur_list['name']}"):
                st.caption("목록 선택")
                for i, lst in enumerate(L["lists"]):
                    mark = "✓ " if i == L["cur"] else ""
                    if st.button(f"{mark}{lst['name']} ({len(lst['items'])})", key=f"sel_{i}"):
                        L["cur"] = i
                        save_lists()
                        st.rerun()
                st.divider()
                new_name = st.text_input("새 목록 이름", key="new_list_name", placeholder="예: 반도체")
                if st.button("새 목록 만들기"):
                    L["lists"].append({"name": (new_name or f"목록 {len(L['lists']) + 1}").strip()[:20], "items": []})
                    L["cur"] = len(L["lists"]) - 1
                    save_lists()
                    st.rerun()
                ren = st.text_input("지금 목록 이름 바꾸기", key="ren_list_name", placeholder=cur_list["name"])
                if st.button("이름 바꾸기") and ren.strip():
                    cur_list["name"] = ren.strip()[:20]
                    save_lists()
                    st.rerun()
                if len(L["lists"]) > 1 and st.button(f"‘{cur_list['name']}’ 목록 삭제"):
                    L["lists"].pop(L["cur"])
                    L["cur"] = 0
                    save_lists()
                    st.rerun()
            with st.popover("👤" if ss.auth else "로그인"):
                account_box()
            if st.button("편집" if not ss.edit else "완료", key="edit_btn"):
                ss.edit = not ss.edit
                st.rerun()
            if st.button("＋", key="add_btn", help="종목 검색해서 추가"):
                go("search")
                st.rerun()

    items = cur_list["items"]
    qs = load_quotes(tuple(item_key(it) for it in items)) if items else {}
    rows = [{"k": item_key(it), "n": it["n"], "c": it["c"],
             "label": {"KR": it.get("x") or "국내", "US": "미국", "COIN": "코인"}[it["m"]]} for it in items]
    ev = p1ui(mode="list", items=rows, quotes=qs, edit=ss.edit, key=f"list_{L['cur']}", default=None,
              empty="오른쪽 위 ＋ 버튼을 눌러 종목을 검색하고 ☆를 눌러 추가하세요.")
    if new_event(ev):
        i = ev.get("i", -1)
        if 0 <= i < len(items):
            it = items[i]
            if ev["type"] == "remove":
                toggle(it["m"], it["c"], it["n"], it.get("x", ""), False)
                st.rerun()
            elif ev["type"] == "open":
                open_chart(it["m"], it["c"], it["n"], it.get("x", ""))
                st.rerun()
        if ev["type"] == "reorder":                    # 끌어서 순서 바꾸기
            order = ev.get("order") or []
            if sorted(order) == list(range(len(items))):
                cur_list["items"] = [items[k] for k in order]
                save_lists()
                st.rerun()
    if items:
        st.caption("현재가·등락률은 1분마다 새로 받아요. 국내·미국은 전일 종가 대비, 코인은 한국시간 오전 9시 기준.")
    where = (f"서버에 저장 중 ({ss.auth['email']})" if ss.auth else
             "이 기기에만 저장 중 · 로그인하면 다른 기기에서도 같은 목록" if CLOUD else "이 기기에만 저장 중")
    st.caption(f"{REV} · {where}")
    tab_bar()
    st.stop()

# ================================================================ 화면 1-3: 시뮬레이션 (탭) — 내 기법 목록
def strategies() -> list:
    return L.setdefault("strategies", [])


def _clear_strat_widgets(sid: str):
    """입력칸에 남은 값 지우기 (저장 안 하고 나갈 때, 다시 들어올 때 저장된 값으로 보이게)"""
    for k in [k for k in ss.keys() if isinstance(k, str) and k.startswith(f"st_{sid}_")]:
        del ss[k]


def open_strategy(sid: str):
    ss.strat_id = sid
    ss.setdefault("drafts", {}).pop(sid, None)       # 새로 들어올 때는 저장된 내용으로 시작
    _clear_strat_widgets(sid)
    go("strat")


if ss.view == "sim":
    S = strategies()
    with st.container(key="top_sim"):
        st.markdown(f"<div style='font-size:13px;font-weight:600;color:#555;margin:-2px 0 -6px'>{REV}</div>",
                    unsafe_allow_html=True)
        with hrow():
            st.markdown("**📊 시뮬레이션** <span style='color:gray;font-size:13px'>기법 목록</span>", unsafe_allow_html=True)
            if S and st.button("편집" if not ss.edit else "완료", key="sedit_btn"):
                ss.edit = not ss.edit
                st.rerun()
            if st.button("＋", key="sadd_btn", help="새 기법 만들기"):
                s_new = bt.new_strategy(len(S) + 1)
                S.append(s_new)
                save_lists()
                open_strategy(s_new["id"])
                st.rerun()
    res_all = ss.setdefault("sim_results", {})
    rows = []
    for s_ in S:
        r = res_all.get(s_["id"])
        rt, rs, rc = ("", "", "")
        if r:
            v = r["stats"]["총수익률"]
            rt, rs, rc = f"{v * 100:+.1f}%", r["label"], ("u" if v > 0 else "d" if v < 0 else "z")
        rows.append({"k": s_["id"], "n": s_["name"], "c": "", "sub": bt.summary(s_), "rt": rt, "rs": rs, "rc": rc})
    ev = p1ui(mode="list", items=rows, quotes={}, edit=ss.edit, key="slist", default=None,
              empty="오른쪽 위 ＋를 눌러 첫 기법을 만들어 보세요. 매수·매도 조건과 손절·익절을 정하고 과거 데이터로 돌려볼 수 있어요.")
    if new_event(ev):
        i = ev.get("i", -1)
        if ev["type"] == "reorder":
            order = ev.get("order") or []
            if sorted(order) == list(range(len(S))):
                L["strategies"] = [S[k] for k in order]
                save_lists()
                st.rerun()
        elif 0 <= i < len(S):
            if ev["type"] == "remove":
                S.pop(i)
                save_lists()
                st.rerun()
            elif ev["type"] == "open":
                open_strategy(S[i]["id"])
                st.rerun()
    st.caption("기법을 누르면 조건을 정하고 실행할 수 있어요. 오른쪽 숫자는 이번에 마지막으로 돌린 결과예요.")
    tab_bar()
    st.stop()

# ---------------------------------------------------------------- 종목 고르기 (시뮬레이션·실험 공통)
def target_picker(K) -> dict | None:
    """관심목록 종목 또는 직접 입력(이름·코드 검색) → {m, c, n, x}"""
    pool, seen = [], set()
    for lst_ in L["lists"]:
        for it_ in lst_["items"]:
            if item_key(it_) not in seen:
                seen.add(item_key(it_))
                pool.append(it_)
    labels = [f"{it_['n']} ({it_['c']}) · {MKT_OF[it_['m']]}" for it_ in pool] + ["직접 입력"]
    pick = st.selectbox("종목", range(len(labels)), format_func=lambda i: labels[i], key=K("run_pick"))
    if pick != len(pool):
        return pool[pick]
    mm = st.segmented_control("시장", list(CODE_OF), default="한국 주식", key=K("run_mkt")) or "한국 주식"
    qq = st.text_input("종목명 또는 코드", key=K("run_code"),
                       placeholder="예: 알테오젠, 005930, 애플, AAPL, 비트코인").strip()
    if not qq:
        return None
    cands = find_items(CODE_OF[mm], qq)
    if not cands:
        st.caption("찾는 종목이 없어요. 한국 주식은 6자리 코드, 미국 주식은 티커(AAPL), 코인은 기호(BTC)로 넣어 보세요.")
        return None
    ci = st.selectbox(f"찾은 종목 {len(cands)}개", range(len(cands)), key=K("run_cand"),
                      format_func=lambda i: f"{cands[i]['n']} ({cands[i]['c']}) · {cands[i]['x'] or mm}")
    return cands[min(ci or 0, len(cands) - 1)]


def load_target(t: dict):
    if t["m"] == "KR":
        return load_prices(t["c"], t.get("x") or "KOSPI", "1990-01-01")
    if t["m"] == "US":
        return load_us(t["c"], "1990-01-01")
    return load_coin(t["c"], "1990-01-01")


# ================================================================ 화면 1-4: 실험 (탭, r20) — 여러 기법·조합을 한 종목에 비교
def experiments() -> list:
    return L.setdefault("experiments", [])


def tech_options(chosen=()) -> dict:
    """실험에 쓸 수 있는 기법: 기본 기법 1~10 → 내 기법 → 시뮬레이션 탭에서 만든 기법"""
    opts = {f"p:{k}": bt.preset_label(k) for k, v in bt.PRESETS.items() if not v.get("tbd")}
    for s_ in strategies():
        if s_.get("kind", "custom") == "custom":
            opts[f"s:{s_['id']}"] = f"시뮬레이션 · {s_['name']}"
    latest = {}                                      # 숫자 비교에서 넣은 기법: 기본 기법마다 하나만 (r35)
    for k in [*L.get("variants", []), *chosen]:      # 이 실험에서 고른 것 > 가장 최근에 넣은 것
        if k.startswith("v:") and ex.num_label(k):
            latest[k.split(":")[1]] = k
    for k in latest.values():
        opts[k] = f"숫자 · {ex.num_label(k)}"
    return opts


def tech_spec(key: str):
    if key.startswith("v:"):
        return ex.num_spec(key)
    if key.startswith("p:"):
        base = bt.new_strategy(1)
        base["kind"] = key[2:]
        return bt.effective(base) if key[2:] in bt.PRESETS else None
    s_ = next((x for x in strategies() if x["id"] == key[2:]), None)
    return bt.effective(s_) if s_ else None


def exp_chart(raw_, exact, market: str, marks: list | None = None, start=None, lines: dict | None = None):
    """매수▲·매도▼ 표시가 있는 차트 (실험 결과·숫자 비교 공통)"""
    mk_ = list(marks or [])
    for _, t_ in (exact["trades"].iterrows() if exact else ()):
        mk_.append({"time": f"{t_['매수일']:%Y-%m-%d}", "position": "belowBar", "color": UP, "shape": "arrowUp", "text": "매수"})
        mk_.append({"time": f"{t_['매도일']:%Y-%m-%d}", "position": "aboveBar", "color": DOWN, "shape": "arrowDown", "text": "매도"})
    if exact and exact["open"]:
        mk_.append({"time": f"{exact['open']['entry']:%Y-%m-%d}", "position": "belowBar", "color": UP,
                    "shape": "arrowUp", "text": "매수"})
    mk_.sort(key=lambda d: d["time"])
    med_ = float(raw_["Close"].tail(250).median())
    html_, h_ = build_html(raw_, start if start is not None else exact["equity"].index[0], chart_type="캔들",
                           mas=lines or {}, ma_colors=dict(zip(lines or {}, ("#f59e0b", "#7c3aed", "#111827", "#2563eb"))),
                           bb=None, ich=None, panels=["거래량"], lower={}, vol_ma=ind.sma(raw_["Volume"], 20),
                           log_y=False, up=UP, down=DOWN, main_h=300, pane_h=80, markers=mk_,
                           prec=2 if market == "US" else (0 if med_ >= 1000 else 2 if med_ >= 1 else 4))
    components.html(html_, height=h_ + 6)


def new_experiment(n: int) -> dict:
    return {"id": __import__("uuid").uuid4().hex[:8], "name": f"실험 {n}", "techs": [], "target": None,
            "per": "전체", "size": 3}


def jump_note(r: dict):
    """실험에 쓴 한국 주식 데이터에 이상한 급변이 있으면 알려준다 (r36)."""
    raw_ = r.get("raw")
    if raw_ is None or r["target"]["m"] != "KR":
        return
    js = price_jumps(raw_.loc[r["start"]:])
    if js:
        st.warning("이 종목은 하루에 가격제한폭을 크게 넘게 변한 날이 있어요: "
                   + ", ".join(f"{d:%Y-%m-%d} {v * 100:+.0f}%" for d, v in js[:4]) + (f" 외 {len(js) - 4}일" if len(js) > 4 else "")
                   + ". 감자·분할이 가격에 반영되지 않았거나 거래정지 뒤 재개한 날일 수 있어서, 수익률이 틀릴 수 있어요.")


def number_view(exp: dict, K):
    """숫자 비교 (r34): 기본 기법의 숫자를 바꿔 25가지씩 비교하고, 고른 숫자를 조합 찾기의 기법으로 넣는다."""
    eid = exp["id"]
    with st.expander("❓ 어떻게 보면 되나요?"):
        st.markdown(
            "1. 기법과 종목을 고르고 **실행**하면, 기법마다 숫자를 25가지로 바꿔 돌려요. 가운데가 기본값이에요.\n"
            "2. 아래 **요약표**에서 기본값과 추천 숫자를 비교해요.\n"
            "3. **숫자판**에서 색을 봐요. 빨강은 단순보유보다 많이 번 숫자, 파랑은 적게 번 숫자예요.\n"
            "4. **빨간 칸이 모여 있으면** 숫자가 조금 달라도 통하는 기법이에요. **한 칸만 빨가면** 우연일 가능성이 커요.\n"
            "5. 칸을 누르면 그 숫자의 결과와 차트가 나와요. 마음에 들면 **조합 찾기에 넣기**를 누르고 🧩 조합 찾기로 가세요. 같은 기법은 마지막에 넣은 숫자 하나만 남아요.\n\n"
            "**추천(★)**은 수익률 1등이 아니라, **옆 칸들까지 고르게 좋은** 숫자예요. (자신과 옆 칸 최대 9칸의 중간값이 가장 큰 칸)")
    names = {b: f"기법{b[1:]} · {v[0]}" for b, v in ex.NUM.items()}
    bases = st.multiselect("숫자를 바꿔 볼 기법", list(names), default=list(names), format_func=lambda b: names[b], key=K("nbases"))
    st.caption(f"기법 {len(bases)}개 × 25가지 = {len(bases) * 25}번 돌려요. 조합 찾기보다 훨씬 빨리 끝나요.")
    t = exp.get("target")
    if st.button("🔢 숫자 비교 실행", type="primary", key=K("ngo"), disabled=not (bases and t)):
        with st.spinner("데이터 불러오는 중…"):
            raw_, _, _ = load_target(t)
        if raw_.empty:
            st.error(f"{t['n']} 데이터를 불러오지 못했어요.")
        else:
            yrs = {"3년": 3, "5년": 5, "10년": 10}.get(exp["per"])
            bar = st.progress(0.0, text="계산 시작…")
            try:
                q = ex.run_numbers(raw_, sorted(bases, key=list(names).index), fractional=(t["m"] == "COIN"),
                                   start=raw_.index[-1] - pd.DateOffset(years=yrs) if yrs else raw_.index[0],
                                   progress=lambda f, x: bar.progress(min(max(f, 0.0), 1.0), text=x))
                q["target"], q["set"] = dict(t), exp["per"]
                ss.setdefault("num_results", {})[eid] = q
            except Exception as e:
                st.error(f"계산 실패: {e}")
            bar.empty()
    q = ss.get("num_results", {}).get(eid)
    if not q:
        return
    if q["target"] != t or q["set"] != exp["per"]:
        st.caption("⚠️ 종목이나 기간을 바꿨어요. 아래는 이전 설정의 결과예요 — 다시 실행해 주세요.")
    pc = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    B, lab = q["bases"], ex.num_short
    st.markdown(f"<div style='font-size:12.5px;color:#666;margin-top:6px'>{html.escape(q['target']['n'])} · {q['per']} · 계산 {ex._fmt_sec(q['secs'])}"
                f" · 같은 기간 단순보유 <b>{pc(q['bh'])}</b></div>", unsafe_allow_html=True)
    jump_note(q)

    def put(keys: list):
        """고른 숫자 기법을 목록에 넣고, 이 실험의 조합 찾기 기법에서 같은 기법 자리를 바꾼다."""
        full = []
        for k in keys:
            b = k.split(":")[1]
            same = [i for i, x in enumerate(exp["techs"]) if x.startswith(f"v:{b}:")] or \
                   [i for i, x in enumerate(exp["techs"]) if x == f"p:{b}"]
            if same:                                 # 같은 기법이 있으면 그 자리를 마지막 숫자로 바꿈
                exp["techs"][same[0]] = k
            elif len(exp["techs"]) < 10:
                exp["techs"].append(k)
            else:
                full.append(ex.num_label(k))
            used = {x for e_ in experiments() for x in e_.get("techs", [])}      # 다른 실험이 쓰는 숫자는 지우지 않음
            L["variants"] = [x for x in L.get("variants", []) if x != k and (not x.startswith(f"v:{b}:") or x in used)] + [k]
        ss.pop(K("techs"), None)
        save_lists()
        ss[K("nmsg")] = (f"{len(keys) - len(full)}개를 🧩 조합 찾기의 기법에 넣었어요. 위의 실험 종류에서 조합 찾기를 눌러 확인하세요."
                         + (f" 자리가 없어서 못 넣은 것: {', '.join(full)} (기법 고르기 목록에는 있어요)" if full else ""))
        st.rerun()

    if ss.get(K("nmsg")):
        st.success(ss.pop(K("nmsg")))
    st.markdown("**요약: 기본값과 추천 숫자**")
    st.dataframe(pd.DataFrame([{
        "기법": names[b], "기본값": pc(v["cells"][v["mid"]]["ret"]), "★ 추천 숫자": lab(v["cells"][v["best"]]["key"]),
        "추천 수익률": pc(v["cells"][v["best"]]["ret"]), "옆 칸 중간값": pc(v["cells"][v["best"]]["around"]),
        "거래": v["cells"][v["best"]]["n"], "낙폭": pc(v["cells"][v["best"]]["mdd"]),
        "단순보유 이긴 칸": f"{sum(c['ret'] > q['bh'] for c in v['cells'].values())}/{len(v['cells'])}"} for b, v in B.items()]), hide_index=True)
    st.caption("'단순보유 이긴 칸'이 많을수록 숫자에 덜 민감한 기법이에요.")
    if st.button(f"★ 추천 숫자 {len(B)}개 모두 🧩 조합 찾기에 넣기", key=K("nall")):
        put([v["cells"][v["best"]]["key"] for v in B.values()])

    st.markdown("**숫자판**")
    b = st.selectbox("자세히 볼 기법", list(B), format_func=lambda x: names[x], key=K("nbase"))
    if b not in B:
        b = next(iter(B))
    v = B[b]
    _, an, A, bn, BB, _, _ = ex.NUM[b]
    SHOW = {"ret": "수익률(%)", "win": "승률(%)", "mdd": "낙폭(%)", "n": "거래"}
    what = st.segmented_control("칸에 보여줄 값", list(SHOW), default="ret", format_func=lambda k: SHOW[k], key=K("nwhat")) or "ret"
    txt = lambda c: "-" if c[what] is None else f"{c[what]:,}" if what == "n" else f"{c[what] * 100:,.0f}"
    row0 = f"{an}＼{bn}"
    grid = pd.DataFrame([{row0: f"{a:g}", **{f"{x:g}": ("★" if (i, j) == v["best"] else "") + ("기본 " if (i, j) == v["mid"] else "")
                                            + txt(v["cells"][(i, j)]) for j, x in enumerate(BB)}} for i, a in enumerate(A)])

    def paint(_):                                      # 단순보유보다 많이 벌면 빨강, 적게 벌면 파랑 (차이가 클수록 진하게)
        css = pd.DataFrame("", index=grid.index, columns=grid.columns)
        bh_ = max(1 + q["bh"], 1e-6)
        for (i, j), c in v["cells"].items():
            d = float(np.log(max(1 + c["ret"], 1e-6) / bh_))
            css.iat[i, j + 1] = f"background-color: rgba({'224,50,60' if d > 0 else '47,111,214'},{min(abs(d) / 2, 1) * 0.5 + 0.06:.2f})"
        return css
    tkey = K(f"ngrid_{b}_{what}_{int(q['secs'] * 1e6) % 10 ** 6}")
    pick = v["best"]
    try:
        for c_ in ((ss.get(tkey) or {}).get("selection") or {}).get("cells") or []:
            i_, col = (c_[0], c_[1]) if isinstance(c_, (list, tuple)) else (c_.get("row"), c_.get("column"))
            if col in list(grid.columns)[1:]:
                pick = (int(i_), list(grid.columns).index(col) - 1)
    except Exception:
        pick = v["best"]
    st.dataframe(grid.style.apply(paint, axis=None), hide_index=True, key=tkey, on_select="rerun", selection_mode="single-cell")
    st.caption(f"세로 = {an}, 가로 = {bn}. 색은 항상 수익률 기준이에요 (빨강 = 단순보유보다 많이 범). 칸을 누르면 아래가 바뀌어요.")
    c = v["cells"][pick]
    lonely = (1 + c["ret"]) > 1.5 * max(1 + c["around"], 1e-6) and c["ret"] > 0
    tag = " · ".join(x for x in ("★ 추천" if pick == v["best"] else "", "기본값" if pick == v["mid"] else "",
                                 "수익률 1등" if pick == v["top"] else "") if x)
    st.markdown(
        f"<div style='border:1px solid #e3e6e9;border-radius:10px;padding:10px 12px;margin:6px 0;line-height:1.65'>"
        f"<div style='font-size:12.5px;color:#666'>{tag or '고른 숫자'}</div><div style='font-size:15px'><b>{html.escape(ex.num_label(c['key']))}</b></div>"
        f"<div style='font-size:14px'>수익률 <b style='color:{UP if c['ret'] > 0 else DOWN}'>{pc(c['ret'])}</b> · 승률 "
        f"{'-' if c['win'] is None else format(c['win'] * 100, '.0f') + '%'} · 거래 {c['n']}회 · 낙폭 {pc(c['mdd'])}</div>"
        f"<div style='font-size:12.5px;color:#555'>옆 칸까지의 중간값 {pc(c['around'])} · 단순보유 {pc(q['bh'])}</div>"
        + ("<div style='font-size:12.5px;color:#b26a00'>⚠️ 옆 숫자보다 혼자 많이 높아요. 우연히 맞은 숫자일 수 있어요.</div>" if lonely else "")
        + ("<div style='font-size:12.5px;color:#b26a00'>⚠️ 거래가 10번도 안 돼서 판단하기에 부족해요.</div>" if c["n"] < 10 else "")
        + "</div>", unsafe_allow_html=True)
    if st.button(f"➕ {ex.num_label(c['key'])} 🧩 조합 찾기에 넣기", key=K("nadd")):
        put([c["key"]])
    exp_chart(q["raw"], bt.run(q["raw"], ex.num_spec(c["key"]), start=q["start"], fractional=q["fractional"]), q["target"]["m"])


# 전환 신호를 다른 종목에서도 확인할 때 쓰는 대표 종목 (오래 상장돼 있고 업종이 다른 것)
CHECK = {"KR": [("005930", "삼성전자"), ("000660", "SK하이닉스"), ("005380", "현대차"), ("005490", "POSCO홀딩스"), ("066570", "LG전자"),
                ("015760", "한국전력"), ("017670", "SK텔레콤"), ("000100", "유한양행"), ("051910", "LG화학")],
         "US": [("AAPL", "애플"), ("MSFT", "마이크로소프트"), ("KO", "코카콜라"), ("JPM", "JP모건"), ("XOM", "엑슨모빌"),
                ("JNJ", "존슨앤드존슨"), ("WMT", "월마트"), ("GE", "GE"), ("INTC", "인텔")],
         "COIN": [("BTC", "비트코인"), ("ETH", "이더리움"), ("XRP", "리플"), ("ADA", "에이다"), ("DOGE", "도지코인"), ("ETC", "이더리움클래식")]}


def turn_view(exp: dict, K):
    """전환 신호 찾기 (r39): '이런 일이 있고 나면 장이 바뀌었다'를 상승·하락 따로 찾는다."""
    eid = exp["id"]
    n_r = len(ex.turn_rules())
    st.caption(f"이 종목의 과거에서 **상승장 시작 신호**와 **하락장 시작 신호**를 찾아요. 신호 {n_r}가지씩 모두 짝지어 {n_r ** 2:,}개 기준을 비교해요.")
    with st.expander("❓ 어떤 조건을 시험하고, 어떻게 채점하나요?"):
        st.markdown("**조건** (이 중 최대 3개를 모두 만족하면 신호)\n\n" + "\n".join(f"- {u} / {d}" for _, u, d in ex.TURN.values())
                    + "\n\n**채점**\n\n- 상승장: 시작 신호 다음 날 시가에 사서 하락장 신호 다음 날 시가에 팔았을 때 **벌었나**\n"
                      "- 하락장: 반대로 하락장 신호에 사서 상승장 신호에 팔았을 때 **잃었나** (잃어야 맞힌 것)\n"
                      "- 상승장·하락장이 3번 이상씩 나오고, 아래에서 고른 기간 이상 이어진 기준만 봐요\n\n"
                      "**맞힌 비율은 절반이 안 돼도 괜찮아요.** 추세를 따라가는 방법은 작게 여러 번 틀리고 크게 몇 번 맞히는 게 보통이라, "
                      "**한 번당 평균**과 함께 보세요.")
    LEN = {20: "1개월", 60: "3개월", 120: "6개월", 250: "1년"}
    ml = st.segmented_control("장이 평균 이만큼은 이어져야 해요", list(LEN), default=60, format_func=lambda k: LEN[k], key=K("ulen")) or 60
    t = exp.get("target")
    if st.button("🔎 전환 신호 찾기 실행", type="primary", key=K("ugo"), disabled=not t):
        with st.spinner("데이터 불러오는 중…"):
            raw_, _, _ = load_target(t)
        if raw_.empty:
            st.error(f"{t['n']} 데이터를 불러오지 못했어요.")
        else:
            yrs = {"3년": 3, "5년": 5, "10년": 10}.get(exp["per"])
            bar = st.progress(0.0, text="계산 시작…")
            try:
                q = ex.run_turns(raw_, min_len=ml, start=raw_.index[-1] - pd.DateOffset(years=yrs) if yrs else raw_.index[0],
                                 progress=lambda f, x: bar.progress(min(max(f, 0.0), 1.0), text=x))
                q["target"], q["set"] = dict(t), exp["per"]
                ss.setdefault("turn_results", {})[eid] = q
                ss.pop(K("uchk"), None)
            except Exception as e:
                st.error(f"계산 실패: {e}")
            bar.empty()
    q = ss.get("turn_results", {}).get(eid)
    if not q:
        return
    if q["target"] != t or q["set"] != exp["per"] or q["min_len"] != ml:
        st.caption("⚠️ 설정을 바꿨어요. 아래는 이전 설정의 결과예요 — 다시 실행해 주세요.")
    pc = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    rate = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    st.markdown(f"<div style='font-size:12.5px;color:#666;margin-top:6px'>{html.escape(q['target']['n'])} · {q['per']} · {q['n_all']:,}개 중 조건에 맞고 "
                f"서로 다른 기준 {q['n_ok']:,}개 · 단순보유 <b>{pc(q['bh'])}</b> (낙폭 {pc(q['bh_mdd'])})</div>", unsafe_allow_html=True)
    jump_note(q)
    goal = st.segmented_control("무엇을 잘 맞힌 순서로 볼까요?", list(ex.TURN_GOAL), default="z", format_func=lambda k: ex.TURN_GOAL[k], key=K("ugoal")) or "z"
    lk, rows = q["luck"][goal], q["top"][goal]
    (st.success if lk < 0.05 else st.info if lk < 0.2 else st.warning)(
        f"**1위가 우연일 가능성 약 {lk * 100:.0f}%** · " +
        ("우연으로 보기 어려워요. 아래에서 다른 종목도 확인해 보세요." if lk < 0.05 else "애매해요. 아래에서 다른 종목도 꼭 확인해 보세요." if lk < 0.2 else
         "이렇게 많은 기준을 시험하면 이 정도 1위는 우연으로도 자주 나와요. 그대로 믿지 마세요."))
    tkey = K(f"utbl_{goal}_{int(q['secs'] * 1e6) % 10 ** 6}")
    sel = 0
    try:
        z_ = (ss.get(tkey) or {}).get("selection") or {}
        got = list(z_.get("rows") or []) + [c_[0] if isinstance(c_, (list, tuple)) else c_.get("row") for c_ in z_.get("cells") or []]
        sel = int(got[0]) if got and 0 <= int(got[0]) < len(rows) else 0
    except Exception:
        sel = 0
    x = rows[sel]
    warn = []
    if x["up_avg"] is not None and x["up_avg"] <= 0:
        warn.append("상승장 한 번당 평균이 손해예요. 상승장 시작 신호로는 맞지 않아요.")
    if x["down_avg"] is not None and x["down_avg"] >= 0:
        warn.append("하락장 동안에도 평균적으로는 올랐어요. 이때 쉬면 수익을 놓칠 수 있어요.")
    if min(x["up_n"], x["down_n"]) < 10:
        warn.append(f"장이 바뀐 적이 적어서(상승장 {x['up_n']}번, 하락장 {x['down_n']}번) 우연에 약해요.")
    st.markdown(
        f"<div style='border:1px solid #e3e6e9;border-radius:10px;padding:10px 12px;margin:6px 0;line-height:1.7'>"
        f"<div style='font-size:12.5px;color:#666'>{ex.TURN_GOAL[goal]} {sel + 1}위</div>"
        f"<div style='font-size:14px'><b style='color:{UP}'>상승장 시작</b> {html.escape(ex.turn_label(x['up_rule'], True))}</div>"
        f"<div style='font-size:14px'><b style='color:{DOWN}'>하락장 시작</b> {html.escape(ex.turn_label(x['down_rule'], False))}</div>"
        f"<div style='font-size:14px;margin-top:4px'>상승장 {x['up_n']}번 · 한 번당 평균 <b>{pc(x['up_avg'])}</b> · 오른 비율 {rate(x['up_hit'])}</div>"
        f"<div style='font-size:14px'>하락장 {x['down_n']}번 · 한 번당 평균 <b>{pc(x['down_avg'])}</b> · 내린 비율 {rate(x['down_hit'])}</div>"
        f"<div style='font-size:14px'>상승장에만 보유 {pc(x['ret'])} (낙폭 {pc(x['mdd'])}) · 단순보유 {pc(x['bh'])} (낙폭 {pc(x['bh_mdd'])})</div>"
        f"<div style='font-size:12.5px;color:#555'>장 하나가 평균 {x['len']:,.0f}거래일 이어짐 · 기간의 {x['share'] * 100:.0f}%가 상승장</div>"
        + "".join(f"<div style='font-size:12.5px;color:#b26a00'>⚠️ {w}</div>" for w in warn) + "</div>", unsafe_allow_html=True)
    dd = x["days"]
    marks = [{"time": f"{dd[a]:%Y-%m-%d}", "position": "belowBar" if w else "aboveBar", "color": UP if w else DOWN,
              "shape": "arrowUp" if w else "arrowDown", "text": "상승장" if w else "하락장"} for a, _, w, _ in x["seg"]]
    exp_chart(q["raw"], None, q["target"]["m"], marks=marks, start=q["start"], lines={n: ind.sma(q["raw"]["Close"], n) for n in (112, 224)})
    st.dataframe(pd.DataFrame([{
        "순위": i + 1, "상승장 시작 신호": ex.turn_label(y["up_rule"], True), "하락장 시작 신호": ex.turn_label(y["down_rule"], False),
        "상승장 1번당": pc(y["up_avg"]), "오른 비율": rate(y["up_hit"]), "하락장 1번당": pc(y["down_avg"]), "내린 비율": rate(y["down_hit"]),
        "횟수": f"{y['up_n']}·{y['down_n']}", "평균 길이(일)": round(y["len"]), "상승장만 보유": pc(y["ret"]), "낙폭": pc(y["mdd"])}
        for i, y in enumerate(rows)]), hide_index=True, height=min(38 + 35 * len(rows), 420), key=tkey, on_select="rerun",
        selection_mode=["single-cell", "single-row"])
    st.caption("줄을 누르면 위 카드·차트가 그 기준으로 바뀌어요. 횟수 = 상승장·하락장이 나온 번수")
    with st.expander(f"장이 바뀐 기록 {len(x['seg'])}개 (최근 것부터)"):
        st.dataframe(pd.DataFrame([{"신호가 나온 날": f"{dd[a]:%Y-%m-%d}", "판단": "상승장" if w else "하락장", "거래일": b - a,
                                    "그동안 변화": pc(float(np.exp(v) - 1)), "맞음": "○" if (v > 0) == w else "×"}
                                   for a, b, w, v in reversed(x["seg"])]), hide_index=True, height=300)

    st.markdown("**다른 종목에서도 통할까?**")
    sig_ = (x["up_rule"], x["down_rule"], q["set"], q["target"]["c"])
    if st.button(f"🧭 이 기준({sel + 1}위)을 다른 종목에도 돌려보기", key=K("ucheck")):
        m, out = q["target"]["m"], []
        L_ = [(c_, n_) for c_, n_ in CHECK.get(m, []) if c_ != q["target"]["c"]][:8]
        bar = st.progress(0.0, text="다른 종목 불러오는 중…")
        yrs = {"3년": 3, "5년": 5, "10년": 10}.get(q["set"])
        for i, (c_, n_) in enumerate(L_):
            bar.progress(i / len(L_), text=f"{n_} 계산 중… ({i + 1}/{len(L_)})")
            try:
                d_, _, _ = load_target({"m": m, "c": c_, "n": n_, "x": "KOSPI" if m == "KR" else ""})
                out.append((n_, ex.turn_detail(d_, *sig_[:2], start=d_.index[-1] - pd.DateOffset(years=yrs) if yrs else d_.index[0])))
            except Exception:
                out.append((n_, None))
        bar.empty()
        ss[K("uchk")] = (sig_, out)
    chk = ss.get(K("uchk"))
    if chk and chk[0] == sig_:
        good = [(n_, y) for n_, y in chk[1] if y and y["up"] is not None and y["down"] is not None]
        if good:
            a_ = sum(y["up"] > y["down"] for _, y in good)
            b_ = sum(y["down_avg"] < 0 for _, y in good)
            c2 = sum(y["mdd"] > y["bh_mdd"] for _, y in good)
            st.markdown(f"{len(good)}개 종목 중 · 상승장이 하락장보다 좋았던 종목 **{a_}개** · 하락장에서 실제로 잃은 종목 **{b_}개** · 낙폭이 줄어든 종목 **{c2}개**")
        st.dataframe(pd.DataFrame([{"종목": n_, "상승장 1번당": pc(y["up_avg"]), "하락장 1번당": pc(y["down_avg"]), "횟수": f"{y['up_n']}·{y['down_n']}",
                                    "상승장만 보유": pc(y["ret"]), "단순보유": pc(y["bh"]), "낙폭": pc(y["mdd"]), "단순보유 낙폭": pc(y["bh_mdd"])}
                                   if y else {"종목": n_, "상승장 1번당": "데이터 부족"} for n_, y in chk[1]]), hide_index=True)
        st.caption("이 종목들은 기준을 찾을 때 쓰지 않아서, 여기서도 통하면 훨씬 믿을 만해요. 다만 지금까지 살아남은 큰 회사들이라 "
                   "단순보유 성적이 실제 평균보다 좋게 보일 수 있어요.")


# 큰 장 찾기에서 기준을 찾을 때 쓰지 않고 확인에만 쓰는 종목 (r40)
HOLD = {"KR": [("006400", "삼성SDI"), ("000270", "기아"), ("003490", "대한항공"), ("030200", "KT"), ("000880", "한화"), ("004370", "농심")],
        "US": [("IBM", "IBM"), ("PG", "P&G"), ("CVX", "셰브론"), ("DIS", "디즈니"), ("BA", "보잉"), ("CSCO", "시스코")],
        "COIN": [("TRX", "트론"), ("XLM", "스텔라루멘"), ("LINK", "체인링크"), ("BCH", "비트코인캐시"), ("NEO", "네오"), ("QTUM", "퀀텀")]}


def picked(key):
    try:
        z_ = (ss.get(key) or {}).get("selection") or {}
        c_ = [(c[0], c[1]) if isinstance(c, (list, tuple)) else (c.get("row"), c.get("column")) for c in z_.get("cells") or []]
        return c_ + [(r_, None) for r_ in z_.get("rows") or []]
    except Exception:
        return []


def by_stock(R_):
    pc = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    good = [(n_, y) for n_, y in R_ if y]
    both = [y["cap"] + y["avoid"] - 1 for _, y in good if y["cap"] is not None and y["avoid"] is not None]
    if both:
        st.markdown(f"점수를 낼 수 있는 {len(both)}개 종목 중 **{sum(v > 0 for v in both)}개**가 0점보다 높음 · 평균 **{np.mean(both) * 100:.0f}점** · "
                    f"낙폭이 단순보유보다 줄어든 종목 **{sum(y['mdd'] > y['bh_mdd'] for _, y in good)}/{len(good)}개**")
    st.dataframe(pd.DataFrame([{
        "종목": n_, "점수": "-" if y["cap"] is None or y["avoid"] is None else f"{(y['cap'] + y['avoid'] - 1) * 100:.0f}",
        "큰 상승장 잡음": f"{y['up_hit']}/{y['up_n']}", "큰 하락장 피함": f"{y['dn_hit']}/{y['dn_n']}", "헛신호": f"{y['false']}/{y['buys']}",
        "상승장만 보유": pc(y["ret"]), "단순보유": pc(y["bh"]), "낙폭": pc(y["mdd"]), "단순보유 낙폭": pc(y["bh_mdd"])} for n_, y in good]), hide_index=True)


def big_chart(q: dict, x: dict, lines):
    """신호가 표시된 차트 + 큰 장마다 언제 알아챘는지 표 (r40·r41 공통)"""
    exp_chart(q["raw"], None, q["target"]["m"], start=x["start"], lines={n: ind.sma(q["raw"]["Close"], n) for n in lines},
              marks=[{"time": f"{d:%Y-%m-%d}", "position": "belowBar" if w else "aboveBar", "color": UP if w else DOWN,
                      "shape": "arrowUp" if w else "arrowDown", "text": "상승장" if w else "하락장"} for d, w in x["marks"]])
    pc = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    p0 = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    pr = lambda v: "-" if v is None else f"{v:,.2f}" if v < 1000 else f"{v:,.0f}"
    st.markdown(f"**{html.escape(q['target']['n'])}의 큰 장마다** (최근 것부터)")
    st.dataframe(pd.DataFrame([{
        "큰 장": "상승" if g["up"] else "하락", "시작": f"{g['from']:%Y-%m}", "끝": f"{g['to']:%Y-%m}" + (" (지금까지)" if g["last"] else ""),
        "변화": f"{g['move'] * 100:+,.0f}%", "시작 가격": pr(g["p0"]), "알아챈 가격": "못 알아챔" if g["seen"] is None else pr(g["price"]),
        "알아챈 때": "-" if g["seen"] is None else "시작부터" if g["early"] else f"{g['seen']:%Y-%m-%d} ({pc(g['late'])})",
        "탄 비율·피한 비율": p0(g["got"])} for g in reversed(x["legs"])]), hide_index=True)
    st.caption("탄 비율·피한 비율 = 상승장은 상승 중 몇 %를 얻었나, 하락장은 하락 중 몇 %를 피했나. 낮은 가격은 액면분할을 반영한 값이에요.")


def big_view(exp: dict, K):
    """큰 장 찾기 (r40): 지나고 보니 컸던 상승장·하락장을 얼마나 잡았는지로 신호를 비교한다."""
    eid, t = exp["id"], exp.get("target")
    n1, n2 = len(bm.rules(2)), len(bm.rules(3))
    pc = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    p0 = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    st.caption(f"크게 오른 장과 크게 내린 장을 **얼마나 놓치지 않았는지**로 채점해요. '큰 장'의 정의도 {len(bm.DEFS)}가지로 바꿔 가며 확인해요.")
    with st.expander("❓ 어떻게 채점하나요?"):
        st.markdown(
            "**큰 장** = 저점에서 +50~200% 오른 구간, 고점에서 −30~−50% 내린 구간. 지나고 나서 정한 정답지라 채점에만 써요. 신호는 그날까지의 값만 봐요.\n\n"
            "- **상승 포착**: 큰 상승장의 상승 중 보유하며 얻은 비율\n- **하락 회피**: 큰 하락장의 하락 중 피한 비율\n"
            "- **점수** = 상승 포착 + 하락 회피 − 100. 계속 들고 있어도, 계속 쉬어도 **0점**이고 완벽하면 100점\n\n"
            "헛신호로 잃은 돈과 수수료·세금은 점수에서 빠져요. 큰 장 하나하나를 같은 무게로 세요.\n\n"
            "**시험하는 조건** (상승장 시작 / 하락장 시작, 최대 3개를 모두 만족)\n\n" + "\n".join(f"- {u} / {d}" for _, u, d in bm.COND.values()))
    WH = {"many": "여러 종목 합쳐서 (추천)", "one": "이 종목만"}
    wh = st.segmented_control("어디서 찾을까요?", list(WH), default="many", format_func=lambda k: WH[k], key=K("bwh")) or "many"
    LEN = {20: "1개월", 60: "3개월", 120: "6개월", 250: "1년"}
    ml = st.segmented_control("장이 평균 이만큼은 이어져야 해요", list(LEN), default=60, format_func=lambda k: LEN[k], key=K("blen")) or 60
    if wh == "many" and t:
        st.caption(f"{t['n']} + " + "·".join(n for c, n in CHECK.get(t["m"], []) if c != t["c"]) + "에서 함께 찾아요. 처음에는 데이터를 불러오느라 조금 걸려요.")
    yrs_ = lambda per: {"3년": 3, "5년": 5, "10년": 10}.get(per)
    start_ = lambda d, per: d.index[-1] - pd.DateOffset(years=yrs_(per)) if yrs_(per) else d.index[0]

    def fetch(items, bar, share):
        out = []
        for i, (c_, n_) in enumerate(items):
            bar.progress(share * i / len(items), text=f"{n_} 불러오는 중… ({i + 1}/{len(items)})")
            try:
                d_, _, _ = load_target({"m": t["m"], "c": c_, "n": n_, "x": "KOSPI" if t["m"] == "KR" else ""} if c_ != t["c"] else t)
                if len(d_):
                    out.append((n_, d_))
            except Exception:
                pass
        return out

    if st.button("🏔 큰 장 찾기 실행", type="primary", key=K("bgo"), disabled=not t):
        bar = st.progress(0.0, text="데이터 불러오는 중…")
        items = [(t["c"], t["n"])] + ([x for x in CHECK.get(t["m"], []) if x[0] != t["c"]] if wh == "many" else [])
        data = fetch(items, bar, 0.4)
        if not data or data[0][0] != t["n"]:
            st.error(f"{t['n']} 데이터를 불러오지 못했어요.")
        else:
            try:
                q = bm.run(data, start_of=lambda d: start_(d, exp["per"]), min_len=ml,
                           progress=lambda f, x: bar.progress(min(max(0.4 + 0.6 * f, 0.0), 1.0), text=x))
                q.update(target=dict(t), set=exp["per"], wh=wh, data=dict(data), raw=data[0][1], start=start_(data[0][1], exp["per"]), memo={})
                ss["big_results"] = {eid: q}                       # 커서 가장 최근 것만 남김
            except Exception as e:
                st.error(f"계산 실패: {e}")
        bar.empty()
    q = ss.get("big_results", {}).get(eid)
    if not q:
        return
    if q["target"] != t or q["set"] != exp["per"] or q["min_len"] != ml or q["wh"] != wh:
        st.caption("⚠️ 설정을 바꿨어요. 아래는 이전 설정의 결과예요 — 다시 실행해 주세요.")
    st.markdown(f"<div style='font-size:12.5px;color:#666;margin-top:6px'>종목 {len(q['names'])}개 ({html.escape('·'.join(q['names']))}) · {q['per']} · "
                f"{q['n_all']:,}개 기준 중 조건에 맞는 {q['n_ok']:,}개</div>", unsafe_allow_html=True)
    jump_note(q)
    lk = q["luck"]
    (st.success if lk < 0.05 else st.info if lk < 0.2 else st.warning)(
        f"**1위가 우연일 가능성 약 {lk * 100:.0f}%** (25가지 평균 점수 기준) · " +
        ("우연으로 보기 어려워요. 맨 아래에서 안 써 본 종목으로도 확인해 보세요." if lk < 0.05 else
         "애매해요. 맨 아래에서 안 써 본 종목으로 꼭 확인해 보세요." if lk < 0.2 else
         "이 정도 점수는 우연으로도 자주 나와요. 그대로 믿지 마세요."))
    goal = st.segmented_control("무엇을 먼저 볼까요?", list(bm.GOAL), default="both", format_func=lambda k: bm.GOAL[k], key=K("bgoal")) or "both"

    memo = q["memo"]

    def top_(k):
        if ("top", k, goal) not in memo:
            memo[("top", k, goal)] = bm.best(q, k, goal)
        return memo[("top", k, goal)]
    st.markdown("**① 큰 장의 정의를 바꿔 보면**")
    uid = int(q["secs"] * 1e6) % 10 ** 6
    SHOW = {"score": "1위 점수", "cap": "상승 포착(%)", "avoid": "하락 회피(%)", "n": "큰 장 횟수"}
    what = st.segmented_control("칸에 보여줄 값", list(SHOW), default="score", format_func=lambda k: SHOW[k], key=K("bwhat")) or "score"
    cells = {}
    for k in range(len(bm.DEFS)):
        i = (top_(k) or [None])[0] if q["use"][k] else None
        cells[k] = None if i is None else (float(q["cap"][i, k]), float(q["avoid"][i, k]))
    row0, nd = "상승＼하락", len(bm.DOWNS)
    txt = lambda k: (f"{q['n'][0, k]}·{q['n'][1, k]}" if what == "n" else "-" if cells[k] is None else
                     f"{(sum(cells[k]) - 1 if what == 'score' else cells[k][what == 'avoid']) * 100:.0f}")
    grid = pd.DataFrame([{row0: f"+{u * 100:.0f}%", **{f"−{d * 100:.0f}%": ("기본 " if a * nd + b == bm.BASE else "") + txt(a * nd + b)
                                                      for b, d in enumerate(bm.DOWNS)}} for a, u in enumerate(bm.UPS)])

    def paint(_):
        css = pd.DataFrame("", index=grid.index, columns=grid.columns)
        for k, v in cells.items():
            if v:
                z = sum(v) - 1
                css.iat[k // nd, k % nd + 1] = f"background-color: rgba({'224,50,60' if z > 0 else '47,111,214'},{min(abs(z), 1) * 0.5 + 0.05:.2f})"
        return css
    gkey, k_ = K(f"bgrid_{what}_{uid}"), None

    for r_, col in picked(gkey)[:1]:
        if col in list(grid.columns)[1:]:
            k_ = int(r_) * nd + list(grid.columns).index(col) - 1
            k_ = k_ if q["use"][k_] else None
    st.dataframe(grid.style.apply(paint, axis=None), hide_index=True, key=gkey, on_select="rerun", selection_mode="single-cell")
    st.caption("세로 = 저점에서 이만큼 오르면 큰 상승장, 가로 = 고점에서 이만큼 내리면 큰 하락장. 색은 항상 점수예요. "
               "**칸을 누르면** 그 정의로, 안 누르면 **25가지 평균**으로 아래 순위를 매겨요. 평균이 더 믿을 만해요."
               + (" 횟수 = 상승장·하락장" if what == "n" else ""))

    T_ = top_(k_)
    if not T_:
        st.info("이 정의에서는 보여줄 기준이 없어요.")
        return
    st.markdown(f"**② 가장 잘 잡은 신호** · {'25가지 정의 평균' if k_ is None else '큰 장 = ' + bm.def_label(k_)} · {bm.GOAL[goal]}")
    A, B = bm.values(q, k_)
    tkey = K(f"btbl_{goal}_{k_}_{uid}")
    sel = next((int(r_) for r_, _ in picked(tkey) if r_ is not None and 0 <= int(r_) < len(T_)), 0)
    i = T_[sel]
    up, dn, kd = q["R"][q["pu"][i]], q["R"][q["pd"][i]], bm.BASE if k_ is None else k_
    if not q["use"][kd]:
        kd = int(np.flatnonzero(q["use"])[0])
    zs = (q["cap"][i] + q["avoid"][i] - 1)[q["use"]] * 100

    def rep_(n_, d_):
        key = ("rep", up, dn, kd, n_)
        if key not in memo:
            memo[key] = bm.report(d_, up, dn, kd, start_(d_, q["set"]))
        return memo[key]
    x = rep_(q["target"]["n"], q["raw"])
    st.markdown(
        f"<div style='border:1px solid #e3e6e9;border-radius:10px;padding:10px 12px;margin:6px 0;line-height:1.7'>"
        f"<div style='font-size:12.5px;color:#666'>{sel + 1}위 · 점수 <b>{(A[i] + B[i] - 1) * 100:.0f}</b> (정의를 바꾸면 {zs.min():.0f}~{zs.max():.0f})</div>"
        f"<div style='font-size:14px'><b style='color:{UP}'>상승장 시작</b> {html.escape(bm.label(up, True))}</div>"
        f"<div style='font-size:14px'><b style='color:{DOWN}'>하락장 시작</b> {html.escape(bm.label(dn, False))}</div>"
        f"<div style='font-size:14px;margin-top:4px'>전체 종목: 상승 포착 <b>{p0(float(A[i]))}</b> · 하락 회피 <b>{p0(float(B[i]))}</b></div>"
        + (f"<div style='font-size:14px;margin-top:4px;border-top:1px solid #eee;padding-top:4px'><b>{html.escape(q['target']['n'])}</b> (큰 장 = {bm.def_label(kd)})</div>"
           f"<div style='font-size:14px'>큰 상승장 {x['up_n']}번 중 <b>{x['up_hit']}번</b> 잡음 · 보통 바닥에서 {pc(x['late'])} 오른 뒤 알아챔</div>"
           f"<div style='font-size:14px'>큰 하락장 {x['dn_n']}번 중 <b>{x['dn_hit']}번</b> 피함</div>"
           f"<div style='font-size:14px'>헛신호 {x['false']}번 (산 {x['buys']}번 중, 평균 {pc(x['false_avg'])})</div>"
           f"<div style='font-size:14px'>상승장에만 보유 {pc(x['ret'])} (낙폭 {pc(x['mdd'])}) · 단순보유 {pc(x['bh'])} (낙폭 {pc(x['bh_mdd'])})</div>" if x else "")
        + "<div style='font-size:12.5px;color:#555'>잡음·피함 = 그 장의 절반 이상</div></div>", unsafe_allow_html=True)
    if x:
        big_chart(q, x, (112, 224))
    st.markdown("**순위표**")
    st.dataframe(pd.DataFrame([{
        "순위": r_ + 1, "상승장 시작 신호": bm.label(q["R"][q["pu"][j]], True), "하락장 시작 신호": bm.label(q["R"][q["pd"][j]], False),
        "점수": round(float(A[j] + B[j] - 1) * 100), "상승 포착": p0(float(A[j])), "하락 회피": p0(float(B[j])),
        "산 횟수": int(q["cnt"][j, 0]), "평균 길이(일)": round(q["cnt"][j, 2] / max(q["cnt"][j, 0] + q["cnt"][j, 1], 1))} for r_, j in enumerate(T_)]),
        hide_index=True, key=tkey, on_select="rerun", selection_mode=["single-cell", "single-row"])
    st.caption("줄을 누르면 위 카드·차트가 바뀌어요.")

    if len(q["data"]) > 1:
        with st.expander("찾을 때 쓴 종목별 성적"):
            by_stock([(n_, rep_(n_, d_)) for n_, d_ in q["data"].items()])
    st.markdown("**③ 안 써 본 종목에서도 통할까?**")
    hold = [h for h in HOLD.get(q["target"]["m"], []) if h[0] != q["target"]["c"]]
    if not q.get("hold") and hold and st.button(f"🧭 {'·'.join(n for _, n in hold)}으로 확인하기", key=K("bchk"), disabled=t != q["target"]):
        bar = st.progress(0.0, text="다른 종목 불러오는 중…")
        q["hold"] = dict(fetch(hold, bar, 1.0))
        bar.empty()
    if q.get("hold"):
        by_stock([(n_, rep_(n_, d_)) for n_, d_ in q["hold"].items()])
        st.caption("신호를 찾을 때 쓰지 않은 종목이라 가장 믿을 만한 확인이에요. 순위표에서 다른 줄을 누르면 여기도 바뀌어요. "
                   "여러 줄을 눌러 보며 가장 좋은 것을 고르면 이 확인의 의미가 줄어드니, 1~3위 정도만 비교하세요. "
                   "지금까지 살아남은 큰 회사들이라 단순보유 성적은 실제 평균보다 좋게 보일 수 있어요.")


def ma_view(exp: dict, K):
    """골든크로스 / 정배열·역배열로 상승장·하락장 판단 (r41): 112·224 근처에서 어떤 숫자가 큰 장을 잘 맞히는지 비교한다."""
    eid, t = exp["id"], exp.get("target")
    pc = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    p0 = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    kind = st.segmented_control("무엇으로 판단할까요?", list(bm.MA_KIND), default="golden", format_func=lambda k: bm.MA_KIND[k], key=K("mkind")) or "golden"
    st.caption("**112일선이 224일선 위**로 올라가면 상승장 시작(골든크로스), **아래**로 내려가면 하락장 시작(데드크로스)" if kind == "golden" else
               "**종가 > 112일선 > 224일선**이면 상승장(정배열), **종가 < 112일선 < 224일선**이면 하락장(역배열), 그 밖에는 직전 판단 유지")
    dot = lambda v: "·".join(map(str, v))
    st.caption(f"112 대신 {dot(bm.MA_A)}일, 224 대신 {dot(bm.MA_B)}일을 넣어 49가지로 비교해요. 두 방식을 한 번에 계산해요.")
    yrs = {"3년": 3, "5년": 5, "10년": 10}
    start_ = lambda d, per: d.index[-1] - pd.DateOffset(years=yrs[per]) if per in yrs else d.index[0]

    def fetch(items, bar, share):
        out = []
        for i, (c_, n_) in enumerate(items):
            bar.progress(share * i / len(items), text=f"{n_} 불러오는 중… ({i + 1}/{len(items)})")
            try:
                d_, _, _ = load_target({"m": t["m"], "c": c_, "n": n_, "x": "KOSPI" if t["m"] == "KR" else ""} if c_ != t["c"] else t)
                if len(d_):
                    out.append((n_, d_))
            except Exception:
                pass
        return out
    if st.button("📈 실행", type="primary", key=K("mgo"), disabled=not t):
        bar = st.progress(0.0, text="데이터 불러오는 중…")
        data = fetch([(t["c"], t["n"])] + [x for x in CHECK.get(t["m"], []) if x[0] != t["c"]], bar, 0.7)
        if not data or data[0][0] != t["n"]:
            st.error(f"{t['n']} 데이터를 불러오지 못했어요.")
        else:
            try:
                go_ = lambda D, a, b: bm.run_ma(D, start_of=lambda d: start_(d, exp["per"]),
                                                progress=lambda f, x: bar.progress(min(max(a + b * f, 0.0), 1.0), text=x))
                q = {"many": go_(data, 0.7, 0.25), "target": dict(t), "set": exp["per"], "data": dict(data), "raw": data[0][1],
                     "start": start_(data[0][1], exp["per"]), "memo": {}, "uid": 0}
                q["uid"] = int(q["many"]["secs"] * 1e6) % 10 ** 6
                try:
                    q["one"] = go_(data[:1], 0.95, 0.05)
                except ValueError:
                    q["one"] = None                                # 이 종목만으로는 큰 장이 모자람
                ss["ma_results"] = {eid: q}
            except Exception as e:
                st.error(f"계산 실패: {e}")
        bar.empty()
    q = ss.get("ma_results", {}).get(eid)
    if not q:
        return
    if q["target"] != t or q["set"] != exp["per"]:
        st.caption("⚠️ 종목이나 기간을 바꿨어요. 아래는 이전 설정의 결과예요 — 다시 실행해 주세요.")
    name, memo = q["target"]["n"], q["memo"]
    SIZE = {bm.DEFS.index((0.5, 0.3)): "+50% / −30%", bm.BASE: "+100% / −40%", bm.DEFS.index((2.0, 0.5)): "+200% / −50%"}
    kd = st.segmented_control("얼마나 크게 움직여야 큰 장으로 볼까요? (오름 / 내림)", list(SIZE), default=bm.BASE, format_func=lambda k: SIZE[k], key=K("msize"))
    kd = bm.BASE if kd is None else kd

    def rep_(n_, d_, kn, c):
        key = (n_, kn, c, kd)
        if key not in memo:
            memo[key] = bm.ma_report(d_, kn, bm.MA_A[c[0]], bm.MA_B[c[1]], kd, start_(d_, q["set"]))
        return memo[key]
    WH = {"many": f"{len(q['many']['names'])}개 종목 합쳐서 (추천)", "one": f"{name}만"}
    wh = st.segmented_control("★ 추천 숫자를 어디서 고를까요?", list(WH), default="many", format_func=lambda k: WH[k], key=K("mwh")) or "many"
    if wh == "one" and not q["one"]:
        st.info(f"{name}만으로는 이 기간에 큰 상승장과 큰 하락장이 모자라서, 여러 종목을 합친 결과를 보여드려요.")
        wh = "many"
    R = q[wh]
    st.markdown(f"<div style='font-size:12.5px;color:#666;margin-top:6px'>{html.escape(name)} · {q['set']} · {R['per']} · 추천에 쓴 종목: {html.escape('·'.join(R['names']))}</div>",
                unsafe_allow_html=True)
    jump_note({"raw": q["raw"], "target": q["target"], "start": q["start"]})

    nm = lambda c: f"{bm.MA_A[c[0]]}/{bm.MA_B[c[1]]}"
    st.markdown(f"**① {html.escape(name)}에서 큰 장을 얼마나 맞혔나**")
    rows, bh = [], None
    for kn, kl in bm.MA_KIND.items():
        for tag, c in ([("기본", bm.MA_MID)] + ([("★", R["best"][kn])] if R["best"][kn] != bm.MA_MID else [])):
            y = rep_(name, q["raw"], kn, c)
            if y:
                bh = y
                rows.append({"기준": f"{kl} {nm(c)} {tag if R['best'][kn] != bm.MA_MID else '기본 ★'}", "큰 상승장 맞힘": f"{y['up_n']}번 중 {y['up_hit']}번",
                             "알아챈 때": f"바닥에서 {pc(y['late'])}" if y["late"] is not None else "-", "큰 하락장 피함": f"{y['dn_n']}번 중 {y['dn_hit']}번",
                             "헛신호": f"{y['buys']}번 중 {y['false']}번", "따라 샀다면": pc(y["ret"]), "낙폭": pc(y["mdd"])})
    if bh:
        rows.append({"기준": "계속 보유", "큰 상승장 맞힘": "-", "알아챈 때": "-", "큰 하락장 피함": "-", "헛신호": "-", "따라 샀다면": pc(bh["bh"]), "낙폭": pc(bh["bh_mdd"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("맞힘 = 그 상승의 절반 이상을 보유하며 얻음 · 피함 = 그 하락의 절반 이상을 피함 · 헛신호 = 샀는데 손해로 끝남 · "
               "따라 샀다면 = 상승장에 사고 하락장에 팔아 쉬었을 때(비용 포함)")

    st.markdown(f"**② 숫자를 바꾸면** · {bm.MA_KIND[kind]}")
    lk = R["luck"]
    (st.success if lk < 0.05 else st.info if lk < 0.2 else st.warning)(
        f"**가장 좋은 숫자가 우연일 가능성 약 {lk * 100:.0f}%** · " +
        ("우연으로 보기 어려워요." if lk < 0.05 else "애매해요. 맨 아래에서 다른 종목으로 확인해 보세요." if lk < 0.2 else
         "이 정도는 우연으로도 자주 나와요. 숫자 차이를 크게 믿지 마세요."))
    SHOW = {"score": "점수", "cap": "오를 때 탄 비율", "avoid": "내릴 때 피한 비율", "buys": "산 횟수"}
    what = st.segmented_control("칸에 보여줄 값", list(SHOW), default="score", format_func=lambda k: SHOW[k], key=K("mwhat")) or "score"
    bst, row0 = R["best"][kind], "짧은선＼긴선"
    val = lambda c: str(c["buys"]) if what == "buys" else f"{c[what] * 100:.0f}"
    grid = pd.DataFrame([{row0: str(a), **{str(b): ("★" if (i, j) == bst else "") + ("기본 " if (i, j) == bm.MA_MID else "") + val(R["cells"][(kind, i, j)])
                                          for j, b in enumerate(bm.MA_B)}} for i, a in enumerate(bm.MA_A)])

    def paint(_):
        css = pd.DataFrame("", index=grid.index, columns=grid.columns)
        for (kn, i, j), c in R["cells"].items():
            if kn == kind:
                css.iat[i, j + 1] = f"background-color: rgba({'224,50,60' if c['score'] > 0 else '47,111,214'},{min(abs(c['score']) * 1.2, 1) * 0.55 + 0.05:.2f})"
        return css
    gkey, pick = K(f"mgrid_{kind}_{wh}_{what}_{q['uid']}"), bst
    for r_, col in picked(gkey)[:1]:
        if col in list(grid.columns)[1:]:
            pick = (int(r_), list(grid.columns).index(col) - 1)
    st.dataframe(grid.style.apply(paint, axis=None), hide_index=True, key=gkey, on_select="rerun", selection_mode="single-cell")
    st.caption({"score": "**점수** = 오를 때 탄 비율 + 내릴 때 피한 비율 − 100. 0점이면 그냥 계속 들고 있는 것과 같은 실력, 100점이면 완벽해요.",
                "cap": "큰 상승장의 상승 중 몇 %를 얻었나. 높을수록 오를 때 잘 탔어요.",
                "avoid": "큰 하락장의 하락 중 몇 %를 피했나. 높을수록 내릴 때 잘 피했어요.",
                "buys": "상승장 시작 신호가 나와서 산 횟수. 많을수록 자주 바뀌는 기준이에요."}[what]
               + " 색은 항상 점수예요(빨강 = 0점보다 높음). 큰 장의 크기를 25가지로 바꿔 본 평균이에요. "
                 "★ = 옆 칸까지 고르게 점수가 좋은 숫자. **칸을 누르면** 아래가 바뀌어요.")
    if bst[0] in (0, len(bm.MA_A) - 1) or bst[1] in (0, len(bm.MA_B) - 1):
        st.caption("⚠️ ★가 표의 가장자리에 있어요. 표 바깥의 숫자가 더 나을 수도 있다는 뜻이에요.")
    c, x = R["cells"][(kind, *pick)], rep_(name, q["raw"], kind, pick)
    tag = " · ".join(v for v in ("★ 추천" if pick == bst else "", "기본값" if pick == bm.MA_MID else "") if v) or "고른 숫자"
    st.markdown(
        f"<div style='border:1px solid #e3e6e9;border-radius:10px;padding:10px 12px;margin:6px 0;line-height:1.7'>"
        f"<div style='font-size:12.5px;color:#666'>{tag}</div><div style='font-size:15px'><b>{bm.MA_KIND[kind]} {nm(pick)}일선</b> · 점수 {c['score'] * 100:.0f}</div>"
        f"<div style='font-size:14px'>오를 때 탄 비율 {p0(c['cap'])} · 내릴 때 피한 비율 {p0(c['avoid'])} <span style='color:#777'>({'여러 종목' if wh == 'many' else html.escape(name)})</span></div>"
        + (f"<div style='font-size:14px;margin-top:4px;border-top:1px solid #eee;padding-top:4px'><b>{html.escape(name)}</b> · 큰 장 {SIZE[kd]}</div>"
           f"<div style='font-size:14px'>큰 <b style='color:{UP}'>상승장</b> {x['up_n']}번 중 <b>{x['up_hit']}번</b> 맞힘 · 보통 바닥에서 {pc(x['late'])} 오른 뒤 알아챔</div>"
           f"<div style='font-size:14px'>큰 <b style='color:{DOWN}'>하락장</b> {x['dn_n']}번 중 <b>{x['dn_hit']}번</b> 피함</div>"
           f"<div style='font-size:14px'>헛신호 {x['false']}번 (산 {x['buys']}번 중, 평균 {pc(x['false_avg'])})</div>"
           f"<div style='font-size:14px'>따라 샀다면 {pc(x['ret'])} (낙폭 {pc(x['mdd'])}) · 계속 보유 {pc(x['bh'])} (낙폭 {pc(x['bh_mdd'])})</div>"
           + ("<div style='font-size:12.5px;color:#b26a00'>⚠️ 큰 장이 몇 번 없어서 이 종목 결과만으로는 판단하기 어려워요.</div>" if x["up_n"] + x["dn_n"] < 8 else "") if x else "")
        + "</div>", unsafe_allow_html=True)
    if x:
        big_chart(q, x, (bm.MA_A[pick[0]], bm.MA_B[pick[1]]))
    st.markdown(f"**③ 다른 종목에서도 통할까?** · {bm.MA_KIND[kind]} {nm(pick)}")
    if len(q["data"]) > 1:
        with st.expander("추천에 쓴 종목별 성적"):
            by_stock([(n_, rep_(n_, d_, kind, pick)) for n_, d_ in q["data"].items()])
    hold = [h for h in HOLD.get(q["target"]["m"], []) if h[0] != q["target"]["c"]]
    if not q.get("hold") and hold and st.button(f"🧭 안 써 본 종목({'·'.join(n for _, n in hold)})으로 확인하기", key=K("mchk"), disabled=t != q["target"]):
        bar = st.progress(0.0, text="다른 종목 불러오는 중…")
        q["hold"] = dict(fetch(hold, bar, 1.0))
        bar.empty()
    if q.get("hold"):
        by_stock([(n_, rep_(n_, d_, kind, pick)) for n_, d_ in q["hold"].items()])
        st.caption("숫자를 고를 때 쓰지 않은 종목이라 가장 믿을 만한 확인이에요. 위에서 '기본' 칸을 누르면 112/224와 비교할 수 있어요.")


def trend_view(exp: dict, K):
    """상승장·하락장 판단 (r37): 이평선 두 개로 장을 나누는 28가지 기준을 비교한다."""
    by = ss.get(K("tby")) or "ma"
    if by == "ma":
        return ma_view(exp, K)
    if by == "turn":
        return turn_view(exp, K)
    if by == "big":
        return big_view(exp, K)
    eid = f"{exp['id']}_{by}"
    _, X_, Y_ = ex.TREND_BY[by]
    dot = lambda v: "·".join(map(str, v))
    if by == "base":
        st.caption(f"**시험할 기준 25가지** · 첫째 선 {dot(X_)}일 × 둘째 선 {dot(Y_)}일 (가운데 112·224일이 기본값, 약 반년과 1년)")
    else:
        st.caption(f"**시험할 기준 28가지** · {dot(X_)}일선 중 하나 또는 두 개")
    st.caption(f"종가가 두 선 모두 위 = 상승장, 모두 아래 = 하락장, 그 사이 = 직전 판단 유지. "
               f"가장 긴 {max(Y_ or X_)}일선이 계산되는 날부터 시험해서, 기간이 '전체'면 앞쪽 {max(Y_ or X_)}거래일쯤은 빠져요.")
    with st.expander("❓ 어떻게 보면 되나요?"):
        st.markdown(
            "**판단 규칙** (두 이평선을 x일선, y일선이라고 하면)\n\n"
            "- 종가가 **둘 다 위** → 상승장\n- 종가가 **둘 다 아래** → 하락장\n- **그 사이** → 직전 판단 그대로\n\n"
            "**채점**: 판단한 날의 움직임은 빼고 **다음 날 시가부터** 실제로 어땠는지만 봐요.\n\n"
            "1. **구분력** = 상승장일 때 연 수익률 − 하락장일 때 연 수익률. 클수록 잘 가려낸 거예요.\n"
            "2. **숫자판**에서 빨간 칸이 모여 있으면 믿을 만하고, 한 칸만 진하면 우연일 수 있어요.\n"
            "3. **우연일 가능성**이 5%보다 낮으면 우연으로 보기 어렵고, 20%가 넘으면 믿기 어려워요.\n"
            "4. **상승장에만 보유**는 하락장에 쉬었을 때의 성적이에요. 수익률뿐 아니라 **낙폭이 줄었는지**도 보세요.\n\n"
            "**추천(★)**은 1등이 아니라 옆 칸까지 고르게 잘 가려낸 기준이에요.")
    t = exp.get("target")
    if st.button("📈 장 판단 실험 실행", type="primary", key=K("tgo"), disabled=not t):
        with st.spinner("데이터 불러오는 중…"):
            raw_, _, _ = load_target(t)
        if raw_.empty:
            st.error(f"{t['n']} 데이터를 불러오지 못했어요.")
        else:
            yrs = {"3년": 3, "5년": 5, "10년": 10}.get(exp["per"])
            bar = st.progress(0.0, text="계산 시작…")
            try:
                q = ex.run_trend(raw_, by=by, fractional=(t["m"] == "COIN"),
                                 start=raw_.index[-1] - pd.DateOffset(years=yrs) if yrs else raw_.index[0],
                                 progress=lambda f, x: bar.progress(min(max(f, 0.0), 1.0), text=x))
                q["target"], q["set"] = dict(t), exp["per"]
                ss.setdefault("trend_results", {})[eid] = q
            except Exception as e:
                st.error(f"계산 실패: {e}")
            bar.empty()
    q = ss.get("trend_results", {}).get(eid)
    if not q:
        return
    if q["target"] != t or q["set"] != exp["per"]:
        st.caption("⚠️ 종목이나 기간을 바꿨어요. 아래는 이전 설정의 결과예요 — 다시 실행해 주세요.")
    pc = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    C, X, Y, tri = q["cells"], q["X"], q["Y"], q["tri"]
    lab = lambda k: ex.trend_label(X[k[0]], Y[k[1]])
    st.markdown(f"<div style='font-size:12.5px;color:#666;margin-top:6px'>{html.escape(q['target']['n'])} · {q['per']} · 기준 {len(C)}가지 · "
                f"단순보유 <b>{pc(q['bh'])}</b> (낙폭 {pc(q['bh_mdd'])})</div>", unsafe_allow_html=True)
    jump_note(q)
    lk = q["luck"]
    verdict = ("우연으로 보기 어려워요. 이 종목은 이평선으로 장이 어느 정도 가려졌어요." if lk < 0.05 else
               "애매해요. 다른 종목·기간에서도 비슷한지 확인해 보세요." if lk < 0.2 else
               "이 정도 차이는 우연으로도 자주 나와요. 이 종목에서는 이평선 판단을 믿기 어려워요.")
    (st.success if lk < 0.05 else st.info if lk < 0.2 else st.warning)(f"**우연일 가능성 약 {lk * 100:.0f}%** · {verdict}")

    st.markdown("**요약**")
    base = (X.index(200), Y.index(200)) if tri else (X.index(112), Y.index(224))
    rows = [("★ 추천 · " + lab(q["best"]), C[q["best"]])] + ([(("많이 쓰는 기준 · " if tri else "기본값 · ") + lab(base), C[base])] if base != q["best"] else [])
    st.dataframe(pd.DataFrame(
        [{"기준": n, "상승장 연 수익": pc(c["up"]), "하락장 연 수익": pc(c["down"]), "상승장에만 보유": pc(c["ret"]), "낙폭": pc(c["mdd"]),
          "장 바뀜": f"{c['turns']}번"} for n, c in rows]
        + [{"기준": "단순보유 (계속 보유)", "상승장 연 수익": "-", "하락장 연 수익": "-", "상승장에만 보유": pc(q["bh"]), "낙폭": pc(q["bh_mdd"]),
            "장 바뀜": "-"}]), hide_index=True)

    st.markdown("**숫자판**")
    SHOW = {"gap": "구분력(%p)", "up": "상승장 연(%)", "down": "하락장 연(%)", "ret": "상승장만 보유(%)", "mdd": "낙폭(%)", "turns": "장 바뀜"}
    what = st.segmented_control("칸에 보여줄 값", list(SHOW), default="gap", format_func=lambda k: SHOW[k], key=K("twhat")) or "gap"
    txt = lambda c: "-" if c[what] is None else str(c[what]) if what == "turns" else f"{c[what] * 100:,.0f}"
    row0 = "일선" if tri else "첫째＼둘째"
    grid = pd.DataFrame([{row0: str(a), **{str(b): (("★" if (i, j) == q["best"] else "") + ("기본 " if not tri and (i, j) == base else "")
                                                    + txt(C[(i, j)])) if (i, j) in C else ""
                                          for j, b in enumerate(Y)}} for i, a in enumerate(X)])

    def paint(_):
        css = pd.DataFrame("", index=grid.index, columns=grid.columns)
        top_ = max(abs(c["gap"] or 0) for c in C.values()) or 1
        for (i, j), c in C.items():
            if c["gap"] is not None:
                css.iat[i, j + 1] = f"background-color: rgba({'224,50,60' if c['gap'] > 0 else '47,111,214'},{abs(c['gap']) / top_ * 0.5 + 0.06:.2f})"
        return css
    tkey = K(f"tgrid_{what}_{int(q['secs'] * 1e6) % 10 ** 6}")
    pick = q["best"]
    try:
        for c_ in ((ss.get(tkey) or {}).get("selection") or {}).get("cells") or []:
            i_, col = (c_[0], c_[1]) if isinstance(c_, (list, tuple)) else (c_.get("row"), c_.get("column"))
            if col in list(grid.columns)[1:]:
                j_ = list(grid.columns).index(col) - 1
                pick = (min(int(i_), j_), max(int(i_), j_)) if tri else (int(i_), j_)
    except Exception:
        pick = q["best"]
    st.dataframe(grid.style.apply(paint, axis=None), hide_index=True, key=tkey, on_select="rerun", selection_mode="single-cell")
    st.caption(("가로·세로 = 두 이평선. 대각선 칸(예: 200과 200)은 이평선 하나로만 판단해요. 순서를 바꿔도 같아서 반쪽만 채웠어요. "
                if tri else "세로 = 첫째 선(112일 근처), 가로 = 둘째 선(224일 근처). ") +
               "색은 항상 구분력 기준이에요 (빨강 = 상승장일 때가 더 좋았음). 칸을 누르면 아래가 바뀌어요.")
    c = C[pick]
    tag = " · ".join(x for x in ("★ 추천" if pick == q["best"] else "", "기본값" if not tri and pick == base else "", "구분력 1등" if pick == q["top"] else "") if x)
    rate = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    ups, downs = sum(1 for g in c["seg"] if g[2]), sum(1 for g in c["seg"] if not g[2])
    warn = []
    if c["down"] is not None and c["down"] > 0:
        warn.append("하락장으로 판단한 동안에도 평균적으로는 올랐어요. 이 기준으로 쉬면 수익을 놓칠 수 있어요.")
    if c["gap"] is not None and c["gap"] <= 0:
        warn.append("상승장으로 판단했을 때가 오히려 더 나빴어요. 이 기준은 맞지 않아요.")
    if len(q["days"]) / (c["turns"] + 1) < 40:
        warn.append("장이 평균 두 달도 안 돼서 바뀌어요. 상승장용·하락장용 기법을 따로 쓰기에는 너무 잦아요. 더 긴 이평선도 비교해 보세요.")
    if c["turns"] < 6:
        warn.append("장이 바뀐 횟수가 너무 적어서 판단하기에 부족해요.")
    st.markdown(
        f"<div style='border:1px solid #e3e6e9;border-radius:10px;padding:10px 12px;margin:6px 0;line-height:1.7'>"
        f"<div style='font-size:12.5px;color:#666'>{tag or '고른 기준'}</div><div style='font-size:15px'><b>{ex.trend_label(c['x'], c['y'])}</b></div>"
        f"<div style='font-size:14px'><b style='color:{UP}'>상승장</b> 연 {pc(c['up'])} · {ups}번 중 실제로 오른 비율 {rate(c['up_hit'])}</div>"
        f"<div style='font-size:14px'><b style='color:{DOWN}'>하락장</b> 연 {pc(c['down'])} · {downs}번 중 실제로 내린 비율 {rate(c['down_hit'])}</div>"
        f"<div style='font-size:14px'>상승장에만 보유 {pc(c['ret'])} (낙폭 {pc(c['mdd'])}, 거래 {c['n']}회)</div>"
        f"<div style='font-size:12.5px;color:#555'>기간의 {c['share'] * 100:.0f}%가 상승장 · 장 바뀜 {c['turns']}번 (평균 {len(q['days']) / (c['turns'] + 1):,.0f}거래일마다)</div>"
        + "".join(f"<div style='font-size:12.5px;color:#b26a00'>⚠️ {w}</div>" for w in warn) + "</div>", unsafe_allow_html=True)
    marks = [{"time": f"{q['days'][a]:%Y-%m-%d}", "position": "belowBar" if w else "aboveBar", "color": UP if w else DOWN,
              "shape": "arrowUp" if w else "arrowDown", "text": "상승장" if w else "하락장"} for a, _, w, _ in c["seg"]]
    exp_chart(q["raw"], None, q["target"]["m"], marks=marks, start=q["start"],
              lines={n: ind.sma(q["raw"]["Close"], n) for n in sorted({c["x"], c["y"]})})
    with st.expander(f"장이 바뀐 기록 {len(c['seg'])}개 (최근 것부터)"):
        st.dataframe(pd.DataFrame([{"판단한 날": f"{q['days'][a]:%Y-%m-%d}", "판단": "상승장" if w else "하락장", "거래일": b - a,
                                    "그동안 변화": pc(float(np.exp(v) - 1)), "맞음": "○" if (v > 0) == w else "×"}
                                   for a, b, w, v in reversed(c["seg"])]), hide_index=True, height=300)


# ================================================================ 화면 1-2: 종목검색 (탭, r42) — 시장 전체에서 조건에 맞는 종목 찾기
@st.cache_resource
def scan_jobs() -> dict:
    """시장별 마지막 검색 작업 {KR/US/COIN: scan.Job}. 서버에 두어서 화면을 새로고침해도 계속 돌아간다."""
    return {}


def scans() -> list:
    return L.setdefault("scans", [])


def scan_markets(scope: str) -> list:
    return ["KR", "US", "COIN"] if scope == "ALL" else [scope]


def scan_result(jobs: dict, cfg: dict):
    """끝난 검색의 결과표 + 고른 종목 차트"""
    K = lambda n: f"sc_{cfg['id']}_{n}"
    ms = [m for m in scan_markets(cfg["scope"]) if m in jobs]
    with st.expander("⚙️ 세부 조건 (다시 검색하지 않아도 바로 바뀌어요)"):
        opt = cfg.setdefault("opt", {})
        old = json.dumps(opt, sort_keys=True)
        seg = lambda label, vals, k, d, f: st.segmented_control(label, vals, default=opt.get(k, d) if opt.get(k, d) in vals else d, format_func=f, key=K(k))
        v = seg("몇 가지가 맞아야 하나요?", [4, 3], "need", 4, lambda x: "4가지 모두" if x == 4 else "3가지 이상")
        opt["need"] = v or 4
        v = seg("매집봉: 거래량이 평소의", [1.5, 2, 3, 5], "vol", 3, lambda x: f"{x}배 이상")
        opt["vol"] = v or 3
        v = seg("파란점선 돌파", [1, 3, 5, 10], "days", 5, lambda x: "오늘" if x == 1 else f"최근 {x}일")
        opt["days"] = v or 5
        opt["liquid"] = bool(st.checkbox("거래가 너무 적은 종목 빼기", value=opt.get("liquid", True), key=K("liq"),
                                         help="20일 평균 거래대금이 한국 10억원, 미국 1,000만 달러, 코인 10억원 미만이면 뺌"))
        if json.dumps(opt, sort_keys=True) != old:
            save_lists()
    rows = scan.pick([r for m in ms for r in jobs[m].rows], **opt)
    n_all = sum(len(jobs[m].rows) for m in ms)
    st.markdown(f"**찾은 종목 {len(rows)}개** <span style='color:#777;font-size:13px'>/ 검사한 {n_all:,}개</span>", unsafe_allow_html=True)
    for m in ms:
        j = jobs[m]
        st.caption(f"{MKT_OF[m]} · {j.when()} 검색{' (중간에 멈춤)' if j.state == 'stop' else ''} · {j.note}"
                   + (f" · 데이터가 짧거나 거래정지라 제외 {j.short:,}개" if j.short else "") + (f" · 불러오기 실패 {j.failed:,}개" if j.failed else ""))
    if not rows:
        st.info("지금 조건에 맞는 종목이 없어요. 세부 조건에서 '3가지 이상'이나 더 긴 기간으로 바꿔 보세요.")
        return
    shown = rows[:200]
    price = lambda r: f"{r['price']:,.2f}" if r["m"] == "US" or r["price"] < 100 else f"{r['price']:,.0f}"
    ox = lambda b: "○" if b else "·"
    tb = pd.DataFrame([{
        "종목": r["n"], "역·매·공·파": "".join(ox(x) for x in r["steps"].values()), "현재가": price(r), "하루 변화": f"{r['chg'] * 100:+.1f}%",
        "돌파": "-" if r["cross"] is None else "오늘" if r["cross"] == 0 else f"{r['cross']}일 전", "112일선 대비": f"{r['to112'] * 100:+.1f}%",
        "224일선 대비": f"{r['to224'] * 100:+.1f}%", "매집봉": f"{r['vol']:.1f}배", "시장": r["x"] if r["m"] != "COIN" else "코인", "코드": r["c"]} for r in shown])
    tkey = K("tbl_" + str(abs(hash(tuple(r["c"] for r in shown))) % 10 ** 8))
    st.dataframe(tb, hide_index=True, key=tkey, on_select="rerun", selection_mode=["single-cell", "single-row"], height=min(38 + 35 * len(tb), 460))
    st.caption("**종목을 누르면** 아래에 차트가 나와요. 많이 맞고 최근에 돌파한 순서예요." + (f" 앞의 200개만 보여요 (전체 {len(rows)}개)." if len(rows) > 200 else ""))
    got = picked(tkey)
    if not got or got[0][0] is None or not 0 <= int(got[0][0]) < len(shown):
        return
    r = shown[int(got[0][0])]
    st.markdown(f"**{html.escape(r['n'])}** <span style='color:#777;font-size:13px'>{r['c']}</span>", unsafe_allow_html=True)
    st.markdown("  ".join(f"{'✅' if ok else '⬜'} {scan.STEPS[k]}" for k, ok in r["steps"].items()))
    if st.button("📈 전체 차트로 보기", key=K("open")):
        open_chart(r["m"], r["c"], r["n"], r["x"])
        st.rerun()
    if st.button("📊 시뮬레이션으로 돌려보기", key=K("send")):
        S_all, sim = strategies(), bt.new_strategy(len(strategies()) + 1)
        sim["name"] = f"역매공파 {r['n']}"[:30]
        sim["buy"] = {"logic": "and", "conds": [{**bt.new_cond("ymgp"), "k": float(opt["vol"]), "d": int(opt["days"]), "q": int(opt["need"])}]}
        sim["sell"] = {"logic": "or", "conds": [{**bt.new_cond("above_ma"), "n": 224}]}
        sim["stop"] = 5.0
        if r["m"] != "KR":                                         # 0.20%는 한국 주식 매도세
            sim["tax"] = 0.0
        S_all.append(sim)
        save_lists()
        open_strategy(sim["id"])
        keys = list(dict.fromkeys(item_key(it) for l_ in L["lists"] for it in l_["items"]))
        W = lambda n: f"st_{sim['id']}_{n}"                        # ▶ 실행 탭에 종목과 기간을 미리 채움
        me = f"{r['m']}:{r['c']}"
        ss[W("run_pick")] = keys.index(me) if me in keys else len(keys)
        ss[W("run_mkt")], ss[W("run_code")] = next(k for k, v_ in CODE_OF.items() if v_ == r["m"]), r["c"]
        ss[W("run_per")] = "전체"
        st.rerun()
    st.caption("매수는 지금 세부 조건 그대로, 매도는 **224일선 위로 올라오면**, 손절은 **−5%**로 채워져요. 다음 화면에서 바꿀 수 있어요.")
    raw_, _, _ = load_target({"m": r["m"], "c": r["c"], "n": r["n"], "x": r["x"]})
    if raw_.empty:
        st.caption("차트를 불러오지 못했어요.")
        return
    C_ = raw_["Close"]
    exp_chart(raw_, None, r["m"], start=raw_.index[-1] - pd.DateOffset(months=15), lines={112: ind.sma(C_, 112), 224: ind.sma(C_, 224), 448: ind.sma(C_, 448), "파란점선": scan.blue(C_)},
              marks=[{"time": f"{r['vol_day']:%Y-%m-%d}", "position": "belowBar", "color": "#f59e0b", "shape": "arrowUp", "text": "매집봉"}] if r["steps"]["mae"] else [])


if ss.view == "screen":
    Q = scans()
    with st.container(key="top_screen"):
        st.markdown(f"<div style='font-size:13px;font-weight:600;color:#555;margin:-2px 0 -6px'>{REV}</div>", unsafe_allow_html=True)
        with hrow():
            st.markdown("**🔍 종목검색** <span style='color:gray;font-size:13px'>조건에 맞는 종목 찾기</span>", unsafe_allow_html=True)
            if Q and st.button("편집" if not ss.edit else "완료", key="qedit_btn"):
                ss.edit = not ss.edit
                st.rerun()
            if st.button("＋", key="qadd_btn", help="새 검색 만들기"):
                q_new = {"id": __import__("uuid").uuid4().hex[:8], "name": f"검색 {len(Q) + 1}", "cond": "ymgp", "scope": "KR"}
                Q.append(q_new)
                save_lists()
                ss.scan_id = q_new["id"]
                go("screenx")
                st.rerun()
    ev = p1ui(mode="list", quotes={}, edit=ss.edit, key="qlist", default=None,
              items=[{"k": q["id"], "n": q["name"], "c": "", "sub": f"{scan.CONDS.get(q['cond'], '')} · {scan.SCOPES.get(q['scope'], '')}", "rt": "", "rs": "", "rc": ""} for q in Q],
              empty="오른쪽 위 ＋를 눌러 검색을 만들어 보세요. 조건과 범위를 고르면 맞는 종목을 찾아줘요.")
    if new_event(ev):
        i = ev.get("i", -1)
        if ev["type"] == "reorder":
            order = ev.get("order") or []
            if sorted(order) == list(range(len(Q))):
                L["scans"] = [Q[k] for k in order]
                save_lists()
                st.rerun()
        elif 0 <= i < len(Q):
            if ev["type"] == "remove":
                Q.pop(i)
                save_lists()
                st.rerun()
            elif ev["type"] == "open":
                ss.scan_id = Q[i]["id"]
                go("screenx")
                st.rerun()
    tab_bar()
    st.stop()

if ss.view == "screenx":
    cfg = next((x for x in scans() if x["id"] == ss.get("scan_id")), None)
    if cfg is None:
        go("screen")
        st.rerun()
    K = lambda name: f"sc_{cfg['id']}_{name}"
    before = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    with st.container(key="top_screenx"):
        with hrow():
            if st.button("←", key="screenx_back"):
                go("screen")
                st.rerun()
            st.markdown(f"**🔍 {html.escape(cfg['name'])}** <span style='color:gray;font-size:12px'>바꾸면 바로 저장돼요</span>", unsafe_allow_html=True)
    cfg["name"] = (st.text_input("검색 이름", value=cfg["name"], key=K("name")).strip() or cfg["name"])[:30]
    cfg["cond"] = st.segmented_control("검색 조건", list(scan.CONDS), default=cfg["cond"] if cfg["cond"] in scan.CONDS else "ymgp",
                                       format_func=lambda k: scan.CONDS[k], key=K("cond")) or cfg["cond"]
    if cfg["cond"] == "ymgp":
        with st.expander("❓ 역매공파를 어떻게 판단하나요?"):
            st.markdown(
                "- **역**배열: 112일선 < 224일선 < 448일선이고, 종가가 224일선 아래\n"
                "- **매**집봉: 최근 60일 안에 거래량이 평소(직전 20일 평균)의 3배 이상 터진 양봉\n"
                "- **공**구리: 최근 20일 저가가 그 앞 40일 저가를 깨지 않음 (바닥이 버팀)\n"
                "- **파**란점선: 볼린저밴드(20, 2) 상단을 26일 앞으로 민 선. 종가가 최근 5일 안에 이 선을 뚫고 지금도 위에 있음\n\n"
                "공식 수식이 공개돼 있지 않아서 공개된 설명을 바탕으로 정한 기준이에요. 실제로 쓰시는 기준과 다르면 바꿀 수 있어요.")
    cfg["scope"] = st.segmented_control("검색 범위", list(scan.SCOPES), default=cfg["scope"] if cfg["scope"] in scan.SCOPES else "KR",
                                        format_func=lambda k: scan.SCOPES[k], key=K("scope")) or cfg["scope"]
    if json.dumps(cfg, sort_keys=True, ensure_ascii=False) != before:
        save_lists()
    if cfg["cond"] == "soon":
        st.info("이 조건은 아직 준비 중이에요. 어떤 조건을 넣을지 정하면 만들어 드릴게요.")
        tab_bar()
        st.stop()
    jobs, ms = scan_jobs(), scan_markets(cfg["scope"])
    busy = [m for m in ms if m in jobs and jobs[m].state == "run"]
    if not busy:
        st.caption({"KR": "코스피·코스닥 전 종목을 하나씩 확인해서 몇 분 걸릴 수 있어요.", "US": "시가총액 큰 순서로 약 900개를 확인해요. 몇 분 걸릴 수 있어요.",
                    "COIN": "업비트 원화 코인 전부를 확인해요. 몇 분 걸릴 수 있어요.", "ALL": "한국·미국·코인을 한꺼번에 확인해요. 몇 분 걸릴 수 있어요."}[cfg["scope"]]
                   + " 화면을 꺼도 검색은 계속돼요.")
        if st.button("🔍 다시 검색" if any(m in jobs for m in ms) else "🔍 검색 시작", type="primary", key=K("go")):
            for m in ms:
                jobs[m] = scan.Job(m)
            st.rerun()
    else:
        @st.fragment(run_every=2)
        def scan_progress():
            live = [m for m in ms if m in jobs and jobs[m].state == "run"]
            if not live:
                st.rerun()                                         # 끝남 → 화면 전체를 다시 그려 결과 표시
            for m in ms:
                j = jobs.get(m)
                if j is None:
                    continue
                left = j.left() if j.state == "run" else None
                txt = ("종목 목록 불러오는 중…" if not j.total else f"{j.done:,} / {j.total:,}" + (f" · 남은 시간 약 {ex._fmt_sec(left)}" if left is not None else "")
                       if j.state == "run" else "완료" if j.state == "done" else "멈춤")
                st.progress(min(j.frac, 1.0), text=f"{MKT_OF[m]} · {txt}")
            if st.button("⏹ 멈추기 (지금까지 찾은 것만 보기)", key=K("stop")):
                for m in live:
                    jobs[m].cancel.set()
        scan_progress()
        tab_bar()
        st.stop()
    for m in ms:
        if m in jobs and jobs[m].state == "error":
            st.error(f"{MKT_OF[m]} 검색에 실패했어요. ({jobs[m].error}) 잠시 뒤에 다시 해 보세요.")
    if any(m in jobs and jobs[m].rows for m in ms):
        scan_result(jobs, cfg)
    tab_bar()
    st.stop()

# ---- 실험 종류 '🔬 기타 시험' (ver2): 대화로 정한 시험을 하나씩 추가(trials.py)하고, 종목·기간만 골라 돌려 본다
def trial_pick(K):
    """시험 고르기 + 조건 설명 → (시험, 버전들, 고른 버전 번호, 입력칸 이름 함수)"""
    tid = st.selectbox("시험할 것", [t["id"] for t in trials.TRIALS], format_func=lambda i: trials.find(i)["name"], key=K("trial"))
    T = trials.find(tid) or trials.TRIALS[-1]
    Q = lambda name: K(f"{T['id']}_{name}")
    VS = {v["v"]: v for v in T["versions"]}
    vn = max(VS)
    if len(VS) > 1:
        vn = st.segmented_control("버전", sorted(VS, reverse=True), default=vn, format_func=lambda n: f"v{n}", key=Q("v")) or vn
    V = VS[vn]
    with st.container(border=True):                    # 고른 시험의 조건 설명 (항상 보임)
        st.markdown(f"**{T['goal']}**\n\n**v{vn}** ({V['date']}): {V['change']}\n\n**살 때**\n\n" + "\n".join(f"- {x}" for x in V["buy_text"])
                    + "\n\n**팔 때**\n\n" + "\n".join(f"- {x}" for x in V["sell_text"]))
    return T, VS, vn, Q


def trial_view(exp: dict, T: dict, VS: dict, vn: int, Q):
    """실행 버튼과 결과: 계속 보유·예전 버전과 비교, 차트, 거래 내역, 대화창에 붙여 넣을 글"""
    target, per = exp.get("target"), exp["per"]
    pct = lambda v: "-" if v is None else f"{v * 100:+,.1f}%"
    rate = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    if st.button("▶ 실행", type="primary", key=Q("go"), disabled=target is None) and target:
        with st.spinner("과거 데이터로 계산 중…"):
            raw_, src_, _ = load_target(target)
            if raw_.empty:
                st.error(f"{target['n']} 데이터를 불러오지 못했어요.")
            else:
                yrs = {"1년": 1, "3년": 3, "5년": 5, "10년": 10}.get(per)
                start_ = raw_.index[-1] - pd.DateOffset(years=yrs) if yrs else raw_.index[0]
                try:
                    res = {n: bt.run(raw_, trials.spec_for(v, target["m"]), start=start_, fractional=(target["m"] == "COIN")) for n, v in VS.items()}
                    cmp_ = None                       # 비교 대상 시험 (예: 거래량 조건이 있는 원래 역매공파)
                    if T.get("vs"):
                        t_, n_ = trials.find(T["vs"][0]), T["vs"][1]
                        v_ = next(v for v in t_["versions"] if v["v"] == n_)
                        cmp_ = (f"{t_['name']} v{n_}", bt.run(raw_, trials.spec_for(v_, target["m"]), start=start_, fractional=(target["m"] == "COIN"))["stats"])
                    ss[Q("res")] = {"cmp": cmp_, "res": res, "raw": raw_, "target": dict(target), "per": per, "start": start_, "src": src_}
                    S_ = res[max(VS)]["stats"]
                    log = [x for x in L.get("trial_log", []) if not (x["t"] == T["id"] and x["v"] == max(VS) and x["c"] == target["c"] and x["p"] == per)]
                    L["trial_log"] = ([{"t": T["id"], "v": max(VS), "c": target["c"], "n": target["n"], "p": per, "ret": S_["총수익률"], "bh": S_["단순보유"],
                                        "mdd": S_["최대낙폭"], "k": S_["거래횟수"], "win": S_["승률"], "avg": S_["평균수익"]}] + log)[:60]
                    save_lists()
                except Exception as e:
                    st.error(f"계산 실패: {e}")
    q = ss.get(Q("res"))
    if q and vn in q["res"]:
        if target is None or target["c"] != q["target"]["c"] or per != q["per"]:
            st.caption("⚠️ 종목이나 기간을 바꿨어요. 아래는 이전 결과예요 — 다시 돌려 주세요.")
        r, name = q["res"][vn], q["target"]["n"]
        S_, tr = r["stats"], r["trades"]
        st.markdown(f"**{html.escape(name)}** · {q['per']} · v{vn} <span style='color:#777;font-size:12.5px'>{S_['기간']} · 출처 {html.escape(q.get('src') or '-')}</span>", unsafe_allow_html=True)
        jump_note({"raw": q["raw"], "target": q["target"], "start": q["start"]})
        line_ = lambda label, x: {"": label, "수익률": pct(x["총수익률"]), "최대낙폭": pct(x["최대낙폭"]), "거래": f"{x['거래횟수']}번", "승률": rate(x["승률"]),
                                  "한 번당 평균": pct(x["평균수익"]), "보유 비중": rate(x["보유비중"])}
        st.dataframe(pd.DataFrame([line_(("이 시험" if len(q["res"]) == 1 else f"v{n}") + (" ◀" if n == vn and len(q["res"]) > 1 else ""), x["stats"])
                                   for n, x in sorted(q["res"].items(), reverse=True)]
                                  + ([line_(*q["cmp"])] if q.get("cmp") else [])
                                  + [{"": "계속 보유", "수익률": pct(S_["단순보유"]), "최대낙폭": pct(S_["단순보유낙폭"]), "거래": "-", "승률": "-", "한 번당 평균": "-",
                                      "보유 비중": "100%"}]), hide_index=True)
        if len(tr):
            why = tr.groupby("사유")["수익률"].agg(["size", "mean"])
            st.caption("판 이유: " + " · ".join(f"{k} {int(w['size'])}번 (평균 {pct(w['mean'])})" for k, w in why.iterrows()))
            if len(tr) < 20:
                st.caption(f"⚠️ 거래가 {len(tr)}번뿐이라 이 종목 결과만으로 좋고 나쁨을 정하기는 어려워요.")
        else:
            st.info("이 기간에는 판 거래가 없어요." + ("" if r["open"] else " 매수 조건이 맞은 날도 없었어요."))
        if r["open"]:
            st.caption(f"지금 보유 중: {r['open']['entry']:%Y-%m-%d} 매수, {pct(r['open']['ret'])} (수익률에 포함)")
        C_ = q["raw"]["Close"]
        exp_chart(q["raw"], r, q["target"]["m"], lines={n: scan.blue(C_) if n == "파란점선" else ind.sma(C_, n) for n in T["lines"]})
        if len(tr):
            with st.expander(f"거래 내역 {len(tr)}번 (최근 것부터)"):
                st.dataframe(pd.DataFrame([{"산 날": f"{x['매수일']:%Y-%m-%d}", "판 날": f"{x['매도일']:%Y-%m-%d}", "수익률": pct(x["수익률"]),
                                            "보유일": int(x["보유일"]), "이유": x["사유"]} for _, x in tr.iloc[::-1].iterrows()]), hide_index=True, height=300)
        rows = [f"[{REV}] {T['name']} v{vn} / {name}({q['target']['c']}) / {q['per']} ({S_['기간']}) / 출처 {q.get('src') or '-'}",
                f"수익률 {pct(S_['총수익률'])}, 계속 보유 {pct(S_['단순보유'])} / 낙폭 {pct(S_['최대낙폭'])}, 계속 보유 {pct(S_['단순보유낙폭'])}",
                f"거래 {S_['거래횟수']}번, 승률 {rate(S_['승률'])}, 한 번당 {pct(S_['평균수익'])}, 보유 비중 {rate(S_['보유비중'])}"]
        if q.get("cmp"):
            c_ = q["cmp"][1]
            rows.append(f"비교 [{q['cmp'][0]}]: 수익률 {pct(c_['총수익률'])}, 낙폭 {pct(c_['최대낙폭'])}, 거래 {c_['거래횟수']}번, 승률 {rate(c_['승률'])}, 한 번당 {pct(c_['평균수익'])}")
        if len(tr):
            rows.append("판 이유: " + ", ".join(f"{k} {int(w['size'])}번({pct(w['mean'])})" for k, w in why.iterrows()))
            rows.append("최근 거래: " + " | ".join(f"{x['매수일']:%y.%m.%d}~{x['매도일']:%y.%m.%d} {pct(x['수익률'])} {x['사유']}" for _, x in tr.iloc[::-1].head(8).iterrows()))
        st.markdown("**결과 복사** <span style='color:#777;font-size:12.5px'>오른쪽 위 복사 버튼을 눌러 대화창에 붙여 넣으세요</span>", unsafe_allow_html=True)
        st.code("\n".join(rows), language=None, wrap_lines=True)
    log = [x for x in L.get("trial_log", []) if x["t"] == T["id"]]
    if log:
        with st.expander(f"지금까지 돌려 본 기록 {len(log)}개"):
            st.dataframe(pd.DataFrame([{"종목": x["n"], "기간": x["p"], "버전": f"v{x['v']}", "수익률": pct(x["ret"]), "계속 보유": pct(x["bh"]), "낙폭": pct(x["mdd"]),
                                        "거래": x["k"], "승률": rate(x["win"]), "한 번당": pct(x["avg"])} for x in log]), hide_index=True)
            st.caption("이 기기에 저장돼요 (최근 60개).")


if ss.view == "exp":
    E = experiments()
    with st.container(key="top_exp"):
        st.markdown(f"<div style='font-size:13px;font-weight:600;color:#555;margin:-2px 0 -6px'>{REV}</div>",
                    unsafe_allow_html=True)
        with hrow():
            st.markdown("**🧪 실험** <span style='color:gray;font-size:13px'>기법 비교</span>", unsafe_allow_html=True)
            if E and st.button("편집" if not ss.edit else "완료", key="eedit_btn"):
                ss.edit = not ss.edit
                st.rerun()
            if st.button("＋", key="eadd_btn", help="새 실험 만들기"):
                e_new = new_experiment(len(E) + 1)
                E.append(e_new)
                save_lists()
                ss.exp_id = e_new["id"]
                go("expx")
                st.rerun()
    res_all = ss.setdefault("exp_results", {})
    rows = []
    for e_ in E:
        r = res_all.get(e_["id"])
        rt, rs, rc = "", "", ""
        if r:
            b_ = r["ranks"][r["first"]]["ret"] if "ranks" in r else []
            v = ex.row(r, *b_[0])["ret"] if b_ else 0.0
            rt, rs, rc = f"{v * 100:+.1f}%", "수익률 1등", ("u" if v > 0 else "d" if v < 0 else "z")
        tn = (e_.get("target") or {}).get("n", "종목 미정")
        rows.append({"k": e_["id"], "n": e_["name"], "c": "", "sub": f"기법 {len(e_.get('techs', []))}개 · {tn}",
                     "rt": rt, "rs": rs, "rc": rc})
    ev = p1ui(mode="list", items=rows, quotes={}, edit=ss.edit, key="elist", default=None,
              empty="오른쪽 위 ＋를 눌러 실험을 만들어 보세요. 기법 여러 개를 골라 한 종목에서 "
                    "'어떤 기법들로 사고 어떤 기법들로 팔 때' 가장 좋았는지 찾아줘요.")
    if new_event(ev):
        i = ev.get("i", -1)
        if ev["type"] == "reorder":
            order = ev.get("order") or []
            if sorted(order) == list(range(len(E))):
                L["experiments"] = [E[k] for k in order]
                save_lists()
                st.rerun()
        elif 0 <= i < len(E):
            if ev["type"] == "remove":
                E.pop(i)
                save_lists()
                st.rerun()
            elif ev["type"] == "open":
                ss.exp_id = E[i]["id"]
                go("expx")
                st.rerun()
    st.caption("실험을 누르면 기법·종목을 고르고 돌릴 수 있어요. 오른쪽 숫자는 이번에 돌린 1등 조합의 수익률이에요.")
    tab_bar()
    st.stop()

if ss.view == "expx":
    E = experiments()
    exp = next((x for x in E if x["id"] == ss.get("exp_id")), None)
    if exp is None:
        go("exp")
        st.rerun()
    eid = exp["id"]
    K = lambda name: f"ex_{eid}_{name}"
    for old_k in ("split", "maxk", "modes"):         # r20 설정 정리
        exp.pop(old_k, None)
    before = json.dumps(exp, sort_keys=True, ensure_ascii=False)
    with st.container(key="top_expx"):
        with hrow():
            if st.button("←", key="expx_back"):
                go("exp")
                st.rerun()
            st.markdown(f"**🧪 {html.escape(exp['name'])}** <span style='color:gray;font-size:12px'>바꾸면 바로 저장돼요</span>",
                        unsafe_allow_html=True)
    exp["name"] = (st.text_input("실험 이름", value=exp["name"], key=K("name")).strip() or exp["name"])[:30]
    MODE = {"mix": "🧩 조합 찾기", "num": "🔢 숫자 비교", "trend": "📈 장 판단", "etc": "🔬 기타 시험"}
    mode = st.segmented_control("실험 종류", list(MODE), default="mix", format_func=lambda k: MODE[k], key=K("mode")) or "mix"
    opts = tech_options(exp.get("techs", []))
    exp["techs"] = [k for k in exp.get("techs", []) if k in opts]
    if mode == "mix":
        exp["techs"] = st.multiselect("섞어 볼 기법 (최대 10개)", list(opts), default=exp["techs"], format_func=lambda k: opts[k],
                                      key=K("techs"), max_selections=10, placeholder="기본 기법·내 기법·시뮬레이션 탭 기법")
        if exp["techs"]:
            st.caption("  ".join(f"**{ex.LETTERS[i]}** {html.escape(opts[k])}" for i, k in enumerate(exp["techs"])))
    if mode == "etc":
        trial_ = trial_pick(K)
    if mode == "trend":                              # 판단 방식 (r38)
        BY_ = {"ma": "골든크로스 / 정배열·역배열 (기본)"} | {k: v[0] for k, v in ex.TREND_BY.items()} | {"turn": "🔎 전환 신호 찾기", "big": "🏔 큰 장 찾기"}
        with st.expander("다른 판단 방식 더 보기"):
            st.selectbox("판단 방식", list(BY_), format_func=lambda k: BY_[k], key=K("tby"))
    st.markdown("**종목**")
    tgt = target_picker(K)
    if tgt:
        exp["target"] = {k: tgt.get(k, "") for k in ("m", "c", "n", "x")}
    PERS = ["3년", "5년", "10년", "전체"]
    exp["per"] = st.segmented_control("기간", PERS, default=exp.get("per") if exp.get("per") in PERS else "전체",
                                      key=K("per")) or exp.get("per", "전체")
    if mode in ("num", "trend", "etc"):
        if json.dumps(exp, sort_keys=True, ensure_ascii=False) != before:
            save_lists()
        if mode == "etc":
            trial_view(exp, *trial_)
        else:
            (number_view if mode == "num" else trend_view)(exp, K)
        tab_bar()
        st.stop()
    exp["size"] = int(st.segmented_control(
        "매수·매도 조건 하나에 섞을 기법 수", [1, 2, 3, 4, 5], default=int(exp.get("size", 3)),
        format_func=lambda v: f"최대 {v}개", key=K("size")) or exp.get("size", 3))
    st.caption("예) 최대 3개면 '매수: A·C·E 중 2개 이상이 매수 의견일 때 / 매도: D·E·I 모두 매도 의견일 때' 같은 조건까지 "
               "모두 만들어서 돌려봐요. 1개면 'A로 사고 D로 팔기' 같은 조합만 봐요.")
    exp.pop("sort", None)                             # r22: 수익률 순·승률 순 둘 다 보여줌
    nT = len(exp["techs"])
    n_c = ex.count_candidates(nT, exp["size"])
    if json.dumps(exp, sort_keys=True, ensure_ascii=False) != before:
        save_lists()
    if nT:
        n_days = {"3년": 750, "5년": 1250, "10년": 2500}.get(exp["per"], 7500)
        est = ex.estimate_seconds(n_c, n_days)
        st.caption(f"만들어질 조합: {n_c:,}개 (매수 조건 {int(round(n_c ** 0.5)):,}가지 × 매도 조건 {int(round(n_c ** 0.5)):,}가지) · "
                   f"예상 시간 약 {ex._fmt_sec(est)}" + (" (기간 '전체'는 종목 상장 기간에 따라 달라요)" if exp["per"] == "전체" else ""))
        if est > 60:
            st.caption("⏳ 오래 걸리는 설정이에요. 계산 중에는 화면을 켜 둔 채 기다려 주세요 (화면이 꺼지면 연결이 끊겨 처음부터 다시 해야 할 수 있어요).")
    else:
        st.caption("기법을 골라 주세요.")
    if st.button("🧪 실험 실행", type="primary", key=K("go"), disabled=not (nT and exp.get("target"))):
        t = exp["target"]
        with st.spinner("데이터 불러오는 중…"):
            raw_, src_, _ = load_target(t)
        if raw_.empty:
            st.error(f"{t['n']} 데이터를 불러오지 못했어요.")
        else:
            yrs = {"3년": 3, "5년": 5, "10년": 10}.get(exp["per"])
            start_ = raw_.index[-1] - pd.DateOffset(years=yrs) if yrs else raw_.index[0]
            techs = [(k, tech_spec(k)) for k in exp["techs"]]
            if any(s_ is None for _, s_ in techs):
                st.error("지워진 기법이 있어요. 기법을 다시 골라 주세요.")
            else:
                n_real = int((raw_.index >= start_).sum())
                bar = st.progress(0.0, text=f"계산 시작 · 예상 시간 약 {ex._fmt_sec(ex.estimate_seconds(n_c, n_real))}")
                try:
                    r = ex.run(raw_, techs, start=start_, max_size=exp["size"], fractional=(t["m"] == "COIN"),
                               progress=lambda f, txt: bar.progress(min(max(f, 0.0), 1.0), text=txt))
                    r["target"], r["src"] = t, src_
                    r["names"] = {ex.LETTERS[i]: opts[k] for i, k in enumerate(exp["techs"])}
                    r["tech_keys"] = list(exp["techs"])
                    r["sig"] = json.dumps(exp, sort_keys=True, ensure_ascii=False)
                    for o_ in ss.setdefault("exp_results", {}).values():   # 메모리 절약: 전체 조합 값은 가장 최근 실험만 보관
                        o_.pop("all", None)
                    ss["exp_results"][eid] = r
                except Exception as e:
                    st.error(f"계산 실패: {e}")
                bar.empty()

    r = ss.get("exp_results", {}).get(eid)
    if r and "ranks" in r:
        if r.get("sig") != json.dumps(exp, sort_keys=True, ensure_ascii=False):
            st.caption("⚠️ 설정을 바꿨어요. 아래는 이전 설정의 결과예요 — 다시 실행해 주세요.")
        pc = lambda v: "-" if v is None else f"{v * 100:+.1f}%"
        colr = lambda v: "#888" if not v else (UP if v > 0 else DOWN)
        st.markdown(f"<div style='font-size:12.5px;color:#666;margin-top:6px'>{html.escape(r['target']['n'])} · {r['per']} · "
                    f"조합 {r['n_cand']:,}개 · 계산 {ex._fmt_sec(r.get('secs', 0))} · 같은 기간 단순보유 "
                    f"<b style='color:{colr(r['bh'])}'>{pc(r['bh'])}</b></div>", unsafe_allow_html=True)
        jump_note(r)

        def show_rank(kind: str, pairs: list, kname: str, min_txt: str, tag: str):
            with st.spinner("순위 정리 중…"):
                top = [ex.row(r, i, j) for i, j in pairs]
            tkey = K(f"tbl_{kind}_{tag}_{r.get('sig', '')[-8:]}_{r['n_cand']}")
            # r26: 표에서 고른 줄(없으면 1위)을 카드·차트로 보여줌
            sel = 0
            try:
                sl = (ss.get(tkey) or {}).get("selection") or {}
                rows_ = list(sl.get("rows") or []) + [c_[0] if isinstance(c_, (list, tuple)) else c_.get("row")
                                                      for c_ in (sl.get("cells") or [])]
                rows_ = [i for i in rows_ if isinstance(i, int) and 0 <= i < len(top)]
                if rows_:
                    sel = rows_[0]
            except Exception:
                sel = 0
            row = top[sel]
            exact = ex.detail(r, row["bi"], row["si"])
            S_ = exact["stats"]
            hold = int(round(S_["평균보유일"] or 20))
            rw = ex.random_win(r["raw"].loc[exact["equity"].index[0]:, "Open"].to_numpy(float), hold, ex.DEFAULT_COSTS) \
                if r.get("raw") is not None else None
            win_txt = "-" if S_["승률"] is None else f"{S_['승률'] * 100:.0f}%"
            rw_txt = "-" if rw is None else f"{rw * 100:.0f}%"
            lh_ = ex.longest_hold(exact)              # r30: 가장 오래 들고 있었던 거래
            hold_txt = "보유한 적 없음"
            if lh_:
                mon = max(round((lh_["b"] - lh_["a"]).days / 30.4), 0)
                span = f"약 {mon // 12}년 {mon % 12}개월" if mon >= 12 else f"약 {mon}개월" if mon else "한 달 미만"
                hold_txt = (f"최대 보유 <b>{lh_['days']:,}거래일</b> ({span}, {lh_['a']:%Y-%m-%d} ~ "
                            f"{'지금도 보유 중' if lh_['open'] else format(lh_['b'], '%Y-%m-%d')})"
                            + ("" if S_["평균보유일"] is None else f" · 평균 {S_['평균보유일']:,.0f}거래일"))
            st.markdown(
                f"<div style='border:1px solid {'#e3e6e9' if sel == 0 else '#ffd000'};border-radius:10px;padding:10px 12px;"
                f"margin:6px 0;line-height:1.65;background:{'#fff' if sel == 0 else '#fffbe6'}'>"
                f"<div style='font-size:12.5px;color:#666'>{kname} {sel + 1}위"
                f"{min_txt}{'' if sel == 0 else ' · 표에서 고른 조합 (같은 줄을 다시 누르면 1위로)'}</div>"
                f"<div style='font-size:15px;margin-top:2px'>매수: <b>{html.escape(row['buy'])}</b> 매수 의견일 때</div>"
                f"<div style='font-size:15px'>매도: <b>{html.escape(row['sell'])}</b> 매도 의견일 때</div>"
                f"<div style='font-size:14px;margin-top:4px'>수익률 <b style='color:{colr(S_['총수익률'])}'>{pc(S_['총수익률'])}</b> · "
                f"승률 <b>{win_txt}</b> · 거래 {S_['거래횟수']}회 · 최대낙폭 {pc(S_['최대낙폭'])}</div>"
                f"<div style='font-size:12.5px;color:#555;margin-top:2px'>{hold_txt}</div>"
                f"<div style='font-size:12.5px;color:#555;margin-top:2px'>아무 날이나 사서 {hold}거래일 들고 있었을 때 이긴 비율 {rw_txt}</div></div>",
                unsafe_allow_html=True)
            raw_ = r.get("raw")
            if raw_ is not None:
                exp_chart(raw_, exact, r["target"]["m"])
            tb = pd.DataFrame([{
                "순위": i + 1, "매수 (매수 의견)": x["buy"], "매도 (매도 의견)": x["sell"],
                "수익률(%)": round(x["ret"] * 100, 1), "승률(%)": None if x["win"] is None else round(x["win"] * 100),
                "거래": x["n"], "최대낙폭(%)": round(x["mdd"] * 100, 1), "최대보유(거래일)": x["hmax"],
                "평균보유(거래일)": None if x["hold"] is None else round(x["hold"]), "보유비중(%)": round(x["expo"] * 100),
            } for i, x in enumerate(top)])
            tint = lambda v: f"color: {UP}; font-weight: 600" if v > 0 else (f"color: {DOWN}; font-weight: 600" if v < 0 else "")
            try:
                sty = tb.style.map(tint, subset=["수익률(%)"])
            except AttributeError:
                sty = tb.style.applymap(tint, subset=["수익률(%)"])
            sty = sty.format({"수익률(%)": "{:+.1f}", "승률(%)": "{:.0f}", "최대낙폭(%)": "{:.1f}", "최대보유(거래일)": "{:,.0f}",
                              "평균보유(거래일)": "{:,.0f}", "보유비중(%)": "{:.0f}"}, na_rep="-")
            st.caption("표에서 줄을 누르면 위 카드·차트가 그 조합으로 바뀌어요.")
            kw_ = dict(hide_index=True, height=min(38 + 35 * len(tb), 420), key=tkey, on_select="rerun")
            try:
                st.dataframe(sty, selection_mode=["single-cell", "single-row"], **kw_)
            except Exception:
                st.dataframe(sty, selection_mode="single-row", **kw_)
            if r.get("rules") and r.get("tech_keys"):      # r24: 시뮬레이션으로 보내기 (r26: 고른 조합을 보냄)
                if st.button(f"📊 이 조합({sel + 1}위)을 시뮬레이션 기법으로 만들기", key=K(f"sendbtn_{kind}")):
                    keys_ = r["tech_keys"]

                    def cond_for(key, side):
                        cid = __import__("uuid").uuid4().hex[:8]
                        if key.startswith("p:"):
                            return {"id": cid, "type": f"pb_{key[2:]}_{'hold' if side == 'buy' else 'flat'}"}
                        return {"id": cid, "type": "strat_hold" if side == "buy" else "strat_flat",
                                "spec": tech_spec(key), "label": r["names"].get(ex.LETTERS[keys_.index(key)], "기법")}

                    def group_for(ri, side):
                        g, k = r["rules"][ri]
                        logic = "and" if (k == len(g)) else ("or" if k == 1 else "k")
                        return {"logic": logic, "k": int(k), "conds": [cond_for(keys_[m], side) for m in g]}

                    S_all = strategies()
                    new_s = bt.new_strategy(len(S_all) + 1)
                    new_s["name"] = f"{exp['name']} {kname} {sel + 1}위"[:30]
                    new_s["buy"], new_s["sell"] = group_for(row["bi"], "buy"), group_for(row["si"], "sell")
                    S_all.append(new_s)
                    save_lists()
                    open_strategy(new_s["id"])
                    st.rerun()
                st.caption("만든 기법은 시뮬레이션 탭 목록에 추가돼요. ▶ 실행에서 같은 종목·같은 기간으로 돌리면 이 표와 같은 거래가 나와요.")

        # 순위 기준: 수익률 / 승률 / 최대낙폭 (r27, 최소 거래 횟수 r29) + 내 조건 (r31). 모두 전체 조합에서 상위 30개를 뽑음
        RANKS = {"ret": "💰 수익률 높은 순", "win": "🎯 승률 높은 순", "mdd": "🛡 최대낙폭 작은 순", "my": "⚙️ 내 조건"}
        kind_ = st.segmented_control("순위 기준", list(RANKS), default="ret", format_func=lambda k: RANKS[k], key=K("rank")) or "ret"

        def best_line(title: str, B_: dict):
            """고른 범위의 최고 기록 한 줄 (최고 수익률 · 최고 승률 · 최소 낙폭)"""
            cell = lambda name, val, sub: (f"<div style='flex:1;text-align:center'><div style='font-size:11.5px;color:#777'>{name}</div>"
                                           f"<div style='font-size:15px;font-weight:700'>{val}</div>"
                                           f"<div style='font-size:11px;color:#777'>{sub}</div></div>")
            st.markdown(
                f"<div style='font-size:12.5px;color:#555;margin-top:2px'>{title}</div>"
                "<div style='display:flex;gap:4px;border:1px solid #e3e6e9;border-radius:10px;padding:8px 4px;margin:4px 0 8px'>"
                + cell("최고 수익률", pc(B_["ret"]["ret"]), f"거래 {B_['ret']['n']}회")
                + cell("최고 승률", f"{B_['win']['win'] * 100:.0f}%", f"거래 {B_['win']['n']}회")
                + (cell("최소 낙폭", pc(B_["mdd"]["mdd"]), f"거래 {B_['mdd']['n']}회") if "mdd" in B_ else cell("최소 낙폭", "-", "해당 없음"))
                + "</div>", unsafe_allow_html=True)

        if kind_ == "my" and "all" not in r:
            st.info("내 조건은 가장 최근에 돌린 실험에서만 쓸 수 있어요. 이 실험을 다시 실행해 주세요.")
        elif kind_ == "my":
            F = L.setdefault("exp_filter", {"on": ["n"], "val": {}, "sort": "ret"})     # 모든 실험이 같이 쓰고, 이 기기에 저장
            f_old = json.dumps(F, sort_keys=True)
            st.caption("숫자를 바꾸면 그 조건이 저절로 켜져요. 체크를 끄면 무시해요. 표의 30개가 아니라 전체 조합에서 걸러요. 보유일은 거래일(약 20일 = 한 달) 기준이에요.")

            def flt_step(k, up):                      # −/＋ 버튼: 값 한 칸 옮기고 조건 켜기
                ss[f"flt_v_{k}"] = type(ss[f"flt_v_{k}"])(ex.step_value(k, ss[f"flt_v_{k}"], up))
                ss[f"flt_on_{k}"] = True

            def flt_typed(k):                         # 직접 입력해도 조건 켜기
                ss[f"flt_on_{k}"] = True

            on_, val_ = [], dict(F.get("val", {}))
            for k, (nm, unit, dv, lo_, hi_, step_) in ex.FILTERS.items():
                whole = k in ("n", "hmax")
                num = int if whole else float
                ss.setdefault(f"flt_on_{k}", k in F.get("on", []))
                ss.setdefault(f"flt_v_{k}", num(min(max(val_.get(k, dv), lo_), hi_)))
                with hrow(f"fltrow_{k}"):
                    c_on = st.checkbox(nm, key=f"flt_on_{k}")
                    st.button("−", key=f"flt_dn_{k}", on_click=flt_step, args=(k, False))
                    v_ = st.number_input(nm, min_value=num(lo_), max_value=num(hi_), step=num(step_), key=f"flt_v_{k}",
                                         format="%d" if whole else "%.0f" if k == "ret" else "%.1f", label_visibility="collapsed",
                                         width=78, on_change=flt_typed, args=(k,))
                    st.button("＋", key=f"flt_up_{k}", on_click=flt_step, args=(k, True))
                    st.markdown(f"<span style='font-size:12px;color:#555;white-space:nowrap'>{unit}</span>", unsafe_allow_html=True)
                val_[k] = num(v_ if v_ is not None else dv)
                if c_on:
                    on_.append(k)
            so_ = st.selectbox("정렬", list(ex.SORTS), index=list(ex.SORTS).index(F.get("sort", "ret")),
                               format_func=lambda k: ex.SORTS[k], key="flt_sort")
            F.update(on=on_, val=val_, sort=so_)
            if json.dumps(F, sort_keys=True) != f_old:
                save_lists()
            cond_ = {k: val_[k] for k in on_}
            got = ex.custom(r, cond_, so_)
            desc_ = " · ".join(f"{ex.FILTERS[k][0]} {'−' if k == 'mdd' and v else ''}{v:,g}{ex.FILTERS[k][1]}" for k, v in cond_.items()) or "조건 없음"
            if not got["n"]:
                st.info(f"조합 {r['n_cand']:,}개 중 조건에 모두 맞는 조합이 없어요 ({desc_}). 숫자를 조금 풀거나 조건을 하나 꺼 보세요.")
            else:
                best_line(f"조건에 맞는 조합 <b>{got['n']:,}개</b> / 전체 {r['n_cand']:,}개 · {desc_}",
                          {k: ex.row(r, *p_) for k, p_ in got["best"].items()})
                show_rank("my", got["pairs"], "내 조건", f" ({ex.SORTS[so_]})",
                          f"{abs(hash((tuple(sorted(cond_.items())), so_))) % 10 ** 8}")
        else:
            mint = st.segmented_control("최소 거래 횟수", list(ex.MIN_TRADES), default=r["first"], format_func=lambda v: f"{v}회 이상",
                                        key=K("mint")) or r["first"]
            G = r["ranks"][mint]
            NOTE = {"ret": "수익률이 높은 30개예요. 표의 승률은 이 30개의 승률이라 전체 최고 승률과 달라요.",
                    "win": "승률이 높은 30개예요. 승률이 같으면 수익률이 높은 쪽이 위예요.",
                    "mdd": f"단순보유보다 많이 벌고 손실도 아닌 조합 {G['n_good']:,}개 중 낙폭이 작은 30개예요."}
            if not G["n"]:
                st.info(f"거래가 {mint}회 이상인 조합이 없어요. 최소 거래 횟수를 낮추거나 기간을 늘려 보세요.")
            else:
                best_line(f"거래 {mint}회 이상인 조합 {G['n']:,}개 중 최고 기록", {k: ex.row(r, *G[k][0]) for k in ("ret", "win", "mdd") if G[k]})
                if G[kind_]:
                    st.caption(NOTE[kind_])
                    show_rank(kind_, G[kind_], {"ret": "수익률", "win": "승률", "mdd": "낙폭"}[kind_], f" (거래 {mint}회 이상)", str(mint))
                else:
                    st.info("단순보유보다 많이 번 조합이 없어서 낙폭 순위를 낼 수 없어요.")
        st.markdown("**기법 하나씩만 썼을 때**", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{
            "기법": f"{x['tech']} {r['names'].get(x['tech'], '')}", "수익률(%)": round(x["ret"] * 100, 1),
            "승률(%)": None if x["win"] is None else round(x["win"] * 100), "거래": x["n"]} for x in r["singles"]]),
            hide_index=True)
        st.caption("  ".join(f"**{k}** {html.escape(v)}" for k, v in r["names"].items()))
        st.caption("매수 의견 = 그 기법이 보유 중인 상태(그 기법 기준으로 사 있는 때), 매도 의견 = 보유 안 한 상태. "
                   "신호가 뜬 날만 보면 기법끼리 같은 날 겹치는 일이 드물어서 의견 상태로 섞어요. "
                   "다음 날 시가 체결, 수수료 0.015%·세금 0.20%·슬리피지 0.05%. 상위 표·카드·차트는 시뮬레이션과 같은 엔진으로 다시 계산한 값이에요.")
        st.caption(f"조합 {r['n_cand']:,}개 중 1등은 이 종목·이 기간에 가장 잘 맞은 조합이에요. 같은 조합이 다른 종목·다른 기간에서도 "
                   "좋은지 확인해 보면 더 믿을 만해요.")
    tab_bar()
    st.stop()


# ================================================================ 화면 4: 기법 하나 — 설정 · 실행
if ss.view == "strat":
    S = strategies()
    saved = next((x for x in S if x["id"] == ss.get("strat_id")), None)
    if saved is None:
        go("sim")
        st.rerun()
    sid = saved["id"]
    K = lambda name: f"st_{sid}_{name}"                      # 이 기법 전용 입력칸 이름
    # 설정은 '임시본(draft)'에서 고치고, 저장 버튼을 눌러야 저장본에 반영
    drafts = ss.setdefault("drafts", {})
    if sid not in drafts:
        drafts[sid] = json.loads(json.dumps(saved))
    strat = drafts[sid]

    def do_save():
        saved.clear()
        saved.update(json.loads(json.dumps(strat)))
        save_lists()

    def leave(save: bool | None):
        """save=True 저장하고 나감, False 저장 안 하고 나감"""
        if save:
            do_save()
        else:
            drafts.pop(sid, None)
            _clear_strat_widgets(sid)
        go(ss.pop("leave_to", "sim"))

    if ss.get("ask_save"):
        ss.ask_save = False

        @st.dialog("바꾼 설정을 저장할까요?")
        def save_dialog():
            st.write("저장하지 않으면 이번에 바꾼 설정은 사라져요.")
            with hrow():
                if st.button("저장", type="primary", key="dlg_save"):
                    leave(True)
                    st.rerun()
                if st.button("저장 안 함", key="dlg_nosave"):
                    leave(False)
                    st.rerun()
                if st.button("취소", key="dlg_cancel"):
                    ss.pop("leave_to", None)
                    st.rerun()
        save_dialog()

    dirty_box = st.container(key="top_strat")
    before = json.dumps(strat, sort_keys=True, ensure_ascii=False)
    BLOCK_TYPES = [t for t in bt.BLOCKS if t not in bt.HIDDEN_BLOCKS]

    def cond_editor(side: str, title: str, logic_default: str):
        grp = strat[side]
        st.markdown(f"**{title}**")
        LOGIC = {"and": "모두 만족", "or": "하나라도", "k": "N개 이상"}
        cur = grp.get("logic", logic_default)
        grp["conds"] = [c for c in grp["conds"] if c.get("type") in bt.BLOCKS]   # 없어진 블록(r6 기법1 등)은 정리
        with hrow(f"logicrow_{side}"):                # 묶는 방법 버튼 + (N개 이상이면) 오른쪽에 작은 숫자 칸
            lg = st.segmented_control(f"{title} 묶는 방법", list(LOGIC.values()), key=K(f"{side}_logic"),
                                      default=LOGIC.get(cur, "모두 만족"), label_visibility="collapsed")
            grp["logic"] = {v: k for k, v in LOGIC.items()}.get(lg or LOGIC.get(cur, "모두 만족"), "and")
            if grp["logic"] == "k":                   # 예: 조건 3개 중 2개 이상 맞으면
                n = max(len(grp["conds"]), 1)
                kw = dict(min_value=1, max_value=n, value=min(max(int(grp.get("k", 2)), 1), n), step=1,
                          key=K(f"{side}_k"), label_visibility="collapsed")
                try:
                    kk = st.number_input("몇 개 이상", width=96, **kw)
                except TypeError:                     # 예전 Streamlit (width 없음)
                    kk = st.number_input("몇 개 이상", **kw)
                grp["k"] = int(kk)
                st.markdown(f"<span style='font-size:12.5px;color:#666;white-space:nowrap'>개 / {len(grp['conds'])}개</span>",
                            unsafe_allow_html=True)
        for c in list(grp["conds"]):
            name, params, _ = bt.BLOCKS[c["type"]]
            with st.container(border=True, key=K(f"c_{c['id']}")):
                # 설명 글이 길어도 ✕가 밀려나지 않게 한 줄 고정 (r9: 기본 조건의 ✕가 안 보이던 문제)
                with hrow(f"condhdr_{c['id']}"):
                    st.markdown(f"<span style='font-size:14px'>{html.escape(bt.describe(c))}</span>", unsafe_allow_html=True)
                    if st.button("✕", key=K(f"del_{c['id']}"), help="이 조건 빼기"):
                        grp["conds"] = [x for x in grp["conds"] if x["id"] != c["id"]]
                        ss.get("sim_results", {}).pop(sid, None)
                        st.rerun()
                if params:
                    with hrow():
                        for p, lab, d, lo, hi, step in params:
                            isint = float(step).is_integer()
                            v = st.number_input(lab, min_value=lo, max_value=hi, step=step,
                                                value=int(c.get(p, d)) if isint else float(c.get(p, d)),
                                                key=K(f"{c['id']}_{p}"))
                            c[p] = int(v) if isint else float(v)

        def _add(side=side):
            t = ss.get(K(f"{side}_add"))
            if t:
                strat[side]["conds"].append(bt.new_cond(t))
                ss[K(f"{side}_add")] = None
                ss.get("sim_results", {}).pop(sid, None)

        st.selectbox("조건 추가", BLOCK_TYPES, index=None, placeholder="＋ 조건 추가…", key=K(f"{side}_add"),
                     format_func=lambda t: bt.BLOCKS[t][0], on_change=_add, label_visibility="collapsed")

    tab_set, tab_run = st.tabs(["⚙️ 설정", "▶ 실행"])
    with tab_set:
        strat["name"] = (st.text_input("기법 이름", value=strat["name"], key=K("name")).strip() or strat["name"])[:30]
        KINDS = ["custom"] + list(bt.PRESETS)
        kind_label = lambda k: "직접 조합 (조건을 골라서 만들기)" if k == "custom" else bt.preset_label(k)
        cur_kind = strat.get("kind", "custom") if strat.get("kind", "custom") in KINDS else "custom"
        strat["kind"] = st.selectbox("기법 종류", KINDS, index=KINDS.index(cur_kind), format_func=kind_label, key=K("kind"))
        preset = bt.PRESETS.get(strat["kind"])
        if preset:                                    # 내 기법: 조건·안전장치·매매 설정이 기법 안에 다 들어 있음
            with st.container(border=True):
                st.markdown(f"**{html.escape(bt.preset_label(strat['kind']))}**" + (" <span style='color:#e0323c;font-size:12px'>규칙 정하는 중</span>"
                            if preset.get("tbd") else ""), unsafe_allow_html=True)
                for line in preset["desc"]:
                    st.markdown(f"<div style='font-size:14px;line-height:1.6'>• {html.escape(line)}</div>", unsafe_allow_html=True)
            st.caption("기본 기법·내 기법은 매수·매도 조건, 안전장치, 매매 방식이 기법 안에 정해져 있어요. "
                       "아래 계좌·비용 값만 직접 바꿀 수 있어요.")
            st.markdown("**계좌·비용 설정** <span style='color:gray;font-size:12px'>직접 바꿀 수 있어요</span>",
                        unsafe_allow_html=True)
            strat["capital"] = int(st.number_input("시작 금액(원·달러)", 1, 10**12, int(strat.get("capital", 10_000_000)),
                                                   1_000_000, key=K("cap")))
            with hrow():
                strat["fee"] = float(st.number_input("수수료(%·편도)", 0.0, 5.0, float(strat.get("fee", 0.015)), 0.005,
                                                     format="%.3f", key=K("fee")))
                strat["tax"] = float(st.number_input("세금(%·매도)", 0.0, 5.0, float(strat.get("tax", 0.2)), 0.01,
                                                     format="%.2f", key=K("tax")))
                strat["slip"] = float(st.number_input("슬리피지(%)", 0.0, 5.0, float(strat.get("slip", 0.05)), 0.01,
                                                      format="%.2f", key=K("slip")))
            st.caption("세금 기본값 0.20%는 2026년 국내 주식 매도세 기준이에요(코스피 거래세 0.05%+농특세 0.15%, 코스닥 0.20%). 세율은 바뀔 수 있고, 코인은 0으로 두면 돼요.")
        else:
            cond_editor("buy", "언제 사나 (매수 조건)", "and")
            st.caption("그날 종가 기준으로 조건이 맞으면 다음 거래일에 사요.")
            cond_editor("sell", "언제 파나 (매도 조건)", "or")
            st.caption("보유 중 조건이 맞으면 다음 거래일에 팔아요. 매도 조건이 없으면 안전장치로만 팔아요.")
            st.markdown("**안전장치** <span style='color:gray;font-size:12px'>0이면 사용 안 함</span>", unsafe_allow_html=True)
            with hrow():
                strat["stop"] = float(st.number_input("손절 (−%)", 0.0, 90.0, float(strat.get("stop", 0)), 0.5, key=K("stop")))
                strat["take"] = float(st.number_input("익절 (+%)", 0.0, 1000.0, float(strat.get("take", 0)), 0.5, key=K("take")))
                strat["max_hold"] = int(st.number_input("최대 보유(거래일)", 0, 2000, int(strat.get("max_hold", 0)), 1, key=K("hold")))
            st.markdown("**매매 설정**")
            fill = st.segmented_control("체결 시점", ["다음날 시가", "다음날 종가"], key=K("fill"),
                                        default="다음날 시가" if strat.get("fill", "next_open") == "next_open" else "다음날 종가")
            strat["fill"] = "next_close" if fill == "다음날 종가" else "next_open"
            with hrow():
                strat["capital"] = int(st.number_input("시작 금액(원·달러)", 1, 10**12, int(strat.get("capital", 10_000_000)),
                                                       1_000_000, key=K("cap")))
                mode = st.segmented_control("1회 매수", ["전액", "정해진 금액"], key=K("size"),
                                            default="전액" if strat.get("size_mode", "all") == "all" else "정해진 금액")
                strat["size_mode"] = "amount" if mode == "정해진 금액" else "all"
            if strat["size_mode"] == "amount":
                strat["size_amount"] = int(st.number_input("1회 매수 금액", 1, 10**12, int(strat.get("size_amount", 1_000_000)),
                                                           100_000, key=K("amt")))
            with hrow():
                strat["fee"] = float(st.number_input("수수료(%·편도)", 0.0, 5.0, float(strat.get("fee", 0.015)), 0.005,
                                                     format="%.3f", key=K("fee")))
                strat["tax"] = float(st.number_input("세금(%·매도)", 0.0, 5.0, float(strat.get("tax", 0.2)), 0.01,
                                                     format="%.2f", key=K("tax")))
                strat["slip"] = float(st.number_input("슬리피지(%)", 0.0, 5.0, float(strat.get("slip", 0.05)), 0.01,
                                                      format="%.2f", key=K("slip")))
            st.caption("세금 기본값 0.20%는 2026년 국내 주식 매도세 기준이에요(코스피 거래세 0.05%+농특세 0.15%, 코스닥 0.20%). 세율은 바뀔 수 있고, 코인은 0으로 두면 돼요.")

    if json.dumps(strat, sort_keys=True, ensure_ascii=False) != before:     # 설정이 바뀌면 이전 결과는 지움
        ss.get("sim_results", {}).pop(sid, None)
    dirty = json.dumps(strat, sort_keys=True) != json.dumps(saved, sort_keys=True)
    with dirty_box:                                   # 맨 위 고정 줄: ← · 이름 · 저장 상태 · 저장
        with hrow():
            if st.button("←", key="back_strat", help="뒤로"):
                if dirty:
                    ss.pop("leave_to", None)
                    ss.ask_save = True
                else:
                    go("sim")
                st.rerun()
            st.markdown(f"**{html.escape(strat['name'])}** <span style='color:gray;font-size:12px'>{REV}</span>"
                        + ("<br><span style='color:#e0323c;font-size:12px'>● 저장 안 된 변경 있음</span>" if dirty else
                           "<br><span style='color:#8a9097;font-size:12px'>저장됨</span>"), unsafe_allow_html=True)
            if st.button("저장", key="save_strat", type="primary" if dirty else "secondary", disabled=not dirty):
                do_save()
                st.rerun()

    with tab_run:
        target = target_picker(K)                 # 관심목록 종목 또는 직접 입력(이름·코드 검색)
        per = st.segmented_control("기간", ["1년", "3년", "5년", "10년", "전체"], default="5년", key=K("run_per")) or "5년"
        go_run = st.button("▶ 실행", type="primary", key=K("run_go"), disabled=target is None)
        if go_run and target:
            m_ = target["m"]
            with st.spinner("과거 데이터로 계산 중…"):
                raw_, src_, _ = load_target(target)
            if raw_.empty:
                st.error(f"{target['n']} 데이터를 불러오지 못했어요.")
            else:
                yrs = {"1년": 1, "3년": 3, "5년": 5, "10년": 10}.get(per)
                start_ = raw_.index[-1] - pd.DateOffset(years=yrs) if yrs else raw_.index[0]
                try:
                    r = bt.run(raw_, bt.effective(strat), start=start_, fractional=(m_ == "COIN"))
                    if bt.PRESETS.get(strat.get("kind"), {}).get("tbd"):
                        st.warning("이 내 기법은 아직 규칙이 정해지지 않아서 거래가 생기지 않아요.")
                    r["label"] = f"{target['n']} · {per}"
                    r["target"], r["src"], r["per"] = target, src_, per
                    ss.setdefault("sim_results", {})[sid] = r
                    ss.setdefault("sim_raw", {})[sid] = raw_
                except Exception as e:
                    st.error(f"계산 실패: {e}")

        r = ss.get("sim_results", {}).get(sid)
        if r:
            S_ = r["stats"]
            pct = lambda v: "-" if v is None else f"{v * 100:+.1f}%"
            col = lambda v: "#888" if not v else (UP if v > 0 else DOWN)
            cells = [("총수익률", pct(S_["총수익률"]), col(S_["총수익률"])), ("단순보유", pct(S_["단순보유"]), col(S_["단순보유"])),
                     ("최대낙폭", pct(S_["최대낙폭"]), DOWN), ("단순보유 낙폭", pct(S_["단순보유낙폭"]), DOWN),
                     ("거래 횟수", f"{S_['거래횟수']}회", "#333"),
                     ("승률", "-" if S_["승률"] is None else f"{S_['승률'] * 100:.0f}%", "#333"),
                     ("거래당 평균", pct(S_["평균수익"]), col(S_["평균수익"])),
                     ("평균 보유", "-" if S_["평균보유일"] is None else f"{S_['평균보유일']:.0f}일", "#333"),
                     ("연평균", pct(S_["연평균"]), col(S_["연평균"])), ("보유 비중", f"{S_['보유비중'] * 100:.0f}%", "#333")]
            grid = "".join(f"<div style='padding:6px 4px;border-bottom:1px solid #f0f1f2'><div style='font-size:11.5px;color:#888'>"
                           f"{a}</div><div style='font-size:16px;font-weight:600;color:{c}'>{b}</div></div>" for a, b, c in cells)
            st.markdown(f"<div style='font-size:13px;color:#555;margin:6px 0'>{html.escape(r['label'])} · {S_['기간']} · "
                        f"출처 {html.escape(r['src'])}</div><div style='display:grid;grid-template-columns:1fr 1fr;gap:0 12px'>"
                        f"{grid}</div>", unsafe_allow_html=True)
            if r["open"]:
                st.caption(f"끝날 때 보유 중: {r['open']['entry']:%Y-%m-%d} 매수, 마지막 종가 기준 {pct(r['open']['ret'])} (총수익률에 포함)")
            # 거래 내역에서 고른 거래 (r15): 차트를 그 거래로 옮기고 매도 표시를 노랗게
            tsel_key = f"tsel_{sid}_{r['label']}_{len(r['trades'])}_{S_['기간']}"
            tt = None
            focus_ = None
            if len(r["trades"]):
                tt = r["trades"].copy().iloc[::-1].reset_index(drop=True)      # 최근 거래가 위
                sel_ = ss.get(tsel_key)
                rows_ = []
                try:
                    sl = sel_["selection"] if sel_ else {}
                    rows_ = list(sl.get("rows") or []) + [c[0] if isinstance(c, (list, tuple)) else c.get("row")
                                                          for c in (sl.get("cells") or [])]
                except Exception:
                    rows_ = []
                rows_ = [i for i in rows_ if isinstance(i, int) and 0 <= i < len(tt)]
                if rows_:
                    ft = tt.iloc[rows_[0]]
                    focus_ = {"buy": f"{ft['매수일']:%Y-%m-%d}", "sell": f"{ft['매도일']:%Y-%m-%d}",
                              "text": f"{ft['사유'] if ft['사유'] != '매도조건' else '매도'} {ft['수익률'] * 100:+.1f}%"}
            # 차트: 기간 가격 + 매수▲ 매도▼
            raw_ = ss.get("sim_raw", {}).get(sid)
            if raw_ is not None:
                mk_ = []
                for _, t in r["trades"].iterrows():
                    sd_ = f"{t['매도일']:%Y-%m-%d}"
                    hit = focus_ is not None and sd_ == focus_["sell"]
                    mk_.append({"time": f"{t['매수일']:%Y-%m-%d}", "position": "belowBar", "color": UP, "shape": "arrowUp", "text": "매수"})
                    mk_.append({"time": sd_, "position": "aboveBar", "color": "#e0a800" if hit else DOWN, "shape": "arrowDown",
                                "text": "" if hit else (t["사유"] if t["사유"] != "매도조건" else "매도")})
                if r["open"]:
                    mk_.append({"time": f"{r['open']['entry']:%Y-%m-%d}", "position": "belowBar", "color": UP, "shape": "arrowUp", "text": "매수"})
                mk_.sort(key=lambda d: d["time"])
                eff_ = bt.effective(strat)
                ns = sorted({int(c.get(p)) for g in ("buy", "sell") for c in eff_[g]["conds"]
                             for p in ("n", "a", "b") if p in c and c["type"] in ("ma_cross_up", "ma_cross_down", "above_ma",
                                                                                  "below_ma", "golden", "dead")})[:4]
                colors = {n: c for n, c in zip(ns, ["#ff8c00", "#2e7d32", "#9c27b0", "#607d8b"])}
                med_ = float(raw_["Close"].tail(250).median())
                vtc_ = next((c for g in ("buy", "sell") for c in eff_[g]["conds"] if c["type"] in bt.VT_TYPES), None)
                vt_ = ind.vwap_trend(raw_["High"], raw_["Low"], raw_["Close"], raw_["Volume"], **bt.vt_params(vtc_)) if vtc_ else None
                if focus_:
                    st.markdown(f"<div style='font-size:12.5px;background:#fff6c2;border:1px solid #ffd000;border-radius:7px;"
                                f"padding:4px 8px;margin:4px 0'>선택한 거래: {focus_['buy']} 매수 → {focus_['sell']} "
                                f"<b>{html.escape(focus_['text'])}</b> · 다시 누르면 선택 해제</div>", unsafe_allow_html=True)
                html_, h_ = build_html(raw_, r["equity"].index[0], chart_type="캔들",
                                       mas={n: ind.sma(raw_["Close"], n) for n in ns}, ma_colors=colors,
                                       bb=None, ich=None, panels=["거래량"], lower={}, vol_ma=ind.sma(raw_["Volume"], 20),
                                       log_y=False, up=UP, down=DOWN, main_h=360, pane_h=110, markers=mk_, focus=focus_,
                                       vtrend=vt_,
                                       prec=2 if r["target"]["m"] == "US" else (0 if med_ >= 1000 else 2 if med_ >= 1 else 4))
                components.html(html_, height=h_ + 6)
            if tt is not None:
                tv = tt.copy()
                tv["매수일"] = tv["매수일"].dt.strftime("%Y-%m-%d")
                tv["매도일"] = tv["매도일"].dt.strftime("%Y-%m-%d")
                tv["수익률"] = (tv["수익률"] * 100).round(2)
                tv = tv.rename(columns={"수익률": "수익률(%)"})
                st.markdown("**거래 내역** <span style='color:gray;font-size:12px'>최근 거래가 위 · 줄을 누르면 위 차트에 표시</span>",
                            unsafe_allow_html=True)
                pdig = 2 if r["target"]["m"] == "US" or float(tv["매수가"].median()) < 1000 else 0
                tint = lambda v: f"color: {UP}; font-weight: 600" if v > 0 else (f"color: {DOWN}; font-weight: 600" if v < 0 else "")
                try:                                       # 수익률 글자색: 이익 빨강, 손실 파랑
                    sty = tv.style.map(tint, subset=["수익률(%)"])
                except AttributeError:                     # 예전 pandas
                    sty = tv.style.applymap(tint, subset=["수익률(%)"])
                sty = sty.format({"매수가": f"{{:,.{pdig}f}}", "매도가": f"{{:,.{pdig}f}}", "수익률(%)": "{:+.2f}"})
                kw_ = dict(hide_index=True, height=min(38 + 35 * len(tv), 360), key=tsel_key, on_select="rerun")
                try:                                       # 칸을 눌러도, 줄을 눌러도 선택 (single-cell은 새 Streamlit)
                    st.dataframe(sty, selection_mode=["single-cell", "single-row"], **kw_)
                except Exception:
                    st.dataframe(sty, selection_mode="single-row", **kw_)
            else:
                st.info("이 기간에는 매수 조건이 맞은 날이 없었어요. 조건이나 기간을 바꿔 보세요.")
            st.markdown("**자산 변화** <span style='color:gray;font-size:12px'>기법 vs 처음에 사서 계속 보유</span>",
                        unsafe_allow_html=True)
            st.line_chart(pd.DataFrame({"기법": r["equity"], "단순보유": r["bh"]}), height=220, color=[UP, "#9aa0a6"])
            st.caption("과거 결과는 미래 수익을 보장하지 않아요. 숫자를 여러 번 바꿔 가장 좋은 결과를 고르면 과거에만 맞는 "
                       "기법이 되기 쉬우니, 다른 종목·기간에서도 비슷한지 확인해 보세요.")

    def _strat_before_go(v):                          # 저장 안 한 변경이 있으면 저장 확인 창 → 고른 탭으로 이동
        if strat_dirty():
            ss.ask_save = True
            ss.leave_to = v
            return False
        drafts.pop(sid, None)
        return True
    tab_bar(_strat_before_go)
    st.stop()

# ================================================================ 화면 2: 종목 검색 (+)
if ss.view == "search":
    top = st.container(key="top_search")          # ← 줄 · 시장 버튼 · 검색칸까지 한 덩어리로 고정
    with top:
        with hrow():
            if st.button("←", key="back_search", help="뒤로"):
                go("list")
                st.rerun()
            st.markdown(f"**종목 추가** <span style='color:gray;font-size:13px'>→ {html.escape(cur_list['name'])}</span>",
                        unsafe_allow_html=True)
        smkt = st.segmented_control("시장", list(CODE_OF), default="한국 주식", selection_mode="single",
                                    key="search_mkt", label_visibility="collapsed") or "한국 주식"
        m = CODE_OF[smkt]
        # 치는 대로 바로 검색되는 입력칸 + 검색 버튼 (Streamlit 기본 입력칸은 엔터·포커스 해제 때만 반영됨)
        qev = p1ui(mode="searchbox", value=ss.get("search_q", ""), key="qbox", default=None,
                   placeholder="종목명이나 코드 (예: 삼성, 005930, AAPL, 비트)")
        if isinstance(qev, dict) and "q" in qev:
            ss.search_q = str(qev["q"])
        q = ss.get("search_q", "").strip()
    lst, ok = (load_listing() if m == "KR" else load_us_listing() if m == "US" else load_coin_listing())
    if q:
        ql = q.lower()
        hay = (lst["Name"].astype(str) + " " + lst["Code"].astype(str) + " " +
               lst.get("NameEng", pd.Series("", index=lst.index)).astype(str)).str.lower()
        hit = lst[hay.str.contains(re.escape(ql), regex=True)]
        # 이름이 검색어로 시작하는 종목을 앞으로
        hit = hit.assign(_s=~hit["Name"].astype(str).str.lower().str.startswith(ql)).sort_values("_s").drop(columns="_s")
        shown = hit.head(60)
    else:
        shown = lst.head(30)
    rows = []
    for _, r in shown.iterrows():
        sub = r.get("Market", "") if m == "KR" else (str(r.get("NameEng", ""))[:30] if m == "US" else "원화")
        rows.append({"n": str(r["Name"]), "c": str(r["Code"]), "sub": sub, "x": str(r.get("Market", "")),
                     "on": in_list(m, str(r["Code"]))})
    if q and m != "KR" and not any(rw["c"].upper() == q.upper() for rw in rows) and re.fullmatch(r"[A-Za-z0-9.\-]{1,12}", q):
        rows.insert(0, {"n": q.upper(), "c": q.upper(), "sub": "직접 입력한 코드", "x": "", "on": in_list(m, q.upper())})
    if q and m == "KR" and re.fullmatch(r"\d{6}", q) and not any(rw["c"] == q for rw in rows):
        rows.insert(0, {"n": q, "c": q, "sub": "직접 입력한 코드", "x": "KOSPI", "on": in_list(m, q)})
    st.caption(("검색 결과" if q else "검색어를 넣거나 아래에서 골라요") + " · ☆를 누르면 목록에 추가돼요"
               + ("" if ok else " · ⚠️ 전체 목록을 못 받아 주요 종목만 보여요"))
    ev = p1ui(mode="results", rows=rows, key=f"res_{m}", default=None, empty="검색 결과가 없어요.")
    if new_event(ev):
        i = ev.get("i", -1)
        if 0 <= i < len(rows):
            rw = rows[i]
            if ev["type"] == "star":
                toggle(m, rw["c"], rw["n"], rw["x"], bool(ev.get("on")))
                st.rerun()
            elif ev["type"] == "open":
                open_chart(m, rw["c"], rw["n"], rw["x"])
                st.rerun()
    st.stop()

# ================================================================ 화면 3: 차트
if "item" not in ss:
    go("list")
    st.rerun()
it = ss.item
mkt, code, name = MKT_OF[it["m"]], it["c"], it["n"]
market = it.get("x") or ("KOSPI" if it["m"] == "KR" else "")
with hrow("top_chart"):
    if st.button("←", key="back_chart", help="뒤로"):
        go(ss.prev_view if ss.prev_view != "chart" else "list")
        st.rerun()
    st.markdown(f"<span style='color:gray;font-size:12px'>{REV}</span>", unsafe_allow_html=True)
    on = in_list(it["m"], code)
    if st.button("★" if on else "☆", key="star_chart", help="관심목록에 추가/빼기"):
        toggle(it["m"], code, name, market, not on)
        st.rerun()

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
    overlays = st.multiselect("가격 위에 겹치기", ["볼린저밴드", "일목균형표", "VWAP 추세"], default=[])
    if "VWAP 추세" in overlays:                   # r16: 앵커드 VWAP ± k×ATR, n일 연속 + 거래량, 래칫
        st.caption("VWAP 추세: 기준선 = 전환된 날부터의 앵커드 VWAP, 버퍼 = k × ATR. 종가가 선을 n일 연속 넘고 "
                   "그날 거래량이 20일 평균 × m보다 많으면 전환. 상승 중엔 선이 위로만, 하락 중엔 아래로만 움직여요.")
        vc = st.columns(4)
        vt_k = vc[0].number_input("k (ATR 배수)", 0.0, 10.0, 1.0, 0.1, key="vt_k")
        vt_atr = vc[1].number_input("ATR 기간", 2, 100, 14, 1, key="vt_atr")
        vt_n = vc[2].number_input("n일 연속", 1, 20, 2, 1, key="vt_n")
        vt_m = vc[3].number_input("거래량 m배", 0.0, 10.0, 1.5, 0.1, key="vt_m")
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
vt_markers = None
if "VWAP 추세" in overlays:
    calc["vt"] = ind.vwap_trend(h, l, c, v, k=float(vt_k), atr_n=int(vt_atr), n=int(vt_n), m=float(vt_m))
    fl_ = calc["vt"]["flip"]
    vt_markers = [{"time": f"{d:%Y-%m-%d}", "position": "belowBar" if f > 0 else "aboveBar", "color": UP if f > 0 else DOWN,
                   "shape": "arrowUp" if f > 0 else "arrowDown", "text": "상승전환" if f > 0 else "하락전환"}
                  for d, f in fl_[fl_ != 0].items()]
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
        vol_ma=ind.sma(v, 20), log_y=log_y, up=UP, down=DOWN, prec=2 if mkt == "미국 주식" else PREC,
        markers=vt_markers, vtrend=calc.get("vt"))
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

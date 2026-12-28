"""TradingView Lightweight Charts(v5)로 그리는 주식 차트.

- 가격 차트와 보조지표 차트를 두 개로 나눠, 가격 차트 바로 아래에도 날짜축이 보이게 한다.
  두 차트는 확대·이동·십자선이 서로 따라 움직인다.
- 두 손가락 확대(핀치), +/- 버튼, '처음으로' 버튼.
- 데이터는 날짜 배열 하나 + 값 배열로 보내서(용량 절약) 브라우저에서 다시 조립한다.
"""
from __future__ import annotations

import json
import math

import pandas as pd

LWC_URL = "https://unpkg.com/lightweight-charts@5.3.0/dist/lightweight-charts.standalone.production.js"


def _vals(s: pd.Series, index: pd.Index, dec: int = 2) -> list:
    """index 순서에 맞춘 값 목록. 값이 없으면 None(차트에서 빈칸)."""
    out = []
    for v in s.reindex(index).tolist():
        if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
            out.append(None)
        else:
            r = round(float(v), dec)
            out.append(int(r) if r.is_integer() else r)
    return out


def build_html(df: pd.DataFrame, view_start, *, chart_type: str, mas: dict, ma_colors: dict,
               ma_width: dict | None = None, bb: pd.DataFrame | None, ich: pd.DataFrame | None,
               panels: list[str], lower: dict, vol_ma: pd.Series, log_y: bool, up: str, down: str,
               main_h: int = 420, pane_h: int = 140, prec: int | None = None,
               markers: list | None = None, focus: dict | None = None,
               vtrend: pd.DataFrame | None = None) -> tuple[str, int]:
    """차트 HTML과 전체 높이(px)를 돌려준다. df·지표는 전체 기간 데이터."""
    ix = df.index
    ma_width = ma_width or {}
    if prec is None:
        prec = 0 if df["Close"].median() >= 1000 else 2
    pd_ = prec                                           # 가격 소수점 자리 (큰 가격은 0자리로 용량 절약)
    overlays = [{"name": f"{n}이평" if isinstance(n, int) else str(n), "color": ma_colors[n], "width": ma_width.get(n, 1), "style": 0,
                 "vals": _vals(s, ix, pd_)} for n, s in mas.items()]
    if bb is not None:
        overlays += [{"name": "BB상단", "color": "#8e8e8e", "width": 1, "style": 1, "vals": _vals(bb["upper"], ix, pd_)},
                     {"name": "BB중심", "color": "#b0b0b0", "width": 1, "style": 2, "vals": _vals(bb["mid"], ix, pd_)},
                     {"name": "BB하단", "color": "#8e8e8e", "width": 1, "style": 1, "vals": _vals(bb["lower"], ix, pd_)}]
    if ich is not None:
        overlays += [{"name": "전환선", "color": "#d81b60", "width": 1, "style": 0, "vals": _vals(ich["tenkan"], ix, pd_)},
                     {"name": "기준선", "color": "#1e88e5", "width": 1, "style": 0, "vals": _vals(ich["kijun"], ix, pd_)},
                     {"name": "선행1", "color": "rgba(224,50,60,0.55)", "width": 1, "style": 0, "vals": _vals(ich["span_a"], ix, pd_)},
                     {"name": "선행2", "color": "rgba(47,111,214,0.55)", "width": 1, "style": 0, "vals": _vals(ich["span_b"], ix, pd_)}]
    if vtrend is not None:                           # VWAP 추세선: 상승 중 빨강, 하락 중 파랑 (r16)
        tr_ = vtrend["trend"].reindex(ix).fillna(0).astype(int).tolist()
        overlays += [{"name": "앵커VWAP", "color": "#9c27b0", "width": 1, "style": 2, "vals": _vals(vtrend["vwap"], ix, pd_)},
                     {"name": "VWAP추세", "color": "#444", "width": 2, "style": 0, "vals": _vals(vtrend["line"], ix, pd_),
                      "colors": [up if t > 0 else (down if t < 0 else None) for t in tr_]}]

    panes = []
    for p in panels:
        if p == "거래량":
            panes.append({"hist": {"vals": _vals(df["Volume"], ix, 0), "color": "candle"},
                          "lines": [{"color": "#555", "vals": _vals(vol_ma, ix, 0)}], "levels": [], "precision": 0})
        elif p == "RSI":
            panes.append({"lines": [{"color": "#7b1fa2", "vals": _vals(lower["RSI"], ix, 1)}],
                          "levels": [30, 70], "precision": 1})
        elif p == "MACD":
            m = lower["MACD"]
            panes.append({"hist": {"vals": _vals(m["hist"], ix, max(pd_, 2) if pd_ else 0), "color": "sign"},
                          "lines": [{"color": "#1565c0", "vals": _vals(m["macd"], ix, max(pd_, 2) if pd_ else 0)},
                                    {"color": "#ef6c00", "vals": _vals(m["signal"], ix, max(pd_, 2) if pd_ else 0)}],
                          "levels": [0], "precision": 2})
        elif p == "스토캐스틱":
            s = lower["스토캐스틱"]
            panes.append({"lines": [{"color": "#c62828", "vals": _vals(s["k"], ix, 1)},
                                    {"color": "#1565c0", "vals": _vals(s["d"], ix, 1)}],
                          "levels": [20, 80], "precision": 1})
        elif p == "OBV":
            panes.append({"lines": [{"color": "#00897b", "vals": _vals(lower["OBV"], ix, 0)}],
                          "levels": [], "precision": 0})

    payload = {
        "t": [d.strftime("%Y-%m-%d") for d in ix],
        "o": _vals(df["Open"], ix, pd_), "h": _vals(df["High"], ix, pd_), "l": _vals(df["Low"], ix, pd_),
        "c": _vals(df["Close"], ix, pd_),
        "candle": chart_type == "캔들", "overlays": overlays, "panes": panes, "logY": log_y,
        "up": up, "down": down, "prec": pd_, "markers": markers or [], "focus": focus, "from": pd.Timestamp(view_start).strftime("%Y-%m-%d"),
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    lower_h = (pane_h * len(panes) + 28) if panes else 0
    head_h = 78                                      # 차트 위 정보줄(버튼 + 범례) 높이
    total = main_h + head_h + lower_h

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{{margin:0;padding:0;background:#fff;font-family:-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}}
.box{{position:relative;width:100%}}
#top{{display:flex;flex-direction:column;height:{main_h + head_h}px}}
#head{{flex:none;padding:3px 6px 4px;border-bottom:1px solid #eee}}
#c1{{flex:1;min-height:0}} #c2{{height:{lower_h}px;border-top:1px solid #e3e3e3}}
#legend{{font-size:11px;line-height:1.45;color:#333;margin-top:3px}}
#legend b{{font-weight:600}} .u{{color:{up}}} .d{{color:{down}}}
#tools{{display:flex;gap:3px;justify-content:flex-end}}
#tools button{{min-width:34px;height:32px;font-size:17px;line-height:1;border:1px solid #ccc;border-radius:7px;
  background:#fff;color:#333;padding:0 8px}}
#tools button.txt{{font-size:12px}}
#hlband{{position:absolute;top:0;bottom:26px;background:rgba(255,214,0,.16);border-left:1px dashed #e0b400;
  border-right:1px dashed #e0b400;pointer-events:none;display:none;z-index:3}}
#hltag{{position:absolute;padding:1px 6px;border-radius:5px;background:#ffe14d;color:{down};font-size:12px;font-weight:700;
  box-shadow:0 0 0 2px #ffd000;transform:translate(-50%,-100%);pointer-events:none;display:none;white-space:nowrap;z-index:4}}
#err{{display:none;padding:16px;color:#c00;font-size:14px}}
</style></head><body>
<div id="top"><div id="head"><div id="tools"><button id="zout" type="button" aria-label="축소">−</button><button id="zin" type="button" aria-label="확대">+</button><button id="yr1" class="txt" type="button">1년</button><button id="all" class="txt" type="button">전체</button></div>
  <div id="legend"></div></div>
  <div class="box" id="c1"><div id="hlband"></div><div id="hltag"></div></div></div>
<div class="box"><div id="c2"></div></div>
<div id="err">차트 라이브러리를 불러오지 못했어요. 설정에서 '기존 차트'로 바꿔 보세요.</div>
<script src="{LWC_URL}"></script>
<script>
(function(){{
  if (!window.LightweightCharts) {{ document.getElementById('err').style.display='block'; return; }}
  const C = window.LightweightCharts, P = {data}, T = P.t, N = T.length;
  const lg = document.getElementById('legend');
  const base = () => ({{
    autoSize: true,
    layout: {{ background: {{ type: 'solid', color: '#ffffff' }}, textColor: '#333', fontSize: 11,
              panes: {{ separatorColor: '#e3e3e3', enableResize: true }} }},
    grid: {{ vertLines: {{ color: '#f3f3f3' }}, horzLines: {{ color: '#f3f3f3' }} }},
    rightPriceScale: {{ borderVisible: false, minimumWidth: 72 }},   // 두 차트의 세로축 폭을 맞춰 날짜 위치 정렬
    timeScale: {{ borderVisible: false, rightOffset: 3, minBarSpacing: 0.01 }},   // 전체 기간을 한 화면에 담을 수 있게 (기본값 0.5면 화면 폭만큼만 보임)
    crosshair: {{ mode: C.CrosshairMode.Normal }},
    localization: {{ locale: 'ko-KR', dateFormat: 'yyyy-MM-dd' }},
    handleScroll: {{ vertTouchDrag: false }},   // 세로로 쓸면 페이지가 스크롤되게
    handleScale: {{ pinch: true, mouseWheel: true }},
  }});
  // 값이 없는 날도 {{time}}으로 넣어서 모든 시리즈가 같은 날짜 칸을 갖게 한다 (두 차트 정렬용)
  const series = vals => vals.map((v, i) => v == null ? {{ time: T[i] }} : {{ time: T[i], value: v }});
  const intFmt = {{ type: 'price', precision: P.prec, minMove: Math.pow(10, -P.prec) }};   // 가격 표시 형식
  const lineOpt = (color, extra) => Object.assign({{ color, lineWidth: 1, priceLineVisible: false,
      lastValueVisible: false, crosshairMarkerVisible: false }}, extra || {{}});

  // ── 가격 차트 (바로 아래에 날짜축)
  const ch1 = C.createChart(document.getElementById('c1'), base());
  const main = P.candle
    ? ch1.addSeries(C.CandlestickSeries, {{ upColor: P.up, downColor: P.down, borderUpColor: P.up,
        borderDownColor: P.down, wickUpColor: P.up, wickDownColor: P.down, priceFormat: intFmt }})
    : ch1.addSeries(C.LineSeries, {{ color: '#222', lineWidth: 2, priceFormat: intFmt }});
  main.setData(P.candle
    ? T.map((t, i) => ({{ time: t, open: P.o[i], high: P.h[i], low: P.l[i], close: P.c[i] }}))
    : series(P.c));
  if (P.logY) main.priceScale().applyOptions({{ mode: C.PriceScaleMode.Logarithmic }});
  if (P.markers.length && C.createSeriesMarkers) C.createSeriesMarkers(main, P.markers);   // 시뮬레이션 매수·매도 표시
  P.overlays.forEach(o => ch1.addSeries(C.LineSeries,
      lineOpt(o.color, {{ lineStyle: o.style, lineWidth: o.width || 1, priceFormat: intFmt }})).setData(o.colors
        ? o.vals.map((v, i) => v == null ? {{ time: T[i] }} : (o.colors[i] ? {{ time: T[i], value: v, color: o.colors[i] }} : {{ time: T[i], value: v }}))
        : series(o.vals)));

  // ── 보조지표 차트 (패널마다 한 칸)
  let ch2 = null, anchor = null, anchorVals = null;
  if (P.panes.length) {{
    ch2 = C.createChart(document.getElementById('c2'), base());
    P.panes.forEach((p, k) => {{
      const fmt = {{ type: 'price', precision: p.precision, minMove: Math.pow(10, -p.precision) }};
      let first = null, firstVals = null;
      if (p.hist) {{
        const hs = ch2.addSeries(C.HistogramSeries, {{ priceFormat: fmt, priceLineVisible: false, lastValueVisible: false }}, k);
        hs.setData(p.hist.vals.map((v, i) => v == null ? {{ time: T[i] }} : {{ time: T[i], value: v,
          color: p.hist.color === 'sign' ? (v >= 0 ? P.up : P.down) : (P.c[i] >= P.o[i] ? P.up : P.down) }}));
        first = hs; firstVals = p.hist.vals;
      }}
      p.lines.forEach(l => {{
        const s = ch2.addSeries(C.LineSeries, lineOpt(l.color, {{ priceFormat: fmt, lastValueVisible: true }}), k);
        s.setData(series(l.vals)); if (!first) {{ first = s; firstVals = l.vals; }}
      }});
      if (first) p.levels.forEach(v => first.createPriceLine({{ price: v, color: '#aaa', lineWidth: 1,
          lineStyle: C.LineStyle.Dashed, axisLabelVisible: false }}));
      if (k === 0) {{ anchor = first; anchorVals = firstVals; }}
    }});
  }}

  // ── 두 차트 확대·이동 맞추기
  let busy = false;
  const link = (a, b) => a.timeScale().subscribeVisibleLogicalRangeChange(r => {{
    if (busy || !r) return; busy = true; b.timeScale().setVisibleLogicalRange(r); busy = false;
  }});
  if (ch2) {{ link(ch1, ch2); link(ch2, ch1); }}

  // ── 처음 기간, +/- 버튼
  const syncNow = () => {{ if (ch2) {{ const r = ch1.timeScale().getVisibleLogicalRange(); if (r) ch2.timeScale().setVisibleLogicalRange(r); }} }};
  const showRange = () => {{
    try {{ ch1.timeScale().setVisibleRange({{ from: P.from, to: T[N - 1] }}); }}   // 처음: 최근 1년
    catch (e) {{ ch1.timeScale().fitContent(); }}
    syncNow();
  }};
  const zoom = f => {{
    const ts = ch1.timeScale(), r = ts.getVisibleLogicalRange(); if (!r) return;
    const right = r.to, w = Math.max((r.to - r.from) * f, 5);   // 오른쪽(최근) 끝을 기준으로 확대·축소
    ts.setVisibleLogicalRange({{ from: right - w, to: right }}); syncNow();
  }};
  // ── 거래 내역에서 고른 거래: 그 구간으로 이동 + 매수~매도 구간 옅은 노랑, 매도 글자 노란 음영
  const F = P.focus;
  const placeHL = () => {{
    if (!F) return;
    const band = document.getElementById('hlband'), tag = document.getElementById('hltag'), ts = ch1.timeScale();
    const xb = ts.timeToCoordinate(F.buy), xs = ts.timeToCoordinate(F.sell);
    if (xb != null && xs != null) {{
      band.style.display = 'block'; band.style.left = Math.min(xb, xs) + 'px'; band.style.width = Math.max(Math.abs(xs - xb), 2) + 'px';
    }} else band.style.display = 'none';
    const i = idx0.get(F.sell), y = i == null ? null : main.priceToCoordinate(P.h[i]);
    if (xs != null && y != null) {{
      tag.style.display = 'block'; tag.textContent = F.text; tag.style.left = xs + 'px'; tag.style.top = Math.max(y - 22, 18) + 'px';
    }} else tag.style.display = 'none';
  }};
  const idx0 = new Map(T.map((t, i) => [t, i]));
  const showFocus = () => {{
    const ib = idx0.get(F.buy), is_ = idx0.get(F.sell);
    if (ib == null || is_ == null) {{ showRange(); return; }}
    const pad = Math.max(Math.round((is_ - ib) * 0.6), 30);
    ch1.timeScale().setVisibleLogicalRange({{ from: ib - pad, to: is_ + pad }}); syncNow();
  }};
  if (F) {{
    showFocus();
    ch1.timeScale().subscribeVisibleLogicalRangeChange(() => requestAnimationFrame(placeHL));
    new ResizeObserver(() => requestAnimationFrame(placeHL)).observe(document.getElementById('c1'));
    setTimeout(placeHL, 60); setTimeout(placeHL, 400);
  }} else showRange();
  document.getElementById('yr1').addEventListener('click', showRange);
  document.getElementById('all').addEventListener('click', () => {{ ch1.timeScale().fitContent(); syncNow(); }});
  document.getElementById('zin').addEventListener('click', () => zoom(0.6));
  document.getElementById('zout').addEventListener('click', () => zoom(1 / 0.6));

  // ── 범례 + 두 차트 십자선 맞추기
  const idx = new Map(T.map((t, i) => [t, i]));
  const n0 = v => v == null ? '-' : v.toLocaleString('ko-KR', {{ minimumFractionDigits: P.prec, maximumFractionDigits: P.prec }});
  const toKey = t => (t && typeof t === 'object')
    ? t.year + '-' + String(t.month).padStart(2, '0') + '-' + String(t.day).padStart(2, '0') : t;
  function draw(i) {{
    if (i == null) i = N - 1;
    const prev = i > 0 ? P.c[i - 1] : P.o[i], ch = (P.c[i] / prev - 1) * 100, cls = ch >= 0 ? 'u' : 'd';
    let h = '<b>' + T[i] + '</b> 시 ' + n0(P.o[i]) + ' 고 ' + n0(P.h[i]) + ' 저 ' + n0(P.l[i]) +
            ' 종 <b class="' + cls + '">' + n0(P.c[i]) + ' (' + (ch >= 0 ? '+' : '') + ch.toFixed(2) + '%)</b>';
    const parts = P.overlays.filter(o => o.vals[i] != null)
      .map(o => '<span style="color:' + ((o.colors && o.colors[i]) || o.color) + '">' + o.name +
        (o.colors ? (o.colors[i] === P.up ? '↑' : '↓') : '') + ' ' + n0(o.vals[i]) + '</span>');
    if (parts.length) h += '<br>' + parts.join(' · ');
    lg.innerHTML = h;
  }}
  draw(null);
  let xbusy = false;   // 한쪽 십자선을 옮기면 다른 쪽 이벤트가 다시 불려 무한 반복되는 것 방지
  ch1.subscribeCrosshairMove(p => {{
    if (xbusy) return; xbusy = true;
    const i = p && p.time != null ? idx.get(toKey(p.time)) : undefined; draw(i);
    if (ch2 && anchor) {{
      if (i != null && anchorVals[i] != null) ch2.setCrosshairPosition(anchorVals[i], T[i], anchor);
      else ch2.clearCrosshairPosition();
    }}
    xbusy = false;
  }});
  if (ch2) ch2.subscribeCrosshairMove(p => {{
    if (xbusy) return; xbusy = true;
    const i = p && p.time != null ? idx.get(toKey(p.time)) : undefined; draw(i);
    if (i != null && P.c[i] != null) ch1.setCrosshairPosition(P.c[i], T[i], main);
    else ch1.clearCrosshairPosition();
    xbusy = false;
  }});
}})();
</script></body></html>"""
    return html, total

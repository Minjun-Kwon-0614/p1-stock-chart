"""TradingView Lightweight Charts(v5)로 그리는 주식 차트.

Plotly는 휴대폰 두 손가락 확대(핀치 줌)를 지원하지 않아서, 핀치·드래그·관성 스크롤을
기본 지원하는 Lightweight Charts를 Streamlit 컴포넌트(HTML)로 넣는다.
"""
from __future__ import annotations

import json
import math

import pandas as pd

LWC_URL = "https://unpkg.com/lightweight-charts@5.3.0/dist/lightweight-charts.standalone.production.js"


def _t(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _line(s: pd.Series) -> list[dict]:
    return [{"time": _t(i), "value": round(float(v), 4)} for i, v in s.items()
            if v is not None and not (isinstance(v, float) and math.isnan(v)) and pd.notna(v)]


def build_html(df: pd.DataFrame, view_start, *, chart_type: str, mas: dict, ma_colors: dict, ma_width: dict | None = None,
               bb: pd.DataFrame | None, ich: pd.DataFrame | None, panels: list[str], lower: dict,
               vol_ma: pd.Series, log_y: bool, up: str, down: str, height: int) -> str:
    """차트 HTML 한 덩어리를 만든다. df·지표는 앞쪽 여유 구간까지 포함한 전체 데이터."""
    ohlc = [{"time": _t(i), "open": float(r.Open), "high": float(r.High), "low": float(r.Low),
             "close": float(r.Close)} for i, r in df.iterrows()]
    vols = [{"time": _t(i), "value": float(r.Volume), "color": up if r.Close >= r.Open else down}
            for i, r in df.iterrows()]

    ma_width = ma_width or {}
    overlays = [{"name": f"{n}이평", "color": ma_colors[n], "data": _line(s), "style": 0,
                 "width": ma_width.get(n, 1)} for n, s in mas.items()]
    if bb is not None:
        overlays += [{"name": "BB상단", "color": "#8e8e8e", "data": _line(bb["upper"]), "style": 1},
                     {"name": "BB중심", "color": "#b0b0b0", "data": _line(bb["mid"]), "style": 2},
                     {"name": "BB하단", "color": "#8e8e8e", "data": _line(bb["lower"]), "style": 1}]
    if ich is not None:
        overlays += [{"name": "전환선", "color": "#d81b60", "data": _line(ich["tenkan"]), "style": 0},
                     {"name": "기준선", "color": "#1e88e5", "data": _line(ich["kijun"]), "style": 0},
                     {"name": "선행1", "color": "rgba(224,50,60,0.55)", "data": _line(ich["span_a"]), "style": 0},
                     {"name": "선행2", "color": "rgba(47,111,214,0.55)", "data": _line(ich["span_b"]), "style": 0}]

    pane_specs = []
    for p in panels:
        if p == "거래량":
            pane_specs.append({"title": "거래량", "hist": vols, "lines": [
                {"name": "20평균", "color": "#555", "data": _line(vol_ma)}], "levels": [], "precision": 0})
        elif p == "RSI":
            pane_specs.append({"title": "RSI(14)", "lines": [
                {"name": "RSI", "color": "#7b1fa2", "data": _line(lower["RSI"])}], "levels": [30, 70], "precision": 1})
        elif p == "MACD":
            m = lower["MACD"]
            hist = [{"time": d["time"], "value": d["value"], "color": up if d["value"] >= 0 else down}
                    for d in _line(m["hist"])]
            pane_specs.append({"title": "MACD(12,26,9)", "hist": hist, "lines": [
                {"name": "MACD", "color": "#1565c0", "data": _line(m["macd"])},
                {"name": "시그널", "color": "#ef6c00", "data": _line(m["signal"])}], "levels": [0], "precision": 2})
        elif p == "스토캐스틱":
            s = lower["스토캐스틱"]
            pane_specs.append({"title": "스토캐스틱(14,3,3)", "lines": [
                {"name": "%K", "color": "#c62828", "data": _line(s["k"])},
                {"name": "%D", "color": "#1565c0", "data": _line(s["d"])}], "levels": [20, 80], "precision": 1})
        elif p == "OBV":
            pane_specs.append({"title": "OBV", "lines": [
                {"name": "OBV", "color": "#00897b", "data": _line(lower["OBV"])}], "levels": [], "precision": 0})

    payload = {
        "ohlc": ohlc, "candle": chart_type == "캔들", "overlays": overlays, "panes": pane_specs,
        "logY": log_y, "up": up, "down": down, "from": _t(view_start), "to": ohlc[-1]["time"],
    }
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{{margin:0;padding:0;background:#fff;font-family:-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}}
#wrap{{position:relative;width:100%;height:{height}px}}
#c{{position:absolute;inset:0}}
#legend{{position:absolute;left:6px;top:4px;z-index:5;font-size:11px;line-height:1.45;color:#333;pointer-events:none;
  background:rgba(255,255,255,.85);padding:2px 5px;border-radius:4px;max-width:calc(100% - 150px)}}
#legend b{{font-weight:600}} .u{{color:{up}}} .d{{color:{down}}}
#err{{display:none;padding:16px;color:#c00;font-size:14px}}
#reset{{position:absolute;right:58px;top:4px;z-index:6;font-size:12px;padding:4px 8px;border:1px solid #ccc;
  border-radius:6px;background:#fff;color:#333}}
</style></head><body>
<div id="wrap"><div id="c"></div><div id="legend"></div><button id="reset" type="button">기간 처음으로</button></div>
<div id="err">차트 라이브러리를 불러오지 못했어요. 설정에서 '기존 차트'로 바꿔 보세요.</div>
<script src="{LWC_URL}"></script>
<script>
(function(){{
  if (!window.LightweightCharts) {{ document.getElementById('err').style.display='block'; return; }}
  const C = window.LightweightCharts, P = {data};
  const el = document.getElementById('c'), lg = document.getElementById('legend');
  const chart = C.createChart(el, {{
    autoSize: true,
    layout: {{ background: {{ type: 'solid', color: '#ffffff' }}, textColor: '#333', fontSize: 11,
              panes: {{ separatorColor: '#e3e3e3', enableResize: true }} }},
    grid: {{ vertLines: {{ color: '#f3f3f3' }}, horzLines: {{ color: '#f3f3f3' }} }},
    rightPriceScale: {{ borderVisible: false }},
    timeScale: {{ borderVisible: false, rightOffset: 3, minBarSpacing: 0.5 }},
    crosshair: {{ mode: C.CrosshairMode.Normal }},
    localization: {{ locale: 'ko-KR', dateFormat: 'yyyy-MM-dd' }},
    handleScroll: {{ vertTouchDrag: false }},   // 세로로 쓸면 페이지가 스크롤되게
    handleScale: {{ pinch: true, mouseWheel: true }},
  }});
  const intFmt = {{ type: 'price', precision: 0, minMove: 1 }};
  const lineOpt = (color, extra) => Object.assign({{ color, lineWidth: 1, priceLineVisible: false,
      lastValueVisible: false, crosshairMarkerVisible: false }}, extra || {{}});

  // 가격 패널
  const main = P.candle
    ? chart.addSeries(C.CandlestickSeries, {{ upColor: P.up, downColor: P.down, borderUpColor: P.up,
        borderDownColor: P.down, wickUpColor: P.up, wickDownColor: P.down, priceFormat: intFmt }}, 0)
    : chart.addSeries(C.LineSeries, {{ color: '#222', lineWidth: 2, priceFormat: intFmt }}, 0);
  main.setData(P.candle ? P.ohlc : P.ohlc.map(b => ({{ time: b.time, value: b.close }})));
  if (P.logY) main.priceScale().applyOptions({{ mode: C.PriceScaleMode.Logarithmic }});
  const ov = P.overlays.map(o => {{
    const s = chart.addSeries(C.LineSeries, lineOpt(o.color, {{ lineStyle: o.style, lineWidth: o.width || 1, priceFormat: intFmt }}), 0);
    s.setData(o.data); return {{ s, o }};
  }});

  // 아래 패널들
  P.panes.forEach((p, k) => {{
    const idx = k + 1, fmt = {{ type: 'price', precision: p.precision, minMove: Math.pow(10, -p.precision) }};
    let first = null;
    if (p.hist) {{
      first = chart.addSeries(C.HistogramSeries, {{ priceFormat: fmt, priceLineVisible: false, lastValueVisible: false }}, idx);
      first.setData(p.hist);
    }}
    p.lines.forEach(l => {{
      const s = chart.addSeries(C.LineSeries, lineOpt(l.color, {{ priceFormat: fmt, lastValueVisible: true }}), idx);
      s.setData(l.data); if (!first) first = s;
    }});
    if (first) p.levels.forEach(v => first.createPriceLine({{ price: v, color: '#aaa', lineWidth: 1,
        lineStyle: C.LineStyle.Dashed, axisLabelVisible: false }}));
  }});
  const panes = chart.panes();
  panes.forEach((pn, i) => pn.setStretchFactor(i === 0 ? 3 : 1));

  // 처음 보여줄 기간
  const showRange = () => {{
    try {{ chart.timeScale().setVisibleRange({{ from: P.from, to: P.to }}); }}
    catch (e) {{ chart.timeScale().fitContent(); }}
  }};
  showRange();
  document.getElementById('reset').addEventListener('click', showRange);

  // 범례: 손가락을 댄 날짜의 값 (안 대면 마지막 날짜)
  const byTime = new Map(P.ohlc.map((b, i) => [b.time, i]));
  const n0 = v => Math.round(v).toLocaleString('ko-KR');
  function draw(time) {{
    if (time && typeof time === 'object') time = time.year + '-' + String(time.month).padStart(2,'0') + '-' + String(time.day).padStart(2,'0');
    const i = byTime.has(time) ? byTime.get(time) : P.ohlc.length - 1, b = P.ohlc[i];
    const prev = i > 0 ? P.ohlc[i - 1].close : b.open, ch = (b.close / prev - 1) * 100;
    const cls = ch >= 0 ? 'u' : 'd';
    let h = '<b>' + b.time + '</b> 시 ' + n0(b.open) + ' 고 ' + n0(b.high) + ' 저 ' + n0(b.low) +
            ' 종 <b class="' + cls + '">' + n0(b.close) + ' (' + (ch >= 0 ? '+' : '') + ch.toFixed(2) + '%)</b>';
    const parts = ov.map(({{ o }}) => {{
      const pt = o.data.find(d => d.time === b.time);
      return pt ? '<span style="color:' + o.color + '">' + o.name + ' ' + n0(pt.value) + '</span>' : '';
    }}).filter(Boolean);
    if (parts.length) h += '<br>' + parts.join(' · ');
    lg.innerHTML = h;
  }}
  draw(null);
  chart.subscribeCrosshairMove(param => draw(param && param.time ? param.time : null));
}})();
</script></body></html>"""

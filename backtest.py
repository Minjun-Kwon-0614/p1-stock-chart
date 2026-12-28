"""시뮬레이션(백테스트) 엔진 — 기법 카드 하나를 한 종목의 일봉에 돌려 본다.

규칙 (결과를 실제보다 좋게 만들지 않기 위한 약속)
- 매수·매도 조건은 그날 '종가'까지의 정보로만 판단하고, 체결은 '다음 거래일' 시가(또는 종가)
- 손절·익절은 보유 중 그날 저가·고가가 가격에 닿으면 그 가격에 체결 (시가가 이미 넘었으면 시가)
  같은 날 손절·익절이 둘 다 닿으면 손절이 먼저 일어났다고 본다 (보수적으로)
- 수수료는 사고팔 때 모두, 세금은 팔 때만, 슬리피지는 불리한 쪽으로
- 한 번에 한 포지션만 (매수 → 매도 → 다시 매수)
"""
from __future__ import annotations

import math
import uuid

import numpy as np
import pandas as pd

import indicators as ind

# ---------------------------------------------------------------- 조건 블록
# type: (이름, [(파라미터, 라벨, 기본값, 최소, 최대, 단계)], 설명 틀)
BLOCKS = {
    "ma_cross_up":   ("종가가 이평선 위로 돌파", [("n", "이평선(일)", 224, 2, 1000, 1)], "종가가 {n}일선을 위로 돌파"),
    "ma_cross_down": ("종가가 이평선 아래로 이탈", [("n", "이평선(일)", 20, 2, 1000, 1)], "종가가 {n}일선을 아래로 이탈"),
    "above_ma":      ("종가가 이평선 위에 있음", [("n", "이평선(일)", 60, 2, 1000, 1)], "종가가 {n}일선 위"),
    "below_ma":      ("종가가 이평선 아래에 있음", [("n", "이평선(일)", 60, 2, 1000, 1)], "종가가 {n}일선 아래"),
    "golden":        ("골든크로스 (단기선이 장기선 위로)", [("a", "단기(일)", 5, 2, 500, 1), ("b", "장기(일)", 20, 3, 1000, 1)],
                      "{a}일선이 {b}일선을 위로 돌파"),
    "dead":          ("데드크로스 (단기선이 장기선 아래로)", [("a", "단기(일)", 5, 2, 500, 1), ("b", "장기(일)", 20, 3, 1000, 1)],
                      "{a}일선이 {b}일선을 아래로 돌파"),
    "rsi_below":     ("RSI가 기준 이하", [("x", "기준", 30, 1, 99, 1), ("n", "RSI 기간", 14, 2, 100, 1)], "RSI({n}) ≤ {x}"),
    "rsi_above":     ("RSI가 기준 이상", [("x", "기준", 70, 1, 99, 1), ("n", "RSI 기간", 14, 2, 100, 1)], "RSI({n}) ≥ {x}"),
    "rsi_up":        ("RSI가 기준을 위로 돌파", [("x", "기준", 30, 1, 99, 1), ("n", "RSI 기간", 14, 2, 100, 1)], "RSI({n})가 {x}를 위로 돌파"),
    "macd_golden":   ("MACD가 시그널 위로 돌파", [], "MACD 골든크로스"),
    "macd_dead":     ("MACD가 시그널 아래로 돌파", [], "MACD 데드크로스"),
    "vol_spike":     ("거래량 급증", [("k", "평균의 몇 배", 3.0, 1.1, 50.0, 0.1), ("n", "평균 기간(일)", 20, 2, 250, 1)],
                      "거래량 ≥ {n}일 평균의 {k}배"),
    "new_high":      ("N일 신고가 돌파", [("n", "기간(일)", 52 * 5, 5, 1000, 1)], "종가가 직전 {n}일 최고가 돌파"),
    "new_low":       ("N일 신저가 이탈", [("n", "기간(일)", 20, 5, 1000, 1)], "종가가 직전 {n}일 최저가 이탈"),
    "chg_up":        ("하루 상승률 이상", [("x", "상승률(%)", 5.0, 0.1, 30.0, 0.1)], "하루 +{x}% 이상 상승"),
    "chg_down":      ("하루 하락률 이상", [("x", "하락률(%)", 5.0, 0.1, 30.0, 0.1)], "하루 −{x}% 이상 하락"),
    # r21: 기본 기법용 보조지표 블록
    "rsi_down":      ("RSI가 기준을 아래로 돌파", [("x", "기준", 70, 1, 99, 1), ("n", "RSI 기간", 14, 2, 100, 1)], "RSI({n})가 {x}를 아래로 돌파"),
    "bb_below":      ("종가가 볼린저 하단 아래", [("n", "기간", 20, 5, 200, 1), ("k", "표준편차 배수", 2.0, 0.5, 5.0, 0.1)],
                      "종가가 볼린저({n}, {k}) 하단 아래"),
    "bb_mid_up":     ("종가가 볼린저 중심선 위로 돌파", [("n", "기간", 20, 5, 200, 1)], "종가가 볼린저 중심선({n}일선) 위로 돌파"),
    "bb_above":      ("종가가 볼린저 상단 위", [("n", "기간", 20, 5, 200, 1), ("k", "표준편차 배수", 2.0, 0.5, 5.0, 0.1)],
                      "종가가 볼린저({n}, {k}) 상단 위"),
    "stoch_up":      ("스토캐스틱 %K가 기준을 위로 돌파", [("x", "기준", 20, 1, 99, 1), ("n", "기간", 14, 2, 100, 1)],
                      "스토캐스틱({n}) %K가 {x}를 위로 돌파"),
    "stoch_down":    ("스토캐스틱 %K가 기준을 아래로 돌파", [("x", "기준", 80, 1, 99, 1), ("n", "기간", 14, 2, 100, 1)],
                      "스토캐스틱({n}) %K가 {x}를 아래로 돌파"),
    "ich_golden":    ("일목 전환선이 기준선 위로 돌파 (호전)", [], "일목 전환선이 기준선을 위로 돌파"),
    "ich_dead":      ("일목 전환선이 기준선 아래로 돌파 (역전)", [], "일목 전환선이 기준선을 아래로 돌파"),
    "cci_up":        ("CCI가 기준을 위로 돌파", [("x", "기준", -100, -300, 300, 10), ("n", "기간", 20, 5, 100, 1)],
                      "CCI({n})가 {x}를 위로 돌파"),
    "cci_down":      ("CCI가 기준을 아래로 돌파", [("x", "기준", 100, -300, 300, 10), ("n", "기간", 20, 5, 100, 1)],
                      "CCI({n})가 {x}를 아래로 돌파"),
    "wr_up":         ("윌리엄스 %R이 기준을 위로 돌파", [("x", "기준", -80, -99, -1, 1), ("n", "기간", 14, 2, 100, 1)],
                      "윌리엄스 %R({n})이 {x}를 위로 돌파"),
    "wr_down":       ("윌리엄스 %R이 기준을 아래로 돌파", [("x", "기준", -20, -99, -1, 1), ("n", "기간", 14, 2, 100, 1)],
                      "윌리엄스 %R({n})이 {x}를 아래로 돌파"),
    "sar_up":        ("파라볼릭 SAR 상승 전환", [], "파라볼릭 SAR 상승 전환 (0.02/0.2)"),
    "sar_down":      ("파라볼릭 SAR 하락 전환", [], "파라볼릭 SAR 하락 전환 (0.02/0.2)"),
    # VWAP 추세 (r17): 앵커드 VWAP ± k×ATR, n일 연속 + 거래량 m배, 래칫 — indicators.vwap_trend
    "vt_up":         ("VWAP 추세가 상승 중", [("k", "버퍼 ATR 배수", 1.0, 0.0, 10.0, 0.1), ("a", "ATR 기간", 14, 2, 100, 1), ("n", "연속 일수", 2, 1, 20, 1), ("m", "거래량 배수(0=안 씀)", 1.5, 0.0, 10.0, 0.1)], "VWAP 추세 상승 중 (k{k}·ATR{a}·{n}일·거래량{m}배)"),
    "vt_down":       ("VWAP 추세가 하락 중", [("k", "버퍼 ATR 배수", 1.0, 0.0, 10.0, 0.1), ("a", "ATR 기간", 14, 2, 100, 1), ("n", "연속 일수", 2, 1, 20, 1), ("m", "거래량 배수(0=안 씀)", 1.5, 0.0, 10.0, 0.1)], "VWAP 추세 하락 중 (k{k}·ATR{a}·{n}일·거래량{m}배)"),
    "vt_flip_up":    ("VWAP 추세 상승 전환", [("k", "버퍼 ATR 배수", 1.0, 0.0, 10.0, 0.1), ("a", "ATR 기간", 14, 2, 100, 1), ("n", "연속 일수", 2, 1, 20, 1), ("m", "거래량 배수(0=안 씀)", 1.5, 0.0, 10.0, 0.1)], "VWAP 추세 상승 전환 (k{k}·ATR{a}·{n}일·거래량{m}배)"),
    "vt_flip_down":  ("VWAP 추세 하락 전환", [("k", "버퍼 ATR 배수", 1.0, 0.0, 10.0, 0.1), ("a", "ATR 기간", 14, 2, 100, 1), ("n", "연속 일수", 2, 1, 20, 1), ("m", "거래량 배수(0=안 씀)", 1.5, 0.0, 10.0, 0.1)], "VWAP 추세 하락 전환 (k{k}·ATR{a}·{n}일·거래량{m}배)"),
    "ymgp":          ("역매공파 신호 (종목검색과 같은 기준)", [("k", "매집봉 거래량(배)", 3.0, 1.1, 20.0, 0.1), ("d", "파란점선 돌파 며칠 안", 5, 1, 20, 1), ("q", "맞아야 할 개수(4개 중)", 4, 1, 4, 1)],
                      "역매공파 {q}가지 이상 처음 맞은 날 (거래량 {k}배 · 돌파 {d}일 안)"),
}
VT_TYPES = ("vt_up", "vt_down", "vt_flip_up", "vt_flip_down")


def vt_params(c: dict) -> dict:
    return dict(k=float(c.get("k", 1.0)), atr_n=int(c.get("a", 14)), n=int(c.get("n", 2)), m=float(c.get("m", 1.5)))

# ---------------------------------------------------------------- 기본 기법 (r21)
# 보조지표 하나씩만 쓰는 대표 기법 10개 (교과서 기본값). 안전장치 없음, 다음 날 시가·전액, 비용 기본값.
BASE_PRESETS = {
    "b1": {
        "name": "기법1 · 골든크로스 (50/200일선)", "group": "base", "tbd": False,
        "desc": ["보조지표: 이동평균선 (가장 널리 알려진 추세 신호)", "매수: 50일선이 200일선을 위로 돌파(골든크로스) / 매도: 아래로 돌파(데드크로스)", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b1b0", "type": 'golden', "a": 50, "b": 200}]},
            "sell": {"logic": "or", "conds": [{"id": "b1s0", "type": 'dead', "a": 50, "b": 200}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b2": {
        "name": "기법2 · RSI 30/70", "group": "base", "tbd": False,
        "desc": ["보조지표: RSI 14일 (Wilder)", "매수: RSI(14)가 30(과매도)을 위로 돌파 / 매도: RSI가 70(과매수)을 아래로 돌파", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b2b0", "type": 'rsi_up', "x": 30, "n": 14}]},
            "sell": {"logic": "or", "conds": [{"id": "b2s0", "type": 'rsi_down', "x": 70, "n": 14}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b3": {
        "name": "기법3 · MACD 시그널 교차", "group": "base", "tbd": False,
        "desc": ["보조지표: MACD 12·26·9 (Appel)", "매수: MACD선이 시그널선을 위로 돌파 / 매도: 아래로 돌파", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b3b0", "type": 'macd_golden'}]},
            "sell": {"logic": "or", "conds": [{"id": "b3s0", "type": 'macd_dead'}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b4": {
        "name": "기법4 · 볼린저밴드 하단 반등", "group": "base", "tbd": False,
        "desc": ["보조지표: 볼린저밴드 20일 ±2표준편차 (Bollinger)", "매수: 종가가 하단 밴드 아래로 내려가면 / 매도: 종가가 중심선(20일선) 위로 돌아오면", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b4b0", "type": 'bb_below', "n": 20, "k": 2.0}]},
            "sell": {"logic": "or", "conds": [{"id": "b4s0", "type": 'bb_mid_up', "n": 20}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b5": {
        "name": "기법5 · 스토캐스틱 20/80", "group": "base", "tbd": False,
        "desc": ["보조지표: 슬로우 스토캐스틱 14·3·3 (Lane)", "매수: %K가 20(과매도)을 위로 돌파 / 매도: %K가 80(과매수)을 아래로 돌파", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b5b0", "type": 'stoch_up', "x": 20, "n": 14}]},
            "sell": {"logic": "or", "conds": [{"id": "b5s0", "type": 'stoch_down', "x": 80, "n": 14}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b6": {
        "name": "기법6 · 일목균형표 전환선·기준선", "group": "base", "tbd": False,
        "desc": ["보조지표: 일목균형표 9·26·52", "매수: 전환선이 기준선을 위로 돌파(호전) / 매도: 아래로 돌파(역전)", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b6b0", "type": 'ich_golden'}]},
            "sell": {"logic": "or", "conds": [{"id": "b6s0", "type": 'ich_dead'}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b7": {
        "name": "기법7 · 터틀 (20일 돌파 / 10일 이탈)", "group": "base", "tbd": False,
        "desc": ["보조지표: 돈치안 채널 (터틀 트레이딩 시스템 1)", "매수: 종가가 직전 20일 최고가 돌파 / 매도: 종가가 직전 10일 최저가 이탈", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b7b0", "type": 'new_high', "n": 20}]},
            "sell": {"logic": "or", "conds": [{"id": "b7s0", "type": 'new_low', "n": 10}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b8": {
        "name": "기법8 · 파라볼릭 SAR", "group": "base", "tbd": False,
        "desc": ["보조지표: 파라볼릭 SAR 0.02·0.2 (Wilder)", "매수: SAR이 상승으로 전환(가격이 SAR 위로) / 매도: 하락으로 전환", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b8b0", "type": 'sar_up'}]},
            "sell": {"logic": "or", "conds": [{"id": "b8s0", "type": 'sar_down'}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b9": {
        "name": "기법9 · CCI ±100", "group": "base", "tbd": False,
        "desc": ["보조지표: CCI 20일 (Lambert)", "매수: CCI가 −100을 위로 돌파 / 매도: CCI가 +100을 아래로 돌파", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b9b0", "type": 'cci_up', "x": -100, "n": 20}]},
            "sell": {"logic": "or", "conds": [{"id": "b9s0", "type": 'cci_down', "x": 100, "n": 20}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "b10": {
        "name": "기법10 · 윌리엄스 %R −80/−20", "group": "base", "tbd": False,
        "desc": ["보조지표: 윌리엄스 %R 14일 (Larry Williams)", "매수: %R이 −80(과매도)을 위로 돌파 / 매도: %R이 −20(과매수)을 아래로 돌파", "안전장치 없음 · 다음 날 시가에 전액 매수·매도 (기본 기법 비교용)"],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "b10b0", "type": 'wr_up', "x": -80, "n": 14}]},
            "sell": {"logic": "or", "conds": [{"id": "b10s0", "type": 'wr_down', "x": -20, "n": 14}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
}

# ---------------------------------------------------------------- 내 기법 (통째로 정해진 기법)
# 기법 화면에서 '기법 종류'로 고르면, 매수·매도 조건·안전장치·매매 설정이 모두 여기 정의대로 적용된다.
# 규칙을 정하면 strategy 안의 조건·설정을 채우고 tbd를 False로 바꾼다.
PRESETS = {
    "my1": {
        "name": "기법1",
        "tbd": False,
        "desc": [
            "장기 추세 + 52주 신고가 돌파 (2026-12-06 첫 버전)",
            "매수: 종가가 224일선 위에 있고, 그날 종가가 직전 250거래일(약 52주) 최고가를 돌파하면 → 다음 날 시가에 전액 매수",
            "매도: 종가가 60일선 아래로 내려가면 → 다음 날 시가에 매도",
            "안전장치: 손절 −10% (장중 닿으면 그 가격, 갭이면 시가), 익절·최대 보유일 없음",
            "근거: 장기 이평선 추세 필터(Faber, 10개월≈200일선)와 52주 신고가 근접 효과(George·Hwang 2004)",
        ],
        "strategy": {
            "buy": {"logic": "and", "conds": [
                {"id": "my1b1", "type": "above_ma", "n": 224},
                {"id": "my1b2", "type": "new_high", "n": 250},
            ]},
            "sell": {"logic": "or", "conds": [
                {"id": "my1s1", "type": "ma_cross_down", "n": 60},
            ]},
            "stop": 10.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    # ── 기법3: 역매공파 (r43, 2026-12-28) — 매수는 종목검색과 같은 기준, 매도·손절은 임시 기본값
    "my3": {
        "name": "기법3 (역매공파)",
        "tbd": False,
        "desc": [
            "역배열·매집봉·공구리·파란점선이 모두 맞는 종목을 사는 기법 (종목검색 탭과 같은 기준)",
            "매수: 네 조건이 모두 맞은 첫날 → 다음 날 시가에 전액 매수",
            "매도: 종가가 224일선 위로 올라오면(목표 도달) → 다음 날 시가에 매도",
            "안전장치: 손절 −5%",
            "공식 규칙이 공개돼 있지 않아 매도와 손절은 임시로 정한 값",
        ],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "my3b1", "type": "ymgp", "k": 3.0, "d": 5, "q": 4}]},
            "sell": {"logic": "or", "conds": [{"id": "my3s1", "type": "above_ma", "n": 224}]},
            "stop": 5.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    # ── 기법2: VWAP 추세 비교 실험 (r17, 2026-12-09) — 숫자는 고정, 여러 종목에서 2-1·2-2·2-3을 같이 비교
    "my2_1": {
        "name": "기법2-1 (VWAP 추세)",
        "tbd": False,
        "desc": [
            "VWAP 추세 원래 수식 그대로 (비교 실험 1/3)",
            "매수: VWAP 추세가 상승 중이면 → 다음 날 시가에 전액 매수",
            "매도: VWAP 추세가 하락 중으로 바뀌면 → 다음 날 시가에 매도",
            "VWAP 추세: 기준선 = 전환일부터의 앵커드 VWAP, 버퍼 = 1.0 × ATR(14), 종가가 선을 2일 연속 넘고 그날 거래량 > 직전 20일 평균 × 1.5면 전환, 상승 중 선은 위로만·하락 중 아래로만",
            "안전장치 없음 (세 기법 공정 비교용)",
        ],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "my21b", "type": "vt_up", "k": 1.0, "a": 14, "n": 2, "m": 1.5}]},
            "sell": {"logic": "or", "conds": [{"id": "my21s", "type": "vt_down", "k": 1.0, "a": 14, "n": 2, "m": 1.5}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "my2_2": {
        "name": "기법2-2 (VWAP 추세, 거래량 조건 없음)",
        "tbd": False,
        "desc": [
            "2-1에서 거래량 조건만 뺀 버전 (비교 실험 2/3) → 거래량 조건이 도움이 되는지 확인",
            "매수: VWAP 추세(거래량 조건 없음)가 상승 중이면 → 다음 날 시가에 전액 매수",
            "매도: 하락 중으로 바뀌면 → 다음 날 시가에 매도",
            "VWAP 추세: 버퍼 = 1.0 × ATR(14), 종가가 선을 2일 연속 넘으면 전환 (거래량 무관), 래칫 동일",
            "안전장치 없음",
        ],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "my22b", "type": "vt_up", "k": 1.0, "a": 14, "n": 2, "m": 0.0}]},
            "sell": {"logic": "or", "conds": [{"id": "my22s", "type": "vt_down", "k": 1.0, "a": 14, "n": 2, "m": 0.0}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
    "my2_3": {
        "name": "기법2-3 (224일선 기준)",
        "tbd": False,
        "desc": [
            "비교 기준: 일반 이평선 추세 (비교 실험 3/3) → 앵커드 VWAP가 이평선보다 나은지 확인",
            "매수: 종가가 224일선 위에 있으면 → 다음 날 시가에 전액 매수",
            "매도: 종가가 224일선 아래로 내려가면 → 다음 날 시가에 매도",
            "안전장치 없음",
        ],
        "strategy": {
            "buy": {"logic": "and", "conds": [{"id": "my23b", "type": "above_ma", "n": 224}]},
            "sell": {"logic": "or", "conds": [{"id": "my23s", "type": "below_ma", "n": 224}]},
            "stop": 0.0, "take": 0.0, "max_hold": 0,
            "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
            "fee": 0.015, "tax": 0.20, "slip": 0.05,
        },
    },
}


PRESETS = {**BASE_PRESETS, **PRESETS}             # 화면 순서: 기본 기법 1~10 → 내 기법
GROUP_NAME = {"base": "기본 기법", "my": "내 기법"}


def preset_label(k: str) -> str:
    p = PRESETS[k]
    return f"{GROUP_NAME.get(p.get('group', 'my'), '내 기법')} · {p['name']}"


# r23: 직접 조합에서 기본 기법 1~10의 매수·매도 신호를 조건 블록으로 쓰기 (조건 목록 맨 아래)
for _pid, _p in BASE_PRESETS.items():
    _rule = _p["desc"][1].split(" / ")
    _b = _rule[0].replace("매수: ", "") if _rule else ""
    _s = _rule[1].replace("매도: ", "") if len(_rule) > 1 else ""
    BLOCKS[f"pb_{_pid}_buy"] = (f"[기본 기법] {_p['name']} — 매수 신호", [],
                                f"[기본 {_p['name']}] 매수 신호: {_b}".replace("{", "{{").replace("}", "}}"))
    BLOCKS[f"pb_{_pid}_sell"] = (f"[기본 기법] {_p['name']} — 매도 신호", [],
                                 f"[기본 {_p['name']}] 매도 신호: {_s}".replace("{", "{{").replace("}", "}}"))


# r24: 기법의 '의견' 블록 — 매수 의견 = 그 기법대로라면 내일 보유 중, 매도 의견 = 보유 안 함 (실험 탭과 같은 계산)
for _pid, _p in PRESETS.items():
    if _p.get("tbd"):
        continue
    _g = "기본 기법" if _p.get("group") == "base" else "내 기법"
    BLOCKS[f"pb_{_pid}_hold"] = (f"[{_g}] {_p['name']} — 매수 의견 (보유 중)", [],
                                 f"[{_g} {_p['name']}] 매수 의견 (그 기법대로면 보유 중)")
    BLOCKS[f"pb_{_pid}_flat"] = (f"[{_g}] {_p['name']} — 매도 의견 (보유 안 함)", [],
                                 f"[{_g} {_p['name']}] 매도 의견 (그 기법대로면 보유 안 함)")
# 시뮬레이션 탭에서 만든 기법의 의견 (실험 → 시뮬레이션 보내기에서만 생김, 조건 추가 목록에는 안 보임)
BLOCKS["strat_hold"] = ("다른 기법 — 매수 의견 (보유 중)", [], "[{label}] 매수 의견 (보유 중)")
BLOCKS["strat_flat"] = ("다른 기법 — 매도 의견 (보유 안 함)", [], "[{label}] 매도 의견 (보유 안 함)")
HIDDEN_BLOCKS = ("strat_hold", "strat_flat")


def opinion(df: pd.DataFrame, spec: dict) -> pd.Series:
    """기법을 전체 기간으로 돌려, 날마다 '오늘 종가 시점 의견 = 내일 보유 여부' (True = 매수 의견)."""
    h = run(df, spec, start=df.index[0])["held"].reindex(df.index).fillna(False).astype(bool)
    return h.shift(-1).fillna(h.iloc[-1] if len(h) else False).astype(bool)


# 내 기법을 골라도 사용자가 직접 바꿀 수 있는 값 (계좌·시장에 따라 달라지는 값) — r8
USER_FIELDS = ("capital", "fee", "tax", "slip")


def effective(s: dict) -> dict:
    """실제로 계산에 쓸 설정. 내 기법이면 그 기법의 정의를 쓰되, 시작 금액·수수료·세금·슬리피지는 사용자 값."""
    p = PRESETS.get(s.get("kind", "custom"))
    if not p:
        return s
    eff = {**s, **json_copy(p["strategy"])}
    for k in USER_FIELDS:
        if k in s:
            eff[k] = s[k]
    return eff


def json_copy(d):
    import json
    return json.loads(json.dumps(d))


def new_cond(t: str) -> dict:
    return {"id": uuid.uuid4().hex[:8], "type": t, **{p: d for p, _, d, *_ in BLOCKS[t][1]}}


def describe(c: dict) -> str:
    if c.get("type") in ("strat_hold", "strat_flat"):
        return BLOCKS[c["type"]][2].format(label=c.get("label", "기법"))
    name, params, tpl = BLOCKS.get(c.get("type"), ("?", [], "?"))
    vals = {p: (int(c.get(p, d)) if float(c.get(p, d)).is_integer() else c.get(p, d)) for p, _, d, *_ in params}
    return tpl.format(**vals)


def new_strategy(n: int) -> dict:
    return {
        "id": uuid.uuid4().hex[:8], "name": f"기법 {n}", "kind": "custom",
        "buy": {"logic": "and", "conds": [new_cond("ma_cross_up")]},
        "sell": {"logic": "or", "conds": [new_cond("ma_cross_down")]},
        "stop": 0.0, "take": 0.0, "max_hold": 0,             # 안전장치 기본은 모두 사용 안 함 (r10)
        "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
        "fee": 0.015, "tax": 0.20, "slip": 0.05,
    }


def summary(s: dict) -> str:
    p = PRESETS.get(s.get("kind", "custom"))
    if p:
        return preset_label(s.get("kind"))
    b, se = len(s["buy"]["conds"]), len(s["sell"]["conds"])
    extra = []
    if s.get("stop"):
        extra.append(f"손절 −{s['stop']:g}%")
    if s.get("take"):
        extra.append(f"익절 +{s['take']:g}%")
    if s.get("max_hold"):
        extra.append(f"최대 {int(s['max_hold'])}일")
    return f"매수 {b}개 · 매도 {se}개" + (" · " + " · ".join(extra) if extra else "")


def _cond_signal(df: pd.DataFrame, c: dict) -> pd.Series:
    t, cl, hi, lo, vo = c["type"], df["Close"], df["High"], df["Low"], df["Volume"]
    if str(c.get("type", "")).startswith("pb_"):     # 기본·내 기법의 신호(r23)·의견(r24)
        pid, side = c["type"][3:].rsplit("_", 1)
        p_ = PRESETS.get(pid)
        if not p_:
            return pd.Series(False, index=df.index)
        if side in ("buy", "sell"):
            return signal(df, p_["strategy"][side])
        base = new_strategy(1)
        base["kind"] = pid
        op = opinion(df, effective(base))
        return op if side == "hold" else ~op
    if t in ("strat_hold", "strat_flat"):
        spec = c.get("spec")
        if not spec:
            return pd.Series(False, index=df.index)
        op = opinion(df, spec)
        return op if t == "strat_hold" else ~op
    g = lambda k, d=0: c.get(k, d)
    up = lambda a, b: (a > b) & (a.shift(1) <= b.shift(1))      # a가 b를 위로 돌파
    if t == "ma_cross_up":
        return up(cl, ind.sma(cl, int(g("n"))))
    if t == "ma_cross_down":
        return up(ind.sma(cl, int(g("n"))), cl)
    if t == "above_ma":
        return cl > ind.sma(cl, int(g("n")))
    if t == "below_ma":
        return cl < ind.sma(cl, int(g("n")))
    if t in ("golden", "dead"):
        a, b = ind.sma(cl, int(g("a"))), ind.sma(cl, int(g("b")))
        return up(a, b) if t == "golden" else up(b, a)
    if t in ("rsi_below", "rsi_above", "rsi_up"):
        r = ind.rsi(cl, int(g("n", 14)))
        x = float(g("x"))
        if t == "rsi_below":
            return r <= x
        if t == "rsi_above":
            return r >= x
        return (r > x) & (r.shift(1) <= x)
    if t in ("macd_golden", "macd_dead"):
        m = ind.macd(cl, int(g("a", 12)), int(g("b", 26)))         # a·b: 숫자 비교 실험용 (r34)
        return up(m["macd"], m["signal"]) if t == "macd_golden" else up(m["signal"], m["macd"])
    if t == "vol_spike":
        return vo >= ind.sma(vo, int(g("n", 20))).shift(1) * float(g("k"))
    if t == "new_high":
        return cl > hi.rolling(int(g("n")), min_periods=int(g("n"))).max().shift(1)
    if t == "new_low":
        return cl < lo.rolling(int(g("n")), min_periods=int(g("n"))).min().shift(1)
    if t == "chg_up":
        return cl.pct_change() * 100 >= float(g("x"))
    if t == "chg_down":
        return cl.pct_change() * 100 <= -float(g("x"))
    dn = lambda a, b: (a < b) & (a.shift(1) >= b.shift(1))     # a가 b를 아래로 돌파
    if t == "rsi_down":
        r = ind.rsi(cl, int(g("n", 14)))
        x = float(g("x"))
        return (r < x) & (r.shift(1) >= x)
    if t in ("bb_below", "bb_above"):
        b = ind.bollinger(cl, int(g("n", 20)), float(g("k", 2.0)))
        return cl < b["lower"] if t == "bb_below" else cl > b["upper"]
    if t == "bb_mid_up":
        return up(cl, ind.sma(cl, int(g("n", 20))))
    if t in ("stoch_up", "stoch_down"):
        k = ind.stochastic(hi, lo, cl, k=int(g("n", 14)))["k"]
        x = pd.Series(float(g("x")), index=cl.index)
        return up(k, x) if t == "stoch_up" else dn(k, x)
    if t in ("ich_golden", "ich_dead"):
        ic = ind.ichimoku(hi, lo, cl, int(g("a", 9)), int(g("b", 26)))
        return up(ic["tenkan"], ic["kijun"]) if t == "ich_golden" else dn(ic["tenkan"], ic["kijun"])
    if t in ("cci_up", "cci_down"):
        v = ind.cci(hi, lo, cl, int(g("n", 20)))
        x = pd.Series(float(g("x")), index=cl.index)
        return up(v, x) if t == "cci_up" else dn(v, x)
    if t in ("wr_up", "wr_down"):
        v = ind.williams_r(hi, lo, cl, int(g("n", 14)))
        x = pd.Series(float(g("x")), index=cl.index)
        return up(v, x) if t == "wr_up" else dn(v, x)
    if t in ("sar_up", "sar_down"):
        tr = ind.psar(hi, lo, float(g("a", 0.02)), float(g("a", 0.02)), float(g("b", 0.2)))["trend"]
        return (tr == 1) & (tr.shift(1) == -1) if t == "sar_up" else (tr == -1) & (tr.shift(1) == 1)
    if t == "ymgp":                                  # 조건이 맞은 첫날만 신호 (손절 뒤 바로 다시 사지 않게) r43
        s_ = ind.ymgp(df, float(g("k", 3.0)), int(g("d", 5)), int(g("q", 4)))
        return s_ & ~s_.shift(1, fill_value=False)
    if t in VT_TYPES:
        v = ind.vwap_trend(hi, lo, cl, vo, **vt_params(c))
        return {"vt_up": v["trend"] == 1, "vt_down": v["trend"] == -1,
                "vt_flip_up": v["flip"] == 1, "vt_flip_down": v["flip"] == -1}[t]
    return pd.Series(False, index=df.index)


def signal(df: pd.DataFrame, group: dict) -> pd.Series:
    conds = group.get("conds") or []
    if not conds:
        return pd.Series(False, index=df.index)
    sigs = [_cond_signal(df, c).fillna(False).astype(bool) for c in conds]
    logic = group.get("logic", "and")
    if logic == "k":                      # N개 이상 만족 (r11)
        k = min(max(int(group.get("k", 2)), 1), len(sigs))
        return sum(s.astype(int) for s in sigs) >= k
    out = sigs[0]
    for s in sigs[1:]:
        out = (out & s) if logic == "and" else (out | s)
    return out


# ---------------------------------------------------------------- 실행
def _mdd(eq: pd.Series) -> float:
    return float((eq / eq.cummax() - 1).min()) if len(eq) else 0.0


def run(df: pd.DataFrame, s: dict, start=None, end=None, fractional: bool = False) -> dict:
    """df: 전체 일봉(지표 계산용 앞부분 포함). start~end 구간에서만 매매."""
    if "_sig" in s:                   # 실험 탭(r20): 미리 계산한 매수·매도 신호를 그대로 사용
        buy_sig, sell_sig = s["_sig"]
    else:
        buy_sig, sell_sig = signal(df, s["buy"]), signal(df, s["sell"])
    idx = df.index
    lo_i = int(idx.searchsorted(pd.Timestamp(start))) if start is not None else 0
    hi_i = int(idx.searchsorted(pd.Timestamp(end), side="right")) if end is not None else len(idx)
    if hi_i - lo_i < 3:
        raise ValueError("시뮬레이션 기간의 데이터가 너무 적어요.")
    O, H, L, C = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    fee, tax, slip = s.get("fee", 0) / 100, s.get("tax", 0) / 100, s.get("slip", 0) / 100
    stop, take, max_hold = s.get("stop", 0) / 100, s.get("take", 0) / 100, int(s.get("max_hold", 0) or 0)
    nxt_close = s.get("fill") == "next_close"
    cash, shares, entry_px, entry_i, cost_basis = float(s.get("capital", 10_000_000)), 0.0, 0.0, -1, 0.0
    pending = None                    # 다음 날 처리할 주문: 'buy' / ('sell', 사유)
    trades, eq = [], []

    def qty_for(px):
        budget = cash if s.get("size_mode", "all") == "all" else min(cash, float(s.get("size_amount", cash)))
        q = budget / (px * (1 + fee))
        return q if fractional else math.floor(q)

    for i in range(lo_i, hi_i):
        fill_px = C[i] if nxt_close else O[i]
        # 1) 어제 신호로 정해진 주문 체결
        if pending == "buy" and shares == 0:
            px = fill_px * (1 + slip)
            q = qty_for(px)
            if q > 0:
                cost = q * px * (1 + fee)
                cash -= cost
                shares, entry_px, entry_i, cost_basis = q, px, i, cost
        elif isinstance(pending, tuple) and shares > 0:
            px = fill_px * (1 - slip)
            cash += shares * px * (1 - fee - tax)
            trades.append((entry_i, i, entry_px, px, cost_basis, shares * px * (1 - fee - tax), pending[1]))
            shares = 0
        pending = None
        # 2) 보유 중 손절·익절 (그날 가격이 닿으면 즉시)
        # (다음 날 시가에 샀으면 그날 장중부터, 종가에 샀으면 다음 날부터 확인)
        if shares > 0 and (i > entry_i or not nxt_close):
            hit = None
            if stop and L[i] <= entry_px * (1 - stop):
                hit = (min(O[i], entry_px * (1 - stop)), "손절")      # 시가부터 갭하락이면 시가에
            elif take and H[i] >= entry_px * (1 + take):
                hit = (max(O[i], entry_px * (1 + take)), "익절")
            if hit:
                px = hit[0] * (1 - slip)
                cash += shares * px * (1 - fee - tax)
                trades.append((entry_i, i, entry_px, px, cost_basis, shares * px * (1 - fee - tax), hit[1]))
                shares = 0
        # 3) 오늘 종가 기준 신호 → 내일 주문
        if i < hi_i - 1:
            if shares == 0 and buy_sig.iat[i]:
                pending = "buy"
            elif shares > 0:
                if sell_sig.iat[i]:
                    pending = ("sell", "매도조건")
                elif max_hold and (i - entry_i) >= max_hold:
                    pending = ("sell", "보유기간")
        eq.append(cash + shares * C[i])

    days = idx[lo_i:hi_i]
    equity = pd.Series(eq, index=days)
    open_pos = None
    if shares > 0:                    # 끝날 때 들고 있는 종목은 마지막 종가로 평가
        open_pos = {"entry": days[0] if entry_i < lo_i else idx[entry_i], "entry_px": entry_px,
                    "last_px": C[hi_i - 1], "ret": C[hi_i - 1] * (1 - fee - tax) / (entry_px * (1 + fee)) - 1}
    tdf = pd.DataFrame([{
        "매수일": idx[a], "매도일": idx[b], "매수가": ep, "매도가": xp,
        "수익률": out / cost - 1, "보유일": b - a, "사유": why} for a, b, ep, xp, cost, out, why in trades])
    bh = pd.Series(C[lo_i:hi_i] / C[lo_i], index=days) * equity.iloc[0]
    years = max((days[-1] - days[0]).days / 365.25, 1e-9)
    tot = equity.iloc[-1] / equity.iloc[0] - 1
    stats = {
        "총수익률": tot, "연평균": (1 + tot) ** (1 / years) - 1 if years >= 0.5 and tot > -1 else None,
        "최대낙폭": _mdd(equity), "거래횟수": len(tdf),
        "승률": float((tdf["수익률"] > 0).mean()) if len(tdf) else None,
        "평균수익": float(tdf["수익률"].mean()) if len(tdf) else None,
        "평균보유일": float(tdf["보유일"].mean()) if len(tdf) else None,
        "보유비중": float(np.mean([1.0 if v else 0.0 for v in (_held_mask(len(days), trades, lo_i, open_pos is not None,
                                                               entry_i))])),
        "단순보유": float(C[hi_i - 1] / C[lo_i] - 1), "단순보유낙폭": _mdd(bh),
        "기간": f"{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}",
    }
    held = pd.Series(_held_mask(len(days), trades, lo_i, open_pos is not None, entry_i), index=days)
    return {"equity": equity, "bh": bh, "trades": tdf, "stats": stats, "open": open_pos, "held": held}


def _held_mask(n, trades, lo_i, still_open, entry_i):
    m = [False] * n
    for a, b, *_ in trades:
        for k in range(max(a, lo_i) - lo_i, min(b, lo_i + n) - lo_i):
            m[k] = True
    if still_open:
        for k in range(max(entry_i, lo_i) - lo_i, n):
            m[k] = True
    return m

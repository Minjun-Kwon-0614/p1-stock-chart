"""시험 (ver2): 대화로 정한 매매 기법을 버전별로 모아 둔 곳.

- 화면: 실험 탭 → 실험 하나 → 실험 종류 '🔬 기타 시험'. 시험·종목·기간만 고른다. 규칙은 모두 여기에서 바꾼다.
- 규칙을 바꿀 때는 예전 버전을 고치지 말고 versions에 새 버전을 **뒤에 추가**한다 → 화면에서 버전끼리 자동으로 비교된다.
- vs = (다른 시험 id, 버전): 결과 표에 나란히 보여 줄 비교 대상.
- buy/sell 조건은 backtest.BLOCKS의 블록. lines = 차트에 그릴 이평선(숫자)과 "파란점선".
"""
from __future__ import annotations

COMMON = {"take": 0.0, "max_hold": 0, "fill": "next_open", "capital": 10_000_000, "size_mode": "all", "size_amount": 1_000_000,
          "fee": 0.015, "tax": 0.20, "slip": 0.05}

TRIALS = [
    {
        "id": "t1", "name": "1. 역매공파", "goal": "역매공파 신호에 사면 실제로 수익이 나는지",
        "lines": [112, 224, 448, "파란점선"],
        "versions": [
            {
                "v": 1, "date": "2027-01-02", "change": "첫 버전 (종목검색과 같은 조건)",
                "buy_text": ["**역**배열: 112일선 < 224일선 < 448일선, 종가는 224일선 아래",
                             "**매**집봉: 60일 안에 거래량이 평소의 3배 이상 터진 양봉",
                             "**공**구리: 최근 20일 저가가 그 앞 40일 저가를 깨지 않음",
                             "**파**란점선: 최근 5일 안에 종가가 뚫고 지금도 그 위",
                             "네 가지가 모두 맞은 첫날 → 다음 날 시가에 매수"],
                "sell_text": ["종가가 224일선 위로 올라오면 → 다음 날 시가에 매도", "손절 −5%"],
                "spec": {"kind": "custom", "buy": {"logic": "and", "conds": [{"id": "t1b", "type": "ymgp", "k": 3.0, "d": 5, "q": 4}]},
                         "sell": {"logic": "or", "conds": [{"id": "t1s", "type": "above_ma", "n": 224}]}, "stop": 5.0, **{k: v for k, v in COMMON.items()}},
            },
        ],
    },
    {
        "id": "t2", "name": "2. 역매공파 (거래량 조건 없음)", "goal": "매집봉(거래량 3배) 조건을 빼면 역매공파가 더 나아지는지",
        "lines": [112, 224, 448, "파란점선"], "vs": ("t1", 1),
        "versions": [
            {
                "v": 1, "date": "2027-01-02", "change": "역매공파에서 '거래량 3배 이상 양봉' 조건만 뺌. 나머지는 1번과 같음",
                "buy_text": ["**역**배열: 112일선 < 224일선 < 448일선, 종가는 224일선 아래",
                             "~~매집봉: 거래량 3배 이상 양봉~~ → **뺌**",
                             "**공**구리: 최근 20일 저가가 그 앞 40일 저가를 깨지 않음",
                             "**파**란점선: 최근 5일 안에 종가가 뚫고 지금도 그 위",
                             "세 가지가 모두 맞은 첫날 → 다음 날 시가에 매수"],
                "sell_text": ["종가가 224일선 위로 올라오면 → 다음 날 시가에 매도", "손절 −5%"],
                "spec": {"kind": "custom", "buy": {"logic": "and", "conds": [{"id": "t2b", "type": "ymgp", "k": 0.0, "d": 5, "q": 4}]},
                         "sell": {"logic": "or", "conds": [{"id": "t2s", "type": "above_ma", "n": 224}]}, "stop": 5.0, **COMMON},
            },
        ],
    },
]


def find(tid: str) -> dict | None:
    return next((t for t in TRIALS if t["id"] == tid), None)


def spec_for(version: dict, market: str) -> dict:
    """0.20%는 한국 주식 매도세라 미국 주식·코인에서는 뺀다"""
    return {**version["spec"], **({} if market == "KR" else {"tax": 0.0})}

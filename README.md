# P1 · 미션 1 — 한국 주식 차트 앱

종목명이나 코드를 입력하면 국내 주가를 불러와 차트로 보여주는 웹앱입니다.
폰 브라우저에서 열 수 있도록 Streamlit Community Cloud(무료)에 올려서 씁니다.

## 기능
- 시장 선택: 한국 주식 · 미국 주식(야후) · 코인(업비트 원화)
- 종목 검색: KRX 전체 종목(KOSPI·KOSDAQ·KONEX) 이름/코드 검색, 목록에 없으면 6자리 코드 직접 입력
- 기간: 1개월 ~ 10년, 전체 / 봉: 일봉·주봉·월봉
- 캔들(상승 빨강·하락 파랑) 또는 라인 차트, 로그 스케일
- 이동평균 5·10·20·60·120·240
- 가격 위 겹치기: 볼린저밴드(20, 2), 일목균형표(9, 26, 52)
- 아래 패널: 거래량(+20평균), RSI(14), MACD(12, 26, 9), 슬로우 스토캐스틱(14, 3, 3), OBV
- 두 손가락으로 벌리기·좁히기 확대(TradingView Lightweight Charts), 데이터 표, CSV 내려받기
- 데이터 소스 자동 전환: KRX → 네이버 → 야후 순서로 시도

## 폰에서 쓰기 — 배포 순서 (처음 한 번만, PC 권장)
1. **GitHub 가입** — https://github.com
2. **새 저장소 만들기** — 예: `p1-stock-chart`
3. **파일 올리기** — 저장소 화면의 *Add file → Upload files*로 아래 파일을 올림
   - `app.py`, `indicators.py`, `requirements.txt`
   - `.streamlit/config.toml` (점으로 시작하는 폴더라 안 보이면 생략해도 동작함)
4. **Streamlit 가입** — https://share.streamlit.io 에서 *Continue with GitHub*
5. **앱 만들기** — *Create app → Deploy a public app from GitHub*
   - Repository: 방금 만든 저장소 / Branch: `main` / Main file path: `app.py`
   - *Advanced settings*에서 Python 3.12 선택
   - 원하는 주소 입력 (예: `minjun-p1.streamlit.app`) → **Deploy**
6. 몇 분 뒤 앱이 열리면 그 주소를 폰 브라우저로 열고 **홈 화면에 추가**

> 한동안 안 쓰면 앱이 잠들어요. 다시 열 때 "깨우기" 버튼을 누르고 잠시 기다리면 됩니다.

## 서버에서 데이터가 안 불러와질 때
Streamlit 서버는 해외에 있어서 KRX·네이버가 접속을 막을 수 있어요. 앱이 자동으로 야후까지 시도하고,
모두 실패하면 화면의 "자세한 오류"에 소스별 사유가 나옵니다. 그 내용을 Claude에게 알려주세요.
대안: PC에서 직접 실행하고 같은 와이파이의 폰으로 접속

```
pip install -r requirements.txt
streamlit run app.py
```
실행 후 터미널에 나오는 `Network URL`(예: http://192.168.0.10:8501)을 폰에서 열면 됩니다.

## 알아둘 점
- 실시간 시세가 아니라 일봉 기준입니다. 장중에는 당일 봉이 소스에 따라 지연되거나 없을 수 있어요.
- 소스마다 수정주가 처리와 데이터 오류가 조금씩 다릅니다. 이상한 값이 보이면 증권사 차트와 대조하세요.
- 일목균형표 선행스팬은 마지막 날짜 이후(미래 26일) 구간은 그리지 않습니다.

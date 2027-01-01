# AI Crypto Scanner (starter)

A phone-friendly Streamlit dashboard that reads **public Binance market data** for Spot or USDT-M Futures.

## Features
- 5m, 15m, 1h and 4h EMA20/EMA50 trend snapshot
- 15m RSI and relative volume
- Order-book bid/ask quantity imbalance snapshot
- Futures funding rate and open-interest snapshot
- Conservative LONG / SHORT / NO TRADE rules
- Reference SL and targets based on recent average true range

## Important limitations
- This is a **rule-based starter scanner**, not a trained AI model.
- It does not guarantee accuracy or profit and is not financial advice.
- It does not yet calculate open-interest change over time, confirm liquidation clusters, or reliably identify liquidity sweeps/fakeouts.
- The order book is a momentary snapshot and can change quickly.
- Public Binance endpoints can rate-limit or fail.
- No API keys, passwords, or exchange login are needed.

## Run
1. Install Python 3.10+.
2. In the project folder run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Open the local URL shown by Streamlit.

## Android note
This app is designed to be opened in a browser once hosted. GitHub stores the code; it does **not** run the scanner by itself. A hosting service is needed for a public dashboard, and free hosting may sleep or have limits.

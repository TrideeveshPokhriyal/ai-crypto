import time
import requests
import pandas as pd
import streamlit as st
from datetime import datetime, timezone

SPOT = "https://api.binance.com"
SPOT_BASES = [
    "https://api.binance.com",
    "https://api-gcp.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
    "https://api4.binance.com",
    "https://data-api.binance.vision",
]
FUTURES = "https://fapi.binance.com"  # Retained for reference; Futures data uses Bybit
BYBIT = "https://api.bybit.com"
INTERVALS = ["5m", "15m", "1h", "4h"]
BYBIT_INTERVALS = {"5m": "5", "15m": "15", "1h": "60", "4h": "240"}
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]

st.set_page_config(page_title="AI Crypto Scanner", page_icon="📡", layout="wide")
st.title("📡 AI Crypto Scanner")
st.caption("Spot: Binance public data • Futures: Bybit USDT perpetual public data • Educational signal scanner")

st.warning("Signals are rule-based research alerts, not financial advice or guaranteed predictions. Crypto is high risk. Start with paper trading; never connect withdrawal-enabled API keys.")

@st.cache_data(ttl=25, show_spinner=False)
def get_json(url, params=None):
    # Try official Binance Spot public-data endpoints if the primary host is unavailable.
    if url.startswith(SPOT):
        path = url[len(SPOT):]
        candidates = [base + path for base in SPOT_BASES]
    else:
        candidates = [url]

    last_error = None
    for candidate in candidates:
        try:
            r = requests.get(candidate, params=params, timeout=12)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last_error = exc

    raise RuntimeError(
        f"All configured market-data endpoints failed. Last error: {last_error}"
    )

def bybit_get(path, params):
    response = requests.get(BYBIT + path, params=params, timeout=12)
    response.raise_for_status()
    payload = response.json()
    if payload.get("retCode") != 0:
        raise RuntimeError(f"Bybit API: {payload.get('retMsg', 'unknown error')}")
    return payload["result"]

def klines(symbol, interval, market, limit=180):
    if market == "Spot":
        raw = get_json(SPOT + "/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})
        cols = ["open_time","open","high","low","close","volume","close_time","qav","trades","taker_base","taker_quote","ignore"]
        df = pd.DataFrame(raw, columns=cols)
    else:
        raw = bybit_get("/v5/market/kline", {"category":"linear", "symbol":symbol,
                         "interval":BYBIT_INTERVALS[interval], "limit":limit})["list"]
        raw = list(reversed(raw))
        df = pd.DataFrame(raw, columns=["open_time","open","high","low","close","volume","turnover"])
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def orderbook_imbalance(symbol, market):
    if market == "Spot":
        data = get_json(SPOT + "/api/v3/depth", {"symbol": symbol, "limit": 20})
        bids, asks = data["bids"], data["asks"]
    else:
        data = bybit_get("/v5/market/orderbook", {"category":"linear", "symbol":symbol, "limit":50})
        bids, asks = data["b"], data["a"]
    bid = sum(float(x[1]) for x in bids)
    ask = sum(float(x[1]) for x in asks)
    return (bid - ask) / max(bid + ask, 1e-9)

def futures_metrics(symbol):
    oi_data = bybit_get("/v5/market/open-interest", {"category":"linear", "symbol":symbol, "intervalTime":"5min", "limit":1})
    funding_data = bybit_get("/v5/market/funding/history", {"category":"linear", "symbol":symbol, "limit":1})
    ticker_data = bybit_get("/v5/market/tickers", {"category":"linear", "symbol":symbol})
    oi_rows = oi_data.get("list", [])
    funding_rows = funding_data.get("list", [])
    ticker_rows = ticker_data.get("list", [])
    if not oi_rows or not funding_rows or not ticker_rows:
        raise RuntimeError("Bybit Futures metrics unavailable for this symbol")
    return float(oi_rows[0]["openInterest"]), float(funding_rows[0]["fundingRate"]), float(ticker_rows[0]["markPrice"])

def analyze(df):
    close = df.close
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    vol_avg = df.volume.rolling(20).mean()
    last = df.iloc[-1]
    return {
        "close": float(last.close),
        "ema20": float(ema20.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "rsi": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
        "volume_ratio": float(last.volume / vol_avg.iloc[-1]) if pd.notna(vol_avg.iloc[-1]) and vol_avg.iloc[-1] else 1.0,
        "high20": float(df.high.iloc[-21:-1].max()),
        "low20": float(df.low.iloc[-21:-1].min()),
    }

def scan(symbol, market):
    details = {}
    for tf in INTERVALS:
        details[tf] = analyze(klines(symbol, tf, market))
    ob = orderbook_imbalance(symbol, market)
    oi, funding, mark = (None, None, details["15m"]["close"])
    if market == "Futures":
        oi, funding, mark = futures_metrics(symbol)

    # Simple confluence score, intentionally conservative.
    trend_up = sum(details[t]["ema20"] > details[t]["ema50"] for t in INTERVALS)
    trend_down = sum(details[t]["ema20"] < details[t]["ema50"] for t in INTERVALS)
    rsi = details["15m"]["rsi"]
    vol = details["15m"]["volume_ratio"]
    score = 0
    score += 2 if trend_up >= 3 else (-2 if trend_down >= 3 else 0)
    score += 1 if rsi > 52 else (-1 if rsi < 48 else 0)
    score += 1 if ob > 0.12 else (-1 if ob < -0.12 else 0)
    score += 1 if vol >= 1.5 else 0
    if market == "Futures":
        score += -1 if funding > 0.001 else (1 if funding < -0.001 else 0)

    if score >= 3:
        signal = "LONG"
    elif score <= -3:
        signal = "SHORT"
    else:
        signal = "NO TRADE"

    # Levels use ATR-like recent range approximation, not an execution recommendation.
    d = klines(symbol, "15m", market, 30)
    tr = pd.concat([(d.high-d.low), (d.high-d.close.shift()).abs(), (d.low-d.close.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    entry = details["15m"]["close"]
    if signal == "LONG":
        sl, t1, t2 = entry - 1.5*atr, entry + 1.5*atr, entry + 2.5*atr
    elif signal == "SHORT":
        sl, t1, t2 = entry + 1.5*atr, entry - 1.5*atr, entry - 2.5*atr
    else:
        sl = t1 = t2 = None
    return {"Symbol":symbol, "Signal":signal, "Score":score, "Price":entry, "RSI 15m":rsi,
            "Vol x":vol, "Book imbalance":ob, "Trend up TFs":f"{trend_up}/4",
            "Funding":funding, "Open interest":oi, "Stop (ref)":sl, "Target 1 (ref)":t1, "Target 2 (ref)":t2,
            "details":details, "mark":mark}

market = st.sidebar.radio("Market", ["Spot", "Futures"])
symbols_text = st.sidebar.text_area("Symbols (comma separated)", ",".join(DEFAULT_SYMBOLS))
symbols = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]
st.sidebar.caption("Use Binance USDT symbols, e.g. BTCUSDT")
run = st.sidebar.button("🔎 Scan market", type="primary", use_container_width=True)

st.markdown("**How it works:** 5m/15m/1h/4h EMA trend + 15m RSI/volume + order-book imbalance; Futures uses Bybit USDT perpetual data for funding and open interest.")
if run:
    results = []
    progress = st.progress(0)
    status = st.empty()
    for i, sym in enumerate(symbols[:15]):
        try:
            status.write(f"Scanning {sym}…")
            results.append(scan(sym, market))
        except Exception as e:
            st.error(f"{sym}: data fetch failed ({str(e)[:140]}). Check symbol or try again.")
        progress.progress((i+1)/min(len(symbols),15))
        time.sleep(0.12)
    status.empty()
    progress.empty()
    if results:
        view = pd.DataFrame([{k:v for k,v in x.items() if k not in ["details","mark"]} for x in results])
        st.subheader("Scanner results")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.caption("Score is a simple confluence score, not a probability or accuracy percentage.")
        for x in results:
            with st.expander(f'{x["Symbol"]} — {x["Signal"]} (score {x["Score"]})'):
                st.write(f'Price: {x["Price"]:.6g} | Mark price: {x["mark"]:.6g}')
                st.write("Timeframe trend snapshot")
                rows = []
                for tf, d in x["details"].items():
                    rows.append({"TF":tf,"Close":d["close"],"EMA20":d["ema20"],"EMA50":d["ema50"],"RSI":d["rsi"],"Volume x":d["volume_ratio"]})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                if x["Signal"] != "NO TRADE":
                    st.write(f'Reference levels only — SL: {x["Stop (ref)"]:.6g}, T1: {x["Target 1 (ref)"]:.6g}, T2: {x["Target 2 (ref)"]:.6g}')
                else:
                    st.write("No clear confluence. Scanner is standing aside.")
else:
    st.info("Market data tab open hai. Left side se symbols select karke **Scan market** dabao.")
    st.write("This starter version fetches public Binance data only. No API key or account login is required.")

st.caption("Data may be delayed, incomplete, rate-limited, or unavailable. Order-book imbalance is a snapshot and can change instantly. This tool does not detect every liquidity sweep or fake breakout.")

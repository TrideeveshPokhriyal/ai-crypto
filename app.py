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
OKX = "https://www.okx.com"
INTERVALS = ["5m", "15m", "1h", "4h"]
OKX_INTERVALS = {"5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H"}
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]

st.set_page_config(page_title="AI Crypto Scanner", page_icon="📡", layout="wide")
st.title("📡 AI Crypto Scanner")
st.caption("Spot: Binance public data • Futures: OKX USDT perpetual public data • Educational signal scanner")

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #07090d; color: #edf1f7; }
[data-testid="stSidebar"] { background: #0b0e14; border-right: 1px solid #202633; }
[data-testid="stMetric"] { background: #10151e; border: 1px solid #202a38; padding: 14px; border-radius: 14px; }
div[data-testid="stExpander"] { background: #0d121a; border: 1px solid #202a38; border-radius: 12px; }
.stButton > button { border-radius: 10px; border: 1px solid #2a3545; font-weight: 650; }
[data-testid="stDataFrame"] { border: 1px solid #202a38; border-radius: 12px; overflow: hidden; }
hr { border-color: #202a38; }
.small-muted { color: #8c98aa; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)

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

def okx_get(path, params):
    response = requests.get(OKX + path, params=params, timeout=12)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "0":
        raise RuntimeError(f"OKX API: {payload.get('msg', 'unknown error')}")
    return payload.get("data", [])

def okx_swap_symbol(symbol):
    if not symbol.endswith("USDT"):
        raise ValueError("Futures symbols must be USDT pairs, e.g. BTCUSDT")
    base = symbol[:-4]
    return f"{base}-USDT-SWAP"

def klines(symbol, interval, market, limit=180):
    if market == "Spot":
        raw = get_json(SPOT + "/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})
        cols = ["open_time","open","high","low","close","volume","close_time","qav","trades","taker_base","taker_quote","ignore"]
        df = pd.DataFrame(raw, columns=cols)
    else:
        inst = okx_swap_symbol(symbol)
        raw = okx_get("/api/v5/market/candles", {"instId":inst,
                         "bar":OKX_INTERVALS[interval], "limit":str(min(limit, 300))})
        raw = list(reversed(raw))
        df = pd.DataFrame(raw, columns=["open_time","open","high","low","close","volume","volume_currency","volume_quote","confirm"])
        df["volume"] = pd.to_numeric(df["volume_currency"], errors="coerce")
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def orderbook_imbalance(symbol, market):
    if market == "Spot":
        data = get_json(SPOT + "/api/v3/depth", {"symbol": symbol, "limit": 20})
        bids, asks = data["bids"], data["asks"]
    else:
        inst = okx_swap_symbol(symbol)
        data = okx_get("/api/v5/market/books", {"instId":inst, "sz":50})[0]
        bids, asks = data["bids"], data["asks"]
    bid = sum(float(x[1]) for x in bids)
    ask = sum(float(x[1]) for x in asks)
    return (bid - ask) / max(bid + ask, 1e-9)

def futures_metrics(symbol):
    inst = okx_swap_symbol(symbol)
    oi_rows = okx_get("/api/v5/public/open-interest", {"instType":"SWAP", "instId":inst})
    funding_rows = okx_get("/api/v5/public/funding-rate", {"instId":inst})
    ticker_rows = okx_get("/api/v5/market/ticker", {"instId":inst})
    if not oi_rows or not funding_rows or not ticker_rows:
        raise RuntimeError("OKX Futures metrics unavailable for this symbol")
    return float(oi_rows[0]["oiUsd"]), float(funding_rows[0]["fundingRate"]), float(ticker_rows[0]["last"])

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
        sl, t1, t2, t3 = entry - 1.5*atr, entry + 1.5*atr, entry + 2.5*atr, entry + 3.5*atr
    elif signal == "SHORT":
        sl, t1, t2, t3 = entry + 1.5*atr, entry - 1.5*atr, entry - 2.5*atr, entry - 3.5*atr
    else:
        sl = t1 = t2 = t3 = None
    return {"Symbol":symbol, "Signal":signal, "Score":score, "Price":entry, "RSI 15m":rsi,
            "Vol x":vol, "Book imbalance":ob, "Trend up TFs":f"{trend_up}/4",
            "Funding (%)":(funding * 100 if funding is not None else None), "Open interest (USD)":oi, "Stop (ref)":sl, "Target 1 (ref)":t1, "Target 2 (ref)":t2, "Target 3 (ref)":t3,
            "details":details, "mark":mark}

market = st.sidebar.radio("Market", ["Spot", "Futures"])
symbols_text = st.sidebar.text_area("Symbols (comma separated)", ",".join(DEFAULT_SYMBOLS))
symbols = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]
st.sidebar.caption("Use Binance USDT symbols, e.g. BTCUSDT")
run = st.sidebar.button("🔎 Scan market", type="primary", use_container_width=True)
# Personal sizing inputs are manual; no exchange account/API access is used.
st.sidebar.subheader("Personal Futures Risk Manager")
futures_balance = st.sidebar.number_input("Available Futures balance (USDT)", min_value=0.0, value=0.0, step=1.0, help="Enter the USDT actually available in your USDS-M Futures wallet. Spot BTC is not included.")
risk_pct = st.sidebar.number_input("Risk per trade (%)", min_value=0.1, max_value=1.0, value=0.5, step=0.1)
max_positions = st.sidebar.selectbox("Maximum simultaneous positions", [1, 2], index=1)
target_leverage = 2.0
st.sidebar.caption("Calculator only: suggests up to 2x leverage. It never places orders.")


st.markdown("**How it works:** 5m/15m/1h/4h EMA trend + 15m RSI/volume + order-book imbalance; Futures uses OKX USDT perpetual data for funding and open interest.")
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
                    st.write(f'Reference levels only — SL: {x["Stop (ref)"]:.6g}, T1: {x["Target 1 (ref)"]:.6g}, T2: {x["Target 2 (ref)"]:.6g}, T3: {x["Target 3 (ref)"]:.6g}')
                else:
                    st.write("No clear confluence. Scanner is standing aside.")

        # Portfolio sizing: rank signals, enforce portfolio risk budget, and never
        # recommend a live position when the manually entered Futures balance is zero.
        st.subheader("💼 Personal Trade Calculator & Multiple Signal Manager")
        st.caption("Sizing is based on the scanner's reference entry/SL, your manually entered Futures balance, and a conservative 2x leverage ceiling. It is an estimate, not an order instruction.")
        candidates = [x for x in results if x["Signal"] in ("LONG", "SHORT") and x.get("Stop (ref)") is not None]
        candidates.sort(key=lambda x: abs(x["Score"]), reverse=True)
        risk_budget = futures_balance * (risk_pct / 100.0)
        portfolio_cap = futures_balance * 0.01
        used_risk = 0.0
        used_margin = 0.0
        accepted = []
        rejected = []
        for item in candidates:
            entry_price = float(item["Price"])
            stop_price = float(item["Stop (ref)"])
            stop_fraction = abs(stop_price - entry_price) / entry_price if entry_price else 0.0
            if stop_fraction <= 0 or futures_balance <= 0:
                rejected.append((item, "Futures balance is zero or stop distance is invalid"))
                continue
            trade_risk = min(risk_budget, portfolio_cap - used_risk)
            if trade_risk <= 0:
                rejected.append((item, "Portfolio risk cap reached"))
                continue
            notional = trade_risk / stop_fraction
            margin = notional / target_leverage
            if margin > futures_balance - used_margin:
                rejected.append((item, "Insufficient available Futures balance at 2x"))
                continue
            if len(accepted) >= max_positions:
                rejected.append((item, "Maximum simultaneous positions reached"))
                continue
            accepted.append({"item":item, "risk":trade_risk, "notional":notional, "margin":margin,
                             "leverage":target_leverage, "stop_fraction":stop_fraction})
            used_risk += trade_risk
            used_margin += margin

        if futures_balance <= 0:
            st.warning("Futures balance is 0 USDT. Live suggested margin is 0; all signals are PAPER TRADE ONLY. Your Spot BTC holding is not counted.")
        elif not candidates:
            st.info("No directional signals right now. No position sizing to show.")
        else:
            st.metric("Portfolio planned risk", f"{used_risk:.4f} USDT", f"Cap: {portfolio_cap:.4f} USDT")
            st.metric("Estimated margin reserved", f"{used_margin:.4f} USDT", f"Remaining: {max(0.0, futures_balance-used_margin):.4f} USDT")
            for plan in accepted:
                item = plan["item"]
                st.markdown(f"**{item['Symbol']} — {item['Signal']} | Score {item['Score']}**")
                c1,c2,c3 = st.columns(3)
                c1.metric("Suggested Margin", f"{plan['margin']:.4f} USDT")
                c2.metric("Leverage ceiling", f"{plan['leverage']:.0f}x")
                c3.metric("Position Value", f"{plan['notional']:.4f} USDT")
                c4,c5,c6 = st.columns(3)
                c4.metric("Max planned SL loss", f"{plan['risk']:.4f} USDT")
                c5.metric("Entry", f"{item['Price']:.8g}")
                c6.metric("Stop Loss", f"{item['Stop (ref)']:.8g}")
                plan_entry = float(item["Price"])
                st.write(f"Targets: T1 {item['Target 1 (ref)']:.8g} · T2 {item['Target 2 (ref)']:.8g} · T3 {item['Target 3 (ref)']:.8g}")
                targets = [item.get("Target 1 (ref)"), item.get("Target 2 (ref)"), item.get("Target 3 (ref)")]
                target_returns = [((float(t)-plan_entry)/plan_entry if item["Signal"] == "LONG" else (plan_entry-float(t))/plan_entry) * plan["notional"] for t in targets if t is not None]
                if target_returns:
                    st.write("Estimated gross P/L at targets: " + " · ".join(f"T{i+1}: +{p:.4f} USDT" for i,p in enumerate(target_returns)))
                st.caption("Gross estimates exclude fees, funding, slippage and exchange liquidation rules. Reference levels are not execution instructions.")
            for item, reason in rejected:
                st.warning(f"{item['Symbol']} {item['Signal']} — SKIP: {reason}")
            if len(accepted) > 1:
                st.info("Correlation caution: crypto majors often move together. Two positions can lose at the same time; combined risk is not independent.")
        if candidates and not accepted and futures_balance > 0:
            st.warning("No trade passed the balance/risk checks. Scanner recommends standing aside.")
else:
    st.info("Market data tab open hai. Left side se symbols select karke **Scan market** dabao.")
    st.write("Spot uses public Binance data; Futures uses public OKX data. No API key or account login is required.")

st.caption("Data may be delayed, incomplete, rate-limited, or unavailable. Order-book imbalance is a snapshot and can change instantly. This tool does not detect every liquidity sweep or fake breakout.")

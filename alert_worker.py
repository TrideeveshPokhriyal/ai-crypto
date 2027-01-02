import json
import os
import time
import requests
import pandas as pd
from pathlib import Path

OKX = "https://www.okx.com"
TOPIC = "ai-crypto-alerts-7f3c91b8d2e64a5f"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
TFS = {"5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H"}
STATE_FILE = Path("last_signals.json")
FUTURES_BALANCE_USDT = float(os.getenv("FUTURES_BALANCE_USDT") or "0")
RISK_PER_TRADE_PCT = 0.5
PORTFOLIO_RISK_CAP_PCT = 1.0
MAX_MARGIN_USAGE_PCT = 50.0
MAX_POSITIONS = 2
LEVERAGE_CEILING = 2.0
session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 crypto-alert-scanner/1.0"})

def get(path, params):
    r = session.get(OKX + path, params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data.get("code") != "0":
        raise RuntimeError(data.get("msg", "OKX API error"))
    return data.get("data", [])

def inst(symbol):
    return symbol[:-4] + "-USDT-SWAP"

def candles(symbol, tf, limit=300):
    rows = get("/api/v5/market/candles", {"instId": inst(symbol), "bar": TFS[tf], "limit": str(limit)})
    rows = list(reversed(rows))
    df = pd.DataFrame(rows, columns=["ts","open","high","low","close","vol","volCcy","volCcyQuote","confirm"])
    for col in ["open","high","low","close","volCcy"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["confirm"].astype(str).str.strip() == "1"]
    df = df.dropna(subset=["open", "high", "low", "close", "volCcy"])
    if len(df) < 30:
        raise RuntimeError(f"Not enough confirmed candles: {len(df)}")
    df["volume"] = df["volCcy"]
    return df.reset_index(drop=True)

def imbalance(symbol):
    rows = get("/api/v5/market/books", {"instId": inst(symbol), "sz": "50"})
    if not rows:
        raise RuntimeError("Order book unavailable")
    book = rows[0]
    bid = sum(float(x[1]) for x in book["bids"])
    ask = sum(float(x[1]) for x in book["asks"])
    return (bid - ask) / max(bid + ask, 1e-9)

def metrics(symbol):
    i = inst(symbol)
    oi = get("/api/v5/public/open-interest", {"instType":"SWAP", "instId":i})
    fr = get("/api/v5/public/funding-rate", {"instId":i})
    tk = get("/api/v5/market/ticker", {"instId":i})
    if not oi or not fr or not tk:
        raise RuntimeError("Funding/OI/ticker unavailable")
    return float(oi[0]["oiUsd"]), float(fr[0]["fundingRate"]), float(tk[0]["last"])

def analyze(df):
    close = df["close"]
    e20 = close.ewm(span=20, adjust=False).mean()
    e50 = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - 100 / (1 + rs)
    avg_vol = df["volume"].rolling(20).mean()
    return {
        "close": float(close.iloc[-1]),
        "ema20": float(e20.iloc[-1]),
        "ema50": float(e50.iloc[-1]),
        "rsi": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
        "volx": float(df["volume"].iloc[-1] / avg_vol.iloc[-1]) if pd.notna(avg_vol.iloc[-1]) and avg_vol.iloc[-1] else 1.0,
    }

def scan(symbol):
    a = {tf: analyze(candles(symbol, tf)) for tf in TFS}
    ob = imbalance(symbol)
    oi, funding, mark = metrics(symbol)
    up = sum(a[tf]["ema20"] > a[tf]["ema50"] for tf in TFS)
    down = sum(a[tf]["ema20"] < a[tf]["ema50"] for tf in TFS)
    rsi, vol = a["15m"]["rsi"], a["15m"]["volx"]
    score = 2 if up >= 3 else (-2 if down >= 3 else 0)
    score += 1 if rsi > 52 else (-1 if rsi < 48 else 0)
    score += 1 if ob > .12 else (-1 if ob < -.12 else 0)
    score += 1 if vol >= 1.5 else 0
    score += -1 if funding > .001 else (1 if funding < -.001 else 0)

    # A sweep occurs when a closed 15m candle briefly takes a recent
    # 20-candle high/low, then closes back inside that prior range.
    df = candles(symbol, "15m", 80)
    prior = df.iloc[-21:-1]
    last = df.iloc[-1]
    prior_high = float(prior["high"].max())
    prior_low = float(prior["low"].min())
    bearish_sweep = float(last["high"]) > prior_high and float(last["close"]) < prior_high
    bullish_sweep = float(last["low"]) < prior_low and float(last["close"]) > prior_low
    sweep = "BEARISH" if bearish_sweep else ("BULLISH" if bullish_sweep else "None")
    if bearish_sweep:
        score -= 1
    elif bullish_sweep:
        score += 1

    # Do not issue a directional alert against a fresh sweep/reversal clue.
    signal = "LONG" if score >= 3 and not bearish_sweep else ("SHORT" if score <= -3 and not bullish_sweep else "NO TRADE")
    if signal == "NO TRADE":
        strength = "NO SIGNAL"
    elif abs(score) >= 4 and max(up, down) >= 3 and vol >= 1.0:
        strength = "STRONG"
    else:
        strength = "MEDIUM"

    prev_close = df["close"].shift()
    tr = pd.concat([(df["high"]-df["low"]), (df["high"]-prev_close).abs(), (df["low"]-prev_close).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    entry = mark
    if signal == "LONG":
        sl = entry - 1.5 * atr
        targets = [entry + 1.5*atr, entry + 2.5*atr, entry + 3.5*atr]
    elif signal == "SHORT":
        sl = entry + 1.5 * atr
        targets = [entry - 1.5*atr, entry - 2.5*atr, entry - 3.5*atr]
    else:
        sl, targets = None, []
    return {"signal":signal, "score":score, "strength":strength, "sweep":sweep,
            "entry":entry, "sl":sl, "targets":targets, "rsi":rsi, "volx":vol,
            "oi":oi, "funding":funding, "up":up, "down":down}
def fmt(v):
    return f"{v:.8g}"

def notify(symbol, result, plan):
    direction = result["signal"]
    sl = fmt(result["sl"])
    t = [fmt(x) for x in result["targets"]]
    rr = "1:1 / 1:1.67 / 1:2.33"
    sweep_icon = "❌" if result["sweep"] == "None" else "⚠️"
    side = "🔴 SHORT" if direction == "SHORT" else "🟢 LONG"
    body = (
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{side}  •  {symbol}     {result['strength']}\n"
        f"SCORE  {result['score']:+d}     R:R  {rr}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"ENTRY       {fmt(result['entry'])}\n"
        f"STOP LOSS   {sl}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🎯 TARGET 1  {t[0]}\n"
        f"🎯 TARGET 2  {t[1]}\n"
        f"🎯 TARGET 3  {t[2]}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        + (f"TRADE PLAN APPROVED\nMARGIN {plan['margin']:.4f} USDT\nPOSITION {plan['notional']:.4f} USDT at {LEVERAGE_CEILING:.0f}x\nMAX SL LOSS {plan['risk']:.4f} USDT\nBALANCE LEFT {plan['remaining']:.4f} USDT\n" if plan["approved"] else "TRADE PLAN SKIP: " + plan["reason"] + "\n")
        + f"--------------------\\n"
        f"TREND       ↑ {result['up']}/4  •  ↓ {result['down']}/4\n"
        f"RSI 15m     {result['rsi']:.1f}   |   VOL {result['volx']:.2f}x\n"
        f"{sweep_icon} SWEEP       {result['sweep']}\n"
        f"FUNDING     {result['funding'] * 100:.6g}%\n"
        f"OPEN INT.   ${result['oi']:,.2f} USD\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        "RESEARCH ALERT • Verify live price. Not a trade instruction."
    )
    response = session.post("https://ntfy.sh/" + TOPIC, data=body.encode("utf-8"),
        headers={"Title": f"{direction} | {symbol}",
                 "Priority":"high", "Content-Type":"text/plain; charset=utf-8",
                 "Tags":"chart_with_downwards_trend" if direction == "SHORT" else "chart_with_upwards_trend"},
        timeout=15)
    response.raise_for_status()

def main():
    try:
        state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    except Exception:
        state = {}
    changed = False
    now = time.time()
    cooldown_seconds = 30 * 60
    used_risk = 0.0
    used_margin = 0.0
    accepted_positions = 0
    risk_cap = FUTURES_BALANCE_USDT * PORTFOLIO_RISK_CAP_PCT / 100.0
    trade_risk_cap = FUTURES_BALANCE_USDT * RISK_PER_TRADE_PCT / 100.0
    margin_cap = FUTURES_BALANCE_USDT * MAX_MARGIN_USAGE_PCT / 100.0

    for symbol in SYMBOLS:
        try:
            result = scan(symbol)
            signal = result["signal"]

            # The score threshold and fresh-sweep veto in scan() are the
            # confirmation rules. Do not apply a second stricter gate here;
            # it caused valid scanner signals to be silently discarded.

            old = state.get(symbol, "NO TRADE")
            if isinstance(old, dict):
                previous = old.get("signal", "NO TRADE")
                last_sent_signal = old.get("last_sent_signal", "")
                last_sent_at = float(old.get("last_sent_at", 0) or 0)
            else:
                previous = old
                last_sent_signal = old if old in ("LONG", "SHORT") else ""
                last_sent_at = 0

            should_send = (
                signal in ("LONG", "SHORT")
                and signal != previous
                and (
                    signal != last_sent_signal
                    or now - last_sent_at >= cooldown_seconds
                )
            )

            if should_send:
                stop_fraction = abs(float(result["sl"]) - float(result["entry"])) / max(float(result["entry"]), 1e-12)
                risk = min(trade_risk_cap, risk_cap - used_risk)
                notional = risk / stop_fraction if stop_fraction > 0 and risk > 0 else 0.0
                margin = notional / LEVERAGE_CEILING
                plan = {"approved": False, "reason": "Balance/risk limit"}
                if FUTURES_BALANCE_USDT > 0 and stop_fraction > 0 and accepted_positions < MAX_POSITIONS and risk > 0 and margin <= margin_cap - used_margin:
                    used_risk += risk
                    used_margin += margin
                    accepted_positions += 1
                    plan = {"approved": True, "risk": risk, "notional": notional, "margin": margin, "remaining": max(0.0, FUTURES_BALANCE_USDT - used_margin)}
                elif FUTURES_BALANCE_USDT <= 0:
                    plan["reason"] = "Futures balance not configured"
                elif accepted_positions >= MAX_POSITIONS:
                    plan["reason"] = "Maximum 2 positions reached"
                elif risk <= 0:
                    plan["reason"] = "Portfolio risk cap reached"
                elif margin > margin_cap - used_margin:
                    plan["reason"] = "50% margin-use cap would be exceeded"
                notify(symbol, result, plan)
                print(f"Sent {symbol} {signal} sizing={'APPROVED' if plan['approved'] else 'SKIP'}")
                last_sent_signal = signal
                last_sent_at = now
            elif signal in ("LONG", "SHORT") and signal != previous:
                print(f"{symbol}: duplicate {signal} suppressed by 30-minute cooldown")
            elif signal == "NO TRADE" and previous != "NO TRADE":
                print(f"{symbol} returned to NO TRADE")

            state[symbol] = {
                "signal": signal,
                "last_sent_signal": last_sent_signal,
                "last_sent_at": last_sent_at
            }
            changed = True
        except Exception as exc:
            print(f"{symbol}: ERROR: {exc}")

    if changed:
        STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")


def self_test():
    # Synthetic 1% stop-distance test: verifies sizing and ntfy delivery only.
    if FUTURES_BALANCE_USDT <= 0:
        raise RuntimeError("FUTURES_BALANCE_USDT secret is missing or zero")
    entry, sl = 100.0, 99.0
    stop_fraction = abs(sl - entry) / entry
    risk_cap = FUTURES_BALANCE_USDT * PORTFOLIO_RISK_CAP_PCT / 100.0
    trade_risk_cap = FUTURES_BALANCE_USDT * RISK_PER_TRADE_PCT / 100.0
    margin_cap = FUTURES_BALANCE_USDT * MAX_MARGIN_USAGE_PCT / 100.0
    risk = min(trade_risk_cap, risk_cap)
    notional = risk / stop_fraction
    margin = notional / LEVERAGE_CEILING
    approved = margin <= margin_cap and risk > 0
    if not approved:
        raise RuntimeError("Sizing self-test failed: margin/risk cap")
    remaining = max(0.0, FUTURES_BALANCE_USDT - margin)
    body = (
        "CRYPTO RADAR • SYSTEM TEST (NO LIVE TRADE)\\n"
        "ntfy delivery: PASS (server accepted request)\\n"
        "Automatic sizing: PASS\\n"
        f"Test balance: {FUTURES_BALANCE_USDT:.4f} USDT\\n"
        f"Risk limit: {risk:.4f} USDT\\n"
        f"Position notional: {notional:.4f} USDT\\n"
        f"Margin at {LEVERAGE_CEILING:.0f}x: {margin:.4f} USDT\\n"
        f"Max SL loss: {risk:.4f} USDT\\n"
        f"Balance after margin: {remaining:.4f} USDT\\n"
        "Synthetic test values only. No order was placed."
    )
    response = session.post(
        "https://ntfy.sh/" + TOPIC,
        data=body.encode("utf-8"),
        headers={"Title": "Crypto Radar | SYSTEM TEST", "Priority": "high",
                 "Content-Type": "text/plain; charset=utf-8", "Tags": "white_check_mark"},
        timeout=15,
    )
    response.raise_for_status()
    print(f"SELF-TEST PASS: ntfy HTTP {response.status_code}; sizing approved; margin={margin:.4f}; risk={risk:.4f}")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()

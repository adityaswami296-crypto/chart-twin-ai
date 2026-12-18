import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Chart-Twin AI Scanner", layout="wide")
st.title("Chart-Twin Historical Matchmaker (Nifty 50)")

# ================= SIDEBAR SETTINGS =================
# ================= SIDEBAR TOP SEARCH POPOVER =================
with st.sidebar.popover("🔍 Search Stock", use_container_width=True):
    quick_ticker = st.text_input("Stock Symbol (e.g. RELIANCE, TCS, JIOFIN)", value="", key="quick_search").upper().strip()
    quick_search_btn = st.button("Search", key="quick_search_btn", use_container_width=True)
st.sidebar.divider()

st.sidebar.header("Scanner Settings")
virtual_capital = st.sidebar.number_input("Virtual Capital (₹)", min_value=1000, value=5000, step=500)
risk_pct = st.sidebar.slider("Max Risk per Trade (%)", 0.5, 5.0, 2.0, 0.5)
window = st.sidebar.slider("Pattern Window (Days)", 15, 60, 30)
forward_days = st.sidebar.slider("Forward Hold (Days)", 5, 25, 12)
target_pct = st.sidebar.number_input("Target (%)", value=8.0, step=0.5)
sl_pct = st.sidebar.number_input("Stop-Loss (%)", value=-4.0, step=0.5)
min_win_rate = st.sidebar.slider("Min Twin Win-Rate (%)", 40, 90, 50)
min_vol_ratio = st.sidebar.slider("Min Volume Ratio (vs 20-day avg)", 0.5, 2.5, 1.0, 0.1)
use_ma50 = st.sidebar.checkbox("Require Price > 50-DMA (Uptrend Filter)", value=True)

UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "KOTAKBANK.NS",
    "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "ULTRACEMCO.NS",
    "BAJFINANCE.NS", "M&M.NS", "NTPC.NS", "POWERGRID.NS", "TATASTEEL.NS",
    "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "ASIANPAINT.NS", "HINDUNILVR.NS",
    "JSWSTEEL.NS", "GRASIM.NS", "DRREDDY.NS", "CIPLA.NS", "EICHERMOT.NS",
    "BAJAJFINSV.NS", "NESTLEIND.NS", "TATAMOTORS.NS", "COALINDIA.NS", "ONGC.NS",
    "BPCL.NS", "INDUSINDBK.NS", "APOLLOHOSP.NS", "DIVISLAB.NS", "TECHM.NS",
    "HEROMOTOCO.NS", "BRITANNIA.NS", "HINDALCO.NS", "TATACONSUM.NS", "SBILIFE.NS",
    "HDFCLIFE.NS", "UPL.NS", "BAJAJ-AUTO.NS", "SHRIRAMFIN.NS", "TRENT.NS"
]

def normalize_series(arr):
    arr = np.array(arr, dtype=float)
    rng = arr.max() - arr.min()
    return np.zeros_like(arr) if rng == 0 else (arr - arr.min()) / rng

def cosine_similarity(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom != 0 else 0.0

def make_signature(close_vals, vol_vals):
    return np.concatenate([
        normalize_series(close_vals) * 0.7,
        normalize_series(vol_vals) * 0.3
    ])

@st.cache_data(ttl=3600)
def load_and_index(tickers, win, fwd):
    data = yf.download(tickers, period="5y", interval="1d", group_by="ticker", progress=False)
    history = []
    valid_dfs = {}
    for ticker in tickers:
        if ticker not in data.columns.levels[0]:
            continue
        df = data[ticker].dropna()
        if len(df) < 100:
            continue
        valid_dfs[ticker] = df
        closes = df["Close"].values
        vols = df["Volume"].values
        dates = df.index
        max_i = len(df) - win - fwd
        for i in range(0, max_i, 3):
            entry_price = closes[i + win - 1]
            future = closes[i + win : i + win + fwd]
            history.append({
                "ticker": ticker,
                "end_date": dates[i + win - 1].strftime("%Y-%m-%d"),
                "sig": make_signature(closes[i : i + win], vols[i : i + win]),
                "norm_close": normalize_series(closes[i : i + win]),
                "max_gain": ((future.max() - entry_price) / entry_price) * 100,
                "min_loss": ((future.min() - entry_price) / entry_price) * 100,
                "final_ret": ((future[-1] - entry_price) / entry_price) * 100
            })
    return valid_dfs, history

if st.button("Run Full Nifty 50 Scan"):
    with st.spinner("Downloading 5-year Nifty 50 data & scanning patterns..."):
        valid_dfs, history_windows = load_and_index(UNIVERSE, window, forward_days)

    signals = []
    for ticker, df in valid_dfs.items():
        closes = df["Close"].values
        vols = df["Volume"].values
        curr_price = float(closes[-1])
        ma50 = float(pd.Series(closes).rolling(50).mean().iloc[-1])

        if use_ma50 and curr_price <= ma50:
            continue

        avg_vol20 = float(pd.Series(vols).rolling(20).mean().iloc[-2])
        vol_ratio = float(vols[-1]) / avg_vol20 if avg_vol20 > 0 else 0
        if vol_ratio < min_vol_ratio:
            continue

        curr_sig = make_signature(closes[-window:], vols[-window:])
        matches = []
        for hw in history_windows:
            if hw["ticker"] == ticker:
                continue
            sim = cosine_similarity(curr_sig, hw["sig"])
            if sim >= 0.90:
                matches.append((sim, hw))

        if len(matches) < 5:
            continue

        matches.sort(key=lambda x: x[0], reverse=True)
        top_matches = matches[:10]
        wins = sum(1 for _, m in top_matches if m["max_gain"] >= target_pct)
        win_rate = (wins / len(top_matches)) * 100
        avg_ret = float(np.mean([m["final_ret"] for _, m in top_matches]))

        if win_rate >= min_win_rate:
            target_price = curr_price * (1 + target_pct / 100)
            sl_price = curr_price * (1 + sl_pct / 100)
            risk_per_share = curr_price - sl_price
            max_risk_rs = virtual_capital * (risk_pct / 100)
            qty = max(1, int(max_risk_rs // risk_per_share))

            signals.append({
                "Stock": ticker,
                "Price (₹)": round(curr_price, 2),
                "50-DMA (₹)": round(ma50, 2),
                "Vol Ratio": round(vol_ratio, 2),
                "Win Rate (%)": round(win_rate, 1),
                "Wins/10": f"{wins}/{len(top_matches)}",
                "Avg Return (%)": round(avg_ret, 2),
                "Target (₹)": round(target_price, 2),
                "Stop-Loss (₹)": round(sl_price, 2),
                "Qty": qty,
                "_curr_norm": normalize_series(closes[-window:]),
                "_top3": top_matches[:3]
            })

    st.session_state["signals"] = sorted(signals, key=lambda x: (x["Win Rate (%)"], x["Avg Return (%)"]), reverse=True)

if "signals" in st.session_state:
    sigs = st.session_state["signals"]
    if not sigs:
        st.warning("Is filter setting par aaj koi stock pass nahi hua. Sidebar se Min Win-Rate ya Volume Ratio thoda kam karke try karo.")
    else:
        df_out = pd.DataFrame([{k: v for k, v in s.items() if not k.startswith("_")} for s in sigs])
        st.subheader(f"Top Qualified Setups ({len(df_out)} found)")
        st.dataframe(df_out, use_container_width=True)

        csv = df_out.to_csv(index=False).encode("utf-8")
        st.download_button("Download Paper-Trade Log (CSV)", csv, "chart_twin_setups.csv", "text/csv")

        st.subheader("Visual Twin Verification")
        selected = st.selectbox("Select Stock to Inspect Chart", [s["Stock"] for s in sigs])
        s = next(x for x in sigs if x["Stock"] == selected)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(s["_curr_norm"], label=f"CURRENT: {s['Stock']}", linewidth=2.8, color="black")
        for i, (sim, m) in enumerate(s["_top3"], 1):
            ax.plot(m["norm_close"], linestyle="--",
                    label=f"Twin #{i}: {m['ticker']} ({m['end_date']}) - {sim*100:.1f}%")
        ax.set_title(f"{s['Stock']} vs Top 3 Historical Twins")
        ax.set_xlabel(f"Trading Days (0 to {window})")
        ax.set_ylabel("Normalized Price (0-1)")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
# ================= NIFTY 50 INDEX CHECK & COMPARE =================
st.divider()
st.subheader("Nifty 50 Index (^NSEI) - Pattern & Trend Check")

if st.button("Load & Compare Nifty 50 (^NSEI)"):
    with st.spinner("Loading 5-year Nifty 50 data..."):
        nifty_df = yf.download("^NSEI", period="5y", interval="1d", progress=False).dropna()
        n_closes = nifty_df["Close"].values.flatten()
        n_curr = float(n_closes[-1])
        n_ma50 = float(pd.Series(n_closes).rolling(50).mean().iloc[-1])

        st.metric(
            label="Nifty 50 Close (yfinance)",
            value=f"{n_curr:,.2f}",
            delta=f"{'Above' if n_curr > n_ma50 else 'Below'} 50-DMA ({n_ma50:,.2f})"
        )

        # Last 30 trading days Nifty normalized chart
        n_last = n_closes[-window:]
        fig_n, ax_n = plt.subplots(figsize=(10, 4))
        ax_n.plot(normalize_series(n_last), label="Nifty 50 (Last 30 Days)", linewidth=2.5, color="blue")

        # Agar upar koi stock selected hai toh usse overlap karke compare karo
        if "signals" in st.session_state and st.session_state["signals"]:
            s_comp = st.session_state["signals"][0]
            ax_n.plot(s_comp["_curr_norm"], label=f"{s_comp['Stock']} (Last 30 Days)", linewidth=2.2, color="black", linestyle="--")

        ax_n.set_title("Nifty 50 vs Top Scanned Stock (Normalized 0-1)")
        ax_n.set_xlabel(f"Trading Days (0 to {window})")
        ax_n.set_ylabel("Normalized Price (0-1)")
        ax_n.legend()
        ax_n.grid(alpha=0.3)
        st.pyplot(fig_n)
# ================= UNIVERSAL STOCK SEARCH & COMPARE =================
st.divider()
st.subheader("Search & Compare Any Stock (NSE)")

search_ticker = st.text_input("Stock Symbol likho (e.g., RELIANCE, TCS, ONGC, ZOMATO)", value="ONGC").upper().strip()
bottom_btn = st.button("Search & Compare with Nifty 50")

if quick_search_btn and quick_ticker:
    search_ticker = quick_ticker

if bottom_btn or (quick_search_btn and quick_ticker):
    if search_ticker:

   
    # Smart India + International Ticker Detection
        us_or_crypto = {"AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "NFLX", "AMD", "INTC", "BTC-USD", "ETH-USD"}
        if search_ticker.endswith(".NS") or search_ticker.endswith(".BO") or search_ticker.startswith("^") or "-" in search_ticker or search_ticker in us_or_crypto:
            full_ticker = search_ticker
        else:
            test_ns = yf.download(f"{search_ticker}.NS", period="5d", progress=False)
            full_ticker = f"{search_ticker}.NS" if not test_ns.empty else search_ticker

        with st.spinner(f"Loading {full_ticker} and Nifty 50..."):
            s_df = yf.download(full_ticker, period="1y", interval="1d", progress=False).dropna()
            n_df = yf.download("^NSEI", period="1y", interval="1d", progress=False).dropna()

            if s_df.empty:
                st.error(f"{full_ticker} ka data nahi mila. Spelling check karo.")
            else:
                s_close = s_df["Close"].values.flatten()
                n_close = n_df["Close"].values.flatten()

                s_curr = float(s_close[-1])
                s_ma50 = float(pd.Series(s_close).rolling(50).mean().iloc[-1])

                c1, c2 = st.columns(2)
                c1.metric(f"{full_ticker} Close", f"₹{s_curr:,.2f}", f"{'Above' if s_curr > s_ma50 else 'Below'} 50-DMA (₹{s_ma50:,.2f})")
                c2.metric("Nifty 50 Close", f"{float(n_close[-1]):,.2f}")

                # Last 30 days comparison chart
                s_norm = normalize_series(s_close[-window:])
                n_norm = normalize_series(n_close[-window:])

                                # Historical Twin Pattern Match (Isi stock ka pichla 3 saal ka data)
                hist_df = yf.download(full_ticker, period="3y", interval="1d", progress=False).dropna()
                hist_close = hist_df["Close"].values.flatten()
                curr_norm = normalize_series(hist_close[-window:])

                matches = []
                for i in range(0, len(hist_close) - window - forward_days - 5):
                    past_win = hist_close[i : i + window]
                    past_norm = normalize_series(past_win)
                    sim = np.corrcoef(curr_norm, past_norm)[0, 1]
                    if np.isnan(sim):
                        continue
                    fut_ret = (hist_close[i + window + forward_days] - hist_close[i + window]) / hist_close[i + window] * 100
                    matches.append((sim, hist_df.index[i + window].strftime("%Y-%m-%d"), fut_ret, past_norm))

                matches.sort(key=lambda x: x[0], reverse=True)
                top5 = matches[:5]

                avg_ret = np.mean([m[2] for m in top5]) if top5 else 0
                win_rate = np.mean([1 if m[2] > 0 else 0 for m in top5]) * 100 if top5 else 0

                if win_rate >= 60 and avg_ret > 1.5 and s_curr > s_ma50:
                    verdict = "🟢 TAKE TRADE (Strong Historical Bounce)"
                elif win_rate >= 40 and avg_ret > 0:
                    verdict = "🟡 WAIT / HOLD (Mixed History)"
                else:
                    verdict = "🔴 AVOID (History Weak hai / Downside Risk)"

                st.subheader(f"AI Verdict: {verdict}")
                v1, v2, v3 = st.columns(3)
                v1.metric("Twin Win-Rate", f"{win_rate:.0f}%")
                v2.metric(f"Avg {forward_days}-Day Return", f"{avg_ret:+.2f}%")
                v3.metric("50-DMA Trend", "Bullish" if s_curr > s_ma50 else "Bearish")

                fig_s, ax_s = plt.subplots(figsize=(10, 4))
                ax_s.plot(curr_norm, label=f"CURRENT: {full_ticker}", linewidth=3, color="black")
                for idx, (sim, dt, ret, p_norm) in enumerate(top5[:3], 1):
                    ax_s.plot(p_norm, linestyle="--", label=f"Twin #{idx} ({dt}) | Match: {sim*100:.0f}% | Next {forward_days}d: {ret:+.1f}%")
                ax_s.set_title(f"{full_ticker} — Current Chart vs Pichle 3 Saal ke Top 3 Twins")
                ax_s.set_xlabel(f"Trading Days (0 to {window})")
                ax_s.set_ylabel("Normalized Price (0-1)")
                ax_s.legend()
                ax_s.grid(alpha=0.3)
                st.pyplot(fig_s)

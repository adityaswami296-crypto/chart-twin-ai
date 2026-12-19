import requests
import yfinance as yf

# Tumhara exact ntfy topic naam
NTFY_TOPIC = "aditya_chart_twin"

# Nifty 50 ke top liquid stocks
NIFTY_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY",
    "ITC", "SBIN", "BHARTIARTL", "LT", "KOTAKBANK",
    "AXISBANK", "HINDUNILVR", "MARUTI", "SUNPHARMA", "TITAN",
    "BAJFINANCE", "ASIANPAINT", "NTPC", "ONGC", "POWERGRID",
    "TATAMOTORS", "TATASTEEL", "M&M", "ADANIENT", "ADANIPORTS",
    "WIPRO", "HCLTECH", "TECHM", "ULTRACEMCO", "JSWSTEEL"
]

def send_notification(title, message):
    requests.post(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=message.encode("utf-8"),
        headers={
            "Title": title,
            "Priority": "high",
            "Click": "https://chart-twin-ai.streamlit.app",
            "Tags": "chart_with_upwards_trend"
        },
        timeout=10
    )

def run_scan():
    alerts = []

    for symbol in NIFTY_STOCKS:
        try:
            df = yf.download(f"{symbol}.NS", period="1y", interval="1d", progress=False)
            if df is None or len(df) < 50:
                continue

            close = df["Close"].squeeze()
            volume = df["Volume"].squeeze()

            current_price = float(close.iloc[-1])
            prev_price = float(close.iloc[-2])
            high_52w = float(close.max())
            avg_vol_20 = float(volume.iloc[-21:-1].mean())
            today_vol = float(volume.iloc[-1])

            if avg_vol_20 <= 0:
                continue

            near_top = current_price >= (high_52w * 0.97)   # 52W High ke 3% ke andar
            move_pct = ((current_price - prev_price) / prev_price) * 100
            high_vol = today_vol >= (avg_vol_20 * 1.8)      # Normal se 1.8x zyada volume

            if (near_top and high_vol) or (abs(move_pct) >= 3.5 and high_vol):
                tag = "Breakout 🚀" if move_pct > 0 else "Breakdown 🔻"
                alerts.append(
                    f"{symbol}: ₹{current_price:.2f} ({move_pct:+.2f}%) | Vol {today_vol/avg_vol_20:.1f}x | {tag}"
                )
        except Exception:
            continue

    if alerts:
        body = "\n".join(alerts[:8])  # Top 8 alerts ek notification mein
        send_notification(
            f"Chart-Twin AI: {len(alerts)} Stock(s) Alert!",
            body
        )
    else:
        print("Aaj koi high-volume setup nahi mila.")

if __name__ == "__main__":
    run_scan()

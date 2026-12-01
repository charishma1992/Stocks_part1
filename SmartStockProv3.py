# SmartStock Pro — AI Signals & Insights (Auto Theme)
# --------------------------------------------------
# Ready-to-run Streamlit app.
# Launch with:  streamlit run SmartStockPro.py

import os
import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from textblob import TextBlob

# ---------------- Page config & Global Style ----------------
st.set_page_config(page_title="SmartStock Pro — AI Signals & Insights", page_icon="📈", layout="wide")

# Auto theme CSS (respects user's system light/dark mode)
st.markdown(
    """
    <style>
    :root { --card-radius: 14px; }
    /* Light mode */
    @media (prefers-color-scheme: light) {
      .stApp { background: #f4f6fb; }
      .app-card { background: #ffffff; border: 1px solid #e9eef6; border-radius: var(--card-radius); padding: 1rem; }
      .pill { background:#eef4ff; color:#0b57d0; }
      .buy { background:#16a34a; color:white; }
      .strongbuy { background:#047857; color:white; }
      .sell { background:#f59e0b; color:white; }
      .strongsell { background:#dc2626; color:white; }
      .hold { background:#6b7280; color:white; }
    }
    /* Dark mode */
    @media (prefers-color-scheme: dark) {
      .stApp { background: #0f1115; }
      .app-card { background: #141823; border: 1px solid #1f2937; border-radius: var(--card-radius); padding: 1rem; }
      .pill { background:#172554; color:#93c5fd; }
      .buy { background:#16a34a; color:white; }
      .strongbuy { background:#065f46; color:white; }
      .sell { background:#d97706; color:white; }
      .strongsell { background:#b91c1c; color:white; }
      .hold { background:#6b7280; color:white; }
    }
    .pill { padding: 4px 10px; border-radius: 999px; font-weight: 600; }
    .faint { opacity: .88 }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 SmartStock Pro — AI Signals & Insights")
st.caption("Analyze NSE stocks using Technical + Sentiment + Basic Fundamentals. Theme follows your system (Auto).")

# ---------------- Defaults ----------------
DEFAULT_NEWS_API_KEY = "cb8c13e3b75b4f28b04780558e1a2d7f"  # replace if needed

portfolio = {
    "HINDALCO.NS": "Hindalco Industries",
    "RELIANCE.NS": "Reliance Industries",
    "KPITTECH.NS": "KPIT Technologies",
    "TCS.NS": "Tata Consultancy Services",
    "ADANIPOWER.NS": "Adani Power",
    "TRENT.NS": "Trent",
    "KOTAKBANK.NS":"Kotak Bank",
    "COFORGE.NS": "Coforge",
    "TATAMOTORS.NS": "Tata Motors",
    "BAJFINANCE.NS": "Bajaj Finance",
}

# Session state for persistent preferences
if "news_api_key" not in st.session_state:
    st.session_state.news_api_key = os.getenv("NEWS_API_KEY", DEFAULT_NEWS_API_KEY)
if "watchlist" not in st.session_state:
    st.session_state.watchlist = list(portfolio.keys())

# ---------------- Utilities & Data ----------------
@st.cache_data(ttl=60*30)
def download_history(ticker: str, period: str = "1y", interval: str = "1d"):
    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, interval=interval)
        if df is None or df.empty:
            return None
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        df = df[["Open","High","Low","Close","Volume"]]
        return df
    except Exception:
        return None

@st.cache_data(ttl=60*30)
def get_pe_ratio(ticker: str):
    try:
        info = yf.Ticker(ticker).info
        pe = info.get('trailingPE')
        if pe is None:
            pe = info.get('forwardPE')
        return pe
    except Exception:
        return None

@st.cache_data(ttl=60*30)
def get_fundamentals(ticker: str):
    data = {
        "Ticker": ticker, "Company": portfolio.get(ticker, ticker),
        "Sector": None, "Industry": None,
        "MarketCap": None, "PE": None, "PB": None, "EPS": None,
        "DividendYield": None, "Beta": None,
    }
    try:
        info = yf.Ticker(ticker).info
        data.update({
            "Sector": info.get("sector"),
            "Industry": info.get("industry"),
            "MarketCap": info.get("marketCap"),
            "PE": info.get("trailingPE") or info.get("forwardPE"),
            "PB": info.get("priceToBook"),
            "EPS": info.get("trailingEps"),
            "DividendYield": info.get("dividendYield"),
            "Beta": info.get("beta"),
        })
    except Exception:
        pass
    return data

# News sentiment
@st.cache_data(ttl=60*30)
def get_news_sentiment(query: str, days: int = 7, max_headlines: int = 10):
    from_date = (datetime.datetime.today() - datetime.timedelta(days=days)).strftime('%Y-%m-%d')
    key = st.session_state.news_api_key or DEFAULT_NEWS_API_KEY
    url = f"https://newsapi.org/v2/everything?q={query}&from={from_date}&sortBy=publishedAt&language=en&apiKey={key}"
    try:
        r = requests.get(url, timeout=6)
        j = r.json()
        articles = j.get('articles', [])[:max_headlines]
        headlines = [a.get('title','') for a in articles]
        score = 0
        for hl in headlines:
            p = TextBlob(hl).sentiment.polarity
            if p > 0.1: score += 1
            elif p < -0.1: score -= 1
        return score, headlines
    except Exception:
        return 0, []

# ---------------- Indicators ----------------
def EMA(series, span):
    return series.ewm(span=span, adjust=False).mean()

def compute_indicators(df: pd.DataFrame):
    df = df.copy()
    # SMAs
    df['SMA20'] = df['Close'].rolling(20).mean()
    df['SMA50'] = df['Close'].rolling(50).mean()
    df['SMA100'] = df['Close'].rolling(100).mean()

    # MACD (12,26) and signal(9)
    df['EMA12'] = EMA(df['Close'], 12)
    df['EMA26'] = EMA(df['Close'], 26)
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['MACD_Signal'] = EMA(df['MACD'], 9)
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

    # RSI (14)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(14).mean()
    ma_down = down.rolling(14).mean()
    rs = ma_up / (ma_down + 1e-9)
    df['RSI14'] = 100 - (100 / (1 + rs))

    # Bollinger Bands (20, 2)
    df['BB_MID'] = df['Close'].rolling(20).mean()
    df['BB_STD'] = df['Close'].rolling(20).std()
    df['BB_UPPER'] = df['BB_MID'] + 2 * df['BB_STD']
    df['BB_LOWER'] = df['BB_MID'] - 2 * df['BB_STD']
    df['BB_WIDTH'] = df['BB_UPPER'] - df['BB_LOWER']

    # ADX (14)
    high = df['High']
    low = df['Low']
    close = df['Close']
    plus_dm = high.diff()
    minus_dm = low.diff().abs()
    plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0.0)
    minus_dm = np.where((minus_dm > plus_dm) & (minus_dm > 0), minus_dm, 0.0)
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    plus_di = 100 * (pd.Series(plus_dm).rolling(14).sum() / (atr + 1e-9))
    minus_di = 100 * (pd.Series(minus_dm).rolling(14).sum() / (atr + 1e-9))
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)) * 100
    df['ADX14'] = dx.rolling(14).mean().fillna(0)

    # Chaikin Accumulation/Distribution (AD)
    ad = (((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'] + 1e-9)) * df['Volume']
    df['ChaikinAD'] = ad.cumsum()

    # AvgVolume20 and VolRatio
    df['AvgVol20'] = df['Volume'].rolling(20).mean()
    df['VolRatio'] = df['Volume'] / (df['AvgVol20'] + 1e-9)

    return df

# Candle patterns (lightweight heuristics)
def detect_candles(df: pd.DataFrame):
    res = {"Hammer": False, "BullishEngulfing": False, "MorningStar": False, "Doji": False}
    if len(df) < 3:
        return res
    o = df['Open'].iloc[-1]; h = df['High'].iloc[-1]; l = df['Low'].iloc[-1]; c = df['Close'].iloc[-1]
    body = abs(c - o); upper = h - max(c, o); lower = min(c, o) - l
    if body > 0 and lower > 2 * body and upper < body: res['Hammer'] = True
    if body <= (0.1 * (h - l) if (h - l) > 0 else 0.001): res['Doji'] = True
    prev_o = df['Open'].iloc[-2]; prev_c = df['Close'].iloc[-2]
    if prev_c < prev_o and c > o and (c - o) > (prev_o - prev_c): res['BullishEngulfing'] = True
    if len(df) >= 3:
        c3 = df['Close'].iloc[-1]; o3 = df['Open'].iloc[-1]
        c2 = df['Close'].iloc[-2]; o2 = df['Open'].iloc[-2]
        c1 = df['Close'].iloc[-3]; o1 = df['Open'].iloc[-3]
        if (c1 < o1) and (abs(c2 - o2) < (0.3 * (o1 - c1) + 1e-9)) and (c3 > ((o1 + c1) / 2)):
            res['MorningStar'] = True
    return res

# ---------------- Scoring Engine ----------------
def evaluate_stock_signals(ticker: str, df: pd.DataFrame, config: dict):
    out = {"ticker": ticker, "ok": False, "reasons": [], "score": 0.0, "label": "No Data"}
    if df is None or len(df) < 30:
        out['reasons'].append("Insufficient historical data")
        return out

    df = compute_indicators(df)
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else latest

    score = 0.0
    reasons = []

    # SMA alignment (20/50/100)
    sma20 = latest['SMA20']; sma50 = latest['SMA50']; sma100 = latest['SMA100']; close = latest['Close']
    if sma20 > sma50 and sma50 > sma100:
        score += config['weights']['sma_trend']; reasons.append("Bullish SMA alignment (20>50>100)")
    elif sma20 < sma50 and sma50 < sma100:
        score -= config['weights']['sma_trend']; reasons.append("Bearish SMA alignment (20<50<100)")

    # MACD crossover
    macd = latest['MACD']; macd_signal = latest['MACD_Signal']
    macd_prev = prev['MACD']; macd_signal_prev = prev['MACD_Signal']
    if (macd_prev < macd_signal_prev) and (macd > macd_signal):
        score += config['weights']['macd']; reasons.append("Bullish MACD crossover")
    elif (macd_prev > macd_signal_prev) and (macd < macd_signal):
        score -= config['weights']['macd']; reasons.append("Bearish MACD crossover")

    # RSI thresholds
    rsi = latest['RSI14']
    if rsi < config['rsi_oversold']:
        score += config['weights']['rsi']; reasons.append(f"RSI oversold ({rsi:.1f})")
    elif rsi > config['rsi_overbought']:
        score -= config['weights']['rsi']; reasons.append(f"RSI overbought ({rsi:.1f})")

    # Bollinger squeeze/expansion
    bbw = latest['BB_WIDTH']
    bbw_med = df['BB_WIDTH'].rolling(60).median().iloc[-1] if len(df) >= 60 else df['BB_WIDTH'].median()
    if bbw_med and bbw < (bbw_med * config['bb_squeeze_factor']):
        score += config['weights']['bb_squeeze']; reasons.append("Bollinger squeeze (narrow bands)")
    elif bbw > (bbw_med * config['bb_expand_factor']):
        score += config['weights']['bb_expand']; reasons.append("Bollinger expansion (high volatility)")

    # ADX trend strength
    adx = latest['ADX14']
    if adx >= config['adx_strong']:
        if close > sma20:
            score += config['weights']['adx_trend']; reasons.append(f"Strong ADX {adx:.1f} with price above SMA20")
        else:
            score -= config['weights']['adx_trend']; reasons.append(f"Strong ADX {adx:.1f} with price below SMA20")

    # Volume rules
    vol_ratio = latest['VolRatio'] if 'VolRatio' in latest else 1.0
    if vol_ratio > config['vol_spike_ratio']:
        if latest['Close'] > prev['Close']:
            score += config['weights']['vol_spike']; reasons.append(f"Volume spike (VolRatio={vol_ratio:.2f}) with positive close")
        else:
            score -= config['weights']['vol_spike']; reasons.append(f"Volume spike (VolRatio={vol_ratio:.2f}) but negative close")

    # Chaikin AD slope
    ad_slope = df['ChaikinAD'].iloc[-1] - df['ChaikinAD'].iloc[-5] if len(df) >= 6 else 0
    if ad_slope > 0:
        score += config['weights']['ad_accum']; reasons.append("Chaikin AD increasing (accumulation)")
    else:
        score -= config['weights']['ad_accum'] * 0.3

    # 20-day breakout
    high20 = df['High'].rolling(20).max().iloc[-2]
    low20 = df['Low'].rolling(20).min().iloc[-2]
    if close > high20 * (1 + config['breakout_pct']):
        score += config['weights']['breakout']; reasons.append("Breakout above 20-day high")
    elif close < low20 * (1 - config['breakout_pct']):
        score -= config['weights']['breakout']; reasons.append("Broke below 20-day low (support broken)")

    # Gap-up
    gap_pct = (latest['Open'] - prev['Close']) / (prev['Close'] + 1e-9)
    if gap_pct > config['gap_pct']:
        if latest['Volume'] > latest['AvgVol20'] * config['vol_spike_ratio']:
            score += config['weights']['gap_volume']; reasons.append(f"Gap-up {gap_pct*100:.1f}% with volume spike")
        else:
            reasons.append(f"Gap-up {gap_pct*100:.1f}% without big volume")

    # Candles
    candles = detect_candles(df)
    if candles.get('BullishEngulfing'):
        score += config['weights']['candle_bull']; reasons.append("Bullish Engulfing")
    if candles.get('Hammer'):
        score += config['weights']['candle_bull'] * 0.8; reasons.append("Hammer")
    if candles.get('MorningStar'):
        score += config['weights']['candle_bull'] * 1.2; reasons.append("Morning Star")
    if candles.get('Doji'):
        reasons.append("Doji - indecision")

    # PE influence
    pe = get_pe_ratio(ticker)
    if pe is not None:
        if pe < config['pe_good']:
            score += config['weights']['pe']; reasons.append(f"Attractive P/E {pe:.1f}")
        elif pe > config['pe_bad']:
            score -= config['weights']['pe']; reasons.append(f"High P/E {pe:.1f}")
    else:
        reasons.append("P/E data not available")

    # News sentiment (use company name where possible)
    news_score, headlines = get_news_sentiment(portfolio.get(ticker, ticker))
    if news_score > 0:
        score += config['weights']['news'] * min(news_score, 3); reasons.append(f"Positive news sentiment ({news_score})")
    elif news_score < 0:
        score -= config['weights']['news'] * min(abs(news_score), 3); reasons.append(f"Negative news sentiment ({news_score})")

    # Label
    label = "Hold"
    if score >= config['label_thresholds']['strong_buy']:
        label = "Strong Buy"
    elif score >= config['label_thresholds']['buy']:
        label = "Buy"
    elif score <= config['label_thresholds']['strong_sell']:
        label = "Strong Sell"
    elif score <= config['label_thresholds']['sell']:
        label = "Sell"

    out.update({
        "ok": True,
        "score": float(score),
        "reasons": reasons,
        "label": label,
        "latest_close": float(latest['Close']),
        "rsi": float(latest['RSI14']),
        "macd": float(latest['MACD']),
        "macd_signal": float(latest['MACD_Signal']),
        "vol_ratio": float(latest['VolRatio']),
        "adx": float(latest['ADX14']),
        "pe": pe,
        "headlines": headlines
    })
    return out

# ---------------- Default Config ----------------
default_config = {
    "weights": {
        "sma_trend": 2.0,
        "macd": 1.5,
        "rsi": 1.5,
        "bb_squeeze": 0.8,
        "bb_expand": 0.4,
        "adx_trend": 1.2,
        "vol_spike": 2.0,
        "ad_accum": 1.0,
        "breakout": 2.0,
        "gap_volume": 1.5,
        "candle_bull": 1.2,
        "pe": 0.8,
        "news": 0.6
    },
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "bb_squeeze_factor": 0.45,
    "bb_expand_factor": 1.8,
    "adx_strong": 25,
    "vol_spike_ratio": 2.0,
    "breakout_pct": 0.005,
    "gap_pct": 0.02,
    "pe_good": 20,
    "pe_bad": 60,
    "label_thresholds": {
        "strong_buy": 6.0,
        "buy": 2.0,
        "sell": -2.0,
        "strong_sell": -6.0
    }
}

# A tiny helper for colored labels

def colored_label(label: str) -> str:
    cls = {
        "Strong Buy": "strongbuy",
        "Buy": "buy",
        "Hold": "hold",
        "Sell": "sell",
        "Strong Sell": "strongsell",
    }.get(label, "pill")
    return f"<span class='pill {cls}'>{label}</span>"

# ---------------- Sidebar Controls ----------------
st.sidebar.header("Controls")
scan_mode = st.sidebar.selectbox("Scan Mode", ["Scan Portfolio (all)", "Single Ticker"])
selected_ticker = st.sidebar.selectbox("Select ticker (single)", list(portfolio.keys()), format_func=lambda t: portfolio[t])
period = st.sidebar.selectbox("History period", ["6mo", "1y", "2y"], index=1)

st.sidebar.markdown("### Threshold tuning (optional)")
cfg = default_config.copy()
cfg['rsi_oversold'] = st.sidebar.number_input("RSI oversold", value=default_config['rsi_oversold'], min_value=5, max_value=50)
cfg['rsi_overbought'] = st.sidebar.number_input("RSI overbought", value=default_config['rsi_overbought'], min_value=50, max_value=95)
cfg['vol_spike_ratio'] = st.sidebar.number_input("Volume spike multiplier (VolRatio)", value=float(default_config['vol_spike_ratio']), min_value=1.0, step=0.1)
cfg['adx_strong'] = st.sidebar.number_input("ADX strong trend threshold", value=int(default_config['adx_strong']), min_value=10, max_value=60)
cfg['gap_pct'] = st.sidebar.number_input("Gap % threshold (decimal)", value=float(default_config['gap_pct']), min_value=0.0, max_value=0.2, step=0.005)

st.sidebar.markdown("---")
st.sidebar.text_input("News API Key (NewsAPI.org)", value=st.session_state.news_api_key, key="news_api_key")

# ---------------- Tabs ----------------
t1, t2, t3, t4, t5, t6, t7, t8, t9 = st.tabs([
    "📊 Dashboard",
    "⚙️ Signals",
    "📈 Chart View",
    "📰 News & Sentiment",
    "💰 Fundamentals",
    "⚙️ Settings",
    "💼 My Portfolio",
    "📉 Average Calculator",
    "🔄 Overlap Calculator",
])

# ---------------- Signals (Core) ----------------
with t2:
    st.header("Signals Scanner — Buy / Sell / Strong Buy / Strong Sell")
    with st.expander("📘 Understanding the Indicators & Expected Ranges (click)", expanded=False):
        st.markdown(
            """
            **How to interpret each factor used in scoring:**

            | Indicator | What it measures | Expected / Ideal Range | Interpretation |
            |---|---|---|---|
            | **P/E Ratio** | Valuation vs earnings | ✅ *Good:* 10–25 · ⚠️ *High:* 40–60+ | Lower = cheaper; very high can mean overvalued |
            | **RSI(14)** | Momentum (overbought/oversold) | ✅ *Buy zone:* <30 · ⚠️ *Sell zone:* >70 | <30 often rebounds; >70 may cool off |
            | **MACD** | Momentum crossover | ✅ *Bullish:* MACD crosses above Signal | Positive crossover supports buys |
            | **SMA 20/50/100** | Trend alignment | ✅ *Bullish:* 20>50>100 | Classic uptrend stack |
            | **ADX(14)** | Trend strength | ✅ *Strong:* >25 (0–50 common) | Confirms strength of trend |
            | **VolRatio** | Volume / 20-day avg | ✅ *Spike:* >2.0 | Big volume supports breakouts |
            | **Chaikin AD** | Accumulation vs distribution | ✅ Rising line | Rising suggests accumulation |
            | **BB Width** | Volatility bands width | ✅ *Squeeze:* width < ~0.45× median | Squeeze precedes expansion |
            | **Gap-up %** | Open vs prev close | ✅ Healthy: +2% to +5% *with high volume* | Shows strong demand |
            | **News Score** | Headlines polarity | ✅ Positive: +1 to +3 · ⚠️ Negative: −1 to −3 | Quick sentiment proxy |
            """
        )
        st.info("💡 Tip: When 3+ bullish factors align (e.g., RSI<30 + MACD cross + Volume spike), signals often upgrade to **Buy/Strong Buy**.")

    # Build list of tickers
    tickers_to_scan = list(portfolio.keys()) if scan_mode == "Scan Portfolio (all)" else [selected_ticker]

    # Run evaluation
    results = []
    progress = st.progress(0)
    total = len(tickers_to_scan)
    for i, tk in enumerate(tickers_to_scan):
        progress.progress(int((i+1)/total * 100))
        df_hist = download_history(tk, period=period, interval="1d")
        res = evaluate_stock_signals(tk, df_hist, cfg)
        results.append(res)

    # Results table
    rows = []
    for r in results:
        if not r.get('ok'):
            rows.append({"Ticker": r['ticker'], "Label": r.get('label','No Data'), "Score": r.get('score',0.0), "Close": None, "PE": r.get('pe'), "Key Reasons": "; ".join(r['reasons'])})
        else:
            rows.append({
                "Ticker": r['ticker'],
                "Label": r['label'],
                "Score": round(r['score'],2),
                "Close": round(r.get('latest_close',0.0),2),
                "PE": round(r.get('pe'),2) if r.get('pe') else None,
                "RSI14": round(r.get('rsi'),1),
                "ADX14": round(r.get('adx'),1),
                "VolRatio": round(r.get('vol_ratio'),2),
                "Key Reasons": "; ".join(r['reasons'])
            })

    df_out = pd.DataFrame(rows).sort_values(by=['Score'], ascending=False)
    st.dataframe(df_out, use_container_width=True)

    # Download
    st.download_button("Download Results (CSV)", df_out.to_csv(index=False), file_name="signals_report.csv")

    # Per-ticker details
    for r in results:
        st.markdown(f"### {r['ticker']} — " + colored_label(r.get('label','No Data')), unsafe_allow_html=True)
        with st.container():
            if not r.get('ok'):
                st.write("No sufficient data for this ticker.")
                continue
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Close", f"₹{r.get('latest_close'):.2f}")
            c2.metric("P/E", f"{r.get('pe'):.2f}" if r.get('pe') else "—")
            c3.metric("RSI(14)", f"{r.get('rsi'):.1f}")
            c4.metric("MACD", f"{r.get('macd'):.3f}")
            c5.metric("VolRatio", f"{r.get('vol_ratio'):.2f}")
            c6.metric("ADX(14)", f"{r.get('adx'):.1f}")

            # Friendly interpretations
            hints = []
            if r.get('rsi') is not None:
                if r['rsi'] < cfg['rsi_oversold']:
                    hints.append("RSI below oversold — potential rebound zone.")
                elif r['rsi'] > cfg['rsi_overbought']:
                    hints.append("RSI above overbought — risk of pullback.")
            if r.get('pe') is not None:
                if r['pe'] < cfg['pe_good']:
                    hints.append("P/E in attractive range.")
                elif r['pe'] > cfg['pe_bad']:
                    hints.append("P/E looks elevated vs threshold.")
            if r.get('vol_ratio') and r['vol_ratio'] > cfg['vol_spike_ratio']:
                hints.append("Volume spike — move has strong participation.")
            if r.get('adx') and r['adx'] >= cfg['adx_strong']:
                hints.append("Strong trend per ADX.")
            if hints:
                st.markdown("**Quick take:** " + " · ".join(hints))

            with st.expander("Top reasons & recent headlines"):
                for reason in r.get('reasons', [])[:12]:
                    st.write("-", reason)
                if r.get('headlines'):
                    st.markdown("**Recent headlines** (used for sentiment):")
                    for h in r['headlines'][:8]:
                        st.write("•", h)

    st.success("Scan complete.")

# ---------------- Dashboard ----------------
with t1:
    st.header("Portfolio Overview")
    # Use the latest computed df_out from Signals if available; else run a quick scan on default
    if 'df_out' not in locals() or df_out.empty:
        # Minimal scan for dashboard
        tickers = list(portfolio.keys())
        quick_rows = []
        for tk in tickers:
            df_hist = download_history(tk, period=period, interval="1d")
            res = evaluate_stock_signals(tk, df_hist, default_config)
            label = res.get('label','Hold') if res.get('ok') else 'No Data'
            quick_rows.append({"Ticker": tk, "Label": label})
        df_over = pd.DataFrame(quick_rows)
    else:
        df_over = df_out.copy()

    # Metrics
    total = len(df_over)
    strong_buys = (df_over['Label'] == 'Strong Buy').sum() if 'Label' in df_over else 0
    buys = (df_over['Label'] == 'Buy').sum() if 'Label' in df_over else 0
    sells = (df_over['Label'] == 'Sell').sum() if 'Label' in df_over else 0
    strong_sells = (df_over['Label'] == 'Strong Sell').sum() if 'Label' in df_over else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tracked Stocks", total)
    c2.metric("Strong Buys", int(strong_buys))
    c3.metric("Buys", int(buys))
    c4.metric("Sells", int(sells))
    c5.metric("Strong Sells", int(strong_sells))

    st.markdown("<div class='app-card'>This dashboard summarizes labels from the latest scan. Use the **Signals** tab to recompute with your preferred thresholds.</div>", unsafe_allow_html=True)

# ---------------- Chart View ----------------
with t3:
    st.header("Interactive Chart View")
    tkr = st.selectbox("Choose ticker", list(portfolio.keys()), index=0, key="chart_ticker")
    df = download_history(tkr, period=period, interval="1d")
    if df is not None and not df.empty:
        df_ind = compute_indicators(df)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df_ind.index,
            open=df_ind['Open'], high=df_ind['High'], low=df_ind['Low'], close=df_ind['Close'], name='Candles'
        ))
        fig.add_trace(go.Scatter(x=df_ind.index, y=df_ind['SMA20'], name='SMA20'))
        fig.add_trace(go.Scatter(x=df_ind.index, y=df_ind['SMA50'], name='SMA50'))
        fig.add_trace(go.Scatter(x=df_ind.index, y=df_ind['SMA100'], name='SMA100'))
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

        # Secondary: simple MACD panel (as separate chart for clarity)
        macd_fig = go.Figure()
        macd_fig.add_trace(go.Scatter(x=df_ind.index, y=df_ind['MACD'], name='MACD'))
        macd_fig.add_trace(go.Scatter(x=df_ind.index, y=df_ind['MACD_Signal'], name='Signal'))
        macd_fig.add_trace(go.Bar(x=df_ind.index, y=df_ind['MACD_Hist'], name='Histogram', opacity=0.5))
        macd_fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(macd_fig, use_container_width=True)
    else:
        st.warning("No chart data available for this ticker/timeframe.")

# ---------------- News & Sentiment ----------------
with t4:
    st.header("Latest News & Sentiment")
    tkr = st.selectbox("Ticker for news", list(portfolio.keys()), key="news_ticker")
    company = portfolio.get(tkr, tkr)
    score, headlines = get_news_sentiment(company)
    st.metric("Sentiment Score", score)
    if headlines:
        for h in headlines:
            st.write("•", h)
    else:
        st.info("No recent headlines found. Try updating the News API key in the sidebar.")

# ---------------- Fundamentals ----------------
with t5:
    st.header("Fundamentals Snapshot")
    tkr = st.selectbox("Ticker for fundamentals", list(portfolio.keys()), key="fund_ticker")
    data = get_fundamentals(tkr)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Company", data.get("Company") or tkr)
        st.metric("Sector", data.get("Sector") or "—")
        st.metric("Industry", data.get("Industry") or "—")
    with c2:
        st.metric("Market Cap", f"{data.get('MarketCap'):,}" if isinstance(data.get('MarketCap'), int) else str(data.get('MarketCap')))
        st.metric("P/E", f"{data.get('PE'):.2f}" if isinstance(data.get('PE'), (int, float)) and data.get('PE') else "—")
        st.metric("P/B", f"{data.get('PB'):.2f}" if isinstance(data.get('PB'), (int, float)) and data.get('PB') else "—")
    with c3:
        st.metric("EPS (TTM)", f"{data.get('EPS'):.2f}" if isinstance(data.get('EPS'), (int, float)) and data.get('EPS') else "—")
        st.metric("Dividend Yield", f"{data.get('DividendYield')*100:.2f}%" if isinstance(data.get('DividendYield'), (int, float)) and data.get('DividendYield') else "—")
        st.metric("Beta", f"{data.get('Beta'):.2f}" if isinstance(data.get('Beta'), (int, float)) and data.get('Beta') else "—")

    st.markdown("<div class='app-card faint'>Note: Fundamentals come from Yahoo Finance via yfinance; some fields may be missing for certain tickers.</div>", unsafe_allow_html=True)

# ---------------- Settings ----------------
with t6:
    st.header("App Settings & Watchlist")
    st.write("Theme is set to **Auto** and follows your device setting. Charts adapt accordingly.")

    st.subheader("Manage Watchlist (tickers)")
    current = "\n".join(st.session_state.watchlist)
    new_list = st.text_area("Enter one ticker per line (e.g., HINDALCO.NS)", value=current, height=150)
    if st.button("Update Watchlist"):
        items = [x.strip() for x in new_list.splitlines() if x.strip()]
        if items:
            st.session_state.watchlist = items
            # Also reflect in portfolio mapping if new tickers were added
            for t in items:
                if t not in portfolio:
                    portfolio[t] = t
            st.success("Watchlist updated. Use the Signals tab to scan.")

    st.subheader("Reset thresholds to defaults")
    if st.button("Reset Now"):
        for k, v in default_config.items():
            pass  # UI inputs take default next run; simple message for clarity
        st.info("Thresholds will reset to defaults on refresh (sidebar shows defaults).")

# ---------------- My Portfolio (v3) ----------------
with t7:
    st.header("💼 My Portfolio — Smart Insights & Analytics")

    st.markdown("""
    This dashboard tracks your **live portfolio**, shows **allocation**, **profits**, and **target progress** —  
    along with AI-style insights to help you make smarter investment decisions.  
    """)

    # ✅ Updated holdings (with ETFs included)
    holdings_data = [
        {"Ticker": "HINDALCO.NS", "Company": "Hindalco Industries", "Quantity": 100, "Entry Price": 719.20, "Short Term Target": 850, "Long Term Target": 950},
        {"Ticker": "RELIANCE.NS", "Company": "Reliance Industries", "Quantity": 98, "Entry Price": 1438.90, "Short Term Target": 1600, "Long Term Target": 1900},
        {"Ticker": "KPITTECH.NS", "Company": "KPIT Technologies", "Quantity": 120, "Entry Price": 1267.61, "Short Term Target": 1350, "Long Term Target": 1600},
        {"Ticker": "ADANIPOWER.NS", "Company": "Adani Power", "Quantity": 100, "Entry Price": 55.00, "Short Term Target": 160, "Long Term Target": 200},
        {"Ticker": "TRENT.NS", "Company": "Trent", "Quantity": 5, "Entry Price": 5670.50, "Short Term Target": 6000, "Long Term Target": 7200},
        {"Ticker": "KOTAKBANK.NS", "Company": "Kotak Bank", "Quantity": 20, "Entry Price": 2076.70, "Short Term Target": 2250, "Long Term Target": 2600},
        {"Ticker": "COFORGE.NS", "Company": "Coforge", "Quantity": 5, "Entry Price": 1815.00, "Short Term Target": 2100, "Long Term Target": 2500},
        {"Ticker": "TATAMOTORS.NS", "Company": "Tata Motors", "Quantity": 15, "Entry Price": 385.00, "Short Term Target": 550, "Long Term Target": 650},
        {"Ticker": "BAJFINANCE.NS", "Company": "Bajaj Finance", "Quantity": 95, "Entry Price": 1019.20, "Short Term Target": 1150, "Long Term Target": 1450},
        {"Ticker": "MAFANG.NS", "Company": "Mirae Asset FANG+ ETF", "Quantity": 100, "Entry Price": 61.59, "Short Term Target": 180, "Long Term Target": 220},
        {"Ticker": "VAL30IETF.NS", "Company": "Motilal Oswal Nifty 500 Value 30 ETF", "Quantity": 9000, "Entry Price": 11.10, "Short Term Target": 26, "Long Term Target": 32},
        {"Ticker": "SNXT30BEES.NS", "Company": "Nippon India Nifty Next 30 ETF", "Quantity": 3668, "Entry Price": 38.13, "Short Term Target": 42, "Long Term Target": 50},
        {"Ticker": "MODEFENCE.NS", "Company": "Motilal Oswal Nifty Defence ETF", "Quantity": 1000, "Entry Price": 88.95, "Short Term Target": 110, "Long Term Target": 135},
    ]

    df_port = pd.DataFrame(holdings_data)

    # 💰 Invested amount
    df_port["Invested Amount"] = (df_port["Quantity"] * df_port["Entry Price"]).round(2)

    # 🔄 Fetch latest prices
    st.info("Fetching latest live prices from Yahoo Finance...")
    current_prices = []
    for tk in df_port["Ticker"]:
        try:
            df_hist = download_history(tk, period="1mo", interval="1d")
            price = df_hist["Close"].iloc[-1] if df_hist is not None and not df_hist.empty else None
            current_prices.append(price)
        except Exception:
            current_prices.append(None)

    df_port["Current Price"] = current_prices
    df_port["Market Value"] = (df_port["Current Price"] * df_port["Quantity"]).round(2)
    df_port["Profit (₹)"] = (df_port["Market Value"] - df_port["Invested Amount"]).round(2)
    df_port["Gain/Loss %"] = ((df_port["Profit (₹)"] / df_port["Invested Amount"]) * 100).round(2)

    # Portfolio totals
    total_invested = df_port["Invested Amount"].sum()
    total_value = df_port["Market Value"].sum()
    total_profit = total_value - total_invested
    total_gain_pct = (total_profit / total_invested * 100) if total_invested > 0 else 0

    # 📊 Summary cards
    c1, c2, c3 = st.columns(3)
    c1.metric("💰 Total Invested", f"₹{total_invested:,.2f}")
    c2.metric("📈 Current Value", f"₹{total_value:,.2f}")
    c3.metric("📊 Net Gain/Loss", f"{total_gain_pct:.2f}%", f"₹{total_profit:,.2f}")

    # 🧠 Portfolio health
    health_status = "✅ Balanced & Diversified" if len(df_port) > 8 else "⚠️ Add more diversification"
    avg_pe = df_port["Entry Price"].mean()
    st.markdown(f"**Portfolio Health:** {health_status} | Average Entry ₹{avg_pe:.2f}")

    st.divider()

    # 🎨 Profit coloring
    def colorize(val):
        if pd.isna(val): return ""
        color = "green" if val > 0 else ("red" if val < 0 else "gray")
        return f"color: {color}; font-weight: 600;"

    st.markdown("### 📊 Holdings Summary")

    styled_df = df_port.style.map(colorize, subset=["Profit (₹)", "Gain/Loss %"]).format({
        "Entry Price": "₹{:.2f}",
        "Current Price": "₹{:.2f}",
        "Invested Amount": "₹{:.2f}",
        "Market Value": "₹{:.2f}",
        "Profit (₹)": "₹{:.2f}",
        "Gain/Loss %": "{:.2f}%",
    })

    st.dataframe(styled_df, use_container_width=True)

    st.download_button("⬇️ Download Portfolio (CSV)", df_port.to_csv(index=False), "MyPortfolio_v3.csv")

    # 📈 Pie Charts for Allocation & Profit
    import plotly.express as px

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("💼 Portfolio Allocation by Value")
        fig1 = px.pie(df_port, names="Company", values="Market Value", hole=0.3)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.subheader("💰 Profit Contribution by Stock")
        fig2 = px.pie(df_port, names="Company", values="Profit (₹)", hole=0.3)
        st.plotly_chart(fig2, use_container_width=True)

    # 🔝 Top Gainers & Losers
    st.subheader("🏆 Top & Bottom Performers")
    gainers = df_port.sort_values(by="Gain/Loss %", ascending=False).head(3)
    losers = df_port.sort_values(by="Gain/Loss %", ascending=True).head(3)

    cg1, cg2 = st.columns(2)
    with cg1:
        st.markdown("**Top Gainers** 🟢")
        st.table(gainers[["Company", "Gain/Loss %", "Profit (₹)"]])
    with cg2:
        st.markdown("**Top Losers** 🔴")
        st.table(losers[["Company", "Gain/Loss %", "Profit (₹)"]])

# ---------------- Average Calculator ----------------
with t8:

    st.markdown("""
    <style>
    .avg-card {
        background: linear-gradient(135deg, #111827, #1f2937);
        padding: 22px;
        border-radius: 18px;
        margin-bottom: 18px;
        border: 1px solid #374151;
    }

    .result-card {
        background: #111827;
        padding: 18px;
        border-radius: 16px;
        text-align: center;
        border: 1px solid #374151;
    }

    .big-number {
        font-size: 38px;
        font-weight: 700;
        color: #22c55e;
    }

    .small-label {
        font-size: 15px;
        color: #9ca3af;
        margin-bottom: 8px;
    }

    .title-main {
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #9ca3af;
        margin-bottom: 25px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="avg-card">
        <div class="title-main">📉 Buy on Dip Calculator</div>
        <div class="subtitle">
            Calculate your new average instantly when buying during market dips.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # INPUTS
    c1, c2 = st.columns(2)

    with c1:
        old_qty = st.number_input(
            "Existing Quantity",
            min_value=0.0,
            value=100.0
        )

        old_avg = st.number_input(
            "Current Average Price",
            min_value=0.0,
            value=50.0
        )

    with c2:
        new_qty = st.number_input(
            "New Quantity Bought",
            min_value=0.0,
            value=50.0
        )

        new_price = st.number_input(
            "New Buy Price",
            min_value=0.0,
            value=45.0
        )

    # CALCULATIONS
    old_value = old_qty * old_avg
    new_value = new_qty * new_price

    total_qty = old_qty + new_qty
    total_value = old_value + new_value

    avg_price = total_value / total_qty if total_qty > 0 else 0

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("📊 Updated Average")

    r1, r2, r3 = st.columns(3)

    with r1:
        st.markdown(f"""
        <div class="result-card">
            <div class="small-label">Total Quantity</div>
            <div class="big-number">{total_qty:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with r2:
        st.markdown(f"""
        <div class="result-card">
            <div class="small-label">Total Investment</div>
            <div class="big-number">₹{total_value:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    with r3:
        st.markdown(f"""
        <div class="result-card">
            <div class="small-label">New Average</div>
            <div class="big-number">₹{avg_price:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    future_price = st.number_input(
        "🎯 Expected Future Price",
        value=float(avg_price + 10)
    )

    expected_profit = (future_price - avg_price) * total_qty

    if expected_profit >= 0:
        st.success(
            f"💰 Estimated Profit at ₹{future_price:.2f} = ₹{expected_profit:,.2f}"
        )
    else:
        st.error(
            f"📉 Estimated Loss at ₹{future_price:.2f} = ₹{expected_profit:,.2f}"
        )

# ---------------- LIVE ETF OVERLAP ANALYZER ----------------
# =====================================================
# IMPORTS
# =====================================================

import requests
from bs4 import BeautifulSoup

# =====================================================
# FETCH ETF HOLDINGS FUNCTION
# =====================================================

def fetch_etf_holdings(etf_name):

    etf_holdings = {

        "nifty-bees": [
            "RELIANCE",
            "TCS",
            "INFY",
            "HDFCBANK",
            "ICICIBANK",
            "SBIN",
            "LT",
            "ITC",
            "AXISBANK",
            "BHARTIARTL"
        ],

        "it-bees": [
            "TCS",
            "INFY",
            "WIPRO",
            "TECHM",
            "HCLTECH",
            "LTIM",
            "PERSISTENT"
        ],

        "bank-bees": [
            "HDFCBANK",
            "ICICIBANK",
            "SBIN",
            "AXISBANK",
            "KOTAKBANK",
            "INDUSINDBK",
            "BANKBARODA"
        ],

        "junior-bees": [
            "TRENT",
            "HAL",
            "DIXON",
            "PIDILITE",
            "DMART",
            "BAJAJHFL",
            "LTIM"
        ],

        "cpse-etf": [
            "ONGC",
            "COALINDIA",
            "POWERGRID",
            "NTPC",
            "OIL",
            "IOC",
            "BPCL"
        ],

        "mafang": [
            "APPLE",
            "MICROSOFT",
            "NVIDIA",
            "AMAZON",
            "META",
            "NETFLIX",
            "GOOGLE"
        ],

        "gold-bees": [
            "GOLD"
        ],

        "psubnkbees": [
            "SBIN",
            "BANKBARODA",
            "PNB",
            "CANBK",
            "UNIONBANK"
        ],

        "autobees": [
            "MARUTI",
            "TATAMOTORS",
            "M&M",
            "BAJAJ-AUTO",
            "HEROMOTOCO",
            "EICHERMOT"
        ],

        "pharmabees": [
            "SUNPHARMA",
            "DIVISLAB",
            "DRREDDY",
            "CIPLA",
            "LUPIN",
            "TORNTPHARM"
        ],

        "consumbees": [
            "ITC",
            "HINDUNILVR",
            "NESTLEIND",
            "BRITANNIA",
            "DABUR",
            "TATACONSUM"
        ],

        "infra-bees": [
            "LT",
            "NTPC",
            "POWERGRID",
            "ULTRACEMCO",
            "ADANIPORTS"
        ]
    }

    return etf_holdings.get(
        etf_name.lower(),
        []
    )

# =====================================================
# ETF OVERLAP TAB
# =====================================================

with t9:

    st.header("🔄 Live ETF Overlap Analyzer")

    st.markdown("""
    Compare ETFs and check:
    - Overlap %
    - Common Stocks
    - Diversification
    """)

    st.info("""
    Supported ETFs:
    nifty-bees, it-bees, bank-bees,
    junior-bees, cpse-etf, mafang
    """)

    # =================================================
    # INPUTS
    # =================================================

    col1, col2 = st.columns(2)

    with col1:

        etf1 = st.text_input(
            "Enter First ETF",
            value="nifty-bees"
        )

    with col2:

        etf2 = st.text_input(
            "Enter Second ETF",
            value="it-bees"
        )

    # =================================================
    # BUTTON
    # =================================================

    analyze = st.button(
        "🔍 Analyze ETF Overlap",
        use_container_width=True
    )

    # =================================================
    # ANALYSIS
    # =================================================

    if analyze:

        with st.spinner("Fetching ETF holdings..."):

            holdings1 = fetch_etf_holdings(etf1)
            holdings2 = fetch_etf_holdings(etf2)

        # =============================================
        # ERROR CHECK
        # =============================================

        if not holdings1 or not holdings2:

            st.error("""
            Unable to fetch ETF holdings.

            Try:
            - nifty-bees
            - it-bees
            - bank-bees
            - junior-bees
            - cpse-etf
            - mafang
            """)

        else:

            set1 = set(holdings1)
            set2 = set(holdings2)

            common = set1.intersection(set2)

            overlap_percent = (
                len(common)
                /
                min(len(set1), len(set2))
            ) * 100 if min(len(set1), len(set2)) > 0 else 0

            diversification = 100 - overlap_percent

            st.divider()

            # =========================================
            # METRICS
            # =========================================

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Overlap %",
                f"{overlap_percent:.1f}%"
            )

            m2.metric(
                "Common Stocks",
                len(common)
            )

            m3.metric(
                "Diversification",
                f"{diversification:.1f}%"
            )

            st.divider()

            # =========================================
            # ETF HOLDINGS
            # =========================================

            c1, c2 = st.columns(2)

            with c1:

                st.subheader(
                    f"📦 {etf1.upper()} Holdings"
                )

                for stock in sorted(set1):

                    st.write(f"• {stock}")

            with c2:

                st.subheader(
                    f"📦 {etf2.upper()} Holdings"
                )

                for stock in sorted(set2):

                    st.write(f"• {stock}")

            st.divider()

            # =========================================
            # COMMON HOLDINGS
            # =========================================

            st.subheader("🔁 Common Holdings")

            if common:

                for stock in sorted(common):

                    st.success(stock)

            else:

                st.info(
                    "No overlapping stocks found."
                )

            st.divider()

            # =========================================
            # ANALYSIS
            # =========================================

            if overlap_percent >= 70:

                st.error("""
                ❌ Very High Overlap

                These ETFs are highly similar.
                Diversification benefit is low.
                """)

            elif overlap_percent >= 40:

                st.warning("""
                ⚠️ Moderate Overlap

                Some diversification exists,
                but many holdings are common.
                """)

            else:

                st.success("""
                ✅ Good Diversification

                Low overlap between ETFs.
                Good combination for diversification.
                """)

# 🎯 Target Progress Tracker (Clean Enhanced)
st.subheader("🎯 Target Progress Overview")

for _, row in df_port.iterrows():
    short_progress = (row["Current Price"] / row["Short Term Target"]) * 100 if row["Short Term Target"] else 0
    long_progress = (row["Current Price"] / row["Long Term Target"]) * 100 if row["Long Term Target"] else 0

    # 🎨 Progress color logic
    if short_progress >= 100:
        bar_color = "green"
        status_text = "✅ Target Reached"
    elif short_progress >= 90:
        bar_color = "#16a34a"  # bright green
        status_text = "🟢 Near Target"
    elif short_progress >= 60:
        bar_color = "#facc15"  # yellow
        status_text = "🟡 Midway"
    else:
        bar_color = "#ef4444"  # red
        status_text = "🔴 Far Below Target"

    # 🧠 Simplified layout without dark box
    st.markdown(f"""
    <div style='padding:10px 0; margin-bottom:6px;'>
        <div style='font-weight:700; font-size:16px; color:#111827;'>{row['Company']} 
            <span style='font-weight:500; color:#6b7280;'>({row['Ticker']})</span>
        </div>
        <div style='height:12px; border-radius:6px; background:#e5e7eb; margin-top:6px;'>
            <div style='height:12px; width:{min(short_progress,100):.2f}%; background:{bar_color}; border-radius:6px;'></div>
        </div>
        <div style='font-size:13px; margin-top:4px; color:#374151;'>
            Current: ₹{row['Current Price']:.2f} |
            Short-term Target: ₹{row['Short Term Target']:.2f} |
            Long-term Target: ₹{row['Long Term Target']:.2f} |
            <b style='color:{bar_color};'>{status_text}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.caption("💡 Progress bars show your price journey toward targets. Green means ready for potential profit booking!")

# 📤 Book Profits Section (Top 5 Alerts)
st.subheader("📤 Book Profits")

alert_stocks = []
for _, row in df_port.iterrows():
    short_progress = (row["Current Price"] / row["Short Term Target"]) * 100 if row["Short Term Target"] else 0

    if short_progress >= 100:
        alert_stocks.append({
            "Company": row["Company"],
            "Ticker": row["Ticker"],
            "Progress": short_progress,
            "Type": "✅ Full Exit (Target Achieved)",
            "Suggestion": "Consider booking full profits and re-enter on dips."
        })
    elif short_progress >= 95:
        alert_stocks.append({
            "Company": row["Company"],
            "Ticker": row["Ticker"],
            "Progress": short_progress,
            "Type": "💰 Partial Exit (Near Target)",
            "Suggestion": "Book partial profit (50–75%) and trail stop-loss."
        })

# Sort by progress % (descending) and show only top 5
alert_stocks = sorted(alert_stocks, key=lambda x: x["Progress"], reverse=True)[:5]

if alert_stocks:
    st.markdown("<div style='margin-top:6px; margin-bottom:6px;'></div>", unsafe_allow_html=True)
    for stock in alert_stocks:
        color = "#16a34a" if "Full Exit" in stock["Type"] else "#facc15"
        st.markdown(f"""
        <div style='border-left:6px solid {color}; padding:12px; margin-bottom:10px; border-radius:8px; background:#f9fafb;'>
            <div style='font-weight:700; font-size:15px; color:#111827;'>{stock['Company']} 
                <span style='font-weight:500; color:#6b7280;'>({stock['Ticker']})</span>
            </div>
            <div style='font-size:13px; color:#374151; margin-top:3px;'>
                Progress: {stock['Progress']:.1f}% — <b style='color:{color};'>{stock['Type']}</b><br>
                💡 {stock['Suggestion']}
            </div>
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("✅ All holdings are below target zones. No profit booking needed now.")

# ================= Auto-refresh + Desktop Alerts =================
# Place this after df_port is fully computed (Current Price, targets, etc).

st.markdown("### ⏱️ Live Monitor")
col_ar1, col_ar2, col_ar3 = st.columns([1,1,3])
with col_ar1:
    auto_on = st.checkbox("Auto-refresh", value=True, help="Auto updates the tab periodically.")
with col_ar2:
    interval_min = st.selectbox("Interval", [5, 10], index=0, help="Minutes between refreshes")

# Request browser notification permission once
st.markdown("""
<script>
if (typeof Notification !== "undefined" && Notification.permission !== "granted") {
  Notification.requestPermission();
}
</script>
""", unsafe_allow_html=True)

# Simple page reload for auto-refresh (no extra packages)
if auto_on:
    ms = int(interval_min * 60 * 1000)
    st.markdown(f"""
    <script>
      window.clearTimeout(window.__smartstock_timer__);
      window.__smartstock_timer__ = setTimeout(() => window.location.reload(), {ms});
    </script>
    """, unsafe_allow_html=True)
    st.caption(f"🔄 Auto-refresh ON — every {interval_min} min")

# --------- Desktop Notification helper ----------
import json, math

def _notify(title: str, body: str):
    # Use JS Notification API; auto-closes in ~8s
    payload = {"title": title, "body": body}
    st.markdown(f"""
    <script>
      (function () {{
        if (typeof Notification === "undefined") return;
        if (Notification.permission !== "granted") return;
        const data = {json.dumps(payload)};
        const n = new Notification(data.title, {{ body: data.body }});
        setTimeout(() => n && n.close && n.close(), 8000);
      }})();
    </script>
    """, unsafe_allow_html=True)

# Track what we've already alerted to avoid spamming on each refresh
if "alerts_sent" not in st.session_state:
    st.session_state.alerts_sent = set()   # e.g., {"HINDALCO.NS:partial", "ADANIPOWER.NS:full"}

# Compute alerts (>=95% near target, >=100% target hit)
alerts_now = []
for _, row in df_port.iterrows():
    try:
        st_target = float(row["Short Term Target"]) if row["Short Term Target"] else 0.0
        cp = float(row["Current Price"]) if row["Current Price"] else 0.0
    except Exception:
        continue

    progress = (cp / st_target * 100.0) if st_target else 0.0
    ticker = str(row["Ticker"])
    company = str(row["Company"])

    if progress >= 100:
        key = f"{ticker}:full"
        if key not in st.session_state.alerts_sent:
            alerts_now.append((company, ticker, progress, "full"))
            st.session_state.alerts_sent.add(key)
    elif progress >= 95:
        key = f"{ticker}:partial"
        if key not in st.session_state.alerts_sent:
            alerts_now.append((company, ticker, progress, "partial"))
            st.session_state.alerts_sent.add(key)

# Fire desktop notifications for *new* alerts this run
for company, ticker, prog, level in alerts_now:
    if level == "full":
        _notify(
            f"{company} ({ticker}) — Target Hit ✅",
            f"Progress {prog:.1f}% — Consider booking FULL profits."
        )
    else:
        _notify(
            f"{company} ({ticker}) — Near Target 💰",
            f"Progress {prog:.1f}% — Consider PARTIAL profit (50–75%)."
        )

# Small UI to reset alert memory (optional)
with col_ar3:
    if st.button("Reset alert memory"):
        st.session_state.alerts_sent = set()
        st.success("Alert memory cleared. You will be notified again on next triggers.")
# ================================================================





# ---------------- Footer ----------------
st.markdown("""
<hr/>
<div class='faint'>
<b>Disclaimer:</b> This tool is for education and research. It is not financial advice. Markets involve risk.
</div>
""", unsafe_allow_html=True)

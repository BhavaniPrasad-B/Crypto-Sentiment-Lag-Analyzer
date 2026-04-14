import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import glob
import os
import time

st.set_page_config(
    page_title="Crypto Sentiment Lag Analyzer",
    page_icon="📈",
    layout="wide"
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.title("📈 Crypto Sentiment Lag Analyzer")
st.caption("Bitcoin Price Prediction using Sentiment Lag Detection — LPU Capstone Project")

col_refresh, col_time = st.columns([1, 4])
with col_refresh:
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()
with col_time:
    st.caption(f"Last updated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

@st.cache_data(ttl=2)
def load_trades():
    try:
        live = f"{BASE}/data/live/trades/live.parquet"
        if os.path.exists(live):
            df = pd.read_parquet(live)
            df['window_start'] = pd.to_datetime(df['window_start']).dt.tz_localize(None)
            return df.sort_values('window_start').tail(2000)
    except Exception:
        pass
    files = glob.glob(f"{BASE}/data/4_gold/trades/*.parquet")
    df = pd.concat([pd.read_parquet(f) for f in files])
    df['window_start'] = pd.to_datetime(df['window_start']).dt.tz_localize(None)
    return df.sort_values('window_start').tail(2000)

@st.cache_data(ttl=2)
def load_tweets():
    try:
        live = f"{BASE}/data/live/tweets/live.parquet"
        if os.path.exists(live):
            df = pd.read_parquet(live)
            df['window_start'] = pd.to_datetime(df['window_start']).dt.tz_localize(None)
            return df.sort_values('window_start').tail(2000)
    except Exception:
        pass
    files = glob.glob(f"{BASE}/data/4_gold/tweets/*.parquet")
    df = pd.concat([pd.read_parquet(f) for f in files])
    df['window_start'] = pd.to_datetime(df['window_start']).dt.tz_localize(None)
    return df.sort_values('window_start').tail(2000)

@st.cache_data(ttl=60)
def load_fear_greed():
    fg = pd.read_csv(f"{BASE}/data/1_raw/fear_greed.csv")
    fg['timestamp'] = pd.to_datetime(fg['timestamp'])
    fg = fg[(fg['timestamp'] >= '2026-01-13') & (fg['timestamp'] <= '2026-03-01')]
    return fg.sort_values('timestamp')

@st.cache_data(ttl=60)
def load_lag_results():
    with open(f"{BASE}/data/4_gold/lag_results.json") as f:
        return json.load(f)

@st.cache_data(ttl=60)
def load_fg_results():
    with open(f"{BASE}/data/4_gold/fear_greed_results.json") as f:
        return json.load(f)

@st.cache_data(ttl=60)
def load_ml():
    with open(f"{BASE}/data/4_gold/ml_prediction.json") as f:
        return json.load(f)

trades = load_trades()
tweets = load_tweets()
fg     = load_fear_greed()
lag    = load_lag_results()
fg_lag = load_fg_results()
ml     = load_ml()

# PANEL 1
st.subheader("Panel 1 — BTC Candlestick Chart (1-Minute OHLC)")
fig1 = go.Figure(data=[go.Candlestick(
    x=trades['window_start'],
    open=trades['open'], high=trades['high'],
    low=trades['low'], close=trades['close'],
    increasing_line_color='#00C853',
    decreasing_line_color='#FF1744'
)])
fig1.update_layout(height=400, template="plotly_dark",
    xaxis_title="Time", yaxis_title="BTC Price (USD)",
    xaxis_rangeslider_visible=False)
st.plotly_chart(fig1, use_container_width=True)

# PANEL 2
st.subheader("Panel 2 — Sentiment Timeline")
col_a, col_b = st.columns(2)
with col_a:
    st.markdown("**Fear and Greed Index (Daily)**")
    colors = ['#FF1744' if v < 25 else '#FF9800' if v < 50
              else '#4CAF50' if v < 75 else '#00C853'
              for v in fg['value']]
    fig2a = go.Figure()
    fig2a.add_trace(go.Bar(x=fg['timestamp'], y=fg['value'],
        marker_color=colors, name='Fear and Greed'))
    fig2a.add_hline(y=50, line_dash="dash", line_color="white", opacity=0.3)
    fig2a.update_layout(height=280, template="plotly_dark",
        yaxis=dict(range=[0, 100]), yaxis_title="Index Value")
    st.plotly_chart(fig2a, use_container_width=True)

with col_b:
    st.markdown("**Twitter Sentiment Score (1-min avg)**")
    fig2b = go.Figure()
    fig2b.add_trace(go.Scatter(x=tweets['window_start'], y=tweets['avg_sentiment'],
        mode='lines', line=dict(color='#2196F3', width=1),
        fill='tozeroy', fillcolor='rgba(33,150,243,0.1)'))
    fig2b.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig2b.update_layout(height=280, template="plotly_dark",
        yaxis_title="Avg Sentiment Score")
    st.plotly_chart(fig2b, use_container_width=True)

# PANEL 3
st.subheader("Panel 3 — Fear and Greed vs BTC Price (Daily)")
daily_trades = trades.copy()
daily_trades['date'] = daily_trades['window_start'].dt.date
daily_close = daily_trades.groupby('date')['close'].last().reset_index()
daily_close['date'] = pd.to_datetime(daily_close['date'])
fg['date'] = fg['timestamp'].dt.normalize()
overlay = pd.merge(daily_close, fg[['date','value','value_classification']], on='date', how='inner')
fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=overlay['date'], y=overlay['close'],
    name='BTC Price', yaxis='y1', line=dict(color='#FFD700', width=2)))
fig3.add_trace(go.Scatter(x=overlay['date'], y=overlay['value'],
    name='Fear and Greed', yaxis='y2',
    line=dict(color='#FF9800', width=2), opacity=0.8))
fig3.update_layout(height=400, template="plotly_dark",
    yaxis=dict(title="BTC Price (USD)", side="left"),
    yaxis2=dict(title="Fear and Greed Index", side="right",
                overlaying="y", range=[0,100]),
    legend=dict(x=0, y=1))
st.plotly_chart(fig3, use_container_width=True)

# PANEL 4
st.subheader("Panel 4 — Sentiment Source Comparison")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Twitter Sentiment Lag Curve**")
    df_lag = pd.DataFrame(lag['all_offsets'])
    fig4a = go.Figure()
    fig4a.add_trace(go.Scatter(x=df_lag['offset_minutes'], y=df_lag['pearson_r'],
        mode='lines+markers', line=dict(color='#2196F3', width=2), name='Twitter r'))
    fig4a.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig4a.update_layout(height=280, template="plotly_dark",
        xaxis_title="Lag (minutes)", yaxis_title="Pearson r",
        yaxis=dict(range=[-0.1, 0.1]))
    st.plotly_chart(fig4a, use_container_width=True)

with col2:
    st.markdown("**Fear and Greed Lag Curve**")
    df_fg_lag = pd.DataFrame(fg_lag['all_offsets'])
    fig4b = go.Figure()
    fig4b.add_trace(go.Scatter(x=df_fg_lag['lag_days'], y=df_fg_lag['r_vs_price'],
        mode='lines+markers', line=dict(color='#FF9800', width=2),
        name='Fear and Greed r'))
    fig4b.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig4b.update_layout(height=280, template="plotly_dark",
        xaxis_title="Lag (days)", yaxis_title="Pearson r",
        yaxis=dict(range=[0, 1]))
    st.plotly_chart(fig4b, use_container_width=True)

# PANEL 5
st.subheader("Panel 5 — Market Mood Velocity — Reaction Window")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Twitter Reaction Window", f"{lag['reaction_window_minutes']} min",
          delta=f"r = {lag['peak_pearson_r']}")
c2.metric("Fear and Greed Reaction", f"{fg_lag['best_lag_days']} days",
          delta=f"r = {fg_lag['best_pearson_r']}")
c3.metric("Twitter r", f"{lag['peak_pearson_r']:.4f}", delta="Weak")
c4.metric("Fear and Greed r", f"{fg_lag['best_pearson_r']:.4f}", delta="Strong")
st.info(
    "**Key Finding:** The Crypto Fear and Greed Index (r = 0.8889) shows "
    "48x stronger correlation with Bitcoin price than Twitter sentiment "
    "(r = -0.0185). Macro aggregated sentiment significantly outperforms "
    "individual tweet sentiment for lag-based price prediction."
)

# PANEL 6
st.subheader("Panel 6 — ML Price Prediction (Linear Regression)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Current Price", f"${ml['current_price']:,.2f}")
c2.metric("Predicted Price", f"${ml['predicted_price']:,.2f}",
          delta=f"${ml['price_difference']:,.2f}")
c3.metric("Direction", ml['direction'])
c4.metric("Direction Accuracy", f"{ml['direction_accuracy_pct']}%")
direction_emoji = "🟢" if ml['direction'] == "UP" else "🔴"
st.success(
    f"{direction_emoji} Model predicts BTC will go **{ml['direction']}** "
    f"from ${ml['current_price']:,.2f} to ${ml['predicted_price']:,.2f}. "
    f"Current sentiment: **{ml['current_fg_classification']}** "
    f"(Fear and Greed = {ml['current_fg_value']}). "
    f"Direction accuracy: {ml['direction_accuracy_pct']}% | "
    f"R² = {ml['r2_score']} | MAE = ${ml['mae_usd']:,.2f}"
)
st.caption(
    f"Pipeline: Kafka → Spark → Bronze → Silver → Gold → Lag Engine → ML | "
    f"Trades: 3.8M rows | Tweets: 78K rows | "
    f"Fear and Greed: 47 daily samples | "
    f"Peak correlation: r = {fg_lag['best_pearson_r']}"
)

# SIDEBAR
st.sidebar.title("Pipeline Controls")
auto_refresh = st.sidebar.toggle("Auto Refresh", value=True)
refresh_interval = st.sidebar.slider("Refresh interval (seconds)", 2, 60, 3)
if auto_refresh:
    time.sleep(refresh_interval)
    st.cache_data.clear()
    st.rerun()
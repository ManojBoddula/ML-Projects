import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
from ml_engine import run_realtime_ai_pipeline, calculate_momentum_slope

# --- Page Config ---
st.set_page_config(
    page_title=" AI Market Guide",
    layout="wide"
)

# --- Styling ---
st.markdown("""
    <style>
    h1 { color: #1a73e8; }
    </style>
    """, unsafe_allow_html=True)

# --- Selected Indian Stocks ---
TICKERS = ['^NSEI', 'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'TATAMOTORS.NS', 'SBIN.NS', 'ZOMATO.NS']

# --- Simple Data Fetcher ---
@st.cache_data(ttl=60)
def fetch_simple_data(ticker_list):
    results = []
    for ticker in ticker_list:
        try:
            df = yf.download(ticker, period='1d', interval='1m', progress=False)
            if df.empty or len(df) < 5: continue
            close = df['Close'][ticker] if isinstance(df.columns, pd.MultiIndex) else df['Close']
            
            # Non-tech definitions
            price_swings = close.pct_change().std() * np.sqrt(252 * 375) * 100
            growth_speed = calculate_momentum_slope(close)
            
            results.append({
                'Ticker': ticker,
                'Current_Price': close.iloc[-1],
                'Price_Swings': price_swings, # Jargon: Volatility
                'Growth_Speed': growth_speed, # Jargon: Momentum Slope
                'Today_Return': ((close.iloc[-1] / close.iloc[0]) - 1) * 100
            })
        except Exception: continue
    return pd.DataFrame(results)

def main():
    st.title("NSE AI Intelligence: Real-Time Market Discovery")
    st.write("This app uses **Artificial Intelligence (AI)** to help you see which stocks are similar and which ones are acting unusual today.")

    with st.sidebar:
        st.header("Glossary for Students")
        st.write("**What is AI Grouping?**")
        st.write("Imagine sorting fruits by size and color. The AI does this for stocks by looking at their prices.")
        st.write("---")
        st.write("**What is a Market Map?**")
        st.write("It's a chart where stocks that 'act' the same are placed close together.")
        st.write("---")
        st.write("**What is an Unusual Stock?**")
        st.write("A stock that is behaving very differently from its neighbors today.")

    # Data Loading
    df_raw = fetch_simple_data(TICKERS)
    if df_raw.empty:
        st.error("Connection lost. Please refresh the page.")
        return

    # Run AI logic but rename columns for UI
    # We rename columns to match the ML engine's expectation then rename back
    df_ml = df_raw.rename(columns={'Price_Swings': 'Intraday_Volatility', 'Growth_Speed': 'Trend_Slope'})
    df, ai_score = run_realtime_ai_pipeline(df_ml)
    
    # --- Top Indicators ---
    st.subheader("Quick Market Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("How accurate is the grouping?", f"{ai_score*100:.0f}%", help="This tells us how much the AI 'trusts' the groups it made.")
    
    unusual_count = len(df[df['Is_Anomaly'] == 'Anomaly'])
    c2.metric("Unusual Market Activity", unusual_count, help="How many stocks are acting 'weird' or unpredictable right now?")
    
    nifty_df = df[df['Ticker'] == '^NSEI']
    nifty_val = nifty_df['Today_Return'].values[0] if not nifty_df.empty else 0
    c3.metric("The Overall Market (Nifty)", f"{nifty_val:.2f}%")

    st.divider()

    # --- Tabs ---
    tab1, tab2, tab3 = st.tabs([" The Market Map", " Fast Movers", " Simple Table"])

    with tab1:
        st.subheader("Visual Comparison Map")
        st.write("Stocks with the same color are in the same 'Group'.")
        st.info(" **Student Tip:** If two stocks are close to each other, they are likely following the same trend.")
        
        fig = px.scatter(
            df, x='PCA1', y='PCA2', 
            color='Market_Sentiment',
            symbol='Is_Anomaly',
            hover_name='Ticker',
            text='Ticker',
            size='Intraday_Volatility',
            labels={'PCA1': 'Price Pattern X', 'PCA2': 'Price Pattern Y', 'Market_Sentiment': 'Group Name', 'Is_Anomaly': 'Normal vs Unusual'},
            color_discrete_map={'Low Vol (Stable)': '#28a745', 'Mid Vol (Active)': '#007bff', 'High Vol (Volatile)': '#fd7e14'},
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Which stocks are rising fastest?")
        top_movers = df.sort_values('Trend_Slope', ascending=False).head(4)
        tc1, tc2, tc3, tc4 = st.columns(4)
        cols = [tc1, tc2, tc3, tc4]
        for i, (idx, row) in enumerate(top_movers.iterrows()):
            with cols[i]:
                st.metric(
                    label=row['Ticker'], 
                    value=f"₹{row['Current_Price']:,.2f}", 
                    delta=f"{row['Today_Return']:.2f}%"
                )
                st.write("**AI says:** " + ("Rising fast " if row['Trend_Slope'] > 0 else "Slow trend "))

    with tab3:
        st.subheader("All Stocks at a Glance")
        display_df = df[['Ticker', 'Current_Price', 'Today_Return', 'Market_Sentiment', 'Is_Anomaly']]
        display_df.columns = ['Stock Name', 'Price (₹)', 'Return Today (%)', 'Group Category', 'Status']
        st.table(display_df)

    st.markdown("---")
    st.caption("Simplified for Students | Data from NSE | AI Engine powered by Scikit-Learn")

if __name__ == "__main__":
    main()

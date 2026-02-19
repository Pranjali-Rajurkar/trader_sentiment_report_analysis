import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Trader Sentiment Analysis Dashboard")

# Load data
historical = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")

# Convert timestamps properly
historical['Timestamp'] = pd.to_datetime(historical['Timestamp'])
historical['date'] = historical['Timestamp'].dt.normalize()

sentiment['date'] = pd.to_datetime(sentiment['date']).dt.normalize()

# Merge datasets
data = pd.merge(historical, sentiment[['date', 'classification']], 
                on='date', how='left')
st.write("Historical date sample:", historical['date'].head())
st.write("Sentiment date sample:", sentiment['date'].head())
st.write("Merged data sample:", data.head())


# Remove rows where sentiment is missing
data = data.dropna(subset=['classification'])

# Sidebar filter
selected_sentiment = st.sidebar.selectbox(
    "Select Sentiment",
    sorted(data['classification'].unique())
)

filtered = data[data['classification'] == selected_sentiment]

# ---- Daily PnL ----
st.subheader("Daily PnL")

daily_pnl = filtered.groupby('date')['Closed PnL'].sum()

fig, ax = plt.subplots()
ax.plot(daily_pnl.index, daily_pnl.values)
ax.set_xlabel("Date")
ax.set_ylabel("PnL")
st.pyplot(fig)

# ---- Daily Trade Count ----
st.subheader("Daily Trade Count")

trade_count = filtered.groupby('date')['Trade ID'].count()

fig2, ax2 = plt.subplots()
ax2.plot(trade_count.index, trade_count.values)
ax2.set_xlabel("Date")
ax2.set_ylabel("Number of Trades")
st.pyplot(fig2)

# ---- Summary Statistics ----
st.subheader("Summary Statistics")

st.write(filtered[['Closed PnL', 'Size USD']].describe())

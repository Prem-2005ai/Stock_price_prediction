import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --------------------------------------
# CONFIG
# --------------------------------------
SEQ_LEN = 20  # past days for prediction
DEFAULT_STOCK = "AAPL"

st.title("📈 Stock Price Predictor (Choose Any Stock)")

# --------------------------------------
# STOCK SELECTION INPUT
# --------------------------------------
st.subheader("🔍 Select a Stock to Analyze")

stock_choice = st.text_input(
    "Enter stock symbol (e.g., AAPL, TSLA, MSFT, INFY.NS):",
    value=DEFAULT_STOCK
)

if not stock_choice:
    st.warning("Please enter a stock symbol.")
    st.stop()

# --------------------------------------
# DOWNLOAD STOCK DATA
# --------------------------------------
st.info(f"Downloading latest data for **{stock_choice.upper()}**...")

df = yf.download(stock_choice, period="2y")

if df.empty:
    st.error("❌ Invalid stock symbol or network issue.")
    st.stop()

df = df[["Close"]]

st.line_chart(df["Close"], height=300)
st.success(f"Data for {stock_choice.upper()} loaded successfully!")

# --------------------------------------
# PREPROCESSING
# --------------------------------------
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[["Close"]])

def build_supervised(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

X, y = build_supervised(scaled_data, SEQ_LEN)

if len(X) < 10:
    st.error("❌ Not enough data to train model.")
    st.stop()

# Reshape for LSTM
X = X.reshape((X.shape[0], X.shape[1], 1))

# --------------------------------------
# TRAIN MODEL
# --------------------------------------
st.info("Training model...")

model = Sequential([
    LSTM(50, activation="relu", input_shape=(SEQ_LEN, 1)),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")

model.fit(X, y, epochs=10, batch_size=16, verbose=0)

st.success("Model trained successfully!")

# --------------------------------------
# FORECAST
# --------------------------------------
forecast_horizon = st.slider("Select forecast horizon (days ahead):", 1, 10, 2)

def predict_future(model, last_sequence, days):
    seq = last_sequence.copy()
    predictions = []

    for _ in range(days):
        pred = model.predict(seq.reshape(1, SEQ_LEN, 1), verbose=0)
        predictions.append(pred[0][0])
        seq = np.append(seq[1:], pred[0][0])  # slide window
    
    return predictions

last_seq = scaled_data[-SEQ_LEN:]
pred_scaled = predict_future(model, last_seq, forecast_horizon)

pred_price = scaler.inverse_transform(np.array(pred_scaled).reshape(-1, 1))

future_price = float(pred_price[-1])

# --------------------------------------
# DISPLAY RESULTS
# --------------------------------------
st.subheader("📌 Predicted Future Price")

st.metric(
    label=f"{forecast_horizon}-Day Ahead Prediction for {stock_choice.upper()}",
    value=f"${future_price:,.2f}"
)

st.success("Prediction complete!")

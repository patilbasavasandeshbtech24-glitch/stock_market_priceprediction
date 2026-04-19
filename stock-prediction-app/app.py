import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, LSTM, Input, Layer, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
)

st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 16px 20px;
        color: white;
    }
    .stMetric label { font-size: 0.8rem !important; color: #aaa !important; }
    .stMetric [data-testid="metric-container"] { background: #1a1a2e; border-radius: 10px; padding: 10px; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Stock Price Predictor — LSTM + Attention")
st.caption("Multivariate deep learning model with technical indicators")

# ─────────────────────────────────────────────
# Fixed Attention Layer (corrected bias shape)
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# Fixed Attention Layer (Keras 3 compatible)
# ─────────────────────────────────────────────
class BahdanauAttention(Layer):
    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        hidden_dim = input_shape[-1]

        self.W = self.add_weight(
            name="att_W",
            shape=(hidden_dim, self.units),
            initializer="glorot_uniform"
        )

        self.b = self.add_weight(
            name="att_b",
            shape=(self.units,),
            initializer="zeros"
        )

        self.v = self.add_weight(
            name="att_v",
            shape=(self.units, 1),
            initializer="glorot_uniform"
        )

        super().build(input_shape)

    def call(self, x):
        # x: (batch, time_steps, hidden)

        score = tf.matmul(
            tf.tanh(tf.matmul(x, self.W) + self.b),
            self.v
        )  # (batch, T, 1)

        weights = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(x * weights, axis=1)

        return context

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config

# ─────────────────────────────────────────────
# Sidebar Settings
# ─────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")
stock    = st.sidebar.text_input("Stock Symbol", "AAPL")
start_yr = st.sidebar.selectbox("Training Data Start", ["2010", "2015", "2018"], index=1)
epochs   = st.sidebar.slider("Max Epochs (early-stop may halt earlier)", 10, 100, 50)
seq_len  = st.sidebar.slider("Lookback Window (days)", 30, 120, 60)
lstm_units = st.sidebar.selectbox("LSTM Units", [64, 128, 256], index=1)
dropout_rate = st.sidebar.slider("Dropout Rate", 0.0, 0.5, 0.2, 0.05)

run_btn = st.sidebar.button("🚀 Train & Predict", type="primary")

# ─────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Downloading price data…")
def load_data(symbol, start):
    df = yf.download(symbol, start=f"{start}-01-01", end="2024-12-31", auto_adjust=True)
    df.columns = df.columns.get_level_values(0)  # flatten multi-index if present
    return df

data = load_data(stock, start_yr)

if data.empty:
    st.error(f"No data found for **{stock}**. Check the symbol and try again.")
    st.stop()

st.subheader(f"📋 Recent Data — {stock.upper()}")
st.dataframe(data.tail(10), use_container_width=True)

# ─────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────
def add_indicators(df):
    df = df.copy()
    close = df["Close"].squeeze()

    # Trend
    df["MA20"]  = close.rolling(20).mean()
    df["MA50"]  = close.rolling(50).mean()
    df["MA200"] = close.rolling(200).mean()

    # EMA
    df["EMA12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA26"] = close.ewm(span=26, adjust=False).mean()
    df["MACD"]  = df["EMA12"] - df["EMA26"]

    # RSI (14)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    std20 = close.rolling(20).std()
    df["BB_upper"] = df["MA20"] + 2 * std20
    df["BB_lower"] = df["MA20"] - 2 * std20
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / (df["MA20"] + 1e-9)

    # Volatility
    df["Volatility"] = close.rolling(20).std()

    # Volume change
    df["Vol_change"] = df["Volume"].pct_change().clip(-5, 5)

    # Price momentum
    df["Momentum"] = close.pct_change(5)

    df.dropna(inplace=True)
    return df

data = add_indicators(data)

# ─────────────────────────────────────────────
# Price Chart with Indicators
# ─────────────────────────────────────────────
st.subheader("📊 Price Chart with Indicators")

fig, axes = plt.subplots(3, 1, figsize=(14, 10), facecolor="#0e1117",
                          gridspec_kw={"height_ratios": [3, 1, 1]})

close_vals = data["Close"].squeeze()

for ax in axes:
    ax.set_facecolor("#161b27")
    ax.tick_params(colors="#aaa")
    ax.spines[["top","right","left","bottom"]].set_color("#2a2d3e")
    ax.yaxis.label.set_color("#ccc")
    ax.xaxis.label.set_color("#ccc")

axes[0].plot(data.index, close_vals,     color="#4fc3f7", linewidth=1.2, label="Close")
axes[0].plot(data.index, data["MA50"],   color="#ff8a65", linewidth=1,   label="MA50",  alpha=0.85)
axes[0].plot(data.index, data["MA200"],  color="#ce93d8", linewidth=1,   label="MA200", alpha=0.85)
axes[0].fill_between(data.index, data["BB_lower"], data["BB_upper"],
                     alpha=0.08, color="#4fc3f7", label="BB Band")
axes[0].set_title(f"{stock.upper()} Price & Moving Averages", color="white", fontsize=13)
axes[0].legend(loc="upper left", fontsize=8, framealpha=0.3, labelcolor="white")

axes[1].plot(data.index, data["RSI"], color="#f9a825", linewidth=1)
axes[1].axhline(70, color="#ef5350", linewidth=0.8, linestyle="--", alpha=0.7)
axes[1].axhline(30, color="#66bb6a", linewidth=0.8, linestyle="--", alpha=0.7)
axes[1].set_ylabel("RSI", color="#ccc")
axes[1].set_ylim(0, 100)

axes[2].bar(data.index, data["Volume"].squeeze(), color="#37474f", width=1)
axes[2].set_ylabel("Volume", color="#ccc")

plt.tight_layout()
st.pyplot(fig)

# ─────────────────────────────────────────────
# Training block
# ─────────────────────────────────────────────
FEATURES = ["Close", "MA20", "MA50", "MA200", "EMA12", "EMA26",
            "MACD", "RSI", "BB_width", "Volatility", "Vol_change", "Momentum"]

if run_btn:
    dataset = data[FEATURES].values
    n_features = len(FEATURES)

    # ── Scale ──────────────────────────────────
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(dataset)

    split = int(len(scaled) * 0.80)

    # ── Sequence builder ───────────────────────
    def make_sequences(arr, seq):
        X, y = [], []
        for i in range(seq, len(arr)):
            X.append(arr[i - seq: i])
            y.append(arr[i, 0])   # predict Close (index 0)
        return np.array(X), np.array(y)

    X_train, y_train = make_sequences(scaled[:split], seq_len)

    # Test slice starts seq_len rows BEFORE split so the first window is
    # [split-seq_len : split] → predicts index `split` (the first test day).
    test_slice   = scaled[split - seq_len:]
    X_test, _    = make_sequences(test_slice, seq_len)

    # The i-th prediction corresponds to data row  split + i
    # (because make_sequences yields target at position seq_len, seq_len+1, …)
    pred_start   = split          # first row that gets a prediction
    pred_end     = split + len(X_test)   # exclusive

    # Raw (un-scaled) Close prices for exactly those rows
    y_test_actual = dataset[pred_start:pred_end, 0]

    # Matching date index
    valid_index   = data.index[pred_start:pred_end]

    st.info(f"Train samples: **{len(X_train)}** | Test samples: **{len(X_test)}** "
            f"| Test dates: **{valid_index[0].date()}** → **{valid_index[-1].date()}**")

    # ── Model ──────────────────────────────────
    inp = Input(shape=(seq_len, n_features))

    x = LSTM(lstm_units, return_sequences=True)(inp)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)

    x = LSTM(lstm_units, return_sequences=True)(x)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)

    x = LSTM(lstm_units // 2, return_sequences=True)(x)
    x = Dropout(dropout_rate / 2)(x)

    x = BahdanauAttention(units=64)(x)

    x = Dense(64, activation="relu")(x)
    x = Dropout(0.1)(x)
    x = Dense(32, activation="relu")(x)
    out = Dense(1)(x)

    model = Model(inp, out)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="huber",           # more robust to outliers than MSE
    )

    # ── Callbacks ──────────────────────────────
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=4, min_lr=1e-6, verbose=1),
    ]

    # ── Train ──────────────────────────────────
    progress_bar = st.progress(0, text="Training model…")

    class StreamlitCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            pct = int((epoch + 1) / self.params["epochs"] * 100)
            progress_bar.progress(
                pct,
                text=f"Epoch {epoch+1}/{self.params['epochs']} — "
                     f"loss: {logs.get('loss', 0):.5f}  val_loss: {logs.get('val_loss', 0):.5f}"
            )

    with st.spinner("Training in progress…"):
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_split=0.1,
            callbacks=callbacks + [StreamlitCallback()],
            verbose=0,
        )

    progress_bar.progress(100, text="✅ Training complete!")

    # ── Predict ────────────────────────────────
    raw_preds = model.predict(X_test, verbose=0)   # (N, 1)

    # Inverse-transform: reconstruct full feature vector, replace col-0
    pad = np.zeros((raw_preds.shape[0], n_features))
    pad[:, 0] = raw_preds[:, 0]
    predictions = scaler.inverse_transform(pad)[:, 0]

    # ── Metrics ────────────────────────────────
    rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
    mape = mean_absolute_percentage_error(y_test_actual, predictions) * 100
    mae  = np.mean(np.abs(y_test_actual - predictions))
    direction_acc = np.mean(
        np.sign(np.diff(y_test_actual)) == np.sign(np.diff(predictions))
    ) * 100

    st.subheader("📐 Model Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE",          f"${rmse:.2f}")
    c2.metric("MAE",           f"${mae:.2f}")
    c3.metric("MAPE",          f"{mape:.2f}%")
    c4.metric("Direction Acc", f"{direction_acc:.1f}%")

    # ── Loss Curve ────────────────────────────
    st.subheader("📉 Training Loss Curve")
    fig_loss, ax = plt.subplots(figsize=(10, 3), facecolor="#0e1117")
    ax.set_facecolor("#161b27")
    ax.plot(history.history["loss"],     color="#4fc3f7", label="Train Loss")
    ax.plot(history.history["val_loss"], color="#ff8a65", label="Val Loss")
    ax.set_xlabel("Epoch", color="#aaa")
    ax.set_ylabel("Huber Loss", color="#aaa")
    ax.tick_params(colors="#aaa")
    ax.spines[["top","right","left","bottom"]].set_color("#2a2d3e")
    ax.legend(labelcolor="white", framealpha=0.3)
    ax.set_title("Loss Convergence", color="white")
    st.pyplot(fig_loss)

    # ── Prediction Chart ──────────────────────
    # valid_index / y_test_actual / predictions are all derived from the same
    # sequence-aware split so they are guaranteed the same length — no trimming needed.
    st.subheader("🔮 Actual vs Predicted Prices")
    fig2, ax2 = plt.subplots(figsize=(14, 5), facecolor="#0e1117")
    ax2.set_facecolor("#161b27")
    ax2.tick_params(colors="#aaa")
    ax2.spines[["top","right","left","bottom"]].set_color("#2a2d3e")

    train_index = data.index[:split]
    ax2.plot(train_index, data["Close"].squeeze().iloc[:split],
             color="#546e7a", linewidth=0.8, label="Train", alpha=0.6)
    ax2.plot(valid_index, y_test_actual,
             color="#4fc3f7", linewidth=1.5, label="Actual")
    ax2.plot(valid_index, predictions,
             color="#ff7043", linewidth=1.5, linestyle="--", label="Predicted")

    ax2.fill_between(valid_index, y_test_actual, predictions,
                     alpha=0.12, color="#ff7043")

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=35, color="#aaa")
    ax2.set_title(f"{stock.upper()} — Actual vs Predicted Close", color="white", fontsize=13)
    ax2.legend(labelcolor="white", framealpha=0.3)
    ax2.set_ylabel("Price (USD)", color="#ccc")
    plt.tight_layout()
    st.pyplot(fig2)

    # ── Residuals ─────────────────────────────
    residuals = y_test_actual - predictions
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(13, 3), facecolor="#0e1117")
    for ax in (ax3a, ax3b):
        ax.set_facecolor("#161b27")
        ax.tick_params(colors="#aaa")
        ax.spines[["top","right","left","bottom"]].set_color("#2a2d3e")

    ax3a.plot(valid_index, residuals, color="#ce93d8", linewidth=0.9)
    ax3a.axhline(0, color="#aaa", linewidth=0.8, linestyle="--")
    ax3a.set_title("Residuals over Time", color="white")
    ax3a.set_ylabel("Error (USD)", color="#ccc")
    ax3a.tick_params(axis="x", rotation=30)

    ax3b.hist(residuals, bins=40, color="#4fc3f7", edgecolor="#0e1117", alpha=0.85)
    ax3b.set_title("Residual Distribution", color="white")
    ax3b.set_ylabel("Frequency", color="#ccc")
    plt.tight_layout()
    st.pyplot(fig3)

    # ── Next-Day Prediction ───────────────────
    last_seq = scaled[-seq_len:].reshape(1, seq_len, n_features)
    next_raw = model.predict(last_seq, verbose=0)
    temp = np.zeros((1, n_features))
    temp[0, 0] = next_raw[0, 0]
    next_price = scaler.inverse_transform(temp)[0, 0]

    last_actual = float(close_vals.iloc[-1])
    delta_pct   = (next_price - last_actual) / last_actual * 100

    st.subheader("📅 Next Trading Day Prediction")
    col1, col2, col3 = st.columns(3)
    col1.metric("Last Close",       f"${last_actual:.2f}")
    col2.metric("Predicted Next",   f"${next_price:.2f}")
    col3.metric("Expected Change",  f"{delta_pct:+.2f}%",
                delta=f"{delta_pct:+.2f}%")

    st.caption(
        "⚠️ This model is for **educational purposes only**. "
        "Stock prices are influenced by countless unpredictable factors. "
        "Do not use this for investment decisions."
    )

else:
    st.info("👈 Configure settings in the sidebar, then click **Train & Predict**.")
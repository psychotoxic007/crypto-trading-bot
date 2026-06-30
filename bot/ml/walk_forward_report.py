from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from bot.ml.data_fetcher import fetch_ohlcv_binance
from bot.ml.feature_engineering import build_features
from bot.ml.labeling import create_3class_labels
from bot.ml.backtest_ml import backtest_from_signals
from bot.ml.metrics import trading_metrics_from_equity

FEATURE_COLS = [
    "open", "high", "low", "close", "volume",
    "ret_1", "ret_3", "ret_6",
    "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "ema_20", "ema_50", "sma_20", "sma_50",
    "ema_cross", "sma_cross",
    "bb_mid", "bb_high", "bb_low", "bb_width", "bb_pos",
    "vol_zscore_20"
]

def build_dataset(symbols=("BTC/USDT", "ETH/USDT"), timeframe="15m", limit=5000):
    frames = []
    for s in symbols:
        df = fetch_ohlcv_binance(s, timeframe=timeframe, limit=limit)
        df = build_features(df)
        df["symbol"] = s
        df = create_3class_labels(df, horizon=8, buy_threshold=0.004, sell_threshold=-0.004)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=FEATURE_COLS + ["target"]).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    return out

def run_walk_forward(n_splits=5):
    df = build_dataset()
    n = len(df)
    chunk = n // (n_splits + 1)

    rows = []
    for i in range(1, n_splits + 1):
        train_end = chunk * i
        test_end = chunk * (i + 1) if i < n_splits else n

        train_df = df.iloc[:train_end]
        test_df = df.iloc[train_end:test_end]
        if len(train_df) < 500 or len(test_df) < 100:
            continue

        X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
        X_test, y_test = test_df[FEATURE_COLS], test_df["target"]

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        test_df = test_df.copy()
        test_df["pred"] = pred
        eq, trades = backtest_from_signals(test_df, signal_col="pred", price_col="close")
        tmetrics = trading_metrics_from_equity(eq, trades)

        rows.append({
            "split": i,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "accuracy": float(accuracy_score(y_test, pred)),
            "f1_macro": float(f1_score(y_test, pred, average="macro")),
            "return_pct": tmetrics["return_pct"],
            "sharpe": tmetrics["sharpe"],
            "max_drawdown_pct": tmetrics["max_drawdown_pct"],
            "win_rate_pct": tmetrics["win_rate_pct"],
            "profit_factor": tmetrics["profit_factor"],
            "num_closed_trades": tmetrics["num_closed_trades"],
        })

    res = pd.DataFrame(rows)
    Path("models/reports").mkdir(parents=True, exist_ok=True)
    res.to_csv("models/reports/walk_forward_results.csv", index=False)

    summary = {}
    if not res.empty:
        for col in ["accuracy", "f1_macro", "return_pct", "sharpe", "max_drawdown_pct", "win_rate_pct", "num_closed_trades"]:
            summary[f"{col}_mean"] = float(np.mean(res[col]))
            summary[f"{col}_std"] = float(np.std(res[col]))

    with open("models/reports/walk_forward_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved:")
    print("- models/reports/walk_forward_results.csv")
    print("- models/reports/walk_forward_summary.json")

if __name__ == "__main__":
    run_walk_forward(n_splits=5)
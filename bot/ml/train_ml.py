from __future__ import annotations
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, f1_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

from bot.ml.data_fetcher import fetch_ohlcv_binance
from bot.ml.feature_engineering import build_features
from bot.ml.labeling import create_3class_labels
from bot.ml.backtest_ml import backtest_from_signals
from bot.ml.metrics import trading_metrics_from_equity
from bot.ml.model_registry import save_model_bundle

class TrainConfig:
    symbols = ("BTC/USDT", "ETH/USDT")
    timeframe = "15m"
    limit = 5000
    horizon_bars = 8
    buy_threshold = 0.004
    sell_threshold = -0.004
    test_size_ratio = 0.2
    random_state = 42
    model_name = "random_forest"
    out_dir = "models/trained"
    report_dir = "models/reports"

FEATURE_COLS = [
    "open","high","low","close","volume","ret_1","ret_3","ret_6","rsi_14",
    "macd","macd_signal","macd_hist","ema_20","ema_50","sma_20","sma_50",
    "ema_cross","sma_cross","bb_mid","bb_high","bb_low","bb_width","bb_pos",
    "vol_zscore_20"
]

def load_dataset(cfg):
    frames = []
    for sym in cfg.symbols:
        raw = fetch_ohlcv_binance(symbol=sym, timeframe=cfg.timeframe, limit=cfg.limit)
        feat = build_features(raw)
        feat["symbol"] = sym
        feat = create_3class_labels(feat, horizon=cfg.horizon_bars, buy_threshold=cfg.buy_threshold, sell_threshold=cfg.sell_threshold)
        frames.append(feat)
    df = pd.concat(frames, ignore_index=True)
    return df.dropna(subset=FEATURE_COLS + ["target"]).sort_values(["timestamp", "symbol"]).reset_index(drop=True)

def train_random_forest(X_train, y_train, random_state=42):
    model = RandomForestClassifier(random_state=random_state, class_weight="balanced", n_jobs=-1)
    param_grid = {"n_estimators": [200, 400], "max_depth": [6, 10, None], "min_samples_split": [2, 10], "min_samples_leaf": [1, 3]}
    gs = GridSearchCV(model, param_grid=param_grid, cv=TimeSeriesSplit(n_splits=4), scoring="f1_macro", n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_, gs.best_score_

def train_xgboost(X_train, y_train, random_state=42):
    if not HAS_XGB:
        raise ImportError("xgboost is not installed. pip install xgboost")
    model = XGBClassifier(random_state=random_state, eval_metric="mlogloss", n_estimators=300, objective="multi:softmax", num_class=3)
    param_grid = {"max_depth": [4, 6], "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]}
    gs = GridSearchCV(model, param_grid=param_grid, cv=TimeSeriesSplit(n_splits=4), scoring="f1_macro", n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_, gs.best_score_

def run_training(cfg: TrainConfig):
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.report_dir).mkdir(parents=True, exist_ok=True)
    df = load_dataset(cfg)
    split_idx = int(len(df) * (1 - cfg.test_size_ratio))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target"]
    if cfg.model_name == "xgboost":
        model, best_params, cv_score = train_xgboost(X_train, y_train, cfg.random_state)
        model_file = "xgb_classifier.pkl"
    else:
        model, best_params, cv_score = train_random_forest(X_train, y_train, cfg.random_state)
        model_file = "rf_classifier.pkl"
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")
    clf_report = classification_report(y_test, y_pred, digits=4)
    test_df = test_df.copy()
    test_df["pred"] = y_pred
    equity_curve, trades = backtest_from_signals(test_df, signal_col="pred", price_col="close")
    tmetrics = trading_metrics_from_equity(equity_curve, trades)
    meta = {"model_name": cfg.model_name, "symbols": cfg.symbols, "timeframe": cfg.timeframe, "features": FEATURE_COLS, "horizon_bars": cfg.horizon_bars, "buy_threshold": cfg.buy_threshold, "sell_threshold": cfg.sell_threshold, "best_params": best_params, "cv_f1_macro": float(cv_score), "test_accuracy": float(acc), "test_f1_macro": float(f1m), "trading_metrics": tmetrics}
    save_model_bundle(model=model, model_path=str(Path(cfg.out_dir) / model_file), metadata=meta, metadata_path=str(Path(cfg.out_dir) / "model_meta.json"))
    with open(Path(cfg.report_dir) / "ml_metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    pd.DataFrame(trades).to_csv(Path(cfg.report_dir) / "backtest_comparison.csv", index=False)
    print("\n=== TRAINING COMPLETE ===")
    print(f"Model: {cfg.model_name}")
    print(f"Best params: {best_params}")
    print(f"CV F1 Macro: {cv_score:.4f}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1 Macro: {f1m:.4f}")
    print("\nClassification report:")
    print(clf_report)
    print("\nTrading metrics:")
    for k, v in tmetrics.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    cfg = TrainConfig()
    run_training(cfg)
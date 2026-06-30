from __future__ import annotations
import pandas as pd
from bot.ml.feature_engineering import build_features
from bot.ml.model_registry import load_model_bundle

CLASS_TO_SIGNAL = {2: "buy", 1: "hold", 0: "sell"}

def predict_signal_from_df(
    ohlcv_df: pd.DataFrame,
    model_path: str = "models/trained/rf_classifier.pkl",
    meta_path: str = "models/trained/model_meta.json",
) -> str:
    model, meta = load_model_bundle(model_path, meta_path)
    features = meta["features"]

    feat_df = build_features(ohlcv_df).dropna().reset_index(drop=True)
    if feat_df.empty:
        return "hold"

    x = feat_df.iloc[[-1]][features]
    pred = int(model.predict(x)[0])
    return CLASS_TO_SIGNAL.get(pred, "hold")
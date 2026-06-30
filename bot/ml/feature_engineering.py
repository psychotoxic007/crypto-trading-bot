from __future__ import annotations
import pandas as pd
import ta

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ret_1"] = out["close"].pct_change(1)
    out["ret_3"] = out["close"].pct_change(3)
    out["ret_6"] = out["close"].pct_change(6)

    out["rsi_14"] = ta.momentum.RSIIndicator(close=out["close"], window=14).rsi()

    macd = ta.trend.MACD(close=out["close"], window_slow=26, window_fast=12, window_sign=9)
    out["macd"] = macd.macd()
    out["macd_signal"] = macd.macd_signal()
    out["macd_hist"] = macd.macd_diff()

    out["ema_20"] = ta.trend.EMAIndicator(close=out["close"], window=20).ema_indicator()
    out["ema_50"] = ta.trend.EMAIndicator(close=out["close"], window=50).ema_indicator()
    out["sma_20"] = ta.trend.SMAIndicator(close=out["close"], window=20).sma_indicator()
    out["sma_50"] = ta.trend.SMAIndicator(close=out["close"], window=50).sma_indicator()

    out["ema_cross"] = (out["ema_20"] > out["ema_50"]).astype(int)
    out["sma_cross"] = (out["sma_20"] > out["sma_50"]).astype(int)

    bb = ta.volatility.BollingerBands(close=out["close"], window=20, window_dev=2)
    out["bb_mid"] = bb.bollinger_mavg()
    out["bb_high"] = bb.bollinger_hband()
    out["bb_low"] = bb.bollinger_lband()
    out["bb_width"] = (out["bb_high"] - out["bb_low"]) / (out["bb_mid"] + 1e-9)
    out["bb_pos"] = (out["close"] - out["bb_low"]) / ((out["bb_high"] - out["bb_low"]) + 1e-9)

    vmean = out["volume"].rolling(20).mean()
    vstd = out["volume"].rolling(20).std()
    out["vol_zscore_20"] = (out["volume"] - vmean) / (vstd + 1e-9)

    return out
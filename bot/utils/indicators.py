import pandas as pd
import ta

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rsi"] = ta.momentum.RSIIndicator(out["close"], window=14).rsi()
    out["ma_fast"] = out["close"].rolling(20).mean()
    out["ma_slow"] = out["close"].rolling(50).mean()
    return out
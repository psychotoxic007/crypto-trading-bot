from __future__ import annotations
import pandas as pd

def create_3class_labels(
    df: pd.DataFrame,
    horizon: int = 8,
    buy_threshold: float = 0.004,
    sell_threshold: float = -0.004
) -> pd.DataFrame:
    out = df.copy()
    future_ret = out["close"].shift(-horizon) / out["close"] - 1.0
    out["target"] = 1
    out.loc[future_ret >= buy_threshold, "target"] = 2
    out.loc[future_ret <= sell_threshold, "target"] = 0
    return out
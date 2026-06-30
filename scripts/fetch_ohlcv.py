import ccxt
import pandas as pd
from pathlib import Path

def fetch_to_csv(symbol="BTC/USDT", timeframe="15m", limit=1000, out_dir="data"):
    ex = ccxt.binance({"enableRateLimit": True})
    rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    Path(out_dir).mkdir(exist_ok=True)
    path = f"{out_dir}/{symbol.replace('/','_')}_{timeframe}.csv"
    df.to_csv(path, index=False)
    print(f"Saved {path}")
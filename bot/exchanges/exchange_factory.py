import os
import ccxt
from dotenv import load_dotenv

load_dotenv()

def get_exchange(name: str, live: bool = False):
    if name.lower() != "binance":
        raise ValueError("Only Binance is enabled in v1.")

    params = {"enableRateLimit": True}
    if live:
        params["apiKey"] = os.getenv("BINANCE_API_KEY", "")
        params["secret"] = os.getenv("BINANCE_API_SECRET", "")
    return ccxt.binance(params)
import time
import pandas as pd
from bot.utils.logger import get_logger
from bot.utils.indicators import add_indicators
from bot.engine.paper_wallet import PaperWallet
from bot.engine.risk_manager import calc_position_size
from bot.engine.order_manager import open_long, close_long

class TradingEngine:
    def __init__(self, config, exchange, strategy):
        self.cfg = config
        self.ex = exchange
        self.strategy = strategy
        self.log = get_logger("engine")
        self.wallet = PaperWallet(config["paper"]["initial_balance_usdt"])

    def fetch_df(self, symbol, timeframe, limit=200):
        rows = self.ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return add_indicators(df).dropna().reset_index(drop=True)

    def run(self):
        risk = self.cfg["risk"]
        tf = self.cfg["timeframe"]
        symbols = self.cfg["symbols"]

        self.log.info("Paper engine started.")
        while True:
            prices = {}
            for sym in symbols:
                try:
                    df = self.fetch_df(sym, tf)
                    price = float(df.iloc[-1]["close"])
                    prices[sym] = price
                    signal = self.strategy.generate_signal(df)

                    if sym in self.wallet.positions:
                        p = self.wallet.positions[sym]
                        if price <= p["sl"] or price >= p["tp"] or signal == "sell":
                            ok, msg = close_long(self.wallet, sym, price, risk["fee_pct"])
                            if ok:
                                self.log.info(msg)

                    if signal == "buy" and sym not in self.wallet.positions:
                        qty = calc_position_size(self.wallet.usdt, risk["risk_per_trade"], price, risk["stop_loss_pct"])
                        ok, msg = open_long(self.wallet, sym, price, qty, risk["stop_loss_pct"], risk["take_profit_pct"], risk["fee_pct"])
                        if ok:
                            self.log.info(msg)

                except Exception as e:
                    self.log.exception(f"{sym} loop error: {e}")

            eq = self.wallet.equity(prices)
            self.log.info(f"Equity={eq:.2f} USDT | Cash={self.wallet.usdt:.2f} | Positions={list(self.wallet.positions.keys())}")
            time.sleep(self.cfg["poll_seconds"])
import pandas as pd
from bot.utils.indicators import add_indicators
from bot.engine.paper_wallet import PaperWallet
from bot.engine.risk_manager import calc_position_size
from bot.engine.order_manager import open_long, close_long
from bot.backtest.metrics import compute_metrics

class Backtester:
    def __init__(self, config, strategy):
        self.cfg = config
        self.strategy = strategy

    def run_on_df(self, symbol: str, df: pd.DataFrame):
        risk = self.cfg["risk"]
        wallet = PaperWallet(self.cfg["paper"]["initial_balance_usdt"])
        df = add_indicators(df).dropna().reset_index(drop=True)

        equity_curve = []
        logs = []

        for i in range(60, len(df)):
            row = df.iloc[i]
            view = df.iloc[: i + 1]
            price = float(row["close"])
            signal = self.strategy.generate_signal(view)

            if symbol in wallet.positions:
                p = wallet.positions[symbol]
                if price <= p["sl"] or price >= p["tp"] or signal == "sell":
                    ok, msg = close_long(wallet, symbol, price, risk["fee_pct"])
                    if ok:
                        logs.append(msg)

            if signal == "buy" and symbol not in wallet.positions:
                qty = calc_position_size(wallet.usdt, risk["risk_per_trade"], price, risk["stop_loss_pct"])
                ok, msg = open_long(wallet, symbol, price, qty, risk["stop_loss_pct"], risk["take_profit_pct"], risk["fee_pct"])
                if ok:
                    logs.append(msg)

            eq = wallet.equity({symbol: price})
            equity_curve.append(eq)

        return {
            "symbol": symbol,
            "metrics": compute_metrics(equity_curve),
            "logs": logs[-20:],
        }
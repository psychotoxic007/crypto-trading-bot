from __future__ import annotations
from typing import List, Dict, Tuple
import pandas as pd

def backtest_from_signals(
    df: pd.DataFrame,
    signal_col: str = "pred",
    price_col: str = "close",
    fee_pct: float = 0.001,
    slippage_pct: float = 0.0005,
    initial_cash: float = 10_000.0
) -> Tuple[List[float], List[Dict]]:
    cash = initial_cash
    qty = 0.0
    in_pos = False
    entry = 0.0
    equity_curve = []
    trades = []

    for _, row in df.iterrows():
        price = float(row[price_col])
        sig = int(row[signal_col])

        if in_pos and sig == 0:
            px = price * (1 - slippage_pct)
            proceeds = qty * px
            fee = proceeds * fee_pct
            cash += proceeds - fee
            pnl = (px - entry) * qty - fee
            trades.append({"side": "sell", "price": px, "qty": qty, "pnl": pnl})
            qty = 0.0
            in_pos = False

        if (not in_pos) and sig == 2:
            px = price * (1 + slippage_pct)
            buy_qty = cash / (px * (1 + fee_pct))
            if buy_qty > 0:
                cost = buy_qty * px
                fee = cost * fee_pct
                cash -= (cost + fee)
                qty = buy_qty
                entry = px
                in_pos = True
                trades.append({"side": "buy", "price": px, "qty": qty, "pnl": 0.0})

        equity = cash + (qty * price if in_pos else 0.0)
        equity_curve.append(equity)

    if in_pos and len(df) > 0:
        last_price = float(df.iloc[-1][price_col]) * (1 - slippage_pct)
        proceeds = qty * last_price
        fee = proceeds * fee_pct
        cash += proceeds - fee
        pnl = (last_price - entry) * qty - fee
        trades.append({"side": "sell_forced", "price": last_price, "qty": qty, "pnl": pnl})
        equity_curve[-1] = cash

    return equity_curve, trades
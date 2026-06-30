from __future__ import annotations
import numpy as np

def _max_drawdown(equity):
    arr = np.array(equity, dtype=float)
    if len(arr) == 0:
        return 0.0
    peak = np.maximum.accumulate(arr)
    dd = (arr - peak) / (peak + 1e-9)
    return float(dd.min())

def trading_metrics_from_equity(equity_curve, trades, bars_per_year=365*24*4):
    if len(equity_curve) < 2:
        return {"return_pct": 0.0, "sharpe": 0.0, "max_drawdown_pct": 0.0, "win_rate_pct": 0.0, "profit_factor": 0.0, "num_closed_trades": 0}
    eq = np.array(equity_curve, dtype=float)
    rets = np.diff(eq) / (eq[:-1] + 1e-9)
    sharpe = (np.mean(rets) / (np.std(rets) + 1e-12)) * np.sqrt(bars_per_year)
    total_return = (eq[-1] / eq[0] - 1.0) * 100
    mdd = _max_drawdown(eq) * 100
    closed_pnls = [t["pnl"] for t in trades if t["side"] in ("sell", "sell_forced")]
    wins = [p for p in closed_pnls if p > 0]
    losses = [p for p in closed_pnls if p < 0]
    win_rate = (len(wins) / len(closed_pnls) * 100) if closed_pnls else 0.0
    gross_profit = sum(wins) if wins else 0.0
    gross_loss = abs(sum(losses)) if losses else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0
    return {"return_pct": round(float(total_return), 4), "sharpe": round(float(sharpe), 4), "max_drawdown_pct": round(float(abs(mdd)), 4), "win_rate_pct": round(float(win_rate), 4), "profit_factor": round(float(profit_factor), 4) if np.isfinite(profit_factor) else "inf", "num_closed_trades": int(len(closed_pnls))}
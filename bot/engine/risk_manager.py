def calc_position_size(balance_usdt: float, risk_per_trade: float, entry: float, stop_loss_pct: float) -> float:
    risk_amount = balance_usdt * risk_per_trade
    stop_distance = entry * stop_loss_pct
    if stop_distance <= 0:
        return 0.0
    qty = risk_amount / stop_distance
    return max(qty, 0.0)
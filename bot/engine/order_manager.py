def open_long(wallet, symbol, price, qty, sl_pct, tp_pct, fee_pct):
    cost = qty * price
    fee = cost * fee_pct
    total = cost + fee
    if wallet.usdt < total:
        return False, "Insufficient USDT"
    wallet.usdt -= total
    wallet.positions[symbol] = {
        "amount": qty,
        "entry": price,
        "sl": price * (1 - sl_pct),
        "tp": price * (1 + tp_pct),
    }
    return True, f"OPEN {symbol} qty={qty:.6f} @ {price:.2f}"

def close_long(wallet, symbol, price, fee_pct):
    if symbol not in wallet.positions:
        return False, "No position"
    pos = wallet.positions.pop(symbol)
    proceeds = pos["amount"] * price
    fee = proceeds * fee_pct
    wallet.usdt += (proceeds - fee)
    pnl = (price - pos["entry"]) * pos["amount"] - (pos["entry"]*pos["amount"]*fee_pct) - fee
    return True, f"CLOSE {symbol} @ {price:.2f} | PnL={pnl:.2f} USDT"
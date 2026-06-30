def compute_metrics(equity_curve):
    if not equity_curve:
        return {}
    start = equity_curve[0]
    end = equity_curve[-1]
    ret = (end - start) / start * 100
    peak = equity_curve[0]
    max_dd = 0
    for x in equity_curve:
        peak = max(peak, x)
        dd = (peak - x) / peak * 100
        max_dd = max(max_dd, dd)
    return {
        "start_equity": round(start, 2),
        "end_equity": round(end, 2),
        "return_pct": round(ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
    }
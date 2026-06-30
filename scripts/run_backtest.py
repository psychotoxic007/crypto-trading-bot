import pandas as pd
from bot.config_loader import load_config
from bot.strategies.strategy_router import get_strategy
from bot.backtest.backtester import Backtester

if __name__ == "__main__":
    cfg = load_config()
    strat = get_strategy(cfg)
    bt = Backtester(cfg, strat)

    for sym in cfg["symbols"]:
        path = f"data/{sym.replace('/','_')}_{cfg['timeframe']}.csv"
        df = pd.read_csv(path)
        res = bt.run_on_df(sym, df)
        print(f"\n=== {sym} ===")
        print(res["metrics"])
        for line in res["logs"]:
            print(line)
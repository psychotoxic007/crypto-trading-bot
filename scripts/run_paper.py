from bot.config_loader import load_config
from bot.exchanges.exchange_factory import get_exchange
from bot.strategies.strategy_router import get_strategy
from bot.engine.trading_engine import TradingEngine

if __name__ == "__main__":
    cfg = load_config()
    ex = get_exchange(cfg["exchange"], live=False)
    strategy = get_strategy(cfg)
    engine = TradingEngine(cfg, ex, strategy)
    engine.run()
from .rsi_strategy import RSIStrategy
from .ma_crossover_strategy import MACrossoverStrategy
from .ml_strategy import MLStrategy

def get_strategy(cfg: dict):
    name = cfg["strategy"]["name"].lower()

    if name == "rsi":
        c = cfg["strategy"]["rsi"]
        return RSIStrategy(oversold=c["oversold"], overbought=c["overbought"])

    if name == "ma_crossover":
        return MACrossoverStrategy()

    if name == "ml":
        ml_cfg = cfg["strategy"].get("ml", {})
        model_path = ml_cfg.get("model_path", "models/trained/rf_classifier.pkl")
        meta_path = ml_cfg.get("meta_path", "models/trained/model_meta.json")
        return MLStrategy(model_path=model_path, meta_path=meta_path)

    raise ValueError(f"Unsupported strategy: {name}")
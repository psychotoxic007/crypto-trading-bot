from .base_strategy import BaseStrategy

class MACrossoverStrategy(BaseStrategy):
    def generate_signal(self, df):
        if len(df) < 60:
            return "hold"
        prev = df.iloc[-2]
        curr = df.iloc[-1]
        if prev["ma_fast"] <= prev["ma_slow"] and curr["ma_fast"] > curr["ma_slow"]:
            return "buy"
        if prev["ma_fast"] >= prev["ma_slow"] and curr["ma_fast"] < curr["ma_slow"]:
            return "sell"
        return "hold"
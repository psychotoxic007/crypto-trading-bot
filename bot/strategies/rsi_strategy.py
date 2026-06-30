from .base_strategy import BaseStrategy

class RSIStrategy(BaseStrategy):
    def __init__(self, oversold=30, overbought=70):
        self.oversold = oversold
        self.overbought = overbought

    def generate_signal(self, df):
        if len(df) < 20:
            return "hold"
        rsi = df.iloc[-1]["rsi"]
        if rsi < self.oversold:
            return "buy"
        if rsi > self.overbought:
            return "sell"
        return "hold"
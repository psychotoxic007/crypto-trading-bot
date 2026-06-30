class PaperWallet:
    def __init__(self, initial_usdt: float):
        self.usdt = initial_usdt
        self.positions = {}  # symbol -> {"amount", "entry", "sl", "tp"}

    def equity(self, prices: dict) -> float:
        total = self.usdt
        for sym, p in self.positions.items():
            total += p["amount"] * prices.get(sym, p["entry"])
        return total
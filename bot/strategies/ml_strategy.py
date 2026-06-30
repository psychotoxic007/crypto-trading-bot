from bot.strategies.base_strategy import BaseStrategy
from bot.ml.infer import predict_signal_from_df

class MLStrategy(BaseStrategy):
    def __init__(self, model_path="models/trained/rf_classifier.pkl", meta_path="models/trained/model_meta.json"):
        self.model_path = model_path
        self.meta_path = meta_path

    def generate_signal(self, df):
        try:
            return predict_signal_from_df(df, self.model_path, self.meta_path)
        except Exception:
            return "hold"
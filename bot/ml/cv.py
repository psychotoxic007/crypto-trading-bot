from __future__ import annotations
from sklearn.model_selection import TimeSeriesSplit

def walk_forward_splits(n_splits: int = 5):
    return TimeSeriesSplit(n_splits=n_splits)
from __future__ import annotations
import json
from pathlib import Path
import joblib

def save_model_bundle(model, model_path: str, metadata: dict, metadata_path: str):
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

def load_model_bundle(model_path: str, metadata_path: str):
    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta
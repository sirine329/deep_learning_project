import os 
import numpy as np
import pandas as pd
import yaml

from src.preprocessing.audio import preprocess_audio
from src.preprocessing.split import make_split
from src.preprocessing.text import clean_text
from src.validation.validate_processed import check
from src.utils.common import load_config


def test_clean_text():
    assert clean_text("  J\u2019aimerais   CHANGER ") == "j'aimerais changer"


def test_preprocess_audio():
    y = 0.2 * np.sin(np.linspace(0, 1000, 8000)).astype("float32")
    out = preprocess_audio(y, 8000, 16000, 30, 0.95)
    assert abs(len(out) - 16000) < 1000                 # bien en 16 kHz
    assert abs(np.abs(out).max() - 0.95) < 0.001        # bien normalisé


def test_split_without_leak():
    df = pd.DataFrame({"text": [f"phrase {i // 2}" for i in range(400)],
                       "intent_id": [(i // 2) % 4 for i in range(400)]})
    df["split"] = make_split(df, {"val": 0.15, "test": 0.15}, 42)
    assert (df.groupby("text").split.nunique() == 1).all()


def test_processed_data():
    cfg = load_config(os.getenv("PIPELINE_CONFIG", "configs/params.yaml"))
    df = pd.read_csv(cfg["paths"]["processed"] + "/metadata.csv")
    assert check(df, cfg) == []
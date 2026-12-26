"""Entraînement de fumée : 1 époque sur de fausses données, dans un dossier temporaire."""
import json

import mlflow
import torch
import yaml

from src.train import train_one
from src.utils.common import get_logger


def test_smoke_training(tmp_path, monkeypatch):
    with open("configs/model.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["epochs"] = 1

    monkeypatch.chdir(tmp_path)          # rien n'est écrit dans le vrai projet
    for folder in ["data/processed", "data/features", "configs"]:
        (tmp_path / folder).mkdir(parents=True)
    weights = {str(i): 1.0 for i in range(14)}
    (tmp_path / "data/processed/class_weights.json").write_text(json.dumps(weights))
    (tmp_path / "configs/model.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "dvc.lock").write_text("smoke")
    for split, n in [("train", 28), ("val", 14)]:
        torch.save({"audio": torch.randn(n, 1024), "text": torch.randn(n, 768),
                    "y": torch.arange(n) % 14}, f"data/features/{split}.pt")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("smoke")
    train_one(cfg, 42, "data/features", get_logger("smoke"))
    assert (tmp_path / "models" / f"{cfg['model']['fusion']['name']}_seed42.pt").exists()
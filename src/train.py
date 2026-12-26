"""Entraîne un modèle (une exécution MLflow par graine). Le test n'est pas utilisé ici."""
import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import psutil
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score

from src.data.dataset import make_loader
from src.models.multimodal import MultimodalModel
from src.utils.common import get_logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAGS = {"audio_only": "unimodal-audio", "text_only": "unimodal-texte", "concat": "fusion-simple",
        "late": "fusion-simple-tardive", "gmu": "fusion-retenue"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def run_epoch(model, loader, weights, optimizer=None):
    """Une époque ; entraîne si un optimiseur est fourni."""
    model.train(optimizer is not None)
    total, n, ys, preds = 0.0, 0, [], []
    for batch in loader:
        with torch.set_grad_enabled(optimizer is not None):
            out = model(batch["inputs"], batch["mask"])
            loss = model.loss(out, batch["y"], weights)
        if optimizer:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # écrêtage des gradients
            optimizer.step()
        total += loss.item() * len(batch["y"])
        n += len(batch["y"])
        ys += batch["y"].tolist()
        preds += out["logits"].argmax(1).tolist()
    return {"loss": total / n, "f1": f1_score(ys, preds, average="macro", zero_division=0),
            "acc": accuracy_score(ys, preds)}


def plot_curves(history, file):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, key in zip(axes, ["loss", "f1"]):
        for split in ["train", "val"]:
            ax.plot([h[split][key] for h in history], label=split)
        ax.set_title(key)
        ax.set_xlabel("époque")
        ax.legend()
    fig.tight_layout()
    fig.savefig(file)
    plt.close(fig)


def train_one(cfg, seed, features_dir, log):
    t = cfg["train"]
    name = cfg["model"]["fusion"]["name"]
    set_seed(seed)
    train_loader = make_loader("train", t["batch_size"], shuffle=True, seed=seed, features_dir=features_dir)
    val_loader = make_loader("val", t["batch_size"], features_dir=features_dir)
    raw = json.loads(Path("data/processed/class_weights.json").read_text(encoding="utf-8"))
    weights = torch.tensor([raw[str(i)] for i in range(len(raw))], dtype=torch.float32)

    model = MultimodalModel(cfg["model"], n_classes=len(weights))
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    n_params = sum(p.numel() for p in model.parameters())
    git = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True)
    commit = git.stdout.strip()
    data_version = hashlib.md5(Path("dvc.lock").read_bytes()).hexdigest()
    checkpoint = Path("models") / f"{name}_seed{seed}.pt"
    curves = Path("reports/plots") / f"courbes_{name}_seed{seed}.png"
    checkpoint.parent.mkdir(exist_ok=True)
    curves.parent.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=f"{name}_seed{seed}"):
        mlflow.set_tags({"model_type": TAGS[name], "author": "Sirine"})
        mlflow.log_params({**{f"model.{k}": v for k, v in cfg["model"].items()},
                           **{f"train.{k}": v for k, v in t.items() if k != "seeds"},
                           "seed": seed, "n_params": n_params,
                           "git_commit": commit, "dvc_lock_md5": data_version})
        best, best_epoch, history, times = (-1.0, float("-inf")), 0, [], []
        for epoch in range(1, t["epochs"] + 1):
            start = time.time()
            tr = run_epoch(model, train_loader, weights, optimizer)
            va = run_epoch(model, val_loader, weights)
            seconds = time.time() - start
            memory = psutil.Process().memory_info().rss / 1e6
            scheduler.step(va["f1"])
            history.append({"train": tr, "val": va})
            times.append(seconds)
            mlflow.log_metrics({**{f"train_{k}": v for k, v in tr.items()},
                                **{f"val_{k}": v for k, v in va.items()},
                                "epoch_seconds": seconds, "memory_mb": memory,
                                "lr": optimizer.param_groups[0]["lr"]}, step=epoch)
            log.info("%s seed=%d époque=%d train_loss=%.3f val_loss=%.3f val_f1=%.3f temps=%.2fs mémoire=%.0fMo",
                     name, seed, epoch, tr["loss"], va["loss"], va["f1"], seconds, memory)
            score = (va["f1"], -va["loss"])               # à F1 égal, la plus petite perte
            if score > best:
                best, best_epoch = score, epoch
                torch.save({"state_dict": model.state_dict(), "config": cfg["model"]}, checkpoint)
            elif epoch - best_epoch >= t["patience"]:
                break                                     # arrêt anticipé
        plot_curves(history, curves)
        mlflow.log_metrics({"best_val_f1": best[0], "best_epoch": best_epoch,
                            "mean_epoch_seconds": float(np.mean(times))})
        for file in [checkpoint, curves, Path("configs/model.yaml")]:
            mlflow.log_artifact(str(file))
    return best[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="audio_only, text_only, concat, late ou gmu")
    p.add_argument("--epochs", type=int)
    p.add_argument("--features-dir", default="data/features")
    args = p.parse_args()
    cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    if args.model:
        cfg["model"]["fusion"]["name"] = args.model
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    log = get_logger("train")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("appels-service-client")
    scores = [train_one(cfg, seed, args.features_dir, log) for seed in cfg["train"]["seeds"]]
    log.info("%s : F1 macro validation = %.3f ± %.3f", cfg["model"]["fusion"]["name"],
             np.mean(scores), np.std(scores))


if __name__ == "__main__":
    main()
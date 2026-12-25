"""Évalue les modèles entraînés sur le test (à lancer une seule fois, à la fin)."""
import json
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import torch
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

from src.data.dataset import make_loader
from src.models.multimodal import MultimodalModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = ["audio_only", "text_only", "concat", "late", "gmu"]


def predict(model, missing=()):
    ys, preds, gates = [], [], []
    with torch.no_grad():
        for batch in make_loader("test", 16, missing=missing):
            out = model(batch["inputs"], batch["mask"])
            ys += batch["y"].tolist()
            preds += out["logits"].argmax(1).tolist()
            if "z" in out:
                gates.append(out["z"].mean(dim=1))
    gate = float(torch.cat(gates).mean()) if gates else None
    return ys, preds, gate


def scores(ys, preds):
    return {"f1": f1_score(ys, preds, average="macro", zero_division=0), "acc": accuracy_score(ys, preds)}


def main():
    cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    labels = json.loads(Path("data/processed/label_map.json").read_text(encoding="utf-8"))
    names = [labels[str(i)] for i in range(len(labels))]
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    plots = Path("reports/plots")
    plots.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in MODELS:
        runs, all_y, all_pred = [], [], []
        for seed in cfg["train"]["seeds"]:
            ckpt = torch.load(Path("models") / f"{name}_seed{seed}.pt")
            model = MultimodalModel(ckpt["config"], n_classes=len(names))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            ys, preds, gate = predict(model)
            res = {f"test_{k}": v for k, v in scores(ys, preds).items()}
            if name in ("concat", "late", "gmu"):              # masquage d'une modalité
                for m in ("audio", "text"):
                    y_m, p_m, _ = predict(model, missing=(m,))
                    res[f"test_f1_sans_{m}"] = scores(y_m, p_m)["f1"]
            if gate is not None:
                res["porte_moyenne_audio"] = gate
            runs.append(res)
            all_y += ys
            all_pred += preds
            found = mlflow.search_runs(experiment_names=["appels-service-client"],
                                       filter_string=f"tags.mlflow.runName = '{name}_seed{seed}'",
                                       order_by=["start_time DESC"])
            with mlflow.start_run(run_id=found.run_id[0]):
                mlflow.log_metrics(res)
            seconds = found["metrics.mean_epoch_seconds"][0]
            runs[-1]["temps_epoque_s"] = float(seconds)
        report[name] = {k: {"moyenne": float(np.mean([r[k] for r in runs])),
                            "ecart_type": float(np.std([r[k] for r in runs]))} for k in runs[0]}
        report[name]["n_params"] = sum(p.numel() for p in model.parameters())
        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay.from_predictions(all_y, all_pred, labels=range(len(names)), display_labels=names,
                                                xticks_rotation=90, ax=ax, colorbar=False)
        ax.set_title(f"{name} (test, somme des graines)")
        fig.tight_layout()
        fig.savefig(plots / f"confusion_{name}.png")
        plt.close(fig)

    Path("reports/metrics.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    def cell(res, key):
        return f"{res[key]['moyenne']:.3f} ± {res[key]['ecart_type']:.3f}" if key in res else "-"

    lines = ["| Modèle | F1 macro | Exactitude | Sans audio | Sans texte | Paramètres | s/époque |",
             "|---|---|---|---|---|---|---|"]
    for name, r in report.items():
        lines.append(f"| {name} | {cell(r, 'test_f1')} | {cell(r, 'test_acc')} | {cell(r, 'test_f1_sans_audio')} "
                     f"| {cell(r, 'test_f1_sans_text')} | {r['n_params']} | {r['temps_epoque_s']['moyenne']:.2f} |")
    lines.append(f"\nPorte GMU (1 = audio, 0 = texte) : {cell(report['gmu'], 'porte_moyenne_audio')}")
    table = "\n".join(lines) + "\n"
    Path("reports/results.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
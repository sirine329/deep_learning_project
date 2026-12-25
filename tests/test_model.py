from pathlib import Path

import pytest
import torch
import yaml

from src.data.dataset import make_loader
from src.models.multimodal import MultimodalModel

MODELS = ["audio_only", "text_only", "concat", "late", "gmu"]


def build(name):
    cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))["model"]
    cfg["fusion"]["name"] = name
    torch.manual_seed(42)
    return MultimodalModel(cfg)


@pytest.fixture
def batch(tmp_path):
    folder = Path("data/features")
    if not (folder / "train.pt").exists():      # sur GitHub : données factices
        folder = tmp_path
        torch.save({"audio": torch.randn(16, 1024), "text": torch.randn(16, 768),
                    "y": torch.arange(16) % 14}, folder / "train.pt")
    return next(iter(make_loader("train", features_dir=folder)))


@pytest.mark.parametrize("name", MODELS)
def test_shapes(name, batch):
    out = build(name)(batch["inputs"], batch["mask"])
    assert out["logits"].shape == (len(batch["y"]), 14)
@pytest.mark.parametrize("missing", ["audio", "text"])
@pytest.mark.parametrize("name", ["concat", "late", "gmu"])
def test_missing_modality(name, missing, batch):
    inputs, mask = dict(batch["inputs"]), dict(batch["mask"])
    inputs[missing] = torch.zeros_like(inputs[missing])
    mask[missing] = torch.zeros_like(mask[missing])
    out = build(name).eval()(inputs, mask)
    assert out["logits"].shape == (len(batch["y"]), 14)
    assert torch.isfinite(out["logits"]).all()
@pytest.mark.parametrize("name", MODELS)
def test_overfit_one_batch(name, batch):
    model = build(name)
    model.p_drop = 0.0                                  # pas de modality dropout
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0                               # pas de dropout
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(300):
        optimizer.zero_grad()
        loss = model.loss(model(batch["inputs"], batch["mask"]), batch["y"])
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1
# Test 4 : reproductibilité
def train_once(name, batch):
    model = build(name)                                 # build fixe la graine à 42
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(10):
        optimizer.zero_grad()
        loss = model.loss(model(batch["inputs"], batch["mask"]), batch["y"])
        loss.backward()
        optimizer.step()
    return model.eval()(batch["inputs"], batch["mask"])["logits"]


@pytest.mark.parametrize("name", MODELS)
def test_reproducible(name, batch):
    assert torch.equal(train_once(name, batch), train_once(name, batch))
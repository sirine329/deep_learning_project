"""Chargement des représentations produites par le pipeline."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

MODALITIES = ("audio", "text")
DIMS = {"audio": 1024, "text": 768}


class MultimodalDataset(Dataset):
    def __init__(self, split, features_dir="data/features", missing=()):
        self.data = torch.load(Path(features_dir) / f"{split}.pt")
        self.missing = set(missing)   # pour masquer une modalité au test

    def __len__(self):
        return len(self.data["y"])

    def __getitem__(self, i):
        inputs, mask = {}, {}
        for m in MODALITIES:
            mask[m] = m not in self.missing
            inputs[m] = self.data[m][i] if mask[m] else None
        return {"inputs": inputs, "mask": mask, "y": self.data["y"][i]}


def collate(samples):
    inputs, mask = {}, {}
    for m in MODALITIES:
        # une modalité absente est remplacée par des zéros, et signalée par le masque
        inputs[m] = torch.stack([s["inputs"][m] if s["mask"][m] else torch.zeros(DIMS[m])
                                 for s in samples])
        mask[m] = torch.tensor([s["mask"][m] for s in samples])
    return {"inputs": inputs, "mask": mask, "y": torch.stack([s["y"] for s in samples])}


def make_loader(split, batch_size=16, shuffle=False, seed=42, **kwargs):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(MultimodalDataset(split, **kwargs), batch_size=batch_size,
                      shuffle=shuffle, collate_fn=collate, generator=generator)
                      
"""Baseline unimodale."""
from torch import nn
from torch.nn import functional as F

from src.models.heads.classifier import make_head


class Single(nn.Module):
    def __init__(self, modality, dim, n_classes):
        super().__init__()
        self.modality = modality              # "audio" ou "text"
        self.head = make_head(dim, n_classes)

    def forward(self, h, u, present):
        return {"logits": self.head(u[self.modality])}

    def loss(self, out, y, present, weights, aux_weight):
        return F.cross_entropy(out["logits"], y, weight=weights)
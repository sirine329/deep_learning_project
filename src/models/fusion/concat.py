"""Fusion simple : concaténation."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.heads.classifier import make_head


class Concat(nn.Module):
    def __init__(self, dim, n_classes):
        super().__init__()
        self.head = make_head(2 * dim, n_classes)

    def forward(self, h, u, present):
        return {"logits": self.head(torch.cat([u["audio"], u["text"]], dim=1))}

    def loss(self, out, y, present, weights, aux_weight):
        return F.cross_entropy(out["logits"], y, weight=weights)
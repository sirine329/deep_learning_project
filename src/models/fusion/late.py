"""Fusion tardive : moyenne des probabilités des deux branches."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.heads.classifier import make_head


class Late(nn.Module):
    def __init__(self, dim, n_classes):
        super().__init__()
        self.heads = nn.ModuleDict({m: make_head(dim, n_classes) for m in ("audio", "text")})

    def forward(self, h, u, present):
        aux = {m: head(u[m]) for m, head in self.heads.items()}
        probs = torch.stack([aux[m].softmax(1) * present[m][:, None] for m in aux]).sum(0)
        n = sum(present[m].float() for m in aux)[:, None]
        return {"logits": (probs / n).clamp_min(1e-9).log(), "aux": aux}

    def loss(self, out, y, present, weights, aux_weight):
        # chaque branche apprend séparément
        return sum(F.cross_entropy(z, y, weight=weights) for z in out["aux"].values())
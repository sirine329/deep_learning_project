"""Fusion retenue : unité à porte (GMU), avec pertes auxiliaires."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.heads.classifier import make_head


class GMU(nn.Module):
    def __init__(self, raw_dims, dim, n_classes):
        super().__init__()
        self.gate = nn.Linear(raw_dims["audio"] + raw_dims["text"], dim)
        self.head = make_head(dim, n_classes)
        self.aux_heads = nn.ModuleDict({m: make_head(dim, n_classes) for m in raw_dims})

    def forward(self, h, u, present):
        z = torch.sigmoid(self.gate(torch.cat([h["audio"], h["text"]], dim=1)))
        fused = z * u["audio"] + (1 - z) * u["text"]
        aux = {m: head(u[m]) for m, head in self.aux_heads.items()}
        return {"logits": self.head(fused), "aux": aux, "z": z}

    def loss(self, out, y, present, weights, aux_weight):
        loss = F.cross_entropy(out["logits"], y, weight=weights)
        for m, logits in out["aux"].items():
            keep = present[m]                       # ignore la modalité masquée
            if keep.any():
                loss = loss + aux_weight * F.cross_entropy(logits[keep], y[keep], weight=weights)
        return loss
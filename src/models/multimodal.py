"""Assemble projections + fusion + tête à partir de la configuration."""
import torch
from torch import nn

from src.models.encoders.projection import Projection
from src.models.fusion.concat import Concat
from src.models.fusion.gmu import GMU
from src.models.fusion.late import Late
from src.models.fusion.single import Single


class MultimodalModel(nn.Module):
    def __init__(self, cfg, n_classes=14):
        super().__init__()
        name, dim = cfg["fusion"]["name"], cfg["fusion"]["dim"]
        dims = cfg["dims"]
        only = {"audio_only": "audio", "text_only": "text"}.get(name)
        self.modalities = [only] if only else list(cfg["modalities"])
        self.p_drop = cfg["modality_dropout"] if name in ("gmu", "concat") else 0.0
        self.aux_weight = cfg["aux_weight"]
        self.proj = nn.ModuleDict({m: Projection(dims[m], dim, cfg["fusion"]["dropout"])
                                   for m in self.modalities})
        # vecteur appris qui remplace une modalité absente
        self.tokens = nn.ParameterDict()
        if name in ("gmu", "concat"):
            for m in self.modalities:
                self.tokens[m] = nn.Parameter(torch.zeros(dims[m]))
        if only:
            self.fusion = Single(only, dim, n_classes)
        elif name == "gmu":
            self.fusion = GMU({m: dims[m] for m in self.modalities}, dim, n_classes)
        else:
            self.fusion = {"concat": Concat, "late": Late}[name](dim, n_classes)

    def _drop(self, present):
        """Modality dropout : masque au plus une des deux modalités."""
        both = present["audio"] & present["text"]
        hit = (torch.rand(len(both)) < self.p_drop).to(both.device) & both
        audio = (torch.rand(len(both)) < 0.5).to(both.device)
        return {"audio": present["audio"] & ~(hit & audio),
                "text": present["text"] & ~(hit & ~audio)}

    def forward(self, inputs, mask):
        present = {m: mask[m] for m in mask}
        if self.training and self.p_drop > 0:
            present = self._drop(present)
        h = {}
        for m in self.modalities:
            h[m] = inputs[m]
            if m in self.tokens:
                h[m] = torch.where(present[m][:, None], h[m], self.tokens[m])
        u = {m: self.proj[m](h[m]) for m in self.modalities}
        out = self.fusion(h, u, present)
        out["present"] = present
        return out

    def loss(self, out, y, weights=None):
        return self.fusion.loss(out, y, out["present"], weights, self.aux_weight)
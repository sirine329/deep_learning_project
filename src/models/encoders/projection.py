"""Projection d'une représentation pré-calculée vers la dimension commune."""
import torch
from torch import nn


class Projection(nn.Module):
    def __init__(self, in_dim, dim, dropout):
        super().__init__()
        self.linear = nn.Linear(in_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        return self.dropout(torch.tanh(self.linear(h)))
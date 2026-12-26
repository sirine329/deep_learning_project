"""Tête de classification."""
from torch import nn


def make_head(dim, n_classes):
    return nn.Linear(dim, n_classes)
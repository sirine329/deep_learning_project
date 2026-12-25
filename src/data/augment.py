"""Augmentations (train uniquement) qui ne changent pas le motif de l'appel."""
import re

import librosa
import numpy as np


def augment_audio(y, sr, rng):
    y = librosa.effects.time_stretch(y, rate=rng.uniform(0.9, 1.1))     # vitesse
    silence = np.zeros(int(rng.uniform(0, 0.1) * sr), dtype="float32")  # décalage
    y = np.concatenate([silence, y])
    snr = rng.uniform(15, 30)                                           # bruit
    std = np.sqrt(np.mean(y ** 2) / 10 ** (snr / 10))
    return (y + rng.normal(0, std, size=len(y))).astype("float32")


def augment_text(text, rng):
    new = re.sub(r"\b(bonjour|euh|alors|ok|s'il vous plaît)\b", " ", text)
    if rng.random() < 0.5:
        new = re.sub(r"[,.;:!?]", " ", new)
    new = " ".join(new.split())
    return new or text
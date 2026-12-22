"""Nettoyage du texte : data/raw -> data/interim/text.csv."""
import re
import unicodedata

import pandas as pd

from src.utils.common import cli, get_logger, path


def clean_text(t, lowercase=True):
    t = unicodedata.normalize("NFC", str(t))             # accents homogènes
    t = t.replace("\u2019", "'").replace("`", "'")       # apostrophes
    t = re.sub(r"\s+", " ", t).strip()                   # espaces multiples
    return t.lower() if lowercase else t


def main(cfg):
    log = get_logger("preprocess_text")
    df = pd.read_csv(path(cfg, "raw", "metadata.csv"))
    df["text"] = df.text_raw.map(lambda t: clean_text(t, cfg["text"]["lowercase"]))
    df["n_words"] = df.text.str.split().str.len()
    df[["id", "text", "n_words"]].to_csv(path(cfg, "interim", "text.csv"), index=False)
    log.info("%d textes, %.1f mots en moyenne", len(df), df.n_words.mean())


if __name__ == "__main__":
    main(cli())
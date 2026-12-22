"""Simule une fuite en mémoire, sans modifier les fichiers."""
import pandas as pd

from src.utils.common import cli, path
from src.validation.validate_processed import check


def main(cfg):
    df = pd.read_csv(path(cfg, "processed", "metadata.csv"))
    i = df.index[df.split == "test"][0]
    df.loc[i, "text"] = df.text[df.split == "train"].iloc[0]   # fuite volontaire
    errors = check(df, cfg)
    if errors:
        raise SystemExit(f"ÉCHEC qualité (voulu) : {errors}")


if __name__ == "__main__":
    main(cli())
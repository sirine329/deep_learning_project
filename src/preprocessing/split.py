"""Découpage stratifié par motif et groupé par phrase."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.common import cli, get_logger, path, text_key

N_FOLDS = 20  # 20 parts de 5 %


def make_split(df, ratios, seed):
    groups = df.text.map(text_key)
    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    n_test = round(ratios["test"] * N_FOLDS)    # 3 parts = 15 %
    n_val = round(ratios["val"] * N_FOLDS)      # 3 parts = 15 %
    split = pd.Series("train", index=df.index)
    for i, (_, idx) in enumerate(folds.split(df, df.intent_id, groups)):
        if i < n_test:
            split.iloc[idx] = "test"
        elif i < n_test + n_val:
            split.iloc[idx] = "val"
    return split


def main(cfg):
    log = get_logger("split")
    df = pd.read_csv(path(cfg, "interim", "aligned.csv"))
    df["split"] = make_split(df, cfg["split"], cfg["seed"])
    df[["id", "split"]].to_csv(path(cfg, "interim", "splits.csv"), index=False)
    log.info("répartition : %s", df.split.value_counts().to_dict())


if __name__ == "__main__":
    main(cli())
"""Contrôles qualité des données brutes."""
import pandas as pd
import pandera.pandas as pa

from src.utils.common import cli, get_logger, path, write_json


def main(cfg):
    log = get_logger("validate_raw")
    q = cfg["quality"]
    df = pd.read_csv(path(cfg, "raw", "metadata.csv"))

    # 1. Schéma : les colonnes et leurs valeurs
    schema = pa.DataFrameSchema({
        "id": pa.Column(str, unique=True),
        "audio_file": pa.Column(str, unique=True),
        "text_raw": pa.Column(str, pa.Check.str_length(min_value=1)),
        "intent_id": pa.Column(int, pa.Check.in_range(0, q["n_classes"] - 1)),
        "sr_orig": pa.Column(int, pa.Check.isin([8000])),
        "dur_raw": pa.Column(float, pa.Check.gt(0)),
    })
    schema.validate(df)

    # 2. Contrôles globaux
    errors = []
    if len(df) < q["min_rows"]:
        errors.append("volume insuffisant")
    if df.isna().mean().max() > q["max_missing_rate"]:
        errors.append("valeurs manquantes")
    if df.text_raw.str.lower().str.strip().duplicated().mean() > q["max_duplicate_rate"]:
        errors.append("trop de doublons")
    if (df.dur_raw > q["outlier_sec"]).mean() > q["max_outlier_rate"]:
        errors.append("trop de durées aberrantes")
    if df.intent_id.nunique() != q["n_classes"]:
        errors.append("classes absentes")

    # 3. Cohérence entre modalités : chaque texte a son audio
    if not all(path(cfg, "raw", f).exists() for f in df.audio_file):
        errors.append("audio manquant")

    # 4. Rapport, puis arrêt en cas d'erreur
    write_json({"rows": len(df), "errors": errors}, path(cfg, "reports", "validation_raw.json"))
    if errors:
        raise SystemExit(f"ÉCHEC qualité : {errors}")
    log.info("données brutes valides (%d exemples)", len(df))


if __name__ == "__main__":
    main(cli())
"""Contrôles finaux sur data/processed."""
import pandas as pd
import soundfile as sf

from src.utils.common import cli, get_logger, path, text_key, write_json


def check(df, cfg):
    """Retourne la liste des erreurs trouvées."""
    errors = []
    # 1. Fuite : une même phrase dans deux ensembles
    if (df.groupby(df.text.map(text_key)).split.nunique() > 1).any():
        errors.append("fuite entre les ensembles")
    # 2. Toutes les classes dans chaque ensemble
    for split, part in df.groupby("split"):
        if part.intent_id.nunique() != cfg["quality"]["n_classes"]:
            errors.append(f"classes absentes de {split}")
    # 3. Chaque ligne a son audio, au bon format
    for r in df.itertuples():
        f = path(cfg, "processed", r.file)
        if not f.exists():
            errors.append(f"audio manquant : {r.id}")
            continue
        info = sf.info(f)
        if info.samplerate != cfg["audio"]["target_sr"] or info.channels != 1:
            errors.append(f"format invalide : {r.id}")
    return errors


def main(cfg):
    log = get_logger("validate_processed")
    df = pd.read_csv(path(cfg, "processed", "metadata.csv"))
    errors = check(df, cfg)
    write_json({"rows": len(df), "errors": errors}, path(cfg, "reports", "validation.json"))
    if errors:
        raise SystemExit(f"ÉCHEC qualité : {errors[:5]}")
    log.info("tous les contrôles passent (%d exemples)", len(df))


if __name__ == "__main__":
    main(cli())
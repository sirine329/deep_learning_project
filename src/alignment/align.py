"""Alignement : réunit audio, texte et motif d'appel par la clé id."""
import pandas as pd

from src.utils.common import cli, get_logger, path, write_json


def main(cfg):
    log = get_logger("align")
    meta = pd.read_csv(path(cfg, "raw", "metadata.csv"))
    audio = pd.read_csv(path(cfg, "interim", "audio.csv"))
    text = pd.read_csv(path(cfg, "interim", "text.csv"))

    # Jointure : une ligne = un appel avec son audio et son texte
    df = meta.merge(audio, on="id", how="left", validate="one_to_one")
    df = df.merge(text, on="id", how="left", validate="one_to_one")

    # Chaque modalité est-elle présente ?
    df["has_audio"] = df.dur_trim.fillna(0) >= cfg["audio"]["min_sec"]
    df["has_text"] = df.text.fillna("").str.len() > 0
    keep = df.has_audio & df.has_text

    reject_rate = float(1 - keep.mean())
    write_json({"rows_in": len(df), "rows_out": int(keep.sum()), "reject_rate": reject_rate},
               path(cfg, "reports", "alignment.json"))
    if reject_rate > cfg["quality"]["max_reject_rate"]:
        raise SystemExit(f"ÉCHEC qualité : taux de rejet {reject_rate:.1%}")

    df[keep].to_csv(path(cfg, "interim", "aligned.csv"), index=False)
    log.info("%d/%d paires conservées", keep.sum(), len(df))


if __name__ == "__main__":
    main(cli())
"""Export final : data/interim -> data/processed."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.utils.class_weight import compute_class_weight

from src.utils.common import cli, get_logger, path, write_json


def main(cfg):
    log = get_logger("export")
    a = cfg["audio"]
    df = pd.read_csv(path(cfg, "interim", "aligned.csv"))
    df = df.merge(pd.read_csv(path(cfg, "interim", "splits.csv")), on="id", validate="one_to_one")

    # Durée maximale calculée sur le train seulement (évite la fuite)
    p = np.percentile(df.dur_trim[df.split == "train"], a["percentile"])
    max_sec = float(min(np.ceil(p), a["max_sec_cap"]))
    max_len = int(max_sec * a["target_sr"])

    # Sauvegarde des audios tronqués, rangés par ensemble
    shutil.rmtree(Path(cfg["paths"]["processed"]) / "audio", ignore_errors=True)
    files, durs, truncated = [], [], []
    for r in df.itertuples():
        y, sr = sf.read(path(cfg, "interim", "audio", f"{r.id}.wav"), dtype="float32")
        rel = f"audio/{r.split}/{r.id}.wav"
        sf.write(path(cfg, "processed", rel), y[:max_len], sr, subtype="PCM_16")
        files.append(rel)
        durs.append(min(len(y), max_len) / sr)
        truncated.append(len(y) > max_len)
    df["file"], df["dur"], df["truncated"] = files, durs, truncated

    cols = ["id", "split", "file", "text_raw", "text", "intent_id", "intent_name",
            "dur", "n_words", "truncated"]
    df[cols].to_csv(path(cfg, "processed", "metadata.csv"), index=False)

    # Poids de classes, sur le train seulement
    classes = np.arange(cfg["quality"]["n_classes"])
    weights = compute_class_weight("balanced", classes=classes, y=df.intent_id[df.split == "train"])
    write_json(dict(zip(classes.tolist(), weights.tolist())), path(cfg, "processed", "class_weights.json"))

    shutil.copy(path(cfg, "raw", "label_map.json"), path(cfg, "processed", "label_map.json"))
    log.info("durée max %.0f s, %d audios tronqués", max_sec, sum(truncated))


if __name__ == "__main__":
    main(cli())
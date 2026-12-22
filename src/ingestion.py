import io

import numpy as np
import pandas as pd
import soundfile as sf

from src.utils.common import cli, get_logger, path, write_json


def from_huggingface(cfg):
    from datasets import Audio, load_dataset

    s = cfg["source"]
    ds = load_dataset(s["name"], s["lang"], split="train", revision=s["revision"])
    ds = ds.cast_column("audio", Audio(decode=False))
    names = ds.features["intent_class"].names

    def rows():
        for ex in ds:
            a = ex["audio"]
            src = io.BytesIO(a["bytes"]) if a.get("bytes") is not None else a["path"]
            y, sr = sf.read(src, dtype="float32")
            yield y, sr, ex["transcription"], ex["intent_class"]

    return names, rows()


def synthetic(cfg):
    """Faux signaux et phrases, uniquement pour les tests et la CI."""
    rng = np.random.default_rng(cfg["seed"])
    names = [f"intent_{i:02d}" for i in range(cfg["quality"]["n_classes"])]

    def rows():
        for c in range(len(names)):
            for i in range(cfg["source"]["n_per_class"]):
                sr = 8000
                t = np.arange(int(sr * rng.uniform(1, 3))) / sr
                y = 0.5 * np.sin(2 * np.pi * (200 + 20 * c) * t) + 0.01 * rng.standard_normal(t.size)
                yield y.astype("float32"), sr, f"Demande  numéro {i} du motif {c}", c

    return names, rows()


def main(cfg):
    log = get_logger("ingestion")
    names, rows = {"huggingface": from_huggingface, "synthetic": synthetic}[cfg["source"]["type"]](cfg)
    records = []
    for i, (y, sr, text, intent) in enumerate(rows):
        uid = f"{cfg['source']['lang']}_{i:04d}"
        sf.write(path(cfg, "raw", "audio", f"{uid}.wav"), y, sr, subtype="PCM_16")
        records.append({"id": uid, "audio_file": f"audio/{uid}.wav", "text_raw": text,
                        "intent_id": intent, "intent_name": names[intent],
                        "sr_orig": sr, "dur_raw": len(y) / sr, "source": cfg["source"]["type"]})
    pd.DataFrame(records).to_csv(path(cfg, "raw", "metadata.csv"), index=False)
    write_json(dict(enumerate(names)), path(cfg, "raw", "label_map.json"))
    log.info("%d exemples ingérés", len(records))


if __name__ == "__main__":
    main(cli())

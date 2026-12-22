"""Prétraitement audio : data/raw -> data/interim."""
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from src.utils.common import cli, get_logger, path


def preprocess_audio(y, sr, target_sr, top_db, peak):
    if y.ndim > 1:                                   # stéréo -> mono
        y = y.mean(axis=1)
    if sr != target_sr:                              # 8 kHz -> 16 kHz
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    y, _ = librosa.effects.trim(y, top_db=top_db)    # silences début/fin
    m = np.max(np.abs(y)) if y.size else 0.0
    if m > 0:                                        # normalisation
        y = y / m * peak
    return y.astype("float32")


def main(cfg):
    log = get_logger("preprocess_audio")
    a = cfg["audio"]
    df = pd.read_csv(path(cfg, "raw", "metadata.csv"))
    records = []
    for r in df.itertuples():
        y, sr = sf.read(path(cfg, "raw", r.audio_file), dtype="float32")
        y = preprocess_audio(y, sr, a["target_sr"], a["top_db"], a["peak"])
        sf.write(path(cfg, "interim", "audio", f"{r.id}.wav"), y, a["target_sr"], subtype="PCM_16")
        records.append({"id": r.id, "dur_trim": len(y) / a["target_sr"]})
    out = pd.DataFrame(records)
    out.to_csv(path(cfg, "interim", "audio.csv"), index=False)
    log.info("%d audios, durée moyenne %.2f s", len(out), out.dur_trim.mean())


if __name__ == "__main__":
    main(cli())
"""data/processed -> data/features : un vecteur audio et un vecteur texte par appel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

from src.data.augment import augment_audio, augment_text
from src.utils.common import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/model.yaml")
    p.add_argument("--limit", type=int, default=0, help="essai rapide sur N appels par ensemble")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    params = load_config("configs/params.yaml")
    processed = Path(params["paths"]["processed"])
    out = processed.parent / ("features_test" if args.limit else "features")
    out.mkdir(parents=True, exist_ok=True)

    names = cfg["model"]["encoders"]
    extractor = AutoFeatureExtractor.from_pretrained(names["audio"])
    audio_model = AutoModel.from_pretrained(names["audio"]).eval()
    tokenizer = AutoTokenizer.from_pretrained(names["text"])
    text_model = AutoModel.from_pretrained(names["text"]).eval()

    rng = np.random.default_rng(params["seed"])
    meta = pd.read_csv(processed / "metadata.csv")
    for split, part in meta.groupby("split"):
        if args.limit:
            part = part.head(args.limit)
        n_variants = cfg["augment"]["variants"] if split == "train" else 0
        audio, text, ys, ids, variants = [], [], [], [], []
        for n, r in enumerate(part.itertuples(), 1):
            y, sr = sf.read(processed / r.file, dtype="float32")
            for v in range(n_variants + 1):                 # 0 = original
                wav = augment_audio(y, sr, rng) if v else y
                wav = wav[: int(params["audio"]["max_sec_cap"] * sr)]
                sentence = augment_text(r.text, rng) if v else r.text
                with torch.no_grad():
                    a = extractor(wav, sampling_rate=sr, return_tensors="pt")
                    audio.append(audio_model(**a).last_hidden_state.mean(dim=1)[0])
                    t = tokenizer(sentence, return_tensors="pt", truncation=True)
                    text.append(text_model(**t).last_hidden_state.mean(dim=1)[0])
                ys.append(r.intent_id)
                ids.append(r.id)
                variants.append(v)
            if n % 25 == 0 or n == len(part):
                print(f"{split} : {n}/{len(part)}", flush=True)
        torch.save({"audio": torch.stack(audio), "text": torch.stack(text),
                    "y": torch.tensor(ys), "id": ids, "variant": torch.tensor(variants)},
                   out / f"{split}.pt")


if __name__ == "__main__":
    main()
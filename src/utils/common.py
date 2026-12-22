import argparse
import json
import logging
import re
from pathlib import Path

import yaml


def load_config(file="configs/params.yaml"):
    """Lit la configuration ; `base` permet de compléter un autre fichier."""
    cfg = yaml.safe_load(Path(file).read_text(encoding="utf-8"))
    if "base" not in cfg:
        return cfg
    base = load_config(Path(file).parent / cfg.pop("base"))
    for key, value in cfg.items():
        if isinstance(value, dict):
            base[key].update(value)
        else:
            base[key] = value
    return base


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/params.yaml")
    return load_config(p.parse_args().config)


def get_logger(stage):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
    return logging.getLogger(stage)


def path(cfg, key, *parts):
    p = Path(cfg["paths"][key], *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj, file):
    Path(file).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def text_key(text):
    """Ignore la casse, la ponctuation et les espaces pour comparer deux phrases."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())
"""Génère reports/stats.md à partir des données préparées."""
import pandas as pd

from src.utils.common import cli, get_logger, path


def main(cfg):
    log = get_logger("report")
    df = pd.read_csv(path(cfg, "processed", "metadata.csv"))
    sections = {
        "Volume": f"{len(df)} exemples, {df.intent_id.nunique()} motifs",
        "Audios tronqués": f"{int(df.truncated.sum())} ({df.truncated.mean():.1%})",
        "Durée et nombre de mots": df[["dur", "n_words"]].describe().round(2).to_string(),
        "Motifs par ensemble": pd.crosstab(df.intent_name, df.split).to_string(),
    }
    text = "# Statistiques du pipeline\n"
    for title, content in sections.items():
        text += f"\n## {title}\n\n```\n{content}\n```\n"
    path(cfg, "reports", "stats.md").write_text(text, encoding="utf-8")
    log.info("rapport créé")


if __name__ == "__main__":
    main(cli())
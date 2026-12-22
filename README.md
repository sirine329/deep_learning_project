# Analyse d'appels du service client (audio + texte)

## Installation
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Récupérer les données
Demander l'accès au dossier dvc_storage, puis :

    dvc remote modify --local storage url "CHEMIN_DU_DOSSIER"
    dvc pull

## Exécuter
    dvc repro
    python -m pytest -q
    python -m src.validation.demo_fail
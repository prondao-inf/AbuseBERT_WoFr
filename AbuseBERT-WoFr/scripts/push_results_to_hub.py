#!/usr/bin/env python3
"""CLI — Publie TOUS les résultats (baselines + AbuseBERT-WoFr) sur HuggingFace Hub
sous forme d'un dépôt de type "dataset" (privé par défaut).

Contenu publié :
    - Matrices de confusion, rapports de classification (JSON + TXT) par modèle
    - Prédictions brutes (y_true.npy / y_pred.npy) par modèle, pour traçabilité totale
    - Le split de test fixe (train/test CSV) utilisé pour tous les modèles
    - Le tableau comparatif final (CSV + LaTeX)
    - Le rapport de vérification de cohérence des métriques

Les checkpoints intermédiaires d'entraînement (optimizer.pt, scheduler.pt,
rng_state.pth) sont exclus par défaut pour alléger le dépôt — utilisez
--include_optimizer_states pour tout inclure.

Prérequis :
    huggingface-cli login
    (ou variable d'environnement HF_TOKEN définie, avec un token de type "write")

Usage :
    python scripts/push_results_to_hub.py \
        --results_dir results \
        --hf_username <votre-compte>
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from huggingface_hub import HfApi, create_repo, upload_folder

from abusebert_wofr.utils import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_IGNORE_PATTERNS = [
    "*/checkpoint-*/optimizer.pt",
    "*/checkpoint-*/scheduler.pt",
    "*/checkpoint-*/rng_state.pth",
    "*/checkpoint-*/training_args.bin",
    "*.gitkeep",
]


def main():
    parser = argparse.ArgumentParser(description="Publication de tous les résultats sur HuggingFace Hub")
    parser.add_argument("--results_dir", type=str, default="results",
                         help="Dossier local des résultats (par défaut : results/)")
    parser.add_argument("--hf_username", type=str, required=True,
                         help="Votre nom d'utilisateur ou organisation HuggingFace")
    parser.add_argument("--repo_name", type=str, default="AbuseBERT-WoFr-results",
                         help="Nom du dépôt de résultats (par défaut : AbuseBERT-WoFr-results)")
    parser.add_argument("--public", action="store_true",
                         help="Rendre le dépôt public (privé par défaut)")
    parser.add_argument("--include_optimizer_states", action="store_true",
                         help="Inclure aussi les états d'optimiseur des checkpoints (volumineux)")
    args = parser.parse_args()

    setup_logging()

    if not os.path.isdir(args.results_dir):
        raise FileNotFoundError(
            f"Dossier de résultats introuvable : {args.results_dir}\n"
            "Lancez d'abord le pipeline complet : bash scripts/run_all.sh"
        )

    repo_id = f"{args.hf_username}/{args.repo_name}"
    is_private = not args.public

    logger.info("Création/vérification du dépôt dataset : %s (privé=%s)", repo_id, is_private)
    create_repo(repo_id, repo_type="dataset", private=is_private, exist_ok=True)

    ignore_patterns = [] if args.include_optimizer_states else DEFAULT_IGNORE_PATTERNS

    logger.info("Envoi du dossier '%s' vers %s ...", args.results_dir, repo_id)
    logger.info("Motifs exclus : %s", ignore_patterns if ignore_patterns else "aucun (tout est inclus)")

    api = HfApi()
    upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=args.results_dir,
        ignore_patterns=ignore_patterns,
        commit_message="Publication des résultats AbuseBERT-WoFr (baselines + modèle final)",
    )

    visibility = "privé" if is_private else "public"
    logger.info("Résultats publiés (%s) : https://huggingface.co/datasets/%s", visibility, repo_id)


if __name__ == "__main__":
    main()

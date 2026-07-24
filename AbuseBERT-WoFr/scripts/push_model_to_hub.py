#!/usr/bin/env python3
"""CLI — Publie le modèle AbuseBERT-WoFr sur HuggingFace Hub (dépôt de type "model").

Le dépôt est créé en **privé par défaut** — utilisez --public pour le rendre
public explicitement.

Prérequis :
    huggingface-cli login
    (ou variable d'environnement HF_TOKEN définie, avec un token de type "write")

Usage :
    python scripts/push_model_to_hub.py \
        --model_dir results/abusebert_phase2_finetune/AbuseBERT-WoFr/final_model \
        --hf_username <votre-compte>
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from huggingface_hub import HfApi, create_repo, upload_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from abusebert_wofr.utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Publication du modèle AbuseBERT-WoFr sur HuggingFace Hub")
    parser.add_argument("--model_dir", type=str, required=True,
                         help="Dossier local du modèle entraîné (tokenizer + poids)")
    parser.add_argument("--hf_username", type=str, required=True,
                         help="Votre nom d'utilisateur ou organisation HuggingFace")
    parser.add_argument("--repo_name", type=str, default="AbuseBERT-WoFr",
                         help="Nom du dépôt (par défaut : AbuseBERT-WoFr)")
    parser.add_argument("--public", action="store_true",
                         help="Rendre le dépôt public (privé par défaut)")
    parser.add_argument("--model_card", type=str, default="model_card/README.md",
                         help="Chemin vers la fiche modèle à inclure dans le dépôt")
    args = parser.parse_args()

    setup_logging()

    repo_id = f"{args.hf_username}/{args.repo_name}"
    is_private = not args.public

    logger.info("Création/vérification du dépôt : %s (privé=%s)", repo_id, is_private)
    create_repo(repo_id, repo_type="model", private=is_private, exist_ok=True)

    logger.info("Chargement du modèle local : %s", args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    logger.info("Envoi des poids et du tokenizer vers %s ...", repo_id)
    model.push_to_hub(repo_id, private=is_private)
    tokenizer.push_to_hub(repo_id, private=is_private)

    if os.path.exists(args.model_card):
        upload_file(
            path_or_fileobj=args.model_card,
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
        )
        logger.info("Fiche modèle publiée depuis : %s", args.model_card)
    else:
        logger.warning("Fiche modèle introuvable (%s) — non publiée.", args.model_card)

    api = HfApi()
    visibility = "privé" if is_private else "public"
    logger.info("Modèle publié (%s) : https://huggingface.co/%s", visibility, repo_id)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CLI — Publie EN UNE SEULE COMMANDE le modèle AbuseBERT-WoFr et tous les
résultats sur HuggingFace Hub, en mode privé par défaut.

Équivalent à exécuter successivement :
    python scripts/push_model_to_hub.py   --model_dir ... --hf_username ...
    python scripts/push_results_to_hub.py --results_dir ... --hf_username ...

Prérequis :
    huggingface-cli login
    (ou variable d'environnement HF_TOKEN définie, avec un token de type "write")

Usage :
    python scripts/push_all_to_hub.py --hf_username <votre-compte> --config config/config.yaml
"""

import argparse
import logging
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from abusebert_wofr.utils import load_config, setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Publication complète (modèle + résultats) sur HuggingFace Hub")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Chemin vers config.yaml")
    parser.add_argument("--hf_username", type=str, required=True,
                         help="Votre nom d'utilisateur ou organisation HuggingFace")
    parser.add_argument("--model_repo_name", type=str, default="AbuseBERT-WoFr")
    parser.add_argument("--results_repo_name", type=str, default="AbuseBERT-WoFr-results")
    parser.add_argument("--public", action="store_true",
                         help="Rendre les DEUX dépôts publics (privés par défaut)")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    model_dir = os.path.join(cfg["paths"]["phase2_dir"], cfg["abusebert"]["model_name"], "final_model")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"Modèle final introuvable : {model_dir}\n"
            "Lancez d'abord : python scripts/run_phase2_finetune.py --config " + args.config
        )

    scripts_dir = os.path.dirname(__file__)

    logger.info("=" * 70)
    logger.info("1/2 — Publication du modèle AbuseBERT-WoFr")
    logger.info("=" * 70)
    cmd_model = [
        sys.executable, os.path.join(scripts_dir, "push_model_to_hub.py"),
        "--model_dir", model_dir,
        "--hf_username", args.hf_username,
        "--repo_name", args.model_repo_name,
    ]
    if args.public:
        cmd_model.append("--public")
    subprocess.run(cmd_model, check=True)

    logger.info("=" * 70)
    logger.info("2/2 — Publication de tous les résultats")
    logger.info("=" * 70)
    cmd_results = [
        sys.executable, os.path.join(scripts_dir, "push_results_to_hub.py"),
        "--results_dir", cfg["paths"]["output_dir"],
        "--hf_username", args.hf_username,
        "--repo_name", args.results_repo_name,
    ]
    if args.public:
        cmd_results.append("--public")
    subprocess.run(cmd_results, check=True)

    visibility = "publics" if args.public else "privés"
    logger.info("\nTerminé. Dépôts %s créés :", visibility)
    logger.info("  Modèle    : https://huggingface.co/%s/%s", args.hf_username, args.model_repo_name)
    logger.info("  Résultats : https://huggingface.co/datasets/%s/%s", args.hf_username, args.results_repo_name)


if __name__ == "__main__":
    main()

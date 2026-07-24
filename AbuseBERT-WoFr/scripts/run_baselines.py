#!/usr/bin/env python3
"""CLI — Entraîne et évalue tous les modèles de référence (baselines).

Utilise exactement le même split de test fixe et le même protocole
d'entraînement que AbuseBERT-WoFr (Phase 2), pour une comparaison rigoureuse.

Usage :
    python scripts/run_baselines.py --config config/config.yaml
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from abusebert_wofr.data import get_or_create_fixed_split, load_labeled_data
from abusebert_wofr.train_classifier import train_and_evaluate
from abusebert_wofr.utils import load_config, set_all_seeds, setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Entraînement des modèles de référence (baselines)")
    parser.add_argument("--config", type=str, required=True, help="Chemin vers config.yaml")
    parser.add_argument(
        "--only", type=str, default=None,
        help="Nom d'un seul modèle à entraîner (clé de baseline_models dans config.yaml). "
             "Si omis, tous les baselines sont entraînés."
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    set_all_seeds(cfg["seed"])

    df = load_labeled_data(
        csv_path=cfg["data"]["labeled_csv"],
        text_col=cfg["data"]["text_col"],
        label_col=cfg["data"]["label_col"],
    )
    train_df, test_df = get_or_create_fixed_split(
        df,
        splits_dir=cfg["paths"]["splits_dir"],
        test_size=cfg["data"]["test_size"],
        seed=cfg["seed"],
    )

    baseline_models = cfg["baseline_models"]
    if args.only:
        if args.only not in baseline_models:
            raise ValueError(f"'{args.only}' n'existe pas dans baseline_models de config.yaml")
        baseline_models = {args.only: baseline_models[args.only]}

    all_results = []
    for run_name, hf_checkpoint in baseline_models.items():
        result_row, cm, y_true, y_pred = train_and_evaluate(
            model_name_or_path=hf_checkpoint,
            run_name=run_name,
            train_df=train_df,
            test_df=test_df,
            output_dir=cfg["paths"]["baselines_dir"],
            max_length=cfg["training"]["max_length"],
            batch_size=cfg["training"]["batch_size"],
            learning_rate=cfg["training"]["learning_rate"],
            num_epochs=cfg["training"]["num_epochs_classification"],
            warmup_ratio=cfg["training"]["warmup_ratio"],
            weight_decay=cfg["training"]["weight_decay"],
            early_stopping_patience=cfg["training"]["early_stopping_patience"],
            seed=cfg["seed"],
        )
        all_results.append(result_row)

    summary_path = os.path.join(cfg["paths"]["baselines_dir"], "baselines_summary.json")
    os.makedirs(cfg["paths"]["baselines_dir"], exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    logger.info("Tous les baselines sont entraînés. Résumé sauvegardé : %s", summary_path)
    logger.info(
        "Lancez maintenant : python scripts/generate_results_table.py --config %s", args.config
    )


if __name__ == "__main__":
    main()

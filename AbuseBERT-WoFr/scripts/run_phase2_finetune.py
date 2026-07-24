#!/usr/bin/env python3
"""CLI — Lance la Phase 2 (fine-tuning supervisé) d'AbuseBERT-WoFr.

Repart du checkpoint produit par la Phase 1 (MLM) et l'affine sur le
corpus annoté AWOFRO, en utilisant le split de test fixe partagé avec
tous les modèles de référence.

Usage :
    python scripts/run_phase2_finetune.py --config config/config.yaml
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from abusebert_wofr.data import get_or_create_fixed_split, load_labeled_data
from abusebert_wofr.train_classifier import train_and_evaluate
from abusebert_wofr.utils import load_config, set_all_seeds, setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Phase 2 — Fine-tuning supervisé d'AbuseBERT-WoFr")
    parser.add_argument("--config", type=str, required=True, help="Chemin vers config.yaml")
    parser.add_argument(
        "--phase1_checkpoint", type=str, default=None,
        help="Chemin du checkpoint Phase 1. Par défaut : results/abusebert_phase1_mlm/final_checkpoint"
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    set_all_seeds(cfg["seed"])

    phase1_checkpoint = args.phase1_checkpoint or os.path.join(
        cfg["paths"]["phase1_dir"], "final_checkpoint"
    )
    if not os.path.isdir(phase1_checkpoint):
        raise FileNotFoundError(
            f"Checkpoint Phase 1 introuvable : {phase1_checkpoint}\n"
            "Lancez d'abord : python scripts/run_phase1_mlm.py --config " + args.config
        )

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

    result_row, cm, y_true, y_pred = train_and_evaluate(
        model_name_or_path=phase1_checkpoint,
        run_name=cfg["abusebert"]["model_name"],
        train_df=train_df,
        test_df=test_df,
        output_dir=cfg["paths"]["phase2_dir"],
        max_length=cfg["training"]["max_length"],
        batch_size=cfg["training"]["batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        num_epochs=cfg["training"]["num_epochs_classification"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        early_stopping_patience=cfg["training"]["early_stopping_patience"],
        seed=cfg["seed"],
    )

    logger.info("Résultat AbuseBERT-WoFr : %s", result_row)
    logger.info(
        "Phase 2 terminée. Lancez maintenant : python scripts/run_baselines.py --config %s",
        args.config,
    )


if __name__ == "__main__":
    main()

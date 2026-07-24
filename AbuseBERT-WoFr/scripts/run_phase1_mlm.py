#!/usr/bin/env python3
"""CLI — Lance la Phase 1 (pré-entraînement MLM non supervisé) d'AbuseBERT-WoFr.

Usage :
    python scripts/run_phase1_mlm.py --config config/config.yaml
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from abusebert_wofr.data import load_unlabeled_data
from abusebert_wofr.mlm_pretraining import run_mlm_pretraining
from abusebert_wofr.utils import load_config, set_all_seeds, setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Phase 1 — Pré-entraînement MLM d'AbuseBERT-WoFr")
    parser.add_argument("--config", type=str, required=True, help="Chemin vers config.yaml")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    set_all_seeds(cfg["seed"])

    unlabeled_df = load_unlabeled_data(
        csv_path=cfg["data"]["unlabeled_csv"],
        text_col=cfg["data"]["unlabeled_text_col"],
    )

    checkpoint_dir = run_mlm_pretraining(
        base_model=cfg["abusebert"]["base_model"],
        unlabeled_df=unlabeled_df,
        output_dir=cfg["paths"]["phase1_dir"],
        max_length=cfg["training"]["max_length"],
        batch_size=cfg["training"]["batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        num_epochs=cfg["mlm"]["num_epochs_mlm"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        mlm_probability=cfg["mlm"]["mlm_probability"],
        seed=cfg["seed"],
    )

    logger.info("Phase 1 terminée. Checkpoint disponible ici : %s", checkpoint_dir)
    logger.info("Vous pouvez maintenant lancer : python scripts/run_phase2_finetune.py --config %s", args.config)


if __name__ == "__main__":
    main()

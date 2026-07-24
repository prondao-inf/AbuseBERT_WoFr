#!/usr/bin/env python3
"""CLI — Agrège les résultats de tous les modèles, génère le tableau final
(CSV + LaTeX) et vérifie automatiquement sa cohérence mathématique interne.

Usage :
    python scripts/generate_results_table.py --config config/config.yaml
"""

import argparse
import json
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from abusebert_wofr.evaluate import df_to_thesis_latex, verify_all_results
from abusebert_wofr.utils import load_config, setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Génération du tableau comparatif final")
    parser.add_argument("--config", type=str, required=True, help="Chemin vers config.yaml")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    # --- Charger les résultats des baselines ---
    baselines_summary_path = os.path.join(cfg["paths"]["baselines_dir"], "baselines_summary.json")
    if not os.path.exists(baselines_summary_path):
        raise FileNotFoundError(
            f"{baselines_summary_path} introuvable. "
            "Lancez d'abord : python scripts/run_baselines.py --config " + args.config
        )
    with open(baselines_summary_path, "r", encoding="utf-8") as f:
        baseline_results = json.load(f)

    # --- Charger le résultat d'AbuseBERT-WoFr (Phase 2) ---
    abusebert_report_path = os.path.join(
        cfg["paths"]["phase2_dir"], cfg["abusebert"]["model_name"], "classification_report.json"
    )
    if not os.path.exists(abusebert_report_path):
        raise FileNotFoundError(
            f"{abusebert_report_path} introuvable. "
            "Lancez d'abord : python scripts/run_phase2_finetune.py --config " + args.config
        )
    with open(abusebert_report_path, "r", encoding="utf-8") as f:
        abusebert_report = json.load(f)

    abusebert_row = {
        "Modèle": cfg["abusebert"]["model_name"],
        "Précision_0": round(abusebert_report["0"]["precision"], 2),
        "Précision_1": round(abusebert_report["1"]["precision"], 2),
        "Rappel_0": round(abusebert_report["0"]["recall"], 2),
        "Rappel_1": round(abusebert_report["1"]["recall"], 2),
        "F-mesure_0": round(abusebert_report["0"]["f1-score"], 2),
        "F-mesure_1": round(abusebert_report["1"]["f1-score"], 2),
        "Exactitude": round(abusebert_report["accuracy"], 2),
    }

    all_results = baseline_results + [abusebert_row]
    results_df = pd.DataFrame(all_results)
    cols_order = ["Modèle", "Précision_0", "Précision_1", "Rappel_0", "Rappel_1",
                  "F-mesure_0", "F-mesure_1", "Exactitude"]
    results_df = results_df[cols_order]

    print("\n" + results_df.to_string(index=False) + "\n")

    os.makedirs(cfg["paths"]["output_dir"], exist_ok=True)
    results_df.to_csv(cfg["paths"]["final_table_csv"], index=False)
    logger.info("Tableau CSV sauvegardé : %s", cfg["paths"]["final_table_csv"])

    latex_code = df_to_thesis_latex(results_df, highlight_model=cfg["abusebert"]["model_name"])
    with open(cfg["paths"]["final_table_tex"], "w", encoding="utf-8") as f:
        f.write(latex_code)
    logger.info("Code LaTeX sauvegardé : %s", cfg["paths"]["final_table_tex"])
    print(latex_code)

    # --- Vérification automatique de cohérence ---
    test_csv = os.path.join(cfg["paths"]["splits_dir"], "test_fixed_split.csv")
    test_df = pd.read_csv(test_csv)
    n_abusif = int(test_df["label"].sum())
    n_non_abusif = len(test_df) - n_abusif

    logger.info("Support du test fixe : %d abusifs / %d non-abusifs", n_abusif, n_non_abusif)
    consistency_df = verify_all_results(results_df, n_abusif, n_non_abusif)
    print("\nVérification de cohérence (écarts par rapport aux valeurs théoriques) :")
    print(consistency_df.to_string(index=False))

    consistency_path = os.path.join(cfg["paths"]["output_dir"], "consistency_check.csv")
    consistency_df.to_csv(consistency_path, index=False)
    logger.info("Rapport de cohérence sauvegardé : %s", consistency_path)


if __name__ == "__main__":
    main()

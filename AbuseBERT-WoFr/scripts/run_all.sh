#!/usr/bin/env bash
# Exécute le pipeline complet d'AbuseBERT-WoFr dans l'ordre :
#   1. Phase 1 - Pré-entraînement MLM non supervisé
#   2. Phase 2 - Fine-tuning supervisé d'AbuseBERT-WoFr
#   3. Entraînement des modèles de référence (baselines)
#   4. Génération du tableau comparatif final + vérification de cohérence
#
# Usage : bash scripts/run_all.sh [chemin_vers_config.yaml]

set -euo pipefail

CONFIG="${1:-config/config.yaml}"

echo "=============================================="
echo " AbuseBERT-WoFr — Pipeline complet"
echo " Configuration : $CONFIG"
echo "=============================================="

echo -e "\n[1/4] Phase 1 — Pré-entraînement MLM..."
python scripts/run_phase1_mlm.py --config "$CONFIG"

echo -e "\n[2/4] Phase 2 — Fine-tuning supervisé d'AbuseBERT-WoFr..."
python scripts/run_phase2_finetune.py --config "$CONFIG"

echo -e "\n[3/4] Entraînement des modèles de référence (baselines)..."
python scripts/run_baselines.py --config "$CONFIG"

echo -e "\n[4/4] Génération du tableau comparatif final..."
python scripts/generate_results_table.py --config "$CONFIG"

echo -e "\nPipeline terminé. Résultats disponibles dans le dossier 'results/'."

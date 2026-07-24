"""
Évaluation, sauvegarde des artefacts bruts, export LaTeX et vérification
automatique de la cohérence mathématique des métriques publiées.

Le vérificateur de cohérence (`verify_consistency`) contrôle que, pour
chaque modèle :
    1. F = 2*P*R / (P+R) est respecté pour chaque classe ;
    2. l'exactitude globale déduite des rappels et du support du test
       correspond à l'exactitude rapportée.

Un écart significatif signale une incohérence entre les métriques publiées,
qui peut provenir d'arrondis trop grossiers, d'une confusion entre plusieurs
runs/splits, ou d'une erreur de recopie dans un tableau final.
"""

import json
import logging
import os

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger(__name__)

CONSISTENCY_TOLERANCE = 0.02  # écart maximal toléré avant avertissement


def save_evaluation_artifacts(run_name: str, y_true, y_pred, output_dir: str):
    """
    Calcule le rapport de classification et la matrice de confusion,
    sauvegarde tous les artefacts bruts sur disque pour une traçabilité
    complète, et retourne une ligne de résultats prête pour le tableau final.
    """
    os.makedirs(output_dir, exist_ok=True)

    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0, digits=4)
    report_txt = classification_report(y_true, y_pred, zero_division=0, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    logger.info("\n%s", report_txt)
    logger.info("Matrice de confusion (lignes=réel, colonnes=prédit) :\n%s", cm)

    np.save(os.path.join(output_dir, "y_true.npy"), y_true)
    np.save(os.path.join(output_dir, "y_pred.npy"), y_pred)

    pd.DataFrame(
        cm, index=["Réel_0", "Réel_1"], columns=["Prédit_0", "Prédit_1"]
    ).to_csv(os.path.join(output_dir, "confusion_matrix.csv"))

    with open(os.path.join(output_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_txt)

    result_row = {
        "Modèle": run_name,
        "Précision_0": round(report_dict["0"]["precision"], 2),
        "Précision_1": round(report_dict["1"]["precision"], 2),
        "Rappel_0": round(report_dict["0"]["recall"], 2),
        "Rappel_1": round(report_dict["1"]["recall"], 2),
        "F-mesure_0": round(report_dict["0"]["f1-score"], 2),
        "F-mesure_1": round(report_dict["1"]["f1-score"], 2),
        "Exactitude": round(report_dict["accuracy"], 2),
    }
    return result_row, cm


def df_to_thesis_latex(df: pd.DataFrame, highlight_model: str = "AbuseBERT-WoFr") -> str:
    """Génère le code LaTeX du tableau comparatif, prêt à coller dans la thèse."""
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Résultats comparatifs sur l'ensemble de test}",
        r"\label{tab:results}",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Modèle}} & \multicolumn{2}{c}{\textbf{Précision}} & "
        r"\multicolumn{2}{c}{\textbf{Rappel}} & \multicolumn{2}{c}{\textbf{F-mesure}} & \textbf{Exactitude} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-8}",
        r"& 0 & 1 & 0 & 1 & 0 & 1 & Globale \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        name = r["Modèle"]
        name_fmt = rf"\textbf{{{name}}}" if name == highlight_model else name
        vals = [r["Précision_0"], r["Précision_1"], r["Rappel_0"], r["Rappel_1"],
                r["F-mesure_0"], r["F-mesure_1"], r["Exactitude"]]
        vals_fmt = [f"\\textbf{{{v:.2f}}}" if name == highlight_model else f"{v:.2f}" for v in vals]
        lines.append(f"{name_fmt} & " + " & ".join(vals_fmt) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def verify_consistency(result_row: dict, n_abusif: int, n_non_abusif: int) -> dict:
    """
    Vérifie la cohérence mathématique interne d'une ligne de résultats.

    Retourne un dictionnaire des écarts observés ; log un avertissement si
    un écart dépasse CONSISTENCY_TOLERANCE.
    """
    P0, P1 = result_row["Précision_0"], result_row["Précision_1"]
    R0, R1 = result_row["Rappel_0"], result_row["Rappel_1"]
    F0, F1 = result_row["F-mesure_0"], result_row["F-mesure_1"]
    Acc = result_row["Exactitude"]

    F0_calc = 2 * P0 * R0 / (P0 + R0) if (P0 + R0) > 0 else 0.0
    F1_calc = 2 * P1 * R1 / (P1 + R1) if (P1 + R1) > 0 else 0.0

    vp = R1 * n_abusif
    vn = R0 * n_non_abusif
    acc_calc = (vp + vn) / (n_abusif + n_non_abusif)

    ecarts = {
        "ecart_F0": abs(F0 - F0_calc),
        "ecart_F1": abs(F1 - F1_calc),
        "ecart_accuracy": abs(Acc - acc_calc),
    }

    for key, val in ecarts.items():
        if val > CONSISTENCY_TOLERANCE:
            logger.warning(
                "[%s] Incohérence détectée (%s = %.3f > tolérance %.2f) — "
                "vérifiez la source de cette métrique.",
                result_row["Modèle"], key, val, CONSISTENCY_TOLERANCE
            )

    return ecarts


def verify_all_results(results_df: pd.DataFrame, n_abusif: int, n_non_abusif: int) -> pd.DataFrame:
    """Applique `verify_consistency` à toutes les lignes et retourne un tableau récapitulatif."""
    rows = []
    for _, row in results_df.iterrows():
        ecarts = verify_consistency(row.to_dict(), n_abusif, n_non_abusif)
        rows.append({"Modèle": row["Modèle"], **ecarts})
    return pd.DataFrame(rows)

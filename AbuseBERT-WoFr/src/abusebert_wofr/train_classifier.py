"""
Fine-tuning supervisé pour la classification binaire (abusif / non-abusif).

Cette fonction est **strictement identique** pour AbuseBERT-WoFr (Phase 2,
partant du checkpoint issu de la Phase 1 MLM) et pour tous les modèles de
référence (baselines, partant directement d'un checkpoint HuggingFace public).
Cette symétrie garantit une comparaison équitable et reproductible.
"""

import logging
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from .data import build_classification_datasets, get_data_collator

logger = logging.getLogger(__name__)


def compute_metrics_fn(eval_pred):
    """Métriques calculées à chaque époque pour le suivi de l'entraînement (early stopping)."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    report = classification_report(labels, preds, output_dict=True, zero_division=0)
    return {
        "accuracy": acc,
        "precision_0": report["0"]["precision"],
        "recall_0": report["0"]["recall"],
        "f1_0": report["0"]["f1-score"],
        "precision_1": report["1"]["precision"],
        "recall_1": report["1"]["recall"],
        "f1_1": report["1"]["f1-score"],
    }


def train_and_evaluate(
    model_name_or_path: str,
    run_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str,
    max_length: int = 128,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    num_epochs: int = 10,
    warmup_ratio: float = 0.10,
    weight_decay: float = 0.01,
    early_stopping_patience: int = 3,
    seed: int = 42,
    num_labels: int = 2,
):
    """
    Entraîne un modèle de classification et l'évalue sur le split de test fixe.

    Retourne :
        result_row (dict)  : ligne de résultats prête pour le tableau comparatif
        cm (np.ndarray)     : matrice de confusion 2x2
        y_true, y_pred      : labels réels et prédits (pour traçabilité complète)
    """
    logger.info("=" * 70)
    logger.info("Entraînement : %s (%s)", run_name, model_name_or_path)
    logger.info("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path, num_labels=num_labels
    )

    train_ds, test_ds = build_classification_datasets(tokenizer, train_df, test_df, max_length)
    data_collator = get_data_collator(tokenizer)

    run_output_dir = os.path.join(output_dir, run_name.replace("/", "_"))
    os.makedirs(run_output_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir=run_output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_1",
        greater_is_better=True,
        logging_steps=50,
        seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    trainer.train()

    # --- Sauvegarde du modèle final (nécessaire pour push_to_hub.py) ---
    final_model_dir = os.path.join(run_output_dir, "final_model")
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)

    # --- Évaluation finale sur le split de test fixe ---
    preds_output = trainer.predict(test_ds)
    y_pred = np.argmax(preds_output.predictions, axis=-1)
    y_true = np.array(test_ds["labels"])

    from .evaluate import save_evaluation_artifacts  # import local pour éviter les cycles

    result_row, cm = save_evaluation_artifacts(
        run_name=run_name, y_true=y_true, y_pred=y_pred, output_dir=run_output_dir
    )

    del model, trainer
    torch.cuda.empty_cache()

    return result_row, cm, y_true, y_pred

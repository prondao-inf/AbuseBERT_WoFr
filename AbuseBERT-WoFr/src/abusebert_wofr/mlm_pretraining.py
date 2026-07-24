"""
Phase 1 d'AbuseBERT-WoFr : pré-entraînement contextuel non supervisé (MLM).

Le modèle de base (par défaut : bert-base-uncased) est fine-tuné sur la tâche
de modélisation de langage masqué (Masked Language Modeling) à partir d'un
large corpus de tweets wolof-français non annotés, afin d'acquérir les
spécificités lexicales et syntaxiques du code-mixte avant la phase supervisée.
"""

import logging
import os

from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


def run_mlm_pretraining(
    base_model: str,
    unlabeled_df,
    output_dir: str,
    max_length: int = 128,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    num_epochs: int = 3,
    warmup_ratio: float = 0.10,
    weight_decay: float = 0.01,
    mlm_probability: float = 0.15,
    seed: int = 42,
) -> str:
    """
    Exécute la Phase 1 (MLM) et sauvegarde le checkpoint résultant.

    Retourne le chemin du checkpoint final, à utiliser comme point de départ
    de la Phase 2 (fine-tuning supervisé).
    """
    logger.info("=== Phase 1 : pré-entraînement MLM (base = %s) ===", base_model)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForMaskedLM.from_pretrained(base_model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    mlm_dataset = Dataset.from_pandas(unlabeled_df[["text"]].reset_index(drop=True))
    mlm_dataset = mlm_dataset.map(tokenize, batched=True, remove_columns=["text"])

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability
    )

    os.makedirs(output_dir, exist_ok=True)
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=100,
        seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=mlm_dataset,
        data_collator=collator,
    )
    trainer.train()

    final_checkpoint_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.save_model(final_checkpoint_dir)
    tokenizer.save_pretrained(final_checkpoint_dir)
    logger.info("Checkpoint Phase 1 sauvegardé : %s", final_checkpoint_dir)

    return final_checkpoint_dir

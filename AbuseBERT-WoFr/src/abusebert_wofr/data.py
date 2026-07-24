"""Chargement des données, split train/test fixe et reproductible, tokenisation."""

import logging
import os

import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def load_labeled_data(csv_path: str, text_col: str, label_col: str) -> pd.DataFrame:
    """Charge le corpus annoté AWOFRO et normalise les noms de colonnes."""
    df = pd.read_csv(csv_path)
    df = df[[text_col, label_col]].dropna().reset_index(drop=True)
    df.columns = ["text", "label"]
    df["label"] = df["label"].astype(int)
    logger.info("Corpus annoté chargé : %d exemples", len(df))
    logger.info("Distribution des classes :\n%s", df["label"].value_counts())
    return df


def load_unlabeled_data(csv_path: str, text_col: str) -> pd.DataFrame:
    """Charge le corpus non annoté utilisé pour la Phase 1 (pré-entraînement MLM)."""
    df = pd.read_csv(csv_path)
    df = df[[text_col]].dropna().reset_index(drop=True)
    df.columns = ["text"]
    logger.info("Corpus non annoté chargé : %d exemples", len(df))
    return df


def get_or_create_fixed_split(
    df: pd.DataFrame,
    splits_dir: str,
    test_size: float = 0.30,
    seed: int = 42,
):
    """
    Retourne un split (train_df, test_df) **fixe et reproductible**.

    Si les fichiers de split existent déjà dans `splits_dir`, ils sont
    rechargés tels quels — condition essentielle pour garantir que tous
    les modèles (baselines + AbuseBERT-WoFr) sont évalués sur EXACTEMENT
    le même ensemble de test.
    """
    os.makedirs(splits_dir, exist_ok=True)
    train_path = os.path.join(splits_dir, "train_fixed_split.csv")
    test_path = os.path.join(splits_dir, "test_fixed_split.csv")

    if os.path.exists(train_path) and os.path.exists(test_path):
        logger.info("Split fixe déjà existant, rechargement depuis %s", splits_dir)
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        return train_df, test_df

    logger.info(
        "Aucun split existant trouvé — création d'un nouveau split fixe "
        "(stratifié, test_size=%.2f, seed=%d)", test_size, seed
    )
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    logger.info("Train : %d exemples | Test : %d exemples", len(train_df), len(test_df))
    logger.info("Distribution du test (fixe pour tous les modèles) :\n%s",
                test_df["label"].value_counts())
    return train_df, test_df


def build_classification_datasets(
    tokenizer: PreTrainedTokenizerBase,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_length: int = 128,
):
    """Tokenise et formate les données pour l'entraînement HuggingFace Trainer."""

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True))
    test_ds = Dataset.from_pandas(test_df[["text", "label"]].reset_index(drop=True))

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    train_ds = train_ds.rename_column("label", "labels")
    test_ds = test_ds.rename_column("label", "labels")

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    return train_ds, test_ds


def get_data_collator(tokenizer: PreTrainedTokenizerBase) -> DataCollatorWithPadding:
    """Retourne le collator de padding dynamique utilisé pour tous les modèles."""
    return DataCollatorWithPadding(tokenizer=tokenizer)

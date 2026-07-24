"""Utilitaires transverses : reproductibilité, logging, chargement de configuration."""

import logging
import random
import sys

import numpy as np
import torch
import yaml
from transformers import set_seed as hf_set_seed


def set_all_seeds(seed: int = 42) -> None:
    """Fixe toutes les graines aléatoires pertinentes pour une reproductibilité maximale."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def get_device() -> str:
    """Retourne 'cuda' si un GPU est disponible, sinon 'cpu' (avec avertissement)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logging.warning(
            "Aucun GPU détecté — l'entraînement sur CPU sera très lent. "
            "Vérifiez votre installation CUDA ou votre configuration Colab/cluster."
        )
    return device


def load_config(config_path: str) -> dict:
    """Charge un fichier de configuration YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure un logging homogène pour tous les scripts du pipeline."""
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

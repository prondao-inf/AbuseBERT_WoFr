"""
AbuseBERT-WoFr
==============

Détection de messages abusifs dans les tweets en code-mixte Wolof-Français.

Modules :
    - utils              : reproductibilité (graines), logging
    - data                : chargement, split fixe stratifié, tokenisation
    - mlm_pretraining      : Phase 1 (pré-entraînement MLM non supervisé)
    - train_classifier     : Phase 2 + baselines (fine-tuning supervisé générique)
    - evaluate             : métriques, matrice de confusion, export LaTeX,
                              vérification de cohérence des métriques
"""

__version__ = "1.0.0"
__model_name__ = "AbuseBERT-WoFr"

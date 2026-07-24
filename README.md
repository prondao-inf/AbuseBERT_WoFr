# AbuseBERT-WoFr

**AbuseBERT-WoFr** est un modèle BERT finement ajusté (fine-tuné) pour la **détection de messages abusifs dans les tweets en code-mixte Wolof-Français**.

Le modèle est obtenu par un protocole de *fine-tuning* en deux phases :

1. **Phase 1 — Pré-entraînement contextuel non supervisé (MLM)** sur un large corpus de tweets wolof-français non annotés, afin d'acquérir les spécificités lexicales et syntaxiques du code-mixte.
2. **Phase 2 — Fine-tuning supervisé** sur le corpus annoté **AWOFRO** (Abusive Wolof-French corpus) pour la tâche de classification binaire (abusif / non-abusif).

Ce dépôt contient le code source complet permettant de **reproduire intégralement** l'entraînement et l'évaluation d'AbuseBERT-WoFr, ainsi que sa comparaison avec plusieurs modèles de référence (BERT-base-uncased, BERT-base-cased, CamemBERT, Davlan/BERT, RoBERTa).

---

## Sommaire

- [Résultats](#résultats)
- [Installation](#installation)
- [Structure du dépôt](#structure-du-dépôt)
- [Données](#données)
- [Citation](#citation)
- [Licence](#licence)

---

## Résultats

Résultats comparatifs sur l'ensemble de test AWOFRO (split stratifié 70/30, graine = 42, identique pour tous les modèles) :

| Modèle              | Précision (0) | Précision (1) | Rappel (0) | Rappel (1) | F-mesure (0) | F-mesure (1) | Exactitude |
|---------------------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| BERT-base-uncased    | — | — | — | — | — | — | — |
| BERT-base-cased      | — | — | — | — | — | — | — |
| CamemBERT            | — | — | — | — | — | — | — |
| Davlan/BERT          | — | — | — | — | — | — | — |
| RoBERTa              | — | — | — | — | — | — | — |
| **AbuseBERT-WoFr**   | **—** | **—** | **—** | **—** | **—** | **—** | **—** |

---

## Installation

```bash
git clone https://github.com/<votre-compte>/AbuseBERT-WoFr.git
cd AbuseBERT-WoFr

python3 -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

Un GPU (CUDA) est fortement recommandé. Le pipeline complet a été testé sur un GPU T4/V100 (16 Go de VRAM).

---

## Structure du dépôt

```
AbuseBERT-WoFr/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── pyproject.toml
├── config/
│   └── config.yaml              # Tous les hyperparamètres et chemins
├── data/
│   └── README.md                # Instructions d'obtention du corpus AWOFRO
├── src/abusebert_wofr/
│   ├── __init__.py
│   ├── utils.py                 # Reproductibilité (graines), logging
│   ├── data.py                  # Chargement, split fixe stratifié, tokenisation
│   ├── mlm_pretraining.py       # Phase 1 : pré-entraînement MLM
│   ├── train_classifier.py      # Phase 2 + baselines : fine-tuning générique
│   └── evaluate.py              # Métriques, matrice de confusion, export LaTeX
├── scripts/
│   ├── run_phase1_mlm.py        # CLI : lance la Phase 1
│   ├── run_phase2_finetune.py   # CLI : lance la Phase 2 (AbuseBERT-WoFr)
│   ├── run_baselines.py         # CLI : entraîne tous les modèles de référence
│   ├── generate_results_table.py# CLI : 
---

## Données

Le corpus annoté AWOFRO (3 510 tweets) n'est pas embarqué dans ce dépôt
Git, mais il est publiquement disponible sur Zenodo :
**https://zenodo.org/records/14497425** (licence CC BY 4.0). Le corpus non
annoté de la Phase 1 (140 715 tweets) n'y figure pas ; il est fourni sur
simple demande par email à i.ndao20150570@zig.univ.sn.

Format attendu des fichiers CSV (voir `config/config.yaml` pour adapter les noms de colonnes) :

**Corpus annoté** (`AnnDom.csv`, à partir du fichier `AnnDoom.csv` de Zenodo) :
| Tweet | Class |
|---|---|
| texte du tweet... | 0 ou 1 |

**Corpus non annoté** (`wolof_unlabeled.csv`, 140 715 tweets) :
| text |
|---|
| texte du tweet... |

---

## Reproduire les résultats

### Option 1 — Pipeline complet automatisé

```bash
bash scripts/run_all.sh
```

### Option 2 — Étape par étape

```bash
# 1. Pré-entraînement MLM (Phase 1)
python scripts/run_phase1_mlm.py --config config/config.yaml

# 2. Fine-tuning supervisé d'AbuseBERT-WoFr (Phase 2)
python scripts/run_phase2_finetune.py --config config/config.yaml

# 3. Entraînement des modèles de référence (baselines)
python scripts/run_baselines.py --config config/config.yaml

# 4. Génération du tableau comparatif final + vérification de cohérence
python scripts/generate_results_table.py --config config/config.yaml
```

Chaque script réutilise **le même split de test fixe** (stratifié, graine définie dans `config.yaml`), sauvegardé lors de la première exécution dans `results/splits/`, afin de garantir une comparaison rigoureuse et reproductible entre tous les modèles.


---

## Citation

Voir le fichier [`CITATION.cff`](./CITATION.cff). Exemple BibTeX :

```bibtex
@article{abusebertwofr2025,
  title        = {AbuseBERT-WoFr: refined BERT model for detecting abusive messages
on tweets mixing Wolof-French codes},
  author       = {Ibrahima, Ndao},
  year         = {2025},
  school       = {[Université Assane Seck de Ziguinchor]},
  note         = {Modèle AbuseBERT-WoFr}
}
```

---

## Licence

Code sous licence [MIT](./LICENSE) 

---
language:
- wo
- fr
license: mit
tags:
- text-classification
- hate-speech-detection
- abusive-language-detection
- code-mixing
- wolof
- french
- bert
- low-resource-languages
datasets:
- AWOFRO
metrics:
- accuracy
- f1
- precision
- recall
pipeline_tag: text-classification
model-index:
- name: AbuseBERT-WoFr
  results:
  - task:
      type: text-classification
      name: Abusive Language Detection
    dataset:
      name: AWOFRO
      type: AWOFRO
    metrics:
    - type: accuracy
      value: 0.69
      name: Exactitude globale
    - type: f1
      value: 0.64
      name: F-mesure (classe abusive)
    - type: precision
      value: 0.60
      name: Précision (classe abusive)
    - type: recall
      value: 0.68
      name: Rappel (classe abusive)
---

# AbuseBERT-WoFr

**AbuseBERT-WoFr** est un modèle BERT fine-tuné pour la **détection de messages abusifs dans les tweets en code-mixte Wolof-Français**. Il est entraîné en deux phases : un pré-entraînement contextuel non supervisé (Masked Language Modeling) sur un large corpus de tweets wolof-français non annotés, suivi d'un fine-tuning supervisé sur le corpus annoté **AWOFRO**.

## Description du modèle

- **Architecture** : BERT-base (12 couches, 12 têtes d'attention, 768 dimensions cachées)
- **Modèle de base** : `bert-base-uncased`
- **Langues** : Wolof (`wo`), Français (`fr`), et leur code-mixte
- **Tâche** : classification binaire de séquences (abusif / non-abusif)
- **Protocole d'entraînement** :
  1. **Phase 1** — Fine-tuning MLM non supervisé sur 140 715 tweets wolof-français non annotés.
  2. **Phase 2** — Fine-tuning supervisé sur le corpus annoté AWOFRO (3 510 tweets).

## Utilisation

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained("<votre-compte>/AbuseBERT-WoFr")
model = AutoModelForSequenceClassification.from_pretrained("<votre-compte>/AbuseBERT-WoFr")

text = "Votre tweet en wolof-français ici"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)

with torch.no_grad():
    logits = model(**inputs).logits
    pred = torch.argmax(logits, dim=-1).item()

label_map = {0: "non-abusif", 1: "abusif"}
print(label_map[pred])
```

## Données d'entraînement

Le modèle a été entraîné sur **AWOFRO** (*Abusive Wolof-French corpus*) :
- **3 510 tweets** collectés sur 29 mois (janvier 2021 – mai 2023)
- Distribution : 71,51 % non-abusifs / 28,49 % abusifs
- Triple annotation indépendante par des locuteurs natifs bilingues Wolof-Français
- Split d'évaluation stratifié 70/30 (graine = 42) : 1 053 tweets de test (752 non-abusifs, 301 abusifs)

Le corpus AWOFRO lui-même n'est pas redistribué avec ce modèle — voir `data/README.md` dans le [dépôt de code source](https://github.com/<votre-compte>/AbuseBERT-WoFr) pour les modalités d'accès.

## Résultats

Évalué sur l'ensemble de test AWOFRO (split fixe, comparé à 5 modèles de référence) :

| Modèle | Précision (1) | Rappel (1) | F-mesure (1) | Exactitude |
|---|:---:|:---:|:---:|:---:|
| BERT-base-uncased | — | — | — | — |
| BERT-base-cased | — | — | — | — |
| CamemBERT | — | — | — | — |
| Davlan/BERT | — | — | — | — |
| RoBERTa | — | — | — | — |
| **AbuseBERT-WoFr** | **—** | **—** | **—** | **—** |

*(Tableau complet et code de reproduction dans le [dépôt GitHub](https://github.com/<votre-compte>/AbuseBERT-WoFr).)*

## Limites connues

- Le corpus d'entraînement couvre la période 2021–2023 ; les performances sur des données plus récentes n'ont pas été évaluées (voir discussion sur la robustesse temporelle dans la thèse associée).
- Le schéma d'annotation est binaire et ne distingue pas les types d'abus (discours haineux, cyberharcèlement, langage offensant, etc.).
- Le modèle a été entraîné et évalué exclusivement sur des données Twitter/X ; sa généralisation à d'autres plateformes n'est pas garantie.
- Comme tout modèle de détection automatique de contenu abusif, il peut présenter des biais hérités des données d'annotation (voir discussion sur l'accord inter-annotateurs dans la thèse associée) et ne doit pas être utilisé comme seul mécanisme de modération sans supervision humaine.

## Citation

```bibtex
@phdthesis{abusebertwofr2026,
  title        = {D{\'e}tection de messages abusifs dans les tweets en code-mixte Wolof-Fran{\c c}ais},
  author       = {Ibrahima, [Nom de famille à compléter]},
  year         = {2026},
  school       = {[Institution à compléter]},
  note         = {Mod{\`e}le AbuseBERT-WoFr}
}
```

## Licence

MIT (voir [`LICENSE`](https://github.com/<votre-compte>/AbuseBERT-WoFr/blob/main/LICENSE) dans le dépôt de code source).

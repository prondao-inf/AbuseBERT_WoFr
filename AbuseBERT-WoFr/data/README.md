# Données — AWOFRO

Le corpus **AWOFRO** (Abusive Wolof-French corpus) n'est pas embarqué directement
dans ce dépôt de code (pour ne pas alourdir le dépôt Git), mais il est
**publiquement disponible sur Zenodo** :

**https://zenodo.org/records/14497425**

> *AWOFRO: Annotated tweet corpus of mixed Wolof-French for detecting obnoxious
> messages* — Ibrahima Ndao, Khadim Dramé, Gorgoumack Sambe, Gayo Diallo (2024).
> DOI : [10.5281/zenodo.14497425](https://doi.org/10.5281/zenodo.14497425).
> Licence : **CC BY 4.0** (réutilisation libre avec attribution des auteurs).

## Obtenir le corpus

1. Téléchargez `AnnDoom.csv` depuis la page Zenodo ci-dessus.
2. Placez-le dans ce dossier (`data/`) et renommez-le **`awofro_labeled.csv`**
   (nom attendu par défaut dans `config/config.yaml`) :

   ```bash
   mv AnnDoom.csv data/awofro_labeled.csv
   ```

Le fichier contient les **3 510 tweets annotés** de la thèse originale. Le
`README.txt` fourni avec le jeu de données Zenodo précise que 2 des colonnes
sont directement utiles ici (`Tweet`, `Class`) ; les autres colonnes
(`Annotator`, `CountNA`, `CountA`, `Annotation1/2/3`) donnent le détail des
annotations individuelles des 3 annotateurs et ne sont pas nécessaires au
pipeline — elles sont automatiquement ignorées au chargement.

⚠️ Le corpus **non annoté** (140 715 tweets, utilisé uniquement pour la
Phase 1 — pré-entraînement MLM) n'est **pas inclus** dans ce dépôt Zenodo, qui
ne contient que la partie annotée. Il est fourni **sur simple demande par
email**, à **[votre adresse email à compléter]**. Si vous ne l'avez pas
(encore) reçu, vous pouvez toujours reproduire la Phase 2 (fine-tuning
supervisé d'AbuseBERT-WoFr) en partant directement d'un checkpoint
HuggingFace public au lieu du checkpoint de Phase 1, par exemple :

```bash
python scripts/run_phase2_finetune.py \
    --config config/config.yaml \
    --phase1_checkpoint bert-base-uncased
```

## Format attendu

### `awofro_labeled.csv` — corpus annoté (requis, Phase 2 + baselines)

| Colonne | Description |
|---|---|
| `Tweet`  | Texte brut du tweet (code-mixte wolof-français), URLs/emojis/hashtags déjà retirés |
| `Class`  | Label : `0` = non-abusif, `1` = abusif |

*(Les autres colonnes du fichier Zenodo — `Annotator`, `CountNA`, `CountA`,
`Annotation1`, `Annotation2`, `Annotation3` — sont ignorées par
`load_labeled_data`.)*

### `wolof_unlabeled.csv` — corpus non annoté (optionnel, Phase 1 uniquement)

| Colonne | Description |
|---|---|
| `text` | Texte brut du tweet (140 715 tweets, non annotés) |

Les noms de colonnes exacts restent configurables dans
[`config/config.yaml`](../config/config.yaml) si vous utilisez une autre version du corpus.

## Statistiques du corpus

- **Total** : 3 510 tweets, collectés sur 29 mois (janvier 2021 – mai 2023)
- **Distribution** : 2 510 tweets non-abusifs (71,51 %), 1 000 tweets abusifs (28,49 %)
- **Annotation** : triple annotation indépendante par locuteurs natifs bilingues Wolof-Français
- **Split d'évaluation** : stratifié 70/30, graine = 42 → 1 053 tweets de test (752 non-abusifs, 301 abusifs)

## Citation du corpus

Si vous réutilisez AWOFRO, merci de citer le jeu de données Zenodo (en plus,
le cas échéant, de la thèse ou du modèle AbuseBERT-WoFr — voir
[`../CITATION.cff`](../CITATION.cff)) :

```bibtex
@dataset{awofro2024,
  title        = {AWOFRO: Annotated tweet corpus of mixed Wolof-French for detecting obnoxious messages},
  author       = {Ndao, Ibrahima and Dramé, Khadim and Sambe, Gorgoumack and Diallo, Gayo},
  year         = {2024},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.14497425},
  url          = {https://zenodo.org/records/14497425}
}
```

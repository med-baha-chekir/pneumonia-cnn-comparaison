# Étude comparative de modèles CNN : détection de la pneumonie sur radiographies thoraciques

> **Projet éducatif, pas un dispositif médical.** Ces modèles ne doivent pas servir à diagnostiquer,
> traiter ou dépister de vrais patients.

Faculté des Sciences de Sfax · I2 · module *Apprentissage profond* · 2026–2027.

Ce dépôt contient le **code**, les **configurations**, les **tests** et les **résultats** du projet.
Les images de radiographie, les modèles entraînés et les secrets n'y sont **jamais** : la base se télécharge
depuis Kaggle (voir « Tester »).

---

## 1. Le projet en une minute

- **Tâche :** classer une radio thoracique d'enfant en **NORMAL** ou **PNEUMONIE**
  (base Kaggle *Chest X-Ray Images (Pneumonia)*, 5 856 radios).
- **Trois modèles comparés :**
  - un **CNN conçu par nous**, dans le style du cours (≈ 1,2 M paramètres) ;
  - **MobileNetV2** en transfert d'apprentissage (2,4 M) ;
  - **DenseNet121** en transfert d'apprentissage (7,2 M).
- **Objectifs fixés avant l'entraînement :** rappel ≥ 0,95, spécificité ≥ 0,70, ROC-AUC ≥ 0,95.
- **Méthode :**
  - découpage **par patient** (aucun enfant dans deux ensembles) ;
  - seuil de décision choisi sur la **validation**, puis gelé ;
  - **3 graines** (42, 43, 44) par modèle ;
  - intervalles de confiance à 95 % par bootstrap au niveau du patient.
- **Résultat principal :**
  - les trois modèles sont excellents sur des radios de la même source ;
  - sur une **nouvelle collecte**, ils gardent un très bon rappel, mais font trop de fausses alarmes ;
  - après avoir réglé le seuil sur une petite partie de cette collecte, **MobileNetV2 et DenseNet121
    atteignent les trois objectifs** ; le CNN maison reste en dessous.
- **Modèle retenu :** DenseNet121 (graine 42), seuil 0,9620. Sur des patients jamais utilisés : rappel 0,984,
  spécificité 0,786, ROC-AUC 0,965. Ce choix a été fait après avoir vu le test officiel ; c'est dit
  ouvertement dans [`docs/adr/0013-served-model.md`](docs/adr/0013-served-model.md).

![Tableau récapitulatif](docs/figures/tableau_recapitulatif.svg)

*Moyenne de 3 graines. Case rouge = objectif non atteint ; gras = meilleur modèle du bloc.*
*Hold-out = 688 radios de la même source ; test officiel = 618 radios d'une nouvelle collecte ;
target-final = 307 de ces radios, jamais utilisées pour un choix, seuil réglé sur l'autre moitié (target-dev).*

---

## 2. Par où commencer (parcours conseillé, ≈ 20 min)

| # | Fichier | Ce qu'on y trouve |
|---|---|---|
| 1 | [`docs/report/modeles_et_comparaison.md`](docs/report/modeles_et_comparaison.md) | **Le résumé en français** : données, prétraitement, les 3 modèles, résultats, avantages et inconvénients |
| 2 | [`src/models/custom_cnn.py`](src/models/custom_cnn.py) | Le CNN conçu par nous (blocs Conv + BatchNorm + ReLU, MaxPool, GAP, Dropout, sigmoïde) |
| 3 | [`src/models/transfer.py`](src/models/transfer.py) | MobileNetV2 et DenseNet121 : base ImageNet gelée, puis fine-tuning de la fin de la base |
| 4 | [`configs/`](configs/) | Tous les hyperparamètres (YAML) : `base.yaml`, `custom_cnn_v2.yaml`, `mobilenetv2.yaml`, `densenet121.yaml` |
| 5 | [`src/data/split.py`](src/data/split.py), [`src/data/dataset.py`](src/data/dataset.py) | Découpage par patient ; lecture des images (gris, 224 × 224, ÷ 255) |
| 6 | [`src/train.py`](src/train.py) | Entraînement (Adam, arrêt anticipé, ReduceLROnPlateau, choix du seuil sur la validation) |
| 7 | [`src/evaluate.py`](src/evaluate.py) | Métriques (rappel, spécificité, précision, F1, ROC-AUC, PR-AUC), seuil, bootstrap par patient |
| 8 | [`docs/results/`](docs/results/) | Les tableaux de résultats, générés par le code (jamais tapés à la main) |
| 9 | [`docs/figures/`](docs/figures/) | Architectures, courbes d'apprentissage, performances, tableau récapitulatif, matrices de confusion |
| 10 | [`docs/findings.md`](docs/findings.md) | Tous les problèmes trouvés en route (doublons, fuite de patients, raccourcis…) et ce qu'on en a fait |

---

## 3. Où trouver chaque étape demandée dans le sujet

| Étape du projet | Code | Explications et résultats |
|---|---|---|
| Chargement et prétraitement | `src/data/download.py`, `inventory.py` (doublons), `patients.py` + `split.py` (découpage par patient), `dataset.py` (lecture, gris, 224 × 224, ÷ 255), `augment.py` (augmentation, sans retournement) | `docs/data_card.md`, `docs/findings.md`, `docs/report/modeles_et_comparaison.md` §1 |
| Proposition de modèles (≥ 2) | `src/models/custom_cnn.py`, `src/models/transfer.py` ; hyperparamètres dans `configs/*.yaml` | `docs/report/modeles_et_comparaison.md` §2, `docs/adr/0008`, `docs/adr/0010` |
| Entraînement | `src/train.py` (reprise après coupure de Colab, journal MLflow local) ; lancé par `notebooks/colab_demo.ipynb` | `docs/adr/0009` (essais décidés à l'avance), `docs/figures/courbes_apprentissage.svg` |
| Description des modèles (définition, figures, étapes) | — | `docs/report/modeles_et_comparaison.md`, `docs/figures/architecture_*.svg`, `docs/figures/parametres.json` |
| Évaluation sur un ensemble de test, tableaux récapitulatifs | `src/evaluate.py`, `src/final_eval.py`, `src/g5_final.py`, `src/report/figures.py` | `docs/results/final_eval_holdout.md`, `final_eval_test.md`, `g5_final.md`, `docs/figures/tableau_recapitulatif.svg` |
| Comparaison approfondie (forces et faiblesses) | `src/compare_runs.py`, `src/gradcam.py` (Grad-CAM) | `docs/report/modeles_et_comparaison.md` §3–4, `docs/results/gradcam.md`, `docs/results/shift_diagnosis.md` |
| Présentation | — | rendue séparément ; plan et sources : `docs/report/plan_presentation.md` |

Chaque décision importante a sa fiche courte dans [`docs/adr/`](docs/adr/) (en anglais) : le contexte,
la décision et les alternatives écartées.

---

## 4. Organisation du dépôt

```
configs/        hyperparamètres et réglages (YAML) ; aucun chemin ni valeur codé en dur
src/
  data/         téléchargement, inventaire, découpage par patient, lecture des images, augmentation
  models/       CNN personnalisé, modèles transférés (MobileNetV2, DenseNet121)
  train.py      entraînement d'un modèle à partir d'une configuration
  evaluate.py   métriques, seuil, bootstrap par patient
  final_eval.py évaluation finale (hold-out, test officiel), g5_final.py (target-final)
  gradcam.py    cartes Grad-CAM (où regarde le modèle)
  report/       figures du rapport et de la présentation
tests/          217 tests automatiques (petites images générées, aucune vraie radio)
notebooks/      colab_demo.ipynb : tester le projet sur Colab
docs/
  report/       textes en français (résumé du projet, plan de la présentation)
  results/      tableaux de résultats générés par le code
  figures/      figures vectorielles (SVG)
  adr/          fiches de décision ; data_card.md (les données) ; findings.md (problèmes trouvés)
data/           vide au départ : la base Kaggle y est téléchargée ; splits.md5 = empreinte du découpage
```

---

## 5. Tester

### A. Sur un ordinateur : les tests (≈ 6 min, sans GPU et sans télécharger la base)

Il faut **Python 3.13** (la version de TensorFlow 2.21 utilisée sur Colab).

```bash
git clone https://github.com/med-baha-chekir/pneumonia-cnn-comparaison.git
cd pneumonia-cnn-comparaison
python3.13 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m src.env_check            # doit afficher : Environment matches the pins.
python -m pytest                   # ≈ 200 tests réussis ; ceux des vraies données sont ignorés (« skipped »)
```

Les tests créent de **petites images artificielles**. Ils vérifient entre autres :
- le découpage par patient (aucune fuite) ;
- l'architecture des modèles ;
- le choix du seuil, les métriques et le bootstrap ;
- un mini-entraînement de bout en bout ;
- que les figures ne contiennent aucune image de patient.

### B. Sur Google Colab : un vrai entraînement (≈ 15 min, GPU gratuit)

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/med-baha-chekir/pneumonia-cnn-comparaison/blob/main/notebooks/colab_demo.ipynb)

Le notebook [`notebooks/colab_demo.ipynb`](notebooks/colab_demo.ipynb) :
1. télécharge la base Kaggle (il faut un compte Kaggle et un jeton API, expliqués dans le notebook) ;
2. refait le découpage par patient et vérifie qu'il est **identique** au nôtre (`data/splits.md5`) ;
3. lance les tests anti-fuite sur les vraies données ;
4. entraîne un modèle au choix et affiche ses métriques de validation.

### C. Les commandes principales (pour aller plus loin)

```bash
python -m src.data.download                                   # base Kaggle -> data/raw (jeton KAGGLE_API_TOKEN)
python -m src.data.inventory                                  # inventaire, doublons (empreintes MD5)
python -m src.data.split                                      # découpage par patient -> data/splits.csv
python -m src.train --config configs/mobilenetv2.yaml         # entraînement (GPU) ; --set seed=43 pour une autre graine
python -m src.train --config configs/custom_cnn_v2.yaml --smoke   # vérification rapide sur CPU, base requise (pas un vrai résultat)
python -m src.config configs/densenet121.yaml                 # affiche la configuration complète utilisée
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db      # journal des entraînements dans le navigateur
```

---

## 6. Règles d'évaluation suivies

- **Découpage par patient :** un même enfant n'est jamais dans deux ensembles ; c'est vérifié par des tests.
- **Fuite corrigée :** 170 enfants du test officiel étaient aussi dans l'entraînement. Leurs 453 radios ont été
  retirées de l'entraînement ([`docs/data_card.md`](docs/data_card.md)).
- **Seuil :** choisi sur la validation, puis **gelé**. Le test est utilisé **une seule fois** par modèle candidat.
- **Métriques :** jamais l'accuracy seule. On rapporte le rappel, la spécificité, la précision, le F1,
  le ROC-AUC et le PR-AUC.
- **Variabilité :** moyennes sur 3 graines ; intervalles de confiance à 95 % par bootstrap au niveau du patient.
- **Essais décidés à l'avance :** pour chaque essai, la règle de décision est écrite **avant** les
  entraînements (`docs/adr/0009`, `0015`). Les essais rejetés sont gardés et expliqués.

---

## 7. Données et licence

Images : Kermany, Zhang, Goldbaum (2018), « Labeled OCT and Chest X-Ray Images for Classification »,
Mendeley Data v2, [doi:10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2), licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Elles sont distribuées sur Kaggle
(`paultimothymooney/chest-xray-pneumonia`). Aucune image n'est copiée dans ce dépôt.

---

## 8. À propos de cette version

Ce dépôt est la **version de cours** du projet. Le dépôt de travail contient aussi une partie MLOps
(versionnement des données avec DVC, serveur MLflow distant, intégration continue, scan de secrets).
Elle a été **retirée ici** pour que le code reste centré sur l'étude comparative.

Seul **MLflow** est gardé, comme **journal local** : chaque entraînement y écrit ses réglages et ses
métriques (`mlruns/`). C'est le code exact qui a produit les résultats. Les fiches `docs/adr/` et
`docs/findings.md` racontent l'histoire du projet : elles citent parfois ces outils retirés.

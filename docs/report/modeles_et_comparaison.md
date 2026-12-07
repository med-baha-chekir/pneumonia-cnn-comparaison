# Modèles et étude comparative (source des diapositives)

> Projet éducatif, pas un dispositif médical. Tous les chiffres viennent de `docs/results/`, de
> `docs/figures/parametres.json` et des runs MLflow ; les figures sont dans `docs/figures/`
> (régénérées par `python -m src.report.figures`).

## 1. Données et prétraitement

- **Source :** Kaggle « Chest X-Ray Images (Pneumonia) », 2 classes (NORMAL, PNEUMONIA).
- **Nettoyage :**
  - 32 doublons exacts retirés ;
  - 453 images de patients présents aussi dans le test officiel retirées (fuite de données, F9).
- **Découpage par patient** (aucun patient dans deux ensembles) :

  | ensemble | images |
  |---|---|
  | train | 3 351 |
  | validation | 714 |
  | hold-out | 688 |
  | test officiel | 618 |

  Le test officiel est ensuite coupé par patient en deux moitiés : **target-dev** (311 images) et **target-final** (307 images).
- **Prétraitement :**
  - image en niveaux de gris, redimensionnée en 224 × 224 ;
  - pixels divisés par 255 (valeurs entre 0 et 1) ;
  - pour les modèles pré-entraînés, passage en 3 canaux et normalisation ImageNet, **dans** le modèle.
- **Augmentation** (essayée en G3) : rotation ± 5°, zoom ± 10 %, contraste, luminosité, gamma, flou, bruit, JPEG. Pas de retournement (le cœur est à gauche).

## 2. Les trois modèles

Entraînement commun :
- optimiseur Adam (taux d'apprentissage 0,001), lots de 32 images, entropie croisée binaire ;
- arrêt anticipé (patience 6), taux d'apprentissage divisé par 2 sur plateau ;
- **3 graines** (42, 43, 44) par modèle ; tout est suivi dans MLflow.

| | CNN personnalisé | MobileNetV2 | DenseNet121 |
|---|---|---|---|
| Type | construit de zéro | transfert (ImageNet) | transfert (ImageNet) |
| Paramètres totaux | 1 207 585 | 2 422 081 | 7 168 833 |
| Entraînables, étape 1 | 1 205 665 | 164 097 (tête seule) | 131 329 (tête seule) |
| Entraînables, fine-tuning | — | 1 827 457 | 2 261 249 |
| Taille du fichier | 14,6 Mo | 24,9 Mo | 48,3 Mo |
| Temps d'entraînement (T4, graine 42) | 694 s | 205 s | 552 s |

- **CNN personnalisé** (`architecture_custom_cnn_v2.svg`) :
  - 4 blocs, chacun = 2 × [Conv 3×3 → BatchNorm → ReLU] puis MaxPool 2×2 ;
  - 32 → 64 → 128 → 256 filtres ; la taille passe de 224 à 14 ;
  - puis GlobalAveragePooling → Dropout 0,3 → Dense 128 ReLU → Dropout 0,3 → Dense 1 sigmoïde.
- **MobileNetV2** (`architecture_mobilenetv2.svg`) :
  - convolutions séparables en profondeur (un filtre 3×3 par canal, puis un 1×1 qui mélange) : environ 8 à 9 fois moins de calculs ;
  - blocs « inverted residual » (expansion → filtrage → compression, avec raccourci) ;
  - même tête que ci-dessus.
- **DenseNet121** (`architecture_densenet121.svg`) :
  - dans un bloc dense, chaque couche reçoit la concaténation de **toutes** les couches précédentes ;
  - 4 blocs (6, 12, 24, 16 couches) ;
  - même tête.
- **Transfert en deux étapes :**
  1. base gelée, seule la tête apprend (10 époques, taux 0,001) ;
  2. fine-tuning de la fin de la base (10 époques, taux 0,00001), BatchNorm toujours gelée (F22).

## 3. Résultats (moyenne de 3 graines, IC 95 % bootstrap par patient), figure `performances.svg`

| | CNN personnalisé | MobileNetV2 | DenseNet121 |
|---|---|---|---|
| Hold-out : rappel / spécificité | 0,977 / 0,993 | 0,986 / 0,974 | 0,973 / 0,993 |
| Test officiel, seuil validation : rappel / spécificité | 0,996 / **0,421** | 0,997 / 0,540 | 0,995 / 0,596 |
| Test officiel : ROC-AUC | 0,921 | **0,971** | 0,964 |
| Target-final, seuil recalibré : rappel / spécificité | 0,986 / 0,590 | 0,975 / **0,818** | 0,982 / 0,775 |
| Target-final : ROC-AUC | 0,934 | **0,975** | 0,965 |

- **Modèle retenu :** DenseNet121, graine 42, seuil recalibré 0,9620. Sur target-final : rappel 0,984, spécificité 0,786 [0,712 ; 0,857], ROC-AUC 0,965 (figure `confusion_modele_retenu.svg`). R1, R2 et R3 sont atteints.
- **Lecture :**
  - sur des images de la même source (hold-out), les trois modèles sont excellents et indiscernables ;
  - sur une nouvelle collection (test officiel), ils trouvent encore presque toutes les pneumonies, mais déclenchent beaucoup de fausses alarmes : ils sont **trop confiants**.
- **Recalibrer le seuil sur quelques images étiquetées de la nouvelle collection** corrige l'essentiel. Cela vaut pour les patients jamais utilisés (F40).
- **Ce qui n'a pas aidé** (mesuré, rapporté honnêtement) : augmentation, label smoothing, entraînement plus long (F36), CLAHE (F39).

## 4. Avantages et inconvénients

| | Avantages | Inconvénients |
|---|---|---|
| **CNN personnalisé** | Le plus petit (14,6 Mo) ; simple à expliquer ; aucune dépendance à ImageNet | Le moins bon sur de nouvelles images (ROC-AUC 0,921 ; spécificité 0,590 même recalibré, sous l'objectif) ; démarrage instable (BatchNorm, F21) ; entraînement le plus long ; regarde en partie la bordure de l'image (Grad-CAM, F33) |
| **MobileNetV2** | Le plus rapide (205 s) ; léger (24,9 Mo) ; meilleur ROC-AUC sur les nouvelles images (0,971 / 0,975) ; meilleure spécificité recalibrée (0,818) | Plus de fausses alarmes que DenseNet121 au seuil de validation (spécificité 0,540 contre 0,596, différence réelle) ; léger sur-apprentissage après la meilleure époque (F24) |
| **DenseNet121** | Le moins de fausses alarmes au seuil de validation (0,596) ; le plus stable entre graines ; Grad-CAM centré sur les poumons (F33) ; atteint R1 à R3 une fois recalibré | Le plus gros (48,3 Mo, 7,2 M paramètres) ; plus lent que MobileNetV2 ; limité par le budget d'époques (F24) |

**Conclusion :**
- Le transfert d'apprentissage généralise nettement mieux que le CNN construit de zéro.
- Entre les deux modèles pré-entraînés, la différence est faible : MobileNetV2 classe un peu mieux (ROC-AUC), DenseNet121 fait moins de fausses alarmes au seuil d'origine.
- La vraie limite n'est pas l'architecture mais le **seuil**, qui doit être adapté à chaque nouvel hôpital.

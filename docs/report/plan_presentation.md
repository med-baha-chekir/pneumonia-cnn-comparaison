# Plan de la présentation (≈ 11 min, 17 diapositives, modèle Canva « deeplearning »)

> Projet éducatif, pas un dispositif médical. Chiffres : `docs/results/`, `docs/findings.md`,
> `docs/data_card.md`, `configs/`. Figures : `docs/figures/` (vectorielles). Radios et cartes Grad-CAM
> générées en local seulement (`artifacts/`, jamais dans Git) ; aucun nom de fichier affiché.
> Design Canva : « Pneumonie CNN – Étude comparative (présentation) » ; notes de l'orateur sur chaque diapositive.
> Relecture du 2026-12-07 : contenu MLOps retiré (la présentation porte sur l'étude comparative), liens avec
> le cours (chapitres 2–4) ajoutés, tableau récapitulatif ajouté (Projet.pdf : « tableaux récapitulatifs »).

| # | Titre | Contenu | Visuel | Temps |
|---|---|---|---|---|
| 1 | CNN · Pneumonie | Étude comparative de modèles CNN ; FSS Sfax · Apprentissage profond | — | 0:20 |
| 2 | Contexte et objectifs | Classer NORMAL / PNEUMONIE, comparer 3 CNN ; objectifs fixés **avant** l'entraînement : rappel ≥ 0,95, spécificité ≥ 0,70, ROC-AUC ≥ 0,95 | illustration du modèle | 0:40 |
| 3 | Le jeu de données | 5 856 radios d'enfants (1–5 ans) · 1 583 NORMAL · 4 273 PNEUMONIE ; crédit CC BY 4.0 | 12 exemples de radios (local) | 0:40 |
| 4 | Défis et solutions | doublons → une copie + MD5 ; déséquilibre 2,89 : 1 → seuil sur la validation, jamais l'accuracy seule ; validation de 16 images → découpage **par patient** (3 351 / 714 / 688) ; **fuite** de 170 patients (82 % des pneumonies du test) → 453 images retirées, test externe 618 + tests anti-fuite ; raccourcis → niveaux de gris + contrôle Grad-CAM | — | 1:10 |
| 5 | Prétraitement | même prétraitement pour les 3 modèles : 224 × 224, gris, ÷ 255 ; normalisation ImageNet dans le modèle transféré ; augmentation testée (rotation ± 5°, zoom ± 10 %, décalage 5 %, contraste 10 %, sans retournement) → gain non significatif, pas gardée | illustration du modèle | 0:30 |
| 6 | CNN personnalisé | 4 blocs [Conv 3×3 + BN + ReLU] × 2 + MaxPool, 32 → 256 filtres, GAP, Dropout, Dense 128, Dropout (0,3), sigmoïde ; ≈ 1,2 M paramètres. Pourquoi : structure du cours, petite, une entrée grise, référence | `architecture_custom_cnn_v2` | 0:45 |
| 7 | Modèles transférés | MobileNetV2 (2,4 M, convolutions séparables) au lieu de ResNet50 (25,6 M) ; DenseNet121 (7,2 M, base de CheXNet) au lieu d'EfficientNetB0 ; fine-tuning de la **fin** de la base seulement (40 / 158 couches ; dernier bloc dense, 116 / 431) | architectures MobileNetV2 + DenseNet121 | 0:50 |
| 8 | Hyperparamètres | entropie croisée binaire + sigmoïde ; Adam 0,001 ; lot 32 ; 224 px ; jusqu'à 30 époques (CNN maison), 10 + 10 (transfert) ; arrêt anticipé patience 6 ; ReduceLROnPlateau × 0,5 ; Dropout 0,3 ; étape 1 = stratégie 3 du cours, étape 2 = stratégie 2 (0,00001, BN gelée) ; BN momentum 0,9 ; graines 42 / 43 / 44 ; seuil sur la validation (rappel ≥ 0,98) puis gelé | — | 0:45 |
| 9 | Essais et choix | rejetés : poids de classes (0,979 → 0,949), padding (0,959), BN momentum seul (0,933), augmentation + label smoothing, CLAHE ; écartés avant l'essai : ResNet50, EfficientNetB0 ; gardés : ReduceLROnPlateau + BN momentum (CNN v2, 3 graines), fine-tuning, seuil recalibré (0,581 → 0,786) ; règle écrite avant chaque essai, choix sur la validation | — | 0:50 |
| 10 | Courbes d'apprentissage | chute à 0,57 (époque 3) du CNN maison, corrigée ; transférés stables ; début du fine-tuning | `courbes_apprentissage` | 0:30 |
| 11 | Résultats | rappel ≥ 0,95 partout ; test officiel : spécificité 0,42 / 0,54 / 0,60 ; seuil recalibré : 0,59 / 0,82 / 0,78 sur target-final (117 / 190) | `performances` | 1:00 |
| 12 | Tableau récapitulatif | hold-out, test officiel, target-final recalibré × rappel, spécificité, précision, F1, ROC-AUC, PR-AUC (moyenne de 3 graines) ; cases rouges = objectif non atteint | `tableau_recapitulatif` | 0:50 |
| 13 | Ce que regardent les modèles | DenseNet121 : poumons ; CNN maison : bords de l'image ; crédit CC BY 4.0 | 3 superpositions Grad-CAM (local) | 0:40 |
| 14 | Comparaison des modèles | paramètres 1,2 / 2,4 / 7,2 M ; taille 14,6 / 24,9 / 48,3 Mo ; entraînement T4 694 / 205 / 552 s ; ROC-AUC test 0,921 / 0,971 / 0,964 ; points forts / points faibles | — | 1:00 |
| 15 | Modèle retenu | DenseNet121 (graine 42), seuil 0,9620 : rappel 0,984, spécificité 0,786, ROC-AUC 0,965 ; fausses alarmes 49 → 25, pneumonies manquées 1 → 3 ; choix fait après lecture du test (dit dans les notes) | `confusion_modele_retenu` | 0:50 |
| 16 | Conclusion | le transfert généralise mieux ; la vraie limite est le seuil ; méthode (découpage par patient, seuil sur la validation, 3 graines, IC) ; limites (une source, raccourcis du CNN maison) ; avertissement | illustration du modèle | 0:30 |
| 17 | Merci | Questions ? ; avertissement ; FSS Sfax | — | 0:10 |

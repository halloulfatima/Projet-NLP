# Annotations du corpus A

Ce dossier contient les fichiers d'entrée et le rapport d'évaluation. Les exports ZIP sont rangés dans `archives/annotations_corpus_A/`, et le notebook dans `notebooks/annotation_corpus_A/`.

## Arborescence et utilité

```text
archives/annotations_corpus_A/
  annotations_annotateur_1_phase_1.zip
  annotations_annotateur_1_phases_1_2.zip
  annotations_annotateur_2_phase_1.zip
datasets/annotations_corpus_A/
  entrees_evaluation/
    annotations_annotateur_1.csv
    annotations_annotateur_2.csv
    cle_echantillonnage_corpus_A.csv
    predictions_bert_corpus_A.csv
  rapports/
    rapport_evaluation_etape_7.md
notebooks/annotation_corpus_A/
  notebook_annotation_manuelle.ipynb
interface_web/backend/
  evaluer_annotations_corpus_A.py
  test_evaluer_annotations_corpus_A.py
  rapport_evaluation_corpus_A.json
```

- `notebooks/annotation_corpus_A/notebook_annotation_manuelle.ipynb` : guide et interface Colab pour annoter le corpus à l'aveugle, tirer les deux phases et exporter les étiquettes. Le notebook accepte les noms historiques des fichiers d'entrée.
- `archives/annotations_corpus_A/annotations_annotateur_1_phase_1.zip` : première archive fournie sous le nom `annotations_annotateur1.zip`; 65 annotations de phase 1.
- `archives/annotations_corpus_A/annotations_annotateur_1_phases_1_2.zip` : archive fournie sous le nom `annotations_annotateur1(1).zip`; export le plus récent, 135 annotations de l'annotateur 1 (65 en phase 1, 70 en phase 2) et clé complète.
- `archives/annotations_corpus_A/annotations_annotateur_2_phase_1.zip` : archive fournie sous le nom `annotations_annotateur2.zip`; 65 annotations de phase 1. La même archive est incluse dans l'export le plus récent de l'annotateur 1.
- `entrees_evaluation/annotations_annotateur_1.csv` : annotations extraites de l'export le plus récent de l'annotateur 1; entrée utilisée pour les calculs des deux phases.
- `entrees_evaluation/annotations_annotateur_2.csv` : annotations extraites de l'archive de l'annotateur 2.
- `entrees_evaluation/cle_echantillonnage_corpus_A.csv` : clé des 100 textes aléatoires de phase 1 et des 120 textes stratifiés de phase 2; relie UID, phase, affectation et classe de tirage.
- `entrees_evaluation/predictions_bert_corpus_A.csv` : prédictions BERT qui ont servi au tirage de phase 2; ses 6 561 UID et classes correspondent à l'export courant.
- `rapports/rapport_evaluation_etape_7.md` : interprétation détaillée, matrices de confusion, métriques, intervalles de confiance et limites.
- `interface_web/backend/evaluer_annotations_corpus_A.py` : calcul reproductible des métriques et génération du JSON servi par l'API.
- `interface_web/backend/test_evaluer_annotations_corpus_A.py` : tests des métriques et de la structure de l'évaluation.
- `interface_web/backend/rapport_evaluation_corpus_A.json` : rapport utilisé par l'interface via `/api/evaluation`.

Les trois ZIP ont été renommés pour indiquer l'annotateur et les phases; leurs contenus n'ont pas été modifiés. Les noms originaux reçus sont indiqués ci-dessus afin de conserver la provenance.

Le notebook garde les noms historiques `cle_echantillon.csv` et `annotateurN_rempli.csv` pour ses fichiers de travail Colab, afin de rester compatible avec les sessions déjà commencées. Il accepte aussi les noms explicites des prédictions et de la clé utilisés dans ce dépôt.

## Régénérer le rapport

Depuis la racine du dépôt, dans PowerShell :

```powershell
cd interface_web\backend
python -m evaluer_annotations_corpus_A
python -m unittest test_evaluer_annotations_corpus_A.py
```

Le calcul lit uniquement les CSV de `datasets/annotations_corpus_A/entrees_evaluation/` et vérifie UID, étiquettes et classes de stratification avant d'écrire le JSON dans le backend.

## Limites à garder en tête

Les annotations ne forment pas encore une vérité terrain consensuelle : accord sur 21 des 30 textes communs, avec 9 désaccords à arbitrer. La phase 2 compte 70 étiquettes sur 120 prévues et provient d'un seul annotateur. Le rapport sépare donc les phases et indique explicitement que ses résultats sont préliminaires.

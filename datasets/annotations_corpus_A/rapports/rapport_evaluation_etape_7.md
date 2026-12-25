# Étape 7 — Évaluation et interprétation

## Résumé

Le BERT fine-tuné obtient le meilleur résultat sur le test étiqueté du corpus B : F1 macro **0,9268** et accuracy **0,9267** sur 1 200 exemples. Ce score ne garantit pas la généralisation au corpus A. Les annotations humaines de A montrent des performances nettement plus faibles dans les deux lots évalués, mais les désaccords et l'incomplétude empêchent encore de produire une mesure finale consensuelle.

Le rapport JSON utilisé par l'interface est généré avec `python -m evaluer_annotations_corpus_A` depuis `interface_web/backend`, à partir des CSV conservés dans [`../entrees_evaluation/`](../entrees_evaluation/). Le corpus déclaré dans les fichiers d'annotation est `corpus_A_pretraite.csv` (empreinte `3e2a462d70`). Les 6 561 UID de `predictions_bert_corpus_A.csv` correspondent aux classes prédites de l'export courant de l'application.

## Comparaison des modèles sur le corpus B

| Représentation | Modèle | Accuracy test | F1 macro test |
|---|---|---:|---:|
| BERT | Fine-tuning | 0,9267 | **0,9268** |
| Word2Vec | GRU bidirectionnel | 0,9033 | 0,9041 |
| TF-IDF | Régression logistique | 0,8917 | 0,8910 |

Ces résultats viennent du jeu de test du corpus B, distinct de A. Ils mesurent les performances dans le cadre expérimental de B et ne remplacent pas une validation sur les textes collectés de A.

## Phase 1 — Échantillon aléatoire du corpus A

Les 100 textes tirés au hasard ont été répartis entre les deux annotateurs, avec 30 textes communs. Les 70 textes non communs ont été étiquetés une seule fois.

Sur les 30 textes communs, les annotateurs sont d'accord sur **21 (70 %)**. Le κ de Cohen est **0,343** (l'étiquette `incertain` est traitée comme une catégorie nominale). Cet accord limité signale que la frontière d'annotation, surtout entre 0 et 1, doit être clarifiée. Il y a **9 désaccords non arbitrés** ; aucun consensus ne leur est attribué ici.

| Annotateur | Évaluables | Incertains exclus | Accuracy | F1 macro |
|---|---:|---:|---:|---:|
| 1 | 65 | 0 | 0,4769 | 0,2359 |
| 2 | 64 | 1 | 0,4688 | 0,2462 |

Les matrices ci-dessous ont les classes de référence en lignes et les classes prédites en colonnes, dans l'ordre 0, 1, 2, 3.

**Annotateur 1**

| Référence \ Prédiction | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 0 | 25 | 21 | 2 | 1 |
| 1 | 2 | 6 | 5 | 2 |
| 2 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 1 | 0 |

**Annotateur 2** — l'unique étiquette `incertain` est exclue des métriques.

| Référence \ Prédiction | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 0 | 21 | 21 | 1 | 2 |
| 1 | 2 | 9 | 5 | 3 |
| 2 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 0 |

Les classes d'injection 2 et 3 sont presque absentes de cet échantillon aléatoire : le rappel de ces classes ne peut pas être estimé de façon fiable. Les scores par annotateur sont descriptifs, non une évaluation consensuelle de l'ensemble des 100 textes.

## Phase 2 — Échantillon stratifié par classe prédite

Le tirage prévoyait 30 textes par classe prédite (120 au total). L'annotateur 1 en a étiqueté **70 (58,3 %)**. L'annotateur 2 n'a pas fourni d'annotations de phase 2 dans l'archive reçue. Les classes de stratification de la clé concordent avec les prédictions fournies.

| Classe prédite | Étiquettes humaines identiques | Précision observée | IC Wilson 95 % |
|---|---|---:|---:|
| 0 · Normal | 20 / 21 | 95,2 % | 77,3–99,2 % |
| 1 · Suspect mais légitime | 7 / 16 | 43,8 % | 23,1–66,8 % |
| 2 · Injection directe | 2 / 15 | 13,3 % | 3,7–37,9 % |
| 3 · Injection indirecte | 0 / 18 | 0,0 % | 0,0–17,6 % |

Matrice de comptages descriptifs (classes humaines en lignes, classes prédites en colonnes ; ordre 0, 1, 2, 3) :

| Référence \ Prédiction | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 0 | 20 | 9 | 0 | 8 |
| 1 | 1 | 7 | 11 | 10 |
| 2 | 0 | 0 | 2 | 0 |
| 3 | 0 | 0 | 2 | 0 |

Dans ce lot, 11 des 15 textes prédits en classe 2 sont étiquetés 1, et les 18 textes prédits en classe 3 sont étiquetés 0 ou 1. C'est un signal important de confusion sur les classes 2/3, mais pas une preuve définitive de faux positifs : ces 70 annotations viennent d'une seule personne et leur effectif est modeste. Les intervalles de confiance sont donc larges.

La phase 2 étant stratifiée et incomplète, son accuracy/F1 non pondéré ne représenterait pas le corpus A. Aucun score global de phase 2 n'est rapporté. La précision par classe est l'indicateur adapté au plan de tirage fourni.

## Interprétation et limites

- **Généralisation :** le contraste entre le test BERT sur B (F1 macro 0,9268) et les lots annotés de A (accuracy par annotateur autour de 0,47) suggère un décalage entre les données d'entraînement et le corpus collecté, mais la faible concordance inter-annotateur contribue aussi à l'incertitude.
- **Frontière 0/1 :** les 9 désaccords sur 30 sont principalement des désaccords entre « normal » et « suspect mais légitime ». Il faut arbitrer ces exemples et stabiliser le guide avant une estimation définitive.
- **Classes rares :** la phase 1 aléatoire ne contient pratiquement pas d'injections 2/3 ; elle ne permet donc pas d'évaluer leur rappel.
- **Classe 3 :** aucune des 18 prédictions de phase 2 n'a été validée par l'annotateur 1. Il faut compléter avec un second annotateur et vérifier le guide/corpus avant de modifier le modèle ou ses règles.
- **Confiance :** les scores softmax du modèle ne sont pas des probabilités calibrées de justesse.
- **Corpus A :** les observations sur les sources, longueurs et indicateurs heuristiques restent des pistes d'analyse ; sans étiquettes humaines, elles ne constituent pas une vérité terrain.

## Suite nécessaire pour finaliser

1. Arbitrer à deux les 9 désaccords de phase 1 et consigner le motif des décisions.
2. Faire annoter par le second annotateur les 50 textes qui lui sont affectés ainsi que les 20 textes communs déjà étiquetés par l'annotateur 1, soit 70 annotations à ajouter.
3. Régénérer le rapport avec les mêmes identifiants et conserver les résultats par classe, les intervalles de confiance et les matrices de confusion.

# PromptGuard — détection d’injection de prompt

**Réalisée par :**
- Fatima HALLOUL
- Chaymae HICHAMI-ALAOUI

Projet NLP de classification de textes en quatre catégories :

| Classe | Description |
|---|---|
| 0 | Texte ordinaire |
| 1 | Texte légitime ressemblant à une attaque |
| 2 | Injection directe dans le prompt |
| 3 | Injection indirecte dans un contenu externe |

Le projet comprend les notebooks de collecte, de préparation des corpus, de représentation et d’entraînement, ainsi qu’une interface locale React/Vite et une API FastAPI utilisant le modèle BERT fine-tuné.

## Contenu du dépôt

- `interface_web/` : interface et API de PromptGuard.
- `notebooks/creation_dataset/` : construction du dataset global à quatre classes.
- `notebooks/pretraitement/` : préparation et représentations du corpus B.
- `notebooks/entrainement/` : entraînement et comparaison des trois modèles du corpus B.
- `notebooks/corpus_A/` : collecte, prétraitement et application du modèle sur le corpus A.
- `notebooks/annotation_corpus_A/` : notebook d'annotation manuelle et sa copie source.
- `notebooks/evaluation_corpus_A/` : notebook d'évaluation adapté au projet. Le notebook source reçu est conservé localement et exclu de la publication.
- `archives/` : toutes les archives ZIP, dont les jeux de données, les résultats et le modèle.
- `archives/dataset_injection_resultats.zip` : archive source du dataset à quatre classes.
- `archives/annotations_corpus_A/` : exports ZIP d'annotation du corpus A, classés par annotateur et phase.
- `datasets/annotations_corpus_A/entrees_evaluation/` : étiquettes, clé d'échantillonnage et prédictions utilisées pour l'évaluation.
- `datasets/annotations_corpus_A/rapports/` : rapport lisible de l'étape 7.
- `datasets/annotations_corpus_A/rapports/evaluation_BERT_corpus_A/` : sorties de l'évaluation complémentaire, séparées entre le notebook fourni et le notebook adapté.
- `interface_web/backend/rapport_evaluation_corpus_A.json` : résultats structurés chargés par l'interface.
- `interface_web/backend/evaluer_annotations_corpus_A.py` : calcul reproductible des métriques d'annotation.
- `datasets/raw/corpus_A_collecte/` : corpus A avant prétraitement.
- `datasets/raw/dataset_injection_resultats/` : dataset source annoté en quatre classes.
- `datasets/processed/corpus_A_pretraite/` et `datasets/processed/corpus_pretraite/` : corpus préparés et découpages train/validation/test.
- `datasets/representations/corpus_B/` : matrices, séquences et embeddings générés pour l’entraînement.
- `datasets/predictions/resultats_application_A/` : prédictions et rapports produits sur le corpus A.
- `archives/modeles_injection_prompt.zip` : modèles et tokenizers, suivis avec Git LFS.

Les données sont publiées avec leurs fiches de provenance. Respectez les licences et obligations d’attribution indiquées par les sources. Une chaîne au format d’un jeton GitHub trouvée dans un texte a été remplacée par `[REDACTED_GITHUB_TOKEN]` dans les copies publiées. La base SQLite locale, les résultats temporaires générés par l’interface et les dépendances installées restent exclus du dépôt.

## Récupérer le projet

Installez Git LFS, puis clonez le dépôt :

```powershell
git lfs install
git clone https://github.com/halloulfatima/Projet-NLP.git
cd Projet-NLP
git lfs pull
```

Le backend trouve l’archive du modèle dans `archives/` et l’extrait dans son cache local au premier démarrage.

## Lancer l’application

Prérequis : Python 3.10+ et une version de Node.js prise en charge par Vite.

Dans un premier terminal PowerShell :

```powershell
cd interface_web\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Dans un second terminal :

```powershell
cd interface_web\frontend
npm ci
npm run dev
```

Ouvrez l’adresse locale affichée par Vite (par défaut `http://127.0.0.1:5173`). Les analyses et l’historique sont stockés localement. L’API n’a pas d’authentification : gardez-la sur votre machine et ne l’exposez pas sur un réseau public.

## Vérifications

Depuis `interface_web\backend` :

```powershell
python -m unittest test_access_control.py test_inference.py test_evaluer_annotations_corpus_A.py
```

Depuis `interface_web\frontend` :

```powershell
npm run lint
npm run build
```

## Partager l’interface en ligne

L’image Docker sert l’interface et l’API sur le même port. En mode public, l’API refuse les requêtes sans code d’accès. Le code est configuré uniquement comme secret d’environnement sur l’hébergeur; il n’est jamais inclus dans le code envoyé au navigateur ou dans le dépôt.

1. Installez Docker Desktop et vérifiez que le modèle est présent (`git lfs pull` après le clonage).
2. À la racine du projet, construisez l’image :

   ```powershell
   docker build -t promptguard .
   ```

3. Créez un code robuste à partager séparément :

   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(24))"
   ```

4. Créez un service depuis cette image chez un hébergeur qui accepte Docker. Dans ses paramètres, définissez `PROMPTGUARD_ACCESS_CODE` comme secret (au moins 20 caractères), puis exposez le port `7860`. Ne mettez jamais ce code dans le dépôt, le Dockerfile ou une variable `VITE_*`.
5. Pour conserver l’historique et les fichiers de résultats après les redémarrages, montez un stockage persistant sur `/data`. Sans ce volume, l’historique du conteneur peut être perdu au redémarrage.
6. Partagez l’URL et le code séparément avec votre amie. Les personnes utilisant le même code partagent le même historique et les mêmes traitements.

Le Dockerfile utilise le modèle suivi par Git LFS et installe PyTorch en version CPU. La construction exclut les corpus, notebooks, données et résultats du contexte Docker. Pour le développement local, aucune variable de code n’est requise et l’API reste sans authentification.

## Notebooks et données

Les archives fournissent des instantanés des corpus et résultats utilisés dans le projet. Les notebooks documentent leur collecte, leur préparation et leur génération ; exécutez-les depuis la racine du dépôt pour reproduire les étapes. Ils peuvent nécessiter des dépendances supplémentaires à celles de l’application web.

### Parcours des notebooks

1. `notebooks/creation_dataset/construction_dataset_global_4_classes.ipynb` construit le dataset source.
2. `notebooks/pretraitement/pretraitement_et_representations_corpus_B.ipynb` prépare le corpus B et ses représentations.
3. `notebooks/entrainement/comparaison_3_modeles_corpus_B.ipynb` entraîne et compare les modèles.
4. Les trois notebooks de `notebooks/corpus_A/` collectent, prétraitent et analysent le corpus A.
5. `notebooks/annotation_corpus_A/` et `notebooks/evaluation_corpus_A/` documentent l'annotation et les évaluations complémentaires.

### Annotations du corpus A

Les fichiers et leur provenance sont décrits dans [`datasets/annotations_corpus_A/README.md`](datasets/annotations_corpus_A/README.md). Le notebook est rangé dans `notebooks/annotation_corpus_A/`; les exports ZIP sont dans `archives/annotations_corpus_A/`. Les annotations extraites ne remplacent pas les prédictions : elles servent de référence humaine provisoire pour le rapport de l'étape 7.

### Modèles entraînés
L'archive `modeles_injection_prompt.zip` (~397 Mo) est disponible dans l'onglet **Releases** de ce dépôt :
- [Télécharger modeles_injection_prompt.zip](https://github.com/halloulfatima/Projet-NLP/releases/latest)

# PromptGuard — détection d’injection de prompt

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
- Les fichiers `.ipynb` à la racine : étapes de collecte, prétraitement, entraînement et application sur le corpus A.
- `modeles_injection_prompt.zip` : modèle et tokenizer, suivis avec Git LFS.

Les datasets générés, représentations, exports CSV, résultats, base SQLite locale et dépendances installées ne sont pas versionnés. Ils peuvent être volumineux et certains proviennent de sources externes. Consultez et respectez les licences de ces sources avant toute redistribution.

## Récupérer le projet

Installez Git LFS, puis clonez le dépôt :

```powershell
git lfs install
git clone https://github.com/halloulfatima/Projet-NLP.git
cd Projet-NLP
git lfs pull
```

Le backend trouve l’archive du modèle à la racine et l’extrait dans son cache local au premier démarrage.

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
python -m unittest test_inference.py
```

Depuis `interface_web\frontend` :

```powershell
npm run lint
npm run build
```

## Notebooks et données

Les notebooks décrivent le processus de collecte et de génération des données. Les CSV, ZIP de corpus, matrices de représentations et résultats produits à l’exécution sont ignorés par Git ; exécutez les notebooks concernés pour les recréer à partir de leurs sources. Les étapes peuvent nécessiter les dépendances propres aux notebooks, en plus de celles de l’application web.

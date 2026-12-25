# Documentation de la collecte : corpus A

- **Date de collecte** : 2026-12-20 14:25 UTC
- **Objectif** : textes réels non étiquetés (anglais) sur lesquels appliquer le meilleur modèle de détection d'injection de prompt entraîné sur le corpus B.
- **Graine aléatoire** : 42
- **Sources actives** : ['hackernews', 'github', 'stackexchange', 'wikipedia']
- **Effectifs visés** : {'hn_flux': 1500, 'hn_cible': 1500, 'gh_flux': 500, 'gh_cible': 1500, 'se_flux': 800, 'se_cible': 1200, 'wiki': 1000}
- **Entonnoir** : {'collectés (brut)': 7049, 'après filtre de longueur': 6909, 'après filtre de langue (en)': 6757, 'après suppression des doublons': 6561}
- **Répartition finale** : {('github', 'cible'): 967, ('github', 'flux_general'): 390, ('hackernews', 'cible'): 1281, ('hackernews', 'flux_general'): 1434, ('stackexchange', 'cible:ai'): 64, ('stackexchange', 'cible:security'): 664, ('stackexchange', 'flux_general:superuser'): 428, ('stackexchange', 'flux_general:travel'): 333, ('wikipedia', 'intro_aleatoire'): 1000}
- **Requêtes non réussies (hors statut 200), par source** : aucune

## Méthode
- Hacker News : API Algolia `search_by_date` (commentaires) ; flux général en fenêtres de 6 h aléatoires sur 1 an, flux ciblé par mots-clés.
- GitHub : API de recherche d'issues ; requêtes ciblées sur la prompt injection et flux général par jours aléatoires ; comptes Bot exclus ; authentification par jeton lu dans les Secrets (jamais stocké).
- Stack Exchange : API 2.3 (`search/advanced`, `questions`) sur security, ai, superuser, travel.
- Wikipedia : API MediaWiki (`generator=random`, extraits d'introduction).
- Traitements appliqués : HTML converti en texte, masquage emails/téléphones/IPv4, filtre de langue, bornes de longueur [20, 6000], suppression des doublons exacts. Aucun pseudonyme conservé.

## Limites
- Échantillonnage ciblé par mots-clés : biaisé vers les discussions sur les attaques (à discuter dans le rapport).
- Les classes 2 et 3 sont rares dans la nature ; les indicateurs par expressions régulières ne sont pas des étiquettes.
- Pas de collecte dans la durée : un instantané daté.

## À vérifier avant de rendre le projet
- Conditions d'utilisation et licences de chaque source : Stack Exchange et Wikipedia sont sous CC BY-SA (citer la source) ; GitHub et Hacker News : contenus écrits par des tiers, ne pas redistribuer publiquement le corpus brut sans vérifier.

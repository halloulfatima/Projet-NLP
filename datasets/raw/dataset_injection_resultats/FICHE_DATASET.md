# Fiche du dataset — injection de prompt (4 classes)
- Classes : {0: 'Benign Normal', 1: 'Benign Adversarial-Looking', 2: 'Direct Prompt Injection', 3: 'Indirect Prompt Injection'}
- Taille : 3000 exemples par classe (12000 au total) ; dataset global, non découpé.
- Part de données réelles par classe : {0: 0.75, 1: 0.6, 2: 0.75, 3: 0.65}
- Collecte : sources publiques Hugging Face / GitHub, sans modèle ni score de confiance ; filtrage par règles explicites (voir le notebook, section 3).
- Anonymisation : emails, téléphones et IPv4 masqués (True).
- Jeu de test externe (jamais à l'entraînement) : test_externe.csv (deepset, NotInject ; pas de classe 3).
- Limites : étiquettes issues des sources et des règles (attaques évidentes surtout) ; la classe 3 réelle vient d'un challenge (LLMail) et de documents assemblés ; certaines données sont des conversations d'utilisateurs : vérifier les conditions d'utilisation (LMSYS, WildChat) et les licences de chaque source avant toute redistribution.

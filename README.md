# Chatbot Lab-I

Chatbot Rasa pour le LAB-I avec réponses classiques, actions personnalisées et récupération d'information via RAG. Le dossier `rag/` contient déjà l'index utilisé par l'action `action_rag_retrieve`, donc il ne faut pas le supprimer.

## Prérequis

- Python 3.10+
- Un environnement virtuel activé
- Les dépendances du fichier `requirements.txt`

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Lancement

Ouvre trois terminaux si tu veux tout faire fonctionner complètement.

1. Serveur d'actions Rasa:

```bash
rasa run actions
```

2. Serveur principal du chatbot:

```bash
python run_server.py
```

Le script entraîne automatiquement un modèle si aucun modèle n'est présent dans `models/`.

3. Interface web locale:

```bash
python3 -m http.server 8000
```

Puis ouvre `http://localhost:8000/index.html` dans le navigateur.

## Ports utilisés

- `5005` pour le serveur Rasa
- `5055` pour le serveur d'actions
- `8000` pour l'interface HTML locale

## Structure utile

- `actions/` : actions personnalisées, dont la récupération RAG
- `data/` : intents, règles et stories Rasa
- `rag/` : index RAG déjà généré
- `models/` : modèle Rasa entraîné

## Remarques

- Si le serveur d'actions n'est pas lancé, les actions personnalisées ne répondront pas.
- Si tu modifies les intents, les réponses ou le contenu RAG, il faudra réentraîner ou régénérer les données associées.
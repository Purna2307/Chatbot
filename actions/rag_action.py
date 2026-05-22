from typing import Any, Text, Dict, List
import os
import json
from pathlib import Path

from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher

try:
    import numpy as np
    HAVE_NUMPY = True
except Exception:
    HAVE_NUMPY = False

try:
    from sentence_transformers import SentenceTransformer
    HAVE_S_TRANS = True
except Exception:
    HAVE_S_TRANS = False


STOP_WORDS = {
    'le', 'la', 'les', 'de', 'du', 'des', 'un', 'une', 'et', 'a', 'au', 'aux', 'en', 'sur', 'pour',
    'que', 'qui', 'quoi', 'est', 'sont', 'tu', 'vous', 'je', 'me', 'm', 'nous', 'ce', 'cette', 'ces',
    'dans', 'par', 'avec', 'où', 'ou', 'quel', 'quelle', 'quels', 'quelles', 'd', 'l', 'y', 'il', 'elle',
}

QUERY_EXPANSIONS = {
    'dirige': {'directeur', 'direction', 'dirigeant'},
    'diriger': {'directeur', 'direction', 'dirigeant'},
    'directeur': {'direction'},
    'horaires': {'horaire', 'ouverture'},
    'heure': {'horaire', 'ouverture'},
    'ouvert': {'horaire', 'ouverture'},
    'contact': {'email', 'telephone', 'tél'},
    'adresse': {'localisation', 'site'},
    'situe': {'localisation', 'site'},
    'situer': {'localisation', 'site'},
    'projet': {'projets'},
    'publication': {'publications'},
}


def normalize_text(text: str) -> str:
    if not text:
        return ''
    return (
        text.lower()
        .replace('’', "'")
        .replace('\n', ' ')
        .replace('\t', ' ')
        .replace('-', ' ')
        .strip()
    )


def tokenize(text: str):
    import re
    normalized = normalize_text(text)
    tokens = [t for t in re.findall(r"\w+", normalized) if t and t not in STOP_WORDS]
    expanded = set(tokens)
    for token in tokens:
        expanded.update(QUERY_EXPANSIONS.get(token, set()))
    return expanded


def combined_score(query: str, record, embedding_similarity: float):
    q_tokens = tokenize(query)
    text = normalize_text(record.get('text', ''))
    title = normalize_text(record.get('title', ''))
    source = normalize_text(record.get('source', ''))
    text_tokens = tokenize(text)

    overlap = len(q_tokens & text_tokens)
    overlap_score = overlap / max(1, len(q_tokens))
    title_bonus = 0.0
    if any(token in title for token in q_tokens) or any(token in source for token in q_tokens):
        title_bonus = 0.1

    direct_match_bonus = 0.0
    if 'directeur' in q_tokens and 'directeur' in text:
        direct_match_bonus += 0.2
    if {'contact', 'email', 'telephone'} & q_tokens and ('contact' in text or 'email' in text or 'tél' in text or 'telephone' in text):
        direct_match_bonus += 0.15

    return 0.7 * float(embedding_similarity) + 0.3 * overlap_score + title_bonus + direct_match_bonus


class ActionRagRetrieve(Action):
    def name(self) -> Text:
        return "action_rag_retrieve"

    def run(self,
            dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        latest = tracker.latest_message.get('text')
        if not latest:
            dispatcher.utter_message(text="Je n'ai pas compris la question.")
            return []

        root = Path(__file__).resolve().parents[1]
        rag_dir = root / 'rag'
        emb_path = rag_dir / 'embeddings.npy'
        meta_path = rag_dir / 'metadata.json'

        if not meta_path.exists() or not emb_path.exists():
            dispatcher.utter_message(text="L'index RAG n'a pas été généré. Lance le script `python3 scripts/build_rag.py` d'abord.")
            return []

        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        except Exception:
            dispatcher.utter_message(text="Impossible de lire les métadonnées de l'index RAG.")
            return []

        # Use embeddings if available
        if HAVE_NUMPY and HAVE_S_TRANS:
            try:
                embs = np.load(emb_path)
                model = SentenceTransformer('all-MiniLM-L6-v2')
                q_emb = model.encode([latest])[0]
                norms = np.linalg.norm(embs, axis=1) * (np.linalg.norm(q_emb) + 1e-12)
                sims = (embs @ q_emb) / norms
                ranked = []
                for i, record in enumerate(metadata):
                    ranked.append((combined_score(latest, record, sims[i]), i))
                ranked.sort(reverse=True)
                score, idx = ranked[0]
                best = metadata[idx]
            except Exception:
                best = None
                score = 0.0
        else:
            best = None
            score = 0.0

        # Fallback: token overlap
        if best is None:
            q_tokens = tokenize(latest)
            best_score = -1
            best = None
            for m in metadata:
                t_tokens = tokenize(m.get('text',''))
                s = len(q_tokens & t_tokens)
                if s > best_score:
                    best_score = s
                    best = m
            score = best_score

        # Threshold
        if best is None or (isinstance(score, (int,float)) and score <= 0):
            default_text = "Je n'ai pas cette information."
            utter = domain.get('responses', {}).get('utter_default', [{'text': default_text}])[0]
            reply_text = utter.get('text', default_text) if isinstance(utter, dict) else default_text
            dispatcher.utter_message(text=reply_text)
            return []

        excerpt = best.get('text','').strip()
        if len(excerpt) > 800:
            excerpt = excerpt[:800].rsplit(' ',1)[0] + '...'

        reply = excerpt
        src = best.get('source') or best.get('url') or None
        if src:
            reply += f"\n\nSource: {src}"

        dispatcher.utter_message(text=reply)
        return []

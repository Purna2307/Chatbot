from typing import Any, Text, Dict, List
import os
import json
import math

from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher

try:
	import numpy as _np
	HAVE_NUMPY = True
except Exception:
	HAVE_NUMPY = False

try:
	from sentence_transformers import SentenceTransformer
	HAVE_S_TRANS = True
except Exception:
	HAVE_S_TRANS = False


def simple_score(query: str, text: str) -> int:
	q_tokens = set(re_tokenize(query))
	t_tokens = set(re_tokenize(text))
	return len(q_tokens & t_tokens)


def re_tokenize(text: str):
	return [t for t in re.findall(r"\w+", text.lower())]


import re


class ActionRetrieveSiteInfo(Action):
	"""Custom action that retrieves best matching chunk from the indexed site chunks.

	It looks for `data/site_chunks.json` and optional `data/chunk_embeddings.npy`.
	If embeddings are present (and sentence-transformers available), it uses cosine
	similarity; otherwise it falls back to a simple token overlap scorer.
	"""

	def name(self) -> Text:
		return "action_retrieve_site_info"

	def run(self,
			dispatcher: CollectingDispatcher,
			tracker: Tracker,
			domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

		latest = tracker.latest_message.get('text')
		if not latest:
			dispatcher.utter_message(text="Je n'ai pas compris la question.")
			return []

		data_dir = os.path.join(os.getcwd(), 'data')
		chunks_path = os.path.join(data_dir, 'site_chunks.json')
		emb_path = os.path.join(data_dir, 'chunk_embeddings.npy')

		if not os.path.exists(chunks_path):
			dispatcher.utter_message(text="Le contenu du site n'a pas encore été indexé."
											 " Lancez le script de scraping.")
			return []

		with open(chunks_path, 'r', encoding='utf-8') as f:
			chunks = json.load(f)

		best = None
		best_score = -math.inf

		# Use embeddings if available
		if HAVE_NUMPY and HAVE_S_TRANS and os.path.exists(emb_path):
			try:
				embs = _np.load(emb_path)
				model = SentenceTransformer('all-MiniLM-L6-v2')
				q_emb = model.encode([latest], convert_to_numpy=True)[0]
				# cosine similarity
				norms = _np.linalg.norm(embs, axis=1) * ( _np.linalg.norm(q_emb) + 1e-12)
				sims = (_np.dot(embs, q_emb) / norms)
				idx = int(_np.argmax(sims))
				best = chunks[idx]
				best_score = float(sims[idx])
			except Exception:
				best = None

		# Fallback scorer: token overlap
		if best is None:
			q_tokens = set(re_tokenize(latest))
			for c in chunks:
				t_tokens = set(re_tokenize(c.get('text','')))
				score = len(q_tokens & t_tokens)
				if score > best_score:
					best_score = score
					best = c

		# Threshold: if very low, say we don't know
		if best is None or (isinstance(best_score, (int, float)) and best_score <= 0):
			default_text = "Je n'ai pas cette information sur le site du LAB-I*."
			utter = domain.get('responses', {}).get('utter_default', [{'text': default_text}])[0]
			reply_text = utter.get('text', default_text) if isinstance(utter, dict) else default_text
			dispatcher.utter_message(text=reply_text)
			return []

		# Compose reply: prefer short excerpt
		excerpt = best.get('text','').strip()
		if len(excerpt) > 800:
			excerpt = excerpt[:800].rsplit(' ',1)[0] + '...'

		reply = excerpt + f"\n\nSource: {best.get('url','')}"
		dispatcher.utter_message(text=reply)
		return []


import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{1,}|[0-9]+")
STOPWORDS = {
    "a", "about", "also", "an", "and", "are", "as", "at", "be", "by", "can",
    "for", "from", "has", "have", "he", "in", "is", "it", "its", "not", "of",
    "on", "or", "that", "the", "their", "this", "to", "was", "were", "will",
    "with", "you", "your",
}


def stable_hash(text):
    return int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16)


def tokenize(text, max_tokens=1400):
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    clean = []
    for token in tokens:
        if token in STOPWORDS or len(token) > 36:
            continue
        clean.append(token)
        if len(clean) >= max_tokens:
            break
    terms = list(clean)
    for i in range(len(clean) - 1):
        terms.append(clean[i] + "__" + clean[i + 1])
    return terms


def hashed_vector(text, dim):
    counts = Counter()
    for term in tokenize(text):
        counts[stable_hash(term) % dim] += 1
    if not counts:
        return np.zeros(dim, dtype=np.float32)
    x = np.zeros(dim, dtype=np.float32)
    for idx, count in counts.items():
        x[idx] = math.log1p(count)
    norm = float(np.linalg.norm(x))
    return x / norm if norm > 0 else x


class WebOrganizerLatentRouter:
    def __init__(self, model_path=None, temperature_k24=10.0, temperature_k576=8.0):
        if model_path is None:
            model_path = Path(__file__).with_name("weborganizer_centroid_router.npz")
        data = np.load(model_path)
        self.k24_centroids = data["k24_centroids"]
        self.k576_centroids = data["k576_centroids"]
        self.hash_dim = int(data["hash_dim"][0])
        self.temperature_k24 = temperature_k24
        self.temperature_k576 = temperature_k576

    @staticmethod
    def _softmax(scores, temperature):
        logits = scores * temperature
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        return probs / np.sum(probs)

    @staticmethod
    def _top(probs, top_k):
        order = np.argsort(probs)[::-1][:top_k]
        return [(int(i), float(probs[i])) for i in order]

    def route(self, text, top_k=8):
        x = hashed_vector(text, self.hash_dim)
        k24_probs = self._softmax(self.k24_centroids @ x, self.temperature_k24)
        k576_probs = self._softmax(self.k576_centroids @ x, self.temperature_k576)
        return {
            "p_k24_top": self._top(k24_probs, top_k),
            "p_k576_top": self._top(k576_probs, top_k),
            "pred_k24": int(np.argmax(k24_probs)),
            "pred_k576": int(np.argmax(k576_probs)),
        }

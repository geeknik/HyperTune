import math
from collections import Counter
from functools import lru_cache
from typing import Optional

import nltk
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from .nltk_utils import ensure_nltk_resources

SentenceTransformer = None


@lru_cache(maxsize=1)
def _create_embedding_model(transformer_type):
    return transformer_type("all-MiniLM-L6-v2")


def get_embedding_model():
    global SentenceTransformer
    if SentenceTransformer is None:
        try:
            from sentence_transformers import SentenceTransformer as _SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("sentence-transformers is required for scoring") from exc
        SentenceTransformer = _SentenceTransformer
    return _create_embedding_model(SentenceTransformer)


def perplexity_score(text: str) -> Optional[float]:
    """
    Calculate a pseudo-perplexity score using unigram entropy.

    Lower scores indicate more predictable/fluent text.
    Returns None for empty or very short text.

    Args:
        text: Input text to score

    Returns:
        Perplexity score (float) or None if text is too short
    """
    if not text or not text.strip():
        return None

    ensure_nltk_resources(("punkt", "punkt_tab"))
    tokens = nltk.word_tokenize(text.lower())
    if len(tokens) < 2:
        return None

    word_counts = Counter(tokens)
    total_words = len(tokens)

    entropy = 0.0
    for count in word_counts.values():
        prob = count / total_words
        entropy -= prob * math.log2(prob)

    return 2**entropy


def semantic_coherence(text: str) -> float:
    """
    Calculate semantic coherence between consecutive sentences.

    Args:
        text: Input text with multiple sentences

    Returns:
        Average cosine similarity between consecutive sentences
    """
    if not text or not text.strip():
        return 0.0

    ensure_nltk_resources(("punkt", "punkt_tab"))
    sentences = nltk.sent_tokenize(text)
    if len(sentences) < 2:
        return 1.0

    model = get_embedding_model()
    embeddings = model.encode(sentences)
    if len(embeddings) < 2:
        return 1.0

    scores = [
        cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0]
        for i in range(len(embeddings) - 1)
    ]
    if not scores:
        return 0.0
    return float(max(0.0, min(1.0, sum(scores) / len(scores))))


def factual_accuracy(text: str) -> Optional[float]:
    """
    Estimate average semantic similarity across sentence pairs.

    This is not fact-checking or contradiction detection. Similar sentences can
    make contradictory claims, so this score must not be treated as accuracy.
    Returns None for empty text or single-sentence text.

    Args:
        text: Input text to analyze

    Returns:
        Similarity score (0.0-1.0) or None if insufficient text
    """
    if not text or not text.strip():
        return None

    ensure_nltk_resources(("punkt", "punkt_tab"))
    sentences = nltk.sent_tokenize(text)
    if len(sentences) < 2:
        return None

    model = get_embedding_model()
    embeddings = np.asarray(model.encode(sentences), dtype=float)
    if len(embeddings) < 2:
        return None

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = np.divide(
        embeddings, norms, out=np.zeros_like(embeddings), where=norms != 0
    )
    vector_sum = normalized.sum(axis=0)
    pair_sum = (np.dot(vector_sum, vector_sum) - np.sum(normalized**2)) / 2
    pair_count = len(normalized) * (len(normalized) - 1) / 2
    avg_sim = pair_sum / pair_count
    return float(max(0.0, min(1.0, avg_sim)))

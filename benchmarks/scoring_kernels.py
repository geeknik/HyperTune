"""Offline comparison of the previous pairwise scoring loops and current code.

Run from the repository root: .venv/bin/python benchmarks/scoring_kernels.py
The fixed synthetic embeddings avoid model downloads and provider API calls.
"""

from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from hypertune import core, scoring


def make_embeddings(count, dimensions=384):
    rng = np.random.default_rng(20261224)
    base = rng.normal(size=dimensions)
    embeddings = 0.6 * base + 0.8 * rng.normal(size=(count, dimensions))
    embeddings[2] = 0.0
    return embeddings


def previous_coherence(embeddings, tune):
    similarities = [
        cosine_similarity([left], [right])[0][0]
        for left, right in zip(embeddings[:-1], embeddings[1:])
    ]
    return tune._calibrate_coherence(float(np.mean(similarities)))


def previous_factual_accuracy(embeddings):
    similarities = [
        cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]
        for i in range(len(embeddings))
        for j in range(i + 1, len(embeddings))
    ]
    return float(max(0.0, min(1.0, sum(similarities) / len(similarities))))


def timed(function, repeats=5):
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        samples.append(perf_counter() - start)
    return median(samples)


def report(name, old, new):
    old_value, new_value = old(), new()
    assert np.isclose(old_value, new_value, rtol=1e-10, atol=1e-10)
    old_time, new_time = timed(old), timed(new)
    print(
        f"{name}: old={old_time:.6f}s new={new_time:.6f}s "
        f"speedup={old_time / new_time:.1f}x "
        f"absolute_delta={abs(old_value - new_value):.3g}"
    )


def main():
    tune = object.__new__(core.HyperTune)
    coherence_embeddings = make_embeddings(256)
    coherence_sentences = ["sentence"] * len(coherence_embeddings)
    model = SimpleNamespace(encode=lambda _: coherence_embeddings)
    with (
        patch.object(core, "ensure_nltk_resources"),
        patch.object(core, "sent_tokenize", return_value=coherence_sentences),
        patch.object(core, "get_embedding_model", return_value=model),
    ):
        report(
            "coherence (256 x 384)",
            lambda: previous_coherence(coherence_embeddings, tune),
            lambda: tune.evaluate_coherence("synthetic text"),
        )

    factual_embeddings = make_embeddings(64)
    factual_sentences = ["sentence"] * len(factual_embeddings)
    model = SimpleNamespace(encode=lambda _: factual_embeddings)
    with (
        patch.object(scoring, "ensure_nltk_resources"),
        patch.object(scoring.nltk, "sent_tokenize", return_value=factual_sentences),
        patch.object(scoring, "get_embedding_model", return_value=model),
    ):
        report(
            "all-pairs similarity (64 x 384)",
            lambda: previous_factual_accuracy(factual_embeddings),
            lambda: scoring.factual_accuracy("synthetic text"),
        )


if __name__ == "__main__":
    main()

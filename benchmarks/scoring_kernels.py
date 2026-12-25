"""Offline comparison of the previous pairwise scoring loops and current code.

Run from the repository root:
    .venv/bin/python benchmarks/scoring_kernels.py --output-dir docs/benchmarks
The fixed synthetic embeddings avoid model downloads and provider API calls.
"""

import argparse
import csv
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np
import sklearn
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
    return samples


def report(name, count, old, new):
    old_value, new_value = old(), new()
    if not np.isclose(old_value, new_value, rtol=1e-10, atol=1e-10):
        raise ValueError(f"{name} output differs from the prior implementation")
    old_samples, new_samples = timed(old), timed(new)
    old_time, new_time = median(old_samples), median(new_samples)
    row = {
        "kernel": name,
        "embeddings": count,
        "dimensions": 384,
        "prior_ms": old_time * 1000,
        "current_ms": new_time * 1000,
        "speedup": old_time / new_time,
        "absolute_delta": abs(old_value - new_value),
        "prior_samples_ms": json.dumps([sample * 1000 for sample in old_samples]),
        "current_samples_ms": json.dumps([sample * 1000 for sample in new_samples]),
    }
    print(
        f"{name} ({count} x 384): old={old_time:.6f}s new={new_time:.6f}s "
        f"speedup={row['speedup']:.1f}x "
        f"absolute_delta={row['absolute_delta']:.3g}"
    )
    return row


def benchmark_coherence(count):
    tune = object.__new__(core.HyperTune)
    coherence_embeddings = make_embeddings(count)
    coherence_sentences = ["sentence"] * len(coherence_embeddings)
    model = SimpleNamespace(encode=lambda _: coherence_embeddings)
    with (
        patch.object(core, "ensure_nltk_resources"),
        patch.object(core, "sent_tokenize", return_value=coherence_sentences),
        patch.object(core, "get_embedding_model", return_value=model),
    ):
        return report(
            "Adjacent coherence", count,
            lambda: previous_coherence(coherence_embeddings, tune),
            lambda: tune.evaluate_coherence("synthetic text"),
        )


def benchmark_all_pairs(count):
    factual_embeddings = make_embeddings(count)
    factual_sentences = ["sentence"] * len(factual_embeddings)
    model = SimpleNamespace(encode=lambda _: factual_embeddings)
    with (
        patch.object(scoring, "ensure_nltk_resources"),
        patch.object(scoring.nltk, "sent_tokenize", return_value=factual_sentences),
        patch.object(scoring, "get_embedding_model", return_value=model),
    ):
        return report(
            "All-pairs similarity", count,
            lambda: previous_factual_accuracy(factual_embeddings),
            lambda: scoring.factual_accuracy("synthetic text"),
        )


def save_figures(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "scoring-kernels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    colors = {"prior_ms": "#B45D48", "current_ms": "#087F8C"}
    names = ("Adjacent coherence", "All-pairs similarity")
    environment = (
        f"{platform.system()} {platform.machine()} · Python {platform.python_version()}"
        f" · NumPy {np.__version__} · scikit-learn {sklearn.__version__}"
    )

    figure = Figure(figsize=(12, 5), constrained_layout=True)
    axes = figure.subplots(1, 2)
    for axis, name in zip(axes, names):
        row = next(item for item in reversed(rows) if item["kernel"] == name)
        values = [row["prior_ms"], row["current_ms"]]
        axis.bar([0, 1], values, color=[colors["prior_ms"], colors["current_ms"]],
                 width=0.55)
        axis.set_yscale("log")
        axis.set_ylim(min(values) / 2, max(values) * 3)
        axis.set_xticks([0, 1], ["Prior pairwise loop", "Current vector math"])
        axis.set_title(f"{name} · {row['embeddings']} × 384")
        axis.set_ylabel("Median kernel time (ms, log scale)")
        for index, value in enumerate(values):
            axis.text(index, value * 1.15, f"{value:.3f} ms", ha="center")
        axis.text(0.5, 0.94, f"{row['speedup']:,.0f}× faster",
                  transform=axis.transAxes, ha="center", weight="bold")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Scoring kernels: measured before and after", weight="bold")
    figure.supxlabel(f"Fixed-seed synthetic embeddings · 5-run median · {environment}")
    figure.savefig(output_dir / "scoring-before-after.png", dpi=180)

    figure = Figure(figsize=(12, 5), constrained_layout=True)
    axes = figure.subplots(1, 2)
    for axis, name in zip(axes, names):
        selected = [row for row in rows if row["kernel"] == name]
        counts = [row["embeddings"] for row in selected]
        for key, label, marker in (("prior_ms", "Prior pairwise loop", "o"),
                                   ("current_ms", "Current vector math", "s")):
            axis.plot(counts, [row[key] for row in selected], label=label,
                      color=colors[key], marker=marker, linewidth=2)
        axis.set_yscale("log")
        axis.set_xticks(counts)
        axis.set_title(name)
        axis.set_xlabel("Embedding count (384 dimensions)")
        axis.set_ylabel("Median kernel time (ms, log scale)")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="upper left")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Scaling across input sizes", weight="bold")
    figure.supxlabel(f"Fixed-seed synthetic embeddings · 5-run median · {environment}")
    figure.savefig(output_dir / "scoring-scaling.png", dpi=180)
    print(f"Saved charts and raw measurements in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write CSV and PNG figures")
    args = parser.parse_args()
    rows = [benchmark_coherence(count) for count in (32, 64, 128, 256)]
    rows.extend(benchmark_all_pairs(count) for count in (8, 16, 32, 64))
    if args.output_dir:
        save_figures(rows, args.output_dir)


if __name__ == "__main__":
    main()

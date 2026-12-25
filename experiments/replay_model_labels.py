"""Correct final-answer labels from a frozen model run without API requests.

Usage: python -m experiments.replay_model_labels {preflight,run,verify} MANIFEST.json
"""

import argparse
import hashlib
import json
import platform
import re
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median, stdev

from matplotlib.figure import Figure

from experiments import model_evaluation as base

ROOT = Path(__file__).resolve().parents[1]
ANSWER = re.compile(r"Answer:\s*(\d+)\.?\s*$", re.IGNORECASE)
MANIFEST_KEYS = {
    "schema_version", "hypothesis_id", "source_commit", "sources",
    "raw_manifest", "raw_artifacts", "python_version", "matplotlib_version",
    "output_dir", "fixtures", "expected_changed", "expected_correct",
}
RAW_FILES = ("rows.json", "summary.json", "status.json", "evaluation.png")
OUTPUT_FILES = ("labels.json", "summary.json", "corrected-evaluation.png")


def label(text, expected):
    """Accept one optional period after a final numeric answer field."""
    match = ANSWER.search(text)
    return (int(match.group(1)) if match else None,
            bool(match and int(match.group(1)) == expected))


def replay_labels(rows, raw_manifest):
    """Recompute labels for every frozen response in the original order."""
    expected = {prompt["id"]: prompt["expected"] for prompt in raw_manifest["prompts"]}
    labels = []
    for index, row in enumerate(rows):
        if row["status"] != "ok" or row["prompt_id"] not in expected:
            raise ValueError("Replay requires complete, scored source rows")
        answer, correct = label(row["text"], expected[row["prompt_id"]])
        labels.append({
            "index": index, "model": row["model"], "prompt_id": row["prompt_id"],
            "temperature": row["temperature"], "repeat": row["repeat"],
            "answer": answer, "original_correct": row["correct"],
            "corrected_correct": correct,
            "response_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
        })
    return labels


def preflight(manifest_path, *, require_fresh=True):
    """Validate the new source and every frozen input before reserving output."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if set(manifest) != MANIFEST_KEYS or manifest["schema_version"] != 1:
        raise ValueError("Invalid replay manifest")
    if manifest["hypothesis_id"] != "HYP-2026-12-25-03":
        raise ValueError("Wrong replay hypothesis")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest["source_commit"]):
        raise ValueError("Invalid replay source commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", manifest["source_commit"],
                    "HEAD"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    paths = {"experiments/__init__.py", "experiments/replay_model_labels.py",
             "experiments/model_evaluation.py"}
    if set(manifest["sources"]) != paths:
        raise ValueError("Replay source inventory differs")
    for path, expected in manifest["sources"].items():
        if not re.fullmatch(r"[0-9a-f]{64}", expected) or base.digest(ROOT / path) != expected:
            raise ValueError(f"Replay source changed: {path}")
    if (manifest["python_version"] != platform.python_version()
            or manifest["matplotlib_version"] != version("matplotlib")):
        raise ValueError("Replay runtime differs")
    raw_path = (ROOT / manifest["raw_manifest"]).resolve()
    if raw_path != ROOT / "experiments" / "model-eval-20261225-b.json":
        raise ValueError("Wrong raw manifest")
    raw_manifest = json.loads(raw_path.read_text(encoding="utf-8"))
    raw_dir = (ROOT / raw_manifest["output_dir"]).resolve()
    expected_raw = {str(raw_path.relative_to(ROOT))} | {
        str((raw_dir / name).relative_to(ROOT)) for name in RAW_FILES
    }
    if set(manifest["raw_artifacts"]) != expected_raw:
        raise ValueError("Raw evidence inventory differs")
    for path, expected in manifest["raw_artifacts"].items():
        if not re.fullmatch(r"[0-9a-f]{64}", expected) or base.digest(ROOT / path) != expected:
            raise ValueError(f"Raw evidence changed: {path}")
    raw_status = json.loads((raw_dir / "status.json").read_text(encoding="utf-8"))
    if raw_status["status"] != "COMPLETE" or any(
        raw_status["artifacts"].get(name) != base.digest(raw_dir / name)
        for name in ("rows.json", "summary.json", "evaluation.png")
    ):
        raise ValueError("Raw run is not complete and intact")
    rows = json.loads((raw_dir / "rows.json").read_text(encoding="utf-8"))
    if len(rows) != len(base.plan(raw_manifest)):
        raise ValueError("Raw run has incomplete coverage")
    if not isinstance(manifest["fixtures"], list) or len(manifest["fixtures"]) != 2:
        raise ValueError("Two archived regression fixtures required")
    labels = replay_labels(rows, raw_manifest)
    indices = [fixture.get("index") for fixture in manifest["fixtures"]]
    if (any(isinstance(index, bool) or not isinstance(index, int)
            or not 0 <= index < len(labels) for index in indices)
            or len(set(indices)) != 2):
        raise ValueError("Invalid regression fixture indices")
    for fixture in manifest["fixtures"]:
        if fixture != labels[fixture["index"]]:
            raise ValueError("Archived regression fixture differs")
    if (sum(item["original_correct"] != item["corrected_correct"] for item in labels)
            != manifest["expected_changed"]
            or sum(item["corrected_correct"] for item in labels)
            != manifest["expected_correct"]):
        raise ValueError("Predicted label counts differ")
    output = (ROOT / manifest["output_dir"]).resolve()
    if (not output.is_relative_to(ROOT / "docs" / "benchmarks")
            or output == ROOT / "docs" / "benchmarks"
            or (require_fresh and output.exists())):
        raise ValueError("Replay output must be fresh under docs/benchmarks")
    return manifest, raw_manifest, rows, labels, output


def draw_chart(rows, labels, raw_manifest, path):
    """Show paired setting distributions with short model labels."""
    names = {"deepseek/deepseek-v4.1-flash-1214": "DeepSeek Flash",
             "meta/muse-glimmer-1.5": "Muse Glimmer",
             "upstage/solar-mini-4-5": "Solar Mini"}
    figure = Figure(figsize=(12, 8), constrained_layout=True)
    axes = figure.subplots(2, 2)
    colors = ("#087F8C", "#B45D48")
    for model_index, model in enumerate(raw_manifest["models"]):
        for temp_index, temperature in enumerate(raw_manifest["temperatures"]):
            subset = [(row, item) for row, item in zip(rows, labels)
                      if row["model"] == model and row["temperature"] == temperature]
            position = model_index + (temp_index - 0.5) * 0.32
            color = colors[temp_index]
            axes[0, 0].scatter([position] * len(subset), [row["score"] for row, _ in subset],
                               color=color, alpha=0.65, label=f"T={temperature}" if model_index == 0 else None)
            axes[0, 1].bar(position, mean(item["corrected_correct"] for _, item in subset),
                           width=0.3, color=color)
            axes[1, 0].bar(position, median(row["latency_s"] for row, _ in subset),
                           width=0.3, color=color)
            axes[1, 1].bar(position, sum(row["cost_usd"] for row, _ in subset) * 1e3,
                           width=0.3, color=color)
    for axis in axes.flat:
        axis.set_xticks(range(len(names)), [names[model] for model in raw_manifest["models"]])
        axis.grid(axis="y", alpha=0.2)
    axes[0, 0].set_title("Heuristic score, every response")
    axes[0, 0].set_ylabel("HyperTune score")
    axes[0, 0].legend(loc="lower right")
    axes[0, 1].set_title("Correct final numeric answer")
    axes[0, 1].set_ylabel("Fraction of nine prompts/repeats")
    axes[0, 1].set_ylim(0, 1.08)
    axes[1, 0].set_title("Median request latency")
    axes[1, 0].set_ylabel("Seconds")
    axes[1, 1].set_title("Total provider-reported cost")
    axes[1, 1].set_ylabel("Milli USD")
    figure.suptitle("54 fixed arithmetic responses · three models · two temperatures")
    figure.supxlabel("Three prompts × three repeats per group; no general quality ranking")
    figure.savefig(path, dpi=180)


def run(manifest_path):
    manifest, raw_manifest, rows, labels, output = preflight(manifest_path)
    output.mkdir(parents=True, exist_ok=False)
    base.atomic_json(output / "status.json", {"status": "IN_PROGRESS"})
    base.atomic_json(output / "labels.json", labels)
    draw_chart(rows, labels, raw_manifest, output / "corrected-evaluation.png")
    summary = {
        "status": "COMPLETE", "source_rows_sha256": manifest["raw_artifacts"][str(
            (ROOT / raw_manifest["output_dir"] / "rows.json").relative_to(ROOT))],
        "source_rows": len(rows),
        "changed_labels": sum(item["original_correct"] != item["corrected_correct"]
                              for item in labels),
        "corrected_correct": sum(item["corrected_correct"] for item in labels),
        "new_requests": 0,
        "reported_cost_usd": sum(row["cost_usd"] for row in rows),
        "score_range": [min(row["score"] for row in rows),
                        max(row["score"] for row in rows)],
        "score_stdev": stdev(row["score"] for row in rows),
    }
    base.atomic_json(output / "summary.json", summary)
    hashes = {name: base.digest(output / name) for name in OUTPUT_FILES}
    preflight(manifest_path, require_fresh=False)
    base.atomic_json(output / "status.json", {"status": "COMPLETE", "artifacts": hashes})
    print(json.dumps(summary, indent=2))


def verify(manifest_path):
    _, _, rows, labels, output = preflight(manifest_path, require_fresh=False)
    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETE" or set(status["artifacts"]) != set(OUTPUT_FILES):
        raise ValueError("Replay incomplete")
    if any(base.digest(output / name) != digest for name, digest in status["artifacts"].items()):
        raise ValueError("Replay artifact digest mismatch")
    if json.loads((output / "labels.json").read_text(encoding="utf-8")) != labels:
        raise ValueError("Replay labels differ")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if summary["source_rows"] != len(rows) or summary["new_requests"] != 0:
        raise ValueError("Replay summary differs")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "verify"))
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        print(f"Preflight passed: {len(preflight(args.manifest)[3])} frozen labels")
    elif args.action == "run":
        run(args.manifest)
    else:
        verify(args.manifest)


if __name__ == "__main__":
    main()

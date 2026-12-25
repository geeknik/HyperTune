"""Frozen, small-budget OpenRouter evaluation on public arithmetic prompts.

Usage: python experiments/model_evaluation.py {preflight,run,verify} MANIFEST.json
The run writes a fresh directory and never resumes or replaces prior evidence.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure

from hypertune.core import HyperTune

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = ("openai", "nltk", "numpy", "scikit-learn", "sentence-transformers", "matplotlib")
MANIFEST_KEYS = {
    "schema_version", "hypothesis_id", "source_commit", "sources", "python_version",
    "dependencies", "seed", "models", "prompts", "temperatures", "repeats",
    "max_tokens", "reasoning_effort", "max_cost_usd", "max_seconds", "output_dir",
}
ANSWER = re.compile(r"\bAnswer:\s*(-?[0-9]{1,18})\.?\s*\Z", re.IGNORECASE)


def final_answer(text):
    """Parse a bounded integer from a final answer field, if present."""
    match = ANSWER.search(text)
    return int(match.group(1)) if match else None


def digest(path):
    """Return a file's SHA-256 digest without loading it all into memory."""
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_json(path, value):
    """Persist a complete JSON record before replacing its prior version."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True, ensure_ascii=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def source_paths():
    """Pin the runner and every project module it may import."""
    return {Path("experiments/model_evaluation.py"), *(
        path.relative_to(ROOT) for path in (ROOT / "hypertune").rglob("*.py")
    )}


def preflight(manifest_path, *, require_fresh=True):
    """Validate frozen inputs without creating or altering run artifacts."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if set(manifest) != MANIFEST_KEYS or manifest["schema_version"] != 1:
        raise ValueError("Invalid manifest schema")
    if not isinstance(manifest["hypothesis_id"], str) or not manifest["hypothesis_id"]:
        raise ValueError("Missing hypothesis ID")
    if not isinstance(manifest["source_commit"], str) or not re.fullmatch(
        r"[0-9a-f]{40}", manifest["source_commit"]
    ):
        raise ValueError("Invalid source commit")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", manifest["source_commit"], "HEAD"],
        cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
    )
    expected_paths = {str(path) for path in source_paths()}
    if set(manifest["sources"]) != expected_paths:
        raise ValueError("Source inventory differs from manifest")
    for relative, expected in manifest["sources"].items():
        if not re.fullmatch(r"[0-9a-f]{64}", expected) or digest(ROOT / relative) != expected:
            raise ValueError(f"Source digest mismatch: {relative}")
    if manifest["python_version"] != platform.python_version():
        raise ValueError("Python version differs from manifest")
    if set(manifest["dependencies"]) != set(DEPENDENCIES) or any(
        version(name) != expected for name, expected in manifest["dependencies"].items()
    ):
        raise ValueError("Dependency versions differ from manifest")
    if isinstance(manifest["seed"], bool) or not isinstance(manifest["seed"], int):
        raise ValueError("Invalid seed")
    models = manifest["models"]
    prompts = manifest["prompts"]
    temperatures = manifest["temperatures"]
    if (not isinstance(models, list) or not 1 <= len(models) <= 7
            or len(models) != len(set(models))
            or any(not isinstance(model, str) or not re.fullmatch(r"[\w.-]+/[\w.:-]+", model)
                   or model.endswith(":batch") for model in models)):
        raise ValueError("Invalid model set")
    if (not isinstance(prompts, list) or not 1 <= len(prompts) <= 10
            or any(set(item) != {"id", "text", "expected"}
                   or not isinstance(item["id"], str)
                   or not isinstance(item["text"], str)
                   or not 1 <= len(item["text"]) <= 1000
                   or isinstance(item["expected"], bool)
                   or not isinstance(item["expected"], int)
                   for item in prompts)
            or len({item["id"] for item in prompts}) != len(prompts)):
        raise ValueError("Invalid prompts")
    if (not isinstance(temperatures, list) or not 1 <= len(temperatures) <= 3
            or len(set(temperatures)) != len(temperatures)
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or not 0 <= value <= 2
                   for value in temperatures)):
        raise ValueError("Invalid temperatures")
    repeats = manifest["repeats"]
    max_tokens = manifest["max_tokens"]
    valid_repeats = isinstance(repeats, int) and not isinstance(repeats, bool) and 1 <= repeats <= 5
    valid_tokens = isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and 16 <= max_tokens <= 512
    if not valid_repeats or not valid_tokens or len(models) * len(prompts) * len(temperatures) * repeats > 100:
        raise ValueError("Invalid request bounds")
    if manifest["reasoning_effort"] != "low":
        raise ValueError("Invalid fixed reasoning effort")
    for name, upper in (("max_cost_usd", 1), ("max_seconds", 3600)):
        value = manifest[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value <= upper):
            raise ValueError(f"Invalid {name}")
    if not isinstance(manifest["output_dir"], str):
        raise ValueError("Invalid output directory")
    output = (ROOT / manifest["output_dir"]).resolve()
    if output == ROOT / "docs" / "benchmarks" or not output.is_relative_to(
        ROOT / "docs" / "benchmarks"
    ):
        raise ValueError("Output directory must be under docs/benchmarks")
    if require_fresh and output.exists():
        raise ValueError("Output directory must be fresh")
    return manifest, output


def plan(manifest):
    """Shuffle the fixed factorial design with a recorded seed."""
    trials = [
        (model, prompt, temperature, repeat)
        for model in manifest["models"]
        for prompt in manifest["prompts"]
        for temperature in manifest["temperatures"]
        for repeat in range(manifest["repeats"])
    ]
    random.Random(manifest["seed"]).shuffle(trials)
    return trials


def save_figure(rows, manifest, path):
    """Plot scores, answer rate, latency, and reported cost by model and setting."""
    figure = Figure(figsize=(13, 8), constrained_layout=True)
    axes = figure.subplots(2, 2)
    temperatures = manifest["temperatures"]
    width = 0.8 / len(temperatures)
    colors = ("#087F8C", "#B45D48", "#704C9F")
    labeled_temperatures = set()
    for model_index, model in enumerate(manifest["models"]):
        for temp_index, temperature in enumerate(temperatures):
            position = model_index + (temp_index - (len(temperatures) - 1) / 2) * width
            attempts = [row for row in rows if row["model"] == model
                        and row["temperature"] == temperature]
            successful = [row for row in attempts if row["status"] == "ok"]
            color = colors[temp_index]
            if successful:
                legend_label = None
                if temperature not in labeled_temperatures:
                    legend_label = f"T={temperature}"
                    labeled_temperatures.add(temperature)
                axes[0, 0].scatter([position] * len(successful),
                                   [row["score"] for row in successful], color=color,
                                   alpha=0.65, label=legend_label)
                axes[1, 0].bar(position, median(row["latency_s"] for row in successful),
                               width=width * 0.9, color=color)
            if attempts:
                axes[0, 1].bar(position, sum(row.get("correct", False) for row in attempts)
                               / len(attempts), width=width * 0.9, color=color)
                axes[1, 1].bar(position, sum(row.get("cost_usd", 0) for row in attempts)
                               * 1e3, width=width * 0.9, color=color)
    labels = [model.split("/")[-1] for model in manifest["models"]]
    axes[0, 0].set_title("Heuristic score: every successful response")
    axes[0, 0].set_ylabel("Heuristic score")
    if any(row["status"] == "ok" for row in rows):
        axes[0, 0].legend(loc="best")
    axes[0, 1].set_title("Correct final answer / attempted requests")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].set_ylabel("Correct fraction")
    axes[1, 0].set_title("Median successful request latency")
    axes[1, 0].set_ylabel("Seconds")
    axes[1, 1].set_title("Total provider-reported cost")
    axes[1, 1].set_ylabel("Milli USD")
    for axis in axes.flat:
        axis.set_xticks(range(len(labels)), labels, rotation=15, ha="right")
        axis.grid(axis="y", alpha=0.25)
    failures = sum(row["status"] != "ok" for row in rows)
    figure.suptitle(f"OpenRouter evaluation: {len(manifest['prompts'])} fixed tasks, "
                    f"{len(rows)} attempts, {failures} failures")
    figure.supxlabel("Scores are heuristic; costs exclude requests without reported usage")
    figure.savefig(path, dpi=170)


def run(manifest_path):
    manifest, output = preflight(manifest_path)
    evaluators = {}
    for model in manifest["models"]:
        for prompt in manifest["prompts"]:
            tune = HyperTune(prompt["text"], 1, provider="openrouter", model=model)
            ranges = tune.provider.get_parameter_ranges()
            if not {"temperature", "max_tokens"} <= ranges.keys():
                raise ValueError(f"Model lacks shared evaluation controls: {model}")
            if "reasoning" not in (tune.provider._supported_parameters or set()):
                raise ValueError(f"Model lacks fixed reasoning control: {model}")
            evaluators[(model, prompt["id"])] = tune
    next(iter(evaluators.values())).score([{
        "text": "Two plus two is four. Answer: 4", "hyperparameters": {}
    }])
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "status.json", {"status": "IN_PROGRESS"})
    rows = []
    spent = 0.0
    started = time.monotonic()
    stop_reason = "COMPLETE"
    for model, prompt, temperature, repeat in plan(manifest):
        if spent >= manifest["max_cost_usd"]:
            stop_reason = "BUDGET_STOP"
            break
        if time.monotonic() - started >= manifest["max_seconds"]:
            stop_reason = "TIME_STOP"
            break
        tune = evaluators[(model, prompt["id"])]
        row = {"model": model, "prompt_id": prompt["id"], "temperature": temperature,
               "repeat": repeat, "status": "error"}
        request_started = time.perf_counter()
        try:
            response = tune.provider.generate_with_usage(
                prompt["text"], temperature=temperature,
                max_tokens=manifest["max_tokens"],
                reasoning_effort=manifest["reasoning_effort"],
            )
        except RuntimeError:
            row["latency_s"] = time.perf_counter() - request_started
            row["error_type"] = "ProviderError"
            rows.append(row)
            atomic_json(output / "rows.json", rows)
            continue
        row["latency_s"] = time.perf_counter() - request_started
        row.update({"status": "scoring", "cost_usd": response["cost_usd"],
                    "prompt_tokens": response["prompt_tokens"],
                    "completion_tokens": response["completion_tokens"],
                    "finish_reason": response["finish_reason"]})
        spent += response["cost_usd"]
        rows.append(row)
        if not response["text"].strip():
            row["status"] = "empty_response"
            atomic_json(output / "rows.json", rows)
            continue
        if len(response["text"]) > 10000:
            row["status"] = "response_too_large"
            row["response_sha256"] = hashlib.sha256(response["text"].encode()).hexdigest()
            atomic_json(output / "rows.json", rows)
            continue
        row["text"] = response["text"]
        atomic_json(output / "rows.json", rows)
        score = tune.score([{"text": response["text"], "hyperparameters": {
            "temperature": temperature, "max_tokens": manifest["max_tokens"]
        }}])[0]["total_score"]
        if not math.isfinite(score):
            raise ValueError("Non-finite score")
        answer = final_answer(response["text"])
        row.update({"status": "ok", "score": score,
                    "correct": answer == prompt["expected"]})
        atomic_json(output / "rows.json", rows)
    save_figure(rows, manifest, output / "evaluation.png")
    summary = {"status": stop_reason, "planned": len(plan(manifest)),
               "attempted": len(rows), "succeeded": sum(row["status"] == "ok" for row in rows),
               "failed": sum(row["status"] != "ok" for row in rows),
               "reported_cost_usd": spent, "elapsed_s": time.monotonic() - started,
               "unreported_cost_possible": any(row["status"] == "error" for row in rows)}
    atomic_json(output / "summary.json", summary)
    artifacts = {name: digest(output / name) for name in
                 ("rows.json", "summary.json", "evaluation.png")}
    preflight(manifest_path, require_fresh=False)
    atomic_json(output / "status.json", {"status": stop_reason, "artifacts": artifacts})
    print(json.dumps(summary, indent=2))


def verify(manifest_path):
    manifest, output = preflight(manifest_path, require_fresh=False)
    if not output.is_dir():
        raise ValueError("Output directory missing")
    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    if status["status"] not in {"COMPLETE", "BUDGET_STOP", "TIME_STOP"}:
        raise ValueError("Run did not finish")
    if set(status["artifacts"]) != {"rows.json", "summary.json", "evaluation.png"}:
        raise ValueError("Evidence inventory differs")
    for name, expected in status["artifacts"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Evidence digest mismatch: {name}")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    rows = json.loads((output / "rows.json").read_text(encoding="utf-8"))
    counts_match = (
        summary["status"] == status["status"]
        and summary["attempted"] == len(rows)
        and summary["planned"] == len(plan(manifest))
        and summary["succeeded"] == sum(row["status"] == "ok" for row in rows)
        and summary["failed"] == sum(row["status"] != "ok" for row in rows)
    )
    statuses_valid = all(row["status"] in {"ok", "error", "empty_response", "response_too_large"}
                         for row in rows)
    cost_matches = math.isclose(summary["reported_cost_usd"],
                                sum(row.get("cost_usd", 0) for row in rows), abs_tol=1e-12)
    if not counts_match or not statuses_valid or not cost_matches:
        raise ValueError("Evidence counts disagree")
    expected = plan(manifest)[:len(rows)]
    if [(row["model"], row["prompt_id"], row["temperature"], row["repeat"])
            for row in rows] != [
                (model, prompt["id"], temperature, repeat)
                for model, prompt, temperature, repeat in expected
            ]:
        raise ValueError("Evidence trial order differs")
    if status["status"] == "COMPLETE" and len(rows) != len(plan(manifest)):
        raise ValueError("Incomplete factorial design")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "verify"))
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        manifest, _ = preflight(args.manifest)
        print(f"Preflight passed: {len(plan(manifest))} planned requests")
    elif args.action == "run":
        run(args.manifest)
    else:
        verify(args.manifest)


if __name__ == "__main__":
    main()

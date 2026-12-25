"""Offline checks for the frozen model evaluation runner."""

import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import pytest

from experiments import model_evaluation as evaluation


@pytest.mark.parametrize(("text", "expected"), [
    ("Answer: 4", 4),
    ("Calculation complete. Answer: 4.\n", 4),
    ("Answer: -4.  ", -4),
    ("NotAnswer: 4", None),
    ("Answer: 4..", None),
    ("Answer: 4 explanation", None),
    ("Answer: 4.0", None),
    ("Answer: " + "9" * 19, None),
])
def test_final_answer_requires_bounded_final_integer(text, expected):
    assert evaluation.final_answer(text) == expected


def manifest_for_test(output_dir):
    return {
        "schema_version": 1,
        "hypothesis_id": "pilot-test",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=evaluation.ROOT, text=True
        ).strip(),
        "sources": {str(path): evaluation.digest(evaluation.ROOT / path)
                    for path in evaluation.source_paths()},
        "python_version": platform.python_version(),
        "dependencies": {name: version(name) for name in evaluation.DEPENDENCIES},
        "seed": 17,
        "models": ["author/model"],
        "prompts": [{"id": "math", "text": "What is two plus two? Answer: <number>",
                     "expected": 4}],
        "temperatures": [0.2, 0.8],
        "repeats": 2,
        "max_tokens": 128,
        "reasoning_effort": "low",
        "max_cost_usd": 0.01,
        "max_seconds": 100,
        "output_dir": str(output_dir),
    }


def test_plan_is_seeded_and_balanced():
    manifest = {"seed": 17, "models": ["a/one", "b/two"],
                "prompts": [{"id": "one"}, {"id": "two"}],
                "temperatures": [0.2, 0.8], "repeats": 3}
    first = evaluation.plan(manifest)
    assert evaluation.plan(manifest) == first
    assert len(first) == 24
    assert len({(model, prompt["id"], temperature, repeat)
                for model, prompt, temperature, repeat in first}) == 24


def test_preflight_rejects_changed_source_and_escaped_output(tmp_path):
    manifest = manifest_for_test("docs/benchmarks/nonexistent-test-output")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert evaluation.preflight(path)[0] == manifest

    manifest["sources"]["experiments/model_evaluation.py"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Source digest mismatch"):
        evaluation.preflight(path)

    manifest["sources"]["experiments/model_evaluation.py"] = evaluation.digest(
        evaluation.ROOT / "experiments/model_evaluation.py"
    )
    manifest["output_dir"] = "../escaped"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Output directory"):
        evaluation.preflight(path)


class FakeProvider:
    _supported_parameters = {"reasoning"}

    def get_parameter_ranges(self):
        return {"temperature": {"min": 0, "max": 2},
                "max_tokens": {"min": 1, "max": 256}}

    def generate_with_usage(self, _prompt, **_settings):
        return {"text": "Two plus two is four. Answer: 4.", "cost_usd": 0.006,
                "prompt_tokens": 8, "completion_tokens": 9, "finish_reason": "stop"}


class FakeTune:
    def __init__(self, *_args, **_kwargs):
        self.provider = FakeProvider()

    def score(self, _results):
        return [{"total_score": 0.75}]


def test_run_stops_at_budget_and_verifies_artifacts(tmp_path, monkeypatch):
    manifest = manifest_for_test("docs/benchmarks/unused")
    output = tmp_path / "fresh-run"
    monkeypatch.setattr(evaluation, "preflight", lambda *_args, **_kwargs: (manifest, output))
    monkeypatch.setattr(evaluation, "HyperTune", FakeTune)

    evaluation.run(Path("unused-manifest"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    rows = json.loads((output / "rows.json").read_text(encoding="utf-8"))
    assert summary["status"] == "BUDGET_STOP"
    assert summary["planned"] == 4
    assert summary["attempted"] == 2
    assert summary["reported_cost_usd"] == pytest.approx(0.012)
    assert all(row["correct"] and row["score"] == 0.75 for row in rows)
    assert (output / "evaluation.png").stat().st_size > 1000
    evaluation.verify(Path("unused-manifest"))

    rows[0]["score"] = 0.1
    (output / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Evidence digest mismatch"):
        evaluation.verify(Path("unused-manifest"))


def test_empty_response_still_counts_its_cost(tmp_path, monkeypatch):
    class EmptyProvider(FakeProvider):
        def generate_with_usage(self, _prompt, **_settings):
            return {"text": "", "cost_usd": 0.00002, "prompt_tokens": 30,
                    "completion_tokens": 128, "finish_reason": "length"}

    class EmptyTune(FakeTune):
        def __init__(self, *_args, **_kwargs):
            super().__init__(*_args, **_kwargs)
            self.provider = EmptyProvider()

    manifest = manifest_for_test("docs/benchmarks/unused")
    manifest["temperatures"] = [0.3]
    manifest["repeats"] = 1
    output = tmp_path / "fresh-run"
    monkeypatch.setattr(evaluation, "preflight", lambda *_args, **_kwargs: (manifest, output))
    monkeypatch.setattr(evaluation, "HyperTune", EmptyTune)

    evaluation.run(Path("unused-manifest"))
    rows = json.loads((output / "rows.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert rows[0]["status"] == "empty_response"
    assert rows[0]["finish_reason"] == "length"
    assert summary["reported_cost_usd"] == 0.00002
    assert summary["unreported_cost_possible"] is False
    evaluation.verify(Path("unused-manifest"))

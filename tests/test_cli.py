"""Regression tests for local CLI artifacts."""

import json
import stat
from argparse import Namespace

import pytest

from cli import (
    create_analysis_dashboard,
    create_hyperparameter_exploration,
    main,
    save_results_json,
)


def sample_result(score, temperature=0.5, top_p=0.9):
    return {
        "text": "A generated response.",
        "total_score": score,
        "coherence_score": score,
        "relevance_score": score,
        "complexity_score": score,
        "quality_penalty": 1.0,
        "hyperparameters": {"temperature": temperature, "top_p": top_p},
    }


def test_json_export_is_private_and_complete(tmp_path):
    destination = tmp_path / "results.json"
    args = Namespace(prompt="private prompt", provider="openai", model=None, iterations=1)

    save_results_json([sample_result(0.7)], args, destination)

    exported = json.loads(destination.read_text(encoding="utf-8"))
    assert exported["metadata"]["prompt"] == "private prompt"
    assert exported["results"][0]["total_score"] == 0.7
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600


def test_failed_json_export_preserves_previous_file(tmp_path):
    destination = tmp_path / "results.json"
    destination.write_text("previous result", encoding="utf-8")
    args = Namespace(prompt="private prompt", provider="openai", model=None, iterations=1)

    with pytest.raises(ValueError):
        save_results_json([sample_result(float("nan"))], args, destination)

    assert destination.read_text(encoding="utf-8") == "previous result"
    assert list(tmp_path.iterdir()) == [destination]


def test_charts_handle_constant_parameters(tmp_path):
    results = [sample_result(score) for score in (0.8, 0.7, 0.6)]

    dashboard = create_analysis_dashboard(results, tmp_path)
    exploration = create_hyperparameter_exploration(results, tmp_path)

    assert dashboard.is_file()
    assert exploration.is_file()


def test_list_providers_without_api_keys(monkeypatch, capsys):
    for name in (
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.argv", ["hypertune", "--list-providers"])

    main()

    output = capsys.readouterr().out
    for provider in ("OPENAI", "ANTHROPIC", "GEMINI", "OPENROUTER"):
        assert f"{provider}:" in output
    assert "Provider unavailable" not in output


def test_invalid_top_is_rejected_before_provider_setup(monkeypatch):
    monkeypatch.setattr("sys.argv", ["hypertune", "--prompt", "Hi", "--top", "0"])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 2


def test_export_records_selected_default_model(monkeypatch, tmp_path):
    class FakeTune:
        def __init__(self, *_args):
            self.provider = Namespace(model="selected-default")

        def run(self):
            return [sample_result(0.7)]

    destination = tmp_path / "results.json"
    monkeypatch.setattr("cli.HyperTune", FakeTune)
    monkeypatch.setattr("cli.print_results", lambda *_args: None)
    monkeypatch.setattr(
        "sys.argv",
        ["hypertune", "--prompt", "Hi", "--no-charts", "--output", str(destination)],
    )

    main()

    exported = json.loads(destination.read_text(encoding="utf-8"))
    assert exported["metadata"]["model"] == "selected-default"

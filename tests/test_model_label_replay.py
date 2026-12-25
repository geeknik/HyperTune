"""Regression checks for the frozen-response label correction."""

import json

from experiments import replay_model_labels as replay


def test_final_answer_parser_accepts_optional_period_only():
    assert replay.label("Answer: 323", 323) == (323, True)
    assert replay.label("Answer: 323.  ", 323) == (323, True)
    assert replay.label("Answer: 322.", 323) == (322, False)
    assert replay.label("Answer: 323. Extra prose", 323) == (None, False)


def test_every_archived_response_is_replayed_without_new_calls(tmp_path):
    raw_manifest = json.loads((replay.ROOT / "experiments/model-eval-20261225-b.json")
                              .read_text(encoding="utf-8"))
    rows = json.loads((replay.ROOT / raw_manifest["output_dir"] / "rows.json")
                      .read_text(encoding="utf-8"))
    labels = replay.replay_labels(rows, raw_manifest)

    assert len(labels) == len(rows) == 54
    assert sum(item["original_correct"] != item["corrected_correct"]
               for item in labels) == 7
    assert sum(item["corrected_correct"] for item in labels) == 54
    assert labels[0]["original_correct"] is True
    assert labels[2]["original_correct"] is False
    assert labels[0]["corrected_correct"] is True
    assert labels[2]["corrected_correct"] is True

    chart = tmp_path / "chart.png"
    replay.draw_chart(rows, labels, raw_manifest, chart)
    assert chart.stat().st_size > 1000

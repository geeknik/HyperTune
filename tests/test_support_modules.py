from unittest.mock import MagicMock

import pytest


def test_database_insert_and_query_roundtrip():
    from hypertune.database import Database

    db = Database(":memory:")
    db.insert_result("prompt", "output", 0.7, 0.9, 0.8)

    row = db.conn.execute(
        "SELECT prompt, output, temperature, top_p, score FROM results"
    ).fetchone()
    assert row == ("prompt", "output", 0.7, 0.9, 0.8)
    assert db.get_best_params("prompt") == {"temperature": 0.7, "top_p": 0.9}
    assert db.get_best_params("other prompt") is None


def test_database_best_params_uses_highest_score_and_newest_tie():
    from hypertune.database import Database

    db = Database(":memory:")
    db.insert_result("prompt", "first", 0.2, 0.8, 0.6)
    db.insert_result("other", "unrelated", 0.9, 0.9, 1.0)
    db.insert_result("prompt", "best", 0.4, 0.7, 0.9)
    db.insert_result("prompt", "newest tie", 0.5, 0.6, 0.9)
    # Older database files may contain rows written before input validation.
    db.conn.execute(
        "INSERT INTO results (prompt, output, temperature, top_p, score) VALUES (?, ?, ?, ?, ?)",
        ("prompt", "invalid old row", 0.3, 0.5, 3.0),
    )

    assert db.get_best_params("prompt") == {"temperature": 0.5, "top_p": 0.6}
    with pytest.raises(ValueError, match="prompt must contain"):
        db.get_best_params(" ")


def test_database_rejects_malformed_result_without_writing():
    from hypertune.database import Database

    db = Database(":memory:")
    with pytest.raises(ValueError, match="invalid score"):
        db.insert_result("prompt", "output", 0.7, 0.9, float("nan"))
    with pytest.raises(ValueError, match="output must contain"):
        db.insert_result("prompt", "x" * 100_001, 0.7, 0.9, 0.8)

    assert db.conn.execute("SELECT count(*) FROM results").fetchone()[0] == 0


def test_hyperpredictor_train_and_predict_delegate_to_model():
    from hypertune.predictor import HyperPredictor

    predictor = HyperPredictor()
    predictor.model = MagicMock()
    predictor.model.predict.return_value = [0.42]

    X = [[1, 2, 3], [4, 5, 6]]
    y = [0.1, 0.2]
    predictor.train(X, y)
    result = predictor.predict([[7, 8, 9]])

    predictor.model.fit.assert_called_once_with(X, y)
    predictor.model.predict.assert_called_once_with([[7, 8, 9]])
    assert result == [0.42]


def test_ensure_nltk_resources_raises_for_unsupported_resource():
    from hypertune import nltk_utils

    with pytest.raises(ValueError, match="Unsupported NLTK resource"):
        nltk_utils.ensure_nltk_resources(("unsupported_resource",))


def test_ensure_nltk_resources_raises_for_missing_resources(monkeypatch):
    from hypertune import nltk_utils

    nltk_utils._VALIDATED_RESOURCES.clear()

    def always_missing(_path):
        raise LookupError("missing")

    monkeypatch.setattr(nltk_utils.nltk.data, "find", always_missing)

    with pytest.raises(RuntimeError, match="Missing NLTK resources: punkt"):
        nltk_utils.ensure_nltk_resources(("punkt",))


def test_ensure_nltk_resources_caches_successful_checks(monkeypatch):
    from hypertune import nltk_utils

    nltk_utils._VALIDATED_RESOURCES.clear()
    calls = []

    def fake_find(path):
        calls.append(path)
        return True

    monkeypatch.setattr(nltk_utils.nltk.data, "find", fake_find)

    nltk_utils.ensure_nltk_resources(("punkt",))
    nltk_utils.ensure_nltk_resources(("punkt",))

    assert calls == ["tokenizers/punkt"]

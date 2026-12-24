import pytest
from unittest.mock import patch, MagicMock
import numpy as np


class TestHyperTune:
    @pytest.mark.parametrize(
        ("prompt", "iterations"),
        [
            ("", 1),
            ("   ", 1),
            (None, 1),
            ("x" * 10_001, 1),
            ("valid", 0),
            ("valid", -1),
            ("valid", True),
            ("valid", 1.5),
            ("valid", 1_001),
        ],
    )
    @patch("hypertune.core.ProviderFactory")
    def test_rejects_invalid_input_before_provider_creation(
        self, mock_factory, prompt, iterations
    ):
        from hypertune.core import HyperTune

        with pytest.raises(ValueError):
            HyperTune(prompt, iterations)
        mock_factory.create_provider.assert_not_called()

    @patch("hypertune.core.ProviderFactory")
    def test_init_default_provider(self, mock_factory):
        mock_provider = MagicMock()
        mock_factory.create_provider.return_value = mock_provider

        from hypertune.core import HyperTune

        ht = HyperTune("Test prompt", iterations=5)

        assert ht.prompt == "Test prompt"
        assert ht.iterations == 5
        mock_factory.create_provider.assert_called_once_with("openai", None)

    @patch("hypertune.core.ProviderFactory")
    def test_init_custom_provider(self, mock_factory):
        mock_provider = MagicMock()
        mock_factory.create_provider.return_value = mock_provider

        from hypertune.core import HyperTune

        ht = HyperTune(
            "Test", iterations=3, provider="anthropic", model="claude-3-haiku"
        )

        mock_factory.create_provider.assert_called_once_with(
            "anthropic", "claude-3-haiku"
        )

    @patch("hypertune.core.ProviderFactory")
    def test_generate(self, mock_factory):
        mock_provider = MagicMock()
        mock_provider.get_parameter_ranges.return_value = {
            "temperature": {"min": 0.0, "max": 1.0},
            "top_p": {"min": 0.0, "max": 1.0},
            "max_tokens": {"min": 1, "max": 4096},
        }
        mock_provider.generate.return_value = "Generated response"
        mock_factory.create_provider.return_value = mock_provider

        from hypertune.core import HyperTune

        ht = HyperTune("Test prompt", iterations=3)
        results = ht.generate()

        assert len(results) == 3
        assert all(r["text"] == "Generated response" for r in results)
        assert all("hyperparameters" in r for r in results)

    @patch("hypertune.core.ProviderFactory")
    def test_generate_handles_errors(self, mock_factory, caplog):
        mock_provider = MagicMock()
        mock_provider.get_parameter_ranges.return_value = {
            "temperature": {"min": 0.0, "max": 1.0},
        }
        mock_provider.generate.side_effect = Exception("sensitive prompt and token")
        mock_factory.create_provider.return_value = mock_provider

        from hypertune.core import HyperTune

        ht = HyperTune("Test", iterations=2)
        results = ht.generate()

        assert len(results) == 0
        assert "sensitive prompt and token" not in caplog.text
        assert "Exception" in caplog.text

    @pytest.mark.parametrize("response", [None, "", "   ", "x" * 100_001])
    @patch("hypertune.core.ProviderFactory")
    def test_generate_discards_invalid_provider_response(self, mock_factory, response):
        from hypertune.core import HyperTune

        mock_provider = mock_factory.create_provider.return_value
        mock_provider.get_parameter_ranges.return_value = {}
        mock_provider.generate.return_value = response

        assert HyperTune("Test", iterations=1).generate() == []

    @patch("hypertune.core.ProviderFactory")
    def test_evaluate_coherence_single_sentence(self, mock_factory):
        mock_factory.create_provider.return_value = MagicMock()

        from hypertune.core import HyperTune

        ht = HyperTune("Test", iterations=1)
        score = ht.evaluate_coherence("Single sentence.")

        assert score == 1.0

    @patch("hypertune.core.ProviderFactory")
    def test_evaluate_coherence_multiple_sentences(self, mock_factory):
        mock_factory.create_provider.return_value = MagicMock()

        from hypertune.core import HyperTune

        ht = HyperTune("Test", iterations=1)
        text = "Machine learning is a field of AI. It uses algorithms to learn patterns. Deep learning is a subset of machine learning."
        score = ht.evaluate_coherence(text)

        assert 0 <= score <= 1

    @patch("hypertune.core.ProviderFactory")
    @patch("hypertune.core.get_embedding_model")
    @patch("hypertune.core.sent_tokenize")
    @patch("hypertune.core.ensure_nltk_resources")
    def test_evaluate_coherence_matches_pairwise_cosine(
        self, _resources, mock_sentences, mock_model, mock_factory
    ):
        from sklearn.metrics.pairwise import cosine_similarity
        from hypertune.core import HyperTune

        mock_factory.create_provider.return_value = MagicMock()
        mock_sentences.return_value = ["one", "two", "three", "four"]
        embeddings = np.array(
            [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]
        )
        mock_model.return_value.encode.return_value = embeddings
        expected = np.mean(
            [
                cosine_similarity([left], [right])[0][0]
                for left, right in zip(embeddings[:-1], embeddings[1:])
            ]
        )

        ht = HyperTune("Test", iterations=1)
        assert ht.evaluate_coherence("Multiple sentences.") == pytest.approx(
            ht._calibrate_coherence(expected)
        )

    @patch("hypertune.core.ProviderFactory")
    def test_evaluate_coherence_stripped_empty_text(self, mock_factory):
        from hypertune.core import HyperTune

        mock_factory.create_provider.return_value = MagicMock()
        tune = HyperTune("Test", iterations=1)
        assert tune.evaluate_coherence("https://example.com") == 0.0

    @patch("hypertune.core.ProviderFactory")
    def test_evaluate_relevance_stripped_empty_text(self, mock_factory):
        from hypertune.core import HyperTune

        mock_factory.create_provider.return_value = MagicMock()
        tune = HyperTune("Test", iterations=1)
        assert tune.evaluate_relevance("https://example.com", "Test") == 0.0

    @patch("hypertune.core.ProviderFactory")
    def test_evaluate_relevance(self, mock_factory):
        mock_factory.create_provider.return_value = MagicMock()

        from hypertune.core import HyperTune

        ht = HyperTune("machine learning", iterations=1)

        relevant_text = "Machine learning is a method of data analysis."
        irrelevant_text = "The weather today is sunny and warm."

        relevant_score = ht.evaluate_relevance(relevant_text, "machine learning")
        irrelevant_score = ht.evaluate_relevance(irrelevant_text, "machine learning")

        assert relevant_score > irrelevant_score

    @patch("hypertune.core.ProviderFactory")
    def test_evaluate_complexity(self, mock_factory):
        mock_factory.create_provider.return_value = MagicMock()

        from hypertune.core import HyperTune

        ht = HyperTune("Test", iterations=1)

        simple_text = "This is a test. It is short."
        complex_text = "The implementation of sophisticated algorithms necessitates comprehensive understanding of computational paradigms and mathematical foundations."

        simple_score = ht.evaluate_complexity(simple_text)
        complex_score = ht.evaluate_complexity(complex_text)

        assert 0 <= simple_score <= 1
        assert 0 <= complex_score <= 1

    @patch("hypertune.core.ProviderFactory")
    def test_score_results(self, mock_factory):
        mock_factory.create_provider.return_value = MagicMock()

        from hypertune.core import HyperTune

        ht = HyperTune("machine learning", iterations=1)

        results = [
            {
                "text": "Machine learning uses algorithms. It learns from data.",
                "hyperparameters": {"temp": 0.7},
            },
            {
                "text": "Dogs are great pets. They are loyal.",
                "hyperparameters": {"temp": 0.5},
            },
        ]

        scored = ht.score(results)

        assert len(scored) == 2
        assert all("total_score" in r for r in scored)
        assert all("coherence_score" in r for r in scored)
        assert all("relevance_score" in r for r in scored)
        assert all("complexity_score" in r for r in scored)
        assert scored[0]["total_score"] >= scored[1]["total_score"]

    @patch("hypertune.core.ProviderFactory")
    def test_run_end_to_end(self, mock_factory):
        mock_provider = MagicMock()
        mock_provider.get_parameter_ranges.return_value = {
            "temperature": {"min": 0.0, "max": 1.0},
            "top_p": {"min": 0.0, "max": 1.0},
            "max_tokens": {"min": 1, "max": 1024},
        }
        mock_provider.generate.return_value = (
            "Test response with multiple sentences. This helps with scoring."
        )
        mock_factory.create_provider.return_value = mock_provider

        from hypertune.core import HyperTune

        ht = HyperTune("Test prompt", iterations=2)
        results = ht.run()

        assert len(results) == 2
        assert results[0]["total_score"] >= results[1]["total_score"]

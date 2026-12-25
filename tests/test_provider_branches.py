from unittest.mock import MagicMock, patch

import pytest


class TestProviderBranchCoverage:
    @pytest.fixture(autouse=True)
    def supported_openrouter_parameters(self):
        names = {"temperature", "top_p", "max_tokens", "frequency_penalty",
                 "presence_penalty", "top_k", "repetition_penalty", "min_p", "top_a"}
        with patch("hypertune.providers.openrouter_provider.OpenRouterProvider._fetch_supported_parameters",
                   return_value=names):
            yield

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_openai_presence_penalty_validation_paths(self, _mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(model="gpt-4.1")

        valid = provider._validate_provider_specific_params(presence_penalty=1.5)
        assert valid["presence_penalty"] == 1.5

        with pytest.raises(ValueError, match="Invalid presence_penalty"):
            provider._validate_provider_specific_params(presence_penalty=3.0)

        with pytest.raises(ValueError, match="Invalid frequency_penalty"):
            provider.validate_hyperparameters(frequency_penalty=float("nan"))

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_openai_empty_text_is_error(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        mock_openai.return_value.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content=None))
        ]
        with pytest.raises(RuntimeError, match="OpenAI API error"):
            OpenAIProvider().generate("test")

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_openrouter_non_temperature_error_is_wrapped(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("network failed")
        mock_openai.return_value = mock_client

        provider = OpenRouterProvider()
        with pytest.raises(RuntimeError, match="OpenRouter API error"):
            provider.generate("test prompt")

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_openrouter_frequency_and_presence_validation_paths(self, _mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()

        valid = provider._validate_provider_specific_params(
            frequency_penalty=0.5, presence_penalty=0.25
        )
        assert valid["frequency_penalty"] == 0.5
        assert valid["presence_penalty"] == 0.25

        with pytest.raises(ValueError, match="Invalid frequency_penalty"):
            provider._validate_provider_specific_params(frequency_penalty=5.0)
        with pytest.raises(ValueError, match="Invalid presence_penalty"):
            provider._validate_provider_specific_params(presence_penalty=-3.0)

        with pytest.raises(ValueError, match="Invalid top_k"):
            provider.validate_hyperparameters(top_k=101)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_openrouter_empty_text_is_error(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        mock_openai.return_value.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content=""))
        ]
        with pytest.raises(RuntimeError, match="OpenRouter API error"):
            OpenRouterProvider().generate("test")

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    @patch("hypertune.providers.anthropic_provider.Anthropic")
    def test_anthropic_generate_error_is_wrapped(self, mock_anthropic):
        from hypertune.providers.anthropic_provider import AnthropicProvider

        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("provider error")
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider()
        with pytest.raises(RuntimeError, match="Anthropic API error"):
            provider.generate("test")

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    @patch("hypertune.providers.anthropic_provider.Anthropic")
    def test_anthropic_parameter_ranges_omit_unsupported_sampling(self, _mock_anthropic):
        from hypertune.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider()
        ranges = provider.get_parameter_ranges()
        assert "temperature" not in ranges
        assert "top_p" not in ranges
        assert "max_tokens" in ranges
        with pytest.raises(ValueError, match="Unknown hyperparameter"):
            provider.validate_hyperparameters(temperature=0.5)

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    @patch("hypertune.providers.anthropic_provider.Anthropic")
    def test_anthropic_collects_text_blocks_without_sampling_params(self, mock_anthropic):
        from hypertune.providers.anthropic_provider import AnthropicProvider

        response = mock_anthropic.return_value.messages.create.return_value
        response.content = [MagicMock(text=None), MagicMock(text="one"), MagicMock(text="two")]
        assert AnthropicProvider().generate("test") == "onetwo"
        request = mock_anthropic.return_value.messages.create.call_args.kwargs
        assert "temperature" not in request
        assert "top_p" not in request

    @pytest.mark.parametrize("prompt", [None, " ", "x" * 10_001])
    def test_direct_provider_generate_rejects_bad_prompt(self, prompt):
        from hypertune.providers import (
            AnthropicProvider, GeminiProvider, OpenAIProvider, OpenRouterProvider,
        )

        for provider_class in (
            AnthropicProvider, GeminiProvider, OpenAIProvider, OpenRouterProvider,
        ):
            provider = provider_class(_metadata_only=True)
            with pytest.raises(ValueError, match="prompt must contain"):
                provider.generate(prompt)

    def test_anthropic_import_error_when_package_unavailable(self):
        from hypertune.providers import anthropic_provider

        with patch.object(anthropic_provider, "ANTHROPIC_AVAILABLE", False):
            with pytest.raises(ImportError, match="anthropic package is required"):
                anthropic_provider.AnthropicProvider()

    @patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"})
    @patch("hypertune.providers.gemini_provider.types")
    @patch("hypertune.providers.gemini_provider.genai")
    def test_gemini_generate_success_path(self, mock_genai, mock_types):
        from hypertune.providers import gemini_provider

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Gemini response"
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client
        mock_types.GenerateContentConfig.return_value = MagicMock()

        with patch.object(gemini_provider, "GOOGLE_AI_AVAILABLE", True):
            provider = gemini_provider.GeminiProvider()
            result = provider.generate("test", temperature=0.4, top_k=10, max_tokens=128)

        assert result == "Gemini response"
        mock_types.GenerateContentConfig.assert_called_once()
        mock_client.models.generate_content.assert_called_once()

    @patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"})
    @patch("hypertune.providers.gemini_provider.types")
    @patch("hypertune.providers.gemini_provider.genai")
    def test_gemini_empty_text_is_error(self, mock_genai, _mock_types):
        from hypertune.providers import gemini_provider

        mock_genai.Client.return_value.models.generate_content.return_value.text = None
        with patch.object(gemini_provider, "GOOGLE_AI_AVAILABLE", True):
            with pytest.raises(RuntimeError, match="Google Gemini API error"):
                gemini_provider.GeminiProvider().generate("test")

    @patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"})
    @patch("hypertune.providers.gemini_provider.types")
    @patch("hypertune.providers.gemini_provider.genai")
    def test_gemini_generate_error_is_wrapped(self, mock_genai, mock_types):
        from hypertune.providers import gemini_provider

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("provider error")
        mock_genai.Client.return_value = mock_client
        mock_types.GenerateContentConfig.return_value = MagicMock()

        with patch.object(gemini_provider, "GOOGLE_AI_AVAILABLE", True):
            provider = gemini_provider.GeminiProvider()
            with pytest.raises(RuntimeError, match="Google Gemini API error"):
                provider.generate("test")

    def test_gemini_import_error_when_package_unavailable(self):
        from hypertune.providers import gemini_provider

        with patch.object(gemini_provider, "GOOGLE_AI_AVAILABLE", False):
            with pytest.raises(ImportError, match="google-genai package is required"):
                gemini_provider.GeminiProvider()

    def test_gemini_missing_api_key_raises(self):
        from hypertune.providers import gemini_provider

        with patch.object(gemini_provider, "GOOGLE_AI_AVAILABLE", True):
            with patch.dict("os.environ", {}, clear=True):
                with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
                    gemini_provider.GeminiProvider()

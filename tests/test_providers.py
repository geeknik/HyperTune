import os
from unittest.mock import patch, MagicMock

import pytest


class TestOpenAIProvider:
    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_init_default_model(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider()
        assert provider.model == "gpt-6-luna"
        assert mock_openai.call_args.kwargs == {"timeout": 30.0, "max_retries": 0}

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_init_custom_model(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(model="gpt-3.5-turbo")
        assert provider.model == "gpt-3.5-turbo"

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_generate(self, mock_openai):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Test response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider()
        result = provider.generate("Test prompt", temperature=0.7)

        assert result == "Test response"
        mock_client.chat.completions.create.assert_called_once()
        request = mock_client.chat.completions.create.call_args.kwargs
        assert request["model"] == "gpt-6-luna"
        assert request["reasoning_effort"] == "none"
        assert request["temperature"] == 0.7
        assert request["max_completion_tokens"] == 1024
        assert "max_tokens" not in request
        assert "frequency_penalty" not in request

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_generate_api_error(self, mock_openai):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        mock_openai.return_value = mock_client

        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider()

        with pytest.raises(RuntimeError, match="OpenAI API error"):
            provider.generate("Test prompt")

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_get_available_models(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider()
        models = provider.get_available_models()
        assert models == ["gpt-6-luna", "gpt-5.6-sol", "gpt-6-astra"]

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_get_parameter_ranges(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider()
        ranges = provider.get_parameter_ranges()
        assert set(ranges) == {"temperature", "top_p", "max_tokens"}
        with pytest.raises(ValueError, match="Unknown hyperparameter"):
            provider.validate_hyperparameters(frequency_penalty=0.1)

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_legacy_model_retains_sampling_controls(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(model="gpt-4.1")
        assert "frequency_penalty" in provider.get_parameter_ranges()
        mock_openai.return_value.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="legacy response"))
        ]
        assert provider.generate("test", frequency_penalty=0.2) == "legacy response"
        request = mock_openai.return_value.chat.completions.create.call_args.kwargs
        assert request["max_tokens"] == 1024
        assert "max_completion_tokens" not in request

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_sol_samples_without_reasoning(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(model="gpt-5.6-sol")
        mock_openai.return_value.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="Sol response"))
        ]
        assert provider.generate("test", top_p=0.8, max_tokens=128) == "Sol response"
        request = mock_openai.return_value.chat.completions.create.call_args.kwargs
        assert request["reasoning_effort"] == "none"
        assert request["top_p"] == 0.8
        assert request["max_completion_tokens"] == 128

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_astra_uses_reasoning_safe_request(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(model="gpt-6-astra")
        assert set(provider.get_parameter_ranges()) == {"max_tokens"}
        with pytest.raises(ValueError, match="Unknown hyperparameter"):
            provider.generate("test", temperature=0.5)
        mock_openai.return_value.chat.completions.create.assert_not_called()
        mock_openai.return_value.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="Astra response"))
        ]
        assert provider.generate("test", max_tokens=256) == "Astra response"
        request = mock_openai.return_value.chat.completions.create.call_args.kwargs
        assert request["max_completion_tokens"] == 256
        assert "reasoning_effort" not in request
        assert "temperature" not in request
        assert "top_p" not in request

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_validate_frequency_penalty_valid(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider()
        result = provider._validate_provider_specific_params(frequency_penalty=1.0)
        assert result["frequency_penalty"] == 1.0

    @patch("hypertune.providers.openai_provider.OpenAI")
    def test_validate_frequency_penalty_invalid(self, mock_openai):
        from hypertune.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider()
        with pytest.raises(ValueError, match="Invalid frequency_penalty"):
            provider._validate_provider_specific_params(frequency_penalty=5.0)


class TestOpenRouterProvider:
    @pytest.fixture(autouse=True)
    def supported_parameters(self):
        names = {"temperature", "top_p", "max_tokens", "frequency_penalty",
                 "presence_penalty", "top_k", "repetition_penalty", "min_p", "top_a"}
        with patch("hypertune.providers.openrouter_provider.OpenRouterProvider._fetch_supported_parameters",
                   return_value=names):
            yield

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_init_default_model(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        assert provider.model == "anthropic/claude-sonnet-4.5"
        assert mock_openai.call_args.kwargs["timeout"] == 30.0
        assert mock_openai.call_args.kwargs["max_retries"] == 0

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_get_available_models(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        models = provider.get_available_models()
        assert len(models) > 0
        assert any("openai" in m for m in models)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_generate(self, mock_openai):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "OpenRouter response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        result = provider.generate("Test prompt")

        assert result == "OpenRouter response"

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_generate_with_usage(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        response = mock_openai.return_value.chat.completions.create.return_value
        response.choices[0].message.content = "Audited response"
        response.choices[0].finish_reason = "stop"
        response.usage.cost = 0.000012
        response.usage.prompt_tokens = 24
        response.usage.completion_tokens = 12

        record = OpenRouterProvider().generate_with_usage("Test prompt", max_tokens=128)
        assert record == {
            "text": "Audited response", "cost_usd": 0.000012,
            "prompt_tokens": 24, "completion_tokens": 12,
            "finish_reason": "stop",
        }
        request = mock_openai.return_value.chat.completions.create.call_args.kwargs
        assert request["max_tokens"] == 128
        assert request["extra_body"]["provider"] == {"require_parameters": True}

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_audited_reasoning_is_explicit_and_validated(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        response = mock_openai.return_value.chat.completions.create.return_value
        response.choices[0].message.content = "Answer: 4"
        response.usage.cost = 0.0
        response.usage.prompt_tokens = 8
        response.usage.completion_tokens = 9
        provider = OpenRouterProvider()
        provider._fetch_supported_parameters = MagicMock(
            return_value={"temperature", "max_tokens", "reasoning"}
        )
        provider.generate_with_usage("Test prompt", reasoning_effort="low", max_tokens=512)
        request = mock_openai.return_value.chat.completions.create.call_args.kwargs
        assert request["extra_body"]["reasoning"] == {"effort": "low"}
        with pytest.raises(ValueError, match="Unsupported reasoning effort"):
            provider.generate_with_usage("Test prompt", reasoning_effort="high")
        mock_openai.return_value.chat.completions.create.assert_called_once()

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_audited_empty_response_keeps_usage(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        response = mock_openai.return_value.chat.completions.create.return_value
        response.choices[0].message.content = None
        response.choices[0].finish_reason = "length"
        response.usage.cost = 0.00002
        response.usage.prompt_tokens = 30
        response.usage.completion_tokens = 128
        record = OpenRouterProvider().generate_with_usage("Test prompt")
        assert record["text"] == ""
        assert record["finish_reason"] == "length"
        assert record["cost_usd"] == 0.00002

    @pytest.mark.parametrize("cost", [None, -0.1, float("nan"), "0.01"])
    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_generate_with_usage_rejects_bad_cost(self, mock_openai, cost):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        response = mock_openai.return_value.chat.completions.create.return_value
        response.choices[0].message.content = "Audited response"
        response.usage.cost = cost
        response.usage.prompt_tokens = 24
        response.usage.completion_tokens = 12
        with pytest.raises(RuntimeError, match="OpenRouter API error"):
            OpenRouterProvider().generate_with_usage("Test prompt")

    def test_missing_api_key_raises(self):
        with patch.dict("os.environ", {}, clear=True):
            from hypertune.providers.openrouter_provider import OpenRouterProvider

            with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
                OpenRouterProvider()

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_get_parameter_ranges_includes_new_params(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        ranges = provider.get_parameter_ranges()
        assert "top_k" in ranges
        assert "repetition_penalty" in ranges
        assert "min_p" in ranges
        assert "top_a" in ranges

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_top_k_valid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        result = provider._validate_provider_specific_params(top_k=50)
        assert result["top_k"] == 50

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_top_k_invalid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        with pytest.raises(ValueError, match="Invalid top_k"):
            provider._validate_provider_specific_params(top_k=-5)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_repetition_penalty_valid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        result = provider._validate_provider_specific_params(repetition_penalty=1.5)
        assert result["repetition_penalty"] == 1.5

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_repetition_penalty_invalid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        with pytest.raises(ValueError, match="Invalid repetition_penalty"):
            provider._validate_provider_specific_params(repetition_penalty=3.0)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_min_p_valid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        result = provider._validate_provider_specific_params(min_p=0.1)
        assert result["min_p"] == 0.1

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_min_p_invalid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        with pytest.raises(ValueError, match="Invalid min_p"):
            provider._validate_provider_specific_params(min_p=1.5)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_top_a_valid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        result = provider._validate_provider_specific_params(top_a=0.5)
        assert result["top_a"] == 0.5

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_validate_top_a_invalid(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        with pytest.raises(ValueError, match="Invalid top_a"):
            provider._validate_provider_specific_params(top_a=-0.1)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_generate_with_extra_params(self, mock_openai):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        provider.generate(
            "Test", top_k=50, min_p=0.1, repetition_penalty=1.2, top_a=0.3
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["extra_body"]["top_k"] == 50
        assert call_kwargs["extra_body"]["min_p"] == 0.1
        assert call_kwargs["extra_body"]["repetition_penalty"] == 1.2
        assert call_kwargs["extra_body"]["top_a"] == 0.3

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_temperature_error_does_not_change_tested_value(self, mock_openai):
        mock_client = MagicMock()

        error_msg = (
            'Error code: 400 - {"error":{"message":"Provider returned error",'
            '"metadata":{"raw":"{\\"error\\":{\\"param\\":\\"temperature must be '
            'within [0, 1.5]\\"}}","provider_name":"Xiaomi"}}}'
        )
        mock_client.chat.completions.create.side_effect = Exception(error_msg)
        mock_openai.return_value = mock_client

        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider()
        with pytest.raises(RuntimeError, match="OpenRouter API error"):
            provider.generate("Test", temperature=1.8)
        mock_client.chat.completions.create.assert_called_once()
        assert mock_client.chat.completions.create.call_args.kwargs["temperature"] == 1.8

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_model_parameters_filter_ranges_and_request(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        mock_openai.return_value.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="response"))
        ]
        provider = OpenRouterProvider(model="tencent/hy4.1-flash")
        provider._fetch_supported_parameters = MagicMock(
            return_value={"top_p", "max_tokens", "frequency_penalty"}
        )
        assert set(provider.get_parameter_ranges()) == {
            "top_p", "max_tokens", "frequency_penalty"
        }
        assert provider.generate("test", top_p=0.8) == "response"
        provider._fetch_supported_parameters.assert_called_once()
        request = mock_openai.return_value.chat.completions.create.call_args.kwargs
        assert request["max_tokens"] == 1024
        assert request["top_p"] == 0.8
        assert "temperature" not in request
        assert "presence_penalty" not in request
        assert request["extra_body"]["provider"] == {"require_parameters": True}
        with pytest.raises(ValueError, match="Unknown hyperparameter"):
            provider.generate("test", temperature=0.5)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_mistral_reasoning_excludes_conflicting_settings(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider(model="mistralai/mistral-5-nano")
        provider._fetch_supported_parameters = MagicMock(return_value={
            "top_p", "max_tokens", "frequency_penalty", "presence_penalty"
        })
        assert set(provider.get_parameter_ranges()) == {"max_tokens"}
        with pytest.raises(ValueError, match="Unknown hyperparameter"):
            provider.generate("test", top_p=0.8)
        mock_openai.return_value.chat.completions.create.assert_not_called()

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_model_without_token_cap_rejected(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider(model="author/model")
        provider._fetch_supported_parameters = MagicMock(return_value={"top_p"})
        with pytest.raises(ValueError, match="max_tokens support"):
            provider.generate("test")
        mock_openai.return_value.chat.completions.create.assert_not_called()

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("hypertune.providers.openrouter_provider.OpenAI")
    def test_batch_model_rejected_before_request(self, mock_openai):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        with pytest.raises(ValueError, match="Batch API"):
            OpenRouterProvider(model="qwen/qwen4-35b-a3b:batch").generate("test")
        mock_openai.return_value.chat.completions.create.assert_not_called()


class TestOpenRouterMetadata:
    @patch("hypertune.providers.openrouter_provider.urlopen")
    def test_loads_bounded_matching_model_record(self, mock_urlopen):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        mock_urlopen.return_value.__enter__.return_value.read.return_value = (
            b'{"data":{"id":"author/model:free",'
            b'"supported_parameters":["max_tokens","top_p"]}}'
        )
        provider = OpenRouterProvider(model="author/model:free", _metadata_only=True)
        assert provider._fetch_supported_parameters() == {"max_tokens", "top_p"}
        mock_urlopen.assert_called_once_with(
            "https://openrouter.ai/api/v1/model/author/model%3Afree", timeout=8
        )

    @pytest.mark.parametrize("payload", [
        b'{"data":{"id":"other/model","supported_parameters":["max_tokens"]}}',
        b'{"data":{"id":"author/model","supported_parameters":null}}',
        b'x' * 262145,
    ])
    @patch("hypertune.providers.openrouter_provider.urlopen")
    def test_rejects_bad_metadata(self, mock_urlopen, payload):
        from hypertune.providers.openrouter_provider import OpenRouterProvider

        mock_urlopen.return_value.__enter__.return_value.read.return_value = payload
        provider = OpenRouterProvider(model="author/model", _metadata_only=True)
        with pytest.raises(RuntimeError, match="model metadata unavailable"):
            provider._fetch_supported_parameters()


class TestAnthropicProvider:
    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    @patch("hypertune.providers.anthropic_provider.Anthropic")
    def test_init_default_model(self, mock_anthropic):
        from hypertune.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider()
        assert provider.model == "claude-sonnet-4.5"

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    @patch("hypertune.providers.anthropic_provider.Anthropic")
    def test_get_available_models(self, mock_anthropic):
        from hypertune.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider()
        models = provider.get_available_models()
        assert any("claude" in m for m in models)

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    @patch("hypertune.providers.anthropic_provider.Anthropic")
    def test_generate(self, mock_anthropic):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = "Anthropic response"
        mock_client.messages.create.return_value = mock_response
        mock_anthropic.return_value = mock_client

        from hypertune.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider()
        result = provider.generate("Test prompt")

        assert result == "Anthropic response"

    def test_missing_api_key_raises(self):
        with patch.dict("os.environ", {}, clear=True):
            from hypertune.providers.anthropic_provider import AnthropicProvider

            with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
                AnthropicProvider()


class TestGeminiProvider:
    @pytest.fixture(autouse=True)
    def setup_gemini_mock(self):
        self.mock_genai = MagicMock()
        self.mock_genai.GenerativeModel.return_value = MagicMock()
        self.mock_genai.types.GenerationConfig.return_value = MagicMock()

    def test_get_default_model(self):
        from hypertune.providers.gemini_provider import GeminiProvider

        assert GeminiProvider.get_default_model(None) == "gemini-2.5-pro"

    def test_get_available_models_static(self):
        from hypertune.providers.gemini_provider import GeminiProvider

        provider_class = GeminiProvider
        instance = MagicMock(spec=GeminiProvider)
        models = GeminiProvider.get_available_models(instance)
        assert any("gemini" in m for m in models)

    def test_get_parameter_ranges_includes_top_k(self):
        from hypertune.providers.gemini_provider import GeminiProvider

        instance = MagicMock(spec=GeminiProvider)
        instance.get_parameter_ranges = GeminiProvider.get_parameter_ranges
        ranges = GeminiProvider.get_parameter_ranges(instance)
        assert "top_k" in ranges

    def test_validate_top_k_valid(self):
        from hypertune.providers.gemini_provider import GeminiProvider

        instance = MagicMock(spec=GeminiProvider)
        result = GeminiProvider._validate_provider_specific_params(instance, top_k=20)
        assert result["top_k"] == 20

    def test_validate_top_k_invalid(self):
        from hypertune.providers.gemini_provider import GeminiProvider

        instance = MagicMock(spec=GeminiProvider)
        with pytest.raises(ValueError, match="Invalid top_k"):
            GeminiProvider._validate_provider_specific_params(instance, top_k=100)

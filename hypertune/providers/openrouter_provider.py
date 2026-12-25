"""OpenRouter provider for HyperTune."""

import json
import logging
import math
import os
from typing import Any, Dict, List, Optional, Set
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

from openai import OpenAI

from .base import BaseProvider

logger = logging.getLogger(__name__)

# The model advertises these controls, but its active reasoning mode rejects
# nondefault values. Do not sample settings the provider cannot apply.
MODEL_PARAMETER_EXCLUSIONS = {
    "mistralai/mistral-5-nano": {"top_p", "frequency_penalty", "presence_penalty"},
}


class OpenRouterProvider(BaseProvider):
    """
    OpenRouter provider - provides access to hundreds of LLM models
    """

    def __init__(self, model: str = None, *, _metadata_only: bool = False):
        """
        Initialize OpenRouter provider

        Args:
            model: Model to use (default: anthropic/claude-sonnet-4.5)
        """
        super().__init__(model)
        self._metadata_only = _metadata_only
        self._supported_parameters: Optional[Set[str]] = None
        if _metadata_only:
            self.client = None
            return
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=30.0,
            max_retries=0,
            default_headers={
                "HTTP-Referer": "https://github.com/geeknik/HyperTune",
                "X-Title": "HyperTune",
            },
        )

    def generate(self, prompt: str, **hyperparameters) -> str:
        """
        Generate response using OpenRouter API

        Args:
            prompt: Input prompt
            **hyperparameters: Generation parameters

        Returns:
            Generated text response
        """
        return self._generate(prompt, False, **hyperparameters)

    def generate_with_usage(
        self, prompt: str, *, reasoning_effort: Optional[str] = None, **hyperparameters
    ) -> Dict[str, Any]:
        """Generate text and return provider-reported usage for audited runs."""
        return self._generate(prompt, True, audit_reasoning_effort=reasoning_effort,
                              **hyperparameters)

    def _generate(self, prompt: str, include_usage: bool, *,
                  audit_reasoning_effort: Optional[str] = None, **hyperparameters):
        self.validate_prompt(prompt)
        validated_params = self.validate_hyperparameters(**hyperparameters)

        extra_body = {}
        if "top_k" in validated_params:
            extra_body["top_k"] = validated_params["top_k"]
        if "repetition_penalty" in validated_params:
            extra_body["repetition_penalty"] = validated_params["repetition_penalty"]
        if "min_p" in validated_params:
            extra_body["min_p"] = validated_params["min_p"]
        if "top_a" in validated_params:
            extra_body["top_a"] = validated_params["top_a"]
        if audit_reasoning_effort is not None:
            if audit_reasoning_effort != "low" or "reasoning" not in (self._supported_parameters or set()):
                raise ValueError("Unsupported reasoning effort for audited request")
            extra_body["reasoning"] = {"effort": audit_reasoning_effort}

        return self._call_api(prompt, validated_params, extra_body, include_usage)

    def _call_api(
        self,
        prompt: str,
        validated_params: Dict[str, Any],
        extra_body: Dict[str, Any],
        include_usage: bool,
    ):
        try:
            request = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": validated_params.get("max_tokens", 1024),
                "extra_body": {**extra_body, "provider": {"require_parameters": True}},
            }
            for name in ("temperature", "top_p", "frequency_penalty", "presence_penalty"):
                if name in validated_params:
                    request[name] = validated_params[name]
            response = self.client.chat.completions.create(**request)
            text = response.choices[0].message.content
            if not include_usage:
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Provider returned no text")
                return text
            if text is None:
                text = ""
            if not isinstance(text, str):
                raise ValueError("Provider returned invalid content")
            usage = response.usage
            cost = getattr(usage, "cost", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            if (isinstance(cost, bool) or not isinstance(cost, (int, float))
                    or not math.isfinite(cost) or cost < 0
                    or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                           for value in (prompt_tokens, completion_tokens))):
                raise ValueError("Provider usage unavailable")
            return {
                "text": text,
                "cost_usd": cost,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "finish_reason": response.choices[0].finish_reason,
            }
        except Exception as exc:
            logger.error("OpenRouter API request failed (%s)", type(exc).__name__)
            raise RuntimeError("OpenRouter API error") from None

    def get_default_model(self) -> str:
        """
        Get default OpenRouter model

        Returns:
            Default model name
        """
        return "anthropic/claude-sonnet-4.5"

    def get_available_models(self) -> List[str]:
        """
        Get list of popular OpenRouter models
        Note: OpenRouter has hundreds of models, this is a curated list

        Returns:
            List of model names
        """
        return [
            # Anthropic models
            "anthropic/claude-opus-4.5",
            "anthropic/claude-sonnet-4.5",
            "anthropic/claude-haiku-4.5",
            "anthropic/claude-3.5-sonnet",
            # OpenAI models
            "openai/gpt-5.2",
            "openai/gpt-5.2-pro",
            "openai/gpt-5",
            "openai/gpt-5-mini",
            "openai/gpt-5-nano",
            "openai/gpt-4.1",
            "openai/gpt-4o",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            # Google models
            "google/gemini-3-pro",
            "google/gemini-3-flash",
            "google/gemini-2.5-pro",
            "google/gemini-2.5-flash",
            # Meta models
            "meta-llama/llama-4-405b-instruct",
            "meta-llama/llama-4-70b-instruct",
            "meta-llama/llama-3.1-405b-instruct",
            # Mistral models
            "mistralai/mistral-large-2",
            "mistralai/mistral-medium-2",
            "mistralai/codestral",
            # Other popular models
            "cohere/command-r-plus-2",
            "perplexity/sonar-pro",
            "qwen/qwen-3-72b-instruct",
            "deepseek/deepseek-r1",
        ]

    def _validate_provider_specific_params(self, **hyperparameters) -> Dict[str, Any]:
        """
        Validate OpenRouter-specific parameters (same as OpenAI)

        Args:
            **hyperparameters: Input hyperparameters

        Returns:
            Validated OpenRouter-specific parameters
        """
        validated = {}

        # frequency_penalty: -2.0 to 2.0
        if "frequency_penalty" in hyperparameters:
            freq_penalty = hyperparameters["frequency_penalty"]
            if (
                isinstance(freq_penalty, bool)
                or not isinstance(freq_penalty, (int, float))
                or not -2.0 <= freq_penalty <= 2.0
            ):
                raise ValueError("Invalid frequency_penalty")
            validated["frequency_penalty"] = freq_penalty

        # presence_penalty: -2.0 to 2.0
        if "presence_penalty" in hyperparameters:
            pres_penalty = hyperparameters["presence_penalty"]
            if (
                isinstance(pres_penalty, bool)
                or not isinstance(pres_penalty, (int, float))
                or not -2.0 <= pres_penalty <= 2.0
            ):
                raise ValueError("Invalid presence_penalty")
            validated["presence_penalty"] = pres_penalty

        # top_k: 0 or above (0 disables)
        if "top_k" in hyperparameters:
            top_k = hyperparameters["top_k"]
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 100:
                raise ValueError("Invalid top_k")
            validated["top_k"] = top_k

        # repetition_penalty: 0.0 to 2.0
        if "repetition_penalty" in hyperparameters:
            rep_penalty = hyperparameters["repetition_penalty"]
            if (
                isinstance(rep_penalty, bool)
                or not isinstance(rep_penalty, (int, float))
                or not 0.0 <= rep_penalty <= 2.0
            ):
                raise ValueError("Invalid repetition_penalty")
            validated["repetition_penalty"] = rep_penalty

        # min_p: 0.0 to 1.0
        if "min_p" in hyperparameters:
            min_p = hyperparameters["min_p"]
            if (isinstance(min_p, bool) or not isinstance(min_p, (int, float))
                    or not 0.0 <= min_p <= 1.0):
                raise ValueError("Invalid min_p")
            validated["min_p"] = min_p

        # top_a: 0.0 to 1.0
        if "top_a" in hyperparameters:
            top_a = hyperparameters["top_a"]
            if (isinstance(top_a, bool) or not isinstance(top_a, (int, float))
                    or not 0.0 <= top_a <= 1.0):
                raise ValueError("Invalid top_a")
            validated["top_a"] = top_a

        return validated

    def get_parameter_ranges(self) -> Dict[str, Dict[str, float]]:
        if self.model.endswith(":batch"):
            raise ValueError("Batch models require the OpenRouter Batch API")
        ranges = super().get_parameter_ranges()
        ranges.update(
            {
                "frequency_penalty": {"min": -2.0, "max": 2.0},
                "presence_penalty": {"min": -2.0, "max": 2.0},
                "top_k": {"min": 0, "max": 100},
                "repetition_penalty": {"min": 0.0, "max": 2.0},
                "min_p": {"min": 0.0, "max": 1.0},
                "top_a": {"min": 0.0, "max": 1.0},
            }
        )
        if self._metadata_only:
            return ranges
        if self._supported_parameters is None:
            self._supported_parameters = self._fetch_supported_parameters()
        if "max_tokens" not in self._supported_parameters:
            raise ValueError("Model does not advertise max_tokens support")
        supported = self._supported_parameters - MODEL_PARAMETER_EXCLUSIONS.get(
            self.model, set()
        )
        return {name: value for name, value in ranges.items()
                if name in supported}

    def _fetch_supported_parameters(self) -> Set[str]:
        """Load one bounded model record before sending any generation request."""
        url = "https://openrouter.ai/api/v1/model/" + quote(self.model, safe="/")
        try:
            with urlopen(url, timeout=8) as response:
                payload = response.read(262145)
            if len(payload) > 262144:
                raise ValueError("oversized model metadata")
            record = json.loads(payload)["data"]
            if record["id"] != self.model:
                raise ValueError("model metadata mismatch")
            supported = record["supported_parameters"]
            if not isinstance(supported, list) or not all(
                isinstance(name, str) for name in supported
            ):
                raise ValueError("invalid model metadata")
            return set(supported)
        except (OSError, URLError, ValueError, KeyError, TypeError) as exc:
            logger.error("OpenRouter model metadata failed (%s)", type(exc).__name__)
            raise RuntimeError("OpenRouter model metadata unavailable") from None

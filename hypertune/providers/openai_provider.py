"""OpenAI provider for HyperTune."""

import logging
from typing import Any, Dict, List

from openai import OpenAI

from .base import BaseProvider

logger = logging.getLogger(__name__)

SAMPLING_MODELS = {"gpt-6-luna", "gpt-5.6-sol"}
MODERN_MODEL_PREFIXES = ("gpt-5", "gpt-6", "gpt-oss", "o1", "o3", "o4")


class OpenAIProvider(BaseProvider):
    """
    OpenAI GPT provider
    """

    def __init__(self, model: str = None, *, _metadata_only: bool = False):
        """
        Initialize OpenAI provider

        Args:
            model: Model to use (default: gpt-6-luna)
        """
        super().__init__(model)
        if _metadata_only:
            self.client = None
            return
        self.client = OpenAI(timeout=30.0, max_retries=0)

    def _uses_completion_token_limit(self) -> bool:
        """Current reasoning-capable models reject the legacy max_tokens field."""
        return self.model.startswith(MODERN_MODEL_PREFIXES)

    def generate(self, prompt: str, **hyperparameters) -> str:
        """
        Generate response using OpenAI API

        Args:
            prompt: Input prompt
            **hyperparameters: Generation parameters

        Returns:
            Generated text response
        """
        self.validate_prompt(prompt)
        validated_params = self.validate_hyperparameters(**hyperparameters)

        try:
            request = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
            }
            if self._uses_completion_token_limit():
                request["max_completion_tokens"] = validated_params.get("max_tokens", 1024)
                if self.model in SAMPLING_MODELS:
                    request["reasoning_effort"] = "none"
                    for name in ("temperature", "top_p"):
                        if name in validated_params:
                            request[name] = validated_params[name]
            else:
                request.update({
                    "max_tokens": validated_params.get("max_tokens", 1024),
                    "temperature": validated_params.get("temperature", 0.7),
                    "top_p": validated_params.get("top_p", 0.9),
                    "frequency_penalty": validated_params.get("frequency_penalty", 0.0),
                    "presence_penalty": validated_params.get("presence_penalty", 0.0),
                })
            response = self.client.chat.completions.create(**request)
            text = response.choices[0].message.content
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Provider returned no text")
            return text
        except Exception as exc:
            logger.error("OpenAI API request failed (%s)", type(exc).__name__)
            raise RuntimeError("OpenAI API error") from None

    def get_default_model(self) -> str:
        """
        Get default OpenAI model

        Returns:
            Default model name
        """
        return "gpt-6-luna"

    def get_available_models(self) -> List[str]:
        """
        Get list of curated OpenAI model examples

        Returns:
            List of model names
        """
        return [
            "gpt-6-luna",
            "gpt-5.6-sol",
            "gpt-6-astra",
        ]

    def _validate_provider_specific_params(self, **hyperparameters) -> Dict[str, Any]:
        """
        Validate OpenAI-specific parameters

        Args:
            **hyperparameters: Input hyperparameters

        Returns:
            Validated OpenAI-specific parameters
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

        return validated

    def get_parameter_ranges(self) -> Dict[str, Dict[str, float]]:
        """
        Get parameter ranges for OpenAI

        Returns:
            Dictionary with parameter ranges
        """
        ranges = super().get_parameter_ranges()
        if self.model in SAMPLING_MODELS:
            return ranges
        if self._uses_completion_token_limit():
            return {"max_tokens": {"min": 128, "max": ranges["max_tokens"]["max"]}}
        ranges.update(
            {
                "frequency_penalty": {"min": -2.0, "max": 2.0},
                "presence_penalty": {"min": -2.0, "max": 2.0},
            }
        )
        return ranges

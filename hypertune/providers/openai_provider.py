"""OpenAI provider for HyperTune."""

import logging
from typing import Any, Dict, List

from openai import OpenAI

from .base import BaseProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseProvider):
    """
    OpenAI GPT provider
    """

    def __init__(self, model: str = None, *, _metadata_only: bool = False):
        """
        Initialize OpenAI provider

        Args:
            model: Model to use (default: gpt-4o)
        """
        super().__init__(model)
        if _metadata_only:
            self.client = None
            return
        self.client = OpenAI()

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
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=validated_params.get("temperature", 0.7),
                top_p=validated_params.get("top_p", 0.9),
                max_tokens=validated_params.get("max_tokens", 1024),
                frequency_penalty=validated_params.get("frequency_penalty", 0.0),
                presence_penalty=validated_params.get("presence_penalty", 0.0),
            )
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
        return "gpt-4.1"

    def get_available_models(self) -> List[str]:
        """
        Get list of available OpenAI models

        Returns:
            List of model names
        """
        return [
            # GPT-5 family
            "gpt-5.2",
            "gpt-5.2-pro",
            "gpt-5-mini",
            "gpt-5-nano",
            # GPT-4 family
            "gpt-4.1",
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4-turbo",
            # Open-weight models
            "gpt-oss-120b",
            "gpt-oss-20b",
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
        ranges.update(
            {
                "frequency_penalty": {"min": -2.0, "max": 2.0},
                "presence_penalty": {"min": -2.0, "max": 2.0},
            }
        )
        return ranges

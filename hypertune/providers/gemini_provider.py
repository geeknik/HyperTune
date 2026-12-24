"""Google Gemini provider for HyperTune."""

import logging
import os
from typing import Any, Dict, List

from .base import BaseProvider

try:
    from google import genai
    from google.genai import types

    GOOGLE_AI_AVAILABLE = True
except ImportError:
    GOOGLE_AI_AVAILABLE = False

logger = logging.getLogger(__name__)


class GeminiProvider(BaseProvider):
    """
    Google Gemini provider
    """

    def __init__(self, model: str = None, *, _metadata_only: bool = False):
        """
        Initialize Google Gemini provider

        Args:
            model: Model to use (default: gemini-2.5-pro)
        """
        super().__init__(model)
        if _metadata_only:
            self.client = None
            return
        if not GOOGLE_AI_AVAILABLE:
            raise ImportError(
                "google-genai package is required. Install with: pip install google-genai"
            )
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is required")

        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt: str, **hyperparameters) -> str:
        """
        Generate response using Google Gemini API

        Args:
            prompt: Input prompt
            **hyperparameters: Generation parameters

        Returns:
            Generated text response
        """
        self.validate_prompt(prompt)
        validated_params = self.validate_hyperparameters(**hyperparameters)

        try:
            config = types.GenerateContentConfig(
                temperature=validated_params.get("temperature", 0.7),
                top_p=validated_params.get("top_p", 0.9),
                top_k=validated_params.get("top_k", 40),
                max_output_tokens=validated_params.get("max_tokens", 1024),
            )

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            text = response.text
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Provider returned no text")
            return text
        except Exception as exc:
            logger.error("Google Gemini API request failed (%s)", type(exc).__name__)
            raise RuntimeError("Google Gemini API error") from None

    def get_default_model(self) -> str:
        """
        Get default Google Gemini model

        Returns:
            Default model name
        """
        return "gemini-2.5-pro"

    def get_available_models(self) -> List[str]:
        """
        Get list of available Google Gemini models

        Returns:
            List of model names
        """
        return [
            # Gemini 3 family
            "gemini-3-pro",
            "gemini-3-flash",
            # Gemini 2.5 family
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            # Gemini 2.0 family
            "gemini-2.0-flash",
            "gemini-2.0-flash-001",
            # Gemini 1.5 family (legacy)
            "gemini-1.5-pro",
            "gemini-1.5-flash",
        ]

    def _validate_provider_specific_params(self, **hyperparameters) -> Dict[str, Any]:
        """
        Validate Google Gemini-specific parameters

        Args:
            **hyperparameters: Input hyperparameters

        Returns:
            Validated Gemini-specific parameters
        """
        validated = {}

        # top_k: 1 to 40
        if "top_k" in hyperparameters:
            top_k = hyperparameters["top_k"]
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 40:
                raise ValueError("Invalid top_k")
            validated["top_k"] = top_k

        return validated

    def get_parameter_ranges(self) -> Dict[str, Dict[str, float]]:
        """
        Get parameter ranges for Google Gemini

        Returns:
            Dictionary with parameter ranges
        """
        ranges = super().get_parameter_ranges()
        # Gemini temperature range is 0.0 to 2.0
        ranges["temperature"] = {"min": 0.0, "max": 2.0}
        ranges["top_k"] = {"min": 1, "max": 40}
        return ranges

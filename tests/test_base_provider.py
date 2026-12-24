import pytest
from hypertune.providers.base import BaseProvider, MAX_PROMPT_CHARS


class ConcreteProvider(BaseProvider):
    def generate(self, prompt: str, **hyperparameters) -> str:
        return f"Response: {prompt}"

    def get_default_model(self) -> str:
        return "concrete-v1"

    def get_available_models(self):
        return ["concrete-v1", "concrete-v2"]


class TestBaseProvider:
    def test_init_with_default_model(self):
        provider = ConcreteProvider()
        assert provider.model == "concrete-v1"

    def test_init_with_custom_model(self):
        provider = ConcreteProvider(model="custom")
        assert provider.model == "custom"

    def test_validate_temperature_valid(self):
        provider = ConcreteProvider()
        result = provider.validate_hyperparameters(temperature=0.5)
        assert result["temperature"] == 0.5

    def test_validate_temperature_invalid_raises(self):
        provider = ConcreteProvider()
        with pytest.raises(ValueError, match="Invalid temperature"):
            provider.validate_hyperparameters(temperature=5.0)

    def test_validate_temperature_negative_raises(self):
        provider = ConcreteProvider()
        with pytest.raises(ValueError, match="Invalid temperature"):
            provider.validate_hyperparameters(temperature=-1)

    def test_validate_top_p_valid(self):
        provider = ConcreteProvider()
        result = provider.validate_hyperparameters(top_p=0.8)
        assert result["top_p"] == 0.8

    def test_validate_top_p_invalid_raises(self):
        provider = ConcreteProvider()
        with pytest.raises(ValueError, match="Invalid top_p"):
            provider.validate_hyperparameters(top_p=1.5)

    def test_validate_max_tokens_valid(self):
        provider = ConcreteProvider()
        result = provider.validate_hyperparameters(max_tokens=512)
        assert result["max_tokens"] == 512

    def test_validate_max_tokens_invalid_raises(self):
        provider = ConcreteProvider()
        with pytest.raises(ValueError, match="Invalid max_tokens"):
            provider.validate_hyperparameters(max_tokens=0)

    def test_validate_multiple_params(self):
        provider = ConcreteProvider()
        result = provider.validate_hyperparameters(
            temperature=0.7, top_p=0.9, max_tokens=256
        )
        assert result["temperature"] == 0.7
        assert result["top_p"] == 0.9
        assert result["max_tokens"] == 256

    @pytest.mark.parametrize(
        "parameter,value",
        [
            ("temperature", float("nan")),
            ("temperature", float("inf")),
            ("top_p", float("nan")),
            ("top_p", True),
            ("max_tokens", True),
            ("max_tokens", 8193),
        ],
    )
    def test_invalid_numeric_values_raise(self, parameter, value):
        provider = ConcreteProvider()
        with pytest.raises(ValueError, match=f"Invalid {parameter}"):
            provider.validate_hyperparameters(**{parameter: value})

    def test_unknown_parameter_raises(self):
        with pytest.raises(ValueError, match="Unknown hyperparameter.*temprature"):
            ConcreteProvider().validate_hyperparameters(temprature=0.5)

    @pytest.mark.parametrize("prompt", [None, "", " \t ", "x" * (MAX_PROMPT_CHARS + 1)])
    def test_invalid_prompt_raises(self, prompt):
        with pytest.raises(ValueError, match="prompt must contain"):
            ConcreteProvider.validate_prompt(prompt)

    def test_prompt_at_limit_is_valid(self):
        ConcreteProvider.validate_prompt("x" * MAX_PROMPT_CHARS)

    def test_get_parameter_ranges(self):
        provider = ConcreteProvider()
        ranges = provider.get_parameter_ranges()
        assert "temperature" in ranges
        assert "top_p" in ranges
        assert "max_tokens" in ranges
        assert ranges["temperature"]["min"] == 0.0
        assert ranges["temperature"]["max"] == 2.0

    def test_get_provider_info(self):
        provider = ConcreteProvider()
        info = provider.get_provider_info()
        assert info["name"] == "ConcreteProvider"
        assert info["model"] == "concrete-v1"
        assert "concrete-v1" in info["available_models"]
        assert "parameter_ranges" in info

    def test_validate_provider_specific_params_default(self):
        provider = ConcreteProvider()
        result = provider._validate_provider_specific_params(custom_param="value")
        assert result == {}

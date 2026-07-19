"""LLM provider abstraction supporting Groq and Google Gemini."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from src.config import (
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    GROQ_API_KEY,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
)

logger = logging.getLogger(__name__)


class BaseLLMService(ABC):
    """Abstract LLM service interface."""

    @abstractmethod
    def generate(self, prompt: str, temperature: float | None = None) -> str:
        """Generate text from a prompt."""


class GroqLLMService(BaseLLMService):
    """Groq API LLM implementation."""

    def __init__(self, model: str = LLM_MODEL, api_key: str = GROQ_API_KEY) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required for Groq LLM provider.")
        try:
            from groq import Groq
        except ImportError as exc:
            raise ImportError(
                "groq package is required. Install with: pip install groq"
            ) from exc

        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, prompt: str, temperature: float | None = None) -> str:
        temp = temperature if temperature is not None else LLM_TEMPERATURE
        logger.info("Generating with Groq model: %s", self.model)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Groq returned an empty response.")
        return content


class GeminiLLMService(BaseLLMService):
    """Google Gemini API LLM implementation."""

    def __init__(
        self, model: str = GEMINI_MODEL, api_key: str = GOOGLE_API_KEY
    ) -> None:
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is required for Gemini LLM provider.")
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError(
                "google-generativeai is required. "
                "Install with: pip install google-generativeai"
            ) from exc

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)

    def generate(self, prompt: str, temperature: float | None = None) -> str:
        temp = temperature if temperature is not None else LLM_TEMPERATURE
        logger.info("Generating with Gemini model")
        response = self.model.generate_content(
            prompt,
            generation_config={"temperature": temp},
        )
        content = response.text
        if not content:
            raise RuntimeError("Gemini returned an empty response.")
        return content


def get_llm_service() -> BaseLLMService:
    """Factory for the configured LLM provider."""
    if LLM_PROVIDER == "google":
        return GeminiLLMService()
    if LLM_PROVIDER == "groq":
        return GroqLLMService()
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Use 'groq' or 'google'."
    )

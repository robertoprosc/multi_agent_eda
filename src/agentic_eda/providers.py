from __future__ import annotations

import os
from abc import ABC, abstractmethod

from .config import ProviderConfig


class ProviderError(RuntimeError):
    pass


class BaseProvider(ABC):
    @abstractmethod
    def invoke(self, prompt: str) -> str:
        raise NotImplementedError


class OllamaProvider(BaseProvider):
    def __init__(self, model: str, temperature: float, base_url: str, request_timeout: int) -> None:
        try:
            from langchain_community.llms import Ollama
        except ImportError as exc:
            raise ProviderError("Missing dependency: langchain-community") from exc

        self._llm = Ollama(
            model=model,
            temperature=temperature,
            base_url=base_url,
            timeout=request_timeout,
        )

    def invoke(self, prompt: str) -> str:
        return str(self._llm.invoke(prompt))


class OpenAIProvider(BaseProvider):
    def __init__(self, model: str, temperature: float, request_timeout: int, api_key_env: str) -> None:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ProviderError("Missing dependency: langchain-openai") from exc

        env_name = api_key_env or "OPENAI_API_KEY"
        if not os.getenv(env_name):
            raise ProviderError(f"Missing environment variable for OpenAI key: {env_name}")

        self._llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            timeout=request_timeout,
            api_key=os.getenv(env_name),
        )

    def invoke(self, prompt: str) -> str:
        response = self._llm.invoke(prompt)
        return str(getattr(response, "content", response))


class GeminiProvider(BaseProvider):
    def __init__(self, model: str, temperature: float, request_timeout: int, api_key_env: str) -> None:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ProviderError("Missing dependency: langchain-google-genai") from exc

        env_name = api_key_env or "GOOGLE_API_KEY"
        if not os.getenv(env_name):
            raise ProviderError(f"Missing environment variable for Gemini key: {env_name}")

        self._llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            timeout=request_timeout,
            google_api_key=os.getenv(env_name),
        )

    def invoke(self, prompt: str) -> str:
        response = self._llm.invoke(prompt)
        return str(getattr(response, "content", response))


def create_provider(config: ProviderConfig) -> BaseProvider:
    provider = config.name.strip().lower()
    if provider == "ollama":
        return OllamaProvider(
            model=config.model,
            temperature=config.temperature,
            base_url=config.ollama_base_url,
            request_timeout=config.request_timeout,
        )
    if provider == "openai":
        return OpenAIProvider(
            model=config.model,
            temperature=config.temperature,
            request_timeout=config.request_timeout,
            api_key_env=config.api_key_env,
        )
    if provider == "gemini":
        return GeminiProvider(
            model=config.model,
            temperature=config.temperature,
            request_timeout=config.request_timeout,
            api_key_env=config.api_key_env,
        )
    raise ProviderError(f"Unsupported provider: {config.name}")

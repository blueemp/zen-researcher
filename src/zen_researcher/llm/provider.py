"""LLM provider abstraction supporting multiple providers."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from enum import Enum
import httpx
import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential

from ..config.settings import config


class LLMProviderType(Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    SILICONFLOW = "siliconflow"
    OLLAMA = "ollama"


class LLMMessageRole(Enum):
    """Message roles in LLM conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class LLMMessage:
    """A single message in LLM conversation."""

    def __init__(
        self,
        role: LLMMessageRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.role = role
        self.content = content
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, str]:
        """Convert to API format."""
        return {"role": self.role.value, "content": self.content}


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, model: str, temperature: float, max_tokens: int):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    async def generate(
        self,
        messages: List[LLMMessage],
        **kwargs,
    ) -> str:
        """Generate text from messages."""
        pass

    async def close(self):
        """Close provider resources."""
        pass

    async def generate_stream(
        self,
        messages: List[LLMMessage],
        **kwargs,
    ):
        """Generate text stream from messages."""
        raise NotImplementedError


class OpenAIProvider(LLMProvider):
    """OpenAI-compatible LLM provider."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        timeout: int = 30,
    ):
        super().__init__(model, temperature, max_tokens)
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def generate(
        self,
        messages: List[LLMMessage],
        **kwargs,
    ) -> str:
        """Generate text using OpenAI API."""
        response = await self.client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "messages": [msg.to_dict() for msg in messages],
                "temperature": kwargs.get("temperature", self.temperature),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            },
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    async def generate_stream(self, messages: List[LLMMessage], **kwargs):
        """Generate streaming text using OpenAI API."""
        async with self.client.stream(
            "POST",
            "/chat/completions",
            json={
                "model": self.model,
                "messages": [msg.to_dict() for msg in messages],
                "temperature": kwargs.get("temperature", self.temperature),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "stream": True,
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    import json

                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {})
                        if "content" in delta:
                            yield delta["content"]
                    except (json.JSONDecodeError, KeyError):
                        continue

    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()


class SiliconFlowProvider(OpenAIProvider):
    """SiliconFlow LLM provider (OpenAI-compatible)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        temperature: float = 0.7,
        max_tokens: int = 2000,
        timeout: int = 30,
    ):
        super().__init__(api_key, base_url, model, temperature, timeout)


class OllamaProvider(LLMProvider):
    """Ollama LLM provider."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama2",
        temperature: float = 0.7,
        max_tokens: int = 2000,
        timeout: int = 30,
    ):
        super().__init__(model, temperature, max_tokens)
        self.base_url = base_url
        self.timeout = timeout
        self.client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def generate(
        self,
        messages: List[LLMMessage],
        **kwargs,
    ) -> str:
        """Generate text using Ollama API."""
        response = await self.client.post(
            "/api/generate",
            json={
                "model": self.model,
                "messages": [msg.to_dict() for msg in messages],
                "stream": False,
                "options": {
                    "temperature": kwargs.get("temperature", self.temperature),
                    "num_predict": kwargs.get("max_tokens", self.max_tokens),
                },
            },
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "")

    async def generate_stream(self, messages: List[LLMMessage], **kwargs):
        """Generate streaming text using Ollama API."""
        response = await self.client.post(
            "/api/generate",
            json={
                "model": self.model,
                "messages": [msg.to_dict() for msg in messages],
                "stream": True,
                "options": {
                    "temperature": kwargs.get("temperature", self.temperature),
                    "num_predict": kwargs.get("max_tokens", self.max_tokens),
                },
            },
        )
        response.raise_for_status()
        async for line in response.aiter_lines():
            import json

            try:
                chunk = json.loads(line)
                if "response" in chunk:
                    yield chunk["response"]
                if chunk.get("done"):
                    break
            except (json.JSONDecodeError, KeyError):
                continue

    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()


def get_llm_provider(
    provider: Optional[LLMProviderType] = None,
) -> LLMProvider:
    """Factory function to create LLM provider instance."""
    llm_config = config.llm

    if provider is None:
        provider = LLMProviderType(llm_config.provider)

    if provider == LLMProviderType.OPENAI:
        if not llm_config.openai_api_key:
            raise ValueError("OPENAI_API_KEY not configured")
        return OpenAIProvider(
            api_key=llm_config.openai_api_key,
            base_url=llm_config.openai_base_url,
            model=llm_config.model,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
            timeout=llm_config.timeout,
        )
    elif provider == LLMProviderType.SILICONFLOW:
        if not llm_config.siliconflow_api_key:
            raise ValueError("SILICONFLOW_API_KEY not configured")
        return SiliconFlowProvider(
            api_key=llm_config.siliconflow_api_key,
            base_url=llm_config.siliconflow_base_url,
            model=llm_config.model,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
            timeout=llm_config.timeout,
        )
    elif provider == LLMProviderType.OLLAMA:
        return OllamaProvider(
            base_url=llm_config.ollama_base_url,
            model=llm_config.model,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
            timeout=llm_config.timeout,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

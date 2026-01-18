"""Unit tests for LLM providers."""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from zen_researcher.llm.provider import (
    LLMMessage,
    LLMMessageRole,
    OpenAIProvider,
    OllamaProvider,
    LLMProviderType,
    get_llm_provider,
)


@pytest.fixture
def mock_httpx_client():
    """Mock httpx AsyncClient."""
    with patch("zen_researcher.llm.provider.httpx.AsyncClient") as mock:
        client = AsyncMock()
        mock.return_value = client
        yield client


class TestLLMMessage:
    """Test LLMMessage class."""

    def test_message_creation(self):
        """Test creating a message."""
        msg = LLMMessage(role=LLMMessageRole.USER, content="Hello")
        assert msg.role == LLMMessageRole.USER
        assert msg.content == "Hello"

    def test_message_to_dict(self):
        """Test converting message to dict."""
        msg = LLMMessage(role=LLMMessageRole.SYSTEM, content="System prompt")
        result = msg.to_dict()
        assert result == {"role": "system", "content": "System prompt"}

    def test_message_with_metadata(self):
        """Test message with metadata."""
        msg = LLMMessage(
            role=LLMMessageRole.USER,
            content="Test",
            metadata={"key": "value"},
        )
        assert msg.metadata == {"key": "value"}


class TestOpenAIProvider:
    """Test OpenAI provider."""

    @pytest.mark.asyncio
    async def test_generate(self, mock_httpx_client):
        """Test text generation."""
        mock_response = AsyncMock()
        mock_response.json = Mock(
            return_value={"choices": [{"message": {"content": "Test response"}}]}
        )
        mock_response.raise_for_status = Mock()
        mock_httpx_client.post = AsyncMock(return_value=mock_response)

        provider = OpenAIProvider(
            api_key="test-key",
            base_url="https://api.openai.com/v1",
            model="gpt-3.5-turbo",
        )

        messages = [LLMMessage(role=LLMMessageRole.USER, content="Test")]
        result = await provider.generate(messages)

        assert result == "Test response"
        mock_httpx_client.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_with_temperature(self, mock_httpx_client):
        """Test generation with custom temperature."""
        mock_response = AsyncMock()
        mock_response.json = Mock(return_value={"choices": [{"message": {"content": "Response"}}]})
        mock_response.raise_for_status = Mock()
        mock_httpx_client.post = AsyncMock(return_value=mock_response)

        provider = OpenAIProvider(
            api_key="test-key",
            base_url="https://api.openai.com/v1",
            model="gpt-3.5-turbo",
            temperature=0.5,
        )

        messages = [LLMMessage(role=LLMMessageRole.USER, content="Test")]
        await provider.generate(messages, temperature=0.8)

        call_args = mock_httpx_client.post.call_args
        assert call_args[1]["json"]["temperature"] == 0.8

    @pytest.mark.asyncio
    async def test_close(self, mock_httpx_client):
        """Test closing provider."""
        provider = OpenAIProvider(
            api_key="test-key",
            base_url="https://api.openai.com/v1",
            model="gpt-3.5-turbo",
        )
        await provider.close()
        mock_httpx_client.aclose.assert_called_once()


class TestOllamaProvider:
    """Test Ollama provider."""

    @pytest.mark.asyncio
    async def test_generate(self, mock_httpx_client):
        """Test text generation."""
        mock_response = AsyncMock()
        mock_response.json = Mock(return_value={"response": "Ollama response"})
        mock_response.raise_for_status = Mock()
        mock_httpx_client.post = AsyncMock(return_value=mock_response)

        provider = OllamaProvider(base_url="http://localhost:11434", model="llama2")

        messages = [LLMMessage(role=LLMMessageRole.USER, content="Test")]
        result = await provider.generate(messages)

        assert result == "Ollama response"
        mock_httpx_client.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_close(self, mock_httpx_client):
        """Test closing provider."""
        provider = OllamaProvider(base_url="http://localhost:11434", model="llama2")
        await provider.close()
        mock_httpx_client.aclose.assert_called_once()


class TestGetLLMProvider:
    """Test LLM provider factory."""

    @patch("zen_researcher.llm.provider.config")
    @patch("zen_researcher.llm.provider.OpenAIProvider")
    def test_openai_provider(self, mock_openai, mock_config):
        """Test creating OpenAI provider."""
        mock_config.llm.provider = "openai"
        mock_config.llm.openai_api_key = "test-key"
        mock_config.llm.openai_base_url = "https://api.openai.com/v1"
        mock_config.llm.model = "gpt-3.5-turbo"
        mock_config.llm.temperature = 0.7
        mock_config.llm.max_tokens = 2000
        mock_config.llm.timeout = 30

        provider = get_llm_provider()

        assert provider is mock_openai.return_value

    @patch("zen_researcher.llm.provider.config")
    @patch("zen_researcher.llm.provider.OllamaProvider")
    def test_ollama_provider(self, mock_ollama, mock_config):
        """Test creating Ollama provider."""
        mock_config.llm.provider = "ollama"
        mock_config.llm.ollama_base_url = "http://localhost:11434"
        mock_config.llm.model = "llama2"
        mock_config.llm.temperature = 0.7
        mock_config.llm.max_tokens = 2000
        mock_config.llm.timeout = 30

        provider = get_llm_provider(LLMProviderType.OLLAMA)

        assert provider is mock_ollama.return_value

    @patch("zen_researcher.llm.provider.config")
    def test_openai_missing_api_key(self, mock_config):
        """Test OpenAI provider without API key raises error."""
        mock_config.llm.provider = "openai"
        mock_config.llm.openai_api_key = None

        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            get_llm_provider()

    @patch("zen_researcher.llm.provider.config")
    def test_unsupported_provider(self, mock_config):
        """Test unsupported provider raises error."""
        mock_config.llm.provider = "unknown"

        with pytest.raises(ValueError, match="LLMProviderType"):
            get_llm_provider()

"""Configuration management using pydantic-settings."""

from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    """LLM provider configuration."""

    provider: str = "openai"  # openai, siliconflow, ollama
    openai_api_key: Optional[str] = None
    openai_base_url: str = "https://api.openai.com/v1"
    siliconflow_api_key: Optional[str] = None
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    ollama_base_url: str = "http://localhost:11434"
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 30

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        env_file_encoding="utf-8",
    )


class SearchConfig(BaseSettings):
    """Search engine configuration."""

    searxng_enabled: bool = True
    searxng_base_url: str = "http://localhost:8888"
    searxng_timeout: int = 10

    firecrawl_enabled: bool = False
    firecrawl_api_key: Optional[str] = None
    firecrawl_base_url: str = "https://api.firecrawl.dev"
    firecrawl_timeout: int = 30

    max_results: int = 10
    retry_attempts: int = 3

    model_config = SettingsConfigDict(
        env_prefix="SEARCH_",
        env_file=".env",
        env_file_encoding="utf-8",
    )


class ObservabilityConfig(BaseSettings):
    """Observability and logging configuration."""

    log_level: str = "INFO"
    enable_tracing: bool = False
    tracing_endpoint: str = "http://localhost:4318"
    service_name: str = "zen-researcher"

    model_config = SettingsConfigDict(
        env_prefix="OBSERVABILITY_",
        env_file=".env",
        env_file_encoding="utf-8",
    )


class Config(BaseSettings):
    """Main configuration."""

    llm: LLMConfig = LLMConfig()
    search: SearchConfig = SearchConfig()
    observability: ObservabilityConfig = ObservabilityConfig()

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )


# Global config instance
config = Config()

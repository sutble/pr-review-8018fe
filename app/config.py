from pathlib import Path

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AzureOpenAISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AZURE_OPENAI_", env_file=".env")

    api_key: str = ""
    endpoint: str = ""
    deployment: str = ""
    api_version: str = "2024-12-01-preview"
    embeddings_deployment: str = ""
    judge_deployment: str = ""


class ChunkingSettings(BaseSettings):
    strategy: str = "structure_aware"
    chunk_size: int = 1200
    overlap: int = 150


class SummarizationSettings(BaseSettings):
    summary_type: str = "executive"
    temperature: float = 0.3
    max_tokens: int = 2048


class Settings(BaseSettings):
    app_name: str = "doc-summarizer"
    data_dir: Path = Path("data")
    azure_openai: AzureOpenAISettings = Field(default_factory=AzureOpenAISettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    summarization: SummarizationSettings = Field(default_factory=SummarizationSettings)


def load_settings(config_path: Path = Path("config/default.yaml")) -> Settings:
    overrides: dict = {}
    if config_path.exists():
        with open(config_path) as f:
            overrides = yaml.safe_load(f) or {}

    chunking = ChunkingSettings(**overrides.get("chunking", {}))
    summarization = SummarizationSettings(**overrides.get("summarization", {}))

    return Settings(
        chunking=chunking,
        summarization=summarization,
        azure_openai=AzureOpenAISettings(),
    )

import math
from abc import ABC, abstractmethod

from openai import OpenAI

from app.config import AzureOpenAISettings


class EmbeddingClient(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class AzureOpenAIEmbeddingClient(EmbeddingClient):
    def __init__(self, settings: AzureOpenAISettings):
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.endpoint,
        )
        self.deployment = settings.embeddings_deployment

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.deployment, input=texts)
        return [item.embedding for item in response.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

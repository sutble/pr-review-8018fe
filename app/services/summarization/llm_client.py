import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from openai import OpenAI

from app.config import AzureOpenAISettings


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, response: LLMResponse) -> None:
        with self._lock:
            self.input_tokens += response.input_tokens
            self.output_tokens += response.output_tokens
            self.latency_ms += response.latency_ms
        self.calls += 1


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.3, max_tokens: int = 2048) -> LLMResponse:
        ...


class AzureOpenAIClient(LLMClient):
    def __init__(self, settings: AzureOpenAISettings):
        self.settings = settings
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.endpoint,
        )
        self.deployment = settings.deployment

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.3, max_tokens: int = 2048) -> LLMResponse:
        start = time.monotonic()
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_completion_tokens=max_tokens,
        )
        elapsed_ms = int((time.monotonic() - start) * 1000)

        usage = response.usage
        return LLMResponse(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=elapsed_ms,
        )

from abc import ABC, abstractmethod

from app.config import ChunkingSettings
from app.models.document import ParsedDocument
from app.services.chunking.models import ChunkingResult


class Chunker(ABC):
    def __init__(self, settings: ChunkingSettings):
        self.settings = settings

    @abstractmethod
    def chunk(self, document: ParsedDocument) -> ChunkingResult:
        ...

from abc import ABC, abstractmethod


class BaseEmbedding(ABC):
    @abstractmethod
    async def embed(self, texts):
        pass

from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """abstract base class for LLM wrappers"""

    @abstractmethod
    async def stream(self, messages):
        pass

    @abstractmethod
    async def generate(self, messages):
        pass

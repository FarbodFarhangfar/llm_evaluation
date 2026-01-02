from openai import AsyncOpenAI
from .base import BaseEmbedding


class OpenAIEmbedding(BaseEmbedding):
    """embedding provider using OpenAI embeddings"""

    def __init__(self, api_key, model="text-embedding-3-small"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def embed(self, texts):
        res = await self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in res.data]

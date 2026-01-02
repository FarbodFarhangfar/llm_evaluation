from openai import AsyncOpenAI
from .base import BaseLLM


class OpenAILLM(BaseLLM):
    """definig OpenAI LLM wrapper"""

    def __init__(self, api_key, model="gpt-4o-mini"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def generate(self, messages):
        """generate a response from the LLM given messages"""
        response = await self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.7
        )
        return response.choices[0].message.content

    async def stream(self, messages):
        """stream response tokens from the LLM given messages"""
        stream = await self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True, temperature=0.7
        )
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

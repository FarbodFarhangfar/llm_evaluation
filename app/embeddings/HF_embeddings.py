# app/embeddings/hf_e5.py
from typing import List
from huggingface_hub import InferenceClient
from app.embeddings.base import BaseEmbedding


class HFE5Embedding(BaseEmbedding):
    """
    Hugging Face embedding provider using E5 model
    """

    def __init__(
        self,
        api_key: str,
        model: str = "sentence-transformers/all-mpnet-base-v2",
    ):
        self.client = InferenceClient(
            model=model,
            token=api_key,
        )

    def embed(self, texts: List[str], *, is_query: bool) -> List[List[float]]:
        prefix = "query: " if is_query else "passage: "
        inputs = [prefix + t for t in texts]

        embeddings = self.client.feature_extraction(inputs)

        # Ensure List[List[float]]
        return [list(vec) for vec in embeddings]

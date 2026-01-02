# app/embeddings/factory.py
import os
from app.embeddings.openai_embeddings import OpenAIEmbedding
from app.embeddings.HF_embeddings import HFE5Embedding


def get_embedding_provider():
    """
    Docstring for get_embedding_provider
    defualt to huggingface if OPENAI_API_KEY is not set

    Returns:
        An instance of embedding provider based on environment variable
    """
    provider = os.getenv("EMBEDDING_PROVIDER", "huggingface")
    embedding = None

    if provider == "openai":
        try:
            embedding = OpenAIEmbedding(api_key=os.environ["OPENAI_API_KEY"])
        except KeyError:
            provider = "huggingface"
    if provider == "huggingface":
        embedding = HFE5Embedding(api_key=os.environ["HF_API_KEY"])
    if embedding:
        return embedding
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider}")

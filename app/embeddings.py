from openai import OpenAI

from app.config import settings


# client = OpenAI(api_key=settings.openai_api_key)
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # Ollama API key is not required for local usage


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    result = client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
        dimensions=settings.embedding_dimensions,
    )

    return [
        item.embedding
        for item in sorted(result.data, key=lambda x: x.index)
    ]

"""
Abstraction cho embedding provider — chọn qua EMBEDDING_PROVIDER trong .env.
Mục tiêu: code retrieval/ingest phía dưới không cần biết đang dùng provider nào,
và bạn có thể so sánh chất lượng/chi phí giữa 3 provider chỉ bằng cách đổi .env.

Lưu ý về chiều vector (dimension) — PHẢI khớp khi tạo Qdrant collection:
  - openai text-embedding-3-small : 1536
  - gemini text-embedding-004     : 768
  - local bge-large-en-v1.5       : 1024
Nếu đổi provider sau khi đã ingest, phải re-ingest lại toàn bộ (xem ingest.py).
"""
from abc import ABC, abstractmethod
from functools import lru_cache

from app.config import settings


class EmbeddingProvider(ABC):
    dimension: int

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Nhận list văn bản, trả về list vector tương ứng."""
        ...


class OpenAIEmbedding(EmbeddingProvider):
    dimension = 1536

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embedding_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in resp.data]


class GeminiEmbedding(EmbeddingProvider):
    dimension = 768

    def __init__(self):
        import google.generativeai as genai
        genai.configure(api_key=settings.gemini_api_key)
        self._genai = genai
        self.model = f"models/{settings.gemini_embedding_model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Gemini API hiện chỉ nhận từng text một cho embed_content (batch có ở batch API riêng)
        out = []
        for t in texts:
            r = self._genai.embed_content(model=self.model, content=t)
            out.append(r["embedding"])
        return out


class LocalEmbedding(EmbeddingProvider):
    dimension = 1024

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(settings.local_embedding_model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Cache lại instance — tránh load lại model local hoặc tạo client mỗi lần gọi."""
    provider = settings.embedding_provider.lower()
    if provider == "openai":
        return OpenAIEmbedding()
    if provider == "gemini":
        return GeminiEmbedding()
    if provider == "local":
        return LocalEmbedding()
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider}")

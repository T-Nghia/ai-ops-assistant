"""
Hybrid search = dense vector search (semantic, qua Qdrant)
              + sparse search (keyword, qua BM25)
              -> combine bằng Reciprocal Rank Fusion (RRF)
              -> rerank top-k bằng cross-encoder

Vì sao cần cả hai: dense tốt cho câu hỏi diễn đạt khác từ ngữ với tài liệu
("mất bao lâu để được duyệt PR" vs. "code review... within one business day"),
nhưng kém với từ khóa chính xác (mã lỗi, tên field, con số cụ thể) — BM25 xử lý
tốt phần đó. Kết hợp cả hai luôn tốt hơn dùng riêng một loại.

v1: BM25 build in-memory từ toàn bộ chunk trong Postgres mỗi lần khởi động app
(chấp nhận được ở quy mô nhỏ). Ở production thật với hàng trăm nghìn chunk,
BM25 nên chuyển sang Qdrant's built-in sparse vectors hoặc Elasticsearch.
"""
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from app.config import settings
from app.db.postgres import get_connection
from app.rag.embedding import get_embedding_provider


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    score: float


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


@lru_cache(maxsize=1)
def _load_bm25_index():
    """Load toàn bộ chunk từ Postgres, build BM25 index. Cache lại trong process."""
    with get_connection() as conn:
        rows = conn.execute("SELECT source, chunk_index, text FROM chunks").fetchall()

    corpus = [r["text"] for r in rows]
    tokenized_corpus = [_tokenize(t) for t in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, rows


def _dense_search(query: str, top_k: int) -> list[RetrievedChunk]:
    provider = get_embedding_provider()
    query_vector = provider.embed([query])[0]

    client = QdrantClient(url=settings.qdrant_url)
    hits = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=top_k,
    ).points

    return [
        RetrievedChunk(
            text=h.payload["text"],
            source=h.payload["source"],
            chunk_index=h.payload["chunk_index"],
            score=h.score,
        )
        for h in hits
    ]


def _sparse_search(query: str, top_k: int) -> list[RetrievedChunk]:
    bm25, rows = _load_bm25_index()
    scores = bm25.get_scores(_tokenize(query))

    ranked = sorted(zip(rows, scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        RetrievedChunk(text=r["text"], source=r["source"], chunk_index=r["chunk_index"], score=float(s))
        for r, s in ranked
    ]


def _reciprocal_rank_fusion(
    dense: list[RetrievedChunk], sparse: list[RetrievedChunk], k: int = 60
) -> list[RetrievedChunk]:
    """
    RRF: score = sum(1 / (k + rank)) qua các danh sách xếp hạng.
    Không cần chuẩn hóa score giữa hai hệ thống khác thang đo (cosine similarity
    vs BM25 score) — đây là lý do RRF được dùng phổ biến để combine hybrid search.
    """
    def key(chunk: RetrievedChunk):
        return (chunk.source, chunk.chunk_index)

    fused_scores: dict[tuple, float] = {}
    chunk_lookup: dict[tuple, RetrievedChunk] = {}

    for rank_list in (dense, sparse):
        for rank, chunk in enumerate(rank_list):
            k_key = key(chunk)
            fused_scores[k_key] = fused_scores.get(k_key, 0.0) + 1.0 / (k + rank + 1)
            chunk_lookup[k_key] = chunk

    ranked_keys = sorted(fused_scores, key=lambda k_: fused_scores[k_], reverse=True)
    return [
        RetrievedChunk(
            text=chunk_lookup[k_].text,
            source=chunk_lookup[k_].source,
            chunk_index=chunk_lookup[k_].chunk_index,
            score=fused_scores[k_],
        )
        for k_ in ranked_keys
    ]


@lru_cache(maxsize=1)
def _get_reranker():
    if settings.reranker_provider == "local":
        from sentence_transformers import CrossEncoder
        return CrossEncoder(settings.local_reranker_model)
    raise NotImplementedError("Cohere reranker: implement khi cần, xem README phần v1.1")


def _rerank(query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    if not chunks:
        return []
    reranker = _get_reranker()
    pairs = [(query, c.text) for c in chunks]
    scores = reranker.predict(pairs)

    reranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        RetrievedChunk(text=c.text, source=c.source, chunk_index=c.chunk_index, score=float(s))
        for c, s in reranked
    ]


def retrieve(query: str, top_k: int = 4, candidate_k: int = 15) -> list[RetrievedChunk]:
    """Entry point chính: hybrid search -> RRF -> rerank -> trả top_k cuối cùng."""
    dense = _dense_search(query, candidate_k)
    sparse = _sparse_search(query, candidate_k)
    fused = _reciprocal_rank_fusion(dense, sparse)
    return _rerank(query, fused[:candidate_k], top_k)

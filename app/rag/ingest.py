"""
Chạy: python -m app.rag.ingest

Pipeline:
  1. Đọc toàn bộ .md trong data/docs/
  2. Chunk từng file
  3. Embed tất cả chunk (batch) qua provider đang chọn trong .env
  4. Lưu text gốc vào Postgres (bảng chunks)
  5. Lưu vector vào Qdrant, kèm payload đủ để trace ngược lại Postgres

Lưu ý: collection Qdrant được tạo với dimension khớp provider embedding hiện tại.
Nếu đổi EMBEDDING_PROVIDER sau này, phải xóa collection cũ và ingest lại
(chạy lại script này với --recreate).
"""
import argparse
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings
from app.db.postgres import get_connection, init_schema
from app.rag.chunking import chunk_all_docs
from app.rag.embedding import get_embedding_provider

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"


def ensure_collection(client: QdrantClient, dimension: int, recreate: bool):
    exists = client.collection_exists(settings.qdrant_collection)
    if exists and recreate:
        client.delete_collection(settings.qdrant_collection)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection '{settings.qdrant_collection}' (dim={dimension})")


def run_ingest(recreate: bool = False):
    init_schema()

    chunks = chunk_all_docs(DOCS_DIR)
    if not chunks:
        print(f"Không tìm thấy file .md nào trong {DOCS_DIR}")
        return
    print(f"Đã chunk {len(chunks)} đoạn từ {DOCS_DIR}")

    provider = get_embedding_provider()
    print(f"Đang embed bằng provider: {settings.embedding_provider} (dim={provider.dimension})")
    vectors = provider.embed([c.text for c in chunks])

    qdrant = QdrantClient(url=settings.qdrant_url)
    ensure_collection(qdrant, provider.dimension, recreate)

    points = []
    pg_rows = []
    for chunk, vector in zip(chunks, vectors):
        point_id = str(uuid.uuid4())
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,  # giữ luôn text trong payload để retrieval khỏi phải join Postgres ở v1
                },
            )
        )
        pg_rows.append((point_id, chunk.source, chunk.chunk_index, chunk.text))

    qdrant.upsert(collection_name=settings.qdrant_collection, points=points)
    print(f"Đã upsert {len(points)} vector vào Qdrant collection '{settings.qdrant_collection}'")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (id, source, chunk_index, text)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                pg_rows,
            )
        conn.commit()
    print(f"Đã lưu {len(pg_rows)} chunk vào Postgres")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true", help="Xóa và tạo lại Qdrant collection từ đầu")
    args = parser.parse_args()
    run_ingest(recreate=args.recreate)
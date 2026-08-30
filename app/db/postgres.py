"""
Postgres dùng để lưu text gốc của chunk (Qdrant chỉ lưu vector + payload nhỏ).
Lý do tách riêng: dễ query/sửa/audit nội dung mà không đụng vào vector DB,
và đây cũng là nơi sau này lưu bảng memory, eval results, v.v.
"""
import psycopg
from psycopg.rows import dict_row

from app.config import settings


def get_connection():
    return psycopg.connect(settings.postgres_dsn, row_factory=dict_row)


def init_schema():
    """Chạy 1 lần khi setup — tạo bảng nếu chưa có."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id UUID PRIMARY KEY,
                source TEXT NOT NULL,
                chunk_index INT NOT NULL,
                text TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT now()
            );
        """)
        conn.commit()


if __name__ == "__main__":
    init_schema()
    print("Postgres schema initialized: table `chunks` ready.")

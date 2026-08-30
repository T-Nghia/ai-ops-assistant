"""
Checkpointer là cơ chế LangGraph dùng để lưu lại toàn bộ state của graph
(bao gồm lịch sử message) vào Postgres, khóa theo `thread_id`. Nhờ đó:
  - Agent nhớ được hội thoại cũ khi gọi lại với cùng thread_id (memory).
  - Có thể pause/resume, hoặc time-travel xem lại state ở bước bất kỳ
    (không dùng ở v3 này, nhưng là lý do checkpointer tồn tại).

Lưu ý production: ở đây dùng 1 connection Postgres duy nhất, giữ mở suốt
vòng đời app — đủ cho dự án học tập/demo. Ở scale thật, nên dùng
psycopg_pool.ConnectionPool thay vì 1 connection đơn để chịu được nhiều
request đồng thời.
"""
from functools import lru_cache

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from app.config import settings


@lru_cache(maxsize=1)
def get_checkpointer() -> PostgresSaver:
    # autocommit=True và row_factory=dict_row là bắt buộc — thiếu 1 trong 2
    # sẽ lỗi khi PostgresSaver đọc/ghi checkpoint (lỗi phổ biến khi setup).
    conn = psycopg.connect(settings.postgres_dsn, autocommit=True, row_factory=dict_row)
    checkpointer = PostgresSaver(conn)
    checkpointer.setup()  # tạo bảng checkpoint nếu chưa có — idempotent, gọi lại vẫn an toàn
    return checkpointer

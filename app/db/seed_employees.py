"""
Chạy: python -m app.db.seed_employees

Tạo bảng `employees` giả lập — data source có cấu trúc (khác với `chunks`
là unstructured text) để agent có 2 loại tool khác bản chất nhau:
  - search_docs      : tìm trong văn bản (semantic)
  - query_employees   : tra cứu structured data (exact match / filter)

Đây là tình huống rất thật trong công ty: "ai đang on-call tuần này",
"ai trong team platform" — loại câu hỏi RAG-trên-text trả lời kém vì
cần độ chính xác tuyệt đối, không phải suy luận ngữ nghĩa.
"""
from app.db.postgres import get_connection

EMPLOYEES = [
    ("Linh Nguyen", "Platform", "Backend Engineer", "on-call", "linh.nguyen@company.com"),
    ("Minh Tran", "Platform", "Senior Backend Engineer", "available", "minh.tran@company.com"),
    ("Huy Pham", "Growth", "Frontend Engineer", "available", "huy.pham@company.com"),
    ("Anh Le", "Growth", "Engineering Manager", "available", "anh.le@company.com"),
    ("Trang Vo", "Data", "Data Engineer", "available", "trang.vo@company.com"),
    ("Duc Hoang", "Platform", "DevOps Engineer", "available", "duc.hoang@company.com"),
    ("Mai Bui", "Security", "Security Engineer", "on-call", "mai.bui@company.com"),
    ("Son Dang", "Data", "ML Engineer", "available", "son.dang@company.com"),
]


def init_and_seed():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                team TEXT NOT NULL,
                role TEXT NOT NULL,
                status TEXT NOT NULL,   -- 'available' | 'on-call' | 'off'
                email TEXT NOT NULL
            );
        """)
        conn.execute("DELETE FROM employees")  # idempotent: chạy lại không bị trùng
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO employees (name, team, role, status, email)
                VALUES (%s, %s, %s, %s, %s)
                """,
                EMPLOYEES,
            )
        conn.commit()
    print(f"Đã seed {len(EMPLOYEES)} nhân viên vào bảng `employees`")


if __name__ == "__main__":
    init_and_seed()

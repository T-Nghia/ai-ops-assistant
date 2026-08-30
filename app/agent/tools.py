"""
Mỗi tool gồm 2 phần tách biệt:
  1. Schema (dict theo format Anthropic tool-use) — mô tả cho LLM biết
     tool này làm gì, nhận tham số gì, để LLM tự quyết định khi nào gọi.
  2. Hàm thực thi thật — chạy khi agent loop nhận được tool_use block.

Tách riêng TOOLS (schema) và TOOL_FUNCTIONS (implementation) để agent loop
chỉ cần biết tên tool -> gọi đúng hàm, không cần if/else cứng theo từng tool.
"""
import json

from app.db.postgres import get_connection
from app.rag.retrieval import retrieve

# ---------- Schema (Anthropic tool-use format) ----------

TOOLS = [
    {
        "name": "search_docs",
        "description": (
            "Tìm kiếm trong tài liệu nội bộ công ty (onboarding, engineering "
            "guidelines, API/data policy...). Dùng khi câu hỏi liên quan đến "
            "quy trình, chính sách, hướng dẫn — loại thông tin cần diễn giải "
            "từ văn bản, không phải tra cứu số liệu chính xác."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Câu hỏi hoặc từ khóa cần tìm trong tài liệu",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "query_employees",
        "description": (
            "Tra cứu thông tin nhân viên: tên, team, vai trò, trạng thái "
            "(available/on-call/off), email. Dùng khi câu hỏi cần dữ liệu "
            "chính xác về con người/tổ chức — ví dụ 'ai đang on-call', "
            "'ai trong team Platform' — KHÔNG dùng search_docs cho loại câu hỏi này."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "team": {
                    "type": "string",
                    "description": "Lọc theo tên team (vd 'Platform'). Bỏ trống nếu không lọc theo team.",
                },
                "status": {
                    "type": "string",
                    "description": "Lọc theo trạng thái: 'available' | 'on-call' | 'off'. Bỏ trống nếu không lọc.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "update_employee_status",
        "description": (
            "GHI DỮ LIỆU: đổi trạng thái (available/on-call/off) của 1 nhân "
            "viên. Dùng khi người dùng yêu cầu rõ ràng thay đổi trạng thái ai "
            "đó (vd 'chuyển X sang on-call', 'X đã off rồi'). Đây là hành "
            "động có thể ảnh hưởng đến lịch trực thật — LUÔN cần xác nhận "
            "trước khi thực hiện."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Tên nhân viên cần đổi trạng thái"},
                "new_status": {
                    "type": "string",
                    "description": "Trạng thái mới: 'available' | 'on-call' | 'off'",
                },
            },
            "required": ["name", "new_status"],
        },
    },
]


# ---------- Implementation ----------

def _search_docs(query: str) -> str:
    chunks = retrieve(query, top_k=4)
    if not chunks:
        return "Không tìm thấy thông tin liên quan trong tài liệu."
    return "\n\n".join(f"[{c.source}] {c.text}" for c in chunks)


def _query_employees(team: str = "", status: str = "") -> str:
    sql = "SELECT name, team, role, status, email FROM employees WHERE 1=1"
    params = []
    if team:
        sql += " AND team ILIKE %s"
        params.append(team)
    if status:
        sql += " AND status = %s"
        params.append(status)

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    if not rows:
        return "Không tìm thấy nhân viên nào khớp điều kiện."
    return json.dumps(rows, ensure_ascii=False, indent=2)


def _update_employee_status(name: str, new_status: str) -> str:
    """
    Hành động GHI dữ liệu (khác với 2 tool trên chỉ ĐỌC) — đổi trạng thái
    on-call/available/off của 1 nhân viên. Đây là tool "rủi ro" dùng để demo
    human-in-the-loop ở v4: agent phải dừng lại xin xác nhận trước khi chạy
    tool này, không được tự ý thực thi như tool đọc dữ liệu.
    """
    if new_status not in ("available", "on-call", "off"):
        return f"Lỗi: status '{new_status}' không hợp lệ (chỉ chấp nhận: available, on-call, off)"

    with get_connection() as conn:
        result = conn.execute(
            "UPDATE employees SET status = %s WHERE name ILIKE %s RETURNING name, status",
            (new_status, name),
        ).fetchone()
        conn.commit()

    if not result:
        return f"Không tìm thấy nhân viên tên '{name}'"
    return f"Đã cập nhật: {result['name']} -> status = {result['status']}"


TOOL_FUNCTIONS = {
    "search_docs": lambda input_: _search_docs(**input_),
    "query_employees": lambda input_: _query_employees(**input_),
    "update_employee_status": lambda input_: _update_employee_status(**input_),
}

# Tool nào được coi là "rủi ro" (ghi dữ liệu) — v4 dùng list này để quyết định
# tool nào cần dừng lại xin xác nhận người dùng trước khi chạy, tool nào
# (chỉ đọc) được chạy thẳng không cần hỏi.
RISKY_TOOLS = {"update_employee_status"}


def run_tool(name: str, tool_input: dict) -> str:
    """Entry point duy nhất agent loop gọi vào — không cần biết chi tiết từng tool."""
    if name not in TOOL_FUNCTIONS:
        return f"Lỗi: không có tool tên '{name}'"
    try:
        return TOOL_FUNCTIONS[name](tool_input)
    except Exception as e:
        return f"Lỗi khi chạy tool '{name}': {e}"

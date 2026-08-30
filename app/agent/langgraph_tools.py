"""
LangGraph cần tool ở định dạng LangChain (@tool decorator), khác với schema
dict thủ công dùng ở v2 (app/agent/tools.py với raw Anthropic API).

Để không viết lại logic 2 lần, các hàm bên dưới CHỈ là lớp bọc mỏng gọi
lại đúng implementation đã có ở v2 (_search_docs, _query_employees).
Docstring của mỗi hàm chính là "description" mà LLM đọc để quyết định
có nên gọi tool này không — LangChain lấy docstring tự động, không cần
viết schema dict như v2 nữa.
"""
from langchain_core.tools import tool

from app.agent.tools import RISKY_TOOLS, _query_employees, _search_docs, _update_employee_status


@tool
def search_docs(query: str) -> str:
    """Tìm kiếm trong tài liệu nội bộ công ty (onboarding, engineering
    guidelines, API/data policy...). Dùng khi câu hỏi liên quan đến quy
    trình, chính sách, hướng dẫn — loại thông tin cần diễn giải từ văn bản,
    không phải tra cứu số liệu chính xác.

    Args:
        query: Câu hỏi hoặc từ khóa cần tìm trong tài liệu.
    """
    return _search_docs(query)


@tool
def query_employees(team: str = "", status: str = "") -> str:
    """Tra cứu thông tin nhân viên: tên, team, vai trò, trạng thái
    (available/on-call/off), email. Dùng khi câu hỏi cần dữ liệu chính xác
    về con người/tổ chức — ví dụ 'ai đang on-call', 'ai trong team Platform'
    — KHÔNG dùng search_docs cho loại câu hỏi này.

    Args:
        team: Lọc theo tên team (vd 'Platform'). Bỏ trống nếu không lọc.
        status: Lọc theo trạng thái: 'available' | 'on-call' | 'off'. Bỏ trống nếu không lọc.
    """
    return _query_employees(team=team, status=status)


@tool
def update_employee_status(name: str, new_status: str) -> str:
    """GHI DỮ LIỆU: đổi trạng thái (available/on-call/off) của 1 nhân viên.
    Dùng khi người dùng yêu cầu rõ ràng thay đổi trạng thái ai đó. Hành động
    này ảnh hưởng đến lịch trực thật — luôn cần xác nhận trước khi thực hiện.

    Args:
        name: Tên nhân viên cần đổi trạng thái.
        new_status: Trạng thái mới: 'available' | 'on-call' | 'off'.
    """
    return _update_employee_status(name=name, new_status=new_status)


ALL_TOOLS = [search_docs, query_employees, update_employee_status]

"""
Đây là "trái tim" của agent — viết tay bằng raw Anthropic API, không qua
LangChain/LangGraph, để thấy rõ cơ chế thật:

  1. Gửi message + danh sách tool cho LLM
  2. LLM trả về: hoặc text (câu trả lời cuối), hoặc tool_use block (muốn gọi tool)
  3. Nếu là tool_use: chạy tool thật -> lấy kết quả -> gửi lại cho LLM dưới
     dạng tool_result -> quay lại bước 2
  4. Nếu là text thuần (không có tool_use): đó là câu trả lời cuối, dừng loop

Mọi framework (LangGraph, CrewAI...) về bản chất đều làm đúng vòng lặp này,
chỉ khác nhau ở cách quản lý state/error/retry xung quanh nó.
"""
from dataclasses import dataclass, field

from anthropic import Anthropic
from langfuse.decorators import langfuse_context, observe

from app.agent.tools import TOOLS, run_tool
from app.config import settings

MAX_ITERATIONS = 6  # chặn loop vô hạn nếu LLM cứ gọi tool mãi không dừng

SYSTEM_PROMPT = """Bạn là trợ lý AI Ops nội bộ công ty. Bạn có 2 tool:
- search_docs: tra cứu tài liệu/chính sách công ty
- query_employees: tra cứu thông tin nhân viên (team, vai trò, trạng thái)

Chọn đúng tool theo bản chất câu hỏi. Có thể gọi nhiều tool nếu câu hỏi cần
kết hợp thông tin. Nếu không tool nào phù hợp hoặc không tìm thấy thông tin,
nói rõ là không có dữ liệu, không được bịa. Luôn trả lời bằng tiếng Việt."""


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)  # log lại để hiển thị/debug
    iterations: int = 0


@observe()
def run_agent(user_message: str) -> AgentResult:
    client = Anthropic(api_key=settings.anthropic_api_key)
    messages = [{"role": "user", "content": user_message}]
    tool_call_log = []

    for iteration in range(1, MAX_ITERATIONS + 1):
        response = client.messages.create(
            model=settings.llm_model,  # dùng model Anthropic, xem README v2 vì sao cố định provider này
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Không có tool_use nào trong response -> đây là câu trả lời cuối
        if response.stop_reason != "tool_use":
            final_text = "".join(block.text for block in response.content if block.type == "text")
            langfuse_context.update_current_observation(
                output={"answer": final_text},
                metadata={"iterations": iteration, "tool_calls": len(tool_call_log)},
            )
            return AgentResult(answer=final_text, tool_calls=tool_call_log, iterations=iteration)

        # Có tool_use -> lưu lại toàn bộ response (kể cả phần text nếu có) vào history
        messages.append({"role": "assistant", "content": response.content})

        # Một response có thể chứa nhiều tool_use block cùng lúc -> chạy hết, gửi hết kết quả
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            result_text = run_tool(block.name, block.input)
            tool_call_log.append({"tool": block.name, "input": block.input, "output": result_text})

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result_text,
            })

        messages.append({"role": "user", "content": tool_results})

    # Vượt quá MAX_ITERATIONS mà chưa có câu trả lời cuối -> trả lỗi rõ ràng thay vì treo
    return AgentResult(
        answer="Xin lỗi, câu hỏi này cần quá nhiều bước xử lý và vượt giới hạn an toàn. Vui lòng hỏi cụ thể hơn.",
        tool_calls=tool_call_log,
        iterations=MAX_ITERATIONS,
    )

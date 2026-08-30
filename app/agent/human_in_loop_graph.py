"""
Human-in-the-loop: khác với v3 (ToolNode tự động chạy MỌI tool ngay khi LLM
gọi), ở đây có 1 node tự viết thay ToolNode — kiểm tra tool nào "rủi ro"
(nằm trong RISKY_TOOLS, xem app/agent/tools.py) thì DỪNG LẠI, gọi
`interrupt()` để hỏi xác nhận, chỉ thực thi sau khi có approve.

Cơ chế `interrupt()` (đã verify bằng test thật, xem README v4):
  - Lần đầu graph chạy tới `interrupt(value)` trong 1 node -> graph PAUSE,
    trả về `__interrupt__` chứa `value` cho client, KHÔNG thực thi tiếp.
  - Client gửi lại `Command(resume=X)` với cùng thread_id -> graph resume,
    chạy LẠI node đó TỪ ĐẦU, nhưng lần này `interrupt()` trả về ngay giá
    trị X (không pause nữa) -> code tiếp tục chạy như bình thường.
  - Vì node chạy lại từ đầu khi resume, phần code TRƯỚC lệnh interrupt()
    phải idempotent (chạy lại nhiều lần không sao) — ở đây chỉ là đọc
    tool_calls, không có side-effect nên an toàn.

Graph:
    START -> agent -> (tool_call?) -> execute_tools -> agent -> ... -> END
                                          |
                                    (tool rủi ro?) -> interrupt() -> chờ resume
"""
from functools import lru_cache

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langfuse.decorators import langfuse_context, observe
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

from app.agent.checkpointer import get_checkpointer
from app.agent.langgraph_tools import ALL_TOOLS
from app.agent.tools import RISKY_TOOLS
from app.config import settings
from app.safety.pii import redact_pii
from app.safety.prompt_injection import SAFETY_SYSTEM_ADDENDUM, wrap_tool_output

TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

SYSTEM_PROMPT = (
    """Bạn là trợ lý AI Ops nội bộ công ty. Bạn có 3 tool:
- search_docs: tra cứu tài liệu/chính sách công ty (đọc, không cần xác nhận)
- query_employees: tra cứu thông tin nhân viên (đọc, không cần xác nhận)
- update_employee_status: ĐỔI trạng thái nhân viên (ghi dữ liệu — hệ thống
  sẽ tự động dừng lại xin xác nhận người dùng trước khi thực thi, bạn không
  cần tự hỏi lại, cứ gọi tool bình thường khi người dùng yêu cầu).

Chọn đúng tool theo yêu cầu. Nếu không tool nào phù hợp hoặc không tìm thấy
thông tin, nói rõ là không có dữ liệu, không được bịa. Luôn trả lời bằng
tiếng Việt."""
    + SAFETY_SYSTEM_ADDENDUM
)


def _call_model(state: MessagesState) -> dict:
    llm = ChatAnthropic(model=settings.llm_model, api_key=settings.anthropic_api_key).bind_tools(ALL_TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def _execute_tools(state: MessagesState) -> dict:
    last_message: AIMessage = state["messages"][-1]
    tool_messages = []

    for call in last_message.tool_calls:
        tool_name = call["name"]

        if tool_name in RISKY_TOOLS:
            # PAUSE tại đây. `value` là những gì client thấy trong
            # `__interrupt__` để hiển thị cho người dùng xác nhận.
            decision = interrupt({
                "tool": tool_name,
                "args": call["args"],
                "message": (
                    f"Agent muốn gọi '{tool_name}' với tham số {call['args']}. "
                    f"Xác nhận thực hiện?"
                ),
            })
            # `decision` chính là giá trị client gửi qua Command(resume=...)
            if not decision.get("approved"):
                tool_messages.append(ToolMessage(
                    content=(
                        f"Người dùng đã TỪ CHỐI thực hiện hành động này."
                        f" Lý do: {decision.get('reason') or 'không nêu rõ'}."
                        f" Không thực thi, hãy thông báo lại cho người dùng."
                    ),
                    tool_call_id=call["id"],
                ))
                continue

        tool_obj = TOOLS_BY_NAME[tool_name]
        raw_result = str(tool_obj.invoke(call["args"]))
        # Bọc + quét injection TRƯỚC khi đưa vào ToolMessage gửi lại cho LLM
        # — xem app/safety/prompt_injection.py. Áp dụng cho MỌI tool, không
        # chỉ search_docs, vì bất kỳ dữ liệu bên ngoài nào (kể cả từ DB nếu
        # sau này có nguồn ghi từ bên thứ 3) cũng nên coi là không tin cậy.
        safe_result = wrap_tool_output(tool_name, raw_result)
        tool_messages.append(ToolMessage(content=raw_result, tool_call_id=call["id"]))

    return {"messages": tool_messages}


def _route_after_agent(state: MessagesState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "execute_tools"
    return END


@lru_cache(maxsize=1)
def get_hitl_graph():
    builder = StateGraph(MessagesState)
    builder.add_node("agent", _call_model)
    builder.add_node("execute_tools", _execute_tools)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", _route_after_agent, {"execute_tools": "execute_tools", END: END})
    builder.add_edge("execute_tools", "agent")

    return builder.compile(checkpointer=get_checkpointer())


def _config(thread_id: str) -> dict:
    # Prefix "v4:" để tách namespace khỏi thread_id của v3 — cùng checkpointer
    # (Postgres) được dùng chung giữa các graph, không prefix sẽ bị đụng
    # state nếu người dùng lỡ dùng trùng thread_id giữa 2 version.
    return {"configurable": {"thread_id": f"v4:{thread_id}"}}


def _extract_pending_confirmation(result: dict) -> dict | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    return interrupts[0].value  # v4 chỉ xử lý 1 interrupt tại 1 thời điểm


@observe()
def run_agent_v4(thread_id: str, message: str) -> dict:
    """
    Trả về:
      {"status": "completed", "answer": "..."}
      hoặc
      {"status": "pending_confirmation", "confirmation": {tool, args, message}}
    Khi "pending_confirmation": gọi resume_agent_v4() với cùng thread_id để
    tiếp tục, KHÔNG gọi lại run_agent_v4() (sẽ tạo nhánh hội thoại mới).
    """
    graph = get_hitl_graph()
    config = _config(thread_id)

    result = graph.invoke({"messages": [HumanMessage(content=message)]}, config)
    return _build_response(result, thread_id, message)


@observe()
def resume_agent_v4(thread_id: str, approved: bool, reason: str = "") -> dict:
    graph = get_hitl_graph()
    config = _config(thread_id)

    result = graph.invoke(Command(resume={"approved": approved, "reason": reason}), config)
    return _build_response(result, thread_id, f"[resume approved={approved}]")


def _build_response(result: dict, thread_id: str, log_input: str) -> dict:
    pending = _extract_pending_confirmation(result)

    if pending is not None:
        # redact_pii CHỈ áp dụng cho dữ liệu gửi lên Langfuse — object
        # `pending` trả về client (biến `confirmation` bên dưới) giữ nguyên
        # bản gốc, vì người dùng cần thấy đúng thông tin để xác nhận.
        langfuse_context.update_current_observation(
            input={"thread_id": thread_id, "message": redact_pii(log_input)},
            output={"status": "pending_confirmation", "confirmation": redact_pii(str(pending))},
        )
        return {"status": "pending_confirmation", "confirmation": pending, "answer": None}

    final_message = result["messages"][-1]
    langfuse_context.update_current_observation(
        input={"thread_id": thread_id, "message": redact_pii(log_input)},
        output={"status": "completed", "answer": redact_pii(final_message.content)},
    )
    return {"status": "completed", "confirmation": None, "answer": final_message.content}

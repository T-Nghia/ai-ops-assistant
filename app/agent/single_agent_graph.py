"""
Đây là bản LangGraph của chính agent loop viết tay ở app/agent/loop.py (v2).
So sánh 2 file sẽ thấy: cơ chế giống hệt nhau (reasoning -> tool -> observation
-> lặp), chỉ khác là LangGraph quản lý vòng lặp bằng graph (node + edge) thay
vì vòng `for` thủ công, và có checkpointing built-in để nhớ hội thoại qua
nhiều request khác nhau — thứ v2 không có (mỗi request v2 là 1 cuộc hội
thoại độc lập, quên ngay khi request kết thúc).

Graph:
    START -> agent -> (có tool_call?) -> tools -> agent -> ... -> END
                    -> (không tool_call) -> END
"""
from functools import lru_cache

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langfuse.decorators import langfuse_context, observe
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.checkpointer import get_checkpointer
from app.agent.langgraph_tools import ALL_TOOLS
from app.config import settings

SYSTEM_PROMPT = """Bạn là trợ lý AI Ops nội bộ công ty. Bạn có 2 tool:
- search_docs: tra cứu tài liệu/chính sách công ty
- query_employees: tra cứu thông tin nhân viên (team, vai trò, trạng thái)

Chọn đúng tool theo bản chất câu hỏi. Có thể gọi nhiều tool nếu câu hỏi cần
kết hợp thông tin. Nếu không tool nào phù hợp hoặc không tìm thấy thông tin,
nói rõ là không có dữ liệu, không được bịa. Luôn trả lời bằng tiếng Việt.

Bạn có khả năng nhớ lại các tin nhắn trước đó trong cùng hội thoại — nếu
người dùng hỏi về điều đã nói trước đó, hãy dùng lịch sử hội thoại để trả lời."""


def _call_model(state: MessagesState) -> dict:
    llm = ChatAnthropic(model=settings.llm_model, api_key=settings.anthropic_api_key).bind_tools(ALL_TOOLS)
    # SystemMessage được thêm mỗi lần gọi nhưng KHÔNG return -> không bị lưu
    # trùng lặp vào state qua các vòng lặp, chỉ dùng để hướng dẫn model lần này.
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


@lru_cache(maxsize=1)
def get_agent_graph():
    builder = StateGraph(MessagesState)
    builder.add_node("agent", _call_model)
    builder.add_node("tools", ToolNode(ALL_TOOLS))

    builder.add_edge(START, "agent")
    # tools_condition tự đọc AIMessage cuối: có tool_calls -> "tools", không có -> END
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=get_checkpointer())


@observe()
def run_agent_v3(thread_id: str, message: str) -> str:
    """
    thread_id: định danh hội thoại (vd user_id, session_id). Gọi lại với
    cùng thread_id -> agent nhớ được các tin nhắn trước; đổi thread_id khác
    -> agent bắt đầu hội thoại mới, không nhớ gì.
    """
    graph = get_agent_graph()
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke({"messages": [HumanMessage(content=message)]}, config)
    final_message = result["messages"][-1]

    langfuse_context.update_current_observation(
        input={"thread_id": thread_id, "message": message},
        output={"answer": final_message.content},
        metadata={"total_messages_in_thread": len(result["messages"])},
    )
    return final_message.content

"""
Multi-agent pattern kiểu "supervisor": thay vì 1 agent có tất cả tool (như
single_agent_graph.py), chia thành các specialist hẹp — mỗi agent chỉ biết
1 việc, và có 1 "supervisor" (cũng là LLM) đứng giữa quyết định nên gọi
specialist nào tiếp theo, hay đã đủ thông tin để kết thúc.

Vì sao pattern này tồn tại trong thực tế (không chỉ để cho vui):
  - Mỗi specialist có system prompt/tool riêng, ngắn gọn, tập trung -> ít bị
    "phân tâm" hơn 1 agent ôm hết mọi tool, dễ kiểm soát chất lượng hơn.
  - Dễ audit: nhìn route_log biết chính xác agent nào chịu trách nhiệm phần
    nào của câu trả lời.
  - Dễ mở rộng: thêm specialist mới không phải sửa prompt của agent cũ.

Graph:
    START -> supervisor -> (route) -> docs_specialist -----> supervisor
                         -> (route) -> employees_specialist -> supervisor
                         -> (route="finish") -> END
"""
import operator
from functools import lru_cache
from typing import Annotated, Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langfuse.decorators import langfuse_context, observe
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from app.agent.checkpointer import get_checkpointer
from app.agent.langgraph_tools import query_employees, search_docs
from app.config import settings

MAX_SUPERVISOR_HOPS = 6  # chặn vòng lặp supervisor <-> specialist vô hạn


class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
    next: str
    # operator.add -> mỗi node return route_log mới sẽ được NỐI vào list cũ,
    # không ghi đè -> giữ lại toàn bộ lịch sử quyết định của supervisor.
    route_log: Annotated[list[dict], operator.add]


class RouteDecision(BaseModel):
    next: Literal["docs_specialist", "employees_specialist", "finish"] = Field(
        description="Specialist nào nên xử lý tiếp theo, hoặc 'finish' nếu đã đủ thông tin trả lời."
    )
    reasoning: str = Field(description="Lý do ngắn gọn cho quyết định này.")
    final_answer: str | None = Field(
        default=None,
        description=(
            "CHỈ điền khi next='finish'. Câu trả lời ĐẦY ĐỦ, tổng hợp toàn bộ "
            "thông tin mà các specialist đã cung cấp trong hội thoại, trả lời "
            "trực tiếp câu hỏi gốc của người dùng. Không được bỏ sót phần nào "
            "specialist nào đã tìm được — ví dụ nếu employees_specialist đã "
            "tìm ra tên người, PHẢI nêu tên đó trong câu trả lời cuối, không "
            "chỉ nói 'không có thông tin'. Để trống nếu next khác 'finish'."
        ),
    )


SUPERVISOR_PROMPT = """Bạn là supervisor điều phối 2 agent chuyên biệt:
- docs_specialist: CHỈ tra cứu được tài liệu/chính sách công ty (quy trình, quy định)
- employees_specialist: CHỈ tra cứu được thông tin nhân viên (ai, team nào, trạng thái gì)

Đọc lịch sử hội thoại, xác định câu hỏi gốc của người dùng cần thông tin gì.
Nếu cần thông tin mà chưa specialist nào cung cấp, route đến specialist đó.
Không route lại vào 1 specialist đã trả lời rồi trừ khi thực sự cần thêm.

Khi đã đủ thông tin, chọn 'finish' VÀ tự viết final_answer tổng hợp — bạn
là người duy nhất nhìn thấy TOÀN BỘ output của cả 2 specialist, nên chính
bạn (không phải specialist nào) chịu trách nhiệm ghép chúng thành 1 câu trả
lời đầy đủ, mạch lạc cho câu hỏi gốc. Không được bỏ sót thông tin bất kỳ
specialist nào đã tìm được."""

DOCS_SPECIALIST_PROMPT = """Bạn là specialist tra cứu tài liệu công ty.
Bạn CHỈ có 1 tool: search_docs. Dùng nó để trả lời câu hỏi liên quan đến
chính sách/quy trình. Trả lời ngắn gọn, đúng trọng tâm."""

EMPLOYEES_SPECIALIST_PROMPT = """Bạn là specialist tra cứu thông tin nhân viên.
Bạn CHỈ có 1 tool: query_employees. Dùng nó để trả lời câu hỏi về người/team/
trạng thái. Trả lời ngắn gọn, đúng trọng tâm."""


def _llm() -> ChatAnthropic:
    return ChatAnthropic(model=settings.llm_model, api_key=settings.anthropic_api_key)


def _ensure_ends_with_user(messages: list, filler_text: str) -> list:
    """
    Anthropic API từ chối request nếu message cuối cùng có role "assistant"
    (lỗi "does not support assistant message prefill"). Điều này xảy ra khi
    1 specialist vừa trả lời (AIMessage) rồi supervisor hoặc specialist khác
    gọi tiếp dựa trên state["messages"] — lúc đó message cuối là assistant.
    Chèn 1 HumanMessage chỉ dẫn ngắn để luôn hợp lệ; nếu message cuối đã là
    user/tool thì giữ nguyên, không thêm thừa.
    """
    if messages and getattr(messages[-1], "type", None) == "ai":
        return messages + [HumanMessage(content=filler_text)]
    return messages


SUPERVISOR_ROUTE_INSTRUCTION = (
    "Dựa trên toàn bộ hội thoại và thông tin các specialist đã cung cấp ở "
    "trên (nếu có), hãy quyết định bước tiếp theo."
)


def supervisor_node(state: SupervisorState) -> dict:
    structured_llm = _llm().with_structured_output(RouteDecision)
    messages = _ensure_ends_with_user(
        [SystemMessage(content=SUPERVISOR_PROMPT)] + state["messages"],
        SUPERVISOR_ROUTE_INSTRUCTION,
    )
    decision: RouteDecision = structured_llm.invoke(messages)

    result: dict = {
        "next": decision.next,
        "route_log": [{"next": decision.next, "reasoning": decision.reasoning}],
    }

    # Khi finish: chính supervisor (người duy nhất thấy toàn bộ context) phát
    # ra câu trả lời cuối, thay vì lấy nguyên message của specialist chạy
    # cuối cùng — tránh mất thông tin specialist khác đã tìm được trước đó.
    if decision.next == "finish":
        final_text = decision.final_answer or (
            "Đã đủ thông tin nhưng supervisor không tạo được câu trả lời tổng "
            "hợp — vui lòng thử lại."
        )
        result["messages"] = [AIMessage(content=final_text)]

    return result


def _run_single_tool_specialist(state: SupervisorState, tool, system_prompt: str) -> dict:
    """
    Specialist thu gọn: gọi LLM với đúng 1 tool bị "ép" phải cân nhắc dùng.
    Tối đa 1 vòng tool-call + 1 vòng tổng hợp câu trả lời (đủ cho tool đơn
    giản, không cần loop nhiều vòng như agent chính).
    """
    llm_with_tool = _llm().bind_tools([tool])
    # Cùng lý do như supervisor_node: nếu supervisor route sang specialist
    # này ngay sau khi 1 specialist khác vừa trả lời, state["messages"] có
    # thể kết thúc bằng AIMessage -> cần đảm bảo kết thúc bằng user trước
    # khi gọi Anthropic API.
    base_messages = _ensure_ends_with_user(
        [SystemMessage(content=system_prompt)] + state["messages"],
        "Hãy xử lý phần việc của bạn dựa trên yêu cầu ở trên.",
    )

    response = llm_with_tool.invoke(base_messages)
    new_messages = [response]

    if response.tool_calls:
        for call in response.tool_calls:
            result = tool.invoke(call["args"])
            new_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        followup = llm_with_tool.invoke(base_messages + new_messages)
        new_messages.append(followup)

    return {"messages": new_messages}


def docs_specialist_node(state: SupervisorState) -> dict:
    return _run_single_tool_specialist(state, search_docs, DOCS_SPECIALIST_PROMPT)


def employees_specialist_node(state: SupervisorState) -> dict:
    return _run_single_tool_specialist(state, query_employees, EMPLOYEES_SPECIALIST_PROMPT)


def _route_from_supervisor(state: SupervisorState) -> str:
    return state["next"]


@lru_cache(maxsize=1)
def get_supervisor_graph():
    builder = StateGraph(SupervisorState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("docs_specialist", docs_specialist_node)
    builder.add_node("employees_specialist", employees_specialist_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {"docs_specialist": "docs_specialist", "employees_specialist": "employees_specialist", "finish": END},
    )
    builder.add_edge("docs_specialist", "supervisor")
    builder.add_edge("employees_specialist", "supervisor")

    return builder.compile(checkpointer=get_checkpointer())


@observe()
def run_supervisor_agent(thread_id: str, message: str) -> dict:
    graph = get_supervisor_graph()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_SUPERVISOR_HOPS * 2}

    result = graph.invoke(
        {"messages": [HumanMessage(content=message)], "next": "", "route_log": []},
        config,
    )
    final_message = result["messages"][-1]

    langfuse_context.update_current_observation(
        input={"thread_id": thread_id, "message": message},
        output={"answer": final_message.content},
        metadata={"route_log": result["route_log"]},
    )
    return {"answer": final_message.content, "route_log": result["route_log"]}

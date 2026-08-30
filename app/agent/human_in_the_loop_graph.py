"""
Human-in-the-loop: agent KHONG duoc tu y chay hanh dong rui ro (ghi du lieu)
ma phai dung lai, trinh bay ro no dinh lam gi, va doi nguoi dung xac nhan
"dong y"/"tu choi" truoc khi tiep tuc. Day la yeu cau bat buoc trong moi he
thong agent production that co kha nang ghi/sua/xoa du lieu - khac han 2 tool
chi doc (search_docs, query_employees) chay thang khong can hoi.

Co che dung interrupt() cua LangGraph: goi ham nay ben trong 1 node se
PAUSE toan bo graph tai dung diem do, luu lai state vao checkpointer, va tra
quyen dieu khien ve cho caller (FastAPI endpoint) kem payload mo ta can xac
nhan gi. Muon chay tiep, goi lai graph voi Command(resume=...) - LangGraph
tu khoi phuc dung vi tri da dung, khong phai chay lai tu dau.

Graph:
    START -> agent -> (tool binh thuong?) -> tools -------> agent -> ...
                    -> (tool rui ro?)      -> human_review -> (dong y) -> tools -> agent
                                                             -> (tu choi) -> agent (bao da huy)
                    -> (khong tool nao)    -> END
"""
from functools import lru_cache

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, ToolMessage
from langfuse.decorators import langfuse_context, observe
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from app.agent.checkpointer import get_checkpointer
from app.agent.langgraph_tools import ALL_TOOLS
from app.agent.tools import RISKY_TOOLS
from app.config import settings

SYSTEM_PROMPT = """Ban la tro ly AI Ops noi bo cong ty. Ban co 3 tool:
- search_docs: tra cuu tai lieu/chinh sach cong ty (chi doc)
- query_employees: tra cuu thong tin nhan vien (chi doc)
- update_employee_status: doi trang thai nhan vien (GHI du lieu - se luon
  can xac nhan tu nguoi dung truoc khi thuc su chay, ban khong can tu hoi
  xac nhan trong loi van, he thong se tu xu ly viec do)

Chon dung tool theo ban chat cau hoi. Neu khong tool nao phu hop hoac khong
tim thay thong tin, noi ro la khong co du lieu, khong duoc bia. Luon tra loi
bang tieng Viet."""

_tool_by_name = {t.name: t for t in ALL_TOOLS}


def _call_model(state: MessagesState) -> dict:
    llm = ChatAnthropic(model=settings.llm_model, api_key=settings.anthropic_api_key).bind_tools(ALL_TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def _route_after_agent(state: MessagesState) -> str:
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return END
    if any(call["name"] in RISKY_TOOLS for call in last.tool_calls):
        return "human_review"
    return "tools"


def _human_review_node(state: MessagesState) -> dict:
    """
    Dung graph tai day, trinh bay ro tool sap chay + tham so, doi nguoi dung
    duyet. interrupt() tra ve dung gia tri duoc truyen vao khi resume qua
    Command(resume=...).
    """
    last = state["messages"][-1]
    risky_calls = [c for c in last.tool_calls if c["name"] in RISKY_TOOLS]

    decision = interrupt({
        "type": "confirmation_required",
        "message": "Agent muon thuc hien (cac) hanh dong ghi du lieu sau, ban co dong y khong?",
        "pending_actions": [{"tool": c["name"], "input": c["args"]} for c in risky_calls],
    })

    approved = bool(decision.get("approved")) if isinstance(decision, dict) else False

    if not approved:
        cancel_messages = [
            ToolMessage(content="Nguoi dung da TU CHOI hanh dong nay.", tool_call_id=c["id"])
            for c in risky_calls
        ]
        return {"messages": cancel_messages}

    result_messages = []
    for call in risky_calls:
        tool_fn = _tool_by_name[call["name"]]
        output = tool_fn.invoke(call["args"])
        result_messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
    return {"messages": result_messages}


@lru_cache(maxsize=1)
def get_hitl_graph():
    builder = StateGraph(MessagesState)
    builder.add_node("agent", _call_model)
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_node("human_review", _human_review_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", _route_after_agent, {"tools": "tools", "human_review": "human_review", END: END}
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("human_review", "agent")

    return builder.compile(checkpointer=get_checkpointer())


@observe()
def run_hitl_agent(thread_id: str, message: str) -> dict:
    """
    Goi cho tin nhan DAU TIEN cua 1 yeu cau. Neu agent can xac nhan, tra ve
    {"status": "waiting_confirmation", "pending": [...]} - khong co "answer".
    Client luc nay can goi resume_hitl_agent() voi quyet dinh cua nguoi dung.
    """
    graph = get_hitl_graph()
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke({"messages": [{"role": "user", "content": message}]}, config)
    return _format_result(result)


@observe()
def resume_hitl_agent(thread_id: str, approved: bool) -> dict:
    """Goi sau khi nguoi dung da xac nhan/tu choi, de graph chay tiep tu diem dung."""
    graph = get_hitl_graph()
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(Command(resume={"approved": approved}), config)
    return _format_result(result)


def _format_result(result: dict) -> dict:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        langfuse_context.update_current_observation(
            output={"status": "waiting_confirmation", "pending": payload.get("pending_actions")}
        )
        return {"status": "waiting_confirmation", "answer": None, "pending": payload.get("pending_actions")}

    final_message = result["messages"][-1]
    langfuse_context.update_current_observation(output={"status": "done", "answer": final_message.content})
    return {"status": "done", "answer": final_message.content, "pending": None}

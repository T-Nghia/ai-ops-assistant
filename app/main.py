"""
Test tí
Chạy: uvicorn app.main:app --reload --port 8000
Test: POST http://localhost:8000/ask  {"question": "..."}
"""
import os
from dotenv import load_dotenv

# 1. Nạp file .env trước khi import bất kỳ thư viện Langfuse nào
load_dotenv()

from app.config import settings

# 2. Ép Langfuse SDK nhận key trực tiếp từ config
os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
os.environ["LANGFUSE_HOST"] = settings.langfuse_host

from fastapi import FastAPI
from langfuse.decorators import langfuse_context, observe
from pydantic import BaseModel

from app.agent.human_in_loop_graph import resume_agent_v4, run_agent_v4
from app.agent.loop import run_agent
from app.agent.single_agent_graph import run_agent_v3
from app.agent.supervisor_graph import run_supervisor_agent
from app.config import settings
from app.llm import get_llm_provider
from app.rag.retrieval import retrieve

app = FastAPI(title="AI Ops Assistant")

SYSTEM_PROMPT = """Bạn là trợ lý nội bộ công ty. Chỉ trả lời dựa trên CONTEXT được cung cấp.
Nếu context không đủ thông tin để trả lời, nói rõ là không tìm thấy trong tài liệu,
KHÔNG được bịa thông tin. Luôn trích nguồn (tên file) cho mỗi thông tin bạn dùng."""


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]


def build_context(chunks) -> str:
    return "\n\n".join(f"[Nguồn: {c.source}]\n{c.text}" for c in chunks)


@observe()  # Langfuse: trace toàn bộ hàm này, gồm cả retrieval + generation bên trong
def answer_question(question: str) -> AskResponse:
    chunks = retrieve(question, top_k=4)
    context = build_context(chunks)

    langfuse_context.update_current_observation(
        input={"question": question},
        metadata={"num_chunks_retrieved": len(chunks), "llm_provider": settings.llm_provider},
    )

    llm = get_llm_provider()
    answer_text = llm.generate(
        system=SYSTEM_PROMPT,
        user_message=f"CONTEXT:\n{context}\n\nCÂU HỎI: {question}",
        max_tokens=800,
    )
    sources = sorted(set(c.source for c in chunks))

    return AskResponse(answer=answer_text, sources=sources)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """v1: RAG thuần — luôn retrieve rồi trả lời, không có lựa chọn tool."""
    return answer_question(req.question)


class AgentAskRequest(BaseModel):
    message: str


class AgentAskResponse(BaseModel):
    answer: str
    tool_calls: list[dict]
    iterations: int


@app.post("/agent/ask", response_model=AgentAskResponse)
def agent_ask(req: AgentAskRequest):
    """v2: Agent tự quyết định gọi tool nào (search_docs / query_employees / cả hai / không tool nào)."""
    result = run_agent(req.message)
    return AgentAskResponse(answer=result.answer, tool_calls=result.tool_calls, iterations=result.iterations)


@app.get("/health")
def health():
    return {"status": "ok"}


# ==================== v3: LangGraph ====================

class AgentV3Request(BaseModel):
    thread_id: str  # định danh hội thoại — dùng lại để agent nhớ ngữ cảnh
    message: str


class AgentV3Response(BaseModel):
    answer: str


@app.post("/agent/v3/ask", response_model=AgentV3Response)
def agent_v3_ask(req: AgentV3Request):
    """v3a: agent v2 nhưng refactor sang LangGraph, có checkpointing —
    gọi lại với cùng thread_id, agent nhớ được hội thoại trước đó."""
    answer = run_agent_v3(req.thread_id, req.message)
    return AgentV3Response(answer=answer)


class SupervisorAskResponse(BaseModel):
    answer: str
    route_log: list[dict]


@app.post("/agent/v3/supervisor/ask", response_model=SupervisorAskResponse)
def agent_v3_supervisor_ask(req: AgentV3Request):
    """v3b: multi-agent supervisor pattern — supervisor điều phối
    docs_specialist / employees_specialist, route_log cho thấy từng bước
    quyết định của supervisor."""
    result = run_supervisor_agent(req.thread_id, req.message)
    return SupervisorAskResponse(**result)


# ==================== v4: Human-in-the-loop ====================

class PendingConfirmation(BaseModel):
    tool: str
    args: dict
    message: str


class AgentV4Response(BaseModel):
    status: str  # "completed" | "pending_confirmation"
    answer: str | None = None
    confirmation: PendingConfirmation | None = None


@app.post("/agent/v4/ask", response_model=AgentV4Response)
def agent_v4_ask(req: AgentV3Request):
    """v4: giống v3a nhưng có tool 'ghi dữ liệu' (update_employee_status).
    Nếu agent muốn gọi tool này, response trả về status='pending_confirmation'
    thay vì answer — gọi /agent/v4/confirm với CÙNG thread_id để duyệt/từ chối."""
    result = run_agent_v4(req.thread_id, req.message)
    return AgentV4Response(**result)


class AgentV4ConfirmRequest(BaseModel):
    thread_id: str
    approved: bool
    reason: str = ""  # tùy chọn — lý do nếu từ chối, agent sẽ đọc được lý do này


@app.post("/agent/v4/confirm", response_model=AgentV4Response)
def agent_v4_confirm(req: AgentV4ConfirmRequest):
    """Duyệt/từ chối hành động agent đang chờ xác nhận. Nếu agent muốn gọi
    thêm 1 tool rủi ro khác sau đó, response có thể lại là 'pending_confirmation'
    lần nữa — gọi endpoint này tiếp cho đến khi status='completed'."""
    result = resume_agent_v4(req.thread_id, req.approved, req.reason)
    return AgentV4Response(**result)

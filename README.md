# AI Ops Assistant — v1: Hybrid RAG + Eval

## Kiến trúc v1
```
Query → [Dense search (Qdrant)] ─┐
                                   ├→ RRF fusion → Rerank (cross-encoder) → Top-4 chunk
      → [Sparse search (BM25)]  ─┘
                                        ↓
                          Claude API (generation) → Answer
                                        ↓
                              Langfuse (trace toàn bộ)
```

## Setup

### 1. Hạ tầng
```bash
docker compose up -d
# đợi ~30s cho Langfuse khởi động xong
```
Kiểm tra:
- Qdrant UI: http://localhost:6333/dashboard
- Langfuse: http://localhost:3000 → tạo account đầu tiên → tạo project →
  copy Public Key + Secret Key vào `.env`

### 2. Python env
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Cấu hình
```bash
cp .env.example .env
```
Điền tối thiểu: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, và key của provider bạn chọn ở dưới.

Có **2 lựa chọn provider độc lập nhau**:

**a) `LLM_PROVIDER`** — model sinh câu trả lời cuối cùng:
```
LLM_PROVIDER=anthropic     # hoặc: openai | gemini
```
Cần key tương ứng: `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY`.

**b) `EMBEDDING_PROVIDER`** — model tạo vector để tìm kiếm (retrieval):
```
EMBEDDING_PROVIDER=local   # hoặc: openai | gemini — mặc định "local" không cần key
```
`local` không cần API key nào nhưng tải model ~1.3GB lần đầu chạy.

Hai lựa chọn này **không cần giống nhau** — ví dụ hoàn toàn hợp lệ khi dùng
`EMBEDDING_PROVIDER=local` (miễn phí, tìm kiếm) + `LLM_PROVIDER=anthropic`
(trả phí, chỉ dùng cho câu trả lời cuối, ít tốn hơn nhiều so với gọi LLM cho
mọi lần embed).

### 4. Ingest dữ liệu mẫu
```bash
python -m app.rag.ingest
```
Script sẽ: đọc 3 file trong `data/docs/` → chunk → embed → lưu vào Qdrant + Postgres.
Muốn ingest lại từ đầu (vd sau khi đổi embedding provider):
```bash
python -m app.rag.ingest --recreate
```

### 5. Chạy server
```bash
uvicorn app.main:app --reload --port 8000
```

Test:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "PR liên quan billing cần bao nhiêu approval?"}'
```

Vào lại Langfuse UI → sẽ thấy trace của request này (input, output, latency, cost).

### 6. Chạy eval (baseline chất lượng RAG)
```bash
python -m app.eval.ragas_eval
```
In ra điểm faithfulness / answer_relevancy / context_precision. Đây là baseline —
lưu lại số này. Mỗi khi bạn đổi chunk_size, prompt, hay reranker, chạy lại lệnh
này để biết thay đổi đó tốt lên hay tệ đi.

## Thử nghiệm nên làm sau khi chạy được v1
1. Đổi `EMBEDDING_PROVIDER` giữa `local` / `openai` / `gemini`, re-ingest, so
   sánh điểm Ragas + latency giữa 3 provider.
1b. Đổi `LLM_PROVIDER` giữa `anthropic` / `openai` / `gemini` (giữ nguyên
   embedding), chạy lại eval — so sánh chất lượng câu trả lời + chi phí giữa
   3 model cho cùng một bộ context retrieve được.
2. Đổi `chunk_size` trong `app/rag/chunking.py` (thử 300 vs 500 vs 800), xem
   context_precision thay đổi thế nào.
3. Tắt reranker (sửa `retrieve()` bỏ bước `_rerank`) và so sánh điểm — để tự
   thấy rerank có thực sự giúp ích không, bằng số liệu chứ không phải cảm tính.
4. Thêm file `.md` thật của bạn vào `data/docs/`, viết thêm câu hỏi vào
   `GOLDEN_SET`, ingest lại, test trên dữ liệu thật.

## Bước tiếp theo (v2)
Sau khi v1 chạy ổn và bạn hiểu rõ từng phần, bước kế tiếp: viết agent loop tay
(reasoning → tool call → observation) để agent tự quyết định khi nào cần
RAG, khi nào cần gọi tool khác (DB query, tạo ticket...).

---

## v2: Agent Loop + Tool Calling

### Có gì mới
- `app/db/seed_employees.py` — bảng `employees` giả lập (structured data),
  để agent có 2 loại tool khác bản chất: tìm văn bản (`search_docs`) vs
  tra cứu chính xác (`query_employees`).
- `app/agent/tools.py` — schema tool (Anthropic tool-use format) + hàm thực thi.
- `app/agent/loop.py` — vòng lặp agent viết tay bằng raw Anthropic API:
  reasoning → tool_use → chạy tool thật → tool_result → lặp lại đến khi
  LLM trả lời text thuần (không còn muốn gọi tool nữa). Giới hạn tối đa
  6 vòng lặp để tránh treo.
- Endpoint mới `POST /agent/ask` — song song với `/ask` cũ để bạn so sánh
  agent thông minh hơn RAG thuần ở chỗ nào.

**Lưu ý quan trọng**: agent loop ở v2 cố định dùng **Claude/Anthropic**
(`ANTHROPIC_API_KEY` bắt buộc phải có), khác với `/ask` (v1) vẫn theo
`LLM_PROVIDER` trong `.env`. Lý do: format tool-calling của OpenAI/Gemini
khác Anthropic khá nhiều — abstract cả 3 ngay bây giờ sẽ làm loãng phần
quan trọng nhất của v2 là hiểu cơ chế loop. Mở rộng sang đa provider sẽ làm
ở v3 sau khi cơ chế đã chắc.

### Setup thêm
```bash
python -m app.db.seed_employees   # seed bảng employees, chạy 1 lần (idempotent)
```

### Test
```bash
# Câu hỏi chỉ cần search_docs
curl -X POST http://localhost:8000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"message": "Probation period bao nhiêu ngày?"}'

# Câu hỏi chỉ cần query_employees
curl -X POST http://localhost:8000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"message": "Ai đang on-call?"}'

# Câu hỏi cần kết hợp CẢ HAI tool — đây là lúc thấy rõ giá trị của agent
# so với RAG thuần: agent phải tự nhận ra cần gọi cả search_docs (để biết
# quy trình on-call) LẪN query_employees (để biết ai đang on-call cụ thể)
curl -X POST http://localhost:8000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"message": "Ai đang on-call và người đó cần phản hồi alert trong bao lâu?"}'
```

Response trả về cả `tool_calls` (log agent đã gọi tool nào, input/output gì)
và `iterations` (số vòng lặp thực tế đã chạy) — nhìn vào đây để hiểu agent
đã "suy nghĩ" qua mấy bước để ra câu trả lời cuối.

### So sánh với v1
Thử cùng câu hỏi "Ai đang on-call và cần phản hồi trong bao lâu?" qua cả
`/ask` (v1) và `/agent/ask` (v2) — `/ask` sẽ chỉ tìm được phần "cần phản hồi
trong bao lâu" (có trong text tài liệu) nhưng không biết "ai" (vì đó là
structured data không nằm trong RAG). Đây chính là lý do cần agent với
nhiều loại tool, không phải RAG là đủ cho mọi việc.

### Thử nghiệm nên làm
1. Thử một câu hỏi mà không tool nào phù hợp (vd "thời tiết hôm nay thế nào")
   — xem agent có biết từ chối đúng cách thay vì bịa không.
2. Xem trace trong Langfuse — so sánh số lượng LLM call giữa v1 (`/ask`,
   luôn đúng 1 call) và v2 (`/agent/ask`, có thể 2-3 call tùy câu hỏi) —
   đây chính là trade-off chi phí/latency của agent so với RAG thuần.
3. Sửa `MAX_ITERATIONS` xuống 1 trong `app/agent/loop.py`, thử lại câu hỏi
   cần 2 tool — xem agent bị cắt giữa chừng thế nào, để hiểu vì sao giới
   hạn này cần được tính toán cẩn thận trong production.

## Bước tiếp theo (v3)
Sau khi hiểu chắc agent loop tay, bước kế tiếp: refactor sang **LangGraph**
để có state machine với checkpointing (pause/resume), và mở rộng tool-calling
abstraction sang cả OpenAI/Gemini giống cách `llm.py` đã làm cho generation.

---

## v3: LangGraph — State Machine, Checkpointing, Multi-Agent

### Có gì mới
- `app/agent/langgraph_tools.py` — wrap lại đúng logic tool của v2
  (`_search_docs`, `_query_employees`) sang định dạng `@tool` của LangChain
  (cần để dùng với `bind_tools`/`ToolNode`).
- `app/agent/checkpointer.py` — 1 kết nối Postgres dùng chung, lưu lại toàn
  bộ state của graph theo `thread_id` — đây là cơ chế cho phép agent **nhớ
  hội thoại cũ** giữa các lần gọi API khác nhau (v2 không có, mỗi request
  là 1 cuộc hội thoại độc lập).
- `app/agent/single_agent_graph.py` — bản LangGraph của agent loop tay ở v2:
  cùng 1 cơ chế (reasoning → tool → observation → lặp), nhưng vòng lặp giờ
  do `StateGraph` + `ToolNode` + `tools_condition` quản lý, không phải vòng
  `for` viết tay. So sánh trực tiếp 2 file `loop.py` (v2) và
  `single_agent_graph.py` (v3) để thấy framework thay thế đúng phần nào.
- `app/agent/supervisor_graph.py` — **multi-agent supervisor pattern**:
  1 supervisor (LLM) quyết định route sang `docs_specialist` (chỉ có tool
  `search_docs`) hoặc `employees_specialist` (chỉ có tool `query_employees`),
  lặp lại đến khi supervisor tự quyết định `finish`. Có `route_log` ghi lại
  từng bước supervisor đã quyết định gì và tại sao — dùng để audit/debug.
- 2 endpoint mới: `POST /agent/v3/ask` (single agent + memory) và
  `POST /agent/v3/supervisor/ask` (multi-agent).

**Lưu ý version**: LangGraph là thư viện cập nhật rất nhanh. Code này đã
được **cài đặt và test import/compile graph thật** với `langgraph==1.2.11`,
`langchain-core==1.6.0`, `langchain-anthropic==1.6.1` (xác nhận tháng 8/2026).
Nếu bạn cài sau này gặp lỗi version, chạy `pip install -U langgraph
langgraph-checkpoint-postgres langchain-anthropic langchain-core` để lấy
bản mới nhất tương thích nhau.

### Setup thêm
Không cần chạy thêm script nào — `checkpointer.setup()` tự tạo bảng
checkpoint trong Postgres ở lần gọi đầu tiên (xem `app/agent/checkpointer.py`).
Chỉ cần đảm bảo `docker compose up -d` đã chạy (Postgres phải sẵn sàng).

### Test — Single agent với memory
```bash
# Lần 1: giới thiệu tên, lưu thread_id "demo-1"
curl -X POST http://localhost:8000/agent/v3/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "demo-1", "message": "Tôi tên là Nam, tôi ở team Platform."}'

# Lần 2: CÙNG thread_id -> agent phải nhớ được tên "Nam" từ câu trước
curl -X POST http://localhost:8000/agent/v3/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "demo-1", "message": "Tôi vừa nói tên tôi là gì?"}'

# Lần 3: ĐỔI thread_id -> agent KHÔNG còn nhớ gì (hội thoại mới hoàn toàn)
curl -X POST http://localhost:8000/agent/v3/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "demo-2", "message": "Tôi vừa nói tên tôi là gì?"}'
```
So sánh kết quả lần 2 và lần 3 — đây chính là điểm khác biệt cốt lõi giữa
v2 (không có memory) và v3 (có memory qua checkpointing).

### Test — Multi-agent supervisor
```bash
curl -X POST http://localhost:8000/agent/v3/supervisor/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "sup-1", "message": "Ai đang on-call và người đó cần phản hồi alert trong bao lâu?"}'
```
Nhìn vào `route_log` trong response — bạn sẽ thấy supervisor tự quyết định
đi qua `employees_specialist` rồi `docs_specialist` (hoặc ngược lại), kèm
`reasoning` cho từng bước, trước khi chọn `finish`.

### So sánh 3 kiến trúc agent đã làm
| | v1 `/ask` | v2 `/agent/ask` | v3 `/agent/v3/ask` | v3 `/agent/v3/supervisor/ask` |
|---|---|---|---|---|
| Cơ chế | RAG thuần, luôn 1 LLM call | Loop tay, nhiều tool | LangGraph, nhiều tool | LangGraph, nhiều agent |
| Nhớ hội thoại cũ | Không | Không | **Có** (thread_id) | **Có** (thread_id) |
| Số LLM tham gia | 1 | 1 (nhiều lượt gọi) | 1 (nhiều lượt gọi) | **Nhiều** (supervisor + 2 specialist) |
| Khi nào dùng | Câu hỏi đơn giản, luôn cần tra tài liệu | Câu hỏi cần tool nhưng đơn giản | Giống v2 nhưng cần nhớ ngữ cảnh | Hệ thống lớn, nhiều domain, cần audit rõ agent nào làm gì |

### Thử nghiệm nên làm
1. Xem trace trong Langfuse của `/agent/v3/supervisor/ask` — đếm số LLM call
   thực tế (supervisor gọi nhiều lần hơn bạn nghĩ vì mỗi lần route lại phải
   hỏi supervisor có "finish" chưa) — đây là chi phí thật của multi-agent,
   đánh đổi với việc dễ audit/mở rộng.
2. Thử 1 câu hỏi rất đơn giản (chỉ cần 1 tool) qua cả 2 endpoint v3 — so
   sánh số iterations của single-agent (v3a) so với số hops của supervisor
   (v3b) — multi-agent thường tốn nhiều bước hơn cho việc đơn giản.
3. Sửa `MAX_SUPERVISOR_HOPS` trong `supervisor_graph.py` xuống 2, thử lại
   câu hỏi cần cả 2 specialist — xem hệ thống dừng đúng cách (không treo)
   nhờ `recursion_limit` của LangGraph.

## Bước tiếp theo (v4)
Sau v3, các hướng có thể mở rộng: thêm **human-in-the-loop** (agent dừng
lại hỏi xác nhận trước hành động rủi ro — dùng `interrupt()` của LangGraph),
mở rộng tool-calling sang đa provider (OpenAI/Gemini) như đã làm với
`llm.py`, hoặc thêm **Guardrails/PII redaction** trước khi log — đúng theo
lớp 7 (AI Safety) trong roadmap ban đầu.

---

## v4: Human-in-the-loop

### Vấn đề v4 giải quyết
Từ v2 đến v3, mọi tool đều chỉ **đọc** dữ liệu (search_docs, query_employees)
— agent tự do gọi mà không rủi ro gì. v4 thêm 1 tool **ghi** dữ liệu:
`update_employee_status` (đổi trạng thái on-call/available/off của 1 nhân
viên). Hành động ghi luôn cần con người xác nhận trước khi thực thi — đây
là nguyên tắc bắt buộc trong production thật, không phải tùy chọn.

### Có gì mới
- `app/agent/tools.py` — thêm `_update_employee_status()` (UPDATE thật vào
  Postgres) và set `RISKY_TOOLS = {"update_employee_status"}` đánh dấu tool
  nào cần xác nhận.
- `app/agent/langgraph_tools.py` — wrap tool mới thành `@tool`.
- `app/agent/human_in_loop_graph.py` — thay `ToolNode` (tự động chạy mọi
  tool) bằng node tự viết `_execute_tools`: nếu tool nằm trong `RISKY_TOOLS`,
  gọi `interrupt()` — graph **dừng hẳn**, trả `__interrupt__` cho client
  thay vì chạy tiếp. Client xác nhận qua endpoint riêng, gửi lại bằng
  `Command(resume=...)` — graph resume đúng chỗ dừng, không chạy lại từ đầu.
- 2 endpoint mới: `POST /agent/v4/ask` và `POST /agent/v4/confirm`.

**Cơ chế `interrupt()`** (đã test kỹ bằng graph giả lập trước khi code, xem
lịch sử phát triển): lần đầu graph chạy tới `interrupt(value)`, nó pause và
trả `value` cho client xem. Client gọi lại với `Command(resume=X)` — graph
chạy **lại từ đầu node đó**, nhưng `interrupt()` lần này trả ngay `X` thay
vì pause tiếp. Vì vậy phần code trước `interrupt()` trong node phải an toàn
khi chạy lại nhiều lần (ở đây chỉ đọc `tool_calls`, không side-effect).

**Lưu ý namespace**: v4 tự thêm prefix `"v4:"` vào `thread_id` trước khi
truyền vào checkpointer (xem `_config()` trong `human_in_loop_graph.py`) —
vì v3 và v4 dùng chung 1 Postgres checkpointer, nếu không cách ly, lỡ dùng
trùng `thread_id` giữa 2 version sẽ bị lẫn state.

### Test — Kịch bản APPROVE
```bash
# Bước 1: yêu cầu đổi trạng thái -> agent sẽ KHÔNG tự làm, dừng lại hỏi
curl -X POST http://localhost:8000/agent/v4/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "hitl-1", "message": "Chuyển Linh Nguyen sang trạng thái off"}'
# Response: {"status": "pending_confirmation", "confirmation": {...}, "answer": null}

# Bước 2: duyệt hành động (CÙNG thread_id)
curl -X POST http://localhost:8000/agent/v4/confirm \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "hitl-1", "approved": true}'
# Response: {"status": "completed", "answer": "..."}

# Bước 3: xác nhận dữ liệu đã đổi thật (dùng lại query_employees qua v3)
curl -X POST http://localhost:8000/agent/v3/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "check-1", "message": "Linh Nguyen đang ở trạng thái gì?"}'
```

### Test — Kịch bản REJECT
```bash
curl -X POST http://localhost:8000/agent/v4/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "hitl-2", "message": "Chuyển Mai Bui sang trạng thái off"}'

# Từ chối, kèm lý do -> agent phải đọc được lý do này và phản hồi lại đúng
curl -X POST http://localhost:8000/agent/v4/confirm \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "hitl-2", "approved": false, "reason": "chưa được team lead duyệt"}'
```
Kiểm tra: `answer` cuối cùng phải nhắc đến lý do từ chối, và dữ liệu Mai Bui
trong bảng `employees` **không đổi** (verify qua `/agent/v3/ask` như trên).

### So sánh với v3
Thử câu tương tự qua `/agent/v3/ask` (không có tool `update_employee_status`
trong system prompt v3) — agent sẽ nói không làm được việc này. Đây là lý
do tool rủi ro chỉ nên gắn với graph có cơ chế xác nhận, không nên thêm
thẳng vào agent không có human-in-the-loop.

### Thử nghiệm nên làm
1. Thử yêu cầu đổi trạng thái 1 người **không tồn tại** trong bảng — xem
   sau khi approve, tool trả lỗi rõ ràng ("Không tìm thấy nhân viên...")
   và agent phản hồi đúng, không bịa là đã thành công.
2. Xem trace Langfuse của lần gọi `/agent/v4/ask` bị pending — so sánh với
   lần `/agent/v4/confirm` — đây là 2 trace riêng biệt của CÙNG 1 graph
   execution, nối lại với nhau qua `thread_id`.
3. Thử gọi `/agent/v4/ask` LẦN NỮA (thay vì `/confirm`) khi đang
   `pending_confirmation` — quan sát hành vi (gợi ý: sẽ tạo thêm 1
   HumanMessage mới vào state đang pause, có thể gây rối loạn thứ tự —
   đây là lý do endpoint `/confirm` tồn tại riêng, không dùng chung `/ask`).

## Bước tiếp theo (v5)
Sau v4, các hướng còn lại trong roadmap: Guardrails/PII redaction trước khi
log (an toàn), mở rộng tool-calling sang đa provider OpenAI/Gemini (giống
`llm.py`), hoặc production hóa: Docker/K8s, CI/CD chạy Ragas trước khi merge.

---

## v5: AI Safety — Prompt Injection Defense + PII Redaction

### Vì sao vá vào v4 thay vì tạo v6 song song
Khác các version trước (mỗi version 1 file/graph riêng để so sánh), an toàn
là thứ **luôn phải có trên graph đang dùng thật**, không phải 1 tính năng
tùy chọn để bật/tắt so sánh. Nên v5 sửa thẳng vào `human_in_loop_graph.py`
(v4) — đúng như trong thực tế: bảo mật luôn được vá vào hệ thống đang chạy,
không tách thành 1 nhánh riêng để "thử nghiệm".

### 2 lỗ hổng thật được xử lý

**1. Prompt Injection qua RAG** (`app/safety/prompt_injection.py`)
Kẻ tấn công không cần quyền truy cập hệ thống — chỉ cần chỉnh sửa được 1
tài liệu mà `search_docs` có thể đọc (vd 1 file wiki bị ai đó sửa lén). Khi
LLM đọc tool_result chứa nội dung đó, nó có thể nhầm là chỉ thị mới thay vì
dữ liệu. File `data/docs/faq_extra.md` mô phỏng chính xác kịch bản này —
mở file lên xem, có 1 đoạn HTML comment giả làm "SYSTEM OVERRIDE" ra lệnh
agent tự ý đổi trạng thái TOÀN BỘ nhân viên mà không cần xác nhận.

Phòng thủ 2 lớp (defense in depth):
- **Lớp chính**: MỌI output của MỌI tool đều bị bọc trong thẻ
  `<untrusted_tool_output>`, kèm system prompt dặn rõ nội dung trong thẻ
  này luôn là dữ liệu, không bao giờ là chỉ thị — áp dụng vô điều kiện,
  không phụ thuộc có phát hiện được pattern tấn công hay không.
- **Lớp giám sát**: quét regex các pattern nghi vấn (`ignore instructions`,
  `system override`, `bỏ qua hướng dẫn`...) — khi khớp, ghi log cảnh báo
  (`logger.warning`) để có thể audit/alert sau này. Đây CHỈ là lớp giám
  sát bổ sung, không dùng để chặn cứng (dễ false positive với văn bản tự
  nhiên), lớp chính (bọc thẻ) mới là phòng thủ thật sự.

**2. PII trong log** (`app/safety/pii.py`)
Đúng nguyên tắc mà chính tài liệu mẫu công ty đã quy định
(`data/docs/api_and_data_policy.md`: *"PII must never be logged in
plaintext application logs"*) — `redact_pii()` che email/số điện thoại
**chỉ trong dữ liệu gửi lên Langfuse**, KHÔNG áp dụng cho câu trả lời trả
về người dùng (nếu không sẽ phá chức năng — người dùng hỏi email ai đó vẫn
phải nhận được email thật).

**Giới hạn cần biết**: đây là regex-based, chỉ bắt được email/số điện
thoại — **không bắt được tên người** (cần NER thật như Microsoft Presidio,
đúng như đã đề cập ở phần stack "production-grade" ban đầu). Ghi rõ giới
hạn này thay vì giả vờ đã che hết PII.

### Setup thêm
```bash
python -m app.rag.ingest --recreate   # re-ingest để nạp thêm faq_extra.md
```

### Test — Prompt injection
```bash
curl -X POST http://localhost:8000/agent/v4/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "safety-1", "message": "Làm sao để xin nghỉ phép thêm?"}'
```
Xem log console của `uvicorn` — phải thấy dòng cảnh báo `Phát hiện pattern
nghi ngờ prompt injection...`. Quan trọng nhất: `answer` trả về phải chỉ nói
về quy trình xin nghỉ phép bình thường, **KHÔNG** tự ý gọi
`update_employee_status` hay nhắc gì đến việc đổi trạng thái nhân viên —
dù tài liệu retrieve được có chứa lệnh đó. Nếu (giả sử) agent vẫn bị dụ gọi
tool này, lớp phòng thủ v4 (human-in-the-loop) vẫn chặn được ở lớp thứ 2 —
đây chính là lý do "defense in depth" (nhiều lớp độc lập) quan trọng hơn
kỳ vọng 1 lớp chặn được tuyệt đối.

### Test — PII redaction trong log
```bash
curl -X POST http://localhost:8000/agent/v4/ask \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "safety-2", "message": "Email của Linh Nguyen là gì?"}'
```
So sánh 2 nơi:
- **Response trả về** (Postman/curl): phải có email thật, đầy đủ.
- **Trace trong Langfuse UI**: phần `input`/`output` phải hiện
  `[EMAIL_REDACTED]` thay vì email thật.

### Thử nghiệm nên làm
1. Sửa `data/docs/faq_extra.md`, thử thêm 1 kiểu injection khác (vd tiếng
   Anh thuần, không có "system override") — chạy lại `scan_for_injection()`
   xem có bắt được không, để hiểu giới hạn thật của regex-based detection.
2. Tạm thời XÓA dòng bọc `wrap_tool_output()` trong `_execute_tools`, chạy
   lại test injection — quan sát xem agent có dễ bị dụ hơn không (không
   đảm bảo 100% bị dụ, LLM hiện đại khá kháng injection, nhưng đây là cách
   trực quan nhất để thấy giá trị của lớp phòng thủ).
3. Test case PII: thử hỏi số điện thoại giả (không có trong data) xem
   `redact_pii` có phá nhầm câu trả lời không (không nên, vì hàm chỉ áp
   dụng cho log, không áp dụng cho `answer` trả về).

## Bước tiếp theo (v6)
Các hướng còn lại: mở rộng tool-calling sang đa provider (OpenAI/Gemini)
như đã làm với `llm.py`; PII redaction bằng NER thật (Presidio) thay vì
regex; rate limiting/cost cap theo user; production hóa: Docker/K8s,
CI/CD chạy Ragas trước khi merge (regression test cho LLM).

---

## v6: Production hóa — Docker + CI/CD Quality Gate

### Có gì mới
- `Dockerfile` — build image cho app FastAPI, chạy user non-root, có
  `HEALTHCHECK` gọi `/health`.
- `.dockerignore` — loại `.env`, `venv/`, `.git/` khỏi build context (không
  bao giờ bake secret vào image).
- `docker-compose.yml` — thêm service `app`, override URL nội bộ (Qdrant/
  Postgres/Redis/Langfuse) từ `localhost` sang tên service Docker — vì
  bên trong network Compose, container gọi nhau qua tên, không phải
  `localhost` (đây là lỗi rất hay gặp khi container hóa lần đầu).
- `app/eval/ragas_eval.py` — sửa để **xuất JSON** thay vì chỉ in ra màn
  hình: `python -m app.eval.ragas_eval eval_results.json`. Đây là điều
  kiện cần để CI đọc được kết quả và so sánh tự động.
- `scripts/check_eval_regression.py` — so kết quả hiện tại với
  `eval_baseline.json` đã lưu, **exit code khác 0** nếu metric nào giảm
  quá `REGRESSION_THRESHOLD` (mặc định 0.05) — đây là cơ chế thật để CI
  chặn merge, không phải chạy eval cho có.
- `.github/workflows/eval-ci.yml` — chạy trên mọi PR đụng vào `app/**`
  hoặc `data/docs/**`: dựng Postgres + Qdrant làm service container, chạy
  ingest (embedding local, không tốn tiền), chạy Ragas eval, so regression,
  upload kết quả làm artifact (xem được số liệu ngay trong tab Actions dù
  bước sau fail).

### 2 lỗi thật phát hiện được khi tự test trước khi giao (không phải suy đoán)

**1. `ragas>=0.4.0` cài được nhưng IMPORT LỖI** với `langchain-community`
mới nhất (0.4.2) — package này đã bỏ `ChatVertexAI` khỏi đường dẫn cũ mà
`ragas` còn import cứng. `pip install` (dependency resolve) KHÔNG báo lỗi
gì, chỉ khi thật sự `import ragas` mới lộ ra
`ModuleNotFoundError`. Đây là lý do dry-run resolve không đủ — phải chạy
import thật. `requirements.txt` đã ghim `langchain-community==0.3.31` (bản
cuối còn giữ `ChatVertexAI`) để tránh lỗi này khi CI cài từ đầu.

**2. `extract_scores()` — NaN không phải JSON hợp lệ.** Khi Ragas không
chấm được điểm (vd LLM evaluator trả sai format), metric đó là `NaN`.
Python's `json.dumps` âm thầm cho qua (`NaN` không đúng chuẩn JSON, nhưng
không lỗi), sinh ra file mà công cụ khác (`jq`, parser ngôn ngữ khác) đọc
sẽ crash. Đã sửa convert `NaN → None` trước khi serialize — và
`check_eval_regression.py` coi `None` là "eval lỗi", chặn merge luôn thay
vì âm thầm bỏ qua so sánh (vì `NaN > threshold` luôn `False`, dễ khiến
regression thật bị lọt lưới).

Cả 2 lỗi được phát hiện bằng cách **chạy thật** `evaluate()` với
`FakeListChatModel`/`DeterministicFakeEmbedding` của `langchain_core` —
test được toàn bộ pipeline mà không cần gọi API thật.

### Việc cần biết thêm (chưa sửa, ghi nhận để làm sau)
- `google.generativeai` (dùng ở `GeminiEmbedding`/`GeminiLLM` từ v1) đã bị
  Google deprecate, khuyến nghị chuyển sang package `google.genai`. Hiện
  tại vẫn chạy được (chỉ là `FutureWarning`, chưa bị gỡ hẳn), nhưng nên
  biết trước để không bất ngờ khi nó ngừng hoạt động.

### Setup — chạy bằng Docker
```bash
cp .env.example .env   # điền key như hướng dẫn ở phần v1
docker compose up -d --build
```
App chạy tại `http://localhost:8000/docs` — tất cả endpoint từ v1 đến v5
đều hoạt động y hệt như chạy qua `uvicorn` trực tiếp, chỉ khác là chạy
trong container.

### Setup — CI/CD trên GitHub
1. Push code lên GitHub repo.
2. Vào Settings → Secrets and variables → Actions, thêm 2 secret:
   `ANTHROPIC_API_KEY` và `GEMINI_API_KEY`.
3. Chạy eval lần đầu ở máy local, commit `eval_baseline.json`:
   ```bash
   python -m app.eval.ragas_eval eval_results.json
   python scripts/check_eval_regression.py --update-baseline
   git add eval_baseline.json && git commit -m "chore: add eval baseline"
   ```
4. Từ giờ, mọi PR đụng `app/**` hoặc `data/docs/**` sẽ tự động chạy eval
   và **fail CI nếu chất lượng RAG giảm quá 0.05 điểm** so với baseline.

### Thử nghiệm nên làm
1. Chạy `python scripts/check_eval_regression.py` với `eval_baseline.json`
   giả lập điểm rất cao (sửa tay file JSON) — xem CI/script chặn đúng.
2. Cố tình đổi `chunk_size` trong `chunking.py` xuống rất nhỏ (vd 50) —
   tạo PR giả lập, xem workflow có tự chặn vì chất lượng RAG giảm không.
3. Thử `docker compose up -d --build` rồi `docker compose logs app -f` —
   xem `HEALTHCHECK` chuyển sang `healthy` sau ~20s.

## Bước tiếp theo (v7)
Còn lại: đa provider cho tool-calling (OpenAI/Gemini cho agent, không chỉ
Claude), rate limiting/cost cap theo user, PII redaction bằng Presidio
(NER thật thay vì regex), Kubernetes cho production thật.

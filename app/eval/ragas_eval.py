"""
Chạy: python -m app.eval.ragas_eval

Golden dataset: câu hỏi + đáp án tham chiếu, viết tay dựa trên data/docs/.
Đo 3 chỉ số chính:
  - faithfulness:        câu trả lời có bám sát context hay tự bịa
  - answer_relevancy:    câu trả lời có đúng trọng tâm câu hỏi
  - context_precision:   các chunk retrieve về có thực sự liên quan không

Đây là bước hầu hết dự án cá nhân bỏ qua. Chạy lại mỗi khi đổi chunk_size,
prompt, model, hay reranker để biết thay đổi đó làm tốt lên hay tệ đi —
thay vì đoán bằng cảm tính.
"""

"""
Chạy: python -m app.eval.ragas_eval [output.json]

Golden dataset: câu hỏi + đáp án tham chiếu, viết tay dựa trên data/docs/.
Đo 3 chỉ số chính:
  - faithfulness:        câu trả lời có bám sát context hay tự bịa
  - answer_relevancy:    câu trả lời có đúng trọng tâm câu hỏi
  - context_precision:   các chunk retrieve về có thực sự liên quan không

Đây là bước hầu hết dự án cá nhân bỏ qua. Chạy lại mỗi khi đổi chunk_size,
prompt, model, hay reranker để biết thay đổi đó làm tốt lên hay tệ đi —
thay vì đoán bằng cảm tính. Ở v6, script này còn xuất JSON để CI/CD
(xem .github/workflows/eval-ci.yml + scripts/check_eval_regression.py)
tự động so sánh với baseline, chặn merge nếu chất lượng RAG giảm.

Lưu ý: `from ragas.metrics import faithfulness, ...` bên dưới đang dùng path
CŨ (deprecated, sẽ bị xóa ở ragas v1.0 — cảnh báo này là bình thường, path
mới là `ragas.metrics.collections` nhưng có API constructor khác hẳn, cần
refactor riêng khi ragas ra v1.0 chính thức).
"""
import json
import math
import sys
from pathlib import Path

from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, context_precision, faithfulness
from ragas.run_config import RunConfig

from app.config import settings
from app.main import answer_question
from app.rag.retrieval import retrieve

METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision"]


GOLDEN_SET = [
    {
        "question": "PR liên quan đến billing cần bao nhiêu người approve?",
        "ground_truth": (
            "PR đụng vào billing, authentication hoặc payments cần 2 approval, "
            "trong đó có ít nhất 1 từ senior engineer."
        ),
    },
    {
        "question": "Nhân viên mới có bao nhiêu ngày probation?",
        "ground_truth": (
            "60 ngày, có check-in ở ngày 30 và review chính thức ở ngày 60."
        ),
    },
    {
        "question": "API key không rotate thì bao lâu bị tự động vô hiệu hóa?",
        "ground_truth": (
            "Key không được rotate trong 200 ngày sẽ tự động bị disable, "
            "có email cảnh báo trước 14 ngày."
        ),
    },
    {
        "question": "On-call engineer phải phản hồi alert trong bao lâu ngoài giờ hành chính?",
        "ground_truth": (
            "30 phút ngoài giờ hành chính, 15 phút trong giờ hành chính."
        ),
    },
    {
        "question": "Log dữ liệu người dùng được giữ trong bao lâu?",
        "ground_truth": (
            "User activity logs được giữ 90 ngày rồi tự động xóa. "
            "Riêng dữ liệu tài chính/billing giữ 7 năm."
        ),
    },
]


def extract_scores(result) -> dict:
    """
    Trả về {metric_name: float | None}. Dùng to_pandas() (API công khai,
    không dùng thuộc tính private của EvaluationResult) rồi tự tính trung
    bình từng cột metric.

    QUAN TRỌNG: NaN được convert thành None trước khi trả về — NaN không
    phải JSON hợp lệ theo chuẩn (dù json.dumps của Python âm thầm cho qua,
    sinh ra JSON mà công cụ khác như `jq` hay parser ngôn ngữ khác đọc sẽ
    lỗi). Đồng thời None giúp script so sánh regression coi metric bị lỗi
    là "thiếu dữ liệu" thay vì so sánh NaN (NaN > threshold luôn = False,
    dễ khiến regression bị bỏ sót một cách âm thầm).
    """
    df = result.to_pandas()
    scores: dict = {}
    for metric in METRIC_NAMES:
        if metric not in df.columns:
            continue
        value = float(df[metric].mean())
        scores[metric] = None if math.isnan(value) else value
    return scores


def build_eval_dataset() -> Dataset:
    records = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    for item in GOLDEN_SET:
        result = answer_question(item["question"])
        chunks = retrieve(item["question"], top_k=4)

        records["question"].append(item["question"])
        records["answer"].append(result.answer)
        records["contexts"].append([chunk.text for chunk in chunks])
        records["ground_truth"].append(item["ground_truth"])

    return Dataset.from_dict(records)


def run_eval() -> dict:
    dataset = build_eval_dataset()

    # Gemini được dùng làm LLM evaluator cho Ragas.
    gemini_llm = ChatGoogleGenerativeAI(
        model=settings.gemini_llm_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
    )
    evaluator_llm = LangchainLLMWrapper(gemini_llm)

    # Local embedding dùng cho Ragas — nếu pipeline RAG đang dùng model
    # khác, hãy thay model_name bằng đúng model đó.
    evaluator_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    answer_relevancy_metric = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        strictness=1,
    )

    # CI/Gemini có thể chậm hơn môi trường local.
    # Giảm concurrency và tăng timeout để tránh metric bị NaN/None
    # do evaluator timeout.
    run_config = RunConfig(
        timeout=180,
        max_retries=3,
        max_workers=2,
    )

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy_metric, context_precision],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )

    scores = extract_scores(result)
    print("\n=== RAGAS EVAL RESULT ===")
    print(json.dumps(scores, indent=2, ensure_ascii=False))
    return scores


if __name__ == "__main__":
    scores = run_eval()

    # Có đường dẫn output -> lưu JSON (dùng cho CI, xem
    # scripts/check_eval_regression.py). Không có -> chỉ in ra màn hình
    # như hành vi gốc của script (dùng khi chạy tay để xem nhanh).
    if len(sys.argv) > 1:
        out_path = Path(sys.argv[1])
        out_path.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nĐã lưu kết quả vào {out_path}")
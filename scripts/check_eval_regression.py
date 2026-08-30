"""
Chạy: python scripts/check_eval_regression.py [--current F] [--baseline F] [--update-baseline]

Đây là "regression test cho LLM" — thay vì đoán 1 thay đổi (chunk_size,
prompt, model, reranker...) làm chất lượng RAG tốt lên hay tệ đi, script
này so số liệu THẬT với baseline đã lưu, exit code khác 0 nếu tệ đi quá
ngưỡng -> CI tự chặn merge (xem .github/workflows/eval-ci.yml).

Cách dùng:
  - Lần đầu (chưa có baseline): script tự tạo baseline từ kết quả hiện tại.
  - Các lần sau: so sánh với baseline đã lưu, fail nếu metric nào giảm quá
    REGRESSION_THRESHOLD.
  - Muốn CHỦ ĐỘNG chấp nhận baseline mới (vd sau khi cải thiện chunking,
    số liệu tốt hơn hẳn) -> chạy với --update-baseline.
"""
import argparse
import json
import sys
from pathlib import Path

# Điểm tuyệt đối cho phép giảm trước khi coi là regression. 0.05 là điểm
# khởi đầu hợp lý cho thang điểm Ragas (0.0-1.0) — chặt hơn nếu hệ thống
# đã ổn định, nới hơn nếu golden set còn nhỏ (5 câu, xem ragas_eval.py)
# nên điểm có thể dao động tự nhiên giữa các lần chạy do LLM không hoàn
# toàn deterministic.
REGRESSION_THRESHOLD = 0.05


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="eval_results.json")
    parser.add_argument("--baseline", default="eval_baseline.json")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()

    current_path = Path(args.current)
    baseline_path = Path(args.baseline)

    if not current_path.exists():
        print(f"LỖI: không tìm thấy {current_path} — chạy eval trước:")
        print(f"  python -m app.eval.ragas_eval {current_path}")
        return 1

    current = _load(current_path)

    if args.update_baseline or not baseline_path.exists():
        baseline_path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
        reason = "được yêu cầu qua --update-baseline" if args.update_baseline else "chưa tồn tại, tạo mới"
        print(f"Đã lưu baseline ({reason}) vào {baseline_path}:")
        print(json.dumps(current, indent=2, ensure_ascii=False))
        return 0

    baseline = _load(baseline_path)

    print("=== So sánh với baseline ===")
    regressions = []
    for metric, base_score in baseline.items():
        cur_score = current.get(metric)

        if base_score is None:
            print(f"  ⚪ {metric}: baseline=None (lần chạy trước lỗi) — bỏ qua so sánh")
            continue
        if cur_score is None:
            print(f"  ❌ {metric}: hiện tại=None (eval lỗi hoặc thiếu metric)")
            regressions.append(f"{metric}: kết quả hiện tại là None (eval có thể đã lỗi)")
            continue

        drop = base_score - cur_score
        if drop > REGRESSION_THRESHOLD:
            print(f"  ❌ {metric}: baseline={base_score:.4f} -> hiện tại={cur_score:.4f} (giảm {drop:.4f})")
            regressions.append(
                f"{metric}: giảm {drop:.4f}, vượt ngưỡng cho phép {REGRESSION_THRESHOLD} "
                f"(baseline={base_score:.4f}, hiện tại={cur_score:.4f})"
            )
        else:
            trend = "tăng" if drop < 0 else "giữ nguyên/giảm nhẹ"
            print(f"  ✅ {metric}: baseline={base_score:.4f} -> hiện tại={cur_score:.4f} ({trend})")

    if regressions:
        print("\nPHÁT HIỆN REGRESSION — chặn merge:")
        for r in regressions:
            print(f"  - {r}")
        print(
            "\nNếu regression này là CHỦ ĐỘNG chấp nhận (vd đánh đổi lấy tốc độ), "
            "chạy lại với --update-baseline để cập nhật baseline."
        )
        return 1

    print("\nKhông có regression — an toàn để merge.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

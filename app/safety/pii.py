"""
PII redaction — CHỈ áp dụng cho dữ liệu gửi lên Langfuse (observability),
KHÔNG BAO GIỜ áp dụng cho câu trả lời trả về người dùng hay dữ liệu tool
xử lý — nếu không sẽ phá chức năng (vd người dùng hỏi email của ai đó,
answer vẫn phải có email thật). Đây đúng là nguyên tắc mà chính tài liệu
mẫu của công ty (data/docs/api_and_data_policy.md) đã quy định: "PII must
never be logged in plaintext application logs".

Giới hạn thật cần biết: đây là regex-based, chỉ bắt được email/số điện
thoại — KHÔNG bắt được tên người (cần NER thật, vd Microsoft Presidio, để
làm đúng chuẩn production — xem README v5 phần "Giới hạn").
"""
import re

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

# Số điện thoại VN (bắt đầu 0 hoặc +84) hoặc số quốc tế 8-11 chữ số liền
# nhau (có thể có khoảng trắng/dấu gạch xen giữa) — cố tình yêu cầu ít nhất
# 8 chữ số để KHÔNG redact nhầm các con số khác trong văn bản (vd "15 phút",
# "200 ngày", "AES-256").
_PHONE_RE = re.compile(r"(?:\+84|0)(?:[\s.-]?\d){8,10}\b")


def redact_pii(text: str) -> str:
    if not text:
        return text
    text = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    text = _PHONE_RE.sub("[PHONE_REDACTED]", text)
    return text

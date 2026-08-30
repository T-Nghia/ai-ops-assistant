"""
v1: recursive character splitter (đơn giản, ổn định, dễ debug).
Nâng cấp sau (v2+): semantic chunking dựa trên embedding similarity,
hoặc parent-child chunking (retrieve chunk nhỏ, trả context đoạn cha lớn hơn).
"""
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    text: str
    source: str        # tên file gốc
    chunk_index: int    # vị trí chunk trong file, dùng để trace lại


def chunk_markdown_file(path: Path, chunk_size: int = 500, chunk_overlap: int = 80) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Ưu tiên cắt theo heading/đoạn trước, chỉ cắt cứng theo ký tự khi bắt buộc
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    pieces = splitter.split_text(text)

    return [
        Chunk(text=piece.strip(), source=path.name, chunk_index=i)
        for i, piece in enumerate(pieces)
        if piece.strip()
    ]


def chunk_all_docs(docs_dir: Path) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        all_chunks.extend(chunk_markdown_file(path))
    return all_chunks

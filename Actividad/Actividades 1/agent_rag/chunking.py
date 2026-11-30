"""PDF -> chunks, following the class notebook (Agentes_local_TAM).

PyPDFLoader yields one Document per page (0-based page metadata) and the
notebook splits them with RecursiveCharacterTextSplitter(1000, 150).
Here pypdf reads the pages directly, and the page number is stored 1-based
(the notebook displays ``page + 1``), counting PDF pages, not printed numbers.

Documents are generic: any list of (doc id, title, pdf path).
"""
from __future__ import annotations

import json
from pathlib import Path

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
SCHEMA_VERSION = 1

# pypdf keeps typographic ligatures as single code points, which hurts matching.
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}


def clean_text(text: str) -> str:
    for ligature, plain in LIGATURES.items():
        text = text.replace(ligature, plain)
    return text


def read_pages(pdf_path: Path) -> list[str]:
    """Return the text of every page (index 0 = page 1)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return [clean_text(page.extract_text() or "") for page in reader.pages]


def make_splitter():
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def split_pages(doc_id: str, pages: list[str]) -> list[dict]:
    """Split page by page (as split_documents does); page is 1-based."""
    splitter = make_splitter()
    chunks = []
    for index, text in enumerate(pages):
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            chunks.append({"doc": doc_id, "page": index + 1, "text": piece})
    return chunks


def build_chunks(documents: list[tuple[str, str, Path]]) -> dict:
    """Build the versioned chunks document. documents: [(doc_id, title, pdf_path), ...]."""
    chunks: list[dict] = []
    docs_info = {}
    for doc_id, title, path in documents:
        if doc_id in docs_info:
            raise ValueError(f"duplicate document id: {doc_id}")
        pages = read_pages(Path(path))
        part = split_pages(doc_id, pages)
        chunks.extend(part)
        docs_info[doc_id] = {"label": title, "pages": len(pages), "chunks": len(part)}
    return {
        "version": SCHEMA_VERSION,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "documents": docs_info,
        "total_chunks": len(chunks),
        "chunks": chunks,
    }


def write_chunks(payload: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

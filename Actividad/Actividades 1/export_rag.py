"""Step 1 of the RAG export: PDFs -> artifacts/rag/chunks.json.

Step 2 (embeddings -> docs/mnist/rag_data.js) runs in Node:
    cd agent_rag && npm install && npm run build

Example (the corpus used by the page):
    python export_rag.py \
      --doc circuitos DC.pdf "Lessons In Electric Circuits, Vol. I - DC" \
      --doc dispositivos SEMI.pdf "Lessons In Electric Circuits, Vol. III - Semiconductors"

The PDFs are never copied into the repository: only extracted chunk text
and embeddings are generated.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from agent_rag.chunking import build_chunks, write_chunks

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "artifacts" / "rag" / "chunks.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--doc", nargs=3, action="append", required=True, metavar=("ID", "PDF", "TITLE"),
                        help="document id, PDF path and human title (repeat for each document)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    documents = [(doc_id, title, Path(path)) for doc_id, path, title in args.doc]
    for doc_id, _, path in documents:
        if not path.is_file():
            parser.error(f"{doc_id}: file not found: {path}")
    payload = build_chunks(documents)
    write_chunks(payload, args.out)
    for doc_id, info in payload["documents"].items():
        print(f"{doc_id}: {info['pages']} pages, {info['chunks']} chunks ({info['label']})")
    print(f"total: {payload['total_chunks']} chunks -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

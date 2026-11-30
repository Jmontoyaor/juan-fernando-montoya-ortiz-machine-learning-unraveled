"""Consistency of the RAG export: artifacts/rag/chunks.json vs docs/mnist/rag_data.js."""
import base64
import json
import unittest
from pathlib import Path

from agent_rag.chunking import CHUNK_OVERLAP, CHUNK_SIZE, clean_text, make_splitter, split_pages

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "artifacts" / "rag" / "chunks.json"
RAG_JS = ROOT.parents[1] / "docs" / "mnist" / "rag_data.js"
PREFIX = "window.RAG_DATA = "


def load_chunks():
    return json.loads(CHUNKS.read_text(encoding="utf-8"))


def load_rag_data():
    text = RAG_JS.read_text(encoding="utf-8")
    start = text.index(PREFIX) + len(PREFIX)
    return json.loads(text[start:text.rindex(";")])


class SplitterTests(unittest.TestCase):
    def test_same_parameters_as_notebook(self):
        self.assertEqual((CHUNK_SIZE, CHUNK_OVERLAP), (1000, 150))
        splitter = make_splitter()
        self.assertEqual((splitter._chunk_size, splitter._chunk_overlap), (1000, 150))

    def test_pages_are_split_independently_with_one_based_numbers(self):
        pages = ["a " * 800, "", "b " * 20]
        chunks = split_pages("circuitos", pages)
        self.assertTrue(all(c["doc"] == "circuitos" for c in chunks))
        self.assertEqual(sorted({c["page"] for c in chunks}), [1, 3])  # blank page 2 skipped
        self.assertGreater(len([c for c in chunks if c["page"] == 1]), 1)
        self.assertTrue(all(len(c["text"]) <= CHUNK_SIZE for c in chunks))


@unittest.skipUnless(CHUNKS.exists(), "run export_rag.py first")
class ChunksFileTests(unittest.TestCase):
    def test_chunks_are_consistent(self):
        payload = load_chunks()
        self.assertEqual(payload["version"], 1)
        self.assertEqual((payload["chunk_size"], payload["chunk_overlap"]), (CHUNK_SIZE, CHUNK_OVERLAP))
        chunks = payload["chunks"]
        self.assertEqual(payload["total_chunks"], len(chunks))
        self.assertEqual({c["doc"] for c in chunks}, {"circuitos", "dispositivos"})
        self.assertEqual(set(payload["documents"]), {"circuitos", "dispositivos"})
        for c in chunks:
            self.assertLessEqual(len(c["text"]), CHUNK_SIZE)
            self.assertGreaterEqual(c["page"], 1)
            self.assertTrue(c["text"].strip())
        for doc_id, info in payload["documents"].items():
            mine = [c for c in chunks if c["doc"] == doc_id]
            self.assertEqual(info["chunks"], len(mine))
            self.assertLessEqual(max(c["page"] for c in mine), info["pages"])

    def test_each_document_is_a_contiguous_block_in_page_order(self):
        chunks = load_chunks()["chunks"]
        docs = [c["doc"] for c in chunks]
        self.assertEqual(docs[0], "circuitos")  # the classic mode uses the first chunks of `circuitos`
        self.assertEqual(sum(1 for a, b in zip(docs, docs[1:]) if a != b), 1)
        for doc in ("circuitos", "dispositivos"):
            pages = [c["page"] for c in chunks if c["doc"] == doc]
            self.assertEqual(pages, sorted(pages))

    def test_no_pdf_ligatures_left(self):
        text = "".join(c["text"] for c in load_chunks()["chunks"])
        self.assertFalse(any(ch in text for ch in "\ufb00\ufb01\ufb02\ufb03\ufb04"))

    def test_clean_text_replaces_ligatures(self):
        self.assertEqual(clean_text("ampli\ufb01er \ufb02ow"), "amplifier flow")


@unittest.skipUnless(CHUNKS.exists() and RAG_JS.exists(), "run export_rag.py and the agent_rag build first")
class RagDataTests(unittest.TestCase):
    def test_rag_data_matches_chunks_json(self):
        payload, data = load_chunks(), load_rag_data()
        self.assertEqual(len(data["chunks"]), payload["total_chunks"])
        for ours, theirs in zip(payload["chunks"], data["chunks"]):
            self.assertEqual(ours, theirs)
        for doc_id, info in payload["documents"].items():
            self.assertEqual(sum(1 for c in data["chunks"] if c["doc"] == doc_id), info["chunks"])

    def test_embeddings_shape(self):
        data = load_rag_data()
        emb = data["embeddings"]
        self.assertEqual(emb["format"], "int8")
        self.assertEqual(emb["count"], len(data["chunks"]))
        self.assertEqual(emb["dim"], data["dim"])
        self.assertEqual(len(base64.b64decode(emb["data"])), emb["count"] * emb["dim"])
        self.assertTrue(data["model"])


if __name__ == "__main__":
    unittest.main()

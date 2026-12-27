"""Unit tests for pure-Python BM25, RRF fusion, and hybrid confidence logic."""

from __future__ import annotations

import unittest

from finrag.ingest import ChunkRecord
from finrag.retriever import BM25Index, HybridRetriever, reciprocal_rank_fusion


def _rec(cid: str, page: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=cid,
        doc_id="doc1",
        source_file="drhp.pdf",
        pdf_page=page,
        printed_page=page - 4 if page > 4 else None,
        chunk_index=0,
        text=text,
    )


class _DummyStore:
    def __init__(self, dense_hits: list[dict]) -> None:
        self._hits = dense_hits

    def query_dense(self, _vec: list[float], *, n_results: int = 20, doc_id: str | None = None) -> list[dict]:
        return self._hits[:n_results]


class TestRetriever(unittest.TestCase):
    def test_bm25_ranks_exact_entity_first(self) -> None:
        records = [
            _rec("c1", 139, "Contact the Registrar to the Issue for any grievances."),
            _rec("c2", 2, "REGISTRAR TO THE ISSUE: MUFG Intime India Private Limited Tel +91 81081 14949"),
            _rec("c3", 200, "Risk factors regarding general market volatility."),
        ]
        bm25 = BM25Index(records)
        hits = bm25.search("MUFG Intime Registrar contact details", top_k=2)
        self.assertEqual(hits[0]["pdf_page"], 2)

    def test_rrf_deduplicates_and_rewards_agreement(self) -> None:
        dense = [
            {"chunk_id": "d1", "pdf_page": 10, "printed_page": 6, "text": "Shared winning passage text here."},
            {"chunk_id": "d2", "pdf_page": 50, "printed_page": 46, "text": "Dense only passage."},
        ]
        bm25 = [
            {
                "chunk_id": "b1",
                "pdf_page": 10,
                "printed_page": 6,
                "text": "Shared winning passage text here.",
                "bm25_score": 5.2,
            },
            {"chunk_id": "b2", "pdf_page": 2, "printed_page": None, "text": "BM25 only passage.", "bm25_score": 2.1},
        ]
        fused = reciprocal_rank_fusion(dense, bm25, top_k=3)
        self.assertEqual(fused[0].pdf_page, 10)
        self.assertEqual(len(fused), 3)
        self.assertIsNotNone(fused[0].dense_rank)
        self.assertIsNotNone(fused[0].bm25_rank)

    def test_confidence_handles_strong_bm25_anchor_without_dense_hit(self) -> None:
        records = [
            _rec("a1", 2, "REGISTRAR TO THE ISSUE MUFG Intime India Private Limited Tel +91 81081 14949"),
            *[_rec(f"n{i}", 10 + i, f"Unrelated legal boilerplate clause number {i}.") for i in range(10)],
        ]
        retriever = HybridRetriever(_DummyStore([]), BM25Index(records), min_cosine_similarity=0.45)
        chunks = retriever.retrieve("Registrar MUFG Intime", [0.0, 0.0], top_k=2)
        conf, _ = retriever.assess_confidence(chunks)
        self.assertIn(conf, {"medium", "high"})


if __name__ == "__main__":
    unittest.main()

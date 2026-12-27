"""Unit tests for prompt building, citation labels, and evidence gating."""

from __future__ import annotations

import unittest

from finrag.qa import build_messages
from finrag.retriever import RetrievedChunk


class TestQA(unittest.TestCase):
    def test_build_messages_includes_system_rules_and_unit_hint(self) -> None:
        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                pdf_page=171,
                printed_page=167,
                source_file="sample.pdf",
                text="Fresh issue aggregating up to ₹ 30,000.00 million.",
                rrf_score=0.032,
                dense_cosine=0.77,
                bm25_score=4.5,
            )
        ]
        msgs = build_messages("What is the total issue size in crores?", chunks)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("1 crore = 10 million", msgs[0]["content"])
        self.assertIn("DRHP p.167 (PDF p.171)", msgs[1]["content"])
        self.assertIn("3,000.00 crore", msgs[1]["content"])

    def test_page_label_formatting(self) -> None:
        ch_offset = RetrievedChunk("c1", 171, 167, "a.pdf", "t", 0.01)
        ch_same = RetrievedChunk("c2", 1, None, "a.pdf", "t", 0.01)
        self.assertEqual(ch_offset.page_label, "DRHP p.167 (PDF p.171)")
        self.assertEqual(ch_same.page_label, "PDF p.1")


if __name__ == "__main__":
    unittest.main()

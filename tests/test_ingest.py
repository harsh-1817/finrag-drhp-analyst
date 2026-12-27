"""Unit tests for PDF chunking, cross-page overlap, IDs, and DRHP page-offset detection."""

from __future__ import annotations

import unittest

from finrag.ingest import chunk_pages, detect_page_offset, make_chunk_id, normalize_text


class TestIngest(unittest.TestCase):
    def test_normalize_text_preserves_markdown_tables(self) -> None:
        raw = "Hello   world\n\n| Col A |  Col B |\n|---|---|\n| 1 |  2 |\n\n\n\nTail"
        norm = normalize_text(raw)
        self.assertIn("Hello world", norm)
        self.assertIn("| Col A |  Col B |", norm)
        self.assertNotIn("\n\n\n", norm)

    def test_detect_page_offset(self) -> None:
        pages = ["cover", "cover2", "cover3", "cover4"]
        for printed in range(1, 25):
            pages.append(f"{printed}\nBody text for page {printed}")
        self.assertEqual(detect_page_offset(pages), 4)

    def test_cross_page_overlap_keeps_heading_and_value_together(self) -> None:
        pages = [
            "Intro content.\nREGISTRAR TO THE ISSUE",
            "MUFG Intime India Private Limited\nTel: +91 81081 14949",
        ]
        records = chunk_pages(
            pages,
            doc_id="abc123",
            source_file="test.pdf",
            chunk_size=1000,
            chunk_overlap=100,
            cross_page_overlap=120,
            page_offset=None,
        )
        page2_text = " ".join(r.text for r in records if r.pdf_page == 2)
        self.assertIn("REGISTRAR TO THE ISSUE", page2_text)
        self.assertIn("MUFG Intime India Private Limited", page2_text)

    def test_make_chunk_id_is_deterministic_and_distinct(self) -> None:
        id_a1 = make_chunk_id("doc1", 1, 0, "Alpha content")
        id_a2 = make_chunk_id("doc1", 1, 0, "Alpha content")
        id_b = make_chunk_id("doc2", 1, 0, "Beta content")
        self.assertEqual(id_a1, id_a2)
        self.assertNotEqual(id_a1, id_b)
        self.assertTrue(id_a1.startswith("doc1-p0001-c000-"))


if __name__ == "__main__":
    unittest.main()

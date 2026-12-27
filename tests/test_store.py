"""Unit tests for ChromaDB VectorStore stale-chunk pruning and cosine scoring."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from finrag.ingest import ChunkRecord

try:
    from finrag.store import VectorStore

    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False


@unittest.skipUnless(HAS_CHROMADB, "chromadb not installed in this environment")
class TestVectorStore(unittest.TestCase):
    def test_index_and_prune_stale_chunks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = VectorStore(Path(tmp) / "db", "test_col", cosine=True)
            recs_v1 = [
                ChunkRecord("docA-p0001-c000-1111", "docA", "a.pdf", 1, None, 0, "hello world"),
                ChunkRecord("docA-p0002-c000-2222", "docA", "a.pdf", 2, None, 0, "stale page"),
            ]
            stats1 = store.index_chunks(
                recs_v1,
                lambda texts: [[1.0, 0.0] if "hello" in t else [0.0, 1.0] for t in texts],
            )
            self.assertEqual(stats1["total_in_collection"], 2)

            recs_v2 = [
                ChunkRecord("docA-p0001-c000-1111", "docA", "a.pdf", 1, None, 0, "hello world"),
                ChunkRecord("docA-p0003-c000-3333", "docA", "a.pdf", 3, None, 0, "fresh page"),
            ]
            stats2 = store.index_chunks(recs_v2, lambda texts: [[0.5, 0.5] for _ in texts])
            self.assertEqual(stats2["stale_removed"], 1)
            self.assertEqual(stats2["newly_indexed"], 1)
            self.assertEqual(stats2["total_in_collection"], 2)

            hits = store.query_dense([1.0, 0.0], n_results=1)
            self.assertEqual(hits[0]["chunk_id"], "docA-p0001-c000-1111")
            self.assertAlmostEqual(hits[0]["dense_cosine"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()

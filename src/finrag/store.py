"""ChromaDB vector store wrapper with cosine metric, content-hashed IDs, and stale-chunk cleanup."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import chromadb

from finrag.ingest import ChunkRecord

logger = logging.getLogger(__name__)


class VectorStore:
    """Persistent ChromaDB store supporting safe incremental and rebuild indexing."""

    def __init__(self, persist_dir: Path, collection_name: str, *, cosine: bool = True) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.cosine = cosine
        self._collection = None

    def get_or_create(self, *, rebuild: bool = False):
        if rebuild:
            try:
                self.client.delete_collection(self.collection_name)
                logger.info("Deleted existing collection '%s' for clean rebuild.", self.collection_name)
            except Exception:
                pass
        metadata = {"hnsw:space": "cosine"} if self.cosine else None
        kwargs = {"name": self.collection_name, "embedding_function": None}
        if metadata is not None:
            kwargs["metadata"] = metadata
        self._collection = self.client.get_or_create_collection(**kwargs)
        return self._collection

    def get_existing(self):
        self._collection = self.client.get_collection(
            name=self.collection_name,
            embedding_function=None,
        )
        return self._collection

    @property
    def collection(self):
        if self._collection is None:
            return self.get_existing()
        return self._collection

    def count(self) -> int:
        return int(self.collection.count())

    def index_chunks(
        self,
        records: list[ChunkRecord],
        embed_fn: Callable[[list[str]], list[list[float]]],
        *,
        batch_size: int = 16,
        embed_model: str = "nomic-embed-text",
        rebuild: bool = False,
        progress_fn: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Upsert new/changed chunks and prune stale IDs belonging to the same document."""
        col = self.get_or_create(rebuild=rebuild)
        existing_ids = set(col.get(include=[])["ids"])
        desired_ids = {r.chunk_id for r in records}

        # Prune stale chunks for any doc_id represented in this batch (prevents mixed versions)
        doc_ids = {r.doc_id for r in records}
        stale_ids = [
            eid for eid in existing_ids if eid not in desired_ids and any(eid.startswith(f"{d}-") for d in doc_ids)
        ]
        if stale_ids:
            for i in range(0, len(stale_ids), 200):
                col.delete(ids=stale_ids[i : i + 200])
            logger.info("Removed %d stale chunks.", len(stale_ids))

        to_index = [r for r in records if r.chunk_id not in existing_ids]
        for start in range(0, len(to_index), batch_size):
            batch = to_index[start : start + batch_size]
            vectors = embed_fn([r.text for r in batch])
            col.upsert(
                ids=[r.chunk_id for r in batch],
                embeddings=vectors,
                documents=[r.text for r in batch],
                metadatas=[
                    {
                        "doc_id": r.doc_id,
                        "source_file": r.source_file,
                        "page": r.pdf_page,
                        "pdf_page": r.pdf_page,
                        "printed_page": r.printed_page if r.printed_page is not None else -1,
                        "chunk_index": r.chunk_index,
                        "has_table": r.has_table,
                        "embedding_model": embed_model,
                    }
                    for r in batch
                ],
            )
            if progress_fn:
                progress_fn(min(start + batch_size, len(to_index)), len(to_index))

        return {
            "total_in_collection": int(col.count()),
            "newly_indexed": len(to_index),
            "skipped_existing": len(records) - len(to_index),
            "stale_removed": len(stale_ids),
        }

    def query_dense(
        self,
        query_vector: list[float],
        *,
        n_results: int = 20,
        doc_id: str | None = None,
    ) -> list[dict]:
        """Run dense similarity query and return normalized cosine similarity scores."""
        col = self.collection
        meta = col.metadata or {}
        space = meta.get("hnsw:space", "l2")
        kwargs: dict = {
            "query_embeddings": [query_vector],
            "n_results": min(n_results, max(1, col.count())),
            "include": ["documents", "metadatas", "distances"],
        }
        if doc_id:
            kwargs["where"] = {"doc_id": doc_id}
        res = col.query(**kwargs)

        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        ids = res["ids"][0]

        hits: list[dict] = []
        for cid, doc, md, dist in zip(ids, docs, metas, dists):
            # Convert distance to cosine similarity:
            # - cosine space: distance = 1 - cos
            # - L2^2 space on unit-norm vectors (e.g. nomic-embed-text): L2^2 = 2 * (1 - cos)
            if space == "cosine":
                cosine_sim = 1.0 - float(dist)
            else:
                cosine_sim = 1.0 - float(dist) / 2.0
            pdf_page = int(md.get("pdf_page") or md.get("page") or 0)
            printed_raw = md.get("printed_page", -1)
            printed_page = int(printed_raw) if isinstance(printed_raw, int) and printed_raw > 0 else None
            hits.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "pdf_page": pdf_page,
                    "printed_page": printed_page,
                    "source_file": md.get("source_file", "document.pdf"),
                    "dense_cosine": round(cosine_sim, 4),
                    "distance": round(float(dist), 4),
                }
            )
        return hits

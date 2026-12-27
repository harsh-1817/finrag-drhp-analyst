"""Unified command-line interface for FinRAG (`python -m finrag`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from finrag.config import Settings, load_settings
from finrag.embeddings import OllamaError, embed_query, embed_texts, list_models
from finrag.extractor import extract_deal_snapshot, save_snapshot
from finrag.ingest import ingest_pdf, load_chunks_manifest
from finrag.qa import answer_question, build_messages, chat_stream
from finrag.retriever import BM25Index, HybridRetriever
from finrag.store import VectorStore


def _build_runtime(settings: Settings) -> tuple[HybridRetriever, int | None]:
    """Load chunk manifest (v2 preferred, v1 fallback) + ChromaDB store into a HybridRetriever."""
    chunks_path = settings.chunks_path
    if not chunks_path.exists():
        legacy = settings.repo_root / "chunks.json"
        if legacy.exists():
            chunks_path = legacy
        else:
            raise FileNotFoundError(
                f"No chunk manifest found at {settings.chunks_path}. Run `python -m finrag ingest` first."
            )

    records, page_offset, _ = load_chunks_manifest(chunks_path)
    bm25 = BM25Index(records)

    db_dir = settings.vector_db_dir
    col_name = settings.collection_name
    if not db_dir.exists() and (settings.repo_root / "vector_db").exists():
        db_dir = settings.repo_root / "vector_db"
        col_name = "finrag"

    store = VectorStore(db_dir, col_name, cosine=(col_name != "finrag"))
    store.get_existing()
    retriever = HybridRetriever(
        store,
        bm25,
        page_offset=page_offset,
        candidate_k=settings.candidate_k,
        rrf_k=settings.rrf_k,
        min_cosine_similarity=settings.min_cosine_similarity,
    )
    return retriever, page_offset


def cmd_doctor(settings: Settings, _args: argparse.Namespace) -> int:
    print("=== FinRAG Health Check ===")
    print(f"Repo root:       {settings.repo_root}")
    print(f"PDF path:        {settings.pdf_path} ({'OK' if settings.pdf_path.exists() else 'MISSING'})")
    print(f"Chunks path:     {settings.chunks_path} ({'OK' if settings.chunks_path.exists() else 'not built yet'})")
    print(f"Vector DB dir:   {settings.vector_db_dir} ({'OK' if settings.vector_db_dir.exists() else 'not built yet'})")
    print(f"Ollama URL:      {settings.ollama_base_url}")
    try:
        models = list_models(settings.ollama_base_url)
        print(f"Ollama models:   {models}")
        for required in (settings.embed_model, settings.llm_model):
            found = any(m.startswith(required) for m in models)
            print(f"  - {required}: {'OK' if found else 'MISSING (run: ollama pull ' + required + ')'}")
    except OllamaError as exc:
        print(f"Ollama status:   ERROR - {exc}")
        return 1
    return 0


def cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    pdf = Path(args.pdf) if args.pdf else settings.pdf_path
    out = Path(args.out) if args.out else settings.chunks_path
    print(f"Ingesting {pdf} -> {out} ...")
    stats = ingest_pdf(
        pdf,
        out,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        cross_page_overlap=settings.cross_page_overlap,
        cover_table_pages=0 if args.no_cover_tables else settings.cover_table_pages,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_index(settings: Settings, args: argparse.Namespace) -> int:
    chunks_path = Path(args.chunks) if args.chunks else settings.chunks_path
    records, _, _ = load_chunks_manifest(chunks_path)
    store = VectorStore(settings.vector_db_dir, settings.collection_name, cosine=True)

    def _embed_batch(texts: list[str]) -> list[list[float]]:
        return embed_texts(
            texts,
            base_url=settings.ollama_base_url,
            model=settings.embed_model,
            kind="document",
            timeout=settings.embed_timeout,
        )

    def _progress(done: int, total: int) -> None:
        print(f"Indexed {done} / {total} new chunks", flush=True)

    stats = store.index_chunks(
        records,
        _embed_batch,
        batch_size=settings.embed_batch_size,
        embed_model=settings.embed_model,
        rebuild=args.rebuild,
        progress_fn=_progress,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_retrieve(settings: Settings, args: argparse.Namespace) -> int:
    retriever, _ = _build_runtime(settings)
    question = args.question or input("Ask a question: ").strip()
    q_vec = embed_query(
        question,
        base_url=settings.ollama_base_url,
        model=settings.embed_model,
        timeout=settings.embed_timeout,
    )
    chunks = retriever.retrieve(question, q_vec, top_k=args.top_k or settings.top_k)
    conf, best_cos = retriever.assess_confidence(chunks)
    print(f"\nConfidence: {conf.upper()} (best cosine={best_cos:.4f}) | Returned {len(chunks)} chunks")
    for i, ch in enumerate(chunks, start=1):
        print(
            f"\n--- Result {i} | {ch.page_label} | RRF={ch.rrf_score:.4f} | "
            f"dense={ch.dense_cosine} | bm25={ch.bm25_score} ---"
        )
        print(ch.text[:500])
    return 0


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    retriever, _ = _build_runtime(settings)
    question = args.question or input("Ask a question: ").strip()
    if not question:
        print("Question cannot be empty.", file=sys.stderr)
        return 1

    def _embed(q: str) -> list[float]:
        return embed_query(
            q,
            base_url=settings.ollama_base_url,
            model=settings.embed_model,
            timeout=settings.embed_timeout,
        )

    if args.stream:
        q_vec = _embed(question)
        chunks = retriever.retrieve(question, q_vec, top_k=args.top_k or settings.top_k)
        conf, best_cos = retriever.assess_confidence(chunks)
        print(f"\n[Evidence confidence: {conf.upper()} | best cosine={best_cos:.4f}]\n")
        if not chunks or conf == "low":
            print("Information not found.")
        else:
            messages = build_messages(question, chunks)
            for token in chat_stream(
                messages,
                base_url=settings.ollama_base_url,
                model=settings.llm_model,
                temperature=settings.temperature,
                timeout=settings.llm_timeout,
            ):
                print(token, end="", flush=True)
            print()
        print("\n--- Retrieved Evidence ---")
        for i, ch in enumerate(chunks, start=1):
            print(f"\nSource {i} | {ch.page_label} | dense={ch.dense_cosine} | bm25={ch.bm25_score}")
            print(ch.text[:400])
        return 0

    result = answer_question(
        question,
        retriever,
        _embed,
        base_url=settings.ollama_base_url,
        llm_model=settings.llm_model,
        top_k=args.top_k or settings.top_k,
        temperature=settings.temperature,
        timeout=settings.llm_timeout,
    )
    print(f"\n[Confidence: {result.confidence.upper()} | cosine={result.best_cosine:.4f} | "
          f"embed={result.embed_seconds}s | retrieve={result.retrieve_seconds}s | llm={result.llm_seconds}s]")
    print("\nAI Answer:\n" + result.answer)
    print("\n--- Retrieved Evidence ---")
    for i, ch in enumerate(result.sources, start=1):
        print(f"\nSource {i} | {ch.page_label} | dense={ch.dense_cosine} | bm25={ch.bm25_score}")
        print(ch.text[:400])
    return 0


def cmd_snapshot(settings: Settings, args: argparse.Namespace) -> int:
    chunks_path = Path(args.chunks) if args.chunks else settings.chunks_path
    records, page_offset, _ = load_chunks_manifest(chunks_path)
    snapshot = extract_deal_snapshot(records, page_offset=page_offset)
    if args.json_out or args.csv_out:
        save_snapshot(
            snapshot,
            Path(args.json_out) if args.json_out else settings.repo_root / "deal_snapshot.json",
            Path(args.csv_out) if args.csv_out else None,
        )
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="finrag", description="Local Hybrid RAG for Indian IPO DRHP filings")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check files, Ollama server, and required models").set_defaults(func=cmd_doctor)

    p_ing = sub.add_parser("ingest", help="Extract & chunk PDF with cross-page overlap")
    p_ing.add_argument("--pdf", help="Path to PDF file")
    p_ing.add_argument("--out", help="Output chunks JSON path")
    p_ing.add_argument("--no-cover-tables", action="store_true", help="Skip pymupdf4llm Markdown cover extraction")
    p_ing.set_defaults(func=cmd_ingest)

    p_idx = sub.add_parser("index", help="Embed chunks into ChromaDB (cosine + content-hashed IDs)")
    p_idx.add_argument("--chunks", help="Path to chunks manifest JSON")
    p_idx.add_argument("--rebuild", action="store_true", help="Delete and rebuild the collection cleanly")
    p_idx.set_defaults(func=cmd_index)

    p_ret = sub.add_parser("retrieve", help="Inspect hybrid BM25 + Dense RRF retrieval results")
    p_ret.add_argument("question", nargs="?", help="Question to retrieve passages for")
    p_ret.add_argument("--top-k", type=int, help="Number of chunks to return")
    p_ret.set_defaults(func=cmd_retrieve)

    p_ask = sub.add_parser("ask", help="Answer a question with citations and evidence gate")
    p_ask.add_argument("question", nargs="?", help="Question to answer")
    p_ask.add_argument("--top-k", type=int, help="Number of evidence chunks")
    p_ask.add_argument("--stream", action="store_true", help="Stream LLM tokens live")
    p_ask.set_defaults(func=cmd_ask)

    p_snap = sub.add_parser("snapshot", help="Extract structured DRHP Deal Snapshot (JSON/CSV)")
    p_snap.add_argument("--chunks", help="Path to chunks manifest JSON")
    p_snap.add_argument("--json-out", help="Output JSON file path")
    p_snap.add_argument("--csv-out", help="Output CSV file path")
    p_snap.set_defaults(func=cmd_snapshot)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    settings = load_settings()
    try:
        return int(args.func(settings, args))
    except (FileNotFoundError, ValueError, OllamaError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

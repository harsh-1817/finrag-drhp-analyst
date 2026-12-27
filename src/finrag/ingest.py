"""Fast, layout-aware PDF ingestion with cross-page context and DRHP page-offset detection."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

_STANDALONE_INT_RE = re.compile(r"^\s*(\d{1,4})\s*$")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ChunkRecord:
    """Single indexed text chunk with document and dual-page traceability."""

    chunk_id: str
    doc_id: str
    source_file: str
    pdf_page: int
    printed_page: int | None
    chunk_index: int
    text: str
    has_table: bool = False


def compute_doc_id(pdf_path: Path) -> str:
    """Compute a short deterministic document ID from the PDF bytes."""
    h = hashlib.sha256()
    with pdf_path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()[:12]


def make_chunk_id(doc_id: str, pdf_page: int, chunk_index: int, text: str) -> str:
    """Generate a deterministic, content-addressed ID immune to positional collisions."""
    digest = hashlib.sha256(f"{doc_id}:{pdf_page}:{chunk_index}:{text[:200]}".encode("utf-8")).hexdigest()[:16]
    return f"{doc_id}-p{pdf_page:04d}-c{chunk_index:03d}-{digest}"


def normalize_text(raw: str) -> str:
    """Collapse layout spacing noise while preserving paragraph and table-pipe structure."""
    lines: list[str] = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        if "|" in line:
            lines.append(line.strip())
        else:
            cleaned = _MULTI_SPACE_RE.sub(" ", line).strip()
            lines.append(cleaned)
    joined = "\n".join(lines)
    return _BLANK_LINES_RE.sub("\n\n", joined).strip()


def detect_page_offset(page_texts: list[str]) -> int | None:
    """Infer the modal (pdf_page - printed_page) offset from DRHP running page numbers.

    Example: Indian DRHPs typically have 4 unnumbered cover/summary pages, so PDF page 15
    prints page number `11`, giving offset = 4 (printed_page = pdf_page - 4).
    """
    offsets: list[int] = []
    for pdf_page, text in enumerate(page_texts, start=1):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue
        candidates = lines[:3] + lines[-3:]
        for line in candidates:
            m = _STANDALONE_INT_RE.match(line)
            if not m:
                continue
            printed = int(m.group(1))
            diff = pdf_page - printed
            # Accept sensible front-matter offsets (0..40 pages)
            if 0 <= diff <= 40 and 1 <= printed <= len(page_texts):
                offsets.append(diff)
                break
    if not offsets:
        return None
    most_common_offset, count = Counter(offsets).most_common(1)[0]
    # Require reasonable consensus across the document
    return most_common_offset if count >= max(3, len(page_texts) // 20) else None


def _extract_cover_markdown(pdf_path: Path, cover_pages: int) -> dict[int, str]:
    """Use pymupdf4llm selectively on the first N cover pages to preserve table structure."""
    if cover_pages <= 0:
        return {}
    try:
        import pymupdf4llm

        page_indices = list(range(cover_pages))
        result: dict[int, str] = {}
        chunks = pymupdf4llm.to_markdown(
            str(pdf_path),
            pages=page_indices,
            page_chunks=True,
        )
        for pos, item in enumerate(chunks):
            meta = item.get("metadata", {}) or {}
            raw_pg = meta.get("page_number", meta.get("page"))
            if isinstance(raw_pg, int):
                pdf_page = raw_pg if raw_pg >= 1 else raw_pg + 1
            else:
                pdf_page = page_indices[pos] + 1 if pos < len(page_indices) else pos + 1
            md_text = item.get("text", "")
            if md_text.strip():
                result[pdf_page] = md_text
        return result
    except Exception as exc:  # pragma: no cover - optional enhancer fallback
        logger.warning("pymupdf4llm cover extraction unavailable (%s); using plain text.", exc)
        return {}


def extract_pages(pdf_path: Path, *, cover_table_pages: int = 3) -> list[str]:
    """Extract text for all pages quickly using PyMuPDF (+ Markdown for cover tables)."""
    import pymupdf

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    try:
        page_texts = [page.get_text("text") or "" for page in doc]
    finally:
        doc.close()

    n_cover = min(cover_table_pages, len(page_texts))
    cover_md = _extract_cover_markdown(pdf_path, n_cover)
    for pdf_page, md_text in cover_md.items():
        if 1 <= pdf_page <= len(page_texts) and md_text.strip():
            page_texts[pdf_page - 1] = md_text

    return page_texts


def chunk_pages(
    page_texts: list[str],
    *,
    doc_id: str,
    source_file: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    cross_page_overlap: int = 320,
    page_offset: int | None = None,
) -> list[ChunkRecord]:
    """Split extracted pages into chunks while preserving cross-page boundary context.

    Carrying the trailing `cross_page_overlap` chars of page N onto the top of page N+1
    prevents severing table headings (e.g., "REGISTRAR TO THE ISSUE" on p.1) from their
    values on the next page (e.g., "MUFG Intime India..." on p.2).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    records: list[ChunkRecord] = []
    prev_tail = ""
    for pdf_page, raw_text in enumerate(page_texts, start=1):
        cleaned = normalize_text(raw_text)
        if not cleaned:
            prev_tail = ""
            continue

        # Carry trailing text from the previous page across the boundary
        combined = (
            f"{prev_tail}\n\n{cleaned}"
            if (prev_tail and cross_page_overlap > 0)
            else cleaned
        )
        printed_page: int | None = None
        if page_offset is not None and pdf_page - page_offset >= 1:
            printed_page = pdf_page - page_offset

        split_texts = splitter.split_text(combined)
        for idx, chunk_text in enumerate(split_texts):
            text_final = chunk_text.strip()
            if not text_final:
                continue
            has_table = "|" in text_final and text_final.count("|") >= 4
            records.append(
                ChunkRecord(
                    chunk_id=make_chunk_id(doc_id, pdf_page, idx, text_final),
                    doc_id=doc_id,
                    source_file=source_file,
                    pdf_page=pdf_page,
                    printed_page=printed_page,
                    chunk_index=idx,
                    text=text_final,
                    has_table=has_table,
                )
            )

        prev_tail = cleaned[-cross_page_overlap:].strip() if cross_page_overlap > 0 else ""

    return records


def ingest_pdf(
    pdf_path: Path,
    output_path: Path,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    cross_page_overlap: int = 320,
    cover_table_pages: int = 3,
) -> dict:
    """End-to-end PDF ingestion producing a self-describing JSON chunk manifest."""
    doc_id = compute_doc_id(pdf_path)
    page_texts = extract_pages(pdf_path, cover_table_pages=cover_table_pages)
    page_offset = detect_page_offset(page_texts)
    records = chunk_pages(
        page_texts,
        doc_id=doc_id,
        source_file=pdf_path.name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        cross_page_overlap=cross_page_overlap,
        page_offset=page_offset,
    )
    empty_pages = sum(1 for t in page_texts if not t.strip())
    payload = {
        "schema_version": 2,
        "doc_id": doc_id,
        "source_file": pdf_path.name,
        "total_pages": len(page_texts),
        "empty_pages": empty_pages,
        "page_offset": page_offset,
        "total_chunks": len(records),
        "chunks": [asdict(r) for r in records],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return {
        "doc_id": doc_id,
        "source_file": pdf_path.name,
        "total_pages": len(page_texts),
        "empty_pages": empty_pages,
        "page_offset": page_offset,
        "total_chunks": len(records),
        "output_path": str(output_path),
    }


def load_chunks_manifest(chunks_path: Path) -> tuple[list[ChunkRecord], int | None, str]:
    """Load either a v2 chunk manifest or a legacy v1 list (`chunks.json`)."""
    with chunks_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if isinstance(raw, dict) and "chunks" in raw:
        page_offset = raw.get("page_offset")
        doc_id = raw.get("doc_id", "unknown")
        records = [
            ChunkRecord(
                chunk_id=c["chunk_id"],
                doc_id=c.get("doc_id", doc_id),
                source_file=c.get("source_file", raw.get("source_file", "unknown")),
                pdf_page=int(c["pdf_page"]),
                printed_page=c.get("printed_page"),
                chunk_index=int(c.get("chunk_index", i)),
                text=c["text"],
                has_table=bool(c.get("has_table", False)),
            )
            for i, c in enumerate(raw["chunks"])
        ]
        return records, page_offset, raw.get("source_file", "unknown")

    # Legacy v1 compatibility: [{"page": int, "text": str}, ...]
    doc_id = "legacy"
    records = [
        ChunkRecord(
            chunk_id=str(i),
            doc_id=doc_id,
            source_file="sample.pdf",
            pdf_page=int(c["page"]),
            printed_page=None,
            chunk_index=i,
            text=c["text"],
            has_table=False,
        )
        for i, c in enumerate(raw)
    ]
    return records, None, "sample.pdf"

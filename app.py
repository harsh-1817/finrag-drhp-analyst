"""Lightweight Streamlit web interface for FinRAG (local, free, zero cloud APIs)."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from finrag.cli import _build_runtime  # noqa: E402
from finrag.config import load_settings  # noqa: E402
from finrag.embeddings import OllamaError, embed_query, list_models  # noqa: E402
from finrag.extractor import extract_deal_snapshot  # noqa: E402
from finrag.ingest import load_chunks_manifest  # noqa: E402
from finrag.qa import build_messages, chat_stream  # noqa: E402

st.set_page_config(page_title="FinRAG — DRHP Analyst", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading Hybrid BM25 + ChromaDB index...")
def load_engine():
    settings = load_settings()
    retriever, page_offset = _build_runtime(settings)
    chunks_path = settings.chunks_path if settings.chunks_path.exists() else (settings.repo_root / "chunks.json")
    records, _, source_file = load_chunks_manifest(chunks_path)
    snapshot = extract_deal_snapshot(records, page_offset=page_offset)
    return settings, retriever, len(records), source_file, snapshot


def snapshot_to_csv_bytes(snapshot: dict) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["metric", "value", "source"])
    for key in (
        "company_name", "cin", "drhp_date", "promoter", "registrar",
        "fresh_issue_inr_million", "fresh_issue_inr_crore",
        "offer_for_sale", "pre_ipo_placement_option_inr_crore",
    ):
        writer.writerow([key, snapshot.get(key), snapshot.get("sources", {}).get("cover", "")])
    for obj in snapshot.get("objects_of_issue", []):
        writer.writerow([f"object_{obj['object_number']}", f"{obj['description']} ({obj['amount_inr_crore']} Cr)", obj["source_page"]])
    for fin in snapshot.get("restated_profit_loss_summary", []):
        writer.writerow([f"restated_pat_{fin['period']}", f"{fin['restated_pat_inr_crore']} Cr", fin["source_page"]])
    return buf.getvalue().encode("utf-8")


st.title("FinRAG — Local Financial DRHP Analyst")
st.caption("100% local, privacy-first Hybrid RAG (BM25 + ChromaDB + Ollama) with page-level source verification.")

try:
    settings, retriever, chunk_count, source_file, snapshot = load_engine()
except Exception as exc:
    st.error(f"Could not initialize FinRAG index: {exc}")
    st.info("Run `python -m finrag ingest` and ensure `vector_db/` (or `vector_db_v2/`) exists.")
    st.stop()

with st.sidebar:
    st.header("System Status")
    try:
        models = list_models(settings.ollama_base_url)
        st.success(f"Ollama online ({len(models)} models)")
    except OllamaError as exc:
        st.error(str(exc))
    st.metric("Document", source_file)
    st.metric("Indexed Chunks", f"{chunk_count:,}")
    st.metric("Models", f"{settings.embed_model} + {settings.llm_model}")
    top_k = st.slider("Evidence Chunks (top-k)", min_value=3, max_value=10, value=settings.top_k)

    st.divider()
    st.subheader("Sample Questions")
    samples = [
        "What is the total issue size in crores?",
        "Who is the Registrar to the Issue and what are their contact details?",
        "Who are the promoters of the company?",
        "What are the objects of the issue?",
        "What was the company's Restated Profit or Loss in Fiscal 2026 and Fiscal 2025?",
        "How much is being raised through the Offer for Sale (OFS)?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["prefill_q"] = s

tab_qa, tab_snapshot = st.tabs(["Ask DRHP (Hybrid RAG)", "Deal Snapshot (Structured BI)"])

with tab_qa:
    default_q = st.session_state.pop("prefill_q", "")
    question = st.text_input("Ask a question about the DRHP:", value=default_q, placeholder="e.g., What is the total issue size in crores?")
    if st.button("Analyze", type="primary") and question.strip():
        try:
            with st.spinner("Embedding query & running Hybrid BM25 + Dense retrieval..."):
                q_vec = embed_query(
                    question,
                    base_url=settings.ollama_base_url,
                    model=settings.embed_model,
                    timeout=settings.embed_timeout,
                )
                chunks = retriever.retrieve(question, q_vec, top_k=top_k)
                confidence, best_cos = retriever.assess_confidence(chunks)

            badge_color = {"high": "green", "medium": "orange", "low": "red"}[confidence]
            st.markdown(f"**Evidence Confidence:** :{badge_color}[{confidence.upper()}]  |  Best cosine similarity: `{best_cos:.4f}`")

            if not chunks or confidence == "low":
                st.warning("Information not found. Retrieval similarity fell below the evidence gate.")
            else:
                messages = build_messages(question, chunks)
                st.subheader("Answer")
                st.write_stream(
                    chat_stream(
                        messages,
                        base_url=settings.ollama_base_url,
                        model=settings.llm_model,
                        temperature=settings.temperature,
                        timeout=settings.llm_timeout,
                    )
                )

            st.subheader("Retrieved Source Evidence")
            for idx, ch in enumerate(chunks, start=1):
                label = f"Source {idx} — {ch.page_label} | RRF={ch.rrf_score:.4f} | dense={ch.dense_cosine} | bm25={ch.bm25_score}"
                with st.expander(label, expanded=(idx <= 2)):
                    st.text(ch.text)
        except OllamaError as exc:
            st.error(f"Ollama error: {exc}")

with tab_snapshot:
    st.subheader("Deterministic DRHP Deal Snapshot")
    st.caption("Extracted via layout-aware parsing & exact Python unit conversion (₹ million ÷ 10 = ₹ crore). Ready for Excel / Power BI.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fresh Issue Size", f"₹{snapshot['fresh_issue_inr_crore']:,.0f} Cr" if snapshot.get("fresh_issue_inr_crore") else "N/A")
    c2.metric("Offer for Sale (OFS)", snapshot.get("offer_for_sale", "N/A"))
    c3.metric("Pre-IPO Option", f"₹{snapshot['pre_ipo_placement_option_inr_crore']:,.0f} Cr" if snapshot.get("pre_ipo_placement_option_inr_crore") else "N/A")

    st.markdown(f"**Company:** {snapshot.get('company_name')}  \n**CIN:** `{snapshot.get('cin')}`  \n**DRHP Date:** {snapshot.get('drhp_date')}  \n**Promoter:** {snapshot.get('promoter')}  \n**Registrar:** {snapshot.get('registrar')}")

    if snapshot.get("objects_of_issue"):
        st.markdown("#### Objects of the Issue")
        st.dataframe(snapshot["objects_of_issue"], use_container_width=True, hide_index=True)

    if snapshot.get("restated_profit_loss_summary"):
        st.markdown("#### Restated Profit / (Loss) Summary")
        st.dataframe(snapshot["restated_profit_loss_summary"], use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download JSON",
        data=json.dumps(snapshot, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name="deal_snapshot.json",
        mime="application/json",
    )
    d2.download_button(
        "Download CSV",
        data=snapshot_to_csv_bytes(snapshot),
        file_name="deal_snapshot.csv",
        mime="text/csv",
    )

# FinRAG — Local Financial DRHP Analyst

[![CI](https://github.com/harsh-1817/finrag-drhp-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/harsh-1817/finrag-drhp-analyst/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![100% Local](https://img.shields.io/badge/inference-100%25%20local%20(Ollama)-orange.svg)](https://ollama.com/)

A **100% local, privacy-first Hybrid Retrieval-Augmented Generation (RAG) system** and **structured deal-snapshot extractor** for analyzing 600+ page Indian IPO **Draft Red Herring Prospectus (DRHP)** filings — built with zero paid APIs and zero cloud data leakage.

Tested end-to-end on a **678-page DRHP** (3,584 cross-page chunks) running entirely on CPU (**Intel Core i3-1220P, 24 GB RAM**, ~2.6 GB model memory via Ollama).

---

## Key Features

- **Hybrid Retrieval (BM25 + Dense Vector Search + RRF):** Combines semantic embeddings (`nomic-embed-text` with asymmetric `search_document:` / `search_query:` prefixes) and a pure-Python Okapi BM25 lexical index, fused via weighted **Reciprocal Rank Fusion** to retrieve both conceptual passages and exact financial entities.
- **Layout-Aware PDF Ingestion:** Uses PyMuPDF to extract 678 pages in **~2.3–3.0 seconds**, applies **cross-page overlap** (`320` chars) so headings/tables split across page breaks remain intact, and auto-detects the **DRHP printed page offset** (e.g., `DRHP p.26` vs. `PDF p.30`).
- **Hallucination & Financial Safety Controls:**
  - **Evidence Gate:** Evaluates cosine similarity and BM25 rank before invoking the LLM, returning `"Information not found."` when evidence is weak.
  - **Deterministic Indian Unit Conversion:** Pre-computes exact `₹ million ↔ ₹ crore ↔ ₹ lakh` conversions in Python (`1 crore = 10 million`) and injects them as grounded context so the 3B model never does mental unit math.
  - **Role-Separated Prompting & Dual Citations:** Uses Ollama `/api/chat` (`system` + `user` roles, `temperature=0`), guards against prompt injection, distinguishes the issuer from peer-IPO track-record tables, and cites `[DRHP p.X / PDF p.Y]` inline.
- **Safe Content-Addressed Vector Indexing:** Stores chunks in **ChromaDB (cosine space)** using deterministic **SHA-256 content-hashed IDs** with `doc_id` metadata and automatic stale-chunk pruning on re-index.
- **Structured DRHP Deal Snapshot (BI Ready):** Deterministically extracts key IPO terms (Company, CIN, Promoter, Registrar, Fresh Issue, OFS status, Pre-IPO Placement, Objects of the Issue breakdown with %, and Restated PAT summary) and exports clean **JSON / CSV** files for Excel, Tableau, or Power BI.
- **Interactive Streamlit UI & Unified CLI:** Stream answers live in the terminal or browser alongside **evidence-confidence badges** and expandable source passages.

---

## Architecture

```mermaid
flowchart LR
    A["DRHP PDF (600+ pp.)"] --> B["PyMuPDF Ingestion<br/>cross-page overlap +<br/>DRHP page-offset detection"]
    B --> C["Chunk Manifest (JSON)<br/>SHA-256 content-hashed IDs"]
    C --> D["Ollama: nomic-embed-text<br/>(search_document: prefix)"]
    D --> E["ChromaDB (Cosine Space)<br/>stale-chunk cleanup"]
    C --> F["Pure-Python BM25Okapi<br/>lexical index"]
    C --> G["Deterministic Deal Snapshot<br/>(JSON / CSV for BI tools)"]

    Q["User Question"] --> QE["Ollama: nomic-embed-text<br/>(search_query: prefix)"]
    QE --> E
    Q --> F
    E --> R["Weighted Reciprocal Rank Fusion<br/>+ section anchor retrieval"]
    F --> R
    R --> GATE{"Evidence Gate<br/>(cosine + BM25)"}
    GATE -- "Low" --> REF["Safe Refusal:<br/>'Information not found.'"]
    GATE -- "Medium / High" --> U["Python Unit Conversion Hints<br/>(1 crore = 10 million)"]
    U --> LLM["Ollama: qwen2.5:3b<br/>/api/chat, temp=0, streaming"]
    LLM --> OUT["Grounded Answer +<br/>DRHP/PDF Citations +<br/>Source Evidence Panel"]
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.11+ |
| **PDF Parsing & Chunking** | PyMuPDF (`pymupdf`), optional `pymupdf4llm`, `langchain-text-splitters` |
| **Embeddings** | Ollama `nomic-embed-text` (768-dim, unit L2-normalized, task-prefixed) |
| **Vector Database** | ChromaDB (`PersistentClient`, cosine HNSW space) |
| **Lexical Search & Fusion** | Pure-Python BM25Okapi + weighted Reciprocal Rank Fusion |
| **LLM Inference** | Ollama `qwen2.5:3b` (`/api/chat`, streaming, `temperature=0`) |
| **Web Interface** | Streamlit |
| **Testing & CI** | `unittest` / `pytest`, `ruff`, GitHub Actions |

---

## Sample Output & Verification

### 1. Grounded Q&A (with Source Citations)

Tested on the **Navi Limited DRHP (Dec 10, 2026 — 678 pages)**:

- **Question:** *What was the company's Revenue from Operations and Restated Profit or Loss in Fiscal 2026 and Fiscal 2025?*
- **Answer:**
  > For Fiscal 2026:
  > - Revenue from Operations: ₹30,061.65 million `[Source 2 | DRHP p.26 (PDF p.30)]`
  > - Restated Profit/Loss from Continuing Operations: (₹4,659.85) million `[Source 2 | DRHP p.26 (PDF p.30)]`
  >
  > For Fiscal 2025:
  > - Revenue from Operations: ₹25,828.11 million `[Source 2 | DRHP p.26 (PDF p.30)]`
  > - Restated Profit/Loss from Continuing Operations: (₹1,263.79) million `[Source 2 | DRHP p.26 (PDF p.30)]`

- **Question:** *What is the total issue size in crores?*
- **Answer:**
  > The total issue size is ₹3,000.00 crore, as stated in `[Source 4 | PDF p.2]` (`₹30,000.00 million`).

- **Question:** *What was the company's share price on NSE on January 15, 2025?* *(absent from DRHP)*
- **Answer:**
  > `Information not found.`

### 2. Automated Evaluation Summary

FinRAG includes a reproducible **11-question DRHP evaluation suite** ([`eval/benchmark_questions.json`](eval/benchmark_questions.json)) covering Issue Size, Registrar, Promoters, Objects of the Issue, Financial Performance, Risk Factors, placeholders (`[●]`), absent facts, ambiguous queries, false premises, and Indian unit conversions.

| Evaluation Metric | Measured Result |
|---|---|
| **Critical Financial Hallucinations** | **0 / 11** |
| **Strict Keyword-Graded PASS** | 5 / 11 *(+ 2 partial, incl. safe placeholder refusal)* |
| **Inline Source Citations** | 6 / 11 answers |
| **678-Page Ingestion Time** | ~2.3–3.0 s (`page_offset = +4`) |
| **Deal Snapshot Extraction** | All fields exact (Company, CIN, Promoter, Registrar, Issue Size, OFS, Objects %, 5 PAT periods) |

Full structured output is saved in [`eval/results_v2.json`](eval/results_v2.json).

### 3. Structured Deal Snapshot (JSON / CSV)

Running `python -m finrag snapshot --csv-out deal_snapshot.csv` produces analytics-ready structured data in **<1 second**:

```json
{
  "company_name": "NAVI LIMITED (FORMERLY KNOWN AS NAVI TECHNOLOGIES LIMITED)",
  "cin": "U72900KA2018PLC119297",
  "drhp_date": "10, December 2026",
  "promoter": "SACHIN BANSAL",
  "registrar": "MUFG Intime India Private Limited (Formerly Link Intime India Private Limited)",
  "fresh_issue_inr_million": 30000.0,
  "fresh_issue_inr_crore": 3000.0,
  "offer_for_sale": "Not applicable",
  "pre_ipo_placement_option_inr_crore": 600.0,
  "objects_of_issue": [
    { "object_number": 1, "description": "Investment in Navi Finserv Limited...", "amount_inr_crore": 1200.0, "pct_of_gross_issue": 40.0 },
    { "object_number": 2, "description": "Repayment/pre-payment of borrowings...", "amount_inr_crore": 500.0, "pct_of_gross_issue": 16.67 },
    { "object_number": 3, "description": "Customer acquisition & promotion...", "amount_inr_crore": 580.0, "pct_of_gross_issue": 19.33 }
  ],
  "restated_profit_loss_summary": [
    { "period": "6M ended Sep 30, 2026", "restated_pat_inr_crore": 130.77, "source_page": "DRHP p.26 (PDF p.30)" },
    { "period": "Fiscal 2026", "restated_pat_inr_crore": -465.99, "source_page": "DRHP p.26 (PDF p.30)" },
    { "period": "Fiscal 2025", "restated_pat_inr_crore": -126.38, "source_page": "DRHP p.26 (PDF p.30)" },
    { "period": "Fiscal 2024", "restated_pat_inr_crore": 358.55, "source_page": "DRHP p.26 (PDF p.30)" }
  ]
}
```

---

## Project Structure

```text
finrag-drhp-analyst/
├── .github/workflows/ci.yml      # GitHub Actions: Ruff lint + pytest (Python 3.11 & 3.12)
├── src/finrag/
│   ├── config.py                 # Env-driven Settings dataclass (zero hardcoded paths)
│   ├── ingest.py                 # PyMuPDF extraction, cross-page overlap, page-offset detection
│   ├── embeddings.py             # Ollama /api/embed client (retries, timeouts, task prefixes)
│   ├── store.py                  # ChromaDB cosine store, SHA-256 IDs, stale-chunk pruning
│   ├── retriever.py              # Pure-Python BM25Okapi + Dense RRF + evidence gate
│   ├── units.py                  # Exact Indian unit conversion (million ↔ crore ↔ lakh)
│   ├── qa.py                     # Ollama /api/chat client (streaming, strict citation rules)
│   ├── extractor.py              # Deterministic DRHP Deal Snapshot extractor (JSON / CSV)
│   └── cli.py                    # Unified CLI: doctor | ingest | index | retrieve | ask | snapshot
├── app.py                        # Streamlit UI (streaming Q&A, evidence cards, Deal Snapshot)
├── eval/                         # Automated 11-question DRHP evaluation suite
├── tests/                        # 16 unit tests (no Ollama/GPU required)
├── requirements.txt              # Slim runtime dependencies
├── requirements-ui.txt           # Optional Streamlit UI
├── requirements-dev.txt          # pytest + ruff
├── pyproject.toml                # Package & linter config
├── .env.example                  # Configurable environment variables
└── LICENSE                       # MIT License
```

> **Privacy & Repo Hygiene:** PDFs (`*.pdf`), vector stores (`vector_db*/`), generated chunks (`chunks*.json`), `.env`, and virtual environments (`.venv/`) are strictly excluded via `.gitignore`.

---

## Quickstart (100% Free & Local)

### 1. Prerequisites
- Python **3.11 or 3.12** (also tested locally on 3.14)
- [Ollama](https://ollama.com/) installed locally

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

### 2. Install
```bash
git clone https://github.com/harsh-1817/finrag-drhp-analyst.git
cd finrag-drhp-analyst
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional Streamlit UI:
pip install -r requirements-ui.txt
```

### 3. Run Pipeline on Any DRHP PDF
Place a publicly filed DRHP PDF at `./sample.pdf` (or set `FINRAG_PDF_PATH` in `.env`):

```bash
# Check local environment & Ollama models
PYTHONPATH=src python -m finrag doctor

# Extract & chunk PDF (~2–3 seconds for 678 pages)
PYTHONPATH=src python -m finrag ingest --pdf sample.pdf

# Index into cosine ChromaDB with content-hashed IDs (resumable in batches)
PYTHONPATH=src python -m finrag index --rebuild

# Extract structured Deal Snapshot (JSON + CSV)
PYTHONPATH=src python -m finrag snapshot --json-out deal_snapshot.json --csv-out deal_snapshot.csv

# Ask a question with live token streaming
PYTHONPATH=src python -m finrag ask --stream "What is the total issue size in crores?"

# Launch Streamlit web app
streamlit run app.py
```

*(On Windows PowerShell, set `$env:PYTHONPATH="src"` before running `python -m finrag ...`, or install locally with `pip install -e .`)*

### 4. Run Tests & Evaluation
```bash
# 16 unit tests (fast, offline, no Ollama required)
PYTHONPATH=src python -m unittest discover -s tests -v

# Run 11-question DRHP evaluation against local Ollama
python eval/run_eval.py
```

---

## Hardware Footprint (Measured)

| Component | Memory / Disk | Latency (CPU, Intel i3-1220P) |
|---|---|---|
| `nomic-embed-text` (Ollama) | 274 MB disk / **389 MB RAM** | ~2.1 s / query |
| `qwen2.5:3b` (Ollama) | 1.9 GB disk / **2.2 GB RAM** | 7.3–10.4 tok/s (8–50 s / answer) |
| ChromaDB (`3,689` vectors) | ~36 MB disk | **2–3 ms** warm search |
| Pure-Python BM25Okapi | In-memory (<30 MB) | <40 ms / query |

---

## Current Limitations & Roadmap

- **Small-model role disambiguation:** Quantized 3B models can occasionally confuse adjacent cover-page roles (e.g., Company Secretary vs. Registrar) or miss a promoter line when legal boilerplate crowds the context window; the deterministic Deal Snapshot handles those fields accurately, and testing larger local models (e.g., `qwen2.5:7b`) is planned.
- **CPU embedding time:** Full fresh indexing of ~3,600 chunks on an i3-1220P takes ~25–30 minutes (resumable in batches of 16).
- **Planned enhancements:** Multi-DRHP comparison dashboard (`doc_id` metadata filter is already in place), local ONNX cross-encoder reranking benchmark, and expanded Balance Sheet / Cash Flow evaluation cases.

---

## Disclaimer

This project is strictly for **educational, engineering portfolio, and research purposes**. It does **not** constitute financial or investment advice. Always verify material figures directly against official SEBI-filed prospectuses.

## License

Released under the [MIT License](LICENSE).

---

## Author
**Harsh Trivedi**  
**MBA (Computer Management) | Data & Business Analytics & Financial Markets**

**Certifications:** NISM Research Analyst (Series XV) · NISM Equity Derivatives (Series VIII)

**GitHub:** [github.com/harsh-1817](https://github.com/harsh-1817) · **LinkedIn:** [harsh-trivedi-679657149](https://www.linkedin.com/in/harsh-trivedi-679657149/) · **Email:** [harshshivamtrivedi@gmail.com](mailto:harshshivamtrivedi@gmail.com)

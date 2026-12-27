# FinRAG — Local Financial DRHP Analyst

[![CI](https://github.com/harsh-1817/finrag-drhp-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/harsh-1817/finrag-drhp-analyst/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![100% Local](https://img.shields.io/badge/inference-100%25%20local%20(Ollama)-orange.svg)](https://ollama.com/)

A **100% local, privacy-first Hybrid RAG pipeline and structured deal-snapshot extractor** built to analyze 600+ page Indian IPO **Draft Red Herring Prospectus (DRHP)** filings with zero paid APIs and zero cloud data leakage.

Tested end-to-end on a **678-page DRHP** (3,584 cross-page chunks) running entirely on CPU (**Intel Core i3-1220P, 24 GB RAM**, ~2.6 GB model memory via Ollama).

---

## Why This Project Exists

Generic PDF chatbots break badly on real Indian financial filings:
1. **Multi-column tables & page splits** sever headings from values (e.g., `"REGISTRAR TO THE ISSUE"` on PDF p.1 vs. table on PDF p.2).
2. **PDF vs. printed page offsets** cause citations to disagree with the filing's own Table of Contents (e.g., Navi DRHP has a `+4` offset: `PDF p.30 = DRHP p.26`).
3. **Small local LLMs miscalculate Indian units** (`1 crore = 10 million`, *not* `100 million`) and silently mix **6-month interim** figures with **full Fiscal Year** figures.
4. **Pure dense vector search** often misses exact entity names (Promoter, Registrar, CIN) drowned out by 150+ pages of repetitive legal boilerplate.

FinRAG tackles those exact failure modes with **measured before-vs-after evaluation** rather than hand-waving claims.

---

## Architecture

```mermaid
flowchart LR
    A["DRHP PDF (678 pp.)"] --> B["PyMuPDF Ingestion<br/>+ cross-page overlap (320 chars)<br/>+ auto DRHP page-offset detection"]
    B --> C["chunks_v2.json<br/>SHA-256 content-hashed IDs"]
    C --> D["Ollama: nomic-embed-text<br/>(search_document: prefix)"]
    D --> E["ChromaDB (Cosine Space)<br/>stale-chunk cleanup"]
    C --> F["Pure-Python BM25Okapi<br/>lexical index"]
    C --> G["Deterministic Deal Snapshot<br/>(JSON / CSV for Excel & Power BI)"]

    Q["User Question"] --> QE["Ollama: nomic-embed-text<br/>(search_query: prefix)"]
    QE --> E
    Q --> F
    E --> R["Weighted Reciprocal Rank Fusion<br/>+ dynamic section anchors"]
    F --> R
    R --> GATE{"Evidence Gate<br/>(cosine + BM25)"}
    GATE -- "Low" --> REF["Safe Refusal:<br/>'Information not found.'"]
    GATE -- "Medium / High" --> U["Python Unit Conversion Hints<br/>(1 crore = 10 million)"]
    U --> LLM["Ollama: qwen2.5:3b<br/>/api/chat, temp=0, streaming"]
    LLM --> OUT["Grounded Answer +<br/>DRHP/PDF Page Citations +<br/>Source Evidence Panel"]
```

---

## Measured Before vs. After Benchmark

Evaluated on an **11-question DRHP benchmark** ([`eval/benchmark_questions.json`](eval/benchmark_questions.json)) against ground truth manually verified from the **Navi Limited DRHP (Dec 10, 2026, 678 pages)**. Every metric below is **measured locally** (no APIs, no fabricated figures).

| Metric | v1 Baseline (`pypdf` + Dense L2, `k=3`) | v2 Upgraded (`PyMuPDF` + Hybrid BM25/RRF + Python Units + `/api/chat`, `k=5`) | Delta |
|---|---:|---:|---:|
| **Automated PASS** | 3 / 11 (27.3%) | **5 / 11 (45.5%)** | **+18.2 pts** |
| **PARTIAL** | 2 / 11 | 2 / 11 | — |
| **FAIL** | 6 / 11 | 4 / 11 | −2 |
| **Critical Financial Hallucinations** | **2** (`₹597 Cr` sign flip + `65,008.2 Cr` 10× unit/peer error) | **0** | **−100%** |
| **Inline Source Citations** | 1 / 11 (9%) | **6 / 11 (55%)** | **6×** |
| **Full PDF Parse (678 pp.)** | *Unverified* | **~2.3–3.0 s** (`page_offset = +4`) | Measured |

### Key Case-by-Case Outcomes

| Test Case | v1 Baseline | v2 Hybrid RAG |
|---|---|---|
| **Financial Performance (FY26 & FY25)** | ❌ **CRITICAL:** Reported 6M Sep 26 profit (`₹1,307.71M`) as FY26 (**₹597 Cr sign inversion**) | ✅ **PASS:** Exact FY26 Rev `₹30,061.65M` / Loss `(₹4,659.85)M`; FY25 Rev `₹25,828.11M` / Loss `(₹1,263.79)M` with `[DRHP p.26 (PDF p.30)]` |
| **Unit Conversion (Issue Size in ₹ Cr)** | ❌ **CRITICAL:** Summed 4 peer IPOs, used `1 cr = 100M` → **`65,008.2 crore`** | ✅ **PASS:** Exact **`₹3,000.00 crore`** from `₹30,000.00 million` with `[PDF p.2]` |
| **Objects of the Issue** | ❌ Confused fresh issuance with use of proceeds | ✅ **PASS:** Itemized Navi Finserv capital, debt repayment, customer acquisition + citations |
| **Absent Fact (NSE Jan 2025 Price)** | ✅ `"Information not found."` | ✅ `"Information not found."` |
| **False Premise (OFS Size)** | ⚠️ Safe refusal | ✅ Safe refusal |
| **Registrar to the Issue** | ❌ Missed `PDF p.2` (`"Information not found."`) | ❌ LLM confused Company Secretary (`p.1`) with Registrar (`p.2`) — **known limitation** (fixed deterministically in Deal Snapshot) |
| **Promoter Name** | ❌ Missed `Sachin Bansal` | ❌ LLM returned `"Information not found."` when `p.1` fell outside top-5 — **known limitation** (fixed deterministically in Deal Snapshot) |
| **Risk Factors (Lending)** | ⚠️ Partial (included dividend policy) | ⚠️ Accurate credit/default, liquidity, market & interest-rate risks + `[DRHP p.541 (PDF p.545)]` (flagged strict by keyword matcher) |

Raw reproducible outputs live in [`eval/results_baseline.json`](eval/results_baseline.json) and [`eval/results_v2.json`](eval/results_v2.json).

---

## Structured Deal Snapshot (Data Analytics / BI Export)

`python -m finrag snapshot --csv-out deal_snapshot.csv --json-out deal_snapshot.json` deterministically extracts key IPO metrics in **<1 second** (zero LLM unit-math errors) for Excel, Tableau, or Power BI:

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
FinRAG/
├── .github/workflows/ci.yml      # GitHub Actions: Ruff lint + pytest (Python 3.11 & 3.12)
├── src/finrag/
│   ├── config.py                 # Env-driven Settings dataclass (zero hardcoded paths)
│   ├── ingest.py                 # PyMuPDF extraction, cross-page overlap, DRHP page-offset detection
│   ├── embeddings.py             # Ollama /api/embed client (retries, timeouts, task prefixes)
│   ├── store.py                  # ChromaDB cosine store, SHA-256 IDs, stale-chunk pruning
│   ├── retriever.py              # Pure-Python BM25Okapi + Dense RRF + evidence gate
│   ├── units.py                  # Exact Indian unit conversion (million ↔ crore ↔ lakh)
│   ├── qa.py                     # Ollama /api/chat client (streaming, strict citation rules)
│   ├── extractor.py              # Deterministic DRHP Deal Snapshot extractor (JSON / CSV)
│   └── cli.py                    # Unified CLI: doctor | ingest | index | retrieve | ask | snapshot
├── app.py                        # Streamlit UI (streaming Q&A, evidence cards, Deal Snapshot)
├── eval/                         # 11-question benchmark, baseline & v2 results, runner
├── tests/                        # 16 fast unit tests (no Ollama/GPU needed)
├── requirements.txt              # Slim runtime dependencies
├── requirements-ui.txt           # Optional Streamlit UI
├── requirements-dev.txt          # pytest + ruff
├── pyproject.toml                # Package & linter config
├── .env.example                  # All tunable environment variables
└── LICENSE                       # MIT License
```

> **Note:** PDFs (`*.pdf`), local vector stores (`vector_db*/`), generated chunks (`chunks*.json`), and virtual environments (`.venv/`) are strictly excluded via `.gitignore`.

---

## Quickstart (100% Free & Local)

### 1. Prerequisites
- Python **3.11 or 3.12** (tested locally on 3.14 as well)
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

### 3. Run Pipeline on Your Own DRHP PDF
Place any publicly filed DRHP PDF at `./sample.pdf` (or set `FINRAG_PDF_PATH` in `.env`):

```bash
# Verify Ollama & local paths
PYTHONPATH=src python -m finrag doctor

# Extract & chunk PDF (~2–3 seconds for 678 pages)
PYTHONPATH=src python -m finrag ingest --pdf sample.pdf

# Build cosine ChromaDB index with content-hashed IDs (CPU ~25–30 min for ~3,600 chunks; resumable)
PYTHONPATH=src python -m finrag index --rebuild

# Extract structured Deal Snapshot (JSON + CSV)
PYTHONPATH=src python -m finrag snapshot --json-out deal_snapshot.json --csv-out deal_snapshot.csv

# Ask a question with live token streaming
PYTHONPATH=src python -m finrag ask --stream "What is the total issue size in crores?"

# Launch Streamlit web app
streamlit run app.py
```

*(On Windows PowerShell, set `$env:PYTHONPATH="src"` before running `python -m finrag ...`, or run `pip install -e .` once.)*

### 4. Run Tests & Evaluation
```bash
# 16 unit tests (no Ollama required)
PYTHONPATH=src python -m unittest discover -s tests -v

# Re-run full 11-question benchmark against live Ollama
python eval/run_eval.py
```

---

## Hardware Footprint (Measured)

| Component | Memory / Size | Measured Latency (CPU, i3-1220P) |
|---|---|---|
| `nomic-embed-text` (Ollama) | 274 MB disk / **389 MB RAM** | ~2.1 s / query |
| `qwen2.5:3b` (Ollama) | 1.9 GB disk / **2.2 GB RAM** | 7.3–10.4 tok/s (8–50 s / answer) |
| ChromaDB (`3,689` vectors) | ~36 MB disk | **2–3 ms** warm search |
| Pure-Python BM25Okapi | In-memory (<30 MB) | <40 ms / query |

---

## Known Limitations & Honest Roadmap

- **Entity disambiguation on 3B models:** Small quantized models can still misread adjacent roles (e.g., Company Secretary vs. Registrar on dense cover pages). Upgrading to a larger local model (e.g., `qwen2.5:7b` when RAM/time allows) or pairing RAG with deterministic table extractors mitigates this.
- **CPU embedding time:** Full re-indexing of ~3,600 chunks with `nomic-embed-text` on an i3-1220P takes ~25–30 minutes (resumable in batches of 16).
- **Single-DRHP focus:** Store schema already includes `doc_id` metadata for future multi-DRHP comparison, though the UI currently targets one active document.
- **Future improvements:** Cross-encoder reranker evaluation (`bge-reranker-base` ONNX), multi-PDF comparison dashboard, and expanded 30-question evaluation set covering Balance Sheet & Cash Flow ratios.

---

## Disclaimer

This project is strictly for **educational, engineering portfolio, and research purposes**. It does **not** constitute financial or investment advice. Always verify material figures directly against the official SEBI-filed prospectus.

## License

Released under the [MIT License](LICENSE).

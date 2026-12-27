"""Automated DRHP benchmark runner comparing FinRAG v2 against the baseline."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrag.cli import _build_runtime  # noqa: E402
from finrag.config import load_settings  # noqa: E402
from finrag.embeddings import embed_query  # noqa: E402
from finrag.qa import answer_question  # noqa: E402


def score_case(case: dict, answer: str, retrieved_pages: list[int]) -> tuple[str, list[str]]:
    """Heuristic automated grading against verified DRHP facts and forbidden errors."""
    low = answer.lower()
    reasons: list[str] = []

    for bad in case.get("forbidden_any", []):
        if bad.lower() in low:
            reasons.append(f"forbidden:{bad}")
            return "FAIL", reasons

    req_any = case.get("required_any", [])
    any_ok = (not req_any) or any(tok.lower() in low for tok in req_any)
    req_all = case.get("required_all", [])
    missing_all = [tok for tok in req_all if tok.lower() not in low]

    if not any_ok:
        reasons.append(f"missing_any:{req_any}")
    if missing_all:
        reasons.append(f"missing_all:{missing_all}")

    exp_pages = case.get("expected_pages", [])
    hit_page = (not exp_pages) or any(p in retrieved_pages for p in exp_pages)
    if not hit_page:
        reasons.append(f"page_miss:expected {exp_pages}, got {retrieved_pages}")

    if any_ok and not missing_all:
        return ("PASS" if hit_page else "PARTIAL"), reasons
    if any_ok and missing_all:
        return "PARTIAL", reasons
    return "FAIL", reasons


def main() -> int:
    settings = load_settings()
    bench_path = ROOT / "eval" / "benchmark_questions.json"
    cases = json.loads(bench_path.read_text(encoding="utf-8"))
    retriever, _ = _build_runtime(settings)

    def _embed(q: str) -> list[float]:
        return embed_query(
            q,
            base_url=settings.ollama_base_url,
            model=settings.embed_model,
            timeout=settings.embed_timeout,
        )

    results = []
    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0}
    citations = 0

    for case in cases:
        res = answer_question(
            case["question"],
            retriever,
            _embed,
            base_url=settings.ollama_base_url,
            llm_model=settings.llm_model,
            top_k=settings.top_k,
            temperature=settings.temperature,
            timeout=settings.llm_timeout,
        )
        pages = [s.pdf_page for s in res.sources]
        verdict, reasons = score_case(case, res.answer, pages)
        counts[verdict] += 1
        has_cite = bool(re.search(r"\[(Source\s+\d+\s*\|\s*)?(DRHP|PDF)\s*p?\.\s*\d+", res.answer, re.IGNORECASE))
        if has_cite:
            citations += 1
        total_s = round(res.embed_seconds + res.retrieve_seconds + res.llm_seconds, 2)
        print(
            f"[{case['id']}] {verdict:7s} | conf={res.confidence:6s} | cite={str(has_cite):5s} | "
            f"{total_s:5.2f}s | pages={pages} | {reasons or 'OK'}",
            flush=True,
        )
        print(f"  ANSWER: {res.answer.replace(chr(10), ' ')[:360]}\n", flush=True)
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "verdict": verdict,
                "reasons": reasons,
                "has_citation": has_cite,
                "confidence": res.confidence,
                "best_cosine": res.best_cosine,
                "pages": pages,
                "embed_s": res.embed_seconds,
                "retrieve_s": res.retrieve_seconds,
                "llm_s": res.llm_seconds,
                "total_s": total_s,
                "answer": res.answer,
            }
        )

    out = {
        "run_name": "v2_hybrid_bm25_pymupdf",
        "config": {
            "parser": "PyMuPDF + pymupdf4llm cover tables + cross-page overlap",
            "retrieval": f"Hybrid BM25 + Dense RRF (top_k={settings.top_k})",
            "embed_model": settings.embed_model,
            "llm_model": settings.llm_model,
            "prompt": "/api/chat system+user + deterministic unit hints",
        },
        "summary": {
            "total": len(cases),
            "pass": counts["PASS"],
            "partial": counts["PARTIAL"],
            "fail": counts["FAIL"],
            "pass_rate_pct": round(counts["PASS"] / len(cases) * 100, 1),
            "inline_citations_present": citations,
        },
        "cases": results,
    }
    out_path = ROOT / "eval" / "results_v2.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")
    print(
        f"Summary: PASS={counts['PASS']} | PARTIAL={counts['PARTIAL']} | "
        f"FAIL={counts['FAIL']} | Citations={citations}/{len(cases)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

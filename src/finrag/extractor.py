"""Deterministic DRHP Deal Snapshot extractor for Data Analyst / BI workflows.

Extracts verified key IPO terms and Objects of the Issue directly from parsed DRHP
pages using regex + Markdown structure (zero LLM hallucination or unit-math error),
and exports clean JSON / CSV tables ready for Power BI, Tableau, or Excel.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from finrag.ingest import ChunkRecord
from finrag.units import million_to_crore


def _joined_pages(records: list[ChunkRecord], pages: list[int]) -> str:
    parts = [r.text for r in records if r.pdf_page in pages]
    return "\n".join(parts)


def _find_first(pattern: str, text: str, flags: int = re.IGNORECASE | re.DOTALL) -> str | None:
    m = re.search(pattern, text, flags)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else None


def extract_deal_snapshot(records: list[ChunkRecord], *, page_offset: int | None = None) -> dict:
    """Extract a structured, source-cited IPO summary directly from DRHP chunks."""
    cover_text = _joined_pages(records, [1, 2, 3])
    # Clean markdown emphasis tags for robust regex extraction
    cover_plain = re.sub(r"[*_`#<>]|br\s*/?", " ", cover_text)
    cover_plain = re.sub(r"\s+", " ", cover_plain)

    def _drhp_pg(pdf_page: int) -> int:
        return pdf_page - page_offset if (page_offset is not None and pdf_page - page_offset >= 1) else pdf_page

    company = _find_first(r"([A-Z][A-Za-z0-9 &.,()]+?)\s+CORPORATE IDENTITY NUMBER", cover_plain)
    if company:
        company = re.sub(r"^.*?(?:100%\s*)?Book Built Issue\s+", "", company, flags=re.IGNORECASE).strip()
    cin = _find_first(r"CORPORATE IDENTITY NUMBER\s*:\s*([A-Z0-9]{21})", cover_plain)
    drhp_date = _find_first(r"Dated\s+([0-9]{1,2},?\s+[A-Za-z]+\s+[0-9]{4})", cover_plain)
    promoter = _find_first(
        r"PROMOTER\s*:\s*([A-Z][A-Z\s.&]+?)(?=\s+DETAILS|\s+OFFER|\s+TOTAL|\s+\||\s+INITIAL)",
        cover_plain,
    )

    fresh_m_str = _find_first(
        r"Fresh\s+issue.{0,120}?aggregating\s+up\s+to\s+₹\s*([0-9,]+\.[0-9]{2})\s*million",
        cover_plain,
    )
    fresh_m = float(fresh_m_str.replace(",", "")) if fresh_m_str else None
    pre_ipo_str = _find_first(
        r"aggregating\s+up\s+to\s+₹\s*([0-9,]+\.[0-9]{2})\s*million\s+prior\s+to\s+filing",
        cover_plain,
    )
    pre_ipo_m = float(pre_ipo_str.replace(",", "")) if pre_ipo_str else None
    ofs_na = bool(re.search(r"OFFER\s+FOR\s+SALE.{0,450}?Not\s+applicable", cover_plain, re.IGNORECASE))

    registrar = _find_first(
        r"REGISTRAR TO THE ISSUE.{0,220}?"
        r"(MUFG Intime[^|]+?\)|Link Intime[^|]+?\)|KFin Technologies[^|]+?\)|Bigshare[^|]+?\)|Cameo[^|]+?\))",
        cover_plain,
    )
    if not registrar:
        registrar = _find_first(
            r"((?:MUFG Intime|Link Intime|KFin Technologies|Bigshare Services|Cameo Corporate)"
            r"[^|]{0,80}(?:Limited|Pvt\.? Ltd\.?))",
            cover_plain,
        )

    # Locate the actual Objects of the Issue section (skip TOC pages < 20)
    obj_pages: list[int] = []
    for rec in records:
        if rec.pdf_page < 20:
            continue
        if ("OBJECTS OF THE ISSUE" in rec.text or "OBJECTS OF THE OFFER" in rec.text):
            obj_pages = [rec.pdf_page, rec.pdf_page + 1]
            break

    objects_items: list[dict] = []
    if obj_pages:
        obj_text = re.sub(r"\s+", " ", _joined_pages(records, obj_pages))
        util_start = obj_text.find("Utilisation of Net Proceeds")
        scope = obj_text[util_start : util_start + 4500] if util_start >= 0 else obj_text
        for num, desc, amt_str in re.findall(
            r"\b([1-5])\.\s+([A-Za-z][^.]{10,160}?)\s+([0-9]{1,3}(?:,[0-9]{3})*\.[0-9]{2})\b",
            scope,
        ):
            amt_m = float(amt_str.replace(",", ""))
            if amt_m >= 50.0 and not any(x["object_number"] == int(num) for x in objects_items):
                objects_items.append(
                    {
                        "object_number": int(num),
                        "description": desc.strip(" ;,-"),
                        "amount_inr_million": amt_m,
                        "amount_inr_crore": round(million_to_crore(amt_m), 2),
                        "pct_of_gross_issue": round((amt_m / fresh_m) * 100, 2) if fresh_m else None,
                        "source_page": f"DRHP p.{_drhp_pg(obj_pages[0])}-{_drhp_pg(obj_pages[-1])}",
                    }
                )
        objects_items.sort(key=lambda x: x["object_number"])

    # Extract Restated consolidated PAT summary sentence when present (handles newlines!)
    fin_metrics: list[dict] = []
    for rec in records:
        flat = re.sub(r"\s+", " ", rec.text)
        m = re.search(
            r"restated\s+profit/?\s*\(loss\)\s+of\s+((?:₹\s*\(?[0-9,]+\.[0-9]{2}\)?\s*million[\s,]*(?:and\s+)?){5})",
            flat,
            re.IGNORECASE,
        )
        if m:
            raw_vals = re.findall(r"₹\s*(\(?[0-9,]+\.[0-9]{2}\)?)\s*million", m.group(1))
            periods = [
                "6M ended Sep 30, 2026",
                "6M ended Sep 30, 2025",
                "Fiscal 2026",
                "Fiscal 2025",
                "Fiscal 2024",
            ]
            if len(raw_vals) == 5:
                for label, raw_val in zip(periods, raw_vals):
                    neg = raw_val.startswith("(") and raw_val.endswith(")")
                    num = float(raw_val.strip("()").replace(",", ""))
                    signed_m = -num if neg else num
                    fin_metrics.append(
                        {
                            "period": label,
                            "restated_pat_inr_million": signed_m,
                            "restated_pat_inr_crore": round(million_to_crore(signed_m), 2),
                            "source_page": f"DRHP p.{_drhp_pg(rec.pdf_page)} (PDF p.{rec.pdf_page})",
                        }
                    )
                break

    return {
        "company_name": company or "Unknown",
        "cin": cin,
        "drhp_date": drhp_date,
        "promoter": promoter,
        "registrar": registrar,
        "fresh_issue_inr_million": fresh_m,
        "fresh_issue_inr_crore": round(million_to_crore(fresh_m), 2) if fresh_m is not None else None,
        "offer_for_sale": "Not applicable" if ofs_na else "See filing",
        "pre_ipo_placement_option_inr_million": pre_ipo_m,
        "pre_ipo_placement_option_inr_crore": round(million_to_crore(pre_ipo_m), 2) if pre_ipo_m is not None else None,
        "objects_of_issue": objects_items,
        "restated_profit_loss_summary": fin_metrics,
        "sources": {
            "cover": "PDF p.1-3",
            "objects": f"DRHP p.{_drhp_pg(obj_pages[0])}-{_drhp_pg(obj_pages[-1])}" if obj_pages else None,
        },
    }


def save_snapshot(snapshot: dict, json_path: Path, csv_path: Path | None = None) -> None:
    """Save structured snapshot as JSON and optional flattened CSV."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(snapshot, fh, indent=2, ensure_ascii=False)

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            ("company_name", snapshot["company_name"], snapshot["sources"]["cover"]),
            ("cin", snapshot["cin"], snapshot["sources"]["cover"]),
            ("drhp_date", snapshot["drhp_date"], snapshot["sources"]["cover"]),
            ("promoter", snapshot["promoter"], snapshot["sources"]["cover"]),
            ("registrar", snapshot["registrar"], snapshot["sources"]["cover"]),
            ("fresh_issue_inr_million", snapshot["fresh_issue_inr_million"], snapshot["sources"]["cover"]),
            ("fresh_issue_inr_crore", snapshot["fresh_issue_inr_crore"], snapshot["sources"]["cover"]),
            ("offer_for_sale", snapshot["offer_for_sale"], snapshot["sources"]["cover"]),
            (
                "pre_ipo_placement_option_inr_crore",
                snapshot["pre_ipo_placement_option_inr_crore"],
                snapshot["sources"]["cover"],
            ),
        ]
        for obj in snapshot.get("objects_of_issue", []):
            rows.append(
                (
                    f"object_{obj['object_number']}_{obj['description'][:40]}",
                    f"{obj['amount_inr_crore']} Cr",
                    obj["source_page"],
                )
            )
        for fin in snapshot.get("restated_profit_loss_summary", []):
            rows.append((f"restated_pat_{fin['period']}", f"{fin['restated_pat_inr_crore']} Cr", fin["source_page"]))

        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["metric", "value", "source"])
            writer.writerows(rows)

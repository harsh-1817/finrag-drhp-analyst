"""Deterministic Indian financial unit conversion utilities.

Small local LLMs frequently confuse `1 crore = 10 million` with `1 crore = 100 million`.
Keeping conversions deterministic in Python prevents 10x numerical errors.
"""

from __future__ import annotations

import re

# Exact Indian numbering factors relative to INR (1 rupee):
# 1 lakh    = 100,000      = 0.1 million
# 1 million = 1,000,000    = 10 lakh   = 0.1 crore
# 1 crore   = 10,000,000   = 10 million = 100 lakh
# 1 billion = 1,000,000,000 = 100 crore = 1,000 million

_FACTOR_TO_INR: dict[str, float] = {
    "inr": 1.0,
    "rupee": 1.0,
    "rupees": 1.0,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
}

_AMOUNT_RE = re.compile(
    r"(?:₹|Rs\.?|INR)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(crores?|cr\.?|lakhs?|lacs?|millions?|mn|billions?|bn)?",
    re.IGNORECASE,
)


def convert_inr(amount: float, from_unit: str, to_unit: str) -> float:
    """Convert an INR amount deterministically between standard Indian/international units."""
    src = from_unit.strip().lower().rstrip(".")
    dst = to_unit.strip().lower().rstrip(".")
    if src not in _FACTOR_TO_INR:
        raise ValueError(f"Unsupported source unit: {from_unit!r}")
    if dst not in _FACTOR_TO_INR:
        raise ValueError(f"Unsupported target unit: {to_unit!r}")
    inr_value = amount * _FACTOR_TO_INR[src]
    return inr_value / _FACTOR_TO_INR[dst]


def million_to_crore(amount_in_millions: float) -> float:
    """Convert INR millions to INR crores (exact: divide by 10)."""
    return amount_in_millions / 10.0


def crore_to_million(amount_in_crores: float) -> float:
    """Convert INR crores to INR millions (exact: multiply by 10)."""
    return amount_in_crores * 10.0


def build_unit_conversion_hints(question: str, context: str) -> str:
    """Detect requested unit conversions and pre-compute exact conversions in Python.

    Returns a short grounding block to inject into the LLM prompt when the user asks
    for amounts in crores/lakhs/millions/billions.
    """
    q_low = question.lower()
    target_unit: str | None = None
    if re.search(r"\b(crores?|cr)\b", q_low):
        target_unit = "crore"
    elif re.search(r"\b(lakhs?|lacs?)\b", q_low):
        target_unit = "lakh"
    elif re.search(r"\b(billions?|bn)\b", q_low):
        target_unit = "billion"

    if target_unit is None:
        return ""

    seen: set[str] = set()
    lines: list[str] = []
    for match in _AMOUNT_RE.finditer(context):
        raw_num, raw_unit = match.group(1), match.group(2)
        if not raw_unit:
            continue
        unit_norm = raw_unit.lower().rstrip(".")
        if unit_norm not in _FACTOR_TO_INR or unit_norm.startswith(target_unit[:2]):
            continue
        try:
            value = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if value == 0:
            continue
        converted = convert_inr(value, unit_norm, target_unit)
        key = f"{value}:{unit_norm}:{target_unit}"
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- ₹{raw_num} {raw_unit} = ₹{converted:,.2f} {target_unit}")
        if len(lines) >= 12:
            break

    if not lines:
        return "Reminder: 1 crore = 10 million; 1 lakh = 0.1 million; 1 billion = 100 crore."
    return (
        "Pre-computed exact INR unit conversions (use these instead of mental math; "
        "1 crore = 10 million):\n" + "\n".join(lines)
    )

"""Unit tests for deterministic Indian financial unit conversions."""

from __future__ import annotations

import unittest

from finrag.units import build_unit_conversion_hints, convert_inr, crore_to_million, million_to_crore


class TestUnits(unittest.TestCase):
    def test_million_to_crore_exact(self) -> None:
        self.assertAlmostEqual(million_to_crore(30000.0), 3000.0)
        self.assertAlmostEqual(million_to_crore(4659.85), 465.985)
        self.assertAlmostEqual(million_to_crore(0.0), 0.0)

    def test_crore_to_million_exact(self) -> None:
        self.assertAlmostEqual(crore_to_million(3000.0), 30000.0)
        self.assertAlmostEqual(crore_to_million(600.0), 6000.0)

    def test_convert_inr_units(self) -> None:
        self.assertAlmostEqual(convert_inr(10.0, "million", "crore"), 1.0)
        self.assertAlmostEqual(convert_inr(1.0, "crore", "lakh"), 100.0)
        self.assertAlmostEqual(convert_inr(1.0, "billion", "crore"), 100.0)

    def test_invalid_unit_raises(self) -> None:
        with self.assertRaises(ValueError):
            convert_inr(10.0, "usd", "crore")

    def test_build_unit_conversion_hints(self) -> None:
        ctx = "Fresh issue aggregating up to ₹ 30,000.00 million and Pre-IPO up to ₹ 6,000.00 million."
        hint = build_unit_conversion_hints("What is the issue size in crores?", ctx)
        self.assertIn("3,000.00 crore", hint)
        self.assertIn("600.00 crore", hint)
        self.assertIn("1 crore = 10 million", hint)

    def test_no_hint_when_no_conversion_requested(self) -> None:
        self.assertEqual(build_unit_conversion_hints("Who is the promoter?", "₹ 30,000.00 million"), "")


if __name__ == "__main__":
    unittest.main()

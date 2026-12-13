"""Exercise the real planning and checking paths without downloading the contest data."""

import json
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import demo

# isort: split
# Importing the demo exposes the submission's original flat module layout.
from contracts import EvidenceError
from financial_checks import audit
from independent import check


def bookings(plan):
    return {b["ad_variant_id"]: b["allocation_usd"] for b in plan["allocations_json"]}


class CafeDecisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        demo.setup(root)
        cls.ledger = demo.Ledger(root)
        cls.addClassCleanup(cls.ledger.db.close)

    def test_correction_changes_the_plan_only_after_publication(self):
        before, after = [demo.decide(self.ledger, demo.request(day, "125")) for day in demo.DATES]
        self.assertEqual(bookings(before), {"ad_02": 65, "ad_03": 35})
        self.assertEqual(bookings(after), {"ad_01": 80, "ad_03": 20})
        for plan in (before, after):
            self.assertEqual(plan["unallocated_budget_usd"], 25)
        self.assertNotIn("review_4", {x["source_id"] for x in before["evidence_refs_json"]})
        self.assertIn("review_4", {x["source_id"] for x in after["evidence_refs_json"]})
        self.assertEqual(before["verification"]["best_value"], 23.25)
        self.assertEqual(after["verification"]["best_value"], 36)

    def test_whole_dollars_and_cent_boundaries(self):
        # The first buy is bounded by an ad limit on the 10th and a scope limit on the 11th.
        budgets = [str(n) for n in range(126)]
        budgets += ["0.01", "64.99", "65.01", "79.99", "80.01", "99.99", "100.01", "124.99"]
        for day, winner, cap in [("2026-06-10", "ad_02", 65), ("2026-06-11", "ad_01", 80)]:
            for raw in budgets:
                with self.subTest(day=day, budget=raw):
                    budget = Decimal(raw)
                    plan = demo.decide(self.ledger, demo.request(day, raw))
                    actual = {k: Decimal(str(v)) for k, v in bookings(plan).items()}
                    first = min(budget, cap)
                    second = min(budget, 100) - first
                    expected = {winner: first, "ad_03": second}
                    self.assertEqual(actual, {k: v for k, v in expected.items() if v})
                    self.assertEqual(
                        Decimal(str(plan["unallocated_budget_usd"])), max(0, budget - 100)
                    )
                    self.assertEqual(plan["verification"]["optimum_gap"], 0)

    def test_rejects_invalid_budgets(self):
        for raw in ("-1", "125.01", "0.001", "NaN", "Infinity", "oops"):
            with self.subTest(budget=raw), self.assertRaises(EvidenceError):
                demo.decide(self.ledger, demo.request(demo.DATES[0], raw))

    def test_shared_cap_catches_balanced_overspend(self):
        req = demo.request(demo.DATES[0], "125")
        plan = demo.decide(self.ledger, req)
        plan["allocations_json"][1]["allocation_usd"] += 1
        plan["unallocated_budget_usd"] -= 1
        self.assertIn(
            "Combined ad cap exceeded", audit(req, plan, plan["trace"], self.ledger.fetch(req))
        )

    def test_feasible_but_lower_yield_fails_independent_review(self):
        req = demo.request(demo.DATES[0], "125")
        plan = demo.decide(self.ledger, req)
        first, second = plan["allocations_json"]
        first["allocation_usd"] -= 5
        second["allocation_usd"] += 5
        result = check(req, plan, plan["trace"], self.ledger.fetch(req))
        self.assertAlmostEqual(result["optimum_gap"], 0.25)
        self.assertTrue(any("Suboptimal" in p for p in result["problems"]))

    def test_cli_works_outside_the_checkout(self):
        with TemporaryDirectory() as tmp:
            cmd = [
                sys.executable,
                "-I",
                str(demo.ROOT / "demo.py"),
                "--budget",
                "70.25",
                "--json",
            ]
            plan = json.loads(subprocess.check_output(cmd, cwd=tmp))
            self.assertEqual(bookings(plan), {"ad_02": 65, "ad_03": 5.25})
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()

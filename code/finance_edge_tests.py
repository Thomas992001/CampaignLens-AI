"""Offline contract perturbations. All changes are to fresh in-memory rows."""

import unittest
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from experiments import feasibility
from financial_checks import audit
from independent import check
from planner import Planner
from records import read_csv


class FinanceEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).resolve().parents[1] / "dataset"
        cls.planner = Planner(data)
        cls.requests = {
            req["case_id"]: req
            for name in ("marketing_requests.csv", "sample_marketing_requests.csv")
            for req in read_csv(data / name)
        }

    def inputs(self, case, *, replace=None, shift=0):
        req = self.requests[f"case_{case}"].copy()
        if replace:
            self.assertIn(replace[0], req["question"])
            req["question"] = req["question"].replace(*replace)
        req["as_of"] = (date.fromisoformat(req["as_of"]) + timedelta(days=shift)).isoformat()
        return req, self.planner.ledger.fetch(req)

    def verified(self, req, rows, priced=False):
        plan = self.planner.plan(req, rows=rows)
        trace = plan.pop("trace")
        if priced:
            terms = feasibility(req, rows, plan)
            plan["comparisons_json"] = [dict(status="proposed", **terms)]
        self.assertEqual(audit(req, plan, trace, rows), [])
        self.assertEqual(check(req, plan, trace, rows)["problems"], [])
        if priced:
            plan["comparisons_json"].clear()
            self.assertIn(
                "Missing or ambiguous priced test", check(req, plan, trace, rows)["problems"]
            )
            return terms
        return plan

    def test_fixed_forecasts(self):
        for cap, left in [("12.0%", 20), ("12.25%", 20), ("14.99%", 20), ("15%", 0)]:
            plan = self.verified(*self.inputs(442, replace=("12%", cap)))
            self.assertEqual(plan["unallocated_budget_usd"], left)
        req, rows = self.inputs(293)
        next(r for r in rows if r["ad_id"] == "ad_13")["secondary_reports"][-1]["numerator"] = 6
        plan = self.verified(req, rows)
        self.assertEqual(
            sum(x.get("projected_outcomes", 0) for x in plan["decision_metrics_json"]), 20
        )

    def test_handoff(self):
        req, rows = self.inputs(642)
        control = next(r for r in rows if r["ad_id"] == "ad_107")
        control["secondary_reports"][-1].update(
            numerator=None, denominator=100, settles_on="2026-10-26"
        )
        control["outcome_reports"][-1]["count"] = 29
        plan = self.verified(req, rows)
        self.assertEqual(plan["allocations_json"][0]["ad_variant_id"], "ad_191")
        plan = self.verified(*self.inputs(643, replace=("records 1", "records 3")))
        self.assertNotIn("tolerate -", plan["rationale"])
        self.assertIn("already exceed", plan["rationale"])

    def test_unpublished_and_signed_offers(self):
        for case, shift in [(82, -8), (54, -2)]:
            plan = self.verified(*self.inputs(case, shift=shift))
            self.assertFalse(plan["allocations_json"])
        lower = self.verified(*self.inputs(54, replace=("No partial", "no partial")))
        self.assertEqual(lower, self.verified(*self.inputs(54)))

    def test_mixed_case_amendments(self):
        # Change only the latest clause. An old lower-case offer must never win by default.
        term = "shared cap published"
        checked = 0
        for req in self.requests.values():
            before, sep, after = req["question"].rpartition(term)
            if not sep or term not in before:
                continue
            rows = self.planner.ledger.fetch(req)
            control = self.verified(req, rows)
            for amendment in ("Shared cap published", "SHARED   CAP Published"):
                with self.subTest(case=req["case_id"], clause=amendment):
                    amended = {**req, "question": before + amendment + after}
                    self.assertEqual(
                        self.verified(amended, rows)["allocations_json"],
                        control["allocations_json"],
                    )
            checked += 1
        self.assertGreater(checked, 0)

    def test_positive_settlement(self):
        req, rows = self.inputs(109)
        next(
            report
            for r in rows
            for report in r["outcome_reports"]
            if report["report_id"] == "outcome-report_1762"
        )["count"] = 1
        self.assertNotIn("pending", self.verified(req, rows)["rationale"])

    def test_cents(self):
        req, rows = self.inputs(138)
        note = next(r["test_quote"] for r in rows if r["test_quote"])
        note["reason"] = note["reason"].replace("$23 ", "$23.01 ")
        self.assertEqual(self.verified(req, rows, True)["budget_margin_usd"], -0.02)
        for fee, fits in [("$8", True), ("$8.01", False)]:
            terms = self.verified(*self.inputs(121, replace=("$6", fee)), priced=True)
            self.assertIs(terms["feasible"], fits)
        for case in [91, 113, 121, 636, 637]:
            req, rows = self.inputs(case)
            req["budget_usd"] = str(Decimal(req["budget_usd"]) + Decimal("0.01"))
            self.assertGreater(self.verified(req, rows, True)["media_per_arm_usd"], 0)
        iso = self.inputs(50, replace=("January 31", "2026-01-31"))
        self.assertEqual(self.verified(*iso, priced=True)["result_deadline"], "2026-01-31")

    def test_stale_quotes(self):
        for case in [50, 88, 138, 426, 433, 459]:
            terms = self.verified(*self.inputs(case, shift=1), priced=True)
            self.assertFalse(terms["feasible"])
            self.assertEqual(
                terms["quote_status"],
                "expired" if case in (433, 459) else "reconfirmation_required",
            )


if __name__ == "__main__":
    unittest.main()

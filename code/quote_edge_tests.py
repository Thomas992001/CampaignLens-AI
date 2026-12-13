"""Offline request variants. Work only with copies of dated source records."""

import unittest
from datetime import date, timedelta
from pathlib import Path

from contracts import EvidenceError, validate_evidence, validate_plan, validate_request
from evidence import Ledger
from experiments import feasibility, month_date
from independent import check
from planner import Planner
from records import read_requests


class QuoteBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).resolve().parents[1] / "dataset"
        cls.requests = {r["case_id"]: r for r in read_requests(data, False)}
        cls.ledger = Ledger(data)
        cls.planner = Planner(cls.ledger)

    def inputs(self, case, days=0):
        req = self.requests[f"case_{case}"].copy()
        req["as_of"] = (date.fromisoformat(req["as_of"]) + timedelta(days=days)).isoformat()
        return req, self.ledger.fetch(req)

    def quote(self, case, *, days=0, change=None, budget=None):
        req, rows = self.inputs(case, days)
        if budget is not None:
            req["budget_usd"] = budget
        if change:
            old, new = change
            quoted = next((r["test_quote"] for r in rows if r["test_quote"]), None)
            source, field = (quoted, "reason") if quoted else (req, "question")
            self.assertIn(old, source[field])
            source[field] = source[field].replace(old, new, 1)
        limits = validate_request(req, self.ledger)
        validate_evidence(req, rows, self.ledger)
        plan = self.planner.plan(req, rows=rows)
        reserve = plan["unallocated_budget_usd"]
        price = feasibility(req, rows, plan)
        self.assertTrue(price)
        self.assertEqual(price["available_for_test_usd"], reserve)
        self.assertEqual(plan["unallocated_budget_usd"], reserve)
        self.assertIn(price["action"], plan["rationale"])
        plan["comparisons_json"] = [dict(status="proposed", **price)]
        validate_plan(req, rows, plan, limits)
        self.assertEqual(check(req, plan, plan["trace"], rows)["problems"], [])
        cited = {ref["source_id"] for ref in plan["evidence_refs_json"]}
        for row in rows:
            if row["test_quote"]:
                self.assertIn(row["test_quote"]["limit_id"], cited)
                self.assertIn(row["limit"]["limit_id"], cited)
        return price

    def test_cents_on_both_arms_and_setup(self):
        self.assertTrue(self.quote(138)["feasible"])
        offer = self.quote(138, change=("$23 per arm", "$23.01 per arm"))
        self.assertEqual(offer["estimated_cost_usd"], 46.02)
        self.assertEqual(offer["budget_margin_usd"], -0.02)
        self.assertFalse(offer["feasible"])
        for fee, total, passes in [
            ("7.99", 61.99, True),
            ("8.00", 62, True),
            ("8.01", 62.01, False),
        ]:
            with self.subTest(fee=fee):
                offer = self.quote(121, change=("$6 setup", f"${fee} setup"))
                self.assertEqual(offer["estimated_cost_usd"], total)
                self.assertIs(offer["fits_budget"], passes)
                self.assertIs(offer["feasible"], passes)
        self.assertEqual(self.quote(113, change=("$24", "$24.50"))["estimated_cost_usd"], 49)

    def test_odd_cent_balance(self):
        for case, budget, ceiling in [
            (91, "174.01", 13.5),
            (113, "174.01", 32.5),
            (121, "184.01", 28),
        ]:
            with self.subTest(case=case):
                self.assertEqual(self.quote(case, budget=budget)["affordable_per_arm_usd"], ceiling)

    def test_reporting_delay_and_deadline_equality(self):
        self.assertEqual(self.quote(50)["result_date"], "2026-01-31")
        self.assertTrue(self.quote(50)["fits_deadline"])
        for delay in ("three", "3"):
            offer = self.quote(50, change=("Allow two days", f"Allow {delay} days"))
            self.assertEqual(offer["result_date"], "2026-02-01")
            self.assertFalse(offer["fits_deadline"])
            self.assertFalse(offer["feasible"])
        self.assertEqual(month_date("December 31, 2026 or January 1", 2025), date(2026, 12, 31))
        self.assertEqual(month_date("2027-01-02", 2026), date(2027, 1, 2))

    def test_unreadable_price_or_delay_is_not_free_or_two_days(self):
        for old, new in [("$22", "$22.001"), ("$22", "TBD"), ("Allow two", "Allow several")]:
            with self.subTest(change=new), self.assertRaises(EvidenceError):
                self.quote(50, change=(old, new))

    def test_signed_slots(self):
        self.assertEqual(self.quote(433)["selected_slot"], "Accelerated")
        self.assertIsNone(self.quote(459)["selected_slot"])
        revised = self.quote(433, change=("$22 total", "$30.01 total"))
        self.assertIsNone(revised["selected_slot"])
        self.assertFalse(revised["options"][1]["fits_budget"])
        empty = self.quote(433, change=("17 approved", "0 approved"))
        self.assertFalse(empty["options"][1]["fits_inventory"])

    def test_placement_revision_is_not_new_experiment_authority(self):
        for case in (50, 88, 138, 426, 433, 459):
            with self.subTest(case=case):
                original = self.quote(case)
                current = self.quote(case, days=1)
                self.assertEqual(current["estimated_cost_usd"], original["estimated_cost_usd"])
                self.assertEqual(current["result_date"], original["result_date"])
                status = "expired" if case in (433, 459) else "reconfirmation_required"
                for offer in [current, *current.get("options", [])]:
                    self.assertEqual(offer["quote_status"], status)
                    self.assertFalse(offer["feasible"])
                self.assertIsNone(current.get("selected_slot"))
                self.assertIn(
                    "has passed" if status == "expired" else "Reconfirm", current["action"]
                )
        self.assertEqual(self.quote(50, days=1)["available_for_test_usd"], 56)

    def test_audit_rejects_omitted_or_released_old_quote(self):
        req, rows = self.inputs(50, days=1)
        plan = self.planner.plan(req, rows=rows)
        price = feasibility(req, rows, plan)
        plan["comparisons_json"] = []
        self.assertTrue(check(req, plan, plan["trace"], rows)["problems"])
        plan["comparisons_json"] = [dict(status="proposed", **price)]
        plan["comparisons_json"][0]["feasible"] = True
        self.assertTrue(check(req, plan, plan["trace"], rows)["problems"])

    def test_incomplete_and_unmatched_windows(self):
        for case, report, field, value in [
            (37, "secondary-report_1383", "window_days", 3),
            (37, "secondary-report_1383", "reported_on", "2026-09-05"),
            (41, "secondary-report_634", "window_days", 7),
        ]:
            with self.subTest(case=case, field=field):
                req, rows = self.inputs(case)
                validate_evidence(req, rows, self.ledger)
                item = next(
                    s for d in rows for s in d["secondary_reports"] if s["report_id"] == report
                )
                item[field] = value
                with self.assertRaisesRegex(EvidenceError, "window"):
                    validate_evidence(req, rows, self.ledger)

    def test_same_day_pending_never_implies_settled(self):
        for case, table, report in [
            (87, "outcome_reports", "outcome-report_1738"),
            (189, "secondary_reports", "secondary-report_2517"),
        ]:
            with self.subTest(case=case):
                req, rows = self.inputs(case)
                entry = next(v for d in rows for v in d[table] if v["report_id"] == report)
                entry["settles_on"] = entry["reported_on"]
                validate_evidence(req, rows, self.ledger)
                plan = self.planner.plan(req, rows=rows)
                item = next(
                    m
                    for m in plan["decision_metrics_json"]
                    if entry["delivery_id"] in m["delivery_ids"]
                )
                field = "primary" if table == "outcome_reports" else "secondary"
                self.assertEqual(item[field]["status"], "pending")
                self.assertNotIn(
                    item["ad_variant_id"], [a["ad_variant_id"] for a in plan["allocations_json"]]
                )
                entry["settles_on"] = "2000-01-01"
                with self.assertRaisesRegex(EvidenceError, "settlement date"):
                    validate_evidence(req, rows, self.ledger)


if __name__ == "__main__":
    unittest.main()

"""Run the real budget planner on a small, self-contained SQLite example."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

from contracts import validate_evidence, validate_plan, validate_request
from evidence import TABLES, Ledger
from financial_checks import audit
from independent import check
from planner import Planner

ROOT = Path(__file__).resolve().parent
DATES = ("2026-06-10", "2026-06-11")
BRIEF = """# Juniper Coffee (campaign_1)
- **Total budget** USD 125
- **Testing allowance** USD 0
- **Qualifying outcome** Count each fulfilled coffee order once.
"""


def setup(root: Path) -> None:
    """Materialize the same database boundaries that the ledger reads in production."""
    briefs = root / "campaign_briefs"
    briefs.mkdir()
    (briefs / "juniper.md").write_text(BRIEF, encoding="utf-8")
    with closing(sqlite3.connect(":memory:")) as db:
        for table in TABLES:
            db.execute("ATTACH DATABASE ? AS ?", (str(root / f"{table}.sqlite"), table))
        db.executescript((ROOT / "examples" / "cafe.sql").read_text(encoding="utf-8"))


def request(day: str, budget: str) -> dict[str, str]:
    return {
        "case_id": "case_1",
        "campaign_id": "campaign_1",
        "question": (
            "Which ads should we fund for fulfilled coffee orders? "
            "The shared cap covers ad_01, ad_02 and ad_03 together. "
            "The shared cap published and effective on 2026-06-05 is $100."
        ),
        "as_of": day,
        "decision_deadline": "2026-06-12",
        "budget_usd": budget,
        "objective": "cost_per_outcome",
        "success_event": "fulfilled_order",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
        "secondary_metric": "refund_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": "10",
    }


def decide(ledger: Ledger, req: dict[str, str]) -> dict:
    limits = validate_request(req, ledger)
    rows = ledger.fetch(req)
    validate_evidence(req, rows, ledger)
    plan = Planner(ledger).plan(req, rows=rows)
    plan["comparisons_json"] = []
    validate_plan(req, rows, plan, limits)
    verification = check(req, plan, plan["trace"], rows)
    problems = audit(req, plan, plan["trace"], rows) + verification["problems"]
    if problems:
        raise ValueError("Financial review failed: " + " | ".join(problems))
    plan["verification"] = verification
    return plan


def summary(plan: dict) -> str:
    bids = {p["ad_variant_id"]: p["allocation_usd"] for p in plan["allocations_json"]}
    lines = [
        f"{plan['trace']['cutoff']}   |   Refund limit 10%   |   Shared cap ${plan['trace']['shared_cap_usd']}",
        "Ad          Cost/order    Refunds    Allocation",
    ]
    for item in plan["decision_metrics_json"]:
        ad = item["ad_variant_id"]
        cost = item["primary"]["value"]
        refunds = item["secondary"]["value"]
        price = f"${cost:.2f}"
        amount = f"${bids.get(ad, 0):.2f}"
        lines.append(f"{ad:<10}{price:>12}{refunds:>10.0f}%{amount:>14}")
    lines.append(f"Unspent: ${plan['unallocated_budget_usd']:.2f}   |   Financial checks passed")
    lines.append(plan["verification"]["summary"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", choices=DATES, default=DATES[0], help="decision cutoff")
    parser.add_argument("--budget", default="125", help="available USD, from 0 to 125")
    parser.add_argument("--json", action="store_true", help="include metrics, evidence and trace")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        setup(root)
        ledger = Ledger(root)
        with closing(ledger.db):
            try:
                plan = decide(ledger, request(args.as_of, args.budget))
            except ValueError as exc:
                parser.error(str(exc))
    print(json.dumps(plan, indent=2) if args.json else summary(plan))


if __name__ == "__main__":
    main()

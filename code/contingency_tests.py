"""Disable each funded placement and compare fresh decisions with the audit frontier."""

from collections import Counter
from fractions import Fraction
from math import isclose
from pathlib import Path

from contracts import require
from evidence import Ledger
from independent import check
from planner import Decision, Planner
from records import parse_plan, submitted_run


def without(planner, req, trace, excluded):
    """Re-run the production allocator from a clean ledger, including all caps."""
    decision = Decision(planner, req, trace["media_review"])
    for option in decision.options:
        decision.screen(option)
        if (option.sid, option.ad) == excluded:
            option.obstacles.append("withdrawn for sensitivity test")
    decision.allocate()
    gain = Fraction(0)
    for item in decision.bookings:
        require((item.sid, item.ad) != excluded, "withdrawn placement still funded")
        if decision.strategy in {"bundle", "block", "reservation"}:
            field = (
                "projected_net_value_usd" if decision.goal == "net_value" else "projected_outcomes"
            )
            gain += Fraction(str(item.metric[field]))
        else:
            value = item.count
            if decision.goal == "net_value":
                value = Fraction(item.count * item.unit - item.spend, 100)
            gain += Fraction(item.booked, item.spend) * value
    return float(gain)


def exercise(root):
    dataset = root / "dataset"
    ledger, planner = Ledger(dataset), Planner(dataset)
    checks = Counter()
    for record in submitted_run(root):
        req, trace = record.request, record.trace
        plan = parse_plan(record.raw)
        result = check(req, plan, trace, ledger.fetch(req))
        require(not result["problems"], f"invalid baseline {req['case_id']}")
        booked = {(b["scope"]["scope_id"], b["ad_variant_id"]) for b in plan["allocations_json"]}
        require(
            sorted(booked) == [s["without"] for s in result["fallbacks"]],
            "incomplete withdrawal coverage",
        )
        for alternative in result["fallbacks"]:
            pair = alternative["without"]
            replacement = alternative["replacement"]
            require(all((s, a) != pair for s, a, _ in replacement), "ineligible fallback")
            require(
                isclose(
                    sum(v for _, _, v in replacement) + alternative["balance"],
                    float(req["budget_usd"]),
                    rel_tol=0,
                    abs_tol=1e-8,
                ),
                "fallback does not balance",
            )
            value = without(planner, req, trace, pair)
            require(
                isclose(value, alternative["value"], rel_tol=0, abs_tol=1e-8),
                f"fallback disagreement {req['case_id']} {pair}",
            )
            require(
                alternative["loss"] >= 0
                and isclose(
                    value + alternative["loss"],
                    result["best_value"],
                    rel_tol=0,
                    abs_tol=2e-8,
                ),
                "incorrect modeled loss",
            )
            checks["withdrawn"] += 1
            checks["reallocated" if replacement else "hold all"] += 1
            if alternative["loss"] == 0:
                checks["ties"] += 1
    print("Independently replayed placement withdrawals", dict(checks))


if __name__ == "__main__":
    exercise(Path(__file__).resolve().parents[1])

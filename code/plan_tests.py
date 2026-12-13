"""Offline regression and negative controls. Run separately from generation.

python code/plan_tests.py --dataset dataset
"""

import argparse
import copy
import itertools
import json
import random
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

from evidence import Ledger
from financial_checks import audit
from independent import _vertices, check
from planner import Planner
from records import load_run, parse_plan, read_csv


def index(items):
    return {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in items}


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def compare(expected, actual, path):
    """Every field in the worked example must agree. Additional diagnostics are allowed."""
    if isinstance(expected, dict):
        for k, v in expected.items():
            require(k in actual, f"Missing {path}.{k}")
            compare(v, actual[k], f"{path}.{k}")
    else:
        require(
            expected == actual and isinstance(expected, bool) == isinstance(actual, bool),
            f"{path} expected {expected!r}, got {actual!r}",
        )


def run(folder):
    planner, ledger = Planner(folder), Ledger(folder)
    examples = {row["case_id"]: row for row in read_csv(folder / "sample_output.csv")}
    samples = read_csv(folder / "sample_marketing_requests.csv")
    require({r["case_id"] for r in samples} == set(examples), "Sample coverage differs")
    for req in samples:
        plan = planner.plan(req)
        trace = plan.pop("trace")
        case = req["case_id"]
        expected = examples[case]
        for name in ("allocations_json", "decision_metrics_json"):
            reference = index(json.loads(expected[name]))
            result = index(plan[name])
            require(result.keys() == reference.keys(), f"{case} {name} coverage")
            compare(reference, result, f"{case}.{name}")
        compare(
            float(expected["unallocated_budget_usd"]),
            plan["unallocated_budget_usd"],
            case,
        )
        rows = ledger.fetch(req)
        problems = audit(req, plan, trace, rows) + check(req, plan, trace, rows)["problems"]
        require(not problems, f"{case} {problems}")
    print(f"{len(samples)} sample plans match on placements, budget and published metric fields.")

    scored = read_csv(folder / "marketing_requests.csv")
    tests = []

    def negative(contains, expected):
        def register(mutate):
            tests.append((contains, expected, mutate))
            return mutate

        return register

    @negative("caps the", "reconcile")
    def budget(plan, metrics):
        plan["unallocated_budget_usd"] += 1

    @negative("at least", "missing or contaminated delivery")
    def source_swap(plan, metrics):
        metrics[0]["delivery_ids"] = ["unlinked_delivery"]

    @negative("full-budget alternatives", "projected count")
    def projection(plan, metrics):
        metrics[0]["projected_outcomes"] += 1

    @negative("No partial blocks", "signed price")
    def partial_block(plan, metrics):
        plan["allocations_json"][0]["allocation_usd"] -= 1
        plan["unallocated_budget_usd"] += 1

    @negative("signed seven-day reconciliation", "qualifying outcomes")
    def operational_count(plan, metrics):
        metrics[0]["qualifying_outcomes"] += 1

    @negative("worst-case rate", "worst_case_pct")
    def optimistic_bound(plan, metrics):
        next(m["secondary"] for m in metrics if m["secondary"]["status"] == "pending")[
            "worst_case_pct"
        ] = 0

    @negative("bundle overlaps", "Combined projected_uninstalls")
    def missing_losses(plan, metrics):
        next(m["forecast"] for m in metrics if "forecast" in m)["combined"][
            "projected_uninstalls"
        ] = 0

    @negative("mature evidence", "meets_limit")
    def guardrail(plan, metrics):
        secondary = metrics[0]["secondary"]
        secondary["meets_limit"] = not secondary["meets_limit"]

    for phrase, expected, mutate in tests:
        request = next(r for r in scored if phrase in r["question"])
        rows = ledger.fetch(request)
        clean = planner.plan(request)
        trace = clean.pop("trace")
        require(
            not audit(request, clean, trace, rows),
            f"Baseline failed for {mutate.__name__}",
        )
        changed = copy.deepcopy(clean)
        mutate(changed, changed["decision_metrics_json"])
        problems = audit(request, changed, trace, rows)
        require(
            any(expected in issue for issue in problems),
            f"{mutate.__name__} missed: {problems}",
        )
        alternate = check(request, changed, trace, rows)["problems"]
        require(alternate, f"Independent reviewer missed {mutate.__name__}")
    print(f"{len(tests)} negative controls detected for the intended reason.")


def check_integer_lattices():
    """Use tiny random integer programs to test the exact LP implementation."""
    rng = random.Random(202612)
    for _ in range(250):
        keys = tuple(range(rng.randint(1, 4)))
        bounds = {}
        for k in keys:
            bounds[tuple(-int(j == k) for j in keys)] = 0
            bounds[tuple(int(j == k) for j in keys)] = rng.randint(2, 6)
        bounds[(1,) * len(keys)] = rng.randint(2, 9)
        for group in (0, 1):
            bounds[tuple(int(j % 2 == group) for j in keys)] = rng.randint(1, 6)
        weights = tuple(Fraction(rng.randint(-4, 12), rng.randint(1, 9)) for _ in keys)
        best = 0
        for point in itertools.product(range(7), repeat=len(keys)):
            if all(
                sum(i * j for i, j in zip(row, point, strict=True)) <= b
                for row, b in bounds.items()
            ):
                best = max(best, sum(i * j for i, j in zip(weights, point, strict=True)))
        vertices = _vertices(keys, bounds)
        value = max(sum(weights[k] * v for k, v in x.items()) for x in vertices)
        require(value == best, f"LP and integer lattice disagree on {bounds}")
    print("250 random exact LP optima matched exhaustive integer search.")


def challenge(req, p, t, rows, counts):
    """Mutate only copies, including correlated errors in both output and trace."""

    def reject(name, expected, plan=p, trace=t, data=rows):
        problems = check(req, plan, trace, data)["problems"]
        require(
            any(expected in issue for issue in problems),
            f"{req['case_id']} missed {name} ({problems})",
        )
        counts[name] += 1

    if p["allocations_json"]:
        edited, saved = copy.deepcopy(p), copy.deepcopy(t)
        first = edited["allocations_json"][0]
        first["allocation_usd"] -= 1
        edited["unallocated_budget_usd"] += 1
        saved.update(
            decision=edited["allocations_json"],
            balance=edited["unallocated_budget_usd"],
        )
        for candidate in saved["candidates"]:
            if (first["scope"]["scope_id"], first["ad_variant_id"]) == (
                candidate["scope"],
                candidate["ad"],
            ):
                candidate["allocation_usd"] -= 1
        expected = "Suboptimal" if saved["strategy"] == "linear" else "outside signed alternatives"
        reject("correlated_underbooking", expected, edited, saved)

    for field, replacement in (
        ("estimated_cost_usd", -1),
        ("result_date", "2001-01-01"),
    ):
        edited = copy.deepcopy(p)
        for scenario in edited["comparisons_json"]:
            if field in scenario:
                scenario[field] = replacement
                reject(field, field, edited)
                break

    edited, saved = copy.deepcopy(p), copy.deepcopy(t)
    for metric in edited["decision_metrics_json"]:
        if metric["secondary"]["status"] != "pending":
            continue
        metric["secondary"].update(value=0, status="confirmed", numerator=0)
        for candidate in saved["candidates"]:
            if (candidate["scope"], candidate["ad"]) == (
                metric["scope"]["scope_id"],
                metric["ad_variant_id"],
            ):
                candidate["secondary"] = metric["secondary"]
        reject("pending_to_zero", "status", edited, saved)
        break

    tomorrow = (date.fromisoformat(req["as_of"]) + timedelta(days=1)).isoformat()
    for table, field in (
        ("outcome_reports", "reported_on"),
        ("ad_limits", "effective_on"),
    ):
        data = copy.deepcopy(rows)
        for row in data:
            if row[table]:
                row[table][0][field] = tomorrow
                reject("late_" + field, "premature", data=data)
                break


def verify_saved(folder, output, trace_path, stress):
    ledger = Ledger(folder)
    batch = load_run(folder, output, trace_path)
    counts, methods = Counter(), Counter()
    points = 0
    for record in batch:
        req, case, trace = record.request, record.case_id, record.trace
        plan = parse_plan(record.raw)
        rows = ledger.fetch(req)
        verdict = check(req, plan, trace, rows)
        require(not verdict["problems"], f"{case} {verdict['problems']}")
        methods[verdict["method"]] += 1
        points += verdict["tested_points"]
        if stress:
            challenge(req, plan, trace, rows, counts)
    print(
        f"{len(batch)} saved decisions optimal at {points} feasible vertices or discrete choices."
    )
    print(dict(methods))
    if stress:
        print(f"{sum(counts.values())} copied-plan corruptions rejected.", dict(counts))
        check_integer_lattices()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--audit-trace", type=Path)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if bool(args.audit_output) != bool(args.audit_trace) or (args.stress and not args.audit_output):
        parser.error("For a saved audit supply both --audit-output and --audit-trace.")
    run(args.dataset)
    if args.audit_output:
        verify_saved(args.dataset, args.audit_output, args.audit_trace, args.stress)

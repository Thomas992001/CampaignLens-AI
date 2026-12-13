"""Read-only checks of an existing release. Only --replay needs the model weights."""

import argparse
import csv
import json
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import evaluate, review_record
from evidence import Ledger
from records import load_run, submitted_run
from reports import fallback_note

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
REPORTS = CODE / "evaluation"


def compare_reports():
    """Regenerate both reports in a temporary directory from the saved trace."""
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        shutil.copyfile(REPORTS / "traces.jsonl", scratch / "traces.jsonl")
        evaluate(ROOT / "dataset", ROOT / "output.csv", scratch)
        for name in ("evaluation.md", "usage_report.md"):
            if (scratch / name).read_bytes() != (REPORTS / name).read_bytes():
                raise ValueError(f"Published report does not match the verified run: {name}")


def replay():
    """Run the public API afresh. A matching replay proves reproducibility, not semantic truth."""
    from main import run

    with TemporaryDirectory() as directory:
        root = Path(directory)
        output, reports = root / "output.csv", root / "evaluation"
        run(ROOT / "dataset", output, reports)
        original = submitted_run(ROOT)
        fresh = load_run(ROOT / "dataset", output, reports / "traces.jsonl")
        for saved, rebuilt in zip(original, fresh, strict=True):
            for kind in ("raw", "trace"):
                a, b = getattr(saved, kind), getattr(rebuilt, kind)
                if a != b:
                    fields = sorted(
                        k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]
                    )
                    raise ValueError(f"{saved.case_id} {kind} differs from replay: {fields}")
        if output.read_bytes() != (ROOT / "output.csv").read_bytes():
            raise ValueError("CSV encoding or formatting differs from replay")
        for name in ("traces.jsonl", "evaluation.md", "usage_report.md"):
            if (reports / name).read_bytes() != (REPORTS / name).read_bytes():
                raise ValueError(f"Replay differs in {name}")
        print(
            f"Reproduced {len(fresh)} decisions. CSV, traces and both reports are byte-identical."
        )


def full_review():
    compare_reports()
    suites = (
        ("runtime_tests.py",),
        (
            "plan_tests.py",
            "--audit-output",
            "output.csv",
            "--audit-trace",
            "code/evaluation/traces.jsonl",
            "--stress",
        ),
        ("review_tests.py",),
        ("robustness_tests.py",),
        ("contingency_tests.py",),
        ("integrity_tests.py",),
        ("pixel_tests.py",),
        ("text_edge_tests.py",),
        ("statement_tests.py",),
        ("explanation_tests.py",),
        ("challenge_tests.py",),
        ("coordinated_tests.py",),
        ("placement_edge_tests.py",),
        ("finance_edge_tests.py",),
        ("quote_edge_tests.py",),
    )
    for script, *args in suites:
        print(f"\nRunning {script}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(CODE / script), *args],
            cwd=ROOT,
            check=True,
        )
    print("\nBoth reports matched. All offline checks passed.")


def fast_review(case_id=None):
    """Read-only proof from saved records. The standard library is sufficient."""
    data = ROOT / "dataset"
    batch = submitted_run(ROOT)
    selected = [r for r in batch if case_id is None or r.case_id == case_id]
    if not selected:
        raise ValueError(f"Unknown case {case_id}")
    ledger = Ledger(data)
    results = [review_record(r, ledger) for r in selected]
    totals = Counter(r.verdict for r in results)
    report = {
        "scope": "CSV, traces, source ledger, comparisons and allocation. Media pixels and regression suites skipped.",
        "case_count": len(results),
        "verdicts": dict(totals),
        "feasible_points": sum(r.optimization.get("tested_points", 0) for r in results),
        "withdrawals": sum(len(r.optimization.get("fallbacks", [])) for r in results),
        "issues": {r.record.case_id: r.issues for r in results if r.issues},
    }
    if case_id:
        result = results[0]
        report["case"] = {
            "request": result.record.request,
            "plan": result.plan,
            "verified_record_digest": "changed after generation" not in result.issues,
            "optimization": result.optimization,
            "trace": result.record.trace,
        }
    return report


def display(report):
    print(report["scope"])
    print(
        f"{report['case_count']} reviewed | {report['verdicts']} | "
        f"{report['feasible_points']} feasible points | {report['withdrawals']} withdrawals"
    )
    for cid, issues in report["issues"].items():
        print(cid, *issues, sep=" | ")
    if "case" not in report:
        return
    case = report["case"]
    request, plan, trace = case["request"], case["plan"], case["trace"]
    print(
        f"\n{request['case_id']} | {request['campaign_id']} | cutoff {request['as_of']} | budget USD {request['budget_usd']}"
    )
    print(request["question"])
    print("\nDecision\n" + plan["rationale"])
    print("\nLedger")
    for row in trace["candidates"]:
        status = ", ".join(row["blockers"]) or "eligible"
        print(f"  {row['ad']} / {row['scope']} | USD {row['allocation_usd']:g} booked | {status}")
        print("   ", ", ".join(row["deliveries"] + row["outcomes"] + row["reviews"]))
    proof = case["optimization"]
    print(f"\nIndependent check\n{proof['method']} | {proof['summary']}")
    print(fallback_note(proof, trace).strip())
    for test in plan["comparisons_json"]:
        if test["status"] == "analyzed":
            print("\nHistorical comparison\n" + test["finding"])
        else:
            print("\nProposed experiment\n" + test["treatment"])
            print(test["decision_rule"])
            if test.get("action"):
                print(test["action"])
    print("\nUse --json for the complete plan, source notes and trace.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--quick",
        action="store_true",
        help="standard-library checks on all saved cases, skipping pixel decoding and regression suites",
    )
    mode.add_argument(
        "--replay",
        action="store_true",
        help="rerun inference in a temporary directory and compare all published bytes",
    )
    mode.add_argument("--case", metavar="ID", help="inspect one case, e.g. 37 or case_37")
    parser.add_argument(
        "--json",
        action="store_true",
        help="machine-readable output for --quick or --case",
    )
    args = parser.parse_args()
    if args.case is None and not args.quick:
        if args.json:
            parser.error("--json requires --quick or --case")
        if args.replay:
            replay()
        else:
            full_review()
        return
    case = args.case
    if case is not None and not case.strip():
        parser.error("--case requires a non-empty ID")
    if case and case.isdecimal():
        case = "case_" + case
    try:
        report = fast_review(case)
    except (ValueError, OSError, csv.Error, sqlite3.Error) as error:
        if args.json:
            print(json.dumps({"error": str(error)}))
        else:
            print(f"Verification error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    if args.json:
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        display(report)
    if report["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

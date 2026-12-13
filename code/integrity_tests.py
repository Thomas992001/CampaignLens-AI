"""Test content, even when a broken generator writes a matching record digest."""

import re
from collections import Counter
from copy import deepcopy
from itertools import chain
from pathlib import Path

from evaluate import review_record
from evidence import Ledger
from records import Record, decode, digest, packed, submitted_run

ROOT = Path(__file__).resolve().parents[1]


def altered_policy(plan, trace):
    """Change a public instruction while leaving the allocation and ledger intact."""
    text = plan["rationale"]
    sign = "at or below" if "at or below" in text else "at or above"
    opposite = "at or above" if sign == "at or below" else "at or below"
    yield (
        "rationale",
        text.replace(sign, opposite, 1),
        "incorrect written secondary constraint",
    )
    wrong = re.sub(r"(at or (?:above|below) )[\d.]+%", r"\g<1>999%", text, count=1)
    yield "rationale", wrong, "incorrect written percentage"
    for test in plan["comparisons_json"]:
        if "action" in test:
            swap = "Defer." if test["feasible"] else "Launch immediately."
            yield (
                "rationale",
                text.replace(test["action"], swap),
                "written launch instruction contradicts quote",
            )
        if "copy language" in test["varied"]:
            changed = deepcopy(plan["creative_recommendations_json"])
            for edit in changed:
                if edit["element"] == "copy language":
                    edit["reason"] = (
                        "Does an earlier serviceability check prevent failed deliveries?"
                    )
            yield (
                "creative_recommendations_json",
                packed(changed),
                "language hypothesis does not isolate copy language",
            )

    if peer := trace.get("peer"):
        ad = peer["ad"]
        notes = deepcopy(plan["evidence_refs_json"])
        source = next(item for item in notes if item["source_id"] == ad)
        quote = source["detail"].split("“", 1)[1].rsplit("”", 1)[0]
        fictitious = "A free full-year offer with no conditions."
        source["detail"] = source["detail"].replace(quote, fictitious)
        yield "evidence_refs_json", packed(notes), "peer citation differs from catalog"
        changed = deepcopy(plan["creative_recommendations_json"])
        for edit in changed:
            for key in ("reference", "reason"):
                edit[key] = edit[key].replace(quote, fictitious)
        yield (
            "creative_recommendations_json",
            packed(changed),
            "peer quotation differs from catalog",
        )


def altered_cells(plan):
    """Yield one changed cell at a time. All mutations stay in memory."""
    yield "rationale", "", "empty rationale"

    text = plan["rationale"]
    if plan["allocations_json"]:
        yield (
            "rationale",
            text.replace("Book $", "Book $9", 1),
            "booking amount or ad differs",
        )
        elsewhere = re.sub(r" via [^.]+\.", " via unsupported channel.", text, count=1)
        yield "rationale", elsewhere, "booking placement differs"
    if plan["unallocated_budget_usd"]:
        yield (
            "rationale",
            text.replace("Leave $", "Leave $9", 1),
            "wrong unallocated amount",
        )
    if "Observed $" in text and "per qualifying outcome" in text:
        yield (
            "rationale",
            text.replace("Observed $", "Observed $9", 1),
            "wrong unit cost",
        )

    evidence = deepcopy(plan["evidence_refs_json"])
    for item in evidence:
        if "Qualifying" in item["detail"] and re.search(r" = \d+", item["detail"]):
            item["detail"] = re.sub(
                r" = (\d+)", lambda m: f" = {int(m[1]) + 1}", item["detail"], count=1
            )
            yield "evidence_refs_json", packed(evidence), "incorrect outcome citation"
            break

    tests = plan["comparisons_json"]
    for i, test in enumerate(tests):
        if test["status"] == "analyzed":
            for cell, reason in altered_history(tests, i):
                yield "comparisons_json", cell, reason
        else:
            copy = deepcopy(tests)
            copy[i]["assignment"] = "Enroll the same participants in both arms."
            yield "comparisons_json", packed(copy), "overlapping or unstable assignment"
            yield (
                "comparisons_json",
                packed(tests[:i] + tests[i + 1 :]),
                "missing or duplicate planned experiment",
            )

    edits = deepcopy(plan["creative_recommendations_json"])
    for edit in edits:
        if edit["element"] == "placement requirement":
            edit["proposed_change"] = "Run the rejected artwork unmodified."
            yield (
                "creative_recommendations_json",
                packed(edits),
                "placement instruction",
            )
            break


def altered_history(tests, i):
    test = tests[i]
    yield packed([*tests, test]), "duplicate completed comparison"
    if not any("CTA" in text for text in test["varied"]):
        copy = deepcopy(tests)
        copy[i]["varied"] = ["CTA Learn More to Shop Now"]
        yield packed(copy), "incorrect CTA attribution"
    copy = deepcopy(tests)
    for arm in copy[i]["arm_deliveries"].values():
        if blocks := arm.get("blocks"):
            blocks[0]["spend_usd"] += 1
            yield packed(copy), "comparison block differs from ledger"
            break


def require_rejection(record, ledger, reason):
    try:
        issues = review_record(record, ledger).issues
    except ValueError as error:
        issues = [str(error)]
    expected = (reason,)
    if reason == "placement instruction":
        expected = (
            "missing preservation instruction",
            "rejected artwork recommended for release",
        )
    if not any(msg in issue for msg in expected for issue in issues):
        raise AssertionError(f"{record.case_id}: expected {reason}, got {issues}")


def trace_controls(record, ledger, pending):
    for name in sorted(pending):
        trace = deepcopy(record.trace)
        if name == "unknown encoder":
            trace["model_calls"]["unreported"] = 1
        elif name == "missing peer frame coordinates":
            if not trace.get("peer", {}).get("samples"):
                continue
            trace["peer"]["samples"].clear()
        else:
            sources = trace["media_review"].get("supporting_frames")
            if not sources:
                continue
            sources.pop(next(iter(sources)))
        require_rejection(Record(record.request, record.raw, trace), ledger, name)
        pending.remove(name)


def main():
    for text in ('{"amount":1,"amount":2}', "NaN", "Infinity", "1e999"):
        try:
            decode(text, "invalid fixture")
        except ValueError:
            continue
        raise AssertionError(f"accepted ambiguous or non-finite JSON: {text}")

    data = ROOT / "dataset"
    ledger = Ledger(data)
    records = submitted_run(ROOT)
    pending = {
        "unknown encoder",
        "missing peer frame coordinates",
        "frame coordinates disagree",
    }
    counts = Counter()
    for record in records:
        baseline = review_record(record, ledger)
        if baseline.issues:
            raise AssertionError(f"{record.case_id}: invalid baseline {baseline.issues}")
        trace_controls(record, ledger, pending)
        for field, replacement, reason in chain(
            altered_cells(baseline.plan), altered_policy(baseline.plan, record.trace)
        ):
            raw = {**record.raw, field: replacement}
            trace = {**record.trace, "record_sha256": digest(raw)}
            if trace["record_sha256"] == record.trace["record_sha256"]:
                raise AssertionError(f"{record.case_id}: mutation had no effect")
            require_rejection(Record(record.request, raw, trace), ledger, reason)
            counts[reason] += 1
    if pending or len(counts) != 18:
        raise AssertionError(f"missing test coverage: {pending}, {counts}")
    print(f"{counts.total()} content errors rejected with fresh digests. {dict(counts)}")
    print("Four malformed JSON inputs and three trace changes rejected.")


if __name__ == "__main__":
    main()

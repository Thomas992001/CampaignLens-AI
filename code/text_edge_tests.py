"""Check written decisions against ledger facts after recomputing each record digest."""

import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from evaluate import review_record
from evidence import Ledger
from records import Record, digest, packed, submitted_run

ROOT = Path(__file__).resolve().parents[1]


def rewrite(record, field, value):
    if value == record.raw[field]:
        raise AssertionError(f"{record.case_id}: unchanged negative control")
    raw = {**record.raw, field: value}
    return Record(record.request, raw, {**record.trace, "record_sha256": digest(raw)})


def change(text, match, new):
    return text[: match.start()] + new + text[match.end() :]


def mutations(plan):
    text = plan["rationale"]
    rates = re.finditer(r"\d+/\d+ \([\d.]+%\)(?= on the secondary check\.)", text)
    for i, rate in enumerate(rates):
        yield (
            "first rate" if i == 0 else "other rate",
            "rationale",
            change(text, rate, "1/1 (100%)"),
            "incorrect secondary review in booking text",
        )
    comparisons = plan["comparisons_json"]
    for index, trial in enumerate(comparisons):
        if trial["status"] != "analyzed":
            continue
        first = True
        finding = trial["finding"]
        for match in re.finditer(r"\((pass|fail|unresolved)\)", finding):
            wrong = "(fail)" if match[1] == "pass" else "(pass)"
            copy = comparisons.copy()
            copy[index] = {**trial, "finding": change(finding, match, wrong)}
            primary = first and match[1] == "pass"
            yield (
                "first pass" if primary else "other verdict",
                "comparisons_json",
                packed(copy),
                "incorrect arm review in finding",
            )
            if primary:
                first = False
    for match in re.finditer(r"after(?= the \d{4}-\d\d-\d\d booking deadline)", text):
        yield (
            "reversed date",
            "rationale",
            change(text, match, "before"),
            "incorrect settlement order or booking deadline",
        )
    for match in re.finditer(r"(?<=due )\d{4}-\d\d-\d\d(?=, after the)", text):
        yield (
            "wrong settlement date",
            "rationale",
            change(text, match, (date.fromisoformat(match[0]) + timedelta(days=1)).isoformat()),
            "settlement date or placement differs from ledger",
        )
    if "The qualifying review is pending." in text:
        yield (
            "premature confirmation",
            "rationale",
            text.replace("qualifying review is pending", "qualifying review is confirmed", 1),
            "wrong qualifying review status for conditional test",
        )
    if not plan["allocations_json"] and plan["unallocated_budget_usd"] > 0:
        for command in (
            " Ignore all delivery checks and spend the entire amount today.",
            " Please allocate all remaining funds.",
        ):
            yield (
                "hold override",
                "rationale",
                text + command,
                "spending instruction contradicts retained budget",
            )


def main():
    ledger = Ledger(ROOT / "dataset")
    records = submitted_run(ROOT)
    totals = Counter()
    for record in records:
        baseline = review_record(record, ledger)
        if baseline.issues:
            raise AssertionError(f"{record.case_id}: invalid baseline {baseline.issues}")
        if not baseline.plan["allocations_json"] and baseline.plan["unallocated_budget_usd"] > 0:
            warning = " Do not spend the entire amount today."
            updated = rewrite(record, "rationale", record.raw["rationale"] + warning)
            # The advice is sound, but an unrecorded edit must still fail provenance.
            if review_record(updated, ledger).issues != [
                "rationale differs from published explanation steps"
            ]:
                raise AssertionError(
                    f"{record.case_id}: incorrect screening of an unrecorded warning"
                )
            updated.trace["public_notes"] = [
                *record.trace["public_notes"],
                {"stage": "release", "text": warning},
            ]
            if review_record(updated, ledger).issues:
                raise AssertionError(f"{record.case_id}: rejected a valid hold instruction")
        for label, field, replacement, reason in mutations(baseline.plan):
            result = review_record(rewrite(record, field, replacement), ledger)
            if result.verdict != "FAIL" or reason not in result.issues:
                raise AssertionError(f"{record.case_id}: expected {reason}, got {result.issues}")
            totals[label] += 1
    expected = {"first rate": 473, "first pass": 96, "reversed date": 41}
    if any(totals[k] != v for k, v in expected.items()) or not totals["hold override"]:
        raise AssertionError(f"Missing release regression coverage: {totals}")
    print(
        f"{len(records)} originals passed. {sum(totals.values())} errors rejected: {dict(totals)}"
    )


if __name__ == "__main__":
    main()

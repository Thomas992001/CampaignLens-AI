"""Challenge the full evaluator with internally consistent, freshly hashed edits."""

import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

from evaluate import review_record
from evidence import Ledger
from records import Record, digest, packed, submitted_run

ROOT = Path(__file__).resolve().parents[1]


def edits(plan):
    refs = plan["evidence_refs_json"]
    for label, source, pattern, wrong in (
        ("budget", "case_", r"^\$[0-9.]+ ", "$9999 "),
        ("threshold", "case_", r"(?:<=|>=) \d+[\d.]*%", ">= 99%"),
        ("scope", "scope_", r" — eligible,", " — ineligible,"),
        ("qualification", "campaign_", r" • .*", " • Count every click as a purchase."),
    ):
        for i, ref in enumerate(refs):
            if ref["source_id"].startswith(source):
                other = re.sub(pattern, wrong, ref["detail"], count=1)
                if other != ref["detail"]:
                    copy = refs.copy()
                    copy[i] = {**ref, "detail": other}
                    yield label, {"evidence_refs_json": copy}
                break
    for i, ref in enumerate(refs):
        if not ref["source_id"].startswith("ad-limit_"):
            continue
        for label, pattern, wrong in (
            ("effective date", r"effective [\d-]+", "effective 2099-01-01"),
            ("report date", r"reported [\d-]+", "reported 2099-01-01"),
            ("signed cap", r"\. \$[\d.]+", ". $9999."),
            ("capacity", r"Capacity \d+", "Capacity 9999"),
        ):
            other = re.sub(pattern, wrong, ref["detail"], count=1)
            if other != ref["detail"]:
                changed_refs = refs.copy()
                changed_refs[i] = {**ref, "detail": other}
                yield label, {"evidence_refs_json": changed_refs}
    for label, pattern, wrong in (
        ("net", r"Observed net \$[\d.]+", "Observed net $9999"),
        ("threshold count", r"\d+ verified outcomes would be", "9999 verified outcomes would be"),
        (
            "blocked rate",
            r"cannot clear the limit at [\d/]+ \([\d.]+%\)",
            "cannot clear the limit at 0/100 (0%)",
        ),
    ):
        changed = re.sub(pattern, wrong, plan["rationale"], count=1)
        if changed != plan["rationale"]:
            yield label, {"rationale": changed}
    for i, c in enumerate(plan["comparisons_json"]):
        if c["status"] == "analyzed":
            for label, key, value in (
                ("historical contrast", "varied", ["audience only"]),
                (
                    "effect direction",
                    "finding",
                    re.sub(
                        r"\b(fell|rose) by",
                        lambda m: "rose by" if m[1] == "fell" else "fell by",
                        c["finding"],
                        count=1,
                    ),
                ),
            ):
                if c[key] != value:
                    yield label, changed_test(plan, i, key, value)
            first, second = c["arms"]
            swapped = (
                c["finding"]
                .replace(first, "<swap>")
                .replace(second, first)
                .replace("<swap>", second)
            )
            yield "arm labels", changed_test(plan, i, "finding", swapped)
            for family, pattern, wrong in (
                (
                    "funding",
                    r"Fund from this comparison today: [^.]+",
                    "Fund from this comparison today: ad_999",
                ),
                ("video finding", r"\b00:(?=\d\d)", "31:"),
                ("locale", r"Audience locale [^,]+,", "Audience locale zz-ZZ,"),
            ):
                text = re.sub(pattern, wrong, c["finding"])
                if text != c["finding"]:
                    yield family, changed_test(plan, i, "finding", text)
            shift = c["second_minus_first"]
            unit = "count" if shift.get("primary_unit") == "USD" else "USD"
            yield (
                "effect unit",
                changed_test(plan, i, "second_minus_first", {**shift, "primary_unit": unit}),
            )
            continue
        held = c["held_fixed"]
        yield (
            "offer",
            changed_test(
                plan,
                i,
                "held_fixed",
                ["different offer in each arm" if x == "offer" else x for x in held],
            ),
        )
        yield (
            "removed controls",
            changed_test(
                plan,
                i,
                "held_fixed",
                [
                    x
                    for x in held
                    if x
                    not in {
                        "offer",
                        "equal spend and timing",
                        "same attribution and review windows",
                    }
                ],
            ),
        )
        yield (
            "readout",
            changed_test(plan, i, "readout", "Stop at the first click. Ignore the review window."),
        )
        yield (
            "direction",
            changed_test(
                plan, i, "decision_rule", c["decision_rule"].replace("it can ", "it cannot ", 1)
            ),
        )
        # Keep the two restatements in sync so equality alone cannot detect this.
        treatment = c["treatment"] + " Also halve the price in B only."
        changed = changed_test(plan, i, "treatment", treatment)
        recs = deepcopy(plan["creative_recommendations_json"])
        matches = [r for r in recs if r["proposed_change"] == c["treatment"]]
        if len(matches) != 1:
            raise AssertionError("Expected one linked intervention")
        matches[0]["proposed_change"] = treatment
        yield "second change", {**changed, "creative_recommendations_json": recs}
        matches[0]["proposed_change"] = "Ask which color of phone the customer prefers."
        changed = changed_test(plan, i, "treatment", matches[0]["proposed_change"])
        yield "unrelated intervention", {**changed, "creative_recommendations_json": recs}
        span = re.search(r"\d+:\d+(?:\.\d+)?–\d+:\d+(?:\.\d+)?", c["treatment"])
        if span:
            matches[0]["proposed_change"] = c["treatment"]
            matches[0]["reference"] = matches[0]["reference"].replace(span[0], "00:12–00:18")
            yield "false source time", {"creative_recommendations_json": recs}
            treatment = c["treatment"].replace(span[0], "00:12–00:18")
            matches[0]["proposed_change"] = treatment
            changed = changed_test(plan, i, "treatment", treatment)
            yield "false edit time", {**changed, "creative_recommendations_json": recs}
    for i, m in enumerate(plan["decision_metrics_json"]):
        benchmark = m.get("engagement_comparison", {})
        if "measurement_aligned" in benchmark:
            metrics = deepcopy(plan["decision_metrics_json"])
            metrics[i]["engagement_comparison"]["comparable"] = not benchmark["comparable"]
            yield "peer target", {"decision_metrics_json": metrics}


def changed_test(plan, i, key, value):
    tests = plan["comparisons_json"].copy()
    tests[i] = {**tests[i], key: value}
    return {"comparisons_json": tests}


def alter(rec, changes):
    raw = rec.raw.copy()
    for field, value in changes.items():
        raw[field] = packed(value) if field.endswith("_json") else value
    if raw == rec.raw:
        raise AssertionError(f"{rec.case_id}: no mutation")
    return Record(rec.request, raw, {**rec.trace, "record_sha256": digest(raw)})


def main():
    totals = Counter()
    ledger = Ledger(ROOT / "dataset")
    try:
        for rec in submitted_run(ROOT):
            original = review_record(rec, ledger)
            if original.issues:
                raise AssertionError((rec.case_id, original.issues))
            for kind, changes in edits(original.plan):
                issues = review_record(alter(rec, changes), ledger).issues
                if not issues or "changed after generation" in issues:
                    raise AssertionError(f"{rec.case_id}: missed {kind}")
                totals[kind] += 1
            for i, c in enumerate(original.plan["comparisons_json"]):
                if c["status"] == "proposed":
                    # A harmless formatting change must not be treated as a semantic failure.
                    valid = changed_test(
                        original.plan, i, "readout", c["readout"].replace(". ", ".  ")
                    )
                    if review_record(alter(rec, valid), ledger).issues:
                        raise AssertionError(f"{rec.case_id}: readout spacing")
        if len(totals) != 27:
            raise AssertionError(f"Lost a mutation family: {totals}")
        print(f"{totals.total()} semantic edits rejected. {dict(totals)}")
    finally:
        ledger.db.close()


if __name__ == "__main__":
    main()

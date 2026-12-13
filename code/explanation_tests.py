"""Rehash counterfactual records to test claims independently of file integrity."""

import re
from collections import Counter
from copy import deepcopy

from evaluate import review_record
from evidence import Ledger
from records import Record, submitted_run
from statement_tests import ROOT, alter, changed_test


def corrupt_reasons(record, plan):
    """Change one assertion at a time. Source metrics and booking controls stay fixed."""
    key = "creative_recommendations_json"
    for i, edit in enumerate(plan[key]):
        reason = edit.get("reason", "")
        intro, marker, body = reason.partition("Historical reference for ")
        if marker:
            wrong = [
                ("primary", re.sub(r"[-\d.]+ (USD|count) and ", r"999 \1 and ", body)),
                ("secondary", re.sub(r"\d+(?:\.\d+)?%\.", "99%.", body)),
                ("region", body.replace(" in ", " in another region of ", 1)),
                ("unit", re.sub(r"\b(?:USD|count) and ", "clicks and ", body)),
                ("duplicate", body + " " + marker + body),
            ]
            changes = [(label, intro + marker + text) for label, text in wrong]
            changes.append(("omitted", intro.strip()))
            if "Both arms show the same footage" in reason:
                changes.append(
                    ("wrong intervention", "Does changing the footage help? " + marker + body)
                )
        elif reason.startswith("Settled zero"):
            changes = [("zero", "Twenty outcomes are still pending.")]
        else:
            continue
        for label, bad in changes:
            copy = plan[key].copy()
            copy[i] = {**edit, "reason": bad}
            yield label, alter(record, {key: copy})


def corrupt_claims(record, plan):
    for label, old, new in (
        ("signed credits", "Credits are already included.", "Credits have been excluded."),
        ("settled count", "had zero confirmed", "had ten confirmed"),
        ("bounds", "% and worst ", "% and worst 1"),
        (
            "attribution",
            "Attribute the observed difference to the tested package only.",
            "Attribute the improvement to the opening line alone.",
        ),
    ):
        if old in plan["rationale"]:
            yield label, alter(record, {"rationale": plan["rationale"].replace(old, new, 1)})
    for i, c in enumerate(plan["comparisons_json"]):
        if c["status"] != "proposed":
            continue
        rule = c["decision_rule"]
        wrong = rule.replace("Keep the current booking if tied", "Use B if tied").replace(
            "leaves the rollout unchanged", "moves the rollout to B"
        )
        yield "inconclusive", alter(record, changed_test(plan, i, "decision_rule", wrong))
        if "again has zero" in rule:
            yield (
                "equal spend",
                alter(
                    record,
                    changed_test(
                        plan, i, "decision_rule", rule.replace("at equal spend", "at unequal spend")
                    ),
                ),
            )
        if "audience label" in c["treatment"]:
            # Change all three copies, including the pre-render trace. Mere equality must not pass.
            bad = c["treatment"].replace(
                "” on its own line", ", is API sprawl slowing you down?” on its own line"
            )
            updates = changed_test(plan, i, "treatment", bad)
            edits = deepcopy(plan["creative_recommendations_json"])
            for edit in edits:
                if edit["proposed_change"] == c["treatment"]:
                    edit["proposed_change"] = bad
            changed = alter(record, {**updates, "creative_recommendations_json": edits})
            trace = deepcopy(changed.trace)
            trace["proposal_retrieval"]["selection"]["instruction"] = bad
            yield "audience and question", Record(record.request, changed.raw, trace)


def corrupt_summaries(record, plan):
    """Change one of the repeated numbers and keep the underlying table intact."""
    for label, pattern in (
        ("unit count", r"brought (\d+) ×"),
        ("unit price", r"× \$(\d+(?:\.\d+)?) less"),
        ("media spend", r"less \$(\d+(?:\.\d+)?) in media, or"),
        ("unit net", r"in media, or \$(\d+(?:\.\d+)?) net"),
        (
            "alternative",
            r"(?:Each qualifying outcome cost \$|Net per dollar was \$|It delivered fewer outcomes per dollar \()(\d+(?:\.\d+)?)",
        ),
        ("product", r"ad_\d+ \(([^.]+?)\) brought "),
        ("scope limit", r"shared scope cap of \$(\d+)"),
        ("risk count", r"adverse reclassification to (\d+)/"),
        ("risk denominator", r"adverse reclassification to \d+/(\d+)"),
        ("risk rate", r"adverse reclassification to \d+/\d+ \(([\d.]+)%"),
        ("revocation", r"upper bound above ([\d.]+)%"),
        ("switch threshold", r"evidence caps additional misroutes at (\d+)"),
        ("opening rate", r"Opening ([\d.]+) vs "),
        ("later rate", r"vs [a-z ]+ ([\d.]+) CTA clicks per 100"),
    ):
        text = plan["rationale"]
        if match := re.search(pattern, text):
            yield (
                label,
                alter(record, {"rationale": text[: match.start(1)] + "987" + text[match.end(1) :]}),
            )
    for i, c in enumerate(plan["comparisons_json"]):
        if "Repeat within " in c.get("finding", ""):
            bad_scope = re.sub(
                r"(Repeat within [^.]*?, )\d{2}(?=[+-])", r"\g<1>987", c["finding"], count=1
            )
            yield "replication age", alter(record, changed_test(plan, i, "finding", bad_scope))
        if c["status"] == "proposed":
            bad = [c["arms"][0], "B · reversed CTA to Buy now"]
            yield "variant label", alter(record, changed_test(plan, i, "arms", bad))
            if (
                c["treatment"].startswith("Lead with the ")
                and "seconds of picture" in c["treatment"]
            ):
                bad_cut = re.sub(
                    r"first [\d.]+ seconds of picture",
                    "first 99 seconds of picture",
                    c["treatment"],
                )
                changes = changed_test(plan, i, "treatment", bad_cut)
                edits = deepcopy(plan["creative_recommendations_json"])
                for edit in edits:
                    if edit["proposed_change"] == c["treatment"]:
                        edit["proposed_change"] = bad_cut
                changed = alter(record, {**changes, "creative_recommendations_json": edits})
                trace = deepcopy(changed.trace)
                trace["proposal_retrieval"]["selection"]["instruction"] = bad_cut
                yield "cut duration", Record(record.request, changed.raw, trace)
    field = "creative_recommendations_json"
    for i, edit in enumerate(plan[field]):
        if edit["element"] != "placement requirement":
            continue
        text = edit["proposed_change"]
        changed = re.sub(r"\b00:(?=\d\d)", "31:", text, count=1)
        for label, bad in [
            ("placement time", changed),
            ("remove CTA", text.replace("Retain the “", "Remove the “")),
            ("retained shot", text.replace(edit["reference"], "the opposite artwork")),
        ]:
            if bad != text:
                copy = plan[field].copy()
                copy[i] = {**edit, "proposed_change": bad}
                yield label, alter(record, {field: copy})


def main():
    counts = Counter()
    ledger = Ledger(ROOT / "dataset")
    try:
        for record in submitted_run(ROOT):
            base = review_record(record, ledger)
            if base.issues:
                raise AssertionError((record.case_id, base.issues))
            for probe in (corrupt_reasons, corrupt_claims, corrupt_summaries):
                for label, changed in probe(record, base.plan):
                    verdict = review_record(changed, ledger)
                    # Each probe must still fail on its substance with provenance checks disabled.
                    semantic = set(verdict.issues) - {
                        "rationale differs from published explanation steps"
                    }
                    if (
                        verdict.verdict != "FAIL"
                        or "changed after generation" in verdict.issues
                        or not semantic
                    ):
                        raise AssertionError((record.case_id, label, verdict.issues))
                    counts[label] += 1
    finally:
        ledger.db.close()
    expected = dict.fromkeys(
        ("primary", "secondary", "region", "unit", "duplicate", "omitted"), 146
    )
    expected.update(
        {
            "wrong intervention": 2,
            "zero": 10,
            "signed credits": 6,
            "settled count": 10,
            "bounds": 2,
            "attribution": 24,
            "equal spend": 10,
            "audience and question": 2,
            "unit count": 6,
            "unit price": 6,
            "media spend": 6,
            "unit net": 6,
            "alternative": 258,
            "inconclusive": 156,
            "remove CTA": 18,
            "product": 6,
            "scope limit": 53,
            "risk count": 34,
            "risk denominator": 34,
            "risk rate": 34,
            "revocation": 1,
            "switch threshold": 1,
            "replication age": 30,
            "opening rate": 1,
            "later rate": 1,
            "variant label": 156,
            "placement time": 23,
            "retained shot": 43,
            "cut duration": 1,
        }
    )
    if counts != expected:
        raise AssertionError(counts)
    print(f"Rejected {counts.total()} inconsistent explanations with fresh hashes", dict(counts))


if __name__ == "__main__":
    main()

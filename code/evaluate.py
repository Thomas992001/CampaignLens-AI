"""Evaluate the saved decisions from source data. Text is reconstructed without model inference."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from contracts import require, validate_evidence, validate_plan, validate_request
from evidence import Ledger, aid, key
from financial_checks import audit
from grounding import (
    check_arm_finding,
    check_blocks,
    check_booking_text,
    check_factor,
    check_instructions,
    check_peer_copy,
    check_policy,
    citations,
)
from independent import check as independent_check
from narrative import check_narrative
from obligations import check as obligations
from placement_terms import brand_in
from records import Record, digest, load_run, parse_plan, read_csv
from reports import MODELS, write_reports


def source_inventory(req, plan, trace, rows, ledger, check):
    """Build the allowed and required citation sets from a fresh ledger."""
    ids = {req["case_id"], req["campaign_id"]}
    scopes = set(ledger.scopes[req["case_id"]])
    ids.update(scopes)
    ids.update(r["ad_id"] for r in rows)
    if peer := trace.get("peer"):
        source = ledger.peers.get(peer["ad"])
        check(
            source
            and source["campaign_id"] == req["campaign_id"]
            and brand_in(source["brand"], req["question"]),
            "unlinked peer creative",
        )
        if source:
            ids.add(peer["ad"])
            check_peer_copy(plan, source, check)
            if source["media_path"]:
                check(bool(peer.get("samples")), "missing peer frame coordinates")
    delivered = {r["delivery_id"] for r in rows}
    ids.update(delivered)
    check(
        set(trace["scopes"]) == scopes and set(trace["retrieved"]) == delivered,
        "incomplete retrieval",
    )
    check(
        trace["cutoff"] == req["as_of"]
        and trace["brief"] == req["campaign_id"]
        and trace["brief_digest"]
        == hashlib.sha256(ledger.briefs[req["campaign_id"]].encode()).hexdigest(),
        "brief/cutoff mismatch",
    )
    needed = {req["case_id"], req["campaign_id"]} | scopes
    arms = {}
    for r in rows:
        ids.add(r["scope_id"])
        for k in ("outcome_reports", "secondary_reports"):
            ids.update(v["report_id"] for v in r[k])
        ids.update(v["segment_report_id"] for v in r["segments"])
        if r["limit"]:
            ids.add(r["limit"]["limit_id"])
        if quote := r.get("test_quote"):
            ids.add(quote["limit_id"])
        if r["test"]:
            t = r["test"]
            ids.add(t["comparison_id"])
            arms.setdefault(t["comparison_id"], {}).setdefault(t["arm_id"], []).append(r)
    for c in trace["candidates"]:
        needed.update(c["deliveries"] + c["outcomes"] + c["reviews"])
        if c["limit_id"]:
            needed.add(c["limit_id"])
    cited = {z["source_id"] for z in plan["evidence_refs_json"] if z["detail"].strip()}
    check(not cited - ids, "unknown, stale or future source " + str(sorted(cited - ids)))
    check(not needed - cited, "uncited evidence " + str(sorted(needed - cited)))
    check(
        Counter(trace["sources"]) == Counter(z["source_id"] for z in plan["evidence_refs_json"]),
        "citation log mismatch",
    )
    return cited, arms


def check_media(plan, trace, rows, cited, check):
    gate = trace["media_review"]
    paired = gate.get("pixel_review", {})
    supporting = gate.get("supporting_frames", {})
    check(not paired.keys() & supporting.keys(), "duplicate frame group")
    for ad in sorted(gate["frames"].keys() | paired.keys() | supporting.keys()):
        samples = paired[ad]["frames"] if ad in paired else supporting.get(ad, [])
        check(
            [s["frame"] for s in samples] == gate["frames"].get(ad),
            "frame coordinates disagree with manifest for " + ad,
        )
    check(gate.get("allowed_ads") == trace["allowed_ads"], "media decision not propagated")
    for alloc in plan["allocations_json"]:
        check(
            alloc["ad_variant_id"] in gate.get("allowed_ads", [alloc["ad_variant_id"]]),
            "creative veto ignored",
        )
    for ad, obs in gate["observations"].items():
        check(ad in cited and bool(obs), "missing observation")
        media = next((r["media_path"] for r in rows if r["ad_id"] == ad), "")
        if media:
            check(bool(gate["frames"].get(ad)), "missing frame for " + ad)
        for r in rows:
            if r["ad_id"] == ad and r["test"] and r["segments"] and r["eligible"]:
                from evidence import extent

                check(extent(r) in obs, "missing playback interval")


def check_assignments(req, plan, arms, cited, check):
    comparisons = plan["comparisons_json"]
    completed = [z for z in comparisons if z["status"] == "analyzed"]
    proposals = [z for z in comparisons if z["status"] == "proposed"]
    check(len(completed) + len(proposals) == len(comparisons), "unrecognized comparison")
    check(
        {k for k, v in arms.items() if len(v) == 2} == {z["comparison_id"] for z in completed},
        "completed test coverage",
    )
    check(
        all(
            z["source_id"] in cited and z["reference"] and z["proposed_change"]
            for z in plan["creative_recommendations_json"]
        ),
        "uncited creative change",
    )
    check(
        len(completed) == len({z["comparison_id"] for z in completed}),
        "duplicate completed comparison",
    )
    for z in completed:
        tid = z["comparison_id"]
        check(tid in cited and set(z["arms"]) == set(arms.get(tid, {})), "arm identity")
        check(z["varied"] and z["held_fixed"] and z["finding"], "missing analysis")
        variants = []
        for arm, ds in sorted(arms.get(tid, {}).items()):
            variants.append(ds[0])
            actual = z["arm_deliveries"][arm]
            check_blocks(req, actual, ds, check)
            for field, flag in [("included", 1), ("excluded", 0)]:
                check(
                    set(actual[field]) == {r["delivery_id"] for r in ds if r["eligible"] == flag},
                    "arm pooling mismatch",
                )
            check(arm in z["finding"], "arm not explained")
            for m in plan["decision_metrics_json"]:
                if aid(m) == key(ds[0]):
                    check_arm_finding(arm, m, z["finding"], check)
                    if m["secondary"]["value"] is None:
                        check(
                            m["secondary"]["status"] in z["finding"],
                            "pending results mislabeled",
                        )
        if len(variants) == 2:
            check_factor(z, variants[0], variants[1], check)
        if len({r["cta"] for r in variants}) > 1:
            check(
                "CTA" in str(z["varied"]) and "package" in z["finding"],
                "failed to flag joint CTA change",
            )
    return proposals


def check_proposals(req, plan, trace, proposals, check):
    if trace.get("test_trigger") is not None:
        check(bool(proposals) == trace["test_trigger"], "settled zero rule")
    q = req["question"]
    if re.search(
        "separate test slot|Report both completed|draft creative question|day zero|verification-message test|of media for each arm",
        q,
    ):
        check(len(proposals) == 1, "missing requested test")
    for z in proposals:
        check(
            z["comparison_id"] is None
            and len(z["arms"]) == 2
            and len(z["varied"]) == 1
            and len(z["held_fixed"]) >= 4,
            "invalid test design",
        )
        check(
            req["secondary_metric"].replace("_", " ") in z["decision_rule"]
            and req["success_event"].replace("_", " ") in z["decision_rule"],
            "decision rule",
        )
        if "estimated_cost_usd" in z:
            cash = plan["unallocated_budget_usd"]
            check(
                z["available_for_test_usd"] == cash
                and z["fits_budget"] == (z["estimated_cost_usd"] <= cash),
                "test affordability",
            )
            if "media_per_arm_usd" in z:
                check(
                    Decimal(str(z["estimated_cost_usd"]))
                    == 2 * Decimal(str(z["media_per_arm_usd"])) + Decimal(str(z["setup_fee_usd"])),
                    "test fee",
                )
            for s in z.get("options", [z]):
                if "result_date" in s:
                    end = date.fromisoformat(s["start_date"]) + timedelta(
                        days=math.ceil(s["required_per_arm"] / s["per_arm_per_day"])
                        + s["review_days"]
                    )
                    check(
                        s["result_date"] == end.isoformat()
                        and s["fits_deadline"] == (end.isoformat() <= s["result_deadline"]),
                        "test timing",
                    )
                    check(
                        s["fits_inventory"] == (s["available_per_arm"] >= s["required_per_arm"]),
                        "test enrollment",
                    )


def public_notes_match(rationale, trace):
    """Require complete coverage, independently of the row digest."""
    notes = trace.get("public_notes")
    stages = {"peer", "video", "placement", "release", "draft", "comparison", "quote", "storefront"}
    return (
        isinstance(notes, list)
        and bool(notes)
        and all(
            isinstance(note, dict)
            and isinstance(note.get("text"), str)
            and isinstance(note.get("stage"), str)
            and (note["stage"] in stages if i else note["stage"] == "budget")
            for i, note in enumerate(notes)
        )
        and "".join(note["text"] for note in notes) == rationale
    )


def claims(req, plan, trace, rows, ledger):
    bad = []

    def check(b, msg):
        if not b:
            bad.append(msg)

    cited, arms = source_inventory(req, plan, trace, rows, ledger, check)
    check_media(plan, trace, rows, cited, check)
    citations(req, plan, rows, ledger, check)
    check_booking_text(req, plan, ledger, check)
    if public_notes_match(plan["rationale"], trace):
        check_narrative(req, plan, trace, rows, ledger, check)
    else:
        check(False, "rationale differs from published explanation steps")
    check_policy(req, plan, trace, check)
    check_instructions(plan, trace, check)
    proposals = check_assignments(req, plan, arms, cited, check)
    check(
        len(proposals) == int("proposal_retrieval" in trace),
        "missing or duplicate planned experiment",
    )
    for proposal in proposals:
        qualification = proposal.get("qualifying_outcome", "")
        brief = ledger.briefs[req["campaign_id"]]
        check(
            bool(qualification) and f"**Qualifying outcome** {qualification}" in brief,
            "outcome not grounded in brief",
        )
        if "per builder" in brief.lower():
            check(
                "eligible builder" in proposal["assignment"]
                and "across workspaces" in proposal["assignment"],
                "wrong builder assignment",
            )
    check_proposals(req, plan, trace, proposals, check)
    check(
        plan["allocations_json"] == trace["decision"]
        and plan["unallocated_budget_usd"] == trace["balance"],
        "trace mismatch",
    )
    return bad + obligations(req, plan, trace, rows)


def check_sample(plan, ref, issues):
    """The sample answer file is never opened on the scored path."""
    from plan_tests import compare, index

    expected = Counter(x["status"] for x in json.loads(ref["comparisons_json"]))
    actual = Counter(x["status"] for x in plan["comparisons_json"])
    if actual != expected:
        issues.append("sample experiment type/count")
    if len(json.loads(ref["creative_recommendations_json"])) != len(
        plan["creative_recommendations_json"]
    ):
        issues.append("sample creative coverage")
    for field in ("allocations_json", "decision_metrics_json"):
        a = index(json.loads(ref[field]))
        b = index(plan[field])
        if a.keys() != b.keys():
            issues.append("different sample keys")
        try:
            compare(a, b, field)
        except AssertionError as e:
            issues.append(str(e))
    if float(ref["unallocated_budget_usd"]) != plan["unallocated_budget_usd"]:
        issues.append("sample remainder")


@dataclass
class ReviewResult:
    record: Record
    plan: dict
    optimization: dict
    issues: list[str]

    @property
    def verdict(self) -> str:
        if any(not message.startswith("WARN ") for message in self.issues):
            return "FAIL"
        return "REVIEW" if self.issues else "PASS"


def check_usage(trace):
    """Check accounting invariants without claiming to reconstruct inference."""
    calls, tokens = trace["model_calls"], trace["input_tokens"]
    require(isinstance(calls, dict) and isinstance(tokens, dict), "invalid usage counters")
    require(set(calls) <= MODELS.keys(), "unknown encoder")
    limits = {"language": 256, "vision": 77, "auditor_text": 64}
    require(set(tokens) <= limits.keys() | {"padding"}, "unknown token category")
    require(
        all(type(n) is int and n >= 0 for n in [*calls.values(), *tokens.values()]),
        "invalid counter",
    )
    for model, maximum in limits.items():
        n = calls.get(model, 0)
        require(
            n <= tokens.get(model, 0) <= maximum * n,
            f"{model} token count inconsistent with calls",
        )
    require(
        tokens.get("auditor_text", 0) + tokens.get("padding", 0)
        == 64 * calls.get("auditor_text", 0),
        "SigLIP padding mismatch",
    )
    # Reconcile the aggregate report with individual cache misses. A frame can be
    # read by several towers, but only once per tower in a given execution.
    seen, actual, sizes = set(), Counter(), Counter()
    for name, identity, length in trace["inference_events"]:
        require(name in MODELS and re.fullmatch(r"[0-9a-f]{20}", identity), "invalid model event")
        require((name, identity) not in seen, "duplicate cached inference")
        seen.add((name, identity))
        actual[name] += 1
        require(type(length) is int, "noninteger token count")
        if name in limits:
            require(0 < length <= limits[name], "invalid input size")
            sizes[name] += length
            if name == "auditor_text":
                sizes["padding"] += 64 - length
        else:
            require(length == 0, "visual event counted as text")
    require(actual == Counter(calls) and sizes == Counter(tokens), "inference ledger mismatch")


def review_record(record: Record, ledger: Ledger, *, pixels=None, sample=None) -> ReviewResult:
    """Use a single validation path for batch reports and read-only inspection."""
    req, raw, trace = record.request, record.raw, record.trace
    try:
        plan = parse_plan(raw)
        check_usage(trace)
        issues = [] if digest(raw) == trace["record_sha256"] else ["changed after generation"]
        budget = validate_request(req, ledger)
        rows = ledger.fetch(req)
        validate_evidence(req, rows, ledger)
        if validate_plan(req, rows, plan, budget) != trace.get("contract"):
            issues.append("source or budget contract changed")
        if pixels is not None:
            issues.extend(
                pixels.check(trace["media_review"], rows, trace.get("peer"), ledger.peers)
            )
        issues.extend(audit(req, plan, trace, rows))
        issues.extend(claims(req, plan, trace, rows, ledger))
        proof = independent_check(req, plan, trace, rows)
        issues.extend(proof["problems"])
        if sample is not None:
            check_sample(plan, sample, issues)
        return ReviewResult(record, plan, proof, issues)
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"{record.case_id}: cannot verify record ({exc})") from exc


def evaluate(dataset, dest, report_dir, samples=False):
    from pixel_tests import FrameAudit

    records = load_run(dataset, dest, report_dir / "traces.jsonl", samples)
    ledger = Ledger(dataset)
    pixels = FrameAudit(dataset)
    reference = {}
    if samples:
        reference = {x["case_id"]: x for x in read_csv(dataset / "sample_output.csv")}
    results = []
    for record in records:
        sample = reference[record.case_id] if samples else None
        result = review_record(record, ledger, pixels=pixels, sample=sample)
        if result.issues:
            print(record.case_id, result.issues)
        results.append(result)
    write_reports(report_dir, results, pixels)
    if any(r.verdict == "FAIL" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=Path("dataset"))
    p.add_argument("--output", type=Path, default=Path("output.csv"))
    p.add_argument("--reports", type=Path, default=Path(__file__).parent / "evaluation")
    p.add_argument("--samples", action="store_true")
    a = p.parse_args()
    evaluate(a.dataset, a.output, a.reports, a.samples)

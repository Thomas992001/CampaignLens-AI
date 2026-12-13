"""Render audited facts. This module never selects ads or resolves eligibility."""

from collections import Counter

from evidence import aid

MODELS = {
    "language": "Sentence Transformers / all-MiniLM-L6-v2 (Xenova ONNX)",
    "vision": "OpenAI CLIP ViT-B/32 text (Xenova ONNX)",
    "image": "OpenAI CLIP ViT-B/32 vision (Xenova ONNX)",
    "auditor_text": "Google SigLIP 2 Base Patch16-224 text (onnx-community)",
    "auditor_image": "Google SigLIP 2 Base Patch16-224 vision (onnx-community)",
    "ocr": "PaddleOCR PP-OCRv4 via RapidOCR 1.4.4",
}


def fallback_note(audit_result, trace):
    scenarios = audit_result.get("fallbacks", [])
    if not scenarios:
        blockers = [
            f"{c['ad']} in {c['scope']} ({', '.join(c['blockers'])})"
            for c in trace["candidates"]
            if c["blockers"] and "ineligible scope" not in c["blockers"]
        ]
        return (" Blocked alternatives include " + ", ".join(blockers) + ".") if blockers else ""
    notes = []
    for scenario in scenarios:
        scope, ad = scenario["without"]
        changes = [f"{a} in {s} USD {v:g}" for s, a, v in scenario["replacement"]]
        if scenario["balance"]:
            changes.append(f"hold USD {scenario['balance']:g}")
        notes.append(
            f"Without {ad} in {scope}, "
            + ", ".join(changes)
            + f". Modeled loss {scenario['loss']:.5g} {audit_result['objective_units']}."
        )
    return " " + " ".join(notes)


def usage(traces, path):
    calls = Counter()
    tokens = Counter()
    for v in traces:
        calls.update(v["model_calls"])
        tokens.update(v["input_tokens"])
    n = len(traces)
    text = [
        "# Model usage for the submitted run",
        "",
        f"{n} requests. All inference ran locally on CPU through ONNX Runtime. No paid APIs.",
        "",
        "| Provider and encoder | Calls | Input tokens | Output tokens | Estimated USD |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, label in MODELS.items():
        text.append(f"| {label} | {calls[k]} | {tokens[k]} | 0 | $0 |")
    padding = tokens["padding"]
    total = sum(tokens.values()) - padding
    text += [
        f"| **Overall** | **{sum(calls.values())}** | **{total}** | **0** | **$0** |",
        "",
        f"Total tokens {total}. Mean {total / n:.3f} per request, including input and output. Estimated API cost $0.00 total and $0.00 per request. Electricity and hardware are excluded.",
        "",
        f"Counts include special tokens after truncation. The three tokenizers supplied {total} nonpadding text tokens. The SigLIP 2 text graph also consumed {padding} padding positions to reach 64 per call, for {total + padding} text positions across all models including padding. Embedding vectors, image patches and recognized glyphs are not generated language tokens. Each OCR call is one end-to-end image pipeline invocation. Its internal detection and recognition batches are not counted separately.",
        "",
        (
            "Shared CLIP and SigLIP text embeddings are computed once before image inference. The first record includes this batch setup. "
            if traces[0].get("batch_setup")
            else ""
        )
        + "Cache hits cost no extra calls. See traces.jsonl for increments by request. These figures exclude software development, sample runs, testing and the interview.",
    ]
    path.write_text("\n".join(text) + "\n", encoding="utf8", newline="\n")


def verdict_row(cid, plan, t, audit2, verdict, issues):
    comps = plan["comparisons_json"]
    review = t["media_review"]
    rationale = (
        f"{len(t['retrieved'])} deliveries through {t['cutoff']}, {len(set(t['sources']))} distinct citations. "
        f"{t['strategy']} with {len(plan['decision_metrics_json'])} in-scope pairs. "
    )
    selected = ", ".join(
        f"{a['ad_variant_id']} in {a['scope']['scope_id']} \u0024{a['allocation_usd']:g}"
        for a in plan["allocations_json"]
    )
    reason = (
        " ".join(issues)
        if issues
        else f"{selected or 'No supported rollout'}. \u0024{t['balance']:g} held. Sources, guardrail and reconciliation checks passed."
    )
    geometry = review.get("pixel_review", {})
    if geometry:
        rationale += f"{sum(len(x['frames']) for x in geometry.values())} paired encoder samples checked against source pixels. "
    subjects = [z["varied"][0] for z in comps if z["status"] == "proposed"]
    if subjects:
        rationale += "Test focus " + ", ".join(subjects) + ". "
    if any("paired_edits" in c for c in comps):
        rationale += "Matched proposed arms checked separately from historical delivery. "
    if "trial_source" in review:
        src = review["trial_source"]
        rationale += f"Test reference {src['ad']} " + (
            f"at {src['at_ms']} ms. " if src["at_ms"] is not None else f"card {src['card']}. "
        )
    if "location_review" in review:
        rationale += f"Confirm the storefront address for {review['location_review']['city']} before release. "
    if t["strategy"] != "bundle":
        for m in plan["decision_metrics_json"]:
            if not any(aid(m) == aid(a) for a in plan["allocations_json"]):
                continue
            s = m["secondary"]
            observed = (
                f"{s['numerator']}/{s['denominator']}"
                if s["status"] == "confirmed"
                else f"worst case {s['worst_case_pct']:g}%"
                if "worst_case_pct" in s
                else "unresolved"
            )
            rationale += f"{m['ad_variant_id']} in {m['scope']['scope_id']} observed {m['qualifying_outcomes']} on USD {m['spend_usd']:.2f}, {s['name']} {observed} against {s['operator']} {s['limit']:g}%. "
    for c in comps:
        if c["status"] == "analyzed":
            delta = c["second_minus_first"]
            effect = delta["primary_change"]
            rationale += f"{c['comparison_id']} ({', '.join(c['varied'])}). "
            rationale += (
                "Primary difference pending. "
                if effect is None
                else f"Arm 2 minus arm 1 {effect:+g} {delta['primary_unit']}. "
            )
        elif "feasible" in c:
            rationale += f"Experiment USD {c['estimated_cost_usd']:g}, " + (
                "feasible. " if c["feasible"] else "deferred. "
            )
    for m in plan["decision_metrics_json"]:
        if m.get("settles_on"):
            rationale += f"{m['ad_variant_id']} pending until {m['settles_on']}. "
    if review.get("allowed_ads") is not None:
        rationale += "Cleared creative " + (", ".join(review["allowed_ads"]) or "none") + ". "
    proof = audit2["method"] + " / " + audit2["summary"]
    note = fallback_note(audit2, t) if not issues else ""
    body = (rationale + reason + " " + proof + note).replace("|", r"\|").replace("\n", " ")
    return f"| {cid} | {verdict} | {body} |"


def write_reports(report_dir, results, pixel_checker):
    findings = [
        verdict_row(
            r.record.case_id,
            r.plan,
            r.record.trace,
            r.optimization,
            r.verdict,
            r.issues,
        )
        for r in results
    ]
    fail = sum(r.verdict == "FAIL" for r in results)
    warn = sum(r.verdict == "REVIEW" for r in results)
    n = len(results)
    counts = Counter(r.optimization["method"] for r in results)
    checked = sum(r.optimization.get("tested_points", 0) for r in results)
    withdrawals = sum(len(r.optimization.get("fallbacks", [])) for r in results)
    comparisons = Counter(c["status"] for r in results for c in r.plan["comparisons_json"])
    pending = sum(
        any(m.get("settles_on") for m in r.plan["decision_metrics_json"]) for r in results
    )
    methods = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
    report = [
        "# Campaign evaluation",
        "",
        f"{n} cases. {n - fail - warn} passed, {warn} flagged for review, {fail} failed.",
        "",
        f"Reviewed {checked:,} feasible points and {withdrawals:,} single-placement withdrawals. Solver coverage by request: {methods}.",
        "",
        f"Reconciled {comparisons['analyzed']} historical comparisons and {comparisons['proposed']} proposed experiments. {pending} requests include a settlement date. All budgets are independent scenarios.",
        "",
        f"Re-decoded {len(pixel_checker.hashes)} distinct frames for {pixel_checker.views} placement, baseline, experiment and peer references. Each check compares a SHA-256 prefix of the decoded pixels with the trace. The caption and OCR rules still apply to text, address and copy-only evidence.",
        "",
        "The evaluator reopens the submitted CSV, verifies its record digests and re-queries the cutoff-limited ledger. Financial checks independently reconstruct settled counts, audit bounds, value, placement caps, indivisible options and spending room. The evidence checks verify source membership, comparison arms, eligibility exclusions, CTA confounding, timing and experiment arithmetic.",
        "",
        "A second solver reconstructs rate estimates and commercial terms from the dated ledger. It compares the proposed point with rational vertices or enumerated signed choices, including withholding funds. Reported divisible objectives assume constant observed yield over the allowed range. The second solver accepts the media clearance list as an input. For visual claims the checks cover the recorded frame selection, time, playback window, citations and applicable crop bounds. The experiment checks include request triggers, named control, scope, CTA, direction and stated limit.",
        "",
        "A pass means the listed programmatic checks succeeded. It is not an independent expert judgment of the creative idea or proof of a hidden score. The media check verifies evidence coverage, intervals and propagation of clearance decisions. It does not independently label every frame. See traces.jsonl for retrieval and model evidence by case.",
        "",
        "### Reading the alternatives",
        "",
        "For each funded ad and scope, the audit removes that pair alone and optimizes the entire remaining budget under the same evidence and approvals. Each replacement is a complete hypothetical plan. Its modeled loss is relative to today's optimum. Losses across scenarios cannot be added. A tie is possible. No replacement is authorized by this analysis.",
        "",
        "For unit-cost campaigns the optimization ranks eligible spend by outcomes per dollar and measures the resulting expected outcome volume. Net campaigns use USD after media and applicable credits. Discrete commitments use their signed terms. Estimates for divisible spend can be fractional. All computations use exact ratios before display rounding.",
        "",
        "| Request | Verdict | Checks and decision |",
        "|---|---|---|",
    ] + findings
    (report_dir / "evaluation.md").write_text(
        "\n".join(report) + "\n", encoding="utf8", newline="\n"
    )
    usage([r.record.trace for r in results], report_dir / "usage_report.md")
    print(report[2])

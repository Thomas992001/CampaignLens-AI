"""Negative controls for source provenance, creative gates and comparisons."""

import copy
from pathlib import Path

from evaluate import claims
from evidence import Ledger
from records import parse_plan, submitted_run


def check_negative_controls(root):
    ledger = Ledger(root / "dataset")
    ran = set()

    def corrupt(label, change, message):
        if label in ran:
            return
        altered = copy.deepcopy(plan)
        change(altered)
        failures = claims(req, altered, t, rows, ledger)
        if not any(message in f for f in failures):
            raise AssertionError((label, failures))
        ran.add(label)

    for record in submitted_run(root):
        req, t = record.request, record.trace
        rows = ledger.fetch(req)
        plan = parse_plan(record.raw)
        if claims(req, plan, t, rows, ledger):
            raise AssertionError("invalid baseline " + req["case_id"])
        for i, item in enumerate(plan["decision_metrics_json"]):
            boundary = item.get("fixed_spend_sensitivity")
            if not boundary:
                continue
            corrupt(
                "tie presented as strict improvement",
                lambda p, i=i, n=boundary["minimum_outcomes_to_beat_yield"]: p[
                    "decision_metrics_json"
                ][i]["fixed_spend_sensitivity"].update(minimum_outcomes_to_beat_yield=n - 1),
                "yield threshold",
            )
            corrupt(
                "missing spend comparison",
                lambda p, i=i: p["decision_metrics_json"][i].pop("fixed_spend_sensitivity"),
                "out-of-scope yield",
            )
            if "minimum_for_eligibility" in boundary:
                corrupt(
                    "use ranking instead of minimum count",
                    lambda p, i=i: p["decision_metrics_json"][i]["fixed_spend_sensitivity"].update(
                        minimum_for_eligibility=0
                    ),
                    "eligibility confused",
                )
        for i, comparison in enumerate(plan["comparisons_json"]):
            if comparison["status"] == "proposed":
                corrupt(
                    "substitute click for qualifying event",
                    lambda p, i=i: p["comparisons_json"][i].update(qualifying_outcome="Click"),
                    "outcome not grounded",
                )
                if "per builder" in comparison["qualifying_outcome"].lower():
                    corrupt(
                        "assign builder twice",
                        lambda p, i=i: p["comparisons_json"][i].update(
                            assignment="Randomize per workspace"
                        ),
                        "wrong builder assignment",
                    )
                if "result verification cue" in req["question"].lower():
                    corrupt(
                        "verification in both captions",
                        lambda p, i=i: p["comparisons_json"][i]["paired_edits"].update(
                            control="Verify its output."
                        ),
                        "verification present in both arms",
                    )
            elif "where could we repeat" in req["question"].lower():
                corrupt(
                    "erase replication boundaries",
                    lambda p, i=i: p["comparisons_json"][i].update(finding="Repeat in any region"),
                    "missing replication cohort",
                )
        for i, entry in enumerate(plan["creative_recommendations_json"]):
            if (
                entry["element"] == "placement requirement"
                and "shipped creative" in req["question"].lower()
            ):
                corrupt(
                    "replace observation with requirement",
                    lambda p, i=i: p["creative_recommendations_json"][i].update(
                        reference="Use the approved artwork"
                    ),
                    "placement reference detached",
                )
        corrupt(
            "orphan citation",
            lambda p: p["evidence_refs_json"].append(
                {"source_id": "unlinked", "detail": "unlinked"}
            ),
            "unknown",
        )
        future = ledger.sql(
            """select report_id from outcome_reports join delivery_report using(delivery_id)
                    join case_scopes using(scope_id) where case_id=? and reported_on>? limit 1""",
            req["case_id"],
            req["as_of"],
        )
        if future:
            corrupt(
                "late report",
                lambda p, future=future: p["evidence_refs_json"].append(
                    {"source_id": future[0]["report_id"], "detail": "late"}
                ),
                "unknown",
            )
        if t["allowed_ads"] and plan["allocations_json"]:
            wrong = next(
                (r for r in rows if r["eligible"] and r["ad_id"] not in t["allowed_ads"]),
                None,
            )
            if wrong:
                corrupt(
                    "unapproved creative",
                    lambda p, wrong=wrong: p["allocations_json"][0].update(
                        ad_variant_id=wrong["ad_id"]
                    ),
                    "veto",
                )
        review = t["media_review"]
        for i, change in enumerate(plan["creative_recommendations_json"]):
            if (
                change["element"] == "placement requirement"
                and "Exclude the conflicting footer" in change["proposed_change"]
            ):
                corrupt(
                    "keep conflicting footer",
                    lambda p, i=i, change=change: p["creative_recommendations_json"][i].update(
                        proposed_change="Keep Footer. " + change["proposed_change"]
                    ),
                    "contradictory crop instruction",
                )
        for ad, view in review["pixel_review"].items():
            if ad in (t["allowed_ads"] or []) and "first second" in review["signoff"].lower():
                late = copy.deepcopy(t)
                samples = late["media_review"]["pixel_review"][ad]
                samples["selected"] = next(
                    j for j, f in enumerate(samples["frames"]) if f["at_ms"] >= 1000
                )
                assert any(
                    "late evidence for opening cue" in s
                    for s in claims(req, plan, late, rows, ledger)
                )
                ran.add("late opening frame")
            if "timestamp substitution" in ran or view["frames"][view["selected"]]["at_ms"] is None:
                continue
            fake = copy.deepcopy(t)
            fake["media_review"]["pixel_review"][ad]["frames"][view["selected"]]["at_ms"] = 99999999
            assert any("timestamp" in s for s in claims(req, plan, fake, rows, ledger))
            ran.add("timestamp substitution")
        for i, c in enumerate(plan["comparisons_json"]):
            if c["status"] == "analyzed":
                if "download destination" in c["varied"]:
                    corrupt(
                        "routing treated as fixed",
                        lambda p, i=i: p["comparisons_json"][i]["held_fixed"].append("destination"),
                        "routing confounded",
                    )
                    corrupt(
                        "edition change hidden",
                        lambda p, i=i: p["comparisons_json"][i].update(varied=["guide cover"]),
                        "routing confounded",
                    )
                    corrupt(
                        "generic follow-up on a different guide",
                        lambda p: next(
                            z for z in p["comparisons_json"] if z["status"] == "proposed"
                        ).update(treatment="Try a different PDF"),
                        "audience cue",
                    )
                corrupt(
                    "omitted comparison",
                    lambda p, i=i, c=c: p["comparisons_json"].pop(i),
                    "coverage",
                )
                corrupt(
                    "unlinked arm",
                    lambda p, i=i, c=c: p["comparisons_json"][i]["arm_deliveries"][c["arms"][0]][
                        "included"
                    ].clear(),
                    "pooling",
                )
                if any("CTA" in v for v in c["varied"]):
                    corrupt(
                        "confounded claim",
                        lambda p, i=i, c=c: p["comparisons_json"][i].update(
                            varied=["opening only"]
                        ),
                        "joint CTA",
                    )
            if c["status"] == "proposed":

                def update_test(i=i, **values):
                    return lambda p: p["comparisons_json"][i].update(**values)

                if "rollout unchanged" in c["decision_rule"]:
                    corrupt(
                        "fund test comparator",
                        update_test(
                            decision_rule=c["decision_rule"].replace(
                                "rollout unchanged", "retain control"
                            )
                        ),
                        "conflated control",
                    )
                if "against the funded version" in c["decision_rule"]:
                    corrupt(
                        "unmatched incumbent",
                        update_test(
                            decision_rule=c["decision_rule"].replace("concurrent", "historical")
                        ),
                        "incumbent not challenged",
                    )
                if "per qualifying company" in req["question"]:
                    corrupt(
                        "assign coworkers separately",
                        update_test(assignment="Randomize each person."),
                        "company split",
                    )
                if "out-of-area clicks" in c["decision_rule"]:
                    corrupt(
                        "ignore unknown PINs",
                        update_test(
                            decision_rule=c["decision_rule"].replace("unknown PINs", "all clicks")
                        ),
                        "unmeasured mismatch",
                    )
                if "unsupported models" in c["decision_rule"]:
                    corrupt(
                        "substitute starts",
                        update_test(
                            decision_rule=c["decision_rule"].replace(
                                "unsupported models", "all clicks"
                            )
                        ),
                        "unmeasured bad starts",
                    )
                if "delivery promise callout" in req["question"]:
                    corrupt(
                        "invent gift deadline",
                        update_test(treatment="Guarantee delivery tomorrow."),
                        "unsupported date promise",
                    )
                if c.get("fits_budget") is False:
                    corrupt(
                        "ignore funding gap",
                        lambda p: p.update(rationale=p["rationale"].replace("another USD", "USD")),
                        "missing funding gap",
                    )
                if c.get("fits_inventory") is False:
                    corrupt(
                        "ignore roster gap",
                        lambda p: p.update(
                            rationale=p["rationale"].replace("more approved", "fewer")
                        ),
                        "unsupported readout",
                    )

                corrupt(
                    "wrong scope",
                    update_test(scope_id="foreign"),
                    "unsupported test scope",
                )
                corrupt(
                    "identical arms",
                    update_test(arms=[c["arms"][0]] * 2),
                    "indistinct arms",
                )
                corrupt(
                    "missing CTA",
                    update_test(
                        held_fixed=[s for s in c["held_fixed"] if not s.startswith("CTA ")]
                    ),
                    "CTA not held",
                )
                corrupt(
                    "unlinked change",
                    update_test(treatment="unrelated edit"),
                    "unlinked treatment",
                )
                corrupt(
                    "reversed threshold",
                    update_test(
                        decision_rule=c["decision_rule"].replace(req["secondary_operator"], "!=")
                    ),
                    "reversed",
                )
                if "trade-in" in req["question"] and "model check" in req["question"]:
                    corrupt(
                        "trade-in mismatch",
                        update_test(treatment="Use the dresser check."),
                        "wrong product",
                    )
                    for device, other in (("iPhone", "Android"), ("Android", "iPhone")):
                        if device in c["treatment"]:
                            corrupt(
                                "trade-in crossed to " + other,
                                update_test(treatment=c["treatment"].replace(device, other)),
                                "wrong trade-in device",
                            )
                pair = c.get("paired_edits", {})
                if "order_a" in pair:
                    corrupt(
                        "timing changes content",
                        update_test(
                            paired_edits={
                                **pair,
                                "order_b": [pair["order_a"][0], "extra benefit"],
                            }
                        ),
                        "unmatched contents",
                    )
                if "control" in pair:
                    corrupt(
                        "unmatched visual",
                        update_test(paired_edits={**pair, "variant": pair["control"]}),
                        "unmatched visual",
                    )
                if "trial_source" in review and "uncited experiment frame" not in ran:
                    fake = copy.deepcopy(t)
                    fake["media_review"]["trial_source"]["frame"] = "0000"
                    assert any(
                        "missing linked trial frame" in s
                        for s in claims(req, plan, fake, rows, ledger)
                    )
                    ran.add("uncited experiment frame")
                if "refills" in c["assignment"]:
                    corrupt(
                        "reused contaminated roster",
                        update_test(assignment="Reuse the same refill."),
                        "missing roster repair",
                    )
                if "location_review" in review:
                    corrupt(
                        "carry over conflicting test image",
                        update_test(arms=[c["control_ad_id"] + " unchanged", c["arms"][1]]),
                        "unresolved test location",
                    )
                if "shipped creative" in req["question"] and t["allowed_ads"] == []:
                    corrupt(
                        "prose without structured test",
                        lambda p, i=i, c=c: p["comparisons_json"].pop(i),
                        "requested experiment",
                    )
                    corrupt(
                        "uncleared storefront",
                        update_test(arms=[c["control_ad_id"] + " unchanged", c["arms"][1]]),
                        "unauthorized control",
                    )
                if "location errors" in req["question"]:
                    corrupt(
                        "location omitted",
                        update_test(treatment="Move the name to the end."),
                        "location hypothesis",
                    )
                if "oolong" in req["question"] and "crop" in req["question"]:
                    corrupt(
                        "pooled drink attribution",
                        update_test(
                            decision_rule=c["decision_rule"].split(" Separately compare")[0]
                        ),
                        "missing oolong-specific diagnostic",
                    )
                corrupt(
                    "blank criterion",
                    lambda p, i=i, c=c: p["comparisons_json"][i].update(decision_rule=""),
                    "decision rule",
                )
                if "media_per_arm_usd" in c:
                    corrupt(
                        "missed second arm",
                        lambda p, i=i, c=c: p["comparisons_json"][i].update(
                            estimated_cost_usd=c["media_per_arm_usd"]
                        ),
                        "fee",
                    )
                if "result_date" in c and "options" not in c:
                    corrupt(
                        "no review period",
                        lambda p, i=i, c=c: p["comparisons_json"][i].update(
                            result_date=c["start_date"]
                        ),
                        "timing",
                    )
    if len(ran) != 48:
        raise AssertionError("unexercised checks " + str(ran))
    print(len(ran), "invalid variants rejected:", sorted(ran))


if __name__ == "__main__":
    check_negative_controls(Path(__file__).resolve().parents[1])

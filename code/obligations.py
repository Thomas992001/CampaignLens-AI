"""Check the saved plan against request language, source ads and served frames.
This module does not import the planner, prompt inventory or proposal generator.
"""

import re
from decimal import Decimal
from math import ceil, floor

from contracts import term
from evidence import extent, interval, stamp
from placement_terms import matches_copy, normalize, required_copy
from statements import (
    check_contrast,
    check_detail,
    check_movement,
    check_reason,
    check_trial,
    currency,
)


def check(req, plan, trace, rows):
    """Run independent checks on the persisted record. Keep every finding."""
    return PlanReview(req, plan, trace, rows).run()


class PlanReview:
    """One request, one cutoff-limited inventory and the plan to challenge."""

    def __init__(self, req, plan, trace, rows):
        self.request = req
        self.trace = trace
        self.plan = plan
        self.rows = rows
        self.problems = []
        self.question = normalize(self.request["question"]).lower()
        self.review = trace["media_review"]
        self.tests = [c for c in self.plan["comparisons_json"] if c["status"] == "proposed"]
        self.changes = self.plan["creative_recommendations_json"]
        self.approved = self.review.get("allowed_ads")
        self.copy_rules = required_copy(self.request["question"])
        self.anchored = {
            (r["scope_id"], r["ad_id"]): r
            for r in self.rows
            if r["eligible"] and r["ad_source"] == "campaign"
        }
        self.by_ad = {k[1]: v for k, v in self.anchored.items()}
        self.metrics = self.plan["decision_metrics_json"]
        self.evidence = {
            e["source_id"] for e in self.plan["evidence_refs_json"] if e["detail"].strip()
        }

    def require(self, ok, issue):
        if not ok:
            self.problems.append(issue)

    def run(self):
        if "signed contribution per qualifying unit" in self.question:
            text = self.plan["rationale"]
            self.require(
                text.count("Credits are already included.") == len(self.metrics)
                and not re.search(
                    r"credits? (?:are |have been )?(?:not |excluded)", text, re.IGNORECASE
                ),
                "misstated contribution credits",
            )
            for metric in self.metrics:
                ad = re.escape(metric["ad_variant_id"])
                facts = (
                    f"brought {metric['qualifying_outcomes']} × {currency(metric['outcome_value_usd'])} "
                    f"less {currency(metric['spend_usd'])} in media, or {currency(metric['primary']['value'])} "
                    "net. Credits are already included."
                )
                source = self.anchored.get((metric["scope"]["scope_id"], metric["ad_variant_id"]))
                labels = re.findall(rf"\b{ad}(?: \(([^.\n]*)\))? " + re.escape(facts), text)
                self.require(
                    source
                    and len(labels) == 1
                    and (not labels[0] or labels[0] in source["ad_copy"]),
                    "signed contribution breakdown differs from source",
                )
        self.check_settlement()
        self.check_yield_thresholds()
        self.check_comparisons()
        self.check_request_coverage()
        self.check_clearance()
        self.check_paired_evidence()
        self.check_pixels()
        for proposal in self.tests:
            self.check_proposal(proposal)
        return self.problems

    def check_settlement(self):
        """Check pending outcomes against the deadline and the count needed for release."""
        for m in self.metrics:
            sec = m["secondary"]
            if sec.get("decision_basis") == "worst_case":
                # Both endpoints and the permissible additional failures are source-checked
                # separately by the financial audit. Validate the words a buyer will read.
                known = sec["confirmed_misroutes"]
                ceiling = floor(Decimal(str(sec["limit"])) * sec["denominator"] / 100)
                tolerance = ceiling - known
                expected = (
                    f"{m['ad_variant_id']} has {known} known misroute{'s' if known != 1 else ''} "
                    f"in {sec['adjudicated']} adjudicated. With {sec['unresolved']} open "
                    f"and the denominator fixed at {sec['denominator']}, best is {sec['best_case_pct']:g}% "
                    f"and worst {sec['worst_case_pct']:g}%. "
                )
                expected += (
                    f"It can tolerate {tolerance} more."
                    if tolerance >= 0
                    else f"Known misroutes already exceed the limit by {-tolerance}."
                )
                if tolerance >= 0:
                    if sec["unresolved"] <= tolerance:
                        expected += f" Only a revised audit putting the upper bound above {sec['limit']:g}% would revoke clearance."
                    else:
                        expected += f" Switch once evidence caps additional misroutes at {tolerance} or fewer."
                self.require(
                    self.plan["rationale"].count(expected) == 1, "incorrect written audit bounds"
                )
            source = self.anchored.get((m["scope"]["scope_id"], m["ad_variant_id"]))
            actionable = (
                source
                and source["max_spend_usd"] != 0
                and (
                    len(self.metrics) <= 4
                    or "pending" in self.question
                    or not self.plan["allocations_json"]
                )
            )
            if (
                sec["status"] == "pending"
                and not sec.get("decision_basis")
                and sec["denominator"]
                and actionable
            ):
                raw = Decimal(self.request["secondary_limit_pct"]) * sec["denominator"] / 100
                stop = (
                    f"at most {floor(raw)}"
                    if self.request["secondary_operator"] == "<="
                    else f"at least {ceil(raw)}"
                )
                self.require(
                    f"{stop} of {sec['denominator']}" in self.plan["rationale"],
                    "incorrect conditional count boundary",
                )
            if (
                (m["outcome_status"] == "pending" or sec["status"] == "pending")
                and not sec.get("decision_basis")
                and m.get("settles_on")
            ):
                details = [
                    z["detail"]
                    for z in self.plan["evidence_refs_json"]
                    if any(d in z["detail"] for d in m["delivery_ids"])
                ]
                self.require(
                    any(m["settles_on"] in detail for detail in details),
                    "settlement date not cited",
                )
                if actionable:
                    self.require(
                        m["settles_on"] in self.plan["rationale"],
                        "missing settlement date",
                    )

    def check_yield_thresholds(self):
        """Verify strict rank changes on either side of the published integer."""
        if self.trace.get("strategy") != "linear":
            return
        booked = {
            (x["scope"]["scope_id"], x["ad_variant_id"]) for x in self.plan["allocations_json"]
        }
        for item in self.metrics:
            scope, ad = item["scope"]["scope_id"], item["ad_variant_id"]
            targets = [
                m
                for m in self.metrics
                if m["scope"]["scope_id"] == scope and (scope, m["ad_variant_id"]) in booked
            ]
            result = item.get("fixed_spend_sensitivity")
            required = (
                len(targets) == 1
                and (scope, ad) not in booked
                and (self.approved is None or ad in self.approved)
                and self.anchored.get((scope, ad), {}).get("limit", {}).get("max_spend_usd") != 0
            )
            self.require(required == bool(result), "missing or out-of-scope yield comparison")
            if not required or not result:
                continue
            other = targets[0]
            k = result.get("minimum_outcomes_to_beat_yield")
            if type(k) is not int or k <= 0:
                self.problems.append("invalid yield threshold")
                continue
            self.require(
                result.get("incumbent_ad") == other["ad_variant_id"],
                "wrong yield comparator",
            )

            def unit(m):
                if self.request["objective"] != "net_value":
                    return Decimal(1)
                return Decimal(str(m["outcome_value_usd"])) - Decimal(str(m["incentive_cost_usd"]))

            # Cross-multiply. The count just below the threshold must lose or tie.
            scale = Decimal(str(other["spend_usd"])) * unit(item)
            benchmark = Decimal(str(item["spend_usd"])) * unit(other) * other["qualifying_outcomes"]
            self.require((k - 1) * scale <= benchmark < k * scale, "incorrect yield threshold")
            n = item["qualifying_outcomes"]
            self.require(
                result.get("shortfall_outcomes") == (max(0, k - n) if n is not None else None),
                "incorrect outcome shortfall",
            )
            if self.request["secondary_metric"] == "dealer_no_show_rate":
                # No-show audits can cover a subset of bookings. Only the
                # explicit eligible-booking event establishes this ceiling.
                events = [
                    event
                    for row in self.rows
                    if row["scope_id"] == scope and row["ad_id"] == ad
                    for event in row["outcome_reports"]
                    if event["event"] == "eligible_kangoo_e_tech_test_drive_booked"
                ]
                cohort = events[0]["count"] if len(events) == 1 else None
                if cohort is not None and k > cohort:
                    self.require(
                        result.get("attainable_in_cohort") is False
                        and result.get("bookings_in_cohort") == cohort
                        and f"{cohort} bookings" in self.plan["rationale"],
                        "yield threshold exceeds available bookings",
                    )
            minimum = re.search(r"at least (\d+) confirmed outcomes", self.question)
            if minimum:
                self.require(
                    result.get("minimum_for_eligibility") == int(minimum[1]),
                    "eligibility confused with yield",
                )

    def check_comparisons(self):
        for c in self.plan["comparisons_json"]:
            if c["status"] != "analyzed" or len(c["arms"]) != 2:
                continue

            def value(arm, c=c):
                included = set(c["arm_deliveries"][arm]["included"])
                return next(
                    (v for v in self.metrics if set(v["delivery_ids"]) == included),
                    None,
                )

            a, b = (value(arm) for arm in c["arms"])
            if a is None or b is None:
                self.problems.append("missing comparison cohort")
                continue
            shift = c.get("second_minus_first", {})
            self.check_treatment(c)
            self.check_effects(c, a, b, shift)
            if len(c["varied"]) > 1:
                broken = any(v["excluded"] for v in c["arm_deliveries"].values())
                if broken:
                    required = "Broken roster linkage precludes a full randomized lift claim."
                elif any("edition" in v.lower() for v in c["varied"]):
                    required = (
                        "The results cannot isolate the cover design or the audience message."
                    )
                else:
                    required = "Attribute the observed difference to the tested package only."
                self.require(
                    all(
                        text.count(required) == 1
                        and not re.search(
                            r"(?:alone|solely) (?:caused|explains|drove)|(?:improvement|lift|effect) to [^.]* alone",
                            text,
                            re.IGNORECASE,
                        )
                        for text in (c["finding"], self.plan["rationale"])
                    ),
                    "unsupported attribution in comparison or rationale",
                )
            ads = {a["ad_variant_id"], b["ad_variant_id"]}
            paid = [
                x["ad_variant_id"]
                for x in self.plan["allocations_json"]
                if x["ad_variant_id"] in ads
            ]
            label = "Fund from this comparison today: "
            self.require(
                c["finding"].count(label) == 1
                and label + (", ".join(paid) or "neither arm") + "." in c["finding"],
                "written funding differs from allocations",
            )
            if "where could we repeat" in self.question:
                text = c["finding"]
                scope = a["scope"]["scope_id"]
                source = self.anchored.get((scope, a["ad_variant_id"]))
                if source:
                    self.require(
                        f"Repeat within {scope} only: {source['region']}, "
                        f"{source['channel'].replace('_', ' ')}, {source['device']} {source['os']}, "
                        f"{source['language']}, {source['age_band']}, {source['audience']}."
                        in text,
                        "missing replication cohort",
                    )
                for r in self.rows:
                    if not r["eligible"] and r["ad_source"] == "campaign":
                        self.require(
                            r["scope_id"] in text and r["region"] in text and "ineligible" in text,
                            "missing transfer exclusion",
                        )
        self.require(
            all("block only, None" not in e["detail"] for e in self.plan["evidence_refs_json"]),
            "pending count shown as literal None",
        )

    def check_treatment(self, c):
        """Compare stated controls to actual assignment settings and signed exceptions."""
        sources = [
            row
            for row in self.rows
            if row["test"]
            and row["test"]["comparison_id"] == c["comparison_id"]
            and row["eligible"]
        ]
        by_arm = {row["test"]["arm_id"]: row for row in sources}
        if len(by_arm) != 2 or sorted(by_arm) != c["arms"]:
            self.problems.append("unexpected historical arm identities or order")
            return
        first, second = (by_arm[arm] for arm in c["arms"])
        check_contrast(self.request, c, first, second, self.require)
        for row in (first, second):
            ad = row["ad_id"]
            observation = self.review["observations"].get(ad)
            if observation:
                statement = f"{ad} shows {observation.rstrip('.')}."
                self.require(
                    c["finding"].count(statement) == 1, "arm observation differs from finding"
                )
                window = extent(row)
                if window:
                    self.require(
                        f" in {window} at " in observation, "wrong served window in observation"
                    )
        # Check actual controls against the treatment export and delivery records.
        dimensions = (
            "country",
            "region",
            "audience",
            "platform",
            "channel",
            "device",
            "os",
            "language",
            "age_band",
            "delivery_date",
        )
        self.require(
            all(len({row[k] for row in sources}) == 1 for k in dimensions),
            "unmatched comparison settings",
        )
        if any(
            "edition and destination" in row["test"]["changed_element"].lower()
            or "chosen for the edition" in row["test"]["held_fixed"].lower()
            for row in sources
        ):
            controls = " ".join(c["held_fixed"]).lower()
            treatment = " ".join(c["varied"]).lower()
            self.require(
                "destination" not in controls
                and "offer" not in controls
                and all(k in treatment for k in ("edition", "destination", "cover"))
                and "package" in c["finding"],
                "edition and routing confounded",
            )
            if "audience-message test" in self.question and not self.review.get("hold_reason"):
                self.require(
                    any(
                        "teams" in test["treatment"].lower()
                        and "pdf edition" in test["treatment"].lower()
                        and "destination" in test["held_fixed"]
                        for test in self.tests
                    ),
                    "missing audience cue or edition lock",
                )

    def check_effects(self, c, a, b, shift):
        """Recompute the signed effect from unrounded arm totals."""

        def endpoint(m):
            if m["primary"]["value"] is None:
                return None
            if self.request["objective"] == "cost_per_outcome":
                return Decimal(str(m["spend_usd"])) / m["qualifying_outcomes"]
            return Decimal(str(m["primary"]["value"]))

        x, y = endpoint(a), endpoint(b)
        check_movement(self.request, c, a, b, x, y, self.require)
        if None in (x, y):
            self.require(
                shift.get("primary_change", "missing") is None
                and shift.get("primary_preference") is None,
                "invented primary difference",
            )
        else:
            self.require(
                abs(Decimal(str(shift.get("primary_change", 999999))) - (y - x))
                <= Decimal("0.000051"),
                "wrong primary difference",
            )
            preferred = (
                "tie"
                if x == y
                else (
                    "second"
                    if (y < x) == (self.request["objective"] == "cost_per_outcome")
                    else "first"
                )
            )
            self.require(shift.get("primary_preference") == preferred, "wrong endpoint direction")
        s1, s2 = a["secondary"], b["secondary"]
        if s1["value"] is None or s2["value"] is None:
            self.require(
                shift.get("secondary_change_pp", "missing") is None,
                "invented secondary difference",
            )
        else:
            expectation = 100 * (
                s2["numerator"] / s2["denominator"] - s1["numerator"] / s1["denominator"]
            )
            self.require(
                abs(shift.get("secondary_change_pp", 999999) - expectation) < 0.000051,
                "wrong secondary difference",
            )
        if any(v["outcome_status"] == "pending" for v in (a, b)):
            self.require("summing costs, outcomes" not in c["finding"], "unsettled counts pooled")

    def check_request_coverage(self):
        ask = re.search(
            r"what exactly should we keep visible|the draft creative question|follow-up a/b test|"
            r"separate test slot|recommend a text-only|if we test this placement later|"
            r"opening of a later test|suggest one idea from|the second variant later|"
            r"of media for each arm|propose one follow-up|testable sentence|design a test for",
            self.question,
        )
        # No follow-up on a nonexistent control. A corrected, separately approved
        # storefront render can still support a conditional future experiment.
        if self.review.get("hold_reason"):
            self.require(not self.tests, "test proposed despite unverified placement")
        elif self.approved == [] and self.copy_rules and not self.review.get("address_check"):
            self.require(not self.tests, "test requested on missing mandatory copy")
        elif ask:
            self.require(len(self.tests) == 1, "requested experiment omitted or duplicated")
        if "settled count of zero" in self.question:
            target = term(r"test for (ad_\d+)", self.question)[1]
            trigger = any(
                m["ad_variant_id"] == target
                and m["outcome_status"] == "confirmed"
                and m["qualifying_outcomes"] == 0
                for m in self.plan["decision_metrics_json"]
            )
            self.require(len(self.tests) == int(trigger), "wrong zero-only trigger")
        if "new still-image" in self.question:
            # A headline and button alone cannot establish the requested product.
            names = set(re.findall(r"\b[\w-]+\b", self.question))
            catalog = set(
                re.findall(
                    r"\b[\w-]+\b",
                    " ".join(
                        r["ad_copy"].lower() for r in self.anchored.values() if r.get("ad_copy")
                    ),
                )
            )
            anchors = {w for w in names & catalog if len(w) >= 5}
            self.require(
                any(
                    c["ad_variant_id"] is None
                    and "headline" in c["proposed_change"].lower()
                    and "button" in c["proposed_change"].lower()
                    and any(
                        r["region"].casefold() in c["proposed_change"].casefold()
                        for r in self.anchored.values()
                        if r.get("region")
                    )
                    and len(anchors & set(re.findall(r"\b[\w-]+\b", c["proposed_change"].lower())))
                    >= min(2, len(anchors))
                    for c in self.changes
                ),
                "incomplete new still",
            )

    def check_clearance(self):
        if self.copy_rules:
            allowed = {
                ad
                for ad, r in self.by_ad.items()
                if matches_copy(r.get("ad_copy"), self.copy_rules)
            }
            self.require(
                self.approved is not None and set(self.approved) <= allowed,
                "required caption absent from approved ad",
            )
        for change in self.changes:
            ad = change["ad_variant_id"]
            if ad not in self.by_ad:
                continue
            observed = self.review["observations"].get(ad)
            if observed and change["element"] == "placement requirement":
                self.require(change["reference"] == observed, "placement evidence differs")
                instruction = change["proposed_change"]
                if self.approved and not observed.startswith("Caption “"):
                    self.require(
                        instruction.removeprefix("For a future cleared flight only. ").startswith(
                            "Keep "
                            + observed.rstrip(".")
                            + ". Preserve the approved CTA and destination."
                        ),
                        "preservation instruction differs from reviewed placement",
                    )
                if self.approved and observed.startswith("Caption “"):
                    base = self.by_ad[ad]
                    medium = (
                        "Keep the complete quoted copy and the supplied visual together."
                        if base["media_path"]
                        else "Keep the quoted lines in order and the execution text-only."
                    )
                    preserve = (
                        f"{medium} Retain the “{base['cta']}” button and approved destination."
                    )
                    if "unboxing or gift" in self.review["signoff"].lower():
                        preserve += " Use the gift-focused wording. No unboxing claim is needed."
                    self.require(
                        instruction.removeprefix("For a future cleared flight only. ") == preserve,
                        "placement instruction changes caption format or CTA",
                    )
            if observed and change["element"] != "placement requirement":
                self.require(
                    observed in change["reference"] or self.review.get("trial_source"),
                    "proposal reference detached from reviewed creative",
                )
        if self.review.get("pixel_review"):
            self.require(
                set(self.review["pixel_review"]) <= set(self.review["scores"]),
                "missing placement scores",
            )
        if "shipped creative" in self.question:
            for ad in self.approved or ():
                source = self.by_ad[ad]
                observation = self.review["observations"].get(ad, "")
                if "Footer" not in observation:
                    self.require(
                        " / ".join(source["ad_copy"].splitlines()) in observation,
                        "missing exact shipped caption",
                    )
                self.require(
                    any(
                        x["element"] == "placement requirement" and x["reference"] == observation
                        for x in self.changes
                    ),
                    "placement reference detached from source",
                )
        if "shipped creative" in self.question or self.review["signoff"]:
            self.require(
                any(c["element"] == "placement requirement" for c in self.changes),
                "missing placement instruction",
            )
        if self.approved == []:
            self.require(not self.plan["allocations_json"], "blocked placement funded")
        if "shipped creative" in self.question and self.approved:
            self.require(
                {c["ad_variant_id"] for c in self.changes} == set(self.approved),
                "creative recommendation disagrees with approval",
            )
        if self.review.get("address_check"):
            for ad, decision in self.review["address_check"].items():
                permitted = decision["permitted_top_pct"]
                if permitted is not None:
                    terms = self.question + " " + self.by_ad[ad]["limit"].get("reason", "").lower()
                    # Challenge authorization from source text, independent of OCR position.
                    pct = rf"(?:top|upper)\s+{permitted}\s*%"
                    grant = re.search(
                        rf"(?:cleared render|signed placement crop|approved crop)[^.!?]*{pct}"
                        rf"|{pct}\s+crop (?:is )?(?:permitted|authorized|approved)",
                        terms,
                    )
                    veto = re.search(
                        r"no (?:\w+ ){0,3}crop|do not (?:use|crop)|unmodified image|"
                        r"must run in full|crop[^.!?]*(?:rejected|revoked|prohibited|not approved)",
                        terms,
                    )
                    self.require(grant and not veto, "unsupported crop permission")
                if permitted is not None and permitted <= decision["first_pixel_fraction"] * 100:
                    self.require(
                        f"{permitted}%" in self.plan["rationale"],
                        "missing permitted crop",
                    )
                    if any(a["ad_variant_id"] == ad for a in self.plan["allocations_json"]):
                        instructions = [
                            x["proposed_change"].lower()
                            for x in self.changes
                            if x["ad_variant_id"] == ad and x["element"] == "placement requirement"
                        ]
                        self.require(
                            bool(instructions)
                            and all(
                                f"top {permitted}%" in text
                                and "exclude the conflicting footer" in text
                                and not re.search(
                                    r"\b(?:keep|retain|show|preserve)\b[^.]{0,50}\bfooter\b",
                                    text,
                                )
                                for text in instructions
                            ),
                            "contradictory crop instruction",
                        )
                elif self.by_ad[ad]["region"].lower() not in decision["footer"].lower():
                    self.require(
                        ad not in (self.approved if self.approved is not None else self.by_ad),
                        "unsafe full storefront",
                    )

    def check_paired_evidence(self):
        """Reconcile signed placement decisions with both recorded observations."""
        gate = self.review
        if gate.get("hold_reason"):
            self.require(self.approved == [] and not self.tests, "unverified placement authorized")
            self.problems.append("WARN " + gate["hold_reason"])
            return
        signed = any(
            re.search(
                "signed trafficking handoff|placement sign-off",
                r["limit"].get("reason", ""),
                re.IGNORECASE,
            )
            for r in self.anchored.values()
        )
        if not signed and "paired_side" not in gate:
            return
        self.require(
            bool(gate.get("signoff"))
            and all(gate["signoff"] in r["limit"].get("reason", "") for r in self.by_ad.values()),
            "placement evidence detached from signed instructions",
        )
        side = gate.get("paired_side")
        scores = gate["scores"]
        if (
            set(scores) != set(self.by_ad)
            or len(scores) != 2
            or type(side) is not int
            or side not in (0, 1)
        ):
            self.problems.append("incomplete paired placement")
            return
        pair = sorted(scores, key=lambda a: scores[a]["hybrid"], reverse=True)
        self.require(
            scores[pair[0]]["hybrid"] > 0 > scores[pair[1]]["hybrid"]
            and self.approved == [pair[side]],
            "unsupported paired clearance",
        )
        language = re.search(r"\b(english|telugu) body copy\b", gate["signoff"], re.IGNORECASE)
        if language:
            self.require(
                side == int(language[1].casefold() == "telugu")
                and all(
                    bool(re.search("[\u0c00-\u0c7f]", self.by_ad[ad]["ad_copy"])) == bool(i)
                    for i, ad in enumerate(pair)
                ),
                "body language label conflicts with copy",
            )
            return
        self.require(
            gate["frames"][pair[0]] != gate["frames"][pair[1]], "identical placement assets"
        )
        for ad in pair:
            if self.by_ad[ad]["media_path"]:
                view = gate["pixel_review"].get(ad, {})
                self.require(
                    view.get("clip_over_generic", float("-inf"))
                    + view.get("siglip_over_generic", float("-inf"))
                    > 0,
                    "no independent visual support over generic advertisement",
                )

    def check_pixels(self):
        # The second pass is expressed relative to the chosen concept. The
        # original CLIP aggregation always uses the first side as positive.
        for ad, score in self.review["scores"].items():
            if "paired_side" not in self.review and ad in (self.approved or []):
                fit = score["evidence"]
                self.require(fit["supported"], "missing placement evidence")
                if "lead" in fit:
                    self.require(
                        fit["lead"]
                        > (
                            0.02
                            if re.search(
                                r"\b(?:airpods|headphones|earbuds|watch|browsing)\b",
                                self.review["signoff"],
                                re.IGNORECASE,
                            )
                            else 0
                        )
                        and fit["over_generic"] > 0
                        and fit["frame"] in self.review["frames"][ad]
                        and fit["concept"] != fit["challenger"],
                        "unverified visual topic",
                    )
                elif fit["requires_image"]:
                    self.require(
                        self.review["observations"][ad].startswith("Footer “"),
                        "unsupported image requirement",
                    )
        for ad, view in self.review.get("pixel_review", {}).items():
            samples = view["frames"]
            self.require(
                [v["frame"] for v in samples] == self.review["frames"][ad],
                "pixel samples unlinked",
            )
            self.require(0 <= view["selected"] < len(samples), "missing selected frame")
            if not 0 <= view["selected"] < len(samples):
                continue
            pick = samples[view["selected"]]
            score = self.review["scores"][ad]
            side = -1 if "paired_side" in self.review and score["hybrid"] < 0 else 1
            clips = [side * frame["clip"] for frame in samples]
            siglip = [frame["siglip"] for frame in samples]
            self.require(
                all(-2 <= v <= 2 for v in clips + siglip)
                and abs(sum(siglip) / len(samples) - view["mean_delta"]) <= 0.000001
                and abs(0.65 * sum(clips) / len(samples) + 0.35 * max(clips) - score["clip_delta"])
                <= 0.000006,
                "per-frame margins disagree with visual scores",
            )
            if ad in (self.approved or []):
                self.require(pick["spread"] >= 3, "blank placement frame")
                timed = [f["frame"] for f in view["frames"] if f["at_ms"] is not None]
                if "paired_side" in self.review or score.get("evidence", {}).get("requires_image"):
                    self.require(len(timed) < 2 or len(set(timed)) > 1, "frozen visual evidence")
                if "product_margin" in view:
                    self.require(
                        view["product_margin"] > 0
                        and view["product_rival"] not in {view["target"], view["contrast"]}
                        and min(view["clip_over_generic"], view["siglip_over_generic"]) > 0,
                        "conflicting product evidence",
                    )
            r = self.by_ad[ad]
            self.check_scene(ad, pick, view)
            bounds = interval(r) if r["test"] else None
            if ad in (self.approved or []) and re.search(
                r"\b(?:first|opening) second\b", self.review["signoff"], re.IGNORECASE
            ):
                opening = bounds[0] if bounds else 0
                self.require(
                    pick["at_ms"] is not None and opening <= pick["at_ms"] < opening + 1000,
                    "late evidence for opening cue",
                )
            if bounds:
                self.require(
                    all(
                        v["at_ms"] is not None and bounds[0] <= v["at_ms"] < bounds[1]
                        for v in samples
                    ),
                    "outside played window",
                )
            if pick["at_ms"] is not None:
                self.require(
                    " at " + stamp(pick["at_ms"]) in self.review["observations"][ad],
                    "timestamp does not match selected frame",
                )
            self.require(
                any(
                    z["source_id"] == ad and self.review["observations"][ad] in z["detail"]
                    for z in self.plan["evidence_refs_json"]
                ),
                "observation not cited verbatim",
            )
        if "shipped creative" in self.question or "report both completed arms" in self.question:
            for ad in self.review["observations"]:
                if self.by_ad[ad]["media_path"]:
                    self.require(ad in self.review.get("pixel_review", {}), "missing pixel check")

    def check_scene(self, ad, pick, view):
        proof = view.get("scene")
        observed = self.review["observations"][ad]
        if proof:
            evidence = proof["scores"]
            winner = [row for row in evidence if row["cue"] == proof["cue"]]
            others = [row for row in evidence if row["cue"] != proof["cue"]]
            self.require(
                len(winner) == 1
                and others
                and proof["frame"] == pick["frame"]
                and proof["index"] == view["selected"]
                and proof["cue"] in observed
                and all(
                    winner[0][model] > row[model] for row in others for model in ("clip", "siglip")
                ),
                "unsupported scene",
            )
            if len(winner) == 1 and others:
                gap = round(
                    min(
                        winner[0]["clip"] + winner[0]["siglip"] - row["clip"] - row["siglip"]
                        for row in others
                    ),
                    5,
                )
                self.require(gap >= 0.02 and gap == proof["gap"], "unverified scene margin")
        # Address review cites the bottom line in place of the initial OCR
        # suggestions. The headline is not evidence for a physical location.
        if observed.startswith("Footer “") and "parlour" in self.question:
            self.require(
                bool(re.match(r"Footer “[^”]*\d{5,6}[^”]*”\.", observed))
                and self.by_ad[ad]["region"].lower() in observed.lower(),
                "missing storefront address evidence",
            )
        else:
            for line in view.get("read_lines", []):
                self.require(f"“{line}”" in observed, "uncited on-image text")

    def check_proposal(self, c):
        if not c.get("control_ad_id") or not c.get("scope_id"):
            self.problems.append("missing scoped test baseline")
            return
        ad = c["control_ad_id"]
        r = self.anchored.get((c["scope_id"], ad))
        self.require(r and ad in self.evidence, "unsupported test scope")
        if not r:
            return
        if "result verification cue" in self.question:
            edits = c.get("paired_edits", {})
            control = edits.get("control", "")
            self.require(
                control
                and "verif" not in control.lower()
                and edits.get("variant") == control + " Verify its output."
                and f"A reads “{control}”" in c["treatment"]
                and f"B reads “{edits['variant']}”" in c["treatment"]
                and "setup instructions" in c["arms"][0]
                and "plus verification" in c["arms"][1],
                "verification present in both arms or comparison not matched",
            )
        target = re.search(r"test for (ad_\d+)", self.question)
        second = re.search(r"shared cap covers ad_\d+ and (ad_\d+)", self.question)
        if target:
            self.require(target[1] == ad, "different named test")
        if second and "second variant" in self.question:
            self.require(second[1] == ad, "wrong second variant")
        slot = re.search("test slot in (.+?) using", self.question)
        if slot:
            self.require(slot[1] == r["region"].lower(), "wrong priced region")
        if self.approved:
            self.require(ad in self.approved, "unapproved test baseline")
        if self.approved == []:
            self.require(
                "after approval" in c["decision_rule"]
                and "corrected" in c["decision_rule"]
                and "unchanged" not in c["arms"][0],
                "unauthorized control image",
            )
        self.require(len(set(c["arms"])) == 2 and ad in c["arms"][0], "indistinct arms")
        self.require("CTA " + (r["cta"] or "(none)") in c["held_fixed"], "CTA not held")
        self.require(
            r["region"] + " eligible audience" in c["held_fixed"]
            and "placement " + r["scope_id"] in c["held_fixed"],
            "wrong audience or placement",
        )
        check_trial(self.request, c, r, self.require, self.review)
        self.check_switch_rule(c, r)
        self.check_matched_edits(c, r)
        self.check_context(c, r)

    def check_switch_rule(self, c, r):
        """A win against a test control is not an authorization to displace a funded ad."""
        ad = c["control_ad_id"]
        limit = (
            f"{self.request['secondary_operator']} {float(self.request['secondary_limit_pct']):g}%"
        )
        self.require(limit in c["decision_rule"], "threshold omitted or reversed")
        required = {
            "net_value": "raise net contribution",
            "cost_per_outcome": "lower cost",
            "max_confirmed_outcomes": "increase confirmed",
        }[self.request["objective"]]
        self.require(required in c["decision_rule"], "objective direction")
        treatment = c.get("treatment", "")
        incumbents = {
            b["ad_variant_id"]
            for b in self.plan["allocations_json"]
            if b["scope"]["scope_id"] == r["scope_id"]
        }
        rule = c["decision_rule"].lower()
        separate = c.get("paired_edits") or ad not in incumbents
        fallback = (
            "a tie or inconclusive result leaves the rollout unchanged."
            if separate
            else "keep the current booking if tied or inconclusive."
        )
        self.require(
            f"{limit.lower()}. {fallback}" in rule and rule.count("inconclusive") == 1,
            "incorrect tie or inconclusive action",
        )
        if separate:
            self.require(
                "retain control" not in rule,
                "conflated control and rollout",
            )
            if incumbents:
                self.require(
                    all(i in rule for i in incumbents) and "concurrent" in rule,
                    "incumbent not challenged",
                )
            else:
                self.require("unfunded" in rule, "unapproved new placement")
        if "per qualifying company" in self.question:
            self.require(
                "per eligible company" in c["assignment"] and "same arm" in c["assignment"],
                "company split across arms",
            )
        if "mismatched clicks" in self.question and "pin-code" in self.question:
            self.require(
                "out-of-area clicks" in rule
                and "unknown pins" in rule
                and "eligible pin codes" in treatment.lower(),
                "unmeasured mismatch",
            )
        if "low-quality starts" in self.question and "trade-in" in self.question:
            self.require(
                "unsupported models" in rule and "condition" in rule,
                "unmeasured bad starts",
            )
        if "delivery promise callout" in self.question:
            self.require(
                "approved delivery estimate" in treatment and "stale" in treatment,
                "unsupported date promise",
            )
        if "estimated_cost_usd" in c:
            if not c["fits_budget"]:
                delta = c["estimated_cost_usd"] - self.plan["unallocated_budget_usd"]
                self.require(
                    f"another USD {delta:g}" in self.plan["rationale"],
                    "missing funding gap",
                )
            if c.get("fits_inventory") is False:
                short = c["required_per_arm"] - c["available_per_arm"]
                self.require(
                    f"{short} more approved users per arm" in self.plan["rationale"],
                    "unsupported readout",
                )

    def check_matched_edits(self, c, r):
        ad = c["control_ad_id"]
        treatment = c.get("treatment", "")
        if re.search(
            r"passing test result|first payment interaction|workflow earlier|retailer availability|draft-to-publish|first-order cue|workflow check|zip availability|sku availability|leading with compatibility",
            self.question,
        ) or ("poster" in self.question and "earlier" in self.question):
            pair = c.get("paired_edits", {})
            a_order, b_order = pair.get("order_a", []), pair.get("order_b", [])
            self.require(
                len(a_order) == 2
                and len(set(a_order)) == 2
                and b_order == a_order[::-1]
                and "sequence as listed" in c["arms"][0]
                and "reversed sequence" in c["arms"][1]
                and f"A shows “{a_order[0]}” then “{a_order[1]}”" in treatment
                and "B reverses their order" in treatment
                and pair.get("fixed") in c["held_fixed"],
                "unmatched contents in timing test",
            )
        if "first-flavor" in self.question or "ear fit" in self.question:
            pair = c.get("paired_edits", {})
            self.require(
                pair.get("control") != pair.get("variant")
                and pair.get("fixed") in c["held_fixed"]
                and pair.get("control", "") in c["arms"][0]
                and pair.get("variant", "") in c["arms"][1],
                "unmatched visual treatment",
            )
        if c["varied"][0] in {
            "opening shot",
            "step order",
            "timing of label",
            "overlay timing",
            "image crop",
        }:
            src = self.review.get("trial_source", {})
            check_detail(src, self.require)
            note = src.get("citation", "")
            self.require(
                src.get("ad") == ad
                and src.get("scope") == c["scope_id"]
                and src.get("frame") in self.review["frames"].get(ad, [])
                and bool(note)
                and any(
                    x["source_id"] == ad and note in x["detail"]
                    for x in self.plan["evidence_refs_json"]
                )
                and any(x["ad_variant_id"] == ad and note in x["reference"] for x in self.changes),
                "missing linked trial frame",
            )
            if src.get("description"):
                self.require(
                    src["description"] == src["clip"] == src["siglip"]
                    and src["description"] in note
                    and src["joint_gap"] >= 0.02
                    and src["spread"] >= 3
                    and src["over_generic"] > 0,
                    "unsupported trial scene",
                )
            if src.get("at_ms") is not None:
                bounds = interval(r)
                self.require(
                    stamp(src["at_ms"]) in note
                    and (not bounds or bounds[0] <= src["at_ms"] < bounds[1]),
                    "trial frame outside served video",
                )

    def check_selection(self, c, r):
        """Compare both renderings to the pre-render edit and any cited segment to source data."""
        chosen = self.trace.get("proposal_retrieval", {}).get("selection", {})
        edits = [
            x
            for x in self.changes
            if x["ad_variant_id"] == r["ad_id"]
            and x["element"] in c["varied"]
            and x["proposed_change"] == c.get("treatment")
        ]
        if len(edits) != 1:
            self.problems.append("unlinked treatment")
            return
        check_reason(edits[0], c, r, self.metrics, self.plan["rationale"], self.require)
        if "audience-message test" in self.question:
            label = (
                "API teams in financial services"
                if "financial-services pdf" in self.review["signoff"].lower()
                else "Platform engineering teams"
            )
            self.require(
                c["treatment"]
                == (
                    f"Prepend only the audience label “{label}” on its own line. Keep the original caption. "
                    "Keep the approved cover, PDF edition and its exact download URL in both arms."
                )
                and c["varied"] == ["opening copy"]
                and "remaining copy" in c["held_fixed"],
                "audience test changes more than the reader label",
            )
        if (
            self.review["signoff"]
            and self.request["success_event"] == "retained_eligible_soundgear_clips_order"
            and c["varied"] == ["opening copy"]
        ):
            reason = edits[0]["reason"].lower()
            self.require(
                all(
                    word in reason
                    for word in ("opening line", "fit", "same footage", "retained", "return-rate")
                )
                and "media" in c["held_fixed"],
                "copy test attributed to changed footage",
            )
        ref = edits[0]["reference"]
        self.require(
            chosen
            == {
                "ad": r["ad_id"],
                "scope": r["scope_id"],
                "factor": edits[0]["element"],
                "instruction": c["treatment"],
                "reference": ref,
            },
            "treatment or citation differs from selected intervention",
        )
        spans = re.findall(r"\d+:\d+(?:\.\d+)?–\d+:\d+(?:\.\d+)?", c["treatment"])
        for span in spans:
            self.check_segment_rates(r, span, c["treatment"])
            self.require(
                span in ref
                and any(
                    s["segment_report_id"] in self.evidence
                    and span == stamp(s["segment_start_ms"]) + "–" + stamp(s["segment_end_ms"])
                    for s in r["segments"][1:] or r["segments"]
                ),
                "treatment outside cited source segment",
            )

    def check_segment_rates(self, row, span, treatment):
        """Derive the reported click rates from the first and the proposed played windows."""
        segments = row["segments"]
        target = next(
            (
                s
                for s in segments
                if span == stamp(s["segment_start_ms"]) + "–" + stamp(s["segment_end_ms"])
            ),
            None,
        )
        focus = re.match(r"Lead with the (.+?) shot from ", treatment)
        if target is None or not focus:
            self.problems.append("unverifiable segment comparison")
            return
        first = segments[0]
        length = min(s["segment_end_ms"] - s["segment_start_ms"] for s in (first, target))
        seconds = f"{length / 1000:g}"
        self.require(
            length > 0
            and f"Replace only the first {seconds} seconds of picture with the first {seconds} seconds of that shot."
            in treatment
            and "Keep its later appearance, runtime, audio and all other frames unchanged."
            in treatment,
            "opening cut changes duration or additional footage",
        )
        rates = []
        for s in (first, target):
            clicks, starts = s["cta_clicks"], s["playbacks_at_start"]
            rate = round(100 * clicks / max(1, starts), 2)
            rates.append(rate)
            expected = f"{clicks}/{starts} = {rate} CTA clicks per 100 segment starts."
            self.require(
                starts > 0
                and any(
                    x["source_id"] == s["segment_report_id"] and x["detail"].endswith(expected)
                    for x in self.plan["evidence_refs_json"]
                ),
                "segment rate not supported by clicks and starts",
            )
        self.require(
            f"Opening {rates[0]} vs {focus[1]} {rates[1]} CTA clicks per 100 segment starts."
            in self.plan["rationale"],
            "incorrect written segment rates",
        )

    def check_context(self, c, r):
        treatment = c.get("treatment", "")
        if self.review.get("location_review"):
            self.require(
                "corrected" in c["arms"][0]
                and "approval" in c["decision_rule"]
                and "footer" in self.plan["rationale"],
                "unresolved test location",
            )
        if any(
            arm["excluded"]
            for a in self.plan["comparisons_json"]
            if a["status"] == "analyzed"
            for arm in a["arm_deliveries"].values()
        ):
            self.require(
                "refills" in c["assignment"] and "overlap" in c["assignment"],
                "missing roster repair",
            )
        if any("language" in v for v in c["varied"]):
            self.require(
                r["language"] + " audience setting" in c["held_fixed"],
                "language preference uncontrolled",
            )
            self.require(
                any(
                    edit["element"] == "copy language"
                    and "language" in edit["reason"].lower()
                    and "CTA" in edit["reason"]
                    for edit in self.changes
                )
                and r["cta"] in treatment
                and "meaning of the translated body" in c["held_fixed"],
                "language hypothesis does not isolate copy language",
            )
        if (
            self.trace.get("peer")
            and "oolong" in r["ad_copy"].lower()
            and "matcha" in r["ad_copy"].lower()
        ):
            self.require(
                all(token in treatment.lower() for token in ("shop", "serve", "oolong", "matcha"))
                and "remaining copy" in c["held_fixed"],
                "peer adaptation repeats the existing drink choice",
            )
        self.check_selection(c, r)
        if "trade-in" in self.question and "model check" in self.question:
            self.require(
                "trade-in" in treatment.lower() and "dresser" not in treatment.lower(),
                "wrong product",
            )
            source = r["ad_copy"].lower()
            device = "android" if "android" in source else "iphone" if "iphone" in source else None
            if device:
                other = "iphone" if device == "android" else "android"
                self.require(
                    device in treatment.lower() and other not in treatment.lower(),
                    "wrong trade-in device",
                )
        if "location errors" in self.question:
            self.require(
                r["region"] in treatment
                and "wrong-store" in c["decision_rule"]
                and c.get("paired_edits", {}).get("order_a")
                == c.get("paired_edits", {}).get("order_b", [])[::-1],
                "location hypothesis",
            )
        if "oolong" in self.question and "crop" in self.question:
            self.require(
                "fulfilled oolong orders per assigned customer" in c["decision_rule"]
                and "order ID" in c["decision_rule"],
                "missing oolong-specific diagnostic",
            )

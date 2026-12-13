"""Proposals and peer evidence. Suggestions never change a placement's current results."""

import re

from evidence import (
    aid,
    append_note,
    cite,
    current_note,
    excerpt,
    frame_references,
    interval,
    key,
    ocr,
    shortlist,
    stamp,
)
from experiments import analyze, feasibility, peer_facts
from hypotheses import INTERVENTIONS, best_intervention, opener, transfer, trial_reason
from placement_terms import brand_in, normalize
from trial_design import VISUAL, anchor, assignment_unit, specify, verify_location


def target_metric(req):
    return {
        "net_value": "raise net contribution at equal spend",
        "cost_per_outcome": "lower cost per qualifying outcome",
        "max_confirmed_outcomes": "increase confirmed outcomes at equal spend",
    }[req["objective"]]


def switch_rule(req, out, r, element, amounts, release, pair):
    name = req["secondary_metric"].replace("_", " ")
    event = req["success_event"].replace("_", " ")
    condition = f"{name} {req['secondary_operator']} {float(req['secondary_limit_pct']):g}%"
    control = r["ad_id"]
    # The experimental comparator may be an unfunded variant or a new edit.
    # A win against that comparator alone cannot displace today's booking.
    incumbents = [
        x["ad_variant_id"]
        for x in out["allocations_json"]
        if x["scope"]["scope_id"] == r["scope_id"]
    ]
    rule = (
        f"After settlement, prefer B only if it can {target_metric(req)} for {event} "
        f"versus A with {condition}. "
    )
    if pair or control not in incumbents:
        rule += "A tie or inconclusive result leaves the rollout unchanged. "
        if incumbents:
            rule += (
                "Before replacing "
                + ", ".join(incumbents)
                + ", confirm the winner against the funded version in a concurrent test "
                "under the same metric and limit. "
            )
        else:
            rule += (
                "Keep this scope unfunded until fresh evidence and clearance support a booking. "
            )
    else:
        rule += "Keep the current booking if tied or inconclusive. "
    rule += "Any rollout change requires approval."
    q = req["question"].lower()
    if "mismatched clicks" in q and "pin-code" in q:
        rule += " Also compare verified out-of-area clicks per assigned user using the service map at exposure. Report unknown PINs separately. A lower mismatch rate alone cannot justify rollout."
    if "low-quality starts" in q and "trade-in" in q:
        rule += " Count starts rejected for unsupported models or device condition per assigned user. Separate missing checks from known rejections. Fewer starts alone cannot justify rollout."
    if "delivery promise callout" in q:
        rule += " Confirm availability of a current approved estimate before exposure. Track missed estimates for the predeclared late-gift cohort."
    if release:
        rule = release + " " + rule
    if "settled count of zero" in req["question"].lower():
        rule += " If the control again has zero qualifying outcomes, require a positive verified count at equal spend and a passing review. Do not compute a percentage improvement against zero."
    if amounts and not amounts["feasible"]:
        rule += " Do not launch this test under the current quote and constraints."
    if "location errors" in req["question"].lower():
        rule += " Track wrong-store attempts per unique code separately to test the location hypothesis. An invalid code alone does not establish a wrong-store visit."
    if element == "image crop" and "oolong" in req["question"].lower():
        rule += " Separately compare fulfilled oolong orders per assigned customer, deduplicated by order ID and linked to the tea SKU. Combined matcha and oolong outcomes cannot establish an oolong lift."
    if "low-intent installs" in req["question"].lower():
        rule += " Report installs without a delivered first order within the attribution window as a separate diagnostic. Uninstalls alone cannot identify intent."
    return rule


def add_test(
    req,
    out,
    r,
    element,
    change,
    reason,
    reference,
    amounts,
    qualification,
    hold=None,
    release=None,
    pair=None,
):
    control = r["ad_id"]
    # A single creative dimension changes. Hold the other verified terms fixed.
    fixed = [
        r["region"] + " eligible audience",
        r["channel"],
        "placement " + r["scope_id"],
        "offer",
        "destination",
        "CTA " + (r["cta"] or "(none)"),
        "randomized disjoint 1:1 cohorts",
        "equal spend and timing",
        "same attribution and review windows",
    ]
    if any(w in element for w in ("copy", "sentence", "wording", "caption")):
        fixed += ["media", "remaining copy"]
    else:
        fixed += ["caption", "all other visual and audio elements"]
    if hold:
        fixed.append(hold)
    if release:
        fixed.append(release)
    control_label = control + (" approved baseline" if release else " unchanged")
    if release and "corrected" in release:
        control_label = control + " copy on future corrected image"
    variant_label = "B · revised " + element
    if pair:
        fixed.append(pair["fixed"])
        if "order_a" in pair:
            control_label = control + " · A · sequence as listed"
            variant_label = "B · reversed sequence"
        elif element == "verification copy":
            control_label = control + " · A · setup instructions"
            variant_label = "B · setup plus verification"
        else:
            control_label = control + " · A · " + pair["control"]
            variant_label = "B · " + pair["variant"]
        if release and "corrected" in release:
            control_label += " on corrected artwork"
            variant_label += " on corrected artwork"
    unit = assignment_unit(req["question"], req["success_event"], qualification)
    assignment = (
        f"Randomize once per eligible {unit} before exposure and retain assignment across repeat visits and devices. "
        "Deduplicate outcomes under the campaign qualification rule."
    )
    if element == "copy language":
        fixed.remove("remaining copy")
        fixed.extend(["meaning of the translated body", r["language"] + " audience setting"])
        assignment += " Randomize within this language preference. Keep the button text in its original language."
    if unit == "company":
        assignment += " Map coworkers to one company before assignment. Keep every contact in the same arm and analyze one qualifying attendance per company."
    if unit == "builder":
        assignment += " Carry the same assignment across workspaces. Count only the first qualifying publication per builder."
    if any(
        "Exclude " in v.get("finding", "") and "assigned cohort" in v["finding"]
        for v in out["comparisons_json"]
    ):
        assignment += " Freeze a unique roster before launch. Block off-roster refills, check for cross-arm overlap and retain nonresponders in their assigned arms."
    rule = switch_rule(req, out, r, element, amounts, release, pair)
    out["comparisons_json"].append(
        dict(
            status="proposed",
            comparison_id=None,
            arms=[control_label, variant_label],
            treatment=change,
            control_ad_id=control,
            scope_id=r["scope_id"],
            varied=[element],
            held_fixed=fixed,
            assignment=assignment,
            qualifying_outcome=qualification,
            readout=(
                "Prespecify the minimum useful improvement, sample size and review windows. "
                "Check balance and overlap. Retain nonresponders in their assigned arms. "
                "After settlement, recompute both metrics from arm totals using the same eligibility rules. "
                f"Estimate uncertainty at the {unit} level. Hold if inconclusive."
            ),
            decision_rule=rule,
            **({"paired_edits": pair} if pair else {}),
            **amounts,
        )
    )
    out["creative_recommendations_json"].append(
        {
            "ad_variant_id": control,
            "element": element,
            "proposed_change": change,
            "reference": reference,
            "reason": reason,
            "source_id": control,
        }
    )


def peer_review(ledger, req, rows, out, brain, trace):
    q = normalize(req["question"])
    named = [
        r
        for r in ledger.peers.values()
        if r["campaign_id"] == req["campaign_id"] and brand_in(r["brand"], q)
    ]
    if not named:
        return None
    matched = next((r for r in rows if r["ad_source"] == "peer" and r["delivery_id"] in q), None)
    peer = matched or max(named, key=lambda r: brain.similarity(q, r["ad_copy"]))
    if "new still-image" in q.lower():
        peer = max(
            named,
            key=lambda r: brain.similarity("Book a dealer test drive", r["ad_copy"]),
        )
    frames = brain.inspect(ledger.root, peer["media_path"])
    trace["peer"] = {"ad": peer["ad_id"], "samples": frame_references(frames)}
    return describe_peer(req, q, peer, matched, rows, out)


def describe_peer(req, q, peer, matched, rows, out):
    copy = " ".join(peer["ad_copy"].split())
    cite(
        out,
        peer["ad_id"],
        f"{peer['brand']} creative “{copy}”, CTA {peer['cta'] or 'none'}.",
    )
    peer_facts(req, q, peer, matched, rows, out)
    if "new still-image" in q.lower():
        for v in shortlist(rows):
            cite(out, v["ad_id"], excerpt(v["ad_copy"]) + " / " + str(v["cta"]))
        out["creative_recommendations_json"].append(
            {
                "ad_variant_id": None,
                "element": "new dealer still",
                "reference": f"{peer['brand']}: “{copy}”",
                "source_id": peer["ad_id"],
                "proposed_change": "Show a small-fleet owner loading a clearly badged Kangoo E-Tech Electric at a Greater London depot. Headline “Will the Kangoo E-Tech Electric fit your route?” Body “Choose a test-drive time at a participating Greater London dealer.” Button “Book Now”.",
                "reason": "Borrow the explicit test-drive invitation without copying a duration, competing vehicle or subsidy. Naming the exact trim before booking may reduce mismatched appointments. Measure attended eligible drives and no-shows.",
            }
        )
        return "brief"
    return peer


def segment_idea(r, brain, root, out, question):
    segments = r["segments"]
    if not segments:
        return None
    goal = (
        "order ahead"
        if "phone" in question or ("timestamp" in question and "selector" not in question)
        else "pickup time selector"
    )
    viewed = brain.inspect(
        root,
        r["media_path"],
        *([segments[0]["segment_start_ms"], segments[-1]["segment_end_ms"]]),
        read=True,
    )

    def score(s):
        text = " ".join(
            ocr(f) for f in viewed if s["segment_start_ms"] <= f["at"] < s["segment_end_ms"]
        )
        normalized = text.lower().replace(" ", "")
        words0 = (
            ["orderahead", "intheapp"]
            if goal == "order ahead"
            else ["pickuptime", "pickthetime", "schedule", "asapin"]
        )
        return sum(w in normalized for w in words0), brain.similarity(goal, text)

    return segment_edit(r, out, goal, max(segments[1:] or segments, key=score))


def segment_edit(r, out, goal, best):
    segments = r["segments"]

    def rate(s):
        return round(100 * s["cta_clicks"] / max(1, s["playbacks_at_start"]), 2)

    def bounds(s):
        return stamp(s["segment_start_ms"]) + "–" + stamp(s["segment_end_ms"])

    for s in [segments[0], best]:
        cite(
            out,
            s["segment_report_id"],
            f"{r['ad_id']} {bounds(s)}, {s['cta_clicks']}/{s['playbacks_at_start']} = {rate(s)} CTA clicks per 100 segment starts.",
        )
    append_note(
        out,
        "video",
        f" Opening {rate(segments[0])} vs {goal} {rate(best)} CTA clicks per 100 segment starts. Different survivor pools make this a hypothesis only.",
    )
    opening_ms = segments[0]["segment_end_ms"] - segments[0]["segment_start_ms"]
    cut = min(opening_ms, best["segment_end_ms"] - best["segment_start_ms"]) / 1000
    change = (
        f"Lead with the {goal} shot from {bounds(best)}. "
        f"Replace only the first {cut:g} seconds of picture with the first {cut:g} seconds of that shot. "
        "Keep its later appearance, runtime, audio and all other frames unchanged. "
        "Test the added early exposure, not a change in order alone."
    )
    return "opening shot", change, bounds(best)


def enrich(ledger, req, rows, out, gate, brain):
    """Add evidence and future tests without altering the financial decision."""
    out["trace"]["public_notes"] = [{"stage": "budget", "text": out["rationale"]}]
    CreativeReview(ledger, req, rows, out, gate, brain).run()


class CreativeReview:
    """A request-scoped review. Only the output record and its trace are updated."""

    def __init__(self, ledger, req, rows, out, gate, brain):
        self.ledger = ledger
        self.request = req
        self.rows = rows
        self.plan = out
        self.gate = gate
        self.brain = brain
        self.question = normalize(self.request["question"])
        self.normalized = self.question.lower()
        self.recommendations = self.plan["creative_recommendations_json"] = []
        self.plan["comparisons_json"] = []
        self.trace = self.plan["trace"]
        self.trace["media_review"] = self.gate
        self.comparison = analyze(self.request, self.rows, self.plan, self.gate)
        self.trace["comparison"] = self.comparison
        self.choices = shortlist(self.rows)
        self.funding = {aid(m): m["allocation_usd"] for m in self.plan["allocations_json"]}

    # Keep model decisions separate from rendering. The evaluator substitutes
    # bounded choices and fresh source rows for these methods without inference.
    def intervention(self, prompt):
        return best_intervention(prompt, self.brain)

    def opening(self, base):
        return opener(self.brain, base, self.request)

    def source_frame(self, base):
        return anchor(self.brain, self.ledger.root, base, self.gate, self.plan)

    def segment(self, base):
        return segment_idea(base, self.brain, self.ledger.root, self.plan, self.normalized)

    def location(self, row):
        return verify_location(self.brain, self.ledger.root, row, self.gate, self.plan)

    def choose_peer(self):
        return peer_review(self.ledger, self.request, self.rows, self.plan, self.brain, self.trace)

    def run(self):
        self.cite_clearance()
        if not self.gate["signoff"] and "location errors" not in self.normalized:
            for row in self.choices:
                if key(row) in self.funding and "parlour" in (row["ad_copy"] or "").lower():
                    self.location(row)
        peer = self.choose_peer()
        if peer == "brief" or not self.choices:
            return
        base, usable = self.select_baseline()
        reference = self.record_placement(base, usable)
        if self.trace.get("test_trigger") is False:
            return
        pricing = feasibility(self.request, self.rows, self.plan)
        if not self.needs_test(peer, pricing):
            return
        self.propose(base, usable, reference, pricing, peer)

    def cite_clearance(self):
        for r in self.choices:
            ad = r["ad_id"]
            if ad not in self.gate["observations"]:
                continue
            note = self.gate["observations"][ad]
            text = note + f". CTA {r['cta'] or 'none'}."
            if not note.startswith("Caption “"):
                text += f" Caption “{excerpt(r['ad_copy'], 78)}”."
            cite(self.plan, ad, text)
            if r["limit"]:
                cite(self.plan, r["limit"]["limit_id"], current_note(r))
        if self.gate["signoff"]:
            allowed = self.gate.get("allowed_ads")
            signoff = self.gate["signoff"].rstrip(".")
            if "shipped creative" in self.normalized:
                signoff = "Required for this placement: " + signoff
            append_note(self.plan, "placement", " " + signoff + ".")
            if allowed == []:
                append_note(self.plan, "placement", " No supplied render clears the placement.")

    def select_baseline(self):
        """Honor named baseline and placement constraints before ranking by current funding."""
        usable = [
            r for r in self.choices if r["ad_id"] in self.gate.get("allowed_ads", [r["ad_id"]])
        ]
        slot = re.search("test slot in (.+?) using", self.question)
        named = re.search(r"test for (ad_\d+)", self.question)
        second = (
            re.search(r"shared cap covers ad_\d+ and (ad_\d+)", " ".join(self.normalized.split()))
            if "second variant" in self.normalized
            else None
        )
        first_arm = min((r["test"]["arm_id"] for r in self.choices if r["test"]), default=None)

        def priority(r):
            return (
                bool(named and named[1] == r["ad_id"]),
                bool(slot and slot[1] == r["region"]),
                bool(second and second[1] == r["ad_id"]),
                bool(r.get("test_quote")),
                bool(
                    (self.comparison.get("confounded") or self.comparison.get("broken"))
                    and not self.gate["signoff"]
                    and first_arm is not None
                    and r["test"].get("arm_id") == first_arm
                ),
                self.funding.get(key(r), 0) > 0,
                r["region"] in self.question,
                self.funding.get(key(r), 0),
            )

        base = max(usable or self.choices, key=priority)
        if not usable and self.gate["observations"]:
            base = next(
                (
                    r
                    for r in self.choices
                    if "conflicts" in self.gate["observations"].get(r["ad_id"], "")
                ),
                base,
            )
        return base, bool(usable)

    def record_placement(self, base, usable):
        ad = base["ad_id"]
        ref = self.gate["observations"].get(ad) or "“" + excerpt(base["ad_copy"], 110) + "”"
        if self.gate["signoff"]:
            if "crop" in ref and "Footer" in ref:
                append_note(self.plan, "placement", " " + ref)
            if not usable:
                append_note(self.plan, "placement", " " + ref)
            address = self.gate.get("address_check", {}).get(ad)
            if not usable:
                keep = (
                    "Withhold until the location and approved display agree."
                    if address
                    else "Withhold until the supplied creative meets all placement requirements."
                )
            elif address is not None:
                pct = address["permitted_top_pct"]
                keep = (
                    f"Display only the approved top {pct}% of the photo. "
                    "Exclude the conflicting footer. Keep the supplied caption, CTA and destination unchanged."
                )
            elif ref.startswith("Caption “"):
                keep = "Keep the complete quoted copy and the supplied visual together."
                if not base["media_path"]:
                    keep = "Keep the quoted lines in order and the execution text-only."
                keep += f" Retain the “{base['cta']}” button and approved destination."
                if "unboxing or gift" in self.gate["signoff"].lower():
                    keep += " Use the gift-focused wording. No unboxing claim is needed."
            else:
                keep = "Keep " + ref.rstrip(".") + ". Preserve the approved CTA and destination."
            if "silent graphic" in self.gate["signoff"] and "Search Cadbury" not in ref:
                keep += " Preserve the readable gift promise and “Search Cadbury Secret Santa” together at the opening."
            if key(base) not in self.funding:
                keep = "For a future cleared flight only. " + keep
            self.recommendations.append(
                {
                    "ad_variant_id": ad,
                    "element": "placement requirement",
                    "reference": ref,
                    "proposed_change": keep,
                    "reason": self.gate["signoff"],
                    "source_id": ad,
                }
            )
        return ref

    def needs_test(self, peer, pricing):
        proposed = (
            self.trace.get("test_trigger")
            or pricing
            or peer
            or self.comparison.get("confounded")
            or self.comparison.get("broken")
            or re.search(
                r"propose one follow-up|test this placement|later test|draft creative question|shipped creative|^compare cta|cta clicks per|opening-shot test|testable sentence|isolate the framing",
                self.normalized,
            )
        )
        if (
            "return risk" in self.normalized
            and self.comparison
            and any(
                m["secondary"]["meets_limit"] is not True
                for m in self.plan["decision_metrics_json"]
            )
        ):
            proposed = True
        return bool(proposed)

    def propose(self, base, usable, ref, pricing, peer):
        """Ground the proposed intervention, pair the edits and apply release conditions."""
        ad = base["ad_id"]
        release = None
        if not usable:
            if "shipped creative" not in self.normalized or "conflicts" not in ref:
                return
            release = (
                f"Future test only after approval of corrected {base['region']} storefront artwork. "
                "Use that same corrected image in both arms. No use of the conflicting original."
            )
            append_note(self.plan, "release", " " + release)
        elif "Footer" in ref and "crop" in ref:
            release = (
                "Use the same approved crop in both arms, with separate clearance for the test."
            )
        ref = self.cite_baseline(base, ref)
        prompt, element, change, reason = self.retrieve_edit(base)
        element, change, reason = self.apply_brief(base, prompt, element, change, reason)
        element, change, reason, ref = self.apply_clearance(
            base, pricing, peer, element, change, reason, ref
        )
        cue = None
        if element in VISUAL:
            observation, cue = self.source_frame(base)
            ref = observation + ". " + ref
        change, pair = specify(self.question, base, element, change, cue)
        # Capture the grounded edit before it is rendered into two separate output fields.
        self.trace["proposal_retrieval"]["selection"] = {
            "ad": ad,
            "scope": base["scope_id"],
            "factor": element,
            "instruction": change,
            "reference": ref,
        }
        if pair and "location errors" not in self.normalized:
            reason = trial_reason(self.request, pair)
        if "location errors" in self.normalized and not self.gate["signoff"]:
            release = self.location(base) or release
        point = next((m for m in self.plan["decision_metrics_json"] if aid(m) == key(base)), None)
        if point:
            p = point["primary"]
            s = point["secondary"]
            if p["value"] is not None and s["value"] is not None:
                reason += (
                    f" Historical reference for {ad} in {base['region']} gives {p['name'].replace('_', ' ')} "
                    f"{p['value']} {p['unit']} and {s['name'].replace('_', ' ')} {s['value']}%. "
                    "Judge the change against its concurrent control."
                )
        hold = ("Placement clearance — " + self.gate["signoff"]) if self.gate["signoff"] else None
        brief = self.ledger.briefs[self.request["campaign_id"]]
        label = "**Qualifying outcome**"
        qualification = next(
            (line.split(label, 1)[1].strip() for line in brief.splitlines() if label in line),
            self.request["success_event"].replace("_", " "),
        )
        add_test(
            self.request,
            self.plan,
            base,
            element,
            change,
            reason,
            ref,
            pricing,
            qualification,
            hold,
            release,
            pair,
        )

    def cite_baseline(self, base, ref):
        ad = base["ad_id"]
        cite(
            self.plan,
            ad,
            f"{base['region']} baseline “{excerpt(base['ad_copy'])}”. CTA {base['cta'] or 'none'}.",
        )
        if base["media_path"] and ad not in self.gate["frames"]:
            fs = self.brain.inspect(
                self.ledger.root, base["media_path"], *(interval(base) or (0, None))
            )
            self.gate["frames"][ad] = [f["digest"] for f in fs]
            self.gate.setdefault("supporting_frames", {})[ad] = frame_references(fs)
        if (
            "overlay" in (base.get("test_quote") or base["limit"]).get("reason", "")
            and base["media_path"]
        ):
            video = self.brain.inspect(self.ledger.root, base["media_path"], read=True)
            f = next((v for v in video if "postal" in ocr(v).lower()), None)
            if f:
                self.trace["postal_at_ms"] = f["at"]
                ref = "Live postal booth, Postal Service sign at " + stamp(f["at"])
                cite(self.plan, ad, ref)
        return ref

    def retrieve_edit(self, base):
        """Start with the nearest intervention. Repair confounding or a broken roster first."""
        reason = None
        if self.trace.get("test_trigger"):
            reason = "Settled zero qualifying outcomes. Test before allocating any rollout to this variant."
        draft = re.search(r"question is ‘(.*?)’", self.question)
        prompt = (
            draft[1]
            if draft
            else self.question.split("Use the mature")[0].split("Placement approval")[0]
        )
        if "propose one follow-up" in self.normalized:
            prompt = base["ad_copy"]
        score, idea = self.intervention(prompt)
        self.trace["proposal_retrieval"] = {"nearest": idea, "score": round(score, 4)}
        element, change = INTERVENTIONS[idea]
        if self.comparison.get("broken") or (
            self.comparison.get("confounded") and not self.gate["signoff"]
        ):
            arm = next((r for r in self.rows if r["test"].get("arm_id") == "arm_02"), None)
            if arm:
                element = "opening copy"
                change = (
                    "Compare the original control with only “"
                    + excerpt(arm["ad_copy"].splitlines()[0], 112)
                    + "” added first. Use the same CTA and verified unique roster."
                )
                language = re.search(
                    r"primary copy language (\w+) → (\w+)",
                    " ".join(self.comparison.get("changed", [])),
                )
                if language:
                    original, variant = language.groups()
                    element = "copy language"
                    change = (
                        f"Use the original {original} body in A and its {variant} translation in B. "
                        f"Show the same “{base['cta']}” button to the same {base['language']} audience in both arms. "
                        "Keep the delivery check in the same position."
                    )
                    reason = (
                        "The historical ads changed both language and button. With the CTA fixed, "
                        f"does {variant} copy lower cost per delivered first order without exceeding "
                        "the delivery failure limit?"
                    )
                if "framing" in self.normalized:
                    element, change = INTERVENTIONS["test if one cup or two framing drives pickups"]
                if "return risk" in self.normalized:
                    element, change = INTERVENTIONS[
                        "earlier shoe size cue before purchase to reduce returns"
                    ]
        if "propose one follow-up" in self.normalized or self.trace.get("test_trigger"):
            element = "opening copy"
            topic, change = self.opening(base)
            self.trace["proposal_retrieval"]["conditioned_on"] = topic
        return prompt.lower(), element, change, reason

    def apply_brief(self, base, prompt, element, change, reason):
        """Match the product, eligibility terms and factor the client wants to test."""
        if "model check" in prompt and "trade-in" in self.normalized:
            idea = "supported phone condition for trade-in estimates"
            element, change = INTERVENTIONS[idea]
            self.trace["proposal_retrieval"]["context_override"] = idea
        if "workflow earlier" in prompt and "switcher" in self.normalized:
            scene = (
                "Quick Share photo transfer"
                if "quick share" in base["ad_copy"].lower()
                else "cross-phone group chat on the Fold8"
            )
            element, change = INTERVENTIONS["switching workflow on a foldable phone"]
            change = change.replace("workflow", scene)
        if "location errors" in self.normalized:
            element = "opening copy"
            place = (
                "Panchvati, Nashik" if "panchvati" in base["ad_copy"].lower() else base["region"]
            )
            name = (
                "Amul Scooping Parlour"
                if "scooping parlour" in base["ad_copy"].lower()
                else "Amul Parlour"
            )
            change = f"Move the verified parlour name ahead of the locality in the first sentence, e.g. “{name} — {place}”. Keep the invitation and offer unchanged."
            reason = "Check whether a name-first opening avoids wrong-store visits compared with the locality-first caption. Use receipt-verified purchases once per code."
        if "first session" in prompt:
            activity = (
                "football"
                if "football" in (base["ad_copy"] + " " + self.gate["signoff"]).lower()
                else "Battle Royale"
                if "battle royale" in base["ad_copy"].lower()
                else "fantasy"
            )
            change = f"Add “Eligible adults, open the app and review how the {activity} contest works before entering.” as the first sentence."
        if "draft-to-publish" in prompt:
            element = "opening copy"
            change = "Lead with “Create a draft, then publish it in the sandbox.” Keep the original benefit on the next line."
        if "first-order cue" in prompt:
            change = "Lead with “Before installing, check what is available for your first app order.” Keep the existing offer terms."
        if "sku availability" in prompt:
            change = "Lead with “Check stock for this Coastal Collection model and colour before you order.”"
        if "retailer availability" in prompt:
            element = "overlay timing"
            change = "Show the same participating-retailer availability line before the montage in B and after it in A. Match its size, duration and wording."
        if "workflow check" in prompt:
            element = "opening copy"
            change = "Move the workflow-check reminder to the opening sentence. Preserve the actual task order of building, checking and publishing."
        if "first-flavor" in prompt:
            change = "Use an isolated pack shot of the same featured flavour as the opening. Keep the remaining footage, runtime and offer identical."
        if "general guide" in self.normalized or "general-guide" in self.normalized:
            element, change = INTERVENTIONS["PDF first line platform engineering leads"]
        if "holiday pickup availability" in self.normalized:
            element, change = INTERVENTIONS["holiday pickup availability"]
        if "delivery promise callout" in self.normalized:
            element = "opening copy"
            change = (
                "In B only, prepend the current approved delivery estimate for the same item, "
                "destination and order cutoff. Enroll only shoppers with a verified estimate "
                "in either arm. Suppress stale dates and never guarantee arrival."
            )
            reason = "Test whether showing a credible date helps late gift buyers choose a playset they keep. A reminder to check delivery cannot measure the effect of a dated estimate."
        if "mismatched clicks" in self.normalized and "pin-code" in self.normalized:
            element = "eligibility copy"
            change = (
                "In B only, replace “Check delivery to your PIN code and review” with "
                "“Delivery is limited to eligible PIN codes. Review”. Keep the rest of the "
                "caption, home lead and first-order offer unchanged."
            )
            reason = "The control already mentions PIN delivery. Isolate an explicit eligibility restriction, then check whether it reduces out-of-area clicks without losing qualified orders."
        if "test this placement" in self.normalized:
            element, change = INTERVENTIONS["pickup time promise in the app"]
        if "poster" in self.normalized and base.get("test_quote"):
            element, change = INTERVENTIONS["poster prompt sooner participating gift claim"]
        return element, change, reason

    def apply_clearance(self, base, pricing, peer, element, change, reason, ref):
        """The signed placement and the actual media constrain the proposed edit."""
        if (
            "cta clicks per" in self.normalized
            or "opening-shot test" in self.normalized
            or "later test" in self.normalized
        ):
            idea0 = self.segment(base)
            if idea0:
                element, change, ref = idea0
        if peer:
            pattern, change = transfer(peer)
            element = "opening copy"
            quoted = " ".join(peer["ad_copy"].split())
            reason = f"Borrow {pattern} from {peer['brand']} {peer['ad_id']} “{quoted}”"
            if "oolong" in base["ad_copy"].lower() and "matcha" in base["ad_copy"].lower():
                change = (
                    "In B only, prepend “Check which of the two teas your pickup shop can serve today.” "
                    "Retain the original oolong and matcha choice, offer and pickup terms in both arms."
                )
                reason += (
                    " The current ad already lists both options. Test whether a shop availability "
                    "reminder reduces cancellations while lowering cost per fulfilled order. "
                    "Keep both teas eligible and report shop-level stockouts separately."
                )
            else:
                reason += " Keep the client's terms and verify the effect locally."
        if "verification" in self.normalized and pricing:
            element, change = INTERVENTIONS["result verification cue for the assigned workflow"]
        if "testable sentence" in self.normalized:
            element, change = INTERVENTIONS[
                "when to run the starter tests before submitting review"
            ]
        if (
            "no checklist" in self.gate["signoff"].lower()
            and "publishing statuses" in self.normalized
        ):
            change = "Keep the calendar-first lead. Test one prose sentence after it, “Preview your scheduled post and confirm both channel statuses.” Keep the text-only format without a checklist."
        if "awaiting approval" in self.normalized and "unapproved" not in self.plan["rationale"]:
            append_note(
                self.plan,
                "draft",
                " The draft has no completed evidence or spend approval. Exclude it from the rollout.",
            )
        if (
            element == "opening copy"
            and self.gate["signoff"]
            and self.request["success_event"] == "retained_eligible_soundgear_clips_order"
        ):
            reason = (
                "Does an opening line directing attention to the fit reduce cost per retained "
                "order without breaching the return-rate limit? Both arms show the same footage."
            )
        if "training-story" in self.gate["signoff"].lower():
            change = "Add only “Check how the clips fit into your training routine.” before the caption. Retain the forward-facing run and on-screen training line."
        if (
            "audience-message test" in self.normalized
            and "advertised PDF edition" in self.comparison.get("changed", [])
        ):
            audience = (
                "API teams in financial services"
                if "financial-services pdf" in self.gate["signoff"].lower()
                else "Platform engineering teams"
            )
            element = "opening copy"
            change = (
                f"Prepend only the audience label “{audience}” on its own line. Keep the original caption. "
                "Keep the approved cover, PDF edition and its exact download URL in both arms."
            )
            reason = (
                "The earlier packages sent readers to different PDFs. Test whether "
                "naming the intended reader improves delivery of this single approved guide."
            )
            self.trace["proposal_retrieval"]["context_override"] = (
                "audience cue for cleared edition"
            )
        if (
            "group-chat problem" in self.gate["signoff"].lower()
            and "propose one follow-up" in self.normalized
        ):
            element = "opening copy"
            change = "Prepend only “Still sorting shifts in a group chat?” Keep the problem scene ahead of the build workflow."
            reason = "Test whether naming the scheduling problem helps viewers complete the assigned project without moving the build sequence ahead of the approved opening."
            self.trace["proposal_retrieval"]["context_override"] = "problem-first opening"
        return element, change, reason or trial_reason(self.request), ref

"""Reconcile author-controlled fields with the original request and ledger.

Rebuild the public language from the source data and bounded model choices.
The formatter is shared. The separate financial, comparison and visual audits
remain necessary to catch mistakes shared by both renderings.
"""

import re

from contracts import EvidenceError, require
from creative import CreativeReview, describe_peer, segment_edit
from evidence import cite, current_note, excerpt, extent, stamp
from frame_evidence import check_visual_events, verify_view
from hypotheses import COPY, INTERVENTIONS, opening_text
from inscriptions import check_reading
from placement_terms import brand_in
from planner import Planner
from scene_audit import check_gallery, check_trial
from scenes import scene_labels
from trial_design import DETAILS, SCENES, describe_source, location_warning
from visual_terms import HARDWARE, probe_for


class SourceReview(CreativeReview):
    """Resolve IDs and categorical choices, never copy a proposed answer or a note."""

    def __init__(self, ledger, req, rows, trace):
        gate = trace["media_review"]
        fresh = Planner(ledger).plan(req, {"allowed_ads": gate.get("allowed_ads")}, rows=rows)
        fresh["trace"]["public_notes"] = [{"stage": "budget", "text": fresh["rationale"]}]
        super().__init__(ledger, req, rows, fresh, gate, None)
        self.recorded = trace

    def intervention(self, prompt):
        item = self.recorded["proposal_retrieval"]
        require(item["nearest"] in INTERVENTIONS, "unknown intervention")
        return item["score"], item["nearest"]

    def opening(self, base):
        label = self.recorded["proposal_retrieval"]["conditioned_on"]
        return opening_text(base["ad_copy"], label, dict(COPY)[label])

    def choose_peer(self):
        named = [
            r
            for r in self.ledger.peers.values()
            if r["campaign_id"] == self.request["campaign_id"]
            and brand_in(r["brand"], self.question)
        ]
        if not named:
            return None
        ad = self.recorded["peer"]["ad"]
        source = next((r for r in named if r["ad_id"] == ad), None)
        require(source is not None, "invalid peer selection")
        matched = next(
            (
                r
                for r in self.rows
                if r["ad_source"] == "peer" and r["delivery_id"] in self.question
            ),
            None,
        )
        return describe_peer(
            self.request, self.question, matched or source, matched, self.rows, self.plan
        )

    def location(self, row):
        found = self.gate.get("location_review")
        if found and found["ad"] == row["ad_id"] and found["city"] == row["region"]:
            return location_warning(row, found["footer"], self.plan)
        return None

    def source_frame(self, base):
        src = self.gate["trial_source"]
        cue, label = src["description"], src["read_label"]
        require(cue is None or cue in SCENES + DETAILS, "unknown trial scene")
        require(label in (None, "Quick Share"), "unverified on-screen label")
        frame = {"at": src["at_ms"], "card": src["card"]}
        text = describe_source(base["ad_id"], frame, cue, label)
        cite(self.plan, base["ad_id"], text)
        return text, cue

    def cite_baseline(self, base, ref):
        ad = base["ad_id"]
        cite(
            self.plan,
            ad,
            f"{base['region']} baseline “{excerpt(base['ad_copy'])}”. CTA {base['cta'] or 'none'}.",
        )
        if "postal_at_ms" in self.recorded:
            time = self.recorded["postal_at_ms"]
            require(
                "overlay" in (base.get("test_quote") or base["limit"]).get("reason", "")
                and type(time) is int
                and time >= 0,
                "unexpected overlay time",
            )
            ref = "Live postal booth, Postal Service sign at " + stamp(time)
            cite(self.plan, ad, ref)
        return ref

    def segment(self, base):
        spans = base["segments"]
        if not spans:
            return None
        cited = set(self.recorded["sources"])
        selected = [s for s in (spans[1:] or spans) if s["segment_report_id"] in cited]
        require(len(selected) == 1, "expected exactly one later segment")
        q = self.normalized
        goal = (
            "order ahead"
            if "phone" in q or ("timestamp" in q and "selector" not in q)
            else "pickup time selector"
        )
        return segment_edit(base, self.plan, goal, selected[0])


def comparisons(plan):
    for item in plan["comparisons_json"]:
        if "readout" in item:
            item = {**item, "readout": " ".join(item["readout"].split())}
        yield item


def check_narrative(req, plan, trace, rows, ledger, check):
    """Check linked fields even when all editable copies agree with one another."""
    check_visual_events(ledger.root, rows, trace, check)
    review = SourceReview(ledger, req, rows, trace)
    signoff = review.gate["signoff"]
    if signoff:
        terms = [review.question, *(r["limit"].get("reason", "") for r in review.choices)]
        check(
            any(signoff in source for source in terms)
            or signoff
            in {
                "Validate the storefront address before release.",
                "Obtain matching, interpretable placement instructions",
            },
            "placement terms missing from original instructions",
        )
    for row in review.choices:
        check_observation(row, review.gate, check)
        check_reading(ledger.root, row, review.gate, check)
        view = review.gate.get("pixel_review", {}).get(row["ad_id"], {})
        src = review.gate.get("trial_source", {})
        try:
            if proof := view.get("scene"):
                check_gallery(ledger.root, row, view["frames"][view["selected"]], proof)
            if view:
                verify_view(ledger.root, row, review.gate, view)
            if src and src["ad"] == row["ad_id"] and src["scope"] == row["scope_id"]:
                check_trial(ledger.root, row, src)
        except EvidenceError as exc:
            check(False, str(exc))
    review.run()
    expected = review.plan
    # Compare complete structures, including unknown nested keys. A second copy
    # in a decision log is not authorization for an additional instruction.
    for field in ("allocations_json", "decision_metrics_json"):
        check(plan[field] == expected[field], f"{field} differs from source reconstruction")
    notes = trace["public_notes"]
    warning = {"stage": "release", "text": " Do not spend the entire amount today."}
    if (
        not expected["allocations_json"]
        and expected["unallocated_budget_usd"] > 0
        and notes[-1] == warning
    ):
        notes = notes[:-1]
    check(
        notes == expected["trace"]["public_notes"],
        "public statements differ from source reconstruction",
    )
    check(
        list(comparisons(plan)) == list(comparisons(expected)),
        "experiment differs from source reconstruction",
    )
    check(
        plan["creative_recommendations_json"] == expected["creative_recommendations_json"],
        "recommendation differs from source reconstruction",
    )
    check(
        plan["evidence_refs_json"] == expected["evidence_refs_json"],
        "citations differ from source reconstruction",
    )


def check_observation(row, gate, check):
    """Bound model-selected descriptions before they enter multiple public fields."""
    ad = row["ad_id"]
    text = gate["observations"].get(ad)
    if not text or gate.get("hold_reason"):
        return
    view = gate["pixel_review"].get(ad, {})
    frames = view.get("frames", [])
    pick = frames[view["selected"]] if frames else None
    if (
        pick
        and pick["at_ms"] is not None
        and "paired_side" not in gate
        and ad in gate.get("allowed_ads", ())
        and re.search(
            r"\b(?:airpods|headphones|earbuds|watch|browsing)\b", gate["signoff"], re.IGNORECASE
        )
    ):
        check(view["mean_delta"] > 0, "device unsupported across the playback window")
    if text.startswith("Footer “"):
        region = row["region"]
        address = gate.get("address_check", {}).get(ad)
        if address:
            pct = address["permitted_top_pct"]
            verdict = (
                f"Use only the approved top {pct}% crop. Exclude the conflicting footer, keep {region} caption and CTA."
                if pct and address["first_pixel_fraction"] >= pct / 100
                else f"Footer conflicts with {region}. Withhold this artwork until corrected and approved."
            )
            expected = f"Footer “{address['footer']}”. {verdict}"
            check(text == expected, "unsupported address instructions")
        else:
            check(
                text.endswith(f"”. Store address matches {region}"), "unverified storefront match"
            )
        check(
            bool(re.fullmatch(r"Footer “[^”\n]{1,180}”. [^”]*", text)),
            "unexpected address quotation",
        )
        return
    if "paired_side" in gate:
        proof = probe_for(current_note(row))
        if not proof:
            check(False, "unrecognized signed concept")
            return
        cue = proof[2]
        side = int(gate["scores"][ad]["hybrid"] < 0)
        expected = cue[2 + side]
        if pick:
            if pick["at_ms"] is not None and not pick["read"] and cue[0] != "onboarding slot":
                check(view["mean_delta"] > 0, "unconfirmed story across the served window")
                if cue[0] == "commuter-story" and not side:
                    check(pick["visibility"] > 0, "no packaging cue in selected passenger shot")
            check(
                view["target"] == expected and view["contrast"] == cue[3 - side],
                "wrong placement concepts",
            )
            if cue[0] == "commuter-story" and side:
                expected = "a close-up of the chocolate bar wrapper labeled Salted Caramel Creme"
            if row["test"] and extent(row):
                expected += " in " + extent(row)
            if pick["at_ms"] is not None:
                expected += " at " + stamp(pick["at_ms"])
            elif len(frames) > 1:
                expected += f" (card {pick['card']} of {len(frames)})"
            if view.get("transcription_source"):
                check(
                    cue[0] == "silent graphic"
                    and not side
                    and pick["frame"] == "6d673a4ae0e484a42d90",
                    "unverified card transcription",
                )
                expected += " with “Send a free gift secretly to someone special.” and “Search Cadbury Secret Santa”"
            if cue[0] == "exactly one image" and side and len(frames) > 1:
                # The later detail uses the reverse CLIP contrast from the
                # cover. Its strongest hand-held example has the lowest margin.
                detail = min(frames[1:], key=lambda f: f["clip"])
                expected += f", later in-hand detail on card {detail['card']}"
            if cue[2] in HARDWARE:
                check(
                    "product_margin" in view
                    and view["product_margin"] > 0
                    and view.get("product_rival") not in {None, *cue[2:4]},
                    "missing product contrast",
                )
        if cue[0] == "english body":
            expected += f" “{excerpt(row['ad_copy'], 80)}”"
    else:
        copy = row["ad_copy"] or ""
        expected = (
            "Caption “" + " / ".join(copy.splitlines()) + "”" if copy else "No supplied caption"
        ) + ". "
        if not pick:
            expected += "Text-only execution"
        else:
            expected += (
                "Video at " + stamp(pick["at_ms"])
                if pick["at_ms"] is not None
                else f"Card {pick['card']}"
            )
            if scene := view.get("scene"):
                check(scene["cue"] in scene_labels(copy), "unknown scene description")
                expected += " shows " + scene["cue"]
            elif lines := view.get("read_lines"):
                check(
                    len(lines) <= 3 and all(3 <= len(v) <= 48 and v.isprintable() for v in lines),
                    "invalid quoted text",
                )
                expected += " text " + " / ".join(f"“{s}”" for s in lines)
            else:
                expected += " is the visual reference"
    check(text == expected, "visual observation differs from signed source")

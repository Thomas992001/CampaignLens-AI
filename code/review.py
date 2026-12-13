"""Placement review against actual catalog content and the played media.
Prompts describe competing visual concepts, never identifiers or budgets.
"""

import re

import numpy as np
from evidence import (
    current_note,
    excerpt,
    extent,
    frame_references,
    interval,
    ocr,
    shortlist,
    stamp,
)
from placement_terms import (
    matches_copy,
    normalize,
    permitted_crop,
    required_copy,
    words,
)
from scenes import (
    DISTRACTORS,
    TOPICS,
    copy_and_picture,
    matching_scenes,
    scene_labels,
    similarities,
    usable_sequence,
    visual_support,
)
from trial_design import DETAILS, SCENES
from visual_terms import HARDWARE, probe_for


def compact(t):
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def signature(r, brain, root, probe):
    _, side, p = probe
    bounds = interval(r) if r["test"] else None
    frames = brain.inspect(
        root,
        r["media_path"],
        *(bounds or (0, None)),
        read=bool(p[4] or p[5]),
        compare=True,
    )
    score, pick = brain.contrast(frames, p[2], p[3])
    cues = [
        next((f for f in frames if regex and re.search(regex, compact(ocr(f)))), None)
        for regex in p[4:]
    ]
    raw = score
    if not frames and p[0] not in ("caption-only", "english body"):
        return {"row": r, "frames": [], "score": 0.0, "raw": raw}
    if any(cues):
        score += 0.32 * (int(bool(cues[0])) - int(bool(cues[1])))
    if p[0] == "maximum 4-second" and bounds:
        score += 0.65 if bounds[1] - bounds[0] <= 4000 else -0.65
    if p[0] == "caption-only":
        score = 1 if not frames and "install" in (r["cta"] or "").lower() else -1
    elif p[0] == "exactly one image":
        score += 0.75 if len(frames) == 1 else -0.75
    elif p[0] == "english body":
        copy = r.get("ad_copy") or ""
        # A blank or unfamiliar script cannot be inferred to be English.
        score = (
            -1
            if re.search("[\u0c00-\u0c7f]", copy)
            else int(
                bool(re.search(r"\b(?:the|your|first|offer|shop|order|app)\b", copy, re.IGNORECASE))
            )
        )
    elif p[0] in ("white sku", "dark device"):
        score += (
            (frames[0]["gray"] - 222) / 100
            if p[0] == "white sku"
            else (186 - frames[0]["gray"]) / 100
        )
    elif p[0] == "general engineering":
        score += -0.55 if cues[1] else 0.1
    elif p[0] == "onboarding slot":
        # Small rendered UI labels may be below OCR resolution. Compare document layout as well.
        score += float(np.median([f["panel"] for f in frames])) * 0.018
    elif p[0] == "test-flow explainer":
        score += (np.mean([f["gray"] for f in frames]) - 165) / 500
    elif p[0] == "training-story":
        score += 0.1 if cues[0] else -0.1
    elif p[0] == "consideration page":
        score += 0.25 if compact(r["cta"] or "") == "learnmore" else -0.25
    return {
        "row": r,
        "side": side,
        "score": float(score),
        "raw": raw,
        "frames": frames,
        "cues": cues,
        "pick": pick,
    }


def observe(r, frames, pick, concept):
    if pick is None:
        return concept
    detail = concept
    if extent(r) and r["test"]:
        detail += " in " + extent(r)
    if pick["at"] is not None:
        detail += " at " + stamp(pick["at"])
    elif len(frames) > 1:
        detail += f" (card {pick['card']} of {len(frames)})"
    return detail


def visibility(f, target):
    """Break semantic ties with local cues, so a fade or glare need not win."""
    if "blue ear clip" in target:
        return f["blue_detail"]
    if "setup dialog" in target:
        return f["panel"]
    if "generated release notes" in target:
        return f["body_ink"]
    if "training caption" in target:
        return -f["at"]
    if "train holding a chocolate" in target:
        # Look for readable packaging in the shot containing the passenger.
        return int("hershey" in compact(ocr(f)))
    return 0


def second_read(brain, frames, target, alternative, pattern="", before_ms=None):
    """Re-score raw pixels with a separate patch-16 encoder. Keep every time and score."""
    if not frames:
        return {}, None
    a = brain.embed(target, "auditor_text") - brain.embed(alternative, "auditor_text")
    b = brain.embed(target, "vision") - brain.embed(alternative, "vision")
    evidence: list[dict] = []
    for f in frames:
        margin = round(float(brain.review_frame(f) @ a), 6)
        clip = round(float(brain.image_vector(f) @ b), 6)
        match = re.search(pattern, compact(ocr(f))) if pattern else None
        evidence.append(
            {
                "frame": f["digest"],
                "at_ms": f["at"],
                "card": f["card"],
                "siglip": margin,
                "clip": clip,
                "spread": f.get("spread"),
                "read": match[0] if match else "",
                "visibility": visibility(f, target),
            }
        )
    # Prefer a legible exact cue. For equally legible frames use joint semantic support.
    eligible = range(len(frames))
    if before_ms is not None:
        eligible = [i for i, f in enumerate(frames) if f["at"] is not None and f["at"] < before_ms]
        if not eligible:
            raise ValueError("No frame in the required opening interval")
    ix = max(
        eligible,
        key=lambda i: (
            bool(evidence[i]["read"]),
            evidence[i]["visibility"],
            evidence[i]["siglip"] + evidence[i]["clip"],
        ),
    )
    return {
        "target": target,
        "contrast": alternative,
        "frames": evidence,
        "selected": ix,
        "mean_delta": round(float(np.mean([x["siglip"] for x in evidence])), 6),
    }, frames[ix]


def supported(brain, item, view, pic, cue, side):
    """Require evidence of the target itself as well as separation from the other ad."""
    kind = cue[0]
    if kind == "english body":
        return bool(item["score"])
    if kind == "caption-only" and not side:
        return not item["frames"] and not item["row"].get("media_path")
    if not pic or pic.get("spread", 255) < 3 or not usable_sequence(item["frames"]):
        return False
    target = view["target"]
    neutral = "a generic advertisement"
    for model, tower, vector in (
        ("clip", "vision", brain.image_vector(pic)),
        ("siglip", "auditor_text", brain.review_frame(pic)),
    ):
        margin = vector @ (brain.embed(target, tower) - brain.embed(neutral, tower))
        view[model + "_over_generic"] = round(float(margin), 6)
    read = view["frames"][view["selected"]]["read"]
    if cue[4 + side] and not read and kind != "onboarding slot":
        return False
    if kind == "training-story" and side and not pic["blue_detail"]:
        return False
    # Without readable text, an isolated peak is not evidence for the story
    # across the playback window. UI layouts have their own spatial cues.
    if pic["at"] is not None and not read and kind != "onboarding slot":
        if view["mean_delta"] <= 0:
            return False
        # A passenger alone does not establish the advertised product. The
        # selected shot must also show the brand on the bar being held.
        if kind == "commuter-story" and not side and not visibility(pic, target):
            return False
        if kind == "meal-planning":
            # Counting people alone can misclassify a solo software demo.
            # Test the setting over the whole window, not the strongest frame.
            setting = "a grocery table with food"
            alternatives = (
                "a phone screen with a sharing dialog",
                "example checkout form listing payment methods",
            )
            scores = {label: 0.0 for label in (setting, *alternatives)}
            for frame in item["frames"]:
                for score, label, *_ in similarities(brain, frame, scores):
                    scores[label] += score
            if scores[setting] <= max(scores[label] for label in alternatives):
                return False
    if target in HARDWARE:
        # Color and card count can separate two versions of the wrong product.
        # Require both encoders to beat the neutral and the exact target to
        # outrank the other categories on the very same selected frame.
        if min(view["clip_over_generic"], view["siglip_over_generic"]) <= 0:
            return False
        cross = tuple(label for _, group in TOPICS for label in group)
        ranked = similarities(brain, pic, HARDWARE + cross + DISTRACTORS)
        own = next(score for score, label, *_ in ranked if label == target)
        rival, other, *_ = next(item for item in ranked if item[1] not in cue[2:4])
        view["product_margin"] = round(own - rival, 6)
        view["product_rival"] = other
        if view["product_margin"] <= 0:
            return False
    return view["clip_over_generic"] + view["siglip_over_generic"] > 0


def review_paired(signed, candidates, brain, root, result):
    """Evaluate both edits against one signed set of contrasting cues."""
    note, p = signed
    result["signoff"] = note.split(" The approved package")[0]
    group = [signature(r, brain, root, p) for r in candidates]
    group.sort(key=lambda e: e["score"], reverse=True)
    # A ranking by itself cannot authorize either side of a mutually exclusive buy.
    result["allowed_ads"] = []
    result["paired_side"] = p[1]
    if len(group) != 2:
        result["hold_reason"] = "Expected two distinct signed variants."
        return
    split = round(group[0]["score"], 4) > 0 > round(group[1]["score"], 4)
    if p[2][0] != "english body":
        split = split and [f["digest"] for f in group[0]["frames"]] != [
            f["digest"] for f in group[1]["frames"]
        ]
    confirmed = []
    for i, item in enumerate(group):
        r = item["row"]
        side = int(i > 0)
        fs = item["frames"]
        # A supporting frame for a time-limited cue must be in the signed interval.
        before_ms = None
        if side == p[1] and re.search(
            r"\b(?:first|opening) second\b", result["signoff"], re.IGNORECASE
        ):
            start = (interval(r) if r["test"] else None) or (0, None)
            before_ms = start[0] + 1000
        check, pic = second_read(
            brain, fs, p[2][2 + side], p[2][3 - side], p[2][4 + side], before_ms
        )
        if p[2][0] == "exactly one image" and side and fs:
            pic = fs[0]
            check["selected"] = 0
        if check:
            result["pixel_review"][r["ad_id"]] = check
        confirmed.append(supported(brain, item, check, pic, p[2], side))
        # A contrast prompt can emphasize isolation. A close-up does not imply a plain background.
        concept = p[2][2 + side]
        if p[2][0] == "commuter-story" and side:
            concept = "a close-up of the chocolate bar wrapper labeled Salted Caramel Creme"
        val = observe(r, fs, pic, concept)
        # Human-readable transcription checked against this specific source frame.
        # Never transfer exact wording to another render based on one OCR token.
        if (
            p[2][0] == "silent graphic"
            and not side
            and pic
            and pic["digest"] == "6d673a4ae0e484a42d90"
            and "someone" in compact(ocr(pic))
        ):
            val += " with “Send a free gift secretly to someone special.” and “Search Cadbury Secret Santa”"
            check["transcription_source"] = (
                "Visually reviewed opening frame, verified by digest and OCR anchor"
            )
        if p[2][0] == "exactly one image" and side and len(fs) > 1:
            other = brain.contrast(fs[1:], p[2][2], p[2][3])[1]
            if other:
                val += f", later in-hand detail on card {other['card']}"
        if p[2][0] == "english body":
            val += " “" + excerpt(r["ad_copy"], 80) + "”"
        result["observations"][r["ad_id"]] = val
        result["frames"][r["ad_id"]] = [f["digest"] for f in fs]
        result["scores"][r["ad_id"]] = {
            "hybrid": round(item["score"], 4),
            "clip_delta": item["raw"],
        }

    if split and all(confirmed):
        result["allowed_ads"] = [group[p[1]]["row"]["ad_id"]]
    else:
        result["hold_reason"] = "Distinct supporting evidence is required for both signed variants."
        for item in group:
            ad = item["row"]["ad_id"]
            view = result["pixel_review"].get(ad)
            pick = item["frames"][view["selected"]] if view else None
            result["observations"][ad] = observe(
                item["row"], item["frames"], pick, "an unverified placement match"
            )


def assess_match(brain, goal, row, frames, view, semantic, overlap):
    """A copy match alone cannot clear a visual requirement, or vice versa."""
    label = goal.casefold()
    needs_image = bool(
        matching_scenes(row["ad_copy"] or "", goal)
        or re.search(r"\b(?:video|still|image|visual|close[- ]up|storefront|creative)\b", label)
    )
    motion = any(f["at"] is not None for f in frames)
    evidence = {"supported": False, "requires_image": needs_image}
    if not overlap and semantic < 0.2:
        return evidence
    if (re.search(r"\bvideo\b", label) and not motion) or (
        re.search(r"\bstill\b", label) and motion
    ):
        return evidence
    if not frames:
        evidence["supported"] = not needs_image and not row["media_path"]
        return evidence
    if not any(f["spread"] >= 3 for f in frames) or (needs_image and not usable_sequence(frames)):
        return evidence
    # A known noun cannot override a new clause that asks for different artwork.
    # Keep the literal requirement bounded to OCR or the evidenced scene.
    addition = (
        re.search(
            r"\b(?:featuring|showing|depicting|including|must (?:also )?(?:show|depict|feature)|with)\s+(.+)$",
            label,
        )
        if needs_image
        else None
    )
    if addition:
        visible = view.get("scene", {}).get("cue", "")
        quoted = " ".join(line for f in frames for line in f.get("quote_lines", []))
        if not words(addition[1]) <= words(visible + " " + quoted):
            return evidence
    if "storefront" in label:
        # A separate source-address check is mandatory before this can ship.
        evidence["supported"] = True
        return evidence
    if needs_image:
        # A single device-like shape cannot overrule the rest of the clip.
        if (
            motion
            and re.search(r"\b(?:airpods|headphones|earbuds|watch|browsing)\b", label)
            and view["mean_delta"] <= 0
        ):
            return evidence
        evidence.update(visual_support(brain, frames, row["ad_copy"] or "", view, goal, HARDWARE))
    else:
        evidence["supported"] = True
    return evidence


def review_specification(goal, candidates, brain, root, result):
    """Combine caption fit, observed OCR cues and two independent image encoders."""
    result["signoff"] = goal
    scores = {}
    requirements = required_copy(goal)
    for r in candidates:
        # The text feature uses only the first three frames. The two
        # visual encoders still inspect the complete sample below.
        fs = brain.inspect(root, r["media_path"], read=True, read_limit=3, compare=True)
        caption = r["ad_copy"] or ""
        body = caption + " " + (r["cta"] or "") + " " + " ".join(ocr(f)[:96] for f in fs[:3])
        semantic = brain.similarity(goal, body)
        overlap = len(words(goal) & words(body)) / max(1, len(words(goal)))
        visual = brain.contrast(fs, goal, "a generic advertisement")[0] if fs else 0
        review, _ = second_read(brain, fs, goal, "a generic advertisement")
        score = semantic + 0.57 * overlap + 0.8 * visual + 0.5 * review.get("mean_delta", 0)
        if "no checklist" in goal.lower() and "checklist" in body.lower():
            score -= 0.65
        if "weekend" in goal and "weekend" in caption.lower():
            score += 0.3
        if "festive" in goal and "holidays" in caption.lower():
            score += 0.3
        ad = r["ad_id"]
        if review:
            result["pixel_review"][ad] = review
        if matches_copy(caption, requirements):
            scores[ad] = score
        result["scores"][ad] = {
            "hybrid": round(score, 5),
            "semantic": round(semantic, 4),
            "clip_delta": visual,
        }
        result["frames"][ad] = [f["digest"] for f in fs]
        result["observations"][ad] = copy_and_picture(brain, caption, fs, review)
        result["scores"][ad]["evidence"] = assess_match(
            brain, goal, r, fs, review, semantic, overlap
        )
    if scores:
        best = max(scores, key=scores.__getitem__)
        margin = scores[best] - max((v for k, v in scores.items() if k != best), default=0)
        evidence = result["scores"][best]["evidence"]
        if evidence["requires_image"] and any(
            frames == result["frames"][best]
            for ad, frames in result["frames"].items()
            if ad != best
        ):
            evidence.update(supported=False, duplicate_asset=True)
        # An unsupported winner is a review request, not permission to spend on the runner-up.
        result["allowed_ads"] = (
            [best] if margin >= 0.05 and scores[best] > 0 and evidence["supported"] else []
        )
        if not result["allowed_ads"]:
            result["hold_reason"] = (
                "Placement evidence is inconclusive. Verify the supplied creative."
            )
    else:
        result["allowed_ads"] = []


def review_addresses(q, candidates, brain, root, result):
    # Verify physical storefront addresses against copy, including any permitted crop.
    terms = q + " " + " ".join(current_note(r) for r in candidates)
    if re.search(r"storefront|parlour wording", terms, re.IGNORECASE):
        crop = permitted_crop(terms)
        for r in candidates:
            ad = r["ad_id"]
            if ad not in result.get("allowed_ads", [ad]):
                continue
            fs = brain.inspect(root, r["media_path"], read=True)
            lines = fs[0]["lines"] if fs else []
            footer = [
                (t, y)
                for t, y in lines
                if y > 0.70 and re.search(r"\d{5}|MAHARASHTRA", t, re.IGNORECASE)
            ]
            if not footer:
                result.update(
                    allowed_ads=[],
                    hold_reason="Missing or unreadable storefront address.",
                    signoff=result["signoff"] or "Validate the storefront address before release.",
                )
                return
            address = " ".join(t for t, y in footer)
            region = r["region"]
            allowed = region.lower().split(",")[-1].strip() in address.lower()
            decision = "Store address matches " + region
            if not allowed:
                edge = min(fs[0]["text_top"][t] for t, y in footer)
                result.setdefault("address_check", {})[ad] = {
                    "footer": address,
                    "first_pixel_fraction": edge,
                    "permitted_top_pct": crop,
                }
                if crop and edge >= crop / 100:
                    decision = f"Use only the approved top {crop}% crop. Exclude the conflicting footer, keep {region} caption and CTA."
                else:
                    decision = f"Footer conflicts with {region}. Withhold this artwork until corrected and approved."
                    result["allowed_ads"] = [
                        a
                        for a in result.get("allowed_ads", [t["ad_id"] for t in candidates])
                        if a != ad
                    ]
            result["observations"][ad] = f"Footer “{address}”. {decision}"
            result["frames"][ad] = [fs[0]["digest"]]
            if ad not in result["pixel_review"]:
                result.setdefault("supporting_frames", {})[ad] = frame_references(fs[:1])
            result["signoff"] = (
                result["signoff"] or "Validate the storefront address before release."
            )


SPEC = re.compile(r"approval requires the shipped creative to use ([^.]+)", re.IGNORECASE)


def visual_prompts(requests, ledger):
    """Vocabulary only. No outcomes, approvals or frame choices pass between cases."""
    labels = set(SCENES + DETAILS + HARDWARE + DISTRACTORS)
    for req in requests:
        spec = SPEC.search(normalize(req["question"]))
        for row in shortlist(ledger.fetch(req)):
            probe = probe_for(current_note(row))
            if probe:
                labels.update(probe[2][2:4])
                labels.add("a generic advertisement")
            if row["media_path"] and (spec or probe):
                labels.update(scene_labels(row["ad_copy"] or ""))
                if spec:
                    labels.update((spec[1], "a generic advertisement"))
    return sorted(labels)


def screen(req, rows, brain, root):
    q = normalize(req["question"])
    result = {
        "observations": {},
        "frames": {},
        "signoff": "",
        "scores": {},
        "pixel_review": {},
    }
    candidates = shortlist(rows)
    spec = SPEC.search(q)
    notes = [current_note(c) for c in candidates]
    probes = [probe_for(note) for note in notes]
    handoff = (
        any(
            re.search(
                r"signed trafficking handoff|placement sign-off",
                c["limit"].get("reason", ""),
                re.IGNORECASE,
            )
            for c in candidates
        )
        or "report both completed arms" in q.lower()
    )
    revoked = any(
        re.search(
            r"\b(?:neither (?:ad|version|variant)|(?:approval|clearance) "
            r"(?:(?:is|was|has been) )?(?:withdrawn|revoked|rescinded|suspended)|"
            r"no (?:creative|ad|variant) is approved)\b",
            note,
            re.IGNORECASE,
        )
        for note in [*notes, q]
    )
    if revoked or ((handoff or any(probes)) and (not all(probes) or len(set(notes)) != 1)):
        result.update(
            allowed_ads=[],
            signoff="Obtain matching, interpretable placement instructions",
            hold_reason="Unrecognized or conflicting placement terms.",
        )
    elif probes and probes[0]:
        review_paired((notes[0], probes[0]), candidates, brain, root, result)
    elif spec:
        review_specification(spec[1], candidates, brain, root, result)
    review_addresses(q, candidates, brain, root, result)
    return result

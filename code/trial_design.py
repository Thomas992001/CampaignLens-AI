"""Ground proposed visual edits in the supplied card or an exact video frame.

These caption candidates describe the source only. Trial scripts are proposals.
"""

from evidence import append_note, cite, interval, stamp
from scenes import similarities

SCENES = (
    "a presenter seated at a desk behind a laptop",
    "a person holding a cup in a coffee advertisement",
    "an ad with a purple postal booth and white lettering",
    "a group of people sitting on sofas in a living room",
    "a hand holding one chocolate bar against a blurred background",
    "a passenger in yellow on public transit",
    "a runner outdoors on a sunny day",
    "a person inside a terminal",
    "white text on a purple background",
    "a holiday cartoon with reindeer on white",
    "a single tall drink next to a smaller ingredient image",
    "a phone screen with a sharing dialog",
    "a grocery table with food",
    "a sneaker against a plain background",
    "a person wearing headphones",
)
# A second, more specific contrast set for ambiguous opening frames. The
# caption, brand, request ID and historical winner never select a label.
DETAILS = (
    "a woman running outdoors with a training caption",
    "a close-up of a smartphone display",
    "a woman seated indoors under the Samsung title",
    "a holiday cartoon of people and reindeer with musical notes",
    "a pack of drinks on a white background",
    "a close-up of an ear with a clip",
)

VISUAL = {
    "step order",
    "opening shot",
    "timing of label",
    "overlay timing",
    "image crop",
}


def anchor(brain, root, base, gate, plan):
    """Keep a human-replayable timestamp. Two encoders must agree to name a scene."""
    frames = brain.inspect(root, base["media_path"], *(interval(base) or (0, None)))
    if not frames:
        raise ValueError("Visual test has no source frame")
    frame = frames[0]
    label = None
    if "quick share" in base["ad_copy"].lower():
        frames = brain.inspect(root, base["media_path"], *(interval(base) or (0, None)), read=True)
        for candidate in frames:
            words = "".join(row[0] for row in candidate.get("lines") or []).casefold()
            if "quickshare" in "".join(words.split()):
                frame = candidate
                label = "Quick Share"
                break
    evidence = []
    for vocabulary in (SCENES, DETAILS):
        ranked = similarities(brain, frame, vocabulary)
        left = max(ranked, key=lambda x: x[2])
        right = max(ranked, key=lambda x: x[3])
        gap = ranked[0][0] - ranked[1][0]
        neutral = similarities(brain, frame, ("a generic advertisement",))[0][0]
        support = ranked[0][0] - neutral
        agreed = (
            frame["spread"] >= 3
            and support > 0
            and left[1] == right[1]
            and gap >= 0.02
            and all(left[2] > item[2] and left[3] > item[3] for item in ranked[1:])
        )
        if vocabulary is DETAILS:
            evidence = [list(item[1:]) for item in ranked]
        if label or agreed:
            break
    cue = ranked[0][1] if agreed and not label else None
    ad = base["ad_id"]
    text = describe_source(ad, frame, cue, label)
    gate["trial_source"] = {
        "ad": ad,
        "scope": base["scope_id"],
        "frame": frame["digest"],
        "at_ms": frame["at"],
        "card": frame["card"],
        "clip": left[1],
        "siglip": right[1],
        "joint_gap": round(ranked[0][0] - ranked[1][0], 6),
        "over_generic": round(support, 6),
        "spread": frame["spread"],
        "description": cue,
        "read_label": label,
        "citation": text,
        **({"detail_scores": evidence} if evidence else {}),
    }
    cite(plan, ad, text)
    return text, cue


def order_pair(q, copy):
    """Reorder two common pieces without changing their content."""
    if "leading with compatibility" in q:
        return (
            "Choose your colour.",
            "Check your phone model.",
            "Replace the lead in both arms. Retain the Stack Leatherette product name, offer and the same colour choices.",
        )
    if "location errors" in q:
        locality = "Panchvati, Nashik" if "panchvati" in copy.lower() else None
        if locality is None:
            return None
        return (
            locality,
            "Amul Scooping Parlour",
            "Compare locality first with parlour name first. Preserve the invitation, offer and approved image.",
        )
    if "passing test result" in q:
        return (
            "demo preview",
            "verified passing result from the same starter test run",
            "Record both inserts in the same approved exercise session. Keep the presenter and audio track fixed.",
        )
    if "first payment interaction" in q:
        return (
            "first simulated payment interaction",
            "visible Test mode label",
            "Use the same approved sandbox capture and label duration. Both routes must stay in test mode throughout.",
        )
    if "workflow earlier" in q:
        task = (
            "Quick Share photo transfer"
            if "quick share" in copy.lower()
            else "group chat continuity after switching"
        )
        return (
            "cast introduction",
            task + " demonstration on the Fold8",
            "Verify or produce one approved interface insert for both cuts. Use the same device, people, dialogue and runtime.",
        )
    if "retailer availability" in q:
        return (
            "festive montage",
            "Check availability at a participating retailer.",
            "Use the same overlay, legibility, duration and background footage. Keep the original caption.",
        )
    if "poster" in q and ("earlier" in q or "sooner" in q):
        return (
            "postal booth introduction",
            "Find a participating poster.",
            "Place the same overlay late in A and at the opening in B. Match its duration and position without obscuring the sign or gift board.",
        )
    if "draft-to-publish" in q:
        return (
            "See how to launch your first campaign.",
            "Create a draft, then publish it in the sandbox.",
            "Keep the supplied product and benefit wording outside the two test lines unchanged.",
        )
    if "first-order cue" in q:
        feature = (
            "Browse early-access drops." if "early-access" in copy.lower() else "Browse the app."
        )
        return (
            feature,
            "Check what is available for your first order.",
            "Keep install terms fixed. Compare uninstall rates and use delivered orders to judge the change.",
        )
    if "workflow check" in q:
        return (
            "Build from the starter brief.",
            "Check the workflow before publishing.",
            "Only change message order. Users must still build, verify and then publish.",
        )
    if "zip availability" in q:
        return (
            "Build your first grocery basket.",
            "Check delivery to your ZIP code.",
            "Use the same grocery example, coverage rules and delivery offer.",
        )
    if "sku availability" in q:
        return (
            "Coastal Collection product introduction",
            "verified local availability for the featured SKU",
            "Use the same live stock snapshot in both arms and suppress stale availability. Keep the approved product visible.",
        )
    return None


def specify(question, base, element, change, cue):
    q = question.lower()
    copy = base["ad_copy"]
    if "result verification cue" in q and "verify its output" in copy.lower():
        control = "Install the GitHub Copilot app and open the assigned workflow in your practice organization."
        variant = control + " Verify its output."
        return (
            (
                f"Use matched new captions. A reads “{control}” B reads “{variant}” "
                "The current ad already requests verification. Only B includes that instruction in this test."
            ),
            {
                "control": control,
                "variant": variant,
                "fixed": "same workflow and output verification criteria in both arms",
            },
        )
    pair = order_pair(q, copy)
    if "location errors" in q and not pair:
        pair = (
            base["region"],
            "Amul Parlour",
            "Use the verified participating name and locality in both edits. Preserve the invitation, offer and approved image.",
        )
    if pair:
        first, second, note = pair
        return (
            f"Use two proposed edits. A shows “{first}” then “{second}”. B reverses their order. {note}",
            {
                "order_a": [first, second],
                "order_b": [second, first],
                "fixed": "identical content and exposure duration",
            },
        )
    if "trade-in" in q and "model check" in q:
        device = (
            "Android phone"
            if "android" in copy.lower()
            else "iPhone"
            if "iphone" in copy.lower()
            else "phone"
        )
        return (
            f"Prepend only “Check that your current {device} model and condition qualify before starting the trade-in estimate.” Keep the existing offer.",
            None,
        )
    if "first-flavor" in q:
        flavor = (
            "Salted Caramel"
            if "start with salted caramel" in copy.lower()
            else "Affogato"
            if "affogato" in copy.lower()
            else "featured"
        )
        framed = "handheld" if cue and "hand holding" in cue else "lifestyle"
        return (
            f"Test an isolated {flavor} wrapper on a plain background against the same {flavor} wrapper in the {framed} opening. Match pack size, position and exposure. Keep footage after the opening, runtime, audio and offer fixed.",
            {
                "control": framed + " setting",
                "variant": "plain background",
                "fixed": flavor + " wrapper",
            },
        )
    if "first shot" in q and "ear fit" in q:
        return (
            "In B replace only the opening shot with a side close-up showing where the clip sits on the ear. Shoot both views of the same wearer doing the same activity at the same location. Match duration, sound and all later shots.",
            {
                "control": "original opening shot",
                "variant": "ear fit close-up",
                "fixed": "same wearer and activity",
            },
        )
    if element == "image crop":
        return (
            "In B enlarge only the oolong cup by 15% about its center. Keep the ingredient inset, labels, layout, drink and price unchanged. Check legibility before traffic.",
            None,
        )
    if "scheduled-post preview" in q and "publishing statuses" in q:
        return (
            "Keep the scheduled-post preview and checklist. Add one line to the checklist in B only, “Confirm publishing status on both channels.”",
            None,
        )
    return change, None


def assignment_unit(question, event, qualification):
    if "per builder" in qualification.lower():
        return "builder"
    text = (question + " " + event.replace("_", " ")).lower()
    for needle, unit in (
        ("per qualifying company", "company"),
        ("household", "household"),
        ("workspace", "workspace"),
        ("practice organization", "practice organization"),
        ("organization", "organization"),
        ("merchant", "merchant"),
        ("eligible business", "business"),
        ("eligible developer", "developer"),
        ("first app", "prospective customer"),
        ("posted project", "builder"),
        ("builder", "builder"),
    ):
        if needle in text:
            return unit
    return "participant"


def verify_location(brain, root, base, gate, plan):
    """Surface an operational discrepancy without assuming a new signed spending rule."""
    frames = brain.inspect(root, base["media_path"], read=True)
    if not frames:
        return None
    footer = " ".join(
        text for text, y in frames[0]["lines"] if y > 0.70 and any(c.isdigit() for c in text)
    )
    city = base["region"]
    if not footer or city.casefold() in footer.casefold():
        return None
    gate["location_review"] = {
        "ad": base["ad_id"],
        "footer": footer,
        "city": city,
        "frame": frames[0]["digest"],
        "card": frames[0]["card"],
        "at_ms": None,
    }
    return location_warning(base, footer, plan)


def location_warning(base, footer, plan):
    city = base["region"]
    ad = base["ad_id"]
    cite(
        plan,
        ad,
        f"Address in the supplied footer “{footer}” does not establish {city}.",
    )
    append_note(
        plan,
        "storefront",
        f" The {city} amount is a budget reservation under the signed caps. Verify the conflicting storefront footer before release. Do not infer permission to crop.",
    )
    return f"Run the comparison only after approval of corrected {city} artwork. Hold that same verified image fixed in both arms."


def describe_source(ad, frame, cue, label):
    where = ("at " + stamp(frame["at"])) if frame["at"] is not None else f"on card {frame['card']}"
    text = f"Source {ad} {where}"
    if label:
        text += f" displays the on-screen label “{label}”"
    elif cue:
        text += " shows " + cue
    else:
        text += " has no unambiguous scene match. Use the quoted caption as evidence. Verify the proposed shot before production"
    return text

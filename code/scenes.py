"""Check visible cues separately from the written offer and button."""

import re
from collections import Counter

from evidence import stamp

# A caption narrows the search topic. It cannot select which picture is present.
# Alternatives describe what an editor could actually see, not audience or outcomes.
TOPICS = (
    (
        r"fantasy app",
        (
            "a black graphic with a football lineup and a dollar prize",
            "a black title card with Battle Royale in large white letters",
        ),
    ),
    (
        r"campaign manager|linkedin ads",
        (
            "a man reclining in a green armchair with his feet up",
            "a woman holding a white mug at a table",
        ),
    ),
    (
        r"apple watch|airpods",
        (
            "a close-up of a dark smartwatch with a red watch face",
            "light over-ear headphones against a white background",
        ),
    ),
    (
        r"puma",
        (
            "two people wearing red and black beside a boombox",
            "a woman holding a smartphone under purple lights",
        ),
    ),
    (
        r"red bull",
        (
            "cartoon reindeer dancing with people under party lights",
            "two drink cans riding in a sleigh",
        ),
    ),
    (
        r"nvidia|dgx",
        (
            "a person beside a server cabinet",
            "an empty aisle between rows of server racks",
        ),
    ),
    (
        r"sport open earbuds|quietcomfort",
        (
            "a male model wearing blue sport open earbuds in a split screen close-up",
            "light blue over-ear headphones on folded denim",
            "a woman in a denim jacket wearing blue headphones",
        ),
    ),
    (
        r"calico critters",
        (
            "an open toy house with furnished rooms and miniature figures",
            "a closed toy cottage with a pink roof on a green lawn",
            "a child playing with a toy animal",
        ),
    ),
)


# Shared rejection prompts. All are independent of request IDs, file names,
# captions and outcomes. These are challengers, never positive scene claims.
DISTRACTORS = (
    "a real street storefront with signage and a printed address",
    "a scenic landscape with trees and mountains",
    "a dog or cat in a photograph",
    "cars driving on a road",
    "a blank color gradient",
    "random pixel noise",
    "a geometric pattern",
)


def usable_sequence(frames):
    """A duplicated still is not evidence of a sampled sequence."""
    timed = [f["digest"] for f in frames if f["at"] is not None]
    return len(timed) < 2 or len(set(timed)) > 1


def similarities(brain, frame, labels):
    """Compare identical pixels against the full topic using both encoders."""
    a = brain.review_frame(frame)
    b = brain.image_vector(frame)
    results = []
    for text in labels:
        clip = float(b @ brain.embed(text, "vision"))
        sig = float(a @ brain.embed(text, "auditor_text"))
        results.append((clip + sig, text, round(clip, 5), round(sig, 5)))
    return sorted(results, reverse=True)


def scene_labels(caption):
    return next((choices for rx, choices in TOPICS if re.search(rx, caption, re.IGNORECASE)), ())


def scene_for(brain, frames, caption):
    """Keep one mutually supported frame, with the alternatives for audit."""
    labels = scene_labels(caption)
    if not labels or not usable_sequence(frames):
        return None
    best = None
    for index, frame in enumerate(frames):
        if frame["spread"] < 3:
            continue
        scores = similarities(brain, frame, labels)
        strength, cue, clip, sig = scores[0]
        if strength <= similarities(brain, frame, DISTRACTORS)[0][0]:
            continue
        if any(clip <= c or sig <= s for _, _, c, s in scores[1:]):
            continue
        gap = round(clip + sig - max(c + s for _, _, c, s in scores[1:]), 5)
        if gap >= 0.02 and (not best or gap > best["gap"]):
            best = {
                "frame": frame["digest"],
                "index": index,
                "gap": gap,
                "cue": cue,
                "scores": [{"cue": text, "clip": c, "siglip": s} for _, text, c, s in scores],
            }
    return best


def copy_and_picture(brain, caption, frames, view):
    """Do not infer on-screen text, a demo or a product claim from the brief."""
    quote = (
        "Caption “" + " / ".join(caption.splitlines()) + "”" if caption else "No supplied caption"
    )
    if not frames:
        return quote + ". Text-only execution"
    proof = scene_for(brain, frames, caption or "")
    if proof:
        view["selected"] = proof["index"]
        view["scene"] = proof
    frame = frames[view["selected"]]
    location = (
        "Video at " + stamp(frame["at"]) if frame["at"] is not None else f"Card {frame['card']}"
    )
    if proof:
        return f"{quote}. {location} shows {proof['cue']}"
    # Cite only verbatim, legible text from this card if the encoders disagree.
    words = [t for t in frame.get("quote_lines", []) if 3 <= len(t) <= 48 and t.isprintable()]
    # Prefer labels independently detected in multiple positions over isolated fragments.
    counts = Counter(words)
    lines = [t for t, n in counts.items() if n > 1] or list(counts)
    if lines:
        view["read_lines"] = lines[:3]
        return f"{quote}. {location} text " + " / ".join(f"“{s}”" for s in lines[:3])
    return f"{quote}. {location} is the visual reference"


def matching_scenes(caption, goal):
    """Bind an explicit visual cue to a subset of the topic, even for an explainer."""
    labels = scene_labels(caption)
    tokens = set(re.findall(r"[a-z]{4,}", goal.lower())) - {
        "with",
        "from",
        "under",
        "first",
        "image",
        "copy",
        "show",
    }
    named = tuple(s for s in labels if tokens.intersection(re.findall(r"[a-z]{4,}", s.lower())))
    return named if 0 < len(named) < len(labels) else ()


def visual_support(brain, frames, caption, view, goal, rivals):
    """Challenge the caption topic with other scene families and a neutral prompt.

    A visual requirement is checked on pixels. A visually similar but unrelated
    asset can rank first in a two-option test. Keep the competing label for audit.
    """
    labels = matching_scenes(caption, goal) or scene_labels(caption)
    neutral = "a generic advertisement"
    vocabulary = tuple(label for _, group in TOPICS for label in group) + rivals + DISTRACTORS
    # A named device must be the pictured product, even if its caption is correct.
    key = re.search(r"\b(airpods|headphones|earbuds|watch|browsing)\b", goal.lower())
    if key:
        word = {"airpods": "headphones", "browsing": "phone"}.get(key[1], key[1])
        labels = tuple(label for label in labels if word in label)
        if not labels:
            return {"supported": False}
    # A named device needs a decisive margin over lookalikes. Use the same
    # combined gap as the two-encoder scene description rule.
    minimum = 0.02 if key else 0
    options = []
    for i, frame in enumerate(frames):
        if frame["spread"] < 3:
            continue
        scores = similarities(brain, frame, (*vocabulary, neutral))
        if labels:
            score, label, *_ = next(x for x in scores if x[1] in labels)
        else:
            score, label, *_ = similarities(brain, frame, (goal,))[0]
        shadow, alternative, *_ = next(x for x in scores if x[1] not in labels)
        baseline = next(x[0] for x in scores if x[1] == neutral)
        options.append((score - shadow, score - baseline, i, label, alternative))
    if not options:
        return {"supported": False}
    lead, absolute, i, label, alternative = max(options)
    return {
        "supported": lead > minimum and absolute > 0,
        "frame": view["frames"][i]["frame"],
        "concept": label,
        "challenger": alternative,
        "lead": round(lead, 6),
        "over_generic": round(absolute, 6),
    }

"""Re-measurable image features for offline checks of named scenes.

The trace selects the media to remeasure, never the frame, label or score.
Each row contains source coordinates and the two cosine scores in a fixed
vocabulary order. No case, approval, output text or decision is stored.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

from contracts import require
from evidence import Ledger, interval
from records import packed, submitted_run
from scenes import TOPICS, scene_for, scene_labels
from trial_design import DETAILS, SCENES

ROOT = Path(__file__).resolve().parents[1]
TABLE = Path(__file__).with_name("scene_scores.jsonl")
NEUTRAL = "a generic advertisement"
VOCAB = (*SCENES, *DETAILS, NEUTRAL, *(text for _, group in TOPICS for text in group))


@cache
def file_digest(path, size, modified):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_key(root, row, trial):
    parts = []
    for name in row["media_path"].splitlines():
        path = (root / name).resolve()
        require(path.is_relative_to((root / "media").resolve()), "invalid source for scene")
        stat = path.stat()
        parts.append(file_digest(path, stat.st_size, stat.st_mtime_ns))
    window = interval(row) if trial else None
    return hashlib.sha256(packed([parts, trial, window]).encode()).hexdigest()


def measure(brain, root, row, trial):
    """Select from a fresh decode, without using the claimed timestamp."""
    caption = row["ad_copy"] or ""
    window = interval(row) if trial else None
    read = trial and "quick share" in caption.lower()
    frames = brain.inspect(root, row["media_path"], *(window or (0, None)), read=read)
    index = 0
    if not trial:
        proof = scene_for(brain, frames, caption)
        require(proof is not None, "no supported gallery scene")
        index = proof["index"]
    elif read:
        for i, frame in enumerate(frames):
            words = "".join(line[0] for line in frame["lines"])
            if "quickshare" in "".join(words.lower().split()):
                index = i
                break
        else:
            raise ValueError("sharing label not found")
    picked = frames[index]
    a, b = brain.image_vector(picked), brain.review_frame(picked)
    scores = [
        [
            round(float(a @ brain.embed(text, "vision")), 9),
            round(float(b @ brain.embed(text, "auditor_text")), 9),
        ]
        for text in VOCAB
    ]
    return {
        "frame": picked["digest"],
        "at_ms": picked["at"],
        "card": picked["card"],
        "spread": picked["spread"],
        "read": read,
        "scores": scores,
    }


def rebuild():
    from neural import Brain

    brain = Brain()
    ledger = Ledger(ROOT / "dataset")
    results = {}
    try:
        for record in submitted_run(ROOT):
            gate = record.trace["media_review"]
            trial = gate.get("trial_source", {})
            for row in ledger.fetch(record.request):
                ad = row["ad_id"]
                modes = []
                if trial.get("ad") == ad and trial.get("scope") == row["scope_id"]:
                    modes.append(True)
                if gate.get("pixel_review", {}).get(ad, {}).get("scene"):
                    modes.append(False)
                for mode in modes:
                    key = source_key(ledger.root, row, mode)
                    if key not in results:
                        results[key] = measure(brain, ledger.root, row, mode)
    finally:
        ledger.db.close()
    print("Audit only", dict(brain.calls), len(results), "measured sources")
    return "".join(packed(dict(key=key, **value)) + "\n" for key, value in sorted(results.items()))


# Freeze the measurement matrix and its column order together. The audit
# command can recompute this digest from source pixels and pinned weights.
REFERENCE = "58097f4c882d0e3e72d88a5dcb0fc4b79fdf4f3ee9a943f4b085a807f1cfe4f5"


def fingerprint(data):
    return hashlib.sha256((packed(VOCAB) + "\n" + data).encode()).hexdigest()


@cache
def measurements():
    data = TABLE.read_text("utf8")
    require(fingerprint(data) == REFERENCE, "scene measurement table or vocabulary changed")
    records = [json.loads(line) for line in data.splitlines()]
    return {r["key"]: r for r in records}


def confirm(root, row, frame, *, trial):
    sample = measurements().get(source_key(root, row, trial))
    require(sample is not None, "scene requires independent measurement")
    require(all(sample[k] == frame[k] for k in ("frame", "at_ms", "card")), "different scene frame")
    return sample, dict(zip(VOCAB, sample["scores"], strict=True))


def ranked(scores, labels):
    return sorted(
        ((a + b, name, round(a, 5), round(b, 5)) for name in labels for a, b in [scores[name]]),
        reverse=True,
    )


def check_trial(root, row, src):
    """Rebuild both winners and their margins from raw independent similarities."""
    sample, scores = confirm(root, row, src, trial=True)
    for labels in (SCENES, DETAILS):
        order = ranked(scores, labels)
        first, second = order[:2]
        gap = first[0] - second[0]
        lead = first[0] - sum(scores[NEUTRAL])
        agreed = (
            sample["spread"] >= 3
            and lead > 0
            and gap >= 0.02
            and all(first[2] > other[2] and first[3] > other[3] for other in order[1:])
        )
        if sample["read"] or agreed:
            break
    for j, model in enumerate(("clip", "siglip"), 2):
        require(src[model] == max(order, key=lambda x: x[j])[1], "scene model label changed")
    require(
        src["spread"] == sample["spread"]
        and abs(src["joint_gap"] - gap) < 0.000002
        and abs(src["over_generic"] - lead) < 0.000002,
        "scene similarity changed",
    )
    require(
        src["description"] == (first[1] if agreed and not sample["read"] else None)
        and src["read_label"] == ("Quick Share" if sample["read"] else None),
        "scene interpretation changed",
    )
    expected = [list(item[1:]) for item in order] if labels is DETAILS else None
    require(src.get("detail_scores") == expected, "scene alternatives changed")


def check_gallery(root, row, pick, proof):
    _, scores = confirm(root, row, pick, trial=False)
    order = ranked(scores, scene_labels(row["ad_copy"]))
    expected = [{"cue": name, "clip": a, "siglip": b} for _, name, a, b in order]
    require(
        proof["scores"] == expected and proof["cue"] == expected[0]["cue"],
        "gallery scene ranking changed",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="write new measurements to a new file")
    destination = parser.parse_args().export
    measured = rebuild()
    print("Measurement digest", fingerprint(measured))
    if destination:
        with destination.open("x", encoding="utf8", newline="\n") as handle:
            handle.write(measured)
    else:
        require(
            fingerprint(measured) == REFERENCE and measured == TABLE.read_text("utf8"),
            "scene measurements differ on replay",
        )
        print("Scene measurements reproduced.")

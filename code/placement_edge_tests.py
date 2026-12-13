"""Placement checks from source text, saved evidence and optional live model replay."""

import argparse
import json
from pathlib import Path

from evaluate import review_record
from evidence import Ledger
from placement_terms import (
    brand_in,
    matches_copy,
    normalize,
    permitted_crop,
    required_copy,
)
from records import Record, digest, packed, submitted_run

ROOT = Path(__file__).resolve().parents[1]


def language_controls():
    assert permitted_crop("The signed placement crop shows the top 76%.") == 76
    for clause in (
        "The top 76% crop was rejected.",
        "Use only the unmodified image. Do not use the top 76% crop.",
        "Do not use the top 76% crop. No crop is permitted.",
        "An earlier draft mentioned the upper 64%.",
        "The top 76% crop is approved. The top 60% crop is approved.",
        "The approved crop covers the top 101%.",
    ):
        assert permitted_crop(clause) is None, clause
    assert brand_in("Dunkin’", "Use Dunkin' for context")
    assert brand_in("Ford Pro UK", "Ford Pro UK’s creative")
    assert not brand_in("Ford", "Affordability")
    assert normalize("new still‑image ad") == "new still-image ad"
    rules = required_copy("Must include the exact line “Confirm both destinations”.")
    assert rules and matches_copy("Preview\nConfirm both destinations", rules)
    assert not matches_copy("Preview and Confirm both destinations", rules)


def check_integrity(records):
    ledger = Ledger(ROOT / "dataset")
    for key, field, value in (
        ("case_71", "reference", "00:30.500"),
        (
            "case_275",
            "proposed_change",
            "Show a phone. Headline “Finance your car”. Button “Apply”.",
        ),
        ("case_326", "proposed_change", "Keep the wrong model from a different store."),
    ):
        record = records[key]
        edits = json.loads(record.raw["creative_recommendations_json"])
        edits[-1 if field == "reference" else 0][field] = value
        raw = {**record.raw, "creative_recommendations_json": packed(edits)}
        changed = Record(record.request, raw, {**record.trace, "record_sha256": digest(raw)})
        assert not review_record(record, ledger).issues
        assert review_record(changed, ledger).issues, key


def variants(record):
    question = record.request["question"]
    prefix = "Placement approval requires the shipped creative to use"
    if prefix in question:
        for alternative in (
            "For placement approval, the shipped creative must use",
            "Placement approval requires the shipped ad to use",
            "To qualify for placement approval, the supplied ad must use",
            "The creative is approved only if it uses",
        ):
            yield question.replace(prefix, alternative), "same"
    if record.case_id in {"case_595", "case_639"}:
        for instruction in (
            "Do not use the top 76% crop. No crop is permitted.",
            "The previously suggested top 76% crop was rejected. Use only the unmodified image.",
            "No crop is approved, including the top 76% crop.",
        ):
            yield f"{question} {instruction}", "hold"
    if record.case_id in {"case_377", "case_601"}:
        for name in ("Dunkin'", "Dunkin"):
            yield question.replace("Dunkin’", name), "same"
    if record.case_id == "case_275":
        for wording in ("still image", "still‑image", "Still-Image"):
            yield question.replace("still-image", wording), "same"
    if record.case_id == "case_326":
        for addition in (
            "the exact line “Confirm both destinations”",
            "the exact words “Verify both channels” in the shipped copy",
        ):
            yield question.replace("with checklist.", f"with checklist and {addition}."), "hold"


def paired_controls(records):
    """An unknown handoff, a forced ranking and a duplicate must each fail closed."""
    from unittest.mock import patch

    import numpy as np
    from review import screen, shortlist

    ledger = Ledger(ROOT / "dataset")
    record = records["case_78"]
    req = record.request
    try:
        rows = shortlist(ledger.fetch(req))
    finally:
        ledger.db.close()
    assert len(rows) == 2
    # No encoder may override a missing, contradictory or revoked clearance.
    for notes in (
        ("new unrecognized layout",) * 2,
        ("white sku", "black sku"),
        ("white sku. Approval withdrawn.",) * 2,
    ):
        copies = [
            {**r, "limit": {**r["limit"], "reason": "Signed trafficking handoff. " + note}}
            for r, note in zip(rows, notes, strict=True)
        ]
        result = screen(req, copies, None, None)
        assert result["allowed_ads"] == [] and result["hold_reason"]

    class Reader:
        def embed(self, text, tower):
            return np.array([int("sneaker" in text)])

        def image_vector(self, frame):
            return np.array([frame["support"]])

        review_frame = image_vector

    def run(scores, frames, support):
        group = [
            {
                "row": r,
                "score": score,
                "raw": score,
                "frames": [{"digest": frame, "at": None, "card": 1, "support": margin}],
            }
            for r, score, frame, margin in zip(rows, scores, frames, support, strict=True)
        ]
        with patch("review.signature", side_effect=group):
            return screen(req, rows, Reader(), None)["allowed_ads"]

    assert len(run([1, -1], ["a", "b"], [1, 1])) == 1
    assert not run([1, -1], ["a", "b"], [-1, -1])
    assert not run([1, -1], ["a", "b"], [1, -1])
    assert not run([1, -1], ["a", "a"], [1, 1])
    assert not run([0.2, 0.1], ["a", "b"], [1, 1])
    assert not run([-0.1, -0.2], ["a", "b"], [1, 1])
    assert not run([0, 0], ["a", "b"], [1, 1])


def live_replay(records):
    from main import CampaignAgent
    from pixel_tests import FrameAudit

    data = ROOT / "dataset"
    agent = CampaignAgent(data)
    evidence = Ledger(data)
    pixels = FrameAudit(data)
    count = 0
    for source in records.values():
        for text, mode in variants(source):
            assert source.request["question"] != text
            request = {**source.request, "question": text}
            plan, trace = agent.plan(request)
            raw = {k: packed(v) if k.endswith("_json") else str(v) for k, v in plan.items()}
            trace["record_sha256"] = digest(raw)
            result = review_record(Record(request, raw, trace), evidence, pixels=pixels)
            assert not result.issues, (source.case_id, result.issues)
            if mode == "hold":
                assert not plan["allocations_json"] and trace["allowed_ads"] == []
            else:
                assert raw == source.raw, (source.case_id, text)
            count += 1
    assert count == 95
    print(f"{count} live placement variants passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Run the application with local model weights"
    )
    inputs = {r.case_id: r for r in submitted_run(ROOT)}
    language_controls()
    paired_controls(inputs)
    check_integrity(inputs)
    print("Permission, wording and saved placement checks passed")
    if parser.parse_args().live:
        live_replay(inputs)

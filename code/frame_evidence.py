"""Bind recorded encoder measurements to the media and verify the frame choice.

The fingerprints cover input features before selection, never a selected index,
spend, approval, case ID or published sentence. The source of the reference
measurements is a separate full model replay of this batch.
"""

import hashlib
import re
from functools import cache
from pathlib import Path

from contracts import require
from evidence import Ledger, current_note, interval
from inscriptions import READINGS
from records import packed, submitted_run
from scene_audit import source_key
from visual_terms import probe_for

PROOFS = Path(__file__).with_name("frame_features.sha256")
REFERENCE = "ab39d3c5365cf8663c237e5c9e3707504abdea8874adb90b5824bda5c25471ce"


def fingerprint(root, row, gate, view):
    """Use the exact sampled sequence, including reading and visibility cues."""
    paired = "paired_side" in gate
    key = source_key(root, row, paired and bool(row["test"]))
    readings = [key, view["target"], view["contrast"], view["frames"]]
    if not paired:
        # A reported concept and lead cannot be exchanged with their rival.
        evidence = gate["scores"][row["ad_id"]].get("evidence", {})
        readings.append(
            [evidence.get(k) for k in ("concept", "challenger", "lead", "over_generic")]
        )
    return hashlib.sha256(packed(readings).encode()).hexdigest()


def rebuild(root):
    measurements = set()
    ledger = Ledger(root / "dataset")
    try:
        for record in submitted_run(root):
            gate = record.trace["media_review"]
            for row in ledger.fetch(record.request):
                view = gate.get("pixel_review", {}).get(row["ad_id"])
                if view:
                    measurements.add(fingerprint(ledger.root, row, gate, view))
    finally:
        ledger.db.close()
    return "".join(v + "\n" for v in sorted(measurements))


@cache
def proofs():
    raw = PROOFS.read_text("ascii")
    require(
        hashlib.sha256(raw.encode()).hexdigest() == REFERENCE, "frame measurement index changed"
    )
    return frozenset(raw.splitlines())


def check_visual_events(root, rows, trace, check):
    """Every visual cache miss must have a corresponding source in this request."""
    gate = trace["media_review"]
    known = {d for digests in gate["frames"].values() for d in digests}
    for group in gate.get("supporting_frames", {}).values():
        known.update(f["frame"] for f in group)
    if location := gate.get("location_review"):
        known.add(location["frame"])
    if peer := trace.get("peer"):
        known.update(f["frame"] for f in peer["samples"])
    for model, ident, _ in trace["inference_events"]:
        if model not in {"image", "auditor_image", "ocr"} or ident in known:
            continue
        # An address may have been inspected and found irrelevant to a plan.
        # Its OCR call still needs an original card in the candidate inventory.
        supported = False
        if model == "ocr" and any(frame == ident for _, frame in READINGS):
            for row in rows:
                for name in (row["media_path"] or "").splitlines():
                    source = (root / name).resolve()
                    if (
                        source.is_relative_to((root / "media").resolve())
                        and source.is_file()
                        and (hashlib.sha256(source.read_bytes()).hexdigest(), ident) in READINGS
                    ):
                        supported = True
        check(supported, "unlinked visual inference event")


def verify_view(root, row, gate, view):
    require(fingerprint(root, row, gate, view) in proofs(), "frame measurements differ from replay")
    if "paired_side" not in gate or gate.get("hold_reason"):
        return
    proof = probe_for(current_note(row))
    require(proof is not None, "missing signed contrast")
    _, signed, cue = proof
    side = int(gate["scores"][row["ad_id"]]["hybrid"] < 0)
    frames = view["frames"]
    eligible = list(range(len(frames)))
    if signed == side and re.search(
        r"\b(?:first|opening) second\b", gate["signoff"], re.IGNORECASE
    ):
        bounds = interval(row) if row["test"] else None
        start = bounds[0] if bounds else 0
        eligible = [
            i
            for i, f in enumerate(frames)
            if f["at_ms"] is not None and start <= f["at_ms"] < start + 1000
        ]
    require(bool(eligible), "no frame inside signed interval")

    def support(i):
        frame = frames[i]
        return bool(frame["read"]), frame["visibility"], frame["siglip"] + frame["clip"]

    cover = cue[0] == "exactly one image" and side
    selected = 0 if cover else max(eligible, key=support)
    require(view["selected"] == selected, "incorrect paired frame selection")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    output = parser.parse_args().export
    table = rebuild(Path(__file__).resolve().parents[1])
    print(
        "Distinct feature sets", len(table.splitlines()), hashlib.sha256(table.encode()).hexdigest()
    )
    if output:
        with output.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(table)
    else:
        require(
            table == PROOFS.read_text("ascii") and frozenset(table.splitlines()) == proofs(),
            "measurements changed",
        )

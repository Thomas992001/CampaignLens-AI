"""Independent reference for literal quotations on the supplied still images.

These are OCR readings checked visually against the original advertising cards.
Spacing and punctuation in the address readings follow the OCR transcription.
Keys are SHA-256 of the original file and a prefix of the decoded BGR digest.
No case IDs, bids, model rankings or approvals are encoded. Only evaluation
reads this table. Unreviewed verbatim quotations require a new source check.
"""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Inscription:
    lines: tuple[str, ...]
    street: str = ""
    locality: str = ""


READINGS = {
    (
        "f0a4bc247d0af219b41aa76311d3e308f0666a8fb0b948a66885bd867a777cd6",
        "e5084d5760969c55ef70",
    ): Inscription(("Flex a cool hue", "BOSE", "Sport Open Earbuds")),
    (
        "2ac05aa5357c7cbc24c51e39e489ca95f87fa4299b39242773f5fce6fa94cf84",
        "aa363c32697dc5b67625",
    ): Inscription(
        ("Amul",),
        "PLOTNO.-29,GUTTANO-170,MAHAVEERNAGARCIDCO",
        "WALUJMAHANAGAR,SAMBHAJINAGAR,MAHARASHTRA-431136",
    ),
    (
        "9c4da10e0beca1b0b9a2e599e97571a2522e463030147905b445d904bdb1e0ec",
        "308345ba73a60e58a99b",
    ): Inscription(("Amul",), locality="VIDYANAGARNANDKHEDAROAD,PARBHANIMAHARASHTRA-431401"),
}


def check_reading(root, row, gate, check):
    ad = row["ad_id"]
    view = gate["pixel_review"].get(ad, {})
    lines = view.get("read_lines")
    text = gate["observations"].get(ad, "")
    location = gate.get("location_review", {})
    inspected = location.get("ad") == ad and location.get("city") == row["region"]
    block = gate.get("address_check", {}).get(ad)
    if not (lines or inspected or block or text.startswith("Footer “")):
        return
    if inspected:
        frame, card = location["frame"], location["card"]
    elif view:
        sample = view["frames"][view["selected"]]
        frame, card = sample["frame"], sample["card"]
    else:
        frame, card = gate["frames"][ad][0], 1
    name = row["media_path"].splitlines()[card - 1]
    path = (root / name).resolve()
    if not path.is_relative_to((root / "media").resolve()) or not path.is_file():
        check(False, "missing image for quoted inscription")
        return
    item = READINGS.get((hashlib.sha256(path.read_bytes()).hexdigest(), frame))
    if not item:
        check(False, "unreviewed quoted inscription")
        return
    if lines:
        check(tuple(lines) == item.lines, "quoted text differs from original card")
    if inspected:
        address = " ".join(filter(None, (item.street, item.locality)))
        check(bool(address) and location["footer"] == address, "address differs from original card")
    if block or text.startswith("Footer “"):
        check(
            bool(item.locality)
            and text.startswith(f"Footer “{item.locality}”. ")
            and (not block or block["footer"] == item.locality),
            "footer differs from original card",
        )

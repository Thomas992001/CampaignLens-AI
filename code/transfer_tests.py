"""Test signed placements with unchanged paths, captions, timestamps and financial history.

Decoded substitutions stay in memory. Count substitutions, not independent images.
The same pixels can occur under several identifiers. A byte-identical control must
keep the original decision. A new path alone supplies no evidence for a rejection.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from evidence import Ledger, shortlist
from media import samples
from neural import Brain
from records import submitted_run
from review import screen

ROOT = Path(__file__).resolve().parents[1]
# Fixed release fixtures, used only in this test module.
CASES = (
    61,
    257,
    132,
    516,
    157,
    242,
    610,
    304,
    78,
    588,
    93,
    454,
    188,
    303,
    64,
    407,
    171,
    581,
    246,
    379,
    391,
    435,
    192,
    86,
)
GALLERY = (61, 132, 157, 610, 78, 93, 188, 64, 75, 101, 241, 305, 388, 452, 162)
EXTRA = (
    "ad_01",
    "ad_17",
    "ad_28",
    "ad_44",
    "ad_110",
    "ad_134",
    "ad_149",
    "ad_151",
    "ad_160",
    "ad_168",
)


def textures():
    rng = np.random.default_rng(67812)
    axis = np.arange(256, dtype="uint8")
    grid = (np.indices((256, 256)) // 16).sum(axis=0) % 2
    yield "noise", rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    yield "gradient", np.broadcast_to(axis[None, :, None], (256, 256, 3)).copy()
    yield "checker", cv2.cvtColor((grid * 255).astype("uint8"), cv2.COLOR_GRAY2BGR)


def audit(ledger, brain, *, verbose=False):
    saved = {r.case_id: r for r in submitted_run(ROOT)}

    def source(case):
        item = saved[f"case_{case}"]
        return item.request, shortlist(ledger.fetch(item.request))

    read = brain.inspect
    paths = {
        r["ad_id"]: r["media_path"]
        for n in GALLERY
        for r in source(n)[1]
        if (r["media_path"] or "").endswith(".jpg") and "\n" not in r["media_path"]
    }
    extras = {
        r["ad_id"]: r["media_path"]
        for item in saved.values()
        for r in ledger.fetch(item.request)
        if r["ad_id"] in EXTRA
    }
    assert len(extras) == len(EXTRA)
    sources = {
        i: read(ledger.root, p, read=True, compare=True)[0] for i, p in {**paths, **extras}.items()
    }
    sources.update({label: brain.frame(arr, read=False) for label, arr in textures()})
    counts = {"original": 0, "same pixels": 0, "JPEG": 0, "replaced": 0, "extra": 0}
    problems = []

    def check_case(case):
        req, rows = source(case)
        (ad,) = saved[f"case_{case}"].trace["media_review"]["allowed_ads"]
        path = next(r["media_path"] for r in rows if r["ad_id"] == ad)
        original = screen(req, rows, brain, ledger.root)
        assert original.get("allowed_ads") == [ad], (case, "original")
        counts["original"] += 1
        initial = original["frames"][ad]

        def probe(label, frame, kind, expected):
            def swap(root, media, *args, **kwargs):
                actual = read(root, media, *args, **kwargs)
                if media != path:
                    return actual
                return [dict(frame, at=f["at"], card=f["card"]) for f in actual]

            with patch.object(brain, "inspect", side_effect=swap):
                decision = screen(req, rows, brain, ledger.root).get("allowed_ads")
            if decision != expected:
                problems.append((case, label, expected, decision))
            counts[kind] += 1
            if verbose:
                print(case, ad, label, kind, decision)

        if path.endswith(".jpg") and "\n" not in path:
            raw = next(samples(ledger.root, path, 0, None))[2]
            ok, buf = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 82])
            assert ok
            pic = brain.frame(cv2.imdecode(buf, cv2.IMREAD_COLOR), read=True)
            assert pic["digest"] != initial[0]
            probe("re-encode", pic, "JPEG", [ad])

        for label, frame in sources.items():
            if any(label == r["ad_id"] for r in rows):
                continue
            same = initial == [frame["digest"]] * len(initial)
            kind = "same pixels" if same else ("extra" if label in extras else "replaced")
            probe(label, frame, kind, [ad] if same else [])

    for case in CASES:
        check_case(case)
    print("Pixel substitution checks", counts, "discrepancies", problems)
    assert counts == {"original": 24, "same pixels": 1, "JPEG": 13, "replaced": 718, "extra": 239}
    assert not problems


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verbose", action="store_true")
    db = Ledger(ROOT / "dataset")
    try:
        audit(db, Brain(), verbose=args.parse_args().verbose)
    finally:
        db.db.close()

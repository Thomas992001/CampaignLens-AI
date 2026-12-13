"""Counterfactual playback checks, using changing footage from other categories."""

from pathlib import Path
from unittest.mock import patch

from evidence import Ledger, shortlist
from media import samples
from neural import Brain
from records import submitted_run
from review import screen

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ("ad_13", "ad_21", "ad_41", "ad_107", "ad_113", "ad_50", "ad_140", "ad_196")
PLACEMENTS = (246, 379, 268, 627, 192, 86, 171, 581, 304, 391, 435)


def compare(ledger, brain):
    records = {r.case_id: r for r in submitted_run(ROOT)}
    inventory = {
        r["ad_id"]: r["media_path"]
        for item in records.values()
        for r in ledger.fetch(item.request)
        if r["ad_id"] in VIDEOS
    }
    candidates = (
        r for n in PLACEMENTS for r in shortlist(ledger.fetch(records[f"case_{n}"].request))
    )
    assert len(set(inventory.values())) == len(VIDEOS)
    assert set(inventory.values()).isdisjoint(r["media_path"] for r in candidates)
    read = brain.inspect
    clips = {}
    for name in VIDEOS:
        # Decode in timestamp order and keep only measured features after encoding.
        clip = []
        for card, at, pixels in samples(ledger.root, inventory[name], 0, 4500):
            f = brain.frame(pixels, read=True)
            brain.image_vector(f)
            brain.review_frame(f)
            clip.append(f)
        assert len({f["digest"] for f in clip}) > 1, name
        clips[name] = clip
        print(name, len(clip), "sampled frames")
    failures = []
    total = 0

    def placement(case):
        rec = records[f"case_{case}"]
        rows = shortlist(ledger.fetch(rec.request))
        (ad,) = rec.trace["media_review"]["allowed_ads"]
        path = next(r["media_path"] for r in rows if r["ad_id"] == ad)
        assert screen(rec.request, rows, brain, ledger.root).get("allowed_ads") == [ad]

        def apply(clip):
            def replace(root, media, *args, **kw):
                actual = read(root, media, *args, **kw)
                if media != path:
                    return actual
                # Keep the exposure times and card identity of the signed window.
                assert len(actual) > 1
                swap = [
                    dict(
                        clip[round(i * (len(clip) - 1) / (len(actual) - 1))],
                        at=f["at"],
                        card=f["card"],
                    )
                    for i, f in enumerate(actual)
                ]
                assert len({x["digest"] for x in swap}) > 1
                return swap

            with patch.object(brain, "inspect", side_effect=replace):
                return screen(rec.request, rows, brain, ledger.root)

        for name, clip in clips.items():
            decision = apply(clip)
            if decision.get("allowed_ads"):
                failures.append((case, name, decision["allowed_ads"]))
                view = decision["pixel_review"][ad]
                print(
                    "Unexpected match",
                    case,
                    name,
                    decision["scores"][ad],
                    view["target"],
                    view["mean_delta"],
                    view.get("clip_over_generic"),
                    view.get("siglip_over_generic"),
                )
        print(case, ad, "checked against", len(clips), "other videos", failures)

    for case in PLACEMENTS:
        placement(case)
        total += len(clips)
    print(
        total, "moving substitutions,", len(PLACEMENTS), "controls, unexpected approvals", failures
    )
    assert not failures


if __name__ == "__main__":
    db = Ledger(ROOT / "dataset")
    try:
        compare(db, Brain())
    finally:
        db.db.close()

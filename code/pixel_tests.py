"""Re-decode the actual media instead of accepting a self-consistent trace."""

import csv
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from evidence import Ledger


class FrameAudit:
    """No inference. Join by scoped ad, fetch the indicated card or video frame, hash BGR."""

    def __init__(self, root):
        self.root = root.resolve()
        self.cache = {}
        self.views = 0
        self.hashes = set()

    @staticmethod
    def digest(frame):
        return hashlib.sha256(np.ascontiguousarray(frame).data).hexdigest()[:20]

    def read_video(self, path, times):
        """Independently reconstruct source frame numbers from the trace times.

        Use a fresh stream per batch. Reuse intervening keyframes on a forward
        pass and seek only for large gaps. No encoder features enter the audit.
        """
        stream = cv2.VideoCapture(str(path))
        try:
            fps = stream.get(cv2.CAP_PROP_FPS)
            if not fps or None in times:
                raise ValueError("missing video time or frame rate")
            cursor = 0
            for t in sorted(times):
                index = round(t * fps / 1000)
                if index < 0 or round(1000 * index / fps) != t:
                    raise ValueError("invalid frame time")
                if index - cursor > 2 * fps:
                    if not stream.set(cv2.CAP_PROP_POS_FRAMES, index):
                        raise ValueError("unseekable video")
                elif not all(stream.grab() for _ in range(cursor, index)):
                    raise ValueError("truncated video")
                ok, image = stream.read()
                if not ok:
                    raise ValueError("missing video frame")
                self.cache[path, t] = self.digest(image)
                cursor = index + 1
        finally:
            stream.release()

    def decode(self, path, timestamp, batch=()):
        path = (self.root / path).resolve()
        if not path.is_relative_to(self.root / "media"):
            raise ValueError("media path")
        if (path, timestamp) not in self.cache:
            if path.suffix.lower() == ".mp4":
                missing = {t for t in batch if (path, t) not in self.cache}
                self.read_video(path, missing | {timestamp})
            else:
                if timestamp is not None:
                    raise ValueError("unexpected timestamp on a still")
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("failed to decode source")
                self.cache[path, None] = self.digest(image)
        return self.cache[path, timestamp]

    def check_samples(self, ad, files, samples):
        """Batch by card while keeping an independent check for every citation."""
        failures = []
        batches = defaultdict(list)
        for sample in samples:
            batches[sample["card"]].append(sample["at_ms"])
        for sample in samples:
            self.views += 1
            n = sample["card"]
            if type(n) is not int or n < 1 or n > len(files):
                failures.append("missing source card for " + ad)
                continue
            actual = self.decode(files[n - 1], sample["at_ms"], batches[n])
            self.hashes.add(actual)
            if actual != sample["frame"]:
                failures.append(f"source pixels differ for {ad} at {sample['at_ms']}")
        return failures

    def check(self, review, rows, peer=None, catalog=None):
        failed = []
        assets = {v["ad_id"]: (v["media_path"] or "").splitlines() for v in rows if v["eligible"]}
        groups = defaultdict(list)
        for kind in ("trial_source", "location_review"):
            if sample := review.get(kind):
                groups[sample["ad"]].append(sample)
        for ad, v in review.get("pixel_review", {}).items():
            groups[ad].extend(v["frames"])
        for ad, samples in review.get("supporting_frames", {}).items():
            groups[ad].extend(samples)
        for ad, samples in groups.items():
            failed.extend(self.check_samples(ad, assets.get(ad, []), samples))
        if peer:
            ad = peer["ad"]
            record = (catalog or {}).get(ad)
            if not record:
                failed.append("unknown peer creative")
            else:
                files = (record["media_path"] or "").splitlines()
                failed.extend(self.check_samples(ad, files, peer["samples"]))
        return failed


def negative_controls(data, rows, review, peer, catalog, pending):
    """Cross-check each representation once without inflating release counts."""
    for kind in sorted(pending):
        source = peer if kind == "peer" else review.get(kind)
        if not source:
            continue
        broken, other = deepcopy((review, peer))
        if kind == "peer":
            if not other["samples"]:
                continue
            sample = other["samples"][0]
        elif kind == "pixel_review":
            sample = next(iter(broken[kind].values()))["frames"][0]
        elif kind == "supporting_frames":
            sample = next(iter(broken[kind].values()))[0]
        else:
            sample = broken[kind]
        sample["frame"] = "0" * 20
        if not FrameAudit(data).check(broken, rows, other, catalog):
            raise AssertionError(f"failed to reject incorrect pixels in {kind}")
        pending.remove(kind)


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "dataset"
    ledger = Ledger(data)
    reader = FrameAudit(data)
    with (data / "marketing_requests.csv").open(encoding="utf-8-sig") as fp:
        qs = {r["case_id"]: r for r in csv.DictReader(fp)}
    counter = 0
    pending = {
        "pixel_review",
        "location_review",
        "trial_source",
        "supporting_frames",
        "peer",
    }
    with (base / "code/evaluation/traces.jsonl").open(encoding="utf8") as fp:
        for rec in map(json.loads, fp):
            rows = ledger.fetch(qs[rec["case_id"]])
            g = rec["media_review"]
            before = reader.views
            peer = rec.get("peer")
            issues = reader.check(g, rows, peer, ledger.peers)
            if issues:
                raise AssertionError(issues)
            if reader.views > before:
                counter += 1
                negative_controls(data, rows, g, peer, ledger.peers, pending)
    if pending:
        raise AssertionError(f"untested source types: {sorted(pending)}")
    print(
        counter,
        "cases,",
        reader.views,
        "source references,",
        len(reader.hashes),
        "distinct frames verified, five corrupt digests rejected",
    )

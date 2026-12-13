"""Decode the requested part of an original asset in chronological order."""

import math

import cv2
import numpy as np


def sample_indices(start, stop, fps):
    """Return unique frame indices inside [start, stop), in original milliseconds."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("invalid frame rate")
    length = stop - start
    if length <= 0:
        return []
    times = np.arange(start + min(240, length / 3), stop, max(650, length / 12)).tolist()
    times.extend([start + length * 0.5, stop - min(270, length / 5)])
    first = math.ceil(start * fps / 1000)
    indices = {max(first, math.floor(t * fps / 1000)) for t in times}
    return sorted(i for i in indices if 1000 * i / fps < stop)


def video_samples(path, start, end):
    """Walk small gaps without re-seeking through the preceding keyframe."""
    # Sparse sampling of short clips does not need a decoder per CPU core.
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not cap.isOpened():
            raise ValueError("unreadable video")
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) * 1000 / fps
        stop = duration if end is None else min(duration, end)
        cursor = 0
        for index in sample_indices(start, stop, fps):
            if index - cursor > fps:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError("failed video seek")
            else:
                for _ in range(cursor, index):
                    if not cap.grab():
                        raise ValueError("truncated video")
            ok, frame = cap.read()
            if not ok:
                raise ValueError("missing sampled frame")
            cursor = index + 1
            yield round(index * 1000 / fps), frame
    finally:
        cap.release()


def samples(root, media, start, end):
    """Yield card number, original timestamp and BGR array. Never infer from a path."""
    directory = (root / "media").resolve()
    for card, relative in enumerate((media or "").splitlines(), 1):
        path = (root / relative).resolve()
        if not path.is_relative_to(directory):
            raise ValueError("media outside dataset")
        if path.suffix.lower() == ".mp4":
            for at, frame in video_samples(path, start, end):
                yield card, at, frame
        else:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("unreadable image")
            yield card, None, image

"""Fast, offline regression tests for CPU and memory optimizations."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from evidence import Ledger
from independent import _dot, _vertices
from media import sample_indices
from neural import Brain
from planner import Planner
from records import read_csv


def fake_brain():
    """Spy on model requests without initializing weights or contacting a server."""
    brain = Brain()
    brain.ocr = Mock(return_value=([], 0))
    for name in ("image", "auditor_image"):
        encoder = Mock()
        encoder.run.return_value = [np.array([[3, 4]], dtype=np.float32)]
        brain.encoders[name] = encoder
    return brain


class RuntimeTests(unittest.TestCase):
    def test_shared_text_releases_sessions_but_retains_vectors(self):
        brain = Brain()
        for name in ("vision", "auditor_text"):
            model = Mock()
            model.run.return_value = [np.array([[3, 4]], dtype=np.float32)]
            brain.encoders[name] = model
        encoded = Mock(ids=[1, 0], attention_mask=[1, 0])
        with patch.object(brain, "tokenize", return_value=encoded):
            brain.prime(["Shop now", "Shop now"])
        self.assertFalse(brain.encoders)
        for name in ("vision", "auditor_text"):
            np.testing.assert_allclose(brain.embed("Shop now", name), [0.6, 0.8])
        self.assertEqual(brain.calls, {"vision": 1, "auditor_text": 1})
        self.assertEqual(brain.tokens, {"vision": 1, "auditor_text": 1, "padding": 1})

    def test_reject_incomplete_budget_constraints(self):
        for extra in ((), (12, 43)):
            with self.subTest(coefficients=extra):
                with self.assertRaisesRegex(ValueError, "constraint dimension"):
                    list(_vertices(["ad"], {extra: 100}))
                with self.assertRaises(ValueError):
                    _dot(extra, (1,))

    def test_no_frame_outside_served_interval(self):
        for fps in (12, 23.976, 25, 29.97, 30, 60):
            for start, stop in ((0, 5000), (1, 21), (5340, 8471), (1, 200001)):
                indices = sample_indices(start, stop, fps)
                self.assertEqual(indices, sorted(set(indices)))
                for index in indices:
                    self.assertTrue(start <= 1000 * index / fps < stop)
        self.assertEqual(sample_indices(0, 0, 30), [])
        with self.assertRaises(ValueError):
            sample_indices(0, 3000, 0)

    def test_inference_on_demand_in_both_orders(self):
        for reverse in (False, True):
            brain = fake_brain()
            source = np.full((200, 300, 3), 95, np.uint8)
            frame = brain.frame(source, read=False)
            self.assertFalse(brain.calls)
            reads = [brain.review_frame, brain.image_vector]
            if reverse:
                reads.reverse()
            reads[0](frame)
            self.assertIn(frame["digest"], brain.pixels)
            reads[1](frame)
            self.assertNotIn(frame["digest"], brain.pixels)
            duplicate = brain.frame(source.copy(), read=True)
            for reader in reads:
                np.testing.assert_allclose(reader(duplicate), [0.6, 0.8])
            self.assertEqual(brain.calls, {"image": 1, "auditor_image": 1, "ocr": 1})

    def test_partial_text_does_not_truncate_visual_evidence(self):
        brain = fake_brain()
        frames = [(1, n * 100, np.full((20, 30, 3), n, np.uint8)) for n in range(6)]
        with patch("neural.samples", return_value=frames) as decode:
            key = (Path("dataset"), "media/clip.mp4")
            prefix = brain.inspect(*key, read=True, read_limit=3)
            self.assertEqual(len(prefix), 6)
            self.assertEqual(brain.calls, {"ocr": 3})
            self.assertIs(prefix, brain.inspect(*key, read=True, read_limit=3))
            decode.assert_called_once()
            full = brain.inspect(*key, read=True)
            self.assertEqual(brain.calls, {"ocr": 6})
            self.assertEqual([f["digest"] for f in prefix], [f["digest"] for f in full])
            self.assertTrue(all(f["lines"] is not None for f in full))

    def test_planner_reuses_supplied_rows(self):
        data = Path(__file__).resolve().parents[1] / "dataset"
        request = read_csv(data / "sample_marketing_requests.csv")[0]
        ledger = Ledger(data)
        planner = Planner(ledger)
        rows = ledger.fetch(request)
        reference = planner.plan(request)
        with patch.object(ledger, "fetch", side_effect=AssertionError("duplicate query")):
            self.assertEqual(reference, planner.plan(request, rows=rows))

    def test_same_features_and_counts_for_serial_and_overlapped_inference(self):
        source = np.arange(180 * 120 * 3, dtype=np.uint8).reshape(180, 120, 3)
        batch = [(1, 100, source), (1, 300, source.copy())]
        results = []
        for cores in (2, 8):
            brain = fake_brain()
            with (
                patch("neural.samples", return_value=batch),
                patch("neural.os.cpu_count", return_value=cores),
            ):
                frames = brain.inspect(
                    Path("dataset"), "media/example.mp4", read=True, compare=True
                )
            for frame in frames:
                brain.image_vector(frame)
                brain.review_frame(frame)
            self.assertEqual(brain.calls, {"image": 1, "auditor_image": 1, "ocr": 1})
            self.assertFalse(brain.pixels)
            results.append(frames)
        self.assertEqual(*results)

    def test_failed_reader_never_publishes_incomplete_batch(self):
        brain = fake_brain()
        brain.ocr.side_effect = ValueError("reader failed")
        batch = [(1, None, np.zeros((30, 40, 3), dtype=np.uint8))]
        with (
            patch("neural.samples", return_value=batch),
            patch("neural.os.cpu_count", return_value=8),
        ):
            with self.assertRaisesRegex(ValueError, "reader failed"):
                brain.inspect(Path("dataset"), "media/example.jpg", read=True, compare=True)
            self.assertFalse(brain.assets)
            brain.ocr.side_effect = None
            retry = brain.inspect(Path("dataset"), "media/example.jpg", read=True, compare=True)
            self.assertEqual(retry[0]["lines"], [])
            self.assertEqual(brain.calls, {"image": 1, "auditor_image": 1, "ocr": 1})


if __name__ == "__main__":
    unittest.main()

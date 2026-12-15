"""Synthetic tests. Run with research/.venv, no camera, model or network required."""

from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

# Backend discovery includes test_*contract.py but has no research OpenCV.
if any(importlib.util.find_spec(name) is None for name in ("cv2", "numpy")):
    raise unittest.SkipTest("AI recording tests require the separate research environment")

import cv2
import numpy as np

from research.scripts import compare_recognition_inputs as offline
from research.scripts import record_gesture as raw
from research.scripts import test_live_recognition as live
from research.scripts.recording_state import (
    MAX_FRAMES, MIN_FRAMES, Recording, analyze, capture_timing, coverage,
)


def predictor_stub():
    predictor = Mock()
    predictor.predict.return_value = {
        "prediction": "doctor", "confidence": 0.5, "latency_ms": 12,
        "top_predictions": [{"label": "doctor", "confidence": 0.5}],
    }
    return predictor


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.take = Recording()
        self.predictor = predictor_stub()
        self.size = (640, 480)
        self.row = np.arange(134, dtype=np.float32)

    def capture(self, count=MIN_FRAMES):
        self.take.start()
        for i in range(count):
            self.take.append(self.row, i / 25, 0.01)

    def finish(self):
        return self.take.finish(self.predictor, self.size)

    def assert_consumed(self):
        self.assertFalse(self.take.pending)
        self.assertFalse(self.take.recording)
        self.assertEqual(self.take.features, [])
        self.assertEqual(self.take.times, [])
        self.assertIsNone(self.finish())

    def test_new_start_replaces_in_progress_and_completed_takes(self):
        self.capture()
        self.take.start()
        self.assertEqual(self.take.features, [])
        self.assertEqual(self.take.times, [])
        self.assertEqual(self.take.extraction_s, 0)
        self.capture()
        self.finish()
        self.take.start()
        self.assertIsNone(self.take.last)
        self.assertTrue(self.take.recording)

    def test_end_at_minimum_then_repeat(self):
        self.assertIsNone(self.finish())
        self.capture()
        report = self.finish()
        self.assertEqual(report.frames, 20)
        self.assertEqual(report.prediction["prediction"], "doctor")
        self.assertAlmostEqual(report.extraction_s, 0.2)
        self.assertEqual(report.size, self.size)
        self.assert_consumed()
        self.predictor.predict.assert_called_once()
        self.assertEqual(self.predictor.predict.call_args.kwargs, {"top_k": 5})

    def test_empty_and_short_takes_consumed(self):
        for count in (0, MIN_FRAMES - 1):
            with self.subTest(frames=count):
                self.capture(count)
                self.assertIn("Too few", self.finish().rejection)
                self.assert_consumed()
        self.predictor.predict.assert_not_called()

    def test_pose_only_and_incomplete_hand_pairs_rejected(self):
        self.row[50:] = np.nan
        for x in (np.nan, 0.25):
            self.row[50] = x
            self.capture()
            self.assertIn("No valid hand", self.finish().rejection)
            self.assert_consumed()
        self.predictor.predict.assert_not_called()

    def test_reset_discards_pending_and_displayed_prediction(self):
        self.capture()
        self.take.reset()
        self.assert_consumed()
        self.predictor.predict.assert_not_called()
        self.capture()
        self.finish()
        self.assertIn("doctor", live.status(self.take))
        self.take.reset()
        self.assertIn("No prediction", live.status(self.take))
        self.assert_consumed()

    def test_full_stops_capture_but_allows_one_end(self):
        self.capture(MAX_FRAMES + 5)
        self.assertFalse(self.take.recording)
        self.assertTrue(self.take.pending)
        self.assertEqual(self.finish().frames, 169)
        self.assertEqual(self.predictor.predict.call_args.args[0].shape, (169, 134))
        self.assert_consumed()
        self.predictor.predict.assert_called_once()

    def test_oversized_offline_clip_is_rejected_without_truncation(self):
        report = analyze(np.ones((170, 134)), self.predictor, self.size, 0.1)
        self.assertIn("Too many", report.rejection)
        self.assertEqual(report.frames, 170)
        self.predictor.predict.assert_not_called()

    def test_failure_consumes_and_removes_timing_hooks(self):
        self.predictor.predict.side_effect = RuntimeError("synthetic failure")
        self.capture()
        self.assertIn("synthetic failure", self.finish().rejection)
        self.assert_consumed()
        self.predictor.predict.assert_called_once()
        self.predictor.model.register_forward_hook.return_value.remove.assert_called_once()
        self.predictor.model.register_forward_pre_hook.return_value.remove.assert_called_once()
        self.predictor.predict.side_effect = None
        self.capture()
        self.assertIsNotNone(self.finish().prediction)

    def test_input_ownership_and_finite_coverage(self):
        seq = np.full((4, 134), np.nan, dtype=np.float32)
        seq[0, 48:52] = 0  # last pose point and first left point
        seq[1, 132:134] = 1
        seq[2, 90:94] = 0.1  # last left and first right
        seq[3, 50:52] = (0.2, np.inf)
        original = seq.copy()
        metrics = coverage(seq)
        self.assertAlmostEqual(metrics.pop("missing coordinates"), 100 * (1 - 11/536))
        self.assertEqual(metrics, {"pose": 25, "left": 50, "right": 50,
                                   "any hand": 75, "both hands": 25})
        np.testing.assert_array_equal(seq, original)

    def test_buffer_snapshots_and_predictor_cannot_mutate_source(self):
        self.capture()
        self.row.fill(7)
        self.finish()
        captured = self.predictor.predict.call_args.args[0]
        np.testing.assert_array_equal(captured[0], np.arange(134))
        source = np.ones((20, 134), dtype=np.float32)
        self.predictor.predict.side_effect = lambda x, top_k: x.fill(0)
        analyze(source, self.predictor, self.size, 0.1)
        self.assertTrue((source == 1).all())

    def test_capture_uses_intervals_and_handles_unknown_fps(self):
        self.assertEqual(capture_timing([10, 10.1, 10.5]), (0.5, 4.0))
        self.assertEqual(capture_timing([5]), (0, None))
        self.assertEqual(capture_timing([]), (0, None))


class CameraTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name).resolve()
        self.enterContext(patch.object(raw, "OUTPUT", self.folder))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.image = np.zeros((64, 96, 3), dtype=np.uint8)
        self.image[:, :30, 1] = 200  # asymmetric, so a flip changes the pixels

    def camera(self, keys):
        cap = self.enterContext(patch.object(cv2, "VideoCapture")).return_value
        cap.get.return_value = 30.0
        cap.read.return_value = (True, self.image)
        self.enterContext(patch.object(cv2, "waitKey", side_effect=map(ord, keys)))
        self.enterContext(patch.object(cv2, "imshow"))
        self.destroy = self.enterContext(patch.object(cv2, "destroyAllWindows"))
        return cap

    def test_live_keys_and_cleanup(self):
        cap = self.camera("S" + " " * 19 + "Eerq")
        predictor = predictor_stub()
        extractor = Mock()
        extractor.extract.return_value = {
            "features": np.ones(134), "frame": self.image, "hands_detected": 1,
        }
        live.run(0, predictor, lambda: extractor, "doctor")
        predictor.predict.assert_called_once()
        self.assertIs(extractor.extract.call_args.args[0], self.image)
        self.assertIn("No pending recording", self.output.getvalue())
        cap.release.assert_called_once()
        extractor.close.assert_called_once()
        self.destroy.assert_called_once()

    def test_live_extraction_exception_releases_all_resources(self):
        cap = self.camera("")
        extractor = Mock()
        extractor.extract.side_effect = RuntimeError("extract failed")
        with self.assertRaisesRegex(RuntimeError, "extract failed"):
            live.run(0, predictor_stub(), lambda: extractor, None)
        cap.release.assert_called_once()
        extractor.close.assert_called_once()
        self.destroy.assert_called_once()

    def test_raw_reset_and_save_unmirrored_without_overlays(self):
        cap = self.camera("s res e")
        original = self.image.copy()
        with patch.object(raw, "save_take") as save:
            raw.record(1, "doctor", "test.avi")
        save.assert_called_once()
        frames, times = save.call_args.args[-2:]
        self.assertEqual((len(frames), len(times)), (2, 2))
        for frame in frames:
            np.testing.assert_array_equal(frame, original)
        cap.release.assert_called_once()
        self.destroy.assert_called_once()

    def test_raw_byte_limit(self):
        cap = self.camera("s   e")
        with patch.object(raw, "MAX_BYTES", self.image.nbytes * 2), \
                patch.object(raw, "save_take") as save:
            raw.record(0, "doctor", None)
            self.assertEqual(len(save.call_args.args[-2]), 2)
        cap.release.assert_called_once()

    def test_raw_time_limit_and_no_late_frames(self):
        self.camera("s  e")
        # Read before S, start, one accepted frame, deadline and a later E.
        with patch.object(raw, "perf_counter", side_effect=[0, 0.1, 0.2, 10.1, 12]), \
                patch.object(raw, "save_take") as save:
            raw.record(0, "doctor", None)
        self.assertEqual(save.call_args.args[-1], [0.2])

    def test_camera_read_failure_releases_and_saves_nothing(self):
        cap = self.camera("s")
        cap.read.side_effect = [(True, self.image), (False, None)]
        with self.assertRaisesRegex(OSError, "read failed"):
            raw.record(0, "doctor", None)
        cap.release.assert_called_once()
        self.destroy.assert_called_once()
        self.assertFalse(list(self.folder.iterdir()))

    def test_raw_quit_discards(self):
        self.camera("s q")
        raw.record(0, "hospital", None)
        self.assertFalse(list(self.folder.iterdir()))

    def test_writer_failure_does_not_leave_empty_files(self):
        path = raw.destination("doctor", "test.avi")
        with patch.object(cv2, "VideoWriter") as writer:
            writer.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(OSError, "writer"):
                raw.save_take(path, "doctor", 0, 30, [self.image], [1])
            writer.return_value.release.assert_called_once()
        self.assertFalse(list(self.folder.iterdir()))

    def test_reject_external_names_and_never_overwrite(self):
        with self.assertRaises(ValueError):
            raw.destination("doctor", "../test.avi")
        path = raw.destination("doctor", "test.avi")
        path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            raw.save_take(path, "doctor", 0, 30, [self.image], [1])
        self.assertEqual(path.read_bytes(), b"existing")
        self.assertFalse(path.with_suffix(".json").exists())

    def test_lossless_check_detects_mirrored_pixels_and_releases_reader(self):
        path = self.folder / "test.avi"
        path.write_bytes(b"synthetic")
        with patch.object(cv2, "VideoCapture") as reader:
            reader.return_value.read.return_value = (True, cv2.flip(self.image, 1))
            with self.assertRaisesRegex(OSError, "verification failed"):
                raw.verify_video(path, [self.image])
            reader.return_value.release.assert_called_once()

    def test_synthetic_lossless_round_trip_and_same_frame_comparison(self):
        path = raw.destination("doctor", "synthetic.avi")
        images = [self.image + i for i in range(20)]
        times = [i/25 + (i % 2) * 0.005 for i in range(20)]
        raw.save_take(path, "doctor", 0, 30, images, times)
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["frame_times_s"], times)
        self.assertEqual(metadata["frames"], len(images))
        trackers = [Mock(), Mock()]
        for tracker in trackers:
            tracker.extract.return_value = {"features": np.ones(134)}
        reports = offline.compare(path, "doctor", predictor_stub(), Mock(side_effect=trackers), path)
        self.assertEqual(set(reports), {"fresh", "primed"})
        for tracker, count in zip(trackers, (20, 40)):
            tracker.close.assert_called_once()
            self.assertEqual(tracker.extract.call_count, count)
            for call, image in zip(tracker.extract.call_args_list[-20:], images):
                np.testing.assert_array_equal(call.args[0], image)
                self.assertFalse(call.kwargs["draw"])
        with self.assertRaisesRegex(ValueError, "label"):
            offline.capture_times(path, len(images), (96, 64), "police")


if __name__ == "__main__":
    unittest.main()

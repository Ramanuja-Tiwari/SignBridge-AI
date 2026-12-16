"""Offline localization contracts. Synthetic tensors and mocked decoders only."""

from collections import OrderedDict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

if any(find_spec(n) is None for n in ("torch", "torchvision", "numpy", "cv2")):
    raise unittest.SkipTest("Use research Python for localization contracts")

import numpy as np
import torch

from research.scripts import evaluate_isl_fs_dense_localization as ev
from research.scripts import isl_fs_dense_localizer as loc
from research.scripts import test_isl_fs_dense_localizer as guard


class Intervals(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(loc.intervals([], []), [])
        self.assertEqual(loc.intervals([.949, 0], [0, 1]), [])

    def test_inclusive_threshold_and_minimum(self):
        region, = loc.intervals([.94999, .95, .96], [0, .1, .6])
        self.assertEqual((region["start_frame"], region["end_frame"]), (1, 2))
        self.assertEqual(region["passing_frames"], 2)

    def test_short_or_single(self):
        self.assertEqual(loc.intervals([1, 1, 0, 1], [0, .4999, .6, 1]), [])

    def test_merge_first_includes_gap(self):
        region, = loc.intervals([1, 1, 0, 1, 1], [0, .2, .24, .5, .6])
        self.assertEqual(region["frame_count"], 5)
        self.assertEqual(region["score_mean"], .8)
        self.assertEqual(region["passing_frames"], 4)

    def test_multiple_irregular(self):
        result = loc.intervals([1, 1, 0, 1, 1], [0, .52, .65, .821, 1.5])
        self.assertEqual([(r["start_frame"], r["end_frame"]) for r in result], [(0, 1), (3, 4)])

    def test_bad_timestamps(self):
        for times in ([0, 0], [1, .5], [-1, 0], [0, float("inf")], [0, float("nan")], [0]):
            with self.assertRaises(ValueError):
                loc.intervals([1, 1], times)

    def test_bad_scores(self):
        for value in (float("nan"), -1, 1.1):
            with self.assertRaises(ValueError):
                loc.intervals([value], [0])


class Classifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    def test_bad_digest_before_deserialization(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"wrong.pt"
            path.write_bytes(b"bad")
            with patch.object(loc, "WEIGHTS", path), patch.object(loc, "SIZE", 3), \
                    patch.object(torch, "load") as load, self.assertRaisesRegex(ValueError, "SHA"):
                loc.load_localizer()
            load.assert_not_called()

    def test_unsafe_globals(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"fake.pt"
            path.write_bytes(b"test")
            with patch.object(loc, "WEIGHTS", path), patch.object(loc, "SIZE", 4), \
                    patch.object(loc, "DIGEST", loc.sha256(b"test").hexdigest()), \
                    patch.object(torch.serialization, "get_unsafe_globals_in_checkpoint", return_value=["bad"]), \
                    patch.object(torch, "load") as load, self.assertRaisesRegex(ValueError, "Unsafe"):
                loc.load_localizer()
            load.assert_not_called()

    def test_wrong_wrapper_and_keys(self):
        for state in ({}, OrderedDict([("wrong", torch.ones(1))])):
            with self.assertRaises(ValueError):
                loc.restore(state)

    def test_bad_tensor_shape_dtype_finite(self):
        linear = torch.nn.Linear(2, 1)
        for tensor in (torch.zeros(3), torch.zeros(1, 2, dtype=torch.int64),
                       torch.tensor([[float("nan"), 0]])):
            state = linear.state_dict()
            state["weight"] = tensor
            with patch.object(loc, "resnet18", return_value=linear), self.assertRaises(ValueError):
                loc.restore(state)

    def test_labels_and_batches(self):
        calls = []

        def infer(batch):
            calls.append(len(batch))
            result = torch.zeros(len(batch), 27)
            result[:, 26] = 10
            return result

        model = Mock(side_effect=infer)
        model.modules.return_value = []
        scores, ids = loc.classify(model, torch.zeros((65, 3, 224, 224)))
        self.assertEqual(calls, [64, 1])
        self.assertEqual(ids, [26]*65)
        self.assertAlmostEqual(scores[0], 1/(1+26*np.exp(-10)), places=5)
        self.assertEqual(loc.VOCABULARY[0]+loc.VOCABULARY[26], " z")

    def test_invalid_logits(self):
        for bad in (torch.zeros(1, 28), torch.full((1, 27), float("nan"))):
            model = Mock(return_value=bad)
            model.modules.return_value = []
            with self.assertRaises(ValueError):
                loc.classify(model, torch.zeros(1, 3, 224, 224))

    def test_pixel_format_and_training_mode(self):
        for tensor in (torch.zeros(1, 3, 200, 224), torch.zeros(1, 3, 224, 224, dtype=torch.uint8)):
            with self.assertRaises(ValueError):
                loc.classify(torch.nn.Identity().eval(), tensor)
        with self.assertRaises(ValueError):
            loc.classify(torch.nn.Identity(), torch.zeros(1, 3, 224, 224))


class Video(unittest.TestCase):
    def decode(self, frames, pts, count=2, width=3, height=2):
        cap = Mock()
        cap.get.side_effect = [30, count, width, height, *pts]
        cap.read.side_effect = [(True, f) for f in frames]+[(False, None)]
        with patch.object(loc.cv2, "VideoCapture", return_value=cap):
            try:
                return loc.decode(Path("fake.mp4"))
            finally:
                cap.release.assert_called_once()

    def test_original_preprocessing_and_pts(self):
        frames = [np.full((2, 3, 3), [n, 57, 255], np.uint8) for n in (10, 150)]
        pixels, times, _ = self.decode(frames, [100, 142])
        self.assertAlmostEqual(times[-1], .042)
        torch.testing.assert_close(pixels, loc.fs.preprocess_bgr(frames, paper_mode=False), rtol=0, atol=0)

    def test_truncated_excess_wrong_shape_and_pts(self):
        frame = np.zeros((2, 3, 3), np.uint8)
        for frames, times in [([frame], [0]), ([frame]*3, [0, 30]),
                              ([frame]*2, [30, 30]), ([frame[:1]], [0])]:
            with self.assertRaises(ValueError):
                self.decode(frames, times)

    def test_caps_before_read(self):
        for args in [(2001, 3, 2), (1000, 3, 2), (5, 4097, 2), (5, 0, 1)]:
            with self.assertRaises(ValueError):
                self.decode([], [], *args)

    def test_exact_inclusive_handoff(self):
        pixels = torch.arange(5)
        logits = torch.zeros(3, 28)
        logits[:, 2] = 1
        with patch.object(ev.bounded, "predict", return_value=logits) as predict:
            result = ev.handoff(None, pixels, dict(start_frame=1, end_frame=3))
        self.assertEqual(predict.call_args.args[1].tolist(), [1, 2, 3])
        self.assertEqual(result["raw_transcript"], "a")

    def test_long_and_invalid_boundaries(self):
        pixels = torch.zeros(401)
        with patch.object(ev.bounded, "predict") as predict:
            self.assertEqual(ev.handoff(None, pixels, dict(start_frame=0, end_frame=400))["status"],
                             "unsupported")
            with self.assertRaises(ValueError):
                ev.handoff(None, pixels, dict(start_frame=-1, end_frame=3))
            predict.assert_not_called()

    def test_no_recognition_without_detections(self):
        video = torch.zeros(2), [0, 1], 1, dict(filename="synthetic")
        with patch.object(loc, "classify", return_value=([.1, .2], [1, 2])), \
                patch.object(ev.bounded, "predict") as predict:
            self.assertEqual(ev.evaluate(None, None, video)["detections"], [])
            predict.assert_not_called()

    def test_synthetic_rate_mismatch(self):
        with self.assertRaises(ValueError):
            ev.synthetic([(None, None, 25, {}), (None, None, 30, {})])

    def test_preview_renders_and_quits_without_opening_media(self):
        video = torch.zeros(2, 3, 224, 224), [0., .04], 25., {}
        result = dict(detections=[dict(start_frame=0, end_frame=1)], frame_scores=[.99, .98])
        with patch.object(ev.cv2, "VideoCapture") as capture, patch.object(ev.cv2, "imshow") as show, \
                patch.object(ev.cv2, "waitKey", return_value=ord("q")), \
                patch.object(ev.cv2, "destroyAllWindows") as close:
            ev.preview(video, result)
        capture.assert_not_called()
        self.assertEqual(show.call_args.args[1].shape, (480, 480, 3))
        show.assert_called_once()
        close.assert_called_once()

    def test_only_frozen_inputs(self):
        args = Mock(clip="../other.mp4")
        with patch.object(ev, "clips", return_value=[{"filename": "approved.mp4"}]), \
                patch.object(loc, "load_localizer") as model, self.assertRaises(ValueError):
            ev.run(args)
        model.assert_not_called()

    def test_exclusive_output(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"dummy.json"
            guard.save(path, {"test": 1})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                guard.save(path, {})
            self.assertEqual(before, path.read_bytes())


if __name__ == "__main__":
    unittest.main()

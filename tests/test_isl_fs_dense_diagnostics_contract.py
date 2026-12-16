"""Synthetic diagnostics and bounded pixel contracts. No media or weights required."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if any(find_spec(name) is None for name in ("torch", "torchvision", "cv2", "numpy")):
    raise unittest.SkipTest("Research interpreter required")

import numpy as np
import torch

from research.scripts import diagnose_isl_fs_dense_recognition as diag
from research.scripts import isl_fs_dense_bounded_decode as bounded
from research.scripts import isl_fs_dense_recognizer as fs


def logits(tokens):
    matrix = torch.zeros(len(tokens), fs.CLASSES)
    for t, token in enumerate(tokens):
        matrix[t, token] = 6
    return matrix


class TraceTests(unittest.TestCase):
    def test_blank_separates_repeats(self):
        result = diag.trace("aa", logits([2, 2, 0, 2, 2]))
        self.assertEqual(result["raw_prediction"], "aa")
        self.assertEqual(result["blank_frames"], 1)
        self.assertEqual([r["end"] for r in result["runs"]], [1, 2, 4])
        self.assertEqual(result["softmax_id_differences"], 0)

    def test_repeat_without_blank(self):
        result = diag.trace("aa", logits([2, 2, 2]))
        self.assertEqual(result["raw_prediction"], "a")
        self.assertEqual(result["deletion_gaps"][0]["reference_index"], 0)
        self.assertIsNone(result["deletion_gaps"][0]["peak_in_gap"])

    def test_edges_and_internal_space(self):
        result = diag.trace("a b", logits([1, 2, 1, 3, 1]))
        self.assertEqual(result["before_strip"], " a b ")
        self.assertEqual(result["raw_prediction"], "a b")
        self.assertEqual(result["deletion_gaps"], [])

    def test_missing_space_runner_up(self):
        matrix = logits([2, 0, 0, 3])
        matrix[1, 2] = 2  # Unambiguous second place on the other blank frame.
        matrix[2, 1] = 5
        result = diag.trace("a b", matrix)
        gap, = result["deletion_gaps"]
        self.assertEqual((gap["gap_start"], gap["gap_stop_exclusive"]), (1, 3))
        self.assertEqual(gap["runner_up_frames"], 1)
        frame = result["smallest_margin"]
        self.assertEqual(frame[:2], [2, "blank"])
        self.assertAlmostEqual(frame[6], frame[2]-frame[4])

    def test_all_blank_and_shared_gap(self):
        result = diag.trace("ab", logits([0, 0, 0]))
        self.assertIsNone(result["weakest_emission"])
        self.assertEqual(len(result["deletion_gaps"]), 2)
        self.assertEqual(result["longest_blank"]["end"], 2)

    def test_alignment_ties_and_edges(self):
        self.assertEqual(diag.deletion_slots("ab", "ba"), [])
        self.assertEqual(diag.deletion_slots("abcd", "bc"), [(0, 0), (3, 2)])
        self.assertEqual(diag.deletion_slots("a", "xxa"), [])

    def test_reject_nonfinite(self):
        matrix = logits([0])
        matrix[0, 4] = float("nan")
        with self.assertRaises(ValueError):
            diag.trace("a", matrix)

    def test_unknown_filename_rejected_before_loading(self):
        with patch.object(diag, "cases", return_value=([{"filename": "known.mp4"}], {})), \
                patch.object(diag.sys, "addaudithook"), patch.object(fs, "load_recognizer") as load, \
                patch.object(torch, "set_num_interop_threads"), patch.object(torch, "set_num_threads"), \
                patch.object(diag.held.cv2, "setNumThreads"), self.assertRaises(ValueError):
            diag.worker(Mock(), "../other.mp4")
        load.assert_not_called()

    def test_stop_before_long_if_equivalence_fails(self):
        with patch.object(diag, "cases", return_value=([{}], {})), \
                patch.object(diag.sys, "addaudithook"), patch.object(fs, "load_recognizer"), \
                patch.object(torch, "set_num_interop_threads"), patch.object(torch, "set_num_threads"), \
                patch.object(diag.held.cv2, "setNumThreads"), \
                patch.object(diag, "inspect_supported", side_effect=AssertionError), \
                patch.object(diag, "long_modes") as long, self.assertRaises(AssertionError):
            diag.worker(Mock(), None)
        long.assert_not_called()

    def test_preserve_report(self):
        with patch.object(diag, "OUTPUT", Path(__file__)), patch.object(diag.sys, "addaudithook"), \
                patch.object(diag.sys, "argv", ["diag", "--report"]), patch.object(diag.sys, "stderr"), \
                patch.object(diag, "supervised") as run, self.assertRaises(SystemExit):
            diag.main()
        run.assert_not_called()


class BoundedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    def setUp(self):
        self.cap = Mock()
        self.frames = [np.full((5, 7, 3), [i, 10, 255-i], dtype=np.uint8) for i in range(221)]

    def run_decode(self, count, frames, paper=False):
        self.cap.get.side_effect = [30, count, 7, 5]
        self.cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
        with patch.object(bounded.cv2, "VideoCapture", return_value=self.cap):
            return bounded.sequential_pixels(Path("fixture.mp4"), paper_mode=paper)

    def test_long_full_pixels(self):
        pixels, meta = self.run_decode(221, self.frames)
        self.assertEqual(meta["selected_indices"], list(range(221)))
        torch.testing.assert_close(pixels, fs.preprocess_bgr(self.frames, paper_mode=False),
                                   rtol=0, atol=0)
        self.cap.release.assert_called_once()

    def test_long_paper_pixels(self):
        pixels, meta = self.run_decode(221, self.frames, True)
        self.assertEqual(len(pixels), 200)
        self.assertEqual(meta["selected_indices"], fs.frame_indices(221, paper_mode=True).tolist())
        torch.testing.assert_close(pixels, fs.preprocess_bgr(self.frames, paper_mode=True),
                                   rtol=0, atol=0)

    def test_omitted_frames_validated(self):
        omitted = next(i for i in range(221) if i not in fs.frame_indices(221, paper_mode=True))
        self.frames[omitted] = None
        with self.assertRaises(ValueError):
            self.run_decode(221, self.frames, True)
        self.cap.release.assert_called_once()

    def test_excess_and_truncated(self):
        for count in (2, 4):
            with self.assertRaises(ValueError):
                self.run_decode(count, self.frames[:3])

    def test_caps_before_decode(self):
        for count, paper in [(401, False), (2001, True), (0, False)]:
            with self.assertRaises(ValueError):
                self.run_decode(count, [], paper)
        self.cap.read.assert_not_called()

    def test_memory_guard(self):
        with patch.object(fs, "MAX_INPUT_BYTES", 100), self.assertRaises(ValueError):
            self.run_decode(5, self.frames[:5])
        self.cap.read.assert_not_called()

    def test_mismatched_pixels_and_logits(self):
        pixels = torch.zeros(2)
        base = SimpleNamespace(logits=logits([2]), transcript="a")
        with self.assertRaises(AssertionError):
            bounded.check_equivalence(pixels, pixels+1, base, base.logits)
        with self.assertRaises(AssertionError):
            bounded.check_equivalence(pixels, pixels, base, logits([3]))
        self.assertTrue(bounded.check_equivalence(pixels, pixels, base, base.logits)["identical_ids"])


if __name__ == "__main__":
    unittest.main()

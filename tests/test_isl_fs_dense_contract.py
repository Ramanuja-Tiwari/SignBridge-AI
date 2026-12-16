"""Offline unit contracts. The real signer checkpoint is only used by the smoke script."""

from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

if any(find_spec(name) is None for name in ("torch", "torchvision", "cv2", "numpy")):
    raise unittest.SkipTest("ISL-FS contracts require the research interpreter")

import cv2
import numpy as np
import torch

from research.scripts import isl_fs_dense_recognizer as fs


class PixelTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.array([[[[255, 127, 0], [24, 12, 221]]]], dtype=np.uint8)

    def test_empty(self):
        for frames in ([], np.empty((0, 2, 2, 3), np.uint8)):
            with self.assertRaises(ValueError):
                fs.preprocess_bgr(frames, paper_mode=False)

    def test_malformed_frames(self):
        for bad in (None, np.zeros((2, 3)), np.zeros((2, 2, 4), np.uint8),
                    np.zeros((0, 1, 3), np.uint8), np.zeros((2, 1, 3), np.float32)):
            with self.subTest(shape=getattr(bad, "shape", None)), self.assertRaises(ValueError):
                fs.preprocess_bgr([bad], paper_mode=True)

    def test_bgr_becomes_rgb(self):
        pixels = fs.preprocess_bgr(self.frames, paper_mode=False)
        raw = pixels[0, :, 0, 0] * torch.tensor(fs.STD) + torch.tensor(fs.MEAN)
        torch.testing.assert_close(raw, torch.tensor([0.0, 127 / 255, 1.0]))

    def test_imagenet_normalization(self):
        black = np.zeros_like(self.frames)
        channel = fs.preprocess_bgr(black, paper_mode=False)[0, :, 0, 0]
        expected = torch.tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225])
        torch.testing.assert_close(channel, expected)

    def test_layout_and_dtype(self):
        pixels = fs.preprocess_bgr([self.frames[0]] * 3, paper_mode=True)
        self.assertEqual(pixels.shape, (3, 3, 224, 224))
        self.assertEqual(pixels.dtype, torch.float32)

    def test_resize_matches_linear_rgb_reference(self):
        rgb = self.frames[0, :, :, ::-1].copy()
        ref = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        pixels = fs.preprocess_bgr(self.frames, paper_mode=False)[0].permute(1, 2, 0)
        raw = pixels.numpy() * fs.STD + fs.MEAN
        np.testing.assert_allclose(raw, ref / 255.0, atol=1e-6)

    def test_input_not_mutated(self):
        before = self.frames.copy()
        fs.preprocess_bgr(self.frames, paper_mode=True)
        np.testing.assert_array_equal(before, self.frames)

    def test_short_sequences_unchanged(self):
        for n in (1, 17, 199, 200):
            np.testing.assert_array_equal(fs.frame_indices(n, paper_mode=True), np.arange(n))

    def test_long_sampling_explicit(self):
        expected = [i * 300 // 199 for i in range(200)]
        np.testing.assert_array_equal(fs.frame_indices(301, paper_mode=True), expected)
        np.testing.assert_array_equal(fs.frame_indices(301, paper_mode=False), np.arange(301))

    def test_temporal_order(self):
        frames = [np.full((1, 1, 3), v, np.uint8) for v in (65, 0, 220, 12)]
        samples = fs.preprocess_bgr(frames, paper_mode=True)[:, 0, 0, 0]
        values = ((samples * 0.229 + 0.485) * 255).round().tolist()
        self.assertEqual(values, [65, 0, 220, 12])

    def test_resource_limits_before_allocation(self):
        for n, paper in ((401, False), (2_001, True)):
            with self.assertRaises(ValueError):
                fs.frame_indices(n, paper_mode=paper)
        oversized = np.zeros((1, 4097, 3), np.uint8)
        repeated = np.broadcast_to(self.frames[0, 0, 0], (2048, 2048, 3))
        for frames in ([oversized], [repeated] * 50):
            with patch.object(cv2, "resize") as resize, self.assertRaises(ValueError):
                fs.preprocess_bgr(frames, paper_mode=True)
            resize.assert_not_called()


class DecodingTests(unittest.TestCase):
    def test_blank_only(self):
        self.assertEqual(fs.decode_ids([0, 0, 0]), "")

    def test_consecutive_duplicates(self):
        self.assertEqual(fs.decode_ids([2, 2, 2, 27, 27]), "az")

    def test_blank_separates_repeats(self):
        self.assertEqual(fs.decode_ids([3, 0, 3]), "bb")

    def test_spaces(self):
        self.assertEqual(fs.decode_ids([1, 2, 1, 1, 3, 1]), "a b")
        self.assertEqual(fs.decode_ids([2, 1, 0, 1, 3]), "a  b")

    def test_invalid_ids(self):
        for label in (-1, 28, 99, 0.5, True):
            with self.subTest(label=label), self.assertRaises(ValueError):
                fs.decode_ids([label])

    def test_greedy_logits(self):
        logits = torch.eye(28)[[0, 9, 9, 10, 1, 0]]
        self.assertEqual(fs.decode_logits(logits), "hi")

    def test_nonfinite_logits(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            logits = torch.zeros(2, 28)
            logits[0, 8] = value
            with self.assertRaises(ValueError):
                fs.decode_logits(logits)

    def test_invalid_logits_shape(self):
        for shape in ((1, 27), (1, 29), (0, 28), (28,)):
            with self.assertRaises(ValueError):
                fs.decode_logits(torch.zeros(shape))


class RestorationTests(unittest.TestCase):
    def test_invalid_checkpoint_fails_before_unpickling(self):
        with patch.object(torch, "load") as loader, self.assertRaises(ValueError):
            fs.load_recognizer(Path(__file__))
        loader.assert_not_called()

    def test_wrong_digest_rejected_even_when_size_matches(self):
        with patch.object(fs, "CHECKPOINT_BYTES", Path(__file__).stat().st_size), \
                patch.object(torch, "load") as loader, self.assertRaisesRegex(ValueError, "SHA-256"):
            fs.load_recognizer(Path(__file__))
        loader.assert_not_called()

    def test_initialization_no_network(self):
        with patch.object(fs, "resnet18", wraps=fs.resnet18) as factory, \
                patch("socket.socket.connect", side_effect=AssertionError("network")) as connect:
            model = fs.DenseRecognizer()
        factory.assert_called_once_with(weights=None)
        connect.assert_not_called()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 14_359_160)

    def test_strict_restoration_rejects_missing_auxiliary_head(self):
        state = fs.DenseRecognizer().state_dict()
        del state["frame_classifier.1.weight"]
        with self.assertRaisesRegex(ValueError, "names"):
            fs._restore(state)

    def test_shape_mismatch_rejected(self):
        state = fs.DenseRecognizer().state_dict()
        state["cnn.conv1.weight"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "cnn.conv1"):
            fs._restore(state)

    def test_batch_limit_and_evaluation_required(self):
        model = fs.DenseRecognizer()
        frame = np.zeros((1, 4, 4, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "evaluation"):
            fs.recognize(model, frame, paper_mode=False)
        for size in (0, -1, 33):
            with self.assertRaisesRegex(ValueError, "batch"):
                model.embed(torch.zeros(1, 3, 224, 224), size)

    def test_deterministic_evaluation_without_checkpoint(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(2)
        model = fs._restore(fs.DenseRecognizer().state_dict())
        self.assertFalse(model.training)
        frames = np.zeros((3, 8, 8, 3), dtype=np.uint8)
        frames[1] += 127
        with patch.object(model.rnn, "forward", wraps=model.rnn.forward) as recurrent:
            first = fs.recognize(model, frames, paper_mode=False, batch_size=1)
            recurrent.assert_called_once()
            self.assertEqual(recurrent.call_args.args[0].shape, (1, 3, 512))
        second = fs.recognize(model, frames, paper_mode=False, batch_size=1)
        self.assertTrue(first.logits.is_inference())
        self.assertEqual(first.logits.shape, (3, 28))
        torch.testing.assert_close(first.logits, second.logits, rtol=1e-6, atol=1e-6)
        self.assertEqual(first.transcript, second.transcript)


if __name__ == "__main__":
    unittest.main()

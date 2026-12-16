"""Offline evaluation contracts. No authentic samples or weights required."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from research.scripts.isl_fs_dense_metrics import aggregate, score


class MetricTests(unittest.TestCase):
    def test_exact(self):
        result = score("ABC", "abc")
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["reference_raw"], "ABC")
        self.assertEqual(result["cer"], 0)

    def test_substitution(self):
        self.assertEqual(score("abc", "adc")["substitutions"], 1)

    def test_insertion(self):
        self.assertEqual(score("ab", "abc")["insertions"], 1)

    def test_deletion(self):
        self.assertEqual(score("xyz", "yz")["deletions"], 1)

    def test_repeated_letters(self):
        self.assertEqual(score("letter", "leter")["distance"], 1)

    def test_keep_spaces_and_punctuation(self):
        result = score("a  b!", "a b")
        self.assertEqual(result["reference_chars"], 5)
        self.assertEqual(result["deletions"], 2)
        self.assertEqual(score(" a ", "a")["distance"], 2)

    def test_empty_prediction(self):
        result = score("abc", "")
        self.assertEqual(result["deletions"], 3)
        self.assertEqual(result["cer"], 1)

    def test_empty_reference(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            score("", "abc")

    def test_cer_unbounded(self):
        self.assertEqual(score("a", "abcd")["cer"], 3)

    def test_tie_prefers_diagonal(self):
        result = score("ab", "ba")
        self.assertEqual(result["substitutions"], 2)
        self.assertEqual(result["deletions"] + result["insertions"], 0)

    def test_corpus_and_macro(self):
        result = aggregate([score("a", ""), score("xyz", "xyz")])
        self.assertEqual(result["corpus_cer"], 0.25)
        self.assertEqual(result["macro_cer"], 0.5)
        self.assertIsNone(aggregate([])["corpus_cer"])


HAS_RESEARCH = all(importlib.util.find_spec(name) is not None
                   for name in ("numpy", "cv2", "torch", "torchvision"))
if HAS_RESEARCH:
    import numpy as np
    import torch
    from research.scripts import evaluate_isl_fs_dense_samples as ev


@unittest.skipUnless(HAS_RESEARCH, "Use the research interpreter for video contracts")
class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.manifest = self.folder / "manifest.json"
        self.samples = []
        for n in range(6):
            name = f"abcdefghijk_seg00{n}.mp4"
            self.samples.append({
                "filename": name, "source": ev.ORIGIN + "videos/" + name, "bytes": 12,
                "publisher_lfs_sha256": "a" * 64, "local_sha256": "a" * 64,
                "reference": "a b", "signer": "signer_02",
                "signer_split": "test", "standard_split": "test",
            })
        self.tables = []
        for name, header, fields in zip(ev.TABLES, ("text", "signer,split", "split"),
                                       ("a b", "signer_02,test", "test")):
            data = ("uid," + header + "\n" + "".join(
                f"abcdefghijk_seg00{n},{fields}\n" for n in range(6)
            )).encode()
            (self.folder / name).write_bytes(data)
            self.tables.append({
                "filename": name, "source": ev.ORIGIN + name, "bytes": len(data),
                "local_sha256": hashlib.sha256(data).hexdigest(),
                "publisher_git_blob_sha1": hashlib.sha1(
                    f"blob {len(data)}\0".encode() + data, usedforsecurity=False
                ).hexdigest(),
            })
        self.item = self.samples[0]

    def load(self):
        self.manifest.write_text(json.dumps({
            "samples": self.samples, "metadata": self.tables,
            "schema": 1, "license": "CC BY-NC 4.0", "dataset_revision": ev.REVISION,
        }), encoding="utf-8")
        return ev.load_manifest(self.manifest, self.folder)

    def test_verified_tables(self):
        self.assertEqual(self.load(), self.samples)

    def test_duplicate(self):
        self.samples[1] = self.item
        with self.assertRaises(ValueError):
            self.load()

    def test_traversal(self):
        self.item["filename"] = "../abc.mp4"
        self.item["source"] = ev.ORIGIN + "videos/../abc.mp4"
        with self.assertRaises(ValueError):
            self.load()

    def test_wrong_partition(self):
        self.item["signer_split"] = "train"
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            self.load()

    def test_metadata_tampering(self):
        (self.folder / ev.TABLES[0]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.load()

    def test_missing_media_retains_failures(self):
        rows = ev.evaluate_clip(None, self.folder, self.item)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["failure_reason"], "FileNotFoundError")
            self.assertEqual(row["status"], "failed")
        self.assertIsNone(ev.groups(rows)["full"]["all"]["corpus_cer"])

    def test_invalid_media_before_decode(self):
        data = b"not an MP4!!"
        (self.folder / self.item["filename"]).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        self.item.update(local_sha256=digest, publisher_lfs_sha256=digest)
        with patch.object(ev, "decode") as decode:
            rows = ev.evaluate_clip(None, self.folder, self.item)
        decode.assert_not_called()
        self.assertIn("MP4", rows[0]["failure_reason"])

    def capture(self, count=3):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.get.side_effect = [30, count, 10, 8]
        image = np.zeros((8, 10, 3), np.uint8)
        cap.read.side_effect = [(True, image)] * 3 + [(False, None)]
        return cap

    def test_unreadable_video(self):
        cap = self.capture()
        cap.isOpened.return_value = False
        with patch.object(ev.cv2, "VideoCapture", return_value=cap), self.assertRaises(ValueError):
            ev.decode(self.folder / "clip.mp4")
        cap.release.assert_called_once()

    def test_frame_limit(self):
        cap = self.capture(401)
        with patch.object(ev.cv2, "VideoCapture", return_value=cap), self.assertRaises(ValueError):
            ev.decode(self.folder / "clip.mp4")
        cap.read.assert_not_called()
        cap.release.assert_called_once()

    def test_truncated_video(self):
        cap = self.capture(4)
        with patch.object(ev.cv2, "VideoCapture", return_value=cap), self.assertRaisesRegex(ValueError, "Incomplete"):
            ev.decode(self.folder / "clip.mp4")

    def test_different_decoded_shape(self):
        cap = self.capture()
        cap.read.side_effect = [(True, np.zeros((10, 8, 3), np.uint8))]
        with patch.object(ev.cv2, "VideoCapture", return_value=cap), self.assertRaisesRegex(ValueError, "format"):
            ev.decode(self.folder / "clip.mp4")

    def simulate(self, outputs):
        times = dict(preprocess=1, cnn=3, recurrent=1, ctc=1, total=6)
        results = [SimpleNamespace(transcript=text, logits=torch.zeros(3, 28), timings_ms=times)
                   for text in outputs]
        with patch.object(ev, "verified_file"), \
                patch.object(ev.cv2, "VideoCapture", return_value=self.capture()), \
                patch.object(ev.fs, "recognize", side_effect=results) as recognize:
            rows = ev.evaluate_clip(None, self.folder, self.item)
        self.assertEqual([call.kwargs["paper_mode"] for call in recognize.call_args_list],
                         [False, False, True, True])
        return rows

    def test_short_mode_equivalence_and_repeat(self):
        full, paper = self.simulate(["a b"] * 4)
        self.assertEqual(full["sequence_sha256"], paper["sequence_sha256"])
        self.assertEqual(full["duration_s"], 0.1)
        for row in (full, paper):
            self.assertTrue(row["modes_equivalent"])
            self.assertTrue(row["repeat_equivalent"])
            self.assertEqual(row["input_frames"], 3)
            self.assertEqual(row["status"], "ok")

    def test_mismatch_retained(self):
        full, paper = self.simulate(["abc", "abc", "xyz", "xyz"])
        self.assertFalse(full["modes_equivalent"])
        self.assertEqual(paper["status"], "failed")
        self.assertEqual(paper["prediction_raw"], "xyz")

    def test_csv_raw_preserved_and_no_overwrite(self):
        text = ' A, "b"  '
        rows = self.simulate([text] * 4)
        out, summary = self.folder / "out.csv", self.folder / "out.json"
        ev.write_outputs(out, summary, rows, ev.groups(rows))
        with out.open(encoding="utf-8", newline="") as stream:
            saved = list(csv.DictReader(stream))
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[0]["prediction_raw"], text)
        self.assertEqual(saved[0]["prediction_normalized"], text.lower())
        self.assertEqual(json.loads(summary.read_text())["paper"]["held_out"]["scored"], 1)
        with self.assertRaises(FileExistsError):
            ev.write_outputs(out, summary, [], {})


if __name__ == "__main__":
    unittest.main()

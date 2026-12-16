"""Offline synthetic Phase 2.7 contracts, including backend-safe discovery."""

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from research.scripts import select_isl_fs_dense_heldout as sel

RESEARCH = all(find_spec(name) is not None for name in ("cv2", "numpy", "torch", "torchvision"))
if RESEARCH:
    import torch
    from research.scripts import evaluate_isl_fs_dense_heldout as ev


def sample(n=0, text="a b", segment=0):
    source = f"{n:011}"
    return dict(filename=f"{source}_seg{segment:03}.mp4", reference=text,
                source_video=source, signer="signer_02", signer_split="test", standard_split="train")


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(n, "abc" if n < 10 else "longer name") for n in range(40)]
        self.plan = dict(samples=[sample()], excluded=[])
        self.file = dict(filename=sample()["filename"], bytes=20, publisher_lfs_sha256="a"*64)

    def test_seed_and_order(self):
        self.assertEqual(sel.SEED, 42)
        self.assertEqual(sel.select(self.rows, 20), sel.select(self.rows[::-1], 20))

    def test_length_quotas(self):
        chosen = sel.select(self.rows, 20)
        self.assertEqual(sel.describe(chosen)["bands"], {"01-07": 5, "08-11": 15})

    def test_membership(self):
        self.rows[-1]["signer_split"] = "train"
        with self.assertRaises(ValueError):
            sel.select(self.rows)

    def test_exclusion_before_sampling(self):
        with patch.object(sel, "tables", return_value=(self.rows, dict(
                samples=self.rows[:6], publisher="", license="", license_url="", use="", metadata=[]))):
            self.assertEqual(len(sel.plan()["samples"]), 34)
            self.assertFalse(any(s in self.rows[:6] for s in sel.plan()["samples"]))

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            sel.select([sample(), sample()])
        with self.assertRaises(ValueError):
            sel.inventory(self.plan, [self.file]*2)

    def test_source_limit(self):
        chosen = sel.select([sample(n, segment=i) for i in range(10) for n in range(5)], 5)
        self.assertEqual(len({r["source_video"] for r in chosen}), 5)
        with self.assertRaises(ValueError):
            sel.select([sample(), sample(segment=1)])

    def test_inventory(self):
        doc = sel.inventory(self.plan, [self.file])
        self.assertEqual(doc["samples"][0]["source"], sel.ORIGIN + self.file["filename"])
        for change in [dict(bytes=-1), dict(filename="../other"), dict(publisher_lfs_sha256="x"*64)]:
            with self.assertRaises(ValueError):
                sel.inventory(self.plan, [dict(self.file, **change)])

    def test_aggregate_budget(self):
        self.plan["samples"].append(sample(1))
        with self.assertRaisesRegex(ValueError, "budget"):
            sel.inventory(self.plan, [self.file, dict(self.file, filename=sample(1)["filename"],
                                                      bytes=sel.BUDGET)])

    def test_frozen_integrity(self):
        with TemporaryDirectory() as folder, patch.object(sel, "plan", return_value=self.plan):
            path = Path(folder) / "manifest"
            doc = sel.inventory(self.plan, [self.file])
            data = sel.encoded(doc)
            path.write_bytes(data)
            with patch.object(sel, "MANIFEST", path):
                self.assertEqual(sel.frozen(sha256(data).hexdigest()), doc)
                with self.assertRaises(ValueError):
                    sel.frozen("0"*64)
                doc["samples"][0]["reference"] = "changed"
                data = sel.encoded(doc)
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    sel.frozen(sha256(data).hexdigest())

    def test_redirects(self):
        for url in ("http://huggingface.co/a", "https://untrusted.example/file"):
            with self.assertRaises(ValueError):
                sel.HTTPSOnly().redirect_request(None, None, 302, "", {}, url)

    def test_corrupt_media(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / self.file["filename"]
            path.write_bytes(b"\x00\x00\x00\x14ftyp" + b"a"*12)
            with self.assertRaisesRegex(ValueError, "SHA"):
                sel.verify(path, self.file)
            path.write_bytes(b"x"*20)
            with self.assertRaisesRegex(ValueError, "MP4"):
                sel.verify(path, self.file)

    def test_no_partial_replacement(self):
        with TemporaryDirectory() as folder, patch.object(sel, "MEDIA", Path(folder)):
            path = Path(folder) / (self.file["filename"] + ".part")
            path.write_bytes(b"preserve")
            with patch.object(sel, "build_opener") as network, self.assertRaises(FileExistsError):
                sel.download(self.file)
            network.assert_not_called()
            self.assertEqual(path.read_bytes(), b"preserve")

    def test_short_download_stops_and_keeps_partial(self):
        with TemporaryDirectory() as folder, patch.object(sel, "MEDIA", Path(folder)):
            response = Mock(status=200, headers={})
            response.read.side_effect = [b"short", b""]
            with patch.object(sel, "build_opener") as opener:
                opener.return_value.open.return_value.__enter__.return_value = response
                with self.assertRaisesRegex(ValueError, "Truncated"):
                    sel.download(dict(self.file, source="https://example.invalid/test"))
                opener.return_value.open.assert_called_once()
            self.assertEqual((Path(folder)/(self.file["filename"]+".part")).read_bytes(), b"short")
            self.assertFalse((Path(folder)/self.file["filename"]).exists())

    def test_backend_discovery(self):
        if not RESEARCH:
            self.assertNotIn("ev", globals())
        self.assertTrue(unittest.defaultTestLoader.loadTestsFromTestCase(RunnerTests).countTestCases())


@unittest.skipUnless(RESEARCH, "Use research environment")
class RunnerTests(unittest.TestCase):
    def simulate(self, n=10, independent=False, predictions=("ab", "ab")):
        times = dict(total=5, cnn=2, preprocess=1, recurrent=1, ctc=1)
        results = [SimpleNamespace(transcript=t, timings_ms=times, logits=torch.zeros(1, 28))
                   for t in predictions]
        with patch.object(ev.fs, "recognize", side_effect=results) as recognize:
            rows = ev.infer(None, [None]*n, dict(sample(), duration_s=1, decode_ms=2,
                                                 decoded_frames=n), independent)
        return rows, recognize.call_count

    def test_missing_media(self):
        with TemporaryDirectory() as folder, patch.object(sel, "MEDIA", Path(folder)):
            rows, runs = ev.evaluate([sample()], Path("unused"))
            self.assertFalse(runs)
            self.assertEqual([r["status"] for r in rows], ["failed"]*2)
            self.assertIsNone(ev.summarize(rows)["primary"]["corpus_cer"])

    def test_short_shared(self):
        (a, b), calls = self.simulate(200)
        self.assertEqual(calls, 1)
        self.assertEqual(a["sequence_sha256"], b["sequence_sha256"])
        self.assertTrue(b["reused_full"] and b["modes_equivalent"])

    def test_short_disagreement_preserved(self):
        rows, calls = self.simulate(200, True, ("a", "b"))
        self.assertEqual(calls, 2)
        self.assertEqual([r["prediction_raw"] for r in rows], ["a", "b"])
        self.assertEqual(ev.metrics(rows)["failed"], 2)

    def test_long_modes(self):
        (a, b), calls = self.simulate(201)
        self.assertEqual(calls, 2)
        self.assertEqual((a["input_frames"], b["input_frames"]), (201, 200))
        self.assertNotEqual(a["sequence_sha256"], b["sequence_sha256"])

    def test_paper_only(self):
        (a, b), calls = self.simulate(401)
        self.assertEqual(calls, 1)
        self.assertEqual(a["status"], "unsupported")
        self.assertEqual(b["input_frames"], 200)

    def test_denominators_and_spaces(self):
        row = self.simulate()[0][0]
        report = ev.summarize([row, ev.blank(sample(1), "test")[0]])
        self.assertEqual(report["primary"]["attempted"], 2)
        self.assertEqual(report["primary"]["reference_chars"], 3)
        self.assertEqual(report["primary"]["corpus_cer"], 1/3)
        self.assertEqual(report["space_insensitive"]["corpus_cer"], 0)
        self.assertEqual(report["space_insensitive"]["reference_chars"], 2)
        self.assertEqual(report["groups"]["spaces"]["True"]["scored"], 1)

    def test_cluster_and_group(self):
        row = self.simulate()[0][0]
        self.assertIsNone(ev.bootstrap([row, row]))
        other = dict(row, source_video="other", **ev.score("x", "x"))
        self.assertEqual(ev.bootstrap([row, row, other])["sources"], 2)
        self.assertEqual(ev.metrics([row, other])["corpus_cer"], .25)
        self.assertEqual(ev.metrics([row, other])["macro_cer"], 1/6)

    def test_positions(self):
        for hyp, label in [("bc", "initial"), ("ac", "internal"), ("ab", "final")]:
            self.assertEqual(ev.alignment("abc", hyp)[label], 1)
        self.assertEqual(ev.alignment("ab", "ba")["initial"], 0)
        self.assertEqual(ev.alignment("a b", "ab")["missing_spaces"], 1)
        self.assertEqual(ev.alignment("letter", "leter")["repeat_deletions"], 1)
        self.assertEqual(ev.alignment("cat", "catt")["repeat_insertions"], 1)

    def test_timeout_and_termination(self):
        pipe, process = Mock(), Mock()
        pipe.poll.return_value = False
        with self.assertRaises(TimeoutError):
            ev.receive(pipe, 1)
        ev.stop(process, pipe)
        process.kill.assert_called_once()

    def test_stalled_decode_retains_both_outcomes(self):
        ctx, pipe = Mock(), Mock()
        ctx.Pipe.return_value = (pipe, Mock())
        pipe.poll.side_effect = [True, False]
        pipe.recv.return_value = {"load_ms": 2}
        with patch.object(ev.mp, "get_context", return_value=ctx), patch.object(sel, "verify"):
            rows, _ = ev.evaluate([sample()], Path("unused"))
        self.assertEqual([r["failure_reason"] for r in rows], ["decode TimeoutError"]*2)
        ctx.Process.return_value.kill.assert_called_once()

    def test_byte_limit_before_decode(self):
        cap = Mock()
        cap.get.side_effect = [30, 200, 1024, 1024]
        with patch.object(ev.cv2, "VideoCapture", return_value=cap), self.assertRaises(OverflowError):
            ev.decode(Path("dummy"), {})
        cap.read.assert_not_called()
        cap.release.assert_called_once()

    def test_exclusive_outputs(self):
        with TemporaryDirectory() as folder:
            out, summary = Path(folder)/"a", Path(folder)/"b"
            ev.write_outputs(out, summary, ev.blank(sample()), {})
            with self.assertRaises(FileExistsError):
                ev.write_outputs(out, summary, [], {})


if __name__ == "__main__":
    unittest.main()

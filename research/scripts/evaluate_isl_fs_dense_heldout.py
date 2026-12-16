"""Offline evaluation for the pre-registered Phase 2.7 sample, run with python -m."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
from statistics import fmean, median
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from research.scripts import evaluate_isl_fs_dense_samples as prior
from research.scripts import isl_fs_dense_recognizer as fs
from research.scripts import select_isl_fs_dense_heldout as selection
from research.scripts.isl_fs_dense_metrics import aggregate, score
from research.scripts.test_isl_fs_dense_recognizer import peak_mib

OUTPUT = selection.RESULTS / "isl_fs_dense_heldout_evaluation.csv"
SUMMARY = selection.RESULTS / "isl_fs_dense_heldout_summary.json"
TIMES = ("decode_ms", "preprocess_ms", "cnn_ms", "recurrent_ms", "ctc_ms",
         "inference_ms", "offline_ms", "processing_ratio")
ERRORS = ("initial", "internal", "final", "missing_spaces", "repeat_deletions",
          "repeat_substitutions", "repeat_insertions")


def alignment(ref: str, hyp: str) -> dict:
    """Trace the scorer's diagonal, deletion, insertion tie order for attribution."""
    ref, hyp = ref.lower(), hyp.lower()
    cost = [list(range(len(hyp) + 1))]
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(cost[-1][j-1] + (a != b), cost[-1][j] + 1, row[-1] + 1))
        cost.append(row)

    def in_run(s: str, k: int) -> bool:
        return s[k].isalpha() and ((k > 0 and s[k-1] == s[k]) or s[k:k+1] == s[k+1:k+2])

    counts = dict.fromkeys(ERRORS, 0)
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and cost[i][j] == cost[i-1][j-1] + (ref[i-1] != hyp[j-1]):
            i -= 1
            j -= 1
            if ref[i] != hyp[j]:
                counts["repeat_substitutions"] += in_run(ref, i)
        elif i and cost[i][j] == cost[i-1][j] + 1:
            i -= 1
            counts["initial" if i == 0 else "final" if i == len(ref)-1 else "internal"] += 1
            counts["missing_spaces"] += ref[i] == " "
            counts["repeat_deletions"] += in_run(ref, i)
        else:
            j -= 1
            counts["repeat_insertions"] += in_run(hyp, j)
    return counts


def decode(path: Path, meta: dict) -> list[np.ndarray]:
    """Keep the original byte and geometry limits, allow paper-only source lengths."""
    start = perf_counter()
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open recording")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not 0 < fps <= 240 or min(w, h, count) <= 0:
            raise ValueError("Invalid container metadata")
        meta.update(container_frames=count, container_fps=fps, container_width=w,
                    container_height=h, container_duration_s=count / fps)
        if (count > fs.MAX_SOURCE_FRAMES or max(w, h) > fs.MAX_SIDE
                or count * w * h * 3 > fs.MAX_INPUT_BYTES):
            raise OverflowError("Source exceeds frame, geometry or decoded byte limits")
        frames = []
        for _ in range(count):
            ok, frame = cap.read()
            if not ok or frame is None or frame.shape != (h, w, 3) or frame.dtype != np.uint8:
                raise ValueError("Incomplete or inconsistent decode")
            frames.append(frame)
        if cap.read()[0]:
            raise ValueError("Excess decoded frames")
    finally:
        cap.release()
    meta.update(decoded_frames=count, duration_s=count / fps, decode_ms=1000 * (perf_counter()-start))
    return frames


def blank(item: dict, reason: str = "", status: str = "failed") -> list[dict]:
    return [dict(item, mode=mode, status=status, failure_reason=reason) for mode in prior.MODES]


def infer(model: fs.DenseRecognizer, frames: list, item: dict, independent: bool) -> list[dict]:
    rows = blank(item)
    first = None
    short = len(frames) <= fs.PAPER_FRAMES
    for row in rows:
        paper = row["mode"] == "paper"
        if not paper and len(frames) > fs.MAX_FRAMES:
            row.update(status="unsupported", failure_reason="Full-frame cap exceeded")
            continue
        try:
            indices = fs.frame_indices(len(frames), paper_mode=paper)
            sequence = sha256(indices.astype("<i4").tobytes()).hexdigest()
            reuse = paper and short and not independent and first is not None
            row.update(input_frames=len(indices), sequence_sha256=sequence, reused_full=reuse)
            if reuse and sequence != rows[0]["sequence_sha256"]:
                raise ValueError("Frame sequence mismatch")
            result = first if reuse else fs.recognize(model, frames, paper_mode=paper)
            row.update(score(item["reference"], result.transcript))
            row.update(alignment(item["reference"], result.transcript))
            times = result.timings_ms
            for stage in ("preprocess", "cnn", "recurrent", "ctc"):
                row[stage + "_ms"] = times[stage]
            offline = times["total"] + item["decode_ms"]
            row.update(status="ok", inference_ms=times["total"], offline_ms=offline,
                       processing_ratio=offline / (1000 * item["duration_s"]))
            if not paper:
                first = result
            elif short and first is not None:
                equivalent, delta = prior.compare(first, result)
                for pair in rows:
                    pair.update(modes_equivalent=equivalent, mode_max_abs=delta)
                    if not equivalent or rows[0]["sequence_sha256"] != sequence:
                        prior.failure(pair, "Short modes disagree")
        except (ValueError, RuntimeError, MemoryError, cv2.error) as exc:
            prior.failure(row, type(exc).__name__)
    return rows


def offline(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind"}:
        raise PermissionError("Offline evaluation")


def worker(pipe, checkpoint: Path) -> None:
    sys.addaudithook(offline)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    start = perf_counter()
    model = fs.load_recognizer(checkpoint)
    pipe.send(dict(load_ms=1000 * (perf_counter()-start), torch_threads=torch.get_num_threads(),
                   interop_threads=torch.get_num_interop_threads(), opencv_threads=cv2.getNumThreads()))
    while (request := pipe.recv()) is not None:
        item, independent = request
        meta = {}
        try:
            frames = decode(selection.MEDIA / item["filename"], meta)
        except (OSError, ValueError, MemoryError, OverflowError, cv2.error) as exc:
            status = "unsupported" if isinstance(exc, OverflowError) else "failed"
            reason = str(exc) if isinstance(exc, (ValueError, OverflowError)) else type(exc).__name__
            pipe.send((meta, reason, status))
            pipe.send((None, peak_mib()))
            continue
        pipe.send((meta, "", "ok"))
        rows = infer(model, frames, dict(item, **meta), independent)
        del frames
        pipe.send((rows, peak_mib()))


def receive(pipe, seconds: int):
    if not pipe.poll(seconds):
        raise TimeoutError
    return pipe.recv()


def stop(process, pipe) -> None:
    if process.is_alive():
        try:
            pipe.send(None)
        except OSError:
            pass
        process.join(2)
    if process.is_alive():
        process.kill()
    process.join()
    pipe.close()
    process.close()


def evaluate(samples: list[dict], checkpoint: Path) -> tuple[list, list]:
    ctx = mp.get_context("spawn")
    rows, runs = [], []
    process = None
    try:
        for index, sample in enumerate(samples):
            item = sample.copy()
            try:
                item["local_sha256"] = selection.verify(selection.MEDIA / item["filename"], item)
            except (OSError, ValueError) as exc:
                rows.extend(blank(item, type(exc).__name__ + " verifying recording"))
                continue
            if process is None:
                pipe, child = ctx.Pipe()
                process = ctx.Process(target=worker, args=(child, checkpoint))
                process.start()
                child.close()
                runs.append(receive(pipe, 120))
            stage = "decode"
            try:
                pipe.send((item, index % 10 == 0))
                meta, reason, status = receive(pipe, prior.MAX_DECODE_SECONDS)
                item.update(meta)
                stage = "inference"
                result, peak = receive(pipe, 120)
                runs[-1]["peak_working_set_mib"] = peak
                rows.extend(result or blank(item, reason, status))
            except (OSError, EOFError, TimeoutError) as exc:
                rows.extend(blank(item, f"{stage} {type(exc).__name__}"))
                stop(process, pipe)
                process = None
            print(index + 1, item["filename"], rows[-2]["status"], rows[-1]["status"], flush=True)
    finally:
        if process is not None:
            stop(process, pipe)
    return rows, runs


def stats(values: list[float]) -> dict:
    return dict(mean=fmean(values), median=median(values),
                p95=sorted(values)[math.ceil(.95 * len(values))-1], maximum=max(values))


def metrics(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["status"] == "ok"]
    totals = aggregate(valid)
    return dict(attempted=len(rows), failed=sum(r["status"] == "failed" for r in rows),
                unsupported=sum(r["status"] == "unsupported" for r in rows), **totals,
                exact_rate=totals["exact_matches"] / len(valid) if valid else None)


def bootstrap(rows: list[dict]) -> dict | None:
    clusters = defaultdict(list)
    for r in rows:
        clusters[r["source_video"]].append(r)
    if len(clusters) < 2:
        return None
    groups = [aggregate(group) for group in clusters.values()]
    rng = random.Random(selection.SEED)
    cer, exact = [], []
    for _ in range(5000):
        draw = rng.choices(groups, k=len(groups))
        cer.append(sum(g["distance"] for g in draw) / sum(g["reference_chars"] for g in draw))
        exact.append(sum(g["exact_matches"] for g in draw) / sum(g["scored"] for g in draw))
    return dict(sources=len(groups), corpus_cer=[sorted(cer)[i] for i in (124, 4874)],
                exact_rate=[sorted(exact)[i] for i in (124, 4874)])


def subgroups(rows: list[dict]) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        ref = row["reference"]
        duration, frames = row.get("duration_s"), row.get("decoded_frames")
        labels = dict(signer=row["signer"], source_video=row["source_video"],
                      length=selection.band(ref), spaces=str(" " in ref),
                      repeats=str(selection.repeated(ref)),
                      seconds="unknown" if duration is None else
                      "<2" if duration < 2 else "2-<4" if duration < 4 else ">=4",
                      frames="unknown" if frames is None else
                      "<=60" if frames <= 60 else "61-100" if frames <= 100 else
                      "101-200" if frames <= 200 else ">200")
        for name, label in labels.items():
            groups[name][label].append(row)
    return {name: {k: metrics(v) for k, v in labels.items()} for name, labels in groups.items()}


def summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["status"] == "ok"]
    no_spaces = [score(r["reference"].replace(" ", ""), r["prediction_raw"].replace(" ", ""))
                 for r in valid]
    result = dict(primary=metrics(rows), space_insensitive=aggregate(no_spaces),
                  groups=subgroups(rows), source_bootstrap_95=bootstrap(valid),
                  deletion_positions_and_overlaps={k: sum(r[k] for r in valid) for k in ERRORS},
                  reused=sum(r["reused_full"] for r in valid))
    if valid:
        duration = sum(r["duration_s"] for r in valid)
        total = sum(r["offline_ms"] for r in valid)
        result.update(latency={k: stats([r[k] for r in valid]) for k in TIMES},
                      total_offline_ms=total, duration_s=duration, ratio=total / (1000 * duration))
    return result


def write_outputs(out: Path, summary: Path, rows: list[dict], report: dict) -> None:
    if (selection.safe_path(out) == selection.safe_path(summary)
            or out.exists() or summary.exists()):
        raise FileExistsError("Use two fresh output paths")
    data = selection.encoded(report)
    fields = dict.fromkeys(k for row in rows for k in row)
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with summary.open("xb") as stream:
        stream.write(data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(offline)
    if any(selection.safe_path(p).exists() for p in (OUTPUT, SUMMARY)):
        parser.error("Output exists")
    doc = selection.frozen(args.manifest_sha256)
    checkpoint = selection.safe_path(args.checkpoint)
    model = json.loads((selection.RESULTS / "isl_fs_dense_model_manifest.json").read_bytes())
    if model["published_sha256"] != fs.CHECKPOINT_SHA256:
        raise ValueError("Unexpected checkpoint manifest")
    start = perf_counter()
    rows, runs = evaluate(doc["samples"], checkpoint)
    wall = perf_counter() - start
    if (checkpoint.stat().st_size != fs.CHECKPOINT_BYTES
            or sha256(checkpoint.read_bytes()).hexdigest() != fs.CHECKPOINT_SHA256):
        raise ValueError("Checkpoint changed")
    selection.frozen(args.manifest_sha256)
    full, paper = rows[::2], rows[1::2]
    report = dict(
        manifest_sha256=args.manifest_sha256, dataset_revision=selection.REVISION,
        checkpoint_sha256=fs.CHECKPOINT_SHA256, model_revision=model["revision"],
        license=doc["license"], device="cpu", cnn_batch=fs.CNN_BATCH,
        selected=len(full), verified_acquired=sum("local_sha256" in r for r in full),
        decoded=sum("decoded_frames" in r for r in full),
        evaluated_both=sum(a["status"] == b["status"] == "ok" for a, b in zip(full, paper)),
        short_independent=[r["filename"] for r in paper if "modes_equivalent" in r and not r["reused_full"]],
        modes={mode: summarize(rows[i::2]) for i, mode in enumerate(prior.MODES)},
        failures=[dict(filename=r["filename"], mode=r["mode"], status=r["status"],
                       reason=r["failure_reason"]) for r in rows if r["status"] != "ok"],
        worker_processes=runs, parent_peak_working_set_mib=peak_mib(), evaluation_wall_s=wall,
        protocol=[
            "Single held-out signer. One clip per source. No population signer inference.",
            "Both modes share decode. Independent short pairs at positions 1,11,21,31,41. "
            "Other short paper rows reuse full logits and timings after checking indices. "
            "Sequence SHA-256 hashes ordered little-endian int32 indices.",
            "15 s decode and 120 s inference watchdog. Native allocations are not sandboxed. "
            "Peak working set per process, including imports. Worker load includes verification.",
            "Offline ms = decode plus adapter time. Duration = decoded count / reported FPS. "
            "p95 nearest rank. Wall includes worker startup, verification and independent checks.",
            "CER fractions on successful rows only, lowercase, spaces preserved. Secondary score "
            "removes ASCII spaces from both strings. Ties diagonal, deletion, insertion.",
            "Positions partition deletions. Missing spaces overlap. Repeat edits involve adjacent "
            "equal letters in reference (deletions/substitutions) or prediction (insertions).",
            "Descriptive 95% percentile intervals, 5000 source resamples with replacement, "
            "seed 42, nearest ranks. Conditional on scored sources, no stratum weighting.",
        ])
    write_outputs(OUTPUT, SUMMARY, rows, report)
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())

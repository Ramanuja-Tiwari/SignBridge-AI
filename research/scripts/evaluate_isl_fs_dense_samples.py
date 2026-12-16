"""Offline evaluation of the six published, segmented ISL-FS-Dense examples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import stat
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from research.scripts import isl_fs_dense_recognizer as fs
from research.scripts.isl_fs_dense_metrics import aggregate, score
from research.scripts.test_isl_fs_dense_recognizer import peak_mib


REVISION = "f62471b421bd2244664c6814ad4a80a6e314d537"
ORIGIN = f"https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/{REVISION}/"
TABLES = ("fingerspelling_annotations_updated.csv", "signer_split.csv", "split_info.csv")
MODES = ("full", "paper")
MAX_VIDEO_BYTES = 1_300_000
MAX_METADATA_BYTES = 50_000
MAX_DECODE_SECONDS = 15
COLUMNS = (
    "filename", "source", "publisher_lfs_sha256", "signer", "signer_split", "standard_split",
    "mode", "status", "failure_reason", "reference_raw", "prediction_raw",
    "reference_normalized", "prediction_normalized", "reference_chars", "substitutions",
    "deletions", "insertions", "distance", "exact_match", "cer", "container_frames",
    "container_fps", "container_width", "container_height", "container_duration_s",
    "decoded_frames", "decoded_width", "decoded_height", "duration_s", "input_frames",
    "sequence_sha256", "decode_ms", "preprocess_ms", "cnn_ms", "recurrent_ms", "ctc_ms",
    "inference_ms", "offline_ms", "processing_ratio", "repeat_ms", "repeat_equivalent",
    "repeat_max_abs", "modes_equivalent", "mode_max_abs",
)


def local_path(path: Path) -> Path:
    path = path.absolute()
    if path.drive.startswith("\\\\") or ".." in path.parts:
        raise ValueError("Expected a local path without traversal")
    for parent in (*reversed(path.parents), path):
        if parent.is_symlink() or parent.is_junction():
            raise ValueError("Redirected paths are unsupported")
    return path


def checked_bytes(path: Path, limit: int) -> bytes:
    path = local_path(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
        raise ValueError("Invalid file size or type")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) != info.st_size:
        raise ValueError("File length changed")
    return data


def verified_file(folder: Path, item: dict, *, video: bool) -> bytes:
    limit = MAX_VIDEO_BYTES if video else MAX_METADATA_BYTES
    data = checked_bytes(folder / item["filename"], limit)
    if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["local_sha256"]:
        raise ValueError("Size or SHA-256 mismatch")
    if video:
        if data[4:8] != b"ftyp" or item["publisher_lfs_sha256"] != item["local_sha256"]:
            raise ValueError("Unexpected MP4 or publisher digest")
    else:
        prefix = f"blob {len(data)}\0".encode("ascii")
        if hashlib.sha1(prefix + data, usedforsecurity=False).hexdigest() != item["publisher_git_blob_sha1"]:
            raise ValueError("Metadata Git object ID mismatch")
    return data


def load_manifest(path: Path, folder: Path) -> list[dict]:
    """Cross-check the trusted project manifest against the three original CSVs."""
    doc = json.loads(checked_bytes(path, 32_768))
    if (not isinstance(doc, dict) or doc.get("schema") != 1
            or doc.get("dataset_revision") != REVISION or doc.get("license") != "CC BY-NC 4.0"):
        raise ValueError("Invalid dataset manifest")
    samples, tables = doc.get("samples"), doc.get("metadata")
    if not isinstance(samples, list) or len(samples) != 6 or not isinstance(tables, list) or len(tables) != 3:
        raise ValueError("Expected six clips and three tables")
    seen = set()
    for item in samples + tables:
        if not isinstance(item, dict) or not isinstance(item.get("filename"), str):
            raise ValueError("Invalid file entry")
        name = item["filename"]
        video = name.endswith(".mp4")
        if (name.casefold() in seen or type(item.get("bytes")) is not int
                or not 0 < item["bytes"] <= (MAX_VIDEO_BYTES if video else MAX_METADATA_BYTES)
                or item.get("source") != ORIGIN + ("videos/" if video else "") + name
                or not re.fullmatch("[0-9a-f]{64}", str(item.get("local_sha256")))):
            raise ValueError("Invalid or duplicate manifest item")
        seen.add(name.casefold())
    if {t["filename"] for t in tables} != set(TABLES):
        raise ValueError("Unexpected metadata table")
    for item in samples:
        if (not re.fullmatch(r"[\w-]{11}_seg[0-9]{3}\.mp4", item["filename"], re.ASCII)
                or item.get("local_sha256") != item.get("publisher_lfs_sha256")
                or not isinstance(item.get("reference"), str) or not 0 < len(item["reference"]) <= 1024
                or item.get("signer_split") not in ("train", "test")
                or item.get("standard_split") not in ("train", "test")
                or not re.fullmatch("signer_0[012]", str(item.get("signer")))):
            raise ValueError("Invalid sample entry")

    wanted = {Path(s["filename"]).stem: s for s in samples}
    fields = {
        TABLES[0]: {"text": "reference"},
        TABLES[1]: {"signer": "signer", "split": "signer_split"},
        TABLES[2]: {"split": "standard_split"},
    }
    for table in tables:
        if not re.fullmatch("[a-f0-9]{40}", str(table.get("publisher_git_blob_sha1"))):
            raise ValueError("Invalid Git metadata digest")
        raw = verified_file(folder, table, video=False)
        found = set()
        for row in csv.DictReader(raw.decode("utf-8-sig").splitlines(keepends=True)):
            uid = row.get("uid")
            if uid in wanted:
                if uid in found or any(row.get(k) != wanted[uid][v] for k, v in fields[table["filename"]].items()):
                    raise ValueError("Inconsistent reference or partition")
                found.add(uid)
        if found != wanted.keys():
            raise ValueError("Missing source metadata")
    return samples


def decode(path: Path) -> tuple[list[np.ndarray], dict]:
    """Decode the verified short MP4 once. Both modes share exactly these pixels."""
    start = perf_counter()
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open MP4")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (not 0 < fps <= 240 or not 0 < count <= fs.MAX_FRAMES
                or not 0 < min(width, height) <= max(width, height) <= fs.MAX_SIDE
                or count * width * height * 3 > fs.MAX_INPUT_BYTES):
            raise ValueError("Invalid container metadata or video exceeds limits")
        frames = []
        total = 0
        while True:
            ok, frame = cap.read()
            if perf_counter() - start > MAX_DECODE_SECONDS:
                raise TimeoutError("Decode time limit exceeded")
            if not ok:
                break
            if frame is None or frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise ValueError("Decoded frame format disagrees with container")
            total += frame.nbytes
            if len(frames) >= count or total > fs.MAX_INPUT_BYTES:
                raise ValueError("Decoder exceeded declared frame count or byte limit")
            frames.append(frame)
        if not frames or len(frames) != count:
            raise ValueError("Incomplete video decode")
    finally:
        cap.release()
    return frames, {
        "container_frames": count, "container_fps": fps,
        "container_width": width, "container_height": height,
        "container_duration_s": count / fps, "decoded_frames": len(frames),
        "decoded_width": frames[0].shape[1], "decoded_height": frames[0].shape[0],
        "duration_s": len(frames) / fps, "decode_ms": 1000 * (perf_counter() - start),
    }


def compare(first: fs.Recognition, second: fs.Recognition) -> tuple[bool, float]:
    delta = (first.logits - second.logits).abs().max().item()
    return (first.transcript == second.transcript
            and torch.allclose(first.logits, second.logits, rtol=1e-6, atol=1e-6)), delta


def failure(row: dict, reason: str) -> None:
    row.update(status="failed", failure_reason=reason)


def evaluate_clip(model: fs.DenseRecognizer, folder: Path, item: dict) -> list[dict]:
    common = {key: item[key] for key in COLUMNS[:6]}
    rows = [dict(common, mode=mode, reference_raw=item["reference"], status="ok",
                 failure_reason="") for mode in MODES]
    try:
        verified_file(folder, item, video=True)
        frames, metadata = decode(folder / item["filename"])
    except (ValueError, OSError, OverflowError, cv2.error) as exc:
        for row in rows:
            failure(row, str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
        return rows

    results = []
    for row in rows:
        paper = row["mode"] == "paper"
        row.update(metadata)
        try:
            indices = fs.frame_indices(len(frames), paper_mode=paper)
            row["input_frames"] = len(indices)
            row["sequence_sha256"] = hashlib.sha256(indices.astype("<i4").tobytes()).hexdigest()
            first = fs.recognize(model, frames, paper_mode=paper)
            row.update(score(item["reference"], first.transcript))
            times = first.timings_ms
            for key in ("preprocess", "cnn", "recurrent", "ctc"):
                row[key + "_ms"] = times[key]
            row["inference_ms"] = times["total"]
            row["offline_ms"] = times["total"] + metadata["decode_ms"]
            row["processing_ratio"] = row["offline_ms"] / (1000 * metadata["duration_s"])
            repeat = fs.recognize(model, frames, paper_mode=paper)
            row["repeat_ms"] = repeat.timings_ms["total"]
            row["repeat_equivalent"], row["repeat_max_abs"] = compare(first, repeat)
            if not row["repeat_equivalent"]:
                failure(row, "Repeated inference differs")
            results.append(first)
        except (ValueError, RuntimeError, cv2.error) as exc:
            failure(row, str(exc) if isinstance(exc, ValueError) else type(exc).__name__)

    if len(frames) <= fs.PAPER_FRAMES and len(results) == 2:
        equivalent, delta = compare(*results)
        equivalent = equivalent and rows[0]["sequence_sha256"] == rows[1]["sequence_sha256"]
        for row in rows:
            row.update(modes_equivalent=equivalent, mode_max_abs=delta)
            if not equivalent:
                failure(row, "Short-clip modes differ")
    return rows

def summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["status"] == "ok"]
    result = {"attempted": len(rows), "failed": len(rows) - len(valid), **aggregate(valid)}
    if valid:
        result["mean_ms"] = {
            field: sum(r[field] for r in valid) / len(valid)
            for field in ("decode_ms", "preprocess_ms", "cnn_ms", "recurrent_ms",
                          "ctc_ms", "inference_ms", "offline_ms")
        }
        result["total_duration_s"] = sum(r["duration_s"] for r in valid)
        result["total_offline_ms"] = sum(r["offline_ms"] for r in valid)
        result["processing_ratio"] = result["total_offline_ms"] / (1000 * result["total_duration_s"])
    return result


def groups(rows: list[dict]) -> dict:
    result = {}
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        result[mode] = {
            "all": summarize(subset),
            "held_out": summarize([r for r in subset if r["signer_split"] == "test"]),
            "training": summarize([r for r in subset if r["signer_split"] == "train"]),
        }
    return result


def write_outputs(csv_path: Path, summary_path: Path, rows: list[dict], summary: dict) -> None:
    if csv_path == summary_path or csv_path.exists() or summary_path.exists():
        raise FileExistsError("Choose two unused output paths")
    content = json.dumps(summary, indent=2, allow_nan=False)
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with summary_path.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "sample-dir", "manifest", "csv", "summary"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()

    def offline(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind"}:
            raise PermissionError("Offline evaluation")

    sys.addaudithook(offline)
    start = perf_counter()
    for path in (args.csv, args.summary):
        if local_path(path).exists() or not path.parent.is_dir():
            parser.error("Output files must be new and their directories must exist")
    if args.csv.absolute() == args.summary.absolute():
        parser.error("Use distinct outputs")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    folder = local_path(args.sample_dir)
    samples = load_manifest(args.manifest, folder)
    before = perf_counter()
    model = fs.load_recognizer(local_path(args.checkpoint))
    load_ms = 1000 * (perf_counter() - before)
    rows = [r for item in samples for r in evaluate_clip(model, folder, item)]
    summary = {
        "model": "ISL-FS-Dense recognition_signer.pt", "checkpoint_sha256": fs.CHECKPOINT_SHA256,
        "dataset_revision": REVISION, "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "device": "cpu", "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "opencv_threads": cv2.getNumThreads(), "cnn_batch": fs.CNN_BATCH, "paper_limit": fs.PAPER_FRAMES,
        "source": "Six curated, pre-segmented demonstrations. No population accuracy inference.",
        "reference": "Updated dense transcription. Lowercase only, preserving internal spaces and punctuation.",
        "cer": "Fractions. Ties prefer diagonal, deletion, insertion. Failures counted separately.",
        "timing": "First inference plus shared decode per mode. Repeat, loading and integrity checks excluded from per-clip offline time. Duration = decoded frames / reported FPS.",
        "sequence_sha256": "Ordered zero-based indices into one shared decode, little-endian int32.",
        "modes": groups(rows),
        "equivalent_short_pairs": sum(r.get("modes_equivalent", False) for r in rows if r["mode"] == "full"),
        "consistent_repeats": sum(r.get("repeat_equivalent", False) for r in rows),
        "checkpoint_verification_and_load_ms": load_ms,
        "evaluation_wall_s_including_repeats": perf_counter() - start,
        "process_peak_working_set_mib": peak_mib(),
    }
    write_outputs(args.csv, args.summary, rows, summary)
    print(json.dumps(summary, indent=2))
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())

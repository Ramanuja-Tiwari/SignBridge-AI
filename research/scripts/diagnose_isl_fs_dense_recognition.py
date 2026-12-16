"""Offline Phase 2.8 CTC diagnostics. No decoding policy or weights are changed."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from statistics import fmean
import sys

import torch

from research.scripts import evaluate_isl_fs_dense_heldout as held
from research.scripts import isl_fs_dense_bounded_decode as bounded
from research.scripts import isl_fs_dense_recognizer as fs
from research.scripts import select_isl_fs_dense_heldout as inventory
from research.scripts.isl_fs_dense_metrics import score
from research.scripts.test_isl_fs_dense_recognizer import peak_mib

MANIFEST_SHA = "d7ef8f3c84cc7edd3f5f229bad1722cb89848ba90dc8ab6655b58d7352572714"
CSV_SHA = "9c60ae7ea1f12d5c6f060501f79dd4c1aa3fcee22d7353342c134db86ecb0699"
CHECKPOINT = Path("C:/SignBridgeData/checkpoints/isl_fs_dense/recognition_signer.pt")
OUTPUT = inventory.RESULTS / "isl_fs_dense_phase_2_8_diagnostics.json"
# One-based frozen manifest positions, chosen from the earlier results before inference.
CASES = {5: "exact with space", 7: "repeat loss", 13: "repeat loss", 15: "final deletion",
         16: "internal deletion", 26: "internal and space loss", 27: "severe failure",
         30: "severe failure", 34: "space loss", 36: "exact repeat", 41: "repeat and internal loss",
         46: "exact repeat"}
LONG = "he5i9Qk39W8_seg000.mp4"
LABELS = ["blank", "space", *fs.ALPHABET[1:]]


def cases() -> tuple[list[dict], dict]:
    samples = inventory.frozen(MANIFEST_SHA)["samples"]
    data = inventory.safe_path(held.OUTPUT).read_bytes()
    if sha256(data).hexdigest() != CSV_SHA:
        raise ValueError("Phase 2.7 results changed")
    previous = {r["filename"]: r for r in csv.DictReader(data.decode().splitlines())
                if r["mode"] == "full"}
    chosen = []
    for position, reason in CASES.items():
        item = samples[position-1]
        row = previous[item["filename"]]
        if row["status"] != "ok" or row["reference"] != item["reference"]:
            raise ValueError("Unexpected reference or status")
        chosen.append(dict(item, position=position, reason=reason, prior=row["prediction_raw"],
                           sequence=row["sequence_sha256"]))
    if samples[0]["filename"] != LONG or previous[LONG]["status"] != "unsupported":
        raise ValueError("Unexpected long recording")
    return chosen, samples[0]


def deletion_slots(ref: str, hyp: str) -> list[tuple[int, int]]:
    """Trace short transcript prefixes with the original score and tie policy.

    Return (deleted reference index, number of preceding output characters).
    """
    def distance(i: int, j: int) -> int:
        return score(ref[:i], hyp[:j])["distance"] if i else j

    i, j = len(ref), len(hyp)
    slots = []
    while i:
        cost = distance(i, j)
        if j and cost == distance(i-1, j-1) + (ref[i-1] != hyp[j-1]):
            i -= 1
            j -= 1
        elif cost == distance(i-1, j) + 1:
            i -= 1
            slots.append((i, j))
        else:
            j -= 1
    return slots[::-1]


def trace(reference: str, logits: torch.Tensor) -> dict:
    transcript = fs.decode_logits(logits)
    ids = logits.argmax(dim=1).tolist()
    probs = torch.softmax(logits, dim=1)
    softmax_ids = probs.argmax(dim=1).tolist()
    frames, runs = [], []
    values = probs.tolist()
    for t, (label, p) in enumerate(zip(ids, values)):
        second = max((k for k in range(fs.CLASSES) if k != label), key=p.__getitem__)
        frames.append([t, LABELS[label], p[label], LABELS[second], p[second], p[0],
                       p[label] - p[second]])
        if t == 0 or label != ids[t-1]:
            runs.append(dict(start=t, end=t, token=LABELS[label], peak=p[label]))
        else:
            runs[-1]["end"] = t
            runs[-1]["peak"] = max(runs[-1]["peak"], p[label])

    emitted = [r for r in runs if r["token"] != "blank"]
    before_strip = "".join(" " if r["token"] == "space" else r["token"] for r in emitted)
    start = len(before_strip) - len(before_strip.lstrip())
    emitted = emitted[start:start + len(transcript)]
    if before_strip.strip() != transcript:
        raise ValueError("Trace disagrees with recognizer")
    gaps = []
    for i, j in deletion_slots(reference, transcript):
        left = emitted[j-1]["end"] + 1 if j else 0
        right = emitted[j]["start"] if j < len(emitted) else len(ids)
        target = fs.ALPHABET.index(reference[i]) + 1
        # Adjacent output runs bound an alignment gap, not a physical letter interval.
        interval = range(left, right)
        gaps.append(dict(reference_index=i, token=LABELS[target], preceding_outputs=j,
                         gap_start=left, gap_stop_exclusive=right,
                         runner_up_frames=sum(frames[t][3] == LABELS[target] for t in interval),
                         peak_in_gap=max((values[t][target] for t in interval), default=None),
                         mean_blank_in_gap=fmean(values[t][0] for t in interval) if interval else None))
    blanks = [r for r in runs if r["token"] == "blank"]
    return dict(raw_prediction=transcript, before_strip=before_strip, frames=frames, runs=runs,
                deletion_gaps=gaps, score=score(reference, transcript),
                softmax_id_differences=sum(i != j for i, j in zip(ids, softmax_ids)),
                softmax_prediction=fs.decode_ids(softmax_ids),
                blank_frames=ids.count(0), mean_blank=fmean(p[0] for p in values),
                mean_margin=fmean(r[-1] for r in frames), smallest_margin=min(frames, key=lambda r: r[-1]),
                longest_blank=max(blanks, key=lambda r: r["end"]-r["start"], default=None),
                weakest_emission=min(emitted, key=lambda r: r["peak"], default=None))


def inspect_supported(pipe, model, item: dict) -> dict:
    name = item["filename"]
    path = inventory.MEDIA / name
    inventory.verify(path, item)
    pipe.send("decode")
    frames = held.decode(path, {})
    indices = fs.frame_indices(len(frames), paper_mode=False)
    if sha256(indices.astype("<i4").tobytes()).hexdigest() != item["sequence"]:
        raise ValueError("Frame order differs from Phase 2.7")
    pipe.send("compute")
    base = fs.recognize(model, frames, paper_mode=False)
    if base.transcript != item["prior"]:
        raise ValueError("Phase 2.7 prediction did not reproduce")
    original = fs.preprocess_bgr(frames, paper_mode=False)
    del frames
    pipe.send("decode")
    streamed, meta = bounded.sequential_pixels(path, paper_mode=False)
    pipe.send("compute")
    if meta["selected_indices"] != indices.tolist():
        raise ValueError("Streaming selection differs")
    logits = bounded.predict(model, streamed)
    parity = bounded.check_equivalence(original, streamed, base, logits)
    return dict(filename=name, position=item["position"], reason=item["reason"],
                reference=item["reference"], parity=parity, video=meta, **trace(item["reference"], base.logits))


def long_modes(pipe, model, item: dict) -> dict:
    path = inventory.MEDIA / item["filename"]
    inventory.verify(path, item)
    result = {}
    for mode in ("full", "paper"):
        pipe.send("decode")
        pixels, video = bounded.sequential_pixels(path, paper_mode=mode == "paper")
        pipe.send("compute")
        logits = bounded.predict(model, pixels)
        del pixels
        result[mode] = dict(video=video, input_frames=len(logits),
                            score=score(item["reference"], fs.decode_logits(logits)))
    return dict(filename=item["filename"], modes=result)


def worker(pipe, clip: str | None) -> None:
    sys.addaudithook(held.offline)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    held.cv2.setNumThreads(1)
    chosen, long_item = cases()
    if clip is not None:
        chosen = [s for s in chosen if s["filename"] == clip]
        if len(chosen) != 1:
            raise ValueError("Choose a supported diagnostic filename")
    model = fs.load_recognizer(inventory.safe_path(CHECKPOINT))
    results = [inspect_supported(pipe, model, item) for item in chosen]
    # A mismatch above aborts the worker before the previously unsupported clip.
    extra = long_modes(pipe, model, long_item) if clip is None else None
    pipe.send(dict(cases=results, bounded_long=extra, worker_peak_mib=peak_mib()))


def supervised(clip: str | None) -> dict:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, clip))
    process.start()
    child.close()
    try:
        timeout = 120
        while True:
            message = held.receive(parent, timeout)
            if isinstance(message, dict):
                return message
            timeout = held.prior.MAX_DECODE_SECONDS if message == "decode" else 120
    finally:
        held.stop(process, parent)


def report(data: dict) -> dict:
    rows = data["cases"]
    frames = [frame for row in rows for frame in row["frames"]]
    gaps = [gap for row in rows for gap in row["deletion_gaps"]]
    return dict(
        **data, manifest_sha256=MANIFEST_SHA, phase_2_7_csv_sha256=CSV_SHA,
        checkpoint_sha256=fs.CHECKPOINT_SHA256, device="cpu", threads=[2, 1, 1],
        positions=list(CASES), labels=LABELS,
        columns=["frame", "top", "p_top", "second", "p_second", "p_blank", "margin"],
        protocol=[
            "Purposive subset of prior outcomes, one signer. No independent accuracy estimate.",
            "Thread order is torch, interop, OpenCV. CNN batch 32. Zero-based frame indices.",
            "All softmax values are uncalibrated. Margin is top minus second probability. "
            "Runs have inclusive endpoints. Lowest margin and weakest emission are descriptive ranks.",
            "Gaps between emitted CTC runs follow diagonal, deletion, insertion alignment. "
            "Multiple deletions can share one gap. Intervals can be empty and are not annotated signs.",
            "Supported full-mode parity requires exact pixels, logit rtol/atol 1e-6, identical IDs "
            "and transcripts. Only then run long modes separately. Buffer estimates exclude "
            "decoder internals, model and allocator memory. Phase 2.7 scores stay frozen.",
        ],
        totals=dict(frames=len(frames), blank_frames=sum(r["blank_frames"] for r in rows),
                    mean_blank=fmean(r[5] for r in frames), mean_margin=fmean(r[6] for r in frames),
                    softmax_id_differences=sum(r["softmax_id_differences"] for r in rows),
                    deletion_slots=len(gaps), deleted_tokens=Counter(g["token"] for g in gaps),
                    empty_slots=sum(g["gap_start"] == g["gap_stop_exclusive"] for g in gaps),
                    slots_with_target_second=sum(g["runner_up_frames"] > 0 for g in gaps)))


def demo(row: dict) -> None:
    print(row["filename"], "reference", repr(row["reference"]), "raw", repr(row["raw_prediction"]))
    print("Frame    top       P(top)   second    P(second)  P(blank)  margin (uncalibrated)")
    for t, token, p, second, q, blank, margin in row["frames"]:
        print(f"{t:5}    {token:7}   {p:.5f}  {second:7}   {q:.5f}    {blank:.5f}   {margin:.5f}")
    print("Runs (inclusive)", " ".join(
        f"{r['token']}[{r['start']}-{r['end']}]" for r in row["runs"]))
    print("Collapsed before trimming", repr(row["before_strip"]))
    print("Text-aligned deletion gaps, not physical sign locations")
    print(json.dumps(row["deletion_gaps"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip", help="One of the twelve official filenames, console only")
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(held.offline)
    if args.report and inventory.safe_path(OUTPUT).exists():
        parser.error("Preserve the existing report")
    data = supervised(args.clip)
    if args.clip:
        demo(data["cases"][0])
    else:
        result = report(data)
        with inventory.safe_path(OUTPUT).open("xb") as out:
            out.write(inventory.encoded(result))
        print(result["totals"])


if __name__ == "__main__":
    main()

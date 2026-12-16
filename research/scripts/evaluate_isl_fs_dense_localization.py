"""Offline feasibility on licensed segmented clips and a synthetic timeline only."""

import argparse
import csv
from hashlib import sha256
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from research.scripts import isl_fs_dense_bounded_decode as bounded
from research.scripts import isl_fs_dense_localizer as loc
from research.scripts import isl_fs_dense_recognizer as fs
from research.scripts import select_isl_fs_dense_heldout as inventory
from research.scripts import test_isl_fs_dense_localizer as guard
from research.scripts.test_isl_fs_dense_recognizer import peak_mib

MANIFEST_HASH = "d7ef8f3c84cc7edd3f5f229bad1722cb89848ba90dc8ab6655b58d7352572714"
PRIOR_HASH = "9c60ae7ea1f12d5c6f060501f79dd4c1aa3fcee22d7353342c134db86ecb0699"
OUTPUT = inventory.RESULTS / "isl_fs_dense_localization_summary.json"
POSITIONS = (5, 7, 36)
GAP_FRAMES = 30


def clips() -> list[dict]:
    """All paths come from the frozen acquisition list, never from user paths."""
    samples = inventory.frozen(MANIFEST_HASH)["samples"]
    return [samples[i-1] for i in POSITIONS]


def load_clip(item: dict) -> tuple[torch.Tensor, list[float], float, dict]:
    path = inventory.MEDIA / item["filename"]
    digest = inventory.verify(path, item)
    start = perf_counter()
    pixels, times, fps = loc.decode(path)
    metadata = dict(filename=item["filename"], sha256=digest, reference=item["reference"],
                    decode_preprocess_ms=1000 * (perf_counter()-start))
    return pixels, times, fps, metadata


def synthetic(parts: list[tuple]) -> tuple[torch.Tensor, list[float], float, dict]:
    """Build an artificial constant-rate sequence in RAM, without encoding media."""
    if not parts:
        raise ValueError("No synthetic inputs")
    fps = parts[0][2]
    if not 0 < fps <= 240 or any(p[2] != fps for p in parts):
        raise ValueError("Incompatible source rates")
    total = sum(len(p[0]) for p in parts) + (len(parts)+1)*GAP_FRAMES
    loc.check_budget(total, 224, 224)
    # Both source tensors and concatenation are live during construction.
    if (2*total+2)*3*224**2*4 > fs.MAX_INPUT_BYTES:
        raise ValueError("Synthetic composition exceeds pixel budget")
    black = fs.preprocess_bgr([np.zeros((224, 224, 3), np.uint8)], paper_mode=False)
    gap = black.expand(GAP_FRAMES, -1, -1, -1)
    blocks = [gap]
    for pixels, _, _, _ in parts:
        blocks.extend((pixels, gap))
    return (torch.cat(blocks), [i/fps for i in range(total)], fps,
            dict(filename="synthetic", gap_frames=GAP_FRAMES,
                 sources=[p[3]["filename"] for p in parts]))


def handoff(recognizer, pixels: torch.Tensor, interval: dict) -> dict:
    first, last = interval["start_frame"], interval["end_frame"]
    if not 0 <= first <= last < len(pixels):
        raise ValueError("Invalid recognition boundaries")
    segment = pixels[first:last+1]
    if len(segment) > fs.MAX_FRAMES:
        return dict(interval, status="unsupported", reason="Full-frame cap exceeded")
    start = perf_counter()
    logits = bounded.predict(recognizer, segment)
    if len(logits) != len(segment):
        raise ValueError("Recognition sequence mismatch")
    text = fs.decode_logits(logits)
    return dict(interval, status="ok", raw_transcript=text,
                recognition_ms=1000 * (perf_counter()-start),
                input_tensor_bytes=segment.numel()*segment.element_size(),
                worker_peak_so_far_mib=peak_mib())


def evaluate(classifier, recognizer, video: tuple) -> dict:
    pixels, times, fps, meta = video
    if len(pixels) != len(times):
        raise ValueError("Frame timestamps do not match")
    start = perf_counter()
    scores, ids = loc.classify(classifier, pixels)
    classified = perf_counter()
    regions = loc.intervals(scores, times)
    detected = perf_counter()
    results = [handoff(recognizer, pixels, region) for region in regions]
    return dict(**meta, material="synthetic" if meta["filename"] == "synthetic" else "pre-segmented",
                frames=len(times), fps=fps, last_timestamp_s=times[-1],
                clock="constructed index/fps" if meta["filename"] == "synthetic" else "relative MP4 PTS",
                classification_ms=1000 * (classified-start), interval_ms=1000 * (detected-classified),
                localization_and_recognition_ms=1000 * (perf_counter()-start),
                worker_peak_so_far_mib=peak_mib(), detections=results,
                frame_scores=scores, frame_class_ids=ids, timestamps_s=times)


def display(result: dict) -> None:
    print(result["filename"], result["material"], result["frames"], "frames")
    if not result["detections"]:
        print("  No candidate intervals")
    for region in result["detections"]:
        print(f"  {region['start_s']:.3f}-{region['end_s']:.3f}s "
              f"frames {region['start_frame']}-{region['end_frame']} "
              f"mean score {region['score_mean']:.4f} "
              f"raw candidate {region.get('raw_transcript', region.get('reason'))!r}")


def preview(video: tuple, result: dict) -> None:
    """Post-inference playback of model input only. No capture device or writes."""
    pixels, times, _, _ = video
    title = "SignBridge offline research - Q to close"
    try:
        for i, frame in enumerate(pixels):
            rgb = frame.permute(1, 2, 0).numpy() * np.array(fs.STD) + np.array(fs.MEAN)
            image = cv2.resize((rgb[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8), (480, 480))
            active = any(r["start_frame"] <= i <= r["end_frame"] for r in result["detections"])
            color = (90, 255, 130) if active else (255, 255, 255)
            cv2.rectangle(image, (0, 430), (479, 479), (18, 18, 18), -1)
            label = "candidate" if active else "outside"
            cv2.putText(image, f"{times[i]:.2f}s  {label}  score {result['frame_scores'][i]:.3f}",
                        (12, 459), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
            cv2.line(image, (0, 475), (int(479*(i+1)/len(times)), 475), color, 5)
            cv2.imshow(title, image)
            delay = times[i+1]-times[i] if i+1 < len(times) else 0.05
            if cv2.waitKey(max(1, min(250, round(1000*delay)))) & 255 in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


def historical(items: list[dict]) -> dict:
    """Whole-clip baselines only. No reference labels assigned to detections."""
    data = inventory.safe_path(inventory.RESULTS / "isl_fs_dense_heldout_evaluation.csv").read_bytes()
    if sha256(data).hexdigest() != PRIOR_HASH:
        raise ValueError("Prior evaluation changed")
    rows = {r["filename"]: r for r in csv.DictReader(data.decode().splitlines()) if r["mode"] == "full"}
    return {s["filename"]: dict(reference=s["reference"], raw=rows[s["filename"]]["prediction_raw"],
                                cer=float(rows[s["filename"]]["cer"])) for s in items}


def run(args) -> None:
    items = clips()
    if args.clip:
        items = [s for s in items if s["filename"] == args.clip]
        if len(items) != 1:
            raise ValueError("Expected an approved diagnostic filename")
    started = perf_counter()
    classifier = loc.load_localizer()
    loaded = perf_counter()
    recognizer = fs.load_recognizer(inventory.safe_path(loc.RECOGNIZER))
    ready = perf_counter()
    parts = [load_clip(item) for item in items]
    results = []
    if not args.synthetic:
        for video in parts:
            results.append(evaluate(classifier, recognizer, video))
            display(results[-1])
    if not args.clip:
        video = synthetic(parts)
        results.append(evaluate(classifier, recognizer, video))
        display(results[-1])
    if args.report:
        summary = dict(
            inputs=results, phase_2_7_positions=list(POSITIONS), acquisition_manifest_sha256=MANIFEST_HASH,
            localizer_sha256=loc.DIGEST, recognizer_sha256=fs.CHECKPOINT_SHA256,
            settings=dict(threshold=loc.THRESHOLD, max_gap_s=loc.MAX_GAP, min_span_s=loc.MIN_SPAN,
                          batch=loc.BATCH, recognition_batch=fs.CNN_BATCH, torch_threads=2,
                          interop_threads=1, opencv_threads=1, device="cpu"),
            localizer_load_ms=1000*(loaded-started), recognizer_load_ms=1000*(ready-loaded),
            wall_s=perf_counter()-started, worker_peak_mib=peak_mib(),
            historical_phase_2_7_full_clips=historical(items),
            localization_metrics=None, detected_interval_cer=None,
            protocol=[
                "Licensed pre-segmented signer_02 clips and an artificial sequence only. "
                "No independent temporal labels, continuous evaluation or validation claims.",
                "Synthetic sequence inserts 30 black frames before, between and after inputs. "
                "Composition boundaries are not temporal annotations.",
                "Frame numbers are zero-based and inclusive. Duration is last PTS minus first. "
                "Scores are uncalibrated frame maxima including any merged gaps.",
                "Recognition uses complete inclusive regions. Region tensor bytes describe views. "
                "Peak working set is cumulative per worker, not incremental memory.",
                "Wall time includes loading, verification, single decode per source, composition and "
                "all inference. Excludes interpreter startup and writing. Historical CER is separate.",
            ])
        guard.save(OUTPUT, summary)
        print("Worker peak MiB", summary["worker_peak_mib"], "wall seconds", summary["wall_s"])
    if args.preview:
        preview(video, results[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip", help="Approved filename only, for example jeKn-ZI5qB0_seg000.mp4")
    mode.add_argument("--synthetic", action="store_true", help="Run the in-memory demonstration")
    mode.add_argument("--report", action="store_true", help="Run singles and synthetic, save once")
    parser.add_argument("--preview", action="store_true", help="Replay after single or synthetic inference")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.report and (args.preview or inventory.safe_path(OUTPUT).exists()):
        parser.error("Report requires a new output and no preview")
    if not args.worker:
        return guard.supervised(__spec__.name, sys.argv[1:])
    guard.configure()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

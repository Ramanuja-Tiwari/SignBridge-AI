"""Compare explicit local videos without transforming, resampling or saving inputs."""

import argparse
import json
import math
import sys
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.scripts.recording_state import analyze, number


@contextmanager
def open_video(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise OSError(f"Cannot open {path}")
        yield reader
    finally:
        reader.release()


def frames(reader):
    count = 0
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        count += 1
        yield frame
    advertised = reader.get(cv2.CAP_PROP_FRAME_COUNT)
    if not count or (advertised > 0 and count != round(advertised)):
        raise ValueError(f"Decoded {count} frames, container reports {advertised}. "
                         "Check file integrity or container metadata.")


def capture_times(path: Path, count: int, size: tuple[int, int], expected: str):
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        print("No capture metadata. Actual camera timing unknown.")
        return None
    info = json.loads(sidecar.read_text(encoding="utf-8"))
    times = info["frame_times_s"]
    if (info["video"] != path.name or info["frames"] != count or len(times) != count
            or (info["width"], info["height"]) != size or times[0] != 0
            or not all(math.isfinite(t) for t in times)
            or any(b < a for a, b in zip(times, times[1:]))):
        raise ValueError("Video and capture metadata disagree")
    if info["label"].casefold() != expected.casefold():
        raise ValueError(f"Recorded label {info['label']} differs from supplied {expected}")
    print(f"Camera-reported FPS {number(info['camera_reported_fps'])}. "
          "AVI uses uniform playback intervals. Capture timestamps are diagnostic only.")
    return times


def print_delta(baseline, current) -> None:
    if not baseline.metrics or not current.metrics:
        return
    print("Coverage change (percentage points) " + ", ".join(
        f"{key} {current.metrics[key] - value:+.2f}" for key, value in baseline.metrics.items()
    ))


def compare(path: Path, expected: str, predictor, extractor_factory,
            warmup: Path | None = None):
    print(f"\n--- {path} | expected {expected} ---", flush=True)
    with ExitStack() as resources:
        trackers = {"fresh": resources.enter_context(closing(extractor_factory()))}
        if warmup:
            primed = resources.enter_context(closing(extractor_factory()))
            with open_video(warmup) as previous:
                for index, frame in enumerate(frames(previous), 1):
                    primed.extract(frame, draw=False)
            print(f"Primed second tracker with {index} preceding frames from {warmup}")
            trackers["primed"] = primed

        rows = {key: [] for key in trackers}
        elapsed = {key: 0.0 for key in trackers}
        with open_video(path) as reader:
            fps = reader.get(cv2.CAP_PROP_FPS)
            size = None
            for frame in frames(reader):
                dimensions = frame.shape[1], frame.shape[0]
                if size and size != dimensions:
                    raise ValueError("Video dimensions changed mid-clip")
                size = dimensions
                for key, tracker in trackers.items():
                    # Each tracker sees the same decoded pixels. Never draw on the source.
                    started = perf_counter()
                    result = tracker.extract(frame, draw=False)
                    elapsed[key] += perf_counter() - started
                    rows[key].append(result["features"].copy())

    count = len(rows["fresh"])
    times = capture_times(path, count, size, expected)
    if math.isfinite(fps) and fps > 0:
        print(f"Container FPS {fps:.3f}, estimated playback duration {count/fps:.3f} s")
        if times:
            print(f"Encoded minus observed first-to-last span "
                  f"{(count-1)/fps - times[-1]:+.4f} s")
    else:
        print("Container FPS and playback duration unknown")
    reports = {}
    for key, features in rows.items():
        print(f"\nTracker {key}")
        sequence = np.asarray(features, dtype=np.float32)
        report = analyze(sequence, predictor, size, elapsed[key], times)
        report.show(expected)
        reports[key] = report
    if warmup:
        print("Primed versus fresh on identical frames")
        print_delta(reports["fresh"], reports["primed"])
        a, b = np.asarray(rows["fresh"]), np.asarray(rows["primed"])
        common = np.isfinite(a) & np.isfinite(b)
        delta = np.abs(a[common] - b[common]).mean() if common.any() else None
        print(f"Mean absolute difference on jointly finite coordinates: "
              f"{float(delta) if delta is not None else 'n/a'}")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", nargs=2, action="append", required=True,
                        metavar=("VIDEO", "EXPECTED"), help="Repeat for each input, reference first")
    parser.add_argument("--warmup", type=Path, help="Process this earlier video on a second tracker")
    args = parser.parse_args()
    from ai.inference.include_predictor import IncludePredictor
    from ai.preprocessing.landmark_extractor import LandmarkExtractor

    predictor = IncludePredictor(device="cpu")
    print("Offline decoding runs without playback pacing. Extraction FPS excludes decode and prediction.")
    failed = False
    baseline = None
    for index, (name, expected) in enumerate(args.clip):
        try:
            if expected.casefold() not in predictor.label_map:
                raise ValueError(f"Unknown INCLUDE label {expected}")
            reports = compare(Path(name), expected, predictor, LandmarkExtractor, args.warmup)
            current = reports["fresh"]
            if index == 0:
                baseline = current
            elif baseline:
                print(f"Fresh versus first clip: {current.frames - baseline.frames:+d} frames")
                print_delta(baseline, current)
            if any(report.rejection for report in reports.values()):
                failed = True
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, cv2.error) as error:
            print(f"Comparison failed for {name}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

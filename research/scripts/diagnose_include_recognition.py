"""Phase 2.2. Offline, single extraction per clip. No production changes."""

import argparse
from contextlib import closing
from copy import copy
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.scripts import include_experiments as exp
from research.scripts.compare_recognition_inputs import capture_times, frames, open_video
from research.scripts.recording_state import MAX_FRAMES, coverage


RESEARCH = ROOT / "research"
RESULTS = RESEARCH / "results" / "include_diagnostics_phase_2_2.csv"
REFERENCE = "hospital_01"
OFFICIAL = (
    REFERENCE, "hospital_02", "hospital_03", "hospital_04", "doctor_01",
    "doctor_03", "medicine_01", "medicine_03", "police_01", "police_02", "police_03",
)


@dataclass(frozen=True)
class Clip:
    source: str
    expected: str
    original: np.ndarray
    times: np.ndarray
    detections: list[list[np.ndarray]]


def extract(path: Path, source: str, expected: str, webcam: bool) -> Clip:
    from ai.preprocessing.landmark_extractor import LandmarkExtractor

    detections = []

    class ObservedExtractor(LandmarkExtractor):
        """Capture both detector slots before the existing wrist assignment."""

        def landmarks_to_array(self, landmarks, number_of_points):
            points = super().landmarks_to_array(landmarks, number_of_points)
            if number_of_points == self.HAND_POINTS:
                detections[-1].append(points.copy())
            return points

    print(f"\nExtracting {source}", flush=True)
    rows = []
    with open_video(path) as reader, closing(ObservedExtractor()) as extractor:
        fps = reader.get(cv2.CAP_PROP_FPS)
        for frame in frames(reader):
            if len(rows) == MAX_FRAMES:
                raise ValueError("Input exceeds model limit. No silent truncation.")
            detections.append([])
            result = extractor.extract(frame, draw=False)
            rows.append(result["features"].copy())
            if len(detections[-1]) != result["hands_detected"]:
                raise RuntimeError("Raw detector order could not be recovered")
        size = frame.shape[1], frame.shape[0]
    sequence = np.asarray(rows, dtype=np.float32)
    print(f"{source} detector outputs above two: {sum(len(d) > 2 for d in detections)}")
    exp.validate(sequence)
    sequence.setflags(write=False)
    if webcam:
        observed = capture_times(path, len(sequence), size, expected)
        if observed is None:
            raise ValueError("Webcam comparison requires the timing sidecar")
        times = np.asarray(observed, dtype=float)
    else:
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid reference frame rate")
        times = np.arange(len(sequence), dtype=float) / fps
    exp.validate_clock(times, len(sequence))
    times.setflags(write=False)
    print(f"{source} frames={len(rows)} container_fps={fps:.4f} span={times[-1]:.4f}s "
          f"effective_fps={(len(rows)-1)/times[-1]:.3f} frame_cap={len(rows) == MAX_FRAMES}")
    return Clip(source, expected, sequence, times, detections)


class UpstreamPreprocessor:
    """Use the local training loader's interpolation, then its flatten/pad layout.

    The loader reads JSON files. Supply our three in-memory xy arrays instead.
    Never import the standalone evaluate.py, which executes file operations.
    """

    def preprocess(self, sequence):
        import torch
        from dataset import KeypointsDataset  # INCLUDE_DIR added by IncludePredictor

        exp.validate(sequence)
        layout = SimpleNamespace(frame_width=1920, frame_length=1080)
        blocks = []
        for group in (sequence[:, :50], sequence[:, 50:92], sequence[:, 92:]):
            points = group.reshape(len(sequence), -1, 2).copy()
            result = KeypointsDataset.interpolate(layout, points)
            blocks.append(result.reshape(len(sequence), -1).astype(np.float32))
        joined = np.concatenate(blocks, axis=1)
        padded = np.pad(joined, ((0, MAX_FRAMES - len(sequence)), (0, 0)))
        if not np.isfinite(padded).all():
            raise ValueError("Upstream loader left non-finite coordinates")
        return torch.from_numpy(padded).unsqueeze(0)


def describe(clip: Clip, movement: exp.Motion, per_frame: bool) -> None:
    n = len(clip.original)
    seen = exp.visibility(clip.original).any(axis=1)
    detected = np.flatnonzero(seen)
    gap_start, gap_stop = exp.longest_gap(seen)
    center = (np.arange(n) + 0.5) / n
    central = (center >= .25) & (center < .75)
    moving = movement.active
    quiet = np.isfinite(movement.wrist_speed) & ~moving
    hand = movement.hand_delta
    observed = hand[np.isfinite(hand)]
    sides = exp.visibility(clip.original)
    print(f"{clip.source} coverage {coverage(clip.original)}")
    if len(detected):
        print(f"First/last hand (1-based) {detected[0]+1}/{detected[-1]+1}")
    print(f"Longest no-hand run {gap_stop-gap_start} frames "
          f"({gap_start+1}-{gap_stop} inclusive)" if gap_stop else "No missing-hand runs")
    if gap_stop:
        print(f"Gap timestamp span {clip.times[gap_stop-1]-clip.times[gap_start]:.3f}s")
    print(f"Central any/both {100*seen[central].mean():.2f}% / "
          f"{100*sides[central].all(axis=1).mean():.2f}%")
    for name, mask in (("moving", moving), ("low", quiet), ("unknown", ~(moving | quiet))):
        print(f"No hand at {name} wrist speed: {(mask & ~seen).sum()}/{mask.sum()}")
    if len(observed):
        print(f"Hand motion observed {len(observed)}/{n-1}, "
              f"mean={observed.mean():.5f} median={np.median(observed):.5f} "
              f"p90={np.percentile(observed, 90):.5f}")
    print(f"Low-motion edges {np.count_nonzero(np.cumprod(quiet))} / "
          f"{np.count_nonzero(np.cumprod(quiet[::-1]))}, "
          f"trim keeps {movement.trim.start+1}-{movement.trim.stop}, "
          f"final wrist speed {movement.wrist_speed[-1]:.3f}")
    if per_frame:
        print("frame,hand_displacement,wrist_speed,visible_hands")
        for i in range(n):
            print(f"{i+1},{hand[i]:.6f},{movement.wrist_speed[i]:.5f},{sides[i].sum()}")


def score(clip: Clip, trial: str, sequence: np.ndarray, predictor) -> dict:
    """Rank against every class, including scores much smaller than 0.01%."""
    exp.validate(sequence)
    top = predictor.predict(sequence, top_k=len(predictor.label_map))["top_predictions"]
    rank = next(i for i, p in enumerate(top, 1) if p["label"] == clip.expected)
    values = coverage(sequence)
    row = {
        "source": clip.source, "trial": trial, "expected": clip.expected,
        "frames": len(sequence), "expected_rank": rank,
        "expected_pct": f"{100 * top[rank-1]['confidence']:.9g}",
        "winner": top[0]["label"], "winner_pct": f"{100 * top[0]['confidence']:.9g}",
        "top5_pct": " | ".join(f"{p['label']} {100*p['confidence']:.6g}" for p in top[:5]),
        **{key.replace(" ", "_") + "_pct": f"{value:.4f}" for key, value in values.items()},
    }
    if trial == "original":
        print(f"Baseline {clip.source} rank {rank} score {row['expected_pct']}% "
              f"top five {row['top5_pct']}")
    return row


def evaluate(clip: Clip, predictor, loader_probe, per_frame: bool = False) -> list[dict]:
    raw = clip.original
    rows = [score(clip, "original", raw, predictor)]
    movement = exp.motion(raw, clip.times)
    describe(clip, movement, per_frame)
    for trial, sequence in exp.temporal_trials(raw, clip.times, movement.trim):
        rows.append(score(clip, trial, sequence, predictor))

    detector = exp.upstream_order(raw, clip.detections)
    continuous = exp.continuous_order(raw)
    for trial, sequence in (("swap", exp.swap(raw)), ("detector", detector),
                            ("continuity", continuous)):
        changed = ~np.isclose(raw, sequence, rtol=0, atol=0, equal_nan=True).all(axis=1)
        print(f"{trial} changes {changed.sum()} frames")
        rows.append(score(clip, trial, sequence, predictor))

    for trial, sequence in (("loader", raw), ("detector_loader", detector)):
        local = predictor.preprocessor.preprocess(sequence)
        upstream = loader_probe.preprocessor.preprocess(sequence)
        print(f"{trial} maximum absolute tensor difference {(local-upstream).abs().max().item()}")
        rows.append(score(clip, trial, sequence, loader_probe))
    return rows


def degradation(reference: Clip, webcam: Clip, predictor) -> list[dict]:
    """A deterministic two-factor experiment. Stretch by nearest frame duplication."""
    base = reference.original
    mask = webcam.original
    longer = exp.sample(base, len(mask), "nearest")
    # Additional sensitivity control with exactly the template's per-side visibility.
    # Missing original points here are estimates from the existing interpolator.
    dense = predictor.preprocessor.interpolate_landmarks(longer.copy())
    return [
        score(reference, f"{webcam.source}_mask", exp.impose_mask(base, mask), predictor),
        score(reference, f"{webcam.source}_length", longer, predictor),
        score(reference, f"{webcam.source}_both", exp.impose_mask(longer, mask), predictor),
        score(reference, f"{webcam.source}_matched", exp.impose_mask(dense, mask), predictor),
    ]


def summary(rows: list[dict]) -> None:
    print("\nExpected rank / softmax % | authentic top-1 and top-5 counts")
    index = {(row["source"], row["trial"]): row for row in rows}
    for trial in dict.fromkeys(row["trial"] for row in rows):
        cases = [index[key, trial] for key in OFFICIAL if (key, trial) in index]
        ranks = [row["expected_rank"] for row in cases]
        cells = []
        for key in (REFERENCE, "W1", "W2"):
            r = index.get((key, trial))
            cells.append(f"{r['expected_rank']}/{r['expected_pct']}" if r else "-")
        print(f"{trial:22} {' '.join(cells)} | {ranks.count(1)}/{len(cases)} "
              f"{sum(rank <= 5 for rank in ranks)}/{len(cases)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", action="store_true", help="Print per-frame scalar motion")
    parser.add_argument("--write-metrics", action="store_true",
                        help="Create the separate aggregate CSV once. Never overwrites.")
    args = parser.parse_args()
    if args.write_metrics and RESULTS.exists():
        parser.error("Metrics file already exists. Omit --write-metrics to rerun in memory.")
    from ai.inference.include_predictor import IncludePredictor

    predictor = IncludePredictor(device="cpu")
    loader_probe = copy(predictor)  # same eval-mode weights, separate preprocessing
    loader_probe.preprocessor = UpstreamPreprocessor()
    official = RESEARCH / "test_videos"
    recorded = RESEARCH / "live_recordings"
    reference = extract(official / "hospital_01.MOV", REFERENCE, "hospital", False)
    webcams = [extract(recorded / f"hospital_0{i}.avi", f"W{i}", "hospital", True)
               for i in (1, 2)]
    rows = []
    for clip in (reference, *webcams):
        rows.extend(evaluate(clip, predictor, loader_probe, args.motion))
    for clip in webcams:
        rows.extend(degradation(reference, clip, predictor))

    # Apply the entire fixed grid to all controls, even if a webcam score worsens.
    for name in OFFICIAL[1:]:
        control = extract(official / f"{name}.MOV", name, name.split("_")[0], False)
        rows.extend(evaluate(control, predictor, loader_probe))
    summary(rows)
    if args.write_metrics:
        with RESULTS.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} non-identifying results to {RESULTS.name}")


if __name__ == "__main__":
    main()

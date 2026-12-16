"""Offline probes for INCLUDE. Coordinates stay in the extractor's xy space."""

from dataclasses import dataclass

import numpy as np

from research.scripts.recording_state import MAX_FRAMES, MIN_FRAMES


LENGTHS = (50, 69, 80, 100, 120)
METHODS = ("nearest", "linear")
MOTION_THRESHOLD = 0.5  # shoulder widths per second, diagnostic only


def validate(sequence: np.ndarray) -> None:
    if sequence.ndim != 2 or sequence.shape[1] != 134 or not 1 <= len(sequence) <= MAX_FRAMES:
        raise ValueError("Expected 1 to 169 frames with 134 xy features each")
    if not np.issubdtype(sequence.dtype, np.floating) or np.isinf(sequence).any():
        raise ValueError("Expected floating-point coordinates or NaN")


def validate_clock(times: np.ndarray, n: int) -> None:
    if (times.shape != (n,) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Expected a strictly increasing timestamp for each frame")


def sample(sequence: np.ndarray, count: int, method: str,
           times: np.ndarray | None = None) -> np.ndarray:
    """Endpoint-aligned sampling. No clock means uniform positions in frame index."""
    validate(sequence)
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= MAX_FRAMES:
        raise ValueError("Sample length must be between 1 and 169")
    if method not in METHODS:
        raise ValueError("Unknown temporal sampling method")
    clock = np.arange(len(sequence), dtype=float) if times is None else times
    validate_clock(clock, len(sequence))
    grid = np.linspace(clock[0], clock[-1], count)
    right = np.searchsorted(clock, grid)
    left = np.maximum(right - 1, 0)
    nearest = np.where(grid - clock[left] <= clock[right] - grid, left, right)
    result = sequence[nearest].copy()
    if method == "linear":
        # Keep exact hits, including NaNs. Between frames both values must exist.
        between = ~np.isclose(grid, clock[nearest], rtol=0, atol=1e-10)
        lo, hi = left[between], right[between]
        alpha = ((grid[between] - clock[lo]) / (clock[hi] - clock[lo]))[:, None]
        result[between] = (1 - alpha) * sequence[lo] + alpha * sequence[hi]
    return result


def at_25_fps(sequence: np.ndarray, times: np.ndarray, method: str) -> np.ndarray:
    validate_clock(times, len(sequence))
    intervals = round(25 * (times[-1] - times[0]))
    return sample(sequence, intervals + 1, method, times)


def hands(sequence: np.ndarray) -> np.ndarray:
    validate(sequence)
    return sequence[:, 50:].reshape(-1, 2, 21, 2)


def visibility(sequence: np.ndarray) -> np.ndarray:
    return np.isfinite(hands(sequence)).all(axis=-1).any(axis=-1)


def swap(sequence: np.ndarray) -> np.ndarray:
    output = sequence.copy()
    hands(output)[:] = hands(sequence)[:, ::-1]
    return output


def upstream_order(sequence: np.ndarray, detections: list[list[np.ndarray]]) -> np.ndarray:
    """Reapply generate_keypoints.py ordering to captured detector outputs."""
    validate(sequence)
    if len(detections) != len(sequence):
        raise ValueError("Detector history must match sequence length")
    output = sequence.copy()
    slots = hands(output)
    for i, found in enumerate(detections):
        wrists = sequence[i, 30:34].reshape(2, 2)
        if len(found) == 1 and not np.isfinite(wrists).all():
            # The original code dereferences a missing pose. Do not invent an order.
            raise ValueError("Single hand without pose wrists has no upstream ordering")
        slots[i] = np.nan
        if len(found) == 1:
            distances = ((wrists - found[0][0]) ** 2).sum(axis=1)
            slots[i, int(distances[1] < distances[0])] = found[0]
        elif len(found) >= 2:
            # process_hand_keypoints reads indices 0 and 1 only, in detector order.
            slots[i] = found[:2]
    return output


def continuous_order(sequence: np.ndarray) -> np.ndarray:
    """Minimize wrist distance to both pose and the last adjacent hand track.

    A missing previous slot falls back to its pose wrist. Ties keep the current
    order. No position is invented or carried forward through missing detections.
    """
    output = sequence.copy()
    slots = hands(output)
    for i in range(1, len(sequence)):
        pose = sequence[i, 30:34].reshape(2, 2)
        if not np.isfinite(pose).all():
            continue
        prev = slots[i - 1, :, 0]
        anchor = np.where(np.isfinite(prev).all(axis=1, keepdims=True), prev, pose)
        wrists = slots[i, :, 0]

        def cost(candidate):
            valid = np.isfinite(candidate).all(axis=1)
            return sum(np.linalg.norm(candidate[valid] - reference[valid], axis=1).sum()
                       for reference in (pose, anchor))

        if cost(wrists[::-1]) < cost(wrists):
            slots[i] = slots[i, ::-1].copy()
    return output


def impose_mask(sequence: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Map per-side visibility by relative frame index. Only remove observations."""
    mask = visibility(sample(template, len(sequence), "nearest"))
    output = sequence.copy()
    hands(output)[~mask] = np.nan
    return output


def longest_gap(visible: np.ndarray) -> tuple[int, int]:
    """Return the first longest absent run as half-open indices."""
    edges = np.flatnonzero(np.diff(np.r_[False, ~visible, False].astype(int)))
    if not len(edges):
        return 0, 0
    runs = edges.reshape(-1, 2)
    return tuple(runs[np.argmax(runs[:, 1] - runs[:, 0])])


def visible_window(sequence: np.ndarray) -> slice:
    """Boundary sensitivity only. Unseen hands need not mean idle frames."""
    seen = np.flatnonzero(visibility(sequence).any(axis=1))
    if len(seen) and seen[-1] - seen[0] + 1 >= MIN_FRAMES:
        return slice(seen[0], seen[-1] + 1)
    return slice(0, len(sequence))


@dataclass(frozen=True)
class Motion:
    hand_delta: np.ndarray
    wrist_speed: np.ndarray
    active: np.ndarray
    trim: slice


def motion(sequence: np.ndarray, times: np.ndarray) -> Motion:
    """Observe hands directly and independently estimate movement from pose wrists."""
    points = hands(sequence)
    n = len(points)
    validate_clock(times, n)
    # Mean adjacent-frame displacement over jointly observed, same-slot hand points.
    delta = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    counts = np.isfinite(delta).sum(axis=(1, 2))
    movement = np.full(n, np.nan)
    np.divide(np.nansum(delta, axis=(1, 2)), counts, out=movement[1:], where=counts > 0)

    # A missing hand detection is not evidence of idleness. Use pose only here.
    pose = sequence[:, :50].reshape(n, 25, 2)
    widths = np.linalg.norm(pose[:, 11] - pose[:, 12], axis=1)
    valid_widths = widths[np.isfinite(widths) & (widths > 0)]
    speed = np.full(n, np.nan)
    if len(valid_widths) and n > 1:
        distance = np.linalg.norm(np.diff(pose[:, 15:17], axis=0), axis=-1).max(axis=1)
        speed[1:] = distance / (np.median(valid_widths) * np.diff(times))
        # Three-interval median suppresses a one-frame wrist jump.
        padded = np.pad(speed[1:], 1, mode="edge")
        speed[1:] = np.median(np.stack((padded[:-2], padded[1:-1], padded[2:])), axis=0)
        speed[0] = speed[1]
    active = speed >= MOTION_THRESHOLD
    # Trim only known low-motion edges. Retain two context frames either side.
    keep = np.flatnonzero(active | ~np.isfinite(speed))
    trim = slice(0, n)
    if len(keep) and active.any():
        start, stop = max(0, keep[0] - 2), min(n, keep[-1] + 3)
        if stop - start >= MIN_FRAMES:
            trim = slice(start, stop)
    return Motion(movement, speed, active, trim)


def temporal_trials(sequence: np.ndarray, times: np.ndarray, trim: slice):
    """Clock conversion and artificial length normalization are distinct trials."""
    validate(sequence)
    validate_clock(times, len(sequence))
    for prefix, region in (("", slice(None)), ("trim_", trim)):
        rows = sequence[region]
        if prefix:
            yield "trim", rows.copy()
        for method in METHODS:
            yield f"{prefix}fps25_{method}", at_25_fps(rows, times[region], method)
            for count in LENGTHS:
                yield f"{prefix}n{count}_{method}", sample(rows, count, method)
    # Deliberately aggressive control if the pose motion heuristic trims nothing.
    # Keep all interior dropouts. Never use this to infer the true sign boundary.
    window = visible_window(sequence)
    rows = sequence[window]
    yield "visible", rows.copy()
    for method in METHODS:
        yield f"visible_fps25_{method}", at_25_fps(rows, times[window], method)
        yield f"visible_n69_{method}", sample(rows, 69, method)

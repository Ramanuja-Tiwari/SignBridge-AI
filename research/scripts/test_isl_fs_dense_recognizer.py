"""Offline CPU smoke check using only synthetic pixels and an explicit checkpoint."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


def peak_mib() -> float:
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024
        )

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]

    counters = MemoryCounters()
    counters.size = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    if not psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(counters), counters.size
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak / 1024**2


def require(condition: bool, description: str) -> None:
    if not condition:
        raise AssertionError(description)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()

    attempts = []

    def offline(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind"}:
            attempts.append(event)
            raise PermissionError("Offline smoke test")

    sys.addaudithook(offline)
    import cv2
    import numpy as np
    import torch
    if __package__:
        from . import isl_fs_dense_recognizer as fs
    else:
        import isl_fs_dense_recognizer as fs

    torch.set_num_threads(2)
    start = perf_counter()
    model = fs.load_recognizer(args.checkpoint)
    load_ms = (perf_counter() - start) * 1000
    require(all(not m.training for m in model.modules()), "Model in training mode")
    require(all(t.device.type == "cpu" for t in model.state_dict().values()), "Expected CPU")
    require(sum(p.numel() for p in model.parameters()) == 14_359_160, "Parameter count")

    def state_hash():
        digest = hashlib.sha256()
        for value in model.state_dict().values():
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    before = state_hash()
    rng = np.random.default_rng(25)
    rgb = rng.integers(0, 256, size=(33, 96, 128, 3), dtype=np.uint8)
    bgr = rgb[..., ::-1].copy()
    # Independent RGB-first calculation for the same synthetic clip.
    resized = cv2.resize(rgb[0], (224, 224))
    reference = (resized.astype(np.float32) / 255 - np.array(fs.MEAN)) / np.array(fs.STD)
    pixels = fs.preprocess_bgr(bgr[:1], paper_mode=False)
    np.testing.assert_allclose(pixels[0].numpy(), reference.transpose(2, 0, 1), atol=1e-6)

    def check_mode(_module, _args):
        require(torch.is_inference_mode_enabled(), "Inference guard missing")

    model.cnn.register_forward_pre_hook(check_mode)
    model.rnn.register_forward_pre_hook(check_mode)

    def run(n, batch=32):
        result = fs.recognize(model, bgr[:n], paper_mode=True, batch_size=batch)
        require(result.logits.shape == (n, 28), "CTC dimensions")
        require(torch.isfinite(result.logits).all().item(), "Nonfinite CTC")
        require(result.logits.is_inference(), "Unexpected gradient tracking")
        require(set(result.transcript) <= set(fs.ALPHABET), "Unexpected character")
        return result

    run(1)
    run(7)
    first = run(33)
    repeated = run(33)
    smaller = run(33, 8)
    torch.testing.assert_close(first.logits, repeated.logits, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(first.logits, smaller.logits, rtol=1e-5, atol=1e-5)
    require(first.transcript == repeated.transcript == smaller.transcript, "CTC mismatch")
    require(before == state_hash(), "Model state changed")
    with args.checkpoint.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == fs.CHECKPOINT_SHA256,
                "Checkpoint changed")
    require(not attempts, "Network access attempted")
    print(json.dumps({
        "synthetic_only": True, "lengths": [1, 7, 33], "batches": [32, 8],
        "cpu_threads": torch.get_num_threads(), "load_ms": load_ms,
        "clip_33_ms": first.timings_ms, "repeated_ms": repeated.timings_ms,
        "repeat_max_abs": (first.logits - repeated.logits).abs().max().item(),
        "batch_max_abs": (first.logits - smaller.logits).abs().max().item(),
        "peak_process_mib": peak_mib(), "state_unchanged": True,
        "socket_attempts": len(attempts),
    }, indent=2))


if __name__ == "__main__":
    main()

"""Restricted real-checkpoint smoke test and shared Windows worker guard."""

import argparse
from collections import Counter
import ctypes
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from research.scripts import isl_fs_dense_localizer as loc
from research.scripts import select_isl_fs_dense_heldout as inventory
from research.scripts.evaluate_isl_fs_dense_heldout import offline
from research.scripts.test_isl_fs_dense_recognizer import peak_mib

MANIFEST = inventory.RESULTS / "isl_fs_dense_localizer_manifest.json"
TIMEOUT = 120
MEMORY_LIMIT = 4 * 1024**3


def limit_worker() -> None:
    """Apply a private Windows job process commit limit before deserialization."""
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("This research worker requires 64-bit Windows")
    u32, u64, handle = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", u64), ("job_time", u64), ("flags", u32),
                    ("min_ws", u64), ("max_ws", u64), ("active", u32),
                    ("affinity", u64), ("priority", u32), ("scheduling", u32)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", u64 * 6), ("process_memory", u64),
                    ("job_memory", u64), ("peak_process", u64), ("peak_job", u64)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = handle
    kernel.GetCurrentProcess.restype = handle
    kernel.SetInformationJobObject.argtypes = [handle, u32, ctypes.POINTER(Extended), u32]
    kernel.AssignProcessToJobObject.argtypes = [handle, handle]
    kernel.CloseHandle.argtypes = [handle]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = Extended()
        limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        limits.process_memory = MEMORY_LIMIT
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(job)


def supervised(module: str, args: list[str]) -> int:
    """A native decode or load hang cannot outlive the subprocess timeout."""
    command = [sys.executable, "-B", "-m", module, "--worker", *args]
    return subprocess.run(command, timeout=TIMEOUT, check=False).returncode


def configure() -> None:
    limit_worker()
    sys.addaudithook(offline)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)


def save(path: Path, document: dict) -> None:
    content = inventory.encoded(document)
    with inventory.safe_path(path).open("xb") as out:
        out.write(content)


def smoke() -> dict:
    start = perf_counter()
    model = loc.load_localizer()
    load_ms = 1000 * (perf_counter() - start)
    state = model.state_dict()
    rng = np.random.default_rng(29)
    frames = rng.integers(0, 256, (65, 96, 128, 3), dtype=np.uint8)
    pixels = loc.fs.preprocess_bgr(frames, paper_mode=False)
    start = perf_counter()
    scores, ids = loc.classify(model, pixels)
    inference_ms = 1000 * (perf_counter() - start)
    if (len(scores) != 65 or len(ids) != 65 or (scores, ids) != loc.classify(model, pixels)
            or not all(0 <= p <= 1 for p in scores) or not all(0 <= i < 27 for i in ids)):
        raise ValueError("Synthetic classifier smoke test failed")
    digest = sha256(loc.WEIGHTS.read_bytes()).hexdigest()
    if digest != loc.DIGEST:
        raise ValueError("Checkpoint changed")
    return dict(
        filename=loc.WEIGHTS.name, revision="7782c74253bc10d51ea4082a09ac9f987589caf8",
        source="https://huggingface.co/kirandevraj/ISL-Fingerspelling/resolve/7782c74253bc10d51ea4082a09ac9f987589caf8/frame_classifier_signer.pt",
        publisher="R. Kirandevraj, V. K. Kurmi, V. P. Namboodiri and C. V. Jawahar, ICPR 2026",
        attribution="Dense Frame Annotations for Low-Resource ISL Fingerspelling Recognition",
        project="https://kirandevraj.github.io/ISL-Fingerspelling/",
        license="CC BY-NC 4.0", use="Unmodified weights for noncommercial academic evaluation.",
        license_url="https://creativecommons.org/licenses/by-nc/4.0/",
        bytes=loc.SIZE, publisher_lfs_sha256=loc.DIGEST, verified_local_sha256=digest,
        architecture="Stage 1 ResNet-18 with linear 512 to 27 head, signer-independent",
        vocabulary=loc.VOCABULARY, preprocessing="Existing uint8 linear resize 224x224 then RGB and ImageNet normalization",
        protocol="https://github.com/Kirandevraj/ISL-Fingerspelling-Dense",
        threshold=loc.THRESHOLD, max_endpoint_gap_s=loc.MAX_GAP, min_endpoint_span_s=loc.MIN_SPAN,
        frame_batch=loc.BATCH, score="Maximum softmax across 27 labels, uncalibrated",
        inspection=dict(unsafe_globals=[], weights_only=True, strict=True, all_finite=True,
                        root="OrderedDict", device="cpu", memory_limit_bytes=MEMORY_LIMIT,
                        timeout_s=TIMEOUT, tensors=Counter(str(t.dtype) for t in state.values()),
                        tensor_bytes=sum(t.numel()*t.element_size() for t in state.values()),
                        parameters=sum(p.numel() for p in model.parameters())),
        synthetic_only=dict(seed=29, frames=65, repeat_identical=True, load_ms=load_ms,
                            inference_ms=inference_ms, worker_peak_mib=peak_mib()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--save-manifest", action="store_true")
    args = parser.parse_args()
    if args.save_manifest and inventory.safe_path(MANIFEST).exists():
        parser.error("Manifest already exists")
    if not args.worker:
        return supervised(__spec__.name, sys.argv[1:])
    configure()
    data = smoke()
    if args.save_manifest:
        save(MANIFEST, data)
    print(data["inspection"], data["synthetic_only"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

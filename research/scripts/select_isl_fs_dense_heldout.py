"""Phase 2.7 selection, publisher inventory and separately approved acquisition."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import shutil
import stat
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

RESULTS = Path(__file__).absolute().parents[1] / "results"
PRIOR = RESULTS / "isl_fs_dense_official_sample_manifest.json"
PRIOR_HASH = "e60122376dbbe2f8445d9e43a0df92f401e0126465bb16b10c7f4db0b073aa58"
MANIFEST = RESULTS / "isl_fs_dense_heldout_manifest.json"
DATA = Path("C:/SignBridgeData/datasets/isl_fs_dense")
MEDIA = DATA / "heldout_phase_2_7"
DATASET = "kirandevraj/ISL-Fingerspelling"
REVISION = "f62471b421bd2244664c6814ad4a80a6e314d537"
API = f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}?blobs=true"
ORIGIN = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/videos/"
BUDGET = 100 * 1024**2
SEED = 42


def safe_path(path: Path) -> Path:
    path = path.absolute()
    if path.drive.startswith("\\\\") or ".." in path.parts:
        raise ValueError("Unsafe local path")
    for parent in (*reversed(path.parents), path):
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("Redirected path")
    return path


def unique(rows: list[dict], key: str) -> dict:
    index = {r[key]: r for r in rows}
    if len({k.casefold() for k in index}) != len(rows):
        raise ValueError("Duplicate identifier")
    return index


def tables() -> tuple[list[dict], dict]:
    raw = safe_path(PRIOR).read_bytes()
    if sha256(raw).hexdigest() != PRIOR_HASH:
        raise ValueError("Phase 2.6 manifest changed")
    prior = json.loads(raw)
    indexes = []
    for entry in prior["metadata"]:
        path = safe_path(DATA / "official_samples" / entry["filename"])
        if path.stat().st_size != entry["bytes"]:
            raise ValueError("Incorrect table size")
        data = path.read_bytes()
        if sha256(data).hexdigest() != entry["local_sha256"]:
            raise ValueError("Incorrect table digest")
        indexes.append(unique(list(csv.DictReader(data.decode("utf-8-sig").splitlines())), "uid"))
    references, splits, standard = indexes
    if not references.keys() == splits.keys() == standard.keys():
        raise ValueError("Unmatched table identifiers")
    population = []
    signer_splits = defaultdict(set)
    sources = defaultdict(set)
    for uid, row in splits.items():
        ref = references[uid]["text"]
        source = uid[:11]
        if (not re.fullmatch(r"[\w-]{11}_seg[0-9]{3}", uid, re.ASCII)
                or not ref.strip() or len(ref) > 1024 or not row["signer"]
                or row["split"] not in ("train", "test")
                or standard[uid]["split"] not in ("train", "test")):
            raise ValueError("Invalid metadata")
        signer_splits[row["signer"]].add(row["split"])
        sources[source].add(row["split"])
        if row["split"] == "test":
            population.append(dict(filename=uid + ".mp4", source_video=source,
                                   signer=row["signer"], signer_split=row["split"],
                                   standard_split=standard[uid]["split"], reference=ref))
    if any(len(s) > 1 for s in (*signer_splits.values(), *sources.values())):
        raise ValueError("Partition overlap")
    return population, prior


def band(text: str) -> str:
    return next(label for limit, label in [(7, "01-07"), (11, "08-11"), (15, "12-15"),
                                           (19, "16-19"), (1024, "20+")] if len(text) <= limit)


def repeated(text: str) -> bool:
    return bool(re.search(r"([a-z])\1", text.lower()))


def describe(rows: list[dict]) -> dict:
    refs = [r["reference"] for r in rows]
    return dict(clips=len(rows), signers=Counter(r["signer"] for r in rows),
                sources=len({r["source_video"] for r in rows}),
                lengths=Counter(str(len(t)) for t in refs), bands=Counter(map(band, refs)),
                spaces=sum(" " in t for t in refs), repeats=sum(map(repeated, refs)),
                outside_alphabet=sum(bool(re.search("[^a-z ]", t)) for t in refs))


def select(rows: list[dict], target: int = 50) -> list[dict]:
    """Largest remainder quotas, rare strata first. Fail closed on source conflicts."""
    unique(rows, "filename")
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["filename"]):
        if row["signer_split"] != "test":
            raise ValueError("Non-test sample")
        groups[row["signer"], band(row["reference"])].append(row)
    count = min(target, len(rows))
    quotas = {k: len(v) * count // len(rows) for k, v in groups.items()}
    order = sorted(groups, key=lambda k: (-(len(groups[k]) * count % len(rows)), k))
    for k in order[:count - sum(quotas.values())]:
        quotas[k] += 1
    chosen, used = [], set()
    rng = random.Random(SEED)
    for k in sorted(groups, key=lambda key: (len(groups[key]), key)):
        rng.shuffle(groups[k])
        for r in groups[k]:
            if quotas[k] and r["source_video"] not in used:
                chosen.append(r)
                used.add(r["source_video"])
                quotas[k] -= 1
    if len(chosen) != count:
        raise ValueError("Source cap prevents allocation. Review selection before proceeding.")
    return chosen


def plan() -> dict:
    population, prior = tables()
    excluded = sorted(s["filename"] for s in prior["samples"])
    eligible = [r for r in population if r["filename"] not in excluded]
    chosen = select(eligible)
    return dict(schema="heldout-2.7", dataset=DATASET, dataset_revision=REVISION,
                publisher=prior["publisher"], license=prior["license"], license_url=prior["license_url"],
                use=prior["use"], metadata=prior["metadata"], prior_manifest_sha256=PRIOR_HASH,
                seed=SEED, target=50, excluded=excluded, population=describe(population),
                eligible=describe(eligible), selected=describe(chosen), budget_bytes=BUDGET,
                method="Signer test only. Proportional signer x length quotas by largest remainder "
                       "(lexical ties). Ascending stratum size then key, Python 3.12 Random(42) "
                       "shuffle of filename-sorted clips per stratum, first unused source prefix "
                       "per draw. One per source. No stress additions. No duration or frame metadata.",
                publisher_metadata=API, samples=chosen)


def inventory(selection: dict, files: list[dict]) -> dict:
    indexed = unique(files, "filename")
    if indexed.keys() != unique(selection["samples"], "filename").keys():
        raise ValueError("Inventory differs from frozen selection")
    samples = []
    for row in selection["samples"]:
        name = row["filename"]
        item = indexed[name]
        size, digest = item["bytes"], item["publisher_lfs_sha256"]
        if (type(size) is not int or size < 16 or not re.fullmatch("[0-9a-f]{64}", digest)
                or row["signer_split"] != "test" or name in selection["excluded"]
                or not re.fullmatch(r"[\w-]{11}_seg[0-9]{3}\.mp4", name, re.ASCII)):
            raise ValueError("Invalid acquisition entry")
        samples.append(dict(row, source=ORIGIN + name, bytes=size, publisher_lfs_sha256=digest))
    total = sum(s["bytes"] for s in samples)
    if total > BUDGET:
        raise ValueError(f"Over budget at {total} bytes. Stop for approval.")
    return dict(selection, samples=samples, total_bytes=total)


def encoded(doc: dict) -> bytes:
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def frozen(expected: str) -> dict:
    data = safe_path(MANIFEST).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Manifest digest mismatch")
    doc = inventory(plan(), json.loads(data)["samples"])
    if data != encoded(doc):
        raise ValueError("Manifest disagrees with verified metadata or selection")
    return doc


class HTTPSOnly(HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (target.scheme != "https" or target.username is not None or target.port not in (None, 443)
                or not (target.hostname == "huggingface.co"
                        or (target.hostname or "").endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("Unapproved redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def publisher(selection: dict) -> dict:
    with build_opener(HTTPSOnly()).open(API, timeout=20) as response:
        meta = json.loads(response.read(4_000_000))
    if (meta["sha"] != REVISION or meta["id"] != DATASET
            or meta["cardData"]["license"] != "cc-by-nc-4.0"):
        raise ValueError("Publisher revision, dataset or license mismatch")
    wanted = {"videos/" + s["filename"] for s in selection["samples"]}
    files = []
    for r in meta["siblings"]:
        if r["rfilename"] in wanted:
            lfs = r["lfs"]
            if lfs["size"] != r["size"]:
                raise ValueError("Publisher size mismatch")
            files.append(dict(filename=r["rfilename"][7:], bytes=r["size"],
                              publisher_lfs_sha256=lfs["sha256"]))
    return inventory(selection, files)


def destination(total: int) -> None:
    folder = safe_path(MEDIA)
    if (os.name != "nt" or folder.resolve() != folder or folder.exists()
            or not folder.parent.is_dir() or "onedrive" in str(folder).lower()
            or shutil.disk_usage(folder.parent).free < total):
        raise ValueError("Expected a new, local external folder with adequate space")


def verify(path: Path, item: dict) -> str:
    info = safe_path(path).stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != item["bytes"]:
        raise ValueError("Recording size mismatch")
    with path.open("rb") as stream:
        header = stream.read(16)
        if header[4:8] != b"ftyp" or not 16 <= int.from_bytes(header[:4], "big") <= info.st_size:
            raise ValueError("Invalid MP4 header")
        stream.seek(0)
        digest = sha256(stream.read(info.st_size + 1)).hexdigest()
    if digest != item["publisher_lfs_sha256"]:
        raise ValueError("Recording SHA-256 mismatch")
    return digest


def download(item: dict) -> None:
    path = safe_path(MEDIA / item["filename"])
    partial = safe_path(path.with_suffix(".mp4.part"))
    if path.exists() or partial.exists():
        raise FileExistsError("Refusing to replace a recording or partial")
    with partial.open("xb") as out, build_opener(HTTPSOnly()).open(item["source"], timeout=15) as response:
        left = item["bytes"]
        if response.status != 200 or int(response.headers.get("Content-Length", left)) != left:
            raise ValueError("Invalid recording response")
        while left:
            chunk = response.read(min(left, 65536))
            if not chunk:
                raise ValueError("Truncated recording")
            out.write(chunk)
            left -= len(chunk)
        if response.read(1):
            raise ValueError("Excess content")
    digest = verify(partial, item)
    # Windows rename is exclusive. Acquisition is restricted to Windows.
    if os.name != "nt":
        raise OSError("Windows required")
    partial.rename(path)
    print(item["filename"], digest, flush=True)


def acquire(doc: dict, expected: str) -> None:
    destination(doc["total_bytes"])
    MEDIA.mkdir()
    for index, item in enumerate(doc["samples"]):
        try:
            subprocess.run([sys.executable, "-B", "-m", __spec__.name,
                            "--worker", expected, str(index)], timeout=90, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise RuntimeError(f"Stopped at {item['filename']}. Preserve partials for review.") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--freeze", action="store_true", help="Query publisher metadata only")
    mode.add_argument("--acquire-approved", metavar="MANIFEST_SHA256")
    mode.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        expected, index = args.worker
        download(frozen(expected)["samples"][int(index)])
    elif args.acquire_approved:
        acquire(frozen(args.acquire_approved), args.acquire_approved)
    elif args.plan:
        print(encoded(plan()).decode())
    else:
        if safe_path(MANIFEST).exists():
            raise FileExistsError("Selection already frozen")
        selection = plan()
        doc = publisher(selection)
        destination(doc["total_bytes"])
        data = encoded(doc)
        with MANIFEST.open("xb") as out:
            out.write(data)
        print(sha256(data).hexdigest(), doc["total_bytes"], doc["selected"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Never print signed redirect URLs.
        print(type(error).__name__, str(error) if isinstance(error, (ValueError, RuntimeError, KeyError))
              else getattr(error, "code", ""), file=sys.stderr)
        raise SystemExit(1)

"""Download TractoInferno (OpenNeuro ds003900) subjects from the public S3 bucket.

Only the files needed for this project are fetched by default: bundle
tractograms, FA, tissue masks and fODF peaks/SH (for generating whole-brain
"other" streamlines). The dataset is CC0.
"""

import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET_URL = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds003900"
SPLITS = ("trainset", "validset", "testset")
DEFAULT_PARTS = ("tractography", "dti/*__fa", "mask", "fodf/*__peaks", "sh")


def _list(prefix: str, delimiter: str | None = "/") -> tuple[list, list]:
    """Return (keys with sizes, common prefixes) under ``prefix``."""
    keys, prefixes, token = [], [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        url = f"{BUCKET_URL}?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            body = resp.read().decode()
        prefixes += re.findall(r"<CommonPrefixes><Prefix>([^<]*)</Prefix>", body)
        keys += [
            (key, int(size))
            for key, size in re.findall(
                r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", body
            )
        ]
        match = re.search(r"<NextContinuationToken>([^<]*)<", body)
        if match is None:
            return keys, prefixes
        token = match.group(1)


def list_subjects(split: str) -> list[str]:
    """Subject IDs (e.g. ``sub-1001``) in an official split, sorted."""
    _, prefixes = _list(f"{DATASET}/derivatives/{split}/")
    return sorted(p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes)


def _wanted(key: str, parts: tuple[str, ...]) -> bool:
    rel = key.split("/", 4)[-1]  # e.g. "dti/sub-1001__fa.nii.gz"
    for part in parts:
        folder, _, stem = part.partition("/")
        if rel.startswith(folder + "/") and (
            not stem or stem.lstrip("*") in rel.split("/", 1)[1]
        ):
            return True
    return False


def download_subject(
    split: str, subject: str, root: Path, parts: tuple[str, ...] = DEFAULT_PARTS
) -> int:
    """Download one subject's selected files; returns bytes downloaded."""
    keys, _ = _list(f"{DATASET}/derivatives/{split}/{subject}/", delimiter=None)
    total = 0
    for key, size in keys:
        if not _wanted(key, parts):
            continue
        dest = root / key.split("/derivatives/", 1)[1]
        if dest.exists() and dest.stat().st_size == size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(f"{BUCKET_URL}/{urllib.parse.quote(key)}", tmp)
        tmp.rename(dest)
        total += size
    return total


def download(
    root: Path,
    counts: dict[str, int],
    *,
    parts: tuple[str, ...] = DEFAULT_PARTS,
    workers: int = 4,
) -> None:
    """Download the first ``counts[split]`` subjects of each split into ``root``."""
    jobs = [
        (split, subject)
        for split, n in counts.items()
        for subject in list_subjects(split)[:n]
    ]

    def run(job):
        split, subject = job
        nbytes = download_subject(split, subject, root, parts)
        print(f"{split}/{subject}: {nbytes / 1e6:.0f} MB", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, jobs))

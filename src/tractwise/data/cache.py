"""Build the training/evaluation cache from TractoInferno subjects.

Each subject is processed independently into ``<cache>/<split>/<subject>.npz``:

* ``points``  float16 (S, N, 3): streamlines resampled to N points, in RAS+ mm,
  centered on the subject's white-matter centroid
* ``labels``  int8 (S,): bundle index, or ``OTHER`` for generated streamlines
* ``center``  float32 (3,): the centroid that was subtracted (add it back to
  return to the subject's native RAS+ space)

``load_split`` then concatenates a split into contiguous arrays for training.
"""

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from tractwise.data.bundles import (
    BUNDLES,
    OTHER,
    list_local_subjects,
    load_bundles,
    subject_dir,
    wm_center,
)
from tractwise.data.streamlines import resample


@dataclass
class CacheConfig:
    n_points: int = 32
    # Training/validation: cap streamlines per bundle per subject for balance.
    max_per_bundle: int = 2000
    max_other: int = 10_000
    # Test: an unbiased sample of the subject's bundle streamlines plus "other".
    test_bundle_sample: int = 50_000
    test_max_other: int = 15_000
    # "Other" generation (see tractwise.data.other).
    n_seeds: int = 50_000
    other_min_distance: float = 8.0
    seed: int = 0


def _subsample(rng, items, n):
    if len(items) <= n:
        return list(items)
    return [items[i] for i in np.sort(rng.choice(len(items), n, replace=False))]


def build_subject(
    root: Path, split: str, subject: str, out_dir: Path, cfg: CacheConfig,
    device: str | None = None, threads: int = 0,
) -> dict:  # fmt: skip
    """Process one subject into ``out_dir/<subject>.npz``; returns its stats."""
    from tractwise.data import other as other_mod  # heavy imports in workers

    t0 = time.perf_counter()
    rng = np.random.default_rng([cfg.seed, int(subject.split("-")[1])])
    sub_dir = subject_dir(root, split, subject)
    bundles = load_bundles(sub_dir)
    center = wm_center(sub_dir)

    tracked = other_mod.track_whole_brain(
        sub_dir, n_seeds=cfg.n_seeds, seed=cfg.seed, threads=threads
    )
    others, _ = other_mod.select_other(
        tracked, bundles, min_distance=cfg.other_min_distance, seed=cfg.seed,
        device=device,
    )  # fmt: skip

    lines, labels = [], []
    if split == "testset":
        pool = [(sl, BUNDLES.index(n)) for n, sls in bundles.items() for sl in sls]
        pool = _subsample(rng, pool, cfg.test_bundle_sample)
        lines += [p[0] for p in pool]
        labels += [p[1] for p in pool]
        others = _subsample(rng, others, cfg.test_max_other)
    else:
        for name, sls in bundles.items():
            chosen = _subsample(rng, sls, cfg.max_per_bundle)
            lines += chosen
            labels += [BUNDLES.index(name)] * len(chosen)
        others = _subsample(rng, others, cfg.max_other)
    lines += others
    labels += [OTHER] * len(others)

    points = resample(lines, cfg.n_points) - center
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / f"{subject}.npz",
        points=points.astype(np.float16),
        labels=np.asarray(labels, dtype=np.int8),
        center=center,
    )
    return {
        "subject": subject,
        "n_streamlines": len(labels),
        "n_other": len(others),
        "n_tracked": len(tracked),
        "bundles_present": sorted(bundles),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def build_cache(
    root: Path,
    cache_dir: Path,
    splits=("trainset", "validset", "testset"),
    cfg: CacheConfig | None = None,
    *,
    workers: int = 3,
) -> None:
    """Build the cache for every locally downloaded subject (skips finished ones)."""
    cfg = cfg or CacheConfig()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    jobs = [
        (split, sub)
        for split in splits
        for sub in list_local_subjects(root, split)
        if not (cache_dir / split / f"{sub}.npz").exists()
    ]
    print(f"{len(jobs)} subjects to process", flush=True)
    n_gpus = _gpu_count()
    threads = max(1, (os.cpu_count() or 1) // workers)
    stats_path = cache_dir / "stats.jsonl"
    ctx = multiprocessing.get_context("spawn")  # never fork after CUDA init
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        futures = [
            pool.submit(
                build_subject,
                root,
                split,
                sub,
                cache_dir / split,
                cfg,
                f"cuda:{i % n_gpus}" if n_gpus else None,
                threads,
            )  # fmt: skip
            for i, (split, sub) in enumerate(jobs)
        ]
        for (split, _), fut in zip(jobs, futures, strict=True):
            stats = fut.result()
            stats["split"] = split
            with stats_path.open("a") as f:
                f.write(json.dumps(stats) + "\n")
            print(
                f"{split}/{stats['subject']}: {stats['n_streamlines']} streamlines "
                f"({stats['n_other']} other) in {stats['seconds']} s",
                flush=True,
            )


def _gpu_count() -> int:
    try:
        import torch

        return torch.cuda.device_count()
    except ImportError:
        return 0


def load_split(cache_dir: Path, split: str) -> dict[str, np.ndarray]:
    """Concatenate a split's subjects: points, labels, subject index, centers."""
    files = sorted((Path(cache_dir) / split).glob("sub-*.npz"))
    if not files:
        raise FileNotFoundError(f"no cached subjects in {Path(cache_dir) / split}")
    pts, labels, subj, centers, names = [], [], [], [], []
    for i, f in enumerate(files):
        with np.load(f) as z:
            pts.append(z["points"])
            labels.append(z["labels"])
            centers.append(z["center"])
        subj.append(np.full(len(labels[-1]), i, dtype=np.int32))
        names.append(f.stem)
    return {
        "points": np.concatenate(pts),
        "labels": np.concatenate(labels).astype(np.int64),
        "subject": np.concatenate(subj),
        "centers": np.stack(centers),
        "subjects": np.array(names),
    }

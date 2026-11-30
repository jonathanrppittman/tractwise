"""RecoBundles baseline with DIPY's HCP842 atlas (80 bundles, MNI space).

The atlas and TractoInferno label sets differ, so both methods are scored in a
shared "common" label space (see ``COMMON``):

* CC_Fr_2, CC_Pr_Po and CC_Pa all fall within the atlas's CCMid and are merged
  into one ``CC_Mid`` class.
* FAT has no atlas counterpart: FAT ground-truth streamlines are excluded from
  the head-to-head and a FAT prediction counts as "other".
* Approximate name matches: PYT -> CST, POPT -> PPT, OR_ML -> OR, CG -> C.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tractwise.data.bundles import BUNDLES, OTHER

# TractoInferno bundle -> HCP842 atlas bundle (None = no counterpart).
TI_TO_ATLAS = {
    "AF_L": "AF_L", "AF_R": "AF_R",
    "CC_Fr_1": "CC_ForcepsMinor", "CC_Fr_2": "CCMid", "CC_Pr_Po": "CCMid",
    "CC_Pa": "CCMid", "CC_Oc": "CC_ForcepsMajor",
    "CG_L": "C_L", "CG_R": "C_R",
    "FAT_L": None, "FAT_R": None,
    "FPT_L": "FPT_L", "FPT_R": "FPT_R",
    "IFOF_L": "IFOF_L", "IFOF_R": "IFOF_R",
    "ILF_L": "ILF_L", "ILF_R": "ILF_R",
    "MCP": "MCP", "MdLF_L": "MdLF_L", "MdLF_R": "MdLF_R",
    "OR_ML_L": "OR_L", "OR_ML_R": "OR_R",
    "POPT_L": "PPT_L", "POPT_R": "PPT_R",
    "PYT_L": "CST_L", "PYT_R": "CST_R",
    "SLF_L": "SLF_L", "SLF_R": "SLF_R",
    "UF_L": "UF_L", "UF_R": "UF_R",
}  # fmt: skip
ATLAS_BUNDLES = sorted({a for a in TI_TO_ATLAS.values() if a})
COMMON = (*ATLAS_BUNDLES, "other")
COMMON_OTHER = len(COMMON) - 1
EXCLUDED = -1  # ground truth outside the common space (FAT)


def ti_to_common(labels: np.ndarray, *, ground_truth: bool) -> np.ndarray:
    """Map TractoInferno label indices (incl. OTHER) into the common space."""
    table = np.empty(len(BUNDLES) + 1, dtype=np.int64)
    for i, name in enumerate(BUNDLES):
        atlas = TI_TO_ATLAS[name]
        if atlas is None:
            table[i] = EXCLUDED if ground_truth else COMMON_OTHER
        else:
            table[i] = COMMON.index(atlas)
    table[OTHER] = COMMON_OTHER
    return table[np.asarray(labels)]


def _load_trk(path):
    from dipy.io.streamline import load_trk

    sft = load_trk(str(path), "same", bbox_valid_check=False)
    sft.to_rasmm()
    return sft.streamlines


def recobundles_subject(
    npz_path: Path, out_dir: Path, *, seed: int = 0, threads: int = 4
) -> dict:
    """Label one cached subject's streamlines with RecoBundles (common space)."""
    from dipy.align.streamlinear import whole_brain_slr
    from dipy.data.fetcher import get_bundle_atlas_hcp842
    from dipy.segment.bundles import RecoBundles
    from dipy.tracking.streamline import Streamlines, set_number_of_points

    from tractwise.data.streamlines import mdf_min

    t0 = time.perf_counter()
    with np.load(npz_path) as z:
        native = z["points"].astype(np.float32) + z["center"]
    atlas_file, bundles_glob = get_bundle_atlas_hcp842()
    bundle_dir = Path(bundles_glob).parent
    atlas = _load_trk(atlas_file)
    rng = np.random.default_rng(seed)

    moved, _, _, _ = whole_brain_slr(
        atlas, Streamlines(native), x0="affine", verbose=False, progressive=True,
        rng=rng, num_threads=threads,
    )  # fmt: skip
    # DIPY's default ignores streamlines < 50 mm, which would unfairly drop
    # short bundles (UF, CG); TractoInferno-length streamlines start at ~20 mm.
    rb = RecoBundles(moved, greater_than=20, verbose=False, rng=rng)

    # A streamline may be claimed by several bundles: keep the bundle whose
    # (resampled) model streamlines are closest by MDF.
    best_dist = np.full(len(native), np.inf, dtype=np.float32)
    pred = np.full(len(native), COMMON_OTHER, dtype=np.int64)
    moved_32 = np.asarray(set_number_of_points(moved, nb_points=32), np.float32)
    for name in ATLAS_BUNDLES:
        model = _load_trk(bundle_dir / f"{name}.trk")
        _, idx = rb.recognize(
            model_bundle=model, model_clust_thr=0.1, reduction_thr=15,
            pruning_thr=7, reduction_distance="mdf", pruning_distance="mdf",
            slr=True, num_threads=threads,
        )  # fmt: skip
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            continue
        take = rng.choice(len(model), min(2000, len(model)), replace=False)
        ref = np.asarray(
            set_number_of_points([model[i] for i in take], nb_points=32), np.float32
        )
        dist, _ = mdf_min(moved_32[idx], ref, device="cpu")
        better = dist < best_dist[idx]
        best_dist[idx[better]] = dist[better]
        pred[idx[better]] = COMMON.index(name)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / npz_path.name, pred_common=pred, mdf=best_dist)
    return {
        "subject": npz_path.stem,
        "claimed": int((pred != COMMON_OTHER).sum()),
        "n": len(pred),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def run_recobundles(
    cache_dir: Path, out_dir: Path, *, split: str = "testset", workers: int = 4
) -> None:
    files = [
        f
        for f in sorted((Path(cache_dir) / split).glob("sub-*.npz"))
        if not (Path(out_dir) / f.name).exists()
    ]
    print(f"{len(files)} subjects to label with RecoBundles", flush=True)
    threads = max(1, 20 // workers)
    with ProcessPoolExecutor(workers) as pool:
        futures = [
            pool.submit(recobundles_subject, f, Path(out_dir), threads=threads)
            for f in files
        ]
        for fut in futures:
            r = fut.result()
            print(
                f"{r['subject']}: {r['claimed']}/{r['n']} claimed in {r['seconds']} s",
                flush=True,
            )

"""Generate "other/implausible" streamlines for a TractoInferno subject.

TractoInferno ships curated bundles but no whole-brain tractogram, so we track
our own from the provided fODF peaks and keep only the streamlines that are far
(MDF distance) from every curated bundle streamline. Tracked streamlines that
lie close to a bundle are discarded rather than guessed at, since we can't tell
whether the curation pipeline would have accepted them.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.data import default_sphere
from dipy.direction.peaks import PeaksAndMetrics
from dipy.tracking.stopping_criterion import BinaryStoppingCriterion
from dipy.tracking.streamline import length
from dipy.tracking.tracker import eudx_tracking
from dipy.tracking.utils import random_seeds_from_mask

from tractwise.data.streamlines import mdf_min, resample


def peaks_to_pam(peaks: np.ndarray, sphere=default_sphere) -> PeaksAndMetrics:
    """Wrap a (X, Y, Z, 3 * P) peak-vector volume as a DIPY PeaksAndMetrics."""
    vecs = peaks.reshape(*peaks.shape[:3], -1, 3).astype(np.float64)
    values = np.linalg.norm(vecs, axis=-1)
    # Nearest sphere vertex per peak; |dot| because peaks are sign-ambiguous.
    # Only nonzero peaks, in chunks: the full product would need tens of GB.
    indices = np.full(values.shape, -1, dtype=np.int32)
    nonzero = np.flatnonzero(values > 0)
    flat_vecs = vecs.reshape(-1, 3)
    vertices = sphere.vertices.astype(np.float32).T
    for start in range(0, len(nonzero), 200_000):
        idx = nonzero[start : start + 200_000]
        dots = np.abs(flat_vecs[idx].astype(np.float32) @ vertices)
        indices.reshape(-1)[idx] = dots.argmax(-1)
    pam = PeaksAndMetrics()
    pam.peak_values = values
    pam.peak_indices = indices
    pam.peak_dirs = vecs / np.maximum(values[..., None], 1e-12)
    pam.odf_vertices = sphere.vertices
    pam.sphere = sphere
    return pam


def track_whole_brain(
    sub_dir: Path,
    *,
    n_seeds: int = 100_000,
    min_length: float = 20.0,
    max_length: float = 250.0,
    seed: int = 0,
    threads: int = 0,
) -> list[np.ndarray]:
    """Deterministic (EuDX) whole-brain tracking from the subject's peaks."""
    sub = sub_dir.name
    peaks_img = nib.load(sub_dir / "fodf" / f"{sub}__peaks.nii.gz")
    wm = nib.load(sub_dir / "mask" / f"{sub}__mask_wm.nii.gz").get_fdata() > 0
    affine = peaks_img.affine
    pam = peaks_to_pam(np.asarray(peaks_img.dataobj))
    seeds = random_seeds_from_mask(
        wm, affine, seeds_count=n_seeds, seed_count_per_voxel=False,
        random_seed=seed,
    )  # fmt: skip
    streamlines = list(
        eudx_tracking(
            seeds,
            BinaryStoppingCriterion(wm),
            affine,
            pam=pam,
            step_size=0.5,
            max_angle=45,
            random_seed=seed,
            nbr_threads=threads,
        )
    )
    lengths = length(streamlines) if streamlines else np.zeros(0)
    keep = (lengths >= min_length) & (lengths <= max_length)
    return [s for s, k in zip(streamlines, keep, strict=True) if k]


def select_other(
    tracked: list[np.ndarray],
    bundles: dict[str, list[np.ndarray]],
    *,
    min_distance: float = 8.0,
    n_points: int = 20,
    ref_per_bundle: int = 3000,
    seed: int = 0,
    device: str | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Keep tracked streamlines farther than ``min_distance`` mm (MDF) from all
    curated bundle streamlines. Returns the kept streamlines and their distances.
    """
    rng = np.random.default_rng(seed)
    refs = []
    for sls in bundles.values():
        take = rng.choice(len(sls), min(ref_per_bundle, len(sls)), replace=False)
        refs.append(resample([sls[i] for i in take], n_points))
    reference = np.concatenate(refs) if refs else resample([], n_points)
    query = resample(tracked, n_points)
    dist, _ = mdf_min(query, reference, device=device, chunk=256)
    keep = dist > min_distance
    return [s for s, k in zip(tracked, keep, strict=True) if k], dist[keep]

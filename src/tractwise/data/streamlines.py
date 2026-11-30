"""Streamline resampling and distance utilities."""

import numpy as np
import torch
from dipy.tracking.streamline import set_number_of_points


def resample(streamlines, n_points: int) -> np.ndarray:
    """Resample streamlines to ``n_points`` equidistant points: (S, n_points, 3)."""
    if len(streamlines) == 0:
        return np.zeros((0, n_points, 3), dtype=np.float32)
    out = set_number_of_points(
        [np.asarray(s, dtype=np.float32) for s in streamlines], nb_points=n_points
    )
    return np.asarray(out, dtype=np.float32)


def mdf_min(
    a: np.ndarray,
    b: np.ndarray,
    *,
    device: str | None = None,
    chunk: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum direct-flip (MDF) distance from each streamline in ``a`` to ``b``.

    Both inputs are equal-length resampled streamlines, shapes (A, N, 3) and
    (B, N, 3). MDF is the mean point-wise Euclidean distance, taking the smaller
    of the direct and flipped orderings, so it ignores streamline direction.
    Returns ``(distance, index into b)`` per row of ``a``.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if len(b) == 0:
        return np.full(len(a), np.inf, np.float32), np.full(len(a), -1, np.int64)
    tb = torch.as_tensor(b, dtype=torch.float32, device=device)
    tb_flip = tb.flip(1)
    dists, idxs = [], []
    for start in range(0, len(a), chunk):
        ta = torch.as_tensor(a[start : start + chunk], dtype=torch.float32)
        ta = ta.to(device)
        # (a, b, N) point distances -> mean over points, for both orientations.
        direct = torch.cdist(ta.transpose(0, 1), tb.transpose(0, 1)).mean(0)
        flipped = torch.cdist(ta.transpose(0, 1), tb_flip.transpose(0, 1)).mean(0)
        d, i = torch.minimum(direct, flipped).min(dim=1)
        dists.append(d.cpu())
        idxs.append(i.cpu())
    return torch.cat(dists).numpy(), torch.cat(idxs).numpy()

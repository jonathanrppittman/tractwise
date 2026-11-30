"""Run an ensemble over cached subjects and save per-streamline predictions.

Output: ``<out>/<subject>.npz`` with keys

* ``points`` (S, N, 3) float16 centered mm, ``center`` (3,), ``labels`` (S,)
* ``member_probs`` (M, S, C) float16, ``probs_mean`` (S, C) float16
* ``pred``, ``confidence``, ``entropy``, ``expected_entropy``, ``mutual_info``,
  ``disagreement``, ``member_pred`` (see :mod:`tractwise.uncertainty`)

so any renderer or analysis can consume predictions without touching models.
"""

from pathlib import Path

import numpy as np
import torch

from tractwise.train import load_model, predict_logits
from tractwise.uncertainty import ensemble_uncertainty


def find_members(runs_dir: Path) -> list[Path]:
    """Every ``best.pt`` checkpoint under ``runs_dir`` (one per member)."""
    members = sorted(Path(runs_dir).glob("*/best.pt"))
    if not members:
        raise FileNotFoundError(f"no */best.pt checkpoints under {runs_dir}")
    return members


def predict_split(
    cache_dir: Path, split: str, runs_dir: Path, out_dir: Path, device: str = "cuda"
) -> None:
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    models = [load_model(p, device) for p in find_members(runs_dir)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted((Path(cache_dir) / split).glob("sub-*.npz")):
        with np.load(f) as z:
            points, labels, center = z["points"], z["labels"], z["center"]
        member_probs = np.stack(
            [predict_logits(m, points, device).softmax(1).cpu().numpy() for m in models]
        )
        unc = ensemble_uncertainty(member_probs)
        np.savez(
            out_dir / f.name,
            points=points,
            center=center,
            labels=labels.astype(np.int64),
            member_probs=member_probs.astype(np.float16),
            **{
                k: v.astype(np.float16) if v.dtype.kind == "f" else v.astype(np.int8)
                for k, v in unc.items()
            },
        )
        acc = (unc["pred"] == labels).mean()
        print(f"{f.stem}: {len(labels)} streamlines, accuracy {acc:.3f}", flush=True)

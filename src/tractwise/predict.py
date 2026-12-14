"""Run an ensemble over cached subjects and save per-streamline predictions.

Output: ``<out>/<subject>.npz`` with keys

* ``points`` (S, N, 3) float16 centered mm, ``center`` (3,), ``labels`` (S,)
* ``member_probs`` (M, S, C) float16, ``probs_mean`` (S, C) float16
* ``pred``, ``confidence``, ``entropy``, ``expected_entropy``, ``mutual_info``,
  ``disagreement``, ``member_pred`` (see :mod:`tractwise.uncertainty`)

so any renderer or analysis can consume predictions without touching models.
"""

import json
from pathlib import Path

import numpy as np
import torch

from tractwise.train import load_state, model_from_state, predict_logits
from tractwise.uncertainty import ensemble_uncertainty


def find_members(runs_dir: Path) -> list[Path]:
    """Every ``best.pt`` checkpoint under ``runs_dir`` (one per member)."""
    members = sorted(Path(runs_dir).glob("*/best.pt"))
    if not members:
        raise FileNotFoundError(f"no */best.pt checkpoints under {runs_dir}")
    return members


def check_members(states: list[dict], cache_dir: Path) -> None:
    """Members must share a training config apart from the seed, and must have
    been trained on streamlines with as many points as ``cache_dir`` holds.
    """
    configs = [{k: v for k, v in s["config"].items() if k != "seed"} for s in states]
    for cfg in configs[1:]:
        diff = sorted(k for k in configs[0].keys() | cfg.keys()
                      if configs[0].get(k) != cfg.get(k))  # fmt: skip
        if diff:
            raise ValueError(f"ensemble members differ in config keys {diff}")
    cache_file = Path(cache_dir) / "config.json"
    if not cache_file.exists():
        return
    n_points = json.loads(cache_file.read_text())["n_points"]
    for s in states:
        trained = (s.get("cache_config") or {}).get("n_points")
        if trained is not None and trained != n_points:
            raise ValueError(
                f"member trained on {trained}-point streamlines, but {cache_dir} "
                f"has {n_points}"
            )


def predict_split(
    cache_dir: Path, split: str, runs_dir: Path, out_dir: Path, device: str = "cuda"
) -> None:
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    states = [load_state(p, device) for p in find_members(runs_dir)]
    check_members(states, cache_dir)
    models = [model_from_state(s, device) for s in states]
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

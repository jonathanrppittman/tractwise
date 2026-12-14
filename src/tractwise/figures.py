"""Static result figures: calibration, uncertainty-vs-error, uncertainty maps."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

from tractwise.evaluate import load_predictions  # noqa: E402
from tractwise.metrics import reliability_curve  # noqa: E402

LABELS = {
    "entropy": "Predictive entropy",
    "mutual_info": "Mutual information",
    "disagreement": "Member disagreement",
    "max_prob": "1 − max probability",
}
COLORS = {"entropy": "C0", "mutual_info": "C1", "disagreement": "C2", "max_prob": "C3"}


def upsample(points: np.ndarray, factor: int = 4) -> np.ndarray:
    """Linearly interpolate (S, N, 3) streamlines to (S, (N-1)*factor+1, 3)."""
    s, n, _ = points.shape
    t_old = np.linspace(0, 1, n)
    t_new = np.linspace(0, 1, (n - 1) * factor + 1)
    idx = np.clip(np.searchsorted(t_old, t_new, side="right") - 1, 0, n - 2)
    w = ((t_new - t_old[idx]) / (t_old[idx + 1] - t_old[idx]))[None, :, None]
    return points[:, idx] * (1 - w) + points[:, idx + 1] * w


def voxel_uncertainty(points_native, values, affine, shape, factor: int = 4):
    """Mean of per-streamline ``values`` over the streamlines crossing each voxel.

    Returns (mean map, streamline count map). A streamline is counted once per
    voxel it visits.
    """
    pts = upsample(points_native.astype(np.float32), factor)
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(affine), pts)).astype(int)
    ijk = np.clip(ijk, 0, np.array(shape) - 1)
    flat = np.ravel_multi_index(ijk.reshape(-1, 3).T, shape)
    sl = np.repeat(np.arange(len(pts)), pts.shape[1])
    pairs = np.unique(np.stack([flat, sl]), axis=1)  # one visit per (voxel, sl)
    total = np.bincount(pairs[0], weights=values[pairs[1]], minlength=np.prod(shape))
    count = np.bincount(pairs[0], minlength=np.prod(shape))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    return mean.reshape(shape), count.reshape(shape)


def n_fiber_populations(peaks: np.ndarray, rel_thr: float = 0.25) -> np.ndarray:
    """Number of fODF peaks above ``rel_thr`` x the voxel's largest peak."""
    vals = np.linalg.norm(peaks.reshape(*peaks.shape[:3], -1, 3), axis=-1)
    vmax = vals.max(-1, keepdims=True)
    return ((vals > rel_thr * vmax) & (vmax > 0)).sum(-1)


def fig_reliability(preds, out: Path) -> None:
    y = np.concatenate([p["labels"] for p in preds.values()])
    pred = np.concatenate([p["pred"] for p in preds.values()])
    conf = np.concatenate([p["confidence"] for p in preds.values()]).astype(float)
    centers, acc, mean_conf, count = reliability_curve(conf, pred == y)
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    ax.plot([0, 1], [0, 1], "--", color="0.5", lw=0.8, label="Perfect")
    ax.bar(centers, acc, width=1 / 15, edgecolor="k", lw=0.4, alpha=0.8,
           label="Ensemble")  # fmt: skip
    ax.set_xlabel("Confidence", fontsize=8)
    ax.set_ylabel("Accuracy", fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.tick_params(labelsize=7)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_uncertainty_vs_error(metrics: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, u in metrics["uncertainty"].items():
        frac, acc = zip(*u["rejection_curve"], strict=True)
        axes[0].plot(np.array(frac) * 100, acc, marker="o", ms=3, color=COLORS[key],
                     label=f"{LABELS[key]} (AUROC {u['error_auroc']:.2f})")  # fmt: skip
        if key != "disagreement":  # 6 distinct values: deciles are mostly ties
            axes[1].plot(range(1, 11), np.array(u["error_rate_by_decile"]) * 100,
                         marker="o", ms=3, color=COLORS[key],
                         label=LABELS[key])  # fmt: skip
    axes[0].set(
        xlabel="Most-uncertain streamlines removed (%)",
        ylabel="Accuracy on the rest",
    )
    axes[1].set(
        xlabel="Uncertainty decile (1 = most certain)",
        ylabel="Error rate (%)",
    )
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def subject_maps(p, sub_dir: Path, key: str = "entropy", min_count: int = 5):
    sub = sub_dir.name
    fa_img = nib.load(sub_dir / "dti" / f"{sub}__fa.nii.gz")
    pts = p["points"].astype(np.float32) + p["center"]
    mean, count = voxel_uncertainty(
        pts, p[key].astype(float), fa_img.affine, fa_img.shape
    )
    mean[count < min_count] = np.nan
    return fa_img.get_fdata(), mean, count


def fig_uncertainty_map(p, sub_dir: Path, out: Path, key: str = "entropy") -> None:
    fa, mean, _ = subject_maps(p, sub_dir, key)
    finite = mean[np.isfinite(mean)]
    vmax = np.quantile(finite, 0.98) if finite.size else 1
    centre = np.array(fa.shape) // 2
    slicers = {
        "Axial": lambda v: v[:, :, centre[2] + 8].T,
        "Coronal": lambda v: v[:, centre[1], :].T,
        "Sagittal": lambda v: v[centre[0] + 12, :, :].T,
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor="black")
    for ax, (title, sl) in zip(axes, slicers.items(), strict=True):
        ax.imshow(sl(fa), cmap="gray", origin="lower", vmin=0, vmax=0.8)
        im = ax.imshow(sl(mean), cmap="inferno", origin="lower", vmin=0,
                       vmax=vmax, alpha=0.85)  # fmt: skip
        ax.set_title(title, color="white")
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label(f"Mean {LABELS[key].lower()} of streamlines", color="white")
    cb.ax.tick_params(colors="white")
    fig.savefig(out, dpi=200, facecolor="black", bbox_inches="tight")
    plt.close(fig)


def crossing_fiber_analysis(preds, data_root: Path, split: str,
                            key: str = "entropy") -> dict:  # fmt: skip
    """Voxel mean uncertainty grouped by the number of fiber populations."""
    groups: dict[int, list] = {1: [], 2: [], 3: []}
    for sub, p in preds.items():
        sub_dir = data_root / split / sub
        _, mean, _ = subject_maps(p, sub_dir, key)
        peaks = np.asarray(nib.load(sub_dir / "fodf" / f"{sub}__peaks.nii.gz").dataobj)
        npop = np.minimum(n_fiber_populations(peaks), 3)
        ok = np.isfinite(mean) & (npop > 0)
        for k in groups:
            groups[k].append(mean[ok & (npop == k)])
    return {k: np.concatenate(v) for k, v in groups.items()}


def fig_crossing(groups: dict, out: Path, key: str = "entropy") -> dict:
    fig, ax = plt.subplots(figsize=(5, 4))
    data = [groups[k] for k in (1, 2, 3)]
    ax.boxplot(data, showfliers=False, widths=0.5)
    ax.set_xticks([1, 2, 3], ["1", "2", "3+"])
    ax.set(xlabel="Fiber populations in voxel (fODF peaks)",
           ylabel=f"Voxel mean {LABELS[key].lower()}",
           title="Uncertainty vs. number of fiber populations")  # fmt: skip
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return {
        str(k): {"n_voxels": int(len(v)), "median": float(np.median(v)),
                 "mean": float(np.mean(v))}
        for k, v in groups.items()
    }  # fmt: skip


def make_figures(
    pred_dir: Path,
    results_dir: Path,
    *,
    data_root: Path,
    split: str = "testset",
    map_subject: str | None = None,
) -> None:
    preds = load_predictions(pred_dir)
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((results_dir / "metrics.json").read_text())

    fig_reliability(preds, fig_dir / "reliability.png")
    fig_uncertainty_vs_error(metrics, fig_dir / "uncertainty_vs_error.png")
    sub = map_subject or next(iter(preds))
    fig_uncertainty_map(preds[sub], data_root / split / sub,
                        fig_dir / f"uncertainty_map_{sub}.png")  # fmt: skip
    groups = crossing_fiber_analysis(preds, data_root, split)
    summary = fig_crossing(groups, fig_dir / "uncertainty_vs_crossing.png")
    (results_dir / "crossing_fibers.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

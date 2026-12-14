"""Evaluate ensemble predictions (and RecoBundles) on the test split.

Writes ``<out>/metrics.json`` and markdown tables to ``<out>/tables.md``.
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.tracking.utils import density_map

from tractwise.baseline import COMMON, EXCLUDED, ti_to_common
from tractwise.data.bundles import CLASS_NAMES, NUM_CLASSES
from tractwise.metrics import (
    dice,
    expected_calibration_error,
    macro_f1,
    per_class_prf,
)

# "max_prob" is 1 - the ensemble's top-class probability (the softmax baseline).
UNCERTAINTY_KEYS = ("entropy", "mutual_info", "disagreement", "max_prob")


def uncertainty_score(p: dict, key: str) -> np.ndarray:
    """Per-streamline uncertainty from a prediction file (higher = less sure)."""
    if key == "max_prob":
        return 1.0 - np.asarray(p["confidence"], float)
    return np.asarray(p[key], float)


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve of ``score`` for detecting ``positive`` (ties ok)."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    # Average ranks over ties.
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


REJECT_FRACTIONS = tuple(np.round(np.linspace(0, 0.5, 11), 2))


def rejection_curve(uncertainty, correct, fractions=REJECT_FRACTIONS):
    """Accuracy on the retained streamlines after dropping the most uncertain."""
    order = np.argsort(-np.asarray(uncertainty))  # most uncertain first
    correct = np.asarray(correct, float)[order]
    n = len(correct)
    return [(float(f), float(correct[int(round(f * n)) :].mean())) for f in fractions]


def load_predictions(pred_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for f in sorted(Path(pred_dir).glob("sub-*.npz")):
        with np.load(f) as z:
            out[f.stem] = {k: z[k] for k in z.files}
    return out


def _voxel_dice(points, labels_a, labels_b, classes, affine, shape) -> dict:
    """Per-class Dice of binary density masks built from two labelings."""
    scores = {}
    for c in classes:
        a, b = points[labels_a == c], points[labels_b == c]
        if len(a) == 0 and len(b) == 0:
            continue
        mask_a = density_map(list(a), affine, shape) > 0 if len(a) else np.zeros(shape)
        mask_b = density_map(list(b), affine, shape) > 0 if len(b) else np.zeros(shape)
        scores[c] = dice(mask_a, mask_b)
    return scores


def evaluate(
    pred_dir: Path,
    out_dir: Path,
    *,
    rb_dir: Path | None = None,
    data_root: Path = Path("data/tractoinferno"),
    split: str = "testset",
) -> dict:
    preds = load_predictions(pred_dir)
    if not preds:
        raise FileNotFoundError(f"no predictions in {pred_dir}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y = np.concatenate([p["labels"] for p in preds.values()]).astype(np.int64)
    pred = np.concatenate([p["pred"] for p in preds.values()]).astype(np.int64)
    conf = np.concatenate([p["confidence"] for p in preds.values()]).astype(float)
    correct = pred == y

    prf = per_class_prf(y, pred, NUM_CLASSES)
    results: dict = {
        "n_subjects": len(preds),
        "n_streamlines": int(len(y)),
        "n_members": int(next(iter(preds.values()))["member_probs"].shape[0]),
        "ensemble": {
            "accuracy": float(correct.mean()),
            "macro_f1": macro_f1(y, pred, NUM_CLASSES),
            "ece": expected_calibration_error(conf, correct),
            "per_class": {
                name: {k: float(prf[k][i]) for k in ("precision", "recall", "f1")}
                | {"support": int(prf["support"][i])}
                for i, name in enumerate(CLASS_NAMES)
                if prf["support"][i] > 0
            },
        },
        "uncertainty": {},
    }

    # Member-level scores: how much does ensembling help over one model?
    member_acc = []
    for m in range(results["n_members"]):
        mp = np.concatenate([p["member_pred"][m] for p in preds.values()])
        member_acc.append(
            {
                "accuracy": float((mp == y).mean()),
                "macro_f1": macro_f1(y, mp, NUM_CLASSES),
            }
        )
    results["members"] = member_acc

    for key in UNCERTAINTY_KEYS:
        u = np.concatenate([uncertainty_score(p, key) for p in preds.values()])
        # Rank-based deciles: equal-sized bins even when uncertainty has ties.
        rank = np.argsort(np.argsort(u, kind="stable"), kind="stable")
        bins = rank * 10 // len(u)
        results["uncertainty"][key] = {
            "error_auroc": auroc(u, ~correct),
            "rejection_curve": rejection_curve(u, correct),
            "error_rate_by_decile": [
                float((~correct[bins == b]).mean()) for b in range(10)
            ],
        }

    if rb_dir is not None:
        results["comparison"] = _compare(preds, Path(rb_dir), data_root, split)

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (out_dir / "tables.md").write_text(_tables(results))
    return results


def _compare(preds, rb_dir: Path, data_root: Path, split: str) -> dict:
    """Ensemble vs RecoBundles in the common label space, on the same streamlines."""
    ys, ours, rbs = [], [], []
    dice_ours: dict[int, list] = {}
    dice_rb: dict[int, list] = {}
    for sub, p in preds.items():
        rb_file = rb_dir / f"{sub}.npz"
        if not rb_file.exists():
            continue
        gt = ti_to_common(p["labels"], ground_truth=True)
        o = ti_to_common(p["pred"], ground_truth=False)
        r = np.load(rb_file)["pred_common"]
        keep = gt != EXCLUDED
        ys.append(gt[keep])
        ours.append(o[keep])
        rbs.append(r[keep])

        fa = nib.load(data_root / split / sub / "dti" / f"{sub}__fa.nii.gz")
        pts = (p["points"].astype(np.float32) + p["center"])[keep]
        classes = range(len(COMMON) - 1)  # bundles only, not "other"
        for c, d in _voxel_dice(pts, gt[keep], o[keep], classes, fa.affine,
                                fa.shape).items():  # fmt: skip
            dice_ours.setdefault(c, []).append(d)
        for c, d in _voxel_dice(pts, gt[keep], r[keep], classes, fa.affine,
                                fa.shape).items():  # fmt: skip
            dice_rb.setdefault(c, []).append(d)

    if not ys:
        return {}
    y, o, r = np.concatenate(ys), np.concatenate(ours), np.concatenate(rbs)
    n = len(COMMON)
    prf_o, prf_r = per_class_prf(y, o, n), per_class_prf(y, r, n)
    per_bundle = {}
    for i, name in enumerate(COMMON):
        if prf_o["support"][i] == 0:
            continue
        per_bundle[name] = {
            "support": int(prf_o["support"][i]),
            "f1_ours": float(np.nan_to_num(prf_o["f1"][i])),
            "f1_recobundles": float(np.nan_to_num(prf_r["f1"][i])),
            "dice_ours": float(np.nanmean(dice_ours[i])) if i in dice_ours else None,
            "dice_recobundles": (
                float(np.nanmean(dice_rb[i])) if i in dice_rb else None
            ),
        }
    return {
        "n_subjects": len(ys),
        "n_streamlines": int(len(y)),
        "ours": {"accuracy": float((o == y).mean()), "macro_f1": macro_f1(y, o, n)},
        "recobundles": {
            "accuracy": float((r == y).mean()),
            "macro_f1": macro_f1(y, r, n),
        },
        "per_bundle": per_bundle,
    }


def _fmt(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def _tables(res: dict) -> str:
    ens = res["ensemble"]
    lines = [
        f"## Ensemble ({res['n_members']} members), {res['n_subjects']} test "
        f"subjects, {res['n_streamlines']:,} streamlines",
        "",
        f"Accuracy {ens['accuracy']:.3f} · macro-F1 {ens['macro_f1']:.3f} · "
        f"ECE {ens['ece']:.3f}",
        "",
        "Single members (accuracy / macro-F1): "
        + ", ".join(
            f"{m['accuracy']:.3f} / {m['macro_f1']:.3f}" for m in res["members"]
        ),
        "",
        "| Uncertainty | Error AUROC "
        "| Accuracy after dropping 10% / 20% most uncertain |",
        "|---|---|---|",
    ]
    for key, u in res["uncertainty"].items():
        curve = dict(u["rejection_curve"])
        lines.append(
            f"| {key} | {u['error_auroc']:.3f} | "
            f"{curve[0.0]:.3f} → {curve[0.1]:.3f} / {curve[0.2]:.3f} |"
        )
    lines += [
        "",
        "| Bundle | Support | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for name, m in ens["per_class"].items():
        lines.append(
            f"| {name} | {m['support']:,} | {m['precision']:.3f} | "
            f"{m['recall']:.3f} | {m['f1']:.3f} |"
        )
    cmp_ = res.get("comparison")
    if cmp_:
        lines += [
            "",
            f"## vs RecoBundles (common label space), {cmp_['n_subjects']} subjects, "
            f"{cmp_['n_streamlines']:,} streamlines",
            "",
            f"Ours: accuracy {cmp_['ours']['accuracy']:.3f}, macro-F1 "
            f"{cmp_['ours']['macro_f1']:.3f} · RecoBundles: accuracy "
            f"{cmp_['recobundles']['accuracy']:.3f}, macro-F1 "
            f"{cmp_['recobundles']['macro_f1']:.3f}",
            "",
            "| Bundle | Support | F1 ours | F1 RecoBundles "
            "| Dice ours | Dice RecoBundles |",
            "|---|---|---|---|---|---|",
        ]
        for name, m in cmp_["per_bundle"].items():
            lines.append(
                f"| {name} | {m['support']:,} | {m['f1_ours']:.3f} | "
                f"{m['f1_recobundles']:.3f} | {_fmt(m['dice_ours'])} | "
                f"{_fmt(m['dice_recobundles'])} |"
            )
    return "\n".join(lines) + "\n"

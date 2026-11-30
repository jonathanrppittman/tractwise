"""Classification and calibration metrics (pure NumPy)."""

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    idx = np.asarray(y_true) * num_classes + np.asarray(y_pred)
    counts = np.bincount(idx, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def per_class_prf(y_true, y_pred, num_classes: int) -> dict[str, np.ndarray]:
    """Per-class precision, recall, F1 and support (NaN where undefined)."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(float)
    pred_pos, support = cm.sum(0), cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = tp / pred_pos
        recall = tp / support
        f1 = 2 * tp / (pred_pos + support)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def macro_f1(y_true, y_pred, num_classes: int) -> float:
    """Mean F1 over classes present in ``y_true``."""
    prf = per_class_prf(y_true, y_pred, num_classes)
    present = prf["support"] > 0
    return float(np.nanmean(np.nan_to_num(prf["f1"][present])))


def expected_calibration_error(confidence, correct, n_bins: int = 15) -> float:
    """ECE with equal-width confidence bins."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=float)
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - confidence[m].mean())
    return float(ece)


def reliability_curve(confidence, correct, n_bins: int = 15):
    """(bin centers, accuracy, mean confidence, count) per non-empty bin."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=float)
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append(((b + 0.5) / n_bins, correct[m].mean(), confidence[m].mean(),
                         m.sum()))  # fmt: skip
    return tuple(np.array(col) for col in zip(*rows, strict=True))


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Dice overlap of two boolean volumes (NaN if both empty)."""
    a, b = mask_a.astype(bool), mask_b.astype(bool)
    denom = a.sum() + b.sum()
    return float(2 * (a & b).sum() / denom) if denom else float("nan")

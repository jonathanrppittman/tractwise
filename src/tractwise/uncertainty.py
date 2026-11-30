"""Per-streamline uncertainty from deep-ensemble member probabilities.

Given member probabilities ``p`` of shape (M, S, C):

* predictive entropy  H[mean_m p_m]                    (total uncertainty)
* expected entropy    mean_m H[p_m]                    (aleatoric part)
* mutual information  H[mean p] - mean_m H[p_m] >= 0   (epistemic part: members
  disagree in their beliefs)
* disagreement        fraction of members whose argmax differs from the
  ensemble's argmax
"""

import numpy as np


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


def ensemble_uncertainty(member_probs: np.ndarray) -> dict[str, np.ndarray]:
    member_probs = np.asarray(member_probs, dtype=np.float64)
    mean = member_probs.mean(axis=0)
    pred = mean.argmax(-1)
    total = entropy(mean)
    expected = entropy(member_probs).mean(axis=0)
    member_pred = member_probs.argmax(-1)
    return {
        "probs_mean": mean,
        "pred": pred,
        "confidence": mean.max(-1),
        "entropy": total,
        "expected_entropy": expected,
        "mutual_info": np.maximum(total - expected, 0.0),
        "disagreement": (member_pred != pred[None]).mean(axis=0),
        "member_pred": member_pred,
    }

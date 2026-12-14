"""Statistics quoted in the paper that `tractwise evaluate` does not write.

Reads the per-subject prediction files and writes outputs/results/paper_stats.json:
error pairs, entropy by bundle and decile, single-member uncertainty baselines,
per-subject variability with paired tests, per-member calibration, per-subject
crossing-fiber means, and how typical the map subject is.

    uv run python scripts/paper_stats.py --subject sub-1281
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import wilcoxon

from tractwise.data.bundles import CLASS_NAMES, NUM_CLASSES
from tractwise.evaluate import (
    auroc,
    load_predictions,
    rejection_curve,
    uncertainty_score,
)
from tractwise.figures import n_fiber_populations, subject_maps
from tractwise.metrics import expected_calibration_error, macro_f1

SCORES = ("entropy", "mutual_info", "disagreement", "max_prob")
CORTICOFUGAL = {"PYT", "FPT", "POPT"}


def base(name: str) -> str:
    return name.rsplit("_", 1)[0] if name.endswith(("_L", "_R")) else name


def entropy(p: np.ndarray) -> np.ndarray:
    p = p.astype(np.float64)
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


def mean_sd(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "min": float(x.min()), "max": float(x.max())}  # fmt: skip


def paired(a, b) -> dict:
    """a - b across subjects: mean, SD, count a > b, Wilcoxon signed-rank p."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
            "n_positive": int((d > 0).sum()), "n": int(len(d)),
            "wilcoxon_p": float(wilcoxon(d).pvalue)}  # fmt: skip


def error_analysis(lab, pred, ent) -> dict:
    wrong = lab != pred
    n_err = int(wrong.sum())
    pairs = Counter()
    for a, b in zip(lab[wrong], pred[wrong], strict=True):
        pairs[tuple(sorted((base(CLASS_NAMES[a]), base(CLASS_NAMES[b]))))] += 1
    cc = sum(
        n for (a, b), n in pairs.items() if a.startswith("CC") and b.startswith("CC")
    )
    cf = sum(
        n for (a, b), n in pairs.items() if a in CORTICOFUGAL and b in CORTICOFUGAL
    )
    order = np.argsort(ent, kind="stable")
    by_bundle = {CLASS_NAMES[c]: float(ent[lab == c].mean()) for c in np.unique(lab)}
    return {
        "n_errors": n_err,
        "entropy_wrong": float(ent[wrong].mean()),
        "entropy_correct": float(ent[~wrong].mean()),
        "entropy_all": float(ent.mean()),
        "pairs_pct": {
            f"{a}<->{b}": 100 * n / n_err for (a, b), n in pairs.most_common(10)
        },
        "cc_pct": 100 * cc / n_err,
        "corticofugal_pct": 100 * cf / n_err,
        "entropy_by_bundle": dict(sorted(by_bundle.items(), key=lambda kv: -kv[1])),
        "error_pct_by_entropy_decile": [
            float(100 * wrong[i].mean()) for i in np.array_split(order, 10)
        ],
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, default=Path("outputs/predictions"))
    ap.add_argument("--root", type=Path, default=Path("data/tractoinferno"))
    ap.add_argument("--split", default="testset")
    ap.add_argument("--subject", default="sub-1281", help="subject shown in the map")
    ap.add_argument(
        "--out", type=Path, default=Path("outputs/results/paper_stats.json")
    )
    args = ap.parse_args()

    preds = load_predictions(args.predictions)
    subs = list(preds)
    keys = ("labels", "pred", "entropy", "mutual_info", "disagreement")
    cat = {k: np.concatenate([preds[s][k] for s in subs]) for k in keys}
    lab = cat["labels"]
    out: dict = {"errors": error_analysis(lab, cat["pred"], cat["entropy"])}
    out["n_distinct_disagreement"] = int(len(np.unique(cat["disagreement"])))

    # Single-member baselines: each member's own softmax entropy and max-softmax
    # as detectors of that member's own errors, and member calibration.
    members = []
    n_members = preds[subs[0]]["member_probs"].shape[0]
    for m in range(n_members):
        probs = np.concatenate([preds[s]["member_probs"][m] for s in subs])
        mp = probs.argmax(1)
        ok = mp == lab
        h = entropy(probs)
        conf = probs.max(1).astype(np.float64)
        members.append({
            "accuracy": float(ok.mean()),
            "entropy_auroc": auroc(h, ~ok),
            "maxprob_auroc": auroc(-conf, ~ok),
            "entropy_acc_after_reject_10_20": [
                a for _, a in rejection_curve(h, ok, (0.1, 0.2))
            ],
            "maxprob_acc_after_reject_10_20": [
                a for _, a in rejection_curve(-conf, ok, (0.1, 0.2))
            ],
            "ece": expected_calibration_error(conf, ok),
            "mean_confidence": float(conf.mean()),
        })  # fmt: skip
        del probs
    out["members"] = members
    out["members_summary"] = {
        "entropy_auroc": mean_sd([m["entropy_auroc"] for m in members]),
        "maxprob_auroc": mean_sd([m["maxprob_auroc"] for m in members]),
        "entropy_acc_10": mean_sd(
            [m["entropy_acc_after_reject_10_20"][0] for m in members]
        ),
        "entropy_acc_20": mean_sd(
            [m["entropy_acc_after_reject_10_20"][1] for m in members]
        ),
        "maxprob_acc_10": mean_sd(
            [m["maxprob_acc_after_reject_10_20"][0] for m in members]
        ),
        "maxprob_acc_20": mean_sd(
            [m["maxprob_acc_after_reject_10_20"][1] for m in members]
        ),
        "ece": mean_sd([m["ece"] for m in members]),
        "mean_confidence": mean_sd([m["mean_confidence"] for m in members]),
        "accuracy": mean_sd([m["accuracy"] for m in members]),
    }
    conf_e = np.concatenate([preds[s]["confidence"] for s in subs]).astype(np.float64)
    ok_e = cat["pred"] == lab
    out["ensemble_calibration"] = {
        "accuracy": float(ok_e.mean()), "mean_confidence": float(conf_e.mean()),
        "ece": expected_calibration_error(conf_e, ok_e),
    }  # fmt: skip

    # Per-subject variability.
    per = {k: [] for k in ("accuracy", "macro_f1", *[f"auroc_{s}" for s in SCORES])}
    per["subjects"] = subs
    for s in subs:
        p = preds[s]
        ok = p["pred"] == p["labels"]
        per["accuracy"].append(float(ok.mean()))
        per["macro_f1"].append(macro_f1(p["labels"], p["pred"], NUM_CLASSES))
        for sc in SCORES:
            per[f"auroc_{sc}"].append(auroc(uncertainty_score(p, sc), ~ok))
    out["per_subject"] = {k: mean_sd(v) for k, v in per.items() if k != "subjects"}
    out["per_subject_entropy_vs_mi"] = paired(
        per["auroc_entropy"], per["auroc_mutual_info"]
    )
    out["per_subject_maxprob_vs_entropy"] = paired(
        per["auroc_max_prob"], per["auroc_entropy"]
    )
    out["per_subject_entropy_vs_dis"] = paired(
        per["auroc_entropy"], per["auroc_disagreement"]
    )

    # Crossing fibers per subject, and how typical the map subject is.
    cross = {1: [], 2: [], 3: []}
    sub_mean_entropy, top_bundle = [], []
    for s in subs:
        p = preds[s]
        sub_dir = args.root / args.split / s
        _, mean, _ = subject_maps(p, sub_dir, "entropy")
        peaks = np.asarray(nib.load(sub_dir / "fodf" / f"{s}__peaks.nii.gz").dataobj)
        npop = np.minimum(n_fiber_populations(peaks), 3)
        ok = np.isfinite(mean) & (npop > 0)
        for k in cross:
            cross[k].append(float(mean[ok & (npop == k)].mean()))
        sub_mean_entropy.append(float(p["entropy"].mean()))
        bmeans = {
            CLASS_NAMES[c]: p["entropy"][p["labels"] == c].mean()
            for c in np.unique(p["labels"])
            if CLASS_NAMES[c] != "other"
        }
        top_bundle.append(base(max(bmeans, key=bmeans.get)))
    out["crossing_per_subject"] = {
        "means": {str(k): mean_sd(v) for k, v in cross.items()},
        "one_minus_three": paired(cross[1], cross[3]),
        "one_minus_two": paired(cross[1], cross[2]),
    }
    i = subs.index(args.subject)
    rank = int(np.argsort(np.argsort(sub_mean_entropy))[i]) + 1
    out["map_subject"] = {
        "subject": args.subject, "mean_entropy": sub_mean_entropy[i],
        "mean_entropy_rank": rank, "n_subjects": len(subs),
        "accuracy": per["accuracy"][i],
        "subject_mean_entropy": mean_sd(sub_mean_entropy),
        "top_entropy_bundle_counts": dict(Counter(top_bundle)),
    }  # fmt: skip

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

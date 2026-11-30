"""End-to-end smoke test on synthetic data: train -> predict -> evaluate (CPU)."""

import json

import numpy as np
import yaml

from tractwise.evaluate import evaluate
from tractwise.predict import predict_split
from tractwise.train import load_config, train


def _fake_subject(path, rng, n_per_class=40, classes=(0, 5, 30)):
    """Streamlines of a few classes, each a noisy copy of a class prototype."""
    pts, labels = [], []
    for c in classes:
        proto = np.cumsum(np.full((32, 3), 2.0) * (c % 3 + 1) * [1, -1, 0.5], axis=0)
        noise = rng.normal(scale=2.0, size=(n_per_class, 32, 3))
        pts.append(proto + noise - proto.mean(0))
        labels += [c] * n_per_class
    np.savez(
        path,
        points=np.concatenate(pts).astype(np.float16),
        labels=np.asarray(labels, dtype=np.int8),
        center=np.zeros(3, np.float32),
    )


def test_train_predict_evaluate(tmp_path):
    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    for split, subs in (("trainset", 3), ("validset", 1), ("testset", 2)):
        (cache / split).mkdir(parents=True)
        for i in range(subs):
            _fake_subject(cache / split / f"sub-{i + 1:04d}.npz", rng)

    cfg_path = tmp_path / "cfg.yaml"
    cfg = yaml.safe_load(open("configs/pointnet.yaml"))
    cfg.update(cache=str(cache), epochs=1, batch_size=32)
    cfg["model"].update(widths=[16, 32], head=[32])
    cfg_path.write_text(yaml.safe_dump(cfg))

    runs = tmp_path / "runs"
    for seed in (0, 1):
        result = train(load_config(cfg_path, seed=seed), runs / f"seed{seed}", "cpu")
        assert 0.0 <= result["best_val_macro_f1"] <= 1.0
        assert (runs / f"seed{seed}" / "epoch_dump_000.npy").exists()

    preds = tmp_path / "preds"
    predict_split(cache, "testset", runs, preds, device="cpu")
    with np.load(preds / "sub-0001.npz") as z:
        assert z["member_probs"].shape == (2, 120, 31)
        assert (z["mutual_info"] >= 0).all()

    res = evaluate(preds, tmp_path / "results")
    assert res["n_members"] == 2
    assert 0.0 <= res["ensemble"]["accuracy"] <= 1.0
    assert json.loads((tmp_path / "results" / "metrics.json").read_text())

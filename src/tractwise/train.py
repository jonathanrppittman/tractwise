"""Train one PointNet ensemble member on the cached streamlines."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.tensorboard import SummaryWriter

from tractwise.data.bundles import NUM_CLASSES
from tractwise.data.cache import load_split
from tractwise.metrics import macro_f1
from tractwise.models.pointnet import PointNetClassifier


def load_config(path: Path, **overrides) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def build_model(cfg: dict) -> PointNetClassifier:
    m = cfg["model"]
    return PointNetClassifier(
        NUM_CLASSES, tuple(m["widths"]), tuple(m["head"]), m["dropout"]
    )


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.Generator(device="cpu").manual_seed(seed)


def num_steps(n: int, batch_size: int) -> int:
    """Batches per epoch, dropping a trailing batch of one (BatchNorm needs >1)."""
    steps, rest = divmod(n, batch_size)
    return steps + (rest > 1)


def augment(points: torch.Tensor, aug: dict, gen: torch.Generator) -> torch.Tensor:
    """Random small rotation, isotropic scale, translation and point jitter."""
    b, dev = points.shape[0], points.device

    def rand(*shape):
        return (torch.rand(*shape, generator=gen) * 2 - 1).to(dev)

    angles = rand(b, 3) * math.radians(aug["rotate_deg"])
    cos, sin = angles.cos(), angles.sin()
    one, zero = torch.ones(b, device=dev), torch.zeros(b, device=dev)
    rx = torch.stack([one, zero, zero, zero, cos[:, 0], -sin[:, 0],
                      zero, sin[:, 0], cos[:, 0]], 1).view(b, 3, 3)  # fmt: skip
    ry = torch.stack([cos[:, 1], zero, sin[:, 1], zero, one, zero,
                      -sin[:, 1], zero, cos[:, 1]], 1).view(b, 3, 3)  # fmt: skip
    rz = torch.stack([cos[:, 2], -sin[:, 2], zero, sin[:, 2], cos[:, 2], zero,
                      zero, zero, one], 1).view(b, 3, 3)  # fmt: skip
    scale = 1 + rand(b, 1, 1) * aug["scale"]
    shift = rand(b, 1, 3) * aug["translate_mm"]
    out = points @ (rz @ ry @ rx).transpose(1, 2) * scale + shift
    noise = torch.randn(out.shape, generator=gen).to(dev) * aug["jitter_mm"]
    return out + noise


@torch.no_grad()
def predict_logits(model, points: np.ndarray | torch.Tensor, device, batch=8192):
    """Logits for (S, N, 3) points, in batches."""
    model.eval()
    out = []
    for start in range(0, len(points), batch):
        x = torch.as_tensor(points[start : start + batch], device=device).float()
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(model(x).float())
    return torch.cat(out) if out else torch.zeros(0, NUM_CLASSES, device=device)


def train(cfg: dict, out_dir: Path, device: str = "cuda") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    gen = seed_everything(cfg["seed"])

    train_data = load_split(cfg["cache"], "trainset")
    val_data = load_split(cfg["cache"], "validset")
    x_train = torch.as_tensor(train_data["points"], device=device)  # fp16 on GPU
    y_train = torch.as_tensor(train_data["labels"], device=device)
    counts = np.bincount(train_data["labels"], minlength=NUM_CLASSES)
    weights = 1.0 / np.maximum(counts, 1) ** cfg["class_weight_power"]
    weights = torch.as_tensor(weights / weights[counts > 0].mean(), device=device)
    print(f"train {len(y_train)} / val {len(val_data['labels'])} streamlines")
    cache_cfg_file = Path(cfg["cache"]) / "config.json"
    cache_cfg = (
        json.loads(cache_cfg_file.read_text()) if cache_cfg_file.exists() else None
    )

    # Fixed subset of one subject of the dump split, predicted after every epoch.
    dump_split = cfg["epoch_dump"]["split"]
    dump_data = (
        val_data if dump_split == "validset" else load_split(cfg["cache"], dump_split)
    )
    dump_mask = dump_data["subject"] == 0
    dump_idx = np.flatnonzero(dump_mask)[: cfg["epoch_dump"]["max_streamlines"]]
    np.savez(
        out_dir / "epoch_dump_inputs.npz",
        points=dump_data["points"][dump_idx],
        labels=dump_data["labels"][dump_idx],
        center=dump_data["centers"][0],
        subject=dump_data["subjects"][0],
    )

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    steps_per_epoch = num_steps(len(y_train), cfg["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    writer = SummaryWriter(out_dir / "tb")
    best, history = -1.0, []

    for epoch in range(cfg["epochs"]):
        model.train()
        t0, total_loss = time.perf_counter(), 0.0
        perm = torch.randperm(len(y_train), generator=gen).to(device)
        for step in range(steps_per_epoch):
            idx = perm[step * cfg["batch_size"] : (step + 1) * cfg["batch_size"]]
            x = augment(x_train[idx].float(), cfg["augment"], gen)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float(), y_train[idx], weight=weights.float(),
                label_smoothing=cfg["label_smoothing"],
            )  # fmt: skip
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += loss.item()

        val_logits = predict_logits(model, val_data["points"], device)
        val_pred = val_logits.argmax(1).cpu().numpy()
        val_f1 = macro_f1(val_data["labels"], val_pred, NUM_CLASSES)
        val_acc = float((val_pred == val_data["labels"]).mean())
        if dump_split == "validset":
            dump_logits = val_logits[dump_idx]
        else:
            dump_logits = predict_logits(model, dump_data["points"][dump_idx], device)
        dump_probs = dump_logits.softmax(1).cpu().numpy()
        np.save(out_dir / f"epoch_dump_{epoch:03d}.npy", dump_probs.astype(np.float16))

        rec = {
            "epoch": epoch,
            "train_loss": total_loss / steps_per_epoch,
            "val_macro_f1": val_f1,
            "val_acc": val_acc,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        for key in ("train_loss", "val_macro_f1", "val_acc"):
            writer.add_scalar(key, rec[key], epoch)
        print(json.dumps(rec), flush=True)
        state = {
            "model": model.state_dict(),
            "config": cfg,
            "cache_config": cache_cfg,
            "epoch": epoch,
        }
        torch.save(state, out_dir / "last.pt")
        if val_f1 > best:
            best = val_f1
            torch.save(state, out_dir / "best.pt")

    writer.close()
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_macro_f1": best, "out_dir": str(out_dir)}


def load_state(path: Path, device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


def model_from_state(state: dict, device) -> PointNetClassifier:
    model = build_model(state["config"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()

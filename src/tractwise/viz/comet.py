"""Hero animation: comets colored by predicted bundle, dimmed by uncertainty.

Bright comet heads with fading tails travel along each streamline with random
phase offsets and directions. Color is the ensemble's predicted bundle;
brightness follows the ensemble's certainty (1 - normalized entropy), and
uncertain streamlines flicker. Diffusion MRI gives fiber orientation, not
direction: the motion is a visualization device, not signal flow.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from fury import actor

from tractwise.data.bundles import NUM_CLASSES, OTHER
from tractwise.figures import upsample
from tractwise.viz.colors import categorical_palette
from tractwise.viz.render import offscreen_manager, render_frame, set_view


@dataclass
class CometConfig:
    n_streamlines: int = 4000
    other_fraction: float = 0.1  # share of the sample drawn from "other"
    upsample: int = 4
    size: tuple[int, int] = (1920, 1080)
    fps: int = 30
    seconds: float = 12.0
    speed: float = 40.0  # mm/s
    tail: float = 20.0  # mm
    gap: float = 60.0  # mm between laps
    turns: float = 0.5  # turntable revolutions over the clip
    zoom: float = 1.3
    flicker_hz: float = 3.0
    base_dim: float = 0.14
    seed: int = 0


def comet_intensity(arclen, lengths, t, phase, direction, *, speed, tail, gap):
    """Per-vertex comet brightness in [0, 1] at time ``t`` (seconds).

    ``arclen`` is (S, N) distance in mm of each vertex from the streamline start.
    Each comet's head travels at ``speed`` mm/s and loops with a ``gap`` mm pause
    so short and long streamlines carry comets at the same physical speed.
    """
    s = np.where(direction[:, None] > 0, arclen, lengths[:, None] - arclen)
    period = lengths + gap
    head = (phase * period + speed * t) % period
    behind = head[:, None] - s  # distance behind the head (>0 = in the tail)
    return np.where(
        behind >= 0,
        np.exp(-behind / tail),
        np.exp(-((behind / (0.25 * tail)) ** 2)),
    )


def certainty(entropy: np.ndarray) -> np.ndarray:
    """1 - entropy / log(C): 1 = fully confident, 0 = uniform over classes."""
    return np.clip(1 - entropy / np.log(NUM_CLASSES), 0, 1)


def class_colors(seed: int = 0) -> np.ndarray:
    colors = categorical_palette(NUM_CLASSES - 1, seed=seed)
    return np.vstack([colors, [0.55, 0.55, 0.55]]).astype(np.float32)  # other=grey


def sample_streamlines(pred: dict, cfg: CometConfig, rng) -> np.ndarray:
    """Indices to draw: mostly bundle predictions, some "other"."""
    is_other = pred["pred"] == OTHER
    n_other = int(cfg.n_streamlines * cfg.other_fraction)
    bundle_idx = np.flatnonzero(~is_other)
    other_idx = np.flatnonzero(is_other)
    take_b = rng.choice(
        bundle_idx, min(cfg.n_streamlines - n_other, len(bundle_idx)), replace=False
    )
    take_o = rng.choice(other_idx, min(n_other, len(other_idx)), replace=False)
    return np.sort(np.concatenate([take_b, take_o]))


def animate(pred_file: Path, out: Path, cfg: CometConfig | None = None) -> Path:
    cfg = cfg or CometConfig()
    rng = np.random.default_rng(cfg.seed)
    with np.load(pred_file) as z:
        pred = {k: z[k] for k in z.files}
    idx = sample_streamlines(pred, cfg, rng)
    lines = upsample(pred["points"][idx].astype(np.float32), cfg.upsample)
    n_lines, n_pts = lines.shape[:2]
    labels = pred["pred"][idx].astype(int)
    cert = certainty(pred["entropy"][idx].astype(float))
    base_rgb = class_colors(cfg.seed)[labels]
    is_other = labels == OTHER
    # Brightness: confident streamlines glow fully; uncertain ones are dim.
    gain = np.where(is_other, 0.35, 0.25 + 0.75 * cert**2)
    flicker_w = np.where(is_other, 0.0, 1 - cert)

    seg = np.linalg.norm(np.diff(lines, axis=1), axis=2)
    arclen = np.concatenate([np.zeros((n_lines, 1)), np.cumsum(seg, axis=1)], 1)
    lengths = arclen[:, -1]
    phase = rng.random(n_lines)
    direction = rng.choice([-1, 1], n_lines)
    flicker_phase = rng.random(n_lines) * 2 * np.pi

    per_vertex = np.repeat(base_rgb[:, None], n_pts, axis=1).reshape(-1, 3)
    base_gain = np.repeat(gain[:, None], n_pts, axis=1).reshape(-1, 1)
    glow = actor.streamlines(
        list(lines),
        colors=per_vertex * cfg.base_dim * base_gain,
        thickness=1.0,
        opacity=1.0,
        outline_thickness=0.0,
        enable_picking=False,
    )
    comets = actor.streamlines(
        list(lines),
        colors=np.concatenate([per_vertex, np.ones((len(per_vertex), 1))], 1),
        thickness=3.5,
        opacity=1.0,
        outline_thickness=0.0,
        enable_picking=False,
    )
    comets.material.alpha_mode = "add"  # additive blending gives the glow
    comets.material.depth_write = False
    color_buf = comets.geometry.colors
    rgba = np.full((n_lines, n_pts + 1, 4), np.nan, dtype=np.float32)

    show_m = offscreen_manager([glow, comets], size=tuple(cfg.size))
    n_frames = int(round(cfg.seconds * cfg.fps))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=cfg.fps, codec="libx264", quality=8)
    t0 = time.perf_counter()
    for f in range(n_frames):
        t = f / cfg.fps
        inten = comet_intensity(
            arclen,
            lengths,
            t,
            phase,
            direction,
            speed=cfg.speed,
            tail=cfg.tail,
            gap=cfg.gap,
        )
        flick = 1 - flicker_w * (
            0.5 + 0.5 * np.sin(2 * np.pi * cfg.flicker_hz * t + flicker_phase)
        )
        inten = inten * (gain * flick)[:, None]
        # Additive blending ignores alpha, so premultiply; the head runs white-hot.
        hot = inten[..., None] ** 4
        rgba[:, :n_pts, :3] = inten[..., None] * ((1 - hot) * base_rgb[:, None] + hot)
        rgba[:, :n_pts, 3] = inten
        color_buf.data[:] = rgba.reshape(-1, 4)[: len(color_buf.data)]
        color_buf.update_full()

        theta = 2 * np.pi * cfg.turns * f / n_frames + np.pi
        view = ((np.cos(theta), np.sin(theta), 0.35), (0, 0, 1))
        set_view(show_m, view, zoom=cfg.zoom)
        writer.append_data(render_frame(show_m)[..., :3])
        if f % 60 == 0:
            print(
                f"frame {f}/{n_frames} ({time.perf_counter() - t0:.0f} s)", flush=True
            )
    writer.close()
    return out

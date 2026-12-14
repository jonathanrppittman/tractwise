"""Draw the method-overview figure (Fig. 1) of the paper.

Run from the repo root:  uv run python paper/figures/overview.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).with_name("overview.pdf")
INK = "#1F2430"
MUTED = "#5B6475"
BLUE = "#2F7FC1"
AMBER = "#E08E1B"


def box(ax, x, y, w, h, title, text, face="#F4F6FA", edge=MUTED):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            fc=face,
            ec=edge,
            lw=0.8,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.07,
        title,
        ha="center",
        va="top",
        fontsize=8.5,
        weight="bold",
        color=INK,
    )
    ax.text(
        x + w / 2,
        y + 0.06,
        text,
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=MUTED,
        linespacing=1.3,
    )


def arrow(ax, x0, x1, y):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=MUTED
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(7.6, 2.0))
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 2.0)
    ax.axis("off")

    # 1. Streamline with points coloured by |t - 0.5|.
    box(
        ax,
        0.05,
        0.25,
        1.75,
        1.5,
        "Streamline",
        "32 points, 4 features each:\nxyz/100 and |t − 0.5|",
    )
    t = np.linspace(0, 1, 9)
    xs = 0.3 + 1.25 * t
    ys = 0.95 + 0.38 * np.sin(np.pi * t)
    ax.plot(xs, ys, color="#C9CED8", lw=1.5, zorder=1)
    c = np.abs(t - 0.5) * 2
    for xi, yi, ci in zip(xs, ys, c, strict=True):
        col = tuple(
            np.array(plt.matplotlib.colors.to_rgb(AMBER)) * (1 - ci)
            + np.array(plt.matplotlib.colors.to_rgb(BLUE)) * ci
        )
        ax.scatter(xi, yi, s=14, color=col, zorder=2, edgecolor="none")

    arrow(ax, 1.82, 2.08, 1.0)

    # 2. Five PointNets.
    box(
        ax,
        2.1,
        0.25,
        1.85,
        1.5,
        "5 PointNets",
        "per-point MLP 64→512,\nmax + mean pool, head",
    )
    for i in range(5):
        y = 1.38 - i * 0.12
        ax.add_patch(
            FancyBboxPatch(
                (2.5, y - 0.04),
                1.05,
                0.08,
                boxstyle="round,pad=0,rounding_size=0.02",
                fc="white",
                ec=BLUE,
                lw=0.7,
            )
        )
        ax.text(
            3.025, y, f"seed {i}", ha="center", va="center", fontsize=5.5, color=BLUE
        )

    arrow(ax, 3.97, 4.23, 1.0)

    # 3. Average.
    box(
        ax,
        4.25,
        0.25,
        1.2,
        1.5,
        "Average",
        "p̄ = mean of 5\nsoftmax outputs\n(31 classes)",
    )
    ax.text(
        4.85,
        1.12,
        r"$\bar p=\frac{1}{5}\sum_m p_m$",
        ha="center",
        va="center",
        fontsize=9,
        color=INK,
    )

    arrow(ax, 5.47, 5.73, 1.0)

    # 4. Outputs.
    box(
        ax,
        5.75,
        0.25,
        1.8,
        1.5,
        "Label + uncertainty",
        "argmax p̄: 30 bundles\nor “other”",
        face="#FDF3E3",
        edge=AMBER,
    )
    ax.text(
        6.65,
        1.18,
        "entropy  H[p̄]\nmutual information\ndisagreement",
        ha="center",
        va="center",
        fontsize=7,
        color=INK,
        linespacing=1.35,
    )

    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

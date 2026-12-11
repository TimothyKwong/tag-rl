"""
Plotting helpers for training runs. Not a standalone script.

This module has no entry point and does nothing when run directly
(`python src/plot.py`). Its functions are called during training:

    plot_training(history, save_dir, stamp)   # return, losses, entropy, KL, clip fraction
    plot_episodes(history, save_dir, stamp)   # episode length per iteration (caught / timeout)

`history` is the list of per-iteration metric dicts collected by the trainer.
`save_dir` must already exist; train.py creates it (the run's plots folder).
"""

import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROLES = {0: "Chaser", 1: "Runner"}

PANELS = [
    # (file name, title, y-axis label, pattern, kind)
    ("episode_return", "Tag: mean episode return", "Mean episode return", "mean_episode_return_role_{i}", "role"),
    ("policy_loss", "Policy loss", "Loss", "ppo{i}_policy_loss", "PPO"),
    ("value_loss", "Value loss", "Loss", "ppo{i}_value_loss", "PPO"),
    ("entropy", "Policy entropy", "Entropy", "ppo{i}_entropy", "PPO"),
    ("approx_kl", "Approx KL per update", "Approx KL", "ppo{i}_approx_kl", "PPO"),
    ("clip_frac", "Clip fraction", "Fraction of clipped samples", "ppo{i}_clip_frac", "PPO"),
]


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
    "grid.linestyle": "--",
    "grid.alpha": 0.4,
})


def _series(history: list[dict], key: str) -> np.ndarray:
    return np.array([h.get(key, np.nan) for h in history], dtype=float)


def _smooth_mean_std(y: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    if window <= 1:
        return y, np.zeros_like(y)
    mean_out = np.full_like(y, np.nan)
    std_out = np.full_like(y, np.nan)
    for i in range(len(y)):
        w = y[max(0, i - window + 1): i + 1]
        w = w[~np.isnan(w)]
        if w.size:
            mean_out[i] = w.mean()
            std_out[i] = w.std() if w.size > 1 else 0.0
    return mean_out, std_out


def plot_episodes(history: list[dict], save_dir: Path, stamp: str):
    """One dot per finished episode: x = iteration it finished in, y = length in decisions."""
    xs, ys, caught = [], [], []
    for it, h in enumerate(history, 1):
        for length, c in zip(h.get("ep_lengths", []), h.get("ep_caught", [])):
            xs.append(it + np.random.uniform(-0.3, 0.3))  # jitter so dots don't stack
            ys.append(length)
            caught.append(c)

    if not xs:
        return

    xs, ys, caught = np.array(xs), np.array(ys), np.array(caught, dtype=bool)
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.set_facecolor("#f0f7fb")

    if caught.any():
        ax.scatter(xs[caught], ys[caught], s=6, alpha=0.5, color=colors[3],
                   edgecolors="none", label="Caught", zorder=3)
    if (~caught).any():
        ax.scatter(xs[~caught], ys[~caught], s=6, alpha=0.5, color=colors[0],
                   edgecolors="none", label="Timeout", zorder=3)

    ax.set_title("Episode length", pad=10)
    ax.set_xlabel("Iteration", labelpad=8)
    ax.set_ylabel("Episode length (decisions)", labelpad=8)
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
              markerscale=2)

    fig.tight_layout()
    fig.savefig(save_dir / f"episode_length_{stamp}.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training(history: list[dict], save_dir: Path, stamp: str, smooth: int = 10):
    policy_ids = sorted({
        int(m.group(1))
        for h in history for k in h
        if (m := re.match(r"ppo(\d+)_", k))
    })
    role_ids = sorted({
        int(m.group(1))
        for h in history for k in h
        if (m := re.match(r"mean_episode_return_role_(\d+)$", k))
    })
    x = np.arange(1, len(history) + 1)
    colors = plt.cm.tab10.colors

    for name, title, ylabel, pattern, kind in PANELS:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        
        # Set background color of the plot area
        ax.set_facecolor("#f0f7fb")

        plotted_any = False
        for i in (role_ids if kind == "role" else policy_ids):
            y = _series(history, pattern.format(i=i))
            if np.isnan(y).all():
                continue

            mean_y, std_y = _smooth_mean_std(y, smooth)
            if np.isnan(mean_y).all():
                continue

            plotted_any = True
            color = colors[i % len(colors)]

            # Variance band
            ax.fill_between(
                x,
                mean_y - std_y,
                mean_y + std_y,
                color=color,
                alpha=0.2,
                edgecolor="none"
            )

            label = ROLES.get(i, f"Role {i}") if kind == "role" else f"{kind}"

            # Main smoothed line
            ax.plot(x, mean_y, color=color, linewidth=1.10, label=label)

        if not plotted_any:
            plt.close(fig)
            continue

        ax.set_title(title, pad=10)
        ax.set_xlabel("Iteration", labelpad=8)
        ax.set_ylabel(ylabel, labelpad=8)

        ax.grid(True, zorder=0)
        ax.set_axisbelow(True)

        ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

        fig.tight_layout()
        fig.savefig(save_dir / f"{name}_{stamp}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
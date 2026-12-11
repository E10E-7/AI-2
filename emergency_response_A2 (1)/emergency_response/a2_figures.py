"""Assignment 2: figures for the report (PNG) from the saved result files.

    python a2_figures.py      -> results/figures/paired_differences.png, learning_curve.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ers.experiment import paired_difference  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
LEARNED, FIXED = "#257de0", "#8c8c8c"
SEED_COLORS = ["#257de0", "#f47230"]
OUT = Path("results/figures")

LABELS = {"station": "back to station", "hot": "hot district (rule)", "random": "random",
          "q_q_g05": "Q-learning γ=0.5 (seed 0)", "q_q_g05_seed1": "Q-learning γ=0.5 (seed 1)",
          "q_q_g05_seed2": "Q-learning γ=0.5 (seed 2)", "q_q_g09": "Q-learning γ=0.9"}


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def paired_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, folder, title in [(axes[0], "results/validation", "Validation days (24, used to choose γ)"),
                              (axes[1], "results/evaluation", "Held-out evaluation days (16)")]:
        base = json.loads(Path(folder, "stay.json").read_text())
        names = [n for n in LABELS if Path(folder, n + ".json").exists()]
        for y, n in enumerate(reversed(names)):
            d = paired_difference(base, json.loads(Path(folder, n + ".json").read_text()))
            color = LEARNED if n.startswith("q_") else FIXED
            ax.errorbar(d["mean"], y, xerr=d["se"], fmt="o", color=color, ecolor=color,
                        elinewidth=2, capsize=0, markersize=7)
            ax.text(d["mean"] + d["se"] + 0.08, y, f"{d['mean']:+.2f}", va="center", fontsize=8, color=MUTED)
        ax.axvline(0, color=TEXT, linewidth=1)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([LABELS[n] for n in reversed(names)], color=TEXT, fontsize=9)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("difference with STAY baseline, percentage points of deadlines met\n"
                      "(mean of per-day differences ± standard error)", fontsize=8, color=MUTED)
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "paired_differences.png", dpi=200)


def learning_curve():
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for k, seed in enumerate((1, 2)):
        f = Path(f"models/q_g05_seed{seed}.learning_curve.json")
        if not f.exists():
            continue
        rows = json.loads(f.read_text())
        xs, ys = [r["step"] for r in rows], [r["deadline_pct"] for r in rows]
        ax.plot(xs, ys, color=SEED_COLORS[k], linewidth=2, marker="o", markersize=6)
        ax.text(xs[-1] + 4, ys[-1], f"seed {seed}", color=TEXT, fontsize=9, va="center")
        base = ys[0]
    ax.axhline(base, color=MUTED, linewidth=1, linestyle="--")
    ax.text(2, base - 0.25, "untrained table = STAY baseline", color=MUTED, fontsize=8, va="top")
    ax.set_xlabel("training days seen (2 epochs over 96 days)", fontsize=9, color=MUTED)
    ax.set_ylabel("deadlines met (%)\nsame 8 validation days, frozen", fontsize=9, color=MUTED)
    ax.set_xticks([0, 48, 96, 144, 192])
    ax.set_xlim(-5, 215)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paired_figure()
    learning_curve()
    print("written to", OUT)

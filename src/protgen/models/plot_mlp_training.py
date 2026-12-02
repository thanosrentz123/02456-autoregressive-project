"""Plot the MLP training curves from the history CSV written by train_mlp.py.

    uv run python src/protgen/models/plot_mlp_training.py
    uv run python src/protgen/models/plot_mlp_training.py --history results/phase1/mlp_history.csv
"""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TRAIN = "#e08a2e"
VAL = "#2a6fd6"
INK = "#1f2937"
GRID = "#d8d8d8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="results/phase1/mlp_history.csv")
    parser.add_argument("--out", default="results/phase1/figures/mlp_training.png")
    parser.add_argument("--width", type=float, default=7.0, help="figure width in inches")
    parser.add_argument("--height", type=float, default=4.6)
    args = parser.parse_args()

    history = pd.read_csv(args.history)
    best = history.val_loss.idxmin()
    best_epoch = int(history.epoch[best])
    best_loss = float(history.val_loss[best])

    plt.rcParams.update({
        "font.size": 12,
        "axes.edgecolor": "#9aa0a6",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(args.width, args.height), layout="constrained")

    ax.plot(history.epoch, history.train_loss, lw=2.6, color=TRAIN, label="Training")
    ax.plot(history.epoch, history.val_loss, lw=2.6, color=VAL, label="Validation")

    # best validation checkpoint
    ax.axvline(best_epoch, color=VAL, ls="--", lw=1.6, alpha=.75)
    ax.plot([best_epoch], [best_loss], "o", ms=9, color=VAL, zorder=5)
    ax.annotate(
        f"Best validation checkpoint\n"
        f"Epoch {best_epoch} | loss {best_loss:.4f}\n"
        f"Perplexity {math.exp(best_loss):.3f}",
        xy=(best_epoch, best_loss),
        xytext=(0.42, 0.72), textcoords="axes fraction",
        fontsize=11, color=INK, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                  edgecolor="#c7cdd4", linewidth=1),
        arrowprops=dict(arrowstyle="-", color=VAL, lw=1.4,
                        connectionstyle="arc3,rad=0"),
    )

    ax.set_title("MLP training performance", fontsize=16, fontweight="bold",
                 color=INK, pad=14)
    ax.set_xlabel("Epoch", labelpad=8)
    ax.set_ylabel("Next-token cross-entropy (nats / target token)", labelpad=8)
    ax.set_xlim(history.epoch.min(), history.epoch.max())
    ax.set_xticks(sorted({int(history.epoch.min()), 5, 10, 15, 20,
                          int(history.epoch.max())}))
    ax.yaxis.grid(True, color=GRID, lw=0.9)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=12, loc="upper right")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)

    print(f"best val loss {best_loss:.4f} at epoch {best_epoch} "
          f"(perplexity {math.exp(best_loss):.3f})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

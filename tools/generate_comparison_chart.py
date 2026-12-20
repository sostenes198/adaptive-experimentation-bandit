"""Generate the algorithm comparison chart used in the README.

The values are copied from reports/algorithm-comparison.md ("Comparacao quantitativa"), which
documents the exact replay-simulation output they come from. Requires matplotlib
(`poetry install --with notebooks`).

    poetry run python tools/generate_comparison_chart.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POLICIES = ["Deterministic\nbaseline", "Thompson\nSampling", "LinUCB"]
MEAN_REGRET = [0.026769, 0.024970, 0.029457]
MEAN_REWARD = [0.1811, 0.1543, 0.1388]
COLORS = ["#9ca3af", "#2563eb", "#f59e0b"]
OUTPUT = Path("docs/assets/algorithm-comparison.png")


def annotate(ax: plt.Axes, bars, fmt: str) -> None:  # type: ignore[name-defined]
    for bar in bars:
        ax.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=10, xytext=(0, 3), textcoords="offset points")


def main() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    bars = ax1.bar(POLICIES, MEAN_REGRET, color=COLORS)
    ax1.set_title("Mean regret per decision (lower is better)")
    ax1.set_ylim(0, max(MEAN_REGRET) * 1.25)
    annotate(ax1, bars, "{:.4f}")
    bars = ax2.bar(POLICIES, MEAN_REWARD, color=COLORS)
    ax2.set_title("Mean realized reward (higher is better)")
    ax2.set_ylim(0, max(MEAN_REWARD) * 1.25)
    annotate(ax2, bars, "{:.4f}")
    for ax in (ax1, ax2):
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Offline replay evaluation (rejection sampling, ~20k logged events)", fontsize=12)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()

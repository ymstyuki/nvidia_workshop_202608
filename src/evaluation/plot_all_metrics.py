"""Plot the four evaluation categories.

Usage:
python -m src.evaluation.plot_all_metrics

The script creates four PNG files under ``data/evaluation``:

* search_performance.png
* answer_quality.png
* search_cost.png
* behavior.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data/evaluation"
AGENTS = ["hermes-skill", "langgraph-tool"]
LABELS = ["Overall", "Comparison", "Inference", "Temporal"]
COLORS = {"hermes-skill": "#4C78A8", "langgraph-tool": "#F58518"}


SEARCH_PERFORMANCE = {
    "Hit Rate@10": {
        "hermes-skill": [0.4533, 0.5600, 0.3200, 0.4800],
        "langgraph-tool": [0.7800, 0.8400, 0.7000, 0.8000],
    },
    "MAP@10": {
        "hermes-skill": [0.1198, 0.1819, 0.0723, 0.1054],
        "langgraph-tool": [0.2184, 0.2607, 0.1705, 0.2241],
    },
    "MRR@10": {
        "hermes-skill": [0.2361, 0.3100, 0.1658, 0.2325],
        "langgraph-tool": [0.4040, 0.4248, 0.3696, 0.4177],
    },
}

ANSWER_QUALITY = {
    "Faithfulness": {
        "hermes-skill": [0.5434, 0.6918, 0.4358, 0.4660],
        "langgraph-tool": [0.7088, 0.7864, 0.6485, 0.6731],
    },
    "Answer Relevancy": {
        "hermes-skill": [0.6565, 0.8018, 0.6157, 0.5354],
        "langgraph-tool": [0.7453, 0.7832, 0.7268, 0.7174],
    },
}

SEARCH_COST = {
    "Total Tokens": {
        "hermes-skill": [193311.14, 148237.18, 243038.04, 195551.65],
        "langgraph-tool": [32209.53, 25852.30, 39014.87, 31761.41],
    },
    "Input Tokens": {
        "hermes-skill": [190583.21, 145959.46, 239755.61, 192852.49],
        "langgraph-tool": [31113.86, 24809.00, 37824.26, 30708.33],
    },
    "Output Tokens": {
        "hermes-skill": [2727.93, 2277.71, 3282.43, 2699.17],
        "langgraph-tool": [1095.66, 1043.30, 1190.61, 1053.08],
    },
}

BEHAVIOR = {
    "Average Search Count": {
        "hermes-skill": [2.21, 2.24, 2.16, 2.24],
        "langgraph-tool": [3.66, 3.24, 4.14, 3.59],
    },
    "Execution Time (ms)": {
        "hermes-skill": [65278.43, 56608.38, 74784.90, 64442.00],
        "langgraph-tool": [16037.49, 13972.66, 18969.56, 15170.24],
    },
}


def add_grouped_bars(axis, data: dict[str, list[float]], *, ylim=None, decimals=2):
    x = np.arange(len(LABELS))
    width = 0.36
    for offset, agent in zip((-width / 2, width / 2), AGENTS):
        bars = axis.bar(
            x + offset,
            data[agent],
            width,
            label=agent,
            color=COLORS[agent],
        )
        axis.bar_label(bars, fmt=f"%.{decimals}f", padding=3, fontsize=11)

    axis.set_xticks(x)
    axis.set_xticklabels(LABELS, rotation=25, ha="right", fontsize=12)
    axis.tick_params(axis="y", labelsize=12)
    if ylim is not None:
        axis.set_ylim(*ylim)
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save_metric_figure(
    metrics: dict[str, dict[str, list[float]]],
    output_name: str,
    title: str,
    *,
    ylim=None,
    decimals=2,
    figsize=None,
):
    figsize = figsize or (5 * len(metrics), 5)
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, squeeze=False)
    axes = axes[0]

    for axis, (metric_name, values) in zip(axes, metrics.items()):
        metric_decimals = decimals.get(metric_name, 2) if isinstance(decimals, dict) else decimals
        add_grouped_bars(axis, values, ylim=ylim, decimals=metric_decimals)
        axis.set_title(metric_name, fontsize=16, fontweight="bold", pad=12)

    fig.tight_layout()
    output = OUTPUT_DIR / output_name
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


def main() -> None:
    save_metric_figure(
        SEARCH_PERFORMANCE,
        "search_performance.png",
        "Search Performance",
        ylim=(0, 1),
    )
    save_metric_figure(
        ANSWER_QUALITY,
        "answer_quality.png",
        "Final Answer Quality",
        ylim=(0, 1),
    )
    save_metric_figure(
        SEARCH_COST,
        "search_cost.png",
        "Search Cost",
        decimals=0,
        figsize=(15, 5),
    )
    save_metric_figure(
        BEHAVIOR,
        "behavior.png",
        "Behavior",
        decimals={"Average Search Count": 2, "Execution Time (ms)": 0},
        figsize=(10, 5),
    )


if __name__ == "__main__":
    main()

"""Draws Figures 3, 4 and 5 from the data folder."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from experiments import DATA, N_RANGE, PARTITIONS_N18, SCENARIOS, SHOTS, STAGE_SIZE, partition
from theory import (diffuser_counts, grover_iterations, grover_success, optimal_iterations,
                    oracle_calls, success_probability)

FIGURES = DATA.parent / "figures"
ORACLE_RATIOS = (1, 5, 10)


def expected_calls(sizes):
    """Expected oracle calls of the recursive scheme and of Grover search. Used for the bottom right of
    Figure 3 and the right of Figure 4."""
    n, m = sum(sizes), len(sizes)
    t, k = optimal_iterations(sizes), grover_iterations(n)
    return oracle_calls(m, t) / success_probability(sizes, t), k / grover_success(n, k)


# Figure 3

with open(DATA / "depth_n18.csv") as f:
    DEPTH_N18 = {(row["scenario"], row["registers"]): int(row["depth"]) for row in csv.DictReader(f)}


def group_counts(counts, sizes):
    """Groups the measured bitstrings by how many leading registers are correct. Used for the top row of
    Figure 3."""
    n, size = sum(sizes), sizes[0]
    grouped = {"All 1s": 0} | {f"{q} leading 1s": 0 for q in range(n - size, 0, -size)} | {"Other": 0}
    for bits, count in counts.items():
        matching = (len(bits) - len(bits.lstrip("1"))) // size * size
        label = "All 1s" if matching == n else f"{matching} leading 1s" if matching else "Other"
        grouped[label] += count
    return grouped


def figure3():
    """Top row: measurement outcomes for [6,6,6] and [9,9]. Bottom left: expected diffusion depth.
    Bottom right: expected oracle calls."""
    counts = json.loads((DATA / "counts_n18.json").read_text())
    colours = ["steelblue", "#ff7f0e"]
    labels = [str(sizes).replace(" ", "") for sizes in PARTITIONS_N18]
    k = grover_iterations(18)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), width_ratios=[4, 3])
    (depth_ax, calls_ax), width = axes[1], 0.4

    for i, (sizes, label, colour) in enumerate(zip(PARTITIONS_N18, labels, colours)):
        t = optimal_iterations(sizes)

        ax = axes[0, i]
        grouped = group_counts(counts[str(sizes)], sizes)
        for bar in ax.bar(list(grouped), list(grouped.values()), color=colour):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.01 * SHOTS, f"{100 * height / SHOTS:.2f}%",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_title(f"Measurements $n_k$={label}, $t_m$={t}, {SHOTS} shots")
        ax.set_ylabel("Counts")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.15)

        for j, scenario in enumerate(SCENARIOS):
            recursive = DEPTH_N18[scenario, str(sizes)] / success_probability(sizes, t)
            grover = DEPTH_N18[scenario, "[18]"] / grover_success(18, k)
            x = j + (i - 0.5) * width
            depth_ax.bar(x - width / 4, grover, width / 2, color="#fff", hatch="////", edgecolor=colour)
            depth_ax.bar(x + width / 4, recursive, width / 2, color=colour)
            depth_ax.annotate(f"{100 * recursive / grover:.1f}%", xy=(x + width / 4, recursive * 1.04), ha="center",
                              va="bottom", fontsize=6.5, color="#333333", fontweight="bold")

        recursive, grover = expected_calls(sizes)
        calls_ax.bar(i - width / 2, grover, width, color="#fff", hatch="////", edgecolor=colour)
        calls_ax.bar(i + width / 2, recursive, width, color=colour)
        calls_ax.annotate(f"{100 * recursive / grover:.2f}%", xy=(i + width / 2, recursive * 1.01), ha="center",
                          va="bottom", fontsize=8, color="#333333", fontweight="bold")

    depth_ax.set_title("Expected Diffusion Circuit Depth")
    depth_ax.set_yscale("log")
    depth_ax.set_ylabel("Expected diffusion depth")
    depth_ax.set_xticks(range(3), ["S1) No Ancillae", "S2) Dirty V-Chain", "S3) 2 Clean Ancillae"])
    calls_ax.set_title("Expected Oracle Calls")
    calls_ax.set_ylabel("Expected oracle calls")
    calls_ax.set_xticks(range(2), labels)
    for ax in axes[1]:
        ax.set_ylim(top=ax.get_ylim()[1] * 1.02)
    handles = []
    for sizes, label, colour in zip(PARTITIONS_N18, labels, colours):
        handles += [Patch(hatch="////", edgecolor=colour, facecolor="#fff", label=f"Grover ($k$={k})"),
                    Patch(facecolor=colour, label=f"Recursive {label} ($t_m$={optimal_iterations(sizes)})")]
    depth_ax.legend(handles=handles, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "figure3.pdf")
    plt.close(fig)


# Figures 4 and 5

STYLE = {
    "s=n/4": ("$s = n/4$", "#4c72b0", "o", 3.5),
    "s=ceil(sqrt n)": (r"$s = \lceil\sqrt{n}\rceil$", "#8172b3", "x", 5),
    "s=ceil(log2 n)": (r"$s = \lceil\log_2 n\rceil$", "#dd8452", "s", 3.5),
    "s=7": ("$s = 7$", "#55a868", "^", 4.5),
}


def plot_strategies(ax, value):
    """Plots one line per partitioning strategy against n. Used for every panel of Figures 4 and 5."""
    for strategy in STAGE_SIZE:
        label, colour, marker, size = STYLE[strategy]
        points = [(n, value(partition(strategy, n))) for n in N_RANGE if partition(strategy, n)]
        ax.plot(*zip(*points), marker=marker, markersize=size, color=colour, lw=0.8, label=label,
                markeredgewidth=(1.8 if marker == "x" else None))
    ax.set_xticks([20, 50, 100, 150, 200, 250])
    ax.set_xlabel("n")


def legend(ax, **kwargs):
    """Legend for Figures 4 and 5."""
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 1, 3, 2] + list(range(4, len(handles)))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], **kwargs)


def figure4():
    """Left: failure probability. Right: expected oracle overhead."""
    def failure(sizes):
        return 1 - success_probability(sizes, optimal_iterations(sizes))

    def overhead(sizes):
        recursive, grover = expected_calls(sizes)
        return recursive / grover - 1

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    plot_strategies(left, failure)
    plot_strategies(right, overhead)
    left.axhline(0.5, color="red", ls="--", alpha=0.7, label="50% success")
    right.axhline(1, color="red", ls="--", alpha=0.7, label="overhead = 1 (2x Grover calls)")
    left.set(ylabel="1 − Pr at $t_m^*$", title="Failure Probability", yscale="log", ylim=(1e-6, 1.5))
    right.set(ylabel="E[Q$_R$] / E[Q$_G$] − 1", title="Expected Oracle Overhead", yscale="log", ylim=(1e-6, 10))
    for ax in (left, right):
        legend(ax, title="Partition", loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "figure4.pdf")
    plt.close(fig)


with open(DATA / "diffuser_costs.csv") as f:
    COSTS = {(int(row["n"]), int(row["q"])): row for row in csv.DictReader(f)}


def expected_cost(sizes, metric, r):
    """Expected depth or CX count of both schemes when an oracle call costs r global diffusion operators.
    Used for the top row (depth) and bottom row (CX count) of Figure 5."""
    n, m = sum(sizes), len(sizes)
    t, k = optimal_iterations(sizes), grover_iterations(n)
    global_cost = int(COSTS[n, n][metric])
    diffusion = sum(count * int(COSTS[n, q][metric]) for count, q in zip(diffuser_counts(m, t), sizes))
    recursive = (diffusion + oracle_calls(m, t) * r * global_cost) / success_probability(sizes, t)
    grover = (k * global_cost + k * r * global_cost) / grover_success(n, k)
    return recursive, grover


def figure5():
    """Top row: change in expected depth. Bottom row: change in expected CX count."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for row, (metric, name) in zip(axes, (("depth", "depth"), ("cx", "CX count"))):
        for ax, r in zip(row, ORACLE_RATIOS):
            def change(sizes):
                recursive, grover = expected_cost(sizes, metric, r)
                return 100 * (recursive / grover - 1)

            plot_strategies(ax, change)
            ax.axhline(0, color="red", ls="--", alpha=0.7)
            ax.set(ylim=(-50, 50), ylabel=f"Expected total {name} change vs Grover (%)",
                   title=f"S3 - {name[0].upper() + name[1:]} Change at {r}x Oracle Ratio")
    legend(axes[0][2], title="Partition", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "figure5.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    figure3()
    figure4()
    figure5()

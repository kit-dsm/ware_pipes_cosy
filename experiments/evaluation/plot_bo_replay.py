"""Plot regret against evaluations from bo_evaluation.py outputs.

Reads every ``*_by_budget.csv`` in a directory and draws one panel per
instance set: mean relative regret (%) after n evaluations, one line per
policy. Colours follow the policy, never its rank, and markers repeat the
identity for colour-blind and greyscale readers.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Fixed policy -> colour/marker assignment (categorical slots 1-6 in order).
STYLE = {
    "reuse": ("#257de0", "s"),
    "random": ("#f47230", "o"),
    "bo": ("#00b894", "^"),
    "bo_warm": ("#f2a600", "D"),
    "bo_warm_rbf": ("#ee7fac", "v"),
    "bo_warm_cost": ("#008a17", "P"),
}
TEXT, GRID = "#3d3d3d", "#e6e6e6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?",
                        default=Path("experiments/evaluation/bo_replay"))
    parser.add_argument("--max-budget", type=int, default=15)
    parser.add_argument("--policies", nargs="+", default=list(STYLE))
    args = parser.parse_args()

    frames = [pd.read_csv(path) for path in sorted(args.directory.glob("*_by_budget.csv"))]
    data = pd.concat(frames)
    data = data.loc[data["policy"].isin(args.policies) & (data["budget"] <= args.max_budget)]
    sets = sorted(data["instance_set"].unique())
    columns = min(4, len(sets))
    rows = -(-len(sets) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.6 * rows + 0.6),
                                squeeze=False, sharex=True)
    plt.rcParams.update({"font.size": 9})
    for axis, name in zip(axes.flat, sets):
        subset = data.loc[data["instance_set"].eq(name)]
        for policy in args.policies:
            line = subset.loc[subset["policy"].eq(policy)].sort_values("budget")
            if line.empty:
                continue
            colour, marker = STYLE.get(policy, ("#6a4ce2", "x"))
            axis.plot(line["budget"], 100 * line["mean_relative_regret"], color=colour,
                      linewidth=2, marker=marker, markersize=4, markevery=2, label=policy)
        instances = int(subset["instances"].max())
        axis.set_title(f"{name} (n={instances})", fontsize=9, color=TEXT)
        # Symmetric log: linear below 0.1 %, so zero regret stays visible and
        # differences between warm-started policies are not flattened.
        axis.set_yscale("symlog", linthresh=0.1)
        axis.set_ylim(bottom=0)
        axis.set_yticks([0, 0.1, 1, 10, 100])
        axis.set_yticklabels(["0", "0.1", "1", "10", "100"])
        axis.grid(True, color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
        axis.tick_params(colors=TEXT, labelsize=8)
    for axis in axes.flat[len(sets):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("evaluations", color=TEXT)
    for axis in axes[:, 0]:
        axis.set_ylabel("mean relative regret (%)", color=TEXT)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.suptitle("Regret of the best pipeline found after n evaluations (replay, "
                    "leave-one-instance-out history; y axis symmetric log)",
                    y=0.99, fontsize=10, color=TEXT)
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
                  ncol=len(labels), frameon=False, fontsize=9, labelcolor=TEXT)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    output = args.directory / "regret_by_budget.png"
    figure.savefig(output, dpi=150)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

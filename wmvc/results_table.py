"""Collect every results/*/scores.json into one Markdown table (and optionally a bar chart).

    python -m wmvc.results_table --results results --chart docs/figures/scores.png
"""
import argparse
import glob
import json
import os

from .config import ALL_GAMES

SHORT = {"CarRacing-v3": "Normal", "CarRacingColor-v3": "Colour", "CarRacingBar-v3": "Bars", "CarRacingBlob-v3": "Blob"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--chart", default=None)
    args = parser.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(args.results, "*", "scores.json"))):
        with open(path) as handle:
            s = json.load(handle)
        rows.append((s["agent"], [s["games"].get(g, {}).get("mean") for g in ALL_GAMES]))
    print("| Agent | " + " | ".join(SHORT[g] for g in ALL_GAMES) + " |")
    print("|---|" + "---:|" * len(ALL_GAMES))
    for name, values in rows:
        print(f"| {name} | " + " | ".join("" if v is None else f"{v:.0f}" for v in values) + " |")
    if args.chart and rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        x, w = np.arange(len(ALL_GAMES)), 0.8 / len(rows)
        fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
        for i, (name, values) in enumerate(rows):
            ax.bar(x + (i - (len(rows) - 1) / 2) * w, [v or 0 for v in values], w, label=name)
        ax.set_xticks(x, [SHORT[g] for g in ALL_GAMES])
        ax.set_ylabel("Mean score (100 tracks)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(args.chart)


if __name__ == "__main__":
    main()

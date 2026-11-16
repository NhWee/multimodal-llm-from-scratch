"""Render the recorded real-video measurements as standalone scientific figures."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentation/assets/video-results"


def main():
    results = json.loads((ROOT / "advanced/results/video/results.json").read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont(str(ROOT / "slides/fonts/IBMPlexSans-Regular.ttf"))
    plt.rcParams.update({"font.family": "IBM Plex Sans", "font.size": 14,
                         "text.color": "#102A43", "axes.labelcolor": "#344E5C",
                         "xtick.color": "#344E5C", "ytick.color": "#344E5C",
                         "axes.edgecolor": "#B3CED3", "figure.facecolor": "#F7FAFC",
                         "axes.facecolor": "#F7FAFC", "savefig.facecolor": "#F7FAFC"})
    sampling = results["patch_projection"]["sampling"]
    fig, ax = plt.subplots(figsize=(7.4, 3.6), constrained_layout=True)
    heights = [x["token_count"] for x in sampling]
    bars = ax.bar(range(3), heights, color="#007D82", width=.56)
    ax.set_xticks(range(3), [f'{x["sample_fps"]} fps\n{x["frame_count"]} frames' for x in sampling])
    ax.set_ylabel("Patch tokens")
    ax.set_ylim(0, max(heights) * 1.18)
    ax.set_yticks([0, 2304, 4608, 9216])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DCE7E9", linewidth=.7)
    ax.set_axisbelow(True)
    ax.bar_label(bars, [f"{x:,}" for x in heights], padding=6, fontsize=16)
    fig.savefig(OUTPUT / "sampling-budget.png", dpi=170)
    fig.savefig(OUTPUT / "sampling-budget.svg")
    plt.close(fig)

    matrix = np.asarray(results["clip"]["frame_similarity"])
    fig, ax = plt.subplots(figsize=(5.6, 4.0), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("teal", ["#F7FAFC", "#007D82"])
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(4), ["0 s", "1 s", "2 s", "3 s"])
    ax.set_yticks(range(4), ["0 s", "1 s", "2 s", "3 s"])
    for row in range(4):
        for col in range(4):
            ax.text(col, row, f"{matrix[row,col]:.2f}", ha="center", va="center",
                    color="white" if matrix[row,col] > .6 else "#102A43", fontsize=17)
    fig.colorbar(im, ax=ax, label="Cosine similarity", ticks=[0, .5, 1], shrink=.86)
    fig.savefig(OUTPUT / "frame-similarity.png", dpi=170)
    fig.savefig(OUTPUT / "frame-similarity.svg")
    plt.close(fig)

    labels = results["clip"]["labels"]
    videos = results["clip"]["mean_frame_scores"]
    control = results["clip"]["control_scores"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.5), sharex=True, constrained_layout=True)
    xmax = max([*videos, *control]) + .06
    for ax, values, title in zip(axes, [videos, control], ["Cockatoo video (4-frame mean)", "Rocket photo (control)"]):
        best = int(np.argmax(values))
        bars = ax.barh(range(4), values, color=["#007D82" if i == best else "#BCD3E2" for i in range(4)], height=.58)
        ax.set_yticks(range(4), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Image–text cosine similarity")
        ax.set_title(title, fontsize=16, pad=16)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.bar_label(bars, [f"{x:.3f}" for x in values], padding=6, fontsize=14)
    fig.savefig(OUTPUT / "text-matching.png", dpi=170)
    fig.savefig(OUTPUT / "text-matching.svg")
    plt.close(fig)
    print("Rendered sampling-budget, frame-similarity and text-matching (PNG + SVG)")


if __name__ == "__main__":
    main()

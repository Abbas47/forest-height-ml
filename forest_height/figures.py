"""Draw the figures from the tables in results/.

    python -m forest_height.figures
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from .experiment import RESULTS
from .height_map import read

TESTS = {"Random footprints": ("#8A8A8A", "o"), "Unseen blocks": ("#1B7F5C", "s"),
         "New region": ("#C4581B", "D")}
STYLE = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
         "axes.titlelocation": "left", "axes.titlesize": 10, "savefig.dpi": 200}


def save(fig, name):
    fig.savefig(RESULTS / name, bbox_inches="tight")
    plt.close(fig)


def scores():
    table = pd.read_csv(RESULTS / "scores.csv")
    names = list(dict.fromkeys(table["model"]))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for shift, (test, (colour, marker)) in zip((-0.22, 0, 0.22), TESTS.items()):
        part = table[table["test"] == test].set_index("model")
        place = np.array([names.index(m) for m in part.index]) + shift
        ax.errorbar(part["rmse"], place, xerr=[part["rmse"] - part["rmse_low"], part["rmse_high"] - part["rmse"]],
                    fmt=marker, color=colour, ms=5, lw=1.2, label=test)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Typical error, RMSE (m). Bars: 95% range over blocks")
    ax.grid(axis="x", color="#E6E6E6", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(title="Tested on", loc="upper left", bbox_to_anchor=(1, 1), alignment="left")
    save(fig, "scores.png")


def by_height():
    table = pd.read_csv(RESULTS / "by_height.csv")
    names = list(dict.fromkeys(table["class"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(0, color="#444444", lw=0.8)
    for test, part in table.groupby("test", sort=False):
        colour, marker = TESTS[test]
        ax.plot([names.index(c) for c in part["class"]], part["bias"], marker=marker, color=colour, lw=1.4, label=test)
    ax.set_xticks(range(len(names)), names)
    ax.set_xlabel("Height measured by GEDI (m)")
    ax.set_ylabel("Predicted minus measured (m)")
    ax.legend(title="Tested on")
    save(fig, "by_height.png")


def local_data():
    table = pd.read_csv(RESULTS / "local_data.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    look = {"central + local": ("#C4581B", "D", "-", "Central India + local"), "local only": ("#3B5BA5", "o", "--", "Local only")}
    counts = sorted(table["local_blocks"].unique())
    for label, (colour, marker, line, words) in look.items():
        group = table[table["training"] == label].groupby("local_blocks")["rmse"]
        # Few blocks can hold too few footprints to train on: show only complete sets.
        middle = group.mean()[group.size() == table["repeat"].nunique()]
        low, high = group.min()[middle.index], group.max()[middle.index]
        place = [counts.index(c) for c in middle.index]
        ax.fill_between(place, low, high, color=colour, alpha=0.15, lw=0)
        ax.plot(place, middle, marker=marker, color=colour, ls=line, lw=1.4, label=words)
    ax.set_xticks(range(len(counts)), counts)
    ax.set_xlabel("Half-degree blocks of the new region added to the training")
    ax.set_ylabel("RMSE in the new region (m)")
    ax.legend(title="Trained on")
    save(fig, "local_data.png")


def height_map():
    table, shape, _ = read()
    with rasterio.open(RESULTS / "kanha_height.tif") as source:
        height = source.read(1)
    photo = np.stack([table[f"wet_{b}"].to_numpy().reshape(shape) for b in ("B4", "B3", "B2")], axis=-1)
    photo = np.clip(photo / 1500, 0, 1) ** 0.7
    other = table["eth_height"].where((table["tree"] == 1) & (table["eth_height"] >= 0)).to_numpy().reshape(shape)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    axes[0].imshow(photo)
    axes[0].set_title("Sentinel-2, Oct to Dec 2022")
    for ax, layer, title in ((axes[1], height, "This model, 2022"), (axes[2], other, "ETH Zurich map, 2020")):
        shown = ax.imshow(layer, cmap="viridis", vmin=0, vmax=35)
        ax.set_facecolor("#E4E4E4")
        ax.set_title(title)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(True)
    bar = shape[0] * 0.95
    axes[0].plot([20, 100], [bar, bar], color="white", lw=3)
    axes[0].text(60, bar - 12, "2 km", color="white", ha="center", va="bottom")
    fig.colorbar(shown, ax=axes[1:], label="Forest height (m). Grey: no tree cover", shrink=0.85)
    save(fig, "kanha_map.png")


def main():
    with plt.rc_context(STYLE):
        for draw in (scores, by_height, local_data, height_map):
            draw()


if __name__ == "__main__":
    main()

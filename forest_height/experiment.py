"""Run every comparison and save the tables in results/.

    python -m forest_height.experiment

Takes about 20 minutes on two processor cores.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, metrics, models

RESULTS = Path(__file__).resolve().parent.parent / "results"
BEST = "Gradient boosting"
LOCAL_BLOCKS = (0, 1, 2, 5, 10, 20)
REPEATS = 10


def cross_validate(table, kind, names, columns=None):
    """Heights predicted for each footprint by a model that did not train on its fold."""
    x, y = data.features(table), table[data.TARGET]
    x = x if columns is None else x[columns]
    out = {name: np.empty(len(table)) for name in names}
    for train, test in data.folds(table, kind):
        for name in names:
            model = models.fit(name, models.models()[name], x.iloc[train], y.iloc[train])
            out[name][test] = model.predict(x.iloc[test])
    return pd.DataFrame(out)


def score_rows(truth, guesses, blocks, test):
    return [{"test": test, "model": name, "n": len(truth), **metrics.scores(truth, guesses[name]),
             **metrics.block_interval(truth, guesses[name], blocks)} for name in guesses]


def published(table, test):
    """The ETH Zurich 2020 map at the same footprints. It is two years older, and it was
    itself trained on GEDI, so this shows its scale of error and is not a contest.
    Zeros are left out: in central India they come in whole patches of standing forest."""
    known = table[table["eth_height"] > 0]
    return score_rows(known[data.TARGET], {"ETH Zurich 2020 map": known["eth_height"]},
                      data.block_id(known), test)


def local_data(central, ghats, seed=0):
    """How the error in the new region falls as footprints from a few of its blocks are added."""
    blocks = data.block_id(ghats)
    names = np.array(sorted(blocks.unique()))
    x_c, y_c = data.features(central), central[data.TARGET]
    x_g, y_g = data.features(ghats), ghats[data.TARGET]
    rows = []
    for repeat in range(REPEATS):
        order = np.random.default_rng(seed + repeat).permutation(names)
        half = len(order) // 2
        test = blocks.isin(order[:half])
        for count in LOCAL_BLOCKS:
            extra = blocks.isin(order[half:half + count])
            for label, x, y in (("central + local", pd.concat([x_c, x_g[extra]], ignore_index=True),
                                 pd.concat([y_c, y_g[extra]], ignore_index=True)),
                                ("local only", x_g[extra], y_g[extra])):
                if len(x) < 100:
                    continue
                model = models.fit(BEST, models.models()[BEST], x, y)
                rows.append({"repeat": repeat, "local_blocks": count, "training": label,
                             **metrics.scores(y_g[test], model.predict(x_g[test]))})
    return pd.DataFrame(rows)


def input_groups(columns):
    radar = [c for c in columns if "_V" in c]
    terrain = ["elevation", "slope"]
    images = [c for c in columns if c not in radar + terrain]
    return {"Radar": radar, "Images": images, "Images, one season": [c for c in images if c.startswith("wet_")],
            "Images + radar": images + radar, "Images + radar + terrain": list(columns)}


def main():
    RESULTS.mkdir(exist_ok=True)
    central, ghats = data.load("central"), data.load("ghats")
    names = list(models.models())
    truth, blocks = central[data.TARGET], data.block_id(central)

    rows, kept = [], {}
    for kind, label in (("random", "Random footprints"), ("blocks", "Unseen blocks")):
        kept[kind] = cross_validate(central, kind, names)
        rows += score_rows(truth, kept[kind], blocks, label)
        print(label, "done", flush=True)
    rows += published(central, "Unseen blocks")

    x, y, x_new = data.features(central), truth, data.features(ghats)
    new = pd.DataFrame({name: models.fit(name, model, x, y).predict(x_new)
                        for name, model in models.models().items()})
    rows += score_rows(ghats[data.TARGET], new, data.block_id(ghats), "New region")
    rows += published(ghats, "New region")
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "scores.csv", index=False)
    print("New region done", flush=True)

    classes = [metrics.by_height(truth, kept["blocks"][BEST]).assign(test="Unseen blocks"),
               metrics.by_height(ghats[data.TARGET], new[BEST]).assign(test="New region")]
    pd.concat(classes).round(3).to_csv(RESULTS / "by_height.csv", index=False)

    rows = []
    for group, columns in input_groups(x.columns).items():
        guess = cross_validate(central, "blocks", [BEST], columns)
        found = score_rows(truth, guess, blocks, "Unseen blocks")
        for name in (BEST, "Ridge regression"):
            model = models.fit(name, models.models()[name], x[columns], y)
            found += score_rows(ghats[data.TARGET], {name: model.predict(x_new[columns])},
                                data.block_id(ghats), "New region")
        rows += [{**row, "inputs": group} for row in found]
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "inputs.csv", index=False)
    print("Inputs done", flush=True)

    local_data(central, ghats).round(3).to_csv(RESULTS / "local_data.csv", index=False)

    keep = central[["longitude", "latitude", data.TARGET]].assign(predicted=kept["blocks"][BEST], region="central")
    more = ghats[["longitude", "latitude", data.TARGET]].assign(predicted=new[BEST], region="ghats")
    pd.concat([keep, more]).round({"predicted": 2}).to_csv(RESULTS / "predictions.csv.gz", index=False)


if __name__ == "__main__":
    main()

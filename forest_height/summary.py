"""Extra tables worked out from the saved predictions, so they need no training.

    python -m forest_height.summary
"""
import pandas as pd

from . import data, metrics
from .experiment import RESULTS

FEWEST = 100  # blocks with fewer footprints have an unsteady average
TESTS = {"central": "Unseen blocks", "ghats": "New region"}


def main():
    saved = pd.read_csv(RESULTS / "predictions.csv.gz")
    averages, same = [], []
    for region, test in TESTS.items():
        table = data.load(region)
        table["predicted"] = saved.loc[saved["region"] == region, "predicted"].to_numpy()
        blocks = table.groupby(data.block_id(table)).agg(
            measured=("rh98", "mean"), predicted=("predicted", "mean"), n=("rh98", "size"))
        blocks = blocks[blocks["n"] >= FEWEST]
        averages.append({"test": test, "blocks": len(blocks),
                         **metrics.scores(blocks["measured"], blocks["predicted"])})
        known = table[table["eth_height"] > 0]
        for name, column in (("This model", "predicted"), ("ETH Zurich 2020 map", "eth_height")):
            same.append({"test": test, "map": name, "n": len(known),
                         "zero_share": (table["eth_height"] == 0).mean(),
                         **metrics.scores(known["rh98"], known[column])})
    pd.DataFrame(averages).round(3).to_csv(RESULTS / "block_means.csv", index=False)
    pd.DataFrame(same).round(3).to_csv(RESULTS / "same_footprints.csv", index=False)


if __name__ == "__main__":
    main()

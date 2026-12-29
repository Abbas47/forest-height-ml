"""Scores, with ranges that respect the grouping of footprints in blocks."""
import numpy as np
import pandas as pd


def scores(truth, guess):
    truth, guess = np.asarray(truth, float), np.asarray(guess, float)
    error = guess - truth
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "bias": float(error.mean()),
            "r2": float(1 - np.sum(error ** 2) / np.sum((truth - truth.mean()) ** 2))}


def block_interval(truth, guess, blocks, times=2000, seed=0):
    """95% ranges of RMSE and R2 from resampling whole blocks, not single footprints:
    neighbours are alike, so single footprints would make the ranges too narrow."""
    truth, guess = np.asarray(truth, float), np.asarray(guess, float)
    parts = pd.DataFrame({"b": np.asarray(blocks), "n": 1.0, "e2": (guess - truth) ** 2,
                          "y": truth, "y2": truth ** 2}).groupby("b").sum().to_numpy()
    rng = np.random.default_rng(seed)
    n, e2, y, y2 = parts[rng.integers(0, len(parts), (times, len(parts)))].sum(axis=1).T
    rmse, r2 = np.sqrt(e2 / n), 1 - e2 / (y2 - y ** 2 / n)
    return {"rmse_low": float(np.quantile(rmse, .025)), "rmse_high": float(np.quantile(rmse, .975)),
            "r2_low": float(np.quantile(r2, .025)), "r2_high": float(np.quantile(r2, .975))}


def by_height(truth, guess, edges=(0, 5, 10, 15, 20, 25, 30, 60)):
    """Error in each height class, where the average error hides the most."""
    table = pd.DataFrame({"truth": np.asarray(truth), "guess": np.asarray(guess)})
    table["class"] = pd.cut(table["truth"], edges, right=False)
    groups = table.assign(error=table["guess"] - table["truth"]).groupby("class", observed=True)
    out = groups.agg(n=("error", "size"), bias=("error", "mean"),
                     rmse=("error", lambda e: np.sqrt(np.mean(e ** 2)))).reset_index()
    out["class"] = [f"{int(c.left)} to {int(c.right)}" for c in out["class"]]
    return out

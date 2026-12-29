"""Load the footprints, build the model inputs and split them fairly."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

DATA = Path(__file__).resolve().parent.parent / "data"
TARGET = "rh98"
MIN_HEIGHT, MAX_HEIGHT = 0.0, 60.0
OPTICAL = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
SEASONS = ("wet", "dry")


def load(region):
    """Footprints of one region ("central" or "ghats") with a plausible height."""
    table = pd.read_csv(DATA / f"{region}.csv.gz")
    return table[table[TARGET].between(MIN_HEIGHT, MAX_HEIGHT)].reset_index(drop=True)


def _ratio(a, b):
    total = a + b
    return (a - b) / total.where(total != 0)


def features(table):
    """Model inputs. Position, orbit and laser quality are left out on purpose:
    a model that sees them can memorise places instead of learning from the images."""
    out = {}
    for season in SEASONS:
        band = {b: table[f"{season}_{b}"] / 10000 for b in OPTICAL}
        out.update({f"{season}_{b}": v for b, v in band.items()})
        out[f"{season}_NDVI"] = _ratio(band["B8"], band["B4"])
        out[f"{season}_NDMI"] = _ratio(band["B8"], band["B11"])
        out[f"{season}_NBR"] = _ratio(band["B8"], band["B12"])
        out[f"{season}_NDRE"] = _ratio(band["B8"], band["B5"])
        out[f"{season}_VV"] = table[f"{season}_VV"]
        out[f"{season}_VH"] = table[f"{season}_VH"]
        out[f"{season}_VH_VV"] = table[f"{season}_VH"] - table[f"{season}_VV"]
    out["NDVI_drop"] = out["wet_NDVI"] - out["dry_NDVI"]
    out["elevation"] = table["elevation"]
    out["slope"] = table["slope"]
    return pd.DataFrame(out).fillna(0.0)


def block_id(table, size=0.5):
    """Name of the half-degree block (about 50 km) that each footprint lies in."""
    column = np.floor(table["longitude"] / size).astype(int)
    row = np.floor(table["latitude"] / size).astype(int)
    return column.astype(str) + "_" + row.astype(str)


def folds(table, kind, n=5, seed=0):
    """Train and test row numbers: "random" footprints or whole "blocks"."""
    if kind == "random":
        return list(KFold(n, shuffle=True, random_state=seed).split(table))
    if kind == "blocks":
        return list(GroupKFold(n, shuffle=True, random_state=seed)
                    .split(table, groups=block_id(table)))
    raise ValueError(kind)

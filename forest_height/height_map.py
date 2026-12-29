"""Map forest height in a 12 by 13 km part of Kanha Tiger Reserve.

    python -m forest_height.height_map

The model never trains on footprints from the block that holds the map.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from . import data, models
from .experiment import BEST, RESULTS

SOURCE = data.DATA / "kanha.tif"
MAP_BLOCK = "161_44"  # the half-degree block at 80.5 E, 22 N
RADAR = [f"{s}_{b}" for s in data.SEASONS for b in ("VV", "VH")]
OPTICAL = [f"{s}_{b}" for s in data.SEASONS for b in data.OPTICAL]
# Layers are stored as whole numbers: radar and slope x 100, elevation x 10.
LAYERS = OPTICAL + RADAR + ["slope", "elevation", "eth_height", "tree"]
SCALE = {**{name: 100 for name in RADAR + ["slope"]}, "elevation": 10}


def read(path=SOURCE):
    """Every layer as a flat table, one row for each 25 m pixel, and the image's shape."""
    with rasterio.open(path) as source:
        layers = source.read()
        profile = source.profile
    assert len(layers) == len(LAYERS)
    table = pd.DataFrame({name: layer.ravel() / SCALE.get(name, 1) for name, layer in zip(LAYERS, layers)})
    return table, layers.shape[1:], profile


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=RESULTS / "kanha_height.tif")
    args = parser.parse_args()
    central = data.load("central")
    central = central[data.block_id(central) != MAP_BLOCK]
    model = models.fit(BEST, models.models()[BEST], data.features(central), central[data.TARGET])
    table, shape, profile = read()
    height = model.predict(data.features(table)).astype("float32")
    height[table["tree"] != 1] = np.nan
    new = {k: profile[k] for k in ("driver", "crs", "transform", "width", "height")}
    with rasterio.open(args.out, "w", count=1, dtype="float32", nodata=np.nan,
                       compress="deflate", predictor=3, **new) as out:
        out.write(np.round(height.reshape(shape), 1), 1)
    print(f"mean {np.nanmean(height):.1f} m over {np.isfinite(height).mean():.0%} of the pixels")


if __name__ == "__main__":
    main()

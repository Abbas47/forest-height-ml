"""Collect GEDI laser heights and the satellite values at the same places.

    python -m forest_height.earth_engine --project YOUR_PROJECT

Works in half-degree blocks and saves each one, so a stopped run carries on
where it left off. Only small tables are downloaded, never the images.
"""
import argparse
import io
import urllib.request
from pathlib import Path

import pandas as pd

# The season with leaves on and dense GEDI coverage in India, and the dry season
# before it, when many central Indian trees have dropped their leaves.
WET = ("2022-10-01", "2023-01-01")
DRY = ("2022-03-01", "2022-05-16")
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
GEDI_BANDS = ["rh98", "rh50", "sensitivity", "beam", "orbit_number",
              "shot_number_within_beam", "solar_elevation", "leaf_off_flag"]
POWER_BEAMS = (5, 6, 8, 11)
BLOCK = 0.5
FRACTION = 0.3  # share of the good footprints that is kept
# west, south, east, north
REGIONS = {"central": (77.0, 21.0, 83.0, 24.0), "ghats": (74.5, 8.5, 77.5, 15.5)}


def blocks(region):
    """South-west corners of the half-degree blocks of a region."""
    west, south, east, north = REGIONS[region]
    columns = round((east - west) / BLOCK)
    rows = round((north - south) / BLOCK)
    return [(west + i * BLOCK, south + j * BLOCK) for i in range(columns) for j in range(rows)]


def utm_zone(west):
    """GEDI's grid in Earth Engine is in UTM; the study areas lie in zones 43 and 44."""
    return 43 if west < 78 else 44


def gedi(ee):
    """GEDI heights that pass the quality rules, on their own 25 m grid."""
    def good(image):
        beam = image.select("beam")
        power = beam.eq(POWER_BEAMS[0])
        for number in POWER_BEAMS[1:]:
            power = power.Or(beam.eq(number))
        ground = image.select("elev_lowestmode").subtract(image.select("digital_elevation_model"))
        keep = (image.select("quality_flag").eq(1)
                .And(image.select("degrade_flag").eq(0))
                .And(image.select("sensitivity").gte(0.95))
                .And(power).And(ground.abs().lt(50)))
        return image.select(GEDI_BANDS).toDouble().updateMask(keep)
    return (ee.ImageCollection("LARSE/GEDI/GEDI02_A_002_MONTHLY")
            .filterDate(*WET).map(good).mosaic())


def sentinel2(ee, dates, tag):
    """Median of the cloud-free Sentinel-2 views of a season."""
    clear = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(*dates)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
            .linkCollection(clear, ["cs_cdf"])
            .map(lambda i: i.updateMask(i.select("cs_cdf").gte(0.6)).select(S2_BANDS))
            .median().rename([f"{tag}_{b}" for b in S2_BANDS]))


def sentinel1(ee, dates, tag):
    """Median Sentinel-1 radar backscatter of a season, in decibels."""
    return (ee.ImageCollection("COPERNICUS/S1_GRD").filterDate(*dates)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VV", "VH"]).median().rename([f"{tag}_VV", f"{tag}_VH"]))


def predictors(ee):
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
    ground = dem.mosaic().setDefaultProjection(ee.Image(dem.first()).projection())
    return ee.Image.cat([
        sentinel2(ee, WET, "wet"), sentinel2(ee, DRY, "dry"),
        sentinel1(ee, WET, "wet"), sentinel1(ee, DRY, "dry"),
        ground.rename("elevation"), ee.Terrain.slope(ground).rename("slope")]).toFloat()


def trees(ee):
    """Pixels that ESA WorldCover 2021 maps as tree cover."""
    return ee.ImageCollection("ESA/WorldCover/v200").first().eq(10)


def published_height(ee):
    """ETH Zurich's global height map for 2020 (Lang et al. 2023), -1 where it is empty."""
    return (ee.Image("users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1")
            .rename("eth_height").toFloat().unmask(-1))


def block_table(ee, west, south, fraction=FRACTION):
    """One row for each kept GEDI footprint in a block."""
    laser = gedi(ee)
    image = (predictors(ee).addBands(published_height(ee)).addBands(laser)
             .addBands(ee.Image.pixelLonLat()).updateMask(trees(ee))
             .updateMask(laser.select("rh98").mask())
             .updateMask(ee.Image.random(7).lt(fraction)))
    grid = ee.Projection(f"EPSG:326{utm_zone(west)}", [25, 0, 0, 0, -25, 0])
    box = ee.Geometry.Rectangle([west, south, west + BLOCK, south + BLOCK], None, False)
    return image.sample(region=box, projection=grid, dropNulls=True, tileScale=4)


SHOT = ["orbit_number", "beam", "shot_number_within_beam"]
WHOLE = SHOT + ["leaf_off_flag", "eth_height"]
DECIMALS = {"elevation": 1, "slope": 2, "rh98": 2, "rh50": 2, "sensitivity": 4,
            "solar_elevation": 1, "latitude": 6, "longitude": 6}


def tidy(table):
    """Drop repeated shots, sort by place and round to a sensible number of decimals."""
    table = table.drop_duplicates(SHOT).sort_values(["longitude", "latitude"])
    images = {c: 2 for c in table if c.startswith(("wet_", "dry_"))}
    return table.round({**DECIMALS, **images}).astype({c: int for c in WHOLE})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project", required=True, help="your Google Earth Engine project")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    import ee
    ee.Initialize(project=args.project)
    parts = args.out / "blocks"
    parts.mkdir(parents=True, exist_ok=True)
    for region in REGIONS:
        tables = []
        for west, south in blocks(region):
            path = parts / f"{region}_{west}_{south}.csv"
            if not path.exists():
                link = block_table(ee, west, south).getDownloadURL("CSV")
                partial = path.with_suffix(".part")
                partial.write_bytes(urllib.request.urlopen(link, timeout=900).read())
                partial.rename(path)
                print(path.name, flush=True)
            text = path.read_text().strip()
            if "\n" in text:  # blocks that hold only sea come back empty
                tables.append(pd.read_csv(io.StringIO(text)).drop(columns=["system:index", ".geo"]))
        tidy(pd.concat(tables, ignore_index=True)).to_csv(args.out / f"{region}.csv.gz", index=False)


if __name__ == "__main__":
    main()

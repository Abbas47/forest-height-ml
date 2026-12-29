# Forest height from space

How tall is a forest, worked out from free satellite images? NASA's GEDI laser on the International Space Station
measured tree height at scattered spots 25 m wide. This project teaches a model to predict those heights from
Sentinel-1 radar and Sentinel-2 images, and then asks a harder question: **does it still work in a forest it has
never seen?**

It trains on 58,096 laser footprints in central India (the Satpura and Kanha forests) and is tested in south-west
India (the Western Ghats and the land around them).

![Satellite photo, predicted forest height and a published map for part of Kanha](results/kanha_map.png)

*Part of Kanha, 12 by 13 km. The model did not train on this half-degree block. At the 180 laser footprints inside
the map its typical error is 4.4 m.*

## Results

| Tested on | Typical error (RMSE) | R² |
|---|---|---|
| Random footprints, central India | 4.7 m | 0.42 |
| Blocks of about 50 km that it never saw, central India | 4.8 m | 0.39 |
| A new region, south-west India | 7.8 m | 0.23 |

These are for gradient boosting, the best of five models in central India. Always guessing the average height gives
6.2 m in unseen blocks and 9.3 m in the new region.

![Error of each model in the three tests](results/scores.png)

- **A model that works at home can fail elsewhere.** The error grows from 4.8 m to 7.8 m in the new region, where the
  trees are taller and more of them stay green all year.
- **The simplest model travels as well as any.** Ridge regression is the weakest real model at home (5.0 m), yet
  reaches 7.6 m in the new region. The ranges overlap, so this is no proof that it is better there.
- **More data can hurt.** Adding dry-season images lowers the error at home (5.3 to 5.1 m, images alone) and raises it in
  the new region (8.2 to 10.0 m). A likely reason: many trees in central India drop their leaves in the dry season
  and most in the Western Ghats do not, so the model learns a sign that means something else there.
- **Averages are better than single spots.** Averaged over half-degree blocks, the error in central India is 1.6 m
  (R² 0.72, 68 blocks), and 3.4 m in the new region (R² 0.42, 43 blocks).
- **Radar adds a little and terrain a little more.** See [`results/inputs.csv`](results/inputs.csv).

### Tall trees are the weak point

![Error by height class](results/by_height.png)

The model pulls every forest towards the average: it adds 6 to 8 m to the shortest trees and takes 12 to 14 m off
those above 30 m. That matters for carbon, because tall trees hold a large share of it. Optical images and Sentinel-1 stop
changing much once the canopy closes, so this is a known limit of these satellites and not only of this model.

### How much local data is needed?

![Error as local data is added](results/local_data.png)

Adding footprints from 20 blocks of the new region lowers the error from 7.7 to 6.9 m. With that much local data, the
central Indian footprints hardly help any more. Lines show the mean of 10 random draws, shading the lowest and highest.

### Compared with a published map

ETH Zurich's global map for 2020 [2], at the same footprints:

| | This model | ETH Zurich map |
|---|---|---|
| Central India, unseen blocks | 4.8 m | 7.8 m |
| South-west India, new region | 7.8 m | 7.1 m |

The global map does better in the region that this model never saw. Read the table with care: the map is two years
older, has 10 m pixels, and was itself trained on GEDI. In central India it shows a height of zero at 27% of the
footprints, in whole patches where GEDI measures standing forest. Those are left out here.

## How it works

| | |
|---|---|
| Heights | GEDI L2A version 2, `rh98`, October to December 2022. Power beams, quality flag 1, sensitivity at least 0.95, ground within 50 m of the terrain model |
| Images | Sentinel-2 surface reflectance, median of the cloud-free views, October to December and March to mid-May 2022 |
| Radar | Sentinel-1 VV and VH, median of the same seasons |
| Terrain | Copernicus 30 m elevation and slope |
| Where | Pixels that ESA WorldCover 2021 maps as tree cover; 30% of the good footprints, at random |

Three choices keep the test fair:

1. **Whole blocks are held out.** Neighbouring footprints look alike, so testing on random ones is too kind. Here the
   difference turned out small (4.7 against 4.8 m).
2. **The model never sees position, orbit or laser quality.** It could use them to memorise places.
3. **Error ranges come from resampling blocks,** not single footprints, which would make them too narrow.

## Run it

```bash
pip install '.[dev]'
python -m pytest
python -m forest_height.experiment   # all comparisons, about 15 minutes on two cores
python -m forest_height.summary      # block averages and the comparison with the ETH map
python -m forest_height.height_map   # the Kanha map
python -m forest_height.figures
```

The footprints are in `data/`, so none of this needs an account. To collect them again, or for another region, use a
Google Earth Engine project:

```bash
python -m forest_height.earth_engine --project YOUR_PROJECT --out new_data
```

The data here was collected with the same request in Earth Engine's browser editor. The Python version was checked to
build an equivalent request, but the download part of that script has not been run.

## Limits

- GEDI is itself an estimate, with errors of a few metres on steep slopes and about 10 m in position. There were no
  field or airborne measurements to check against.
- One season, one pair of regions. Another pair could give another answer.
- The model settings were chosen by hand and not tuned.

## Data and references

1. GEDI L2A: Dubayah, R. et al., NASA Land Processes Distributed Active Archive Center.
2. Lang, N., Jetz, W., Schindler, K. and Wegner, J. D. (2023). A high-resolution canopy height model of the Earth.
   *Nature Ecology & Evolution*, [doi:10.1038/s41559-023-02206-6](https://doi.org/10.1038/s41559-023-02206-6). The map is CC BY 4.0.
3. Contains modified Copernicus Sentinel data (2022). ESA WorldCover 2021 is CC BY 4.0.

## Provenance

This repository began in 2022 as three regression notebooks. This version was rebuilt with AI assistance.

## License

MIT, see [LICENSE](LICENSE). The data keeps the terms of its providers.

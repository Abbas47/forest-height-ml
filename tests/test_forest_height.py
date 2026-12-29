import numpy as np
import pandas as pd
import pytest

from forest_height import data, earth_engine, metrics, models


@pytest.fixture
def table():
    rng = np.random.default_rng(1)
    n = 600
    out = pd.DataFrame({f"{s}_{b}": rng.uniform(200, 4000, n) for s in data.SEASONS for b in data.OPTICAL})
    for s in data.SEASONS:
        out[f"{s}_VV"], out[f"{s}_VH"] = rng.normal(-9, 2, n), rng.normal(-15, 2, n)
    out["elevation"], out["slope"] = rng.uniform(100, 900, n), rng.uniform(0, 30, n)
    out["longitude"], out["latitude"] = rng.uniform(77, 80, n), rng.uniform(21, 24, n)
    out["orbit_number"], out["eth_height"] = 1, 20
    out["rh98"] = 5 + out["wet_B8"] / 400 + rng.normal(0, 1, n)
    return out


def test_inputs_leave_out_position_laser_and_other_maps(table):
    names = set(data.features(table).columns)
    assert not names & {"longitude", "latitude", "orbit_number", "eth_height", "rh98", "rh50", "sensitivity"}


def test_ndvi_and_empty_pixels(table):
    table.loc[0, ["wet_B8", "wet_B4"]] = [3000, 1000]
    table.loc[1, ["wet_B8", "wet_B4"]] = [0, 0]
    x = data.features(table)
    assert x.loc[0, "wet_NDVI"] == pytest.approx(0.5)
    assert x.loc[1, "wet_NDVI"] == 0 and np.isfinite(x.to_numpy()).all()


def test_block_folds_never_share_a_block(table):
    blocks = data.block_id(table)
    tested = []
    for train, test in data.folds(table, "blocks"):
        assert not set(blocks.iloc[train]) & set(blocks.iloc[test])
        tested += list(test)
    assert sorted(tested) == list(range(len(table)))


def test_random_folds_do_share_blocks(table):
    blocks = data.block_id(table)
    train, test = data.folds(table, "random")[0]
    assert set(blocks.iloc[train]) & set(blocks.iloc[test])


def test_scores_by_hand():
    s = metrics.scores([10, 20, 30], [12, 20, 26])
    assert s["rmse"] == pytest.approx(np.sqrt(20 / 3))
    assert s["mae"] == pytest.approx(2) and s["bias"] == pytest.approx(-2 / 3)
    assert s["r2"] == pytest.approx(1 - 20 / 200)


def test_block_interval_holds_the_score_and_is_wider_than_single_rows():
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(20), 50)
    truth = rng.normal(15, 5, 1000)
    guess = truth + np.repeat(rng.normal(0, 3, 20), 50) + rng.normal(0, 1, 1000)
    rmse = metrics.scores(truth, guess)["rmse"]
    grouped = metrics.block_interval(truth, guess, blocks)
    single = metrics.block_interval(truth, guess, np.arange(1000))
    assert grouped["rmse_low"] < rmse < grouped["rmse_high"]
    assert grouped["rmse_high"] - grouped["rmse_low"] > 2 * (single["rmse_high"] - single["rmse_low"])


def test_height_classes():
    out = metrics.by_height([2, 3, 40], [4, 5, 30])
    assert list(out["class"]) == ["0 to 5", "30 to 60"]
    assert list(out["n"]) == [2, 1] and list(out["bias"]) == [2, -10]


def test_models_learn_and_scaling_uses_training_rows_only(table):
    x, y = data.features(table), table["rh98"]
    for name, model in models.models().items():
        fitted = models.fit(name, model, x[:400], y[:400])
        r2 = metrics.scores(y[400:], fitted.predict(x[400:]))["r2"]
        assert (abs(r2) < 0.1) if name == "Mean height" else (r2 > 0.3), name
        if name == "Ridge regression":
            np.testing.assert_allclose(fitted[0].mean_, x[:400].mean())


def test_regions_do_not_overlap_and_blocks_fill_them():
    central, ghats = (set(earth_engine.blocks(r)) for r in ("central", "ghats"))
    assert len(central) == 72 and len(ghats) == 84 and not central & ghats
    assert earth_engine.utm_zone(77.5) == 43 and earth_engine.utm_zone(78) == 44

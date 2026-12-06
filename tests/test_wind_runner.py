"""The diagnostic wind and the thermal indices in a whole run (runner.run)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.met import prepare_forcing, read_met  # noqa: E402
from raymrt.rasters import read_domain  # noqa: E402
from raymrt.runner import Settings, run  # noqa: E402
from test_io import CRS, _scene_files  # noqa: E402

FAST = dict(n_theta=4, n_phi=8, n_mu=8, n_phi_pedestrian=16, spinup_days=0, output_hours=[4, 15],
            timezone="America/Phoenix", wind_resolution=1.0, wind_model="diagnostic")


def _met(path, direction=True):
    times = pd.date_range("2020-08-18 00:30", periods=24, freq="h")
    hours = np.arange(24) + 0.5
    table = pd.DataFrame({"time": times.strftime("%Y-%m-%d %H:%M"), "ta": 32 + 7 * np.sin(np.pi * (hours - 9) / 12),
                          "rh": 25.0, "wind": 3.0,
                          "kdown": np.clip(1000 * np.sin(np.pi * (hours - 5.5) / 14), 0, None)})
    if direction:
        table["wd"] = np.where(hours < 12, 270.0, 281.25)             # a table direction, then half way to the next
    table.to_csv(path, index=False)
    return read_met(path, "America/Phoenix")


def test_wind_direction_is_read_and_turned_onto_the_grid(tmp_path):
    forcing = prepare_forcing(_met(tmp_path / "met.csv"), 33.45, -112.07, azimuth_offset=1.5)
    assert forcing.wind_direction.iloc[0] == 270.0 and forcing.wind_direction_grid.iloc[0] == 271.5
    assert "wind_direction_grid" not in prepare_forcing(_met(tmp_path / "met2.csv", False), 33.45, -112.07)


def test_run_with_the_diagnostic_wind_and_indices(tmp_path):
    dsm, dem, trees, cover = _scene_files(tmp_path)
    domain = read_domain(dsm, dem, trees, land_cover=cover)
    forcing = prepare_forcing(_met(tmp_path / "met.csv"), 33.45, -112.07)
    lines = []
    result = run(domain, forcing, Settings(**FAST), tmp_path / "out", cache_dir=tmp_path / "cache", log=lines.append,
                 points=np.array([[400002.5, 3699972.5]]))
    assert any("wind: 2 of 16 directions needed, 2 solved" in line for line in lines)     # 270 and 292.5 only
    assert len(list((tmp_path / "cache").glob("wind_*_d*of16.npz"))) == 2
    wind = result["maps"]["wind"][1]
    upstream, lee = wind[25, 3], wind[15, 20]            # west of the block (the wind comes from the west); behind it
    assert np.isnan(wind[15, 15]) and 0.5 < upstream < 3.0 and lee < 0.7 * upstream
    for name in ("utci", "pet", "set", "wbgt"):
        values = result["maps"][name][1]
        assert np.isfinite(values[25, 3]) and np.isnan(values[15, 15])
        with rasterio.open(tmp_path / "out" / f"{name}.tif") as raster:
            assert raster.count == 2 and raster.crs.to_string() == CRS
    afternoon, night = result["maps"]["utci"][1], result["maps"]["utci"][0]
    assert 30 < np.nanmean(afternoon) < 60 and np.nanmean(night) < np.nanmean(afternoon) - 5
    assert np.nanmean(result["maps"]["wbgt"][1]) < np.nanmean(result["maps"]["tmrt"][1])
    assert {"wind", "utci", "pet", "set", "wbgt"} <= set(result["points"].columns)
    used = pd.read_csv(tmp_path / "out" / "forcing_used.csv")
    assert {"heat_index", "humidex", "wind_at_surfaces", "heat_flux"} <= set(used.columns)
    assert used.heat_flux.iloc[14] > 50 > used.heat_flux.iloc[3]          # the ground heats the air by day

    # a second run takes the wind from the cache; gusts raise the daytime wind only
    lines = []
    gusty = run(domain, forcing, Settings(**FAST, wind_gusts=True), None, cache_dir=tmp_path / "cache",
                log=lines.append)
    assert any("2 of 16 directions needed, 0 solved" in line for line in lines)
    assert gusty["maps"]["wind"][1][25, 3] > upstream + 0.1
    assert np.nanmean(gusty["maps"]["tsurf"][1]) < np.nanmean(result["maps"]["tsurf"][1])


def test_run_falls_back_to_the_canyon_wind(tmp_path):
    dsm, dem, trees, cover = _scene_files(tmp_path)
    domain = read_domain(dsm, dem, trees, land_cover=cover)
    forcing = prepare_forcing(_met(tmp_path / "met.csv", direction=False), 33.45, -112.07)
    lines = []
    result = run(domain, forcing, Settings(**{**FAST, "indices": ["utci"]}), None, log=lines.append)
    assert any("no wind direction" in line for line in lines)
    wind = result["maps"]["wind"][1]
    assert np.nanstd(wind) < 1e-6 and 0 < np.nanmean(wind) < 3.0          # one value for the whole domain
    assert set(result["maps"]) == {"tmrt", "kdown", "kup", "ldown", "lup", "lside", "sunlit", "wind", "utci", "tsurf"}

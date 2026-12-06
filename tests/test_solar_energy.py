"""Sunshine and solar energy maps (raymrt/solar_energy.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.met import prepare_forcing  # noqa: E402
from raymrt.rasters import read_domain  # noqa: E402
from raymrt.runner import Settings, run  # noqa: E402
from raymrt.solar_energy import SUNSHINE_THRESHOLD  # noqa: E402
from test_io import _scene_files  # noqa: E402
from test_wind_runner import FAST, _met  # noqa: E402


def test_open_ground_gets_the_global_shortwave_and_the_day_length(tmp_path):
    dsm, dem, trees, cover = _scene_files(tmp_path)
    domain = read_domain(dsm, dem, trees, land_cover=cover)
    forcing = prepare_forcing(_met(tmp_path / "met.csv"), 33.45, -112.07)
    result = run(domain, forcing, Settings(**{**FAST, "indices": [], "wind_model": "teb"}), tmp_path / "out",
                 log=lambda *_: None)
    maps, summary = result["solar"]
    for name in ("insolation", "sunshine_hours", "facade_insolation", "pv_roof", "pv_facade"):
        assert (tmp_path / "out" / f"{name}.tif").exists()
    # open ground, away from the block and the tree: the global shortwave of the forcing (plus a little reflection)
    kdown = (forcing.kdown.clip(lower=0) / 1000.0).sum()
    assert 0.98 * kdown < maps["insolation"][27, 27] < 1.10 * kdown
    hours = float((forcing.direct_normal >= SUNSHINE_THRESHOLD).sum())
    assert abs(maps["sunshine_hours"][27, 27] - hours) < 0.5
    assert maps["sunshine_hours"][4, 4] < 0.8 * hours                 # under the tree
    assert maps["sunshine_hours"][15, 20] < maps["sunshine_hours"][27, 27]     # east of the block: afternoon shade
    # roof: PV between 12 and 20 % of the insolation (efficiency x PR, less the heat loss); walls only on the block
    roof = maps["pv_roof"][15, 15] / maps["insolation"][15, 15]
    assert 0.12 < roof < 0.20 and np.isnan(maps["pv_roof"][27, 27])
    assert np.isfinite(maps["facade_area"][15, 12]) and np.isnan(maps["facade_area"][27, 27])
    assert maps["facade_insolation"][15, 12] < maps["insolation"][15, 15]       # a vertical wall gets less
    assert 1.0 < summary["roof_specific_yield_kwh_per_kwp"] < 9.0               # one August day in Phoenix

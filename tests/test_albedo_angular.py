"""Albedo of the direct beam depending on the sun's altitude (Settings.albedo_angular)."""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.geometry import Scene  # noqa: E402
from raymrt.model import SurfaceModel  # noqa: E402
from raymrt.met import prepare_forcing  # noqa: E402
from raymrt.rasters import read_domain  # noqa: E402
from raymrt.runner import Settings, run  # noqa: E402
from test_io import _scene_files  # noqa: E402
from test_wind_runner import FAST, _met  # noqa: E402


def _flat(d):
    scene = Scene(np.zeros((12, 12)), res=1.0)
    return scene, SurfaceModel(scene, 4, 8, albedo={"ground": 0.3}, albedo_angular=d, albedo_reference_cosine=0.9)


def test_flat_ground_reflects_the_formula_and_energy_balances():
    for altitude in (70.0, 30.0):
        reflected = []
        for d in (0.0, 0.4):
            scene, model = _flat(d)
            model.step(600.0, altitude, 180.0, 800.0, 100.0, 30.0, 400.0)
            sw = model.fluxes
            centre = 6 * 12 + 6
            incident = float(sw["shortwave_incident"][centre])
            absorbed = float(sw["shortwave_absorbed"][centre])
            reflected.append(incident - absorbed)
        beam = 800.0 * math.sin(math.radians(altitude))
        factor = (1 + 0.8 * 0.9) / (1 + 0.8 * math.sin(math.radians(altitude)))
        assert abs(reflected[0] - 0.3 * (beam + 100.0)) < 1.0
        assert abs(reflected[1] - (0.3 * factor * beam + 0.3 * 100.0)) < 1.0
    assert factor > 1.15                                             # a low sun: more reflection


def test_off_by_default_and_a_low_sun_raises_kup(tmp_path):
    dsm, dem, trees, cover = _scene_files(tmp_path)
    domain = read_domain(dsm, dem, trees)
    forcing = prepare_forcing(_met(tmp_path / "met.csv"), 33.45, -112.07)
    base = dict(FAST, indices=[], wind_model="teb", solar_maps=False)
    plain = run(domain, forcing, Settings(**base), None, log=lambda *_: None)["maps"]
    angular = run(domain, forcing, Settings(**base, albedo_angular=0.4), None, log=lambda *_: None)["maps"]
    assert np.isnan(plain["kup"][0]).sum() == np.isnan(angular["kup"][0]).sum()
    assert np.allclose(plain["kup"][0], angular["kup"][0], equal_nan=True)           # night: nothing changes
    assert np.nanmean(angular["kup"][1]) > np.nanmean(plain["kup"][1])               # 15:30, sun at about 45 deg
    assert np.nanmean(angular["tsurf"][1]) < np.nanmean(plain["tsurf"][1])

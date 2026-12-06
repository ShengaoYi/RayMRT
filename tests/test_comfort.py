"""Thermal indices: against pythermalcomfort where it is installed, against
values computed with it otherwise, and physical checks of the globe and the
natural wet bulb."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt import comfort  # noqa: E402

# ta, tmrt, wind at the body, rh -> UTCI (10 m wind = 1.5 x), PET (35 y, 75 kg, 1.75 m, standing), SET* (1.2 met, 0.5 clo)
# from pythermalcomfort 3.4.4 (utci, pet_steady, set_tmp), 2026-12-05
CASES = np.array([[20.0, 20.0, 0.5, 50.0], [30.0, 60.0, 1.0, 40.0], [40.0, 70.0, 2.0, 15.0],
                  [35.0, 35.0, 0.3, 70.0], [5.0, 25.0, 4.0, 60.0], [42.0, 45.0, 1.5, 10.0]])


REFERENCE = {"utci": [19.676, 36.952, 46.187, 40.256, -3.124, 41.978], "pet": [17.68, 39.81, 47.97, 39.67, 1.06, 40.32],
             "set": [17.232, 33.847, 36.277, 36.523, -4.226, 32.806]}


def _samples(n=300, seed=3):
    r = np.random.default_rng(seed)
    ta = r.uniform(5, 45, n)
    return ta, ta + r.uniform(-5, 40, n), r.uniform(0.05, 6, n), r.uniform(8, 95, n)


def test_utci_pet_set_against_pythermalcomfort():
    models = pytest.importorskip("pythermalcomfort.models")
    ta, tr, v, rh = _samples()
    ref = models.utci(ta, tr, np.clip(3 * v, 0.5, 17), rh, limit_inputs=False, round_output=False).utci
    assert np.abs(comfort.utci(ta, tr, 3 * v, rh) - ref).max() < 1e-9
    ref = np.array([models.pet_steady(tdb=a, tr=b, v=c, rh=d, met=80 / 58.2, clo=0.9, position="standing", age=35,
                                      weight=75, height=1.75).pet for a, b, c, d in zip(ta, tr, v, rh)])
    assert np.abs(comfort.pet(ta, tr, v, rh) - ref).max() < 0.02          # the reference is rounded to 0.01
    ref = models.set_tmp(tdb=ta, tr=tr, v=v, rh=rh, met=1.2, clo=0.5, limit_inputs=False, round_output=False).set
    assert np.abs(comfort.set_star(ta, tr, v, rh) - ref).max() < 0.01
    warm = ta > 27
    ref = models.heat_index_rothfusz(ta, rh, round_output=False, limit_inputs=False).hi
    assert np.median(np.abs(comfort.heat_index(ta, rh) - ref)[warm]) < 0.01     # they differ only by the NWS adjustments
    assert np.abs(comfort.humidex(ta, rh) - models.humidex(ta, rh, round_output=False).humidex).max() < 1e-9


def test_reference_values():
    ta, tr, v, rh = CASES.T
    assert np.allclose(comfort.utci(ta, tr, 1.5 * v, rh), REFERENCE["utci"], atol=0.01)
    assert np.allclose(comfort.pet(ta, tr, v, rh), REFERENCE["pet"], atol=0.02)
    assert np.allclose(comfort.set_star(ta, tr, v, rh), REFERENCE["set"], atol=0.02)


def test_indices_respond_the_right_way_and_keep_shape():
    ta, tr, v, rh = np.full((4, 5), 32.0), np.full((4, 5), 55.0), np.full((4, 5), 1.0), 30.0
    for index in (lambda *a: comfort.utci(a[0], a[1], comfort.wind_at_10m(a[2]), a[3]), comfort.pet, comfort.set_star):
        base = index(ta, tr, v, rh)
        assert base.shape == (4, 5) and np.isfinite(base).all()
        assert (index(ta, tr + 10, v, rh) > base).all()                    # more radiation: hotter
        assert (index(ta, tr, v + 2, rh) < base).all()                     # more wind at 32 deg C: cooler
        assert (index(ta, tr, v, rh + 40) > base).all()                    # more humid: hotter
    with_gap = tr.copy()
    with_gap[0, 0] = np.nan
    assert np.isnan(comfort.pet(ta, with_gap, v, rh)[0, 0]) and np.isfinite(comfort.pet(ta, with_gap, v, rh)[1:]).all()
    assert abs(comfort.wind_at_10m(1.0, 1.1) - np.log(1000) / np.log(110)) < 1e-12
    assert comfort.utci_class(np.array([20.0, 30.0, 40.0, 50.0])).tolist() == [5, 6, 8, 9]


def test_globe_wet_bulb_and_wbgt():
    # no radiative excess: the globe is at air temperature; saturated air: the wet bulb too
    assert abs(comfort.globe_temperature(30.0, 30.0, 1.0) - 30.0) < 1e-6
    assert abs(comfort.natural_wet_bulb(25.0, 25.0, 2.0, 100.0) - 25.0) < 0.02
    # the globe balance holds, and wind pulls the globe towards the air
    tg = comfort.globe_temperature(30.0, 60.0, np.array([0.5, 1.0, 4.0]))
    assert (np.diff(tg) < 0).all() and (tg > 30).all() and (tg < 60).all()
    # ISO 7726: Tmrt from the globe temperature (forced convection, 0.15 m, emissivity 0.95) gives the input back
    back = ((tg + 273.15) ** 4 + 6.3 / 5.67e-8 * np.array([0.5, 1.0, 4.0]) ** 0.6 / (0.95 * 0.15 ** 0.4) * (tg - 30.0)) ** 0.25
    assert np.abs(back - 273.15 - 60.0).max() < 0.05
    # shaded and ventilated the natural wet bulb is close to the psychrometric one (Stull 2011: 22.3 deg C)
    assert abs(comfort.natural_wet_bulb(30.0, 30.0, 3.0, 50.0) - 22.3) < 1.0
    sun = comfort.natural_wet_bulb(30.0, 55.0, 1.0, 50.0)
    shade = comfort.natural_wet_bulb(30.0, 30.0, 1.0, 50.0)
    assert 0.2 < sun - shade < 4.0
    assert 24.0 < comfort.wbgt(30.0, comfort.globe_temperature(30.0, 30.0, 1.0), shade) < 26.0
    assert abs(comfort.heat_index(32.2, 60.0) - 37.6) < 0.5              # NWS chart: 90 F, 60 % -> 100 F
    assert abs(comfort.humidex(30.0, 70.0) - 41.0) < 0.6                 # Environment Canada table

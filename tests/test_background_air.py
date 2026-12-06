"""Background air temperature: a station inside the city, or a heat island offset (raymrt/met.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.met import from_station, heat_island, prepare_forcing, read_met, vapour_pressure  # noqa: E402
from test_io import _met_csv  # noqa: E402


def test_station_replaces_air_temperature_and_keeps_the_rest(tmp_path):
    _met_csv(tmp_path / "met.csv")
    met = read_met(tmp_path / "met.csv", "America/Phoenix")
    times = pd.date_range("2020-08-18 00:00", periods=49, freq="30min")            # half-hourly, local
    pd.DataFrame({"Time": times.strftime("%Y-%m-%d %H:%M"), "Tair": 35.0 + np.arange(49) * 0.1}).to_csv(
        tmp_path / "station.csv", index=False)
    out = from_station(met, tmp_path / "station.csv", "America/Phoenix")
    assert np.allclose(out.ta, 35.0 + 0.1 * (2 * np.arange(24) + 1))              # :30 of every hour, interpolated
    assert np.allclose(vapour_pressure(out.ta, out.rh), vapour_pressure(met.ta, met.rh))
    assert (out.kdown == met.kdown).all() and (out.wind == met.wind).all() and (out.ta_input == met.ta).all()
    with_rh = pd.DataFrame({"time": times.strftime("%Y-%m-%d %H:%M"), "ta": 30.0, "rh": 40.0})
    assert np.allclose(from_station(met, with_rh, "America/Phoenix").rh, 40.0)
    with pytest.raises(ValueError, match="cover"):
        from_station(met, with_rh.iloc[:20], "America/Phoenix")
    with pytest.raises(ValueError, match="gaps"):
        from_station(met, with_rh.drop(index=range(10, 20)), "America/Phoenix")


def test_heat_island_is_large_at_night_and_small_at_noon(tmp_path):
    _met_csv(tmp_path / "met.csv")
    met = read_met(tmp_path / "met.csv", "America/Phoenix")
    out = heat_island(met, 33.45, -112.07, night=3.0, day=0.5)
    local = (out.time.dt.tz_convert("America/Phoenix").dt.hour).to_numpy()
    assert np.allclose(out.heat_island[local == 2], 3.0) and np.allclose(out.heat_island[local == 12], 0.5)
    assert 0.5 < out.heat_island[local == 6].iloc[0] < 3.0                     # morning transition
    assert (out.rh <= met.rh + 1e-9).all()                                        # warmer, same vapour: drier
    forcing = prepare_forcing(out, 33.45, -112.07)
    plain = prepare_forcing(met, 33.45, -112.07)
    assert (forcing.sky_longwave[local == 2] > plain.sky_longwave[local == 2]).all()   # warmer sky at night
    hourly = heat_island(met, 33.45, -112.07, night=list(range(24)))
    assert np.allclose(hourly.ta - met.ta, hourly.time.dt.hour)                  # list: by UTC hour

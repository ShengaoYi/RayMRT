"""Meteorological forcing: read a time series, add the sun, split the global
radiation and estimate the sky longwave when they are not measured.

Input (CSV, one row per time step, regular steps):
  time     local or UTC time; naive times are in ``timezone``
  ta       air temperature (deg C)
  rh       relative humidity (%)
  wind     wind speed (m s-1) at ``wind_height`` (given to the runner)
  wind_direction   direction the wind comes from (deg from true north), optional;
                   needed by the diagnostic wind model (without it the runner
                   uses the TEB canyon wind)
  kdown    global horizontal shortwave (W m-2)              } either kdown,
  kdir     direct normal shortwave (W m-2)                   } or kdir and kdiff
  kdiff    diffuse horizontal shortwave (W m-2)              } or kdown and kdiff (or all three)
  ldown    downward longwave (W m-2), optional

Values are averages over the step. ``time_label`` says whether the time stamp
marks the start, centre or end of the step; the sun is placed at the centre.

Splitting (only when kdir/kdiff are missing): Reindl et al. (1990), the
version with air temperature and humidity (as SOLWEIG). Sky longwave (only
when ldown is missing): clear-sky emissivity of Prata (1996) with the cloud
fraction of Crawford and Duchon (1999) from the daytime clearness; at night
the cloud fraction of the last daytime step is kept (as SOLWEIG).

Background air temperature: forcing from outside the city (ERA5) misses the
urban heat island (about 4 K before dawn on the COPE days). ``from_station``
takes ta (and rh) from a station inside the city; ``heat_island`` adds a
night / day offset. Use either on the read_met table before prepare_forcing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .solar import extraterrestrial, solar_position

SIGMA = 5.67051e-8
ALIASES = {"ta": ["ta", "tair", "t_air", "air_temperature", "td"], "rh": ["rh", "relative_humidity"],
           "wind": ["wind", "ws", "wind_speed", "u"],
           "wind_direction": ["wind_direction", "wd", "wdir", "wind_dir", "winddir"], "kdown": ["kdown", "kdn", "ghi", "global"],
           "kdir": ["kdir", "dni", "direct_normal"], "kdiff": ["kdiff", "dhi", "diffuse", "diffuse_horizontal"],
           "ldown": ["ldown", "ldn", "lwdown", "sky_longwave"], "time": ["time", "datetime", "timestamp", "date"]}
MIN_ALTITUDE = 2.0        # deg: below this all shortwave counts as diffuse (direct normal from a tiny sin would blow up)


def read_met(path, timezone=None):
    """Forcing table with columns time (UTC), ta, rh, wind and the radiation
    columns given. ``timezone``: e.g. "America/Phoenix" or "Etc/GMT+7" for
    naive times (None: UTC)."""
    raw = pd.read_csv(path)
    lower = {c.lower().strip(): c for c in raw.columns}
    out = pd.DataFrame()
    for name, options in ALIASES.items():
        found = next((lower[o] for o in options if o in lower), None)
        if found is not None:
            out[name] = raw[found]
    missing = {"time", "ta", "rh", "wind"} - set(out)
    if missing:
        raise ValueError(f"met file needs columns {sorted(missing)} (or one of their aliases {ALIASES})")
    if "kdown" not in out and not {"kdir", "kdiff"} <= set(out):
        raise ValueError("met file needs kdown, or kdir and kdiff (or kdown and kdiff)")
    times = pd.to_datetime(out["time"])
    if times.dt.tz is None:
        times = times.dt.tz_localize(timezone or "UTC")
    out["time"] = times.dt.tz_convert("UTC")
    return out.sort_values("time").reset_index(drop=True)


def diffuse_fraction(kdown, altitude, ta, rh, distance=1.0):
    """Diffuse share of the global shortwave: Reindl et al. (1990), with air
    temperature (deg C) and relative humidity (%)."""
    kdown, sin_alt = np.asarray(kdown, float), np.sin(np.radians(np.maximum(altitude, 0.0)))
    top = extraterrestrial(distance) * sin_alt
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(top > 0, kdown / top, 0.0)
    kt = np.clip(np.nan_to_num(kt), 0.0, 1.0)
    phi = np.asarray(rh, float) / 100.0
    low = np.minimum(1.0 - 0.232 * kt + 0.0239 * sin_alt - 0.000682 * ta + 0.0195 * phi, 1.0)
    mid = np.clip(1.329 - 1.716 * kt + 0.267 * sin_alt - 0.00357 * ta + 0.106 * phi, 0.1, 0.97)
    high = np.maximum(0.426 * kt - 0.256 * sin_alt + 0.00349 * ta + 0.0734 * phi, 0.1)
    return np.where(kt <= 0.3, low, np.where(kt < 0.78, mid, high))


def clear_sky_global(altitude, distance=1.0, elevation=0.0):
    """Clear-sky global horizontal shortwave (W m-2): beam of Meinel and
    Meinel (1976) with the altitude correction of Laue (1970), diffuse 10 %
    of the beam (an approximation; only used for the cloud fraction)."""
    alt = np.asarray(altitude, float)
    sin_alt = np.sin(np.radians(np.maximum(alt, 0.0)))
    with np.errstate(divide="ignore"):
        air_mass = np.where(alt > 0, 1.0 / np.maximum(sin_alt, 1e-3), np.inf)
    h = elevation / 1000.0
    beam = extraterrestrial(distance) * ((1 - 0.14 * h) * 0.7 ** (air_mass ** 0.678) + 0.14 * h)
    return np.where(alt > 0, 1.1 * beam * sin_alt, 0.0)


def vapour_pressure(ta, rh):
    """Water vapour pressure (hPa), Buck (1981) over water."""
    return np.asarray(rh, float) / 100.0 * 6.1121 * np.exp(17.502 * np.asarray(ta, float) / (240.97 + np.asarray(ta, float)))


def clear_sky_emissivity(ta, rh):
    """Prata (1996)."""
    w = 46.5 * vapour_pressure(ta, rh) / (np.asarray(ta, float) + 273.15)
    return 1 - (1 + w) * np.exp(-np.sqrt(1.2 + 3 * w))


def cloud_fraction(kdown, altitude, distance=1.0, elevation=0.0, min_altitude=10.0):
    """Crawford and Duchon (1999): 1 - kdown / clear-sky kdown in daytime
    (sun above ``min_altitude``); other steps keep the last daytime value
    (the first daytime value before the first day; 0 when there is none)."""
    clear = clear_sky_global(altitude, distance, elevation)
    day = (np.asarray(altitude) > min_altitude) & (clear > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(day, np.clip(1 - np.asarray(kdown, float) / clear, 0.0, 1.0), np.nan)
    series = pd.Series(value).ffill().bfill().fillna(0.0)
    return series.to_numpy()


def prepare_forcing(met, latitude, longitude, azimuth_offset=0.0, time_label="center", elevation=0.0):
    """Forcing for the surface model: per step the sun (altitude, azimuth on
    the raster grid: true azimuth + ``azimuth_offset``), direct normal and
    diffuse horizontal shortwave, sky longwave, ta, rh, wind and the step
    length dt (s). ``time_label``: "start", "center" or "end" of the step."""
    out = met.copy().reset_index(drop=True)
    steps = out["time"].diff().dropna().dt.total_seconds().to_numpy()
    if len(steps) == 0 or np.ptp(steps) > 1.0:
        raise ValueError("the met file needs at least two rows at regular steps")
    dt = float(steps[0])
    shift = {"start": 0.5, "center": 0.0, "end": -0.5}[time_label] * dt
    out["time_center"] = out["time"] + pd.Timedelta(seconds=shift)
    sun = solar_position(out["time_center"], latitude, longitude)
    out["altitude"], out["distance"] = sun["altitude"], sun["distance"]
    out["azimuth"] = (sun["azimuth"] + azimuth_offset) % 360.0
    out["dt"] = dt
    low = out.altitude < MIN_ALTITUDE
    if {"kdir", "kdiff"} <= set(out):
        out["direct_normal"], out["diffuse"] = out.kdir.clip(lower=0), out.kdiff.clip(lower=0)
        out.loc[low, "diffuse"] = out.diffuse[low] + out.direct_normal[low] * np.sin(np.radians(out.altitude[low].clip(lower=0)))
        out.loc[low, "direct_normal"] = 0.0
        if "kdown" not in out:
            out["kdown"] = out.direct_normal * np.sin(np.radians(out.altitude.clip(lower=0))) + out.diffuse
    elif "kdiff" in out:                  # measured global and diffuse: the beam from their difference
        sin_alt = np.sin(np.radians(np.maximum(out.altitude, MIN_ALTITUDE)))
        kdown, diffuse = out.kdown.clip(lower=0), out.kdiff.clip(lower=0)
        beam = (kdown - diffuse).clip(lower=0)
        direct = np.minimum(np.where(low, 0.0, beam / sin_alt), extraterrestrial(out.distance))
        out["direct_normal"] = direct
        out["diffuse"] = kdown - direct * np.where(low, 0.0, sin_alt)
    else:
        kdown = out.kdown.clip(lower=0).to_numpy()
        fraction = diffuse_fraction(kdown, out.altitude, out.ta, out.rh, out.distance)
        sin_alt = np.sin(np.radians(np.maximum(out.altitude, MIN_ALTITUDE)))
        direct = np.where(low, 0.0, (1 - fraction) * kdown / sin_alt)
        direct = np.minimum(direct, extraterrestrial(out.distance))
        out["direct_normal"] = direct
        out["diffuse"] = kdown - direct * np.where(low, 0.0, sin_alt)
    out.loc[out.altitude <= 0, ["direct_normal", "diffuse"]] = 0.0
    if "ldown" in out and out.ldown.notna().all():
        out["sky_longwave"] = out.ldown
        out["sky_longwave_source"] = "measured"
    else:
        clouds = cloud_fraction(out.kdown, out.altitude, out.distance, elevation)
        emissivity = clouds + (1 - clouds) * clear_sky_emissivity(out.ta, out.rh)
        estimate = emissivity * SIGMA * (out.ta + 273.15) ** 4
        out["sky_longwave"] = out.ldown.fillna(pd.Series(estimate)) if "ldown" in out else estimate
        out["cloud_fraction"] = clouds
        out["sky_longwave_source"] = "estimated"
    out["day_of_year"] = out["time_center"].dt.dayofyear
    if "wind_direction" in out:                    # on the raster grid, as the sun's azimuth
        out["wind_direction_grid"] = (out["wind_direction"] + azimuth_offset) % 360.0
    return out


# =============================================================================
# Background air temperature (air temperature plan, stage 0: docs/air_temperature_plan_CN.md)
# =============================================================================
def _saturation_hpa(ta):
    ta = np.asarray(ta, float)
    return 6.1121 * np.exp(17.502 * ta / (240.97 + ta))


def _retemper(met, new_ta, new_rh=None):
    """Replace ta; without a new rh the vapour pressure is kept (warmer air, lower rh)."""
    out = met.copy()
    if new_rh is None:
        e = vapour_pressure(out.ta, out.rh)
        new_rh = np.clip(100.0 * e / _saturation_hpa(new_ta), 1.0, 100.0)
    out["ta_input"], out["rh_input"] = out.ta, out.rh
    out["ta"], out["rh"] = np.asarray(new_ta, float), np.asarray(new_rh, float)
    return out


def from_station(met, station, timezone=None, max_gap_hours=2.0):
    """Air temperature (and humidity, when the station has it) from a station
    inside the city instead of the forcing's (e.g. ERA5, which has no urban
    heat island); radiation and wind stay as they are. ``station``: CSV path
    or table with time, ta and optionally rh (aliases as read_met; naive
    times in ``timezone``). Interpolated in time onto the forcing's steps;
    gaps longer than ``max_gap_hours`` raise."""
    if isinstance(station, pd.DataFrame):
        table = station.copy()
        table["time"] = pd.to_datetime(table["time"])
        if table.time.dt.tz is None:
            table["time"] = table.time.dt.tz_localize(timezone or "UTC")
        table["time"] = table.time.dt.tz_convert("UTC")
    else:
        raw = pd.read_csv(station)
        lower = {c.lower().strip(): c for c in raw.columns}
        table = pd.DataFrame()
        for name in ("time", "ta", "rh"):
            found = next((lower[o] for o in ALIASES[name] if o in lower), None)
            if found is not None:
                table[name] = raw[found]
        if not {"time", "ta"} <= set(table):
            raise ValueError("the station file needs time and ta")
        times = pd.to_datetime(table["time"])
        table["time"] = (times.dt.tz_localize(timezone or "UTC") if times.dt.tz is None else times).dt.tz_convert("UTC")
    table = table.dropna(subset=["ta"]).sort_values("time")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")                  # hours since 1970, whatever the time unit
    x = ((table.time - epoch) / pd.Timedelta(hours=1)).to_numpy(float)
    target = ((met.time - epoch) / pd.Timedelta(hours=1)).to_numpy(float)
    if target.min() < x.min() - 1e-9 or target.max() > x.max() + 1e-9:
        raise ValueError("the station series does not cover the forcing's period")
    after = np.searchsorted(x, target)
    gap = x[np.clip(after, 0, len(x) - 1)] - x[np.clip(after - 1, 0, len(x) - 1)]
    exact = np.isin(target, x)
    if np.any((gap > max_gap_hours) & ~exact):
        raise ValueError(f"the station series has gaps longer than {max_gap_hours} h in the forcing's period")
    ta = np.interp(target, x, table.ta.to_numpy(float))
    rh = np.interp(target, x, table.rh.to_numpy(float)) if "rh" in table and table.rh.notna().all() else None
    return _retemper(met, ta, rh)


def heat_island(met, latitude, longitude, night=3.0, day=0.5, time_label="center", full_night_altitude=-6.0,
                full_day_altitude=30.0):
    """Add an urban heat island to an air temperature from outside the city
    (ERA5): ``night`` K while the sun is below ``full_night_altitude``,
    ``day`` K once it is above ``full_day_altitude``, linear in the sun's
    altitude in between (evening and morning transitions); the vapour
    pressure is kept. Either a number for night and day, or ``night`` a list
    of 24 offsets by hour of the step's centre in UTC (then ``day`` is unused)."""
    steps = met["time"].diff().dropna().dt.total_seconds()
    dt = float(steps.iloc[0]) if len(steps) else 3600.0
    shift = {"start": 0.5, "center": 0.0, "end": -0.5}[time_label] * dt
    centre = met["time"] + pd.Timedelta(seconds=shift)
    if np.ndim(night):
        if len(night) != 24:
            raise ValueError("a list of heat island offsets needs 24 values (by UTC hour)")
        offset = np.asarray(night, float)[centre.dt.hour.to_numpy()]
    else:
        altitude = solar_position(centre, latitude, longitude)["altitude"]
        share = np.clip((full_day_altitude - altitude) / (full_day_altitude - full_night_altitude), 0.0, 1.0)
        offset = day + (night - day) * share
    out = _retemper(met, met.ta.to_numpy(float) + offset)
    out["heat_island"] = offset
    return out

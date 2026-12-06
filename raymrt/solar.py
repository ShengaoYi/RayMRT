"""Solar position for real dates (NOAA solar calculator, after Meeus 1998).

Accurate to about 0.01 deg in 1800-2100 for latitudes within +-72 deg, which
is far below the angle of one raster cell seen from a few metres. Altitude
includes the NOAA atmospheric refraction. Azimuth is clockwise from true
north; ``grid_convergence`` gives the angle to add for a projected raster
whose columns point to grid north (rays.sun_direction takes the azimuth
from the raster's north, -y).

``raymrt.sun`` (day of year and solar hour) stays for the verification
cases only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SOLAR_CONSTANT = 1361.0          # W m-2 (Kopp and Lean 2011)


def _julian_century(times_utc):
    times = pd.DatetimeIndex(pd.to_datetime(times_utc, utc=True))
    days = (times - pd.Timestamp("2000-01-01 12:00", tz="UTC")) / pd.Timedelta(days=1)
    return np.asarray(days, dtype=float) / 36525.0, times


def solar_position(times_utc, latitude, longitude):
    """Sun altitude and azimuth (deg) and Earth-Sun distance (AU) at
    ``times_utc`` (anything pandas reads as times; naive times are taken as
    UTC). Returns a dict of numpy arrays: altitude (refraction included),
    altitude_geometric, azimuth, declination, equation_of_time (min),
    distance."""
    jc, times = _julian_century(times_utc)
    rad, deg = np.radians, np.degrees
    mean_long = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    anomaly = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    eccentricity = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    centre = (np.sin(rad(anomaly)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
              + np.sin(rad(2 * anomaly)) * (0.019993 - 0.000101 * jc) + np.sin(rad(3 * anomaly)) * 0.000289)
    true_long = mean_long + centre
    true_anomaly = anomaly + centre
    distance = 1.000001018 * (1 - eccentricity ** 2) / (1 + eccentricity * np.cos(rad(true_anomaly)))
    omega = 125.04 - 1934.136 * jc
    apparent_long = true_long - 0.00569 - 0.00478 * np.sin(rad(omega))
    mean_obliquity = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    obliquity = mean_obliquity + 0.00256 * np.cos(rad(omega))
    declination = deg(np.arcsin(np.sin(rad(obliquity)) * np.sin(rad(apparent_long))))
    y = np.tan(rad(obliquity / 2)) ** 2
    l0, m = rad(mean_long), rad(anomaly)
    equation_of_time = 4 * deg(y * np.sin(2 * l0) - 2 * eccentricity * np.sin(m)
                               + 4 * eccentricity * y * np.sin(m) * np.cos(2 * l0)
                               - 0.5 * y ** 2 * np.sin(4 * l0) - 1.25 * eccentricity ** 2 * np.sin(2 * m))
    minutes = np.asarray(times.hour * 60 + times.minute + times.second / 60 + times.microsecond / 6e7, dtype=float)
    true_solar_time = (minutes + equation_of_time + 4 * longitude) % 1440.0
    hour_angle = true_solar_time / 4 - 180.0
    lat, dec = rad(latitude), rad(declination)
    cos_zenith = np.clip(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(rad(hour_angle)), -1, 1)
    zenith = np.arccos(cos_zenith)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_az = (np.sin(lat) * np.cos(zenith) - np.sin(dec)) / (np.cos(lat) * np.sin(zenith))
    az = deg(np.arccos(np.clip(np.nan_to_num(cos_az), -1, 1)))
    azimuth = np.where(hour_angle > 0, (az + 180) % 360, (540 - az) % 360)
    altitude = 90 - deg(zenith)
    return {"altitude": altitude + refraction(altitude), "altitude_geometric": altitude, "azimuth": azimuth,
            "declination": declination, "equation_of_time": equation_of_time, "distance": distance}


def refraction(altitude):
    """NOAA approximation of atmospheric refraction (deg) at geometric altitude (deg)."""
    e = np.asarray(altitude, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.tan(np.radians(e))
        out = np.where(e > 85, 0.0,
                       np.where(e > 5, 58.1 / t - 0.07 / t ** 3 + 0.000086 / t ** 5,
                                np.where(e > -0.575, 1735 + e * (-518.2 + e * (103.4 + e * (-12.79 + e * 0.711))),
                                         -20.772 / t)))
    return out / 3600.0


def extraterrestrial(distance):
    """Normal irradiance above the atmosphere (W m-2) at Earth-Sun ``distance`` (AU)."""
    return SOLAR_CONSTANT / np.asarray(distance, dtype=float) ** 2


def grid_convergence(crs, x, y):
    """Grid bearing (deg, clockwise from the raster's grid north) of true
    north at projected point (x, y) of ``crs``: add it to a true azimuth to
    get the azimuth on the grid. 0 for a geographic CRS. Measured by
    projecting a short piece of the meridian through the point."""
    from rasterio.crs import CRS
    from rasterio.warp import transform
    crs = CRS.from_user_input(crs)
    if crs.is_geographic:
        return 0.0
    lon, lat = to_lonlat(crs, x, y)
    xs, ys = transform("EPSG:4326", crs, [lon, lon], [lat - 0.001, lat + 0.001])
    return math.degrees(math.atan2(xs[1] - xs[0], ys[1] - ys[0]))


def to_lonlat(crs, x, y):
    """Longitude and latitude (deg) of projected point (x, y)."""
    from rasterio.warp import transform
    lon, lat = transform(crs, "EPSG:4326", [x], [y])
    return lon[0], lat[0]

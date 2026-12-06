"""Simple solar position (declination from the day of year, no equation of
time or refraction): enough for verification runs, where the model and the
reference share the same sun. Replace by a full algorithm for real dates."""

from __future__ import annotations

import math


def sun_position(day_of_year, solar_hour, latitude_deg):
    """Altitude and azimuth (degrees, azimuth clockwise from north) at the
    local solar time ``solar_hour`` (12 = solar noon)."""
    lat = math.radians(latitude_deg)
    dec = math.radians(23.45) * math.sin(2 * math.pi * (284 + day_of_year) / 365.0)
    omega = math.radians(15.0 * (solar_hour - 12.0))
    east = -math.cos(dec) * math.sin(omega)
    north = math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(omega)
    up = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(omega)
    return math.degrees(math.asin(max(-1.0, min(1.0, up)))), math.degrees(math.atan2(east, north)) % 360.0

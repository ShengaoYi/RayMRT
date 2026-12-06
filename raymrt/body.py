"""Radiation absorbed by a person and mean radiant temperature.

Fluxes come as arrays (points, 7): the irradiance of six sensors facing
[up, down, north, east, south, west] (so column 0 is the flux from above,
"Kdown" or "Ldown"), and in column 6 the sphere mean (integral of the
radiance over all directions divided by 4, the flux per unit surface of a
small sphere). The direct beam is kept apart from the diffuse and reflected
shortwave, so that the body models can treat it differently:

"six"       the six sensor fluxes, direct beam included, weighted 0.06 (up,
            down) and 0.22 (lateral): what six-directional radiometers
            (e.g. MaRTy) give for a standing person;
"cylinder"  SOLWEIG's standing person: lateral sensors without the direct
            beam, which is added as 0.28 * I * cos(altitude);
"sphere"    a small sphere (equal weight to all directions).
"""

from __future__ import annotations

import math

import numpy as np

SBC = 5.67051e-8
F_UP, F_SIDE, F_CYL = 0.06, 0.22, 0.28
SENSORS = ("up", "down", "north", "east", "south", "west")
# unit normals in model coordinates (x east, y south, z up)
SENSOR_NORMALS = np.array([[0, 0, 1], [0, 0, -1], [0, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]], dtype=float)


def sun_vector(altitude, azimuth):
    alt, az = math.radians(altitude), math.radians(azimuth)
    return np.array([math.cos(alt) * math.sin(az), -math.cos(alt) * math.cos(az), math.sin(alt)])


def direct_on_sensors(direct_normal, altitude, azimuth, sunlit):
    """Direct-beam irradiance of the six sensors and of the sphere: (points, 7)."""
    sunlit = np.asarray(sunlit, float)
    out = np.zeros((sunlit.size, 7))
    if altitude > 0 and direct_normal > 0:
        cosines = np.clip(SENSOR_NORMALS @ sun_vector(altitude, azimuth), 0.0, None)
        out[:, :6] = direct_normal * sunlit[:, None] * cosines[None, :]
        out[:, 6] = direct_normal * sunlit / 4.0
    return out


def absorbed(k_diffuse, longwave, direct_normal, altitude, azimuth, sunlit, body="six", abs_k=0.7, abs_l=0.97):
    """Radiation absorbed per unit body surface (W m-2) for every point."""
    k_diffuse, longwave, sunlit = np.asarray(k_diffuse), np.asarray(longwave), np.asarray(sunlit, float)
    direct = direct_on_sensors(direct_normal, altitude, azimuth, sunlit)
    box = lambda f: F_UP * (f[:, 0] + f[:, 1]) + F_SIDE * f[:, 2:6].sum(axis=1)
    if body == "six":
        k = box(k_diffuse + direct)
    elif body == "cylinder":
        beam = direct_normal * math.cos(math.radians(altitude)) * sunlit if altitude > 0 else 0.0 * sunlit
        k = box(k_diffuse) + F_UP * direct[:, 0] + F_CYL * beam
    elif body == "sphere":
        return abs_k * (k_diffuse[:, 6] + direct[:, 6]) + abs_l * longwave[:, 6]
    else:
        raise ValueError("body must be 'six', 'cylinder' or 'sphere'")
    return abs_k * k + abs_l * box(longwave)


def mean_radiant_temperature(k_diffuse, longwave, direct_normal, altitude, azimuth, sunlit, body="six", abs_k=0.7,
                             abs_l=0.97):
    """Mean radiant temperature (deg C) for every point."""
    s = absorbed(k_diffuse, longwave, direct_normal, altitude, azimuth, sunlit, body, abs_k, abs_l)
    return (s / (abs_l * SBC)) ** 0.25 - 273.15

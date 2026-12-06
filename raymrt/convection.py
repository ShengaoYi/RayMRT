# Copied unchanged on 2026-12-04 from the authors' SOLWEIG surface energy balance code (convection.py)
"""Convective heat transfer coefficient of walls and ground.

    h = 5.8 + 4.1 U            (Juerges / McAdams flat-plate formula, W m-2 K-1)

U is the wind speed near the surfaces, i.e. inside the street canyon. When
only a reference wind above the city is available (weather station, ERA5),
it is brought down to the canyon as in the Town Energy Balance scheme (TEB;
Masson 2000; SURFEX v8.1 scientific documentation, Le Moigne 2018, section
"Wind inside the canyon", Eq. 3.24):

    U_top = (2 / pi) * ln((h/3) / z0) / ln((dz + h/3) / z0) * U_ref
    U_can = U_top * exp(-h / (4 w))

h: building height, w: canyon width (h/w: canyon aspect ratio), dz: height of
the reference wind above the roofs, z0 = h / 10 (roughness length of the
town); the displacement height is 2h/3. The factor 2/pi averages the
along-canyon wind over all directions; U_can is taken at half the canyon
height. TEB itself uses the Rowley formula (11.8 + 4.2 U_can) for walls; only
its canyon wind is used here.

``urban_morphology`` gives h and h/w of a tile from its DSM in the way TEB
defines them for a neighbourhood: h is the plan-area mean building height,
h/w = lambda_w / (2 (1 - lambda_p)) with lambda_p the building plan-area
fraction and lambda_w the wall area per unit plan area.
"""

from __future__ import annotations

import math

import numpy as np


def jurges(wind):
    """Convective coefficient (W m-2 K-1) for the canyon wind ``wind`` (m s-1)."""
    return 5.8 + 4.1 * np.maximum(np.asarray(wind, dtype=float), 0.0)


def teb_canyon_wind(wind_ref, height_above_roofs, building_height, aspect_ratio):
    """Wind at half canyon height from a reference wind ``height_above_roofs``
    metres above the roofs (TEB, SURFEX documentation Eq. 3.24)."""
    h = float(building_height)
    if h <= 0:
        raise ValueError("building_height must be positive")
    if height_above_roofs <= 0:
        raise ValueError("the reference wind must be above the roofs (height_above_roofs > 0)")
    z0 = h / 10.0
    top = (2.0 / math.pi) * math.log((h / 3.0) / z0) / math.log((height_above_roofs + h / 3.0) / z0)
    return np.asarray(wind_ref, dtype=float) * top * math.exp(-float(aspect_ratio) / 4.0)


def urban_morphology(dsm, dem, resolution, building_threshold=2.0, mask=None):
    """Plan-area fraction, mean building height and canyon aspect ratio h/w
    of a DSM (numpy arrays, metres). ``mask``: cells to include (default all).

    Wall area: height steps between neighbouring cells along rows and columns
    where at least one side is a building, times the cell size."""
    height = np.nan_to_num(np.asarray(dsm, float) - np.asarray(dem, float))
    height = np.where(height >= building_threshold, height, 0.0)
    inside = np.ones_like(height, bool) if mask is None else np.asarray(mask, bool)
    area = inside.sum() * resolution ** 2
    built = (height > 0) & inside
    lambda_p = built.sum() * resolution ** 2 / area
    if lambda_p == 0:
        raise ValueError("no buildings in the area")
    mean_height = float(height[built].mean())
    wall = 0.0
    for axis in (0, 1):
        step = np.abs(np.diff(height, axis=axis))
        both = np.minimum(np.take(inside, range(inside.shape[axis] - 1), axis=axis),
                          np.take(inside, range(1, inside.shape[axis]), axis=axis))
        wall += float((step * both).sum()) * resolution
    lambda_w = wall / area
    aspect = lambda_w / (2.0 * max(1.0 - lambda_p, 1e-6))
    return {"lambda_p": float(lambda_p), "lambda_w": float(lambda_w), "building_height": mean_height,
            "aspect_ratio": float(aspect)}

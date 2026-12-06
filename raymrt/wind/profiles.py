"""Approach-flow profiles, urban morphology and uniform initial fields.

Wind direction is meteorological: the direction the wind comes FROM, in
degrees clockwise from north (270 = westerly, blowing towards +x). With the
raster convention (+y = south):

    u (towards +x, east)  = -S sin(direction)
    v (towards +y, south) = +S cos(direction)

A profile is a callable S(z) that also carries the reference wind
(``v_ref`` at ``z_ref``), which the rooftop zones use (URock REF_HEIGHT = 2).

Profiles (URock, InitWindField.getVerticalProfile):
    power: S = V_ref (z / z_ref)^p, p = 0.12 z0 + 0.18 by default (Matzarakis & Endler 2009)
    log:   S = V_ref ln((z - d) / z0) / ln((z_ref - d) / z0)
    urban: below the mean building height H_r, S = S_log(H_r) exp(a (z / H_r - 1)),
           a = 9.6 lambda_f (Macdonald 2000); above, the log profile (Cionco 1972)
"""

from __future__ import annotations

import math

import numpy as np
import torch


class Profile:
    """A wind profile S(z) with its reference wind."""

    def __init__(self, fn, v_ref, z_ref, name=""):
        self.fn, self.v_ref, self.z_ref, self.name = fn, float(v_ref), float(z_ref), name

    def __call__(self, z):
        return self.fn(np.asarray(z, float))


def components(direction_deg):
    """(u, v) of a unit wind from ``direction_deg`` in grid axes."""
    a = math.radians(direction_deg)
    return -math.sin(a), math.cos(a)


def power_law(speed_ref, z_ref, exponent=None, z0=None):
    """S(z) = S_ref (z / z_ref)^p; p from z0 when not given (URock)."""
    p = (0.12 * z0 + 0.18) if exponent is None else exponent
    return Profile(lambda z: speed_ref * np.power(np.maximum(z, 1e-6) / z_ref, p), speed_ref, z_ref, "power")


def log_law(speed_ref, z_ref, z0, d=0.0):
    """Neutral log profile through S_ref at z_ref; 0 below d + z0."""
    def f(z):
        return speed_ref * np.log(np.maximum(z - d, z0) / z0) / math.log((z_ref - d) / z0)
    return Profile(f, speed_ref, z_ref, "log")


def urban_law(speed_ref, z_ref, z0, d, mean_height, lambda_f):
    """Exponential inside the canopy, log above (URock "urban" profile).
    The two parts meet at z = H_r (both equal the log value there)."""
    h, a = float(mean_height), 9.6 * float(lambda_f)
    if h - d <= z0:
        raise ValueError("urban profile needs H_r - d > z0")
    top = speed_ref * math.log((h - d) / z0) / math.log((z_ref - d) / z0)

    def f(z):
        inside = top * np.exp(a * (z / h - 1.0))
        above = speed_ref * np.log(np.maximum(z - d, z0) / z0) / math.log((z_ref - d) / z0)
        return np.where(z < h, inside, above)
    return Profile(f, speed_ref, z_ref, "urban")


def uniform(speed):
    return Profile(lambda z: np.full_like(np.asarray(z, float), float(speed)), speed, 10.0, "uniform")


def hanna_britter(lambda_f, mean_height):
    """Roughness length and displacement height (Hanna & Britter 2002,
    Eq. 16-17, as coded in URock CalculatesIndicators)."""
    lf, h = min(float(lambda_f), 1.0), float(mean_height)
    if lf <= 0.15:
        z0 = lf * h
        d = 3.0 * lf * h if lf <= 0.05 else (0.15 + 5.5 * (lf - 0.05)) * h
    else:
        z0 = 0.15 * h
        d = (0.7 + 0.35 * (lf - 0.15)) * h
    return z0, d


def morphology(height, res, direction_deg, blocks=None, canopy_top=None, canopy_base=None, area=None):
    """Plan-area-weighted geometric mean obstacle height H_r and frontal area
    density lambda_f for the wind direction (URock: every block counts its
    cross-wind width times its height; trees their crown depth). Returns a
    dict with H_r, lambda_f, z0, d."""
    from .zones import label_blocks, block_frames
    from scipy import ndimage
    h = np.asarray(height, float)
    blocks = label_blocks(h) if blocks is None else blocks          # (labels, heights[, geometry])
    labels, heights = blocks[0], blocks[1]
    geometry = blocks[2] if len(blocks) > 2 else None
    area = h.size * res * res if area is None else float(area)
    frontal, logs, plan = 0.0, 0.0, 0.0
    for b, frame in block_frames(labels, heights, res, direction_deg, geometry).items():
        frontal += frame["W"] * frame["H"]
        logs += frame["area"] * math.log(frame["H"])
        plan += frame["area"]
    if canopy_top is not None:
        top = np.nan_to_num(np.asarray(canopy_top, float))
        base = np.zeros_like(top) if canopy_base is None else np.nan_to_num(np.asarray(canopy_base, float))
        tree = (top > base) & (top > 0)
        if tree.any():
            tlabels, _ = label_blocks(np.where(tree, top, 0.0), threshold=1e-9)
            cu, cv = components(direction_deg)
            for k, sl in enumerate(ndimage.find_objects(tlabels), start=1):      # same cells, same order
                rr, cc = np.nonzero(tlabels[sl] == k)
                rr, cc = rr + sl[0].start, cc + sl[1].start
                t = (-(cc + 0.5) * cv + (rr + 0.5) * cu) * res
                half = 0.5 * res * (abs(cu) + abs(cv))
                frontal += (t.max() - t.min() + 2 * half) * float(np.mean(top[rr, cc] - base[rr, cc]))
                logs += rr.size * res * res * math.log(float(np.max(top[rr, cc])))
                plan += rr.size * res * res
    if plan == 0:
        return {"H_r": 0.0, "lambda_f": 0.0, "z0": 0.0, "d": 0.0}
    h_r = math.exp(logs / plan)
    lambda_f = frontal / area
    z0, d = hanna_britter(lambda_f, h_r)
    return {"H_r": h_r, "lambda_f": lambda_f, "z0": z0, "d": d}


def initial_field(grid, profile, direction_deg):
    """Initial u0, v0, w0 = profile(z) in the wind direction everywhere
    (buildings ignored: the solver closes their faces)."""
    cu, cv = components(direction_deg)
    s = torch.as_tensor(profile(grid.z_np), dtype=grid.dtype, device=grid.device)[:, None, None]
    u0, v0, w0 = grid.zeros()
    return u0 + cu * s, v0 + cv * s, w0

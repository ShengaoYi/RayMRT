"""Broadband equivalent glazing. SI, U including films, SHGC as a fraction.

Correlations: EnergyPlus 26.2 Engineering Reference, Window Calculation Module,
simple glazing steps 1-8. See Material.cc:2930 and WindowManager.cc:4498,
v26.2.0. Optical triples always use (transmittance, reflectance, absorptance).
These are effective parameters, not measured properties of a facade.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from .conduction import SBC

# Coefficients of mu through mu^4, mu = cosine of incidence. Rows A-J.
_T = np.array(
    [
        [3.36, -3.85, 1.49, 0.01],
        [2.83, -2.42, 0.04, 0.55],
        [2.45, -1.58, -0.64, 0.77],
        [2.85, -2.58, 0.40, 0.35],
        [1.51, 2.49, -5.87, 2.88],
        [1.21, 3.14, -6.37, 3.03],
        [1.09, 3.54, -6.84, 3.23],
        [0.98, 3.83, -7.13, 3.33],
        [0.79, 3.93, -6.86, 3.15],
        [0.08, 6.02, -8.84, 3.74],
    ]
)
_R = (
    np.array(
        [
            [-0.70, 2.57, -3.20, 1.33],
            [-1.87, 6.50, -7.86, 3.23],
            [-2.52, 8.40, -9.86, 3.99],
            [-1.85, 6.40, -7.64, 3.11],
            [-1.57, 5.60, -6.82, 2.80],
            [-3.15, 10.98, -13.14, 5.32],
            [-3.25, 11.32, -13.54, 5.49],
            [-3.39, 11.70, -13.94, 5.64],
            [-4.06, 13.55, -15.74, 6.27],
            [-4.35, 14.27, -16.32, 6.39],
        ]
    )
    - _T
)


def _weights(u, g):
    # All 28 regions reduce to interpolation along three SHGC profiles,
    # followed by interpolation between the profiles in the U direction.
    a, b, c, d, e, f, curve_g, h, i, j = np.eye(10)
    fh, fghi, bdcd = (f + h) / 2, (f + curve_g + h + i) / 4, (b + c + 2 * d) / 4

    def blend(x, lo, hi, left, right):
        return left + np.clip((x - lo) / (hi - lo), 0, 1) * (right - left)

    low = blend(g, 0.35, 0.45, j, e)
    mid = blend(g, 0.50, 0.55, blend(g, 0.25, 0.30, fh, fghi), e)
    high = blend(g, 0.60, 0.65, blend(g, 0.30, 0.45, d, bdcd), a)
    return blend(u, 3.4068, 4.5424, blend(u, 1.4195, 1.7034, low, mid), high)


@dataclass(frozen=True)
class Glass:
    resistance: float
    tau: float
    rho: float
    inward: float
    coeff: tuple
    emissivity: float = 0.84

    def beam(self, mu):
        """Solar properties at a cosine or array of cosines, final axis T,R,A."""
        x = np.clip(np.asarray(mu, float), 0, 1)
        t, r = (np.polynomial.polynomial.polyval(x, (0.0, *c)) for c in self.coeff)
        # Exact normal incidence, bounded near grazing (rounded empirical curves).
        t = np.clip(np.where(x == 1, self.tau, self.tau * t), 0, 1)
        r = np.clip(np.where(x == 1, self.rho, self.rho + (1 - self.rho) * (1 + r)), 0, 1 - t)
        return np.stack((t, r, 1 - t - r), axis=-1)

    @lru_cache(maxsize=512)
    def diffuse(self, *, ep_raw=False):
        """Hemispheric properties. Unnormalised EP 10° quadrature is diagnostic only."""
        theta = np.linspace(0, np.pi / 2, 10 if ep_raw else 1801)
        w = np.sin(2 * theta)
        w[[0, -1]] = 0
        result = (w @ self.beam(np.cos(theta))) * (theta[1] if ep_raw else 1 / w.sum())
        result.setflags(write=False)
        return result


@lru_cache(maxsize=256)
def simple_glass(u, shgc, solar_absorptance=None):
    """Infer a single thermal resistance and normal optics, optionally fixing
    solar absorptance at constant nominal SHGC for sensitivity experiments."""
    g = shgc
    if not (0 < u <= 7 and 0 <= g <= 1):
        raise ValueError("Expected 0 < U <= 7, 0 <= SHGC <= 1")
    ri = 1 / (0.359073 * np.log(u) + 6.949915 if u < 5.85 else 1.788041 * u - 2.886625)
    rg = 1 / u - ri - 1 / (0.025342 * u + 29.163853)
    if rg <= 0:
        raise ValueError("U implies non-positive layer resistance")
    lo = 0.41040 * g if g <= 0.15 else 0.085775 * g * g + 0.963954 * g - 0.084958
    hi = 0.939998 * g * g + 0.20332 * g if g < 0.7206 else 1.30415 * g - 0.30515
    w = np.clip((u - 3.4) / 1.1, 0, 1)
    t = max(0.0, lo + w * (hi - lo))
    d = g - t

    # Preserve the sign in 26.2 Material.cc:3051,3055 for the transition band.
    def summer(low, high):
        return high if u > 4.5 else low + w * (low - high)

    ris = summer(
        1 / (199.8208128 * d**3 - 90.639733 * d * d + 19.737055 * d + 6.766575),
        1 / (29.436546 * d**3 - 21.943415 * d * d + 9.945872 * d + 7.426151),
    )
    ros = summer(1 / (5.763355 * d + 20.541528), 1 / (2.225824 * d + 20.577080))
    inward = (ros + 0.5 * rg) / (ros + rg + ris)
    a = d / inward if solar_absorptance is None else solar_absorptance
    t = g - inward * a
    if not (0 <= a <= 1 and 0 <= t <= 1 - a):
        raise ValueError("Infeasible U, SHGC or absorptance for simple glazing")
    weights = _weights(u, g)
    return Glass(rg, t, 1 - t - a, inward, (tuple(weights @ _T), tuple(weights @ _R)))


def glass_faces(ta, indoor, lw, absorbed, ho, hi, conductance, emissivity=0.84):
    """Massless outer/inner temperatures (°C) for torch tensors. Each face
    receives half the absorbed solar flux. Eliminate the inner unknown."""
    ratio = conductance / (hi + conductance)
    coupling = hi * ratio
    rhs = ho * ta + coupling * indoor + emissivity * lw + 0.5 * absorbed * (1 + ratio)
    outer = torch.zeros_like(rhs) + ta
    for _ in range(5):
        k = outer + 273.15
        outer = outer + (rhs - (ho + coupling) * outer - emissivity * SBC * k**4) / (
            ho + coupling + 4 * emissivity * SBC * k**3
        )
    inner = (hi * indoor + conductance * outer + 0.5 * absorbed) / (hi + conductance)
    return outer, inner


def window_fractions(
    scene,
    owners,
    wwr,
    *,
    layout="uniform",
    terrain=None,
    storeys=None,
    sill=1.0,
    width_fraction=1.0,
    explicit=None
):
    """Window fraction per wall voxel. Bands are relative to local roof minus
    terrain, split into equal storeys. The horizontal fraction is homogenised.
    Explicit fractions can resolve reveals and offsets in a measured facade."""
    valid = owners >= 0
    k = np.maximum(owners, 0)
    z0, z1 = scene.wall_z_lo, scene.wall_z_hi
    if layout == "explicit":
        f = np.asarray(explicit, float)
        if f.shape != z0.shape:
            raise ValueError("Need one fraction per wall voxel")
    elif layout == "uniform":
        f = wwr[k]
    elif layout == "band":
        if not (0 < width_fraction <= 1 and sill >= 0):
            raise ValueError("Invalid band dimensions")
        rc = scene.wall_row, scene.wall_col
        base = 0.0 if terrain is None else np.asarray(terrain)[rc]
        height = (scene.height_np[rc] - base) / storeys[k]
        band = wwr[k] * height / width_fraction
        if np.any(valid & ((height <= 0) | ((band > 0) & (sill + band > height + 1e-9)))):
            raise ValueError("Window band does not fit this storey")
        height = np.where(valid, height, 1.0)

        def covered(z):
            y = np.clip(z - base, 0, height * storeys[k])
            return np.floor(y / height) * band + np.clip(y % height - sill, 0, band)

        f = width_fraction * (covered(z1) - covered(z0)) / (z1 - z0)
    else:
        raise ValueError("Unknown window layout")
    if not np.all(np.isfinite(f) & (f >= -1e-9) & (f <= 1 + 1e-9)):
        raise ValueError("Invalid window coverage")
    return np.where(valid, np.clip(f, 0, 1), 0.0)

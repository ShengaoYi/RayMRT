"""Wind for the surface and pedestrian models (wind step 6, proposed interface).

Nothing here changes the main model; it prepares what the main model would
take (see docs/wind_CN.md, step 6):

* the wind speed next to every surface element of a RayMRT ``Scene``
  - ground and roof elements: at ``top_offset`` (default 1.5 m, the middle of
    the 1-2 m layer) above the element, in the element's own column;
  - wall voxels: in the air cell across the wall, at the voxel's mid height;
  - tree elements: at the crown top (the model holds crowns at air temperature);
* the wind at pedestrian points (1.7 m, MaRTy; or any height);
* the 10 m wind UTCI expects, from the pedestrian wind;
* a convective coefficient with an optional free-convection floor.

The diagnostic field is linear in the reference wind (the zones and the
solver are both linear in V_ref for a given direction and profile shape), so
a ``WindTable`` stores the fields of a few directions at a unit reference
wind and gives the speeds of any hour by scaling and interpolating between
the two nearest directions.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..geometry import FACE_NEIGHBOUR, GROUND, ROOF, TREE, WALL
from .grid import WindGrid
from .profiles import Profile
from .solver import balance
from .zones import zone_field

UTCI_WIND_HEIGHT = 10.0


def centre_speed(grid, u, v, w):
    """Speed |(u, v, w)| at the cell centres (nz, ny, nx), NaN in solid cells (numpy)."""
    uc, vc, wc = grid.centre_velocity(u, v, w)
    return torch.sqrt(uc ** 2 + vc ** 2 + wc ** 2).cpu().numpy()


def column_value(grid, field, rows, cols, z):
    """Field (nz, ny, nx) at heights z (m above ground) in the given columns,
    linear between cell centres; a solid neighbour level is skipped. Where
    both levels are solid (a coarse wind cell that is building while the
    scene cell is not), the first air level above in the column is used."""
    zc = grid.z_np
    k = np.clip(np.searchsorted(zc, z) - 1, 0, grid.nz - 2)
    f = np.clip((z - zc[k]) / (zc[k + 1] - zc[k]), 0.0, 1.0)
    lo, hi = field[k, rows, cols], field[k + 1, rows, cols]
    out = (1 - f) * lo + f * hi
    out = np.where(np.isnan(lo), hi, np.where(np.isnan(hi), lo, out))
    below = z < zc[0]
    out = np.where(below, field[0, rows, cols], out)
    missing = np.isnan(out)
    if missing.any():
        col = field[:, rows[missing], cols[missing]]                    # (nz, m)
        air = ~np.isnan(col)
        first = np.where(air.any(axis=0), air.argmax(axis=0), 0)
        out[missing] = col[first, np.arange(first.size)]
    return out


def wall_columns(scene, grid, ground, factor, wall_mode):
    """Shared adjacent columns for wall heat and wind. Heights are above local ground.

    'outward' resolves a subpixel street hidden by a mixed solid coarse cell.
    Only cross clear fine cells along the exterior normal. If the street
    cannot be resolved, retain the original column and its vertical fallback.
    """
    if not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError("factor must be a positive integer")
    if wall_mode not in ('legacy', 'outward'):
        raise ValueError(wall_mode)
    dr, dc = np.asarray(FACE_NEIGHBOUR)[scene.wall_face].T
    rn, cn = scene.wall_row + dr, scene.wall_col + dc
    r = np.clip(rn, 0, scene.rows - 1)
    c = np.clip(cn, 0, scene.cols - 1)
    gr = np.minimum(r // factor, grid.ny - 1)
    gc = np.minimum(c // factor, grid.nx - 1)
    z = np.maximum((scene.wall_z_lo + scene.wall_z_hi) * 0.5 - ground[r, c], 1e-6)
    if wall_mode == 'outward' and factor > 1:
        k = np.clip(np.searchsorted(grid.z_faces_np, z, side='right') - 1, 0, grid.nz - 1)
        open_path = (grid.solid_np[k, gr, gc] & ~scene.building_np[r, c]
                     & scene.building_np[scene.wall_row, scene.wall_col]
                     & (rn == r) & (cn == c))
        for step in range(1, factor + 1):
            rr, cc = r + step * dr, c + step * dc
            open_path &= ((rr >= 0) & (cc >= 0) & (rr < min(scene.rows, factor * grid.ny))
                          & (cc < min(scene.cols, factor * grid.nx)))
            ids = np.flatnonzero(open_path)
            open_path[ids] &= ~scene.building_np[rr[ids], cc[ids]]
            ids = np.flatnonzero(open_path)
            good = ids[~grid.solid_np[k[ids], rr[ids] // factor, cc[ids] // factor]]
            gr[good], gc[good] = rr[good] // factor, cc[good] // factor
            open_path[good] = False
    return gr, gc, z


def element_speed(scene, grid, field, terrain=None, top_offset=1.5, factor=1, wall_mode='legacy'):
    """Wind speed next to every element of ``scene`` (numpy, n_elements).

    ``scene`` and ``grid`` share the raster, the wind grid possibly coarser
    by an integer ``factor`` (scene cell (r, c) -> wind cell (r // factor,
    c // factor), see ``coarsen``). ``terrain``: ground elevation (m) above
    the scene's datum per scene cell, subtracted from the scene's absolute
    heights (default 0: flat)."""
    if abs(scene.res * factor - grid.res) > 1e-9 or grid.ny < scene.rows // factor or grid.nx < scene.cols // factor:
        raise ValueError("the wind grid must be the scene's raster, coarsened by factor")
    sub = lambda r, c: (np.clip(r // factor, 0, grid.ny - 1), np.clip(c // factor, 0, grid.nx - 1))
    ground = np.zeros((scene.rows, scene.cols)) if terrain is None else np.asarray(terrain, float)
    out = np.full(scene.n_elements, np.nan)
    # tops: ground and roofs
    r, c = np.divmod(np.arange(scene.n_top), scene.cols)
    z_top = scene.height_np[r, c] - ground[r, c]
    out[:scene.n_top] = column_value(grid, field, *sub(r, c), z_top + top_offset)
    # walls: the air cell across the face, at the voxel's mid height
    if scene.n_wall:
        gr, gc, zm = wall_columns(scene, grid, ground, factor, wall_mode)
        out[scene.n_top:scene.tree_start] = column_value(grid, field, gr, gc, np.maximum(zm, grid.z_np[0]))
    # trees: at the crown top (both elements of a crown cell)
    if scene.n_tree:
        tr, tc = np.nonzero(scene.canopy_top_np > -np.inf)
        zt = scene.canopy_top_np[tr, tc] - ground[tr, tc]
        out[scene.tree_start:] = np.repeat(column_value(grid, field, *sub(tr, tc), zt), 2)
    return out


def coarsen(height, trees, factor):
    """Merge factor x factor cells of 1 m rasters for a coarser wind grid: a
    coarse cell is a building when at least half of it is (mean height of
    its building cells); tree crowns likewise (mean crown top)."""
    if factor == 1:
        return np.asarray(height, float), np.asarray(trees, float)
    height, trees = np.asarray(height, float), np.asarray(trees, float)
    ny, nx = (height.shape[0] // factor) * factor, (height.shape[1] // factor) * factor
    block = lambda a: a[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
    hb, tb = block(height), block(trees)
    built, crown = hb > 0, tb > 0
    h = np.where(built.mean(axis=(1, 3)) >= 0.5,
                 (hb * built).sum(axis=(1, 3)) / np.maximum(built.sum(axis=(1, 3)), 1), 0.0)
    t = np.where((crown.mean(axis=(1, 3)) >= 0.5) & (h == 0),
                 (tb * crown).sum(axis=(1, 3)) / np.maximum(crown.sum(axis=(1, 3)), 1), 0.0)
    return h, t


def point_speed(grid, field, rows, cols, height=1.7):
    """Speed at pedestrian points (raster row / column, may be fractional) and height."""
    r = np.clip(np.floor(np.asarray(rows, float)).astype(int), 0, grid.ny - 1)
    c = np.clip(np.floor(np.asarray(cols, float)).astype(int), 0, grid.nx - 1)
    return column_value(grid, field, r, c, np.full(r.shape, float(height)))


def utci_wind(speed, height=1.7):
    """10 m wind for UTCI from the wind at ``height`` (UTCI convention,
    Bröde et al. 2012: va10 = va_z log(10/0.01) / log(z/0.01)), limited to
    the UTCI range 0.5-17 m/s."""
    factor = math.log(UTCI_WIND_HEIGHT / 0.01) / math.log(height / 0.01)
    return np.clip(np.asarray(speed, float) * factor, 0.5, 17.0)


def convective_coefficient(speed, surface_minus_air=None, kind=None, floor="none"):
    """h (W m-2 K-1) from the local wind with the Jürges formula, 5.8 + 4.1 U.

    ``floor``: "none", or "free" — at least the free-convection coefficient
    of a heated surface (McAdams turbulent correlations: upward-facing
    horizontal 1.52 dT^(1/3), vertical 1.31 dT^(1/3); zero when the surface is
    colder than the air). Needs ``surface_minus_air`` (K) and, for "free",
    the element kinds (WALL vertical, others horizontal)."""
    from ..convection import jurges
    h = jurges(speed)
    if floor == "none":
        return h
    if surface_minus_air is None or kind is None:
        raise ValueError("the free-convection floor needs surface_minus_air and kind")
    dt = np.clip(np.asarray(surface_minus_air, float), 0.0, None)
    coef = np.where(np.asarray(kind) == WALL, 1.31, 1.52)
    return np.maximum(h, coef * dt ** (1.0 / 3.0))


def convective_velocity(heat_flux, air_temperature, boundary_layer_height=1500.0, pressure=97000.0):
    """Deardorff convective velocity w* = (g / T x Q_H / (rho c_p) x z_i)^(1/3)
    (m/s); 0 when the sensible heat flux Q_H (W m-2, upward) is not positive.
    ``air_temperature`` in deg C, ``boundary_layer_height`` z_i in m."""
    t = float(air_temperature) + 273.15
    rho_cp = pressure / (287.05 * t) * 1005.0
    q = max(float(heat_flux), 0.0) / rho_cp
    return (9.81 / t * q * boundary_layer_height) ** (1.0 / 3.0)


def effective_wind(speed, w_star, beta=0.8):
    """Wind speed felt by a surface in convective conditions: the mean wind
    plus the horizontal gusts of the convective eddies,

        U_eff = sqrt(U² + (beta w*)²).

    In free convection the horizontal velocity variances near the ground are
    about 0.35 w*² each (sigma_u = sigma_v ~ 0.6 w*), so the mean scalar
    speed is sqrt(U² + 0.7 w*²): beta ~ 0.8. Surface-flux schemes use the
    same form with beta = 1 - 1.25 (Beljaars 1995). The diagnostic wind model
    itself is neutral; this is the only stability correction."""
    return np.sqrt(np.asarray(speed, float) ** 2 + (beta * float(w_star)) ** 2)


class WindTable:
    """Speeds at the elements (and pedestrian points) for a few wind
    directions at unit reference wind; ``at(v_ref, direction)`` gives any hour.

    ``profile_shape(v_ref)`` must return a Profile proportional to v_ref
    (power law, log law, urban profile with fixed z0, d: all are)."""

    def __init__(self, scene, height, profile_shape, directions=16, res=None, terrain=None, canopy_top=None,
                 canopy_base=None, z0=None, points=None, point_height=1.7, top_offset=1.5, tol=1e-6,
                 device="cpu"):
        self.directions = np.arange(directions) * 360.0 / directions
        self.grid = WindGrid(height, scene.res if res is None else res, device=device)
        self.element, self.point = [], []
        unit = profile_shape(1.0)
        for d in self.directions:
            u0, v0, w0, _ = zone_field(self.grid, unit, d, canopy_top=canopy_top, canopy_base=canopy_base, z0=z0)
            u, v, w, _ = balance(self.grid, u0, v0, w0, tol=tol)
            field = centre_speed(self.grid, u, v, w)
            self.element.append(element_speed(scene, self.grid, field, terrain, top_offset))
            if points is not None:
                self.point.append(point_speed(self.grid, field, points[0], points[1], point_height))
        self.element = np.stack(self.element)                    # (directions, n_elements)
        self.point = np.stack(self.point) if self.point else None

    def _weights(self, direction):
        step = 360.0 / len(self.directions)
        x = (direction % 360.0) / step
        i0 = int(math.floor(x)) % len(self.directions)
        i1 = (i0 + 1) % len(self.directions)
        f = x - math.floor(x)
        return i0, i1, f

    def at(self, v_ref, direction):
        """(element speeds, point speeds or None) for reference wind v_ref from ``direction``."""
        i0, i1, f = self._weights(direction)
        el = v_ref * ((1 - f) * self.element[i0] + f * self.element[i1])
        pt = None if self.point is None else v_ref * ((1 - f) * self.point[i0] + f * self.point[i1])
        return el, pt

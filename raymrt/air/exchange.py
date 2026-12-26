"""Eddy diffusivity of the air cells and the surface heat sources (air
temperature plan, sections 3.2 and 3.3).

Diffusivity (mixing length times a velocity scale):

    K = l (c_u |U| + c_w w*),   l = kappa d / (1 + kappa d / l_max)

d: distance to the nearest surface (ground or roof below, wall at the same
level), |U|: local wind speed, w*: convective velocity scale (day; 0 at
night), kappa = 0.4. c_u, c_w and l_max are the constants to calibrate; the
defaults are first guesses (c_u ~ u*/U of a log layer).

Sources: the sensible heat h_i A_i (T_i - theta) of every ground, roof and
wall element goes to the air cell next to it, as in
``raymrt.wind.coupling.element_speed``: tops to the first air cell above
the element in its own column, walls to the air cell across the face at the
element's mid height. Tree crowns: no source (first version, leaves at air
temperature).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from ..wind.coupling import wall_columns
from .transport import RHO_CP

KAPPA = 0.4


def surface_distance(grid):
    """Distance (m) of every cell centre to the nearest surface: the ground
    or the roof below in its column, or a solid cell at the same level
    (horizontal distance). numpy (nz, ny, nx); 0 in solid cells."""
    solid = grid.solid_np
    vertical = grid.z_np[:, None, None] - grid.height_np[None, :, :]
    out = np.where(solid, 0.0, vertical)
    for k in range(grid.nz):
        if solid[k].any():
            horizontal = ndimage.distance_transform_edt(~solid[k]) * grid.res - 0.5 * grid.res
            out[k] = np.minimum(out[k], np.maximum(horizontal, 0.5 * grid.res))
    return np.where(solid, 0.0, out)


def diffusivity(grid, speed, w_star=0.0, c_u=0.1, c_w=0.5, l_max=5.0, k_min=0.01):
    """Eddy diffusivity (nz, ny, nx), torch. ``speed``: wind speed at the
    cell centres (numpy or torch, NaN in buildings)."""
    d = surface_distance(grid)
    l = KAPPA * d / (1.0 + KAPPA * d / l_max)
    sp = speed.cpu().numpy() if torch.is_tensor(speed) else np.asarray(speed, float)
    K = l * (c_u * np.nan_to_num(sp) + c_w * float(w_star))
    K = np.where(grid.solid_np, 0.0, np.maximum(K, k_min))
    return torch.as_tensor(K, dtype=grid.dtype, device=grid.device)


def _first_air(grid, rows, cols, z):
    """Level of the air cell holding height z in each column, moved up to the
    first air level when it is solid (coarser wind grid); -1 if none."""
    k = np.clip(np.searchsorted(grid.z_faces_np, z, side="right") - 1, 0, grid.nz - 1)
    air = ~grid.solid_np[:, rows, cols]                                # (nz, m)
    above = air & (np.arange(grid.nz)[:, None] >= k[None, :])
    return np.where(above.any(axis=0), above.argmax(axis=0), -1)


def element_cells(scene, grid, terrain=None, factor=1, wall_mode='legacy'):
    """Air cell (flat index into (nz, ny, nx), -1: none) next to every
    element of ``scene``; the wind grid is the scene raster coarsened by
    ``factor``. Tree elements get -1 (no source). Use the same wall_mode as
    element_speed. "outward" tries the adjacent exterior air column before
    falling back vertically in the original column."""
    ground = np.zeros((scene.rows, scene.cols)) if terrain is None else np.asarray(terrain, float)
    sub = lambda r, c: (np.clip(r // factor, 0, grid.ny - 1), np.clip(c // factor, 0, grid.nx - 1))
    out = np.full(scene.n_elements, -1, np.int64)
    r, c = np.divmod(np.arange(scene.n_top), scene.cols)
    z = np.maximum(scene.height_np[r, c] - ground[r, c], 0.0) + 1e-6
    gr, gc = sub(r, c)
    k = _first_air(grid, gr, gc, z)
    out[:scene.n_top] = np.where(k >= 0, (k * grid.ny + gr) * grid.nx + gc, -1)
    if scene.n_wall:
        gr, gc, zm = wall_columns(scene, grid, ground, factor, wall_mode)
        k = _first_air(grid, gr, gc, zm)
        out[scene.n_top:scene.tree_start] = np.where(k >= 0, (k * grid.ny + gr) * grid.nx + gc, -1)
    return out


def surface_sources(grid, cells, h, area, surface_temperature, background, extra=None):
    """Source s (c s-1) and exchange rate g (s-1) per cell from the elements'
    convective coefficient ``h`` (W m-2 K-1), area (m2) and temperature (°C),
    against the background air temperature (°C). ``extra``: an additional
    heat release per cell (W, e.g. anthropogenic), numpy (nz, ny, nx).
    Returns torch s, g (nz, ny, nx) and the total sensible heat at c = 0 (W)."""
    as_np = lambda a: a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a, float)
    cells = np.asarray(cells)
    h, area, ts = (np.broadcast_to(as_np(a), cells.shape).astype(float) for a in (h, area, surface_temperature))
    keep = cells >= 0
    n = grid.nz * grid.ny * grid.nx
    conductance = np.bincount(cells[keep], weights=(h * area)[keep], minlength=n)              # W K-1
    heat = np.bincount(cells[keep], weights=(h * area * (ts - background))[keep], minlength=n)  # W
    if extra is not None:
        heat = heat + np.asarray(extra, float).ravel()
    volume = grid.cell_volume().cpu().numpy().ravel()
    t = lambda a: torch.as_tensor((a / (RHO_CP * volume)).reshape(grid.shape), dtype=grid.dtype, device=grid.device)
    return t(heat), t(conductance), float(heat.sum())

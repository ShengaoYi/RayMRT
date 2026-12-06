"""Voxel grid of the air above a height raster (staggered, as in QUIC-URB).

Horizontal cells are the raster cells: x = column * res (east), y = row * res
(row 0 is north, so +y points south). Vertical levels are given by the
heights of their faces ``z_faces`` (metres above ground, first 0): 1 m near
the ground by default, stretched above the buildings.

A cell is solid when the building height of its column reaches above the
cell centre. Terrain is ignored: ``height`` is the height above ground
(DSM - DEM), and the ground is flat at z = 0.

Unknowns (Arakawa C grid, arrays indexed [level, row, col]):

    u on x-faces (nz, ny, nx + 1)   positive towards +x (east)
    v on y-faces (nz, ny + 1, nx)   positive towards +y (south)
    w on z-faces (nz + 1, ny, nx)   positive upwards
    lambda at cell centres (nz, ny, nx)

A face is *open* when the air may cross it: between two air cells, or
between an air cell and the outside of the domain (the four sides and the
top). Faces touching a solid cell, and the ground, are closed (zero flow).
"""

from __future__ import annotations

import numpy as np
import torch


def vertical_faces(max_height, dz=1.0, top=None, fine_top=None, stretch=1.12, max_dz=None):
    """Face heights: ``dz`` from the ground to ``fine_top`` (default the
    tallest building + 5 m), then cells growing by ``stretch`` per level up
    to ``top`` (default max(3 H, H + 30 m))."""
    h = float(max_height)
    top = max(3.0 * h, h + 30.0) if top is None else float(top)
    fine_top = min(top, h + 5.0) if fine_top is None else min(float(fine_top), top)
    n_fine = int(np.ceil(fine_top / dz - 1e-9))
    faces = list(np.arange(n_fine + 1) * dz)
    size = dz
    while faces[-1] < top - 1e-9:
        size = size * stretch if max_dz is None else min(size * stretch, max_dz)
        faces.append(min(faces[-1] + size, top) if top - faces[-1] - size > 0.3 * size else top)
    return np.asarray(faces, float)


class WindGrid:
    """Air voxels over the building height raster ``height`` (m above ground).

    ``z_faces``: heights of the level faces (default ``vertical_faces``).
    ``building_threshold``: lower heights count as ground (curbs, cars)."""

    def __init__(self, height, res=1.0, z_faces=None, dz=1.0, building_threshold=0.0, device="cpu",
                 dtype=torch.float64):
        h = np.nan_to_num(np.asarray(height, float))
        if h.ndim != 2:
            raise ValueError("height must be a 2-D array")
        h = np.where(h >= building_threshold, h, 0.0)
        self.height_np = h
        self.ny, self.nx = h.shape
        self.res = float(res)
        self.device, self.dtype = torch.device(device), dtype
        z = vertical_faces(h.max(), dz) if z_faces is None else np.asarray(z_faces, float)
        if z[0] != 0 or np.any(np.diff(z) <= 0):
            raise ValueError("z_faces must start at 0 and increase")
        if z[-1] <= h.max():
            raise ValueError("the top of the grid must be above the tallest building")
        self.z_faces_np = z
        self.nz = z.size - 1
        self.dz_np = np.diff(z)
        self.z_np = 0.5 * (z[1:] + z[:-1])                       # cell centres
        # distance between the centres on either side of each z-face; the top face
        # sees a ghost cell (lambda = 0) one cell height above the last centre
        gap = np.empty(self.nz + 1)
        gap[1:-1] = np.diff(self.z_np)
        gap[0] = self.dz_np[0]                                     # unused: the ground is closed
        gap[-1] = self.dz_np[-1]
        self.gap_np = gap

        solid = h[None, :, :] > self.z_np[:, None, None]
        self.solid_np = solid
        air = ~solid
        ox = np.zeros((self.nz, self.ny, self.nx + 1), bool)
        ox[:, :, 1:-1] = air[:, :, 1:] & air[:, :, :-1]
        ox[:, :, 0], ox[:, :, -1] = air[:, :, 0], air[:, :, -1]
        oy = np.zeros((self.nz, self.ny + 1, self.nx), bool)
        oy[:, 1:-1, :] = air[:, 1:, :] & air[:, :-1, :]
        oy[:, 0, :], oy[:, -1, :] = air[:, 0, :], air[:, -1, :]
        oz = np.zeros((self.nz + 1, self.ny, self.nx), bool)
        oz[1:-1] = air[1:] & air[:-1]
        oz[-1] = air[-1]
        self.open_np = (ox, oy, oz)

        t = lambda a: torch.as_tensor(a, dtype=dtype, device=self.device)
        self.open = tuple(t(a) for a in (ox, oy, oz))
        self.air = t(air)
        self.dz = t(self.dz_np)
        self.gap = t(self.gap_np)
        self.z = t(self.z_np)

    # ------------------------------------------------------------------
    @property
    def shape(self):
        return self.nz, self.ny, self.nx

    def cell_volume(self):
        return self.res * self.res * self.dz[:, None, None].expand(self.shape)

    def face_heights(self):
        """Heights of the u/v faces (cell centres) and of the w faces."""
        return self.z, torch.as_tensor(self.z_faces_np, dtype=self.dtype, device=self.device)

    def zeros(self):
        """Zero u, v, w arrays of the right shapes."""
        z = lambda *s: torch.zeros(s, dtype=self.dtype, device=self.device)
        return z(self.nz, self.ny, self.nx + 1), z(self.nz, self.ny + 1, self.nx), z(self.nz + 1, self.ny, self.nx)

    def net_outflow(self, u, v, w):
        """Volume flux leaving every cell (m3 s-1) through its open faces."""
        ox, oy, oz = self.open
        dz = self.dz[:, None, None]
        fx = u * ox * (self.res * dz)
        fy = v * oy * (self.res * dz)
        fz = w * oz * (self.res * self.res)
        return (fx[:, :, 1:] - fx[:, :, :-1]) + (fy[:, 1:, :] - fy[:, :-1, :]) + (fz[1:] - fz[:-1])

    def divergence(self, u, v, w):
        """Divergence (s-1) of every air cell; 0 in solid cells."""
        return self.net_outflow(u, v, w) / self.cell_volume() * self.air

    def centre_velocity(self, u, v, w):
        """Velocity at the cell centres (mean of the two faces); NaN in buildings."""
        uc = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
        vc = 0.5 * (v[:, 1:, :] + v[:, :-1, :])
        wc = 0.5 * (w[1:] + w[:-1])
        nan = torch.tensor(float("nan"), dtype=self.dtype, device=self.device)
        keep = self.air.bool()
        return tuple(torch.where(keep, a, nan) for a in (uc, vc, wc))

    def horizontal_speed_at(self, u, v, w, z):
        """Horizontal wind speed (ny, nx) at height ``z`` (m), interpolated
        linearly between cell centres; NaN where ``z`` is inside a building."""
        uc, vc, _ = self.centre_velocity(u, v, w)
        speed = torch.sqrt(uc ** 2 + vc ** 2)
        zc = self.z_np
        if z <= zc[0]:
            return speed[0]
        k = int(np.searchsorted(zc, z) - 1)
        k = min(k, self.nz - 2)
        f = (z - zc[k]) / (zc[k + 1] - zc[k])
        out = (1 - f) * speed[k] + f * speed[k + 1]
        inside = torch.as_tensor(self.height_np > z, device=self.device)
        return torch.where(inside, torch.tensor(float("nan"), dtype=self.dtype, device=self.device), out)

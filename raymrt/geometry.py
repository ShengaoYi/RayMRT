"""Surface elements of a height raster.

Coordinates: x = column * res, y = row * res, z up (metres). Row 0 is north,
so north is -y.

Every raster cell has one *top* element (ground or roof) at the cell's height.
Where a cell is higher than a 4-neighbour, the vertical face on the shared
cell edge is a *wall*, cut into voxels of ``voxel`` metres on absolute height
levels. Faces are coded by their outward normal:

    0: +x   1: -x   2: +y   3: -y   4: up (top elements)

Element ids: tops first (row * cols + col), then wall voxels, then trees.
Outside the raster the surface is flat ground.

Trees (optional): a canopy slab between ``canopy_base`` and ``canopy_top``
(absolute heights) over ground cells. Every canopy cell has two elements at
the same place: the *outside* of the crown (seen by rays arriving from above
or from the side) and its *underside* (seen by rays arriving from below).
"""

from __future__ import annotations

import numpy as np
import torch

GROUND, ROOF, WALL, TREE = 0, 1, 2, 3
FACE_PX, FACE_NX, FACE_PY, FACE_NY, FACE_UP = 0, 1, 2, 3, 4
# neighbour offset (d_row, d_col) across each face, and the face normal (x, y, z)
FACE_NEIGHBOUR = ((0, 1), (0, -1), (1, 0), (-1, 0))
FACE_NORMAL = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=float)


class Scene:
    """``height``: 2-D array (m). ``building``: boolean mask of roof cells
    (default: height >= ``building_threshold``). Faces lower than ``min_wall``
    get no wall elements (terrain steps); rays hitting them are assigned to
    the top element of the higher cell."""

    def __init__(self, height, res=1.0, building=None, voxel=1.0, min_wall=0.5, building_threshold=2.0,
                 device="cpu", dtype=torch.float64, canopy_top=None, canopy_base=None, border="flat",
                 slanted_walls=False, slanted_offset=1.0, leaf_area_density=1.0, extinction_coefficient=0.5):
        """``border``: "flat" puts ground at height 0 around the raster (the
        outer faces of border cells become walls); "edge" continues the
        border cells outwards (no walls on the border: use it for a crop of
        real terrain).

        ``slanted_walls``: recognise walls that are not parallel to the grid
        (walls.wall_normals) and give their voxels the true normal and the
        true area instead of those of the raster staircase. The rays of such
        a voxel start ``slanted_offset`` cells in front of it, clear of the
        steps of the staircase.

        Crowns are a turbid medium: a ray that travels a length s through
        crowns keeps exp(-extinction_coefficient * leaf_area_density * s) of
        its radiance (Beer-Lambert). ``leaf_area_density`` (m2 m-3): a number
        or a raster."""
        h = np.asarray(height, dtype=float)
        if h.ndim != 2:
            raise ValueError("height must be a 2-D array")
        self.rows, self.cols = h.shape
        self.res, self.voxel, self.min_wall = float(res), float(voxel), float(min_wall)
        self.device, self.dtype = torch.device(device), dtype
        self.height_np = h
        self.height = torch.as_tensor(h, dtype=dtype, device=self.device)
        self.building_np = (h >= building_threshold) if building is None else np.asarray(building, bool)
        self.n_top = self.rows * self.cols

        # --- wall voxels -------------------------------------------------
        padded = np.pad(h, 1, mode="edge") if border == "edge" else np.pad(h, 1)
        face_base = np.full((self.rows, self.cols, 4), -1, dtype=np.int64)   # id of the lowest voxel of a face
        face_level0 = np.zeros((self.rows, self.cols, 4), dtype=np.int64)
        face_levels = np.zeros((self.rows, self.cols, 4), dtype=np.int64)
        cell_r, cell_c, face, level, z_lo, z_hi = [], [], [], [], [], []
        next_id = self.n_top
        for code, (dr, dc) in enumerate(FACE_NEIGHBOUR):
            lower = padded[1 + dr:1 + dr + self.rows, 1 + dc:1 + dc + self.cols]
            exposed = (h - lower) >= self.min_wall
            rr, cc = np.nonzero(exposed)
            if rr.size == 0:
                continue
            lo, hi = lower[rr, cc], h[rr, cc]
            first = np.floor(lo / self.voxel + 1e-9).astype(np.int64)
            last = np.ceil(hi / self.voxel - 1e-9).astype(np.int64) - 1
            count = last - first + 1
            starts = next_id + np.concatenate(([0], np.cumsum(count)[:-1]))
            face_base[rr, cc, code], face_level0[rr, cc, code], face_levels[rr, cc, code] = starts, first, count
            owner = np.repeat(np.arange(rr.size), count)
            lev = first[owner] + (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count))
            cell_r.append(rr[owner]); cell_c.append(cc[owner]); face.append(np.full(owner.size, code))
            level.append(lev)
            z_lo.append(np.maximum(lev * self.voxel, lo[owner]))
            z_hi.append(np.minimum((lev + 1) * self.voxel, hi[owner]))
            next_id += int(count.sum())

        def cat(parts, dtype):
            return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)

        self.wall_row, self.wall_col = cat(cell_r, np.int64), cat(cell_c, np.int64)
        self.wall_face, self.wall_level = cat(face, np.int64), cat(level, np.int64)
        self.wall_z_lo, self.wall_z_hi = cat(z_lo, float), cat(z_hi, float)
        self.n_wall = self.wall_row.size

        # --- trees ---------------------------------------------------------
        canopy_index = np.full((self.rows, self.cols), -1, dtype=np.int64)
        top = np.zeros_like(h) if canopy_top is None else np.nan_to_num(np.asarray(canopy_top, float))
        base = np.zeros_like(h) if canopy_base is None else np.nan_to_num(np.asarray(canopy_base, float))
        has_tree = (top > base) & (base > h) & ~self.building_np
        canopy_index[has_tree] = np.arange(int(has_tree.sum()))
        self.n_tree = int(has_tree.sum())
        self.tree_start = self.n_top + self.n_wall                  # outside: start + 2 i, underside: start + 2 i + 1
        tree_r, tree_c = np.nonzero(has_tree)
        self.canopy_top_np = np.where(has_tree, top, -np.inf)
        self.canopy_base_np = np.where(has_tree, base, np.inf)
        self.n_elements = self.n_top + self.n_wall + 2 * self.n_tree

        # --- all elements ------------------------------------------------
        top_r, top_c = np.divmod(np.arange(self.n_top), self.cols)
        kind = np.concatenate([np.where(self.building_np.ravel(), ROOF, GROUND), np.full(self.n_wall, WALL),
                               np.full(2 * self.n_tree, TREE)])
        normal = np.concatenate([np.full(self.n_top, FACE_UP), self.wall_face, np.full(2 * self.n_tree, FACE_UP)])
        # true horizontal normal of every wall voxel (that of its raster face unless the wall is slanted)
        wall_xy = FACE_NORMAL[self.wall_face][:, :2].copy() if self.n_wall else np.zeros((0, 2))
        wall_slanted = np.zeros(self.n_wall, bool)
        if slanted_walls and self.n_wall:
            from .walls import wall_normals
            face_normal, face_slanted = wall_normals(padded[1:-1, 1:-1], self.min_wall)
            wall_xy = face_normal[self.wall_row, self.wall_col, self.wall_face]
            wall_slanted = face_slanted[self.wall_row, self.wall_col, self.wall_face]
        wall_area = self.res * (self.wall_z_hi - self.wall_z_lo) / np.abs(wall_xy).sum(axis=1) if self.n_wall else \
            np.zeros(0)
        area = np.concatenate([np.full(self.n_top, self.res ** 2), wall_area,
                               np.full(2 * self.n_tree, self.res ** 2)])
        centre = np.zeros((self.n_elements, 3))
        centre[:self.n_top, 0] = (top_c + 0.5) * self.res
        centre[:self.n_top, 1] = (top_r + 0.5) * self.res
        centre[:self.n_top, 2] = h.ravel()
        if self.n_wall:
            n = FACE_NORMAL[self.wall_face]
            centre[self.n_top:self.tree_start, 0] = (self.wall_col + 0.5 + 0.5 * n[:, 0]) * self.res
            centre[self.n_top:self.tree_start, 1] = (self.wall_row + 0.5 + 0.5 * n[:, 1]) * self.res
            centre[self.n_top:self.tree_start, 2] = 0.5 * (self.wall_z_lo + self.wall_z_hi)
        if self.n_tree:                      # both tree elements sit on top of the crown (they share their rays)
            centre[self.tree_start:, 0] = np.repeat((tree_c + 0.5) * self.res, 2)
            centre[self.tree_start:, 1] = np.repeat((tree_r + 0.5) * self.res, 2)
            centre[self.tree_start:, 2] = np.repeat(top[tree_r, tree_c], 2)
        # in-plane edge vectors of every element (its area is |u| * |v|)
        tangent_u, tangent_v = np.zeros((self.n_elements, 3)), np.zeros((self.n_elements, 3))
        tangent_u[:self.n_top, 0], tangent_v[:self.n_top, 1] = self.res, self.res
        if self.n_wall:
            along_y = self.wall_face <= FACE_NX            # +x and -x faces run along y
            tangent_u[self.n_top:self.tree_start, 1] = np.where(along_y, self.res, 0.0)
            tangent_u[self.n_top:self.tree_start, 0] = np.where(along_y, 0.0, self.res)
            tangent_v[self.n_top:self.tree_start, 2] = self.wall_z_hi - self.wall_z_lo
            tangent_u[self.n_top:self.tree_start][wall_slanted] = np.column_stack(
                [-wall_xy[wall_slanted, 1], wall_xy[wall_slanted, 0], np.zeros(int(wall_slanted.sum()))]) * self.res
        tangent_u[self.tree_start:, 0], tangent_v[self.tree_start:, 1] = self.res, self.res
        normal_vector = FACE_NORMAL[normal].copy()
        normal_vector[self.n_top:self.tree_start, :2] = wall_xy
        # how far in front of the surface the rays start: a hair for most elements, about a cell for slanted walls
        # (less where that point would be inside another building)
        # single precision: the hair must stay well above the rounding of the coordinates (about 6e-5 m at 1 km)
        extent = max(self.rows, self.cols) * self.res + float(np.max(h)) + 1.0
        hair = max(1e-4 * self.res, 64 * float(np.spacing(np.float32(extent)))) if dtype == torch.float32 \
            else 1e-4 * self.res
        start = np.full(self.n_elements, hair)
        for index in np.nonzero(wall_slanted)[0]:
            element = self.n_top + index
            for factor in (1.0, 0.6, 0.3):
                x, y = centre[element, :2] + factor * slanted_offset * self.res * wall_xy[index]
                r, c = int(np.floor(y / self.res)), int(np.floor(x / self.res))
                if not (0 <= r < self.rows and 0 <= c < self.cols) or h[r, c] <= self.wall_z_lo[index]:
                    start[element] = factor * slanted_offset * self.res
                    break
        self.slanted_np = np.concatenate([np.zeros(self.n_top, bool), wall_slanted, np.zeros(2 * self.n_tree, bool)])
        self.slanted = torch.as_tensor(self.slanted_np, device=self.device)
        self.normal_vector = torch.as_tensor(normal_vector, dtype=dtype, device=self.device)
        self.start_distance = torch.as_tensor(start, dtype=dtype, device=self.device)
        self.kind_np, self.normal_np, self.area_np, self.centre_np = kind, normal, area, centre
        self.tangent_u = torch.as_tensor(tangent_u, dtype=dtype, device=self.device)
        self.tangent_v = torch.as_tensor(tangent_v, dtype=dtype, device=self.device)

        as_long = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.device)
        self.kind, self.normal = as_long(kind), as_long(normal)
        self.area = torch.as_tensor(area, dtype=dtype, device=self.device)
        self.centre = torch.as_tensor(centre, dtype=dtype, device=self.device)
        self.face_base, self.face_level0, self.face_levels = as_long(face_base), as_long(face_level0), as_long(
            face_levels)
        self.canopy_index = as_long(canopy_index)
        self.canopy_top = torch.as_tensor(self.canopy_top_np, dtype=dtype, device=self.device)
        self.canopy_base = torch.as_tensor(self.canopy_base_np, dtype=dtype, device=self.device)
        density = np.broadcast_to(np.asarray(leaf_area_density, float), h.shape)
        # One-sided LAD in canopy_index order, independent of the optical coefficient.
        self.crown_lad = torch.as_tensor(density[has_tree], dtype=dtype, device=self.device)
        self.crown_extinction = torch.as_tensor(np.where(has_tree, extinction_coefficient * density, 0.0),
                                                dtype=dtype, device=self.device)        # per metre of path

    # ------------------------------------------------------------------
    def side_hit_element(self, cell, face, z):
        """Element id of a side hit: flat cell index, face code and height of
        the hit (tensors). Faces without wall voxels return the cell's top."""
        row, col = cell // self.cols, cell % self.cols
        base = self.face_base[row, col, face]
        level = torch.floor(z / self.voxel).long() - self.face_level0[row, col, face]
        level = torch.minimum(torch.clamp(level, min=0), torch.clamp(self.face_levels[row, col, face] - 1, min=0))
        return torch.where(base >= 0, base + level, cell)

    def origins(self, elements=None, offsets=None):
        """Points just outside the surface. Without ``offsets``: in front of
        the element centres (E, 3). With ``offsets`` (K, 2) in (0, 1): K
        points spread over each element (E, K, 3)."""
        pick = (lambda a: a) if elements is None else (lambda a: a[elements])
        base = pick(self.centre) + pick(self.start_distance)[:, None] * pick(self.normal_vector)
        if offsets is None:
            return base
        shift = offsets.to(self.dtype).to(self.device) - 0.5
        return (base[:, None, :] + shift[None, :, 0:1] * pick(self.tangent_u)[:, None, :]
                + shift[None, :, 1:2] * pick(self.tangent_v)[:, None, :])

    def frames(self, elements, local):
        """World directions (E, D, 3) of local directions (D, 3) for elements
        with any horizontal normal: local z along the normal, local y up."""
        n = self.normal_vector[elements]
        tangent = torch.stack([-n[:, 1], n[:, 0], torch.zeros_like(n[:, 0])], dim=1)
        up = torch.tensor([0.0, 0.0, 1.0], dtype=self.dtype, device=self.device)
        return (local[None, :, 2:3] * n[:, None, :] + local[None, :, 0:1] * tangent[:, None, :]
                + local[None, :, 1:2] * up[None, None, :])

    def element_values(self, ground, roof, wall, tree=0.0, tree_underside=None):
        """Per-element tensor from one value per kind (``tree_underside``
        defaults to ``tree``)."""
        values = torch.as_tensor([ground, roof, wall, tree], dtype=self.dtype, device=self.device)[self.kind]
        if tree_underside is not None and self.n_tree:
            values[self.tree_start + 1::2] = float(tree_underside)
        return values

    def apply_rasters(self, values, top=None, wall=None):
        """Overwrite per-element ``values`` from rasters of the scene's shape.
        ``top``: value of every cell's top surface (ground or roof).
        ``wall``: value of the walls of every building cell (a wall voxel
        belongs to the higher of the two cells it stands between).
        NaN cells keep the value they had. Returns ``values``."""
        for raster, first, rows, cols in ((top, 0, None, None), (wall, self.n_top, self.wall_row, self.wall_col)):
            if raster is None:
                continue
            raster = np.asarray(raster, dtype=float)
            if raster.shape != (self.rows, self.cols):
                raise ValueError(f"raster shape {raster.shape} is not the scene's {(self.rows, self.cols)}")
            picked = raster.ravel() if rows is None else raster[rows, cols]
            given = torch.as_tensor(~np.isnan(picked), device=self.device)
            new = torch.as_tensor(np.nan_to_num(picked), dtype=self.dtype, device=self.device)
            part = values[first:first + picked.size]
            part[given] = new[given]
        return values

    def canopy_hit_element(self, cell, from_below):
        """Tree element of a canopy hit in the flat cell index ``cell``."""
        index = self.canopy_index.reshape(-1)[cell]
        return self.tree_start + 2 * index + from_below.long()

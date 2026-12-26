"""Optional CPU backend. Keep operation order in sync with rays.trace."""
import numpy as np
import torch
from numba import njit, prange


@njit(parallel=True, fastmath=False, error_model="numpy", cache=True)
def _march(origins, directions, height, base, top, extinction, trees, res, hmax,
           kind, cell, face, zhit, depth, first, below):
    rows, cols = height.shape
    cast = origins.dtype.type
    big = cast(1e30)
    zero = cast(0)
    for i in prange(origins.shape[0]):
        x, y, z = origins[i, 0], origins[i, 1], origins[i, 2]
        dx, dy, dz = directions[i, 0], directions[i, 1], directions[i, 2]
        ix, iy = int(np.floor(x / res)), int(np.floor(y / res))
        if ix < 0 or iy < 0 or ix >= cols or iy >= rows:
            if dz < 0:
                kind[i] = 3
            continue
        sx, sy = int(np.sign(dx)), int(np.sign(dy))
        tx = big if dx == 0 else (cast(ix + (sx > 0)) * res - x) / dx
        ty = big if dy == 0 else (cast(iy + (sy > 0)) * res - y) / dy
        stepx = big if dx == 0 else (cast(1) / abs(dx)) * res
        stepy = big if dy == 0 else (cast(1) / abs(dy)) * res
        start = zero
        for _ in range(rows + cols + 2):
            t = min(tx, ty)
            end = z + dz * t
            if trees and extinction[iy, ix] > 0:
                b, u = base[iy, ix], top[iy, ix]
                if abs(dz) < cast(1e-12):
                    length = t - start if b <= z <= u else zero
                else:
                    t1, t2 = (b - z) / dz, (u - z) / dz
                    length = min(max(t1, t2), t) - max(min(t1, t2), start)
                if length > 0:
                    if first[i] < 0:
                        first[i] = iy * cols + ix
                        below[i] = dz > 0
                    depth[i] += extinction[iy, ix] * length
            if end < height[iy, ix]:
                kind[i], cell[i], face[i], zhit[i] = 1, iy * cols + ix, 4, height[iy, ix]
                break
            if dz >= 0 and end >= hmax:
                break
            start = t
            if tx <= ty:
                ix += sx
                tx += stepx
                side = 1 if sx > 0 else 0
            else:
                iy += sy
                ty += stepy
                side = 3 if sy > 0 else 2
            if ix < 0 or iy < 0 or ix >= cols or iy >= rows:
                if dz < 0:
                    kind[i] = 3
                break
            if end < height[iy, ix]:
                kind[i], cell[i], face[i], zhit[i] = 2, iy * cols + ix, side, end
                break


def trace_cpu(scene, origins, directions, crowns):
    if origins.ndim != 2 or origins.shape[1] != 3 or origins.shape != directions.shape:
        raise ValueError("expected paired (N, 3) rays")
    n = len(origins)
    dtype = origins.numpy().dtype
    height = scene.height.numpy()
    trees = scene.n_tree > 0
    top = scene.canopy_top.numpy()
    outputs = (np.zeros(n, np.int64), np.full(n, -1, np.int64), np.full(n, -1, np.int64),
               np.zeros(n, dtype), np.zeros(n, dtype), np.full(n, -1, np.int64), np.zeros(n, bool))
    _march(origins.numpy(), directions.numpy(), height, scene.canopy_base.numpy(), top,
           scene.crown_extinction.numpy(), trees, dtype.type(scene.res),
           max(height.max(), top.max()) if trees else height.max(), *outputs)
    return tuple(torch.from_numpy(a) for a in (outputs if crowns else outputs[:4]))

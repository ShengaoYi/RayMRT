"""Fuse directional radiance construction without changing the final Torch reduction."""
from numba import njit, prange
import numpy as np
import torch


@njit(parallel=True, cache=True, fastmath=False)
def _light(ids, crowns, share, values, sky, has_trees):
    rows, cols = ids.shape
    out = np.empty(ids.shape, dtype=values.dtype)
    cast = values.dtype.type
    one = cast(1)
    for i in prange(rows):
        for j in range(cols):
            k = ids[i, j]
            v = values[k + 2]
            p = one
            if has_trees and share[i, j] != 255:
                p = cast(share[i, j]) / cast(255)
                v = p * v + (one - p) * values[crowns[i, j] + 2]
            if k == -1:
                v += p * sky[j]
            out[i, j] = v
    return out


def integrate(walker, values, sky):
    trees = walker.through is not None
    ids = walker.table.numpy()
    crown = walker.crown.numpy() if trees else ids
    share = walker.through.numpy() if trees else np.empty((0,0), dtype=np.uint8)
    return torch.from_numpy(_light(ids, crown, share, values.numpy(), sky.numpy(), trees))


@njit(parallel=True, cache=True, fastmath=False)
def _lookup(ids, values):
    out = np.empty(ids.shape, dtype=values.dtype)
    for i in prange(ids.shape[0]):
        for j in range(ids.shape[1]):
            out[i, j] = values[ids[i, j]]
    return out


def surface_mean(ids, values):
    # The original Torch reduction keeps its order and dtype.
    return torch.from_numpy(_lookup(ids.numpy(), values.numpy())).mean(dim=1)

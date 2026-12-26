"""Evaluate the staggered-grid flux differences without padded 3D fields."""
from numba import njit, prange
import numpy as np
import torch


@njit(cache=True, parallel=True, fastmath=False)
def _apply(p, cx, cy, cz, solid):
    nz, ny, nx = p.shape
    out = np.empty_like(p)
    zero = p.dtype.type(0)
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                c = p[k,j,i]
                xp = p[k,j,i+1] if i+1 < nx else zero
                xm = p[k,j,i-1] if i else zero
                yp = p[k,j+1,i] if j+1 < ny else zero
                ym = p[k,j-1,i] if j else zero
                zp = p[k+1,j,i] if k+1 < nz else zero
                zm = p[k-1,j,i] if k else zero
                dx = cx[k,j,i+1] * (xp-c) - cx[k,j,i] * (c-xm)
                dy = cy[k,j+1,i] * (yp-c) - cy[k,j,i] * (c-ym)
                dz = cz[k+1,j,i] * (zp-c) - cz[k,j,i] * (c-zm)
                out[k,j,i] = -(dx + dy + dz) + solid[k,j,i] * c
    return out


def apply(op, phi):
    return torch.from_numpy(_apply(phi.numpy(), op.cx.numpy(), op.cy.numpy(), op.cz.numpy(), op.solid.numpy()))

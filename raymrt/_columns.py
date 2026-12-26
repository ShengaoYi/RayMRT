"""Independent row-major Thomas systems; no reassociation or fused multiply-add."""
from numba import njit, prange
import numpy as np
import torch


@njit(parallel=True, cache=True, fastmath=False, error_model='numpy')
def _solve(lower, diag, upper, rhs, d0, r0):
    out = np.empty_like(rhs)
    for i in prange(len(diag)):
        cp = np.empty(diag.shape[1], dtype=diag.dtype)
        cp[0] = upper[i, 0] / d0[i]
        out[i, 0] = r0[i] / d0[i]
        for j in range(1, diag.shape[1]):
            d = diag[i, j] - lower[i, j] * cp[j-1]
            cp[j] = upper[i, j] / d
            out[i, j] = (rhs[i, j] - lower[i, j] * out[i, j-1]) / d
        for j in range(diag.shape[1]-2, -1, -1):
            out[i, j] -= cp[j] * out[i, j+1]
    return out


def solve(lower, diag, upper, rhs, d0=None, r0=None):
    arrays = (lower, diag, upper, rhs, diag[:, 0] if d0 is None else d0, rhs[:, 0] if r0 is None else r0)
    return torch.from_numpy(_solve(*(a.numpy() for a in arrays)))


@njit(parallel=True, cache=True, fastmath=False, error_model="numpy")
def _dry(old, c_dt, diag, g, eps, source, h, ta, h_in, t_in, steps, iterations, sigma):
    """Advance each dry column independently, reusing its scratch rows."""
    cast = old.dtype.type
    out = old.copy()
    conducted = np.zeros(len(old), dtype=old.dtype)
    released = np.zeros_like(conducted)
    n = old.shape[1] - 1
    for i in prange(len(old)):
        cp = np.empty(n + 1, dtype=old.dtype)
        rhs = np.empty_like(cp)
        emiss = eps[i] * cast(sigma)
        coeff = cast(4) * eps[i] * cast(sigma)
        for _ in range(steps):
            for j in range(n+1):
                rhs[j] = c_dt[i, j] * out[i, j]
            rhs[n] += h_in[i] * t_in[i]
            guess = out[i, 0]
            for _ in range(iterations):
                tk = guess + cast(273.15)
                rad = coeff * (tk * tk * tk)
                d = diag[i, 0] + (rad + h[i])
                r = rhs[0] + (source[i] - emiss * np.power(tk, cast(4)) + rad * guess + h[i] * ta[i])
                cp[0] = -g[i, 0] / d
                out[i, 0] = r / d
                for j in range(1, n+1):
                    a = -g[i, j-1]
                    d = diag[i, j] - a * cp[j-1]
                    if j < n:
                        cp[j] = -g[i, j] / d
                    out[i, j] = (rhs[j] - a * out[i, j-1]) / d
                for j in range(n-1, -1, -1):
                    out[i, j] -= cp[j] * out[i, j+1]
                guess = out[i, 0]
            conducted[i] += g[i, 0] * (out[i, 0] - out[i, 1]) / cast(steps)
            released[i] += h_in[i] * (out[i, n] - t_in[i]) / cast(steps)
    return out, conducted, released


def dry(arrays, steps, iterations, sigma):
    values = _dry(*(a.numpy() for a in arrays), steps, iterations, sigma)
    return tuple(torch.from_numpy(a) for a in values)

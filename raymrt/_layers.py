"""Dry graph implementation. Inputs and outputs inside the graph are node-major."""
import ctypes as ct
import os

import torch
from ._native import _library
from .conduction import SBC


def solve(old, c_dt, diag, g, d0, r0, inside, surface):
    n, rows = old.shape
    args = (old, c_dt, diag, g, d0, r0, inside)
    if (not old.is_cuda or old.dtype not in (torch.float32,torch.float64)
            or n not in (13,15) or not 0 < old.numel() < 2**31
            or diag.shape != old.shape or c_dt.shape != old.shape or g.shape != (n-1,rows)
            or any(x.shape != (rows,) for x in args[4:])
            or any(x.device != old.device or x.dtype != old.dtype or not x.is_contiguous() for x in args)):
        raise ValueError("Invalid layer inputs")
    out = old.new_empty((rows,) if surface else old.shape)
    ptrs = (ct.c_void_p*8)(*(x.data_ptr() for x in (*args,out)))
    fn = _library(os.environ['RAYMRT_LIB'],True).ray_layers
    fn.argtypes = [ct.POINTER(ct.c_void_p),ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int]
    with torch.cuda.device(old.device):
        rc = fn(ptrs,rows,n,torch.cuda.current_stream().cuda_stream,old.element_size(),surface)
    if rc:
        raise RuntimeError(f"CUDA layers failed {rc}")
    return out


def advance(inputs, steps, iterations):
    h_in, old, c_dt, diag, g, eps, source, h_out, ta, t_in = inputs
    conducted = torch.zeros_like(source)
    released = torch.zeros_like(source)
    inside = h_in * t_in
    convective = h_out * ta
    for _ in range(steps):
        rhs0 = c_dt[0] * old[0]
        guess = old[0]
        for j in range(iterations):
            tk = guess + 273.15
            radiative = 4.0 * eps * SBC * tk ** 3
            d0 = diag[0] + (radiative + h_out)
            r0 = rhs0 + (source - eps * SBC * tk ** 4 + radiative * guess + convective)
            surface = j+1 < iterations
            new = solve(old, c_dt, diag, g, d0, r0, inside, surface)
            if surface:
                guess = new
        conducted += g[0] * (new[0] - new[1]) / steps
        released += h_in * (new[-1] - t_in) / steps
        old = new
    return old.T, conducted, released, torch.zeros_like(source)

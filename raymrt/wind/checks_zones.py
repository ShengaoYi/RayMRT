"""Checks of the empirical zones and profiles (wind step 3).

There is no exact solution for the zones; what can be checked is that the
code does what the rules say:

1. zone sizes: the lengths and heights of the zones on the raster match the
   formulas (URock Appendix A / CalculatesIndicators.zoneProperties) to a cell;
2. wind factors: every cell of every zone on the centre line of a block has
   the value of the URock formula, recomputed here independently;
3. rotation: turning the raster by 90 degrees together with the wind turns
   the field and leaves the speeds unchanged;
4. street canyon: zone present, recirculation in the right sense;
5. profiles: Hanna-Britter z0 and d are continuous, the urban profile is
   continuous at H_r, lambda_f of a cube array is exact;
6. vegetation factor: recomputed independently at sample heights.
"""

from __future__ import annotations

import math

import numpy as np

from .grid import WindGrid
from .profiles import hanna_britter, log_law, morphology, power_law, urban_law
from .solver import balance
from .zones import ZONE_CODE, vegetation_factor, zone_field

PROFILE = power_law(5.0, 10.0, 0.16)


def _block(ny, nx, r0, r1, c0, c1, h):
    a = np.zeros((ny, nx))
    a[r0:r1, c0:c1] = h
    return a


CASES = {   # name: (cross-wind width W, along-wind length L, height H), wind from the west
    "cube 20 m": (20, 20, 20),
    "AIJ A shape (b = 16, h = 2b)": (16, 16, 32),
    "slab 60 x 10 x 15 m": (60, 10, 15),
}


def _case_grid(W, L, H, res=1.0):
    ny = int(W + 160)
    nx = int(L + 30 + 3.5 * 4 * max(W, H))
    r0, c0 = 80, 30 + int(2 * max(W, H))
    h = _block(ny, nx, r0, r0 + W, c0, c0 + L, H)
    return WindGrid(h, res, dz=1.0), (r0, c0)


def expected_sizes(W, L, H):
    """URock zone sizes for a rectangle facing the wind (W_eff = W, L_eff = L)."""
    r = 0.67 * min(H, W) + 0.33 * max(H, W)
    lr = 1.8 * W / ((L / H) ** 0.3 * (1 + 0.24 * W / H))
    return {"Lf": 1.5 * W / (1 + 0.8 * W / H), "Lfv": 0.6 * W / (1 + 0.8 * W / H), "Lr": lr, "Lw": 3 * lr,
            "Hcm": 0.22 * r, "Lcp": 0.9 * r}


def check_zone_sizes():
    rows = []
    for name, (W, L, H) in CASES.items():
        grid, (r0, c0) = _case_grid(W, L, H)
        u0, v0, w0, info = zone_field(grid, PROFILE, 270.0)
        exp = expected_sizes(W, L, H)
        frame = info["frames"][1]
        zone = info["zone"]
        row = r0 + W // 2
        x = (np.arange(grid.nx) + 0.5) * grid.res
        up, dn = c0 * grid.res, (c0 + L) * grid.res
        k0 = 0
        line = zone[k0, row]
        measured = {}
        disp = np.nonzero((line == ZONE_CODE["displacement"]) | (line == ZONE_CODE["vortex"]))[0]
        measured["Lf"] = up - (x[disp].min() - 0.5 * grid.res) if disp.size else 0.0
        cav = np.nonzero(line == ZONE_CODE["cavity"])[0]
        measured["Lr"] = x[cav].max() + 0.5 * grid.res - dn if cav.size else 0.0
        wake_any = np.nonzero((zone[:, row] == ZONE_CODE["wake"]).any(axis=0))[0]
        measured["Lw"] = x[wake_any].max() + 0.5 * grid.res - dn if wake_any.size else 0.0
        roof = np.nonzero((zone[:, row] == ZONE_CODE["rooftop"]).any(axis=1))[0]
        measured["Hcm"] = grid.z_faces_np[roof.max() + 1] - H if roof.size else 0.0
        out = {"case": name}
        for key in ("Lf", "Lr", "Lw", "Hcm"):
            out[f"{key} formula"] = exp[key]
            out[f"{key} code"] = frame[key]
            out[f"{key} on raster"] = measured[key]
        rows.append(out)
    return rows


def _formula_centre_line(grid, frame, zone_code, row, H, profile, up, dn, dt, half_width):
    """URock factors on the centre line of a block facing a westerly wind,
    recomputed from the rules (no shared code with zones.py). ``dt``: cross-wind
    offset of the line from the block centre (half-ellipse and lateral factors)."""
    vp = lambda zz: float(profile(np.array([zz]))[0])
    ell = math.sqrt(1 - (dt / half_width) ** 2)
    lateral = ((half_width - abs(dt)) / half_width) ** 0.25
    z = grid.z_np
    x = (np.arange(grid.nx) + 0.5) * grid.res
    along = np.full((grid.nz, grid.nx), np.nan)
    w = np.full((grid.nz, grid.nx), np.nan)
    for k, zz in enumerate(z):
        for i, xx in enumerate(x):
            c = zone_code[k, row, i]
            if c == ZONE_CODE["displacement"]:
                along[k, i], w[k, i] = 0.4 * (zz / H) ** 0.16 * vp(H), 0.0
            elif c == ZONE_CODE["vortex"]:
                rel = (up - xx) / (frame["Lfv"] * ell)
                along[k, i] = -(0.6 * math.cos(math.pi * zz / (0.5 * H)) + 0.05) * 0.6 * math.sin(math.pi * rel) * vp(H)
                w[k, i] = (-0.1 * math.cos(math.pi * rel) - 0.05) * vp(H)
            elif c == ZONE_CODE["cavity"]:
                rel = (xx - dn) / (frame["Lr"] * ell)
                along[k, i] = -(1 - rel / math.sqrt(1 - (zz / H) ** 2)) ** 2 * lateral * vp(H)
                w[k, i] = 0.0
            elif c == ZONE_CODE["wake"]:
                dy = xx - dn
                along[k, i] = (1 - (frame["Lr"] * ell / dy) ** 1.5 * (1 - (zz / H) ** 2) ** 0.75) * vp(zz)
                w[k, i] = 0.0
            elif c == ZONE_CODE["rooftop"]:
                dy = xx - up
                hr = frame["Hcm"] * math.sqrt(1 - ((dy - frame["Lcp"] / 2) / frame["Lcp"]) ** 2)
                g = H + hr - zz
                along[k, i] = -(g / profile.z_ref) ** 0.16 * abs(g) / hr * profile.v_ref
                w[k, i] = 0.0
            elif c == ZONE_CODE["none"] and not grid.solid_np[k, row, i]:
                along[k, i], w[k, i] = vp(zz), 0.0
    return along, w


def check_wind_factors():
    rows = []
    for name, (W, L, H) in CASES.items():
        grid, (r0, c0) = _case_grid(W, L, H)
        _, _, _, info = zone_field(grid, PROFILE, 270.0)
        row = r0 + W // 2
        exp_a, exp_w = _formula_centre_line(grid, info["frames"][1], info["zone"], row, H, PROFILE,
                                            c0 * grid.res, (c0 + L) * grid.res, (row + 0.5) - (r0 + W / 2), W / 2)
        got_a = info["along"][:, row, :]
        got_w = info["centre"][2][:, row, :]
        for zname, code in ZONE_CODE.items():
            m = (info["zone"][:, row, :] == code) & np.isfinite(exp_a)
            if not m.any():
                continue
            rows.append({"case": name, "zone": zname, "cells on centre line": int(m.sum()),
                         "max |along - formula| (m/s)": float(np.max(np.abs(got_a[m] - exp_a[m]))),
                         "max |w - formula| (m/s)": float(np.max(np.abs(got_w[m] - exp_w[m]))),
                         "range of along (m/s)": f"{got_a[m].min():.2f} .. {got_a[m].max():.2f}"})
    return rows


def check_rotation():
    """Two blocks; raster turned 90 deg counter-clockwise with the wind."""
    h = np.zeros((90, 130))
    h[30:60, 30:42] = 15.0
    h[20:45, 70:90] = 24.0
    out = []
    for direction, turned in ((270.0, 180.0), (300.0, 210.0)):
        g1, g2 = WindGrid(h, 1.0, dz=1.0), WindGrid(np.rot90(h), 1.0, dz=1.0)
        f1 = zone_field(g1, PROFILE, direction)[3]
        f2 = zone_field(g2, PROFILE, turned)[3]
        s1 = np.hypot(f1["centre"][0], f1["centre"][1])
        s2 = np.hypot(f2["centre"][0], f2["centre"][1])
        out.append({"wind": direction, "turned wind": turned,
                    "max |speed difference| (m/s)": float(np.max(np.abs(np.rot90(s1, axes=(1, 2)) - s2))),
                    "max |w difference| (m/s)": float(np.max(np.abs(np.rot90(f1["centre"][2], axes=(1, 2))
                                                                     - f2["centre"][2]))),
                    "cells with a different zone": int((np.rot90(f1["zone"], axes=(1, 2)) != f2["zone"]).sum())})
    return out


def check_canyon(gap=15.0, height=15.0, directions=(270.0, 240.0)):
    """Two long slabs across the wind; canyon of aspect ratio height/gap."""
    g = int(gap)
    h = np.zeros((160, 120))
    h[20:140, 40:50] = height
    h[20:140, 50 + g:60 + g] = height
    rows = []
    for direction in directions:
        grid = WindGrid(h, 1.0, dz=1.0)
        u0, v0, w0, info = zone_field(grid, PROFILE, direction)
        u, v, w, _ = balance(grid, u0, v0, w0)
        canyon = info["zone"] == ZONE_CODE["canyon"]
        r = 80
        kc = int(height // 2)
        xi_cells = np.arange(50, 50 + g)                     # canyon columns
        # formula at mid-canyon, half height
        xi = (xi_cells + 0.5 - 50) / gap
        q = xi * (1 - xi)
        delta = math.radians(direction - 270.0)
        span = gap / math.cos(delta)                          # gap measured along the wind (URock)
        F = (span / height) ** 2 / (1 + (span / height) ** 2)
        vp = float(PROFILE(np.array([height]))[0])
        along_f = (1 - math.cos(delta) ** 2 * (1 + 4 * q)) * F * vp
        w_f = -np.abs(0.5 * (1 - 2 * xi)) * (1 - 2 * (1 - xi)) * F * vp
        cross_f = math.copysign(1, -delta) * math.sin(2 * abs(delta)) * (0.5 + 2 * q) * F * vp
        cu, cv = math.cos(math.radians(270 - direction)), 0.0
        cross_got = info["cross"][kc, r, xi_cells]
        wc = 0.5 * (w[kc, r, xi_cells] + w[kc + 1, r, xi_cells])
        rows.append({"wind": direction, "canyon cells": int(canyon.sum()),
                     "max |along - formula| (initial)": float(np.max(np.abs(info["along"][kc, r, xi_cells] - along_f))),
                     "max |w - formula| (initial)": float(np.max(np.abs(info["centre"][2][kc, r, xi_cells] - w_f))),
                     "max |cross - formula| (initial)": float(np.max(np.abs(np.abs(cross_got) - np.abs(cross_f)))),
                     "balanced: w near upwind wall": float(wc[:3].mean()),
                     "balanced: w near downwind wall": float(wc[-3:].mean()),
                     "balanced: u at 1.5 m, mid-canyon": float(0.5 * (u[1, r, 50 + g // 2] + u[1, r, 51 + g // 2]))})
    return rows


def check_profiles():
    rows = []
    for lf in (0.05, 0.15):
        a, b = hanna_britter(lf - 1e-9, 10.0), hanna_britter(lf + 1e-9, 10.0)
        rows.append({"check": f"Hanna-Britter continuity at lambda_f = {lf}",
                     "value": max(abs(a[0] - b[0]), abs(a[1] - b[1]))})
    z0, d = hanna_britter(0.25, 10.0)
    prof = urban_law(5.0, 30.0, z0, d, 10.0, 0.25)
    rows.append({"check": "urban profile jump at H_r (m/s)",
                 "value": float(abs(prof(np.array([10.0 - 1e-9]))[0] - prof(np.array([10.0]))[0]))})
    h = np.zeros((120, 120))
    for i in range(6):
        for j in range(6):
            h[5 + 20 * i:15 + 20 * i, 5 + 20 * j:15 + 20 * j] = 10.0
    m = morphology(h, 1.0, 270.0)
    rows.append({"check": "lambda_f of 6 x 6 cubes (exact 0.25)", "value": m["lambda_f"]})
    rows.append({"check": "H_r of the cubes (exact 10)", "value": m["H_r"]})
    rows.append({"check": "z0 / H_r, d / H_r (Hanna-Britter, lambda_f 0.25)", "value": f"{m['z0'] / 10:.3f}, {m['d'] / 10:.3f}"})
    m45 = morphology(h, 1.0, 225.0)
    rows.append({"check": "lambda_f of the cubes, wind 45 deg off (raster)", "value": m45["lambda_f"]})
    return rows


def check_vegetation(z0=1.0, attenuation=1.0):
    z = np.array([1.0, 3.0, 5.0, 8.0, 11.0, 15.0])
    top, bot = np.full((1, 2), 10.0), np.full((1, 2), 4.0)
    tree = np.ones((1, 2), bool)
    built = np.array([[True, False]])
    got = vegetation_factor(z, top, bot, tree, built, z0, attenuation)
    rows = []
    for k, zz in enumerate(z):
        ht, d = 10.0, 1.5
        crown = 4.0 < zz < 10.0
        e = math.exp(attenuation * (zz / ht - 1)) if crown else 1.0
        if zz < ht:
            b = math.log(ht / z0) / math.log(zz / z0) * e if zz > z0 else e
        else:
            b = 1.0
        if zz > ht:
            o = math.log((zz - d) / z0) / math.log(zz / z0)
        else:
            o = math.log((ht - d) / z0) / math.log(ht / z0) * e
        b, o = min(max(b, 0), 1), min(max(o, 0), 1)
        rows.append({"z (m)": zz, "built-up: code": got[k, 0, 0], "built-up: formula": b,
                     "open: code": got[k, 0, 1], "open: formula": o})
    return rows

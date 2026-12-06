"""Helpers for the wind-tunnel comparison (wind step 4): AIJ cases from the
URock evaluation package (Bernard 2023, Zenodo doi:10.5281/zenodo.7681245).

The package holds, for every AIJ case, the building / tree polygons used by
URock and QUIC-URB, the URock 3-D wind field (netCDF, group "3D_wind"), and
point tables (comparison*.shp) with the AIJ measurement and the URock and
QUIC-URB values at every measurement point. The AIJ inflow profile itself
is in the AIJ spreadsheets (not in the package); here it is read from the
upstream edge of the URock field, which URock initialises with that profile.
"""

from __future__ import annotations

import math

import numpy as np
import shapely

from .profiles import Profile


def rasterize(geometries, values, x0, y_top, ny, nx, res):
    """Raster (ny, nx) holding, in every cell whose centre lies in a polygon,
    the polygon's value (largest when polygons overlap). Row 0 is north."""
    out = np.zeros((ny, nx))
    xc = x0 + (np.arange(nx) + 0.5) * res
    yc = y_top - (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xc, yc)
    for geom, value in zip(geometries, values):
        if geom is None or geom.is_empty:
            continue
        minx, miny, maxx, maxy = geom.bounds
        c0, c1 = max(int((minx - x0) / res) - 1, 0), min(int((maxx - x0) / res) + 2, nx)
        r0, r1 = max(int((y_top - maxy) / res) - 1, 0), min(int((y_top - miny) / res) + 2, ny)
        if c1 <= c0 or r1 <= r0:
            continue
        inside = shapely.contains_xy(geom, X[r0:r1, c0:c1], Y[r0:r1, c0:c1])
        block = out[r0:r1, c0:c1]
        block[inside] = np.maximum(block[inside], value)
    return out


def urock_inflow_profile(dataset, direction_deg, share=0.03):
    """Speed profile at the upstream edge of a URock 3-D field (xarray group
    "3D_wind"): median over the most upstream ``share`` of the columns.
    Returns a Profile (constant above the top; reference = top value, as URock
    does when no reference wind is given)."""
    lon, lat = dataset.lon.values, dataset.lat.values
    east = lon * math.cos(math.radians(float(np.mean(lat))))
    a = math.radians(direction_deg)
    s = -math.sin(a) * east - math.cos(a) * lat              # along the wind (towards)
    speed = np.hypot(dataset.windSpeed_x.values, dataset.windSpeed_y.values)
    cut = np.quantile(s, share)
    columns = speed[s <= cut]                                 # (n, nz)
    prof = np.median(columns, axis=0)
    z = dataset.Z.values.astype(float)
    keep = z > 0
    zk, pk = np.concatenate([[0.0], z[keep]]), np.concatenate([[0.0], prof[keep]])
    return Profile(lambda q: np.interp(q, zk, pk), float(pk[-1]), float(zk[-1]), "AIJ inflow (URock edge)")


def sample(grid, u, v, w, x0, y_top, xs, ys, z):
    """Horizontal speed, total speed and vertical velocity at points (map
    coordinates xs, ys; height z), trilinear between cell centres; solid
    cells count as still air."""
    uc = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
    vc = 0.5 * (v[:, 1:, :] + v[:, :-1, :])
    wc = 0.5 * (w[1:] + w[:-1])
    uc, vc, wc = (a.cpu().numpy() * (~grid.solid_np) for a in (uc, vc, wc))
    fc = (np.asarray(xs) - x0) / grid.res - 0.5
    fr = (y_top - np.asarray(ys)) / grid.res - 0.5
    zc = grid.z_np
    k = np.clip(np.searchsorted(zc, z) - 1, 0, grid.nz - 2)
    fk = np.clip((z - zc[k]) / (zc[k + 1] - zc[k]), 0, 1)

    def tri(a):
        out = np.zeros(len(fc))
        c0 = np.clip(np.floor(fc).astype(int), 0, grid.nx - 2)
        r0 = np.clip(np.floor(fr).astype(int), 0, grid.ny - 2)
        tc, tr = np.clip(fc - c0, 0, 1), np.clip(fr - r0, 0, 1)
        for dk, wk in ((0, 1 - fk), (1, fk)):
            for dr, wr in ((0, 1 - tr), (1, tr)):
                for dc, wcol in ((0, 1 - tc), (1, tc)):
                    out += wk * wr * wcol * a[k + dk, r0 + dr, c0 + dc]
        return out
    uu, vv, ww = tri(uc), tri(vc), tri(wc)
    return np.hypot(uu, vv), np.sqrt(uu ** 2 + vv ** 2 + ww ** 2), ww


def scores(model, observed, reference, d=0.25, w=0.05):
    """Bias, RMSE, correlation and hit rate (|model - obs| <= d |obs| or
    <= w x reference speed; VDI 3783-9 style) of paired values."""
    m, o = np.asarray(model, float), np.asarray(observed, float)
    ok = np.isfinite(m) & np.isfinite(o)
    m, o = m[ok], o[ok]
    err = m - o
    hit = (np.abs(err) <= d * np.abs(o)) | (np.abs(err) <= w * reference)
    return {"n": int(ok.sum()), "bias": float(err.mean()), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r": float(np.corrcoef(m, o)[0, 1]) if m.size > 2 else float("nan"), "hit rate": float(hit.mean())}

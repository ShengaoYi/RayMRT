"""Empirical (Röckle) zones of the initial wind field, on the raster.

Rules from QUIC-URB as implemented in URock (Bernard et al. 2023, Appendix A
and B; checked against the URock source in UMEP-processing, functions/URock:
CalculatesIndicators.zoneProperties, Zones.py, InitWindField.py). URock works
on building polygons; here a building block is a 4-connected group of raster
cells, and every zone is evaluated per cross-wind strip of one cell width.

Wind frame: e = unit vector the wind blows towards; for a cell centre p,
s = p . e (along wind) and t = p . e_perp (cross wind, e_perp = (-e_y, e_x)).

Per block (height H = mean height of its cells; W, L = cross-wind and
along-wind extent of its footprint; A_B its area; A_BBox = W L):

    W_eff = W A_B / A_BBox,   L_eff = L A_B / A_BBox             (URock A4-A5)
    Lf  = 1.5 W_eff / (1 + 0.8 W_eff / H)    displacement        (Bagal et al. 2004)
    Lfv = 0.6 W_eff / (1 + 0.8 W_eff / H)    displacement vortex
    Lr  = 1.8 W_eff / ((L_eff/H)^0.3 (1 + 0.24 W_eff / H))  cavity (Fackrell 1984)
    Lw  = 3 Lr                               wake               (Kaplan & Dinar 1996)
    Hcm = 0.22 R, Lcp = 0.9 R,  R = 0.67 min(H, W_eff) + 0.33 max(H, W_eff)  rooftop

The zones are half-ellipses in plan: at cross-wind offset dt from the block
centre the local zone length is L_zone sqrt(1 - (dt / (W/2))²), measured
from the upwind facade (displacement) or downwind facade (cavity, wake) of
that strip. With Dy the along-wind distance from the facade, D0 the local
length and rel = Dy / D0 (wind factors multiply the profile at the height
named in brackets; "along" is along the wind, "cross" across it):

    displacement  z < 0.6 H sqrt(1 - rel²):   along = 0.4 (z/H)^0.16           [V(H)]
    vortex        z < 0.5 H sqrt(1 - rel²), facade within 15 deg of normal:
                  along = -(0.6 cos(pi z / (0.5 H)) + 0.05) 0.6 sin(pi rel)
                  w     = -0.1 cos(pi rel) - 0.05                               [V(H)]
    cavity        z < H sqrt(1 - rel²):
                  along = -(1 - rel / sqrt(1 - (z/H)²))² ((W/2 - |dt|)/(W/2))^0.25   [V(H)]
    wake          cavity top <= z < H sqrt(1 - (Dy/Lw_loc)²):
                  all components x (1 - (Lr_loc / Dy)^1.5 (1 - (z/H)²)^0.75)          [V(z)]
    rooftop       facade within 15 deg of normal, on the roof from the upwind edge to Lcp:
                  Hr = Hcm sqrt(1 - ((Dy - Lcp/2) / Lcp)²), H < z < H + Hr
                  along = -((H + Hr - z) / z_ref)^0.16 |H + Hr - z| / Hr           [V_ref]
    street canyon where the cavity of a block reaches the upwind facade of
                  another block (its facade within 60 deg of normal);
                  S = gap along the wind, xi = Dy / S, Hc = min(H_up, H_down),
                  dH = H_down - H_up, F = (1 + 0.6 dH / (Hc + |0.6 dH|)) (S/Hc)² / (1 + (S/Hc)²),
                  delta = angle between the wind and the downstream facade normal,
                  z < min(H_up sqrt(1 - (Dy/Lr_loc)²), Hc):
                  along = (1 - cos² delta (1 + 4 xi (1 - xi))) F
                  cross = sin(2 delta) (0.5 + 2 xi (1 - xi)) F
                  w     = -|0.5 (1 - 2 xi)| (1 - 2 (1 - xi)) F                     [V(H_up)]

Overlaps (URock GlobalVariables.UPSTREAM_PRIORITY_TABLES): street canyon (1)
> cavity (2) > rooftop, vortex (3) > displacement (4); between blocks of
equal priority the most upstream block wins. Wakes do not compete: as in
URock (UPSTREAM_WEIGHTING_TABLES) the wake weight of the most upstream
block multiplies whatever value the point has (profile or another zone).

Vegetation (URock calculates3dVegWindFactor; Nelson et al. 2009), a factor
on the wind in tree columns, clipped to [0, 1]; z0 is the area's roughness
length, a the attenuation coefficient (URock default 1), Ht the crown top:
    built-up (column inside a building wake), z < Ht:
        crown:  ln(Ht/z0)/ln(z/z0) exp(a (z/Ht - 1));  trunk: ln(Ht/z0)/ln(z/z0)
    open (elsewhere), d = 0.15 Ht:
        z > Ht: ln((z - d)/z0) / ln(z/z0)
        crown:  ln((Ht - d)/z0)/ln(Ht/z0) exp(a (z/Ht - 1));  trunk: ln((Ht - d)/z0)/ln(Ht/z0)

Tree wake (not in URock or QUIC-URB; the isolated-tree wake of QES-Winds,
Margairaz et al. 2022, constants read from the QES-Public source,
CanopyIsolatedTree): behind every tree patch (4-connected crown cells, H its
mean crown top, W its cross-wind extent) the wind is multiplied by
1 - deficit, with xh = x / H the distance downwind of the patch (from half a
tree height, at most half the patch length, inside its lee edge):

    B(xh)  = 0.05 xh + 2.12            (xh < 7.77),   1.70 xh^0.19   beyond
    c(xh)  = 0.0525 (9.33 - 0.63 xh)   (xh < 7.77),   0.0525 x 90.68 xh^-1.48 beyond
    q      = (dt / ((B + 1.15) W))² + ((z - H/2) / ((B - 1.15) H))²
    deficit = c exp(-q / 0.083)   where q < 0.25 and xh <= 11

(0.0525 = 0.323 / 6.15, the friction velocity over the wind speed of the QES
default.) QES scales both axes of the wake section with H; here the
horizontal axis scales with the crown width W. Where wakes of several
patches overlap the largest deficit applies (as in QES).

Not carried over from URock (noted in docs/wind_CN.md): rooftop corner
zones, the "backward" cavity/wake zones, stacked blocks of different heights
inside one building, per-facade (rather than per-block) orientation.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

from .profiles import components

PRIORITY = {"canyon": 1, "cavity": 2, "rooftop": 3, "vortex": 3, "displacement": 4, "wake": 5}
ZONE_CODE = {"none": 0, "displacement": 1, "vortex": 2, "cavity": 3, "wake": 4, "rooftop": 5, "canyon": 6}


def label_blocks(height, threshold=0.0):
    """4-connected building blocks: labels (0 = ground) and mean height per label."""
    h = np.asarray(height, float)
    labels, n = ndimage.label(h > threshold)
    heights = np.zeros(n + 1)
    if n:
        heights[1:] = ndimage.mean(h, labels, index=np.arange(1, n + 1))
    return labels, heights


def _orientation(rr, cc):
    """Axis angle (rad, 0..pi/2) of the smallest-area rectangle around the cells."""
    corners = np.concatenate([np.stack([cc + dx, rr + dy], 1) for dx in (0, 1) for dy in (0, 1)])
    best, angle = np.inf, 0.0
    for deg in range(90):
        a = math.radians(deg)
        x = corners[:, 0] * math.cos(a) + corners[:, 1] * math.sin(a)
        y = -corners[:, 0] * math.sin(a) + corners[:, 1] * math.cos(a)
        area = (x.max() - x.min()) * (y.max() - y.min())
        if area < best - 1e-9:
            best, angle = area, a
    return angle


def block_geometry(labels):
    """The parts of the block geometry that do not depend on the wind
    direction: cells (rows, cols) and footprint axis of every block."""
    out = {}
    for b, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        rr, cc = np.nonzero(labels[sl] == b)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        out[b] = (rr, cc, _orientation(rr, cc))
    return out


def prepare_blocks(height, threshold=0.0):
    """Labels, heights and direction-free geometry of the blocks of a height
    raster: compute once, pass as ``blocks`` to zone_field / morphology for
    every wind direction (the results are the same as without it)."""
    labels, heights = label_blocks(height, threshold)
    return labels, heights, block_geometry(labels)


def block_frames(labels, heights, res, direction_deg, geometry=None):
    """Geometry of every block in the wind frame (see module docstring).
    ``geometry``: block_geometry(labels), when already computed."""
    cu, cv = components(direction_deg)
    e = np.array([cu, cv])
    half = 0.5 * res * (abs(cu) + abs(cv))           # half extent of a cell along s and along t
    frames = {}
    if geometry is None:
        geometry = block_geometry(labels)
    for b, (rr, cc, axis) in geometry.items():
        x, y = (cc + 0.5) * res, (rr + 0.5) * res
        s, t = x * cu + y * cv, -x * cv + y * cu
        H = float(heights[b])
        W = t.max() - t.min() + 2 * half
        L = s.max() - s.min() + 2 * half
        area = rr.size * res * res
        w_eff, l_eff = W * area / (W * L), L * area / (W * L)
        # facade orientation: angle between the wind and the normal of the facade facing it
        normals = [np.array([math.cos(axis + k * math.pi / 2), math.sin(axis + k * math.pi / 2)]) for k in range(4)]
        n = max(normals, key=lambda v: float(v @ e))
        delta = math.atan2(n[0] * e[1] - n[1] * e[0], float(n @ e))        # signed, |delta| <= 45 deg
        tangent = e - float(n @ e) * n
        cross_sign = float(np.sign(-tangent[0] * cv + tangent[1] * cu)) if abs(delta) > 1e-9 else 0.0
        r_roof = 0.67 * min(H, w_eff) + 0.33 * max(H, w_eff)
        frames[b] = {
            "rows": rr, "cols": cc, "s": s, "t": t, "H": H, "W": W, "L": L, "area": area,
            "W_eff": w_eff, "L_eff": l_eff, "t_mid": 0.5 * (t.max() + t.min()),
            "s_up_min": s.min() - half, "delta": delta, "cross_sign": cross_sign,
            "Lf": 1.5 * w_eff / (1 + 0.8 * w_eff / H), "Lfv": 0.6 * w_eff / (1 + 0.8 * w_eff / H),
            "Lr": 1.8 * w_eff / ((l_eff / H) ** 0.3 * (1 + 0.24 * w_eff / H)),
            "Hcm": 0.22 * r_roof, "Lcp": 0.9 * r_roof, "C1": 1 + 0.05 * w_eff / H,
        }
        frames[b]["Lw"] = 3 * frames[b]["Lr"]
    return frames


def _crossings(x, y, res, cu, cv, width):
    """Where the centre lines of the cross-wind strips cross square cells.

    Strip k covers k width <= t < (k+1) width; its centre line is
    t = (k + 1/2) width. For every (cell, strip) pair whose line crosses the
    cell (centre x, y, side res), returns the strip index and the along-wind
    interval [lo, hi] of the crossing. Exact for any wind direction, so the
    facade of a block is found to the strip width, not to a cell."""
    t = -x * cv + y * cu
    half = 0.5 * res * (abs(cu) + abs(cv))
    k_lo = np.ceil((t - half) / width - 0.5 - 1e-9).astype(np.int64)
    k_hi = np.floor((t + half) / width - 0.5 + 1e-9).astype(np.int64)
    count = np.maximum(k_hi - k_lo + 1, 0)
    owner = np.repeat(np.arange(x.size), count)
    k = k_lo[owner] + (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count))
    tc = (k + 0.5) * width
    xo, yo = x[owner], y[owner]
    lo, hi = np.full(k.size, -np.inf), np.full(k.size, np.inf)
    # p(s) = s e + tc e_perp with e = (cu, cv), e_perp = (-cv, cu)
    for centre, along, shift in ((xo, cu, -tc * cv), (yo, cv, tc * cu)):
        if abs(along) > 1e-12:
            a = (centre - 0.5 * res - shift) / along
            b = (centre + 0.5 * res - shift) / along
            lo, hi = np.maximum(lo, np.minimum(a, b)), np.minimum(hi, np.maximum(a, b))
    keep = hi > lo
    return k[keep], lo[keep], hi[keep], owner[keep]


def _segments(k, lo, hi, lab):
    """Merge the crossings of one block in one strip into continuous
    segments (a strip can cross a non-convex block several times)."""
    order = np.lexsort((lo, k, lab))
    k, lo, hi, lab = k[order], lo[order], hi[order], lab[order]
    new_group = np.ones(k.size, bool)
    new_group[1:] = (k[1:] != k[:-1]) | (lab[1:] != lab[:-1])
    gid = np.cumsum(new_group)
    shift = gid * 1e7
    reach = np.maximum.accumulate(hi + shift)
    start = new_group.copy()
    start[1:] |= (lo[1:] + shift[1:]) > reach[:-1] + 1e-9
    first = np.nonzero(start)[0]
    return lab[first], k[first], lo[first], np.maximum.reduceat(hi, first)


class _Segments:
    """Segments sorted along each strip, for looking up the walls just
    upstream and just downstream of a point."""
    BIG = 1e6

    def __init__(self, lab, k, lo, hi):
        order = np.lexsort((lo, k))
        self.lab, self.k, self.lo, self.hi = lab[order], k[order], lo[order], hi[order]
        self.key = self.k * self.BIG + self.lo

    def around(self, k, s):
        """For points (strip k, along-wind s): index of the next segment
        downstream and of the previous one upstream (-1 if none), and of the
        segment containing the point (-1 if none)."""
        n = self.key.size
        i = np.searchsorted(self.key, k * self.BIG + s, side="right")
        nxt = np.where((i < n) & (self.k[np.minimum(i, n - 1)] == k), i, -1)
        j = i - 1
        jj = np.maximum(j, 0)
        same = (j >= 0) & (self.k[jj] == k)
        inside = same & (self.hi[jj] > s)
        prv = np.where(same & ~inside, j, -1)
        return nxt, prv, np.where(inside, j, -1)


def zone_field(grid, profile, direction_deg, canopy_top=None, canopy_base=None, attenuation=1.0, z0=None,
               zones=("displacement", "vortex", "cavity", "wake", "rooftop", "canyon", "tree_wake"),
               facade_threshold=15.0, canyon_threshold=60.0, strip_width=None, blocks=None, coefficients=None):
    """Initial wind on the grid faces from the profile and the empirical zones.

    Returns u0, v0, w0 (tensors on the grid's faces) and a dict with the zone
    code of every cell (``ZONE_CODE``) and the block geometry.
    ``strip_width``: width of the cross-wind strips (default res / 4).
    ``blocks``: prepare_blocks(grid.height_np), to share it between directions.
    ``coefficients``: optional changes to the URock constants, for calibration
    only: {"displacement": c} replaces 0.4 in the displacement zone,
    {"wake": s} scales the wake deficit (weight 1 - s (Lr/Dy)^1.5 ...).
    None (default): the URock values."""
    uc, vc, wc, info = zone_centres(grid, profile, direction_deg, canopy_top, canopy_base, attenuation, z0, zones,
                                    facade_threshold, canyon_threshold, strip_width, blocks, coefficients)
    u0, v0, w0 = faces_from_centres(grid, uc, vc, wc)
    return u0, v0, w0, info


def zone_centres(grid, profile, direction_deg, canopy_top=None, canopy_base=None, attenuation=1.0, z0=None,
                 zones=("displacement", "vortex", "cavity", "wake", "rooftop", "canyon", "tree_wake"),
                 facade_threshold=15.0, canyon_threshold=60.0, strip_width=None, blocks=None, coefficients=None):
    """The cell-centre stage of zone_field (numpy, float64): uc, vc, wc with
    zeros in solid cells, and the info dict. Needs of ``grid`` only its
    numpy attributes (height_np, shape, z_np, solid_np, res), so it can run
    in a worker process while the main process solves another direction."""
    res = grid.res
    coefficients = coefficients or {}
    c_disp = coefficients.get("displacement", 0.4)
    s_wake = coefficients.get("wake", 1.0)
    width = res / 4 if strip_width is None else float(strip_width)
    cu, cv = components(direction_deg)
    labels, heights, geometry = prepare_blocks(grid.height_np) if blocks is None else blocks
    frames = block_frames(labels, heights, res, direction_deg, geometry)
    nz, ny, nx = grid.shape
    z = grid.z_np
    zc = z[:, None, None]
    vp = lambda height: float(profile(np.array([height]))[0])
    base = profile(z)[:, None, None] * np.ones((1, ny, nx))
    along, cross, wvel = base.copy(), np.zeros_like(base), np.zeros_like(base)
    priority = np.full(base.shape, 99, np.int8)
    code = np.zeros(base.shape, np.int8)
    wake_columns = np.zeros((ny, nx), bool)
    wake_weight = np.ones(base.shape)
    wake_set = np.zeros(base.shape, bool)

    xs, ys = (np.arange(nx) + 0.5) * res, (np.arange(ny) + 0.5) * res
    S = xs[None, :] * cu + ys[:, None] * cv
    T = -xs[None, :] * cv + ys[:, None] * cu
    building = labels > 0
    order = sorted(frames, key=lambda b: frames[b]["s_up_min"])           # upstream first
    delta_of, sign_of = np.zeros(heights.size), np.zeros(heights.size)
    for b, f in frames.items():
        delta_of[b], sign_of[b] = f["delta"], f["cross_sign"]

    rr_b, cc_b = np.nonzero(building)
    k_all, lo_all, hi_all, own = _crossings((cc_b + 0.5) * res, (rr_b + 0.5) * res, res, cu, cv, width)
    seg = _segments(k_all, lo_all, hi_all, labels[rr_b, cc_b][own])
    walls_all = _Segments(*seg)
    walls_of = {}
    jets = _jet_strips(walls_all, frames) if "channel" in zones else {}
    for b in frames:
        pick = seg[0] == b
        walls_of[b] = _Segments(*(a[pick] for a in seg))

    def put(name, mask3, a=None, c=None, w=None, rows=None, cols=None):
        """Write zone values where this zone outranks what is there."""
        p = PRIORITY[name]
        sub = (slice(None), rows, cols)
        win = mask3 & (priority[sub] > p)
        if not win.any():
            return win
        priority[sub][win] = p
        code[sub][win] = ZONE_CODE[name]
        along[sub][win] = (a if np.ndim(a) == 0 else a[win]) if a is not None else 0.0
        cross[sub][win] = (c if np.ndim(c) == 0 else c[win]) if c is not None else 0.0
        wvel[sub][win] = (w if np.ndim(w) == 0 else w[win]) if w is not None else 0.0
        return win

    for b in order:
        f = frames[b]
        H, Wh = f["H"], 0.5 * f["W"]
        reach = max(f["Lw"], f["Lf"], f["Lcp"]) + 2 * res
        r0, r1 = f["rows"].min(), f["rows"].max() + 1
        c0, c1 = f["cols"].min(), f["cols"].max() + 1
        pad = int(math.ceil(reach / res))
        rows = slice(max(r0 - pad, 0), min(r1 + pad, ny))
        cols = slice(max(c0 - pad, 0), min(c1 + pad, nx))
        s_win, t_win = S[rows, cols], T[rows, cols]
        # walls of this block just downstream (upwind facade) and upstream (downwind facade) of every cell
        k_win = np.floor(t_win / width).astype(np.int64)
        walls = walls_of[b]
        nxt, prv, within = walls.around(k_win, s_win)
        up = np.where(nxt >= 0, walls.lo[nxt], np.nan)
        dn = np.where(prv >= 0, walls.hi[prv], np.nan)
        dt = t_win - f["t_mid"]
        ell = np.sqrt(np.clip(1 - (dt / Wh) ** 2, 0, None))              # half-ellipse factor across the wind
        air2 = ~building[rows, cols]
        cos_d = math.cos(f["delta"])
        perpendicular = abs(math.degrees(f["delta"])) < facade_threshold

        # --- upstream: displacement and vortex -----------------------------------
        dy_up = up - s_win
        for name, length, frac in (("displacement", f["Lf"] * cos_d ** 2, 0.6), ("vortex", f["Lfv"] * cos_d ** 2, 0.5)):
            if name not in zones or (name == "vortex" and not perpendicular) or length <= res / 4:
                continue
            d0 = length * ell
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.where(d0 > 0, dy_up / d0, np.inf)
            ok = air2 & (dy_up > 0) & (rel < 1)
            top = frac * H * np.sqrt(np.clip(1 - rel ** 2, 0, None))
            m = ok[None] & (zc < top[None])
            if name == "displacement":
                put(name, m, a=c_disp * (zc / H) ** 0.16 * vp(H) * np.ones_like(m, float), rows=rows, cols=cols)
            else:
                rel = np.where(ok, rel, 0.0)
                a = -(0.6 * np.cos(np.pi * zc / (0.5 * H)) + 0.05) * 0.6 * np.sin(np.pi * rel)[None] * vp(H)
                w = (-0.1 * np.cos(np.pi * rel) - 0.05)[None] * vp(H) * np.ones_like(m, float)
                put(name, m, a=a, w=w, rows=rows, cols=cols)

        # --- downstream: street canyon, cavity, wake -------------------------------
        dy_dn = s_win - dn
        lc = f["Lr"] * ell
        lw = f["Lw"] * ell
        with np.errstate(invalid="ignore", divide="ignore"):
            rel_c = np.where(lc > 0, dy_dn / lc, np.inf)
            cav_top = np.where(rel_c < 1, H * np.sqrt(np.clip(1 - rel_c ** 2, 0, None)), 0.0)
        lateral = np.clip((Wh - np.abs(dt)) / Wh, 0, None) ** 0.25
        if "canyon" in zones:
            # the wall just upstream is this block's, the wall just downstream (any block) is within the cavity
            nxt_a, prv_a, _ = walls_all.around(k_win, s_win)
            ok_pair = (nxt_a >= 0) & (prv_a >= 0)
            ob = np.where(ok_pair, walls_all.lab[nxt_a], 0)
            ub = np.where(ok_pair, walls_all.lab[prv_a], 0)
            gap = np.where(ok_pair, walls_all.lo[nxt_a] - walls_all.hi[prv_a], np.inf)
            with np.errstate(invalid="ignore"):
                valid = ok_pair & (ub == b) & (gap > 0) & (gap <= lc) & (ob > 0)
            if valid.any():
                h_dn = np.where(valid, heights[ob], 0.0)
                d_dn, sg = delta_of[ob], sign_of[ob]
                valid &= np.abs(np.degrees(d_dn)) <= canyon_threshold
                hc = np.minimum(H, h_dn)
                dh = h_dn - H
                with np.errstate(invalid="ignore", divide="ignore"):
                    xi = np.where(valid, dy_dn / gap, -1.0)
                    F = (1 + 0.6 * dh / (hc + np.abs(0.6 * dh))) * (gap / hc) ** 2 / (1 + (gap / hc) ** 2)
                ok = valid & air2 & (xi > 0) & (xi < 1)
                ztop = np.minimum(cav_top, hc)
                m = ok[None] & (zc < ztop[None])
                if m.any():
                    q = xi * (1 - xi)
                    a = ((1 - np.cos(d_dn) ** 2 * (1 + 4 * q)) * F)[None] * vp(H)
                    c = (sg * np.sin(2 * np.abs(d_dn)) * (0.5 + 2 * q) * F)[None] * vp(H)
                    w = (-np.abs(0.5 * (1 - 2 * xi)) * (1 - 2 * (1 - xi)) * F)[None] * vp(H)
                    ones = np.ones_like(m, float)
                    won = put("canyon", m, a=a * ones, c=c * ones, w=w * ones, rows=rows, cols=cols)
                    if "channel" in zones and won.any():
                        lat = _channel_flow(jets, ob, k_win, gap, width, valid)
                        add = lat[None] * profile(z)[:, None, None]
                        cross[(slice(None), rows, cols)][won] += add[won]
        if "cavity" in zones:
            ok = air2 & (dy_dn > 0) & (rel_c < 1)
            m = ok[None] & (zc < cav_top[None])
            with np.errstate(invalid="ignore"):
                a = -(1 - rel_c[None] / np.sqrt(np.clip(1 - (zc / H) ** 2, 1e-12, None))) ** 2 * lateral[None] * vp(H)
            put("cavity", m, a=np.where(m, a, 0.0), rows=rows, cols=cols)
        if "wake" in zones:
            with np.errstate(invalid="ignore", divide="ignore"):
                rel_w = np.where(lw > 0, dy_dn / lw, np.inf)
            ok = air2 & (dy_dn > 0) & (rel_w < 1)
            w_top = H * np.sqrt(np.clip(1 - rel_w ** 2, 0, None))
            m = ok[None] & (zc < w_top[None]) & (zc >= cav_top[None])
            with np.errstate(invalid="ignore", divide="ignore"):
                deficit = (lc / np.maximum(dy_dn, 1e-9))[None] ** 1.5 * np.clip(1 - (zc / H) ** 2, 0, None) ** 0.75
                weight = 1 - (deficit if s_wake == 1.0 else s_wake * deficit)
            sub = (slice(None), rows, cols)
            new = m & ~wake_set[sub]                       # the most upstream wake weights a point
            wake_weight[sub][new] = weight[new]
            wake_set[sub][new] = True
            wake_columns[rows, cols] |= ok

        # --- rooftop ---------------------------------------------------------------
        if "rooftop" in zones and perpendicular:
            own = labels[rows, cols] == b
            dy_roof = s_win - np.where(within >= 0, walls.lo[within], np.nan)
            with np.errstate(invalid="ignore"):
                ok = own & (dy_roof >= 0) & (dy_roof <= f["Lcp"])
            hr = f["Hcm"] * np.sqrt(np.clip(1 - ((dy_roof - f["Lcp"] / 2) / f["Lcp"]) ** 2, 0, None))
            m = ok[None] & (zc > H) & (zc < H + hr[None])
            with np.errstate(invalid="ignore", divide="ignore"):
                gapz = np.clip(H + hr[None] - zc, 0, None)
                a = -(gapz / profile.z_ref) ** 0.16 * gapz / np.maximum(hr[None], 1e-12) * profile.v_ref
            put("rooftop", m, a=np.where(m, a, 0.0), rows=rows, cols=cols)

    # --- wakes weight whatever value a point has (URock UPSTREAM_WEIGHTING_TABLES) ----
    along, cross, wvel = along * wake_weight, cross * wake_weight, wvel * wake_weight
    code[wake_set & (priority == 99)] = ZONE_CODE["wake"]

    # --- vegetation ---------------------------------------------------------------
    if canopy_top is not None:
        top = np.nan_to_num(np.asarray(canopy_top, float))
        bot = np.zeros_like(top) if canopy_base is None else np.nan_to_num(np.asarray(canopy_base, float))
        tree = (top > bot) & (top > 0) & ~building
        if tree.any():
            if z0 is None:
                raise ValueError("vegetation zones need the area's roughness length z0")
            factor = vegetation_factor(z, top, bot, tree, wake_columns, z0, attenuation)
            if "tree_wake" in zones:
                factor = factor * tree_wake(z, top, tree, res, cu, cv)
            along, cross, wvel = along * factor, cross * factor, wvel * factor

    # --- to grid axes and faces ----------------------------------------------------
    uc = along * cu - cross * cv
    vc = along * cv + cross * cu
    solid = grid.solid_np
    uc, vc, wc = (np.where(solid, 0.0, a) for a in (uc, vc, wvel))
    return uc, vc, wc, {"zone": code, "frames": frames, "labels": labels, "centre": (uc, vc, wc),
                        "along": along, "cross": cross, "wake_columns": wake_columns}


def faces_from_centres(grid, uc, vc, wc):
    """u0, v0, w0 on the grid's faces (tensors, grid dtype and device) from
    the centre values of zone_centres: _to_faces in torch on grid.device, in
    float64 (bit for bit the numpy version), then cast to the grid's dtype."""
    dev = grid.device
    f64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=dev)
    air = torch.as_tensor(~grid.solid_np, device=dev)
    u0, v0, w0 = _to_faces_torch(f64(uc), f64(vc), f64(wc), air)
    return tuple(a.to(grid.dtype) for a in (u0, v0, w0))


CHANNEL_DECAY = 4.0              # decay length of the along-street flow, in street widths


def _jet_strips(walls, frames):
    """Strips where an upwind facade gets the open approach flow (a "jet"
    from a street along the wind): no wall upstream in the strip, or the
    upstream wall farther than the cavity of its block. Returns, per block
    label, the sorted jet strip indices and the length of the run of
    contiguous jet strips each belongs to."""
    k, lab, lo, hi = walls.k, walls.lab, walls.lo, walls.hi
    n = k.size
    same = np.zeros(n, bool)
    same[1:] = k[1:] == k[:-1]
    gap = np.full(n, np.inf)
    gap[1:] = np.where(same[1:], lo[1:] - hi[:-1], np.inf)
    prev_lr = np.zeros(n)
    prev_lr[1:] = np.where(same[1:], [frames[b]["Lr"] if b in frames else 0.0 for b in lab[:-1]], 0.0)
    open_ = gap > prev_lr
    out = {}
    for b in np.unique(lab[open_]):
        ks = np.unique(k[open_ & (lab == b)])
        run = np.ones(ks.size, int)
        starts = np.r_[0, np.nonzero(np.diff(ks) > 1)[0] + 1, ks.size]
        for a0, a1 in zip(starts[:-1], starts[1:]):
            run[a0:a1] = a1 - a0
        out[int(b)] = (ks, run)
    return out


def _channel_flow(jets, ob, k, gap, width, valid):
    """Along-street (cross-wind) flow in a street canyon in front of block
    ``ob``, fed by the nearest jet on the same facade: the jet's flux split
    in two, v = U(z) min(1, W_jet / (2 S)) exp(-d / (CHANNEL_DECAY S)),
    pointing away from the jet (+t or -t). Returns the factor on U(z) (2-D)."""
    out = np.zeros(k.shape)
    for b in np.unique(ob[valid]):
        if int(b) not in jets:
            continue
        ks, run = jets[int(b)]
        sel = valid & (ob == b)
        kk = k[sel]
        i = np.clip(np.searchsorted(ks, kk), 1, ks.size - 1) if ks.size > 1 else np.zeros(kk.size, int)
        lo_k, hi_k = ks[np.maximum(i - 1, 0)], ks[i]
        near = np.where(np.abs(kk - lo_k) <= np.abs(kk - hi_k), lo_k, hi_k)
        w_jet = run[np.searchsorted(ks, near)] * width
        d = np.abs(kk - near) * width
        S = gap[sel]
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.minimum(1.0, w_jet / (2 * S)) * np.exp(-d / (CHANNEL_DECAY * S))
        out[sel] = np.where(d > 0, np.sign(kk - near) * f, 0.0)
    return out


def _to_faces_torch(uc, vc, wc, air):
    """torch version of _to_faces (same operations in the same order)."""
    def faces(a, axis):
        pad = [0] * 6
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = 1          # F.pad orders the last axis first
        ap = torch.nn.functional.pad(a[None, None], pad, mode="replicate")[0, 0]
        mp = torch.nn.functional.pad(air[None, None].to(torch.float64), pad, mode="replicate")[0, 0]
        n = ap.shape[axis]
        lo_a, hi_a = ap.narrow(axis, 0, n - 1), ap.narrow(axis, 1, n - 1)
        lo_m, hi_m = mp.narrow(axis, 0, n - 1), mp.narrow(axis, 1, n - 1)
        num = lo_a * lo_m + hi_a * hi_m
        den = lo_m + hi_m
        return torch.where(den > 0, num / torch.clamp(den, min=1), torch.zeros((), dtype=a.dtype, device=a.device))
    u0 = faces(uc, 2)
    v0 = faces(vc, 1)
    w0 = faces(wc, 0)
    w0[0] = 0.0
    return u0, v0, w0


def vegetation_factor(z, top, bot, tree, built, z0, attenuation):
    """Factor (nz, ny, nx) on the wind in tree columns (module docstring)."""
    nz = z.size
    factor = np.ones((nz,) + top.shape)
    rr, cc = np.nonzero(tree)
    ht, hb = top[rr, cc][None], bot[rr, cc][None]
    zz = z[:, None]
    in_crown = (zz > hb) & (zz < ht)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_z = np.log(np.maximum(zz, z0 * 1.0001) / z0)
        expo = np.where(in_crown, np.exp(attenuation * (zz / ht - 1)), 1.0)
        built_f = np.where(zz < ht, np.log(ht / z0) / log_z * expo, 1.0)
        d = 0.15 * ht
        open_above = np.log(np.maximum(zz - d, z0) / z0) / log_z
        open_below = np.log((ht - d) / z0) / np.log(ht / z0) * expo
        open_f = np.where(zz > ht, open_above, open_below)
        # URock: when the crown top is below z0 (or z <= z0) only the exponential remains
        small = (ht <= z0) | (zz <= z0)
        built_f = np.where(small & (zz < ht), expo, built_f)
        open_f = np.where(((ht - d) <= z0) & (zz < ht), expo, open_f)
    f = np.where(built[rr, cc][None], built_f, open_f)
    factor[:, rr, cc] = np.clip(np.nan_to_num(f, nan=1.0), 0.0, 1.0)
    return factor


TREE_WAKE_REACH = 11.0          # tree heights downwind
TREE_WAKE_USTAR = 0.323 / 6.15  # friction velocity / wind speed (QES default)


def tree_wake(z, top, tree, res, cu, cv):
    """Factor (nz, ny, nx) on the wind behind tree patches (module docstring)."""
    ny, nx = top.shape
    weight = np.ones((z.size, ny, nx))
    labels, n = ndimage.label(tree)
    if n == 0:
        return weight
    xs, ys = (np.arange(nx) + 0.5) * res, (np.arange(ny) + 0.5) * res
    half = 0.5 * res * (abs(cu) + abs(cv))                              # half extent of a cell along / across the wind
    for b, (rs, cs) in enumerate(ndimage.find_objects(labels), 1):
        own = labels[rs, cs] == b
        H = float(top[rs, cs][own].mean())
        s_own = (xs[None, cs] * cu + ys[rs, None] * cv)[own]
        t_own = (-xs[None, cs] * cv + ys[rs, None] * cu)[own]
        W = t_own.max() - t_own.min() + 2 * half
        L = s_own.max() - s_own.min() + 2 * half
        t_mid = 0.5 * (t_own.max() + t_own.min())
        origin = s_own.max() + half - 0.5 * min(L, H)
        pad = int(math.ceil(max(TREE_WAKE_REACH * H + L, 2.0 * W) / res)) + 1
        rows = slice(max(rs.start - pad, 0), min(rs.stop + pad, ny))
        cols = slice(max(cs.start - pad, 0), min(cs.stop + pad, nx))
        xh = (xs[None, cols] * cu + ys[rows, None] * cv - origin) / H
        dt = -xs[None, cols] * cv + ys[rows, None] * cu - t_mid
        ok = (xh > 0) & (xh <= TREE_WAKE_REACH) & (labels[rows, cols] != b)
        if not ok.any():
            continue
        xh = np.where(ok, xh, 1.0)
        near = xh < 7.77
        B = np.where(near, 0.05 * xh + 2.12, 1.70 * xh ** 0.19)
        c = TREE_WAKE_USTAR * np.where(near, 9.33 - 0.63 * xh, 90.68 * xh ** -1.48)
        levels = z < 0.5 * H + 0.5 * (B.max() - 1.15) * H
        # only the cells that can be in the wake (|dt| < (B + 1.15) W / 2, else q >= 0.25 and f = 1):
        # the same values on a smaller window
        inside = ok & (np.abs(dt) < 0.5 * (B + 1.15) * W)
        if not inside.any():
            continue
        r_in, c_in = np.nonzero(inside.any(axis=1))[0], np.nonzero(inside.any(axis=0))[0]
        win = (slice(r_in[0], r_in[-1] + 1), slice(c_in[0], c_in[-1] + 1))
        ok, dt, B, c = ok[win], dt[win], B[win], c[win]
        q = (dt / ((B + 1.15) * W))[None] ** 2 + ((z[levels, None, None] - 0.5 * H) / ((B - 1.15) * H)[None]) ** 2
        f = np.where(ok[None] & (q < 0.25), 1.0 - c[None] * np.exp(-q / 0.083), 1.0)
        nl = int(levels.sum())                                          # z rises: the levels are the lowest nl
        sub = (slice(0, nl), slice(rows.start + win[0].start, rows.start + win[0].stop),
               slice(cols.start + win[1].start, cols.start + win[1].stop))
        np.minimum(weight[sub], f, out=weight[sub])
    return weight


def _to_faces(uc, vc, wc, solid):
    """Cell-centre velocities to faces: mean of the two neighbours (the one
    air neighbour next to a solid cell or the domain edge)."""
    def faces(a, axis):
        air = ~solid
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        ap = np.pad(a, pad, mode="edge")
        mp = np.pad(air, pad, mode="edge").astype(float)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, -1), slice(1, None)
        num = ap[tuple(lo)] * mp[tuple(lo)] + ap[tuple(hi)] * mp[tuple(hi)]
        den = mp[tuple(lo)] + mp[tuple(hi)]
        return np.where(den > 0, num / np.maximum(den, 1), 0.0)
    u0 = faces(uc, 2)
    v0 = faces(vc, 1)
    w0 = faces(wc, 0)
    w0[0] = 0.0
    return u0, v0, w0

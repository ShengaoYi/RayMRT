"""Exact view factors used to verify the ray engine, and the test scenes.

Infinitely long canyon (2-D): the view factor from a point of a surface to a
strip between the angles phi1 < phi2 from its normal is
(sin phi2 - sin phi1) / 2.

Finite rectangles (3-D): direct numerical integration of
cos(theta1) cos(theta2) / (pi r^2) over the rectangle, independent of the ray
engine.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- canyon
def canyon_floor_sky(x, width, height):
    """Sky view factor of a floor point ``x`` metres from one wall."""
    return 0.5 * (math.cos(math.atan2(height, x)) + math.cos(math.atan2(height, width - x)))


def canyon_wall_fractions(z, width, height):
    """View factors of a wall point at height ``z`` to the sky, the facing
    wall and the floor."""
    up = math.sin(math.atan2(height - z, width))
    down = math.sin(math.atan2(z, width))
    return {"sky": 0.5 * (1 - up), "wall": 0.5 * (up + down), "ground": 0.5 * (1 - down)}


def canyon_height(width, height, length, building_width, res=1.0):
    """Raster of a straight canyon along the rows: building | street | building.
    Returns the array and the column index of the first street cell."""
    n_b, n_w, n_l = round(building_width / res), round(width / res), round(length / res)
    h = np.full((n_l, 2 * n_b + n_w), float(height))
    h[:, n_b:n_b + n_w] = 0.0
    return h, n_b


# ---------------------------------------------------------------- rectangles
def rectangle_view_factor(point, normal, corner, edge_u, edge_v, n=600):
    """View factor from a surface point (unit ``normal``) to the rectangle
    corner + s edge_u + t edge_v (0 <= s, t <= 1), seen from its front side
    (the side its normal edge_u x edge_v points to). Midpoint rule."""
    point, normal, corner = (np.asarray(a, float) for a in (point, normal, corner))
    edge_u, edge_v = np.asarray(edge_u, float), np.asarray(edge_v, float)
    n2 = np.cross(edge_u, edge_v)
    area = np.linalg.norm(n2)
    n2 = n2 / area
    s = (np.arange(n) + 0.5) / n
    q = corner + s[:, None, None] * edge_u + s[None, :, None] * edge_v
    r = q - point
    dist2 = (r ** 2).sum(-1)
    cos1 = np.clip((r @ normal), 0, None)
    cos2 = np.clip(-(r @ n2), 0, None)
    return float((cos1 * cos2 / (math.pi * dist2 ** 2)).sum() * area / n ** 2)


def box_height(domain, box, height, res=1.0):
    """Raster of an isolated box. ``domain``: (rows, cols) in cells; ``box``:
    (row0, row1, col0, col1) in cells, end exclusive."""
    h = np.zeros(domain)
    r0, r1, c0, c1 = box
    h[r0:r1, c0:c1] = float(height)
    return h


def box_ground_sky(x, y, box, height, res=1.0, n=600):
    """Sky view factor of the ground point (x, y) next to an isolated box:
    1 minus the view factors of the four side faces (the roof is not seen)."""
    r0, r1, c0, c1 = box
    x0, x1, y0, y1 = c0 * res, c1 * res, r0 * res, r1 * res
    up = (0, 0, height)
    faces = [((x1, y0, 0), (0, y1 - y0, 0), up),      # +x face
             ((x0, y1, 0), (0, y0 - y1, 0), up),      # -x face
             ((x1, y1, 0), (x0 - x1, 0, 0), up),      # +y face
             ((x0, y0, 0), (x1 - x0, 0, 0), up)]      # -y face
    seen = sum(rectangle_view_factor((x, y, 0), (0, 0, 1), c, u, v, n) for c, u, v in faces)
    return 1.0 - seen


# ---------------------------------------------------------------- canyon radiation
class CanyonStrips:
    """Exact radiation in an infinitely long canyon cut into strips.

    Cross-section: wall A at x = 0 (faces +x), floor from x = 0 to ``width``,
    wall B at x = ``width`` (faces -x), sky opening at z = ``height``. Strips
    are ``strip`` metres wide; order: wall A bottom to top, floor from A to B,
    wall B bottom to top. View factors between strips are exact (Hottel's
    crossed strings), the direct beam is shaded exactly, and reflections are
    solved to all orders with a linear solve. Independent of the ray engine.
    """

    SBC = 5.67051e-8

    def __init__(self, width, height, strip=1.0):
        self.width, self.height = float(width), float(height)
        self.n_wall, self.n_floor = round(height / strip), round(width / strip)
        zs = np.linspace(0, height, self.n_wall + 1)
        xs = np.linspace(0, width, self.n_floor + 1)
        seg = [((0, zs[i]), (0, zs[i + 1])) for i in range(self.n_wall)]
        seg += [((xs[i], 0), (xs[i + 1], 0)) for i in range(self.n_floor)]
        seg += [((width, zs[i]), (width, zs[i + 1])) for i in range(self.n_wall)]
        seg += [((0, height), (width, height))]                     # sky opening, last
        a = np.array([s[0] for s in seg], float)
        b = np.array([s[1] for s in seg], float)
        dist = lambda p, q: np.linalg.norm(p[:, None, :] - q[None, :, :], axis=-1)
        pair_1 = dist(a, b) + dist(b, a)
        pair_2 = dist(a, a) + dist(b, b)
        length = np.linalg.norm(b - a, axis=1)
        full = np.abs(pair_1 - pair_2) / (2 * length[:, None])       # crossed minus uncrossed strings
        np.fill_diagonal(full, 0.0)
        self.n = len(seg) - 1
        self.view = full[:self.n, :self.n]
        self.sky_view = full[:self.n, self.n]
        self.groups = {"wall A": slice(0, self.n_wall), "floor": slice(self.n_wall, self.n_wall + self.n_floor),
                       "wall B": slice(self.n_wall + self.n_floor, self.n)}
        self._z, self._x = zs, xs

    def per_strip(self, wall_a, floor, wall_b):
        out = np.empty(self.n)
        out[self.groups["wall A"]], out[self.groups["floor"]], out[self.groups["wall B"]] = wall_a, floor, wall_b
        return out

    def direct(self, normal_irradiance, altitude_deg, azimuth_deg, axis_azimuth_deg=0.0):
        """Direct irradiance of every strip. The canyon runs along
        ``axis_azimuth_deg`` (0 = north-south, wall A on the west side, so it
        faces east)."""
        alt = math.radians(altitude_deg)
        rel = math.radians(azimuth_deg - axis_azimuth_deg)
        sx, sz = math.cos(alt) * math.sin(rel), math.sin(alt)        # across the canyon, up
        out = np.zeros(self.n)
        if sz <= 0:
            return out
        overlap = lambda lo, hi, edges: np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None) / (
            edges[1:] - edges[:-1])
        w, h = self.width, self.height
        if abs(sx) < 1e-12:
            out[self.groups["floor"]] = normal_irradiance * sz
            return out
        lit_from = max(0.0, h - w * sz / abs(sx))                    # wall lit above this height
        reach = h * abs(sx) / sz                                     # shadow length on the floor
        if sx > 0:                                                   # sun on the +x side: wall A lit
            out[self.groups["wall A"]] = normal_irradiance * sx * overlap(lit_from, h, self._z)
            out[self.groups["floor"]] = normal_irradiance * sz * overlap(0.0, max(0.0, w - reach), self._x)
        else:
            out[self.groups["wall B"]] = normal_irradiance * (-sx) * overlap(lit_from, h, self._z)
            out[self.groups["floor"]] = normal_irradiance * sz * overlap(min(w, reach), w, self._x)
        return out

    def sky_irradiance(self, radiance, points=8, n_theta=96, n_phi=384):
        """Irradiance of every strip from an anisotropic sky. ``radiance``:
        function of unit directions (x east, y south, z up; the canyon runs
        along y). For ``points`` points across each strip the cosine-weighted
        hemisphere is integrated on a fine grid; whether a direction reaches
        the sky is decided in the cross-section."""
        u = (np.arange(n_theta) + 0.5) / n_theta
        phi = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
        sin_t, cos_t = np.sqrt(u)[:, None], np.sqrt(1 - u)[:, None]
        lx, ly, lz = (sin_t * np.cos(phi)).ravel(), (sin_t * np.sin(phi)).ravel(), np.repeat(cos_t[:, 0], n_phi)
        weight = np.pi / lx.size
        w, h = self.width, self.height
        frames = {"floor": (lx, ly, lz), "wall A": (lz, lx, ly), "wall B": (-lz, lx, ly)}
        sky = {name: radiance(np.stack(frame, axis=1)) for name, frame in frames.items()}
        out = np.zeros(self.n)
        offsets = (np.arange(points) + 0.5) / points
        with np.errstate(divide="ignore", invalid="ignore"):
            for name, (dx, dy, dz) in frames.items():
                strips = range(*self.groups[name].indices(self.n))
                for index, strip in enumerate(strips):
                    total = 0.0
                    for offset in offsets:
                        if name == "floor":
                            x0 = self._x[index] + offset * (self._x[index + 1] - self._x[index])
                            run = np.where(dx > 0, w - x0, x0)
                            seen = (dz > 0) & ((dx == 0) | (run * dz / np.abs(dx) >= h))
                        else:
                            z0 = self._z[index] + offset * (self._z[index + 1] - self._z[index])
                            seen = (dz > 0) & (z0 + w * dz / np.abs(dx) >= h)
                        total += float((sky[name] * seen).sum()) * weight
                    out[strip] = total / points
        return out

    def shortwave(self, albedo, direct, diffuse_horizontal, sky=None):
        """``sky``: per-strip irradiance from an anisotropic sky
        (sky_irradiance); default: an isotropic sky of ``diffuse_horizontal``."""
        first = direct + (diffuse_horizontal * self.sky_view if sky is None else sky)
        radiosity = np.linalg.solve(np.eye(self.n) - albedo[:, None] * self.view, albedo * first)
        incident = first + self.view @ radiosity
        return {"incident": incident, "absorbed": (1 - albedo) * incident, "radiosity": radiosity}

    def longwave(self, emissivity, temperature, sky_horizontal):
        emitted = self.SBC * (temperature + 273.15) ** 4
        sky = sky_horizontal * self.sky_view
        source = emissivity * emitted + (1 - emissivity) * sky
        radiosity = np.linalg.solve(np.eye(self.n) - (1 - emissivity)[:, None] * self.view, source)
        incident = sky + self.view @ radiosity
        return {"incident": incident, "absorbed": emissivity * (incident - emitted), "radiosity": radiosity}


class CanyonPedestrian:
    """Sensor fluxes of points in the infinitely long canyon of a
    ``CanyonStrips``: the radiance of every direction is that of the strip (or
    the sky) the direction ends on, found in the cross-section, and the
    sphere is integrated on a fine grid. Columns as in body.py: sensors facing
    up, down, north, east, south, west (the canyon runs north-south, wall A
    on the west side), then the sphere mean. Independent of the ray engine."""

    def __init__(self, strips, positions, z=1.1, n_mu=600, n_phi=1200):
        self.strips, self.positions, self.z = strips, np.asarray(positions, float), float(z)
        w, h, n, m = strips.width, strips.height, strips.n_wall, strips.n_floor
        mu = 1 - (np.arange(n_mu) + 0.5) * 2 / n_mu
        phi = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
        sin_t = np.sqrt(1 - mu ** 2)[:, None]
        dx, dy, dz = (sin_t * np.cos(phi)).ravel(), (sin_t * np.sin(phi)).ravel(), np.repeat(mu, n_phi)
        d_omega = 4 * np.pi / dx.size
        normals = np.array([[0, 0, 1], [0, 0, -1], [0, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]], float)
        cosine = np.clip(np.stack([dx, dy, dz], 1) @ normals.T, 0, None) * d_omega
        cosine = np.concatenate([cosine, np.full((dx.size, 1), d_omega / 4)], axis=1)           # (D, 7)
        self.weights = np.zeros((self.positions.size, 7, strips.n + 1))                            # last: sky
        self._sky = []
        for p, x0 in enumerate(self.positions):
            with np.errstate(divide="ignore", invalid="ignore"):
                t_wall = np.where(dx < 0, -x0 / dx, np.where(dx > 0, (w - x0) / dx, np.inf))
                z_wall = np.where(np.isfinite(t_wall), self.z + dz * t_wall, np.where(dz > 0, np.inf, -np.inf))
                x_floor = x0 + dx * (-self.z / dz)
            target = np.full(dx.size, strips.n)                                                    # sky
            on_wall = (z_wall >= 0) & (z_wall <= h)
            level = np.clip(np.floor(z_wall / (h / n)), 0, n - 1).astype(int)
            target[on_wall & (dx < 0)] = level[on_wall & (dx < 0)]
            target[on_wall & (dx > 0)] = n + m + level[on_wall & (dx > 0)]
            on_floor = z_wall < 0
            target[on_floor] = n + np.clip(np.floor(x_floor[on_floor] / (w / m)), 0, m - 1).astype(int)
            for k in range(7):
                self.weights[p, k] = np.bincount(target, weights=cosine[:, k], minlength=strips.n + 1)
            self._sky.append(target == strips.n)
        self._cosine, self._directions = cosine, np.stack([dx, dy, dz], axis=1)

    def fluxes(self, radiosity, sky_horizontal, sky_radiance=None):
        """Sensor fluxes (points, 7) from strip radiosities and the sky:
        isotropic with horizontal irradiance ``sky_horizontal``, or
        ``sky_radiance``, a function of unit directions."""
        if sky_radiance is None:
            radiance = np.r_[np.asarray(radiosity, float), float(sky_horizontal)] / np.pi
            return self.weights @ radiance
        out = self.weights[:, :, :-1] @ (np.asarray(radiosity, float) / np.pi)
        for p, seen in enumerate(self._sky):
            out[p] += self._cosine[seen].T @ sky_radiance(self._directions[seen])
        return out

    def sunlit(self, altitude_deg, azimuth_deg):
        if altitude_deg <= 0:
            return np.zeros(self.positions.size)
        alt = math.radians(altitude_deg)
        sx, sz = math.cos(alt) * math.sin(math.radians(azimuth_deg)), math.sin(alt)
        if abs(sx) < 1e-12:
            return np.ones(self.positions.size)
        distance = (self.strips.width - self.positions) if sx > 0 else self.positions   # to the wall towards the sun
        return (self.z + distance * sz / abs(sx) >= self.strips.height).astype(float)

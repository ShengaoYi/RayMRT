"""Three-dimensional reference: exact geometry and Monte Carlo path tracing.

The scene is a flat ground (z = 0) with boxes that may be rotated about the
vertical: no raster, no surface elements, no visibility table. Rays are
intersected with the boxes analytically. The irradiance of a surface point
is estimated by random walks:

    shortwave   E(x) = direct(x) + sky(x) + reflected,  the walk continues
                from every surface it meets with weight albedo;
    longwave    E(x) = sky(x) + emitted + reflected,    weight 1 - emissivity.

The estimate is unbiased up to the truncation after ``bounces`` reflections;
its noise falls with the square root of the number of walks. Independent of
the ray engine in every part (numpy only).
"""

from __future__ import annotations

import math

import numpy as np

SBC = 5.67051e-8
SKY, GROUND, ROOF, WALL = -1, 0, 1, 2


class Boxes:
    """``boxes``: list of (centre x, centre y, size along its own x, size
    along its own y, height, rotation in degrees anticlockwise in the (x, y)
    plane of the model, where y points south)."""

    def __init__(self, boxes):
        self.boxes = [tuple(float(v) for v in box) for box in boxes]

    def rasterise(self, shape, res=1.0):
        """Height raster (rows, cols): a cell is building where its centre is inside a box."""
        rows, cols = shape
        x, y = np.meshgrid((np.arange(cols) + 0.5) * res, (np.arange(rows) + 0.5) * res)
        height = np.zeros(shape)
        for cx, cy, wx, wy, h, angle in self.boxes:
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            u, v = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
            height = np.where((np.abs(u) <= wx / 2) & (np.abs(v) <= wy / 2), np.maximum(height, h), height)
        return height

    def facade(self, box, side):
        """Corner, edge vectors (u horizontal, v vertical) and outward normal
        of one facade: ``side`` 0 = +x' face, 1 = +y', 2 = -x', 3 = -y' (the
        box's own axes)."""
        cx, cy, wx, wy, h, angle = self.boxes[box]
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        ex, ey = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
        centre = np.array([cx, cy, 0.0])
        normal, along, half, length = [(ex, ey, wx / 2, wy), (ey, -ex, wy / 2, wx), (-ex, -ey, wx / 2, wy),
                                       (-ey, ex, wy / 2, wx)][side]
        corner = centre + normal * half - along * length / 2
        return corner, along * length, np.array([0.0, 0.0, h]), normal

    def intersect(self, origins, directions):
        """First surface along each ray: distance, kind and unit normal."""
        n = origins.shape[0]
        best = np.full(n, np.inf)
        kind = np.full(n, SKY)
        normal = np.zeros((n, 3))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(directions[:, 2] < 0, -origins[:, 2] / directions[:, 2], np.inf)
        hit = t < best
        best, kind = np.where(hit, t, best), np.where(hit, GROUND, kind)
        normal[hit] = (0.0, 0.0, 1.0)
        for cx, cy, wx, wy, h, angle in self.boxes:
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            ox, oy = origins[:, 0] - cx, origins[:, 1] - cy
            o = np.stack([ox * c + oy * s, -ox * s + oy * c, origins[:, 2] - h / 2], axis=1)
            d = np.stack([directions[:, 0] * c + directions[:, 1] * s, -directions[:, 0] * s + directions[:, 1] * c,
                          directions[:, 2]], axis=1)
            half = np.array([wx / 2, wy / 2, h / 2])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-half - o) / d, (half - o) / d
            near, far = np.minimum(t1, t2), np.maximum(t1, t2)
            near = np.where(np.isnan(near), -np.inf, near)
            far = np.where(np.isnan(far), np.inf, far)
            inside_slab = (np.abs(o) <= half) | (d != 0)                  # parallel rays outside a slab miss
            t_in, axis = near.max(axis=1), near.argmax(axis=1)
            t_out = far.min(axis=1)
            hit = (t_in < t_out) & (t_in > 1e-9) & (t_in < best) & inside_slab.all(axis=1)
            sign = -np.sign(d[np.arange(n), axis])
            local = np.zeros((n, 3))
            local[np.arange(n), axis] = sign
            world = np.stack([local[:, 0] * c - local[:, 1] * s, local[:, 0] * s + local[:, 1] * c, local[:, 2]], axis=1)
            best = np.where(hit, t_in, best)
            kind = np.where(hit, np.where(axis == 2, ROOF, WALL), kind)
            normal[hit] = world[hit]
        return best, kind, normal


def cosine_directions(normals, rng):
    """One random cosine-weighted direction about each unit normal."""
    n = normals.shape[0]
    u, phi = rng.random(n), rng.random(n) * 2 * math.pi
    radius, up = np.sqrt(u), np.sqrt(1 - u)
    helper = np.where(np.abs(normals[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    tangent = np.cross(helper, normals)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    bitangent = np.cross(normals, tangent)
    return (radius * np.cos(phi))[:, None] * tangent + (radius * np.sin(phi))[:, None] * bitangent + up[:, None] * normals


class PathTracer:
    """``albedo``, ``emissivity``, ``temperature``: dicts keyed by GROUND,
    ROOF, WALL (temperature in deg C). ``sky_radiance``: optional function of
    unit directions (anisotropic sky) instead of the isotropic
    ``diffuse_horizontal``."""

    def __init__(self, boxes, albedo, emissivity=None, temperature=None, direct_normal=0.0, sun=None,
                 diffuse_horizontal=0.0, sky_longwave=0.0, sky_radiance=None, bounces=8, seed=0):
        self.boxes, self.albedo, self.emissivity, self.temperature = boxes, albedo, emissivity, temperature
        self.direct_normal, self.sun = float(direct_normal), None if sun is None else np.asarray(sun, float)
        self.diffuse_horizontal, self.sky_longwave, self.sky_radiance = diffuse_horizontal, sky_longwave, sky_radiance
        self.bounces, self.rng = bounces, np.random.default_rng(seed)

    def _by_kind(self, table, kind):
        out = np.zeros(kind.shape)
        for key, value in table.items():
            out[kind == key] = value
        return out

    def direct(self, points, normals):
        """Direct-beam irradiance of surface points."""
        if self.sun is None or self.direct_normal <= 0 or self.sun[2] <= 0:
            return np.zeros(points.shape[0])
        cosine = np.clip(normals @ self.sun, 0.0, None)
        distance, _, _ = self.boxes.intersect(points + 1e-6 * normals, np.broadcast_to(self.sun, points.shape))
        return self.direct_normal * cosine * np.isinf(distance)

    def shortwave(self, points, normals, receiver_direct=True):
        """Irradiance estimate of every point (one walk each): direct (unless
        ``receiver_direct`` is False, for a sensor whose direct beam is
        treated separately), sky and reflected."""
        total = self.direct(points, normals) if receiver_direct else np.zeros(points.shape[0])
        weight = np.ones(points.shape[0])
        position, normal = points.copy(), normals.copy()
        alive = np.ones(points.shape[0], bool)
        for _ in range(self.bounces):
            index = np.nonzero(alive)[0]
            if index.size == 0:
                break
            direction = cosine_directions(normal[index], self.rng)
            start = position[index] + 1e-6 * normal[index]
            distance, kind, hit_normal = self.boxes.intersect(start, direction)
            sky = kind == SKY
            if self.sky_radiance is None:
                total[index[sky]] += weight[index[sky]] * self.diffuse_horizontal
            else:
                total[index[sky]] += weight[index[sky]] * math.pi * self.sky_radiance(direction[sky])
            alive[index[sky]] = False
            on = index[~sky]
            position[on] = start[~sky] + distance[~sky, None] * direction[~sky]
            normal[on] = hit_normal[~sky]
            weight[on] *= self._by_kind(self.albedo, kind[~sky])
            total[on] += weight[on] * self.direct(position[on], normal[on])
        return total

    def longwave(self, points, normals):
        """Incoming longwave estimate of every point (one walk each)."""
        total = np.zeros(points.shape[0])
        weight = np.ones(points.shape[0])
        position, normal = points.copy(), normals.copy()
        alive = np.ones(points.shape[0], bool)
        for _ in range(self.bounces):
            index = np.nonzero(alive)[0]
            if index.size == 0:
                break
            direction = cosine_directions(normal[index], self.rng)
            start = position[index] + 1e-6 * normal[index]
            distance, kind, hit_normal = self.boxes.intersect(start, direction)
            sky = kind == SKY
            total[index[sky]] += weight[index[sky]] * self.sky_longwave
            alive[index[sky]] = False
            on = index[~sky]
            eps = self._by_kind(self.emissivity, kind[~sky])
            emitted = SBC * (self._by_kind(self.temperature, kind[~sky]) + 273.15) ** 4
            total[on] += weight[on] * eps * emitted
            weight[on] *= 1 - eps
            position[on] = start[~sky] + distance[~sky, None] * direction[~sky]
            normal[on] = hit_normal[~sky]
        return total

    # ------------------------------------------------------------------ receivers
    def patch(self, corner, edge_u, edge_v, normal, walks, what="shortwave"):
        """Mean and standard error over a rectangular patch (random points)."""
        u, v = self.rng.random(walks), self.rng.random(walks)
        points = corner + u[:, None] * edge_u + v[:, None] * edge_v
        normals = np.broadcast_to(np.asarray(normal, float), points.shape).copy()
        values = getattr(self, what)(points, normals)
        return float(values.mean()), float(values.std() / math.sqrt(walks))

    def sensors(self, point, walks, what="shortwave"):
        """The six sensor values at a point (facing up, down, north, east,
        south, west; model coordinates, north = -y) and the sphere mean:
        diffuse and reflected shortwave (the direct beam on the sensors is
        left out) or longwave. Returns means and standard errors (7,)."""
        normals = np.array([[0, 0, 1], [0, 0, -1], [0, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]], float)
        mean, error = np.zeros(7), np.zeros(7)
        for k, n in enumerate(normals):
            points = np.broadcast_to(np.asarray(point, float), (walks, 3)).copy()
            ns = np.broadcast_to(n, (walks, 3)).copy()
            values = self.shortwave(points, ns, receiver_direct=False) if what == "shortwave" else self.longwave(points, ns)
            mean[k], error[k] = values.mean(), values.std() / math.sqrt(walks)
        # sphere mean: uniform directions, radiance = irradiance estimate of a surface facing the direction / pi
        z = self.rng.random(walks) * 2 - 1
        phi = self.rng.random(walks) * 2 * math.pi
        r = np.sqrt(1 - z ** 2)
        direction = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
        points = np.broadcast_to(np.asarray(point, float), (walks, 3)).copy()
        distance, kind, hit_normal = self.boxes.intersect(points, direction)
        values = np.zeros(walks)
        sky = kind == SKY
        if what == "shortwave":
            values[sky] = (self.diffuse_horizontal / math.pi if self.sky_radiance is None
                           else self.sky_radiance(direction[sky]))
            where = points[~sky] + distance[~sky, None] * direction[~sky]
            values[~sky] = self._by_kind(self.albedo, kind[~sky]) * self.shortwave(where, hit_normal[~sky]) / math.pi
        else:
            values[sky] = self.sky_longwave / math.pi
            where = points[~sky] + distance[~sky, None] * direction[~sky]
            eps = self._by_kind(self.emissivity, kind[~sky])
            emitted = SBC * (self._by_kind(self.temperature, kind[~sky]) + 273.15) ** 4
            values[~sky] = (eps * emitted + (1 - eps) * self.longwave(where, hit_normal[~sky])) / math.pi
        mean[6], error[6] = math.pi * values.mean(), math.pi * values.std() / math.sqrt(walks)
        return mean, error

    def sunlit(self, point):
        if self.sun is None or self.sun[2] <= 0:
            return 0.0
        return float(np.isinf(self.boxes.intersect(np.asarray(point, float)[None], self.sun[None])[0][0]))


def crown_transmittance(origins, directions, crowns):
    """Exact share of rays that passes box-shaped tree crowns (Beer-Lambert).
    ``crowns``: list of (x0, x1, y0, y1, z0, z1, extinction per metre);
    ``directions`` of unit length. No solid obstacles are considered."""
    origins, directions = np.asarray(origins, float), np.asarray(directions, float)
    depth = np.zeros(origins.shape[0])
    for x0, x1, y0, y1, z0, z1, rate in crowns:
        low, high = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (low - origins) / directions, (high - origins) / directions
        near = np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2))
        far = np.where(np.isnan(t1), np.inf, np.maximum(t1, t2))
        parallel_outside = (directions == 0) & ((origins < low) | (origins > high))
        t_in, t_out = np.maximum(near.max(axis=1), 0.0), far.min(axis=1)
        length = np.where(parallel_outside.any(axis=1), 0.0, np.clip(t_out - t_in, 0.0, None))
        depth += rate * length
    return np.exp(-depth)

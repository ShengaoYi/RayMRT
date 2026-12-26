"""The diagnostic wind of a RayMRT run (runner.run, Settings.wind_model = "diagnostic").

``SceneWind`` holds, for the wind directions a run needs, the wind speed at
a unit reference wind
  * next to every surface element of the scene (coupling.element_speed), and
  * at pedestrian height in every raster cell.
The field is linear in the reference wind, so an hour's wind is the table of
its direction (interpolated between the two neighbouring table directions)
times the met wind. Directions are solved only when a run asks for them and
are kept in the cache folder, one file per direction.

Set-up, as validated on the COPE transects (docs/wind_CN.md, steps 5 and 5b):
  * wind grid: the scene raster merged to about ``resolution`` (2 m), 1 m levels;
  * approach flow: power law through the met wind at ``reference_height``
    above the ground, exponent 0.12 z0 + 0.18, z0 from the morphology of the
    domain (Hanna & Britter 2002; mean of the four cardinal directions);
  * empirical zones (displacement, cavity, wake, street canyon, rooftop,
    vegetation) and the mass-consistent solver of raymrt.wind.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from .coupling import centre_speed, coarsen, element_speed, point_speed
from .grid import WindGrid
from .profiles import morphology, power_law
from .solver import balance
from .zones import zone_field, prepare_blocks
from .._perf import OPT


class SceneWind:
    def __init__(self, scene, building_height, tree_height=None, terrain=None, directions=16, resolution=2.0,
                 reference_height=10.0, point_height=1.1, trunk_fraction=0.25, min_crown_base=2.0, tol=1e-6,
                 cache=None, log=print):
        """``building_height``, ``tree_height``: m above the ground per scene
        cell (0: none); ``terrain``: ground height above the scene's datum.
        ``cache``: path prefix of the per-direction files (None: not kept)."""
        self.scene, self.log, self.tol = scene, log, tol
        self.n = int(directions)
        self.factor = max(1, int(round(resolution / scene.res)))
        self.reference_height, self.point_height = float(reference_height), float(point_height)
        self.terrain = terrain
        trees = np.zeros_like(building_height) if tree_height is None else tree_height
        self.height, self.trees = coarsen(building_height, trees, self.factor)
        crown = self.trees > 0
        self.base = np.where(crown, np.minimum(np.maximum(trunk_fraction * self.trees, min_crown_base),
                                               self.trees - 0.5), 0.0)
        self.grid = None                                  # built with the first direction that has to be solved
        self.res = scene.res * self.factor
        self.blocks = prepare_blocks(self.height) if "wind" in OPT else None
        z0 = [morphology(self.height, self.res, d, blocks=self.blocks, canopy_top=self.trees, canopy_base=self.base)["z0"]
              for d in (0.0, 90.0, 180.0, 270.0)]
        self.z0 = max(float(np.mean(z0)), 0.01)
        self.cache = None if cache is None else Path(cache)
        self.element, self.cells = {}, {}                 # by direction index
        self.seconds = 0.0

    def _file(self, index):
        return self.cache.with_name(f"{self.cache.name}_d{index:02d}of{self.n}.npz")

    def _solve(self, index):
        started = time.time()
        scene = self.scene
        if self.grid is None:
            self.grid = WindGrid(self.height, self.res, device=scene.device, dtype=scene.dtype)
        direction = index * 360.0 / self.n
        profile = power_law(1.0, self.reference_height, z0=self.z0)
        u0, v0, w0, _ = zone_field(self.grid, profile, direction, canopy_top=self.trees, canopy_base=self.base,
                                   z0=self.z0, blocks=self.blocks)
        u, v, w, _ = balance(self.grid, u0, v0, w0, tol=self.tol)
        field = centre_speed(self.grid, u, v, w)
        element = element_speed(scene, self.grid, field, self.terrain, factor=self.factor)
        bad = ~np.isfinite(element)
        if bad.any():
            element[bad] = np.nanmedian(element)
        rows, cols = np.divmod(np.arange(scene.rows * scene.cols), scene.cols)
        cells = point_speed(self.grid, field, rows // self.factor, cols // self.factor, self.point_height)
        cells = np.nan_to_num(cells, nan=float(np.nanmedian(cells))).reshape(scene.rows, scene.cols)
        self.seconds += time.time() - started
        return element.astype(np.float32), cells.astype(np.float32)

    def neighbours(self, direction):
        """Table directions on either side of ``direction`` (deg, from) and the weight of the second."""
        x = (float(direction) % 360.0) / (360.0 / self.n)
        i0 = int(math.floor(x)) % self.n
        return i0, (i0 + 1) % self.n, x - math.floor(x)

    def ensure(self, directions):
        """Solve (or load) the table directions needed for these wind directions."""
        need = set()
        for d in np.unique(np.round(np.asarray(directions, float) % 360.0, 3)):
            i0, i1, f = self.neighbours(d)
            need.add(i0)
            if f > 1e-9:
                need.add(i1)
        solved = 0
        for index in sorted(need - set(self.element)):
            if self.cache is not None and self._file(index).exists():
                data = np.load(self._file(index))
                self.element[index], self.cells[index] = data["element"], data["cells"]
                continue
            self.element[index], self.cells[index] = self._solve(index)
            solved += 1
            if self.cache is not None:
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(self._file(index), element=self.element[index], cells=self.cells[index],
                                    z0=self.z0)
        self.log(f"wind: {len(need)} of {self.n} directions needed, {solved} solved in {self.seconds:.0f} s "
                 f"({self.res:g} m grid, z0 {self.z0:.2f} m)")

    def at(self, speed, direction):
        """(wind next to every element, wind at pedestrian height per cell)
        for the met wind ``speed`` from ``direction`` (deg on the raster grid)."""
        i0, i1, f = self.neighbours(direction)
        if i0 not in self.element or (f > 1e-9 and i1 not in self.element):
            self.ensure([direction])
        if f <= 1e-9:
            return speed * self.element[i0], speed * self.cells[i0]
        return (speed * ((1 - f) * self.element[i0] + f * self.element[i1]),
                speed * ((1 - f) * self.cells[i0] + f * self.cells[i1]))

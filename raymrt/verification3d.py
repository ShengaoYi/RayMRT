"""Step 6 verification: RayMRT on a raster against the three-dimensional
reference (exact boxes, Monte Carlo path tracing: reference3d.py).

Prescribed state, as in steps 2 and 4: sun, sky, albedos, and one surface
temperature per kind of surface. Compared: the shortwave absorbed and the
longwave received by the facades and the roof of one box and by patches of
ground, and the sensor fluxes and Tmrt of pedestrian points.

Facade values are per unit of *true* facade area: for RayMRT the power on
all wall elements of the facade divided by the true area, so a staircase of
raster faces that has too much area shows up as too much power.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import reference3d as r3
from .body import mean_radiant_temperature, sun_vector
from .geometry import GROUND, ROOF, WALL, Scene
from .pedestrian import Pedestrians
from .radiation import SBC, Radiation
from .visibility import build_visibility

DOMAIN = (120, 120)                                   # rows, cols (m)
ALBEDO = {"ground": 0.15, "roof": 0.15, "wall": 0.40}
EMISSIVITY = {"ground": 0.95, "roof": 0.95, "wall": 0.90}
TEMPERATURE = {"ground": 45.0, "roof": 50.0, "wall": 35.0}
DIRECT_NORMAL, DIFFUSE, SKY_LONGWAVE, SUN = 800.0, 120.0, 380.0, (45.0, 140.0)       # altitude, azimuth
SIDES = ("+x'", "+y'", "-x'", "-y'")


def block_array(angle=0.0):
    """3 x 3 boxes of 16 x 16 m on a 30 m pitch with different heights; the
    whole layout turned by ``angle`` degrees about the domain centre."""
    heights = [[10, 18, 8], [14, 24, 12], [8, 16, 20]]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    boxes = []
    for i in range(3):
        for j in range(3):
            dx, dy = (j - 1) * 30.0, (i - 1) * 30.0
            boxes.append((60 + dx * c - dy * s, 60 + dx * s + dy * c, 16.0, 16.0, float(heights[i][j]), angle))
    return r3.Boxes(boxes), 4                           # the middle box is the target


def single_box(angle=0.0):
    return r3.Boxes([(60.0, 60.0, 24.0, 16.0, 15.0, angle)]), 0


def facade_elements(scene, boxes, box):
    """Side (0..3) of ``box`` each wall element belongs to, -1 for others."""
    cx, cy, wx, wy, h, angle = boxes.boxes[box]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    centre = scene.centre_np[scene.n_top:scene.tree_start]
    u = (centre[:, 0] - cx) * c + (centre[:, 1] - cy) * s
    v = -(centre[:, 0] - cx) * s + (centre[:, 1] - cy) * c
    distance = np.stack([wx / 2 - u, wy / 2 - v, wx / 2 + u, wy / 2 + v], axis=1)       # to the four facade planes
    near = (np.abs(u) <= wx / 2 + 1.5) & (np.abs(v) <= wy / 2 + 1.5) & (np.abs(distance).min(axis=1) <= 1.5)
    side = np.abs(distance).argmin(axis=1)
    # the cell the wall belongs to must be inside this box
    owner_x, owner_y = (scene.wall_col + 0.5) * scene.res, (scene.wall_row + 0.5) * scene.res
    ou = (owner_x - cx) * c + (owner_y - cy) * s
    ov = -(owner_x - cx) * s + (owner_y - cy) * c
    inside = (np.abs(ou) <= wx / 2 + 1e-9) & (np.abs(ov) <= wy / 2 + 1e-9)
    return np.where(near & inside, side, -1)


def compare(boxes, box, ground_patches, points, n_theta=8, n_phi=32, n_mu=16, n_phi_p=32, walks=100_000,
            device="cpu", scene_options=None, seed=0):
    """Rows (receiver, quantity, reference, standard error, RayMRT)."""
    altitude, azimuth = SUN
    sun = sun_vector(altitude, azimuth)
    raster = boxes.rasterise(DOMAIN)
    scene = Scene(raster, device=device, **(scene_options or {}))
    rad = Radiation(scene, build_visibility(scene, n_theta, n_phi), n_theta, n_phi)
    albedo = scene.element_values(ALBEDO["ground"], ALBEDO["roof"], ALBEDO["wall"])
    emissivity = scene.element_values(EMISSIVITY["ground"], EMISSIVITY["roof"], EMISSIVITY["wall"])
    temperature = scene.element_values(TEMPERATURE["ground"], TEMPERATURE["roof"], TEMPERATURE["wall"])
    open_ground = DIRECT_NORMAL * math.sin(math.radians(altitude)) + DIFFUSE
    sw = rad.shortwave(albedo, rad.direct_irradiance(DIRECT_NORMAL, altitude, azimuth), rad.sky_irradiance(DIFFUSE),
                       ALBEDO["ground"], open_ground)
    lw = rad.longwave(emissivity, temperature, rad.sky_irradiance(SKY_LONGWAVE), EMISSIVITY["ground"],
                      TEMPERATURE["ground"], SKY_LONGWAVE)
    k_abs, l_in, area = sw["absorbed"].cpu().numpy(), lw["incident"].cpu().numpy(), scene.area.cpu().numpy()
    tracer = r3.PathTracer(boxes, {r3.GROUND: ALBEDO["ground"], r3.ROOF: ALBEDO["roof"], r3.WALL: ALBEDO["wall"]},
                           {r3.GROUND: EMISSIVITY["ground"], r3.ROOF: EMISSIVITY["roof"], r3.WALL: EMISSIVITY["wall"]},
                           {r3.GROUND: TEMPERATURE["ground"], r3.ROOF: TEMPERATURE["roof"], r3.WALL: TEMPERATURE["wall"]},
                           DIRECT_NORMAL, sun, DIFFUSE, SKY_LONGWAVE, seed=seed)
    rows = []
    cx, cy, wx, wy, h, angle = boxes.boxes[box]
    # facades: power per unit true area
    side_of = facade_elements(scene, boxes, box)
    wall_slice = slice(scene.n_top, scene.tree_start)
    for side, name in enumerate(SIDES):
        corner, edge_u, edge_v, normal = boxes.facade(box, side)
        true_area = np.linalg.norm(edge_u) * h
        sel = side_of == side
        ref_k, se_k = tracer.patch(corner, edge_u, edge_v, normal, walks)
        ref_l, se_l = tracer.patch(corner, edge_u, edge_v, normal, walks, "longwave")
        model_area = float(area[wall_slice][sel].sum())
        rows.append((f"facade {name}", "area (raster / true)", 1.0, 0.0, model_area / true_area))
        # power per unit true area (area error included) and the flux itself (per unit model area)
        rows.append((f"facade {name}", "shortwave absorbed", (1 - ALBEDO["wall"]) * ref_k, (1 - ALBEDO["wall"]) * se_k,
                     float((area[wall_slice][sel] * k_abs[wall_slice][sel]).sum() / true_area)))
        rows.append((f"facade {name}", "longwave incident", ref_l, se_l,
                     float((area[wall_slice][sel] * l_in[wall_slice][sel]).sum() / true_area)))
        rows.append((f"facade {name}", "shortwave absorbed flux", (1 - ALBEDO["wall"]) * ref_k,
                     (1 - ALBEDO["wall"]) * se_k, float((area[wall_slice][sel] * k_abs[wall_slice][sel]).sum() / model_area)))
        rows.append((f"facade {name}", "longwave incident flux", ref_l, se_l,
                     float((area[wall_slice][sel] * l_in[wall_slice][sel]).sum() / model_area)))
    # roof (cells whose centre is inside the box) against the true roof
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    ex, ey = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    corner = np.array([cx, cy, h]) - ex * wx / 2 - ey * wy / 2
    ref_k, se_k = tracer.patch(corner, ex * wx, ey * wy, (0, 0, 1), walks)
    ref_l, se_l = tracer.patch(corner, ex * wx, ey * wy, (0, 0, 1), walks, "longwave")
    top_x, top_y = scene.centre_np[:scene.n_top, 0], scene.centre_np[:scene.n_top, 1]
    tu, tv = (top_x - cx) * c + (top_y - cy) * s, -(top_x - cx) * s + (top_y - cy) * c
    roof = (np.abs(tu) <= wx / 2) & (np.abs(tv) <= wy / 2)
    rows.append(("roof", "shortwave absorbed", (1 - ALBEDO["roof"]) * ref_k, (1 - ALBEDO["roof"]) * se_k,
                 float(k_abs[:scene.n_top][roof].mean())))
    rows.append(("roof", "longwave incident", ref_l, se_l, float(l_in[:scene.n_top][roof].mean())))
    # ground patches (x0, y0, x1, y1), on whole cells
    for x0, y0, x1, y1 in ground_patches:
        ref_k, se_k = tracer.patch(np.array([x0, y0, 0.0]), np.array([x1 - x0, 0, 0.0]), np.array([0, y1 - y0, 0.0]),
                                   (0, 0, 1), walks)
        ref_l, se_l = tracer.patch(np.array([x0, y0, 0.0]), np.array([x1 - x0, 0, 0.0]), np.array([0, y1 - y0, 0.0]),
                                   (0, 0, 1), walks, "longwave")
        cells = (top_x > x0) & (top_x < x1) & (top_y > y0) & (top_y < y1) & (scene.kind_np[:scene.n_top] == GROUND)
        name = f"ground ({x0:g}-{x1:g}, {y0:g}-{y1:g})"
        rows.append((name, "shortwave absorbed", (1 - ALBEDO["ground"]) * ref_k, (1 - ALBEDO["ground"]) * se_k,
                     float(k_abs[:scene.n_top][cells].mean())))
        rows.append((name, "longwave incident", ref_l, se_l, float(l_in[:scene.n_top][cells].mean())))
    # pedestrians
    walkers = Pedestrians(scene, np.asarray(points, float), 1.1, n_mu, n_phi_p)
    k_model = walkers.fluxes(sw["radiosity"], sw["exterior_radiosity"], DIFFUSE).cpu().numpy()
    l_model = walkers.fluxes(lw["radiosity"], lw["exterior_radiosity"], SKY_LONGWAVE).cpu().numpy()
    lit_model = walkers.sunlit(altitude, azimuth).cpu().numpy()
    for i, (x, y) in enumerate(points):
        k_ref, k_se = tracer.sensors((x, y, 1.1), walks)
        l_ref, l_se = tracer.sensors((x, y, 1.1), walks, "longwave")
        lit_ref = tracer.sunlit((x, y, 1.1))
        name = f"pedestrian ({x:g}, {y:g})"
        rows.append((name, "sunlit", lit_ref, 0.0, float(lit_model[i])))
        rows.append((name, "shortwave lateral mean", float(k_ref[2:6].mean()), float(k_se[2:6].mean() / 2),
                     float(k_model[i, 2:6].mean())))
        rows.append((name, "longwave lateral mean", float(l_ref[2:6].mean()), float(l_se[2:6].mean() / 2),
                     float(l_model[i, 2:6].mean())))
        t_ref = mean_radiant_temperature(k_ref[None], l_ref[None], DIRECT_NORMAL, altitude, azimuth, [lit_ref])[0]
        t_model = mean_radiant_temperature(k_model[i:i + 1], l_model[i:i + 1], DIRECT_NORMAL, altitude, azimuth,
                                           lit_model[i:i + 1])[0]
        rows.append((name, "Tmrt (six)", float(t_ref), 0.05, float(t_model)))
    return rows, scene


CASES = {
    "aligned array": (lambda: block_array(0.0),
                      [(46, 46, 50, 50), (70, 56, 74, 64), (56, 70, 64, 74), (4, 4, 12, 12)],
                      [(48.5, 60.5), (60.5, 71.5), (72.5, 72.5), (45.5, 45.5), (10.5, 100.5)]),
    "single box 0": (lambda: single_box(0.0), [(76, 56, 80, 64), (56, 70, 64, 74)], [(75.5, 60.5), (60.5, 71.5)]),
    "single box 15": (lambda: single_box(15.0), [(78, 56, 82, 64), (56, 74, 64, 78)], [(77.5, 60.5), (60.5, 73.5)]),
    "single box 30": (lambda: single_box(30.0), [(78, 56, 82, 64), (56, 76, 64, 80)], [(77.5, 60.5), (60.5, 75.5)]),
    "single box 45": (lambda: single_box(45.0), [(78, 56, 82, 64), (56, 78, 64, 82)], [(77.5, 60.5), (60.5, 77.5)]),
    "array turned 30": (lambda: block_array(30.0), [(4, 4, 12, 12)], [(60.5, 74.5), (47.5, 67.5), (10.5, 100.5)]),
}


def run_case(name, **options):
    make, patches, points = CASES[name]
    boxes, box = make()
    return compare(boxes, box, patches, points, **options)

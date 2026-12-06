"""Step 6: three-dimensional reference and slanted walls."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.reference import CanyonStrips  # noqa: E402
from raymrt.reference3d import GROUND, ROOF, WALL, Boxes, PathTracer  # noqa: E402
from raymrt.verification import random_block  # noqa: E402
from raymrt.verification3d import run_case  # noqa: E402
from raymrt.walls import wall_normals  # noqa: E402


def test_path_tracer_reproduces_the_exact_canyon():
    boxes = Boxes([(-10.0, 0, 20, 4000, 12, 0), (22.0, 0, 20, 4000, 12, 0)])
    sun = np.array([math.cos(math.radians(60)), 0.0, math.sin(math.radians(60))])    # azimuth 90: east
    tracer = PathTracer(boxes, {GROUND: 0.15, ROOF: 0.15, WALL: 0.6}, direct_normal=800.0, sun=sun,
                        diffuse_horizontal=120.0, bounces=12, seed=1)
    exact = CanyonStrips(12.0, 12.0)
    incident = exact.shortwave(exact.per_strip(0.6, 0.15, 0.6), exact.direct(800.0, 60.0, 90.0), 120.0)["incident"]
    mean, error = tracer.patch(np.array([0.0, -5, 3]), np.array([0.0, 10, 0]), np.array([0.0, 0, 1]), (1, 0, 0), 50_000)
    assert abs(mean - incident[3]) < 4 * error + 0.5


def test_wall_normals_of_a_turned_box():
    for angle in (0, 30, 45):
        box = Boxes([(60.0, 60.0, 24.0, 16.0, 15.0, angle)])
        normals, slanted = wall_normals(box.rasterise((120, 120)))
        if angle == 0:
            assert not slanted.any()
            continue
        true = [box.facade(0, k)[3][:2] for k in range(4)]
        found = normals[slanted]
        worst = max(min(math.degrees(math.acos(min(1.0, float(n @ t)))) for t in true) for n in found)
        assert worst < 10.0
    assert wall_normals(random_block(120, seed=0))[1].sum() < 20      # grid-aligned blocks: (almost) none


def test_slanted_walls_fix_the_staircase():
    rows, _ = run_case("single box 30", walks=20_000, scene_options={"slanted_walls": True})
    area = [v for r, q, ref, se, v in rows if q.startswith("area")]
    longwave = [v - ref for r, q, ref, se, v in rows if q == "longwave incident flux"]
    tmrt = [v - ref for r, q, ref, se, v in rows if q == "Tmrt (six)"]
    assert max(abs(a - 1) for a in area) < 0.06
    assert max(abs(d) for d in longwave) < 2.0
    assert max(abs(d) for d in tmrt) < 0.5
    staircase, _ = run_case("single box 30", walks=20_000)
    assert min(v - ref for r, q, ref, se, v in staircase if q == "longwave incident flux") > 4.0     # the error fixed

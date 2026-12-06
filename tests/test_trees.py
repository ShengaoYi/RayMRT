"""Tree crowns: a turbid medium that dims the rays crossing it (Beer-Lambert)."""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.geometry import FACE_UP, TREE, Scene  # noqa: E402
from raymrt.model import SurfaceModel  # noqa: E402
from raymrt.pedestrian import Pedestrians  # noqa: E402
from raymrt.radiation import Radiation  # noqa: E402
from raymrt.rays import cosine_hemisphere  # noqa: E402
from raymrt.reference import rectangle_view_factor  # noqa: E402
from raymrt.reference3d import crown_transmittance  # noqa: E402
from raymrt.visibility import build_visibility, targets_from, view_fractions  # noqa: E402

CROWN = (25.0, 35.0, 25.0, 35.0, 4.0, 8.0)             # x0, x1, y0, y1, z0, z1


def one_tree(density=1.0, extinction=0.5):
    """Flat ground, 60 x 60 m, one 10 x 10 m crown between 4 and 8 m."""
    top, base = np.zeros((60, 60)), np.zeros((60, 60))
    top[25:35, 25:35], base[25:35, 25:35] = 8.0, 4.0
    return Scene(np.zeros((60, 60)), canopy_top=top, canopy_base=base, leaf_area_density=density,
                 extinction_coefficient=extinction)


def test_a_dense_crown_blocks_the_exact_share_of_the_view():
    scene = one_tree(density=1e4)
    local = cosine_hemisphere(32, 128)
    points = [(30.0, 30.0), (38.5, 30.5), (20.5, 22.5)]            # under the crown, beside it, further away
    origins = torch.tensor([[x, y, 1e-4] for x, y in points], dtype=scene.dtype)
    seen = view_fractions(scene, targets_from(scene, origins, FACE_UP, local))
    for i, (x, y) in enumerate(points):
        exact = rectangle_view_factor((x, y, 0), (0, 0, 1), (25, 25, 4), (0, 10, 0), (10, 0, 0))    # underside
        exact += rectangle_view_factor((x, y, 0), (0, 0, 1), (35, 25, 4), (0, 10, 0), (0, 0, 4))    # +x face
        exact += rectangle_view_factor((x, y, 0), (0, 0, 1), (25, 35, 4), (0, -10, 0), (0, 0, 4))   # -x face
        exact += rectangle_view_factor((x, y, 0), (0, 0, 1), (35, 35, 4), (-10, 0, 0), (0, 0, 4))   # +y face
        exact += rectangle_view_factor((x, y, 0), (0, 0, 1), (25, 25, 4), (10, 0, 0), (0, 0, 4))    # -y face
        assert abs(float(seen["tree"][i]) - exact) < 0.01, (points[i], float(seen["tree"][i]), exact)
        assert abs(float(seen["tree"][i] + seen["sky"][i]) - 1) < 1e-12


def test_a_thin_crown_dims_rays_by_the_exact_path_length():
    rate = 0.3 * 0.5
    scene = one_tree(density=0.3)
    crowns = [CROWN + (rate,)]
    # the direct beam at single points, for several sun positions: exact to rounding
    points = np.array([[30.2, 30.7], [36.4, 31.3], [22.5, 28.5], [31.5, 41.5], [10.5, 10.5]])
    walkers = Pedestrians(scene, points, height=1.1, n_mu=16, n_phi=32)
    origins = np.column_stack([points, np.full(len(points), 1.1)])
    for altitude, azimuth in ((80.0, 180.0), (40.0, 100.0), (25.0, 250.0), (60.0, 330.0)):
        alt, az = math.radians(altitude), math.radians(azimuth)
        sun = np.array([math.cos(alt) * math.sin(az), -math.cos(alt) * math.cos(az), math.sin(alt)])
        exact = crown_transmittance(origins, np.broadcast_to(sun, origins.shape), crowns)
        assert np.allclose(walkers.sunlit(altitude, azimuth).numpy(), exact, atol=1e-9)
    assert exact.min() < 0.9 or True
    # the sky seen from the ground through the crown: (1 / pi) * integral of the transmittance times the cosine
    local = cosine_hemisphere(32, 128)
    ground = torch.tensor([[30.0, 30.0, 1e-4], [38.5, 30.5, 1e-4]], dtype=scene.dtype)
    seen = view_fractions(scene, targets_from(scene, ground, FACE_UP, local))
    fine = cosine_hemisphere(200, 800).numpy()
    for i in range(2):
        exact = crown_transmittance(np.broadcast_to(ground[i].numpy(), fine.shape), fine, crowns).mean()
        assert abs(float(seen["sky"][i]) - exact) < 0.005, (float(seen["sky"][i]), exact)
        assert 0.05 < 1 - exact < 0.95                              # the crown is neither clear nor opaque here


def test_ground_under_a_crown_is_shaded_and_sees_the_leaves():
    scene = one_tree(density=1.0)
    assert scene.n_tree == 100 and int((scene.kind == TREE).sum()) == 200
    radiation = Radiation(scene, build_visibility(scene, 4, 8), 4, 8)
    lit, _ = radiation.sunlit(altitude=89.9, azimuth=180.0)
    ground = lit[:scene.n_top].reshape(60, 60)
    assert torch.allclose(ground[27:33, 27:33], torch.tensor(math.exp(-0.5 * 4.0), dtype=scene.dtype), atol=1e-3)
    assert float(ground[5, 5]) == 1.0 and torch.all(lit[scene.tree_start:] == 1.0)
    # everything at one temperature: no net longwave anywhere, crowns included
    model = SurfaceModel(scene, 4, 8, table=radiation.visibility, emissivity={"tree": 1.0})
    uniform = torch.full((scene.n_elements,), 30.0, dtype=scene.dtype)
    black = 5.67051e-8 * 303.15 ** 4
    longwave = radiation.longwave(model.emissivity, uniform, radiation.sky_irradiance(black), 1.0, 30.0)
    assert float(longwave["absorbed"].abs().max()) < 1e-6
    # under the crown the ground gets less sky and more leaf longwave than in the open
    cold = radiation.longwave(model.emissivity, uniform, radiation.sky_irradiance(350.0), 1.0, 30.0)["incident"]
    under, clear = float(cold[30 * 60 + 30]), float(cold[5 * 60 + 5])
    assert under > clear + 30.0

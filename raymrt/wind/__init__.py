"""Diagnostic (mass-consistent) wind model on the RayMRT raster.

grid.py      voxel grid of the air above a building height raster
solver.py    Poisson solver that removes the divergence of an initial field
profiles.py  approach-flow profiles, urban morphology (lambda_f, Hanna-Britter)
zones.py     empirical (Röckle / QUIC-URB / URock) zones of the initial field
checks.py    exact checks of the solver (step 2)
checks_zones.py  checks of the zones and profiles (step 3)

Notes in docs/wind_CN.md.
"""

from .grid import WindGrid, vertical_faces  # noqa: F401
from .profiles import initial_field, log_law, power_law, uniform, urban_law, components, morphology  # noqa: F401
from .zones import zone_field  # noqa: F401
from .solver import balance, functional  # noqa: F401

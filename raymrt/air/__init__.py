"""Air temperature (and humidity) field over the RayMRT raster: steady
advection-diffusion on the wind model's grid, with the surfaces' sensible
heat as sources (docs/air_temperature_plan_CN.md).

transport.py  the finite-volume operator, TVD deferred correction, BiCGSTAB
exchange.py   eddy diffusivity, surface elements -> air cells, sources
checks.py     exact checks (stage 1)
"""

from .transport import RHO_CP, Transport, solve  # noqa: F401
from .exchange import diffusivity, element_cells, surface_distance, surface_sources  # noqa: F401

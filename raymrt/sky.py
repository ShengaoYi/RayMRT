"""Sky radiance distribution: the all-weather model of Perez, Seals and
Michalsky (1993, Solar Energy 50, 235-245).

Relative radiance of the sky point at zenith angle zeta and angle gamma from
the sun:

    lv = [1 + a exp(b / cos zeta)] * [1 + c exp(d gamma) + e cos^2 gamma]

a ... e depend on the sky clearness (8 classes), the sky brightness and the
solar zenith angle. The radiance is scaled so that an unobstructed
horizontal surface receives the diffuse horizontal irradiance.

Unlike the UMEP / SOLWEIG code (Perez_v3), the clearness and the coefficient
d of the first class follow the published formulas, and the air mass is that
of Kasten and Young (1989).
"""

from __future__ import annotations

import math

import numpy as np
import torch

COEFFICIENTS = {   # rows: clearness classes 1 to 8; columns: x1, x2, x3, x4 of x = x1 + x2 Z + Delta (x3 + x4 Z)
    "a": [[1.3525, -0.2576, -0.2690, -1.4366], [-1.2219, -0.7730, 1.4148, 1.1016], [-1.1000, -0.2515, 0.8952, 0.0156],
          [-0.5484, -0.6654, -0.2672, 0.7117], [-0.6000, -0.3566, -2.5000, 2.3250], [-1.0156, -0.3670, 1.0078, 1.4051],
          [-1.0000, 0.0211, 0.5025, -0.5119], [-1.0500, 0.0289, 0.4260, 0.3590]],
    "b": [[-0.7670, 0.0007, 1.2734, -0.1233], [-0.2054, 0.0367, -3.9128, 0.9156], [0.2782, -0.1812, -4.5000, 1.1766],
          [0.7234, -0.6219, -5.6812, 2.6297], [0.2937, 0.0496, -5.6812, 1.8415], [0.2875, -0.5328, -3.8500, 3.3750],
          [-0.3000, 0.1922, 0.7023, -1.6317], [-0.3250, 0.1156, 0.7781, 0.0025]],
    "c": [[2.8000, 0.6004, 1.2375, 1.0000], [6.9750, 0.1774, 6.4477, -0.1239], [24.7219, -13.0812, -37.7000, 34.8438],
          [33.3389, -18.3000, -62.2500, 52.0781], [21.0000, -4.7656, -21.5906, 7.2492],
          [14.0000, -0.9999, -7.1406, 7.5469], [19.0000, -5.0000, 1.2438, -1.9094],
          [31.0625, -14.5000, -46.1148, 55.3750]],
    "d": [[1.8734, 0.6297, 0.9738, 0.2809], [-1.5798, -0.5081, -1.7812, 0.1080], [-5.0000, 1.5218, 3.9229, -2.6204],
          [-3.5000, 0.0016, 1.1477, 0.1062], [-3.5000, -0.1554, 1.4062, 0.3988], [-3.4000, -0.1078, -1.0750, 1.5702],
          [-4.0000, 0.0250, 0.3844, 0.2656], [-7.2312, 0.4050, 13.3500, 0.6234]],
    "e": [[0.0356, -0.1246, -0.5718, 0.9938], [0.2624, 0.0672, -0.2190, -0.4285], [-0.0156, 0.1597, 0.4199, -0.5562],
          [0.4659, -0.3296, -0.0876, -0.0329], [0.0032, 0.0766, -0.0656, -0.1294], [-0.0672, 0.4016, 0.3017, -0.4844],
          [1.0468, -0.3788, -2.4517, 1.4656], [1.5000, -0.6426, 1.8564, 0.5636]]}
CLEARNESS_LIMITS = (1.065, 1.230, 1.500, 1.950, 2.800, 4.500, 6.200)
MIN_COS_ZENITH = 0.05          # the formula is not meant for the last 3 degrees above the horizon


def perez_parameters(direct_normal, diffuse_horizontal, altitude_deg, day_of_year):
    """Clearness, brightness and the coefficients a ... e."""
    zenith = math.radians(90.0 - altitude_deg)
    clearness = ((diffuse_horizontal + direct_normal) / diffuse_horizontal + 1.041 * zenith ** 3) / (
        1 + 1.041 * zenith ** 3)
    angle = 2 * math.pi * day_of_year / 365.0
    extraterrestrial = 1367.0 * (1.00011 + 0.034221 * math.cos(angle) + 0.00128 * math.sin(angle)
                                 + 0.000719 * math.cos(2 * angle) + 0.000077 * math.sin(2 * angle))
    air_mass = 1.0 / (math.sin(math.radians(altitude_deg)) + 0.50572 * (altitude_deg + 6.07995) ** -1.6364)
    brightness = air_mass * diffuse_horizontal / extraterrestrial
    index = sum(clearness >= limit for limit in CLEARNESS_LIMITS)
    value = lambda x: x[0] + x[1] * zenith + brightness * (x[2] + x[3] * zenith)
    out = {name: value(COEFFICIENTS[name][index]) for name in "abe"}
    if index == 0:
        c, d = COEFFICIENTS["c"][0], COEFFICIENTS["d"][0]
        out["c"] = math.exp(max(brightness * (c[0] + c[1] * zenith), 0.0) ** c[2]) - c[3]
        out["d"] = -math.exp(brightness * (d[0] + d[1] * zenith)) + d[2] + brightness * d[3]
    else:
        out["c"], out["d"] = value(COEFFICIENTS["c"][index]), value(COEFFICIENTS["d"][index])
    out.update(clearness=clearness, brightness=brightness, clearness_class=index + 1)
    return out


class PerezSky:
    """Callable sky: radiance (W m-2 sr-1) of unit directions (..., 3) in model
    coordinates (x east, y south, z up), torch tensor or numpy array; zero
    below the horizon."""

    def __init__(self, direct_normal, diffuse_horizontal, altitude_deg, azimuth_deg, day_of_year):
        if altitude_deg <= 0 or diffuse_horizontal <= 0:
            raise ValueError("the Perez sky needs the sun above the horizon and diffuse radiation")
        self.diffuse_horizontal = float(diffuse_horizontal)
        self.parameters = perez_parameters(float(direct_normal), float(diffuse_horizontal), float(altitude_deg),
                                           float(day_of_year))
        alt, az = math.radians(altitude_deg), math.radians(azimuth_deg)
        self.sun = (math.cos(alt) * math.sin(az), -math.cos(alt) * math.cos(az), math.sin(alt))
        # scale: integral of lv * cos(zenith) over the hemisphere on a fine grid (uniform in cos(zenith) and azimuth)
        n_mu, n_phi = 400, 720
        mu = (torch.arange(n_mu, dtype=torch.float64) + 0.5) / n_mu
        phi = (torch.arange(n_phi, dtype=torch.float64) + 0.5) / n_phi * 2 * math.pi
        sin_t = torch.sqrt(1 - mu ** 2)[:, None]
        grid = torch.stack([sin_t * torch.cos(phi)[None], sin_t * torch.sin(phi)[None], mu[:, None].expand(-1, n_phi)], -1)
        integral = float((self.relative(grid) * mu[:, None]).sum()) * (1.0 / n_mu) * (2 * math.pi / n_phi)
        self.scale = self.diffuse_horizontal / integral

    def relative(self, directions):
        p = self.parameters
        cos_zenith = torch.clamp(directions[..., 2], min=MIN_COS_ZENITH)
        cos_gamma = torch.clamp(directions[..., 0] * self.sun[0] + directions[..., 1] * self.sun[1]
                                + directions[..., 2] * self.sun[2], -1.0, 1.0)
        gamma = torch.arccos(cos_gamma)
        lv = (1 + p["a"] * torch.exp(p["b"] / cos_zenith)) * (1 + p["c"] * torch.exp(p["d"] * gamma)
                                                              + p["e"] * cos_gamma ** 2)
        return torch.clamp(lv, min=0.0) * (directions[..., 2] > 0)

    def __call__(self, directions):
        if isinstance(directions, np.ndarray):
            return (self.scale * self.relative(torch.from_numpy(directions))).numpy()
        return self.scale * self.relative(directions)

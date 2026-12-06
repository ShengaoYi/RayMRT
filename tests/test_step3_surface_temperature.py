"""Step 3: surface temperatures against the exact canyon reference."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.verification import step3_case, step3_errors  # noqa: E402


def test_surface_temperature_matches_exact_canyon():
    series, case = step3_case(height=6.0, wall_albedo=0.6, axis_azimuth=0.0, days=1)
    for group, error in step3_errors(series, case).items():
        assert error["rmse"] < 0.2 and abs(error["bias"]) < 0.1, (group, error)
        assert error["t_max_exact"] > 30.0          # the day does heat the surfaces (air peaks at 33 C)

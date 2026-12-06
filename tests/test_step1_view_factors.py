"""Step 1: the ray engine reproduces exact view factors."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.verification import step1_cases, step1_closure  # noqa: E402


def test_view_factors_match_exact_values():
    rows = step1_cases(n_theta=32, n_phi=128)
    worst = max(rows, key=lambda row: abs(row[3] - row[2]))
    assert abs(worst[3] - worst[2]) < 0.01, worst


def test_view_factors_converge_with_directions():
    error = lambda rows: sum(abs(r[3] - r[2]) for r in rows) / len(rows)
    assert error(step1_cases(32, 128)) < error(step1_cases(8, 32))


def test_rows_sum_to_one_and_open_wall_sees_half_sky():
    closure = step1_closure()
    assert closure["max |sum - 1|"] < 1e-12
    low, high = closure["wall sky (exact 0.5)"]
    assert abs(low - 0.5) < 1e-12 and abs(high - 0.5) < 1e-12
    assert closure["roof sky (exact 1)"] == 1.0

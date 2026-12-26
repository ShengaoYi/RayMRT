"""Verify grouping, opt-in gates and fallbacks without allocating GPU state."""
from types import SimpleNamespace

import pytest
import torch

from raymrt import _lw


def test_crown_runs_preserve_order():
    sizes = torch.tensor([1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128])
    row_ids = torch.arange(0, 2 * len(sizes), 2)
    rows = row_ids.repeat_interleave(sizes)
    actual, offsets = _lw.crown_plan(rows)
    assert actual.dtype == offsets.dtype == torch.int32
    assert torch.equal(actual, row_ids)
    assert offsets[0] == 0 and offsets[-1] == len(rows)
    assert torch.equal(offsets.diff(), sizes)


@pytest.mark.parametrize("deterministic,valid_version",[(False, True), (True, False), (True, True)])
def test_plan_gate(monkeypatch, deterministic, valid_version):
    monkeypatch.setattr(_lw, "OPT", {"lw_rows"})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
    monkeypatch.setattr(torch.version, "git_version",
                        "70d99e998b4955e0049d13a98d77ae1b14db1f45" if valid_version else "other")
    owner = SimpleNamespace(_surface=True, _delta_ids=(0,0), _crown_row=torch.tensor([0,0,3]))
    _lw.prepare(owner)
    assert (owner._ordered_lw is not None) == (deterministic and valid_version)
    assert owner._packed_lw is None


def test_cpu_fallback():
    assert _lw.compress(torch.zeros(3, 128, dtype=torch.int32)) is None
    assert not _lw.can_update([torch.ones(20)] * 5)

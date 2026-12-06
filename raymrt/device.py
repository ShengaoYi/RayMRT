"""Choosing where to compute.

The model runs in double precision (ray origins are offset from the surfaces
by 1e-4 of a cell, which single precision cannot hold at coordinates of
hundreds of metres), so Apple's "mps" device, which has no float64, is not
used: "auto" means CUDA when there is one, else the CPU.
"""

from __future__ import annotations

import torch


def pick_device(name="auto"):
    """A device name for Scene(device=...): "auto", "cpu", "cuda" or "cuda:N"."""
    if name in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was asked for but torch sees no GPU")
    if str(name).startswith("mps"):
        raise RuntimeError("the mps device has no float64; use the CPU on a Mac")
    return str(name)


RAY_LIMIT = 64_000_000        # most rays traced at once on a GPU; a caller may lower it after an out-of-memory error
PEAK_BYTES_PER_RAY = 450      # measured on the CPU (2026-12-04): 300 to 450 for the visibility, sunlit and
#                               pedestrian paths, with and without trees (about 170 of state, the rest temporaries)
MEMORY_SHARE = 0.4            # share of the free GPU memory a batch may take at its peak


def ray_batch(device):
    """Rays traced at once. Every step of the ray march is a fixed number of
    tensor operations whatever the number of rays, so a GPU should be given
    large batches: as many as fit in MEMORY_SHARE of the memory that is free
    (memory torch holds in its cache without using it counts as free)."""
    device = torch.device(device)
    if device.type != "cuda":
        return 4_000_000
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return int(min(RAY_LIMIT, max(1_000_000, MEMORY_SHARE * free / PEAK_BYTES_PER_RAY)))


def describe(device):
    """One line about the device, for logs."""
    if torch.device(device).type != "cuda":
        return f"CPU ({torch.get_num_threads()} threads), torch {torch.__version__}"
    index = torch.device(device).index or 0
    props = torch.cuda.get_device_properties(index)
    return (f"{props.name}, {props.total_memory / 1e9:.1f} GB, torch {torch.__version__}, "
            f"CUDA {torch.version.cuda}")

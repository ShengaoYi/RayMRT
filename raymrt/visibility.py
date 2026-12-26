"""Visibility table: what every surface element sees in every direction.

``table[e, d]`` is the id of the element that direction ``d`` of element
``e`` ends on, ``SKY_ID`` or ``EXTERIOR_ID`` (flat ground outside the
raster). Directions are cosine-weighted (rays.cosine_hemisphere), so the view
factor from ``e`` to a set of elements is the fraction of its row that points
into the set.

With trees the table is a ``Visibility``: besides the target behind the
crowns it holds, per ray, the share that passes the crowns (``through``) and
the tree element that takes the rest (``crown``). A ray then counts
``through`` for its target and ``1 - through`` for that tree.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from ._perf import OPT
from .device import ray_batch
from .geometry import Scene, GROUND, ROOF, WALL
from .rays import EXTERIOR, SIDE, TOP, cosine_hemisphere, spread_offsets, to_world, trace

SKY_ID, EXTERIOR_ID = -1, -2


class Visibility:
    """Targets (int32), crown elements (int32, -1 where no crown is crossed)
    and the share passing the crowns (uint8, 255 = all), each (rows, D)."""

    def __init__(self, target, crown, through):
        self.target, self.crown, self.through = target, crown, through

    shape = property(lambda self: self.target.shape)
    device = property(lambda self: self.target.device)

    def numel(self):
        return self.target.numel()

    def save(self, path):
        np.savez(path, target=self.target.cpu().numpy(), crown=self.crown.cpu().numpy(),
                 through=self.through.cpu().numpy())

    @staticmethod
    def load(path, device="cpu"):
        data = np.load(path)
        return Visibility(*(torch.as_tensor(data[key], device=device) for key in ("target", "crown", "through")))


def as_visibility(table):
    """Parts of a table: (target, crown or None, through or None)."""
    if isinstance(table, Visibility):
        return table.target, table.crown, table.through
    return table, None, None


def targets_along(scene, origins, directions, crowns=False, on_segment=None, *, grid=False):
    """Element ids at the end of rays: ``origins`` and ``directions`` (N, 3).
    SKY_ID, EXTERIOR_ID or an element id per ray. With ``crowns``: also the
    tree element crossed first (-1: none) and the share of the ray that
    passes the crowns."""
    if grid and on_segment is not None:
        raise ValueError("segment callbacks require explicit rays")
    if ("hit_ids" in OPT and on_segment is None and scene.voxel == 1.0 and os.getenv("RAYMRT_LIB")
            and type(scene) is Scene):
        from ._native import trace_native
        return trace_native(scene, origins, directions, crowns, grid=grid, targets=True)
    if grid:
        from ._native import trace_native
        hits = trace_native(scene, origins, directions, crowns=True, grid=True)
    else:
        hits = trace(scene, origins, directions, crowns=True, on_segment=on_segment)
    kind, cell, hit_face, z, depth, crown_cell, crown_below = hits
    target = torch.full_like(kind, SKY_ID)
    target[kind == EXTERIOR] = EXTERIOR_ID
    top = kind == TOP
    target[top] = cell[top]
    side = kind == SIDE
    target[side] = scene.side_hit_element(cell[side], hit_face[side], z[side])
    if not crowns:
        return target
    crown = torch.full_like(kind, -1)
    crossed = crown_cell >= 0
    crown[crossed] = scene.canopy_hit_element(crown_cell[crossed], crown_below[crossed])
    return target, crown, torch.exp(-depth)


def pack(parts):
    """(target, crown, passing share) of rays as the three table dtypes."""
    target, crown, passing = parts
    return target.to(torch.int32), crown.to(torch.int32), torch.round(passing * 255).to(torch.uint8)


def targets_from(scene, origins, face, local_directions):
    """What is seen from points that all have the surface normal of ``face``.
    ``origins``: (P, 3), one point for all directions, or (P, D, 3), one point
    per direction. Returns a (P, D) long tensor, or a Visibility when the
    scene has trees."""
    world = to_world(local_directions, face)
    p, d = origins.shape[0], world.shape[0]
    start = origins[:, None, :].expand(p, d, 3) if origins.dim() == 2 else origins
    rays = (start.reshape(-1, 3), world[None].expand(p, d, 3).reshape(-1, 3))
    if scene.n_tree == 0:
        return targets_along(scene, *rays).reshape(p, d)
    return Visibility(*(part.reshape(p, d) for part in pack(targets_along(scene, *rays, crowns=True))))


def build_visibility(scene, n_theta=8, n_phi=32, elements=None, spread=True, max_rays=None):
    """Visibility table of ``elements`` (default: all): an int32 tensor, or a
    Visibility when the scene has trees.

    ``spread``: every direction starts from a different point of the element,
    so the row holds area-averaged view factors of the element. False starts
    all rays at the element centre."""
    local = cosine_hemisphere(n_theta, n_phi, dtype=scene.dtype, device=scene.device)
    offsets = spread_offsets(local.shape[0], dtype=scene.dtype, device=scene.device) if spread else None
    ids = torch.arange(scene.n_elements, device=scene.device) if elements is None else torch.as_tensor(
        elements, dtype=torch.long, device=scene.device)
    d, trees = local.shape[0], scene.n_tree > 0
    table = torch.full((ids.numel(), d), SKY_ID, dtype=torch.int32, device=scene.device)
    crown = torch.full((ids.numel(), d), -1, dtype=torch.int32, device=scene.device) if trees else None
    through = torch.full((ids.numel(), d), 255, dtype=torch.uint8, device=scene.device) if trees else None
    per_chunk = max(1, (max_rays or ray_batch(scene.device)) // d)

    if "bounded" in OPT and ids.is_cuda:
        limit = 1048576 if "ray_blocks" in OPT and "hit_ids" in OPT and scene.voxel == 1.0 else 262144
        per_chunk = min(per_chunk, max(1, limit // d))

    def fill(part, origins, directions):
        if trees:
            a, b, c = pack(targets_along(scene, origins, directions, crowns=True))
            table[part], crown[part], through[part] = (a.reshape(part.numel(), d), b.reshape(part.numel(), d),
                                                       c.reshape(part.numel(), d))
        else:
            table[part] = targets_along(scene, origins, directions).reshape(part.numel(), d).to(torch.int32)

    slanted = scene.slanted[ids]
    groups = [(face, ((scene.normal[ids] == face) & ~slanted).nonzero(as_tuple=True)[0]) for face in range(5)]
    groups.append((None, slanted.nonzero(as_tuple=True)[0]))      # walls with their own normal
    for face, rows in groups:
        world = to_world(local, face) if face is not None and rows.numel() and "ray_blocks" in OPT else None
        for start in range(0, rows.numel(), per_chunk):
            part = rows[start:start + per_chunk]
            origins = scene.origins(ids[part], offsets=offsets)
            if origins.dim() == 2:
                origins = origins[:, None, :].expand(-1, d, 3)
            directions = ((world if world is not None else to_world(local, face))[None].expand(part.numel(), d, 3) if face is not None
                          else scene.frames(ids[part], local))
            fill(part, origins.reshape(-1, 3), directions.reshape(-1, 3))
    return Visibility(table, crown, through) if trees else table


def view_fractions(scene, table):
    """View factors of every row of ``table`` to sky, ground, roofs, walls,
    trees and the exterior ground (dict of tensors; they sum to 1)."""
    target, crown, through = as_visibility(table)
    target = target.long()
    seen_kind = scene.kind[torch.clamp(target, min=0)]
    hit = target >= 0
    passing = 1.0 if through is None else through.to(scene.dtype) / 255.0
    share = lambda mask: (mask.to(scene.dtype) * passing).mean(dim=1)
    out = {"sky": share(target == SKY_ID), "exterior": share(target == EXTERIOR_ID),
           "ground": share(hit & (seen_kind == GROUND)), "roof": share(hit & (seen_kind == ROOF)),
           "wall": share(hit & (seen_kind == WALL))}
    out["tree"] = (1.0 - passing).mean(dim=1) if through is not None else torch.zeros_like(out["sky"])
    return out

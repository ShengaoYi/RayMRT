"""Leaf-area overlap between Scene crown columns and the (z,row,col) air grid.

No leaf energy balance or transpiration model is implied. Column IDs follow
scene.canopy_index. Radiation faces are never used as exchange areas.
"""
import numpy as np
import torch


def canopy_layers(scene, grid, terrain, lad, factor=1):
    """Map one-sided LAD (scalar or 2-D, vertically uniform) to air layers.

    terrain is the ground elevation in the scene's vertical datum. Return
    partial mappings for inspection, retaining missing area in the denominator.
    """
    if factor < 1 or int(factor) != factor or not np.isclose(scene.res * factor, grid.res):
        raise ValueError("inconsistent scene / air resolution")
    factor = int(factor)
    r, c = np.nonzero(np.isfinite(scene.canopy_top_np))
    if len(r) and (r.max() // factor >= grid.ny or c.max() // factor >= grid.nx):
        raise ValueError("crown outside horizontal air grid")
    on_tree = lambda x: np.broadcast_to(np.asarray(x, float), (scene.rows, scene.cols))[r, c]
    ground = on_tree(terrain)
    base = scene.canopy_base_np[r, c] - ground
    top = scene.canopy_top_np[r, c] - ground
    density = on_tree(lad)
    if not (np.isfinite(ground).all() and np.isfinite(density).all() and (density >= 0).all()):
        raise ValueError("invalid terrain or leaf area density")
    total = (top - base) * density * scene.res**2
    rows = []
    for k, (lo, hi) in enumerate(zip(grid.z_faces_np[:-1], grid.z_faces_np[1:])):
        dz = np.minimum(top, hi) - np.maximum(base, lo)
        use = np.flatnonzero((dz > 0) & (density > 0) & ~grid.solid_np[k, r // factor, c // factor])
        cells = (k * grid.ny + r[use] // factor) * grid.nx + c[use] // factor
        rows.append((use, cells, dz[use] * density[use] * scene.res**2))
    src, cell, area = (np.concatenate(x) for x in zip(*rows))
    mapped = np.bincount(src, weights=area, minlength=len(total))
    missing = np.maximum(total - mapped, 0.)
    return dict(source_id=src, cell_id=cell, area_m2=area, weight=area / total[src],
                height_agl_m=grid.z_np[cell // (grid.nx * grid.ny)],
                column_area_m2=total, missing_area_m2=missing)


def canopy_sources(mapping, sensible_W_total, water_kg_s_total):
    """Allocate signed totals exactly once. Refuse unmapped active columns."""
    h, m = (np.asarray(x, float) for x in (sensible_W_total, water_kg_s_total))
    area = mapping['column_area_m2']
    if any(x.shape != area.shape or not np.isfinite(x).all() for x in (h, m)):
        raise ValueError("expected finite heat and water rates per column")
    incomplete = (area <= 0) | (mapping['missing_area_m2'] > 1e-8 * area)
    if np.any(incomplete & ((h != 0) | (m != 0))):
        raise ValueError("active canopy source has unmapped leaf area")
    idx, w = mapping['source_id'], mapping['weight']
    return dict(source_id=idx, cell_id=mapping['cell_id'], sensible_W=h[idx] * w, water_kg_s=m[idx] * w)


def canopy_environment(grid, mapping, ta, q, p_pa, speed):
    """Collocated air variables per valid overlap. VEG supplies its own leaf temperature."""
    cell = torch.as_tensor(mapping['cell_id'], device=grid.device)
    result = {}
    for name, field in dict(Ta_C=ta, q=q, p_Pa=p_pa, U_ms=speed).items():
        a = torch.as_tensor(field, dtype=grid.dtype, device=grid.device).expand(grid.shape)
        result[name] = a.reshape(-1)[cell]
    return result

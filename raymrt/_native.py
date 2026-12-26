"""Optional same-source C++/CUDA ray kernel. Use a locally built library only."""
import ctypes as ct
import os
from functools import lru_cache
import torch
from ._perf import OPT


@lru_cache(None)
def _library(path, gpu):
    lib = ct.CDLL(path)
    if bool(lib.is_gpu()) != gpu:
        raise RuntimeError("Wrong host/device ray library")
    lib.march.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_int,
                          ct.c_double, ct.c_void_p, ct.c_int]
    return lib


def trace_native(scene, origins, directions, crowns, grid=False, *, targets=False):
    dev, dtype = origins.device, origins.dtype
    gpu = dev.type == 'cuda'
    n = len(origins) * (len(directions) if grid else 1)
    if (origins.shape != (len(origins), 3) or directions.shape != (len(directions), 3)
            or (not grid and directions.shape != origins.shape) or n >= 2**29):
        raise ValueError("Invalid native ray bundle")
    shape = scene.rows, scene.cols
    fields = [scene.height, scene.canopy_base, scene.canopy_top, scene.crown_extinction]
    if (scene.rows * scene.cols >= 2**31 or any(v.shape != shape for v in fields)
            or dtype not in (torch.float32, torch.float64) or dev.type not in ('cpu','cuda')
            or any(v.device != dev or v.dtype != dtype for v in fields+[directions])):
        raise ValueError("Unsupported native scene")
    meta = []
    if targets:
        meta = [scene.face_base, scene.face_level0, scene.face_levels, scene.canopy_index]
        if (scene.voxel != 1.0 or any(x.dtype != torch.long or x.device != dev
                or x.shape != (shape if i == 3 else (*shape,4)) for i,x in enumerate(meta))):
            raise ValueError("Invalid target lookup")
        empty = lambda dt: torch.empty(n, dtype=dt, device=dev)
        out = [empty(torch.long), None, None, None, empty(dtype), empty(torch.long), None]
    else:
        out = [torch.full((n,), value, dtype=dt, device=dev)
               for dt,value in [(torch.long,0),(torch.long,-1),(torch.long,-1),(dtype,0),
                                (dtype,0),(torch.long,-1),(torch.bool,False)]]
    if n:
        maximum = torch.maximum(scene.height.max(), scene.canopy_top.max())
        args = [x.contiguous() if x is not None else None for x in [origins,directions,*fields,maximum,*out,*meta]]
        ptrs = (ct.c_void_p * len(args))(*(x.data_ptr() if x is not None else None for x in args))
        lib = _library(os.environ['RAYMRT_LIB'], gpu)
        stream = torch.cuda.current_stream(dev).cuda_stream if gpu else None
        with torch.cuda.device(dev if gpu else -1):
            if targets:
                lib.march_targets.argtypes = lib.march.argtypes + [ct.c_int, ct.c_int64]
                status = lib.march_targets(ptrs,n,*shape,scene.res,stream,origins.element_size(),
                                           len(directions) if grid else 0,scene.tree_start)
            elif grid:
                lib.march_grid.argtypes = lib.march.argtypes + [ct.c_int]
                status = lib.march_grid(ptrs,n,*shape,scene.res,stream,origins.element_size(),len(directions))
            else:
                status = lib.march(ptrs,n,*shape,scene.res,stream,origins.element_size())
        if status:
            raise RuntimeError(f"CUDA ray launch error {status}")
    if targets:
        return (out[0],out[5],torch.exp(-out[4])) if crowns else out[0]
    return tuple(out if crowns else out[:4])


def cuda_columns(lower, diag, upper, rhs):
    rows, n = diag.shape
    out = torch.empty_like(diag, memory_format=torch.contiguous_format)
    args = [a.contiguous() for a in (lower,diag,upper,rhs,out)]
    if (not diag.is_cuda or diag.dtype not in (torch.float32,torch.float64)
            or diag.numel() >= 2**31 or any(a.dtype != diag.dtype or a.device != diag.device
                                           or a.shape != diag.shape for a in args)):
        raise ValueError("Invalid CUDA column arguments")
    lib = _library(os.environ['RAYMRT_LIB'], True)
    lib.solve_columns.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_void_p, ct.c_int]
    ptrs = (ct.c_void_p * len(args))(*(a.data_ptr() for a in args))
    with torch.cuda.device(diag.device):
        err = lib.solve_columns(ptrs,rows,n,torch.cuda.current_stream().cuda_stream,diag.element_size())
    if err:
        raise RuntimeError(f"CUDA Thomas launch error {err}")
    return out


def cuda_light(w, values, sky, reduce=False):
    if not hasattr(w, "_pass_table"):
        w._pass_table = torch.arange(256, device=values.device, dtype=values.dtype) / 255.0
    out = values.new_empty((w.n_points,7) if reduce else w.table.shape)
    args = [w.table, w.crown, w.through, w._pass_table, values, sky.contiguous(), w.weights, out]
    if (not values.is_cuda or values.dtype not in (torch.float32,torch.float64)
            or w.table.dtype not in (torch.int16, torch.int32) or sky.dtype != values.dtype
            or w.weights.shape != (w.table.shape[1],7) or w.weights.dtype != values.dtype
            or sky.numel() != w.table.shape[1] or values.numel() != w.scene.n_elements + 2
            or any(a is not None and (not a.is_contiguous() or a.device != values.device) for a in args)
            or (w.through is not None and (w.crown.dtype != w.table.dtype or w.through.dtype != torch.uint8
                or w.crown.shape != w.table.shape or w.through.shape != w.table.shape))):
        raise ValueError("Invalid CUDA light arguments")
    lib = _library(os.environ['RAYMRT_LIB'], True)
    small = w.table.dtype == torch.int16
    with torch.cuda.device(values.device):
        stream = torch.cuda.current_stream().cuda_stream
        if reduce:
            if values.dtype != torch.float64 or w.table.shape != (w.n_points,512):
                raise ValueError("Unsupported fused sensor shape or dtype")
            fn = lib.ray_sensors
            fn.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_void_p]
            ptrs = (ct.c_void_p * len(args))(*(a.data_ptr() if a is not None else None for a in args))
            err = fn(ptrs, w.n_points, small, stream)
        else:
            fn = lib.ray_light16 if small else lib.ray_light
            fn.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_void_p, ct.c_int]
            args.pop(6)
            ptrs = (ct.c_void_p * len(args))(*(a.data_ptr() if a is not None else None for a in args))
            err = fn(ptrs, out.numel(), out.shape[1], stream, values.element_size())
    if err:
        raise RuntimeError(f"CUDA directional light error {err}")
    return out


def surface128(ids, extended):
    out = extended.new_empty(ids.shape[0])
    lib = _library(os.environ["RAYMRT_LIB"], True)
    # A sliced table can be contiguous without being aligned for int4.
    fn = lib.ray_surface4 if "wide_surface" in OPT and ids.data_ptr() % 16 == 0 else lib.ray_surface
    fn.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p, ct.c_int]
    ptrs = (ct.c_void_p * 3)(ids.data_ptr(), extended.data_ptr(), out.data_ptr())
    with torch.cuda.device(extended.device):
        err = fn(ptrs, len(out), torch.cuda.current_stream().cuda_stream, out.element_size())
    if err:
        raise RuntimeError(f"CUDA surface gather error {err}")
    return out


def gpu_body(k, lw, lit, forcing, ak, al, *, defer=False):
    """Six-sensor body, including NumPy's double direct beam and native longwave."""
    import numpy as np
    from .body import SENSOR_NORMALS, sun_vector, SBC, F_UP, F_SIDE
    n = lit.numel()
    if (not k.is_cuda or not 0 < n < 2**28 or k.dtype not in (torch.float32, torch.float64)
            or k.shape != (n,7) or lw.shape != k.shape or lit.shape != (n,)
            or any(x.dtype != k.dtype or x.device != k.device or not x.is_contiguous() for x in (k,lw,lit))):
        raise ValueError("Invalid GPU body inputs")
    normal = forcing["direct_normal"]
    alt = forcing["altitude"]
    sun = sun_vector(alt, forcing["azimuth"])
    cosines = np.clip(SENSOR_NORMALS @ sun, 0.0, None)
    if not (alt > 0 and normal > 0):
        normal = 0.
    scalars = (ct.c_double * 12)(normal, *cosines, ak, al, SBC, F_UP, F_SIDE)
    buf = k.new_empty(n * (8 + 6*k.element_size()), dtype=torch.uint8)
    ptrs = (ct.c_void_p * 4)(k.data_ptr(), lw.data_ptr(), lit.data_ptr(), buf.data_ptr())
    fn = _library(os.environ['RAYMRT_LIB'], True).ray_body
    fn.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.POINTER(ct.c_double), ct.c_void_p, ct.c_int]
    with torch.cuda.device(k.device):
        err = fn(ptrs, n, scalars, torch.cuda.current_stream().cuda_stream, k.element_size())
    if err:
        raise RuntimeError(f"CUDA body error {err}")
    dtype = np.float32 if k.element_size()==4 else np.float64
    def unpack(host):
        tm = host[:8*n].view(np.float64)
        maps = host[8*n:].view(dtype).reshape(n,6)
        return maps, tm
    if not defer:
        return unpack(buf.cpu().numpy())
    # Each result owns its storage, so consumers can safely keep slices.
    host = torch.empty(buf.shape,dtype=buf.dtype,pin_memory=True)
    host.copy_(buf,non_blocking=True)
    event = torch.cuda.current_stream(k.device).record_event()
    def read():
        event.synchronize()
        return unpack(host.numpy())
    return read


def cuda_pair(w, sw, lw, sky_s, sky_l, reduce):
    """One target lookup per ray, shared by the two radiance fields."""
    if not hasattr(w, "_pass_table"):
        w._pass_table = torch.arange(256, device=sw.device, dtype=sw.dtype) / 255.0
    mask = w._crown_map
    shape = (w.n_points, 7 if reduce else 512)
    k, l = sw.new_empty(shape), sw.new_empty(shape)
    floats = [w._pass_table, sw, lw, sky_s.contiguous(), sky_l.contiguous(), w.weights, k, l]
    args = [w._table, w.crown, w.through, mask, *floats]
    packed = w._high is not None
    if packed:
        if (w._high.dtype != torch.uint8 or w._high.shape != w._table.shape
                or w._table.dtype != torch.int16 or w.scene.n_elements > (1 << 24) - 2):
            raise ValueError("Invalid packed target planes")
        args.append(w._high)
    if (not sw.is_cuda or sw.dtype not in (torch.float32,torch.float64)
            or w._table.shape != (w.n_points,512) or w._table.dtype not in (torch.int16,torch.int32)
            or sky_s.shape != (512,) or sky_l.shape != (512,) or w.weights.shape != (512,7)
            or sw.shape != (w.scene.n_elements+2,) or lw.shape != sw.shape
            or any(a.dtype != sw.dtype for a in floats)
            or any(a is not None and (a.device != sw.device or not a.is_contiguous()) for a in args)
            or (mask is not None and (mask.dtype != torch.int32 or mask.shape != (w._table.numel()//32,2)))
            or (w.through is not None and (w.through.dtype != torch.uint8 or w.crown.dtype != (torch.int32 if packed else w._table.dtype)
                or w.crown.shape != w.through.shape or (mask is None and w.crown.shape != w._table.shape)))):
        raise ValueError("Invalid paired radiation inputs")
    lib = _library(os.environ["RAYMRT_LIB"], True)
    fn = lib.ray_pair24 if packed else lib.ray_pair
    fn.argtypes = [ct.POINTER(ct.c_void_p),ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]
    ptrs = (ct.c_void_p * len(args))(*(v.data_ptr() if v is not None else None for v in args))
    with torch.cuda.device(sw.device):
        err = fn(ptrs,w.n_points,torch.cuda.current_stream().cuda_stream,sw.element_size(),
                 w._table.dtype == torch.int16,reduce)
    if err:
        raise RuntimeError(f"CUDA pair launch error {err}")
    return (k,l) if reduce else (k @ w.weights,l @ w.weights)


def edge_columns(lower,diag,upper,rhs,d0,r0,*,guess_only=False):
    rows,n = diag.shape
    out = diag.new_empty(rows if guess_only else diag.shape)
    args = [x.contiguous() for x in (lower,diag,upper,rhs,d0,r0,out)]
    if (not diag.is_cuda or diag.dtype not in (torch.float32,torch.float64)
            or n not in (13,15) or diag.numel() >= 2**31 or rows == 0
            or any(a.dtype != diag.dtype or a.device != diag.device for a in args)
            or any(a.shape != diag.shape for a in args[:4])
            or d0.shape != (rows,) or r0.shape != (rows,)):
        raise ValueError("Invalid boundary inputs")
    lib = _library(os.environ["RAYMRT_LIB"], True)
    fn = lib.solve_guess if guess_only else lib.solve_edge
    fn.argtypes = [ct.POINTER(ct.c_void_p),ct.c_int,ct.c_int,ct.c_void_p,ct.c_int]
    ptrs = (ct.c_void_p*len(args))(*(a.data_ptr() for a in args))
    with torch.cuda.device(diag.device):
        status = fn(ptrs,rows,n,torch.cuda.current_stream().cuda_stream,diag.element_size())
    if status:
        raise RuntimeError(f"CUDA edge solve failed {status}")
    return out


def crown_changes(extended,tree,behind,share):
    delta = torch.empty_like(share)
    args = [extended,tree,behind,share,delta]
    if (not extended.is_cuda or extended.dtype not in (torch.float32,torch.float64)
            or any(x.device!=extended.device or not x.is_contiguous() or x.ndim!=1 for x in args)
            or tree.dtype!=torch.int32 or behind.dtype!=torch.int32 or share.dtype!=extended.dtype
            or tree.shape!=share.shape or behind.shape!=share.shape or not 0<share.numel()<2**31-256):
        raise ValueError("Invalid crown terms")
    fn = _library(os.environ['RAYMRT_LIB'],True).ray_changes
    fn.argtypes = [ct.POINTER(ct.c_void_p),ct.c_int,ct.c_void_p,ct.c_int]
    ptrs = (ct.c_void_p*len(args))(*(a.data_ptr() for a in args))
    with torch.cuda.device(extended.device):
        status = fn(ptrs,share.numel(),torch.cuda.current_stream().cuda_stream,extended.element_size())
    if status:
        raise RuntimeError(f"CUDA crown lookup failed {status}")
    return delta


def compact_crowns(crown, through):
    n = crown.numel()
    if (not crown.is_cuda or crown.dtype not in (torch.int16, torch.int32)
            or through.device != crown.device or through.dtype != torch.uint8
            or not (0 < n < 2**31) or n%32 or through.shape != crown.shape
            or not crown.is_contiguous() or not through.is_contiguous()):
        raise ValueError("Invalid canopy arrays")
    mask = crown.new_empty((n//32,2),dtype=torch.int32)
    counts = crown.new_zeros(n//32+1,dtype=torch.int32)
    fn = _library(os.environ["RAYMRT_LIB"], True).ray_compact
    fn.argtypes = [ct.POINTER(ct.c_void_p),ct.c_int,ct.c_void_p,ct.c_int,ct.c_int]
    def launch(prefix, ids=None, passing=None):
        arrays = (crown,through,mask,prefix,ids,passing)
        ptrs = (ct.c_void_p*6)(*(a.data_ptr() if a is not None else None for a in arrays))
        with torch.cuda.device(crown.device):
            rc = fn(ptrs,n,torch.cuda.current_stream().cuda_stream,crown.element_size()==2,ids is not None)
        if rc:
            raise RuntimeError(f"CUDA canopy compression failed {rc}")
    launch(counts)
    offsets = counts.cumsum(0,dtype=torch.int32)
    size = int(offsets[-1])
    if size*(crown.element_size()+1) + mask.numel()*4 >= n*(crown.element_size()+1):
        return None, crown, through
    ids, passing = crown.new_empty(size),through.new_empty(size)
    launch(offsets,ids,passing)
    return mask,ids,passing

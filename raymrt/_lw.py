"""Optional native exchange paths. Build plans once, before graph capture."""
import ctypes as ct
import os

import torch

from ._native import _library
from ._perf import OPT


def _launch(op, n, arrays, real):
    device = real.device
    if (not real.is_cuda or not 0 < n < 2**31-128 or
            any(x.device != device or not x.is_contiguous() for x in arrays)):
        raise ValueError("Invalid native exchange buffers")
    fn = _library(os.environ['RAYMRT_LIB'], True).ray_lw
    fn.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p, ct.c_int]
    ptrs = (ct.c_void_p*len(arrays))(*(a.data_ptr() for a in arrays))
    with torch.cuda.device(device):
        status = fn(op, ptrs, n, torch.cuda.current_stream().cuda_stream, real.element_size())
    if status:
        raise RuntimeError(f"CUDA exchange operation {op} failed: {status}")


def compress(table):
    n = len(table)
    if (not table.is_cuda or table.dtype != torch.int32 or table.shape != (n,128)
            or not table.is_contiguous() or table.data_ptr() % 16 or not 0 < table.numel() < 2**31):
        return None
    masks = table.new_empty((n,2))
    counts = table.new_zeros(n+1)
    _launch(0,n,(table,masks,counts),table)
    offsets = counts.cumsum(0,dtype=torch.int32)
    size = int(offsets[-1])
    # The original visibility may be shared with other consumers. Limit the
    # additional lookup cache and reject unfavorable compression ratios.
    free, _ = torch.cuda.mem_get_info(table.device)
    budget = min(3 << 30, free // 4)
    if size+3*n >= table.numel() or 4*(size+3*n+1) > budget:
        return None
    data = table.new_empty(max(4,size))
    _launch(1,n,(table,masks,offsets,data),table)
    return masks,offsets,data


def packed_mean(plan, extended):
    out = extended.new_empty(len(plan[0]))
    _launch(6 if "lw_lanes" in OPT else 2,len(out),(*plan,extended,out),extended)
    return out


def crown_plan(rows):
    # nonzero(through < 255) already orders by row and direction.
    unique, counts = torch.unique_consecutive(rows,return_counts=True)
    bounds = torch.cat((counts.new_zeros(1),counts)).cumsum(0,dtype=torch.int32)
    return unique.int(),bounds


def correct(plan, ids, share, extended, out):
    _launch(7 if "lw_lanes" in OPT else 3,len(plan[0]),(*plan,*ids,share,extended,out),extended)
    return out


def prepare(owner):
    owner._packed_lw = owner._ordered_lw = None
    if not owner._surface or torch.cuda.is_current_stream_capturing():
        return
    if "lw_codes" in OPT:
        owner._packed_lw = compress(owner.table)
    if ("lw_rows" in OPT and owner._delta_ids is not None
            and torch.are_deterministic_algorithms_enabled()
            and torch.version.git_version == '70d99e998b4955e0049d13a98d77ae1b14db1f45'):
        owner._ordered_lw = crown_plan(owner._crown_row)


def can_update(arrays):
    a = arrays[0]
    return (a.is_cuda and a.ndim == 1 and a.dtype in (torch.float32,torch.float64)
            and 0 < len(a) < 2**31-128 and all(
                x.shape == a.shape and x.dtype == a.dtype and x.device == a.device
                and x.is_contiguous() and not x.requires_grad for x in arrays))


def update(arrays):
    a = arrays[0]
    incident, light = torch.empty_like(a), torch.empty_like(a)
    maxima = a.new_empty((len(a)+31)//32)
    _launch(4,len(a),(*arrays,incident,light,maxima),a)
    return incident,light,maxima.max()


def recurrent(owner, args, tolerance, limit):
    """Replay one exact bounce. All writes are to private, fixed graph storage."""
    sky, incident, light, scale, emit, prefix = args
    with torch.cuda.device(sky.device):
        stream = torch.cuda.current_stream()
        key = (stream.cuda_stream, torch.are_deterministic_algorithms_enabled(),
               sky.device, sky.dtype, sky.shape)
        cache = getattr(owner, '_lw_replay', None)
        if cache is None or cache[0] != key:
            inputs = [a.clone() for a in (sky,incident,scale,emit)]
            extended = torch.cat((prefix,light))
            old = inputs[1]
            maxima = sky.new_empty((len(sky)+31)//32)

            def bounce():
                incoming = owner._gather_extended(extended)
                # Gather and crown correction have completed before this kernel.
                # Each lane reads only its own previous incident value.
                _launch(5,len(sky),(inputs[0],incoming,old,inputs[2],inputs[3],
                                   old,extended[2:],maxima),sky)
                return maxima.max()

            side = torch.cuda.Stream()
            side.wait_stream(stream)
            with torch.cuda.stream(side):
                bounce()
            stream.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=side):
                residual = bounce()
            owner._lw_replay = key,inputs,extended,maxima,graph,residual
        else:
            _,inputs,extended,maxima,graph,residual = cache
        # Refresh even on capture: warmup mutated both evolving fields.
        for dst,src in zip(inputs,(sky,incident,scale,emit)):
            dst.copy_(src)
        extended[:2].copy_(prefix)
        extended[2:].copy_(light)
        for step in range(1,limit+1):
            graph.replay()
            if residual.item() < tolerance:
                break
        return inputs[1].clone(),extended[2:].clone(),step

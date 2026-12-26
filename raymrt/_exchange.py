"""Batch residual reads. Keep the exact first converged incident and radiosity."""
import torch
from ._perf import OPT


def solve(owner, source, incident, radiosity, factor, offset, exterior, tolerance, limit, solar):
    # All graph inputs have fixed locations, including the exterior scalar.
    edge = source.new_tensor([float(exterior), 0.0])
    args = (source, incident, radiosity, factor, offset, edge)

    fused = not solar and "lw_update" in OPT and source.is_cuda and getattr(owner, "_surface", False)
    if fused:
        from ._lw import can_update, update

    def group(inputs, count):
        first, old, light, scale, extra, prefix = inputs
        states, changes = [], []
        for _ in range(count):
            incoming = owner._gather_extended(torch.cat((prefix, light)))
            fields = first, incoming, old, scale, extra
            if fused and can_update(fields):
                new, light, delta = update(fields)
                changes.append(delta)
            else:
                new = first + incoming
                changes.append((new - old).abs().max())
                light = scale * new + extra if solar else extra + scale * new
            old = new
            states.append((old, light))
        return states, torch.stack(changes)

    # One reusable longwave graph avoids both speculative bounces and a
    # second non-graph workspace for the last residual check on large grids.
    width = 1 if not solar and "lw_tail" in OPT else 4
    graph_mode = "exchange_graph" in OPT and source.is_cuda and not torch.cuda.is_current_stream_capturing()
    if (fused and width == 1 and graph_mode and limit > 0 and "lw_replay" in OPT
            and source.numel() == owner.table.shape[0] and can_update(args[:-1])):
        from ._lw import recurrent
        return recurrent(owner,args,tolerance,limit)
    start = 0
    while start < limit:
        count = min(width, limit-start)
        replay = graph_mode and count == width
        if replay:
            with torch.cuda.device(source.device):
                stream = torch.cuda.current_stream()
                key = (solar, width, stream.cuda_stream, torch.are_deterministic_algorithms_enabled(), tuple((a.shape,a.dtype) for a in args))
                if not hasattr(owner, "_exchange_cache"):
                    owner._exchange_cache = {}
                if key not in owner._exchange_cache:
                    inputs = [x.contiguous().clone() for x in args]
                    side = torch.cuda.Stream()
                    side.wait_stream(stream)
                    with torch.cuda.stream(side):
                        group(inputs, count)
                    stream.wait_stream(side)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=side):
                        states, changes = group(inputs, count)
                    owner._exchange_cache[key] = inputs, graph, states, changes
                else:
                    inputs, graph, states, changes = owner._exchange_cache[key]
                    # Only incident and radiosity evolve within one solve.
                    # The next solve always refreshes every input, even when
                    # optics or forcing were changed in-place by the caller.
                    changing = slice(1, 3) if start and "exchange_inputs" in OPT else slice(None)
                    for x, y in zip(inputs[changing], args[changing]):
                        x.copy_(y)
                graph.replay()
        else:
            states, changes = group(args, count)
        for j, delta in enumerate(changes.tolist(), 1):
            if delta < tolerance or start+j == limit:
                a, b = states[j-1]
                return (a.clone(), b.clone(), start+j) if replay else (a, b, start+j)
        start += count
        args = (source, *states[-1], factor, offset, edge)
    return incident, radiosity, 0

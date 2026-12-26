"""Replay the unmodified dry conduction loop with new inputs for each hour."""
import copy
import torch
from ._perf import OPT


def advance(owner, arrays, steps):
    device = arrays[0].device
    layers = ("layer_sweep" in OPT and "cuda_columns" in OPT and owner.n_cells in (12,14)
              and 0 < arrays[1].numel() < 2**31 and arrays[1].dtype in (torch.float32,torch.float64))
    if layers:
        # The two off-diagonals are -g. Pack once on capture and refresh
        # coefficients if either the tensor identity or its version changes.
        arrays = (*arrays[:4], *arrays[6:])
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream()
        key = (layers,stream.cuda_stream, steps, owner.newton_iterations,
               tuple((x.shape, x.dtype, x.device) for x in arrays))
        cache = getattr(owner, "_dry_graph", None)
        if cache is None or cache[0] != key:
            # Keep a private set of inputs. The captured loop rebinds solver.temperature.
            inputs = [(x.T if layers and i in (1,2,3,4) else x).clone(memory_format=torch.contiguous_format)
                      for i,x in enumerate(arrays)]
            solver = copy.copy(owner)
            solver._dry_graph = None
            solver.h_in = inputs[0]
            def run():
                if layers:
                    from ._layers import advance as layered
                    return layered(inputs, steps, owner.newton_iterations)
                solver.temperature = inputs[1]
                solver._substeps(steps, *inputs[2:], False, False, None, None)
                return solver.temperature, solver.conducted_in, solver.inner_flux, solver.latent

            side = torch.cuda.Stream()
            side.wait_stream(stream)
            with torch.cuda.stream(side):
                run()
            stream.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                outputs = run()
            tracked = {}
            owner._dry_graph = (key, inputs, graph, outputs, tracked)
        else:
            _, inputs, graph, outputs, tracked = cache
            for i,(dst,src) in enumerate(zip(inputs, arrays)):
                if i in tracked and tracked[i][0] is src and tracked[i][1] == src._version:
                    continue
                dst.copy_(src.T if layers and i in (1,2,3,4) else src)
        if layers:
            # Only internally computed, cached coefficient arrays are immutable.
            tracked.clear()
            if "coeff" in OPT and not torch.is_inference_mode_enabled():
                for i in (2,3):
                    if not arrays[i].is_inference():
                        tracked[i] = arrays[i],arrays[i]._version
        graph.replay()
        # Returned values may be retained by callers after the next replay.
        owner.temperature, owner.conducted_in, owner.inner_flux, owner.latent = (x.clone(memory_format=torch.contiguous_format) for x in outputs)
        return owner.temperature[:, 0]

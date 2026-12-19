import torch
from torch.nn import functional as F


@torch.compiler.allow_in_graph
def swiglu(x):
    gate, up = x.chunk(2, -1)
    return F.silu(gate) * up


def _lower_swiglu(x):
    if x.is_cuda:
        from .swiglu import fused_swiglu

        return fused_swiglu(x.contiguous())
    return swiglu(x)


def native_fusions(graph, example_inputs):
    """Dynamo backend for precision-sensitive training.

    Lower the packed FFN to a paired Triton forward/VJP. Leave the other
    captured nodes in native CUDA dispatch, including fused RMS and cuDNN.
    AOT decomposition and Inductor reassociation each perturb BF16 training.
    """
    for node in graph.graph.nodes:
        if node.op == "call_function" and node.target is swiglu:
            node.target = _lower_swiglu
    graph.graph.lint()
    graph.recompile()
    return graph.forward

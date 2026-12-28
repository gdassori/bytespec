"""Optional tensor bridge for selected MoE routes, not a DRAM profiler."""
from typing import Mapping


def capture_selected_routes(selected: Mapping[int, object]) -> dict[int, tuple[tuple[int, ...], ...]]:
    """Snapshot actual selected expert IDs at the end of one evaluation window.

    Each tensor is [evaluated positions, selected experts], including rejected
    positions. The caller must retain the tensors until capture and supply the
    actual dispatch IDs, not router logits or recomputed top-k predictions.
    No routing decisions are changed. PyTorch is an optional dependency.
    There is at most one explicit device-to-host conversion per layer; capture
    is synchronous and may perturb timings. Do not use timed capture as an
    uninstrumented performance measurement.
    """
    import torch

    items = tuple(selected.items())
    if not items:
        raise ValueError("At least one routed layer is required")
    integer_types = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    positions = None
    # Validate tensor metadata before any host conversion.
    for layer, ids in items:
        if type(layer) is not int or layer < 0:
            raise ValueError("Invalid layer ID")
        if (not isinstance(ids, torch.Tensor) or ids.layout != torch.strided
                or ids.device.type == "meta" or ids.dtype not in integer_types
                or ids.ndim != 2 or not ids.shape[0] or not ids.shape[1]):
            raise ValueError("Expected a nonempty two-dimensional integer tensor")
        if positions is not None and ids.shape[0] != positions:
            raise ValueError("Layers must cover the same evaluated positions")
        positions = ids.shape[0]
    result = {}
    for layer, ids in items:
        rows = tuple(tuple(row) for row in ids.detach().cpu().tolist())
        if any(any(expert < 0 for expert in row) or len(set(row)) != len(row)
               for row in rows):
            raise ValueError("Negative or duplicate selected expert ID")
        result[layer] = rows
    return result

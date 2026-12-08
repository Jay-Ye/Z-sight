"""Manual CUDA-graph replay for the eager, static-shape parts of z_sight serving.

The per-step denoiser is already ``torch.compile``d under CUDA graphs, but the
prefix pass (ViT/MEM tower + 24-layer prefill) stays eager because its fla Triton
DeltaNet kernels are opaque to Dynamo. They are NOT opaque to stream capture: a
``torch.cuda.CUDAGraph`` records exactly the kernels eager mode launches and replays
them without the ~1000 Python-side launches, so the result is bit-identical to eager
while the CPU cost disappears.

Contract for a captured function: every tensor it reads must come from the
``inputs`` list (copied into static buffers before each replay) or from module
parameters/buffers; no host<->device synchronization inside (``.item()``,
``bool(tensor)``, ``.tolist()``, pageable H2D copies); static shapes. Outputs live
in the graph's private pool and are valid until the next replay of the same graph.

Capture failures (a sync that slipped in, an unsupported kernel) are caught once per
signature: the runner logs a warning, remembers the signature as un-capturable and
runs it eagerly from then on, so serving keeps working.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Hashable

import torch

logger = logging.getLogger(__name__)

_NestedTensors = Any  # tensors nested in tuples / lists / dicts / dataclasses


def _map_tensors(x: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Apply ``fn`` to every tensor in a nested (tuple/list/dict) structure."""
    if isinstance(x, torch.Tensor):
        return fn(x)
    if isinstance(x, tuple):
        return tuple(_map_tensors(v, fn) for v in x)
    if isinstance(x, list):
        return [_map_tensors(v, fn) for v in x]
    if isinstance(x, dict):
        return {k: _map_tensors(v, fn) for k, v in x.items()}
    return x


def _flat_tensors(x: Any, out: list) -> list:
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif isinstance(x, (tuple, list)):
        for v in x:
            _flat_tensors(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            _flat_tensors(v, out)
    return out


def tensor_signature(x: Any) -> tuple:
    """Shapes/dtypes/devices of every tensor in ``x`` (dict keys in sorted order)."""
    if isinstance(x, torch.Tensor):
        return ("T", tuple(x.shape), str(x.dtype), str(x.device))
    if isinstance(x, (tuple, list)):
        return ("L", tuple(tensor_signature(v) for v in x))
    if isinstance(x, dict):
        return ("D", tuple((k, tensor_signature(x[k])) for k in sorted(x)))
    return ("V", repr(x))


class _Entry:
    __slots__ = ("graph", "static_inputs", "outputs", "flat_static", "failed")

    def __init__(self) -> None:
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_inputs: Any = None
        self.outputs: Any = None
        self.flat_static: list[torch.Tensor] = []
        self.failed = False


class CudaGraphRunner:
    """Capture-once / replay-many for ``fn(*inputs)`` keyed by an input signature.

    ``fn`` receives the static input buffers (same nested structure as ``inputs``)
    and returns any nested structure of tensors. Non-tensor leaves in ``inputs`` are
    passed through by value at capture time and must be part of the signature.
    """

    def __init__(self, name: str, *, warmup_iters: int = 2) -> None:
        self.name = name
        self.warmup_iters = warmup_iters
        self._entries: dict[Hashable, _Entry] = {}

    def __call__(self, key: Hashable, fn: Callable[..., Any], inputs: tuple) -> Any:
        entry = self._entries.get(key)
        if entry is None:
            entry = self._entries[key] = _Entry()
            try:
                self._capture(entry, fn, inputs)
            except Exception as exc:  # noqa: BLE001 - any capture problem -> eager fallback
                entry.failed = True
                entry.graph = None
                logger.warning(
                    "%s: CUDA-graph capture failed (%s: %s); running this signature eagerly",
                    self.name, type(exc).__name__, exc,
                )
        if entry.failed:
            return fn(*inputs)
        # Refresh the static buffers from this call's tensors (device-to-device or
        # pinned-host copies; nothing here synchronizes).
        flat_in = _flat_tensors(inputs, [])
        for dst, src in zip(entry.flat_static, flat_in, strict=True):
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src, non_blocking=True)
        entry.graph.replay()
        return entry.outputs

    def _capture(self, entry: _Entry, fn: Callable[..., Any], inputs: tuple) -> None:
        dev = next(iter(_flat_tensors(inputs, [])), None)
        if dev is None or dev.device.type != "cuda":
            raise RuntimeError("no CUDA tensor among the inputs")
        # Static buffers own the graph's input addresses. Clone so the caller's tensors
        # (possibly views / pinned host copies) are never captured directly.
        static = _map_tensors(inputs, lambda t: t.detach().clone().to(dev.device).contiguous())
        entry.static_inputs = static
        entry.flat_static = _flat_tensors(static, [])
        # Warm up on a side stream (Triton autotune, cuBLAS handles, lazy inits, the
        # compiled MEM blocks' first compile) exactly as the PyTorch docs prescribe.
        side = torch.cuda.Stream(device=dev.device)
        side.wait_stream(torch.cuda.current_stream(dev.device))
        with torch.cuda.stream(side):
            for _ in range(self.warmup_iters):
                fn(*static)
        torch.cuda.current_stream(dev.device).wait_stream(side)
        torch.cuda.synchronize(dev.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            entry.outputs = fn(*static)
        entry.graph = graph
        logger.info(
            "%s: captured CUDA graph (%d input tensors, %d output tensors)",
            self.name, len(entry.flat_static), len(_flat_tensors(entry.outputs, [])),
        )

    def reset(self) -> None:
        self._entries.clear()

"""Explicit accelerator policy for high-throughput candidate screening.

The publication code is single-GPU first.  Multi-GPU execution uses model
replication and candidate-dimension sharding, so it does not require DDP or
cross-device activation transfers.  This module intentionally avoids importing
PyTorch at package import time.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

Precision = Literal["float32", "float16", "bfloat16"]


@dataclass(frozen=True)
class AcceleratorConfig:
    """Runtime device and numerical policy shared by trainers and adapters."""

    primary_device: str = "cuda:0"
    inference_devices: tuple[str, ...] = ("cuda:0",)
    precision: Precision = "bfloat16"
    allow_tf32: bool = True
    compile_model: bool = False
    candidate_chunk_size: int = 256
    non_blocking_transfers: bool = True
    pin_memory: bool = True

    def __post_init__(self) -> None:
        devices = tuple(str(device).strip() for device in self.inference_devices)
        if not self.primary_device.strip():
            raise ValueError("primary_device must be non-empty")
        if not devices or any(not device for device in devices):
            raise ValueError("inference_devices must contain non-empty device names")
        if len(devices) != len(set(devices)):
            raise ValueError("inference_devices must not contain duplicates")
        if self.primary_device not in devices:
            raise ValueError("primary_device must be present in inference_devices")
        if self.precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError("unsupported precision")
        if self.primary_device == "cpu" and self.precision == "float16":
            raise ValueError("float16 CPU execution is unsupported")
        if self.candidate_chunk_size <= 0:
            raise ValueError("candidate_chunk_size must be positive")
        object.__setattr__(self, "inference_devices", devices)

    @property
    def multi_gpu(self) -> bool:
        return len(self.inference_devices) > 1


@dataclass(frozen=True)
class CandidateShard:
    """One half-open candidate interval assigned to one inference device."""

    device: str
    start: int
    stop: int

    @property
    def count(self) -> int:
        return self.stop - self.start


def candidate_shards(candidate_count: int, devices: Sequence[str]) -> tuple[CandidateShard, ...]:
    """Split candidates evenly while preserving global candidate order."""

    if candidate_count < 0:
        raise ValueError("candidate_count must be non-negative")
    normalized = tuple(str(device).strip() for device in devices)
    if not normalized or any(not device for device in normalized):
        raise ValueError("devices must contain non-empty names")
    base, remainder = divmod(candidate_count, len(normalized))
    shards: list[CandidateShard] = []
    start = 0
    for index, device in enumerate(normalized):
        count = base + int(index < remainder)
        stop = start + count
        if count:
            shards.append(CandidateShard(device=device, start=start, stop=stop))
        start = stop
    return tuple(shards)


def configure_torch_accelerator(torch: Any, config: AcceleratorConfig) -> None:
    """Apply explicit matmul policy without selecting or allocating a GPU."""

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if config.allow_tf32 else "highest")
    backends = getattr(torch, "backends", None)
    cuda_backend = getattr(backends, "cuda", None)
    if cuda_backend is not None and hasattr(cuda_backend, "matmul"):
        cuda_backend.matmul.allow_tf32 = bool(config.allow_tf32)
    cudnn_backend = getattr(backends, "cudnn", None)
    if cudnn_backend is not None:
        cudnn_backend.allow_tf32 = bool(config.allow_tf32)


def autocast_context(torch: Any, device: str, precision: Precision) -> Any:
    """Return the correct autocast context for one configured device."""

    if precision == "float32":
        return nullcontext()
    device_type = str(device).split(":", 1)[0]
    dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
    return torch.autocast(device_type=device_type, dtype=dtype)


def maybe_compile(torch: Any, model: Any, enabled: bool) -> Any:
    """Compile one model when supported, otherwise fail with a clear message."""

    if not enabled:
        return model
    compiler = getattr(torch, "compile", None)
    if compiler is None:
        raise RuntimeError("compile_model=True requires torch.compile")
    return compiler(model, mode="reduce-overhead", fullgraph=False)


__all__ = [
    "AcceleratorConfig",
    "CandidateShard",
    "Precision",
    "autocast_context",
    "candidate_shards",
    "configure_torch_accelerator",
    "maybe_compile",
]

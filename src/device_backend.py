"""Backend-neutral runtime helpers for CUDA, Ascend NPU, and CPU.

The research code should use this module for device selection, model dtype,
attention implementation, synchronization, and memory diagnostics.  Keeping
these operations here lets the experiment code focus on the distillation
algorithms instead of a specific accelerator API.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Optional

import torch


def _load_torch_npu() -> None:
    """Load torch_npu when it is installed so it registers torch.npu."""

    if importlib.util.find_spec("torch_npu") is not None:
        __import__("torch_npu")


def _npu_is_available() -> bool:
    _load_torch_npu()
    return hasattr(torch, "npu") and bool(torch.npu.is_available())


def resolve_device(requested: Optional[str] = None) -> torch.device:
    """Resolve an explicit device, or prefer CUDA, then NPU, then CPU."""

    name = (requested or os.getenv("CRSP_DEVICE", "auto")).strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _npu_is_available():
            return torch.device("npu")
        return torch.device("cpu")

    if name == "npu" or name.startswith("npu:"):
        if not _npu_is_available():
            raise RuntimeError(f"CRSP_DEVICE={name} but torch_npu or an available NPU was not found")
        device = torch.device(name)
        if device.index is not None and device.index >= torch.npu.device_count():
            raise RuntimeError(f"CRSP_DEVICE={name} is outside the visible NPU device range")
        return device

    if name == "cuda" or name.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CRSP_DEVICE={name} but CUDA is not available")
        device = torch.device(name)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CRSP_DEVICE={name} is outside the visible CUDA device range")
        return device

    if name == "cpu" or name.startswith("cpu:"):
        return torch.device(name)

    raise ValueError(f"Unsupported CRSP_DEVICE={name!r}. Use auto, npu, cuda, or cpu")


def resolve_dtype(device: torch.device, requested: Optional[str] = None) -> torch.dtype:
    """Resolve the model dtype, defaulting to BF16 on accelerators and FP32 on CPU."""

    name = (requested or os.getenv("CRSP_DTYPE", "auto")).strip().lower()
    if name in {"auto", "default"}:
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported CRSP_DTYPE={name!r}. Use auto, bf16, fp16, or fp32")


def resolve_attention_implementation(
    device: torch.device, requested: Optional[str] = None
) -> str:
    """Select an attention implementation with an eager correctness fallback on NPU."""

    name = (requested or os.getenv("CRSP_ATTENTION_IMPL", "auto")).strip().lower()
    if name == "auto":
        return "eager" if device.type == "npu" else "sdpa"
    return name


def load_model_on_device(model_class, model_id: str, device: torch.device, *, local_files_only: bool = False):
    """Load a causal LM onto a single device with the selected runtime options."""

    options = {
        "dtype": resolve_dtype(device),
        "attn_implementation": resolve_attention_implementation(device),
        "local_files_only": local_files_only,
    }
    if device.type == "cuda":
        return model_class.from_pretrained(model_id, device_map=str(device), **options)
    model = model_class.from_pretrained(model_id, **options)
    return model.to(device)


def empty_cache(device: torch.device) -> None:
    """Release allocator-managed memory for the selected backend when supported."""

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "npu" and hasattr(torch, "npu"):
        torch.npu.empty_cache()


def synchronize(device: torch.device) -> None:
    """Synchronize asynchronous accelerator work."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize(device)


def reset_peak_memory_stats(device: torch.device) -> None:
    """Reset peak allocator statistics when the backend exposes them."""

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "npu" and hasattr(torch, "npu"):
        torch.npu.reset_peak_memory_stats(device)


def memory_allocated(device: torch.device) -> int:
    """Return currently allocated accelerator bytes, or zero on CPU."""

    if device.type == "cuda":
        return int(torch.cuda.memory_allocated(device))
    if device.type == "npu" and hasattr(torch, "npu"):
        return int(torch.npu.memory_allocated(device))
    return 0


def max_memory_allocated(device: torch.device) -> int:
    """Return peak allocated accelerator bytes, or zero on CPU."""

    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "npu" and hasattr(torch, "npu"):
        return int(torch.npu.max_memory_allocated(device))
    return 0


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def device_name(device: torch.device) -> str:
    """Return a human-readable device name."""

    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    if device.type == "npu" and hasattr(torch, "npu"):
        return str(torch.npu.get_device_name(_npu_device_index(device)))
    return "CPU"


def total_device_memory(device: torch.device) -> int:
    """Return accelerator capacity in bytes, or zero when unavailable."""
    if device.type == "cuda":
        return int(torch.cuda.get_device_properties(device).total_memory)
    if device.type == "npu" and hasattr(torch, "npu"):
        return int(torch.npu.get_device_properties(_npu_device_index(device)).total_memory)
    return 0


@dataclass(frozen=True)
class RuntimeInfo:
    """Resolved runtime settings recorded alongside experiment results."""

    backend: str
    device: str
    dtype: str
    attention_implementation: str
    device_name: str


def runtime_info(
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    attention_implementation: Optional[str] = None,
) -> RuntimeInfo:
    """Build a serializable runtime description for logs and result JSON."""

    resolved_device = device or resolve_device()
    resolved_dtype = dtype or resolve_dtype(resolved_device)
    resolved_attention = attention_implementation or resolve_attention_implementation(resolved_device)
    return RuntimeInfo(
        backend=resolved_device.type,
        device=str(resolved_device),
        dtype=str(resolved_dtype).replace("torch.", ""),
        attention_implementation=resolved_attention,
        device_name=device_name(resolved_device),
    )

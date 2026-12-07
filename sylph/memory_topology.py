"""Memory topology definitions for unified (GB10) and discrete (RTX PRO 6000) Blackwell GPUs."""

from __future__ import annotations

from enum import Enum

import torch


class MemoryTopology(str, Enum):
    """Supported memory residency modes."""

    UNIFIED = "unified"
    RESIDENT = "resident"
    DISCRETE = "discrete"
    CPU_ONLY = "cpu_only"


UNIFIED = MemoryTopology.UNIFIED
RESIDENT = MemoryTopology.RESIDENT
DISCRETE = MemoryTopology.DISCRETE
CPU_ONLY = MemoryTopology.CPU_ONLY

_VALID_STRINGS: dict[str, MemoryTopology] = {m.value: m for m in MemoryTopology}


def parse_topology(value: str | MemoryTopology) -> MemoryTopology:
    """Validate and normalize a topology string or enum."""
    if isinstance(value, MemoryTopology):
        return value
    if value in _VALID_STRINGS:
        return _VALID_STRINGS[value]
    raise ValueError(f"Unknown memory topology: {value!r}; expected one of {sorted(_VALID_STRINGS)}")


def detect_memory_topology() -> MemoryTopology:
    """Detect whether the current device is unified-memory (sm_121 GB10), discrete CUDA, or CPU."""
    if not torch.cuda.is_available():
        return CPU_ONLY
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "integrated", 0) or (props.major, props.minor) == (12, 1):
        return UNIFIED
    return DISCRETE

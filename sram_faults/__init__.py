"""sram_faults — Stuck-at fault model for quantized neural network SRAM buffers."""

from .config import FaultConfig
from .multibank import (
    get_fault_mask,
    configure_multibank,
    make_fixed_stuck_mask_core,
    make_multibank_faulty_mask,
    make_spad_repeated_mask,
)
from .apply import apply_stuck_at_faults, apply_faults_tiled

__all__ = [
    "FaultConfig",
    "get_fault_mask",
    "configure_multibank",
    "make_fixed_stuck_mask_core",
    "make_multibank_faulty_mask",
    "make_spad_repeated_mask",
    "apply_stuck_at_faults",
    "apply_faults_tiled",
]

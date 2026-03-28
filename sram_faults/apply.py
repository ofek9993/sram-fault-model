"""
Apply stuck-at faults to quantized integer tensors.

Two modes:
  - apply_stuck_at_faults: given pre-computed masks, apply AND/OR bitwise ops
  - apply_faults_tiled: memory-efficient tile-by-tile application (no full mask allocation)
"""

import torch

from .multibank import make_fixed_stuck_mask_core
from .constants import (
    PHYSICAL_BANKS_PER_ROW,
    PHYSICAL_BANKS_PER_COL,
    BANK_ROWS,
    BANK_COLS,
    BANK_SEED_OFFSET,
)


def apply_stuck_at_faults(q_int, stuck_at_0_mask, stuck_at_1_mask, sym=False, bits=4):
    """Apply stuck-at-0 and stuck-at-1 faults to quantized integer tensor.

    For symmetric quantization (signed integers like [-8, 7]):
        Convert to unsigned two's complement before bitwise ops, then back.

    For asymmetric quantization (unsigned integers like [0, 15]):
        Apply bitwise ops directly.

    Args:
        q_int: quantized integer tensor
        stuck_at_0_mask: AND mask (bit=0 forces output bit to 0)
        stuck_at_1_mask: OR mask  (bit=1 forces output bit to 1)
        sym: True if symmetric quantization (signed integers)
        bits: number of quantization bits

    Returns:
        Faulted integer tensor (same dtype/shape as input)
    """
    orig_dtype = q_int.dtype
    orig_shape = q_int.shape
    q = q_int.to(torch.int32).clone()

    if sym:
        q = torch.where(q < 0, (1 << bits) + q, q)

    s0 = stuck_at_0_mask.to(device=q.device, dtype=torch.int32)
    s1 = stuck_at_1_mask.to(device=q.device, dtype=torch.int32)

    if q.dim() > 2:
        q = q.reshape(-1, orig_shape[-1])

    q = (q & s0) | s1

    if sym:
        q = torch.where(q >= (1 << (bits - 1)), q - (1 << bits), q)

    return q.reshape(orig_shape).to(orig_dtype)


def apply_faults_tiled(q_int, ber, seed, sym=False, bits=4,
                       stuck_zeros_only=False,
                       banks_per_row=None, banks_per_col=None,
                       bank_rows=None, bank_cols=None,
                       bank_seed_offset=None):
    """Apply faults tile-by-tile without materializing the full mask.

    Generates only the physical bank patterns (~1MB for 4 banks),
    then applies them tile-by-tile in-place. Avoids allocating a
    full-size mask (which can be >5GB for large activations).

    Args:
        q_int: quantized integer tensor (any shape, last dim = features)
        ber: bit error rate
        seed: RNG seed for fault pattern
        sym: True if symmetric quantization
        bits: number of quantization bits
        stuck_zeros_only: only stuck-at-0 faults
        banks_per_row/col, bank_rows/cols, bank_seed_offset:
            override default bank geometry

    Returns:
        Faulted integer tensor (same shape/dtype as input)
    """
    if ber <= 0:
        return q_int

    bpr = banks_per_row or PHYSICAL_BANKS_PER_ROW
    bpc = banks_per_col or PHYSICAL_BANKS_PER_COL
    num_banks = bpr * bpc
    br = bank_rows or BANK_ROWS
    bc = bank_cols or BANK_COLS
    bso = bank_seed_offset or BANK_SEED_OFFSET

    orig_shape = q_int.shape
    orig_dtype = q_int.dtype

    q = q_int.reshape(-1, orig_shape[-1]).to(torch.int32).clone()
    R, C = q.shape

    maxq_int = (1 << bits) - 1

    if sym:
        q = torch.where(q < 0, (1 << bits) + q, q)

    # Pre-generate bank patterns
    bank_faults = {}
    for bank_id in range(num_banks):
        bank_seed = seed + bank_id * bso
        s0, s1 = make_fixed_stuck_mask_core(
            (br, bc), maxq_int, ber, bank_seed, q.device, stuck_zeros_only
        )
        bank_faults[bank_id] = (s0, s1)

    # Apply tile-by-tile
    num_tiles_row = (R + br - 1) // br
    num_tiles_col = (C + bc - 1) // bc

    for tr in range(num_tiles_row):
        for tc in range(num_tiles_col):
            bank_r = tr % bpr
            bank_c = tc % bpc
            bank_id = bank_r * bpc + bank_c
            s0, s1 = bank_faults[bank_id]

            r0 = tr * br
            r1 = min(r0 + br, R)
            c0 = tc * bc
            c1 = min(c0 + bc, C)

            ar = r1 - r0
            ac = c1 - c0

            q[r0:r1, c0:c1] = (q[r0:r1, c0:c1] & s0[:ar, :ac]) | s1[:ar, :ac]

    if sym:
        q = torch.where(q >= (1 << (bits - 1)), q - (1 << bits), q)

    return q.reshape(orig_shape).to(orig_dtype)

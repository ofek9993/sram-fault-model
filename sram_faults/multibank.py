"""
Multi-bank fault mask generation.

Simulates a systolic array with a fixed number of physical SRAM banks.
Large matrices reuse the same banks via time-multiplexing (wraparound tiling).
"""

import torch

from .constants import (
    PHYSICAL_BANKS_PER_ROW,
    PHYSICAL_BANKS_PER_COL,
    BANK_ROWS,
    BANK_COLS,
    BANK_SEED_OFFSET,
    FLICKER_FACTOR,
)

# Module-level defaults (used by the legacy global-config API)
_ENABLE_MULTIBANK = True
_BANKS_PER_ROW = PHYSICAL_BANKS_PER_ROW
_BANKS_PER_COL = PHYSICAL_BANKS_PER_COL
_BANK_ROWS = BANK_ROWS
_BANK_COLS = BANK_COLS
_BANK_SEED_OFFSET = BANK_SEED_OFFSET
_FLICKER_FACTOR = FLICKER_FACTOR


# ── Single-bank core ────────────────────────────────────────────
def make_fixed_stuck_mask_core(shape, maxq_int, ber, seed, device,
                               stuck_zeros_only=False, flicker_factor=None):
    """Generate stuck-at fault masks for a single SRAM bank.

    Returns:
        (stuck_at_0, stuck_at_1): int32 masks.
            stuck_at_0 is an AND mask (bit=0 forces output to 0).
            stuck_at_1 is an OR mask  (bit=1 forces output to 1).
    """
    if flicker_factor is None:
        flicker_factor = _FLICKER_FACTOR

    if ber <= 0.0:
        stuck_at_0 = torch.full(shape, maxq_int, dtype=torch.int32, device=device)
        stuck_at_1 = torch.zeros(shape, dtype=torch.int32, device=device)
        return stuck_at_0, stuck_at_1

    bits = int(maxq_int).bit_length()

    g_static = torch.Generator(device=device)
    g_static.manual_seed(int(seed) & 0xFFFFFFFF)

    stuck_at_0_mask = torch.zeros(shape, dtype=torch.int32, device=device)
    stuck_at_1_mask = torch.zeros(shape, dtype=torch.int32, device=device)

    noise_scale = ber * flicker_factor

    for b in range(bits):
        g_static.manual_seed((int(seed) + b * 1024) & 0xFFFFFFFF)
        base_vals = torch.rand(shape, generator=g_static, device=device)
        jitter = torch.randn(shape, device=device) * noise_scale
        rand_vals = base_vals + jitter

        if stuck_zeros_only:
            is_stuck_0 = (rand_vals < ber).to(torch.int32)
            is_stuck_1 = torch.zeros(shape, dtype=torch.int32, device=device)
        else:
            is_stuck_0 = (rand_vals < ber / 2).to(torch.int32)
            is_stuck_1 = ((rand_vals >= ber / 2) & (rand_vals < ber)).to(torch.int32)

        stuck_at_0_mask |= ((1 - is_stuck_0) << b)
        stuck_at_1_mask |= (is_stuck_1 << b)

    return stuck_at_0_mask, stuck_at_1_mask


# ── Multi-bank tiling ───────────────────────────────────────────
def make_multibank_faulty_mask(full_shape, maxq_int, ber, base_seed, device,
                               stuck_zeros_only=False, verbose=True,
                               banks_per_row=None, banks_per_col=None,
                               bank_rows=None, bank_cols=None,
                               bank_seed_offset=None, flicker_factor=None):
    """Create fault masks with a fixed number of physical banks.

    Large matrices reuse the same banks (time-multiplexing / wraparound).
    """
    bpr = banks_per_row or _BANKS_PER_ROW
    bpc = banks_per_col or _BANKS_PER_COL
    br = bank_rows or _BANK_ROWS
    bc = bank_cols or _BANK_COLS
    bso = bank_seed_offset or _BANK_SEED_OFFSET
    ff = flicker_factor if flicker_factor is not None else _FLICKER_FACTOR
    num_banks = bpr * bpc

    R, C = full_shape

    stuck_0_full = torch.zeros((R, C), dtype=torch.int32, device=device)
    stuck_1_full = torch.zeros((R, C), dtype=torch.int32, device=device)

    num_tiles_row = (R + br - 1) // br
    num_tiles_col = (C + bc - 1) // bc
    total_tiles = num_tiles_row * num_tiles_col

    # Pre-generate bank patterns
    bank_faults = {}
    for bank_id in range(num_banks):
        bank_seed = base_seed + bank_id * bso
        s0, s1 = make_fixed_stuck_mask_core(
            (br, bc), maxq_int, ber, bank_seed, device, stuck_zeros_only, ff
        )
        bank_faults[bank_id] = (s0, s1)

    if verbose:
        print(f"[Multi-Bank] Matrix: {R}x{C}, Tiles: {num_tiles_row}x{num_tiles_col} = {total_tiles}")
        print(f"[Multi-Bank] Physical banks: {bpr}x{bpc} = {num_banks}")
        print(f"[Multi-Bank] Bank size: {br}x{bc}")
        reuse = total_tiles / num_banks
        print(f"[Multi-Bank] Reuse factor: {reuse:.1f}x")

    for tile_r in range(num_tiles_row):
        for tile_c in range(num_tiles_col):
            bank_r = tile_r % bpr
            bank_c = tile_c % bpc
            bank_id = bank_r * bpc + bank_c

            s0, s1 = bank_faults[bank_id]

            r0 = tile_r * br
            r1 = min(r0 + br, R)
            c0 = tile_c * bc
            c1 = min(c0 + bc, C)

            ar = r1 - r0
            ac = c1 - c0

            stuck_0_full[r0:r1, c0:c1] = s0[:ar, :ac]
            stuck_1_full[r0:r1, c0:c1] = s1[:ar, :ac]

            if verbose and tile_r * num_tiles_col + tile_c < 8:
                print(f"  Tile ({tile_r},{tile_c}) @ [{r0}:{r1}, {c0}:{c1}] -> Bank {bank_id}")

    if verbose and total_tiles > 8:
        print(f"  ... ({total_tiles - 8} more tiles)")

    return stuck_0_full, stuck_1_full


# ── Single-tile repeat (legacy) ─────────────────────────────────
def make_spad_repeated_mask(full_shape, maxq_int, ber, seed, device,
                            tile_size=(256, 128), stuck_zeros_only=False,
                            flicker_factor=None):
    """Build one faulty tile and repeat it everywhere (legacy method)."""
    SPAD_TR, SPAD_TC = tile_size
    s0_tile, s1_tile = make_fixed_stuck_mask_core(
        (SPAD_TR, SPAD_TC), maxq_int, ber, seed, device,
        stuck_zeros_only, flicker_factor
    )

    R, C = int(full_shape[0]), int(full_shape[1])
    tr, tc = int(s0_tile.shape[0]), int(s1_tile.shape[1])
    rr = (R + tr - 1) // tr
    cc = (C + tc - 1) // tc

    return s0_tile.repeat(rr, cc)[:R, :C], s1_tile.repeat(rr, cc)[:R, :C]


# ── Global configuration (legacy API) ───────────────────────────
def configure_multibank(enable=True, banks_per_row=2, banks_per_col=2,
                        bank_rows=256, bank_cols=128, seed_offset=1000):
    """Configure module-level multibank parameters."""
    global _ENABLE_MULTIBANK, _BANKS_PER_ROW, _BANKS_PER_COL
    global _BANK_ROWS, _BANK_COLS, _BANK_SEED_OFFSET

    _ENABLE_MULTIBANK = enable
    _BANKS_PER_ROW = banks_per_row
    _BANKS_PER_COL = banks_per_col
    _BANK_ROWS = bank_rows
    _BANK_COLS = bank_cols
    _BANK_SEED_OFFSET = seed_offset


# ── Smart dispatcher ────────────────────────────────────────────
def get_fault_mask(full_shape, maxq_int, ber, seed, device,
                   stuck_zeros_only=False, use_multibank=None):
    """Dispatch to multibank or single-tile based on config."""
    use_multi = _ENABLE_MULTIBANK if use_multibank is None else use_multibank

    if use_multi:
        return make_multibank_faulty_mask(
            full_shape, maxq_int, ber, seed, device, stuck_zeros_only, verbose=False
        )
    else:
        return make_spad_repeated_mask(
            full_shape, maxq_int, ber, seed, device, stuck_zeros_only=stuck_zeros_only
        )

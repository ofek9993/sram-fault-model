"""Fault injection configuration."""

from .constants import (
    PHYSICAL_BANKS_PER_ROW,
    PHYSICAL_BANKS_PER_COL,
    BANK_ROWS,
    BANK_COLS,
    BANK_SEED_OFFSET,
    FLICKER_FACTOR,
)


class FaultConfig:
    """Configuration for SRAM stuck-at fault injection.

    Each instance holds BER, seeds, and bank geometry.
    Create one per experiment / repo integration.
    """

    def __init__(self):
        self.weight_ber = 0.0
        self.act_ber = 0.0
        self.weight_seed = 42
        self.act_seed = 7777
        self.stuck_zeros_only = False
        self.enabled = False
        self.training_mode = False

        # Bank geometry (instance-level, not global)
        self.banks_per_row = PHYSICAL_BANKS_PER_ROW
        self.banks_per_col = PHYSICAL_BANKS_PER_COL
        self.bank_rows = BANK_ROWS
        self.bank_cols = BANK_COLS
        self.bank_seed_offset = BANK_SEED_OFFSET
        self.flicker_factor = FLICKER_FACTOR

    def configure(self, weight_ber=0.0, act_ber=0.0,
                  weight_seed=42, act_seed=7777,
                  stuck_zeros_only=False, training_mode=False):
        self.weight_ber = weight_ber
        self.act_ber = act_ber
        self.weight_seed = weight_seed
        self.act_seed = act_seed
        self.stuck_zeros_only = stuck_zeros_only
        self.enabled = (weight_ber > 0) or (act_ber > 0)
        self.training_mode = training_mode

    def configure_banks(self, banks_per_row=2, banks_per_col=2,
                        bank_rows=256, bank_cols=128, seed_offset=1000):
        self.banks_per_row = banks_per_row
        self.banks_per_col = banks_per_col
        self.bank_rows = bank_rows
        self.bank_cols = bank_cols
        self.bank_seed_offset = seed_offset

    @property
    def num_banks(self):
        return self.banks_per_row * self.banks_per_col

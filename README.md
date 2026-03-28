# sram-faults

Stuck-at fault model for quantized neural network SRAM buffers.

Simulates hardware memory faults (stuck-at-0, stuck-at-1) on quantized integer values stored in systolic array SRAM. Models a realistic multi-bank architecture where large weight/activation matrices are time-multiplexed across a fixed number of physical banks.

## Install

```bash
pip install -e .
```

## Quick start

```python
from sram_faults import get_fault_mask, apply_stuck_at_faults

# Generate fault masks for a weight matrix
shape = (4096, 4096)
stuck_0, stuck_1 = get_fault_mask(shape, maxq_int=15, ber=1e-3, seed=42, device="cuda")

# Apply to quantized weights (asymmetric, 4-bit)
faulted = apply_stuck_at_faults(q_int, stuck_0, stuck_1, sym=False, bits=4)
```

### Memory-efficient tiled application (for activations)

```python
from sram_faults import apply_faults_tiled

# Applies faults tile-by-tile without materializing the full mask
faulted = apply_faults_tiled(q_int, ber=1e-3, seed=7777, sym=False, bits=4)
```

### Configuration

```python
from sram_faults import FaultConfig

cfg = FaultConfig()
cfg.configure(weight_ber=1e-3, act_ber=1e-4)
cfg.configure_banks(banks_per_row=4, banks_per_col=4)  # 16 banks
```

## Hardware model

- **Multi-bank tiling**: Fixed number of physical SRAM banks (default: 2x2 = 4). Large matrices wrap around and reuse the same banks.
- **Stuck-at faults**: Each bit cell has independent probability `ber` of being faulty. Half are stuck-at-0 (AND mask), half stuck-at-1 (OR mask).
- **Flicker**: Tiny Gaussian jitter on fault thresholds to model process variation.
- **Deterministic**: Same seed always produces the same fault pattern.

## License

MIT

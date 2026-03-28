# sram-faults

A Python package that simulates **SRAM stuck-at faults** on quantized neural network weights and activations. Models realistic hardware memory faults in systolic array accelerators — the kind that occur when SRAM cells physically degrade and get stuck at 0 or 1.

Built for research on fault-resilient LLM quantization (SpinQuant, QuIP, etc.).

---

## Table of Contents

- [What This Models](#what-this-models)
- [Install](#install)
- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
  - [Fake Quantization — Why Weights Go int Then Back to float](#1-fake-quantization--why-weights-go-int-then-back-to-float)
  - [How a Fault Mask is Created — Step by Step](#2-how-a-fault-mask-is-created--step-by-step)
  - [Bit Error Rate (BER)](#3-bit-error-rate-ber)
  - [How a Large Weight Matrix Gets a Fault Mask](#4-how-a-large-weight-matrix-gets-a-fault-mask)
  - [Multi-Bank Tiling Diagram](#5-multi-bank-tiling-diagram)
  - [Determinism](#6-determinism)
  - [Flicker](#7-flicker)
- [API Reference](#api-reference)
- [Integrating into a Quantization Pipeline](#integrating-into-a-quantization-pipeline)
- [SpinQuant Integration Example](#spinquant-integration-example)
- [Configuration Reference](#configuration-reference)

---

## What This Models

In hardware accelerators, weight matrices and activation tensors are stored in **SRAM buffers**. Physical SRAM cells can get stuck — a stuck-at-0 cell always reads 0, a stuck-at-1 cell always reads 1, regardless of what was written.

This package simulates that effect on **quantized integers**:

```
Normal flow:   float W  →  quantize  →  int q  →  dequantize  →  float W'
Faulty flow:   float W  →  quantize  →  int q  →  FAULT  →  int q'  →  dequantize  →  corrupted W'
```

Faults are applied **after** quantization and **before** dequantization — exactly what happens in hardware where the SRAM stores the quantized integer.

---

## Install

The package lives alongside SpinQuant. Install it in editable mode so changes take effect immediately:

```bash
pip install -e /workspace/SpinQuant/sram-fault-model
```

Or from GitHub:

```bash
pip install git+https://github.com/ofek9993/sram-fault-model.git
```

Verify install:

```python
from sram_faults import get_fault_mask, apply_stuck_at_faults
print("OK")
```

---

## Quick Start

### Inject faults into a quantized weight matrix

```python
import torch
from sram_faults import get_fault_mask, apply_stuck_at_faults

# Suppose you have a 4-bit asymmetric quantized weight matrix
# Values are unsigned integers in range [0, 15]
q_int = torch.randint(0, 16, (4096, 4096), dtype=torch.int32, device="cuda")

# Step 1: Generate fault masks
#   - maxq_int = 15  (max value for 4-bit unsigned = 2^4 - 1)
#   - ber = 1e-3     (bit error rate: 0.1% of bits are stuck)
#   - seed = 42      (deterministic: same seed → same faults every run)
stuck_0, stuck_1 = get_fault_mask(
    full_shape=q_int.shape,
    maxq_int=15,
    ber=1e-3,
    seed=42,
    device="cuda",
)

# Step 2: Apply faults
q_faulted = apply_stuck_at_faults(q_int, stuck_0, stuck_1, sym=False, bits=4)

# Step 3: Dequantize as usual (your existing dequantization code)
# W_faulted = (q_faulted - zero_point) * scale
```

### Symmetric quantization (signed integers)

If your quantization scheme produces signed integers (e.g. [-8, 7] for 4-bit), you must pass `sym=True`:

```python
q_int = torch.randint(-8, 8, (4096, 4096), dtype=torch.int32)
stuck_0, stuck_1 = get_fault_mask(q_int.shape, maxq_int=15, ber=1e-3, seed=42, device="cpu")
q_faulted = apply_stuck_at_faults(q_int, stuck_0, stuck_1, sym=True, bits=4)
```

**Why `sym=True` is needed — the fake quantization problem:**

In real hardware, the SRAM physically stores 4 bits. So `-1` in 4-bit two's complement is simply `1111` — 4 bits, correct.

But this is *fake* quantization — values stay in `torch.int32` throughout. So `-1` is stored as a full 32-bit integer:

```
hardware stores:   1111                              (4 bits)
software stores:   11111111 11111111 11111111 11111111  (32 bits, int32)
```

Now if you apply a 4-bit AND mask directly (e.g. `0b1110` = 14):

```
q        = 11111111 11111111 11111111 11111111  (-1 as int32)
mask     = 00000000 00000000 00000000 00001110  (4-bit mask)
q & mask = 00000000 00000000 00000000 00001110  = 14  ← WRONG
```

The hardware would have computed `1111 & 1110 = 1110` = `-2` in 4-bit signed. The software gives `14` — completely wrong because the sign bits (upper 28 bits) polluted the result.

**The fix:** before applying bitwise ops, convert to the unsigned 4-bit representation (which matches exactly what hardware stores), apply the fault there, then convert back:

```
-1  →  (1 << 4) + (-1) = 15  →  1111  →  apply fault  →  convert back to signed
-8  →  (1 << 4) + (-8) = 8   →  1000  →  apply fault  →  convert back to signed
 0  →  0                      →  0000  →  apply fault  →  unchanged
 7  →  7                      →  0111  →  apply fault  →  unchanged
```

This bridges the gap between how hardware physically stores 4-bit signed integers and how software represents them in 32 bits.

### Memory-efficient fault injection for activations

Activations can be huge (batch × seq_len × hidden_size). Generating a full fault mask for the entire tensor would require gigabytes of memory. Use the tiled version instead:

```python
from sram_faults import apply_faults_tiled

# q_int can be any shape — last dimension is features
# Internally tiles the fault pattern without allocating a full-size mask
q_faulted = apply_faults_tiled(q_int, ber=1e-3, seed=7777, sym=False, bits=4)
```

---

## Core Concepts

### 1. Fake Quantization — Why Weights Go int Then Back to float

In a real deployment, weights would be stored as integers permanently. But during research evaluation we use **fake quantization**: we simulate the effect of quantization while keeping everything in floating point for the PyTorch compute graph. The flow is:

```
float W  →  quantize  →  int q  →  [fault here]  →  dequantize  →  float W'  →  matmul
```

The quantize step:
```python
scale = (W.max() - W.min()) / (2**bits - 1)
zero_point = ...
q_int = round(W / scale + zero_point)   # float → int (integer values, stored as int32)
```

The dequantize step:
```python
W_reconstructed = (q_int.float() - zero_point) * scale   # int → float
```

So yes — the weights **do** temporarily become integers (stored in `int32`), the fault is applied there, then they go back to float for the actual matrix multiplication. The weight tensor stays float in memory the whole time; only a temporary `int32` copy is created, faulted, then dequantized back to float. This is what "fake" means.

---

### 2. How a Fault Mask is Created — Step by Step

The core function is `make_fixed_stuck_mask_core` in [sram_faults/multibank.py](sram_faults/multibank.py). Here is exactly what it does:

**Input:** shape `(256, 128)`, `maxq_int=15` (4-bit), `ber=1e-3`, `seed=42`

**Step 1 — figure out how many bits per element:**
```python
bits = int(maxq_int).bit_length()   # 15 → 4 bits
```

**Step 2 — for each bit plane (bit 0, bit 1, bit 2, bit 3), independently decide which cells are faulty:**
```python
for b in range(bits):                                    # b = 0, 1, 2, 3
    g.manual_seed((seed + b * 1024) & 0xFFFFFFFF)       # different seed per bit plane
    base_vals = torch.rand(shape, generator=g)           # uniform [0, 1) for every cell
    jitter    = torch.randn(shape) * (ber * 0.001)       # tiny noise (flicker)
    rand_vals = base_vals + jitter

    is_stuck_0 = (rand_vals < ber / 2)                  # bottom half  → stuck-at-0
    is_stuck_1 = (rand_vals >= ber/2) & (rand_vals < ber)  # upper half → stuck-at-1
    # cells with rand_vals >= ber  →  no fault (majority, since ber is tiny)
```

With `ber=1e-3`, roughly `0.05%` of cells per bit plane get stuck-at-0 and `0.05%` get stuck-at-1. Total across all 4 bit planes: `~0.1%` of all bits are faulty. That's your BER.

**Step 3 — encode faults into AND/OR masks:**
```python
    stuck_at_0_mask |= ((1 - is_stuck_0) << b)   # bit=0 in mask → AND will clear it
    stuck_at_1_mask |= (is_stuck_1 << b)          # bit=1 in mask → OR will set it
```

After the loop, `stuck_at_0_mask` has `1` everywhere except the stuck-at-0 fault positions (where it has `0`). `stuck_at_1_mask` has `1` only at the stuck-at-1 fault positions.

**Step 4 — apply to the quantized integer:**
```python
q_faulted = (q & stuck_at_0_mask) | stuck_at_1_mask
#             ↑ clears stuck-at-0 bits     ↑ forces stuck-at-1 bits
```

That's the entire mask generation. The random function is `torch.rand` (uniform), compared against `ber` as a threshold. Simple and fast.

---

### 3. Bit Error Rate (BER)

`ber=1e-3` means 0.1% of all bits in the tensor are faulty. Each faulty bit is either:
- **stuck-at-0**: always reads 0 (AND mask clears the bit)
- **stuck-at-1**: always reads 1 (OR mask sets the bit)

The BER is achieved by drawing a uniform random number `[0, 1)` per bit-cell and comparing to a threshold:
```
rand < ber/2          → stuck-at-0   (0.05% of cells)
ber/2 <= rand < ber   → stuck-at-1   (0.05% of cells)
rand >= ber           → no fault     (99.9% of cells)
```

By default, stuck-at-0 and stuck-at-1 are equally likely (50/50 split). Use `stuck_zeros_only=True` to model only stuck-at-0 (all `ber` budget goes to stuck-at-0).

---

### 4. How a Large Weight Matrix Gets a Fault Mask

A real LLM weight matrix is large — e.g. `(4096, 4096)` for LLaMA-7B. You can't just call `make_fixed_stuck_mask_core` directly on it because that assumes a single SRAM bank. Real hardware uses multiple banks.

The `make_multibank_faulty_mask` function handles this:

**Step 1 — figure out how many tiles are needed:**
```python
# Bank size = 256 rows × 128 cols
num_tiles_row = ceil(4096 / 256) = 16
num_tiles_col = ceil(4096 / 128) = 32
# Total: 16 × 32 = 512 logical tiles
```

**Step 2 — generate patterns for the 4 physical banks only (not 512!):**
```python
for bank_id in range(4):                          # only 4 bank patterns generated
    bank_seed = base_seed + bank_id * 1000        # bank 0: seed=42, bank 1: seed=1042, ...
    s0, s1 = make_fixed_stuck_mask_core(
        (256, 128), maxq_int, ber, bank_seed, device
    )
    bank_faults[bank_id] = (s0, s1)
```

**Step 3 — tile the 4 patterns across the full matrix with wraparound:**
```python
for tile_r in range(16):
    for tile_c in range(32):
        bank_r = tile_r % 2          # 0,1,0,1,0,1,...
        bank_c = tile_c % 2          # 0,1,0,1,0,1,...
        bank_id = bank_r * 2 + bank_c    # 0,1,2,3,0,1,2,3,...

        s0, s1 = bank_faults[bank_id]   # reuse the same bank pattern

        # Place into the full mask at the right position
        full_mask[row_start:row_end, col_start:col_end] = s0[:actual_rows, :actual_cols]
```

The result is a `(4096, 4096)` mask built from only 4 small patterns. The same physical bank is reused 128 times (512 tiles / 4 banks). This is the hardware reality: one physical SRAM bank serves many different time slots.

---

### 5. Multi-Bank Tiling Diagram

```
Matrix 1024×512 (4×4 logical tiles, 4 physical banks):

Tile(0,0)→Bank0  Tile(0,1)→Bank1  Tile(0,2)→Bank0  Tile(0,3)→Bank1
Tile(1,0)→Bank2  Tile(1,1)→Bank3  Tile(1,2)→Bank2  Tile(1,3)→Bank3
Tile(2,0)→Bank0  Tile(2,1)→Bank1  Tile(2,2)→Bank0  Tile(2,3)→Bank1
Tile(3,0)→Bank2  Tile(3,1)→Bank3  Tile(3,2)→Bank2  Tile(3,3)→Bank3
```

Each bank has a unique seed (`base_seed + bank_id * 1000`), so the 4 banks have independent, different fault patterns.

---

### 6. Determinism

Same `seed` + same `ber` + same `shape` → identical masks every run. This is critical for reproducible experiments. Weight faults use one fixed seed (e.g. 42) — the weight matrix is stored statically so it always sees the same faults. Activation faults use another seed (e.g. 7777) — the same bank faults appear on every forward pass (same physical cells are broken).

---

### 7. Flicker

A tiny Gaussian jitter (`FLICKER_FACTOR=0.001`) is added to fault thresholds to model physical process variation across cells. At current scale this is practically a no-op but models the real-world behavior where not every cell has exactly the same fault threshold.

---

## API Reference

### `get_fault_mask(full_shape, maxq_int, ber, seed, device, stuck_zeros_only=False)`

Main entry point. Generates stuck-at-0 and stuck-at-1 masks for a matrix.

| Argument | Type | Description |
|---|---|---|
| `full_shape` | `tuple(int, int)` | Shape of the matrix `(rows, cols)` |
| `maxq_int` | `int` | Max quantized integer value. For 4-bit: `15` (unsigned) or `15` (symmetric, same value) |
| `ber` | `float` | Bit error rate, e.g. `1e-3` |
| `seed` | `int` | RNG seed for determinism |
| `device` | `str` or `torch.device` | `"cpu"` or `"cuda"` |
| `stuck_zeros_only` | `bool` | If True, only generate stuck-at-0 faults |

**Returns:** `(stuck_at_0, stuck_at_1)` — both `torch.int32` tensors of shape `full_shape`.
- `stuck_at_0`: AND mask. Bits that are 0 force the output bit to 0.
- `stuck_at_1`: OR mask. Bits that are 1 force the output bit to 1.

---

### `apply_stuck_at_faults(q_int, stuck_at_0_mask, stuck_at_1_mask, sym=False, bits=4)`

Apply pre-computed masks to a quantized tensor.

| Argument | Type | Description |
|---|---|---|
| `q_int` | `torch.Tensor` | Quantized integer tensor (any dtype, integer values) |
| `stuck_at_0_mask` | `torch.Tensor` | AND mask from `get_fault_mask` |
| `stuck_at_1_mask` | `torch.Tensor` | OR mask from `get_fault_mask` |
| `sym` | `bool` | `True` for symmetric (signed) quantization, `False` for asymmetric (unsigned) |
| `bits` | `int` | Number of quantization bits (e.g. `4`) |

**Returns:** Faulted tensor, same dtype and shape as `q_int`.

---

### `apply_faults_tiled(q_int, ber, seed, sym=False, bits=4, stuck_zeros_only=False)`

Memory-efficient fault injection — no full mask allocated. Use this for activations.

| Argument | Type | Description |
|---|---|---|
| `q_int` | `torch.Tensor` | Quantized integer tensor (any shape) |
| `ber` | `float` | Bit error rate |
| `seed` | `int` | RNG seed |
| `sym` | `bool` | Symmetric quantization? |
| `bits` | `int` | Quantization bits |
| `stuck_zeros_only` | `bool` | Only stuck-at-0 faults |

**Returns:** Faulted tensor, same dtype and shape as `q_int`.

---

### `FaultConfig`

Configuration class. Holds all fault parameters. Instantiate one per experiment.

```python
from sram_faults import FaultConfig

cfg = FaultConfig()
cfg.configure(
    weight_ber=1e-3,      # BER for weight faults
    act_ber=1e-4,         # BER for activation faults
    weight_seed=42,       # Seed for weight fault masks
    act_seed=7777,        # Seed for activation fault masks
    stuck_zeros_only=False,
)

print(cfg.enabled)    # True if any BER > 0
print(cfg.num_banks)  # 4 (default 2×2)

# Optionally override bank geometry:
cfg.configure_banks(banks_per_row=4, banks_per_col=4)  # 16 banks
```

---

### `configure_multibank(banks_per_row, banks_per_col, bank_rows, bank_cols, seed_offset)`

Override the module-level bank geometry (affects `get_fault_mask` globally).

```python
from sram_faults import configure_multibank

configure_multibank(
    banks_per_row=2,
    banks_per_col=2,
    bank_rows=256,
    bank_cols=128,
    seed_offset=1000,
)
```

---

## Integrating into a Quantization Pipeline

The pattern is always the same — **wrap your quantize → dequantize step**:

```python
from sram_faults import FaultConfig, get_fault_mask, apply_stuck_at_faults, apply_faults_tiled

cfg = FaultConfig()
cfg.configure(weight_ber=1e-3, act_ber=1e-3)

# ── Weight quantization (called once per layer at eval time) ──────────────
def quantize_weight_with_faults(W, bits, scale, zero_point):
    maxq = (1 << bits) - 1

    # 1. Quantize float → int
    q_int = torch.clamp(torch.round(W / scale + zero_point), 0, maxq).to(torch.int32)

    # 2. Inject faults (only if enabled)
    if cfg.enabled and cfg.weight_ber > 0:
        s0, s1 = get_fault_mask(q_int.shape, maxq, cfg.weight_ber, cfg.weight_seed, W.device)
        q_int = apply_stuck_at_faults(q_int, s0, s1, sym=False, bits=bits)

    # 3. Dequantize int → float
    return (q_int.float() - zero_point) * scale


# ── Activation quantization (called every forward pass) ──────────────────
def quantize_activation_with_faults(x, bits, scale, zero_point):
    maxq = (1 << bits) - 1

    q_int = torch.clamp(torch.round(x / scale + zero_point), 0, maxq).to(torch.int32)

    if cfg.enabled and cfg.act_ber > 0:
        # Use tiled version — activations can be huge (batch × seq × hidden)
        q_int = apply_faults_tiled(q_int, cfg.act_ber, cfg.act_seed, sym=False, bits=bits)

    return (q_int.float() - zero_point) * scale
```

---

## SpinQuant Integration Example

This is how the package is integrated in [SpinQuant](https://github.com/facebookresearch/SpinQuant).

### Install

```bash
pip install -e /workspace/SpinQuant/sram-fault-model
```

### Run eval with faults

```bash
torchrun --nnodes=1 --nproc_per_node=1 ptq.py \
    --input_model meta-llama/Llama-3.2-1B \
    --do_train False --do_eval True \
    --per_device_eval_batch_size 4 \
    --model_max_length 2048 \
    --fp16 False --bf16 True \
    --save_safetensors False \
    --rotate --rotate_mode hadamard \
    --optimized_rotation_path outputs/llama32_1b_clean_train/rotation/R.bin \
    --w_bits 4 --w_rtn --w_clip \
    --a_bits 4 --a_asym \
    --k_bits 4 --k_asym --k_groupsize 64 \
    --v_bits 4 --v_asym --v_groupsize 64 \
    --weight_ber 1e-3 --act_ber 1e-3
```

### How SpinQuant uses the package

**`utils/fault_injector.py`** — thin wrapper (the only file you need to look at):

```python
from sram_faults import FaultConfig, get_fault_mask, apply_stuck_at_faults, apply_faults_tiled

FAULT_CFG = FaultConfig()  # global singleton, configured from CLI args in ptq.py

def get_weight_fault_mask(weight_shape, bits, device, seed_override=None):
    if FAULT_CFG.weight_ber <= 0:
        return None
    maxq_int = (1 << bits) - 1
    seed = seed_override if seed_override is not None else FAULT_CFG.weight_seed
    return get_fault_mask(weight_shape, maxq_int, FAULT_CFG.weight_ber, seed, device)
```

**`eval_utils/gptq_utils.py`** — weight fault injection during RTN:

```python
from utils.fault_injector import FAULT_CFG, get_weight_fault_mask

w_fault_mask = get_weight_fault_mask(W.shape, layer_weight_bits, W.device) if FAULT_CFG.enabled else None
q, int_weight, scale = quantizer.fake_quantize(W, fault_mask=w_fault_mask)
```

**`utils/quant_utils.py`** — activation fault injection during forward pass:

```python
from sram_faults import get_fault_mask
# ... get_fault_mask → apply_stuck_at_faults on every activation tensor
```

---

## Configuration Reference

| Parameter | Default | Description |
|---|---|---|
| `PHYSICAL_BANKS_PER_ROW` | `2` | Physical banks per row |
| `PHYSICAL_BANKS_PER_COL` | `2` | Physical banks per col (total: 2×2 = 4) |
| `BANK_ROWS` | `256` | Rows per bank |
| `BANK_COLS` | `128` | Cols per bank (32KB per bank @ 4-bit) |
| `BANK_SEED_OFFSET` | `1000` | Seed gap between banks |
| `FLICKER_FACTOR` | `0.001` | Physical variation jitter (practically a no-op) |

---

## License

MIT

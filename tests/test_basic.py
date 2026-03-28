"""Sanity tests for sram_faults package."""

import torch
import pytest
from sram_faults import (
    FaultConfig,
    get_fault_mask,
    make_fixed_stuck_mask_core,
    apply_stuck_at_faults,
    apply_faults_tiled,
)


def test_zero_ber_returns_identity_masks():
    s0, s1 = make_fixed_stuck_mask_core((64, 64), maxq_int=15, ber=0.0, seed=42, device="cpu")
    assert (s0 == 15).all(), "stuck_at_0 should be all-ones (no faults)"
    assert (s1 == 0).all(), "stuck_at_1 should be all-zeros (no faults)"


def test_mask_shapes():
    shape = (128, 256)
    s0, s1 = get_fault_mask(shape, maxq_int=15, ber=1e-3, seed=42, device="cpu")
    assert s0.shape == shape
    assert s1.shape == shape
    assert s0.dtype == torch.int32
    assert s1.dtype == torch.int32


def test_ber_statistics():
    """Check that the fraction of faulty bits is close to requested BER."""
    ber = 1e-2
    shape = (512, 512)
    s0, s1 = make_fixed_stuck_mask_core(shape, maxq_int=15, ber=ber, seed=123, device="cpu")

    bits = 4
    total_bits = shape[0] * shape[1] * bits

    # Count stuck-at-0: bits where s0 has a 0
    s0_faults = 0
    for b in range(bits):
        s0_faults += ((s0 >> b) & 1 == 0).sum().item()

    # Count stuck-at-1: bits where s1 has a 1
    s1_faults = 0
    for b in range(bits):
        s1_faults += ((s1 >> b) & 1).sum().item()

    total_faults = s0_faults + s1_faults
    measured_ber = total_faults / total_bits

    assert abs(measured_ber - ber) < ber * 0.3, \
        f"Measured BER {measured_ber:.4f} too far from requested {ber}"


def test_apply_stuck_at_faults_asymmetric():
    q = torch.tensor([[5, 10, 15]], dtype=torch.int32)
    # Force bit 0 to 0 on all values
    s0 = torch.tensor([[14, 14, 14]], dtype=torch.int32)  # 0b1110
    s1 = torch.zeros_like(q)
    result = apply_stuck_at_faults(q, s0, s1, sym=False, bits=4)
    assert (result == torch.tensor([[4, 10, 14]])).all()


def test_apply_stuck_at_faults_symmetric():
    # Symmetric: values in [-8, 7] range (4-bit)
    q = torch.tensor([[-1, 3, -8]], dtype=torch.int32)
    # No faults
    s0 = torch.full((1, 3), 15, dtype=torch.int32)
    s1 = torch.zeros((1, 3), dtype=torch.int32)
    result = apply_stuck_at_faults(q, s0, s1, sym=True, bits=4)
    assert (result == q).all(), "No-fault should be identity"


def test_apply_faults_tiled_roundtrip():
    """Tiled application with BER=0 should be identity."""
    q = torch.randint(0, 16, (64, 128), dtype=torch.int32)
    result = apply_faults_tiled(q, ber=0.0, seed=42, sym=False, bits=4)
    assert (result == q).all()


def test_apply_faults_tiled_introduces_errors():
    q = torch.randint(0, 16, (64, 128), dtype=torch.int32)
    result = apply_faults_tiled(q, ber=1e-2, seed=42, sym=False, bits=4)
    assert not (result == q).all(), "BER=1e-2 should introduce some faults"


def test_deterministic_seeds():
    shape = (64, 64)
    s0a, s1a = get_fault_mask(shape, 15, 1e-3, seed=42, device="cpu")
    s0b, s1b = get_fault_mask(shape, 15, 1e-3, seed=42, device="cpu")
    assert (s0a == s0b).all() and (s1a == s1b).all(), "Same seed should give same mask"


def test_fault_config():
    cfg = FaultConfig()
    assert not cfg.enabled
    cfg.configure(weight_ber=1e-3, act_ber=1e-4)
    assert cfg.enabled
    assert cfg.weight_ber == 1e-3
    assert cfg.act_ber == 1e-4
    assert cfg.num_banks == 4

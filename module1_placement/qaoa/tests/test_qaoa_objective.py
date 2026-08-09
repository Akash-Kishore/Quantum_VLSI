"""
Stage 3a — QAOA Objective Pure-Python Validation
==================================================

Tests for ``qaoa_objective.py`` — decode, energy expectation, and sampled
run — using plain ``assert`` in ``main()``.

a) ``decode_measurement_to_assignment()``: hand-verified on 3 explicit
   28-character bitstrings constructed from known (cell, site) assignments.
b) ``expected_qubo_energy()``: synthetic counts dict with known energies,
   asserting the weighted average matches the hand-calculated value.
"""

from __future__ import annotations

import sys
import os

# ── Path setup ───────────────────────────────────────────────────────────
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from module1_placement.qaoa.one_hot_qubo import (
    build_qubo,
    qubo_energy,
    NUM_CELLS,
    NUM_SITES,
)
from module1_placement.qaoa.qubit_mapping import (
    variable_to_qubit_index,
    qubit_index_to_variable,
    TOTAL_QUBITS,
)
from module1_placement.qaoa.qaoa_objective import (
    decode_measurement_to_assignment,
    expected_qubo_energy,
)


def _one_hot_assignment(placement: tuple) -> dict:
    """Convert a (site0, site1, site2, site3) tuple to a full 28-variable
    one-hot assignment dict.  Reused from Stage 1's test."""
    assignment = {}
    for cell in range(NUM_CELLS):
        for site in range(NUM_SITES):
            assignment[(cell, site)] = 1 if site == placement[cell] else 0
    return assignment


def _placement_to_bitstring(placement: tuple) -> str:
    """Build the 28-character Qiskit measurement bitstring for a given
    placement, using variable_to_qubit_index() for every bit position.

    Qiskit convention: rightmost character = qubit 0.
    """
    bits = ['0'] * TOTAL_QUBITS
    for cell in range(NUM_CELLS):
        site = placement[cell]
        qubit_idx = variable_to_qubit_index(cell, site)
        bits[qubit_idx] = '1'

    # bits[0] = qubit 0, bits[1] = qubit 1, ...
    # Qiskit bitstring has rightmost char = qubit 0, so reverse.
    return ''.join(reversed(bits))


def _test_decode() -> None:
    """Stage 3a-a: decode_measurement_to_assignment round-trip tests."""
    print("\n" + "-" * 60)
    print("Stage 3a-a: decode_measurement_to_assignment()")
    print("-" * 60)

    # Test 1: valid placement (0,1,2,3) — the canonical test from Stage 1
    placement_1 = (0, 1, 2, 3)
    bitstring_1 = _placement_to_bitstring(placement_1)
    expected_1 = _one_hot_assignment(placement_1)
    decoded_1 = decode_measurement_to_assignment(bitstring_1)

    print(f"  Placement: {placement_1}")
    print(f"  Bitstring: {bitstring_1}")
    assert decoded_1 == expected_1, (
        f"Decode mismatch for {placement_1}:\n"
        f"  expected: {expected_1}\n"
        f"  got:      {decoded_1}"
    )
    print("  ✓ Test 1 passed: (0,1,2,3)")

    # Test 2: collision placement (0,1,2,2) — from Stage 1's collision test
    placement_2 = (0, 1, 2, 2)
    bitstring_2 = _placement_to_bitstring(placement_2)
    expected_2 = _one_hot_assignment(placement_2)
    decoded_2 = decode_measurement_to_assignment(bitstring_2)

    print(f"  Placement: {placement_2}")
    print(f"  Bitstring: {bitstring_2}")
    assert decoded_2 == expected_2, (
        f"Decode mismatch for {placement_2}:\n"
        f"  expected: {expected_2}\n"
        f"  got:      {decoded_2}"
    )
    print("  ✓ Test 2 passed: (0,1,2,2)")

    # Test 3: another valid placement (4,5,6,0) — all distinct, uses
    # sites in the bottom row
    placement_3 = (4, 5, 6, 0)
    bitstring_3 = _placement_to_bitstring(placement_3)
    expected_3 = _one_hot_assignment(placement_3)
    decoded_3 = decode_measurement_to_assignment(bitstring_3)

    print(f"  Placement: {placement_3}")
    print(f"  Bitstring: {bitstring_3}")
    assert decoded_3 == expected_3, (
        f"Decode mismatch for {placement_3}:\n"
        f"  expected: {expected_3}\n"
        f"  got:      {decoded_3}"
    )
    print("  ✓ Test 3 passed: (4,5,6,0)")

    # Cross-check: verify individual qubit positions match the mapping
    # functions from Stage 2a.
    for placement in [placement_1, placement_2, placement_3]:
        bs = _placement_to_bitstring(placement)
        for qubit_idx in range(TOTAL_QUBITS):
            cell, site = qubit_index_to_variable(qubit_idx)
            # Qiskit: rightmost char = qubit 0
            bit_char = bs[TOTAL_QUBITS - 1 - qubit_idx]
            expected_val = 1 if site == placement[cell] else 0
            assert int(bit_char) == expected_val, (
                f"Qubit {qubit_idx} = ({cell},{site}): bit='{bit_char}' "
                f"but expected {expected_val} for placement {placement}"
            )

    print("  ✓ Cross-check with qubit_index_to_variable() passed for all 3")
    print("  ✓ Stage 3a-a PASSED")


def _test_expected_energy() -> None:
    """Stage 3a-b: expected_qubo_energy with synthetic counts."""
    print("\n" + "-" * 60)
    print("Stage 3a-b: expected_qubo_energy()")
    print("-" * 60)

    qubo = build_qubo()

    # Known placements and their energies from Stage 1:
    #   (0,1,2,3) = valid, energy = -44.0
    #   (0,1,2,2) = collision, energy = -34.0
    placement_a = (0, 1, 2, 3)
    placement_b = (0, 1, 2, 2)

    # Verify energies first
    energy_a = qubo_energy(qubo, _one_hot_assignment(placement_a))
    energy_b = qubo_energy(qubo, _one_hot_assignment(placement_b))
    print(f"  Energy of (0,1,2,3): {energy_a}")
    print(f"  Energy of (0,1,2,2): {energy_b}")
    assert abs(energy_a - (-44.0)) < 1e-9, (
        f"Unexpected energy for (0,1,2,3): {energy_a}, expected -44.0"
    )
    assert abs(energy_b - (-34.0)) < 1e-9, (
        f"Unexpected energy for (0,1,2,2): {energy_b}, expected -34.0"
    )

    # Construct synthetic counts: 700 shots of (0,1,2,3), 300 of (0,1,2,2)
    bitstring_a = _placement_to_bitstring(placement_a)
    bitstring_b = _placement_to_bitstring(placement_b)
    counts = {bitstring_a: 700, bitstring_b: 300}

    expected_avg = 0.7 * (-44.0) + 0.3 * (-34.0)
    actual_avg = expected_qubo_energy(qubo, counts)

    print(f"  Counts: {{bitstring_A: 700, bitstring_B: 300}}")
    print(f"  Expected weighted average: {expected_avg}")
    print(f"  Actual weighted average:   {actual_avg}")

    assert abs(actual_avg - expected_avg) < 1e-9, (
        f"Expected energy mismatch: got {actual_avg}, "
        f"expected {expected_avg} (diff = {abs(actual_avg - expected_avg)})"
    )
    print("  ✓ Weighted average energy matches exactly (within 1e-9)")
    print("  ✓ Stage 3a-b PASSED")


def main() -> None:
    print("=" * 60)
    print("Stage 3a: QAOA Objective Pure-Python Validation")
    print("=" * 60)

    _test_decode()
    _test_expected_energy()

    print("\n" + "=" * 60)
    print("STAGE 3a: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()

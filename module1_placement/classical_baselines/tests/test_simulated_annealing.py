"""
Tests for Simulated Annealing — Classical Optimization-Paradigm Baseline
==========================================================================

Three stages:
  1. Cost function sanity: known-valid placements have cost==0, known-invalid
     have cost>0.
  2. Single move: every neighbor differs in exactly one cell's site.
  3. Full run: best_cost <= initial_cost, best_cost == 0, QUBO energy == -44.0.
"""

from __future__ import annotations

import random
import sys
import os

# Ensure the project root is on sys.path for imports.
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
))

from module1_placement.classical_baselines.simulated_annealing import (
    cost,
    random_neighbor,
    run_simulated_annealing,
    QAOA_REF_INITIAL,
    QAOA_REF_OPTIMIZED,
    QAOA_REF_FINAL_SAMPLED,
    NUM_CELLS,
)
from module1_placement.classical_baselines.backtracking_search import (
    enumerate_all_valid_placements,
)


def main():
    print("=" * 60)
    print("Test: Simulated Annealing")
    print("=" * 60)

    # Get the 96 valid placements for reference.
    full = enumerate_all_valid_placements()
    valid_placements = full["placements"]
    valid_set = set(valid_placements)

    # ── Stage 1: Cost function sanity ─────────────────────────────────
    print("\n── Stage 1: Cost function sanity ──")

    # Two known-valid placements from the 96-set.
    valid_1 = valid_placements[0]
    valid_2 = valid_placements[50]
    print(f"  Valid placement 1: {valid_1}, cost = {cost(valid_1)}")
    print(f"  Valid placement 2: {valid_2}, cost = {cost(valid_2)}")
    assert cost(valid_1) == 0, f"Expected cost 0 for valid placement, got {cost(valid_1)}"
    assert cost(valid_2) == 0, f"Expected cost 0 for valid placement, got {cost(valid_2)}"
    print("  ✓ Both valid placements have cost == 0")

    # Two known-invalid placements (hand-picked to be outside the 96-set).
    # Invalid 1: all cells on the same site (massive collision).
    invalid_1 = (0, 0, 0, 0)
    assert invalid_1 not in valid_set, "Hand-picked invalid_1 is actually valid!"
    # Invalid 2: no collisions but adjacency violated (cell0=0, cell1=3 not adj).
    invalid_2 = (0, 3, 5, 6)
    assert invalid_2 not in valid_set, "Hand-picked invalid_2 is actually valid!"

    c1 = cost(invalid_1)
    c2 = cost(invalid_2)
    print(f"  Invalid placement 1: {invalid_1}, cost = {c1}")
    print(f"  Invalid placement 2: {invalid_2}, cost = {c2}")
    assert c1 > 0, f"Expected cost > 0 for invalid placement, got {c1}"
    assert c2 > 0, f"Expected cost > 0 for invalid placement, got {c2}"
    print("  ✓ Both invalid placements have cost > 0")

    # ── Stage 2: Single move ──────────────────────────────────────────
    print("\n── Stage 2: Single move (neighbor generation) ──")

    fixed_placement = (0, 1, 2, 3)
    rng = random.Random(12345)
    for i in range(20):
        neighbor = random_neighbor(fixed_placement, rng)
        # Count how many cells differ.
        diffs = sum(
            1 for c in range(NUM_CELLS)
            if fixed_placement[c] != neighbor[c]
        )
        assert diffs == 1, (
            f"Neighbor {i}: expected exactly 1 cell changed, got {diffs}. "
            f"Original={fixed_placement}, neighbor={neighbor}"
        )
    print(f"  Generated 20 neighbors from {fixed_placement}")
    print("  ✓ Every neighbor differs in exactly 1 cell's site assignment")

    # ── Stage 3: Full run ─────────────────────────────────────────────
    print("\n── Stage 3: Full SA run (base_seed=42) ──")

    result = run_simulated_annealing(base_seed=42)
    print(f"  Initial placement   : {result['initial_placement']}")
    print(f"  Initial cost        : {result['initial_cost']}")
    print(f"  Best placement      : {result['best_placement']}")
    print(f"  Best cost           : {result['best_cost']}")
    print(f"  Total evaluations   : {result['total_evaluations']}")
    print(f"  Wall clock          : {result['wall_clock']:.6f} s")
    print(f"  QUBO energy readout : {result['qubo_energy_readout']}")

    # Self-consistent improvement.
    assert result["best_cost"] <= result["initial_cost"], (
        f"best_cost ({result['best_cost']}) > initial_cost ({result['initial_cost']})"
    )
    print("  ✓ best_cost <= initial_cost")

    # SA should reliably solve this easy instance (96/2401 valid placements).
    assert result["best_cost"] == 0, (
        f"SA failed to find a valid placement! best_cost = {result['best_cost']}. "
        "This instance is small enough (96/2401 valid) that SA should solve it "
        "with these hyperparameters. Stopping to report — this is a real finding."
    )
    print("  ✓ best_cost == 0 (SA found a valid placement)")

    # Cross-check: QUBO energy must be -44.0 for any valid placement.
    assert result["qubo_energy_readout"] == -44.0, (
        f"Expected QUBO energy -44.0 for valid placement, "
        f"got {result['qubo_energy_readout']}"
    )
    print("  ✓ QUBO energy readout == -44.0 (matches ground truth)")

    # Verify the best placement is actually in the 96-set.
    assert result["best_placement"] in valid_set, (
        f"Best placement {result['best_placement']} has cost 0 "
        f"but is not in the 96-set!"
    )
    print("  ✓ best_placement ∈ 96-set")

    print("\n" + "=" * 60)
    print("ALL SIMULATED ANNEALING TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

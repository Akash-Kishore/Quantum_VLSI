"""
Stage 3c — Full 28-Qubit QAOA Optimisation + Final Sampled Evaluation
========================================================================

End-to-end test of the QAOA optimizer on the real 28-qubit placement
QUBO:

1. Run ``run_qaoa_optimization(build_qubo(), p=1, n_shots=1024,
   maxiter=50, base_seed=42)``.  Print wall-clock time and nfev.
2. At the optimised (gammas, betas), run a final sampled evaluation with
   n_shots=8192 and a fresh seed (base_seed + 999999).
3. Decode every bitstring, compute success_fraction (fraction of shots
   landing on a valid placement from the 96-member set), and print the
   top-8 most frequent placements with valid/invalid flags.
4. Print the required disclaimer about qubit-count/space-size mismatch
   vs. Grover's Phase 3b success probability.
5. Assert: final optimised objective < objective at initial random params
   (confirms the optimizer improved on its starting point).

Uses plain ``assert`` in ``main()``.
"""

from __future__ import annotations

import sys
import os
import time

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
from module1_placement.qaoa.qubit_mapping import TOTAL_QUBITS
from module1_placement.qaoa.qaoa_objective import (
    decode_measurement_to_assignment,
    expected_qubo_energy,
    run_qaoa_sampled,
)
from module1_placement.qaoa.qaoa_optimizer import (
    draw_initial_params,
    run_qaoa_optimization,
)
from module1_placement.classical_baseline import (
    enumerate_valid_placements_with_adjacency,
)


def _assignment_to_placement(assignment: dict) -> tuple | None:
    """Convert a (cell,site)->int one-hot assignment to a placement tuple.

    Returns a (site0, site1, site2, site3) tuple if each cell has exactly
    one site set to 1, otherwise returns None (invalid one-hot state).
    """
    placement = []
    for cell in range(NUM_CELLS):
        active_sites = [
            site for site in range(NUM_SITES)
            if assignment.get((cell, site), 0) == 1
        ]
        if len(active_sites) != 1:
            return None  # Not a valid one-hot state
        placement.append(active_sites[0])
    return tuple(placement)


def main() -> None:
    print("=" * 60)
    print("Stage 3c: Full 28-Qubit QAOA Optimisation")
    print("=" * 60)

    qubo = build_qubo()
    base_seed = 42
    p = 1
    n_shots_opt = 1024
    maxiter = 50

    # Pre-compute the 96-member valid placement set.
    valid_set = set(enumerate_valid_placements_with_adjacency())
    assert len(valid_set) == 96, (
        f"Expected 96 valid placements, got {len(valid_set)}"
    )

    # ── Compute objective at initial random params ───────────────────
    # (same initial params that the optimizer will use, for fair
    # comparison)
    starts = draw_initial_params(qubo, p, base_seed)
    initial_energies = []
    for start in starts:
        initial_counts = run_qaoa_sampled(
            qubo,
            gammas=list(start[:p]),
            betas=list(start[p:]),
            n_shots=n_shots_opt,
            seed_simulator=base_seed + 0,  # distinct seed for this one-off
        )
        initial_energies.append(expected_qubo_energy(qubo, initial_counts))
        print(f"  Start {start}: energy {initial_energies[-1]:.4f}")
    # The optimizer must beat its best start, not just one of them.
    initial_energy = min(initial_energies)
    print(f"  Best initial energy: {initial_energy:.4f}")

    # ── Run COBYLA optimisation ──────────────────────────────────────
    print(f"\n  Running COBYLA optimisation (p={p}, n_shots={n_shots_opt}, "
          f"maxiter={maxiter})...")
    t_start = time.time()
    result = run_qaoa_optimization(
        qubo, p=p, n_shots=n_shots_opt, maxiter=maxiter, base_seed=base_seed,
        initial_params=starts,
    )
    t_elapsed = time.time() - t_start

    print(f"\n  Wall-clock time: {t_elapsed:.1f}s")
    print(f"  Number of function evaluations (nfev): {result.nfev}")
    print(f"  Optimised objective (result.fun): {result.fun:.4f}")
    print(f"  Optimised params: {result.x}")

    if t_elapsed > 600:
        print("\n  ⚠ WARNING: Wall-clock time exceeded 10 minutes!")
        print("  Stopping as instructed — report back rather than running "
              "indefinitely.")
        return

    # ── Extract optimised gammas/betas ───────────────────────────────
    opt_gammas = list(result.x[:p])
    opt_betas = list(result.x[p:])

    # ── Final sampled evaluation with larger shot count ──────────────
    n_shots_final = 8192
    final_seed = base_seed + 999999  # fresh seed, avoids reuse

    print(f"\n  Running final sampled evaluation (n_shots={n_shots_final}, "
          f"seed={final_seed})...")
    final_counts = run_qaoa_sampled(
        qubo, opt_gammas, opt_betas,
        n_shots=n_shots_final,
        seed_simulator=final_seed,
    )

    # ── Decode all bitstrings, compute success fraction ──────────────
    total_valid_shots = 0
    placement_counts: dict[tuple, int] = {}

    for bitstring, count in final_counts.items():
        assignment = decode_measurement_to_assignment(bitstring)
        placement = _assignment_to_placement(assignment)

        if placement is not None:
            # Valid one-hot state (each cell has exactly one site)
            if placement in valid_set:
                total_valid_shots += count

            # Accumulate placement counts for top-8
            if placement in placement_counts:
                placement_counts[placement] += count
            else:
                placement_counts[placement] = count

    total_shots = sum(final_counts.values())
    success_fraction = total_valid_shots / total_shots

    # ── Compute final expected energy ────────────────────────────────
    final_energy = expected_qubo_energy(qubo, final_counts)

    # ── Print results ────────────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"  FINAL RESULTS (p={p}, {n_shots_final} shots)")
    print(f"{'─' * 60}")
    print(f"  Optimised objective (from optimiser): {result.fun:.4f}")
    print(f"  Final sampled energy (8192 shots):    {final_energy:.4f}")
    print(f"  Classical minimum (Stage 1):          -44.0000")
    print(f"  Initial random energy:                {initial_energy:.4f}")
    print()
    print(f"  Success fraction (valid placements):  "
          f"{success_fraction:.6f}  ({total_valid_shots}/{total_shots})")
    print(f"  ⚠ DISCLAIMER: This success fraction is NOT directly comparable "
          f"to Grover's Phase 3b success probability due to the one-hot "
          f"encoding's much larger state space (2^28 ≈ 268M vs Grover's "
          f"2^12 = 4096 search states).")

    # ── Top-8 most frequent placements ───────────────────────────────
    sorted_placements = sorted(
        placement_counts.items(), key=lambda x: x[1], reverse=True
    )
    top_8 = sorted_placements[:8]

    print(f"\n  Top-8 most frequent measured placements:")
    print(f"  {'Rank':<5} {'Placement':<20} {'Counts':<8} {'Prob':>8}  "
          f"{'Valid?'}")
    print(f"  {'─'*5} {'─'*20} {'─'*8} {'─'*8}  {'─'*6}")

    top_placements_list = []
    for rank, (placement, count) in enumerate(top_8, 1):
        prob = count / total_shots
        is_valid = placement in valid_set
        valid_str = "✓ valid" if is_valid else "✗ invalid"
        print(f"  {rank:<5} {str(list(placement)):<20} {count:<8} "
              f"{prob:>8.5f}  {valid_str}")
        # Mirror the viewer's top_placements list structure
        top_placements_list.append({
            "cells": list(placement),
            "probability": prob,
            "valid": is_valid,
        })

    # ── Hard assertion: optimizer improved ────────────────────────────
    print(f"\n  Optimised objective: {result.fun:.4f}")
    print(f"  Initial random energy: {initial_energy:.4f}")

    assert result.fun < initial_energy, (
        f"OPTIMIZER DID NOT IMPROVE: final {result.fun:.4f} >= "
        f"initial {initial_energy:.4f}. The optimiser should produce a "
        f"lower objective than random initial parameters."
    )
    print("  ✓ Optimizer improved on its starting point "
          f"({result.fun:.4f} < {initial_energy:.4f})")

    print("\n" + "=" * 60)
    print("STAGE 3c: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""
Part A — p=2 Exploration on the Real 28-Qubit Problem
=======================================================

One-off exploratory run comparing p=2 QAOA to the already-established
p=1 Stage 3c results.  Uses ALL existing Stage 1-3 infrastructure
unchanged — this is a new experiment script, not new production code.

Hardcoded p=1 reference values from the trusted/verified Stage 3c run
are printed alongside the fresh p=2 results in a side-by-side table.

Uses plain ``assert`` in ``main()``.
"""

from __future__ import annotations

import sys
import os
import time

import numpy as np

# ── Path setup ───────────────────────────────────────────────────────────
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from module1_placement.qaoa.one_hot_qubo import (
    build_qubo,
    NUM_CELLS,
    NUM_SITES,
)
from module1_placement.qaoa.qubit_mapping import TOTAL_QUBITS
from module1_placement.qaoa.qaoa_objective import (
    decode_measurement_to_assignment,
    expected_qubo_energy,
    run_qaoa_sampled,
)
from module1_placement.qaoa.qaoa_optimizer import run_qaoa_optimization
from module1_placement.classical_baseline import (
    enumerate_valid_placements_with_adjacency,
)


# ── Hardcoded p=1 reference values from Stage 3c (trusted/verified) ─────
#
# FROZEN VALUES — vintage matters. These were captured during Stage 3c
# (commit 76648de, 2026-08-09), BEFORE the noise-robustness fix in
# qaoa_optimizer.py (commit afe2306) began overriding result.fun with the
# best-observed point. Consequences, verified by re-run on 2026-09-04:
#
#   * P1_OPTIMIZED_ENERGY below is COBYLA's TERMINAL value. A live p=1 run
#     today reports the tracked-best value 163.5586 instead, and preserves
#     170.9941 as result.cobyla_reported_fun. Both are correct; they are
#     different quantities.
#   * P1_FINAL_SAMPLED_ENERGY likewise reads 171.6489 on a live run, since
#     the final evaluation is a deterministic function of result.x (fixed
#     seed base_seed + 999999) and result.x changed with the override.
#   * P1_INITIAL_ENERGY, P1_SUCCESS_FRACTION and P1_NFEV are unaffected and
#     still reproduce exactly.
#
# These are deliberately NOT refreshed: they are frozen historical
# reference points, and re-running p=1 live would add ~5 min to an already
# ~14 min test. But the side-by-side table this test prints therefore shows
# a pre-fix p=1 column beside a post-fix p=2 column — do not read the two
# "optimised energy" rows as like-for-like without accounting for that.
P1_INITIAL_ENERGY = 372.9531
P1_OPTIMIZED_ENERGY = 170.9941      # COBYLA terminal (pre-fix); live now = 163.5586
P1_FINAL_SAMPLED_ENERGY = 171.7373  # pre-fix; live now = 171.6489
P1_SUCCESS_FRACTION = 0.000000
P1_NFEV = 33
P1_WALL_CLOCK = 289.2


def _assignment_to_placement(assignment: dict, num_cells: int, num_sites: int) -> tuple | None:
    """Convert a (cell,site)->int one-hot assignment to a placement tuple.

    Returns a (site0, site1, ...) tuple if each cell has exactly one site
    set to 1, otherwise returns None (invalid one-hot state).

    Mirrors the pattern from test_qaoa_full_stage3.py.
    """
    placement = []
    for cell in range(num_cells):
        active_sites = [
            site for site in range(num_sites)
            if assignment.get((cell, site), 0) == 1
        ]
        if len(active_sites) != 1:
            return None
        placement.append(active_sites[0])
    return tuple(placement)


def main() -> None:
    print("=" * 60)
    print("Part A: p=2 Exploration on 28-Qubit Problem")
    print("=" * 60)

    qubo = build_qubo()
    base_seed = 42
    p = 2
    n_shots_opt = 1024
    maxiter = 100  # roughly double p=1's maxiter=50

    # Pre-compute the 96-member valid placement set.
    valid_set = set(enumerate_valid_placements_with_adjacency())
    assert len(valid_set) == 96

    # ── Compute objective at initial random params ───────────────────
    # Let the optimizer draw them (initial_params=None), but we also
    # need to know the initial energy for the assertion.  Reproduce the
    # same RNG draw that run_qaoa_optimization will use.
    rng = np.random.default_rng(base_seed)
    gammas_init = rng.uniform(0, 2 * np.pi, size=p)
    betas_init = rng.uniform(0, np.pi, size=p)
    initial_params = np.concatenate([gammas_init, betas_init])

    print(f"\n  Initial params (p=2): {initial_params}")
    initial_counts = run_qaoa_sampled(
        qubo,
        gammas=list(gammas_init),
        betas=list(betas_init),
        n_shots=n_shots_opt,
        seed_simulator=base_seed + 0,
    )
    initial_energy = expected_qubo_energy(qubo, initial_counts)
    print(f"  Initial random energy (p=2): {initial_energy:.4f}")

    # ── Run COBYLA optimisation ──────────────────────────────────────
    print(f"\n  Running COBYLA optimisation (p={p}, n_shots={n_shots_opt}, "
          f"maxiter={maxiter})...")
    t_start = time.time()
    result = run_qaoa_optimization(
        qubo, p=p, n_shots=n_shots_opt, maxiter=maxiter, base_seed=base_seed,
        initial_params=initial_params.copy(),
    )
    t_elapsed = time.time() - t_start

    print(f"\n  Wall-clock time: {t_elapsed:.1f}s")
    print(f"  Number of function evaluations (nfev): {result.nfev}")
    print(f"  Optimised objective (result.fun): {result.fun:.4f}")
    print(f"  Optimised params: {result.x}")

    if t_elapsed > 1200:
        print("\n  ⚠ WARNING: Wall-clock time exceeded 20 minutes!")
        print("  Stopping as instructed — report back rather than running "
              "indefinitely.")
        return

    # ── Extract optimised gammas/betas ───────────────────────────────
    opt_gammas = list(result.x[:p])
    opt_betas = list(result.x[p:])

    # ── Final sampled evaluation with larger shot count ──────────────
    n_shots_final = 8192
    final_seed = base_seed + 777777  # fresh seed, distinct from all prior scripts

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
        placement = _assignment_to_placement(assignment, NUM_CELLS, NUM_SITES)

        if placement is not None:
            if placement in valid_set:
                total_valid_shots += count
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

    for rank, (placement, count) in enumerate(top_8, 1):
        prob = count / total_shots
        is_valid = placement in valid_set
        valid_str = "✓ valid" if is_valid else "✗ invalid"
        print(f"  {rank:<5} {str(list(placement)):<20} {count:<8} "
              f"{prob:>8.5f}  {valid_str}")

    # ── Side-by-side comparison table: p=1 vs p=2 ────────────────────
    print(f"\n{'═' * 75}")
    print(f"  SIDE-BY-SIDE COMPARISON: p=1 (Stage 3c) vs p=2 (this run)")
    print(f"{'═' * 75}")
    print(f"  {'Metric':<30} {'p=1':>18} {'p=2':>18}")
    print(f"  {'─'*30} {'─'*18} {'─'*18}")
    print(f"  {'Initial energy':<30} {P1_INITIAL_ENERGY:>18.4f} {initial_energy:>18.4f}")
    print(f"  {'Optimised energy':<30} {P1_OPTIMIZED_ENERGY:>18.4f} {result.fun:>18.4f}")
    print(f"  {'Final sampled energy':<30} {P1_FINAL_SAMPLED_ENERGY:>18.4f} {final_energy:>18.4f}")
    print(f"  {'Success fraction':<30} {P1_SUCCESS_FRACTION:>18.6f} {success_fraction:>18.6f}")
    print(f"  {'nfev':<30} {P1_NFEV:>18d} {result.nfev:>18d}")
    print(f"  {'Wall-clock (s)':<30} {P1_WALL_CLOCK:>18.1f} {t_elapsed:>18.1f}")
    print(f"{'═' * 75}")

    # ── Assertion: optimizer improved on its own starting point ───────
    print(f"\n  p=2 optimised objective: {result.fun:.4f}")
    print(f"  p=2 initial random energy: {initial_energy:.4f}")

    assert result.fun < initial_energy, (
        f"OPTIMIZER DID NOT IMPROVE: final {result.fun:.4f} >= "
        f"initial {initial_energy:.4f}. The optimiser should produce a "
        f"lower objective than random initial parameters."
    )
    print("  ✓ p=2 optimizer improved on its own starting point "
          f"({result.fun:.4f} < {initial_energy:.4f})")

    print("\n" + "=" * 60)
    print("PART A: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()

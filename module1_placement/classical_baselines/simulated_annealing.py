"""
Simulated Annealing — Classical Optimization-Paradigm Baseline
================================================================

Heuristic optimizer for the locked Module 1 instance (4 cells, 7 sites,
no-collision + chain adjacency), mirroring QAOA's cost-based optimization
paradigm for direct comparison.

Design Decisions
----------------
- SA operates on the NATURAL representation (length-4 tuple of site indices
  in [0,6]), NOT on the one-hot QUBO.  One-hot encoding is a quantum-specific
  artifact that QAOA needs; classical SA does not.  Using it would be an
  unjustified handicap on the classical baseline.
- A QUBO-energy value is computed ONLY as a post-hoc readout at the end,
  for comparability with QAOA's reported numbers.
- Cost function: collision_count + missing_required_adjacency_count
  (unweighted integers; cost==0 iff valid).  Reuses the constraint-check
  functions from backtracking_search.py — no third reimplementation.
"""

from __future__ import annotations

import random
import time
from typing import Dict, Tuple

# Reuse constraint-check functions from the backtracking module (same package).
from module1_placement.classical_baselines.backtracking_search import (
    collision_count,
    missing_adjacency_count,
    NUM_CELLS,
    NUM_SITES,
)

# QUBO energy evaluation — reusing the existing helper from one_hot_qubo.py.
# This is used ONLY for the post-hoc readout, never during the SA search.
from module1_placement.qaoa.one_hot_qubo import build_qubo, qubo_energy

# Qubit mapping for constructing the one-hot assignment from natural form.
from module1_placement.qaoa.qubit_mapping import variable_to_qubit_index


# ── SA hyperparameters (exact values, do not tune) ────────────────────

T_INIT = 5.0
T_MIN = 0.05
COOLING_RATE = 0.98        # geometric: T *= COOLING_RATE each step
MOVES_PER_TEMPERATURE = 15


# ── QAOA reference constants (hardcoded, do not recompute) ────────────
# From test_qaoa_full_stage3 (p=1, base_seed=42), run 2026-12-29 with the
# small-angle two-start scheme in qaoa_optimizer.py.

QAOA_REF_INITIAL = 21.9961
QAOA_REF_OPTIMIZED = -9.2305
QAOA_REF_FINAL_SAMPLED = -6.2324


# ── Cost function ────────────────────────────────────────────────────

def cost(placement: Tuple[int, ...]) -> int:
    """Evaluate the SA cost for a natural-representation placement.

    cost == 0 iff the placement is valid (no collisions AND all required
    adjacency constraints satisfied).

    Parameters
    ----------
    placement : tuple[int, ...]
        Length-4 tuple of site indices in [0, 6].

    Returns
    -------
    int
        collision_count + missing_adjacency_count.
    """
    return collision_count(placement) + missing_adjacency_count(placement)


# ── Neighbor move ────────────────────────────────────────────────────

def random_neighbor(placement: Tuple[int, ...], rng: random.Random) -> Tuple[int, ...]:
    """Generate a neighbor by reassigning one cell to a different site.

    Picks one of the 4 cells uniformly at random, then reassigns it to a
    uniformly random DIFFERENT site (excludes its current site, so every
    proposed move actually changes the state).

    Parameters
    ----------
    placement : tuple[int, ...]
        Current placement.
    rng : random.Random
        Random number generator instance (for reproducibility).

    Returns
    -------
    tuple[int, ...]
        New placement differing in exactly one cell.
    """
    cell = rng.randrange(NUM_CELLS)
    current_site = placement[cell]
    # Choose from all sites except the current one.
    candidates = [s for s in range(NUM_SITES) if s != current_site]
    new_site = rng.choice(candidates)
    result = list(placement)
    result[cell] = new_site
    return tuple(result)


# ── Post-hoc QUBO energy readout ─────────────────────────────────────

def _qubo_energy_for_placement(placement: Tuple[int, ...]) -> float:
    """Compute the QUBO energy for a natural-representation placement.

    Constructs the one-hot bit assignment from the natural placement using
    the qubit_mapping convention, then evaluates using the existing
    qubo_energy() helper from one_hot_qubo.py (no reimplementation).

    Parameters
    ----------
    placement : tuple[int, ...]
        Length-4 tuple of site indices.

    Returns
    -------
    float
        QUBO energy value.
    """
    qubo_dict = build_qubo()
    # Build assignment: for each (cell, site) variable, set to 1 if the
    # cell is assigned to that site, else 0.
    assignment = {}
    for c in range(NUM_CELLS):
        for s in range(NUM_SITES):
            assignment[(c, s)] = 1 if placement[c] == s else 0
    return qubo_energy(qubo_dict, assignment)


# ── Main SA runner ───────────────────────────────────────────────────

def run_simulated_annealing(base_seed: int = 42) -> Dict:
    """Run simulated annealing on the Module 1 placement instance.

    Parameters
    ----------
    base_seed : int
        Seed for the single random.Random instance used for both move
        proposals and acceptance draws (full reproducibility).

    Returns
    -------
    dict
        initial_placement : tuple
        initial_cost : int
        best_placement : tuple
        best_cost : int
        total_evaluations : int
        wall_clock : float (seconds)
        qubo_energy_readout : float
    """
    rng = random.Random(base_seed)

    # Random initial placement: each cell gets a random site in [0,6].
    initial = tuple(rng.randrange(NUM_SITES) for _ in range(NUM_CELLS))
    initial_c = cost(initial)

    current = initial
    current_cost = initial_c

    # Best-observed-point tracking (same discipline as qaoa_optimizer.py's
    # Bug #3 fix): track best separately from the current walk state.
    best = current
    best_cost = current_cost

    total_evals = 1  # count the initial evaluation
    t0 = time.perf_counter()

    T = T_INIT
    while T >= T_MIN:
        for _ in range(MOVES_PER_TEMPERATURE):
            neighbor = random_neighbor(current, rng)
            neighbor_cost = cost(neighbor)
            total_evals += 1

            delta = neighbor_cost - current_cost
            if delta <= 0:
                accept = True
            else:
                accept = rng.random() < _safe_exp(-delta / T)

            if accept:
                current = neighbor
                current_cost = neighbor_cost

                # Update best-observed if improved.
                if current_cost < best_cost:
                    best = current
                    best_cost = current_cost

        T *= COOLING_RATE

    elapsed = time.perf_counter() - t0

    # Post-hoc QUBO energy readout (only at the final best).
    qubo_e = _qubo_energy_for_placement(best)

    return {
        "initial_placement": initial,
        "initial_cost": initial_c,
        "best_placement": best,
        "best_cost": best_cost,
        "total_evaluations": total_evals,
        "wall_clock": elapsed,
        "qubo_energy_readout": qubo_e,
    }


def _safe_exp(x: float) -> float:
    """Compute exp(x) clamped to avoid overflow for large positive x."""
    import math
    if x > 500:
        return float("inf")
    return math.exp(x)


# ── CLI / quick-test entry point ─────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Simulated Annealing — Module 1 Placement Baseline")
    print("=" * 60)

    result = run_simulated_annealing(base_seed=42)
    print(f"\nInitial placement : {result['initial_placement']}")
    print(f"Initial cost      : {result['initial_cost']}")
    print(f"Best placement    : {result['best_placement']}")
    print(f"Best cost         : {result['best_cost']}")
    print(f"Total evaluations : {result['total_evaluations']}")
    print(f"Wall clock        : {result['wall_clock']:.6f} s")
    print(f"QUBO energy readout: {result['qubo_energy_readout']}")
    print(f"\nQAOA p=1 reference:")
    print(f"  initial={QAOA_REF_INITIAL}, optimized={QAOA_REF_OPTIMIZED}, "
          f"final_sampled={QAOA_REF_FINAL_SAMPLED}")

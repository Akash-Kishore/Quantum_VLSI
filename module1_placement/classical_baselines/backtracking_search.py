"""
Backtracking Search — Classical Decision-Paradigm Baseline
============================================================

Exact CSP solver for the locked Module 1 instance (4 cells, 7 sites,
no-collision + chain adjacency cell0-cell1 / cell1-cell2).

Mirrors the Grover search-for-a-valid-item paradigm and Module 2's
Phase 7 exhaustive-search baseline, instrumented for direct comparison
against both.

Design
------
- Fixed variable ordering: assign cell 0, then 1, then 2, then 3.
- Prune early: no-collision after each assignment; adjacency as soon as
  both cells in a required pair are assigned.
- Node counter: one increment per candidate (cell, site) attempted at
  any depth, regardless of pruning outcome.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

# ── Instance constants (locked Module 1 configuration) ────────────────

NUM_CELLS = 4
NUM_SITES = 7

# Site-adjacency topology: 2×4 grid with (row=1, col=3) unused.
# Re-implemented locally because the Grover-side file
# (module1_placement.classical_baseline) exposes SITE_ADJACENCY_EDGES as
# a module-level constant but not as importable constraint-check functions.
# The checks below reproduce the *identical* logic: collision = two cells
# on the same site; adjacency = (siteA, siteB) in SITE_ADJACENCY_EDGES.
SITE_ADJACENCY_EDGES = frozenset({
    (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2),
    (4, 5), (5, 4), (5, 6), (6, 5),
    (0, 4), (4, 0), (1, 5), (5, 1), (2, 6), (6, 2),
})

# Required cell-pair adjacency constraints (chain: 0-1, 1-2).
REQUIRED_ADJ_CELL_PAIRS: List[Tuple[int, int]] = [(0, 1), (1, 2)]

# Naive unpruned search space: 7^4 = 2401 candidate assignments.
NAIVE_SEARCH_SPACE = NUM_SITES ** NUM_CELLS  # 2401


# ── Constraint checks (reusable by simulated_annealing.py) ───────────

def has_collision(partial: List[int], new_site: int) -> bool:
    """Check if *new_site* collides with any already-assigned site.

    Parameters
    ----------
    partial : list[int]
        Sites assigned so far (cells 0 .. len(partial)-1).
    new_site : int
        Site being proposed for the next cell.

    Returns
    -------
    bool
        ``True`` if *new_site* duplicates any existing assignment.
    """
    return new_site in partial


def missing_adjacency_count(placement: Tuple[int, ...]) -> int:
    """Count how many required cell-pair adjacency constraints are violated.

    Parameters
    ----------
    placement : tuple[int, ...]
        Full or partial placement (site per cell).

    Returns
    -------
    int
        Number of required pairs whose sites are NOT adjacent.  Returns 0
        if all required pairs whose cells are both assigned satisfy adjacency.
    """
    count = 0
    for (ca, cb) in REQUIRED_ADJ_CELL_PAIRS:
        if ca < len(placement) and cb < len(placement):
            if (placement[ca], placement[cb]) not in SITE_ADJACENCY_EDGES:
                count += 1
    return count


def collision_count(placement: Tuple[int, ...]) -> int:
    """Count the number of pairwise collisions (two cells on same site).

    Parameters
    ----------
    placement : tuple[int, ...]
        Full or partial placement (site per cell).

    Returns
    -------
    int
        Number of (i, j) pairs with i < j that share a site.
    """
    n = len(placement)
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if placement[i] == placement[j]:
                count += 1
    return count


def is_valid_placement(placement: Tuple[int, ...]) -> bool:
    """Check if a full 4-cell placement is valid.

    Valid means: no collisions AND all required adjacency constraints met.

    Parameters
    ----------
    placement : tuple[int, ...]
        Must have length == NUM_CELLS.

    Returns
    -------
    bool
    """
    if len(placement) != NUM_CELLS:
        return False
    return collision_count(placement) == 0 and missing_adjacency_count(placement) == 0


# ── Backtracking engine ──────────────────────────────────────────────

def _backtrack(
    depth: int,
    partial: List[int],
    results: List[Tuple[int, ...]],
    counter: List[int],
    first_only: bool,
) -> bool:
    """Recursive backtracking.

    Parameters
    ----------
    depth : int
        Current cell index being assigned (0-based).
    partial : list[int]
        Sites assigned for cells 0 .. depth-1.
    results : list
        Accumulator for valid complete placements.
    counter : list[int]
        Single-element list used as a mutable counter for nodes explored.
    first_only : bool
        If ``True``, stop after finding the first valid placement.

    Returns
    -------
    bool
        ``True`` if a solution was found and early-stop was requested.
    """
    if depth == NUM_CELLS:
        # All cells assigned — full valid placement reached.
        results.append(tuple(partial))
        return first_only  # signal early stop when in decision mode

    for site in range(NUM_SITES):
        counter[0] += 1

        # ── Collision check (immediate, against every assigned cell) ──
        if has_collision(partial, site):
            continue

        # Tentatively assign this site to cell *depth*.
        partial.append(site)

        # ── Adjacency check (as soon as both cells in a pair exist) ──
        prune = False
        for (ca, cb) in REQUIRED_ADJ_CELL_PAIRS:
            if ca <= depth and cb <= depth:
                if (partial[ca], partial[cb]) not in SITE_ADJACENCY_EDGES:
                    prune = True
                    break

        if prune:
            partial.pop()
            continue

        # Recurse to the next cell.
        if _backtrack(depth + 1, partial, results, counter, first_only):
            return True

        partial.pop()

    return False


# ── Public API ────────────────────────────────────────────────────────

def find_first_valid_placement(
    cell_qubits_config: Optional[object] = None,
) -> Dict:
    """Find the first valid placement via backtracking (decision mode).

    Parameters
    ----------
    cell_qubits_config : object, optional
        Reserved for future configurability; currently unused.  The
        solver uses the locked Module 1 instance (4 cells, 7 sites,
        chain adjacency).

    Returns
    -------
    dict
        ``placement`` : tuple[int, int, int, int] or ``None``
        ``nodes_explored`` : int
        ``wall_clock`` : float (seconds)
    """
    results: List[Tuple[int, ...]] = []
    counter = [0]
    t0 = time.perf_counter()
    _backtrack(0, [], results, counter, first_only=True)
    elapsed = time.perf_counter() - t0
    return {
        "placement": results[0] if results else None,
        "nodes_explored": counter[0],
        "wall_clock": elapsed,
    }


def enumerate_all_valid_placements() -> Dict:
    """Enumerate every valid placement via full backtracking.

    Returns
    -------
    dict
        ``placements`` : list[tuple[int, int, int, int]]
        ``nodes_explored`` : int
        ``wall_clock`` : float (seconds)
    """
    results: List[Tuple[int, ...]] = []
    counter = [0]
    t0 = time.perf_counter()
    _backtrack(0, [], results, counter, first_only=False)
    elapsed = time.perf_counter() - t0
    return {
        "placements": results,
        "nodes_explored": counter[0],
        "wall_clock": elapsed,
    }


# ── CLI / quick-test entry point ─────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Backtracking Search — Module 1 Placement Baseline")
    print("=" * 60)

    # Full enumeration
    full = enumerate_all_valid_placements()
    print(f"\nFull enumeration:")
    print(f"  Valid placements found : {len(full['placements'])}")
    print(f"  Nodes explored         : {full['nodes_explored']}")
    print(f"  Naive search space      : {NAIVE_SEARCH_SPACE}")
    print(f"  Pruning saved           : {NAIVE_SEARCH_SPACE - full['nodes_explored']} nodes")
    print(f"  Wall clock              : {full['wall_clock']:.6f} s")

    # Decision mode
    first = find_first_valid_placement()
    print(f"\nDecision mode (first solution):")
    print(f"  Placement              : {first['placement']}")
    print(f"  Nodes explored         : {first['nodes_explored']}")
    print(f"  Wall clock              : {first['wall_clock']:.6f} s")

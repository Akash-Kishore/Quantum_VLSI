"""
Tests for Backtracking Search — Classical Decision-Paradigm Baseline
======================================================================

Three stages:
  1. Correctness: full enumeration returns exactly 96 placements, matching
     the Grover-side ground truth (set equality, not just count).
  2. Instrumentation: nodes_explored < naive 2401 (pruning helps).
  3. Decision mode: first found placement is in the 96-set; its
     nodes_explored <= full-enumeration nodes_explored.
"""

from __future__ import annotations

import sys
import os

# Ensure the project root is on sys.path for imports.
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
))

from module1_placement.classical_baselines.backtracking_search import (
    enumerate_all_valid_placements,
    find_first_valid_placement,
    NAIVE_SEARCH_SPACE,
)
from module1_placement.classical_baseline import (
    enumerate_valid_placements_with_adjacency,
)


def main():
    print("=" * 60)
    print("Test: Backtracking Search")
    print("=" * 60)

    # ── Stage 1: Correctness ──────────────────────────────────────────
    print("\n── Stage 1: Correctness ──")

    full = enumerate_all_valid_placements()
    bt_placements = full["placements"]
    bt_count = len(bt_placements)
    print(f"  Backtracking found {bt_count} valid placements")

    # Ground truth from the Grover-side file.
    gt_placements = enumerate_valid_placements_with_adjacency()
    gt_count = len(gt_placements)
    print(f"  Ground truth has   {gt_count} valid placements")

    # Count equality.
    assert bt_count == 96, (
        f"Expected 96 placements, got {bt_count}"
    )
    print("  ✓ len(backtracking) == 96")

    # Set equality (not just count).
    bt_set = set(bt_placements)
    gt_set = set(gt_placements)
    assert bt_set == gt_set, (
        f"Set mismatch: {len(bt_set - gt_set)} extra, "
        f"{len(gt_set - bt_set)} missing"
    )
    print("  ✓ backtracking set == ground-truth set (exact match)")

    # ── Stage 2: Instrumentation ──────────────────────────────────────
    print("\n── Stage 2: Instrumentation ──")

    nodes_full = full["nodes_explored"]
    print(f"  Nodes explored (full enumeration): {nodes_full}")
    print(f"  Naive search space (7^4):          {NAIVE_SEARCH_SPACE}")
    print(f"  Pruning saved:                     {NAIVE_SEARCH_SPACE - nodes_full} nodes")
    print(f"  Wall clock:                        {full['wall_clock']:.6f} s")

    assert nodes_full < NAIVE_SEARCH_SPACE, (
        f"Expected nodes_explored ({nodes_full}) < naive ({NAIVE_SEARCH_SPACE}): "
        "pruning must help!"
    )
    print("  ✓ nodes_explored < 2401 (pruning effective)")

    # ── Stage 3: Decision mode ────────────────────────────────────────
    print("\n── Stage 3: Decision mode ──")

    first = find_first_valid_placement()
    first_placement = first["placement"]
    first_nodes = first["nodes_explored"]
    print(f"  First valid placement: {first_placement}")
    print(f"  Nodes explored:        {first_nodes}")
    print(f"  Wall clock:            {first['wall_clock']:.6f} s")

    assert first_placement is not None, "No placement found!"
    assert first_placement in bt_set, (
        f"First placement {first_placement} not in the 96-set!"
    )
    print("  ✓ first placement ∈ 96-set")

    assert first_nodes <= nodes_full, (
        f"Decision nodes ({first_nodes}) > full-enum nodes ({nodes_full})!"
    )
    print(f"  ✓ decision nodes ({first_nodes}) <= full-enum nodes ({nodes_full})")

    print(f"\n  Comparison: decision used {first_nodes} vs. "
          f"full-enum {nodes_full} nodes "
          f"({first_nodes / nodes_full:.1%} of full)")

    print("\n" + "=" * 60)
    print("ALL BACKTRACKING TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

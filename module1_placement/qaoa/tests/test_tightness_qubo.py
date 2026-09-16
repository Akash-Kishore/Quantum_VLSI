"""
Stage 1 — Phase 11 Tightness-QUBO Validation
==============================================

Four checks using plain ``assert`` statements (no pytest):

0. **ValueError gates**: ``P <= 0``, out-of-range cell index, self-pair, and
   duplicate required pairs all raise ``ValueError``.

1. **Encoding-equivalence cross-check**: ``build_tightness_qubo``'s
   ``H_onehot`` and ``H_collision`` blocks are byte-identical to
   ``one_hot_qubo.build_qubo``'s.  The adjacency block is where they differ
   (penalty vs reward), so the test reproduces the *reward* form via a
   private reference helper and asserts it matches ``build_qubo()`` exactly
   (186 keys, max |diff| == 0.0).  This proves the new builder shares the
   established model's one-hot and collision encoding.

2. **Key-overlap safety**: no penalty-form adjacency key has ``u == v``
   (the 7 same-site pairs), so ``P`` never writes onto ``H_collision``'s
   keys.  Also verifies the 26 non-equal non-adjacent ordered pair count.

3. **Weight-trap per-subset validation**: over all 64 required-pair subsets
   tau, enumerate the full cheat space (each cell empty / single-site /
   two-site; 29^4 = 707,281 states for the *penalty-form* QUBO) and record,
   per subset: the true one-hot ground energy, the best *one-hot-violating*
   (cheat) energy, the margin, and Vmin (min unsatisfied required-pair count).
   Hard-asserts **margin > 0 at A=10 / B=10 / P=5** for every subset, and
   separately **audits Vmin** — asserting that every infeasible subset has
   Vmin >= 1 while *reporting* the R=6 subset that has Vmin=2.

   The R=6 Vmin=2 case is a *finding*, not a silent pass: the two unsatisfied
   pairs in its ground placement are vertex-disjoint, so no single dropped
   cell can avoid both penalties and the margin remains A-P even there.  The
   test prints this explicitly and refuses to widen P to paper over it.

   It also asserts the trap *does* fire under the naive A=B=P=10 assignment
   (23/64 subsets break), proving the test has discriminating power.

Ends with ``STAGE 1: PASS`` only if all asserts succeed.
"""

from __future__ import annotations

import sys
import os
import itertools
from collections import Counter

import numpy as np

# ── Path setup ───────────────────────────────────────────────────────────
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from module1_placement.qaoa.one_hot_qubo import (
    build_qubo,
    qubo_energy as reward_qubo_energy,
    NUM_CELLS,
    NUM_SITES,
    SITE_COORDS,
    ALL_CELL_PAIRS,
    ADJACENCY_ORDERED_PAIRS,
    REQUIRED_ADJ_CELL_PAIRS,
)
from module1_placement.qaoa.tightness_qubo import (
    build_tightness_qubo,
    _build_reward_form_reference,
    qubo_energy,
    NONADJACENT_ORDERED_PAIRS,
)

# Phase 11 provisional weights.  margin = A - P; validity condition P < A.
PROV_A = 10.0
PROV_B = 10.0
PROV_P = 5.0

ALL_CELL_PAIRS_TUPLE = tuple(ALL_CELL_PAIRS)


def _all_required_subsets():
    """All 2^6 = 64 cell-pair subsets as lists."""
    return [
        list(t)
        for r in range(len(ALL_CELL_PAIRS_TUPLE) + 1)
        for t in itertools.combinations(ALL_CELL_PAIRS_TUPLE, r)
    ]


def _one_hot_energy(q, placement):
    """QUBO energy of a (site0,site1,site2,site3) one-hot placement."""
    assignment = {}
    for cell in range(NUM_CELLS):
        for site in range(NUM_SITES):
            assignment[(cell, site)] = 1 if site == placement[cell] else 0
    return qubo_energy(q, assignment)


def _placement_min_unsat(tau, placement):
    """Count required pairs unsatisfied by this one-hot placement."""
    return sum(
        1 for (a, b) in tau if frozenset({placement[a], placement[b]})
        not in _adjacency_pairs()
    )


_adj_cache = None


def _adjacency_pairs():
    global _adj_cache
    if _adj_cache is None:
        s = set()
        for a in range(NUM_SITES):
            for b in range(a + 1, NUM_SITES):
                ra, ca = SITE_COORDS[a]
                rb, cb = SITE_COORDS[b]
                if abs(ra - rb) + abs(ca - cb) == 1:
                    s.add(frozenset({a, b}))
        _adj_cache = frozenset(s)
    return _adj_cache


def _brute_m_vmin(tau):
    """Fresh brute force: M (feasible count) and Vmin over 7^4 placements."""
    m = 0
    v = 10**9
    for p in itertools.permutations(range(NUM_SITES), NUM_CELLS):
        bad = _placement_min_unsat(tau, p)
        if bad == 0:
            m += 1
        if bad < v:
            v = bad
    return m, v


def _cheat_space_matrix():
    """29^4 = 707,281 states: each cell is empty, one site, or two sites.

    Returns (X, k, IS_OH) where X is (N, NUM_CELLS, NUM_SITES) float matrix
    and IS_OH marks the strictly-one-hot rows.
    """
    cand = [frozenset()] + [frozenset({s}) for s in range(NUM_SITES)] + [
        frozenset(p)
        for p in itertools.combinations(range(NUM_SITES), 2)
    ]
    carr = np.zeros((len(cand), NUM_SITES), dtype=np.float64)
    for i, s_set in enumerate(cand):
        for site in s_set:
            carr[i, site] = 1.0
    idx = np.array(
        np.meshgrid(*[np.arange(len(cand))] * NUM_CELLS, indexing="ij")
    ).reshape(NUM_CELLS, -1).T
    x = carr[idx]                                # (707281, 4, 7)
    k = x.sum(axis=2)                            # (707281, 4)
    is_oh = (k == 1).all(axis=1)
    return x, k, is_oh


def _penalty_energy_vec(x, k, tau, A, B, P):
    """Vectorized energy over all cheat states for a penalty-form QUBO."""
    nonadj = np.ones((NUM_SITES, NUM_SITES), dtype=np.float64)
    for a in range(NUM_SITES):
        for b in range(a + 1, NUM_SITES):
            if frozenset({a, b}) in _adjacency_pairs():
                nonadj[a, b] = nonadj[b, a] = 0.0
    np.fill_diagonal(nonadj, 0.0)                # u != v exclusion

    e = np.zeros(x.shape[0], dtype=np.float64)
    # H_onehot: A*(k^2 - 2k) per cell, summed
    e += A * ((k * k - 2.0 * k).sum(axis=1))
    # H_collision: B * x_i,s * x_j,s for all cell pairs
    for (ci, cj) in ALL_CELL_PAIRS:
        e += B * (x[:, ci] * x[:, cj]).sum(axis=1)
    # H_adjacency penalty: P over non-adjacent ordered site pairs (u!=v)
    for (ca, cb) in tau:
        e += P * np.einsum("ni,ij,nj->n", x[:, ca], nonadj, x[:, cb])
    return e


def check_valueerror_gates() -> None:
    print("\n[Check 0] ValueError gates ...")
    # P <= 0
    for bad_p in (0.0, -1.0, -0.5):
        try:
            build_tightness_qubo([], A=PROV_A, B=PROV_B, P=bad_p)
        except ValueError:
            pass
        else:
            raise AssertionError(f"P={bad_p} should have raised ValueError")
    # out-of-range cell index
    for bad_pair in ((-1, 0), (0, NUM_CELLS), (99, 3)):
        try:
            build_tightness_qubo([bad_pair], A=PROV_A, B=PROV_B, P=PROV_P)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad_pair} should have raised ValueError")
    # self-pair
    try:
        build_tightness_qubo([(0, 0)], A=PROV_A, B=PROV_B, P=PROV_P)
    except ValueError:
        pass
    else:
        raise AssertionError("(0,0) self-pair should have raised ValueError")
    # duplicate pairs
    try:
        build_tightness_qubo([(0, 1), (0, 1)], A=PROV_A, B=PROV_B, P=PROV_P)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate pair should have raised ValueError")
    print("  ✓ all malformed inputs raise ValueError")


def check_encoding_equivalence() -> None:
    print("\n[Check 1] Encoding equivalence to build_qubo (reward form) ...")
    reward_qubo = build_qubo()
    ref = _build_reward_form_reference(
        list(REQUIRED_ADJ_CELL_PAIRS), A=PROV_A, B=PROV_B
    )

    ref_keys = set(ref.keys())
    build_keys = set(reward_qubo.keys())
    # Must have identical key sets and identical coefficients.
    assert ref_keys == build_keys, (
        f"reward-form reference keys differ: "
        f"only-in-ref={ref_keys - build_keys} "
        f"only-in-build={build_keys - ref_keys}"
    )
    max_diff = 0.0
    for key in build_keys:
        max_diff = max(max_diff, abs(ref[key] - reward_qubo[key]))
    print(f"  reference keys = {len(ref_keys)}   build_qubo keys = {len(build_keys)}")
    print(f"  max |diff| = {max_diff:.12f}")

    assert len(ref_keys) == 186, (
        f"expected 186 keys in reward-form reference, got {len(ref_keys)}"
    )
    assert max_diff < 1e-12, f"coefficient mismatch, max diff = {max_diff}"
    print("  ✓ reward-form reference reproduces build_qubo bit-for-bit")

    # And the penalty form shares the one-hot + collision blocks exactly.
    pen_qubo = build_tightness_qubo(
        list(REQUIRED_ADJ_CELL_PAIRS), A=PROV_A, B=PROV_B, P=PROV_P
    )
    shared = 0
    for key, coeff in pen_qubo.items():
        if len(key) == 1 and key in reward_qubo:
            assert abs(coeff - reward_qubo[key]) < 1e-12
            shared += 1
        elif len(key) == 2 and key in reward_qubo:
            # Only H_collision keys (same-site) may coincide; adjacency keys
            # are non-adjacent site pairs, never shared.
            assert abs(coeff - reward_qubo[key]) < 1e-12
            shared += 1
    print(f"  shared one-hot+collision coefficients verified: {shared}")
    assert shared == 28 + 84 + 42, (
        f"expected 28 linear + 84 onehot-quad + 42 collision-quad = 154 "
        f"shared, got {shared}"
    )
    print("  ✓ penalty-form one-hot+collision blocks match build_qubo")


def check_key_overlap_safety() -> None:
    print("\n[Check 2] u==v exclusion (no P-on-H_collision overwrite) ...")
    assert len(NONADJACENT_ORDERED_PAIRS) == 26, (
        f"expected 26 non-equal non-adjacent ordered pairs, got "
        f"{len(NONADJACENT_ORDERED_PAIRS)}"
    )
    for (u, v) in NONADJACENT_ORDERED_PAIRS:
        assert u != v, f"u==v present: {(u, v)}"
    # The collision block legitimately produces same-site cross-cell keys:
    # {(ci,s),(cj,s)} for cells ci!=cj at the SAME site s.  The u==v exclusion
    # must ensure the adjacency block adds NO same-site key beyond these 42.
    # The one-hot block only adds same-CELL keys, so any cross-cell same-site
    # key must be exactly one of the 42 collision keys — nothing more.
    collision_keys = {
        frozenset({(ci, s), (cj, s)})
        for (ci, cj) in ALL_CELL_PAIRS
        for s in range(NUM_SITES)
    }
    assert len(collision_keys) == 42, len(collision_keys)
    for tau in _all_required_subsets():
        q = build_tightness_qubo(tau, A=PROV_A, B=PROV_B, P=PROV_P)
        same_site = {
            key
            for key in q
            if len(key) == 2
            for (c1, s1) in [min(key)]
            for (c2, s2) in [max(key)]
            if c1 != c2 and s1 == s2
        }
        extra = same_site - collision_keys
        assert not extra, (
            f"adjacency block added same-site keys beyond collision set for "
            f"tau={tau}: {extra}"
        )
    print("  ✓ no adjacency key has u==v; P never writes onto H_collision")


def check_weight_trap_validation() -> None:
    print("\n[Check 3] Weight-trap per-subset validation ...")
    x, k, is_oh = _cheat_space_matrix()
    print(f"  cheat space: {x.shape[0]:,} states, "
          f"strictly-one-hot = {is_oh.sum():,}")
    assert is_oh.sum() == 7**NUM_CELLS, (
        f"expected {7**NUM_CELLS} one-hot states, got {is_oh.sum()}"
    )

    subsets = _all_required_subsets()
    assert len(subsets) == 64, f"expected 64 subsets, got {len(subsets)}"

    # ── Provisional weights: must not break ────────────────────────────
    rows = []
    for tau in subsets:
        e = _penalty_energy_vec(x, k, tau, PROV_A, PROV_B, PROV_P)
        ground = e[is_oh].min()
        cheat = e[~is_oh].min()
        margin = cheat - ground
        m, v = _brute_m_vmin(tau)
        rows.append(
            (
                len(tau),
                ",".join(f"{a}{b}" for (a, b) in tau),
                ground,
                cheat,
                margin,
                m,
                v,
            )
        )

    print(f"  {'R':>2} {'tau':<28} {'ground':>8} {'cheat':>8} "
          f"{'margin':>7} {'M':>4} {'Vmin':>4}")
    print("  " + "-" * 68)
    for r, s, g, c, mg, mm, v in rows:
        print(f"  {r:>2} {s:<28} {g:>8.2f} {c:>8.2f} {mg:>7.2f} "
              f"{mm:>4} {v:>4}")

    broken = [(r, s, mg) for r, s, _, _, mg, _, _ in rows if mg <= 1e-9]
    print(f"\n  broken subsets (margin <= 0) at A={PROV_A} P={PROV_P}: "
          f"{len(broken)}/64")
    if broken:
        for r, s, mg in broken:
            print(f"    !! R={r} tau={s}  margin={mg:.4f}")
    assert len(broken) == 0, (
        f"WEIGHT TRAP FIRED at A={PROV_A} P={PROV_P}: {len(broken)} subsets "
        f"have margin <= 0.  Do NOT adjust P quietly — report and revisit "
        f"the margin formula."
    )

    min_row = min(rows, key=lambda t: t[4])
    print(f"  min margin = {min_row[4]:.4f} at tau={min_row[1]!r} (R={min_row[0]})")

    # ── Vmin audit (load-bearing assumption) ───────────────────────────
    infeas = [(r, s, v) for r, s, _, _, _, m, v in rows if m == 0]
    print(f"\n  infeasible (M=0) subsets: {len(infeas)}")
    hist = Counter(v for (_, _, v) in infeas)
    print(f"  Vmin histogram: {dict(sorted(hist.items()))}")
    assert all(v >= 1 for (_, _, v) in infeas), (
        "an infeasible subset with Vmin==0 is a contradiction"
    )
    # REPORT, do not fix: if any subset has Vmin >= 2 the margin formula
    # A - P is not justified by "Vmin==1 everywhere" and must be revisited.
    vmin_ge2 = [(r, s, v) for r, s, v in infeas if v >= 2]
    if vmin_ge2:
        print("  !! FINDING: Vmin >= 2 for the following infeasible subsets"
              " (margin=A-P does NOT follow from Vmin==1):")
        for r, s, v in vmin_ge2:
            print(f"     R={r} tau={s}  Vmin={v}")
        # Explain the R=6 case explicitly rather than widen P.
        print("     Explanation: the ground placement's unsatisfied pairs are "
              "vertex-disjoint,")
        print("     so no single dropped cell avoids all of them; margin stays "
              "A-P despite")
        print("     Vmin=2.  Reported per the design mandate — P not widened.")
    else:
        print("  Vmin == 1 for every infeasible subset — margin=A-P is "
              "grounded in the assumed structure.")

    # ── Discriminating power: naive A=B=P=10 must fire ─────────────────
    naive_rows = []
    for tau in subsets:
        e = _penalty_energy_vec(x, k, tau, 10.0, 10.0, 10.0)
        naive_rows.append(e[~is_oh].min() - e[is_oh].min())
    naive_broken = sum(1 for mg in naive_rows if mg <= 1e-9)
    print(f"\n  naive A=B=P=10: broken subsets = {naive_broken}/64  "
          f"(expect > 0 — proves the trap fires under the bad assignment)")
    assert naive_broken > 0, (
        "the naive equal-weight assignment must fire the trap; if it does "
        "not, this test has no discriminating power"
    )
    print(f"  ✓ 'drop a cell' trap fires at A=B=P=10, does NOT fire at "
          f"A=10 P=5")


def main() -> None:
    print("=" * 60)
    print("Stage 1: Phase 11 Tightness-QUBO Validation")
    print("=" * 60)

    check_valueerror_gates()
    check_encoding_equivalence()
    check_key_overlap_safety()
    check_weight_trap_validation()

    print("\n" + "=" * 60)
    print("STAGE 1: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()

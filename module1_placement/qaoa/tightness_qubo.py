"""
Tightness-QUBO Model for Module 1 Placement
============================================

Builds the *penalty-form* QUBO used by the Phase 11 tightness study.

Why a separate module?
----------------------
``module1_placement.qaoa.one_hot_qubo`` builds the reward-form adjacency cost
(``H_adjacency`` with a *negative* ``PENALTY_C`` rewarding adjacent placements).
That form produces a silent boundary on the infeasible side: a placement that
satisfies *zero* required pairs scores the same cost as one that partially
satisfies, because the reward is earned only per satisfied pair and a total
failure earns nothing.  For measuring how *tightly* a QUBO encodes the
feasibility boundary we need a cost that *penalises unsatisfied pairs*:
``H_adjacency = P * x[ca,u] * x[cb,v]`` over the 26 non-equal, non-adjacent
ordered site pairs ``(u,v)``, with ``P > 0``.

Difference to ``build_qubo``
----------------------------
- ``PENALTY_C`` (a reward, ``< 0``) is *not* used.  The penalty weight is a
  free parameter ``P`` (> 0), named distinctly to avoid the sign-flip risk
  that would come from reusing ``C``.
- ``build_qubo`` iterates ``REQUIRED_ADJ_CELL_PAIRS x ADJACENCY_ORDERED_PAIRS``
  (reward for satisfying).  ``build_tightness_qubo`` iterates
  ``required_pairs x NONADJACENT_ORDERED_PAIRS`` (penalty for violating).
- The two forms differ by more than a global offset except at ``P = |C|``:
    reward form, on a one-hot placement satisfying ``k`` of ``R`` required
    pairs:  ``C * k``  (with a dropped ``C * R`` constant).
    penalty form, same placement:  ``P * (R - k)``.
  Dropping the shared ``P*R``/``C*R`` constant, the remaining difference is
  ``(C + P) * k``, which is zero only when ``P = |C|``.  At ``P = |C|`` the two
  agree on the one-hot subspace up to a constant shift of ``P*R``; off the
  one-hot subspace they are NOT an offset of one another (a dropped cell
  forfeits the entire adjacency term in the penalty form).

Site topology and weights follow ``one_hot_qubo`` exactly for the shared
pieces (``H_onehot``, ``H_collision``); only the adjacency block changes.

**The ``u == v`` exclusion matters**: the adjacency block iterates only the
ordered site pairs with ``u != v`` that are *not* Manhattan-adjacent (there
are 26 of them).  If ``u == v`` were included, the quadratic keys
``{(ca,u),(cb,u)}`` would collide with ``H_collision``'s keys
``{(ca,s),(cb,s)}`` (both cells at the *same* site ``s``), writing ``P`` onto
``H_collision``'s existing coefficient instead of adding a fresh term — a
silent corruption of the collision penalty.  Excluding ``u == v`` keeps every
adjacency key disjoint from every ``H_collision`` key.
"""

from __future__ import annotations

from typing import Dict, Tuple, FrozenSet, Sequence


# ── Constants (shared with one_hot_qubo) ────────────────────────────────

NUM_CELLS = 4
NUM_SITES = 7

# Site topology, identical to module1_placement.classical_baseline and
# module1_placement.placement_oracle.
SITE_COORDS: Dict[int, Tuple[int, int]] = {
    0: (0, 0),
    1: (0, 1),
    2: (0, 2),
    3: (0, 3),
    4: (1, 0),
    5: (1, 1),
    6: (1, 2),
}

# Manhattan-adjacent unordered site pairs.
ADJACENCY_PAIRS: frozenset = frozenset()
_adj_list = []
for _sa in range(NUM_SITES):
    for _sb in range(_sa + 1, NUM_SITES):
        _ra, _ca = SITE_COORDS[_sa]
        _rb, _cb = SITE_COORDS[_sb]
        if abs(_ra - _rb) + abs(_ca - _cb) == 1:
            _adj_list.append(frozenset({_sa, _sb}))
ADJACENCY_PAIRS = frozenset(_adj_list)
del _adj_list, _sa, _sb, _ra, _ca, _rb, _cb

# Ordered pairs (u, v) with u != v that are NOT Manhattan-adjacent.
#   - `u != v` : the required exclusion — keeps adjacency keys disjoint from
#                H_collision's same-site keys.
#   - `not adjacent`: these are exactly the (u, v) pairs whose product
#                x[cell_a,u] * x[cell_b,v] means "required pair (cell_a,cell_b)
#                is NOT placed on adjacent sites", i.e. a violation.
ADJACENCY_ORDERED_PAIRS: frozenset = frozenset()
_ordered = []
for _edge in ADJACENCY_PAIRS:
    _a, _b = sorted(_edge)
    _ordered.append((_a, _b))
    _ordered.append((_b, _a))
ADJACENCY_ORDERED_PAIRS = frozenset(_ordered)
del _ordered, _edge, _a, _b

NONADJACENT_ORDERED_PAIRS: frozenset = frozenset(
    (u, v)
    for u in range(NUM_SITES)
    for v in range(NUM_SITES)
    if u != v and frozenset({u, v}) not in ADJACENCY_PAIRS
)
# 26 = 7*6 - 2*8 = 42 - 16 = 7 sites * their 6 partners, minus the 16 directed
# adjacent edges (8 undirected x 2 directions).
assert len(NONADJACENT_ORDERED_PAIRS) == 26, len(NONADJACENT_ORDERED_PAIRS)

# All 6 unordered cell pairs, for the collision term.
ALL_CELL_PAIRS = [
    (ci, cj) for ci in range(NUM_CELLS) for cj in range(ci + 1, NUM_CELLS)
]


# ── Variable naming (same as one_hot_qubo) ──────────────────────────────

Var = Tuple[int, int]              # (cell, site)
QUBOKey = FrozenSet[Var]
QUBODict = Dict[QUBOKey, float]


def _add_to_qubo(qubo: QUBODict, key: QUBOKey, value: float) -> None:
    """Accumulate a coefficient into the QUBO dict."""
    if key in qubo:
        qubo[key] += value
    else:
        qubo[key] = value


# ── QUBO builder (penalty form) ─────────────────────────────────────────

def build_tightness_qubo(
    required_pairs: Sequence[Tuple[int, int]],
    A: float = 10.0,
    B: float = 10.0,
    P: float = 5.0,
) -> QUBODict:
    """Build the penalty-form QUBO for Module 1 placement.

    Parameters
    ----------
    required_pairs : list of (cell_a, cell_b)
        The set ``tau`` of cell pairs whose adjacency is required.  Each pair
        is a 2-tuple ``(cell_a, cell_b)`` with ``cell_a != cell_b``.  The
        empty list means "no adjacency required".
    A : float
        One-hot penalty weight (each cell must occupy exactly one site).
    B : float
        Collision penalty weight (two cells must not occupy the same site).
    P : float
        Adjacency-violation penalty.  ``P`` is the *penalty* for a required
        pair left unsatisfied.  Must be ``> 0``.

    Returns
    -------
    QUBODict
        Mapping ``frozenset`` -> ``float`` coefficient, same shape as
        ``one_hot_qubo.build_qubo``.  Linear keys have length 1; quadratic
        keys have length 2; no key has length > 2.

    Raises
    ------
    ValueError
        If ``P <= 0``, or if ``required_pairs`` contains a malformed or
        out-of-range cell pair.
    """
    if P <= 0:
        raise ValueError(f"P must be > 0, got P={P!r}")

    for (ca, cb) in required_pairs:
        for c in (ca, cb):
            if not isinstance(c, int) or not (0 <= c < NUM_CELLS):
                raise ValueError(
                    f"cell index {c!r} out of range [0, {NUM_CELLS})"
                )
        if ca == cb:
            raise ValueError(
                f"required pair must have distinct cells, got {(ca, cb)!r}"
            )
    if len(required_pairs) != len(set(required_pairs)):
        raise ValueError("required_pairs must not contain duplicates")

    qubo: QUBODict = {}

    # ── H_onehot ─────────────────────────────────────────────────────
    # A * (sum_s x[c,s] - 1)^2  ->  linear -A, quadratic +2A (constant +1
    # dropped, as in one_hot_qubo).  Same keys and coefficients as build_qubo.
    for c in range(NUM_CELLS):
        for s in range(NUM_SITES):
            var_s: Var = (c, s)
            _add_to_qubo(qubo, frozenset({var_s}), A * (-1.0))
            for t in range(s + 1, NUM_SITES):
                var_t: Var = (c, t)
                _add_to_qubo(qubo, frozenset({var_s, var_t}), A * 2.0)

    # ── H_collision ──────────────────────────────────────────────────
    # B * x[i,s] * x[j,s] over all cell pairs and all sites.
    for (ci, cj) in ALL_CELL_PAIRS:
        for s in range(NUM_SITES):
            var_i: Var = (ci, s)
            var_j: Var = (cj, s)
            _add_to_qubo(qubo, frozenset({var_i, var_j}), B * 1.0)

    # ── H_adjacency (penalty form) ───────────────────────────────────
    # For each required pair (ca, cb) and each non-adjacent ordered site pair
    # (u, v) with u != v, penalise the placement ca->u AND cb->v:
    #   P * x[ca,u] * x[cb,v]
    # (u,v) non-adjacent means this product contributes exactly when the
    # required pair is NOT satisfied.  P > 0 makes non-satisfaction costly.
    for (cell_a, cell_b) in required_pairs:
        for (site_a, site_b) in NONADJACENT_ORDERED_PAIRS:
            var_a: Var = (cell_a, site_a)
            var_b: Var = (cell_b, site_b)
            _add_to_qubo(qubo, frozenset({var_a, var_b}), P * 1.0)

    return qubo


# ── Reward-form reference (private, test-only) ──────────────────────────
#
# Reproduces ``one_hot_qubo.build_qubo`` bit-for-bit for the *given*
# ``required_pairs``, so the encoding-equivalence check can assert that the
# penalty form collapses onto the reward form on the one-hot subspace.
# Kept private and out of the public API on purpose: it exists only to be
# called by the test module, not to be a ``form=`` toggle on the public
# builder (a dual-form public API invites accidental silent use, and the
# reward form is precisely the thing the tightness study is moving away from).

_REWARD_C = -2.0  # matches one_hot_qubo.PENALTY_C


def _build_reward_form_reference(
    required_pairs: Sequence[Tuple[int, int]],
    A: float = 10.0,
    B: float = 10.0,
    C: float = _REWARD_C,
) -> QUBODict:
    """Reproduce ``one_hot_qubo.build_qubo`` for ``required_pairs``.

    Used only by the test for the encoding-equivalence cross-check.  Uses the
    *reward* adjacency term ``C * x[ca,u] * x[cb,v]`` over the adjacent
    ordered site pairs, with ``C < 0`` (reward for satisfying).
    """
    if C >= 0:
        raise ValueError(f"C must be < 0 (reward), got C={C!r}")

    qubo: QUBODict = {}

    for c in range(NUM_CELLS):
        for s in range(NUM_SITES):
            var_s: Var = (c, s)
            _add_to_qubo(qubo, frozenset({var_s}), A * (-1.0))
            for t in range(s + 1, NUM_SITES):
                var_t: Var = (c, t)
                _add_to_qubo(qubo, frozenset({var_s, var_t}), A * 2.0)

    for (ci, cj) in ALL_CELL_PAIRS:
        for s in range(NUM_SITES):
            var_i: Var = (ci, s)
            var_j: Var = (cj, s)
            _add_to_qubo(qubo, frozenset({var_i, var_j}), B * 1.0)

    for (cell_a, cell_b) in required_pairs:
        for (site_a, site_b) in ADJACENCY_ORDERED_PAIRS:
            var_a: Var = (cell_a, site_a)
            var_b: Var = (cell_b, site_b)
            _add_to_qubo(qubo, frozenset({var_a, var_b}), C * 1.0)

    return qubo


# ── Energy evaluator (shared) ──────────────────────────────────────────

def qubo_energy(qubo_dict: QUBODict, assignment: Dict[Var, int]) -> float:
    """Evaluate a QUBO energy for a concrete ``(cell, site) -> {0,1}`` map.

    Mirrors ``one_hot_qubo.qubo_energy``.
    """
    energy = 0.0
    for key, coeff in qubo_dict.items():
        variables = list(key)
        if len(variables) == 1:
            energy += coeff * assignment[variables[0]]
        elif len(variables) == 2:
            energy += coeff * assignment[variables[0]] * assignment[variables[1]]
        else:
            raise ValueError(
                f"QUBO key has {len(variables)} variables "
                f"(expected 1 or 2): {key}"
            )
    return energy

"""
Lightweight Boundary-Case Toy Builder
=======================================

Generalised toy QUBO builder and QAOA circuit/objective functions for
exploring boundary cases at reduced scale.

Demonstrates that QAOA's cost landscape stays well-defined and
optimizable even when the underlying classical problem has ZERO
fully-valid solutions (pigeonhole-guaranteed infeasibility) — in contrast
to Grover's iteration formula becoming undefined (division by zero) at
its own M=0 boundary.

**This is a qualitative proof-of-concept at reduced scale, NOT a
numerically-comparable data point against the full 28-qubit Stage 3c/
Part A results.**

Functions
---------
- ``build_toy_qubo(num_cells, num_sites)`` — parameterised QUBO builder
- ``enumerate_toy_valid_placements(num_cells, num_sites)`` — brute-force
  valid placement enumeration
- ``build_toy_qaoa_circuit()`` — generalised toy QAOA circuit
- ``toy_decode_assignment()`` — bitstring → assignment decoder
- ``toy_expected_energy()`` — count-weighted average energy
- ``run_toy_sampled()`` — circuit execution with GPU→CPU fallback
"""

from __future__ import annotations

import itertools
from typing import Dict, Tuple, FrozenSet

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator, AerError

from module1_placement.qaoa.one_hot_qubo import (
    SITE_COORDS,
    PENALTY_A,
    PENALTY_B,
    PENALTY_C,
    QUBODict,
    qubo_energy,
)


Var = Tuple[int, int]  # (cell, site)


def _add_to_qubo(qubo: QUBODict, key: FrozenSet[Var], value: float) -> None:
    """Accumulate a coefficient into the QUBO dict."""
    if key in qubo:
        qubo[key] += value
    else:
        qubo[key] = value


def _toy_qubo_to_ising(
    qubo: QUBODict, num_sites: int,
) -> tuple[dict[int, float], dict[tuple[int, int], float]]:
    """Convert a toy QUBO dict to Ising coefficients.

    Same algebraic conversion as ``qaoa_circuit._qubo_to_ising()``
    (x_i = (1 − Z_i)/2), but uses the toy qubit mapping
    ``qubit_index = cell * num_sites + site`` instead of the hardcoded
    ``variable_to_qubit_index()`` which uses NUM_SITES=7.

    We cannot reuse ``_qubo_to_ising()`` from ``qaoa_circuit.py`` because
    it calls ``variable_to_qubit_index(cell, site)`` which maps via
    ``cell * 7 + site``, producing qubit indices beyond the toy circuit's
    range for num_sites != 7.

    Parameters
    ----------
    qubo : QUBODict
    num_sites : int
        Number of sites in the toy problem (for qubit index mapping).

    Returns
    -------
    h_ising : dict[int, float]
    J_ising : dict[tuple[int, int], float]
    """
    h_ising: dict[int, float] = {}
    J_ising: dict[tuple[int, int], float] = {}

    def _accum_h(qubit: int, value: float) -> None:
        h_ising[qubit] = h_ising.get(qubit, 0.0) + value

    def _accum_J(qi: int, qj: int, value: float) -> None:
        key = (min(qi, qj), max(qi, qj))
        J_ising[key] = J_ising.get(key, 0.0) + value

    for key, coeff in qubo.items():
        vars_in_key = list(key)
        if len(vars_in_key) == 1:
            (cell, site) = vars_in_key[0]
            qi = cell * num_sites + site
            _accum_h(qi, -coeff / 2.0)
        elif len(vars_in_key) == 2:
            (cell_a, site_a) = vars_in_key[0]
            (cell_b, site_b) = vars_in_key[1]
            qi = cell_a * num_sites + site_a
            qj = cell_b * num_sites + site_b
            _accum_h(qi, -coeff / 4.0)
            _accum_h(qj, -coeff / 4.0)
            _accum_J(qi, qj, coeff / 4.0)
        else:
            raise ValueError(
                f"QUBO key has {len(vars_in_key)} variables (expected 1 or 2): {key}"
            )

    return h_ising, J_ising


def build_toy_qubo(num_cells: int, num_sites: int) -> QUBODict:
    """Build a generalised toy QUBO for num_cells cells on num_sites sites.

    Follows the SAME H_onehot + H_collision + H_adjacency structure as
    ``one_hot_qubo.build_qubo()``, parameterised by num_cells/num_sites.

    Required adjacency constraint: always just cell pair (0, 1) for this
    toy builder.

    Site adjacency: derived from ``one_hot_qubo.SITE_COORDS`` restricted
    to site indices < num_sites, using Manhattan distance == 1.

    Uses the SAME PENALTY_A/B/C from one_hot_qubo.py.

    Parameters
    ----------
    num_cells : int
        Number of cells (e.g. 3).
    num_sites : int
        Number of sites (e.g. 2 or 3). Must be ≤ len(SITE_COORDS).

    Returns
    -------
    QUBODict
        QUBO dict in the same format as ``one_hot_qubo.build_qubo()``.
    """
    assert num_sites <= len(SITE_COORDS), (
        f"num_sites={num_sites} exceeds available SITE_COORDS ({len(SITE_COORDS)})"
    )

    A = PENALTY_A
    B = PENALTY_B
    C = PENALTY_C

    qubo: QUBODict = {}

    # ── H_onehot ─────────────────────────────────────────────────────
    # Same algebraic expansion as one_hot_qubo.py:
    #   Linear:    A * (-1) * x[c,s]          for each s
    #   Quadratic: A * (+2) * x[c,s]*x[c,t]   for each s < t
    for c in range(num_cells):
        for s in range(num_sites):
            var_s: Var = (c, s)
            _add_to_qubo(qubo, frozenset({var_s}), A * (-1.0))

            for t in range(s + 1, num_sites):
                var_t: Var = (c, t)
                _add_to_qubo(qubo, frozenset({var_s, var_t}), A * 2.0)

    # ── H_collision ──────────────────────────────────────────────────
    # For each pair of cells and each site, penalise both at same site.
    all_cell_pairs = [
        (ci, cj) for ci in range(num_cells) for cj in range(ci + 1, num_cells)
    ]
    for (ci, cj) in all_cell_pairs:
        for s in range(num_sites):
            var_i: Var = (ci, s)
            var_j: Var = (cj, s)
            _add_to_qubo(qubo, frozenset({var_i, var_j}), B * 1.0)

    # ── H_adjacency ──────────────────────────────────────────────────
    # Required adjacency: only cell pair (0, 1) for this toy builder.
    # Site adjacency: Manhattan distance == 1 from SITE_COORDS,
    # restricted to site indices < num_sites.
    required_adj_cell_pairs = [(0, 1)]

    # Compute ordered adjacency pairs for the restricted site set
    adj_ordered_pairs = []
    for sa in range(num_sites):
        for sb in range(num_sites):
            if sa == sb:
                continue
            ra, ca = SITE_COORDS[sa]
            rb, cb = SITE_COORDS[sb]
            if abs(ra - rb) + abs(ca - cb) == 1:
                adj_ordered_pairs.append((sa, sb))

    for (cell_a, cell_b) in required_adj_cell_pairs:
        for (site_a, site_b) in adj_ordered_pairs:
            var_a: Var = (cell_a, site_a)
            var_b: Var = (cell_b, site_b)
            _add_to_qubo(qubo, frozenset({var_a, var_b}), C * 1.0)

    return qubo


def enumerate_toy_valid_placements(
    num_cells: int, num_sites: int,
) -> list[tuple]:
    """Brute-force enumerate all valid placements (no collision, cell0-cell1
    adjacent) for the toy problem.

    Mirrors the pattern from ``classical_baseline.py``.

    Parameters
    ----------
    num_cells : int
    num_sites : int

    Returns
    -------
    list[tuple]
        Each tuple is (site_for_cell_0, site_for_cell_1, ...).
    """
    # Compute adjacency edges for restricted site set
    adj_edges = set()
    for sa in range(num_sites):
        for sb in range(num_sites):
            if sa == sb:
                continue
            ra, ca = SITE_COORDS[sa]
            rb, cb = SITE_COORDS[sb]
            if abs(ra - rb) + abs(ca - cb) == 1:
                adj_edges.add((sa, sb))

    valid = []
    for combo in itertools.product(range(num_sites), repeat=num_cells):
        # Check no collision: all sites pairwise distinct
        if len(set(combo)) != num_cells:
            continue
        # Check cell0-cell1 adjacent
        if (combo[0], combo[1]) not in adj_edges:
            continue
        valid.append(combo)

    return valid


def _one_hot_assignment_toy(
    placement: tuple, num_cells: int, num_sites: int,
) -> Dict[Var, int]:
    """Convert a placement tuple to a full one-hot assignment dict."""
    assignment: Dict[Var, int] = {}
    for cell in range(num_cells):
        for site in range(num_sites):
            assignment[(cell, site)] = 1 if site == placement[cell] else 0
    return assignment


# ── Toy QAOA circuit and objective ───────────────────────────────────────
# Generalised from Stage 3b's _build_toy_qaoa_circuit, adapted to
# num_cells * num_sites qubits.  Uses _toy_qubo_to_ising() (defined
# above) instead of _qubo_to_ising() from qaoa_circuit.py, because the
# latter calls variable_to_qubit_index() which is hardcoded to NUM_SITES=7.


def build_toy_qaoa_circuit(
    toy_qubo: QUBODict,
    gammas: list[float],
    betas: list[float],
    n_qubits: int,
    num_sites: int,
) -> QuantumCircuit:
    """Build a generalised toy QAOA circuit.

    Supports arbitrary p (multiple layers) via gammas/betas lists.

    Structure per layer: H → [CostUnitary(gamma_k) → Mixer(beta_k)] × p → Measure

    Parameters
    ----------
    toy_qubo : QUBODict
    gammas : list[float]
        Cost-layer angles, one per layer.
    betas : list[float]
        Mixer-layer angles, one per layer.
    n_qubits : int
        Number of qubits in the circuit.
    num_sites : int
        Number of sites (for the toy qubit index mapping).

    Returns
    -------
    QuantumCircuit
    """
    p = len(gammas)
    assert len(betas) == p

    h_ising, J_ising = _toy_qubo_to_ising(toy_qubo, num_sites)

    qc = QuantumCircuit(n_qubits, n_qubits, name="ToyQAOA")

    # Uniform superposition
    for i in range(n_qubits):
        qc.h(i)

    for k in range(p):
        gamma = gammas[k]
        beta = betas[k]

        # Cost unitary: single-qubit RZ gates
        for qubit, h in sorted(h_ising.items()):
            angle = 2.0 * gamma * h
            if abs(angle) > 1e-15:
                qc.rz(angle, qubit)

        # Cost unitary: ZZ interaction gates (CX-RZ-CX)
        for (qi, qj), J in sorted(J_ising.items()):
            angle = 2.0 * gamma * J
            if abs(angle) > 1e-15:
                qc.cx(qi, qj)
                qc.rz(angle, qj)
                qc.cx(qi, qj)

        # Mixer unitary: RX on each qubit
        for i in range(n_qubits):
            qc.rx(2.0 * beta, i)

    # Measurement
    qc.measure(range(n_qubits), range(n_qubits))

    return qc


def toy_decode_assignment(
    bitstring: str, num_cells: int, num_sites: int,
) -> Dict[Var, int]:
    """Decode a Qiskit bitstring to a (cell,site)->int assignment.

    Generalised from Stage 3b's _toy_decode_assignment.
    Qubit mapping: qubit_index = cell * num_sites + site.
    Qiskit convention: rightmost char = qubit 0.
    """
    n = len(bitstring)
    assignment: Dict[Var, int] = {}
    for qubit_idx in range(n):
        char = bitstring[n - 1 - qubit_idx]
        cell = qubit_idx // num_sites
        site = qubit_idx % num_sites
        assignment[(cell, site)] = int(char)
    return assignment


def toy_expected_energy(
    toy_qubo: QUBODict, counts: dict, num_cells: int, num_sites: int,
) -> float:
    """Count-weighted average QUBO energy for a toy case."""
    total = sum(counts.values())
    weighted = 0.0
    for bs, count in counts.items():
        assignment = toy_decode_assignment(bs, num_cells, num_sites)
        energy = qubo_energy(toy_qubo, assignment)
        weighted += count * energy
    return weighted / total


def run_toy_sampled(
    toy_qubo: QUBODict,
    gammas: list[float],
    betas: list[float],
    n_qubits: int,
    num_sites: int,
    n_shots: int,
    seed_simulator: int,
) -> dict:
    """Run a toy QAOA circuit and return counts.

    GPU→CPU fallback pattern mirrored from grover_utils.run_circuit():
    try wraps sim.run(), catches (AerError, RuntimeError).
    """
    qc = build_toy_qaoa_circuit(toy_qubo, gammas, betas, n_qubits, num_sites)
    try:
        sim = AerSimulator(method="statevector", device="GPU")
        transpiled = transpile(qc, sim)
        result = sim.run(
            transpiled, shots=n_shots, seed_simulator=seed_simulator
        ).result()
        return result.get_counts()
    except (AerError, RuntimeError) as exc:
        print(f"  (GPU unavailable ({exc}), falling back to CPU)")
        sim_cpu = AerSimulator(method="statevector", device="CPU")
        transpiled = transpile(qc, sim_cpu)
        result = sim_cpu.run(
            transpiled, shots=n_shots, seed_simulator=seed_simulator
        ).result()
        return result.get_counts()


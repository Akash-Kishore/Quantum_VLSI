"""
QAOA Objective Functions — Shot-Based Sampling
================================================

Provides the core objective-evaluation machinery for QAOA optimization:

- ``decode_measurement_to_assignment()`` — converts a Qiskit measurement
  bitstring into a full (cell, site) → {0, 1} one-hot assignment dict.
- ``expected_qubo_energy()`` — count-weighted average QUBO energy across
  all observed bitstrings (shot-based expectation, NO statevector).
- ``run_qaoa_sampled()`` — builds and runs the QAOA circuit with the
  GPU→CPU fallback pattern from ``grover_utils.run_circuit()``.

**Design rationale**: materialising the full 28-qubit statevector (~4.3 GB)
on every optimizer iteration is an OOM risk.  All energy evaluation in
this module uses shot-based sampling instead.
"""

from __future__ import annotations

from typing import Dict

from qiskit import transpile
from qiskit_aer import AerSimulator, AerError

from module1_placement.qaoa.one_hot_qubo import (
    QUBODict,
    qubo_energy,
    NUM_CELLS,
    NUM_SITES,
)
from module1_placement.qaoa.qubit_mapping import (
    qubit_index_to_variable,
    TOTAL_QUBITS,
)
from module1_placement.qaoa.qaoa_circuit import build_qaoa_circuit


def decode_measurement_to_assignment(
    bitstring: str,
) -> Dict[tuple[int, int], int]:
    """Convert a TOTAL_QUBITS-length Qiskit measurement bitstring to
    a full one-hot assignment dict keyed by (cell, site).

    Qiskit bitstring convention: rightmost character = qubit 0.
    Every bit position is decoded via ``qubit_index_to_variable()`` —
    no inline indexing arithmetic, matching the project's convention
    stated in ``qubit_mapping.py``'s docstring.

    Parameters
    ----------
    bitstring : str
        A ``TOTAL_QUBITS``-character string of '0's and '1's from
        a Qiskit measurement result.

    Returns
    -------
    dict[(cell, site), int]
        28-entry dict mapping every (cell, site) variable to 0 or 1.
    """
    n = len(bitstring)
    assignment: Dict[tuple[int, int], int] = {}

    for qubit_idx in range(n):
        # Qiskit convention: rightmost character = qubit 0
        char = bitstring[n - 1 - qubit_idx]
        cell, site = qubit_index_to_variable(qubit_idx)
        assignment[(cell, site)] = int(char)

    return assignment


def expected_qubo_energy(
    qubo: QUBODict,
    counts: Dict[str, int],
) -> float:
    """Compute the count-weighted average QUBO energy from measurement counts.

    For each observed bitstring, decodes it to a (cell, site) assignment,
    evaluates its QUBO energy via ``qubo_energy()`` from
    ``one_hot_qubo.py``, and returns the shot-weighted average.

    Parameters
    ----------
    qubo : QUBODict
        QUBO dict as returned by ``build_qubo()``.
    counts : dict[str, int]
        Measurement counts from an AerSimulator run, e.g.
        ``{"0000...0": 512, "0000...1": 512}``.

    Returns
    -------
    float
        The expected (count-weighted average) QUBO energy.
    """
    total_shots = sum(counts.values())
    weighted_energy = 0.0

    for bitstring, count in counts.items():
        assignment = decode_measurement_to_assignment(bitstring)
        energy = qubo_energy(qubo, assignment)
        weighted_energy += count * energy

    return weighted_energy / total_shots


def run_qaoa_sampled(
    qubo: QUBODict,
    gammas: list[float],
    betas: list[float],
    n_shots: int,
    seed_simulator: int,
    n_qubits: int = TOTAL_QUBITS,
) -> Dict[str, int]:
    """Build and run the QAOA circuit, returning raw measurement counts.

    Uses the GPU→CPU fallback pattern mirrored from
    ``grover_utils.run_circuit()``: the try block wraps the actual
    ``sim.run(...)`` call (not just the constructor), and catches
    ``(AerError, RuntimeError)`` — constructing an ``AerSimulator``
    with ``device="GPU"`` never raises even with no GPU present; the
    real failure only surfaces at ``.run()`` as a plain ``RuntimeError``.

    Parameters
    ----------
    qubo : QUBODict
        QUBO dict from ``build_qubo()``.
    gammas : list[float]
        Cost-layer angles, one per QAOA layer.
    betas : list[float]
        Mixer-layer angles, one per QAOA layer.
    n_shots : int
        Number of measurement shots.
    seed_simulator : int
        Seed for the AerSimulator RNG (for reproducibility).
    n_qubits : int
        Number of qubits (default ``TOTAL_QUBITS`` = 28).

    Returns
    -------
    dict[str, int]
        Measurement counts, e.g. ``{"0000...0": 512, "0000...1": 512}``.
    """
    qc = build_qaoa_circuit(qubo, gammas, betas, n_qubits)

    try:
        sim = AerSimulator(method="statevector", device="GPU")
        transpiled = transpile(qc, sim)
        result = sim.run(
            transpiled, shots=n_shots, seed_simulator=seed_simulator
        ).result()
        return result.get_counts()
    except (AerError, RuntimeError) as exc:
        print(
            f"[qaoa_objective] GPU unavailable ({exc}), falling back to CPU."
        )
        sim_cpu = AerSimulator(method="statevector", device="CPU")
        transpiled = transpile(qc, sim_cpu)
        result = sim_cpu.run(
            transpiled, shots=n_shots, seed_simulator=seed_simulator
        ).result()
        return result.get_counts()

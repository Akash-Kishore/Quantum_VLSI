"""
Stage 3b — Toy 2-Qubit Optimizer Sanity Check
================================================

Isolates optimizer wiring correctness from 28-qubit scale by running
COBYLA over a toy 2-qubit circuit, mirroring Stage 2c's toy-QUBO pattern.

Toy QUBO: {frozenset({(0,0)}): 3.0, frozenset({(0,0),(0,1)}): 5.0}
  → H_QUBO = 3*x_0 + 5*x_0*x_1
  → minimum at x_0=0 (energy=0), achieved at both (0,0) and (0,1).

The test runs COBYLA from a deliberately bad initial guess and asserts
the optimizer improves the objective value toward 0.0.

Uses plain ``assert`` in ``main()``.
"""

from __future__ import annotations

import sys
import os

import numpy as np
import scipy.optimize

# ── Path setup ───────────────────────────────────────────────────────────
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator, AerError

from module1_placement.qaoa.one_hot_qubo import QUBODict, qubo_energy
from module1_placement.qaoa.qaoa_circuit import _qubo_to_ising


# ── Toy 2-qubit circuit builder ─────────────────────────────────────────
# This is a standalone toy circuit for this test ONLY.  We do NOT modify
# build_cost_unitary/build_qaoa_circuit (hardcoded to TOTAL_QUBITS=28 by
# Stage 2's spec).  Reuses _qubo_to_ising() from qaoa_circuit.py for the
# Ising coefficients — does not reimplement that conversion.


def _build_toy_qaoa_circuit(
    toy_qubo: QUBODict,
    gamma: float,
    beta: float,
) -> QuantumCircuit:
    """Build a 2-qubit p=1 QAOA circuit for the toy QUBO.

    Structure: H-H → CostUnitary(gamma) → Mixer(beta) → Measure

    Reuses _qubo_to_ising() for the QUBO→Ising conversion.
    Gate pattern: RZ on each qubit + CX-RZ-CX for ZZ terms + RX-RX mixer,
    same as Stage 2c already validated.
    """
    h_ising, J_ising = _qubo_to_ising(toy_qubo)

    qc = QuantumCircuit(2, 2, name="ToyQAOA")

    # Uniform superposition
    qc.h(0)
    qc.h(1)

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
    qc.rx(2.0 * beta, 0)
    qc.rx(2.0 * beta, 1)

    # Measurement
    qc.measure([0, 1], [0, 1])

    return qc


def _toy_decode_assignment(bitstring: str) -> dict:
    """Decode a 2-bit Qiskit bitstring to a (cell,site)->int assignment.

    Only 2 variables: (0,0) → qubit 0, (0,1) → qubit 1.
    Qiskit convention: rightmost char = qubit 0.
    """
    assignment = {}
    # qubit 0 = rightmost char
    assignment[(0, 0)] = int(bitstring[1])  # qubit 0
    assignment[(0, 1)] = int(bitstring[0])  # qubit 1
    return assignment


def _toy_expected_energy(toy_qubo: QUBODict, counts: dict) -> float:
    """Count-weighted average QUBO energy for the toy 2-qubit case."""
    total = sum(counts.values())
    weighted = 0.0
    for bs, count in counts.items():
        assignment = _toy_decode_assignment(bs)
        energy = qubo_energy(toy_qubo, assignment)
        weighted += count * energy
    return weighted / total


def _run_toy_sampled(
    toy_qubo: QUBODict,
    gamma: float,
    beta: float,
    n_shots: int,
    seed_simulator: int,
) -> dict:
    """Run the toy 2-qubit QAOA circuit and return counts.

    GPU→CPU fallback pattern mirrored from grover_utils.run_circuit().
    """
    qc = _build_toy_qaoa_circuit(toy_qubo, gamma, beta)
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


def main() -> None:
    print("=" * 60)
    print("Stage 3b: Toy 2-Qubit Optimizer Sanity Check")
    print("=" * 60)

    # The exact toy QUBO from Stage 2c
    var_0 = (0, 0)  # qubit 0
    var_1 = (0, 1)  # qubit 1
    toy_qubo: QUBODict = {
        frozenset({var_0}): 3.0,           # 3 * x_0
        frozenset({var_0, var_1}): 5.0,    # 5 * x_0 * x_1
    }

    # QUBO energies:
    #   (x0,x1) = (0,0) → 0   (minimum)
    #   (x0,x1) = (0,1) → 0   (minimum)
    #   (x0,x1) = (1,0) → 3
    #   (x0,x1) = (1,1) → 8

    base_seed = 42
    n_shots = 2048
    call_counter = [0]

    # ── Evaluate at deliberately bad initial guess ───────────────────
    # gamma=3.0, beta=2.5 — chosen to NOT already be near a good optimum
    bad_gamma = 3.0
    bad_beta = 2.5
    bad_counts = _run_toy_sampled(toy_qubo, bad_gamma, bad_beta, n_shots, base_seed)
    initial_energy = _toy_expected_energy(toy_qubo, bad_counts)
    print(f"\n  Initial guess: gamma={bad_gamma}, beta={bad_beta}")
    print(f"  Initial energy (shot-based): {initial_energy:.4f}")

    # ── Run COBYLA optimisation ──────────────────────────────────────
    def _objective(params: np.ndarray) -> float:
        call_counter[0] += 1
        seed = base_seed + call_counter[0]
        gamma_val, beta_val = float(params[0]), float(params[1])
        counts = _run_toy_sampled(toy_qubo, gamma_val, beta_val, n_shots, seed)
        return _toy_expected_energy(toy_qubo, counts)

    initial_params = np.array([bad_gamma, bad_beta])

    print("\n  Running COBYLA optimisation...")
    result = scipy.optimize.minimize(
        _objective,
        initial_params,
        method="COBYLA",
        options={"maxiter": 100},
    )

    print(f"\n  Optimisation result:")
    print(f"    nfev:     {result.nfev}")
    print(f"    fun:      {result.fun:.4f}")
    print(f"    x:        {result.x}")
    print(f"    success:  {result.success}")
    print(f"    message:  {result.message}")

    # ── Assertions ───────────────────────────────────────────────────
    # The optimizer's final objective should be closer to 0.0 (true
    # minimum) than the initial guess's objective.
    #
    # We do NOT assert exact convergence to 0.0: shot noise and p=1
    # expressivity limits mean exact convergence isn't guaranteed for
    # this toy case.  The key test is that the optimizer IMPROVED on
    # the starting point.
    print(f"\n  Initial energy: {initial_energy:.4f}")
    print(f"  Final energy:   {result.fun:.4f}")
    print(f"  True minimum:   0.0")

    assert result.fun < 2.0, (
        f"Final objective {result.fun:.4f} is too high — expected < 2.0. "
        f"The optimizer should bring the energy closer to the true minimum "
        f"of 0.0 from the initial guess of {initial_energy:.4f}."
    )
    print("  ✓ Final energy < 2.0 threshold")

    assert result.fun < initial_energy, (
        f"Optimizer did NOT improve: final {result.fun:.4f} >= "
        f"initial {initial_energy:.4f}"
    )
    print("  ✓ Optimizer improved on starting point")

    print("\n" + "=" * 60)
    print("STAGE 3b: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()

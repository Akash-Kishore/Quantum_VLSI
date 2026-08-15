"""
QAOA Classical Optimizer Loop
==============================

Wraps the shot-based QAOA objective from ``qaoa_objective.py`` into a
``scipy.optimize.minimize`` (COBYLA) loop for variational parameter
optimisation.

- ``objective_function()`` — single evaluation: unpack params → run
  sampled QAOA → return expected QUBO energy.
- ``run_qaoa_optimization()`` — full COBYLA loop with reproducible
  seeding, progress logging, and initial parameter generation.

**Seeding**: each ``run_qaoa_sampled()`` call receives a distinct
``seed_simulator = base_seed + call_count`` where ``call_count`` is an
incrementing integer, ensuring end-to-end reproducibility across
separate script invocations while still varying shot noise between
evaluations.
"""

from __future__ import annotations

import numpy as np
import scipy.optimize

from module1_placement.qaoa.one_hot_qubo import QUBODict
from module1_placement.qaoa.qubit_mapping import TOTAL_QUBITS
from module1_placement.qaoa.qaoa_objective import (
    expected_qubo_energy,
    run_qaoa_sampled,
)


def objective_function(
    params: np.ndarray,
    qubo: QUBODict,
    p: int,
    n_shots: int,
    base_seed: int,
    call_counter: list[int],
) -> float:
    """Evaluate the QAOA objective at the given parameter vector.

    Unpacks ``params`` into ``gammas = params[:p]`` and
    ``betas = params[p:]``, runs the circuit via ``run_qaoa_sampled()``,
    and returns the count-weighted expected QUBO energy.

    No sign flip is needed — lower QUBO energy already means better
    placement, consistent with Stage 1's convention.
    ``scipy.optimize.minimize`` minimises directly.

    Parameters
    ----------
    params : np.ndarray
        Concatenated [gammas..., betas...], length 2*p.
    qubo : QUBODict
        QUBO dict from ``build_qubo()``.
    p : int
        Number of QAOA layers.
    n_shots : int
        Number of measurement shots per evaluation.
    base_seed : int
        Base seed for reproducible shot noise.
    call_counter : list[int]
        Single-element mutable list ``[count]`` used as an incrementing
        counter.  Updated in-place: ``call_counter[0] += 1`` each call.

    Returns
    -------
    float
        Expected QUBO energy (to be minimised).
    """
    call_counter[0] += 1
    seed = base_seed + call_counter[0]

    gammas = list(params[:p])
    betas = list(params[p:])

    counts = run_qaoa_sampled(
        qubo, gammas, betas,
        n_shots=n_shots,
        seed_simulator=seed,
    )

    energy = expected_qubo_energy(qubo, counts)
    return energy


def run_qaoa_optimization(
    qubo: QUBODict,
    p: int = 1,
    n_shots: int = 1024,
    maxiter: int = 50,
    base_seed: int = 42,
    initial_params: np.ndarray | None = None,
) -> scipy.optimize.OptimizeResult:
    """Run a full COBYLA optimisation of the QAOA variational parameters.

    Parameters
    ----------
    qubo : QUBODict
        QUBO dict from ``build_qubo()``.
    p : int
        Number of QAOA layers (default 1).
    n_shots : int
        Shots per objective evaluation (default 1024).
    maxiter : int
        Maximum number of function evaluations for COBYLA (default 50).
    base_seed : int
        Base seed for reproducible seeding (default 42).
    initial_params : np.ndarray or None
        Initial parameter vector ``[gammas..., betas...]``.  If ``None``,
        drawn from a seeded RNG: gammas ~ U[0, 2π), betas ~ U[0, π).

    Returns
    -------
    scipy.optimize.OptimizeResult
        Full result from ``scipy.optimize.minimize``.
    """
    call_counter = [0]

    if initial_params is None:
        # Standard QAOA parameter ranges:
        #   gammas ∈ [0, 2π)  — cost-layer angles
        #   betas  ∈ [0, π)   — mixer-layer angles
        rng = np.random.default_rng(base_seed)
        gammas_init = rng.uniform(0, 2 * np.pi, size=p)
        betas_init = rng.uniform(0, np.pi, size=p)
        initial_params = np.concatenate([gammas_init, betas_init])

    print(f"[qaoa_optimizer] Initial params: {initial_params}")
    print(f"[qaoa_optimizer] p={p}, n_shots={n_shots}, maxiter={maxiter}, "
          f"base_seed={base_seed}")

    # Progress logging via a wrapped objective that prints every 10
    # function evaluations.
    #
    # COBYLA does support scipy.optimize.minimize's callback= parameter,
    # but the callback receives only the current parameter vector xk, not
    # the objective value.  To print the current best objective every 10
    # evaluations, we use a wrapper around the objective function that
    # tracks and prints progress internally.  This is simpler and more
    # informative than a separate callback.
    best_so_far = [float('inf')]
    best_params_so_far = [None]

    def _wrapped_objective(params: np.ndarray) -> float:
        val = objective_function(
            params, qubo, p, n_shots, base_seed, call_counter
        )
        if val < best_so_far[0]:
            best_so_far[0] = val
            best_params_so_far[0] = np.copy(params)
        nfev = call_counter[0]
        if nfev % 10 == 0 or nfev == 1:
            print(f"  [nfev={nfev:3d}] current={val:.4f}  "
                  f"best_so_far={best_so_far[0]:.4f}")
        return val

    # COBYLA options: 'maxiter' is the correct key for the maximum number
    # of function evaluations in scipy 1.15.3's COBYLA implementation.
    result = scipy.optimize.minimize(
        _wrapped_objective,
        initial_params,
        method="COBYLA",
        options={"maxiter": maxiter},
    )

    # NOISE-ROBUSTNESS FIX: COBYLA assumes a deterministic objective and
    # can terminate at a point worse than one it already observed, since
    # this objective is shot-sampled (stochastic). Preserve COBYLA's own
    # terminal values for transparency, but report the best OBSERVED
    # point across the whole run as the scientifically meaningful answer.
    result.cobyla_reported_fun = result.fun
    result.cobyla_reported_x = np.copy(result.x)

    if best_params_so_far[0] is not None and best_so_far[0] < result.fun:
        print(f"[qaoa_optimizer] NOTE: COBYLA's reported terminal point "
              f"(fun={result.fun:.4f}) is worse than the best point "
              f"actually observed during the search "
              f"(fun={best_so_far[0]:.4f}). Overriding result.x/result.fun "
              f"with the best-observed point. COBYLA's own terminal "
              f"values are preserved as result.cobyla_reported_fun / "
              f"result.cobyla_reported_x.")
        result.fun = best_so_far[0]
        result.x = best_params_so_far[0]

    print(f"[qaoa_optimizer] Optimization complete: nfev={result.nfev}, "
          f"fun={result.fun:.6f}")
    print(f"[qaoa_optimizer] Optimal params: {result.x}")

    return result

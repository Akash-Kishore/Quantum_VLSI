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

**Gamma scale**: the cost layer applies ``RZ(2*gamma*c)`` for every Ising
coefficient ``c``, so the useful range of gamma shrinks as the QUBO weights
grow.  Gamma is therefore started, and stepped by COBYLA, in units of
``gamma_scale(qubo) = 1 / max|c|``.  Drawing it from [0, 2π) instead puts
almost every start on a flat region where the expected energy equals the
uniform-random mean.

**Beta range**: for the placement QUBO, a small positive gamma RAISES the
energy when beta < π/2 and lowers it when beta > π/2, so betas start above
π/2.

**Multi-start**: the evaluation budget ``maxiter`` is split evenly over
``N_STARTS`` independent starts and the best observed point is reported.
"""

from __future__ import annotations

import numpy as np
import scipy.optimize

from module1_placement.qaoa.one_hot_qubo import QUBODict
from module1_placement.qaoa.qaoa_circuit import _qubo_to_ising
from module1_placement.qaoa.qubit_mapping import TOTAL_QUBITS
from module1_placement.qaoa.qaoa_objective import (
    expected_qubo_energy,
    run_qaoa_sampled,
)


N_STARTS = 2


def gamma_scale(qubo: QUBODict) -> float:
    """Return ``1 / max|c|`` over the QUBO's Ising coefficients ``c``."""
    h_ising, J_ising = _qubo_to_ising(qubo)
    return 1.0 / max(abs(c) for c in [*h_ising.values(), *J_ising.values()])


def draw_initial_params(qubo: QUBODict, p: int, base_seed: int) -> np.ndarray:
    """Draw the seeded starts, one ``[gammas..., betas...]`` row per start.

    gammas ~ U[0, gamma_scale(qubo)), betas ~ U[π/2, π).
    """
    rng = np.random.default_rng(base_seed)
    return np.array([
        np.concatenate([
            rng.uniform(0, gamma_scale(qubo), size=p),
            rng.uniform(np.pi / 2, np.pi, size=p),
        ])
        for _ in range(N_STARTS)
    ])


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
        Maximum number of function evaluations, shared evenly between
        all starts (default 50).
    base_seed : int
        Base seed for reproducible seeding (default 42).
    initial_params : np.ndarray or None
        Initial parameter vector ``[gammas..., betas...]``, or one such
        row per start.  If ``None``, drawn by ``draw_initial_params()``.

    Returns
    -------
    scipy.optimize.OptimizeResult
        Result from ``scipy.optimize.minimize`` for the start with the
        lowest terminal value; ``nfev`` counts all starts.  All reported
        parameters are in circuit units (radians), not scaled units.
    """
    call_counter = [0]

    if initial_params is None:
        initial_params = draw_initial_params(qubo, p, base_seed)
    starts = np.atleast_2d(initial_params)

    # COBYLA uses one initial step size for every parameter (default 1.0),
    # so it works on gamma / gamma_scale.  An unscaled first step would
    # jump straight out of the small-angle region.
    units = np.concatenate([np.full(p, gamma_scale(qubo)), np.ones(p)])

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

    def _wrapped_objective(scaled_params: np.ndarray) -> float:
        params = scaled_params * units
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
    results = []
    for k, start in enumerate(starts, 1):
        print(f"[qaoa_optimizer] Start {k}/{len(starts)}: {start}")
        results.append(scipy.optimize.minimize(
            _wrapped_objective,
            start / units,
            method="COBYLA",
            options={"maxiter": maxiter // len(starts)},
        ))
        print(f"  terminal={results[-1].fun:.4f}  "
              f"nfev={results[-1].nfev}  best_so_far={best_so_far[0]:.4f}")
    result = min(results, key=lambda r: r.fun)
    result.x = result.x * units
    result.nfev = call_counter[0]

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

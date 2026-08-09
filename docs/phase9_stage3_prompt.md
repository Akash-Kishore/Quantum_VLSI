# Phase 9 Stage 3 — Antigravity Prompt

Paste as-is.

---

🚨 NON-NEGOTIABLE PACKAGE-LOCK BARRIER — DO NOT CHANGE ANY VERSION 🚨
Python 3.10.20 | qiskit 1.2.4 | qiskit-aer-gpu-cu11 0.15.1 | numpy 1.26.4 |
scipy 1.15.3 | matplotlib 3.8.4 | CUDA 11.8.89
This overrides every other instruction. scipy is authorized for this phase
(classical optimizer loop only, scipy.optimize). No new packages. No
pytest, ever — every test file uses plain `assert` statements inside
`main()`.

TASK: Phase 9 Stage 3 — QAOA classical optimizer loop + sampled execution,
building on the trusted, verified Stage 1 (one_hot_qubo.py) and Stage 2
(qubit_mapping.py, qaoa_circuit.py) code. Do not modify any Stage 1 or
Stage 2 file. Read-only reference only.

DISCOVERY STEP (do this first, independently, before writing anything):
1. Read module1_placement/qaoa/one_hot_qubo.py in full — confirm QUBODict
   format, qubo_energy() signature, build_qubo() defaults.
2. Read module1_placement/qaoa/qubit_mapping.py in full — confirm
   variable_to_qubit_index / qubit_index_to_variable signatures and
   TOTAL_QUBITS=28.
3. Read module1_placement/qaoa/qaoa_circuit.py in full — confirm
   build_qaoa_circuit(qubo, gammas, betas, n_qubits) signature and that it
   already appends measurement + a classical register.
4. Read shared_framework/grover_utils.py in full, specifically the
   run_circuit() function — this has the CORRECT, already-verified GPU
   try/except RuntimeError/AerError → CPU fallback pattern (a broken
   variant of this exact pattern was caught and fixed in Stage 2, so use
   this file as the canonical reference, do not reinvent). Mirror its
   structure exactly: try must wrap the actual sim.run(...) call, not just
   the AerSimulator(...) constructor, and must catch (AerError,
   RuntimeError) — constructing an AerSimulator with device="GPU" never
   raises even with no GPU present; the real failure only surfaces at
   .run() as a plain RuntimeError, not AerError alone.

DESIGN — read carefully, these are settled decisions, not open questions:

- **Objective function uses shot-based sampling, not exact statevector.**
  Materializing the full 28-qubit statevector (~4.3GB) on every optimizer
  iteration is the same OOM risk already hit and worked around in Stage
  2b — do not reintroduce it here. Compute the QAOA cost expectation from
  measurement counts: for each observed bitstring, decode it to a
  (cell,site) assignment, evaluate its QUBO energy via the existing
  qubo_energy() function, and take the count-weighted average across all
  observed bitstrings. Never call save_statevector() or
  get_statevector() anywhere in this stage.

- **Reproducible seeding under sampling noise.** Every AerSimulator.run()
  call in the objective function must pass a distinct
  seed_simulator=base_seed + call_count (an incrementing integer counter,
  module-level or closure state, NOT a fixed constant reused every call —
  a fixed seed would freeze the shot-noise pattern identically at every
  point in parameter space and distort the optimization landscape). This
  makes a full optimization run exactly reproducible end-to-end across
  separate invocations of the whole script, while still letting genuine
  shot noise vary between evaluations within one run.

- **Known one-hot-vs-binary state-space asymmetry.** The 28-qubit one-hot
  space is 2^28 states vs. Grover's 2^12; naive-random baseline
  probability of landing on any valid placement is astronomically smaller
  here (~9e-6 vs. Grover's 96/4096≈2.3%) purely because of the encoding,
  not because QAOA performs worse. Report the measured "success
  probability" (fraction of final sampled shots landing on a valid
  placement) as a diagnostic, but the printed output must include an
  explicit one-line disclaimer that this number is not directly
  comparable to Grover's Phase 3b success probability due to this
  qubit-count/space-size mismatch — do not let the printed summary imply
  a fair head-to-head.

FILES TO CREATE:

1. module1_placement/qaoa/qaoa_objective.py
   - decode_measurement_to_assignment(bitstring: str) -> dict[tuple[int,int], int]
     Converts a TOTAL_QUBITS-length Qiskit measurement bitstring into a
     full one-hot assignment dict keyed by (cell,site), using
     qubit_index_to_variable() from qubit_mapping.py for every bit
     position. Respect Qiskit's bitstring convention confirmed in Stage
     2b: rightmost character = qubit 0. Do not inline any indexing
     arithmetic here — use qubit_index_to_variable() for every position,
     matching the project's "never inline the arithmetic" convention
     already stated in qubit_mapping.py's own docstring.
   - expected_qubo_energy(qubo: QUBODict, counts: dict[str,int]) -> float
     Count-weighted average QUBO energy across all observed bitstrings in
     `counts`. Must use qubo_energy() from one_hot_qubo.py, not
     reimplement energy evaluation.
   - run_qaoa_sampled(qubo, gammas: list[float], betas: list[float],
     n_shots: int, seed_simulator: int, n_qubits: int = TOTAL_QUBITS) ->
     dict[str,int]
     Builds the circuit via build_qaoa_circuit(), runs it with the
     GPU→CPU fallback pattern mirrored from grover_utils.run_circuit()
     (per discovery step 4), using the given seed_simulator, and returns
     the raw counts dict.

2. module1_placement/qaoa/tests/test_qaoa_objective.py
   Stage 3a — pure-Python / cheap validation, no optimizer yet:
   a) decode_measurement_to_assignment(): hand-verify on at least 3
      explicit 28-character bitstrings (construct them by hand from known
      (cell,site) assignments, e.g. the placement (0,1,2,3) from Stage
      1's test — build its expected bitstring explicitly using
      variable_to_qubit_index(), then decode it back and assert equality
      with the original assignment dict). Cross-check against Stage 2a's
      already-verified mapping functions, do not re-derive independently.
   b) expected_qubo_energy(): construct a small synthetic counts dict by
      hand (e.g. {bitstring_A: 700, bitstring_B: 300}) where bitstring_A
      and bitstring_B correspond to known placements with known energies
      from Stage 1 (reuse the (0,1,2,3) valid placement, energy -44.0,
      and the (0,1,2,2) collision placement, energy -34.0), and assert
      the weighted average matches 0.7*(-44.0) + 0.3*(-34.0) exactly
      (within 1e-9).

3. module1_placement/qaoa/qaoa_optimizer.py
   - objective_function(params: np.ndarray, qubo: QUBODict, p: int,
     n_shots: int, base_seed: int, call_counter: list[int]) -> float
     Unpack params into gammas=params[:p], betas=params[p:]. Use
     call_counter[0] as the incrementing counter for reproducible
     seeding (call_counter[0] += 1 each call), pass
     seed_simulator=base_seed + call_counter[0] to run_qaoa_sampled().
     Return expected_qubo_energy() directly — no sign flip needed, lower
     QUBO energy already means better placement, consistent with Stage
     1's convention (scipy.optimize.minimize minimizes directly).
   - run_qaoa_optimization(qubo, p: int = 1, n_shots: int = 1024,
     maxiter: int = 50, base_seed: int = 42, initial_params: np.ndarray |
     None = None) -> scipy.optimize.OptimizeResult
     Uses scipy.optimize.minimize with method="COBYLA". If
     initial_params is None, draw them via a numpy Generator seeded with
     base_seed (np.random.default_rng(base_seed)) — gammas uniform in
     [0, 2*pi), betas uniform in [0, pi), standard QAOA parameter ranges,
     stated as a comment. Pass maxiter via the appropriate COBYLA options
     key (verify the correct key name for scipy 1.15.3's COBYLA options
     dict — do not guess, check scipy's own documentation/docstring for
     this version). Print progress: current best objective value every
     10 function evaluations (COBYLA doesn't expose per-iteration
     callbacks the same way as gradient methods — use scipy's callback=
     parameter if available for this method/version, or fall back to a
     wrapped objective_function that prints internally; state which
     approach was used and why). Return the full OptimizeResult.

4. module1_placement/qaoa/tests/test_qaoa_optimizer_stage3.py
   Stage 3b — toy 2-qubit optimizer sanity check (isolates optimizer
   wiring correctness from 28-qubit scale, mirrors Stage 2c's toy-QUBO
   pattern):
   - Reuse the exact toy QUBO from Stage 2c: {frozenset({(0,0)}): 3.0,
     frozenset({(0,0),(0,1)}): 5.0} (3*x0 + 5*x0*x1, minimum at x0=0,
     energy=0, achieved at both (x0,x1)=(0,0) and (0,1)).
   - Build a standalone toy circuit function in this test file (do NOT
     modify build_cost_unitary/build_qaoa_circuit, which are hardcoded to
     TOTAL_QUBITS=28 by design per Stage 2's spec) that takes (gamma,
     beta) and constructs the same 2-qubit H-RZ-CX-RZ-CX-RX-RX-measure
     circuit pattern Stage 2c already validated, reusing
     _qubo_to_ising() from qaoa_circuit.py for the Ising coefficients
     (do not reimplement that conversion).
   - Run scipy.optimize.minimize (COBYLA, same reproducible seeding
     pattern) over this toy 2-qubit circuit's shot-based expected energy,
     starting from a deliberately bad initial guess (e.g. gamma=3.0,
     beta=2.5 — chosen to NOT already be near a good optimum).
   - Assert the optimizer's final objective value is closer to 0.0 (the
     true minimum) than the initial guess's objective value, with a
     concrete threshold (e.g. final < 2.0, initial guess's raw value
     printed for comparison) — do not assert exact convergence to 0.0,
     shot noise and p=1 expressivity limits mean exact convergence isn't
     guaranteed, state this reasoning in a comment.

5. module1_placement/qaoa/tests/test_qaoa_full_stage3.py
   Stage 3c — full 28-qubit optimization + final sampled evaluation:
   - Run run_qaoa_optimization(build_qubo(), p=1, n_shots=1024, maxiter=50,
     base_seed=42). Print total wall-clock time taken and result.nfev
     (number of function evaluations) — if wall-clock exceeds 10 minutes,
     stop and report back rather than letting it run indefinitely; do not
     silently increase maxiter or n_shots to compensate.
   - At the optimized (gammas, betas), run one FINAL sampled evaluation
     with a larger shot count (n_shots=8192, matching Stage 2b's scale,
     fresh seed = base_seed + 999999 to avoid reusing an optimization-loop
     seed) via run_qaoa_sampled().
   - Decode every observed bitstring in the final counts, compute: (a)
     success_fraction = fraction of shots landing on a placement in the
     96-member valid set from Stage 1's classical_baseline import, (b)
     top-8 most frequent measured placements with a valid/invalid flag
     each (mirror the existing Module 1 viewer's top_placements list
     structure for consistency, do not invent a new format).
   - Print the final optimized objective value alongside the classical
     minimum -44.0 from Stage 1, as a diagnostic (not an assertion of
     equality — p=1 QAOA is not expected to reach the exact classical
     optimum).
   - Print the required one-line disclaimer (per the DESIGN section
     above) immediately next to the success_fraction output.
   - The only hard assert in this stage: result.fun (final optimized
     objective) must be strictly less than the objective value at the
     initial random parameters (confirms the optimizer improved on its
     starting point at all) — compute and print both values explicitly.

Do not attempt p>1 (multi-layer QAOA) in this stage — that's a later
phase's scope if the paper's results call for it. Stop after Stage 3c and
report back: Stage 3a/3b results, Stage 3c's wall-clock time, nfev,
success_fraction, final vs. classical-minimum energy comparison, and the
top-8 placements table.

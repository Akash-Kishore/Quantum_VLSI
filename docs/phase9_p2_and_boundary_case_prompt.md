# Phase 9 Extension — p=2 Exploration + Lightweight Boundary-Case Toy Pair

Paste as-is.

---

🚨 NON-NEGOTIABLE PACKAGE-LOCK BARRIER — DO NOT CHANGE ANY VERSION 🚨
Python 3.10.20 | qiskit 1.2.4 | qiskit-aer-gpu-cu11 0.15.1 | numpy 1.26.4 |
scipy 1.15.3 | matplotlib 3.8.4 | CUDA 11.8.89
This overrides every other instruction. No new packages. No pytest, ever —
every test file uses plain `assert` statements inside `main()`.

Do NOT modify any Stage 1/2/3 file (one_hot_qubo.py, qubit_mapping.py,
qaoa_circuit.py, qaoa_objective.py, qaoa_optimizer.py). Read-only reference
only, for both parts below.

DISCOVERY STEP (do first): read module1_placement/qaoa/one_hot_qubo.py,
qaoa_circuit.py, qaoa_objective.py, and qaoa_optimizer.py in full. Confirm
independently: build_qaoa_circuit()/run_qaoa_optimization() are already
p-agnostic (p is derived from len(gammas)/len(betas), not hardcoded to 1
anywhere) — do not assume, verify by reading. Confirm SITE_COORDS and
ADJACENCY_PAIRS in one_hot_qubo.py, needed for Part B below.

═══════════════════════════════════════════════════════════════════════
PART A — p=2 exploration on the real 28-qubit problem
═══════════════════════════════════════════════════════════════════════

Reuses ALL existing Stage 1-3 infrastructure unchanged. This is a new
experiment script, not new production code.

DESIGN NOTES:
- p=2 means 4 free parameters (gamma1, gamma2, beta1, beta2) instead of
  p=1's 2. COBYLA typically needs more evaluations to converge in higher
  dimensions. Stage 3c's p=1 run took ~8.8s/evaluation and converged in
  33 evaluations within its 10-minute budget. For p=2, set maxiter=100
  (roughly double) and raise the wall-clock safety cap to 20 minutes for
  THIS SCRIPT ONLY (not a change to Stage 3c's convention) — this is a
  one-off exploratory run, not part of the recurring automated test
  suite, so a longer allowance is justified. Still stop and report back
  rather than silently running longer if 20 minutes is exceeded.
- Keep n_shots=1024 (same as Stage 3c) for direct comparability — only
  depth (p) should differ between this run and the existing p=1 result.
- Use base_seed=42 (same convention). Since run_qaoa_optimization()
  creates its own fresh call_counter internally, this does not collide
  with Stage 3c's already-completed p=1 run.
- Initial params: let run_qaoa_optimization() draw them itself (pass
  initial_params=None), same convention as p=1 — DO NOT reuse Stage 3c's
  specific p=1 initial values, they're the wrong shape (2 elements, not
  4). A fresh seeded draw at size=2 per gammas/betas is correct and
  expected to differ from the p=1 draw.

FILE TO CREATE:
module1_placement/qaoa/tests/test_qaoa_p2_exploration.py

- Run run_qaoa_optimization(build_qubo(), p=2, n_shots=1024, maxiter=100,
  base_seed=42). Print wall-clock time and nfev. If wall-clock exceeds 20
  minutes, stop and report back (same discipline as Stage 3c, just a
  higher cap for this script).
- At the optimized params, run one final sampled evaluation at
  n_shots=8192, fresh seed = base_seed + 777777 (a seed offset NOT used
  by any prior script, to avoid any ambiguity about seed reuse across
  experiments).
- Compute success_fraction and top-8 placements exactly the same way as
  Stage 3c's test_qaoa_full_stage3.py (reuse decode_measurement_to_
  assignment(), the same "is this a fully decodable one-hot placement"
  logic — do not reimplement, copy the pattern from that file).
- Print a SIDE-BY-SIDE comparison table against the ALREADY-ESTABLISHED
  p=1 Stage 3c results (hardcode these as constants at the top of the
  file, they are already trusted/verified, do not recompute them):
    p=1: initial=372.9531, optimized=170.9941, final_sampled=171.7373,
         success_fraction=0.000000, nfev=33, wall_clock=289.2
  Print both p=1 and p=2 rows in one table: initial energy, optimized
  energy, final sampled energy, success_fraction, nfev, wall-clock.
- No hard pass/fail assertion tied to p=2 "beating" p=1 — this is
  exploratory, not a regression test. The only assert: result.fun (p=2)
  must be strictly less than its own initial random energy (same
  "optimizer improved on its own starting point" check as Stage 3c,
  self-consistent, not compared across p values).
- Include the same qubit-count/space-size disclaimer as Stage 3c next to
  the printed success_fraction.

═══════════════════════════════════════════════════════════════════════
PART B — Lightweight boundary-case toy pair (feasible vs. infeasible,
same reduced scale)
═══════════════════════════════════════════════════════════════════════

GOAL: demonstrate, at a small and cheap-to-verify scale, that QAOA's cost
landscape stays well-defined and optimizable even when the underlying
classical problem has ZERO fully-valid solutions (pigeonhole-guaranteed
infeasibility) — in contrast to how Module 2's Grover work showed the
iteration formula becomes literally undefined (division by zero) at its
own M=0 boundary. This is a qualitative proof-of-concept at reduced
scale, NOT a numerically-comparable data point against the full 28-qubit
Stage 3c/Part A results — state this explicitly in the script's docstring
and in the final printed summary, do not imply a scale-matched
comparison where none exists.

DESIGN (both toy cases use the SAME 3-cell structure, differing only in
site count — this isolates "does infeasibility change the qualitative
behavior" from "does scale/qubit-count change it," which is exactly the
kind of confound this project has been careful to avoid elsewhere):

- **Feasible control**: 3 cells, 3 sites. Reuse SITE_COORDS[0], [1], [2]
  directly from one_hot_qubo.py (do not invent new coordinates) — these
  are (0,0), (0,1), (0,2), a 3-site line, mutually connected via 2
  adjacency edges (0-1, 1-2). Required adjacency: cell0-cell1 only (a
  single pair, not the main project's 2-pair chain — 3 cells only need
  one edge for this toy case). Total qubits: 3*3=9.
- **Infeasible boundary case**: 3 cells, 2 sites. Reuse SITE_COORDS[0],
  [1] only. Same single required pair: cell0-cell1. Total qubits: 3*2=6.
  Pigeonhole: 3 cells onto 2 sites guarantees at least one collision in
  EVERY possible one-hot assignment, with no exceptions — this must be
  verified by exhaustive brute force over all 2^3=8 one-hot combinations
  before any circuit code is written, per this project's established
  convention (mirrors Module 2's Phase 6 M=0 verification).

Reuse PENALTY_A, PENALTY_B, PENALTY_C from one_hot_qubo.py unchanged (do
not invent new toy-specific weights — consistency with the main
project's scale matters here for interpretability).

FILES TO CREATE:

1. module1_placement/qaoa/lightweight_boundary_case.py

   a) build_toy_qubo(num_cells: int, num_sites: int) -> QUBODict
      Generalized version of the SAME H_onehot + H_collision + H_adjacency
      construction from one_hot_qubo.py's build_qubo(), parameterized by
      num_cells/num_sites instead of the hardcoded NUM_CELLS=4/NUM_SITES=7.
      Required adjacency is always just [(0,1)] (cell indices) for this
      toy builder. Reuse the SAME site-coordinate-derived adjacency-pair
      computation pattern (Manhattan distance == 1) restricted to
      site indices < num_sites, sourced from one_hot_qubo.SITE_COORDS
      (do not hand-write new coordinates). This does NOT modify
      one_hot_qubo.py — it's a new, standalone parameterized function in
      this new file that happens to reuse the same PENALTY_A/B/C
      constants and SITE_COORDS data.

   b) enumerate_toy_valid_placements(num_cells, num_sites) -> list[tuple]
      Pure-Python brute force (mirrors classical_baseline.py's pattern):
      enumerate all num_sites^num_cells combinations, keep only those with
      no collision AND cell0-cell1 adjacent. For the feasible case
      (3,3) this must return len > 0. For the infeasible case (3,2) this
      MUST return exactly an empty list — this is the load-bearing
      verification for the whole boundary-case claim, assert it
      explicitly and print the full brute-force reasoning (e.g., "checked
      all 8 combinations, 0 have zero collisions").

   c) A standalone toy QAOA circuit builder + shot-based objective +
      run_qaoa_sampled equivalent, generalized to num_cells*num_sites
      qubits, following the EXACT pattern already established in Stage
      3b's test_qaoa_optimizer_stage3.py (_build_toy_qaoa_circuit,
      _toy_decode_assignment, _toy_expected_energy, _run_toy_sampled) —
      reuse that file's structure and the GPU->CPU fallback pattern
      (try wraps sim.run(), catches (AerError, RuntimeError)), just
      generalized from a hardcoded 2 qubits to num_cells*num_sites
      qubits and reusing _qubo_to_ising() from qaoa_circuit.py for the
      Ising conversion (do not reimplement).

2. module1_placement/qaoa/tests/test_lightweight_boundary_case.py

   Stage B-a — Pure-Python brute-force verification (do this FIRST,
   before any circuit code runs):
   - enumerate_toy_valid_placements(3, 3): assert len > 0, print the
     actual count and a sample placement.
   - enumerate_toy_valid_placements(3, 2): assert len == 0 EXACTLY.
     Print the full 8-combination brute-force table (each combination,
     its collision status, its adjacency status) as evidence, not just
     the final count — this is the single most important piece of
     evidence in this whole exploration and should be fully visible in
     the output.
   - build_toy_qubo(3,3) and build_toy_qubo(3,2): compute the minimum
     achievable QUBO energy for each via brute force over all 2^3=8 (for
     num_sites=2) or 3^3=27 (for num_sites=3) one-hot combinations,
     print both. For the infeasible (3,2) case, hand-verify the printed
     minimum matches -22.0 (derived by hand: -30 one-hot + one forced
     +10 collision - one achievable -2 adjacency reward = -22), assert
     this exactly. For the feasible (3,3) case, print the achieved
     minimum and confirm it corresponds to a placement that IS in
     enumerate_toy_valid_placements(3,3)'s output (cross-check the two
     independent computations agree).

   Stage B-b — p=1 QAOA run on both toy cases:
   - Run the SAME COBYLA-based optimization pattern as Stage 3b (reuse
     that pattern, adapted to num_cells*num_sites qubits) on BOTH the
     feasible (9-qubit) and infeasible (6-qubit) toy QUBOs, same
     maxiter/n_shots/base_seed conventions as Stage 3b (n_shots=2048,
     maxiter=100, base_seed=42) for both, run sequentially in this same
     test file.
   - For EACH case, print: initial random-guess energy, optimized
     energy, nfev, and whether the optimization completed without any
     exception, NaN, or undefined value (this last point is the actual
     point of the whole exercise — state it explicitly: "Optimization
     completed cleanly: True/False" as a printed line for both cases).
   - Assert for BOTH cases: the optimizer's final energy is lower than
     its own initial energy (self-consistent improvement check, same
     discipline as every prior stage — not a cross-case comparison).
   - Print a final side-by-side summary table: feasible vs. infeasible,
     showing initial energy, optimized energy, and the hand-verified
     theoretical minimum for each (know from Stage B-a). Include one
     explicit printed sentence stating that BOTH cases produced a
     well-defined, finite, continuously-optimizable landscape, with NO
     analog anywhere in this process to Grover's ZeroDivisionError-style
     breakdown at its own M=0 boundary — this is the qualitative
     contrast this whole exploration exists to demonstrate.

Stop after both parts. Report back: Part A's comparison table
(p=1 vs p=2), and Part B's full brute-force evidence table plus both
optimization summaries.

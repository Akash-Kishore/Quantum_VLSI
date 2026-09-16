# Phase 10 — Module 1 Classical Baselines (Backtracking + Simulated Annealing)

Paste as-is.

---

🚨 NON-NEGOTIABLE PACKAGE-LOCK BARRIER — DO NOT CHANGE ANY VERSION 🚨
Python 3.10.20 | qiskit 1.2.4 | qiskit-aer-gpu-cu11 0.15.1 | numpy 1.26.4 |
scipy 1.15.3 | matplotlib 3.8.4 | CUDA 11.8.89
This overrides every other instruction. No new packages. No pytest, ever —
every test file uses plain `assert` statements inside `main()`. Neither
part below needs qiskit, scipy, or the GPU at all — this is pure-Python
classical work — but the barrier still applies to anything you import.

Do NOT modify any existing trusted file (Grover-side Module 1 files,
`one_hot_qubo.py`, `qubit_mapping.py`, `qaoa_circuit.py`,
`qaoa_objective.py`, `qaoa_optimizer.py`, `lightweight_boundary_case.py`,
or any of their tests). Read-only reference only, for both parts below.

DISCOVERY STEP (do first, before writing any new code):
1. Read the existing Module 1 Grover-side classical ground-truth file
   (search `module1_placement/` for wherever `enumerate_valid_placements_
   with_adjacency()` or equivalent already lives — Phase 3b/the viewer
   generation step reused this function; find and read it in full).
   Confirm independently: what it returns (list of placements? tuples of
   site-per-cell?), its exact signature, and that it reports M=96 for the
   current locked configuration (4 cells, 7 sites, chain adjacency
   cell0-cell1 + cell1-cell2). Do not assume the signature — read it.
2. Read `module1_placement/qaoa/one_hot_qubo.py` in full. Confirm
   independently: `SITE_COORDS`, `ADJACENCY_PAIRS`, `PENALTY_A=10`,
   `PENALTY_B=10`, `PENALTY_C=-2`, `build_qubo()`'s exact signature and
   return type, and whether a QUBO-energy-evaluation helper already
   exists anywhere in this file or its tests (used to derive the
   established -44.0/-42.0 constants). If one exists, reuse it — do not
   reimplement. If none exists, you will need to write one for Part B
   (see below) — confirm which case applies before proceeding.
3. Read `module1_placement/qaoa/qubit_mapping.py` in full. Confirm the
   exact `(cell, site) -> qubit_index` convention (expected: `cell *
   NUM_SITES + site`, `NUM_SITES=7`) and its exact function name(s).
4. Report back a one-paragraph summary of what you found in steps 1-3
   (exact function names/signatures) before writing Part A or Part B —
   this is a checkpoint, not optional.

═══════════════════════════════════════════════════════════════════════
PART A — Backtracking search (classical decision-paradigm baseline)
═══════════════════════════════════════════════════════════════════════

GOAL: a classical exact CSP solver for the SAME locked Module 1 instance
(4 cells, 7 sites, no-collision + chain adjacency cell0-cell1/cell1-
cell2) that mirrors Grover's search-for-a-valid-item paradigm and Module
2's Phase 7 exhaustive-search baseline, instrumented for direct
comparison against both.

DESIGN:
- Fixed variable ordering: assign cell 0, then 1, then 2, then 3 (no
  variable-ordering heuristic — simplest correct baseline, out of scope
  to optimize the ordering itself).
- Prune as early as possible: after assigning a site to a cell, check
  no-collision against every already-assigned cell immediately; check
  cell0-cell1 adjacency as soon as both cell 0 and cell 1 are assigned;
  check cell1-cell2 adjacency as soon as both cell 1 and cell 2 are
  assigned. Abandon the branch the instant any check fails — do not wait
  until all 4 cells are assigned to check adjacency.
- Node counter: increment once per candidate (cell, site) assignment
  attempted at any depth, regardless of whether it's pruned or not. This
  is the instrumentation metric.
- Two modes, both needed:
  a) `find_first_valid_placement()` — stop and return as soon as one
     full valid placement is found. Returns (placement, nodes_explored,
     wall_clock).
  b) `enumerate_all_valid_placements()` — full backtracking enumeration,
     no early stop. Returns (list_of_placements, nodes_explored,
     wall_clock).
- Naive baseline for comparison (compute this too, trivially): total
  candidate assignments in the unpruned 7^4=2401 search space.

FILES TO CREATE:
1. `module1_placement/classical_baselines/backtracking_search.py`
   - `find_first_valid_placement(cell_qubits_config=None) -> dict` with
     keys `placement`, `nodes_explored`, `wall_clock`.
   - `enumerate_all_valid_placements() -> dict` with keys `placements`
     (list), `nodes_explored`, `wall_clock`.
   - Reuse the discovered Grover-side collision/adjacency-check logic if
     it's exposed as importable functions; otherwise reimplement the
     SAME check logic locally (do not modify the original file) and
     say explicitly in a code comment which case applies.

2. `module1_placement/classical_baselines/tests/test_backtracking_search.py`
   - Stage 1 (correctness): `enumerate_all_valid_placements()` returns
     exactly 96 placements. Assert `len(result) == 96`. Cross-check: the
     returned set of placements is identical (as a set) to the
     discovered Grover-side ground-truth function's output — assert set
     equality, not just count equality.
   - Stage 2 (instrumentation): print nodes_explored for full enumeration
     vs. the naive 2401 baseline; assert `nodes_explored < 2401` (pruning
     must help — this is a real, non-vacuous claim given the chain
     adjacency structure).
   - Stage 3 (decision-mode): `find_first_valid_placement()` returns a
     placement that IS in the enumerated 96-set (assert membership,
     don't just trust it). Print its own nodes_explored (expected far
     less than the full-enumeration count — print both for comparison,
     no hard assert on the exact ratio since it depends on assignment
     order, but assert `nodes_explored <= <full_enumeration_nodes>`).

═══════════════════════════════════════════════════════════════════════
PART B — Simulated annealing (classical optimization-paradigm baseline)
═══════════════════════════════════════════════════════════════════════

GOAL: a classical heuristic optimizer for the SAME instance, mirroring
QAOA's cost-based optimization paradigm, for direct comparison against
Stage 3c's p=1 result (initial=372.9531, optimized=170.9941,
final_sampled=171.7373 — QUBO-energy scale, hardcode as a reference
constant, do not recompute).

DESIGN DECISION (already made, do not revisit): SA operates on the
NATURAL representation, not the one-hot QUBO. State = a length-4 tuple
of site indices in [0,6] (repeats allowed as candidate states, not
forbidden — collisions are what the cost function penalizes). This is
deliberate: one-hot encoding is a quantum-specific artifact QAOA needs
and classical SA does not; using it here would be an unjustified
handicap on the classical baseline. A QUBO-energy value is computed
ONLY as a post-hoc readout at the end, for comparability with QAOA's
reported numbers — SA's own cost function and search never touch the
one-hot representation.

- Cost function: `cost(placement) = collision_count + missing_required_
  adjacency_count` (unweighted integers; cost==0 iff the placement is
  valid — reuse the same collision/adjacency check logic as Part A,
  import it from `backtracking_search.py` rather than reimplementing a
  third time).
- Neighbor move: pick one of the 4 cells uniformly at random, reassign
  it to a uniformly random DIFFERENT site (exclude its current site, so
  every proposed move actually changes the state).
- Temperature schedule (exact values, do not tune): `T_init=5.0`,
  `T_min=0.05`, `cooling_rate=0.98` (geometric: `T *= cooling_rate` each
  step), `moves_per_temperature=15`. This gives ~228 temperature steps x
  15 moves ≈ 3420 total evaluations — print the actual total.
- Acceptance: standard Metropolis — accept if `delta_cost <= 0`, else
  accept with probability `exp(-delta_cost / T)`.
- Seeding: single `random.Random(base_seed=42)` instance, used for both
  move proposals and acceptance draws, for full reproducibility.
- Best-observed-point tracking (same discipline as `qaoa_optimizer.py`'s
  Bug #3 fix): SA's current state can move to a worse cost mid-run by
  design (that's the point of annealing) — track `best_placement`/
  `best_cost` separately from the current state throughout, and return
  the tracked best, not just whatever the walk ends on.
- Post-hoc QUBO-energy readout: at the final `best_placement`, construct
  the corresponding one-hot bit assignment using the discovered
  `qubit_mapping.py` convention, and evaluate its QUBO energy using
  whichever function Discovery Step 2 identified (existing helper, or a
  new one written here if none existed — state which case applies in a
  comment).

FILES TO CREATE:
1. `module1_placement/classical_baselines/simulated_annealing.py`
   - `cost(placement) -> int`
   - `random_neighbor(placement, rng) -> tuple`
   - `run_simulated_annealing(base_seed=42) -> dict` with keys
     `initial_placement`, `initial_cost`, `best_placement`, `best_cost`,
     `total_evaluations`, `wall_clock`, `qubo_energy_readout`.

2. `module1_placement/classical_baselines/tests/test_simulated_annealing.py`
   - Stage 1 (cost function sanity): pick 2 known-valid placements from
     Part A's 96-set and 2 known-invalid ones (hand-pick from outside
     that set); assert `cost==0` for the valid ones and `cost>0` for the
     invalid ones.
   - Stage 2 (single move): from a fixed placement, generate 20 neighbors
     with a fixed-seed RNG; assert every neighbor differs from the
     original in exactly one cell's site assignment.
   - Stage 3 (full run): run `run_simulated_annealing(base_seed=42)`.
     Print initial_placement/cost, best_placement/cost, total_evaluations,
     wall_clock. Assert `best_cost <= initial_cost` (self-consistent
     improvement, same discipline as every prior optimizer stage).
     Assert `best_cost == 0` (this instance is small and dense enough —
     96/2401 valid placements — that SA should reliably solve it at
     these hyperparameters; if this assertion fails, do NOT loosen it —
     stop and report back, since a classical SA baseline failing to
     solve a problem this easy would itself be a real finding worth
     flagging, not a bug to quietly paper over). If `best_cost==0`,
     assert the QUBO-energy readout equals exactly -44.0 (cross-check
     against the established one-hot ground truth).

═══════════════════════════════════════════════════════════════════════
FINAL REPORTING
═══════════════════════════════════════════════════════════════════════

After both parts pass, print one consolidated comparison table with
these reference rows (hardcode as constants, do not recompute):
  Grover (Phase 3b):  M=96/N=4096, 98.60% observed success at k=5
  QAOA p=1 (Stage 3c): initial=372.9531, optimized=170.9941,
                       final_sampled=171.7373, nfev=33, wall=289.2s

...alongside the new rows this phase produces:
  Backtracking (first solution): nodes_explored, wall_clock
  Backtracking (full enumeration): nodes_explored vs. naive 2401, wall_clock
  SA: initial_cost, best_cost, qubo_energy_readout (vs. -44.0),
      total_evaluations, wall_clock

Stop after both parts. Report back: Discovery Step's summary, Part A's
test output, Part B's test output, and the final consolidated table.

# Grover-VLSI: Phase 9 Complete — Restoration & Handoff

Paste this entire document as the opening message in a new chat if resuming
work on this project. Also attach `Publication_Roadmap_Phase8_Onward.md` for
full phase-by-phase background — that document remains the authoritative
source of truth for anything not covered here; this file is a status
snapshot and orientation layer on top of it, current as of the end of
Phase 9.

---

## ROLE & WORKFLOW (unchanged)

I'm building a Grover's algorithm / QAOA comparative study in Qiskit,
applying both paradigms to VLSI (chip design) problems, for a
publication-track paper. I am NOT writing code directly with you. Instead:

1. I use Google Antigravity IDE with Claude Opus 4.6 as the coding agent.
2. You write a single, extremely detailed and precise prompt for that
   agent, telling it exactly what files to create/modify and what each
   must contain.
3. I paste the agent's generated code back to you in this chat.
4. You check it against requirements and standard correctness — ideally
   by actually running/testing the logic yourself, not just reading it.
5. If correct: say so briefly and give the next-step prompt. If wrong: a
   short, surgical correction prompt — exact file, exact function, exact
   bug, exact fix. No full rewrites unless truly necessary.

Established discovery-verification pattern: when an agent's plan includes
a "discovery step," verify that discovery independently before signing off
— don't trust the agent's self-report. This caught real, confirmed bugs
in Phase 9 (see "Bugs Caught This Phase" below) — keep this discipline up.

---

## 🚨 NON-NEGOTIABLE BARRIER: NO PACKAGE OR VERSION CHANGES 🚨

**Overrides every other instruction unless I explicitly type "I authorize
a package version change."**

| Package | Version — DO NOT CHANGE |
|---|---|
| Python | 3.10.20 |
| qiskit | 1.2.4 |
| qiskit-aer | 0.15.1 |
| qiskit-aer-gpu-cu11 | 0.15.1 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| matplotlib | 3.8.4 |
| `nvidia-cuda-runtime-cu11` (pip wheel, in-env) | 11.8.89 |

Confirmed exact, no drift, as of Phase 9. There is **no system CUDA Toolkit**
in WSL2 — `nvcc` is not installed. CUDA 11.8 is provided entirely by pip
wheels inside the conda env (`nvidia-cuda-runtime-cu11` 11.8.89,
`nvidia-cublas-cu11` 11.11.3.6, `nvidia-cusolver-cu11` 11.4.1.48,
`nvidia-cusparse-cu11` 11.7.5.86). GPU simulation works; don't go looking
for a system install that was never there. `scipy` is authorized for QAOA's
classical optimizer loop only (confirmed compatible: requires Python
≥3.10, NumPy ≥1.23.5, both satisfied). No other new packages without
explicit authorization. No `pytest`, ever — every test file uses plain
`assert` inside `main()`.

---

## ENVIRONMENT

- OS: WSL2 Ubuntu 24.04, project at `C:\Quantum_VLSI` (`/mnt/c/Quantum_VLSI`)
- Conda env: `grover-vlsi`, Python 3.10.20
- GPU: NVIDIA RTX 3050 (6GB VRAM), `AerSimulator(device="GPU")` w/ CPU fallback
- Antigravity IDE + WSL2 remote, `agy` CLI shortcut
- Git: `github.com:Akash-Kishore/Quantum_VLSI.git`, branch `main`

---

## PROJECT STATUS

| Phase | Task | Status |
|---|---|---|
| 1 | Shared Grover framework | Complete |
| 2 | Module 2 — ATPG (single AB-term fault) | Complete |
| 3/3b | Module 1 — Placement (collision+validity, +adjacency) | Complete |
| 4 | Documentation & write-up | Substantially complete |
| 5 | (absorbed into Phase 6+) | — |
| 6 | Module 2 generalized fault family (11 sites) + M=0 lemma | Complete |
| 7 | Module 2 classical baselines | Complete |
| 8 | Module 2 n-bit generalization | **Not started** |
| **9** | **Module 1 encoding decision + QAOA arm** | **Complete (this doc)** |
| 10 | Module 1 classical baselines (backtracking + SA) | Complete (committed as `afe2306`) |
| 11 | Module 1 tightness/α sweep incl. full-scale M=0 case | **Not started — recommended next** |
| 12 | Statistical methodology pass | Not started |
| 13 | Module 2 hardware execution | Not started |
| 14–17 | Visualization, paper writing, optional stretch goals | Not started |

---

## MODULE 1 — TECHNICAL REFERENCE (Grover side, unchanged)

- Qubit layout (27 total): `CELL_QUBITS=[[0,1,2],[3,4,5],[6,7,8],[9,10,11]]`
  (4 cells × 3 qubits, binary site 0–6, code 7 invalid), q12–14 scratch,
  q15–20 collision flags, q21–24 validity flags, q25–26 adjacency flags.
- Site topology: 2×4 grid, `0:(0,0) 1:(0,1) 2:(0,2) 3:(0,3) 4:(1,0)
  5:(1,1) 6:(1,2)`, position (1,3) unused. Adjacency: cell0↔cell1 AND
  cell1↔cell2 (chain), cell3 unconstrained.
- Result: M=96, N=4096, k=5 optimal, 98.57% theoretical/98.60% observed.

## MODULE 1 — TECHNICAL REFERENCE (QAOA side, built this phase)

**Encoding decision (resolved)**: Path A, one-hot, 28 qubits (`cell*7+site`
mapping). Chosen over Path B (binary-matched, 12 qubits) because
Path B's higher-order collision/adjacency terms need order-reduction
ancillas that could erase the qubit-count advantage while adding real
penalty-tuning risk right at the mechanism (near M→0) the paper cares
about measuring cleanly. Path B remains the Phase 17 stretch goal.

- `module1_placement/qaoa/one_hot_qubo.py` — `build_qubo()`. H_onehot +
  H_collision + H_adjacency(reward-only). `PENALTY_A=10, PENALTY_B=10,
  PENALTY_C=-2` (placeholder, pending Phase 11 tuning sweep). All 96
  valid placements degenerate at energy **-44.0** exactly; nearest
  invalid neighbor at -42.0 (energy gap = 2.0 — thin relative to penalty
  scale, worth revisiting in Phase 11).
- `module1_placement/qaoa/qubit_mapping.py` — bijective `(cell,site) ↔
  qubit_index` via `cell*NUM_SITES+site`. Hardcoded to `NUM_SITES=7` —
  **do not reuse at a different scale without a local equivalent** (see
  Bugs Caught, #2).
- `module1_placement/qaoa/qaoa_circuit.py` — `build_cost_unitary`,
  `build_mixer_unitary`, `build_qaoa_circuit` (p-agnostic — layer count
  derived from `len(gammas)`, not hardcoded). QUBO→Ising via
  `x=(1-Z)/2`; RZ(2γh) for linear terms; CX-RZ-CX with RZ(2γJ) for
  quadratic. Independently verified via direct statevector simulation
  against brute-force QUBO energies — machine-precision agreement.
- `module1_placement/qaoa/qaoa_objective.py` — shot-based objective
  (NOT exact statevector — 2²⁸ ≈ 4.3GB is an OOM risk on every
  optimizer iteration). `decode_measurement_to_assignment`,
  `expected_qubo_energy`, `run_qaoa_sampled`.
- `module1_placement/qaoa/qaoa_optimizer.py` — COBYLA loop via
  `scipy.optimize.minimize`. Reproducible seeding:
  `seed_simulator = base_seed + call_counter`. **Now includes explicit
  best-observed-point tracking** (see Bugs Caught, #3) — `result.x`/
  `result.fun` reflect the tracked best point, not necessarily COBYLA's
  own terminal point; original COBYLA values preserved as
  `result.cobyla_reported_fun`/`result.cobyla_reported_x`.
- `module1_placement/qaoa/lightweight_boundary_case.py` — generalized
  toy QUBO/circuit builder for reduced-scale (num_cells, num_sites)
  exploration, used for the boundary-case pair below. Has its own local
  `_toy_qubo_to_ising` (cell*num_sites+site) — does NOT reuse
  `qaoa_circuit._qubo_to_ising` (see Bugs Caught, #2).

### Key numeric results (all independently verified — see below)

**Stage 3c — p=1, full 28-qubit problem** (n_shots=1024 opt / 8192 final,
maxiter=50, base_seed=42):
initial=372.9531 → optimized: **COBYLA terminal=170.9941 /
tracked-best=163.5586** → final sampled=**171.6489**;
success_fraction=0.0 (0/8192); nfev=33; wall-clock=289.2s.

> **Numbers clarified 2026-09-04 (re-verified, no regression).** The
> original figures here (`optimized=170.9941`, `final sampled=171.7373`)
> were recorded at Stage 3c time, when `qaoa_optimizer` tracked
> `best_so_far` but did **not** write it back to `result.fun` — so
> 170.9941 is COBYLA's *terminal* point. The Bug #3 fix (added later, in
> `afe2306`) now reports the *best observed* point, 163.5586, and
> preserves COBYLA's own value as `result.cobyla_reported_fun`. Both
> numbers are correct; they measure different quantities. Confirmed by
> re-run: the override's NOTE line prints
> `COBYLA's reported terminal point (fun=170.9941) is worse than the best
> point actually observed during the search (fun=163.5586)`, and nfev=33
> matches. The final sampled figure moved 171.7373 → 171.6489 for the same
> reason — it is evaluated at `result.x` under a fixed seed
> (`base_seed + 999999`), so it is a deterministic function of the
> reported params, and the params changed. **Contrast with the p=2 entry
> below, which was recorded post-fix and is already labelled
> `optimized(tracked-best)`.**

**Part A — p=2 exploration** (same problem, n_shots=1024, maxiter=100,
base_seed=42, post-fix numbers):
initial=376.12 → optimized(tracked-best)=356.22 → final sampled(8192)=
**366.19**; success_fraction=0.0; nfev=51; wall-clock=827.2s.
**p=1 substantially outperforms p=2 under this fixed budget — a real
finding that survived both bug fixes**, most plausibly explained by
COBYLA struggling in the higher-dimensional (4-param) noisy landscape
rather than p=2's ansatz being fundamentally worse. Worth citing Akshay
et al.'s reachability-deficits work (already in the related-work list)
as the interpretive lens for BOTH the p=1 zero-success-fraction result
and this p=1-vs-p=2 finding — QAOA's known depth-vs-constraint-density
limitation, empirically reproduced here.

**Lightweight boundary-case toy pair** (qualitative proof-of-concept at
reduced scale — NOT numerically comparable to the 28-qubit results
above; a genuine full-scale M=0 instance is still undesigned, see Open
Decisions #3):
- Feasible (3 cells, 3 sites, 9 qubits): 4 valid placements, minimum
  energy **-32.0** at (0,1,2), brute-force cross-checked.
- Infeasible (3 cells, 2 sites, 6 qubits): pigeonhole-guaranteed —
  **exactly 0** valid placements, verified by exhaustive 8-combination
  brute force (every combination has ≥1 collision). Minimum energy
  **-22.0** exactly (-30 one-hot + 10 forced collision - 2 achievable
  adjacency reward), hand-derived and code-verified.
- QAOA p=1 on both: feasible 21.12→-14.67 (nfev=32), infeasible
  -0.77→-1.97 (nfev=28). **Both "completed cleanly" — no crash, no NaN,
  no undefined value of any kind — in contrast to Grover's iteration
  formula becoming literally undefined (division by zero) at its own
  M=0 boundary.** This is the core qualitative contrast this exploration
  exists to demonstrate.

---

## MODULE 2 — TECHNICAL REFERENCE (unchanged, untouched this phase)

- Qubit layout (6 total): q0=A, q1=B, q2=Cin, q3=Cout_good, q4=Cout_faulty,
  q5=flag. Fault: AB-term Toffoli stuck-at-0. M=2, N=8, 100% at k=1,4.
- Phase 6 generalized to 11 fault sites total (6 product-term, 4
  XOR-chain, 1 fault-free control). M=0 control case confirmed the
  Grover fixed-point lemma empirically (ZeroDivisionError in both
  iteration modes; measured success probability exactly 0.0 for k=0-8).
- Phase 7 classical baselines complete (exhaustive/random/closed-form
  E[Q], Monte Carlo). M=0 "failure signature" contrast built: classical
  gives a certified negative, Grover gives a uniform distribution with
  no such signal.

---

## ESTABLISHED CONVENTIONS (carry forward)

- No `pytest`, ever — plain `assert` inside `main()`.
- "Manual Grover loop" pattern (Module 1/2 Grover only): oracle spans all
  qubits, diffusion scoped to search-register only via `compose()`.
- `qc.mcx(...)` never uses ancilla_qubits/v-chain modes; every
  oracle-builder asserts `qc.num_qubits == <total>`.
- Exact/deterministic checks: `AerSimulator(method="statevector")` +
  `save_statevector()` — never `qiskit.quantum_info.Statevector` (hangs
  at 25+ qubits).
- **GPU fallback pattern (corrected this phase, now the only correct
  form)**: the `try` block must wrap the actual `sim.run(...)` call, not
  just the `AerSimulator(...)` constructor — the constructor never
  raises even with zero GPU support present. Catch `(AerError,
  RuntimeError)` — the real no-GPU failure is a plain `RuntimeError`
  ("Simulation device \"GPU\" is not supported on this system"), not
  `AerError` alone. Reference implementation:
  `shared_framework/grover_utils.py`'s `run_circuit()`.
- Self-inverse "compute" helpers uncomputed by calling the same
  construction function twice — UNLESS one ancilla depends on another
  already-written ancilla in the same block (Phase 6 lesson), in which
  case split into independently-callable sub-steps, uncompute in strict
  reverse order.
- Three-stage testing: pure-Python logic → deterministic exact-statevector
  sanity check → full sampled/pipeline run cross-checked against
  classical ground truth. For QAOA specifically: shot-based expectation
  (not exact statevector) is the correct choice above ~25 qubits, for
  the same OOM reason as the GPU/statevector limit.
- Qiskit little-endian bitstring convention: rightmost character = qubit
  0. Any new decode function must be tested against known bitstrings in
  isolation before being wired into anything else (Phase 6 decode-bug
  precedent).
- **Qubit-index mapping functions with a hardcoded scale (e.g.
  `cell*NUM_SITES+site` baked into a specific NUM_SITES) silently break
  if reused at a different scale.** Any toy/reduced-scale experiment
  needs its own locally-parameterized mapping — do not assume a
  production helper generalizes just because its signature looks generic.
- **COBYLA (or any deterministic-assuming optimizer) run against a
  noisy/shot-sampled objective can return a worse point than one it
  already observed.** `qaoa_optimizer.py` now tracks and returns the
  best-observed point explicitly — any NEW standalone optimizer loop
  (e.g. a future toy case) should do the same, not just print a
  `best_so_far` diagnostic that doesn't feed back into what gets returned.
- Reproducible seeding under sampling noise: `seed_simulator = base_seed
  + call_counter` (incrementing per evaluation, not fixed) — makes a
  full run reproducible end-to-end while letting genuine shot noise vary
  between evaluations within one run.
- Classical ground truth computed fresh, by brute force, before any
  oracle/QUBO is built around a new constraint configuration.
- Git is Baka's domain exclusively; one-line commit messages only.

---

## BUGS CAUGHT THIS PHASE (all confirmed by direct execution, not just reading)

1. **Dead GPU fallback** (Stage 2, `test_qaoa_circuit_stage2.py`): the
   `try`/`except` wrapped the `AerSimulator(device="GPU")` constructor
   instead of `.run()`. Confirmed by direct testing: construction never
   fails even with zero GPU present; the real failure is a `RuntimeError`
   at `.run()` time. Fixed; confirmed the same broken pattern was NOT
   present anywhere else in the trusted codebase (checked
   `grover_utils.py` and `generate_module1_viewer.py` structurally, both
   already correct).
2. **Qubit-index mapping trap** (Phase 9 extension,
   `lightweight_boundary_case.py`): reused `qaoa_circuit._qubo_to_ising`,
   which internally calls production `qubit_mapping.variable_to_
   qubit_index` — hardcoded to `NUM_SITES=7`. Crashed immediately
   (`IndexError`) building a 9-qubit toy circuit, since `cell*7+site`
   produced out-of-range indices. Masked in earlier toy cases (Stage
   2c/3b) purely because those only ever used `cell=0`, where
   `0*7+site == site` regardless of what the 7 should have been. Fixed
   with a new local `_toy_qubo_to_ising(toy_qubo, num_sites)`.
3. **COBYLA noise-robustness gap** (`qaoa_optimizer.py`): COBYLA assumes
   a deterministic objective; under our shot-sampled (stochastic)
   objective it terminated at a worse point (369.26) than one it had
   already observed during the p=2 search (356.22) — visible in its own
   progress log but never fed back into what got returned. Fixed via
   explicit best-observed-point tracking.

---

## SIX OPEN DESIGN DECISIONS — STATUS

1. **Module 1 QAOA encoding** — ✅ RESOLVED: Path A (one-hot, 28 qubits).
2. **Tightness parameter α definition** — still open (adjacency-edge
   count sketched as default, not confirmed).
3. **Engineered-infeasible (M=0) placement instance** — 🟡 PARTIALLY
   ADDRESSED: a lightweight, reduced-scale (6-qubit) toy version exists
   and is verified (pigeonhole: fewer sites than cells). A genuine
   FULL 28-qubit-scale infeasible instance is still undesigned — the
   naive approach (add an unsatisfiable required adjacency pair) does
   NOT work, because `H_adjacency` is reward-only, not penalty-based, so
   an unreachable required pair simply contributes zero reward rather
   than forcing infeasibility. A real fix would need either a
   penalty-based adjacency redesign or a pigeonhole-style mechanism that
   works at the full 28-qubit scale — genuine design work for Phase 11,
   not a quick follow-up.
4. **Module 2 n-bit generalization bit-widths** — still open (2-bit/3-bit
   proposed, not started — this is Phase 8, untouched this session).
5. **Hardware execution scope** — still open.
6. **scipy status** — ✅ RESOLVED: 1.15.3 confirmed present and compatible.

---

## FILES CREATED THIS PHASE

| File | Purpose |
|---|---|
| `module1_placement/qaoa/one_hot_qubo.py` | Stage 1: QUBO model |
| `module1_placement/qaoa/tests/test_one_hot_qubo.py` | Stage 1 tests |
| `module1_placement/qaoa/qubit_mapping.py` | Stage 2a: qubit bijection |
| `module1_placement/qaoa/tests/test_qubit_mapping.py` | Stage 2a tests |
| `module1_placement/qaoa/qaoa_circuit.py` | Stage 2b/c: cost/mixer circuits |
| `module1_placement/qaoa/tests/test_qaoa_circuit_stage2.py` | Stage 2b/c tests |
| `module1_placement/qaoa/qaoa_objective.py` | Stage 3a: decode/expectation |
| `module1_placement/qaoa/tests/test_qaoa_objective.py` | Stage 3a tests |
| `module1_placement/qaoa/qaoa_optimizer.py` | Stage 3: COBYLA loop |
| `module1_placement/qaoa/tests/test_qaoa_optimizer_stage3.py` | Stage 3b toy test |
| `module1_placement/qaoa/tests/test_qaoa_full_stage3.py` | Stage 3c full run |
| `module1_placement/qaoa/tests/test_qaoa_p2_exploration.py` | Part A: p=2 |
| `module1_placement/qaoa/lightweight_boundary_case.py` | Part B: toy builder |
| `module1_placement/qaoa/tests/test_lightweight_boundary_case.py` | Part B tests |

No Stage 1/2/3 file was ever modified after being marked trusted — every
fix landed as a new file or a surgical, explicitly-scoped edit.

---

## RECOMMENDED NEXT STEP

> **Doc-lag correction (verified 2026-09-04).** This section originally
> recommended Phase 10. Phase 10 is now **complete and committed** as
> `afe2306 Phase 10 - Module 1 Classical Baselines` (both
> `backtracking_search.py` and `simulated_annealing.py`, both test files
> passing). The recommendation below has been advanced to Phase 11.

**Phase 11: Module 1 tightness/α sweep, including the full-scale M=0
case.** Phase 10 completed Module 1's classical arm (backtracking mirroring
decision search, SA mirroring cost optimization), mirroring Module 2's Phase
7 work. Two design questions must be settled **on paper before any 28-qubit
code** — see Open Decisions #2 and #3:

1. **α is still undefined.** `build_qubo(alpha)` currently scales
   `PENALTY_A/B/C` *uniformly*, which cannot express tightness: the
   valid/invalid gap (2.0) scales along with the penalties (10), so the
   gap-to-penalty ratio is pinned at 2/10 for every α. Worse, uniform
   scaling is absorbed into a rescaling of γ in the cost unitary's
   `RZ(2γh)`, making such a sweep a reparameterization of one landscape
   rather than a traversal of a family.
2. **`H_adjacency` is reward-only**, so the naive full-scale M=0 approach
   fails (Open Decision #3).

Ask me to confirm this starting point before writing the first Antigravity
prompt, same pattern as every phase transition so far.

---

## GIT

Everything in this document — Part A/B, both bug fixes, and the earlier
Stage 1–3 work — is **committed**. History (verified 2026-09-04):

```
afe2306  Phase 10 - Module 1 Classical Baselines
76648de  Phase 9 QAOA optimizer loop (Stage 3a-3c: objective, COBYLA, sampled eval)
```

Part A/B and both bug fixes landed in `afe2306` alongside the Phase 10
work, not as a separate commit. The working tree is clean.

> **Doc-lag correction (verified 2026-09-04).** This section previously
> said the Part A/B work was "ready to commit" and proposed the message
> `Add p=2 exploration, lightweight boundary-case pair, and
> optimizer/mapping fixes` — that commit was never made under that name;
> the work went into `afe2306`. This document was therefore a snapshot
> taken *before* its own final commit. Note also that the actual Stage 1–3
> commit message has **no leading "Add"**, contrary to how it was quoted
> here.

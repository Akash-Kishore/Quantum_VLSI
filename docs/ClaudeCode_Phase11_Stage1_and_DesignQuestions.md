# Claude Code — Next Session: Phase 11 Design Completion + Stage 1

Paste as your opening message to Claude Code, in the same or a fresh
session in `/mnt/c/Quantum_VLSI`. If this is a fresh session, also point
it at `docs/Phase9_Complete_Restoration_and_Handoff.md` and
`docs/Phase11_Design_Alpha_and_Tightness.md` for full background — this
prompt assumes that context exists but doesn't re-derive it.

---

## 🚨 STANDING RULES — UNCHANGED, STILL IN FORCE 🚨

- **Package-lock barrier**: Python 3.10.20, qiskit 1.2.4, qiskit-aer
  0.15.1, qiskit-aer-gpu-cu11 0.15.1, numpy 1.26.4, scipy 1.15.3,
  matplotlib 3.8.4, `nvidia-cuda-runtime-cu11` 11.8.89. No changes
  without me explicitly typing "I authorize a package version change."
- **No `pytest`, ever.** Plain `assert` inside `main()`.
- **No git commands beyond read-only `log`/`show`/`diff`/`status`.** Git
  is Baka's domain exclusively. Do not restore, commit, or stage
  anything, including the modified PNG or the untracked
  `_recon_run.sh` — both are already flagged for Baka to handle directly.
- **Scientific Integrity Mandate stays in force** (you have the full
  text from earlier this project): never adjust a parameter to chase a
  nicer result; a result contradicting the hypothesis is a finding to
  investigate, not fix; show raw evidence, not just summaries; report
  negative/inconvenient results with the same confidence as convenient
  ones. You've been living up to this well (the falsifiable
  `cobyla_reported_fun` prediction, the weight-trap discovery, correcting
  your own PNG and `_recon_run.sh` misdiagnoses with real evidence) —
  keep it up, especially now that Phase 11 is the paper's central
  experiment.
- **`one_hot_qubo.py` stays untouched.** Every new Phase 11 artifact goes
  in new files.

---

## PART 1 — Deliver what I need before I approve anything past Stage 1

I have your Phase 11 design summary but have NOT yet reviewed the full
document or two specific pieces of data. Do not start Stage 2, 3, or 4
of your implementation plan until I've responded to what you send back
for this part.

### 1a. The complete 64-subset τ→M breakdown

There are C(4,2)=6 possible required-adjacency cell pairs, hence
2⁶=64 possible τ subsets (including the empty set and the full set).
For **every one of the 64 subsets**, compute M (the count of valid,
collision-free, one-hot placements satisfying every pair in that
specific τ). Report the full table: which pairs are in τ, R=|τ|, and M.
Don't summarize to "7 points by R" — I specifically want to know how
many *distinct M values* exist across all 64 subsets, since M can vary
within a fixed R (you already found R=2 splits into {96,128}, and R=3
into {0,18,34}). This determines whether the eventual sweep has real
resolution or is genuinely coarse — I want to see it for myself before
accepting either conclusion.

Cross-check at least the two already-known anchor points against your
new table before sending it: R=0 → M=840 (no adjacency constraint,
collision-free only, matches Phase 10/Module 1's already-confirmed
figure) and the committed R=2 case `[(0,1),(1,2)]` → M=96 (matches every
prior Grover/QAOA result in this project). If either doesn't match, stop
and report the mismatch — don't reconcile it silently.

### 1b. Precise approximation-ratio metric definition

You proposed approximation ratio to replace `success_fraction` (which we
now know has no statistical resolution at 8192 shots against a
96-in-2²⁸ target). Give me the exact formula, specifically:
- What is the denominator (`E_worst`)? Precise definition, not a
  placeholder name.
- Confirm both `E_min_true` and `E_worst` get brute-forced fresh for
  **every** τ point in the sweep, not computed once and assumed to
  generalize, matching this project's established convention.
- Show the formula applied to the two anchor points above (R=0/M=840 and
  R=2/M=96) using the CURRENT committed QUBO's actual numbers, so I can
  verify it by hand against numbers I already trust.

---

## PART 2 — Stage 1 implementation (proceed with this now, in parallel with Part 1 if useful, but final sign-off on the full 4-stage plan still waits on Part 1's answers)

Approved scope: **`module1_placement/qaoa/tightness_qubo.py`**, new
file, `one_hot_qubo.py` untouched.

**Discovery step first**: read `one_hot_qubo.py` in full again, confirm
independently (don't assume from memory) the exact H_onehot/H_collision/
H_adjacency formulas and `PENALTY_A/B/C` defaults before writing
anything that needs to match or generalize them.

### Required function

`build_tightness_qubo(required_pairs: list[tuple[int,int]], A: float,
B: float, C: float) -> QUBODict` — parameterized directly by the actual
required cell-adjacency pairs (not just a count R), same QUBODict format
as `one_hot_qubo.build_qubo()`. H_onehot and H_collision are unchanged
from the existing formulas (they don't depend on which pairs are
required). H_adjacency iterates over `required_pairs` instead of the
hardcoded `[(0,1),(1,2)]`.

### Mandatory weight-trap validation — this is not optional, make it a hard assert

You found that naive `A=B=P=10` lets a "drop a cell entirely"
one-hot-violating state (e.g. `[[],[0],[1],[2]]`) tie the legitimate
ground state in infeasible cases, via the condition `A > max_deg_req(c) ·
P`. Before picking final default weights:

- Compute `max_deg_req(c)` (the maximum number of required pairs any
  single cell participates in) across **all 64 τ subsets**, not just
  the R=6 case you already checked — confirm R=6 really is the worst
  case, don't assume it.
- Pick weights satisfying the condition with margin (you recommended
  raising A, e.g. A=B=30 — go with that unless your full-64 check finds
  a worse case than R=6).
- Write a test that, for **every one of the 64 τ subsets**, brute-force
  enumerates all one-hot-valid assignments (not just collision-free
  ones — the whole point is to also check degenerate one-hot-violating
  states aren't secretly competitive) and asserts the legitimate ground
  state's energy is strictly lower than every one-hot-violating state's
  energy. This is the test that would have caught the weight trap before
  it was found by hand — make sure it actually would have failed against
  the naive A=B=P=10 weights, as a sanity check on the test itself, then
  confirm it passes against the corrected weights.

### Testing methodology (standard for this project)

Pure-Python only for Stage 1 — no circuit code yet. Three checks,
mirroring Stage 1's original pattern from Phase 9:
1. Structural: every QUBO key has length ≤ 2 (no hidden higher-order
   terms), for a handful of different `required_pairs` inputs including
   the empty set and the full 6-pair set.
2. Brute-force cross-check: for at least the two anchor τ configurations
   (empty set, and the committed `[(0,1),(1,2)]`), confirm the QUBO's
   ground-state energy and degeneracy match already-established numbers
   exactly (840-count case has no adjacency reward at all, so its
   "valid" set is just collision-free; the M=96 case must reproduce
   -44.0 exactly, same as the original `build_qubo()`).
3. The weight-trap test from above, across all 64 subsets.

---

## OUT OF SCOPE FOR THIS SESSION — do not do any of this yet

- No circuit-building, no QAOA optimizer runs, no 28-qubit simulation of
  any kind for the tightness sweep — that's Stage 2+, gated on Part 1's
  answers being reviewed and approved.
- No changes to `qaoa_circuit.py`, `qaoa_optimizer.py`, or
  `qaoa_objective.py`.
- No git operations of any kind beyond read-only inspection.
- No renaming or touching `_recon_run.sh` or the modified PNG — flagged
  for Baka, not you.

Report back Part 1 (the full 64-row table and the ratio definition) and
Part 2 (Stage 1's code plus full test output, especially the weight-trap
test's results across all 64 subsets) together when both are done.

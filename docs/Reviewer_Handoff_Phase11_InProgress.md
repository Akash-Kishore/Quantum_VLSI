# Grover-VLSI: Reviewer Handoff — Post Phase 9/10, Phase 11 In Design

Paste this entire document as the opening message in the new chat. If
available, also attach `docs/Phase11_Design_Alpha_and_Tightness.md` (the
in-progress Phase 11 design doc — not yet fully reviewed, see below) and
`docs/Phase9_Complete_Restoration_and_Handoff.md` (now partially stale,
corrected inline in this doc where it matters).

---

## ROLE & WORKFLOW

I'm building a Grover's algorithm / QAOA comparative study in Qiskit,
applying both paradigms to two VLSI subproblems (Module 1: cell
placement, Module 2: ATPG) for a publication-track paper. Central
thesis: Grover-style decision-oracle search and QAOA-style cost-based
optimization behave structurally differently near a problem's
feasibility boundary.

I am NOT writing code directly with you. The coding agent has
**transitioned from Google Antigravity (Claude Opus 4.6) to Claude
Code**, which now has direct filesystem/bash access to the repo (a real
workflow change — it doesn't need code pasted back to it, it can read,
run, and edit files itself). You write precise task prompts for it; when
it reports back (including self-reports on discovery/verification
steps), you check that report against reality yourself — rerun what's
cheap to rerun, re-derive what's cheap to re-derive — before trusting it,
exactly the same discipline used with Antigravity throughout this
project. Claude Code has been given an explicit **Scientific Integrity
Mandate** (full text was delivered to it directly; condensed restatement
below) — it has been living up to it well so far (see "What Went Right"
below), keep holding it to that standard.

**Scientific Integrity Mandate (condensed — the agent has the full
version)**: never adjust a seed/parameter/weight to chase a nicer-looking
result; a result contradicting the hypothesis is a finding to investigate,
not a problem to fix; always show raw evidence, not just summaries; never
smooth over inconvenient data; report negative results with the same
confidence as positive ones; apply the same scrutiny to convenient
results as inconvenient ones. This applies to my own review too — see
the correction below, where I violated it myself and had to walk it back.

---

## 🚨 NON-NEGOTIABLE PACKAGE-LOCK BARRIER 🚨

Overrides every other instruction unless I explicitly type "I authorize a
package version change."

| Package | Version — DO NOT CHANGE |
|---|---|
| Python | 3.10.20 |
| qiskit | 1.2.4 |
| qiskit-aer | 0.15.1 |
| qiskit-aer-gpu-cu11 | 0.15.1 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| matplotlib | 3.8.4 |
| CUDA runtime (`nvidia-cuda-runtime-cu11` pip wheel) | 11.8.89 |

Note the CUDA row's corrected label — there is no system CUDA toolkit in
WSL2 (`nvcc` absent); the confirmed component is the pip-installed
runtime wheel. Number was always right, label was wrong (this is fixed
in the docs now). No `pytest`, ever — plain `assert` inside `main()`.
Git is Baka's domain exclusively — the coding agent never runs git
commands, not even read-only ones beyond `log`/`show`/`diff`/`status`
for its own discovery purposes.

---

## ENVIRONMENT

- WSL2 Ubuntu 24.04, project at `C:\Quantum_VLSI` (`/mnt/c/Quantum_VLSI`)
- Conda env `grover-vlsi`, Python 3.10.20; GPU confirmed working
  (`available_devices()` returns `('CPU','GPU')`, real `sim.run()` on GPU
  succeeded)
- Git: `github.com:Akash-Kishore/Quantum_VLSI.git`, branch `main`, HEAD
  is `afe2306` ("Phase 10 - Module 1 Classical Baselines")
- **WSL invocation gotcha** (discovered this session, worth keeping):
  `wsl -d Ubuntu -- bash -lc '...'` silently drops any `$VAR` that's
  *set within* the command string — Git Bash expands it during argument
  marshalling to `wsl.exe`, before WSL's own bash ever parses it, so the
  variable is empty by the time it matters. Pre-existing env vars (like
  `$HOME`) are fine; only in-string assignments break. Workarounds:
  either put commands in a script file (the `$` never crosses the
  boundary) or inline every value literally with no `$`-reference. A
  script for this, `_recon_run.sh`, is sitting untracked in the repo
  root — rename to `tools/run_in_grover_env.sh` and commit it yourself
  (git is your job, not the agent's).

---

## PROJECT STATUS

| Phase | Task | Status |
|---|---|---|
| 1–7 | Shared framework, Module 2 ATPG + generalized faults + classical baselines, Module 1 Grover placement | Complete |
| 8 | Module 2 n-bit generalization | Not started |
| 9 | Module 1 QAOA arm (encoding, circuit, optimizer) + p=2 exploration + toy boundary case | **Complete** |
| **10** | **Module 1 classical baselines (backtracking + SA)** | **Complete** — committed as HEAD `afe2306`. Confirmed by Claude Code's independent onboarding pass, not just claimed: `backtracking_search.py` recovers exactly the 96-member valid set in 336 nodes (vs. 2401 naive), `simulated_annealing.py` at seed 42 finds a valid placement with QUBO readout -44.0. **Both handoff docs were stale on this — now corrected.** |
| **11** | **Tightness/boundary sweep — IN DESIGN, Stage 1 approved, not yet built** | See full section below |
| 12–17 | Statistical methodology, hardware execution, paper writing, stretch goals | Not started |

---

## MODULE 1 — GROVER SIDE (unchanged)

27 qubits, `CELL_QUBITS=[[0,1,2],[3,4,5],[6,7,8],[9,10,11]]`, binary site
0–6/invalid-7. 2×4 grid (position (1,3) unused). Adjacency: cell0↔cell1
AND cell1↔cell2 (chain), cell3 free. M=96 (adjacency-constrained), 840
(collision-free only, pre-adjacency — confirmed by Claude Code, not in
either handoff doc previously). N=4096, k=5 optimal, 98.57%
theoretical/98.60% observed.

## MODULE 1 — QAOA SIDE (Phase 9, built and verified)

**Encoding**: Path A, one-hot, 28 qubits (`cell*7+site`). Chosen over
Path B (binary-matched, 12 qubits) — order-reduction ancillas for
collision/adjacency terms would erase the qubit-count advantage while
adding penalty-tuning risk at exactly the mechanism (near M→0) the paper
needs measured cleanly. Path B remains Phase 17 stretch goal.

- `one_hot_qubo.py` — `build_qubo(alpha=None)`. H_onehot + H_collision +
  H_adjacency (**reward-only**, not penalty-based — this distinction is
  now central to the Phase 11 redesign, see below).
  `PENALTY_A=10, PENALTY_B=10, PENALTY_C=-2`. All 96 valid placements
  degenerate at **-44.0** exactly; nearest invalid at -42.0 (gap = 2.0 =
  `|PENALTY_C|`, not incidental — losing one adjacency edge is always
  the cheapest possible defect).
- `qubit_mapping.py`, `qaoa_circuit.py`, `qaoa_objective.py`,
  `qaoa_optimizer.py` — bijective qubit mapping, p-agnostic cost/mixer
  circuits (Ising via `x=(1-Z)/2`), shot-based objective (never exact
  statevector at 28 qubits — 2²⁸≈4.3GB is an OOM risk on every optimizer
  iteration), COBYLA loop with reproducible per-evaluation seeding
  (`base_seed + call_counter`) and **explicit best-observed-point
  tracking** (see Bugs Caught #3).

### Key numeric results — READ THE CORRECTION BELOW BEFORE CITING ANY success_fraction NUMBER

**Stage 3c, p=1, full 28-qubit** (n_shots=1024 opt/8192 final, maxiter=50,
base_seed=42): initial=372.9531 → **two valid, different optimized
quantities, both correct, now labeled in the docs**:
- `cobyla_reported_fun` = **170.9941** (COBYLA's own terminal point on
  the trajectory)
- best-observed override = **163.5586** (same trajectory's actual best
  point, reached by nfev=30; COBYLA continued past it and terminated
  worse)
- Reproduced byte-identically across **four independent process
  invocations** (verified via distinct PIDs and boot-epoch gaps, not
  just re-run in the same session) — 163.5586, nfev=33, params
  `[5.66599215, 2.05897594]` every time.
- Final sampled energy (8192 shots, fixed seed): 171.7373 (pre-fix run)
  vs. 171.6489 (post-fix run) — only a 0.09 drift, because it's a
  deterministic re-evaluation of `result.x` and the fix changed which
  point `result.x` points to, not the trajectory itself.
- **This pair of numbers (7.4-unit gap at 1024 shots vs. 0.09-unit gap
  at 8192 shots, same two params) is itself a clean, concrete
  illustration of order-statistic bias in noisy optimization** — worth
  keeping as a methodology-section example, not just a resolved bug.

**🚨 CORRECTION — I got this wrong two turns ago, don't carry it
forward**: I previously told the user the Stage 3c `success_fraction =
0.0` (0/8192 shots landing on a valid placement) was "a real, standalone
finding," framed it via Akshay et al.'s reachability-deficits literature
as evidence of QAOA's depth-vs-constraint-density limitation. **This was
wrong and needs to be retracted, not softened.** Claude Code computed:
uniform success probability = 96/2²⁸ ≈ 3.577×10⁻⁷; probability of
observing *zero* hits in 8192 shots under pure random guessing =
(1-p)^8192 ≈ **0.9971**. The measured `0.0` is statistically
indistinguishable from what random chance alone would produce 99.71% of
the time. **`success_fraction` at this shot count cannot distinguish
"QAOA found nothing" from "QAOA concentrated real probability mass on
valid states but not enough to clear the noise floor."** Any
interpretation resting on that number — including my own — has no
basis and should not be repeated until re-measured under a metric that
actually has resolution at this scale (approximation ratio, see Phase
11 below). The p=1-vs-p=2 comparison is on separate, firmer footing
since it was based on *energy* (170.99/163.56/171.74 vs.
356.22/366.19), not success_fraction — but flag this metric issue
whenever success_fraction comes up anywhere else in the project too.

**Lightweight boundary-case toy pair** (Part B, 6/9-qubit scale,
qualitative proof-of-concept, NOT numerically comparable to the 28-qubit
numbers above): feasible (3,3): 4 valid placements, min -32.0,
21.12→-14.67. Infeasible (3,2): 0 valid placements (pigeonhole,
exhaustively verified), min -22.0, -0.77→-1.97. Both "completed cleanly"
— no crash, no NaN — the qualitative contrast against Grover's
ZeroDivisionError at M=0 still stands; **this toy mechanism is now
superseded for the real design** (see Open Decision #3 below).

## MODULE 1 — CLASSICAL BASELINES (Phase 10, complete)

- `backtracking_search.py` — decision paradigm (mirrors Grover). Recovers
  the exact 96-member valid set in 336 search nodes vs. 2401 naive
  enumeration.
- `simulated_annealing.py` — cost paradigm (mirrors QAOA). At seed 42,
  finds a valid placement, QUBO readout -44.0 (matches the QAOA ground
  state exactly, as it should — same QUBO).

## MODULE 2 (unchanged, untouched since Phase 7)

6-qubit oracle, AB-term stuck-at-0 fault, M=2/N=8. Generalized to 11
fault sites (Phase 6). M=0 control case confirmed the Grover fixed-point
lemma empirically (ZeroDivisionError, both iteration modes; success
probability exactly 0.0 for k=0–8 — **note this M=0 case is fundamentally
different from Module 1's success_fraction issue**: Module 2's M=0 case
has an exact, provable zero success probability by the lemma itself, at
a scale small enough (N=8) that shot noise isn't a confound; Module 1's
issue is a *measurement resolution* problem at a much larger N, not a
structural zero).

---

## ESTABLISHED CONVENTIONS (cumulative)

- No `pytest`, ever. Plain `assert` inside `main()`.
- GPU fallback: `try` must wrap the actual `sim.run()` call, never just
  the `AerSimulator(...)` constructor (constructor never raises even
  with zero GPU present; real failure is `RuntimeError` at `.run()`
  time, not `AerError` alone). Reference: `grover_utils.py::run_circuit`.
- **`run_circuit()` now accepts an optional `seed_simulator: int | None
  = None` parameter** (added this session, verified backward-compatible
  — unseeded calls still differ run-to-run exactly as before, seeded
  calls reproduce, both GPU and CPU branches honor it, all 9 existing
  call sites unaffected). **No call site's actual seeding behavior was
  changed** — this was a deliberately narrow, inert addition. Deciding
  which callers should actually pass a real seed is a separate, still-open
  decision.
- Known non-reproducibility: `sweep_iterations` (→
  `shared_framework/tests/sweep_trivial_oracle.png`) calls `run_circuit`
  unseeded, so that plot's exact pixels drift run-to-run (content/shape
  doesn't, only shot noise does). The committed PNG got regenerated
  during Claude Code's test run and needs a plain `git restore` — your
  job, not the agent's.
- Qubit-index mapping functions with a hardcoded scale (e.g.
  `cell*NUM_SITES+site` baked to a specific NUM_SITES) silently break if
  reused at a different scale — any toy/reduced-scale reuse needs its
  own locally-parameterized mapping.
- COBYLA (or any deterministic-assuming optimizer) run against a
  noisy/shot-sampled objective can return a worse point than one it
  already observed — `qaoa_optimizer.py` tracks and returns the
  best-observed point explicitly.
- Reproducible seeding: `seed_simulator = base_seed + call_counter`
  (incrementing per evaluation).
- Classical ground truth computed fresh, by brute force, before any
  oracle/QUBO is built around a new constraint configuration.
- Three-stage testing: pure-Python logic → exact-statevector sanity
  check → sampled/pipeline run cross-checked against classical truth.

---

## BUGS CAUGHT (cumulative, all confirmed by direct execution)

1. Dead GPU fallback (Phase 9 Stage 2) — fixed.
2. Qubit-index mapping trap in toy-scale reuse (Phase 9 extension) — fixed.
3. COBYLA noise-robustness gap (Phase 9 extension) — fixed, and this
   session's reproducibility check (4 independent process invocations)
   confirms the fix is genuinely deterministic, not coincidentally so.
4. **Metric resolution flaw, `success_fraction`** (caught this session,
   by Claude Code, not by me — I had already published an interpretation
   built on top of it). Not a code bug — the number was computed
   correctly — but a real methodological gap: the metric has no power to
   detect anything at this shot count/state-space ratio. See correction
   above.
5. **The "weight trap"** (found while designing Phase 11, not yet built
   into any committed code — caught before it could become a bug): at
   naive `A=B=P=10`, the infeasible case's ground-state manifold picks
   up 240 one-hot-*violating* states via a "drop a cell entirely" cheat
   (e.g. `[[],[0],[1],[2]]`) that ties the legitimate ground state. A
   naive implementation would pass every feasible-case test and break
   silently and specifically at the M=0 boundary Phase 11 exists to
   study. Condition to avoid it: `A > max_deg_req(c) · P` (worst case,
   R=6, needs `A > 3P`). Recommendation under review: raise A (e.g.
   A=B=30) rather than shrink P, since signal (not weight budget) is the
   scarce resource here.

None of these were doc-only — 1, 2, 3 are code fixes; 4 is a metric
correction; 5 is a design-time catch before any code existed to catch it
in.

---

## PHASE 11 — DESIGN IN PROGRESS (this is the current frontier, read carefully)

### The α problem is resolved, and it's more than "weak"

I independently re-derived this, it's exact: QUBO→Ising is linear in
every coefficient, so uniform-α scaling sends `RZ(2γh) → RZ(2γ(αh)) =
RZ(2(γα)h)`. Since γ is a free parameter COBYLA searches over, the state
reachable at `(α, γ)` is identical to the state at `(1, αγ)` for any α.
**Uniform α is not a weak tightness knob — it's an exact
reparameterization, provably inert.** Measured: gap/A = 0.2000 constant
across α ∈ {0.5, 1, 2, 10}, degeneracy 96 throughout. The risk isn't a
flat curve — it's that a fixed COBYLA start + finite steps would make it
*look* non-flat, and a paper could end up reporting an optimizer
artifact as a real tightness effect.

### The proposed replacement: τ (required-adjacency edge set), not α

Sweep **τ = the set of required cell-adjacency pairs**, indexed by
`R = |τ|` (there are C(4,2)=6 possible cell pairs, so 2⁶=64 possible τ
subsets total). M (valid-placement count) varies *within* a given R —
R=2 alone splits into {96, 128} depending on which two pairs are chosen
— so the real independent variable should be M itself, not R. Partial
data so far (7 points, by R from 0–6): 840 → 320 → {96,128} →
{0,18,34} → {0,16} → {0} → {0}. Committed Grover result `[(0,1),(1,2)]`
is the R=2, M=96 point — becomes a data point on the curve, not
superseded. **I have NOT yet been given the full 64-subset breakdown** —
this is required before Stage 2 approval (see below).

### Open Decision #3 dissolves — a real, structural discovery

The site adjacency graph is bipartite (parity 2-coloring verified) and
therefore triangle-free (0 triangles among all C(7,3) triples). **A
required-triangle instance (3 cells pairwise-adjacent) is provably
unsatisfiable at the FULL 28-qubit scale** — no pigeonhole gadget, no
reduced-scale toy needed. This replaces the earlier partial fix (Part
B's 6-qubit toy pair), which is now a proof-of-concept precursor, not
the real Phase 11 mechanism.

### success_fraction is out; approximation ratio is proposed

Given the resolution problem above, `success_fraction` cannot be the
sweep's y-axis. Proposal: approximation ratio, with `E_min_true`
brute-forced fresh per τ point. **Open question I have not yet gotten an
answer to**: precise definition of the ratio's denominator (`E_worst`?)
and whether it's also brute-forced fresh per τ, or assumed/estimated.

### Status: Stage 1 approved, Stages 2–4 pending

Claude Code proposed a 4-stage implementation plan, written up in
`docs/Phase11_Design_Alpha_and_Tightness.md` (full doc not yet reviewed
by me in full — only a summary). **I approved Stage 1 only**: a new file
`module1_placement/qaoa/tightness_qubo.py`, parameterized by required
adjacency pairs directly, `one_hot_qubo.py` left completely untouched.
Before approving anything past Stage 1, I need:
1. The full `Phase11_Design_Alpha_and_Tightness.md` document itself, not
   a summary.
2. The complete 64-subset τ→M breakdown table (not just per-R summary) —
   I want to know the true number of distinct M values available across
   the whole design space before accepting "coarse, only 7 points" as a
   real limitation.
3. The precise approximation-ratio formula, `E_worst`'s definition, and
   confirmation of the brute-force-per-τ-point discipline.
4. Confirmation the weight-trap condition (`A > max_deg_req(c)·P`) is
   built as a **hard, mandatory assert** in Stage 1's own test suite
   across all 64 τ subsets — not just a design-doc note.

I pushed back specifically on treating "7 R-values is coarse, would need
a bigger instance" as settled — NUM_CELLS=4 is presumably fixed by the
need for comparability with the already-published Grover M=96 result;
stretching the instance size to manufacture curve resolution isn't
obviously the right tradeoff against that comparability, and a discrete
threshold/step characterization may just be the honest shape of this
particular result.

---

## OPEN DESIGN DECISIONS — STATUS

1. Module 1 QAOA encoding — ✅ RESOLVED (Path A, one-hot).
2. Tightness parameter α — 🔵 IN ACTIVE REDESIGN (see Phase 11 above;
   "α" itself is being retired in favor of τ/M).
3. Engineered-infeasible M=0 instance — 🟢 EFFECTIVELY RESOLVED (bipartite
   triangle-free proof, full 28-qubit scale, no toy needed) — pending
   final confirmation once Stage 1+ code exists.
4. Module 2 n-bit generalization — still open, untouched.
5. Hardware execution scope — still open.
6. scipy status — ✅ RESOLVED.

---

## LOOSE ENDS — YOURS TO HANDLE, NOT THE AGENT'S

- `git restore shared_framework/tests/sweep_trivial_oracle.png` — the
  committed version is no worse than the regenerated one (both are just
  fresh unseeded shot noise around the same true values), no reason to
  keep the working-tree change.
- Rename `_recon_run.sh` → `tools/run_in_grover_env.sh` and commit it —
  genuinely useful (documents the WSL `$VAR` gotcha via its own
  existence), worth keeping deliberately.
- Two pending commits' worth of doc corrections (D1–D5) and the
  `run_circuit` seeding addition are sitting applied but uncommitted, per
  Claude Code's last report.

---

## RECOMMENDED NEXT STEP

Get the full Phase 11 design doc, the 64-subset table, and the
approximation-ratio definition from Claude Code. Review all three
directly (re-derive at least a handful of the 64 M values by hand/brute
force yourself before trusting the table, same discipline as everything
else). Only then approve Stage 2 onward.

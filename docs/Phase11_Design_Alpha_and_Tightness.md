# Phase 11 Design — Defining Tightness (α) for the Module 1 Sweep

**Status:** design proposal for review. **No implementation.** Every number
below was computed fresh against the committed code on 2026-09-04; the
verification scripts are noted per claim so you can re-run any of them.

---

## 1. Context — why this document exists

Phase 11 is meant to produce Module 1's *tightness sweep*: success behaviour as
the placement instance moves from loosely-constrained, through the feasibility
boundary, to infeasible (M=0), presented as an explicit phase-transition curve.
That is the paper's central thesis for Module 1, and it is the last real gap —
Module 2 already has a full-scale, verified M=0 lemma.

Two roadmap items block it (Open Decisions #2 and #3): α is undefined, and
`H_adjacency` is reward-only so the naive full-scale M=0 construction fails.
Rather than inherit `build_qubo(alpha)`'s existing behaviour, this document
argues that behaviour is **not merely inadequate but physically inert**, then
proposes a concrete replacement.

Four findings drive the proposal. The first two are reasons the current plan
cannot work; the second two are traps in the obvious fix.

---

## 2. Finding 1 — uniform α is a no-op, not a weak knob

`build_qubo(alpha)` scales `PENALTY_A/B/C` uniformly
([one_hot_qubo.py:153-155](../module1_placement/qaoa/one_hot_qubo.py:153)).
Measured spectrum over the one-hot subspace:

| α | ground | gap | gap / (A·α) | ground degeneracy |
|---|---|---|---|---|
| 0.5 | −22.0 | 1.0 | 0.2000 | 96 |
| 1.0 | −44.0 | 2.0 | 0.2000 | 96 |
| 2.0 | −88.0 | 4.0 | 0.2000 | 96 |
| 10.0 | −440.0 | 20.0 | 0.2000 | 96 |

The gap-to-penalty ratio is **invariant**. Worse, the inertness is exact, not
approximate: QUBO→Ising sends every coefficient to α·(that coefficient), so the
cost layer applies `RZ(2·γ·α·h)`. Therefore

> the ansatz state at (α, γ, β) is *identical* to the state at (1, αγ, β).

Since γ is optimised over, the reachable set of states — and hence every
probability, including success probability — is exactly invariant under uniform
α. A uniform-α sweep is guaranteed to produce a flat curve.

**The trap this creates:** it would not look flat in practice. COBYLA starts
from a fixed initial point and takes finite steps, so rescaling γ's effective
units interacts with the search trajectory. A uniform-α sweep would therefore
yield a *non-flat, entirely spurious* curve — an artifact of optimiser
parameterisation presented as physics. This is the single most dangerous way
Phase 11 could go wrong, because the output would look like a result.

*Verified:* `phase11_alpha_analysis.sh` §4.

---

## 3. Finding 2 — `success_fraction` cannot detect anything at 8192 shots

The Stage 3c headline `success_fraction = 0.0` (0/8192) has been read as QAOA
failing to concentrate. It is not evidence of that. With M=96 valid states out
of 2²⁸:

| sampler | shots | E[hits] | P(0 hits) |
|---|---|---|---|
| **uniform** | 8,192 | 0.0029 | **0.9971** |
| uniform | 100,000 | 0.0358 | 0.9649 |
| uniform | 1,000,000 | 0.3576 | 0.6993 |

A *uniform random* sampler returns 0/8192 about **99.7%** of the time. Reaching
a 95% chance of even one hit needs **≈8.4 million shots**. So the metric has no
statistical power whatsoever at the shot counts in use: 0/8192 is consistent
with uniform sampling, with mild concentration, and with strong concentration
alike. It distinguishes none of them.

This is independent of α and matters regardless of what Phase 11 decides. Any
tightness curve plotted in this metric would be a curve of zeros.

*Verified:* `phase11_alpha_analysis.sh` §3.

Related: the energy budget is dominated by the constraint the sweep is *not*
about. Exact expectations under the uniform distribution:

| term | expected energy | share of budget |
|---|---|---|
| `H_onehot` | +280.00 | 69.8% |
| `H_collision` | +105.00 | 26.2% |
| `H_adjacency` | −16.00 | **4.0%** |
| total | **+369.00** | (observed initial: 372.95) |

Adjacency — the entire scientific content of the sweep — is 4% of the signal.
QAOA's optimisation pressure goes almost entirely into finding the one-hot
subspace.

---

## 4. Finding 3 — reward-only adjacency makes the boundary crossing silent

Measured ground states, current reward form, feasible vs infeasible:

| required pairs | M | ground E | ground deg | all-satisfied reference |
|---|---|---|---|---|
| {(0,1),(1,2)} | 96 | **−44.0** | 96 | −44.0 |
| {(0,1),(1,2),(0,2)} | **0** | **−44.0** | 288 | −46.0 |

The ground-state energy is **identical on both sides of the boundary**. The
infeasible instance is detectable only by comparing against an externally
computed, R-dependent reference (−46 vs the achieved −44). Nothing in the cost
function's own energy scale moves as feasibility is lost.

That is fatal for a phase-transition plot: the quantity being plotted has no
feature at the transition. It also means the QAOA arm and the Grover arm are
measuring different notions of feasibility at exactly the point the paper
compares them — Grover's oracle is a hard-constraint decision predicate, while
the QUBO is a soft-constraint optimiser that treats an impossible requirement
as merely unrewarded.

*Verified:* `phase11_design_check.sh` §D.

---

## 5. Finding 4 — the obvious fix has a trap that only fires when M=0

Recast adjacency as a **penalty** on required pairs placed non-adjacently,
rather than a reward on those placed adjacently. For a valid one-hot state with
*k* of *R* required pairs satisfied, reward contributes `C·k` and penalty
contributes `P·(R−k)`, so **at P = |C| the two differ by exactly the constant
P·R** and rank every state identically. At P ≠ |C| the adjacency term is
reweighted relative to A and B, so the two forms are no longer related by an
offset — relevant below, where the table uses P=10 against |C|=2:

| form | feasible R=2 ground | infeasible R=3 ground | gap |
|---|---|---|---|
| reward (current) | −44.0 | −44.0 | 2.0 = \|PENALTY_C\|, structural |
| **penalty** | −40.0 | **−30.0** | **P, tunable** |

Both problems solved at once: the crossing becomes intrinsic (−40 → −30), and
the gap becomes a free parameter instead of being pinned to `|PENALTY_C|`.

**But** — audited over all 707,281 states where each cell takes 0, 1, or 2 sites:

| weights | feasible R=2 | infeasible R=3 |
|---|---|---|
| A=B=P=10 (naive reuse) | ✅ ground = 96 one-hot states | ❌ **240 one-hot-violating states tie the ground** |
| A=B=30, P=10 | ✅ | ✅ 288 one-hot, 0 violating |
| A=B=10, P=4 | ✅ | ✅ 288 one-hot, 0 violating |

The cheat is `[[], [0], [1], [2]]` — **drop cell 0 entirely**. It forfeits the
−A linear term (+10) but dodges the unsatisfiable requirement's +P penalty
(−10), tying the legitimate ground state. Generally, dropping cell *c* costs A
and saves up to `deg_req(c)·P`, so validity requires

> **A > max_c deg_req(c) · P**

With P=10 and a required triangle (deg_req = 2), A must exceed 20. At R=6 every
cell sits in 3 required pairs, so a sweep to R=6 needs A > 3P.

**Why this trap matters more than its arithmetic:** it fires *only* in the
infeasible case. Every feasible test passes at A=B=P=10. An implementation that
reused the existing weights would look correct through the entire feasible
sweep and break exactly at the M=0 point — the one result Phase 11 exists to
produce. This is the same shape as the project's existing "Bugs Caught" list,
and the reason the weights must be derived before code rather than inherited.

*Verified:* `phase11_penalty_audit.sh`.

---

## 6. Proposal

### 6.1 Split the one α into two parameters

They are doing incompatible jobs and must not share a name.

| symbol | name | role | swept? |
|---|---|---|---|
| **τ** | tightness | *structural* — changes M. The scientific axis. | **yes** — this is the sweep |
| **λ** | penalty ratio | *encoding hyperparameter* — shapes the landscape at fixed M | **no** — derived/tuned, then held fixed and reported |

`build_qubo(alpha)`'s uniform scaling is **neither** and should be retired from
the sweep's vocabulary. Recommend leaving the parameter in place (existing
results depend on the function) but documenting it as physically inert with a
pointer to §2, so no future session mistakes it for a tightness knob.

### 6.2 Define τ structurally, as the required-adjacency edge set

τ = the set of cell pairs required to be adjacent; the sweep is indexed by
R = |τ|. Measured M for **all 64 subsets** of the 6 cell pairs:

| R | # subsets | distinct M | min | max | # with M=0 |
|---|---|---|---|---|---|
| 0 | 1 | {840} | 840 | 840 | 0 |
| 1 | 6 | {320} | 320 | 320 | 0 |
| 2 | 15 | {96, 128} | 96 | 128 | 0 |
| 3 | 20 | {0, 18, 34} | 0 | 34 | **4** |
| 4 | 15 | {0, 16} | 0 | 16 | 12 |
| 5 | 6 | {0} | 0 | 0 | 6 |
| 6 | 1 | {0} | 0 | 0 | 1 |

Monotone non-increasing, spanning 840 → 0, with the transition at R=3. Because
M varies *within* an R (96 vs 128 at R=2), report M on the x-axis or plot all
subsets at each R — giving genuine spread rather than one arbitrary instance.
This is constraint density in the Akshay et al. sense, which uniform α never
touched.

The current committed configuration `REQUIRED_ADJ_CELL_PAIRS = [(0,1),(1,2)]`
is the R=2, M=96 point — so the existing result becomes one data point on the
curve rather than being superseded. Cross-checked: this reproduces M=96 and
R=0 reproduces M=840, matching committed ground truth.

### 6.3 M=0 at full 28-qubit scale is provable, and needs no gadget

The site graph is a 2×4 grid minus one node. It is **bipartite** — 2-coloured by
(row+col) parity, verified no monochromatic edge — hence has no odd cycles,
hence **no triangles** (verified by exhaustive search: 0 triangles among all
C(7,3) site triples). Therefore requiring any three cells to be pairwise
adjacent is unsatisfiable, giving M=0 at full scale. All 4 such cell-triangles
verified M=0.

This **closes Open Decision #3** without a penalty redesign for pigeonhole
reasons and without the 6-qubit toy: the M=0 instance is the full 28-qubit
problem with a required triangle. The toy boundary case remains valid as an
independent reduced-scale check.

### 6.4 Replace the metric

`success_fraction` must not be the sweep's y-axis (§3). Recommend
**approximation ratio**, which is well-defined on both sides of the boundary:

```
r = (E_random − E_measured) / (E_random − E_min_true)
```

with `E_min_true` brute-forced fresh per τ point (2401 one-hot states —
instant), per the project's standing convention. Report alongside residual
energy per variable, and the probability of reaching the *achievable* optimum
(which is nonzero and measurable even when M=0, unlike success fraction).
Entropy/KL vs uniform is already Phase 12's remit and would compose here.

### 6.5 Implementation shape (not code)

New module `module1_placement/qaoa/tightness_qubo.py`, so
`one_hot_qubo.build_qubo()` is **not modified** — the project's rule that
trusted files change only by new file or surgical scoped edit, and every
committed Stage 1–3 number stays reproducible.

```
build_tightness_qubo(required_pairs, A, B, P) -> QUBODict
derive_weights(required_pairs, P) -> (A, B)      # enforces A > max deg_req * P
enumerate_ground_truth(required_pairs)           # fresh brute force: M, E_min
```

Staged, each gated on the previous:

1. **Classical only.** Ground truth + the M-vs-τ table above, plus the
   penalty-audit assertion (ground state is one-hot-only) at **every** τ point
   in the sweep, not just the two checked here. No quantum work.
2. **Encoding equivalence.** At P = |PENALTY_C| = 2, assert the penalty form
   reproduces the reward form's feasible spectrum shifted by exactly P·R — an
   exact regression test that nothing established breaks. Then move to the
   chosen production P, where the relation is *not* an offset, and re-derive
   ground truth fresh rather than carrying the equivalence forward.
3. **QAOA at selected τ points**, p=1, using the p=1-over-p=2 finding to keep
   cost sane. Shot-count chosen from a power calculation, not inherited.
4. **Curve.** Approximation ratio vs M, spanning 840 → 0.

---

## 7. What I am least sure about — push back here

1. **Is R=0..6 enough resolution?** Seven R values, four distinct nonzero M
   values (840, 320, 128/96, 34/18, 16). That is a coarse transition. Finer
   resolution would need a larger instance (more cells/sites → more qubits →
   beyond 28) or a different tightness axis. **This is the weakest part of the
   proposal** and it may be a genuine limit of the 4-cell/7-site problem.
2. **Is the approximation ratio the right y-axis** for a "phase transition"
   claim, or does the paper need something that goes sharply to zero? The
   approximation ratio degrades smoothly; it may not *look* like a transition
   even if one is present.
3. **A=B=30/P=10 vs A=B=10/P=4.** Both valid. The first keeps a 10-unit gap
   (better signal) at the cost of a larger energy scale; the second keeps the
   scale but a 4-unit gap. I lean to raising A, since §3 shows signal is the
   scarce resource — but this is a judgement call, and λ should arguably be
   swept once as a tuning study, then fixed and reported.
4. **Whether to touch `PENALTY_C` at all.** The penalty form makes it unused
   for required pairs. Reward and penalty could coexist (reward adjacency
   *and* penalise required non-adjacency) but I see no reason for both.

## 8. Open items deliberately not decided here

- Whether `sweep_iterations` gains seed pass-through, re-rolling the committed
  PNG once (the `run_circuit` `seed_simulator` parameter now exists; no call
  site was changed).
- Shot count for step 3 — needs the power calculation from §3 done against the
  chosen metric, since approximation ratio is an expectation and needs far
  fewer shots than a rare-event hit probability.

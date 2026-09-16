# Claude Code — Next Session: Phase 11 Design Completion + Stage 1 (Revised)

Paste as your opening message to Claude Code, in the same or a fresh
session in `/mnt/c/Quantum_VLSI`. If this is a fresh session, also point
it at `docs/Phase9_Complete_Restoration_and_Handoff.md` and
`docs/Phase11_Design_Alpha_and_Tightness.md` for full background — this
prompt assumes that context exists but doesn't re-derive it.

This replaces the previous version of this prompt. Two design questions
are now decided (see below) — everything else you sent back last round
is either re-requested in stronger form or corrected.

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
- **Scientific Integrity Mandate stays in force**: never adjust a
  parameter to chase a nicer result; a result contradicting the
  hypothesis is a finding to investigate, not fix; show raw evidence,
  not just summaries; report negative/inconvenient results with the
  same confidence as convenient ones. Your margin correction (A − P,
  not `max_deg_req(c)·P`) and the u==v catch were both good examples of
  this — keep it up. One miss last round: Part 1a asked for the full
  64-row table and got a 7-value summary instead. Summaries are not a
  substitute for the raw table when I've explicitly asked to see it
  myself — see Part 1 below, re-requested in a form that shouldn't be
  satisfiable by summary.
- **`one_hot_qubo.py` stays untouched.** Every new Phase 11 artifact goes
  in new files.

---

## DECISIONS MADE THIS ROUND — read before Part 1/2

**Weights: A=10, B=10, P=5, provisional.** Your margin analysis (margin
= A − P, validity condition P < A, confirmed 0/64 broken for P<9 and
23/64 broken exactly at P=A=10) is accepted as the operative model in
place of the old `A > max_deg_req(c)·P` bound. P/A=0.5 is adopted:
A=B=10 unchanged from the existing file's convention, P=5 gives one full
penalty unit of headroom over the P=A=10 failure point.

**This is provisional, not final**, because the margin=A−P formula
rests on Vmin=1 (the minimum number of required-pair violations at the
true optimum) holding for every infeasible subset, and so far that's
only been checked in aggregate (23 broken subsets at P=A matches 23
infeasible subsets — a necessary but not sufficient check). Part 2's
weight-trap test below now requires this confirmed individually, per
subset, not just as a count match.

**`PENALTY_C` in `one_hot_qubo.py`: untouched, as always.**
`tightness_qubo.py` is **penalty-only** — no reward term. Your affine-
collapse argument (`C·k + P·(R−k)` is affine in k on the one-hot
subspace, so hybrid reward+penalty adds no real degree of freedom) is
accepted as settled, not a judgment call. Rename the weight parameter
from `C` to `P` in the new file — `C` next to a positive value reads as
the old reward convention and is exactly the kind of silent-sign-flip
risk you flagged yourself.

**u==v exclusion: adopted.** `H_adjacency` in the new file iterates over
the 26 non-equal ordered site pairs only. The 7 `u==v` pairs are
excluded so `P` never writes onto `H_collision`'s keys. Note this means
the primary function will **not** reproduce the old file's `-44.0`
figure — see the corrected anchor check in Part 2, testing
methodology, item 2.

**The reward-form equivalence check stays, but as a private test-only
helper, not a public `form=` toggle.** It's a free, valuable regression
test (bit-for-bit match against `build_qubo()`'s 186 keys) — keep it,
but don't expose it as a runtime option on `build_tightness_qubo()`.
One code path, one set of semantics, in the file that's about to become
the paper's central experiment.

---

## PART 1 — Deliver what I need before I approve anything past Stage 1

Do not start Stage 2, 3, or 4 of your implementation plan until I've
responded to what you send back for this part.

### 1a. The complete 64-subset τ→M→Vmin breakdown — raw table, not summary

Last round I got "7 distinct nonzero M values" and an aggregate broken-
count. That's not what was asked. I want the **actual 64 rows**: for
every subset, list the pairs in τ, R=|τ|, M, and **Vmin** (the minimum
number of required pairs left unsatisfied by any collision-free one-hot
placement — the quantity your own margin formula depends on). A count
matching 23 is not the same as confirming Vmin=1 in all 23 cases
individually; I want to see which, if any, have Vmin≥2.

Cross-check the two known anchors before sending it: R=0 → M=840, and
`[(0,1),(1,2)]` → M=96, Vmin=0. If either doesn't match, stop and report
the mismatch — don't reconcile it silently.

### 1b. Precise approximation-ratio metric definition — actual formula, not a name

"E_rand" was used in your last message as though already defined. It
isn't, to me. State explicitly:
- Is `E_worst` an **analytic expectation** (closed-form mean of the QUBO
  under independent uniform-random bits per qubit — computable directly
  from the coefficients without enumeration) or an **empirical estimate**
  (brute-force enumeration or sampling over the 2²⁸ space)? These are
  different things and the report needs to say which.
- If analytic: give the closed-form expression in terms of the QUBO's
  linear/quadratic coefficients.
- If empirical: confirm it's recomputed fresh per τ point, not computed
  once and reused, matching this project's established convention.
- Either way, confirm `E_min_true` is brute-forced fresh per τ point
  (not assumed to generalize from the anchors).
- Show the full formula applied by hand to both anchors (R=0/M=840 and
  R=2/M=96), using actual numbers from the current committed QUBO, so I
  can check it against numbers I already trust.

---

## PART 2 — Stage 1 implementation

Approved scope: **`module1_placement/qaoa/tightness_qubo.py`**, new
file, `one_hot_qubo.py` untouched.

**Discovery step first**: re-read `one_hot_qubo.py` in full, confirm
independently the exact H_onehot/H_collision/H_adjacency formulas and
`PENALTY_A/B/C` defaults before writing anything that needs to match or
generalize them.

### Required function

```
build_tightness_qubo(required_pairs: list[tuple[int,int]],
                      A: float = 10.0, B: float = 10.0,
                      P: float = 5.0) -> QUBODict
```

Penalty-only, same QUBODict format as `one_hot_qubo.build_qubo()`.
H_onehot and H_collision are unchanged from the existing formulas.
H_adjacency iterates over `required_pairs` and, for each, penalizes
non-satisfaction using the **26 non-equal ordered site pairs** (u≠v
only — do not let this term touch a `u==v` key, those belong to
H_collision alone). Raise `ValueError` if `P <= 0` — sign safety, since
a positive-penalty/negative-reward mixup is exactly the bug class this
file exists to avoid.

Also implement, **as a private helper used only from the test file**,
a reward-form version that should reproduce `build_qubo()` bit-for-bit
for the committed `[(0,1),(1,2)]` case (186 keys, identical key sets,
max coefficient difference 0.0). This is a regression test on the
generalization, not part of the public API.

### Mandatory weight-trap validation — per-subset, not aggregate

Your margin = A − P finding replaces the old `max_deg_req(c)` bound, but
it needs validating at the level it's actually claimed at:

- For **all 64 τ subsets**, brute-force enumerate all one-hot-valid
  assignments (including one-hot-*violating* "drop a cell" states, not
  just collision-free ones), and for each subset record: the legitimate
  ground energy, the best competing one-hot-violating energy, the
  margin between them, and **Vmin** for that subset.
- Hard assert: margin > 0 for every one of the 64 subsets at A=10, P=5.
- Hard assert, separately: **Vmin=1 for every infeasible subset** — this
  is the load-bearing assumption behind "margin = A − P" as a general
  formula rather than a worst-case-only bound. If any infeasible subset
  has Vmin≥2, report it immediately and flag that the margin formula
  needs revisiting for that case — do not quietly widen P to compensate.
- Confirm the test would have failed against naive A=B=P=10 (sanity
  check on the test itself), then confirm it passes at A=10, B=10, P=5.
- Document the existing P∈{1..10} margin sweep (already computed last
  round) as the formal tuning-study record for this decision — this
  closes out the "λ should be swept once, then fixed and reported" item
  from my prior notes; no new sweep work needed, just report the one you
  already have.

### Testing methodology

Pure-Python only for Stage 1 — no circuit code yet.

1. **Structural**: every QUBO key has length ≤ 2, for a handful of
   `required_pairs` inputs including the empty set and the full 6-pair
   set.
2. **Brute-force cross-check against the anchors — corrected**: because
   the new file is penalty-only (no reward term), it will **not**
   reproduce the old file's `-44.0` for the R=2 case. Under penalty-only
   with A=10, both anchors are feasible (Vmin=0), so both should give
   ground energy **exactly −4A = −40.0**, with degeneracy 840 (R=0) and
   96 (R=2) respectively. Assert `-40.0`, not `-44.0`, for the public
   function. The `-44.0` bit-for-bit check belongs only to the private
   reward-form helper's regression test, against `build_qubo()`
   directly — keep the two checks clearly separate so a future reader
   doesn't conflate them.
3. The weight-trap test above, across all 64 subsets, with Vmin recorded
   per subset.

---

## OUT OF SCOPE FOR THIS SESSION — do not do any of this yet

- No circuit-building, no QAOA optimizer runs, no 28-qubit simulation of
  any kind for the tightness sweep — that's Stage 2+, gated on Part 1's
  answers being reviewed and approved.
- No changes to `qaoa_circuit.py`, `qaoa_optimizer.py`, or
  `qaoa_objective.py`.
- No distance-bound (Manhattan-d) generalization of any kind, even as a
  "ground-truth-only" bonus table. That idea is noted and not rejected,
  but it wasn't asked for and isn't approved — if you think it's worth
  doing, propose it explicitly and wait for a yes, don't fold it in
  alongside Stage 1.
- No second metric (`V` or otherwise) implemented in code yet. The idea
  is noted; approval for actually building it is a separate decision
  after Part 1's answers are reviewed.
- No git operations of any kind beyond read-only inspection.
- No renaming or touching `_recon_run.sh` or the modified PNG — flagged
  for Baka, not you.

Report back Part 1 (the full 64-row table with Vmin, and the precise
ratio/E_worst formula) and Part 2 (Stage 1's code plus full test output,
especially the per-subset weight-trap and Vmin results across all 64
subsets) together when both are done.

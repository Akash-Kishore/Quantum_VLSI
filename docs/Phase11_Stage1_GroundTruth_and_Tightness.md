# Phase 11 — Module 1 Tightness QUBO: Part 1 Ground-Truth Analysis

**Status: PART 1 + STAGE 1 COMPLETE.** All numbers below are from fresh brute
force in the `grover-vlsi` WSL env (Python 3.10.20, numpy 1.26.4). Nothing
here is sampled; every entry is exact enumeration. Provisional weights
`A=10, B=10, P=5`.

The model: 4 cells → 7 sites (2×4-minus-one grid), 28 binary variables
`(cell, site)`. **Penalty-form** QUBO (this is `tightness_qubo`):
`H = H_onehot + H_collision + H_adjacency_penalty`, where the adjacency block
penalises each unsatisfied required pair at weight `P` over the 26 **non-equal,
non-adjacent** ordered site pairs (`u != v` excluded so `P` never writes onto
`H_collision`'s same-site keys).

---

## 1a. Raw 64-subset table: tau → M → Vmin

`tau` is the required cell-pair set; `R = |tau|`. `M` = number of
collision-free one-hot placements satisfying **all** required adjacencies.
`Vmin` = minimum unsatisfied-required-pair count over collision-free one-hot
placements (0 iff feasible). `E_min_true` = true one-hot ground energy of the
penalty-form QUBO (corrected for the dropped +constant; the one-hot term is
`A(Σx−1)²` with its +1 dropped, so a valid placement carries `−4A = −40`
base). `deg` = number of placements attaining `E_min_true`. All computed over
`7P4 = 840` permutations.

### R = 0 / R = 1
| tau | R | M | Vmin | E_min_true | deg |
|---|---|---|---|---|---|
| (empty) | 0 | 840 | 0 | -40.0 | 840 |
| 01 | 1 | 320 | 0 | -40.0 | 320 |
| 02 | 1 | 320 | 0 | -40.0 | 320 |
| 03 | 1 | 320 | 0 | -40.0 | 320 |
| 12 | 1 | 320 | 0 | -40.0 | 320 |
| 13 | 1 | 320 | 0 | -40.0 | 320 |
| 23 | 1 | 320 | 0 | -40.0 | 320 |

### R = 2
| tau | R | M | Vmin | E_min_true | deg |
|---|---|---|---|---|---|
| 01,02 | 2 | 96 | 0 | -40.0 | 96 |
| 01,03 | 2 | 96 | 0 | -40.0 | 96 |
| 01,12 | 2 | 96 | 0 | -40.0 | 96 |
| 01,13 | 2 | 96 | 0 | -40.0 | 96 |
| 01,23 | 2 | 128 | 0 | -40.0 | 128 |
| 02,03 | 2 | 96 | 0 | -40.0 | 96 |
| 02,12 | 2 | 96 | 0 | -40.0 | 96 |
| 02,13 | 2 | 128 | 0 | -40.0 | 128 |
| 02,23 | 2 | 96 | 0 | -40.0 | 96 |
| 03,12 | 2 | 128 | 0 | -40.0 | 128 |
| 03,13 | 2 | 96 | 0 | -40.0 | 96 |
| 03,23 | 2 | 96 | 0 | -40.0 | 96 |
| 12,13 | 2 | 96 | 0 | -40.0 | 96 |
| 12,23 | 2 | 96 | 0 | -40.0 | 96 |
| 13,23 | 2 | 96 | 0 | -40.0 | 96 |

### R = 3
| tau | R | M | Vmin | E_min_true | deg |
|---|---|---|---|---|---|
| 01,02,03 | 3 | 18 | 0 | -40.0 | 18 |
| 01,02,12 | 3 | 0 | 1 | -35.0 | 0 |
| 01,02,13 | 3 | 34 | 0 | -40.0 | 34 |
| 01,02,23 | 3 | 34 | 0 | -40.0 | 34 |
| 01,03,12 | 3 | 34 | 0 | -40.0 | 34 |
| 01,03,13 | 3 | 0 | 1 | -35.0 | 0 |
| 01,03,23 | 3 | 34 | 0 | -40.0 | 34 |
| 01,12,13 | 3 | 18 | 0 | -40.0 | 18 |
| 01,12,23 | 3 | 34 | 0 | -40.0 | 34 |
| 01,13,23 | 3 | 34 | 0 | -40.0 | 34 |
| 02,03,12 | 3 | 34 | 0 | -40.0 | 34 |
| 02,03,13 | 3 | 34 | 0 | -40.0 | 34 |
| 02,03,23 | 3 | 0 | 1 | -35.0 | 0 |
| 02,12,13 | 3 | 34 | 0 | -40.0 | 34 |
| 02,12,23 | 3 | 18 | 0 | -40.0 | 18 |
| 02,13,23 | 3 | 34 | 0 | -40.0 | 34 |
| 03,12,13 | 3 | 34 | 0 | -40.0 | 34 |
| 03,12,23 | 3 | 34 | 0 | -40.0 | 34 |
| 03,13,23 | 3 | 18 | 0 | -40.0 | 18 |
| 12,13,23 | 3 | 0 | 1 | -35.0 | 0 |

### R = 4
| tau | R | M | Vmin | E_min_true | deg |
|---|---|---|---|---|---|
| 01,02,03,12 | 4 | 0 | 1 | -35.0 | 0 |
| 01,02,03,13 | 4 | 0 | 1 | -35.0 | 0 |
| 01,02,03,23 | 4 | 0 | 1 | -35.0 | 0 |
| 01,02,12,13 | 4 | 0 | 1 | -35.0 | 0 |
| 01,02,12,23 | 4 | 0 | 1 | -35.0 | 0 |
| 01,02,13,23 | 4 | 16 | 0 | -40.0 | 16 |
| 01,03,12,13 | 4 | 0 | 1 | -35.0 | 0 |
| 01,03,12,23 | 4 | 16 | 0 | -40.0 | 16 |
| 01,03,13,23 | 4 | 0 | 1 | -35.0 | 0 |
| 01,12,13,23 | 4 | 0 | 1 | -35.0 | 0 |
| 02,03,12,13 | 4 | 16 | 0 | -40.0 | 16 |
| 02,03,12,23 | 4 | 0 | 1 | -35.0 | 0 |
| 02,03,13,23 | 4 | 0 | 1 | -35.0 | 0 |
| 02,12,13,23 | 4 | 0 | 1 | -35.0 | 0 |
| 03,12,13,23 | 4 | 0 | 1 | -35.0 | 0 |

### R = 5
| tau | R | M | Vmin | E_min_true | deg |
|---|---|---|---|---|---|
| 01,02,03,12,13 | 5 | 0 | 1 | -35.0 | 0 |
| 01,02,03,12,23 | 5 | 0 | 1 | -35.0 | 0 |
| 01,02,03,13,23 | 5 | 0 | 1 | -35.0 | 0 |
| 01,02,12,13,23 | 5 | 0 | 1 | -35.0 | 0 |
| 01,03,12,13,23 | 5 | 0 | 1 | -35.0 | 0 |
| 02,03,12,13,23 | 5 | 0 | 1 | -35.0 | 0 |

### R = 6
| tau | R | M | Vmin | E_min_true | deg |
|---|---|---|---|---|---|
| 01,02,03,12,13,23 | 6 | **0** | **2** | **-30.0** | 0 |

### Summary of distinct structure
- **7 distinct M values**, not 4: `840, 320, 128, 96, 34, 18, 16, 0`.
  (The earlier "four distinct values" claim in the design doc is superseded.)
- **M=0 (infeasible) appears first at R=3** — exactly the four triangle
  subsets `{01,02,12}`, `{01,03,13}`, `{02,03,23}`, `{12,13,23}` (K3).
  The site grid is bipartite by `(row+col)` parity and therefore
  triangle-free, so requiring 3 cells pairwise-adjacent is unsatisfiable.
- Feasible M>0 persists to R=4 (e.g. `01,02,13,23` → M=16) via 4-cycles,
  then dies at R=5.

---

## 1b. E_worst and E_min_true: precise definition

### E_worst is ANALYTIC (closed-form), recomputed per tau
Model: the 28 binary variables `x_{cs}` are iid `Bernoulli(1/2)`. Every QUBO
key is a monomial in **distinct** variables (keys are `frozenset`s), so

    E[x_i]      = 1/2
    E[x_i x_j]  = (1/2)(1/2) = 1/4

Summing over the QUBO terms gives the closed form, evaluated per-tau by
summing that tau's coefficients only — **no sampling**:

    E_worst(q) = (1/2)·Σ_linear c_l  +  (1/4)·Σ_quadratic c_q

The structure is identical for every tau (the three blocks contribute disjoint
keys).  For the shared blocks, at A=B=10:

| block | term type | count | coeff | sum |
|---|---|---|---|---|
| H_onehot | linear | 28 | -A=-10 | -280 |
| H_onehot | quadratic | 4·C(7,2)=84 | +2A=+20 | +1680 |
| H_collision | quadratic | 6·7=42 | +B=+10 | +420 |
| H_adjacency (penalty) | quadratic | 26·R | +P=+5 | +130·R |

So, for a tau with `R` required pairs:

    Σ_linear  = -280
    Σ_quad    = 1680 + 420 + 130R = 2100 + 130R
    E_worst   = 0.5(-280) + 0.25(2100 + 130R)
              = -140 + 525 + 32.5R
              = 385 + 32.5R

**Worked anchor R=0 (empty tau):**
    Σ_l = -280;  0.5·(-280) = -140
    Σ_q = 2100;  0.25·(2100) = 525
    E_worst = -140 + 525 = 385.00
    Monte-Carlo (n=2e6, exact iid Bernoulli) = 384.922  -> |diff| = 0.078  OK

**Worked anchor R=2 (`01,02`):**
    Σ_l = -280;  0.5·(-280) = -140
    Σ_q = 2100 + 260 = 2360;  0.25·(2360) = 590
    E_worst = 385 + 2·32.5 = 450.00
    Monte-Carlo (n=2e6) = 449.923  -> |diff| = 0.077  OK

(The closed form `385 + 32.5R` matches the table: R=0 → 385.00, R=1 → 417.50,
R=2 → 450.00, ..., R=6 → 580.00.)

### E_min_true is brute-forced FRESH per tau
`E_min_true(tau)` is **not** analytic — it is the minimum of the penalty-form
QUBO over all 7P4 = 840 collision-free one-hot placements, recomputed from
scratch for every tau in the table (and again inside the Stage 1 test).  It is
never carried over or interpolated between tau's.  On a valid one-hot placement
the one-hot term is `-4A = -40`; each unsatisfied required pair adds `+P`, so:

    E_min_true(tau) = -40 + P·Vmin(tau)

Confirmed by the table: Vmin=0 → -40.0; Vmin=1 → -35.0; Vmin=2 → -30.0.

### The relevant observable (numerator is measured)
Define the energy-gap observable with analytic `E_worst` and fresh
`E_min_true`:

    r = (E_measured - E_min_true) / (E_worst - E_min_true)

`E_measured` comes from a sampled/circuit evaluation; `E_worst` is the fixed
analytic value above; `E_min_true` is the fresh brute-force value.  At the two
anchors the denominator is:

    R=0:  E_worst - E_min_true = 385 - (-40) = 425
    R=2:  E_worst - E_min_true = 450 - (-40) = 490

Both positive, so `r` is well-defined; `r=0` at the optimum, `r=1` at worst.

---

## Weight-trap / margin validation (the load-bearing Part 2 check)

The cheat space: each of the 4 cells takes an **empty, single-site, or
two-site** assignment — `29^4 = 707,281` states.  Margin =
(best one-hot-**violating** energy) − (true one-hot ground energy).  A margin
`<= 0` means an infeasible subset can be "solved" by dropping a cell — the
weight trap.

| A | B | P | broken subsets |
|---|---|---|---|
| 10 | 10 | **5** | **0 / 64** |
| 10 | 10 | 10 (naive A=B=P) | **23 / 64** |

At `P=5` the min margin is **5.0** and every subset has margin `> 0`.  The
trap does **not** fire at the provisional weights.  At `A=B=P=10` it fires on
exactly the 23 infeasible (M=0) subsets — so the test has discriminating
power: it fails on the naive assignment and passes on the chosen one.

Per-subset margin at Vmin=1: the unsatisfied pair is `(a,b)`, and dropping
`a` (or `b`) saves `+P` on that pair but forfeits `+A` on the one-hot linear —
cheat `= -3A + P`, margin `= A - P`.  At A=10, P=5, margin = 5.

### FINDING: Vmin=2 at R=6
`tau = 01,02,03,12,13,23` (the full K4) has **Vmin=2**, not 1.  The
minimum-violation ground placement is `(site 0,1,4,5)`, satisfying 4 pairs and
violating `(0,3)` and `(1,2)`.

Those two unsatisfied pairs are **vertex-disjoint** (cells touched `0,1,2,3`,
each incident to exactly one).  Therefore dropping **one** cell saves at most
a single `+P`; no single dropped cell can avoid both penalties.  So even though
`Vmin=2`, margin stays `A-P = 5`:

| P | ground | best-cheat | margin | A-P |
|---|---|---|---|---|
| 3 | -34.0 | -27.0 | 7.0 | 7.0 |
| 4 | -32.0 | -26.0 | 6.0 | 6.0 |
| 5 | -30.0 | -25.0 | 5.0 | 5.0 |
| 6 | -28.0 | -24.0 | 4.0 | 4.0 |
| 9 | -22.0 | -21.0 | 1.0 | 1.0 |
| 10 | -20.0 | -20.0 | 0.0 | 0.0 |

So margin `= A-P` at R=6 **despite** Vmin=2 — but as a structural fact
(vertex-disjoint violated pairs), not a consequence of "Vmin=1 everywhere".
For a margin to break at Vmin=2, a cell must be incident to BOTH unsatisfied
pairs; here no cell is.  Per the design mandate this is **reported, not
silently widened** — `P` is not adjusted to force Vmin=1, because Vmin=1 is
factually false at R=6.

---

## What Phase 11 Stage 1 delivers

- **`module1_placement/qaoa/tightness_qubo.py`** — penalty-form builder
  `build_tightness_qubo(required_pairs, A=10, B=10, P=5)`, `ValueError` on
  `P<=0`/bad pair, 26-key adjacency block over non-equal non-adjacent ordered
  pairs, plus a private test-only `_build_reward_form_reference` reproducing
  `build_qubo()`.
- **`module1_placement/qaoa/tests/test_tightness_qubo.py`** — plain-assert
  Stage 1 test: encoding-equivalence (186 keys, max diff 0.0), key-overlap
  safety, and the 64-subset weight-trap validation that hard-asserts margin>0
  at A=10/P=5 and audits (reports) the Vmin=2 R=6 case.

**STAGE 1: PASS** — `0/64` broken at `A=10, P=5`; naive `A=B=P=10` breaks
`23/64` (discriminating).  The Vmin=2 R=6 finding is recorded, not smoothed
over.
